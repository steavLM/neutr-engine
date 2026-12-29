// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_grammar_mailbox.cuh — Common Async Mid-Graph Grammar Delivery Mailbox
//
// Shared pinned MappedHost wire layout, runtime lifecycle, host reference
// evaluator, and zero-spill CUDA/HIP device kernels for asynchronous grammar
// mask evaluation overlapped with model forward execution.
//
// Wire & Concurrency Contract (byte-for-byte mirror of Zig grammar_mailbox_worker):
//   - Single contiguous 64-byte-aligned pinned MappedHost arena:
//       [0..191]                      NeutrGmHeader (3 isolated cache lines)
//       [lanes_offset ..)             NeutrGmLaneReq[32] (640 B each)
//       [row_index_offset ..)         int32_t[2][max_packed_rows]
//       [masks_offset ..)             uint32_t[2][max_compact_rows][mask_words]
//   - Double-buffered staging indexed by `(epoch & 1)`: GPU writes requests and
//     publishes `req_epoch` with system-scope release; host worker evaluates
//     grammar transitions (idempotently keyed by `commit_seq`), writes compact
//     bitmasks into `frame = epoch & 1`, and publishes `resp_epoch` with
//     release semantics; GPU acquires `resp_epoch` before applying compact
//     masks via warp-lane-0 broadcast.
//   - Fail-closed semantics: timeout, host abort, non-OK response status,
//     negative/out-of-range mask index, or out-of-range row masks all logits
//     to `neg_inf` and optionally latches `*d_force_stop = 1` for GPU loops.
//
// Build Targets:
//   - Pure host C++17 / C++20 (zero CUDA/HIP or engine-specific includes)
//   - NVIDIA CUDA (sm_86, sm_89, sm_120a, sm_121a): 0 B stack, 0 B local spills
//   - AMD ROCm/HIP (gfx1151, STRATA_HIP_AMD)
// =============================================================================
#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#  if (defined(STRATA_HIP_AMD) && (STRATA_HIP_AMD != 0)) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#    define NEUTR_GM_IS_HIP 1
#    include <hip/hip_runtime.h>
#  else
#    define NEUTR_GM_IS_HIP 0
#    include <cuda_runtime.h>
#  endif
#  define NEUTR_GM_HAS_GPU 1
#  define NEUTR_GM_HD __host__ __device__ __forceinline__
#else
#  define NEUTR_GM_IS_HIP 0
#  define NEUTR_GM_HAS_GPU 0
#  define NEUTR_GM_HD inline
#endif

namespace neutr_grammar {

// =============================================================================
// 1. Wire Constants & Status Enum
// =============================================================================

static constexpr uint32_t NEUTR_GM_MAGIC                    = 0x4E474D31u;  // "NGM1"
static constexpr uint32_t NEUTR_GM_VERSION                  = 1u;
static constexpr int32_t  NEUTR_GM_MAX_LANES                = 32;
static constexpr int32_t  NEUTR_GM_MAX_COMMIT_TOKS          = 64;
static constexpr int32_t  NEUTR_GM_MAX_PROPOSED_TOKS        = 64;
static constexpr int32_t  NEUTR_GM_STAGING_FRAMES           = 2;
static constexpr int32_t  NEUTR_GM_DEFAULT_MAX_PACKED_ROWS  = 512;
static constexpr int32_t  NEUTR_GM_DEFAULT_MAX_COMPACT_ROWS = 128;
static constexpr uint32_t NEUTR_GM_LANE_CONSTRAINED         = (1u << 0);
static constexpr uint32_t NEUTR_GM_LANE_IS_TREE             = (1u << 1);
static constexpr int32_t  NEUTR_GM_MASK_UNCONSTRAINED       = -1;
static constexpr int32_t  NEUTR_GM_MASK_FAIL_CLOSED         = -2;
static constexpr int32_t  NEUTR_GM_MASK_SINGLETON_BASE      = -3;  // -(3 + forced_tok_id) zero-byte singleton sentinel

static constexpr uint64_t NEUTR_GM_DEFAULT_TIMEOUT_MS       = 500ULL;
static constexpr uint64_t NEUTR_GM_FALLBACK_TIMEOUT_NS      = 500000000ULL;

enum NeutrGmRespStatus : uint32_t {
  NEUTR_GM_STATUS_OK          = 0u,
  NEUTR_GM_STATUS_ERR_MALFORM = 1u,
  NEUTR_GM_STATUS_ERR_ABORT   = 2u,
};

// =============================================================================
// 2. Wire POD Structs (Byte-for-Byte Locked Against Zig Worker & Engine C ABI)
// =============================================================================

struct alignas(64) NeutrGmHeader {
  // Cache line 0 [0..63] (GPU -> CPU request & immutable arena geometry)
  uint32_t magic;                   // [0]  NEUTR_GM_MAGIC ("NGM1")
  uint32_t version;                 // [4]  NEUTR_GM_VERSION (1)
  int32_t  vocab_size;              // [8]  Model vocabulary size V
  int32_t  mask_words;              // [12] ceil(V / 32)
  int32_t  max_packed_rows;         // [16] Max logical rows per staging frame
  int32_t  max_compact_rows;        // [20] Max deduplicated bitmask rows per frame
  int32_t  lane_count;              // [24] Active lanes in current request [0..32]
  int32_t  packed_rows;             // [28] Total packed rows in current request
  uint64_t req_epoch;               // [32] Monotonic request epoch (GPU release)
  uint64_t timeout_ns;              // [40] GPU wait watchdog budget in nanoseconds
  uint32_t lanes_offset;            // [48] Byte offset of NeutrGmLaneReq[32]
  uint32_t row_index_offset;        // [52] Byte offset of int32_t[2][max_packed_rows]
  uint32_t masks_offset;            // [56] Byte offset of uint32_t[2][max_compact_rows][mask_words]
  uint32_t total_bytes;             // [60] Total 64B-aligned arena size in bytes

  // Cache line 1 [64..127] (CPU -> GPU response & worker lifecycle)
  uint64_t resp_epoch;              // [64] Latest completed epoch (CPU release)
  uint32_t resp_status;             // [72] NeutrGmRespStatus
  uint32_t resp_used_compact_rows;  // [76] Compact mask rows populated for resp_epoch
  uint32_t host_abort;              // [80] Non-zero instructs GPU waiter to abort fail-closed
  uint32_t host_worker_alive;       // [84] Non-zero while host grammar worker thread is running
  uint64_t host_eval_ns_last;       // [88] Last host grammar evaluation duration (ns)
  uint64_t host_frames_total;       // [96] Cumulative frames processed by host worker
  uint64_t pad_cl1[3];              // [104..127] Reserved zero padding

  // Cache line 2 [128..191] (GPU telemetry)
  uint64_t gpu_wait_ns_total;       // [128] Cumulative GPU wait time (ns)
  uint64_t gpu_wait_hits;           // [136] Wait calls satisfied immediately (0 poll iterations)
  uint64_t gpu_wait_stalls;         // [144] Wait calls requiring at least one poll iteration
  uint64_t gpu_timeouts;            // [152] Wait calls terminated by watchdog timeout
  uint32_t gpu_last_fail_closed;    // [160] Latched fail-closed state from most recent wait
  uint32_t pad_cl2[7];              // [164..191] Reserved zero padding
};

static_assert(std::is_standard_layout<NeutrGmHeader>::value,
              "NeutrGmHeader must be standard layout");
static_assert(std::is_trivially_copyable<NeutrGmHeader>::value,
              "NeutrGmHeader must be trivially copyable");
static_assert(alignof(NeutrGmHeader) == 64, "NeutrGmHeader must be 64B aligned");
static_assert(sizeof(NeutrGmHeader) == 192, "NeutrGmHeader must be 192B (3 cache lines)");
static_assert(offsetof(NeutrGmHeader, magic) == 0, "magic offset");
static_assert(offsetof(NeutrGmHeader, version) == 4, "version offset");
static_assert(offsetof(NeutrGmHeader, vocab_size) == 8, "vocab_size offset");
static_assert(offsetof(NeutrGmHeader, mask_words) == 12, "mask_words offset");
static_assert(offsetof(NeutrGmHeader, max_packed_rows) == 16, "max_packed_rows offset");
static_assert(offsetof(NeutrGmHeader, max_compact_rows) == 20, "max_compact_rows offset");
static_assert(offsetof(NeutrGmHeader, lane_count) == 24, "lane_count offset");
static_assert(offsetof(NeutrGmHeader, packed_rows) == 28, "packed_rows offset");
static_assert(offsetof(NeutrGmHeader, req_epoch) == 32, "req_epoch offset");
static_assert(offsetof(NeutrGmHeader, timeout_ns) == 40, "timeout_ns offset");
static_assert(offsetof(NeutrGmHeader, lanes_offset) == 48, "lanes_offset offset");
static_assert(offsetof(NeutrGmHeader, row_index_offset) == 52, "row_index_offset offset");
static_assert(offsetof(NeutrGmHeader, masks_offset) == 56, "masks_offset offset");
static_assert(offsetof(NeutrGmHeader, total_bytes) == 60, "total_bytes offset");
static_assert(offsetof(NeutrGmHeader, resp_epoch) == 64, "resp_epoch offset");
static_assert(offsetof(NeutrGmHeader, resp_status) == 72, "resp_status offset");
static_assert(offsetof(NeutrGmHeader, resp_used_compact_rows) == 76, "resp_used_compact_rows offset");
static_assert(offsetof(NeutrGmHeader, host_abort) == 80, "host_abort offset");
static_assert(offsetof(NeutrGmHeader, host_worker_alive) == 84, "host_worker_alive offset");
static_assert(offsetof(NeutrGmHeader, host_eval_ns_last) == 88, "host_eval_ns_last offset");
static_assert(offsetof(NeutrGmHeader, host_frames_total) == 96, "host_frames_total offset");
static_assert(offsetof(NeutrGmHeader, pad_cl1) == 104, "pad_cl1 offset");
static_assert(offsetof(NeutrGmHeader, gpu_wait_ns_total) == 128, "gpu_wait_ns_total offset");
static_assert(offsetof(NeutrGmHeader, gpu_wait_hits) == 136, "gpu_wait_hits offset");
static_assert(offsetof(NeutrGmHeader, gpu_wait_stalls) == 144, "gpu_wait_stalls offset");
static_assert(offsetof(NeutrGmHeader, gpu_timeouts) == 152, "gpu_timeouts offset");
static_assert(offsetof(NeutrGmHeader, gpu_last_fail_closed) == 160, "gpu_last_fail_closed offset");
static_assert(offsetof(NeutrGmHeader, pad_cl2) == 164, "pad_cl2 offset");

struct alignas(64) NeutrGmLaneReq {
  int32_t  slot_id;                                // [0]  Target KV slot ID
  uint32_t lane_flags;                             // [4]  NEUTR_GM_LANE_* bitmask
  uint64_t generation;                             // [8]  Monotonic per-slot request generation
  int32_t  row_offset;                             // [16] Base row index into row_index[frame]
  int32_t  row_count;                              // [20] Number of proposed rows [0..64]
  uint64_t commit_seq;                             // [24] Idempotency sequence for emitted[] carryover
  int32_t  emitted_count;                          // [32] Number of valid tokens in emitted[] [0..64]
  int32_t  pad0;                                   // [36] Reserved zero padding
  int8_t   tree_parent[NEUTR_GM_MAX_PROPOSED_TOKS];  // [40..103] Parent index per node (-1 = root)
  uint32_t pad1[6];                                // [104..127] Reserved zero padding
  int32_t  emitted[NEUTR_GM_MAX_COMMIT_TOKS];      // [128..383] Committed carryover token IDs
  int32_t  verify_toks[NEUTR_GM_MAX_PROPOSED_TOKS];  // [384..639] Proposed verification token IDs
};

static_assert(std::is_standard_layout<NeutrGmLaneReq>::value,
              "NeutrGmLaneReq must be standard layout");
static_assert(std::is_trivially_copyable<NeutrGmLaneReq>::value,
              "NeutrGmLaneReq must be trivially copyable");
static_assert(alignof(NeutrGmLaneReq) == 64, "NeutrGmLaneReq must be 64B aligned");
static_assert(sizeof(NeutrGmLaneReq) == 640, "NeutrGmLaneReq must be 640B (10 cache lines)");
static_assert(offsetof(NeutrGmLaneReq, slot_id) == 0, "slot_id offset");
static_assert(offsetof(NeutrGmLaneReq, lane_flags) == 4, "lane_flags offset");
static_assert(offsetof(NeutrGmLaneReq, generation) == 8, "generation offset");
static_assert(offsetof(NeutrGmLaneReq, row_offset) == 16, "row_offset offset");
static_assert(offsetof(NeutrGmLaneReq, row_count) == 20, "row_count offset");
static_assert(offsetof(NeutrGmLaneReq, commit_seq) == 24, "commit_seq offset");
static_assert(offsetof(NeutrGmLaneReq, emitted_count) == 32, "emitted_count offset");
static_assert(offsetof(NeutrGmLaneReq, pad0) == 36, "pad0 offset");
static_assert(offsetof(NeutrGmLaneReq, tree_parent) == 40, "tree_parent offset");
static_assert(offsetof(NeutrGmLaneReq, pad1) == 104, "pad1 offset");
static_assert(offsetof(NeutrGmLaneReq, emitted) == 128, "emitted offset");
static_assert(offsetof(NeutrGmLaneReq, verify_toks) == 384, "verify_toks offset");

// Binary-identical to StrataAsyncGrammarStats and GlimmerAsyncGrammarStats (64 B).
struct NeutrGmStatsPod {
  int32_t  initialized;       // [0]  1 if mailbox is initialized, 0 otherwise
  int32_t  active_slots;      // [4]  Caller-reported count of active grammar slots
  int32_t  last_fail_closed;  // [8]  Most recent fail-closed latch (0 or 1)
  int32_t  max_compact_rows;  // [12] Configured compact mask rows per frame
  uint64_t req_epoch;         // [16] Latest GPU request epoch
  uint64_t resp_epoch;        // [24] Latest host response epoch
  uint64_t gpu_wait_hits;     // [32] Wait calls satisfied without polling
  uint64_t gpu_wait_stalls;   // [40] Wait calls requiring at least one poll
  uint64_t gpu_timeouts;      // [48] Wait calls terminated by watchdog timeout
  uint64_t gpu_wait_ns_total; // [56] Cumulative GPU wait time (ns)
};

static_assert(std::is_standard_layout<NeutrGmStatsPod>::value,
              "NeutrGmStatsPod must be standard layout");
static_assert(std::is_trivially_copyable<NeutrGmStatsPod>::value,
              "NeutrGmStatsPod must be trivially copyable");
static_assert(sizeof(NeutrGmStatsPod) == 64, "NeutrGmStatsPod must be 64B");
static_assert(offsetof(NeutrGmStatsPod, initialized) == 0, "initialized offset");
static_assert(offsetof(NeutrGmStatsPod, active_slots) == 4, "active_slots offset");
static_assert(offsetof(NeutrGmStatsPod, last_fail_closed) == 8, "last_fail_closed offset");
static_assert(offsetof(NeutrGmStatsPod, max_compact_rows) == 12, "max_compact_rows offset");
static_assert(offsetof(NeutrGmStatsPod, req_epoch) == 16, "req_epoch offset");
static_assert(offsetof(NeutrGmStatsPod, resp_epoch) == 24, "resp_epoch offset");
static_assert(offsetof(NeutrGmStatsPod, gpu_wait_hits) == 32, "gpu_wait_hits offset");
static_assert(offsetof(NeutrGmStatsPod, gpu_wait_stalls) == 40, "gpu_wait_stalls offset");
static_assert(offsetof(NeutrGmStatsPod, gpu_timeouts) == 48, "gpu_timeouts offset");
static_assert(offsetof(NeutrGmStatsPod, gpu_wait_ns_total) == 56, "gpu_wait_ns_total offset");

// =============================================================================
// 3. Contiguous 64B-Aligned Arena Layout Computation & Pointer Accessors
// =============================================================================

NEUTR_GM_HD uint64_t align64(uint64_t n) noexcept {
  return (n + 63ULL) & ~63ULL;
}

struct NeutrGmLayout {
  int32_t  vocab_size       = 0;
  int32_t  mask_words       = 0;
  int32_t  max_packed_rows  = 0;
  int32_t  max_compact_rows = 0;
  uint32_t lanes_offset     = 0u;
  uint32_t row_index_offset = 0u;
  uint32_t masks_offset     = 0u;
  uint32_t total_bytes      = 0u;

  NEUTR_GM_HD bool valid() const noexcept {
    return vocab_size > 0 && mask_words > 0 && max_packed_rows > 0 &&
           max_compact_rows > 0 && total_bytes > masks_offset;
  }
};

NEUTR_GM_HD NeutrGmLayout compute_layout(
    int32_t vocab_size,
    int32_t max_packed_rows  = NEUTR_GM_DEFAULT_MAX_PACKED_ROWS,
    int32_t max_compact_rows = NEUTR_GM_DEFAULT_MAX_COMPACT_ROWS) noexcept {
  NeutrGmLayout out{};
  if (vocab_size <= 0 || max_packed_rows <= 0 || max_compact_rows <= 0) {
    return out;
  }
  const uint64_t mask_words_u64 = (static_cast<uint64_t>(vocab_size) + 31ULL) >> 5;
  const uint64_t lanes_off = sizeof(NeutrGmHeader);  // 192
  const uint64_t lanes_bytes =
      static_cast<uint64_t>(NEUTR_GM_MAX_LANES) * sizeof(NeutrGmLaneReq);  // 20480
  const uint64_t row_idx_off = align64(lanes_off + lanes_bytes);           // 20672
  const uint64_t row_idx_bytes =
      static_cast<uint64_t>(NEUTR_GM_STAGING_FRAMES) *
      static_cast<uint64_t>(max_packed_rows) * sizeof(int32_t);
  const uint64_t masks_off = align64(row_idx_off + row_idx_bytes);
  const uint64_t masks_bytes =
      static_cast<uint64_t>(NEUTR_GM_STAGING_FRAMES) *
      static_cast<uint64_t>(max_compact_rows) * mask_words_u64 * sizeof(uint32_t);
  const uint64_t total_raw = masks_off + masks_bytes;
  if (total_raw < masks_off || total_raw > (0xFFFFFFFFULL - 63ULL)) {
    return out;
  }
  const uint64_t total = align64(total_raw);
  if (total > 0xFFFFFFFFULL) {
    return out;
  }

  out.vocab_size       = vocab_size;
  out.mask_words       = static_cast<int32_t>(mask_words_u64);
  out.max_packed_rows  = max_packed_rows;
  out.max_compact_rows = max_compact_rows;
  out.lanes_offset     = static_cast<uint32_t>(lanes_off);
  out.row_index_offset = static_cast<uint32_t>(row_idx_off);
  out.masks_offset     = static_cast<uint32_t>(masks_off);
  out.total_bytes      = static_cast<uint32_t>(total);
  return out;
}

NEUTR_GM_HD NeutrGmHeader* arena_header(void* base) noexcept {
  return reinterpret_cast<NeutrGmHeader*>(base);
}

NEUTR_GM_HD const NeutrGmHeader* arena_header(const void* base) noexcept {
  return reinterpret_cast<const NeutrGmHeader*>(base);
}

NEUTR_GM_HD NeutrGmLaneReq* arena_lanes(void* base, const NeutrGmHeader& hdr) noexcept {
  return reinterpret_cast<NeutrGmLaneReq*>(
      static_cast<uint8_t*>(base) + hdr.lanes_offset);
}

NEUTR_GM_HD const NeutrGmLaneReq* arena_lanes(const void* base, const NeutrGmHeader& hdr) noexcept {
  return reinterpret_cast<const NeutrGmLaneReq*>(
      static_cast<const uint8_t*>(base) + hdr.lanes_offset);
}

NEUTR_GM_HD int32_t* arena_row_index(
    void* base, const NeutrGmHeader& hdr, uint32_t frame) noexcept {
  int32_t* p = reinterpret_cast<int32_t*>(
      static_cast<uint8_t*>(base) + hdr.row_index_offset);
  return p + static_cast<size_t>(frame & 1u) * static_cast<size_t>(hdr.max_packed_rows);
}

NEUTR_GM_HD const int32_t* arena_row_index(
    const void* base, const NeutrGmHeader& hdr, uint32_t frame) noexcept {
  const int32_t* p = reinterpret_cast<const int32_t*>(
      static_cast<const uint8_t*>(base) + hdr.row_index_offset);
  return p + static_cast<size_t>(frame & 1u) * static_cast<size_t>(hdr.max_packed_rows);
}

NEUTR_GM_HD uint32_t* arena_masks(
    void* base, const NeutrGmHeader& hdr, uint32_t frame) noexcept {
  uint32_t* p = reinterpret_cast<uint32_t*>(
      static_cast<uint8_t*>(base) + hdr.masks_offset);
  return p + static_cast<size_t>(frame & 1u) *
                 static_cast<size_t>(hdr.max_compact_rows) *
                 static_cast<size_t>(hdr.mask_words);
}

NEUTR_GM_HD const uint32_t* arena_masks(
    const void* base, const NeutrGmHeader& hdr, uint32_t frame) noexcept {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(
      static_cast<const uint8_t*>(base) + hdr.masks_offset);
  return p + static_cast<size_t>(frame & 1u) *
                 static_cast<size_t>(hdr.max_compact_rows) *
                 static_cast<size_t>(hdr.mask_words);
}

// Resolve effective slot ID for single-slot kernels (supports device-resident
// slot ID override so one captured CUDA/HIP graph can serve all slots).
NEUTR_GM_HD int32_t resolve_effective_slot(
    int32_t slot_id, const int32_t* slot_id_opt) noexcept {
  return (slot_id_opt != nullptr) ? slot_id_opt[0] : slot_id;
}

// Resolve per-lane row_offset and row_count for batch publish kernels.
// Null `row_counts` defaults to 1 row per lane; null `row_offsets` defaults to
// `lane_idx * row_count` (so `(nullptr, nullptr)` yields unit-stride `b, 1`).
NEUTR_GM_HD void resolve_batch_lane_rows(
    int32_t        lane_idx,
    const int32_t* row_offsets,
    const int32_t* row_counts,
    int32_t&       out_row_offset,
    int32_t&       out_row_count) noexcept {
  int32_t rc = (row_counts != nullptr) ? row_counts[lane_idx] : 1;
  if (rc < 0) rc = 0;
  if (rc > NEUTR_GM_MAX_PROPOSED_TOKS) rc = NEUTR_GM_MAX_PROPOSED_TOKS;
  out_row_count  = rc;
  out_row_offset = (row_offsets != nullptr) ? row_offsets[lane_idx] : (lane_idx * rc);
}

// =============================================================================
// 4. Host Atomic & C2C Ordering Helpers + Reference Evaluator
// =============================================================================

inline void host_c2c_release_fence() noexcept {
#if defined(__aarch64__)
  asm volatile("dmb oshst" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_release);
#endif
}

inline void host_c2c_acquire_fence() noexcept {
#if defined(__aarch64__)
  asm volatile("dmb oshld" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_acquire);
#endif
}

inline uint64_t host_load_acquire_u64(const uint64_t* ptr) noexcept {
  const uint64_t v = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
  host_c2c_acquire_fence();
  return v;
}

inline void host_store_release_u64(uint64_t* ptr, uint64_t val) noexcept {
  host_c2c_release_fence();
  __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

inline uint32_t host_load_acquire_u32(const uint32_t* ptr) noexcept {
  const uint32_t v = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
  host_c2c_acquire_fence();
  return v;
}

inline void host_store_release_u32(uint32_t* ptr, uint32_t val) noexcept {
  host_c2c_release_fence();
  __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

inline uint64_t host_load_relaxed_u64(const uint64_t* ptr) noexcept {
  return __atomic_load_n(ptr, __ATOMIC_RELAXED);
}

inline uint32_t host_load_relaxed_u32(const uint32_t* ptr) noexcept {
  return __atomic_load_n(ptr, __ATOMIC_RELAXED);
}

inline void host_store_relaxed_u32(uint32_t* ptr, uint32_t val) noexcept {
  __atomic_store_n(ptr, val, __ATOMIC_RELAXED);
}

// Zero-initializes `arena` (caller must provide at least `layout.total_bytes`
// 64B-aligned bytes), populates immutable NeutrGmHeader fields, and initializes
// every row_index entry in both staging frames to NEUTR_GM_MASK_FAIL_CLOSED so
// unwritten rows fail closed by default.
inline bool init_header(
    void*    arena,
    int32_t  vocab_size,
    int32_t  max_packed_rows  = NEUTR_GM_DEFAULT_MAX_PACKED_ROWS,
    int32_t  max_compact_rows = NEUTR_GM_DEFAULT_MAX_COMPACT_ROWS,
    uint64_t timeout_ns       = NEUTR_GM_FALLBACK_TIMEOUT_NS) noexcept {
  if (arena == nullptr) return false;
  const NeutrGmLayout lay = compute_layout(vocab_size, max_packed_rows, max_compact_rows);
  if (!lay.valid()) return false;

  std::memset(arena, 0, static_cast<size_t>(lay.total_bytes));

  NeutrGmHeader* hdr    = arena_header(arena);
  hdr->magic            = NEUTR_GM_MAGIC;
  hdr->version          = NEUTR_GM_VERSION;
  hdr->vocab_size       = lay.vocab_size;
  hdr->mask_words       = lay.mask_words;
  hdr->max_packed_rows  = lay.max_packed_rows;
  hdr->max_compact_rows = lay.max_compact_rows;
  hdr->lane_count       = 0;
  hdr->packed_rows      = 0;
  hdr->req_epoch        = 0ULL;
  hdr->timeout_ns       = (timeout_ns > 0ULL) ? timeout_ns : NEUTR_GM_FALLBACK_TIMEOUT_NS;
  hdr->lanes_offset     = lay.lanes_offset;
  hdr->row_index_offset = lay.row_index_offset;
  hdr->masks_offset     = lay.masks_offset;
  hdr->total_bytes      = lay.total_bytes;

  // Populate both staging frames with explicit fail-closed sentinel (-2).
  int32_t* row_idx = reinterpret_cast<int32_t*>(
      static_cast<uint8_t*>(arena) + lay.row_index_offset);
  const size_t total_row_entries =
      static_cast<size_t>(NEUTR_GM_STAGING_FRAMES) * static_cast<size_t>(lay.max_packed_rows);
  for (size_t i = 0; i < total_row_entries; ++i) {
    row_idx[i] = NEUTR_GM_MASK_FAIL_CLOSED;
  }
  host_c2c_release_fence();
  return true;
}

// Lock-free telemetry snapshot from a mapped host arena (safe from any host thread).
inline void host_read_stats(
    const void*      arena,
    int32_t          active_slots,
    NeutrGmStatsPod* out) noexcept {
  if (out == nullptr) return;
  std::memset(out, 0, sizeof(*out));
  if (arena == nullptr) return;
  const NeutrGmHeader* hdr = arena_header(arena);
  if (hdr->magic != NEUTR_GM_MAGIC || hdr->version != NEUTR_GM_VERSION) return;

  host_c2c_acquire_fence();
  out->initialized       = 1;
  out->active_slots      = active_slots;
  out->last_fail_closed  = static_cast<int32_t>(host_load_relaxed_u32(&hdr->gpu_last_fail_closed));
  out->max_compact_rows  = hdr->max_compact_rows;
  out->req_epoch         = host_load_acquire_u64(&hdr->req_epoch);
  out->resp_epoch        = host_load_acquire_u64(&hdr->resp_epoch);
  out->gpu_wait_hits     = host_load_relaxed_u64(&hdr->gpu_wait_hits);
  out->gpu_wait_stalls   = host_load_relaxed_u64(&hdr->gpu_wait_stalls);
  out->gpu_timeouts      = host_load_relaxed_u64(&hdr->gpu_timeouts);
  out->gpu_wait_ns_total = host_load_relaxed_u64(&hdr->gpu_wait_ns_total);
}

// Bit-exact pure-host reference matching `k_neutr_grammar_apply_compact_masks_f32`.
// Evaluates `sub_m` rows starting at `row_base` (`global_row = row_base + r`)
// from staging frame `epoch & 1`. Returns the number of rows written (compact
// mask or fail-closed), or 0 when all rows are unconstrained.
inline int32_t host_apply_compact_masks_f32(
    float*      logits,
    int32_t     vocab_size,
    int32_t     vocab_stride,
    int32_t     sub_m,
    int32_t     row_base,
    const void* arena,
    uint64_t    epoch,
    uint32_t    fail_closed,
    float       neg_inf = -std::numeric_limits<float>::infinity(),
    uint32_t*   out_fail_closed = nullptr) noexcept {
  if (logits == nullptr || arena == nullptr ||
      vocab_size <= 0 || vocab_stride < vocab_size || sub_m <= 0) {
    return 0;
  }

  const NeutrGmHeader* hdr      = arena_header(arena);
  const uint32_t       frame    = static_cast<uint32_t>(epoch & 1ULL);
  const int32_t        max_rows = hdr->max_packed_rows;
  const int32_t        max_cmp  = hdr->max_compact_rows;
  const int32_t        m_words  = hdr->mask_words;
  const int32_t*       row_idx  = arena_row_index(arena, *hdr, frame);
  const uint32_t*      masks    = arena_masks(arena, *hdr, frame);

  int32_t touched_rows = 0;
  for (int32_t r = 0; r < sub_m; ++r) {
    const int32_t global_row = row_base + r;
    float* row_logits = logits + static_cast<size_t>(r) * static_cast<size_t>(vocab_stride);

    int32_t mask_idx = NEUTR_GM_MASK_FAIL_CLOSED;
    if (global_row >= 0 && global_row < max_rows) {
      mask_idx = row_idx[global_row];
    }

    if (fail_closed == 0u && mask_idx == NEUTR_GM_MASK_UNCONSTRAINED) {
      continue;
    }

    ++touched_rows;
    if (fail_closed == 0u && mask_idx <= NEUTR_GM_MASK_SINGLETON_BASE) {
      const int64_t forced_tok = -static_cast<int64_t>(mask_idx) - 3LL;
      if (forced_tok < 0 || forced_tok >= static_cast<int64_t>(vocab_size)) {
        if (out_fail_closed != nullptr) {
          *out_fail_closed |= 1u;
        }
        for (int32_t v = 0; v < vocab_size; ++v) {
          row_logits[v] = neg_inf;
        }
      } else {
        const int32_t keep_v = static_cast<int32_t>(forced_tok);
        for (int32_t v = 0; v < vocab_size; ++v) {
          if (v != keep_v) {
            row_logits[v] = neg_inf;
          }
        }
      }
      continue;
    }

    if (fail_closed != 0u || mask_idx < -1 || mask_idx >= max_cmp) {
      if (out_fail_closed != nullptr) {
        *out_fail_closed |= 1u;
      }
      for (int32_t v = 0; v < vocab_size; ++v) {
        row_logits[v] = neg_inf;
      }
      continue;
    }

    const uint32_t* row_mask =
        masks + static_cast<size_t>(mask_idx) * static_cast<size_t>(m_words);
    for (int32_t v = 0; v < vocab_size; ++v) {
      const int32_t  word_idx = v >> 5;
      const uint32_t bit      = static_cast<uint32_t>(v) & 31u;
      const uint32_t w        = (word_idx < m_words) ? row_mask[word_idx] : 0u;
      if (((w >> bit) & 1u) == 0u) {
        row_logits[v] = neg_inf;
      }
    }
  }
  return touched_rows;
}

// =============================================================================
// 5. GPU Runtime Owner (`MailboxRuntime`) — CUDA & ROCm/HIP
// =============================================================================

#if NEUTR_GM_HAS_GPU

#if NEUTR_GM_IS_HIP
using NeutrGmStream = hipStream_t;
#else
using NeutrGmStream = cudaStream_t;
#endif

struct MailboxRuntime {
  void*         h_base               = nullptr;  // Host ptr to pinned MappedHost arena
  void*         d_base               = nullptr;  // Device alias ptr to MappedHost arena
  NeutrGmLayout layout               = {};
  int32_t       max_slots            = 0;
  uint64_t      timeout_ns           = 0ULL;
  uint64_t      wall_clock_khz       = 100000ULL;
  bool          initialized          = false;

  // Device-resident control & per-slot carryover/state arrays
  uint64_t*     d_cur_epoch          = nullptr;  // [1]
  uint32_t*     d_fail_closed        = nullptr;  // [1]
  uint64_t*     d_slot_commit_seq    = nullptr;  // [max_slots]
  int32_t*      d_slot_emitted_count = nullptr;  // [max_slots]
  int32_t*      d_slot_emitted_toks  = nullptr;  // [max_slots * NEUTR_GM_MAX_COMMIT_TOKS]
  uint8_t*      d_slot_active        = nullptr;  // [max_slots]
  uint64_t*     d_slot_gen           = nullptr;  // [max_slots]

  MailboxRuntime() = default;
  ~MailboxRuntime() { destroy(); }

  MailboxRuntime(const MailboxRuntime&)            = delete;
  MailboxRuntime& operator=(const MailboxRuntime&) = delete;

  inline NeutrGmHeader* host_header() noexcept {
    return h_base ? arena_header(h_base) : nullptr;
  }
  inline const NeutrGmHeader* host_header() const noexcept {
    return h_base ? arena_header(h_base) : nullptr;
  }
  inline NeutrGmHeader* dev_header() noexcept {
    return d_base ? arena_header(d_base) : nullptr;
  }
  inline void* arena_host_ptr() noexcept { return h_base; }
  inline void* arena_dev_ptr() noexcept { return d_base; }
  inline uint32_t total_bytes() const noexcept { return layout.total_bytes; }

  inline bool init(
      int32_t  vocab_size,
      int32_t  max_slots_in,
      int32_t  max_packed_rows  = NEUTR_GM_DEFAULT_MAX_PACKED_ROWS,
      int32_t  max_compact_rows = NEUTR_GM_DEFAULT_MAX_COMPACT_ROWS,
      uint64_t timeout_ms       = NEUTR_GM_DEFAULT_TIMEOUT_MS) noexcept {
    if (vocab_size <= 0 || max_slots_in <= 0 || max_slots_in > (1 << 20)) {
      return false;
    }
    if (max_packed_rows == 0)  max_packed_rows  = NEUTR_GM_DEFAULT_MAX_PACKED_ROWS;
    if (max_compact_rows == 0) max_compact_rows = NEUTR_GM_DEFAULT_MAX_COMPACT_ROWS;

    const NeutrGmLayout lay = compute_layout(vocab_size, max_packed_rows, max_compact_rows);
    if (!lay.valid()) return false;

    uint64_t t_ns = NEUTR_GM_FALLBACK_TIMEOUT_NS;
    if (timeout_ms > 0ULL) {
      t_ns = (timeout_ms <= (UINT64_MAX / 1000000ULL))
                 ? (timeout_ms * 1000000ULL)
                 : UINT64_MAX;
    }

    destroy();

    const size_t slots_sz = static_cast<size_t>(max_slots_in);
    const size_t toks_sz  = slots_sz * static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS);

#if NEUTR_GM_IS_HIP
    if (hipHostMalloc(&h_base, static_cast<size_t>(lay.total_bytes),
                      hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess ||
        h_base == nullptr) {
      destroy();
      return false;
    }
    if (hipHostGetDevicePointer(&d_base, h_base, 0u) != hipSuccess || d_base == nullptr) {
      destroy();
      return false;
    }
    if (!init_header(h_base, lay.vocab_size, lay.max_packed_rows, lay.max_compact_rows, t_ns)) {
      destroy();
      return false;
    }
    auto dev_alloc_zero = [](void** ptr, size_t bytes) -> bool {
      if (hipMalloc(ptr, bytes) != hipSuccess || *ptr == nullptr) return false;
      return hipMemset(*ptr, 0, bytes) == hipSuccess;
    };
#else
    if (cudaHostAlloc(&h_base, static_cast<size_t>(lay.total_bytes),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        h_base == nullptr) {
      destroy();
      return false;
    }
    if (cudaHostGetDevicePointer(&d_base, h_base, 0u) != cudaSuccess || d_base == nullptr) {
      destroy();
      return false;
    }
    if (!init_header(h_base, lay.vocab_size, lay.max_packed_rows, lay.max_compact_rows, t_ns)) {
      destroy();
      return false;
    }
    auto dev_alloc_zero = [](void** ptr, size_t bytes) -> bool {
      if (cudaMalloc(ptr, bytes) != cudaSuccess || *ptr == nullptr) return false;
      return cudaMemset(*ptr, 0, bytes) == cudaSuccess;
    };
#endif

    if (!dev_alloc_zero(reinterpret_cast<void**>(&d_cur_epoch), sizeof(uint64_t)) ||
        !dev_alloc_zero(reinterpret_cast<void**>(&d_fail_closed), sizeof(uint32_t)) ||
        !dev_alloc_zero(reinterpret_cast<void**>(&d_slot_commit_seq), slots_sz * sizeof(uint64_t)) ||
        !dev_alloc_zero(reinterpret_cast<void**>(&d_slot_emitted_count), slots_sz * sizeof(int32_t)) ||
        !dev_alloc_zero(reinterpret_cast<void**>(&d_slot_emitted_toks), toks_sz * sizeof(int32_t)) ||
        !dev_alloc_zero(reinterpret_cast<void**>(&d_slot_active), slots_sz * sizeof(uint8_t)) ||
        !dev_alloc_zero(reinterpret_cast<void**>(&d_slot_gen), slots_sz * sizeof(uint64_t))) {
      destroy();
      return false;
    }

    layout         = lay;
    max_slots      = max_slots_in;
    timeout_ns     = t_ns;
    wall_clock_khz = 100000ULL;
#if NEUTR_GM_IS_HIP
    {
      int dev = 0;
      int khz = 0;
      if (hipGetDevice(&dev) == hipSuccess &&
          hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) == hipSuccess &&
          khz > 0) {
        wall_clock_khz = static_cast<uint64_t>(khz);
      }
    }
#endif
    initialized    = true;
    return true;
  }

  inline void abort_for_teardown() noexcept {
    if (h_base == nullptr) return;
    NeutrGmHeader* hdr = arena_header(h_base);
    host_store_release_u32(&hdr->host_abort, 1u);
  }

  inline void destroy() noexcept {
    abort_for_teardown();
    initialized = false;

#if NEUTR_GM_IS_HIP
    auto dev_free = [](auto*& p) {
      if (p != nullptr) {
        (void)hipFree(p);
        p = nullptr;
      }
    };
    dev_free(d_slot_gen);
    dev_free(d_slot_active);
    dev_free(d_slot_emitted_toks);
    dev_free(d_slot_emitted_count);
    dev_free(d_slot_commit_seq);
    dev_free(d_fail_closed);
    dev_free(d_cur_epoch);
    if (h_base != nullptr) {
      (void)hipHostFree(h_base);
      h_base = nullptr;
    }
#else
    auto dev_free = [](auto*& p) {
      if (p != nullptr) {
        (void)cudaFree(p);
        p = nullptr;
      }
    };
    dev_free(d_slot_gen);
    dev_free(d_slot_active);
    dev_free(d_slot_emitted_toks);
    dev_free(d_slot_emitted_count);
    dev_free(d_slot_commit_seq);
    dev_free(d_fail_closed);
    dev_free(d_cur_epoch);
    if (h_base != nullptr) {
      (void)cudaFreeHost(h_base);
      h_base = nullptr;
    }
#endif
    d_base         = nullptr;
    layout         = {};
    max_slots      = 0;
    timeout_ns     = 0ULL;
    wall_clock_khz = 100000ULL;
  }

  inline bool set_slot_state(
      int32_t       slot_id,
      uint64_t      generation,
      bool          active,
      NeutrGmStream stream = nullptr) noexcept {
    if (!initialized || slot_id < 0 || slot_id >= max_slots) return false;
    const int act_byte = active ? 1 : 0;
#if NEUTR_GM_IS_HIP
    if (hipMemsetAsync(d_slot_active + slot_id, act_byte, sizeof(uint8_t), stream) != hipSuccess) {
      return false;
    }
    if (hipMemcpyAsync(d_slot_gen + slot_id, &generation, sizeof(uint64_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      return false;
    }
#else
    if (cudaMemsetAsync(d_slot_active + slot_id, act_byte, sizeof(uint8_t), stream) != cudaSuccess) {
      return false;
    }
    if (cudaMemcpyAsync(d_slot_gen + slot_id, &generation, sizeof(uint64_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      return false;
    }
#endif
    return true;
  }

  inline bool clear_slot_carryover(
      int32_t       slot_id,
      NeutrGmStream stream = nullptr) noexcept {
    if (!initialized || slot_id < 0 || slot_id >= max_slots) return false;
    const size_t tok_off =
        static_cast<size_t>(slot_id) * static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS);
#if NEUTR_GM_IS_HIP
    if (hipMemsetAsync(d_slot_commit_seq + slot_id, 0, sizeof(uint64_t), stream) != hipSuccess) {
      return false;
    }
    if (hipMemsetAsync(d_slot_emitted_count + slot_id, 0, sizeof(int32_t), stream) != hipSuccess) {
      return false;
    }
    if (hipMemsetAsync(d_slot_emitted_toks + tok_off, 0,
                       static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS) * sizeof(int32_t),
                       stream) != hipSuccess) {
      return false;
    }
#else
    if (cudaMemsetAsync(d_slot_commit_seq + slot_id, 0, sizeof(uint64_t), stream) != cudaSuccess) {
      return false;
    }
    if (cudaMemsetAsync(d_slot_emitted_count + slot_id, 0, sizeof(int32_t), stream) != cudaSuccess) {
      return false;
    }
    if (cudaMemsetAsync(d_slot_emitted_toks + tok_off, 0,
                        static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS) * sizeof(int32_t),
                        stream) != cudaSuccess) {
      return false;
    }
#endif
    return true;
  }

  inline bool move_slot_state(
      int32_t       dst_slot,
      int32_t       src_slot,
      NeutrGmStream stream = nullptr) noexcept {
    if (!initialized ||
        dst_slot < 0 || dst_slot >= max_slots ||
        src_slot < 0 || src_slot >= max_slots) {
      return false;
    }
    if (dst_slot == src_slot) return true;

    const size_t dst_tok_off =
        static_cast<size_t>(dst_slot) * static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS);
    const size_t src_tok_off =
        static_cast<size_t>(src_slot) * static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS);
    const size_t toks_bytes =
        static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS) * sizeof(int32_t);

#if NEUTR_GM_IS_HIP
    if (hipMemcpyAsync(d_slot_active + dst_slot, d_slot_active + src_slot,
                       sizeof(uint8_t), hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_slot_gen + dst_slot, d_slot_gen + src_slot,
                       sizeof(uint64_t), hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_slot_commit_seq + dst_slot, d_slot_commit_seq + src_slot,
                       sizeof(uint64_t), hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_slot_emitted_count + dst_slot, d_slot_emitted_count + src_slot,
                       sizeof(int32_t), hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_slot_emitted_toks + dst_tok_off, d_slot_emitted_toks + src_tok_off,
                       toks_bytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
      return false;
    }
    if (hipMemsetAsync(d_slot_active + src_slot, 0, sizeof(uint8_t), stream) != hipSuccess ||
        hipMemsetAsync(d_slot_gen + src_slot, 0, sizeof(uint64_t), stream) != hipSuccess) {
      return false;
    }
#else
    if (cudaMemcpyAsync(d_slot_active + dst_slot, d_slot_active + src_slot,
                        sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_slot_gen + dst_slot, d_slot_gen + src_slot,
                        sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_slot_commit_seq + dst_slot, d_slot_commit_seq + src_slot,
                        sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_slot_emitted_count + dst_slot, d_slot_emitted_count + src_slot,
                        sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_slot_emitted_toks + dst_tok_off, d_slot_emitted_toks + src_tok_off,
                        toks_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return false;
    }
    if (cudaMemsetAsync(d_slot_active + src_slot, 0, sizeof(uint8_t), stream) != cudaSuccess ||
        cudaMemsetAsync(d_slot_gen + src_slot, 0, sizeof(uint64_t), stream) != cudaSuccess) {
      return false;
    }
#endif
    return clear_slot_carryover(src_slot, stream);
  }

  inline void read_stats(NeutrGmStatsPod* out, int32_t active_slots) const noexcept {
    if (out == nullptr) return;
    if (!initialized || h_base == nullptr) {
      std::memset(out, 0, sizeof(*out));
      return;
    }
    host_read_stats(h_base, active_slots, out);
  }
};

#endif  // NEUTR_GM_HAS_GPU

// =============================================================================
// 6. Zero-Spill Device Kernels (Opt-In per Device TU via DEFINE_KERNELS)
// =============================================================================

#if defined(NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS) && (defined(__CUDACC__) || defined(__HIPCC__))

namespace detail {

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) noexcept {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
  __threadfence_system();
  __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#  else
  (void)ptr;
  (void)val;
#  endif
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) noexcept {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
  const uint64_t v = __hip_atomic_load(
      const_cast<uint64_t*>(ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
  __threadfence_system();
  return v;
#  else
  (void)ptr;
  return 0ULL;
#  endif
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint64_t v = 0ULL;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
#else
  const uint64_t v = *reinterpret_cast<const volatile uint64_t*>(ptr);
  __threadfence_system();
  return v;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) noexcept {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
  const uint32_t v = __hip_atomic_load(
      const_cast<uint32_t*>(ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
  __threadfence_system();
  return v;
#  else
  (void)ptr;
  return 0u;
#  endif
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t v = 0u;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
#else
  const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(ptr);
  __threadfence_system();
  return v;
#endif
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) noexcept {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
  __threadfence_system();
  __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#  else
  (void)ptr;
  (void)val;
#  endif
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint64_t dev_wall_ticks() noexcept {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
  return static_cast<uint64_t>(wall_clock64());
#  else
  return 0ULL;
#  endif
#elif defined(__CUDA_ARCH__)
  uint64_t t = 0ULL;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t dev_elapsed_ns(
    uint64_t t0, uint64_t t1, uint64_t hip_wall_clock_khz) noexcept {
  const uint64_t dt_ticks = (t1 >= t0) ? (t1 - t0) : 0ULL;
#if NEUTR_GM_IS_HIP
  const uint64_t khz = (hip_wall_clock_khz != 0ULL) ? hip_wall_clock_khz : 100000ULL;
  return (dt_ticks * 1000000ULL) / khz;
#else
  (void)hip_wall_clock_khz;
  return dt_ticks;
#endif
}

__device__ __forceinline__ void dev_poll_backoff() noexcept {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_s_sleep(2);
#  endif
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  __nanosleep(64u);
#endif
}

}  // namespace detail

// 1. Publish a single-slot request (lane 0) and release `hdr->req_epoch`.
//    Supports optional `d_dynamic_row_count` (for adaptive speculative K),
//    optional `d_tree_parent` (when `is_tree != 0`), and optional
//    `d_slot_id_opt` (device-resident slot ID for slot-independent graphs).
__global__ __launch_bounds__(64, 1)
void k_neutr_grammar_publish_single(
    void* __restrict__           d_arena,
    uint64_t* __restrict__       d_cur_epoch,
    const uint64_t* __restrict__ d_slot_commit_seq,
    const int32_t* __restrict__  d_slot_emitted_count,
    const int32_t* __restrict__  d_slot_emitted_toks,
    const uint8_t* __restrict__  d_slot_active,
    const uint64_t* __restrict__ d_slot_gen,
    int32_t                      slot_id,
    uint64_t                     generation,
    const int32_t* __restrict__  d_verify_toks,
    int32_t                      static_row_count,
    const int32_t* __restrict__  d_dynamic_row_count,
    const int8_t* __restrict__   d_tree_parent,
    int32_t                      is_tree,
    const int32_t* __restrict__  d_slot_id_opt = nullptr) {
  if (d_arena == nullptr || d_cur_epoch == nullptr) return;

  const int32_t  eff_slot = resolve_effective_slot(slot_id, d_slot_id_opt);
  const int32_t  tid      = static_cast<int32_t>(threadIdx.x);
  NeutrGmHeader* hdr      = reinterpret_cast<NeutrGmHeader*>(d_arena);
  NeutrGmLaneReq* lane    = reinterpret_cast<NeutrGmLaneReq*>(
      static_cast<uint8_t*>(d_arena) + hdr->lanes_offset);

  int32_t rc = (d_dynamic_row_count != nullptr) ? d_dynamic_row_count[0] : static_row_count;
  if (rc < 0) rc = 0;
  if (rc > NEUTR_GM_MAX_PROPOSED_TOKS) rc = NEUTR_GM_MAX_PROPOSED_TOKS;
  const int32_t max_rows = hdr->max_packed_rows;
  if (rc > max_rows) rc = max_rows;

  int32_t ec = (d_slot_emitted_count != nullptr && eff_slot >= 0) ? d_slot_emitted_count[eff_slot] : 0;
  if (ec < 0) ec = 0;
  if (ec > NEUTR_GM_MAX_COMMIT_TOKS) ec = NEUTR_GM_MAX_COMMIT_TOKS;

  if (tid < NEUTR_GM_MAX_PROPOSED_TOKS) {
    lane->verify_toks[tid] =
        (tid < rc && d_verify_toks != nullptr) ? d_verify_toks[tid] : 0;
    if (tid < rc) {
      lane->tree_parent[tid] = (is_tree != 0 && d_tree_parent != nullptr)
                                   ? d_tree_parent[tid]
                                   : static_cast<int8_t>(tid - 1);
    } else {
      lane->tree_parent[tid] = static_cast<int8_t>(-1);
    }
  }
  if (tid < NEUTR_GM_MAX_COMMIT_TOKS) {
    lane->emitted[tid] = (tid < ec && d_slot_emitted_toks != nullptr && eff_slot >= 0)
                             ? d_slot_emitted_toks[static_cast<size_t>(eff_slot) *
                                                       static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS) +
                                                   static_cast<size_t>(tid)]
                             : 0;
  }

  if (tid == 0) {
    const bool is_active =
        (d_slot_active == nullptr) || (eff_slot >= 0 && d_slot_active[eff_slot] != 0u);
    uint32_t flags = is_active ? NEUTR_GM_LANE_CONSTRAINED : 0u;
    if (is_tree != 0) flags |= NEUTR_GM_LANE_IS_TREE;

    const uint64_t eff_gen =
        (generation != 0ULL)
            ? generation
            : ((d_slot_gen != nullptr && eff_slot >= 0) ? d_slot_gen[eff_slot] : 0ULL);

    lane->slot_id       = eff_slot;
    lane->lane_flags    = flags;
    lane->generation    = eff_gen;
    lane->row_offset    = 0;
    lane->row_count     = rc;
    lane->commit_seq    = (d_slot_commit_seq != nullptr && eff_slot >= 0)
                              ? d_slot_commit_seq[eff_slot]
                              : 0ULL;
    lane->emitted_count = ec;
    lane->pad0          = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
      lane->pad1[i] = 0u;
    }

    hdr->lane_count  = 1;
    hdr->packed_rows = rc;
  }

  __syncthreads();

  if (tid == 0) {
    const uint64_t next_epoch = d_cur_epoch[0] + 1ULL;
    d_cur_epoch[0] = next_epoch;
    __threadfence_system();
    detail::st_release_sys_u64(&hdr->req_epoch, next_epoch);
  }
}

// 2. Populate per-lane requests for a batch of `lane_count` slots (grid B x 64).
//    Must be followed by `k_neutr_grammar_publish_release` on the same stream.
__global__ __launch_bounds__(64, 1)
void k_neutr_grammar_publish_batch(
    void* __restrict__           d_arena,
    int32_t                      lane_count,
    const int32_t* __restrict__  d_slot_ids,
    const uint8_t* __restrict__  d_slot_active,
    const uint64_t* __restrict__ d_slot_gen,
    const int32_t* __restrict__  d_row_offsets,
    const int32_t* __restrict__  d_row_counts,
    const int32_t* __restrict__  d_verify_toks_packed,
    const int8_t* __restrict__   d_tree_parent_packed,
    const uint32_t* __restrict__ d_lane_is_tree,
    const uint64_t* __restrict__ d_slot_commit_seq,
    const int32_t* __restrict__  d_slot_emitted_count,
    const int32_t* __restrict__  d_slot_emitted_toks) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (d_arena == nullptr || d_slot_ids == nullptr ||
      b >= lane_count || b >= NEUTR_GM_MAX_LANES) {
    return;
  }

  const int32_t        tid  = static_cast<int32_t>(threadIdx.x);
  const NeutrGmHeader* hdr  = reinterpret_cast<const NeutrGmHeader*>(d_arena);
  NeutrGmLaneReq*      lane = reinterpret_cast<NeutrGmLaneReq*>(
                                  static_cast<uint8_t*>(d_arena) + hdr->lanes_offset) +
                              b;

  const int32_t slot_id = d_slot_ids[b];
  int32_t roff = 0;
  int32_t rc   = 0;
  resolve_batch_lane_rows(b, d_row_offsets, d_row_counts, roff, rc);

  const bool is_tree = (d_lane_is_tree != nullptr && d_lane_is_tree[b] != 0u);
  int32_t ec = (d_slot_emitted_count != nullptr && slot_id >= 0) ? d_slot_emitted_count[slot_id] : 0;
  if (ec < 0) ec = 0;
  if (ec > NEUTR_GM_MAX_COMMIT_TOKS) ec = NEUTR_GM_MAX_COMMIT_TOKS;

  if (tid < NEUTR_GM_MAX_PROPOSED_TOKS) {
    lane->verify_toks[tid] = (tid < rc && d_verify_toks_packed != nullptr && roff >= 0)
                                 ? d_verify_toks_packed[roff + tid]
                                 : 0;
    if (tid < rc) {
      lane->tree_parent[tid] = (is_tree && d_tree_parent_packed != nullptr && roff >= 0)
                                   ? d_tree_parent_packed[roff + tid]
                                   : static_cast<int8_t>(tid - 1);
    } else {
      lane->tree_parent[tid] = static_cast<int8_t>(-1);
    }
  }
  if (tid < NEUTR_GM_MAX_COMMIT_TOKS) {
    lane->emitted[tid] = (tid < ec && d_slot_emitted_toks != nullptr && slot_id >= 0)
                             ? d_slot_emitted_toks[static_cast<size_t>(slot_id) *
                                                       static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS) +
                                                   static_cast<size_t>(tid)]
                             : 0;
  }

  if (tid == 0) {
    const bool is_active =
        (d_slot_active != nullptr && slot_id >= 0 && d_slot_active[slot_id] != 0u);
    uint32_t flags = is_active ? NEUTR_GM_LANE_CONSTRAINED : 0u;
    if (is_tree) flags |= NEUTR_GM_LANE_IS_TREE;

    lane->slot_id       = slot_id;
    lane->lane_flags    = flags;
    lane->generation    = (d_slot_gen != nullptr && slot_id >= 0) ? d_slot_gen[slot_id] : 0ULL;
    lane->row_offset    = roff;
    lane->row_count     = rc;
    lane->commit_seq    = (d_slot_commit_seq != nullptr && slot_id >= 0)
                              ? d_slot_commit_seq[slot_id]
                              : 0ULL;
    lane->emitted_count = ec;
    lane->pad0          = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
      lane->pad1[i] = 0u;
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
  }
}

// 3. Publish batch header counts and release `hdr->req_epoch` (1 block x 32).
__global__ __launch_bounds__(32, 1)
void k_neutr_grammar_publish_release(
    void* __restrict__          d_arena,
    uint64_t* __restrict__      d_cur_epoch,
    int32_t                     lane_count,
    int32_t                     static_packed_rows,
    const int32_t* __restrict__ d_dynamic_packed_rows) {
  if (threadIdx.x != 0 || d_arena == nullptr || d_cur_epoch == nullptr) return;

  NeutrGmHeader* hdr = reinterpret_cast<NeutrGmHeader*>(d_arena);
  int32_t lc = lane_count;
  if (lc < 0) lc = 0;
  if (lc > NEUTR_GM_MAX_LANES) lc = NEUTR_GM_MAX_LANES;

  int32_t pr = (d_dynamic_packed_rows != nullptr) ? d_dynamic_packed_rows[0] : static_packed_rows;
  if (pr < 0) pr = 0;
  if (pr > hdr->max_packed_rows) pr = hdr->max_packed_rows;

  hdr->lane_count  = lc;
  hdr->packed_rows = pr;

  const uint64_t next_epoch = d_cur_epoch[0] + 1ULL;
  d_cur_epoch[0] = next_epoch;
  __threadfence_system();
  detail::st_release_sys_u64(&hdr->req_epoch, next_epoch);
}

// 4. Wait for host worker completion of `d_cur_epoch[0]` with watchdog & abort
//    detection (1 block x 32). Latches `d_fail_closed[0]` and optionally sets
//    `*d_force_stop = 1` so GPU conditional WHILE loops exit cleanly on fault.
__global__ __launch_bounds__(32, 1)
void k_neutr_grammar_wait_ready(
    void* __restrict__           d_arena,
    const uint64_t* __restrict__ d_cur_epoch,
    uint32_t* __restrict__       d_fail_closed,
    int32_t* __restrict__        d_force_stop,
    uint64_t                     hip_wall_clock_khz = 100000ULL) {
  if (threadIdx.x != 0 || d_arena == nullptr ||
      d_cur_epoch == nullptr || d_fail_closed == nullptr) {
    return;
  }

  NeutrGmHeader* hdr      = reinterpret_cast<NeutrGmHeader*>(d_arena);
  const uint64_t expected = d_cur_epoch[0];
  const uint64_t t_budget =
      (hdr->timeout_ns > 0ULL) ? hdr->timeout_ns : NEUTR_GM_FALLBACK_TIMEOUT_NS;

  uint64_t resp    = detail::ld_acquire_sys_u64(&hdr->resp_epoch);
  uint32_t aborted = detail::ld_acquire_sys_u32(&hdr->host_abort);

  // Fast path: host worker finished before GPU reached wait point.
  if (resp >= expected && aborted == 0u) {
    hdr->gpu_wait_hits += 1ULL;
    const uint32_t status = detail::ld_acquire_sys_u32(&hdr->resp_status);
    const uint32_t fc     = (status != static_cast<uint32_t>(NEUTR_GM_STATUS_OK)) ? 1u : 0u;
    d_fail_closed[0]          = fc;
    hdr->gpu_last_fail_closed = fc;
    if (fc != 0u && d_force_stop != nullptr) {
      d_force_stop[0] = 1;
    }
    __threadfence_system();
    return;
  }

  bool     timed_out  = false;
  bool     did_stall  = false;
  uint64_t waited_ns  = 0ULL;
  uint64_t spin_iters = 0ULL;

  if (aborted == 0u) {
    did_stall = true;
    const uint64_t t0 = detail::dev_wall_ticks();
    while (resp < expected) {
      detail::dev_poll_backoff();
      resp = detail::ld_acquire_sys_u64(&hdr->resp_epoch);
      if (resp >= expected) break;
      aborted = detail::ld_acquire_sys_u32(&hdr->host_abort);
      if (aborted != 0u) break;
      const uint64_t now = detail::dev_wall_ticks();
      waited_ns = detail::dev_elapsed_ns(t0, now, hip_wall_clock_khz);
      ++spin_iters;
      if (waited_ns >= t_budget || spin_iters >= 100000000ULL) {
        timed_out = true;
        break;
      }
    }
    if (!timed_out) {
      const uint64_t t1 = detail::dev_wall_ticks();
      const uint64_t elapsed = detail::dev_elapsed_ns(t0, t1, hip_wall_clock_khz);
      waited_ns = (elapsed >= waited_ns) ? elapsed : waited_ns;
    }
  }

  if (did_stall) {
    hdr->gpu_wait_stalls   += 1ULL;
    hdr->gpu_wait_ns_total += waited_ns;
  }
  if (timed_out) {
    hdr->gpu_timeouts += 1ULL;
  }

  const uint32_t status =
      (!timed_out && aborted == 0u)
          ? detail::ld_acquire_sys_u32(&hdr->resp_status)
          : static_cast<uint32_t>(NEUTR_GM_STATUS_ERR_ABORT);
  const uint32_t fc =
      (timed_out || aborted != 0u || status != static_cast<uint32_t>(NEUTR_GM_STATUS_OK)) ? 1u : 0u;

  d_fail_closed[0]          = fc;
  hdr->gpu_last_fail_closed = fc;
  if (fc != 0u && d_force_stop != nullptr) {
    d_force_stop[0] = 1;
  }
  __threadfence_system();
}

// 5. Apply compact bitmasks in-place to FP32 logits (grid dim3((V+255)/256, sub_M)).
//    Supports chunked LM-head passes via `row_base` (`global_row = row_base + blockIdx.y`).
//    Thread 0 reads uncached MappedHost header metadata once per CTA into shared
//    memory, and lanes 0..7 coalesce the 8 mask words for the 256-vocab tile
//    into shared memory (one 32-byte PCIe transaction per CTA).
//    Per-lane fail-closed (`-2` or out-of-range mask/row) atomically latches
//    `d_fail_closed[0]`, `hdr->gpu_last_fail_closed`, and optional `*d_force_stop`.
__global__ __launch_bounds__(256, 1)
void k_neutr_grammar_apply_compact_masks_f32(
    float* __restrict__          logits,
    int32_t                      vocab_size,
    int32_t                      vocab_stride,
    int32_t                      row_base,
    void* __restrict__           d_arena,
    const uint64_t* __restrict__ d_cur_epoch,
    uint32_t* __restrict__       d_fail_closed,
    float                        neg_inf,
    int32_t* __restrict__        d_force_stop = nullptr) {
  if (logits == nullptr || d_arena == nullptr || d_cur_epoch == nullptr || vocab_size <= 0) {
    return;
  }
  const int32_t cta_v0 = static_cast<int32_t>(blockIdx.x) * 256;
  if (cta_v0 >= vocab_size) return;

  __shared__ uint32_t s_frame;
  __shared__ uint32_t s_fc;
  __shared__ int32_t  s_mask_idx;
  __shared__ int32_t  s_max_compact_rows;
  __shared__ int32_t  s_mask_words;
  __shared__ uint32_t s_masks_offset;
  __shared__ uint32_t s_mask_tile[8];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  NeutrGmHeader* hdr = reinterpret_cast<NeutrGmHeader*>(d_arena);

  if (tid == 0u) {
    const uint32_t frame      = static_cast<uint32_t>(d_cur_epoch[0] & 1ULL);
    const uint32_t fc         = (d_fail_closed != nullptr) ? d_fail_closed[0] : 0u;
    const int32_t  max_rows   = hdr->max_packed_rows;
    const int32_t  global_row = row_base + static_cast<int32_t>(blockIdx.y);

    int32_t mask_idx = NEUTR_GM_MASK_FAIL_CLOSED;
    if (global_row >= 0 && global_row < max_rows) {
      const int32_t* row_index_base = reinterpret_cast<const int32_t*>(
          static_cast<const uint8_t*>(d_arena) + hdr->row_index_offset);
      mask_idx = row_index_base[static_cast<size_t>(frame) * static_cast<size_t>(max_rows) +
                                static_cast<size_t>(global_row)];
    }

    s_frame    = frame;
    s_fc       = fc;
    s_mask_idx = mask_idx;
    if (!(fc == 0u &&
          (mask_idx == NEUTR_GM_MASK_UNCONSTRAINED ||
           mask_idx <= NEUTR_GM_MASK_SINGLETON_BASE))) {
      s_max_compact_rows = hdr->max_compact_rows;
      s_mask_words       = hdr->mask_words;
      s_masks_offset     = hdr->masks_offset;
    }
  }
  __syncthreads();

  const uint32_t fc       = s_fc;
  const int32_t  mask_idx = s_mask_idx;

  // Unconstrained fast path: CTA-uniform early exit with zero logits traffic.
  if (fc == 0u && mask_idx == NEUTR_GM_MASK_UNCONSTRAINED) return;

  const int32_t v = cta_v0 + static_cast<int32_t>(tid);

  // Zero-byte Hyper-Grammar singleton sentinel: row_idx = -(3 + forced_tok_id).
  // Leaves logits[row, forced_tok] untouched and masks all v != forced_tok with
  // zero bitmask DMA reads; out-of-range forced_tok fails closed identically to -2.
  if (fc == 0u && mask_idx <= NEUTR_GM_MASK_SINGLETON_BASE) {
    const int64_t forced_tok = -static_cast<int64_t>(mask_idx) - 3LL;
    if (forced_tok < 0 || forced_tok >= static_cast<int64_t>(vocab_size)) {
      if (blockIdx.x == 0u && tid == 0u) {
        if (d_fail_closed != nullptr) {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
          (void)__hip_atomic_fetch_or(
              d_fail_closed, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#  endif
#else
          (void)atomicOr(d_fail_closed, 1u);
#endif
        }
        detail::st_release_sys_u32(&hdr->gpu_last_fail_closed, 1u);
        if (d_force_stop != nullptr) {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
          __hip_atomic_store(d_force_stop, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#  endif
#else
          (void)atomicExch(reinterpret_cast<int*>(d_force_stop), 1);
#endif
        }
      }
      if (v < vocab_size) {
        logits[static_cast<size_t>(blockIdx.y) * static_cast<size_t>(vocab_stride) +
               static_cast<size_t>(v)] = neg_inf;
      }
      return;
    }
    if (v < vocab_size && v != static_cast<int32_t>(forced_tok)) {
      logits[static_cast<size_t>(blockIdx.y) * static_cast<size_t>(vocab_stride) +
             static_cast<size_t>(v)] = neg_inf;
    }
    return;
  }

  const int32_t max_compact_rows = s_max_compact_rows;
  if (fc != 0u || mask_idx < -1 || mask_idx >= max_compact_rows) {
    if (blockIdx.x == 0u && tid == 0u) {
      if (d_fail_closed != nullptr) {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
        (void)__hip_atomic_fetch_or(
            d_fail_closed, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#  endif
#else
        (void)atomicOr(d_fail_closed, 1u);
#endif
      }
      detail::st_release_sys_u32(&hdr->gpu_last_fail_closed, 1u);
      if (d_force_stop != nullptr) {
#if NEUTR_GM_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
        __hip_atomic_store(d_force_stop, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#  endif
#else
        (void)atomicExch(reinterpret_cast<int*>(d_force_stop), 1);
#endif
      }
    }
    if (v < vocab_size) {
      logits[static_cast<size_t>(blockIdx.y) * static_cast<size_t>(vocab_stride) +
             static_cast<size_t>(v)] = neg_inf;
    }
    return;
  }

  if (tid < 8u) {
    const int32_t word_idx   = (cta_v0 >> 5) + static_cast<int32_t>(tid);
    const int32_t mask_words = s_mask_words;
    uint32_t w = 0u;
    if (word_idx < mask_words) {
      const uint32_t* masks_base = reinterpret_cast<const uint32_t*>(
          static_cast<const uint8_t*>(d_arena) + s_masks_offset);
      const size_t mask_row =
          static_cast<size_t>(s_frame) * static_cast<size_t>(max_compact_rows) +
          static_cast<size_t>(mask_idx);
      w = masks_base[mask_row * static_cast<size_t>(mask_words) + static_cast<size_t>(word_idx)];
    }
    s_mask_tile[tid] = w;
  }
  __syncthreads();

  if (v < vocab_size) {
    const uint32_t w    = s_mask_tile[tid >> 5];
    const uint32_t lane = tid & 31u;
    if (((w >> lane) & 1u) == 0u) {
      logits[static_cast<size_t>(blockIdx.y) * static_cast<size_t>(vocab_stride) +
             static_cast<size_t>(v)] = neg_inf;
    }
  }
}

// 6. Record committed tokens for a single slot into device carryover (1 block x 64).
//    Supports optional `d_slot_id_opt` for slot-independent graphs.
__global__ __launch_bounds__(64, 1)
void k_neutr_grammar_record_commit_single(
    const uint64_t* __restrict__ d_cur_epoch,
    int32_t                      slot_id,
    const int32_t* __restrict__  d_n_emitted,
    const int32_t* __restrict__  d_emitted_toks,
    uint64_t* __restrict__       d_slot_commit_seq,
    int32_t* __restrict__        d_slot_emitted_count,
    int32_t* __restrict__        d_slot_emitted_toks,
    int32_t                      static_n_emitted = 0,
    const uint32_t* __restrict__ d_fail_closed = nullptr,
    const int32_t* __restrict__  d_slot_id_opt = nullptr) {
  if (d_fail_closed != nullptr && d_fail_closed[0] != 0u) return;
  const int32_t eff_slot = resolve_effective_slot(slot_id, d_slot_id_opt);
  if (eff_slot < 0 || d_cur_epoch == nullptr ||
      d_slot_commit_seq == nullptr || d_slot_emitted_count == nullptr ||
      d_slot_emitted_toks == nullptr) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t n = (d_n_emitted != nullptr) ? d_n_emitted[0] : static_n_emitted;
  if (n < 0) n = 0;
  if (n > NEUTR_GM_MAX_COMMIT_TOKS) n = NEUTR_GM_MAX_COMMIT_TOKS;

  if (tid < NEUTR_GM_MAX_COMMIT_TOKS) {
    const size_t dst =
        static_cast<size_t>(eff_slot) * static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS) +
        static_cast<size_t>(tid);
    d_slot_emitted_toks[dst] =
        (tid < n && d_emitted_toks != nullptr) ? d_emitted_toks[tid] : 0;
  }
  if (tid == 0) {
    d_slot_commit_seq[eff_slot]    = d_cur_epoch[0];
    d_slot_emitted_count[eff_slot] = n;
  }
}

// 7. Record committed burst tokens per batch lane into per-slot carryover (grid B x 64).
__global__ __launch_bounds__(64, 1)
void k_neutr_grammar_record_commit_batch(
    const uint64_t* __restrict__ d_cur_epoch,
    int32_t                      lane_count,
    const int32_t* __restrict__  d_slot_ids,
    const int32_t* __restrict__  d_n_emitted_per_lane,
    const int32_t* __restrict__  d_emitted_toks_base,
    int32_t                      emitted_stride,
    uint64_t* __restrict__       d_slot_commit_seq,
    int32_t* __restrict__        d_slot_emitted_count,
    int32_t* __restrict__        d_slot_emitted_toks,
    int32_t                      static_n_emitted = 0,
    const uint32_t* __restrict__ d_fail_closed = nullptr) {
  if (d_fail_closed != nullptr && d_fail_closed[0] != 0u) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= lane_count || b >= NEUTR_GM_MAX_LANES ||
      d_cur_epoch == nullptr || d_slot_ids == nullptr ||
      d_slot_commit_seq == nullptr || d_slot_emitted_count == nullptr ||
      d_slot_emitted_toks == nullptr) {
    return;
  }

  const int32_t slot_id = d_slot_ids[b];
  if (slot_id < 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t n = (d_n_emitted_per_lane != nullptr) ? d_n_emitted_per_lane[b] : static_n_emitted;
  if (n < 0) n = 0;
  if (n > NEUTR_GM_MAX_COMMIT_TOKS) n = NEUTR_GM_MAX_COMMIT_TOKS;
  if (emitted_stride <= 0) {
    n = 0;
  } else if (n > emitted_stride) {
    n = emitted_stride;
  }

  const int32_t* src =
      (d_emitted_toks_base != nullptr && emitted_stride > 0)
          ? (d_emitted_toks_base + static_cast<size_t>(b) * static_cast<size_t>(emitted_stride))
          : nullptr;

  if (tid < NEUTR_GM_MAX_COMMIT_TOKS) {
    const size_t dst =
        static_cast<size_t>(slot_id) * static_cast<size_t>(NEUTR_GM_MAX_COMMIT_TOKS) +
        static_cast<size_t>(tid);
    d_slot_emitted_toks[dst] = (tid < n && src != nullptr) ? src[tid] : 0;
  }
  if (tid == 0) {
    d_slot_commit_seq[slot_id]    = d_cur_epoch[0];
    d_slot_emitted_count[slot_id] = n;
  }
}

#endif  // defined(NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS) && (defined(__CUDACC__) || defined(__HIPCC__))

}  // namespace neutr_grammar

#undef NEUTR_GM_HD
#undef NEUTR_GM_HAS_GPU
#undef NEUTR_GM_IS_HIP
