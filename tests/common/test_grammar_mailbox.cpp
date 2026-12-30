// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_grammar_mailbox.cpp — Host C++20 Unit Tests for neutr_grammar_mailbox.cuh
//
// Validates:
//   1. Exact POD struct sizes (192 / 640 / 64), 64B alignment, and field offsets
//   2. Contiguous 64B-aligned arena layout across edge vocabularies & overflow
//   3. Double-buffered staging frame isolation (`epoch & 1`)
//   4. Chunked `row_base` compact-mask application with padded `vocab_stride`
//   5. Unconstrained (`-1`) zero-touch skip preserving raw IEEE-754 bit patterns
//   6. Fail-closed paths (`-2`, negative, out-of-range mask/row, timeout/abort latch)
//   7. Commit carryover idempotency, generation reset, and tree-parent branching
//   8. Concurrent producer/consumer atomic stress test across 1,000 frames
// =============================================================================

#include "neutr_grammar_mailbox.cuh"

#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <thread>
#include <vector>

namespace {

#define TEST_CHECK(expr)                                                          \
  do {                                                                            \
    if (!(expr)) {                                                                \
      std::fprintf(stderr, "TEST_CHECK FAILED at %s:%d: %s\n",                    \
                   __FILE__, __LINE__, #expr);                                    \
      std::fflush(stderr);                                                        \
      std::_Exit(1);                                                              \
    }                                                                             \
  } while (0)

struct AlignedArena {
  void*  ptr  = nullptr;
  size_t size = 0;

  explicit AlignedArena(size_t bytes) : size(bytes) {
    if (bytes > 0) {
      ptr = ::operator new(bytes, std::align_val_t{64});
      std::memset(ptr, 0, bytes);
    }
  }
  ~AlignedArena() {
    if (ptr != nullptr) {
      ::operator delete(ptr, std::align_val_t{64});
      ptr = nullptr;
    }
  }
  AlignedArena(const AlignedArena&)            = delete;
  AlignedArena& operator=(const AlignedArena&) = delete;
};

static uint32_t float_bits(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

static float bits_float(uint32_t u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static void set_mask_bit(uint32_t* row_mask, int32_t tok) noexcept {
  row_mask[tok >> 5] |= (1u << (static_cast<uint32_t>(tok) & 31u));
}

// =============================================================================
// 1. Compile-Time Wire Contract Verification
// =============================================================================

using namespace neutr_grammar;

static_assert(NEUTR_GM_MAGIC == 0x4E474D31u, "NEUTR_GM_MAGIC must be NGM1");
static_assert(NEUTR_GM_VERSION == 1u, "NEUTR_GM_VERSION must be 1");
static_assert(NEUTR_GM_MAX_LANES == 32, "NEUTR_GM_MAX_LANES must be 32");
static_assert(NEUTR_GM_MAX_COMMIT_TOKS == 64, "NEUTR_GM_MAX_COMMIT_TOKS must be 64");
static_assert(NEUTR_GM_MAX_PROPOSED_TOKS == 64, "NEUTR_GM_MAX_PROPOSED_TOKS must be 64");
static_assert(NEUTR_GM_STAGING_FRAMES == 2, "NEUTR_GM_STAGING_FRAMES must be 2");
static_assert(NEUTR_GM_DEFAULT_MAX_PACKED_ROWS == 512, "default packed rows");
static_assert(NEUTR_GM_DEFAULT_MAX_COMPACT_ROWS == 128, "default compact rows");
static_assert(NEUTR_GM_LANE_CONSTRAINED == 1u, "constrained bit");
static_assert(NEUTR_GM_LANE_IS_TREE == 2u, "tree bit");
static_assert(NEUTR_GM_MASK_UNCONSTRAINED == -1, "unconstrained sentinel");
static_assert(NEUTR_GM_MASK_FAIL_CLOSED == -2, "fail-closed sentinel");
static_assert(NEUTR_GM_DEFAULT_TIMEOUT_MS == 500ULL, "default timeout 500ms");
static_assert(NEUTR_GM_FALLBACK_TIMEOUT_NS == 500000000ULL, "fallback timeout 500ms");
static_assert(NEUTR_GM_STATUS_OK == 0u, "status ok");
static_assert(NEUTR_GM_STATUS_ERR_MALFORM == 1u, "status malform");
static_assert(NEUTR_GM_STATUS_ERR_ABORT == 2u, "status abort");

static_assert(sizeof(NeutrGmHeader) == 192, "Header size 192B");
static_assert(alignof(NeutrGmHeader) == 64, "Header align 64B");
static_assert(offsetof(NeutrGmHeader, req_epoch) == 32, "Header.req_epoch offset");
static_assert(offsetof(NeutrGmHeader, resp_epoch) == 64, "Header.resp_epoch offset");
static_assert(offsetof(NeutrGmHeader, gpu_wait_ns_total) == 128, "Header.gpu_wait_ns_total offset");

static_assert(sizeof(NeutrGmLaneReq) == 640, "LaneReq size 640B");
static_assert(alignof(NeutrGmLaneReq) == 64, "LaneReq align 64B");
static_assert(offsetof(NeutrGmLaneReq, tree_parent) == 40, "LaneReq.tree_parent offset");
static_assert(offsetof(NeutrGmLaneReq, emitted) == 128, "LaneReq.emitted offset");
static_assert(offsetof(NeutrGmLaneReq, verify_toks) == 384, "LaneReq.verify_toks offset");

static_assert(sizeof(NeutrGmStatsPod) == 64, "StatsPod size 64B");
static_assert(offsetof(NeutrGmStatsPod, req_epoch) == 16, "StatsPod.req_epoch offset");
static_assert(offsetof(NeutrGmStatsPod, gpu_wait_ns_total) == 56, "StatsPod.gpu_wait_ns_total offset");

// =============================================================================
// 2. Layout Alignment & Header Initialization Tests
// =============================================================================

static void test_layout_and_init() {
  // Invalid inputs must fail cleanly.
  TEST_CHECK(!compute_layout(0, 512, 128).valid());
  TEST_CHECK(!compute_layout(-1, 512, 128).valid());
  TEST_CHECK(!compute_layout(1024, 0, 128).valid());
  TEST_CHECK(!compute_layout(1024, -4, 128).valid());
  TEST_CHECK(!compute_layout(1024, 512, 0).valid());
  TEST_CHECK(!compute_layout(1024, 512, -1).valid());
  // Overflow past 32-bit arena byte offset limit must fail cleanly.
  TEST_CHECK(!compute_layout(1 << 28, 512, 1024).valid());

  // Check exact 64B alignment across edge vocabularies.
  const int32_t vocabs[] = {1, 31, 32, 33, 63, 64, 65, 100, 202048, 248320};
  for (int32_t v : vocabs) {
    const NeutrGmLayout lay = compute_layout(v, 512, 128);
    TEST_CHECK(lay.valid());
    TEST_CHECK(lay.vocab_size == v);
    TEST_CHECK(lay.mask_words == ((v + 31) / 32));
    TEST_CHECK(lay.lanes_offset == 192u);
    TEST_CHECK(lay.row_index_offset == 20672u);  // 192 + 32 * 640
    TEST_CHECK((lay.lanes_offset & 63u) == 0u);
    TEST_CHECK((lay.row_index_offset & 63u) == 0u);
    TEST_CHECK((lay.masks_offset & 63u) == 0u);
    TEST_CHECK((lay.total_bytes & 63u) == 0u);
    TEST_CHECK(lay.masks_offset == align64(20672ULL + 2ULL * 512ULL * 4ULL));
    TEST_CHECK(lay.total_bytes ==
               align64(static_cast<uint64_t>(lay.masks_offset) +
                       2ULL * 128ULL * static_cast<uint64_t>(lay.mask_words) * 4ULL));
  }

  // Non-multiple-of-16 max_packed_rows tests row_index_offset -> masks_offset 64B padding.
  const NeutrGmLayout odd_lay = compute_layout(100, 17, 5);
  TEST_CHECK(odd_lay.valid());
  TEST_CHECK(odd_lay.mask_words == 4);
  TEST_CHECK((odd_lay.masks_offset & 63u) == 0u);
  TEST_CHECK(odd_lay.masks_offset == align64(20672ULL + 2ULL * 17ULL * 4ULL));
  TEST_CHECK((odd_lay.total_bytes & 63u) == 0u);

  // init_header validation.
  TEST_CHECK(!init_header(nullptr, 100, 16, 8, 50000000ULL));
  AlignedArena arena(odd_lay.total_bytes);
  TEST_CHECK(init_header(arena.ptr, 100, 17, 5, 123456789ULL));

  const NeutrGmHeader* hdr = arena_header(arena.ptr);
  TEST_CHECK(hdr->magic == NEUTR_GM_MAGIC);
  TEST_CHECK(hdr->version == NEUTR_GM_VERSION);
  TEST_CHECK(hdr->vocab_size == 100);
  TEST_CHECK(hdr->mask_words == 4);
  TEST_CHECK(hdr->max_packed_rows == 17);
  TEST_CHECK(hdr->max_compact_rows == 5);
  TEST_CHECK(hdr->lane_count == 0);
  TEST_CHECK(hdr->packed_rows == 0);
  TEST_CHECK(hdr->req_epoch == 0ULL);
  TEST_CHECK(hdr->timeout_ns == 123456789ULL);
  TEST_CHECK(hdr->lanes_offset == odd_lay.lanes_offset);
  TEST_CHECK(hdr->row_index_offset == odd_lay.row_index_offset);
  TEST_CHECK(hdr->masks_offset == odd_lay.masks_offset);
  TEST_CHECK(hdr->total_bytes == odd_lay.total_bytes);
  TEST_CHECK(hdr->resp_epoch == 0ULL);
  TEST_CHECK(hdr->resp_status == NEUTR_GM_STATUS_OK);
  TEST_CHECK(hdr->host_abort == 0u);
  TEST_CHECK(hdr->gpu_last_fail_closed == 0u);

  // Both staging frames must start initialized to NEUTR_GM_MASK_FAIL_CLOSED (-2).
  for (uint32_t f = 0u; f < 2u; ++f) {
    const int32_t* ri = arena_row_index(arena.ptr, *hdr, f);
    for (int32_t r = 0; r < 17; ++r) {
      TEST_CHECK(ri[r] == NEUTR_GM_MASK_FAIL_CLOSED);
    }
  }
}

// =============================================================================
// 3. Double-Buffered Frame Toggling (`epoch & 1`)
// =============================================================================

static void test_double_buffer_frame_toggling() {
  constexpr int32_t V = 96;  // 3 words
  constexpr int32_t max_rows = 16;
  constexpr int32_t max_cmp  = 4;
  const NeutrGmLayout lay = compute_layout(V, max_rows, max_cmp);
  AlignedArena arena(lay.total_bytes);
  TEST_CHECK(init_header(arena.ptr, V, max_rows, max_cmp, 100000000ULL));

  NeutrGmHeader* hdr = arena_header(arena.ptr);

  // Frame 0 (even epochs): row 0 allows only even tokens, row 1 is unconstrained.
  int32_t*  ri0 = arena_row_index(arena.ptr, *hdr, 0u);
  uint32_t* m0  = arena_masks(arena.ptr, *hdr, 0u);
  ri0[0] = 0;
  ri0[1] = NEUTR_GM_MASK_UNCONSTRAINED;
  for (int32_t v = 0; v < V; v += 2) {
    set_mask_bit(m0 + 0 * hdr->mask_words, v);
  }

  // Frame 1 (odd epochs): row 0 allows only odd tokens, row 1 allows only token 77.
  int32_t*  ri1 = arena_row_index(arena.ptr, *hdr, 1u);
  uint32_t* m1  = arena_masks(arena.ptr, *hdr, 1u);
  ri1[0] = 0;
  ri1[1] = 1;
  for (int32_t v = 1; v < V; v += 2) {
    set_mask_bit(m1 + 0 * hdr->mask_words, v);
  }
  set_mask_bit(m1 + 1 * hdr->mask_words, 77);

  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (uint64_t epoch = 1ULL; epoch <= 10ULL; ++epoch) {
    std::vector<float> logits(2 * V);
    for (int32_t r = 0; r < 2; ++r) {
      for (int32_t v = 0; v < V; ++v) {
        logits[static_cast<size_t>(r * V + v)] = static_cast<float>(r * 100 + v) * 0.25f;
      }
    }

    const int32_t touched = host_apply_compact_masks_f32(
        logits.data(), V, V, /*sub_m=*/2, /*row_base=*/0, arena.ptr, epoch, /*fail_closed=*/0u,
        neg_inf);

    if ((epoch & 1ULL) == 0ULL) {
      TEST_CHECK(touched == 1);  // row 0 masked, row 1 unconstrained
      for (int32_t v = 0; v < V; ++v) {
        const float expected = ((v & 1) == 0) ? (static_cast<float>(v) * 0.25f) : neg_inf;
        TEST_CHECK(float_bits(logits[static_cast<size_t>(v)]) == float_bits(expected));
        // Row 1 untouched
        const float r1_exp = static_cast<float>(100 + v) * 0.25f;
        TEST_CHECK(float_bits(logits[static_cast<size_t>(V + v)]) == float_bits(r1_exp));
      }
    } else {
      TEST_CHECK(touched == 2);  // both rows masked in frame 1
      for (int32_t v = 0; v < V; ++v) {
        const float r0_exp = ((v & 1) == 1) ? (static_cast<float>(v) * 0.25f) : neg_inf;
        const float r1_exp = (v == 77) ? (static_cast<float>(100 + v) * 0.25f) : neg_inf;
        TEST_CHECK(float_bits(logits[static_cast<size_t>(v)]) == float_bits(r0_exp));
        TEST_CHECK(float_bits(logits[static_cast<size_t>(V + v)]) == float_bits(r1_exp));
      }
    }
  }
}

// =============================================================================
// 4. Chunked `row_base` Masking + Non-Multiple-of-32 Vocab + Padded Stride
// =============================================================================

static void test_chunked_row_base_and_stride() {
  constexpr int32_t V            = 100;  // Non-multiple of 32 (4 words; word 3 has 4 valid bits)
  constexpr int32_t vocab_stride = 128;  // Padded stride > V
  constexpr int32_t total_rows   = 160;  // 64 + 64 + 32 chunks
  constexpr int32_t max_rows     = 256;
  constexpr int32_t max_cmp      = 16;

  const NeutrGmLayout lay = compute_layout(V, max_rows, max_cmp);
  AlignedArena arena(lay.total_bytes);
  TEST_CHECK(init_header(arena.ptr, V, max_rows, max_cmp, 100000000ULL));

  NeutrGmHeader* hdr = arena_header(arena.ptr);
  const uint64_t epoch = 7ULL;  // frame 1
  int32_t*       ri    = arena_row_index(arena.ptr, *hdr, 1u);
  uint32_t*      masks = arena_masks(arena.ptr, *hdr, 1u);

  // Build 16 distinct compact masks (each allows a deterministic subset including bits > 95).
  for (int32_t m = 0; m < max_cmp; ++m) {
    uint32_t* rm = masks + static_cast<size_t>(m) * static_cast<size_t>(hdr->mask_words);
    for (int32_t v = 0; v < V; ++v) {
      if (((v + m) % 5) == 0 || v == 99) {
        set_mask_bit(rm, v);
      }
    }
  }

  // Assign mixed unconstrained (-1), compact (0..15), and fail-closed (-2) across 160 rows.
  for (int32_t r = 0; r < total_rows; ++r) {
    if ((r % 7) == 0) {
      ri[r] = NEUTR_GM_MASK_UNCONSTRAINED;
    } else if ((r % 13) == 0) {
      ri[r] = NEUTR_GM_MASK_FAIL_CLOSED;
    } else {
      ri[r] = r % max_cmp;
    }
  }

  const float neg_inf = -1e30f;
  const float pad_sentinel = 777.5f;

  // Apply in chunks of <= 64 rows via `row_base`.
  const int32_t chunk_sizes[] = {64, 64, 32};
  int32_t row_base = 0;
  for (int32_t sub_m : chunk_sizes) {
    std::vector<float> chunk_logits(static_cast<size_t>(sub_m * vocab_stride), pad_sentinel);
    for (int32_t r = 0; r < sub_m; ++r) {
      for (int32_t v = 0; v < V; ++v) {
        chunk_logits[static_cast<size_t>(r * vocab_stride + v)] =
            static_cast<float>((row_base + r) * 3 + v) * 0.125f;
      }
    }

    const int32_t touched = host_apply_compact_masks_f32(
        chunk_logits.data(), V, vocab_stride, sub_m, row_base, arena.ptr, epoch, 0u, neg_inf);

    int32_t expected_touched = 0;
    for (int32_t r = 0; r < sub_m; ++r) {
      const int32_t gr   = row_base + r;
      const int32_t midx = ri[gr];
      if (midx != NEUTR_GM_MASK_UNCONSTRAINED) ++expected_touched;

      for (int32_t v = 0; v < V; ++v) {
        const float orig = static_cast<float>(gr * 3 + v) * 0.125f;
        bool allowed = false;
        if (midx == NEUTR_GM_MASK_UNCONSTRAINED) {
          allowed = true;
        } else if (midx >= 0 && midx < max_cmp) {
          allowed = (((v + midx) % 5) == 0 || v == 99);
        }
        const float exp_v = allowed ? orig : neg_inf;
        TEST_CHECK(float_bits(chunk_logits[static_cast<size_t>(r * vocab_stride + v)]) ==
                   float_bits(exp_v));
      }
      // Stride padding [V..vocab_stride-1] must remain strictly untouched.
      for (int32_t v = V; v < vocab_stride; ++v) {
        TEST_CHECK(float_bits(chunk_logits[static_cast<size_t>(r * vocab_stride + v)]) ==
                   float_bits(pad_sentinel));
      }
    }
    TEST_CHECK(touched == expected_touched);
    row_base += sub_m;
  }
  TEST_CHECK(row_base == total_rows);
}

// =============================================================================
// 5. Unconstrained Skip & Exact Fail-Closed Semantics + Telemetry Snapshot
// =============================================================================

static void test_unconstrained_and_fail_closed() {
  constexpr int32_t V        = 64;
  constexpr int32_t max_rows = 8;
  constexpr int32_t max_cmp  = 2;
  const NeutrGmLayout lay = compute_layout(V, max_rows, max_cmp);
  AlignedArena arena(lay.total_bytes);
  TEST_CHECK(init_header(arena.ptr, V, max_rows, max_cmp, 50000000ULL));

  NeutrGmHeader* hdr = arena_header(arena.ptr);
  int32_t*       ri  = arena_row_index(arena.ptr, *hdr, 0u);
  uint32_t*      m0  = arena_masks(arena.ptr, *hdr, 0u);

  // Set compact mask 0 to allow everything so we can prove fail_closed overrides it.
  m0[0] = 0xFFFFFFFFu;
  m0[1] = 0xFFFFFFFFu;

  ri[0] = NEUTR_GM_MASK_UNCONSTRAINED;  // -1
  ri[1] = 0;                            // valid all-ones mask
  ri[2] = NEUTR_GM_MASK_FAIL_CLOSED;    // -2
  ri[3] = -(3 + V);                     // out-of-range singleton (tok == V) -> fail-closed
  ri[4] = INT32_MIN;                    // extreme negative singleton -> fail-closed
  ri[5] = max_cmp;                      // exact out-of-range -> fail-closed
  ri[6] = max_cmp + 19;                 // larger out-of-range -> fail-closed
  ri[7] = NEUTR_GM_MASK_UNCONSTRAINED;  // -1

  // Populate unconstrained row with edge IEEE-754 patterns (-0.0f, subnormal, qNaN, +inf).
  std::vector<float> logits(static_cast<size_t>(max_rows * V), 1.5f);
  const uint32_t special_bits[4] = {
      0x80000000u,  // -0.0f
      0x00000001u,  // smallest positive subnormal
      0x7FC01234u,  // custom quiet NaN payload
      0x7F800000u,  // +inf
  };
  for (int32_t k = 0; k < 4; ++k) {
    logits[static_cast<size_t>(k)] = bits_float(special_bits[k]);
  }

  const float neg_inf = -std::numeric_limits<float>::infinity();

  // Normal path (fail_closed == 0): rows 0 and 7 untouched; row 1 all-allowed; rows 2..6 fail-closed.
  const int32_t touched = host_apply_compact_masks_f32(
      logits.data(), V, V, max_rows, 0, arena.ptr, /*epoch=*/2ULL, /*fail_closed=*/0u, neg_inf);
  TEST_CHECK(touched == 6);  // rows 1..6 touched; rows 0 & 7 skipped

  for (int32_t k = 0; k < 4; ++k) {
    TEST_CHECK(float_bits(logits[static_cast<size_t>(k)]) == special_bits[k]);
  }
  for (int32_t v = 0; v < V; ++v) {
    TEST_CHECK(float_bits(logits[static_cast<size_t>(1 * V + v)]) == float_bits(1.5f));
    TEST_CHECK(float_bits(logits[static_cast<size_t>(7 * V + v)]) == float_bits(1.5f));
    for (int32_t r = 2; r <= 6; ++r) {
      TEST_CHECK(float_bits(logits[static_cast<size_t>(r * V + v)]) == float_bits(neg_inf));
    }
  }

  // Per-lane out_fail_closed latching: unconstrained (-1) and valid compact masks leave latch 0.
  {
    std::vector<float> ok_logits(static_cast<size_t>(2 * V), 1.5f);
    uint32_t latch_ok = 0u;
    TEST_CHECK(host_apply_compact_masks_f32(
                   ok_logits.data(), V, V, 2, /*row_base=*/0, arena.ptr, /*epoch=*/2ULL,
                   /*fail_closed=*/0u, neg_inf, &latch_ok) == 1);
    TEST_CHECK(latch_ok == 0u);
  }

  // Per-lane NEUTR_GM_MASK_FAIL_CLOSED (-2) must latch out_fail_closed = 1 and mask the row.
  {
    std::vector<float> lane_fc_logits(static_cast<size_t>(V), 2.5f);
    uint32_t latch_m2 = 0u;
    TEST_CHECK(host_apply_compact_masks_f32(
                   lane_fc_logits.data(), V, V, 1, /*row_base=*/2, arena.ptr, /*epoch=*/2ULL,
                   /*fail_closed=*/0u, neg_inf, &latch_m2) == 1);
    TEST_CHECK(latch_m2 == 1u);
    for (int32_t v = 0; v < V; ++v) {
      TEST_CHECK(float_bits(lane_fc_logits[static_cast<size_t>(v)]) == float_bits(neg_inf));
    }
  }

  // Out-of-range mask index (>= max_compact_rows) must also latch out_fail_closed = 1.
  {
    std::vector<float> oob_mask_logits(static_cast<size_t>(V), 2.5f);
    uint32_t latch_oob_m = 0u;
    TEST_CHECK(host_apply_compact_masks_f32(
                   oob_mask_logits.data(), V, V, 1, /*row_base=*/5, arena.ptr, /*epoch=*/2ULL,
                   /*fail_closed=*/0u, neg_inf, &latch_oob_m) == 1);
    TEST_CHECK(latch_oob_m == 1u);
  }

  // Out-of-range global_row (< 0 and >= max_packed_rows) must fail closed and latch out_fail_closed.
  std::vector<float> oob_logits(static_cast<size_t>(2 * V), 2.25f);
  uint32_t latch_oob_lo = 0u;
  uint32_t latch_oob_hi = 0u;
  TEST_CHECK(host_apply_compact_masks_f32(
                 oob_logits.data(), V, V, 1, /*row_base=*/-1, arena.ptr, 2ULL, 0u,
                 neg_inf, &latch_oob_lo) == 1);
  TEST_CHECK(host_apply_compact_masks_f32(
                 oob_logits.data() + V, V, V, 1, /*row_base=*/max_rows, arena.ptr, 2ULL, 0u,
                 neg_inf, &latch_oob_hi) == 1);
  TEST_CHECK(latch_oob_lo == 1u && latch_oob_hi == 1u);
  for (int32_t i = 0; i < 2 * V; ++i) {
    TEST_CHECK(float_bits(oob_logits[static_cast<size_t>(i)]) == float_bits(neg_inf));
  }

  // Timeout, abort, or error fail_closed latch == 1 must mask every row including -1 and all-ones.
  std::vector<float> fc_logits(static_cast<size_t>(max_rows * V), 3.75f);
  uint32_t latch_global = 0u;
  const int32_t fc_touched = host_apply_compact_masks_f32(
      fc_logits.data(), V, V, max_rows, 0, arena.ptr, /*epoch=*/2ULL, /*fail_closed=*/1u,
      neg_inf, &latch_global);
  TEST_CHECK(fc_touched == max_rows);
  TEST_CHECK(latch_global == 1u);
  for (int32_t i = 0; i < max_rows * V; ++i) {
    TEST_CHECK(float_bits(fc_logits[static_cast<size_t>(i)]) == float_bits(neg_inf));
  }

  // Verify host_read_stats maps all 10 fields cleanly.
  hdr->req_epoch            = 42ULL;
  hdr->resp_epoch           = 41ULL;
  hdr->gpu_wait_hits        = 30ULL;
  hdr->gpu_wait_stalls      = 11ULL;
  hdr->gpu_timeouts         = 1ULL;
  hdr->gpu_wait_ns_total    = 98765432ULL;
  hdr->gpu_last_fail_closed = 1u;

  NeutrGmStatsPod st{};
  host_read_stats(arena.ptr, /*active_slots=*/5, &st);
  TEST_CHECK(st.initialized == 1);
  TEST_CHECK(st.active_slots == 5);
  TEST_CHECK(st.last_fail_closed == 1);
  TEST_CHECK(st.max_compact_rows == max_cmp);
  TEST_CHECK(st.req_epoch == 42ULL);
  TEST_CHECK(st.resp_epoch == 41ULL);
  TEST_CHECK(st.gpu_wait_hits == 30ULL);
  TEST_CHECK(st.gpu_wait_stalls == 11ULL);
  TEST_CHECK(st.gpu_timeouts == 1ULL);
  TEST_CHECK(st.gpu_wait_ns_total == 98765432ULL);

  // Null / corrupt header returns zeroed stats.
  NeutrGmStatsPod bad_st{};
  bad_st.initialized = 99;
  host_read_stats(nullptr, 5, &bad_st);
  TEST_CHECK(bad_st.initialized == 0 && bad_st.req_epoch == 0ULL);
}

// =============================================================================
// 6. Commit Carryover Idempotency & Tree-Parent Evaluation Model
// =============================================================================

// Deterministic toy finite-state grammar used to validate idempotent commit
// carryover, generation reset, and tree branching semantics.
// Allowed token set for state `s` in [0, V): tokens `{ (s + 1) % V, (s + 7) % V }`.
// State transition on token `t`: `next_state(s, t) = (s * 131 + t + 17) & 0xFFFF`.
struct ToyGrammarSlotState {
  uint64_t generation      = 0ULL;
  uint64_t last_commit_seq = 0ULL;
  uint32_t state           = 0u;
  int32_t  applied_toks    = 0;

  static uint32_t step(uint32_t s, int32_t tok) noexcept {
    return static_cast<uint32_t>((s * 131u + static_cast<uint32_t>(tok) + 17u) & 0xFFFFu);
  }

  void sync_lane(const NeutrGmLaneReq& lane) noexcept {
    if (lane.generation != generation) {
      generation      = lane.generation;
      last_commit_seq = 0ULL;
      state           = static_cast<uint32_t>(lane.generation & 0xFFFFu);
      applied_toks    = 0;
    }
    if (lane.commit_seq > last_commit_seq) {
      const int32_t n =
          (lane.emitted_count > NEUTR_GM_MAX_COMMIT_TOKS)
              ? NEUTR_GM_MAX_COMMIT_TOKS
              : ((lane.emitted_count < 0) ? 0 : lane.emitted_count);
      for (int32_t i = 0; i < n; ++i) {
        state = step(state, lane.emitted[i]);
      }
      applied_toks    += n;
      last_commit_seq  = lane.commit_seq;
    }
  }

  static void fill_mask_for_state(uint32_t st, int32_t vocab_size, int32_t mask_words, uint32_t* dst) noexcept {
    std::memset(dst, 0, static_cast<size_t>(mask_words) * sizeof(uint32_t));
    const int32_t a = static_cast<int32_t>((st + 1u) % static_cast<uint32_t>(vocab_size));
    const int32_t b = static_cast<int32_t>((st + 7u) % static_cast<uint32_t>(vocab_size));
    set_mask_bit(dst, a);
    set_mask_bit(dst, b);
  }
};

static uint32_t evaluate_lane_into_arena(
    void*                     arena,
    uint32_t                  frame,
    const NeutrGmLaneReq&     lane,
    ToyGrammarSlotState*      slots,
    int32_t                   max_slots,
    int32_t&                  compact_cursor) noexcept {
  NeutrGmHeader* hdr   = arena_header(arena);
  int32_t*       ri    = arena_row_index(arena, *hdr, frame);
  uint32_t*      masks = arena_masks(arena, *hdr, frame);

  if (lane.row_offset < 0 || lane.row_count < 0 ||
      lane.row_count > NEUTR_GM_MAX_PROPOSED_TOKS ||
      lane.row_offset + lane.row_count > hdr->max_packed_rows) {
    return NEUTR_GM_STATUS_ERR_MALFORM;
  }

  if ((lane.lane_flags & NEUTR_GM_LANE_CONSTRAINED) == 0u) {
    for (int32_t i = 0; i < lane.row_count; ++i) {
      ri[lane.row_offset + i] = NEUTR_GM_MASK_UNCONSTRAINED;
    }
    return NEUTR_GM_STATUS_OK;
  }

  if (lane.slot_id < 0 || lane.slot_id >= max_slots) {
    return NEUTR_GM_STATUS_ERR_MALFORM;
  }

  ToyGrammarSlotState& slot = slots[lane.slot_id];
  slot.sync_lane(lane);

  const bool is_tree = (lane.lane_flags & NEUTR_GM_LANE_IS_TREE) != 0u;
  uint32_t node_states[NEUTR_GM_MAX_PROPOSED_TOKS];

  for (int32_t i = 0; i < lane.row_count; ++i) {
    uint32_t parent_state = slot.state;
    if (is_tree) {
      const int8_t p = lane.tree_parent[i];
      if (p >= 0) {
        if (p >= i) return NEUTR_GM_STATUS_ERR_MALFORM;
        parent_state = node_states[p];
      }
    } else if (i > 0) {
      parent_state = node_states[i - 1];
    }

    const uint32_t row_state = ToyGrammarSlotState::step(parent_state, lane.verify_toks[i]);
    node_states[i] = row_state;

    if (compact_cursor >= hdr->max_compact_rows) {
      ri[lane.row_offset + i] = NEUTR_GM_MASK_FAIL_CLOSED;
      continue;
    }
    const int32_t cidx = compact_cursor++;
    ri[lane.row_offset + i] = cidx;
    ToyGrammarSlotState::fill_mask_for_state(
        row_state, hdr->vocab_size, hdr->mask_words,
        masks + static_cast<size_t>(cidx) * static_cast<size_t>(hdr->mask_words));
  }
  return NEUTR_GM_STATUS_OK;
}

static void test_commit_carryover_idempotency_and_tree() {
  constexpr int32_t V         = 128;
  constexpr int32_t max_rows  = 64;
  constexpr int32_t max_cmp   = 32;
  constexpr int32_t max_slots = 4;

  const NeutrGmLayout lay = compute_layout(V, max_rows, max_cmp);
  AlignedArena arena(lay.total_bytes);
  TEST_CHECK(init_header(arena.ptr, V, max_rows, max_cmp, 50000000ULL));

  ToyGrammarSlotState slots[max_slots]{};
  NeutrGmLaneReq lane{};
  lane.slot_id       = 2;
  lane.lane_flags    = NEUTR_GM_LANE_CONSTRAINED;
  lane.generation    = 10ULL;
  lane.row_offset    = 0;
  lane.row_count     = 2;
  lane.commit_seq    = 1ULL;
  lane.emitted_count = 3;
  lane.emitted[0]    = 5;
  lane.emitted[1]    = 11;
  lane.emitted[2]    = 29;
  lane.verify_toks[0] = 3;
  lane.verify_toks[1] = 4;

  int32_t cursor = 0;
  TEST_CHECK(evaluate_lane_into_arena(arena.ptr, 1u, lane, slots, max_slots, cursor) ==
             NEUTR_GM_STATUS_OK);
  const uint32_t expected_after_commit1 =
      ToyGrammarSlotState::step(
          ToyGrammarSlotState::step(
              ToyGrammarSlotState::step(10u, 5), 11),
          29);
  TEST_CHECK(slots[2].state == expected_after_commit1);
  TEST_CHECK(slots[2].applied_toks == 3);
  TEST_CHECK(slots[2].last_commit_seq == 1ULL);

  // Re-evaluate with identical commit_seq == 1 (idempotent: must not re-apply emitted[]).
  cursor = 0;
  TEST_CHECK(evaluate_lane_into_arena(arena.ptr, 0u, lane, slots, max_slots, cursor) ==
             NEUTR_GM_STATUS_OK);
  TEST_CHECK(slots[2].state == expected_after_commit1);
  TEST_CHECK(slots[2].applied_toks == 3);

  // Advance commit_seq to 3 with 2 new emitted tokens -> applied exactly once.
  lane.commit_seq    = 3ULL;
  lane.emitted_count = 2;
  lane.emitted[0]    = 41;
  lane.emitted[1]    = 53;
  cursor = 0;
  TEST_CHECK(evaluate_lane_into_arena(arena.ptr, 1u, lane, slots, max_slots, cursor) ==
             NEUTR_GM_STATUS_OK);
  const uint32_t expected_after_commit3 =
      ToyGrammarSlotState::step(ToyGrammarSlotState::step(expected_after_commit1, 41), 53);
  TEST_CHECK(slots[2].state == expected_after_commit3);
  TEST_CHECK(slots[2].applied_toks == 5);
  TEST_CHECK(slots[2].last_commit_seq == 3ULL);

  // New generation on same slot resets state and commit_seq cleanly, and tests tree branching:
  //   node 0 (parent -1, tok 10)
  //   node 1 (parent  0, tok 20)
  //   node 2 (parent  0, tok 30)  (sibling of node 1)
  //   node 3 (parent  2, tok 40)
  NeutrGmLaneReq tree_lane{};
  tree_lane.slot_id        = 2;
  tree_lane.lane_flags     = NEUTR_GM_LANE_CONSTRAINED | NEUTR_GM_LANE_IS_TREE;
  tree_lane.generation     = 11ULL;
  tree_lane.row_offset     = 0;
  tree_lane.row_count      = 4;
  tree_lane.commit_seq     = 0ULL;
  tree_lane.emitted_count  = 0;
  tree_lane.tree_parent[0] = -1;
  tree_lane.tree_parent[1] = 0;
  tree_lane.tree_parent[2] = 0;
  tree_lane.tree_parent[3] = 2;
  tree_lane.verify_toks[0] = 10;
  tree_lane.verify_toks[1] = 20;
  tree_lane.verify_toks[2] = 30;
  tree_lane.verify_toks[3] = 40;

  cursor = 0;
  TEST_CHECK(evaluate_lane_into_arena(arena.ptr, 0u, tree_lane, slots, max_slots, cursor) ==
             NEUTR_GM_STATUS_OK);
  TEST_CHECK(slots[2].generation == 11ULL);
  TEST_CHECK(slots[2].state == 11u);
  TEST_CHECK(slots[2].applied_toks == 0);
  TEST_CHECK(cursor == 4);

  const uint32_t s0 = ToyGrammarSlotState::step(11u, 10);
  const uint32_t s1 = ToyGrammarSlotState::step(s0, 20);
  const uint32_t s2 = ToyGrammarSlotState::step(s0, 30);  // branches from s0 rather than s1
  const uint32_t s3 = ToyGrammarSlotState::step(s2, 40);
  const uint32_t expected_states[4] = {s0, s1, s2, s3};

  std::vector<float> logits(static_cast<size_t>(4 * V), 1.0f);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  TEST_CHECK(host_apply_compact_masks_f32(
                 logits.data(), V, V, 4, 0, arena.ptr, /*epoch=*/4ULL, 0u, neg_inf) == 4);
  for (int32_t r = 0; r < 4; ++r) {
    const int32_t a = static_cast<int32_t>((expected_states[r] + 1u) % static_cast<uint32_t>(V));
    const int32_t b = static_cast<int32_t>((expected_states[r] + 7u) % static_cast<uint32_t>(V));
    for (int32_t v = 0; v < V; ++v) {
      const float exp_v = (v == a || v == b) ? 1.0f : neg_inf;
      TEST_CHECK(float_bits(logits[static_cast<size_t>(r * V + v)]) == float_bits(exp_v));
    }
  }
}

// =============================================================================
// 7. Concurrent Producer/Consumer Atomic Stress Test (1,000 Simulated Frames)
// =============================================================================

static void test_concurrent_stress_1000_frames() {
  constexpr int32_t  V           = 192;  // 6 words
  constexpr int32_t  max_rows    = 128;
  constexpr int32_t  max_cmp     = 64;
  constexpr int32_t  max_slots   = 8;
  constexpr uint64_t total_steps = 1000ULL;

  const NeutrGmLayout lay = compute_layout(V, max_rows, max_cmp);
  AlignedArena arena(lay.total_bytes);
  TEST_CHECK(init_header(arena.ptr, V, max_rows, max_cmp, 500000000ULL));

  NeutrGmHeader* hdr = arena_header(arena.ptr);

  // Consumer thread simulating the host grammar worker.
  std::thread worker([&]() {
    ToyGrammarSlotState worker_slots[max_slots]{};
    host_store_release_u32(&hdr->host_worker_alive, 1u);

    uint64_t last_seen_epoch = 0ULL;
    while (host_load_acquire_u32(&hdr->host_abort) == 0u) {
      const uint64_t req = host_load_acquire_u64(&hdr->req_epoch);
      if (req <= last_seen_epoch) {
        std::this_thread::yield();
        continue;
      }

      const uint32_t frame = static_cast<uint32_t>(req & 1ULL);
      const int32_t  lc    = hdr->lane_count;
      const NeutrGmLaneReq* lanes = arena_lanes(arena.ptr, *hdr);

      uint32_t status = NEUTR_GM_STATUS_OK;
      int32_t  compact_used = 0;
      if (lc < 0 || lc > NEUTR_GM_MAX_LANES) {
        status = NEUTR_GM_STATUS_ERR_MALFORM;
      } else {
        for (int32_t b = 0; b < lc; ++b) {
          const uint32_t lane_st = evaluate_lane_into_arena(
              arena.ptr, frame, lanes[b], worker_slots, max_slots, compact_used);
          if (lane_st != NEUTR_GM_STATUS_OK) {
            status = lane_st;
            break;
          }
        }
      }

      host_store_relaxed_u32(&hdr->resp_used_compact_rows, static_cast<uint32_t>(compact_used));
      host_store_relaxed_u32(&hdr->resp_status, status);
      hdr->host_eval_ns_last = 1000ULL;
      hdr->host_frames_total += 1ULL;
      host_store_release_u64(&hdr->resp_epoch, req);
      last_seen_epoch = req;
    }

    host_store_release_u32(&hdr->host_worker_alive, 0u);
  });

  // Wait for worker startup.
  while (host_load_acquire_u32(&hdr->host_worker_alive) == 0u) {
    std::this_thread::yield();
  }

  // Producer shadow reference state to assert bit-exact agreement on every frame.
  ToyGrammarSlotState ref_slots[max_slots]{};
  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (uint64_t epoch = 1ULL; epoch <= total_steps; ++epoch) {
    NeutrGmLaneReq* lanes = arena_lanes(arena.ptr, *hdr);
    const int32_t lane_count = static_cast<int32_t>(1 + (epoch % 4ULL));  // 1..4 lanes
    int32_t packed_rows = 0;

    for (int32_t b = 0; b < lane_count; ++b) {
      NeutrGmLaneReq& L = lanes[b];
      std::memset(&L, 0, sizeof(L));
      const int32_t slot_id = static_cast<int32_t>((epoch + static_cast<uint64_t>(b)) % max_slots);
      const bool constrained = ((epoch + static_cast<uint64_t>(b)) % 3ULL) != 0ULL;
      const bool is_tree     = constrained && ((epoch % 5ULL) == 0ULL);
      const int32_t rc       = 1 + static_cast<int32_t>((epoch + static_cast<uint64_t>(b * 3)) % 6ULL);

      L.slot_id    = slot_id;
      L.lane_flags = (constrained ? NEUTR_GM_LANE_CONSTRAINED : 0u) |
                     (is_tree ? NEUTR_GM_LANE_IS_TREE : 0u);
      L.generation = 1ULL + (epoch / 250ULL);  // Exercises generation resets every 250 frames
      L.row_offset = packed_rows;
      L.row_count  = rc;

      // Alternate new commits and duplicate commit_seq to stress idempotency concurrently.
      if ((epoch % 2ULL) == 1ULL) {
        L.commit_seq    = epoch;
        L.emitted_count = 1 + static_cast<int32_t>(epoch % 3ULL);
        for (int32_t k = 0; k < L.emitted_count; ++k) {
          L.emitted[k] = static_cast<int32_t>((epoch * 7ULL + static_cast<uint64_t>(k * 13 + b)) % V);
        }
      } else {
        // Reuse previous commit_seq (must be ignored by worker if already applied).
        L.commit_seq    = (epoch > 1ULL) ? (epoch - 1ULL) : 0ULL;
        L.emitted_count = 2;
        L.emitted[0]    = 99;
        L.emitted[1]    = 101;
      }

      for (int32_t i = 0; i < rc; ++i) {
        L.verify_toks[i] = static_cast<int32_t>((epoch * 11ULL + static_cast<uint64_t>(i * 5 + b)) % V);
        if (is_tree) {
          L.tree_parent[i] = (i == 0) ? static_cast<int8_t>(-1) : static_cast<int8_t>((i - 1) / 2);
        } else {
          L.tree_parent[i] = static_cast<int8_t>(i - 1);
        }
      }
      packed_rows += rc;
    }

    hdr->lane_count  = lane_count;
    hdr->packed_rows = packed_rows;
    host_store_release_u64(&hdr->req_epoch, epoch);

    // Wait for worker response with deadline guard.
    const auto t_start = std::chrono::steady_clock::now();
    bool got_resp = false;
    while (true) {
      if (host_load_acquire_u64(&hdr->resp_epoch) >= epoch) {
        got_resp = true;
        break;
      }
      if (std::chrono::steady_clock::now() - t_start > std::chrono::seconds(5)) {
        break;
      }
      std::this_thread::yield();
    }
    TEST_CHECK(got_resp);
    TEST_CHECK(host_load_acquire_u32(&hdr->resp_status) == NEUTR_GM_STATUS_OK);

    // Apply masks in chunks of 4 rows using `row_base` and compare bit-for-bit against shadow model.
    std::vector<float> logits(static_cast<size_t>(packed_rows * V), 2.0f);
    for (int32_t rb = 0; rb < packed_rows; rb += 4) {
      const int32_t sub_m = ((rb + 4) <= packed_rows) ? 4 : (packed_rows - rb);
      (void)host_apply_compact_masks_f32(
          logits.data() + static_cast<size_t>(rb * V),
          V, V, sub_m, rb, arena.ptr, epoch, /*fail_closed=*/0u, neg_inf);
    }

    // Verify every lane and every row against reference shadow state.
    for (int32_t b = 0; b < lane_count; ++b) {
      const NeutrGmLaneReq& L = lanes[b];
      if ((L.lane_flags & NEUTR_GM_LANE_CONSTRAINED) == 0u) {
        for (int32_t i = 0; i < L.row_count; ++i) {
          const int32_t gr = L.row_offset + i;
          for (int32_t v = 0; v < V; ++v) {
            TEST_CHECK(float_bits(logits[static_cast<size_t>(gr * V + v)]) == float_bits(2.0f));
          }
        }
        continue;
      }

      ToyGrammarSlotState& rslot = ref_slots[L.slot_id];
      rslot.sync_lane(L);
      const bool is_tree = (L.lane_flags & NEUTR_GM_LANE_IS_TREE) != 0u;
      uint32_t rstates[NEUTR_GM_MAX_PROPOSED_TOKS];
      for (int32_t i = 0; i < L.row_count; ++i) {
        uint32_t pst = rslot.state;
        if (is_tree) {
          const int8_t p = L.tree_parent[i];
          if (p >= 0) pst = rstates[p];
        } else if (i > 0) {
          pst = rstates[i - 1];
        }
        const uint32_t rst = ToyGrammarSlotState::step(pst, L.verify_toks[i]);
        rstates[i] = rst;

        const int32_t a = static_cast<int32_t>((rst + 1u) % static_cast<uint32_t>(V));
        const int32_t c = static_cast<int32_t>((rst + 7u) % static_cast<uint32_t>(V));
        const int32_t gr = L.row_offset + i;
        for (int32_t v = 0; v < V; ++v) {
          const float exp_v = (v == a || v == c) ? 2.0f : neg_inf;
          TEST_CHECK(float_bits(logits[static_cast<size_t>(gr * V + v)]) == float_bits(exp_v));
        }
      }
    }
  }

  // Clean shutdown via host_abort release.
  host_store_release_u32(&hdr->host_abort, 1u);
  worker.join();
  TEST_CHECK(host_load_acquire_u32(&hdr->host_worker_alive) == 0u);
  TEST_CHECK(hdr->host_frames_total == total_steps);
  TEST_CHECK(host_load_acquire_u64(&hdr->resp_epoch) == total_steps);
}

// =============================================================================
// 8. Device-Slot Override, Unit-Stride Batch Publish & Shared-CTA Tile Parity
// =============================================================================

static void test_slot_override_unit_stride_and_shared_cta_tile() {
  // 8a. Optional device slot_id override (`d_slot_id_opt`) resolution.
  TEST_CHECK(resolve_effective_slot(7, nullptr) == 7);
  TEST_CHECK(resolve_effective_slot(0, nullptr) == 0);
  TEST_CHECK(resolve_effective_slot(-1, nullptr) == -1);
  for (int32_t dyn_slot = 0; dyn_slot < 64; ++dyn_slot) {
    TEST_CHECK(resolve_effective_slot(0, &dyn_slot) == dyn_slot);
    TEST_CHECK(resolve_effective_slot(19, &dyn_slot) == dyn_slot);
  }
  const int32_t neg_slot = -1;
  TEST_CHECK(resolve_effective_slot(5, &neg_slot) == -1);

  // 8b. Unit-stride and mixed batch publish row resolution.
  for (int32_t b = 0; b < NEUTR_GM_MAX_LANES; ++b) {
    int32_t roff = -99, rc = -99;
    resolve_batch_lane_rows(b, nullptr, nullptr, roff, rc);
    TEST_CHECK(roff == b);
    TEST_CHECK(rc == 1);
  }

  const int32_t uniform_counts[4] = {16, 16, 16, 16};
  for (int32_t b = 0; b < 4; ++b) {
    int32_t roff = -99, rc = -99;
    resolve_batch_lane_rows(b, nullptr, uniform_counts, roff, rc);
    TEST_CHECK(roff == b * 16);
    TEST_CHECK(rc == 16);
  }

  const int32_t custom_offsets[4] = {0, 3, 19, 42};
  const int32_t custom_counts[4]  = {-5, 1, NEUTR_GM_MAX_PROPOSED_TOKS + 17, 12};
  for (int32_t b = 0; b < 4; ++b) {
    int32_t roff = -99, rc = -99;
    resolve_batch_lane_rows(b, custom_offsets, nullptr, roff, rc);
    TEST_CHECK(roff == custom_offsets[b]);
    TEST_CHECK(rc == 1);

    resolve_batch_lane_rows(b, custom_offsets, custom_counts, roff, rc);
    TEST_CHECK(roff == custom_offsets[b]);
    const int32_t exp_rc =
        (custom_counts[b] < 0)
            ? 0
            : ((custom_counts[b] > NEUTR_GM_MAX_PROPOSED_TOKS)
                   ? NEUTR_GM_MAX_PROPOSED_TOKS
                   : custom_counts[b]);
    TEST_CHECK(rc == exp_rc);
  }

  // 8c. Shared-CTA 256-vocab tile masking model vs host_apply_compact_masks_f32
  // across exact and partial tail CTAs (256, 257, 511, 512, 777) and padded stride.
  const int32_t vocabs[] = {256, 257, 511, 512, 777};
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float pad_val = 42.25f;

  for (int32_t V : vocabs) {
    const int32_t stride   = ((V + 31) & ~31) + 16;
    const int32_t max_rows = 12;
    const int32_t max_cmp  = 4;
    const NeutrGmLayout lay = compute_layout(V, max_rows, max_cmp);
    AlignedArena arena(lay.total_bytes);
    TEST_CHECK(init_header(arena.ptr, V, max_rows, max_cmp, 50000000ULL));

    NeutrGmHeader* hdr   = arena_header(arena.ptr);
    const uint64_t epoch = 9ULL;
    const uint32_t frame = static_cast<uint32_t>(epoch & 1ULL);
    int32_t*       ri    = arena_row_index(arena.ptr, *hdr, frame);
    uint32_t*      masks = arena_masks(arena.ptr, *hdr, frame);

    for (int32_t m = 0; m < max_cmp; ++m) {
      uint32_t* rm = masks + static_cast<size_t>(m) * static_cast<size_t>(hdr->mask_words);
      for (int32_t v = 0; v < V; ++v) {
        if (((v * 3 + m) % 11) == 0 || v == 0 || v == 255 || v == V - 1) {
          set_mask_bit(rm, v);
        }
      }
    }

    ri[0] = NEUTR_GM_MASK_UNCONSTRAINED;
    ri[1] = 0;
    ri[2] = 1;
    ri[3] = NEUTR_GM_MASK_FAIL_CLOSED;
    ri[4] = 2;
    ri[5] = max_cmp;  // out-of-range -> fail-closed
    ri[6] = 3;
    ri[7] = NEUTR_GM_MASK_UNCONSTRAINED;

    const int32_t sub_m = 8;
    std::vector<float> ref_logits(static_cast<size_t>(sub_m * stride), pad_val);
    std::vector<float> cta_logits(static_cast<size_t>(sub_m * stride), pad_val);
    for (int32_t r = 0; r < sub_m; ++r) {
      for (int32_t v = 0; v < V; ++v) {
        const float val = static_cast<float>((r + 1) * 1000 + v) * 0.0625f;
        ref_logits[static_cast<size_t>(r * stride + v)] = val;
        cta_logits[static_cast<size_t>(r * stride + v)] = val;
      }
    }

    uint32_t ref_fc = 0u;
    (void)host_apply_compact_masks_f32(
        ref_logits.data(), V, stride, sub_m, /*row_base=*/0, arena.ptr, epoch, 0u, neg_inf, &ref_fc);

    // Exact simulation of the 256-thread shared-CTA kernel path.
    uint32_t cta_fc_latch = 0u;
    const int32_t grid_x = (V + 255) / 256;
    for (int32_t by = 0; by < sub_m; ++by) {
      for (int32_t bx = 0; bx < grid_x; ++bx) {
        const int32_t cta_v0 = bx * 256;
        if (cta_v0 >= V) continue;

        // Thread 0 header & row_index read into CTA shared scalars.
        const uint32_t s_frame    = static_cast<uint32_t>(epoch & 1ULL);
        const uint32_t s_fc       = 0u;
        const int32_t  global_row = by;
        int32_t s_mask_idx = NEUTR_GM_MASK_FAIL_CLOSED;
        if (global_row >= 0 && global_row < hdr->max_packed_rows) {
          const int32_t* rib = arena_row_index(arena.ptr, *hdr, s_frame);
          s_mask_idx = rib[global_row];
        }
        if (s_fc == 0u && s_mask_idx == NEUTR_GM_MASK_UNCONSTRAINED) continue;

        if (s_fc == 0u && s_mask_idx <= NEUTR_GM_MASK_SINGLETON_BASE) {
          const int64_t forced_tok = -static_cast<int64_t>(s_mask_idx) - 3LL;
          if (forced_tok < 0 || forced_tok >= static_cast<int64_t>(V)) {
            if (bx == 0) cta_fc_latch |= 1u;
            for (int32_t tid = 0; tid < 256; ++tid) {
              const int32_t v = cta_v0 + tid;
              if (v < V) cta_logits[static_cast<size_t>(by * stride + v)] = neg_inf;
            }
          } else {
            const int32_t keep_v = static_cast<int32_t>(forced_tok);
            for (int32_t tid = 0; tid < 256; ++tid) {
              const int32_t v = cta_v0 + tid;
              if (v < V && v != keep_v) {
                cta_logits[static_cast<size_t>(by * stride + v)] = neg_inf;
              }
            }
          }
          continue;
        }

        const int32_t s_max_cmp    = hdr->max_compact_rows;
        const int32_t s_mask_words = hdr->mask_words;
        if (s_fc != 0u || s_mask_idx < -1 || s_mask_idx >= s_max_cmp) {
          if (bx == 0) cta_fc_latch |= 1u;
          for (int32_t tid = 0; tid < 256; ++tid) {
            const int32_t v = cta_v0 + tid;
            if (v < V) cta_logits[static_cast<size_t>(by * stride + v)] = neg_inf;
          }
          continue;
        }

        // Lanes 0..7 load the 8 uint32_t mask words for this 256-vocab tile.
        uint32_t s_mask_tile[8]{};
        const uint32_t* mb = arena_masks(arena.ptr, *hdr, s_frame);
        for (int32_t t = 0; t < 8; ++t) {
          const int32_t word_idx = (cta_v0 >> 5) + t;
          s_mask_tile[t] = (word_idx < s_mask_words)
                               ? mb[static_cast<size_t>(s_mask_idx) * static_cast<size_t>(s_mask_words) +
                                    static_cast<size_t>(word_idx)]
                               : 0u;
        }
        for (int32_t tid = 0; tid < 256; ++tid) {
          const int32_t v = cta_v0 + tid;
          if (v < V) {
            const uint32_t w    = s_mask_tile[tid >> 5];
            const uint32_t lane = static_cast<uint32_t>(tid) & 31u;
            if (((w >> lane) & 1u) == 0u) {
              cta_logits[static_cast<size_t>(by * stride + v)] = neg_inf;
            }
          }
        }
      }
    }

    TEST_CHECK(cta_fc_latch == ref_fc);
    for (size_t i = 0; i < ref_logits.size(); ++i) {
      TEST_CHECK(float_bits(cta_logits[i]) == float_bits(ref_logits[i]));
    }
  }
}

// =============================================================================
// 8. Zero-Byte Hyper-Grammar Singleton Sentinel (`NEUTR_GM_MASK_SINGLETON_BASE`)
// =============================================================================

static void test_singleton_sentinel() {
  static_assert(NEUTR_GM_MASK_SINGLETON_BASE == -3,
                "NEUTR_GM_MASK_SINGLETON_BASE must match Zig protocol (-3)");

  constexpr int32_t V        = 130;
  constexpr int32_t stride   = 160;
  constexpr int32_t max_rows = 8;
  constexpr int32_t max_cmp  = 2;
  const NeutrGmLayout lay = compute_layout(V, max_rows, max_cmp);
  AlignedArena arena(lay.total_bytes);
  TEST_CHECK(init_header(arena.ptr, V, max_rows, max_cmp, 50000000ULL));

  NeutrGmHeader* hdr = arena_header(arena.ptr);
  const uint64_t epoch = 5ULL;  // frame 1
  int32_t*       ri    = arena_row_index(arena.ptr, *hdr, 1u);
  uint32_t*      masks = arena_masks(arena.ptr, *hdr, 1u);
  // Leave all compact masks all-zero to prove valid singletons perform ZERO mask reads.
  std::memset(masks, 0,
              static_cast<size_t>(max_cmp) * static_cast<size_t>(hdr->mask_words) * sizeof(uint32_t));

  ri[0] = NEUTR_GM_MASK_SINGLETON_BASE - 0;        // -(3 + 0)       -> keep tok 0
  ri[1] = NEUTR_GM_MASK_SINGLETON_BASE - 42;       // -(3 + 42)      -> keep tok 42
  ri[2] = NEUTR_GM_MASK_SINGLETON_BASE - (V - 1);  // -(3 + (V - 1)) -> keep tok V-1
  ri[3] = NEUTR_GM_MASK_SINGLETON_BASE - V;        // -(3 + V)       -> OOB -> fail-closed
  ri[4] = INT32_MIN;                               // extreme neg    -> OOB -> fail-closed
  ri[5] = NEUTR_GM_MASK_FAIL_CLOSED;               // -2             -> reserved fail-closed
  ri[6] = NEUTR_GM_MASK_UNCONSTRAINED;             // -1             -> untouched

  const float neg_inf      = -std::numeric_limits<float>::infinity();
  const float pad_sentinel = 123.25f;

  // (a) Valid singletons (rows 0..2) must preserve exact logit bits for keep_tok,
  //     mask all other v < V to neg_inf, keep stride padding untouched, and leave latch 0.
  {
    std::vector<float> logits(static_cast<size_t>(3 * stride), pad_sentinel);
    for (int32_t r = 0; r < 3; ++r) {
      for (int32_t v = 0; v < V; ++v) {
        logits[static_cast<size_t>(r * stride + v)] = static_cast<float>(r * 1000 + v) * 0.25f;
      }
    }
    // Place special IEEE-754 bit pattern (-0.0f) at row 0 tok 0.
    logits[0] = bits_float(0x80000000u);

    uint32_t latch = 0u;
    const int32_t touched = host_apply_compact_masks_f32(
        logits.data(), V, stride, 3, /*row_base=*/0, arena.ptr, epoch, 0u, neg_inf, &latch);
    TEST_CHECK(touched == 3);
    TEST_CHECK(latch == 0u);

    const int32_t expected_keep[3] = {0, 42, V - 1};
    for (int32_t r = 0; r < 3; ++r) {
      for (int32_t v = 0; v < V; ++v) {
        const uint32_t got = float_bits(logits[static_cast<size_t>(r * stride + v)]);
        if (v == expected_keep[r]) {
          const uint32_t exp_bits =
              (r == 0 && v == 0) ? 0x80000000u
                                 : float_bits(static_cast<float>(r * 1000 + v) * 0.25f);
          TEST_CHECK(got == exp_bits);
        } else {
          TEST_CHECK(got == float_bits(neg_inf));
        }
      }
      for (int32_t v = V; v < stride; ++v) {
        TEST_CHECK(float_bits(logits[static_cast<size_t>(r * stride + v)]) ==
                   float_bits(pad_sentinel));
      }
    }
  }

  // (b) Out-of-range singletons (-(3+V), INT32_MIN) and reserved -2 fail closed and latch 1.
  for (int32_t bad_row : {3, 4, 5}) {
    std::vector<float> logits(static_cast<size_t>(stride), pad_sentinel);
    for (int32_t v = 0; v < V; ++v) logits[static_cast<size_t>(v)] = 2.0f;
    uint32_t latch = 0u;
    const int32_t touched = host_apply_compact_masks_f32(
        logits.data(), V, stride, 1, /*row_base=*/bad_row, arena.ptr, epoch, 0u, neg_inf, &latch);
    TEST_CHECK(touched == 1);
    TEST_CHECK(latch == 1u);
    for (int32_t v = 0; v < V; ++v) {
      TEST_CHECK(float_bits(logits[static_cast<size_t>(v)]) == float_bits(neg_inf));
    }
    for (int32_t v = V; v < stride; ++v) {
      TEST_CHECK(float_bits(logits[static_cast<size_t>(v)]) == float_bits(pad_sentinel));
    }
  }

  // (c) Global fail_closed == 1 overrides valid singleton -(3+0).
  {
    std::vector<float> logits(static_cast<size_t>(V), 4.0f);
    uint32_t latch = 0u;
    const int32_t touched = host_apply_compact_masks_f32(
        logits.data(), V, V, 1, /*row_base=*/0, arena.ptr, epoch, /*fail_closed=*/1u, neg_inf, &latch);
    TEST_CHECK(touched == 1);
    TEST_CHECK(latch == 1u);
    for (int32_t v = 0; v < V; ++v) {
      TEST_CHECK(float_bits(logits[static_cast<size_t>(v)]) == float_bits(neg_inf));
    }
  }

  // (d) Multi-row & multi-chunk isolation: row 1 failing closed (-2 or OOB singleton)
  //     must NEVER poison sibling row 0 (valid singleton) or a subsequent chunk (row 2)!
  for (int32_t bad_mask : {NEUTR_GM_MASK_FAIL_CLOSED, NEUTR_GM_MASK_SINGLETON_BASE - V}) {
    ri[0] = NEUTR_GM_MASK_SINGLETON_BASE - 17;  // valid singleton (tok 17)
    ri[1] = bad_mask;                           // per-row fail-closed
    ri[2] = NEUTR_GM_MASK_SINGLETON_BASE - 99;  // valid singleton in next chunk (tok 99)

    // Pass 1 (rows 0..1 together in one batch) + Pass 2 (subsequent row_base=2 chunk)
    // Epoch-wide fail_closed stays read-only 0 across both chunks!
    const uint32_t epoch_fc = 0u;
    std::vector<float> chunk0(static_cast<size_t>(2 * stride), pad_sentinel);
    std::vector<float> chunk1(static_cast<size_t>(1 * stride), pad_sentinel);
    for (int32_t v = 0; v < V; ++v) {
      chunk0[static_cast<size_t>(0 * stride + v)] = 10.0f + static_cast<float>(v) * 0.5f;
      chunk0[static_cast<size_t>(1 * stride + v)] = 20.0f + static_cast<float>(v) * 0.5f;
      chunk1[static_cast<size_t>(0 * stride + v)] = 30.0f + static_cast<float>(v) * 0.5f;
    }

    uint32_t obs_fc0 = 0u, obs_fc1 = 0u;
    TEST_CHECK(host_apply_compact_masks_f32(
                   chunk0.data(), V, stride, 2, /*row_base=*/0, arena.ptr, epoch,
                   epoch_fc, neg_inf, &obs_fc0) == 2);
    TEST_CHECK(obs_fc0 == 1u);
    TEST_CHECK(host_apply_compact_masks_f32(
                   chunk1.data(), V, stride, 1, /*row_base=*/2, arena.ptr, epoch,
                   epoch_fc, neg_inf, &obs_fc1) == 1);
    TEST_CHECK(obs_fc1 == 0u);

    // Row 0 keeps tok 17 exact; Row 1 is all -inf; Row 2 (chunk 1) keeps tok 99 exact!
    for (int32_t v = 0; v < V; ++v) {
      const float exp0 = (v == 17) ? (10.0f + static_cast<float>(v) * 0.5f) : neg_inf;
      const float exp2 = (v == 99) ? (30.0f + static_cast<float>(v) * 0.5f) : neg_inf;
      TEST_CHECK(float_bits(chunk0[static_cast<size_t>(0 * stride + v)]) == float_bits(exp0));
      TEST_CHECK(float_bits(chunk0[static_cast<size_t>(1 * stride + v)]) == float_bits(neg_inf));
      TEST_CHECK(float_bits(chunk1[static_cast<size_t>(0 * stride + v)]) == float_bits(exp2));
    }
  }
}

}  // namespace

int main() {
  test_layout_and_init();
  test_double_buffer_frame_toggling();
  test_chunked_row_base_and_stride();
  test_unconstrained_and_fail_closed();
  test_commit_carryover_idempotency_and_tree();
  test_concurrent_stress_1000_frames();
  test_slot_override_unit_stride_and_shared_cta_tile();
  test_singleton_sentinel();
  std::printf("test_grammar_mailbox: PASS (all checks + 1000-frame concurrent stress)\n");
  return 0;
}
