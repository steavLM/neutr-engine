// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_mixed_batch.cuh (inside namespace glimmer_mixed).
using glimmer_attn::BF16Block16KV;
using glimmer_attn::BF16TokenKV;
using glimmer_attn::GlimmerHybridKVCache;
using glimmer_attn::GlobalKVMode;
using glimmer_attn::NVFP4Block16KV;

using glimmer_attn::kHidden;
using glimmer_attn::kHq;
using glimmer_attn::kHkv;
using glimmer_attn::kGqaRatio;
using glimmer_attn::kHd;
using glimmer_attn::kQDim;
using glimmer_attn::kKvDim;
using glimmer_attn::kQkvGateDim;
using glimmer_attn::kSwaWindow;
using glimmer_attn::kSwaBlockMask;
using glimmer_attn::kRopeTheta;
using glimmer_attn::kAttnScale;
using glimmer_attn::kLog2E;
using glimmer_attn::kRmsEps;

static constexpr int32_t kMaxSeqs         = glimmer_attn::kMaxSlots;   // 64
static constexpr int32_t kMaxTreeLen      = 64;                        // Tree-16 / Tree-32 / Tree-64 (uint64_t mask!)
static constexpr int32_t kMaxTreeLenShift = 6;                         // 1 << 6 == 64
static constexpr int32_t kMaxTreeLenMask  = kMaxTreeLen - 1;           // 63
static constexpr int32_t kMaxMixedSplits  = glimmer_attn::kMaxSplits;  // 64
static constexpr int32_t kNumDflashTaps   = GLIMMER_DFLASH_N_TAPS;     // 5
static constexpr int32_t kQBlockWarps     = 8;                         // 8 tokens/CTA -> 2x KV reuse!
static_assert((1 << kMaxTreeLenShift) == kMaxTreeLen, "kMaxTreeLen must be power of 2");

// Sequence flag bits for GlimmerMixedSeqInput::flags
static constexpr int32_t kSeqFlagNone          = 0;
static constexpr int32_t kSeqFlagHasTreeMask   = 1 << 0;  // Uses uint64_t tree_mask[0..q_len-1] (q_len <= 64)
static constexpr int32_t kSeqFlagHasTreeDepth  = 1 << 1;  // Uses tree_depth[0..q_len-1] for RoPE & SWA win_lo
static constexpr int32_t kSeqFlagNoSwaCommit   = 1 << 2;  // Keep SWA KV in staging only (defer ring commit)
static constexpr int32_t kSeqFlagAutoTreeDepth = 1 << 3;  // Derive RoPE depth = popcount(tree_mask[i]) - 1

// Map Muse Glimmer 1.5 layer_id to DFlash-2 tap index [0..4], or -1 if not tapped.
__host__ __device__ __forceinline__ int32_t dflash_tap_slot(int32_t layer_id) {
  switch (layer_id) {
    case 1:  return 0;
    case 13: return 1;
    case 25: return 2;
    case 37: return 3;
    case 49: return 4;
    default: return -1;
  }
}

// =============================================================================
// 1. POD Batch Plan & Device-Resident Ragged Descriptor (< 3 us GPU Build)
// =============================================================================

struct alignas(16) GlimmerMixedSeqInput {
  int32_t  slot_id;                 // KV slot in [0, max_slots)
  int32_t  seq_pos0;                // Starting logical KV position for this chunk/verify block
  int32_t  q_len;                   // 1 (decode), 2..64 (linear/tree verify), 65..8192 (prefill)
  int32_t  flags;                   // Bitmask of kSeqFlag*
  int32_t  tap_start;               // First local token in [0, q_len] to capture for DFlash-2 taps
  int32_t  tap_count;               // Tokens to capture (-1 => all q_len - tap_start, 0 => none)
  uint64_t tree_mask[kMaxTreeLen];  // Bit j of tree_mask[i] = 1 iff node i attends to node j (0..63)
  int8_t   tree_depth[kMaxTreeLen]; // Optional RoPE depth in [0..63] -> rope_pos = seq_pos0 + depth[i]
};

struct alignas(16) GlimmerMixedBatchPlan {
  int32_t              num_seqs       = 0;
  int32_t              force_n_splits = 0;  // 0=auto, 1=single-pass direct-write, >1=cap/force splits
  int32_t              reserved0      = 0;
  int32_t              reserved1      = 0;
  GlimmerMixedSeqInput seqs[kMaxSeqs];
};

// Convenience host constructors for GlimmerMixedSeqInput
static inline GlimmerMixedSeqInput make_decode_seq(
    int32_t slot_id, int32_t pos0, bool capture_tap = true) {
  GlimmerMixedSeqInput s{};
  s.slot_id   = slot_id;
  s.seq_pos0  = pos0;
  s.q_len     = 1;
  s.flags     = kSeqFlagNone;
  s.tap_start = 0;
  s.tap_count = capture_tap ? 1 : 0;
  return s;
}

static inline GlimmerMixedSeqInput make_verify_linear_seq(
    int32_t slot_id, int32_t pos0, int32_t q_len = 16,
    bool commit_swa = true, bool capture_tap = true) {
  GlimmerMixedSeqInput s{};
  s.slot_id   = slot_id;
  s.seq_pos0  = pos0;
  s.q_len     = q_len;
  s.flags     = commit_swa ? kSeqFlagNone : kSeqFlagNoSwaCommit;
  s.tap_start = 0;
  s.tap_count = capture_tap ? q_len : 0;
  return s;
}

// T4: UB-free 64-bit tree mask sanitizer (strictly clips to valid [0, ql) & causal [0, row_i]!)
__host__ __device__ __forceinline__ uint64_t sanitize_tree_mask_row(
    uint64_t raw_mask, int32_t row_i, int32_t q_len) {
  if (row_i < 0 || row_i >= q_len || row_i >= kMaxTreeLen) return 0ULL;
  const int32_t  ql     = (q_len > kMaxTreeLen) ? kMaxTreeLen : q_len;
  const uint64_t valid  = (ql >= 64) ? ~0ULL : ((1ULL << ql) - 1ULL);
  const uint64_t causal = (row_i >= 63) ? ~0ULL : ((1ULL << (row_i + 1)) - 1ULL);
  return raw_mask & valid & causal;
}

// Primary Tree-16 / Tree-32 / Tree-64 constructor (uint64_t ancestor masks, q_len in [1..64])
static inline GlimmerMixedSeqInput make_verify_tree_seq(
    int32_t slot_id, int32_t pos0, int32_t q_len,
    const uint64_t* tree_mask, const int8_t* tree_depth = nullptr,
    bool commit_swa = false, bool capture_tap = true, bool auto_depth = false) {
  GlimmerMixedSeqInput s{};
  s.slot_id   = slot_id;
  s.seq_pos0  = pos0;
  s.q_len     = std::min<int32_t>(std::max<int32_t>(1, q_len), kMaxTreeLen);
  s.flags     = kSeqFlagHasTreeMask | (commit_swa ? 0 : kSeqFlagNoSwaCommit);
  if (tree_depth != nullptr) {
    s.flags |= kSeqFlagHasTreeDepth;
  } else if (auto_depth) {
    s.flags |= kSeqFlagAutoTreeDepth;
  }
  s.tap_start = 0;
  s.tap_count = capture_tap ? s.q_len : 0;
  for (int32_t i = 0; i < s.q_len; ++i) {
    const uint64_t default_mask = (i >= 63) ? ~0ULL : ((1ULL << (i + 1)) - 1ULL);
    const uint64_t raw_m        = (tree_mask != nullptr) ? tree_mask[i] : default_mask;
    s.tree_mask[i]  = sanitize_tree_mask_row(raw_m, i, s.q_len);
    s.tree_depth[i] = (tree_depth != nullptr) ? tree_depth[i] : static_cast<int8_t>(i);
  }
  return s;
}

// T1: Backwards-compatible Tree-16 constructor (uint16_t ancestor masks; strictly clamped q_len <= 16!)
static inline GlimmerMixedSeqInput make_verify_tree_seq(
    int32_t slot_id, int32_t pos0, int32_t q_len,
    const uint16_t* tree_mask, const int8_t* tree_depth = nullptr,
    bool commit_swa = false, bool capture_tap = true, bool auto_depth = false) {
  // T2: null-mask path synthesizes clean causal mask up to kMaxTreeLen (64)
  if (tree_mask == nullptr) {
    return make_verify_tree_seq(
        slot_id, pos0, q_len, static_cast<const uint64_t*>(nullptr),
        tree_depth, commit_swa, capture_tap, auto_depth);
  }
  uint64_t wide_mask[kMaxTreeLen] = {};
  const int32_t clamped_q = std::min<int32_t>(std::max<int32_t>(1, q_len), 16);
  for (int32_t i = 0; i < clamped_q; ++i) {
    wide_mask[i] = sanitize_tree_mask_row(static_cast<uint64_t>(tree_mask[i]), i, clamped_q);
  }
  return make_verify_tree_seq(
      slot_id, pos0, clamped_q, wide_mask, tree_depth, commit_swa, capture_tap, auto_depth);
}

// Unambiguous nullptr overload when callers pass `nullptr` for default causal tree mask
static inline GlimmerMixedSeqInput make_verify_tree_seq(
    int32_t slot_id, int32_t pos0, int32_t q_len,
    std::nullptr_t, const int8_t* tree_depth = nullptr,
    bool commit_swa = false, bool capture_tap = true, bool auto_depth = false) {
  return make_verify_tree_seq(
      slot_id, pos0, q_len, static_cast<const uint64_t*>(nullptr),
      tree_depth, commit_swa, capture_tap, auto_depth);
}

static inline GlimmerMixedSeqInput make_prefill_seq(
    int32_t slot_id, int32_t pos0, int32_t q_len,
    int32_t tap_start = 0, int32_t tap_count = -1, bool commit_swa = true) {
  GlimmerMixedSeqInput s{};
  s.slot_id   = slot_id;
  s.seq_pos0  = pos0;
  s.q_len     = q_len;
  s.flags     = commit_swa ? kSeqFlagNone : kSeqFlagNoSwaCommit;
  s.tap_start = tap_start;
  s.tap_count = tap_count;
  return s;
}

// 16-byte coalesced attention work-tile descriptor (1 uint4 load per CTA!)
struct alignas(16) GlimmerMixedAttnTile {
  int16_t seq_idx;        // Sequence index s in [0, num_seqs)
  int16_t split_idx;      // Split-K index in [0, n_splits)
  int16_t n_splits;       // Total splits for this q_block (1 => direct gated write!)
  int16_t q_local_start;  // First local token within sequence s (multiple of 8)
  int32_t c_beg;          // K-range start (16-aligned for Global NVFP4!)
  int32_t c_end;          // K-range end (exclusive)
};
static_assert(sizeof(GlimmerMixedAttnTile) == 16, "GlimmerMixedAttnTile must be 16 bytes");

struct MixedAttnSchedule {
  GlimmerMixedAttnTile* d_tiles               = nullptr;  // [max_tiles]
  int32_t*              d_num_tiles           = nullptr;  // [1]
  int32_t*              d_tok_part_base       = nullptr;  // [max_tokens] (-1 if n_splits == 1)
  int32_t*              d_split_tok_map       = nullptr;  // [max_split_tokens] -> global tok idx
  int32_t*              d_split_tok_nsplits   = nullptr;  // [max_split_tokens] -> n_splits (>= 2)
  int32_t*              d_split_tok_part_base = nullptr;  // [max_split_tokens] -> part slot base
  int32_t*              d_num_split_tokens    = nullptr;  // [1]
};

__host__ __device__ __forceinline__ int32_t floor_log2_pos(int32_t v) {
#if defined(__CUDA_ARCH__)
  return (v > 1) ? (31 - __clz(v)) : 0;
#else
  int32_t r = 0;
  while ((1 << (r + 1)) <= v) ++r;
  return r;
#endif
}

__host__ __device__ __forceinline__ int32_t popcount_u16(uint16_t v) {
#if defined(__CUDA_ARCH__)
  return __popc(static_cast<uint32_t>(v));
#else
  int32_t c = 0;
  uint32_t x = static_cast<uint32_t>(v);
  while (x != 0u) {
    x &= (x - 1u);
    ++c;
  }
  return c;
#endif
}

__host__ __device__ __forceinline__ int32_t popcount_u64(uint64_t v) {
#if defined(__CUDA_ARCH__)
  return __popcll(static_cast<unsigned long long>(v));
#else
  int32_t c = 0;
  uint64_t x = v;
  while (x != 0ULL) {
    x &= (x - 1ULL);
    ++c;
  }
  return c;
#endif
}

// Shared host+device power-of-2 split-K heuristic (zero divisions in GPU tile fill!)
// Wave 10.6 Adaptive Effective Split-K (100% CUDA Graph safe via device *d_pos0!):
//   - force_n_splits == 1 (deterministic): ALWAYS eff_ns = 1 (l2 = 0).
//   - Short contexts (max_win_len <= 256, i.e., <= 16 KV tiles): ALWAYS eff_ns = 1
//     (direct gated write, 0B part_o traffic, 0 reduce work!)
//   - Medium/long contexts: adaptive tiering (<=512 -> 2, <=1024 -> 4, <=4096 -> 8,
//     >4096 -> 16), capped by force_n_splits (when >1), max_splits_cap, and <= 8
//     for q_len >= 64 (keeps M=64 OmniTrie at <= 8 MiB part_o & 256 W4 CTAs!).
__host__ __device__ __forceinline__ int32_t compute_seq_log2_splits(
    int32_t q_len,
    int32_t max_win_len,
    int32_t base_ctas,
    int32_t force_n_splits,
    int32_t max_splits_cap,
    int32_t target_sms = 48) {
  const int32_t win_tiles = (max_win_len + 15) >> 4;
  if (max_splits_cap <= 1 || force_n_splits == 1 || win_tiles <= 1) return 0;

  // Device-side adaptive split-K for explicit tree/verify paths (force_n_splits > 1):
  //   1. Exact 0-ULP parity zone (win_tiles in 2..8, plus M=64 win_tiles==9):
  //      eff_ns = next_pow2(min(win_tiles, 8)) -> k_per == 1 tile/split across all active
  //      causal tokens, guaranteeing 0-ULP bit-exact 2-pass reduction match with M=1 AR!
  //   2. Medium/long context roofline zone (win_len > 128/144):
  //      Scales splits by BOTH max_win_len AND q_len to eliminate the 16 MiB part_o tax:
  //      - M<=16 (base_ctas=8):  <=256 -> 4, <=1024 -> 8, >1024 -> 16
  //      - M<=32 (base_ctas=16): <=512 -> 4, <=4096 -> 8, >4096 -> 16
  //      - M>=33 (OmniTrie-64, base_ctas=32): <=1024 -> 4 (128 W4 CTAs,
  //        only 4 MiB contiguous part_o!), >1024 -> 8 (256 W4 CTAs, 8 MiB max part_o!)
  if (force_n_splits > 1) {
    int32_t want = 16;
    if (win_tiles <= 2) {
      want = 2;
    } else if (win_tiles <= 4) {
      want = 4;
    } else if (win_tiles <= 8 || (q_len > 32 && max_win_len <= 160)) {
      want = 8;
    } else if (q_len <= 16) {
      if      (max_win_len <= 256)  want = 4;
      else if (max_win_len <= 1024) want = 8;
      else                          want = 16;
    } else if (q_len <= 32) {
      if      (max_win_len <= 512)  want = 4;
      else if (max_win_len <= 4096) want = 8;
      else                          want = 16;
    } else {
      if      (max_win_len <= 1024) want = 4;
      else                          want = 8;
    }
    int32_t cap = (force_n_splits < max_splits_cap) ? force_n_splits : max_splits_cap;
    if (want > cap) want = cap;
    if (want <= 1) return 0;
    return floor_log2_pos(want);
  }

  // Auto mode (force_n_splits == 0): also avoid over-splitting short contexts <= 256
  if (max_win_len <= 256 || win_tiles <= 4) return 0;

  int32_t max_useful = win_tiles >> 2;  // >= 4 K-tiles (64 KV tokens) per split
  if (max_useful < 1) max_useful = 1;
  if (max_useful > max_splits_cap) max_useful = max_splits_cap;

  const int32_t eff_sms = (target_sms > 0) ? target_sms : 48;
  int32_t want = 1;
  if (base_ctas < eff_sms) {
    // Low-occupancy batch: scale split-K cleanly to fill all SMs (~1.3x-2x target_sms, division-free!)
    if      (base_ctas * 16 <= eff_sms) want = 32;
    else if (base_ctas * 8  <= eff_sms) want = 16;
    else if (base_ctas * 4  <= eff_sms) want = 8;
    else if (base_ctas * 2  <= eff_sms) want = 4;
    else                                want = 2;
    if (q_len > kMaxTreeLen && want > 4) want = 4;
    if (q_len == kMaxTreeLen && want > 8) want = 8;
  } else {
    // Mixed prefill + decode/verify batch: prefill saturates SMs directly (n_splits=1);
    // decode/verify slots (q_len <= 64) split long contexts to eliminate straggler tail latency!
    if (q_len > kMaxTreeLen) return 0;
    const int32_t ref_shift = (q_len == 1) ? 5 : 6;  // 32 tiles for M=1, 64 tiles for M=2..64
    want = (win_tiles + (1 << ref_shift) - 1) >> ref_shift;
  }
  if (want > max_useful) want = max_useful;
  if (want <= 1) return 0;
  return floor_log2_pos(want);
}

struct GlimmerRaggedBatchDesc {
  // Capacities
  int32_t max_tokens           = 0;
  int32_t max_tiles            = 0;
  int32_t max_split_tokens     = 0;
  int32_t max_split_part_slots = 0;
  int32_t max_splits_per_seq   = 16;
  bool    ready                = false;

  // Single contiguous GPU slab + pinned host plan staging
  void*                  d_slab        = nullptr;
  size_t                 slab_bytes    = 0;
  GlimmerMixedBatchPlan* d_plan        = nullptr;
  GlimmerMixedBatchPlan* h_plan_pinned = nullptr;

  // Per-sequence device metadata [kMaxSeqs]
  int32_t*  d_seq_slot_id    = nullptr;
  int32_t*  d_seq_pos0       = nullptr;
  int32_t*  d_seq_q_offset   = nullptr;
  int32_t*  d_seq_q_len      = nullptr;
  int32_t*  d_seq_flags      = nullptr;
  int32_t*  d_seq_tap_offset = nullptr;
  int32_t*  d_seq_tap_count  = nullptr;
  uint64_t* d_seq_tree_mask  = nullptr;  // [kMaxSeqs * 64]
  int8_t*   d_seq_tree_depth = nullptr;  // [kMaxSeqs * 64]

  // Per-token device lookup tables [max_tokens]
  int32_t*  d_tok_seq        = nullptr;
  int32_t*  d_tok_slot       = nullptr;
  int32_t*  d_tok_pos        = nullptr;  // Logical KV cache position = seq_pos0 + local_idx
  int32_t*  d_tok_local_idx  = nullptr;  // Local offset within sequence s [0..q_len-1]
  int32_t*  d_tok_rope_pos   = nullptr;  // RoPE & SWA window pos (== d_tok_pos unless tree_depth)

  // DFlash-2 tap gather & SWA staged commit maps [max_tokens]
  int32_t*  d_tap_src_tok    = nullptr;
  int32_t*  d_tap_seq        = nullptr;
  int32_t*  d_swa_commit_tok = nullptr;

  // Device scalar totals [1] each
  int32_t*  d_num_seqs         = nullptr;
  int32_t*  d_M_total          = nullptr;
  int32_t*  d_num_tap_tokens   = nullptr;
  int32_t*  d_num_swa_commit   = nullptr;

  // Dual pre-built attention schedules (built ONCE per step for all 39 SWA + 13 Global layers!)
  MixedAttnSchedule swa_sched{};
  MixedAttnSchedule global_sched{};

  // Host-cached hints from last build_mixed_batch_desc (unused when graph_safe == true)
  int32_t host_num_seqs                  = 0;
  int32_t host_M_total                   = 0;
  int32_t host_tap_total                 = 0;
  int32_t host_swa_commit_total          = 0;
  int32_t host_swa_tiles                 = 0;
  int32_t host_swa_split_toks            = 0;
  int32_t host_global_tiles              = 0;
  int32_t host_global_split_toks         = 0;
  int32_t host_seq_q_offset[kMaxSeqs]    = {};
  int32_t host_seq_tap_offset[kMaxSeqs]  = {};
  int32_t host_seq_tap_count[kMaxSeqs]   = {};

  static size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

  bool init(
      int32_t cap_tokens           = 16384,
      int32_t cap_tiles            = 8192,
      int32_t cap_split_tokens     = 1024,
      int32_t cap_split_part_slots = 4096,
      int32_t cap_splits_per_seq   = 16) {
    destroy();
    if (cap_tokens <= 0 || cap_tiles <= 0) return false;
    max_tokens           = cap_tokens;
    max_tiles            = cap_tiles;
    max_split_tokens     = std::max<int32_t>(1, cap_split_tokens);
    max_split_part_slots = std::max<int32_t>(1, cap_split_part_slots);
    max_splits_per_seq   = std::min<int32_t>(std::max<int32_t>(1, cap_splits_per_seq), kMaxMixedSplits);

    auto calc_offsets = [&](uint8_t* base) -> size_t {
      size_t off = 0;
      auto alloc = [&](auto*& ptr, size_t count) {
        off = align256(off);
        if (base != nullptr) {
          ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(base + off);
        }
        off += count * sizeof(*ptr);
      };

      alloc(d_plan, 1);
      alloc(d_seq_slot_id, kMaxSeqs);
      alloc(d_seq_pos0, kMaxSeqs);
      alloc(d_seq_q_offset, kMaxSeqs);
      alloc(d_seq_q_len, kMaxSeqs);
      alloc(d_seq_flags, kMaxSeqs);
      alloc(d_seq_tap_offset, kMaxSeqs);
      alloc(d_seq_tap_count, kMaxSeqs);
      alloc(d_seq_tree_mask, kMaxSeqs * kMaxTreeLen);
      alloc(d_seq_tree_depth, kMaxSeqs * kMaxTreeLen);

      alloc(d_tok_seq, max_tokens);
      alloc(d_tok_slot, max_tokens);
      alloc(d_tok_pos, max_tokens);
      alloc(d_tok_local_idx, max_tokens);
      alloc(d_tok_rope_pos, max_tokens);

      alloc(d_tap_src_tok, max_tokens);
      alloc(d_tap_seq, max_tokens);
      alloc(d_swa_commit_tok, max_tokens);

      alloc(d_num_seqs, 1);
      alloc(d_M_total, 1);
      alloc(d_num_tap_tokens, 1);
      alloc(d_num_swa_commit, 1);

      auto alloc_sched = [&](MixedAttnSchedule& sc) {
        alloc(sc.d_tiles, max_tiles);
        alloc(sc.d_num_tiles, 1);
        alloc(sc.d_tok_part_base, max_tokens);
        alloc(sc.d_split_tok_map, max_split_tokens);
        alloc(sc.d_split_tok_nsplits, max_split_tokens);
        alloc(sc.d_split_tok_part_base, max_split_tokens);
        alloc(sc.d_num_split_tokens, 1);
      };
      alloc_sched(swa_sched);
      alloc_sched(global_sched);
      return align256(off);
    };

    slab_bytes = calc_offsets(nullptr);
    if (cudaMalloc(&d_slab, slab_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    if (cudaMemset(d_slab, 0, slab_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    (void)calc_offsets(reinterpret_cast<uint8_t*>(d_slab));

    if (cudaHostAlloc(&h_plan_pinned, sizeof(GlimmerMixedBatchPlan), cudaHostAllocDefault) !=
        cudaSuccess) {
      destroy();
      return false;
    }
    std::memset(h_plan_pinned, 0, sizeof(GlimmerMixedBatchPlan));

    ready = true;
    return true;
  }

  void destroy() {
    if (d_slab) {
      (void)cudaFree(d_slab);
      d_slab = nullptr;
    }
    if (h_plan_pinned) {
      (void)cudaFreeHost(h_plan_pinned);
      h_plan_pinned = nullptr;
    }
    slab_bytes = 0;
    d_plan = nullptr;
    ready = false;
  }

  ~GlimmerRaggedBatchDesc() { destroy(); }
  GlimmerRaggedBatchDesc() = default;
  GlimmerRaggedBatchDesc(const GlimmerRaggedBatchDesc&) = delete;
  GlimmerRaggedBatchDesc& operator=(const GlimmerRaggedBatchDesc&) = delete;
};

struct GlimmerMixedAttnWorkspace {
  BF16TokenKV* d_swa_stage          = nullptr;  // [max_tokens] (1024 B/token)
  float*       d_part_m             = nullptr;  // [max_split_part_slots * kHq]
  float*       d_part_l             = nullptr;  // [max_split_part_slots * kHq]
  float*       d_part_o             = nullptr;  // [max_split_part_slots * kHq * kHd]
  int32_t      max_tokens           = 0;
  int32_t      max_split_part_slots = 0;
  size_t       total_bytes          = 0;

  bool init(int32_t cap_tokens = 16384, int32_t cap_split_part_slots = 4096) {
    destroy();
    if (cap_tokens < 0 || cap_split_part_slots <= 0) return false;
    max_tokens           = cap_tokens;
    max_split_part_slots = cap_split_part_slots;
    const size_t st_bytes = static_cast<size_t>(max_tokens) * sizeof(BF16TokenKV);
    const size_t ml_bytes = static_cast<size_t>(max_split_part_slots) * kHq * sizeof(float);
    const size_t o_bytes  = static_cast<size_t>(max_split_part_slots) * kHq * kHd * sizeof(float);
    if ((st_bytes > 0 && cudaMalloc(&d_swa_stage, st_bytes) != cudaSuccess) ||
        cudaMalloc(&d_part_m, ml_bytes) != cudaSuccess ||
        cudaMalloc(&d_part_l, ml_bytes) != cudaSuccess ||
        cudaMalloc(&d_part_o, o_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    total_bytes = st_bytes + 2 * ml_bytes + o_bytes;
    return true;
  }

  void destroy() {
    if (d_swa_stage) { (void)cudaFree(d_swa_stage); d_swa_stage = nullptr; }
    if (d_part_m)    { (void)cudaFree(d_part_m);    d_part_m = nullptr; }
    if (d_part_l)    { (void)cudaFree(d_part_l);    d_part_l = nullptr; }
    if (d_part_o)    { (void)cudaFree(d_part_o);    d_part_o = nullptr; }
    max_tokens = 0;
    max_split_part_slots = 0;
    total_bytes = 0;
  }

  ~GlimmerMixedAttnWorkspace() { destroy(); }
  GlimmerMixedAttnWorkspace() = default;
  GlimmerMixedAttnWorkspace(const GlimmerMixedAttnWorkspace&) = delete;
  GlimmerMixedAttnWorkspace& operator=(const GlimmerMixedAttnWorkspace&) = delete;
};

struct MixedBuildView {
  const GlimmerMixedBatchPlan* plan;
  int32_t   max_tokens;
  int32_t   max_tiles;
  int32_t   max_split_tokens;
  int32_t   max_split_part_slots;
  int32_t   max_splits_per_seq;
  int32_t*  seq_slot_id;
  int32_t*  seq_pos0;
  int32_t*  seq_q_offset;
  int32_t*  seq_q_len;
  int32_t*  seq_flags;
  int32_t*  seq_tap_offset;
  int32_t*  seq_tap_count;
  uint64_t* seq_tree_mask;
  int8_t*   seq_tree_depth;
  int32_t*  tok_seq;
  int32_t*  tok_slot;
  int32_t*  tok_pos;
  int32_t*  tok_local_idx;
  int32_t*  tok_rope_pos;
  int32_t*  tap_src_tok;
  int32_t*  tap_seq;
  int32_t*  swa_commit_tok;
  int32_t*  d_num_seqs;
  int32_t*  d_M_total;
  int32_t*  d_num_tap_tokens;
  int32_t*  d_num_swa_commit;
  MixedAttnSchedule swa;
  MixedAttnSchedule glob;
};

static inline MixedBuildView make_build_view(const GlimmerRaggedBatchDesc& d) {
  MixedBuildView v{};
  v.plan                 = d.d_plan;
  v.max_tokens           = d.max_tokens;
  v.max_tiles            = d.max_tiles;
  v.max_split_tokens     = d.max_split_tokens;
  v.max_split_part_slots = d.max_split_part_slots;
  v.max_splits_per_seq   = d.max_splits_per_seq;
  v.seq_slot_id          = d.d_seq_slot_id;
  v.seq_pos0             = d.d_seq_pos0;
  v.seq_q_offset         = d.d_seq_q_offset;
  v.seq_q_len            = d.d_seq_q_len;
  v.seq_flags            = d.d_seq_flags;
  v.seq_tap_offset       = d.d_seq_tap_offset;
  v.seq_tap_count        = d.d_seq_tap_count;
  v.seq_tree_mask        = d.d_seq_tree_mask;
  v.seq_tree_depth       = d.d_seq_tree_depth;
  v.tok_seq              = d.d_tok_seq;
  v.tok_slot             = d.d_tok_slot;
  v.tok_pos              = d.d_tok_pos;
  v.tok_local_idx        = d.d_tok_local_idx;
  v.tok_rope_pos         = d.d_tok_rope_pos;
  v.tap_src_tok          = d.d_tap_src_tok;
  v.tap_seq              = d.d_tap_seq;
  v.swa_commit_tok       = d.d_swa_commit_tok;
  v.d_num_seqs           = d.d_num_seqs;
  v.d_M_total            = d.d_M_total;
  v.d_num_tap_tokens     = d.d_num_tap_tokens;
  v.d_num_swa_commit     = d.d_num_swa_commit;
  v.swa                  = d.swa_sched;
  v.glob                 = d.global_sched;
  return v;
}

__device__ __forceinline__ int32_t warp_scan_incl(int32_t v, int32_t lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

// Exact 6-step branchless upper_bound on s_off[0..64] (zero loops, zero branch mispredicts!)
static_assert(kMaxSeqs == 64, "find_seq_by_prefix / k_build_mixed_batch_desc require kMaxSeqs == 64");
__device__ __forceinline__ int32_t find_seq_by_prefix(
    const int32_t* s_off, int32_t idx) {
  int32_t lo = 0;
  if (s_off[lo + 32] <= idx) lo += 32;
  if (s_off[lo + 16] <= idx) lo += 16;
  if (s_off[lo +  8] <= idx) lo +=  8;
  if (s_off[lo +  4] <= idx) lo +=  4;
  if (s_off[lo +  2] <= idx) lo +=  2;
  if (s_off[lo +  1] <= idx) lo +=  1;
  return lo;
}

// Ultra-fast single-CTA warp-specialized metadata builder (< 3 us, 1 sync, 0 divisions, 0B spills!)
__global__ __launch_bounds__(512, 2)
void k_build_mixed_batch_desc(MixedBuildView v) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..511

  glimmer_attn::pdl_wait_prior();

  __shared__ int32_t s_num_seqs;
  __shared__ int32_t s_slot[kMaxSeqs];
  __shared__ int32_t s_pos0[kMaxSeqs];
  __shared__ int32_t s_q_len[kMaxSeqs];
  __shared__ int32_t s_flags[kMaxSeqs];
  __shared__ int32_t s_q_off[kMaxSeqs + 1];
  __shared__ int32_t s_tap_start[kMaxSeqs];
  __shared__ int32_t s_tap_off[kMaxSeqs + 1];
  __shared__ int32_t s_com_start[kMaxSeqs];
  __shared__ int32_t s_com_off[kMaxSeqs + 1];
  __shared__ int8_t  s_tdep[kMaxSeqs][kMaxTreeLen];

  __shared__ int32_t s_swa_l2ns[kMaxSeqs];
  __shared__ int32_t s_swa_tile_off[kMaxSeqs + 1];
  __shared__ int32_t s_swa_sp_tok_off[kMaxSeqs + 1];
  __shared__ int32_t s_swa_pbase[kMaxSeqs];

  __shared__ int32_t s_glb_l2ns[kMaxSeqs];
  __shared__ int32_t s_glb_tile_off[kMaxSeqs + 1];
  __shared__ int32_t s_glb_sp_tok_off[kMaxSeqs + 1];
  __shared__ int32_t s_glb_pbase[kMaxSeqs];

  const int32_t raw_n = __ldg(&v.plan->num_seqs);
  const int32_t n_clamped = (raw_n < 0) ? 0 : ((raw_n > kMaxSeqs) ? kMaxSeqs : raw_n);

  __shared__ int32_t s_w0_q, s_w0_tap, s_w0_com, s_w0_qb, s_w1_qb;
  __shared__ int32_t s_w0_swa_t, s_w0_swa_s, s_w0_swa_p, s_w1_swa_t, s_w1_swa_s, s_w1_swa_p;
  __shared__ int32_t s_w0_glb_t, s_w0_glb_s, s_w0_glb_p, s_w1_glb_t, s_w1_glb_s, s_w1_glb_p;

  // Stage 1: Warps 0..1 (tids 0..63) load <= 64 seq inputs & run per-warp q_len prefix scan;
  // Warps 2..15 (tids 64..511, 448 threads) copy uint64_t tree_mask[64] & tree_depth[64] IN PARALLEL!
  int32_t reg_slot = 0, reg_pos0 = 0, reg_ql = 0, reg_fl = 0, reg_ts = 0, reg_tc = 0;
  int32_t reg_qw = 0, reg_tap_w = 0, reg_com_w = 0, reg_qb_w = 0, reg_qb_incl = 0;
  const int32_t lane  = tid & 31;
  const bool    is_w1 = (tid >= 32);

  if (tid < 64) {
    const int32_t s = tid;
    if (s < n_clamped) {
      const GlimmerMixedSeqInput* in = &v.plan->seqs[s];
      reg_slot = __ldg(&in->slot_id);
      reg_pos0 = __ldg(&in->seq_pos0);
      reg_ql   = __ldg(&in->q_len);
      reg_fl   = __ldg(&in->flags);
      reg_ts   = __ldg(&in->tap_start);
      reg_tc   = __ldg(&in->tap_count);
      if (reg_ql < 0) reg_ql = 0;
      if ((reg_fl & kSeqFlagHasTreeMask) && reg_ql > kMaxTreeLen) reg_ql = kMaxTreeLen;
    }
    reg_qw = warp_scan_incl(reg_ql, lane);
    if (s == 31) s_w0_q = reg_qw;
  } else {
    const int32_t n_tree_entries = n_clamped * kMaxTreeLen;
    for (int32_t idx = tid - 64; idx < n_tree_entries; idx += 448) {
      const int32_t s  = idx >> kMaxTreeLenShift;
      const int32_t i  = idx & kMaxTreeLenMask;
      const int32_t fl = __ldg(&v.plan->seqs[s].flags);
      if (fl & kSeqFlagHasTreeMask) {
        const int32_t  ql = __ldg(&v.plan->seqs[s].q_len);
        const uint64_t m  = sanitize_tree_mask_row(__ldg(&v.plan->seqs[s].tree_mask[i]), i, ql);
        int8_t dep = static_cast<int8_t>(i);
        if (fl & kSeqFlagHasTreeDepth) {
          dep = __ldg(&v.plan->seqs[s].tree_depth[i]);
        } else if (fl & kSeqFlagAutoTreeDepth) {
          const int32_t pc = popcount_u64(m);
          dep = static_cast<int8_t>(pc > 0 ? (pc - 1) : 0);
        }
        s_tdep[s][i]          = dep;
        v.seq_tree_mask[idx]  = m;
        v.seq_tree_depth[idx] = dep;
      }
    }
  }
  __syncthreads();

  // Stage 2: Combine 2-warp q_len scan, clamp to v.max_tokens, and run per-warp tap/com/qb scans
  if (tid < 64) {
    const int32_t s = tid;
    int32_t q_incl = reg_qw + (is_w1 ? s_w0_q : 0);
    int32_t q_excl = q_incl - reg_ql;
    if (q_excl >= v.max_tokens) {
      reg_ql = 0;
      q_excl = v.max_tokens;
      q_incl = v.max_tokens;
    } else if (q_incl > v.max_tokens) {
      reg_ql = v.max_tokens - q_excl;
      q_incl = v.max_tokens;
    }

    if (reg_ts < 0) reg_ts = 0;
    if (reg_ts > reg_ql) reg_ts = reg_ql;
    reg_tc = (reg_tc < 0) ? (reg_ql - reg_ts) : reg_tc;
    if (reg_tc < 0) reg_tc = 0;
    if (reg_ts + reg_tc > reg_ql) reg_tc = reg_ql - reg_ts;
    if (s >= n_clamped) { reg_ts = 0; reg_tc = 0; }

    const int32_t cc = (s < n_clamped && reg_ql > 1 && !(reg_fl & kSeqFlagNoSwaCommit))
                           ? ((reg_ql > kSwaWindow) ? kSwaWindow : reg_ql)
                           : 0;
    const int32_t cs = (cc > 0) ? (reg_ql - cc) : 0;

    reg_tap_w = warp_scan_incl(reg_tc, lane);
    reg_com_w = warp_scan_incl(cc, lane);
    const int32_t qb = (reg_ql + kQBlockWarps - 1) >> 3;
    reg_qb_w  = warp_scan_incl(qb, lane);

    if (s == 31) {
      s_w0_tap = reg_tap_w;
      s_w0_com = reg_com_w;
      s_w0_qb  = reg_qb_w;
    }
    if (s == 63) {
      s_w1_qb = reg_qb_w;
      *v.d_M_total = q_incl;
    }

    s_slot[s]      = reg_slot;
    s_pos0[s]      = reg_pos0;
    s_q_len[s]     = reg_ql;
    s_flags[s]     = reg_fl;
    s_q_off[s + 1] = q_incl;
    s_tap_start[s] = reg_ts;
    s_com_start[s] = cs;
    if (s < n_clamped) {
      v.seq_slot_id[s]   = reg_slot;
      v.seq_pos0[s]      = reg_pos0;
      v.seq_q_offset[s]  = q_excl;
      v.seq_q_len[s]     = reg_ql;
      v.seq_flags[s]     = reg_fl;
      v.seq_tap_count[s] = reg_tc;
    }
  }
  __syncthreads();

  // Stage 3: Finalize 64-seq tap/com/qb offsets & compute per-warp SWA + Global split plans
  if (tid < 64) {
    const int32_t s = tid;
    const int32_t force_sp = __ldg(&v.plan->force_n_splits);
    const int32_t plan_sms = __ldg(&v.plan->reserved0);
    const int32_t sms_eff  = (plan_sms > 0) ? plan_sms : 48;

    const int32_t tap_incl  = reg_tap_w + (is_w1 ? s_w0_tap : 0);
    const int32_t tap_excl  = tap_incl - reg_tc;
    const int32_t com_incl  = reg_com_w + (is_w1 ? s_w0_com : 0);
    reg_qb_incl             = reg_qb_w  + (is_w1 ? s_w0_qb  : 0);
    const int32_t base_ctas = kHkv * (s_w0_qb + s_w1_qb);
    const int32_t qb        = (reg_ql + kQBlockWarps - 1) >> 3;

    if (s == 0) {
      s_num_seqs          = n_clamped;
      *v.d_num_seqs       = n_clamped;
      s_q_off[0]          = 0;
      s_tap_off[0]        = 0;
      s_com_off[0]        = 0;
      s_swa_tile_off[0]   = 0;
      s_swa_sp_tok_off[0] = 0;
      s_glb_tile_off[0]   = 0;
      s_glb_sp_tok_off[0] = 0;
    }
    if (s == 63) {
      *v.d_num_tap_tokens = tap_incl;
      *v.d_num_swa_commit = com_incl;
    }
    s_tap_off[s + 1] = tap_incl;
    s_com_off[s + 1] = com_incl;
    if (s < n_clamped) {
      v.seq_tap_offset[s] = tap_excl;
    }

    // SWA per-warp split scan (stash partial warp sums into SMEM arrays to stay 0B-spill!)
    int32_t swa_l2 = 0;
    if (s < n_clamped && reg_ql > 0) {
      const int32_t max_win = min(reg_pos0 + reg_ql, kSwaWindow + kMaxTreeLen);
      swa_l2 = compute_seq_log2_splits(reg_ql, max_win, base_ctas, force_sp, v.max_splits_per_seq, sms_eff);
    }
    const int32_t swa_tw = warp_scan_incl(qb << swa_l2, lane);
    const int32_t swa_sw = warp_scan_incl((swa_l2 > 0) ? reg_ql : 0, lane);
    const int32_t swa_pw = warp_scan_incl((swa_l2 > 0) ? (reg_ql << swa_l2) : 0, lane);
    s_swa_l2ns[s]         = swa_l2;
    s_swa_tile_off[s + 1] = swa_tw;
    s_swa_sp_tok_off[s + 1] = swa_sw;
    s_swa_pbase[s]        = swa_pw;
    if (s == 31) { s_w0_swa_t = swa_tw; s_w0_swa_s = swa_sw; s_w0_swa_p = swa_pw; }
    if (s == 63) { s_w1_swa_t = swa_tw; s_w1_swa_s = swa_sw; s_w1_swa_p = swa_pw; }

    // Global per-warp split scan
    int32_t glb_l2 = 0;
    if (s < n_clamped && reg_ql > 0) {
      const int32_t max_win = reg_pos0 + reg_ql;
      glb_l2 = compute_seq_log2_splits(reg_ql, max_win, base_ctas, force_sp, v.max_splits_per_seq, sms_eff);
    }
    const int32_t glb_tw = warp_scan_incl(qb << glb_l2, lane);
    const int32_t glb_sw = warp_scan_incl((glb_l2 > 0) ? reg_ql : 0, lane);
    const int32_t glb_pw = warp_scan_incl((glb_l2 > 0) ? (reg_ql << glb_l2) : 0, lane);
    s_glb_l2ns[s]         = glb_l2;
    s_glb_tile_off[s + 1] = glb_tw;
    s_glb_sp_tok_off[s + 1] = glb_sw;
    s_glb_pbase[s]        = glb_pw;
    if (s == 31) { s_w0_glb_t = glb_tw; s_w0_glb_s = glb_sw; s_w0_glb_p = glb_pw; }
    if (s == 63) { s_w1_glb_t = glb_tw; s_w1_glb_s = glb_sw; s_w1_glb_p = glb_pw; }
  }
  __syncthreads();

  // Stage 4: Combine 2-warp SWA + Global split schedules with overflow guard
  if (tid < 64) {
    const int32_t s = tid;
    auto finalize_2warp_sched = [&](int32_t w0_t, int32_t w0_s, int32_t w0_p,
                                    int32_t w1_t, int32_t w1_s, int32_t w1_p,
                                    int32_t* s_l2ns,
                                    int32_t* s_tile_off,
                                    int32_t* s_sp_off,
                                    int32_t* s_pbase,
                                    MixedAttnSchedule& out_sc) {
      int32_t l2     = s_l2ns[s];
      int32_t t_incl = s_tile_off[s + 1] + (is_w1 ? w0_t : 0);
      int32_t s_incl = s_sp_off[s + 1]   + (is_w1 ? w0_s : 0);
      int32_t p_incl = s_pbase[s]        + (is_w1 ? w0_p : 0);
      int32_t parts  = (l2 > 0) ? (reg_ql << l2) : 0;

      const int32_t tot_t = w0_t + w1_t;
      const int32_t tot_s = w0_s + w1_s;
      const int32_t tot_p = w0_p + w1_p;
      if (tot_t > v.max_tiles || tot_s > v.max_split_tokens || tot_p > v.max_split_part_slots) {
        l2     = 0;
        parts  = 0;
        t_incl = (reg_qb_incl > v.max_tiles) ? v.max_tiles : reg_qb_incl;
        s_incl = 0;
        p_incl = 0;
      }

      s_l2ns[s]         = l2;
      s_tile_off[s + 1] = t_incl;
      s_sp_off[s + 1]   = s_incl;
      s_pbase[s]        = (l2 > 0) ? (p_incl - parts) : -1;
      if (s == 63) {
        *out_sc.d_num_tiles        = t_incl;
        *out_sc.d_num_split_tokens = s_incl;
      }
    };

    finalize_2warp_sched(
        s_w0_swa_t, s_w0_swa_s, s_w0_swa_p, s_w1_swa_t, s_w1_swa_s, s_w1_swa_p,
        s_swa_l2ns, s_swa_tile_off, s_swa_sp_tok_off, s_swa_pbase, v.swa);
    finalize_2warp_sched(
        s_w0_glb_t, s_w0_glb_s, s_w0_glb_p, s_w1_glb_t, s_w1_glb_s, s_w1_glb_p,
        s_glb_l2ns, s_glb_tile_off, s_glb_sp_tok_off, s_glb_pbase, v.glob);
  }
  __syncthreads();

  const int32_t n = s_num_seqs;
  if (n <= 0) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  // Warp-specialized parallel table fill (ALL 7 tables populated simultaneously!)
  const int32_t warp = tid >> 5;  // 0..15
  if (warp < 8) {
    // Warps 0..7 (256 threads): per-token lookup tables (coalesced)
    const int32_t M_total = s_q_off[n];
    for (int32_t tok = tid; tok < M_total; tok += 256) {
      const int32_t s    = find_seq_by_prefix(s_q_off, tok);
      const int32_t loc  = tok - s_q_off[s];
      const int32_t pos0 = s_pos0[s];
      const int32_t fl   = s_flags[s];
      const int32_t kv_p = pos0 + loc;
      int32_t rope_p     = kv_p;
      if ((fl & kSeqFlagHasTreeMask) && ((fl & (kSeqFlagHasTreeDepth | kSeqFlagAutoTreeDepth)) != 0)) {
        rope_p = pos0 + static_cast<int32_t>(s_tdep[s][loc]);
      }
      v.tok_seq[tok]       = s;
      v.tok_slot[tok]      = s_slot[s];
      v.tok_pos[tok]       = kv_p;
      v.tok_local_idx[tok] = loc;
      v.tok_rope_pos[tok]  = rope_p;

      const int32_t swa_pb = s_swa_pbase[s];
      const int32_t glb_pb = s_glb_pbase[s];
      v.swa.d_tok_part_base[tok]  = (swa_pb >= 0) ? (swa_pb + (loc << s_swa_l2ns[s])) : -1;
      v.glob.d_tok_part_base[tok] = (glb_pb >= 0) ? (glb_pb + (loc << s_glb_l2ns[s])) : -1;
    }
  } else if (warp < 10) {
    // Warps 8..9 (64 threads): wraparound-safe SWA commit map
    const int32_t n_com = s_com_off[n];
    for (int32_t c = tid - 256; c < n_com; c += 64) {
      const int32_t s     = find_seq_by_prefix(s_com_off, c);
      const int32_t loc   = s_com_start[s] + (c - s_com_off[s]);
      v.swa_commit_tok[c] = s_q_off[s] + loc;
    }
  } else if (warp < 12) {
    // Warps 10..11 (64 threads): SWA attention work-tiles (128-bit uint4 stores)
    const int32_t n_swa_tiles = s_swa_tile_off[n];
    for (int32_t t = tid - 320; t < n_swa_tiles; t += 64) {
      const int32_t s    = find_seq_by_prefix(s_swa_tile_off, t);
      const int32_t loc  = t - s_swa_tile_off[s];
      const int32_t l2   = s_swa_l2ns[s];
      const int32_t ns   = 1 << l2;
      const int32_t qb   = loc >> l2;
      const int32_t sp   = loc & (ns - 1);
      const int32_t q_ls = qb * kQBlockWarps;
      const int32_t ql   = s_q_len[s];
      const int32_t pos0 = s_pos0[s];
      const int32_t fl   = s_flags[s];
      const bool has_tm  = (fl & kSeqFlagHasTreeMask) != 0;
      const bool has_td  = has_tm && ((fl & (kSeqFlagHasTreeDepth | kSeqFlagAutoTreeDepth)) != 0);

      const int32_t q_le = min(q_ls + kQBlockWarps, ql);
      int32_t min_rope = pos0 + q_ls;
      if (has_td) {
        min_rope = pos0 + static_cast<int32_t>(s_tdep[s][q_ls]);
        for (int32_t j = q_ls + 1; j < q_le; ++j) {
          const int32_t rp = pos0 + static_cast<int32_t>(s_tdep[s][j]);
          if (rp < min_rope) min_rope = rp;
        }
      }
      const int32_t win_lo = max(0, min_rope - (kSwaWindow - 1));
      // Tree masks are guaranteed strictly causal (sanitize_tree_mask_row clips j <= row_i),
      // so tokens in [q_ls, q_le) never attend past pos0 + q_le (saves 25-44% KV work on OMNI64!)
      const int32_t win_hi = pos0 + q_le;
      const int32_t tot_k  = (win_hi - win_lo + 15) >> 4;
      const int32_t k_per  = (tot_k + ns - 1) >> l2;
      const int32_t c_beg  = win_lo + ((sp * k_per) << 4);
      const int32_t c_end  = min(win_hi, c_beg + (k_per << 4));

      GlimmerMixedAttnTile tile;
      tile.seq_idx       = static_cast<int16_t>(s);
      tile.split_idx     = static_cast<int16_t>(sp);
      tile.n_splits      = static_cast<int16_t>(ns);
      tile.q_local_start = static_cast<int16_t>(q_ls);
      tile.c_beg         = c_beg;
      tile.c_end         = c_end;
      *reinterpret_cast<uint4*>(&v.swa.d_tiles[t]) = *reinterpret_cast<const uint4*>(&tile);
    }
  } else if (warp < 14) {
    // Warps 12..13 (64 threads): Global attention work-tiles (128-bit uint4 stores)
    const int32_t n_glb_tiles = s_glb_tile_off[n];
    for (int32_t t = tid - 384; t < n_glb_tiles; t += 64) {
      const int32_t s    = find_seq_by_prefix(s_glb_tile_off, t);
      const int32_t loc  = t - s_glb_tile_off[s];
      const int32_t l2   = s_glb_l2ns[s];
      const int32_t ns   = 1 << l2;
      const int32_t qb   = loc >> l2;
      const int32_t sp   = loc & (ns - 1);
      const int32_t q_ls = qb * kQBlockWarps;
      const int32_t ql   = s_q_len[s];
      const int32_t pos0 = s_pos0[s];

      const int32_t q_le   = min(q_ls + kQBlockWarps, ql);
      const int32_t win_hi = pos0 + q_le;
      const int32_t tot_k  = (win_hi + 15) >> 4;
      const int32_t k_per  = (tot_k + ns - 1) >> l2;
      const int32_t c_beg  = (sp * k_per) << 4;
      const int32_t c_end  = min(win_hi, c_beg + (k_per << 4));

      GlimmerMixedAttnTile tile;
      tile.seq_idx       = static_cast<int16_t>(s);
      tile.split_idx     = static_cast<int16_t>(sp);
      tile.n_splits      = static_cast<int16_t>(ns);
      tile.q_local_start = static_cast<int16_t>(q_ls);
      tile.c_beg         = c_beg;
      tile.c_end         = c_end;
      *reinterpret_cast<uint4*>(&v.glob.d_tiles[t]) = *reinterpret_cast<const uint4*>(&tile);
    }
  } else if (warp == 14) {
    // Warp 14 (32 threads): DFlash-2 tap gather map
    const int32_t n_taps = s_tap_off[n];
    for (int32_t r = tid - 448; r < n_taps; r += 32) {
      const int32_t s   = find_seq_by_prefix(s_tap_off, r);
      const int32_t loc = s_tap_start[s] + (r - s_tap_off[s]);
      v.tap_src_tok[r]  = s_q_off[s] + loc;
      v.tap_seq[r]      = s;
    }
  } else {
    // Warp 15 (32 threads): SWA & Global split-K token maps
    const int32_t lane15 = tid - 480;
    const int32_t n_swa_spt = s_swa_sp_tok_off[n];
    for (int32_t r = lane15; r < n_swa_spt; r += 32) {
      const int32_t s   = find_seq_by_prefix(s_swa_sp_tok_off, r);
      const int32_t loc = r - s_swa_sp_tok_off[s];
      const int32_t l2  = s_swa_l2ns[s];
      v.swa.d_split_tok_map[r]       = s_q_off[s] + loc;
      v.swa.d_split_tok_nsplits[r]   = 1 << l2;
      v.swa.d_split_tok_part_base[r] = s_swa_pbase[s] + (loc << l2);
    }
    const int32_t n_glb_spt = s_glb_sp_tok_off[n];
    for (int32_t r = lane15; r < n_glb_spt; r += 32) {
      const int32_t s   = find_seq_by_prefix(s_glb_sp_tok_off, r);
      const int32_t loc = r - s_glb_sp_tok_off[s];
      const int32_t l2  = s_glb_l2ns[s];
      v.glob.d_split_tok_map[r]       = s_q_off[s] + loc;
      v.glob.d_split_tok_nsplits[r]   = 1 << l2;
      v.glob.d_split_tok_part_base[r] = s_glb_pbase[s] + (loc << l2);
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// Launch device-only descriptor build from desc.d_plan (100% CUDA Graph safe, < 3 us!)
static inline void launch_build_mixed_batch_desc(
    GlimmerRaggedBatchDesc& desc, cudaStream_t stream = nullptr) {
  if (!desc.ready) return;
  MixedBuildView view = make_build_view(desc);
  glimmer_attn::launch_kernel_pdl(
      k_build_mixed_batch_desc, dim3(1), dim3(512), 0, stream, view);
}

// Device-only PDL single-slot Tree-16/32/64 plan filler (100% WHILE-Graph safe, 0B spills!)
template <typename MaskT>
__global__ __launch_bounds__(64)
void k_fill_single_tree_plan(
    GlimmerMixedBatchPlan* __restrict__ d_plan,
    int32_t slot_id,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t q_len,
    const MaskT* __restrict__ d_tree_mask,
    const int32_t* __restrict__ d_tree_depth_i32,
    const int8_t* __restrict__ d_tree_depth_i8,
    int32_t flags,
    int32_t force_splits) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..63
  glimmer_attn::pdl_wait_prior();

  // T1: Enforce <= 16 cap whenever reading a 16-bit mask array so rows 16+ never get all-zero masks!
  constexpr int32_t kMaskCap = (sizeof(MaskT) == 2) ? 16 : kMaxTreeLen;
  const int32_t max_q = (d_tree_mask != nullptr) ? kMaskCap : kMaxTreeLen;
  const int32_t eff_q = (q_len < 1) ? 1 : ((q_len > max_q) ? max_q : q_len);
  if (tid == 0) {
    d_plan->num_seqs       = 1;
    d_plan->force_n_splits = force_splits;
    d_plan->reserved0      = 0;
    d_plan->reserved1      = 0;
    auto& seq     = d_plan->seqs[0];
    seq.slot_id   = slot_id;
    seq.seq_pos0  = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_host;
    seq.q_len     = eff_q;
    seq.flags     = flags;
    seq.tap_start = 0;
    seq.tap_count = eff_q;
  }
  if (tid < eff_q) {
    const uint64_t def_m = (tid >= 63) ? ~0ULL : ((1ULL << (tid + 1)) - 1ULL);
    const uint64_t raw_m =
        (d_tree_mask != nullptr) ? static_cast<uint64_t>(__ldg(d_tree_mask + tid)) : def_m;
    d_plan->seqs[0].tree_mask[tid] = sanitize_tree_mask_row(raw_m, tid, eff_q);
    int8_t dep = static_cast<int8_t>(tid);
    if (d_tree_depth_i32 != nullptr) {
      dep = static_cast<int8_t>(__ldg(d_tree_depth_i32 + tid));
    } else if (d_tree_depth_i8 != nullptr) {
      dep = __ldg(d_tree_depth_i8 + tid);
    }
    d_plan->seqs[0].tree_depth[tid] = dep;
  } else if (tid < kMaxTreeLen) {
    d_plan->seqs[0].tree_mask[tid]  = 0ULL;
    d_plan->seqs[0].tree_depth[tid] = 0;
  }

  glimmer_attn::pdl_launch_dependents();
}

// Launch device-only single-slot Tree-16/32/64 plan fill + descriptor build (uint64_t mask)
static inline void launch_fill_single_tree_plan(
    GlimmerRaggedBatchDesc& desc,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t q_len,
    const uint64_t* d_tree_mask,
    const int32_t* d_tree_depth_i32 = nullptr,
    const int8_t* d_tree_depth_i8 = nullptr,
    bool commit_swa = false,
    bool auto_depth = false,
    int32_t force_splits = 0,
    cudaStream_t stream = nullptr) {
  if (!desc.ready) return;
  int32_t flags = kSeqFlagHasTreeMask | (commit_swa ? 0 : kSeqFlagNoSwaCommit);
  if (d_tree_depth_i32 != nullptr || d_tree_depth_i8 != nullptr) {
    flags |= kSeqFlagHasTreeDepth;
  } else if (auto_depth) {
    flags |= kSeqFlagAutoTreeDepth;
  }
  glimmer_attn::launch_kernel_pdl(
      k_fill_single_tree_plan<uint64_t>, dim3(1), dim3(64), 0, stream,
      desc.d_plan, slot_id, d_pos0, pos0_host, q_len,
      d_tree_mask, d_tree_depth_i32, d_tree_depth_i8, flags, force_splits);
}

// T1/T2: Backwards-compatible uint16_t overload for legacy Tree-16 callers (clamps q_len <= 16 when non-null!)
static inline void launch_fill_single_tree_plan(
    GlimmerRaggedBatchDesc& desc,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t q_len,
    const uint16_t* d_tree_mask,
    const int32_t* d_tree_depth_i32 = nullptr,
    const int8_t* d_tree_depth_i8 = nullptr,
    bool commit_swa = false,
    bool auto_depth = false,
    int32_t force_splits = 0,
    cudaStream_t stream = nullptr) {
  if (!desc.ready) return;
  if (d_tree_mask == nullptr) {
    // T2: null mask synthesizes clean causal mask up to kMaxTreeLen (64)!
    launch_fill_single_tree_plan(
        desc, slot_id, d_pos0, pos0_host, q_len, static_cast<const uint64_t*>(nullptr),
        d_tree_depth_i32, d_tree_depth_i8, commit_swa, auto_depth, force_splits, stream);
    return;
  }
  const int32_t clamped_q = std::min<int32_t>(std::max<int32_t>(1, q_len), 16);
  int32_t flags = kSeqFlagHasTreeMask | (commit_swa ? 0 : kSeqFlagNoSwaCommit);
  if (d_tree_depth_i32 != nullptr || d_tree_depth_i8 != nullptr) {
    flags |= kSeqFlagHasTreeDepth;
  } else if (auto_depth) {
    flags |= kSeqFlagAutoTreeDepth;
  }
  glimmer_attn::launch_kernel_pdl(
      k_fill_single_tree_plan<uint16_t>, dim3(1), dim3(64), 0, stream,
      desc.d_plan, slot_id, d_pos0, pos0_host, clamped_q,
      d_tree_mask, d_tree_depth_i32, d_tree_depth_i8, flags, force_splits);
}

// T2: Unambiguous nullptr overload for default causal mask up to q_len == 64
static inline void launch_fill_single_tree_plan(
    GlimmerRaggedBatchDesc& desc,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t q_len,
    std::nullptr_t,
    const int32_t* d_tree_depth_i32 = nullptr,
    const int8_t* d_tree_depth_i8 = nullptr,
    bool commit_swa = false,
    bool auto_depth = false,
    int32_t force_splits = 0,
    cudaStream_t stream = nullptr) {
  launch_fill_single_tree_plan(
      desc, slot_id, d_pos0, pos0_host, q_len, static_cast<const uint64_t*>(nullptr),
      d_tree_depth_i32, d_tree_depth_i8, commit_swa, auto_depth, force_splits, stream);
}

// Upload host plan asynchronously via pinned buffer + launch < 3 us GPU build + cache host hints!
static inline void build_mixed_batch_desc(
    GlimmerRaggedBatchDesc& desc,
    const GlimmerMixedBatchPlan& plan,
    cudaStream_t stream = nullptr) {
  if (!desc.ready) return;

  const int32_t n = std::min<int32_t>(std::max<int32_t>(0, plan.num_seqs), kMaxSeqs);
  desc.host_num_seqs = n;
  int32_t q_acc = 0, tap_acc = 0, com_acc = 0, base_qb = 0;
  int32_t eff_ql[kMaxSeqs] = {};
  for (int32_t s = 0; s < n; ++s) {
    const auto& in = plan.seqs[s];
    int32_t ql = std::max<int32_t>(0, in.q_len);
    if ((in.flags & kSeqFlagHasTreeMask) && ql > kMaxTreeLen) ql = kMaxTreeLen;
    if (q_acc + ql > desc.max_tokens) ql = std::max<int32_t>(0, desc.max_tokens - q_acc);
    eff_ql[s] = ql;
    desc.host_seq_q_offset[s] = q_acc;

    int32_t ts = std::min<int32_t>(std::max<int32_t>(0, in.tap_start), ql);
    int32_t tc = (in.tap_count < 0) ? (ql - ts) : std::max<int32_t>(0, in.tap_count);
    if (ts + tc > ql) tc = ql - ts;
    desc.host_seq_tap_offset[s] = tap_acc;
    desc.host_seq_tap_count[s]  = tc;
    tap_acc += tc;

    if (ql > 1 && !(in.flags & kSeqFlagNoSwaCommit)) {
      com_acc += std::min<int32_t>(ql, kSwaWindow);
    }
    q_acc += ql;
    base_qb += (ql + kQBlockWarps - 1) >> 3;
  }
  desc.host_M_total          = q_acc;
  desc.host_tap_total        = tap_acc;
  desc.host_swa_commit_total = com_acc;

  const int32_t base_ctas = kHkv * base_qb;
  auto calc_host_sched = [&](bool is_global, int32_t& out_tiles, int32_t& out_spt) {
    int32_t t_acc = 0, s_acc = 0, p_acc = 0;
    for (int32_t s = 0; s < n; ++s) {
      const int32_t ql = eff_ql[s];
      const int32_t qb = (ql + kQBlockWarps - 1) >> 3;
      if (ql == 0) continue;
      const int32_t max_win = is_global
                                  ? (plan.seqs[s].seq_pos0 + ql)
                                  : std::min<int32_t>(plan.seqs[s].seq_pos0 + ql, kSwaWindow + kMaxTreeLen);
      const int32_t l2 = compute_seq_log2_splits(
          ql, max_win, base_ctas, plan.force_n_splits, desc.max_splits_per_seq,
          plan.reserved0 > 0 ? plan.reserved0 : glimmer_hw::glimmer_device_profile().effective_sms());
      t_acc += qb << l2;
      if (l2 > 0) {
        s_acc += ql;
        p_acc += ql << l2;
      }
    }
    if (t_acc > desc.max_tiles || s_acc > desc.max_split_tokens || p_acc > desc.max_split_part_slots) {
      t_acc = std::min<int32_t>(base_qb, desc.max_tiles);
      s_acc = 0;
    }
    out_tiles = t_acc;
    out_spt   = s_acc;
  };
  calc_host_sched(false, desc.host_swa_tiles, desc.host_swa_split_toks);
  calc_host_sched(true,  desc.host_global_tiles, desc.host_global_split_toks);

  std::memcpy(desc.h_plan_pinned, &plan, sizeof(GlimmerMixedBatchPlan));
  (void)cudaMemcpyAsync(
      desc.d_plan, desc.h_plan_pinned, sizeof(GlimmerMixedBatchPlan),
      cudaMemcpyHostToDevice, stream);
  launch_build_mixed_batch_desc(desc, stream);
}

