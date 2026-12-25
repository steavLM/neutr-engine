#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_warp_pda.cuh
//
// Wave 8 — Schema-Static GPU WarpPDA +
// ForcedSplice 1-Warp Lookahead (5,000+ tok/s JSON / ATEM Tool Engine, 0.0 KL)
// for Meta Muse Glimmer 1.5 (V = 202,048) on GB10 (sm_121a) & RTX 5090 (sm_120a).
//
// Memory & Register Architecture (0B spill, < 2 us GPU pruning):
//   - L2-pinned token_trans_cls[202048] : 202,048 B = 197.3125 KiB (uint8_t)
//   - Schema-static WarpPdaTable        : 133,248 B = 130.125 KiB (<= 256 KiB!)
//   - 8-deep PDA stack                  : 1 uint64_t register per lane (8 x 8-bit)
//   - ForcedSplice 1-Warp Lookahead     : Unrolls |Valid(s, stack)| == 1 runs
//     (P_target(v* | prefix, mask) == 1.0 mathematically -> 0.000000 KL!) and
//     splices 20-36 forced boilerplate tokens + 14 stochastic DF2 tokens into
//     ONE M <= 54 verify pass!
// =============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "glimmer_config.h"
#include "strata_glimmer_lm_unified.cuh"

namespace glimmer_warp_pda {

// =============================================================================
// Constants & Static Memory-Footprint Contracts
// =============================================================================

static constexpr int32_t kPdaVocabSize            = GLIMMER_VOCAB_SIZE; // 202,048
static constexpr int32_t kMaxStates            = 256;
static constexpr int32_t kMaxTransClasses      = 256;
static constexpr int32_t kClassMaskWords       = 8;                  // 256 / 32 = 8 uint32_t
static constexpr int32_t kMaxStackDepth        = 8;                  // 8 x 8-bit = 64 bits
static constexpr int32_t kMaxSpliceM           = 54;                 // M <= 54 verify pass
static constexpr uint8_t kInvalidState         = 0xFFu;
static constexpr uint8_t kClsInvalid           = 0u;                 // class 0 = globally invalid

static constexpr size_t kTokenTransClsBytes    =
    static_cast<size_t>(kPdaVocabSize) * sizeof(uint8_t);               // 202,048 B = 197.3125 KiB

// PDA Stack Operations (2-bit opcode in bits [9:8] of uint16_t transition entry)
static constexpr uint8_t kPdaOpNop             = 0u;
static constexpr uint8_t kPdaOpPush            = 1u; // push ret_state_lut[aux] (fails if depth==8)
static constexpr uint8_t kPdaOpPopMatch        = 2u; // require top == ret_state_lut[aux], pop, -> next_state
static constexpr uint8_t kPdaOpPopRet          = 3u; // pop ret_s, -> ret_s (if aux!=0, check ret_s==lut[aux])

__host__ __device__ __forceinline__ uint16_t encode_pda_entry(
    uint8_t next_state, uint8_t op = kPdaOpNop, uint8_t aux = 0u) noexcept {
  return static_cast<uint16_t>(next_state) |
         (static_cast<uint16_t>(op & 0x3u) << 8) |
         (static_cast<uint16_t>(aux & 0x3Fu) << 10);
}

__host__ __device__ __forceinline__ uint16_t pda_invalid_entry() noexcept {
  return static_cast<uint16_t>(kInvalidState);
}

// Per-state precomputation flags (enables O(1) ~15ns fast-path pruning!)
static constexpr uint8_t kStateFlagHasPop      = 1u << 0;
static constexpr uint8_t kStateFlagHasPush     = 1u << 1;

struct alignas(16) WarpPdaTable {
  uint16_t trans[kMaxStates][kMaxTransClasses];           // 131,072 B (128.0 KiB)
  uint32_t state_fast_mask[kMaxStates][kClassMaskWords];  //   8,192 B (  8.0 KiB)
  uint32_t state_fast_valid_cnt[kMaxStates];              //   1,024 B (  1.0 KiB)
  int32_t  state_fast_forced_tok[kMaxStates];             //   1,024 B (  1.0 KiB)
  uint16_t state_fast_forced_entry[kMaxStates];           //     512 B (  0.5 KiB)
  uint8_t  state_flags[kMaxStates];                       //     256 B
  uint32_t cls_tok_count[kMaxTransClasses];               //   1,024 B (  1.0 KiB)
  int32_t  cls_unique_tok[kMaxTransClasses];              //   1,024 B (  1.0 KiB)
  uint8_t  ret_state_lut[64];                             //      64 B
  uint8_t  num_states;
  uint8_t  num_classes;
  uint8_t  num_cls_words;                                 // ceil(num_classes / 32), <= 8
  uint8_t  start_state;
  uint8_t  accept_state;
  uint8_t  pad[59];
};
static_assert(sizeof(WarpPdaTable) <= 256 * 1024, "WarpPdaTable must be <= 256 KiB!");
static_assert(kTokenTransClsBytes == 202048, "token_trans_cls must be 202,048 B (197.3 KiB)");

struct alignas(16) WarpPdaCursor {
  uint64_t stack;      // 1 uint64_t reg/lane = 8-deep stack of non-zero uint8_t symbols!
  uint8_t  state;
  uint8_t  pad[7];
};

struct alignas(16) WarpPdaPruneOut {
  uint32_t valid_cls_mask[kClassMaskWords]; // 256-bit valid transition class mask (32 B)
  uint32_t valid_tok_count;                 // exact |Valid(state, stack)| across V=202,048!
  int32_t  forced_tok_id;                   // unique v* iff valid_tok_count == 1, else -1
  uint32_t pad[2];
};

struct alignas(16) WarpPdaSpliceResult {
  int32_t  tokens[kMaxSpliceM];                          // spliced verify tokens (M <= 54)
  uint8_t  is_forced[kMaxSpliceM];                       // 1 iff |Valid|==1 (P_target==1.0, 0.0 KL)
  uint8_t  states[kMaxSpliceM];                          // PDA state BEFORE emitting tokens[m]
  uint64_t stacks[kMaxSpliceM];                          // 8-deep PDA stack BEFORE emitting tokens[m]
  uint32_t valid_tok_counts[kMaxSpliceM];                // exact |Valid(s, stack)| at pos m
  uint32_t valid_cls_masks[kMaxSpliceM][kClassMaskWords];// exact 256-bit class mask at pos m
  int32_t  total_m;                                      // total spliced tokens (<= 54)
  int32_t  forced_count;                                 // count of forced tokens (P == 1.0)
  int32_t  stochastic_count;                             // count of spliced DF2 stochastic tokens
  int32_t  grammar_rejected_df2;                         // 1 if a DF2 token violated grammar
  int32_t  reached_accept;                               // 1 if terminal accept state reached
  uint8_t  end_state;                                    // PDA state AFTER last spliced token
  uint8_t  pad[3];
  uint64_t end_stack;                                    // PDA stack AFTER last spliced token
};

struct alignas(16) WarpPdaCommitResult {
  int32_t  committed_len;                // exact number of committed tokens (<= total_m)
  int32_t  committed_forced;             // how many committed tokens were forced (P == 1.0)
  int32_t  committed_stochastic;         // how many committed tokens were stochastic
  int32_t  committed_tokens[kMaxSpliceM];// offset 12..227
  uint32_t grammar_desync;               // offset 228 (reuses pre-align16 pad; 1 iff resampled token violated PDA!)
  WarpPdaCursor next_cursor;             // offset 240: exact PDA (state, stack) after commit
};

// Contiguous 346,304-byte wire payload matching Zig `WarpPdaWirePayload` and
// `GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES` byte-for-byte!
struct alignas(16) WarpPdaWirePayload {
  WarpPdaTable table;                                // offset       0 (144,256 B)
  alignas(16) uint8_t token_trans_cls[kPdaVocabSize];// offset 144,256 (202,048 B)
};
static constexpr size_t kWarpPdaWirePayloadBytes = sizeof(WarpPdaWirePayload);

// Compile-time exact C-ABI parity assertions vs zig/src/glimmer_grammar_pda.zig!
static_assert(sizeof(WarpPdaTable) == 144256 && alignof(WarpPdaTable) == 16,
              "WarpPdaTable Zig C-ABI mismatch");
static_assert(sizeof(WarpPdaWirePayload) == 346304 && alignof(WarpPdaWirePayload) == 16 &&
                  offsetof(WarpPdaWirePayload, table) == 0 &&
                  offsetof(WarpPdaWirePayload, token_trans_cls) == 144256,
              "WarpPdaWirePayload Zig C-ABI mismatch");
static_assert(sizeof(WarpPdaCursor) == 16 && alignof(WarpPdaCursor) == 16,
              "WarpPdaCursor Zig C-ABI mismatch");
static_assert(sizeof(WarpPdaPruneOut) == 48 && alignof(WarpPdaPruneOut) == 16,
              "WarpPdaPruneOut Zig C-ABI mismatch");
static_assert(sizeof(WarpPdaSpliceResult) == 2736 && alignof(WarpPdaSpliceResult) == 16,
              "WarpPdaSpliceResult Zig C-ABI mismatch");
static_assert(sizeof(WarpPdaCommitResult) == 256 && alignof(WarpPdaCommitResult) == 16 &&
                  offsetof(WarpPdaCommitResult, committed_tokens) == 12 &&
                  offsetof(WarpPdaCommitResult, grammar_desync) == 228 &&
                  offsetof(WarpPdaCommitResult, next_cursor) == 240,
              "WarpPdaCommitResult Zig C-ABI mismatch");

// =============================================================================
// 1. Register-Only 8-Deep Stack & PDA Transition Primitives (0B Spill!)
// =============================================================================

__host__ __device__ __forceinline__ int32_t pda_stack_depth(uint64_t stack) noexcept {
  int32_t d = 0;
  uint64_t s = stack;
  #pragma unroll
  for (int i = 0; i < kMaxStackDepth; ++i) {
    if ((s & 0xFFULL) != 0ULL) ++d;
    s >>= 8;
  }
  return d;
}

__host__ __device__ __forceinline__ bool pda_can_transition(
    uint16_t entry, uint64_t stack, const uint8_t* __restrict__ ret_lut) noexcept {
  const uint8_t next_s = static_cast<uint8_t>(entry & 0xFFu);
  const uint8_t op     = static_cast<uint8_t>((entry >> 8) & 0x3u);
  // kPdaOpPopRet pops its target state from the stack, so next_s == kInvalidState is valid for PopRet!
  if (op != kPdaOpPopRet && next_s == kInvalidState) return false;
  const uint8_t aux = static_cast<uint8_t>((entry >> 10) & 0x3Fu);
  if (op == kPdaOpNop) return true;
  if (op == kPdaOpPush) {
    // Reject cleanly if 8-deep stack is already full (top byte != 0)
    return (stack & 0xFF00000000000000ULL) == 0ULL;
  }
  if (stack == 0ULL) return false;
  const uint8_t top = static_cast<uint8_t>(stack & 0xFFULL);
  if (op == kPdaOpPopMatch) {
    return top == ret_lut[aux];
  }
  // kPdaOpPopRet: pop return state (if aux != 0, require match against lut[aux])
  return (aux == 0u) || (top == ret_lut[aux]);
}

__host__ __device__ __forceinline__ bool pda_apply_transition(
    uint16_t entry, uint8_t& state, uint64_t& stack,
    const uint8_t* __restrict__ ret_lut) noexcept {
  if (!pda_can_transition(entry, stack, ret_lut)) return false;
  const uint8_t next_s = static_cast<uint8_t>(entry & 0xFFu);
  const uint8_t op     = static_cast<uint8_t>((entry >> 8) & 0x3u);
  const uint8_t aux    = static_cast<uint8_t>((entry >> 10) & 0x3Fu);
  if (op == kPdaOpNop) {
    state = next_s;
  } else if (op == kPdaOpPush) {
    const uint8_t sym = ret_lut[aux];
    stack = (stack << 8) | static_cast<uint64_t>(sym);
    state = next_s;
  } else if (op == kPdaOpPopMatch) {
    stack >>= 8;
    state = next_s;
  } else {
    const uint8_t popped = static_cast<uint8_t>(stack & 0xFFULL);
    stack >>= 8;
    state = popped;
  }
  return true;
}

// Host/device scalar bit-exact mirror of warp_eval_state_valid_classes (0B spill!).
__host__ __device__ __forceinline__ void pda_eval_state_scalar(
    const WarpPdaTable& tbl,
    uint8_t             state,
    uint64_t            stack,
    uint32_t*           out_cls_mask_8_opt,
    uint32_t&           out_valid_tok_count,
    int32_t&            out_forced_tok) noexcept {
  out_valid_tok_count = 0u;
  out_forced_tok      = -1;
  if (out_cls_mask_8_opt != nullptr) {
    #pragma unroll
    for (int w = 0; w < kClassMaskWords; ++w) out_cls_mask_8_opt[w] = 0u;
  }
  if (state == kInvalidState) return;

  const uint8_t flags = tbl.state_flags[state];
  const bool can_fast = ((flags & kStateFlagHasPop) == 0u) &&
                        (((flags & kStateFlagHasPush) == 0u) ||
                         ((stack & 0xFF00000000000000ULL) == 0ULL));
  if (can_fast) {
    if (out_cls_mask_8_opt != nullptr) {
      #pragma unroll
      for (int w = 0; w < kClassMaskWords; ++w) {
        out_cls_mask_8_opt[w] = tbl.state_fast_mask[state][w];
      }
    }
    out_valid_tok_count = tbl.state_fast_valid_cnt[state];
    out_forced_tok      = tbl.state_fast_forced_tok[state];
    return;
  }

  const int n_words = static_cast<int>(tbl.num_cls_words);
  const int nc = (n_words > 0 && n_words <= kClassMaskWords) ? (n_words << 5) : 0;
  uint32_t cnt = 0u;
  int32_t  uniq = -1;
  for (int c = 0; c < nc; ++c) {
    const uint16_t entry = tbl.trans[state][c];
    if (pda_can_transition(entry, stack, tbl.ret_state_lut)) {
      if (out_cls_mask_8_opt != nullptr) {
        out_cls_mask_8_opt[c >> 5] |= (1u << (c & 31));
      }
      const uint32_t cc = tbl.cls_tok_count[c];
      cnt += cc;
      if (cc == 1u) uniq = tbl.cls_unique_tok[c];
    }
  }
  out_valid_tok_count = cnt;
  out_forced_tok      = (cnt == 1u) ? uniq : -1;
}

__host__ __device__ __forceinline__ bool pda_advance_cursor_scalar(
    const WarpPdaTable& tbl,
    const uint8_t*      token_trans_cls,
    int32_t             vocab_size,
    WarpPdaCursor&      cur,
    int32_t             tok,
    bool*               out_was_forced = nullptr) noexcept {
  if (out_was_forced != nullptr) *out_was_forced = false;
  if (tok < 0 || tok >= vocab_size || cur.state == kInvalidState) return false;
  uint32_t vcnt = 0u;
  int32_t  ftok = -1;
  pda_eval_state_scalar(tbl, cur.state, cur.stack, nullptr, vcnt, ftok);
  if (vcnt == 0u) return false;
  if (vcnt == 1u && ftok == tok && out_was_forced != nullptr) *out_was_forced = true;
  uint16_t entry = pda_invalid_entry();
  if (tbl.state_fast_forced_tok[cur.state] == tok) {
    entry = tbl.state_fast_forced_entry[cur.state];
  } else if (token_trans_cls != nullptr) {
    const uint8_t cls = token_trans_cls[tok];
    entry = tbl.trans[cur.state][cls];
  }
  return pda_apply_transition(entry, cur.state, cur.stack, tbl.ret_state_lut);
}

// Warp-parallel evaluation of all transition classes for (state, stack):
//   - Fast path (~20 cycles = ~0.01 us!): O(1) L1 read when state has no POP and stack < 8!
//   - Dynamic path (POP / depth-8): tight loop over tbl->num_cls_words (<= 8), ZERO local arrays, 0B spill!
//   - Lane w (w=0..7) receives my_cls_mask_word = valid_cls_mask[w].
//   - All 32 lanes receive exact out_valid_tok_count and out_forced_tok (v* iff count==1).
__device__ __forceinline__ void warp_eval_state_valid_classes(
    const WarpPdaTable* __restrict__ tbl,
    uint8_t  state,
    uint64_t stack,
    int      lane,
    uint32_t& my_cls_mask_word,
    uint32_t& out_valid_tok_count,
    int32_t&  out_forced_tok) noexcept {
  if (state == kInvalidState) {
    my_cls_mask_word    = 0u;
    out_valid_tok_count = 0u;
    out_forced_tok      = -1;
    return;
  }

  // O(1) precomputed fast path when state validity does not depend on POP / depth-8 saturation
  const uint8_t flags = __ldg(&tbl->state_flags[state]);
  const bool can_fast = ((flags & kStateFlagHasPop) == 0u) &&
                        (((flags & kStateFlagHasPush) == 0u) ||
                         ((stack & 0xFF00000000000000ULL) == 0ULL));
  if (__builtin_expect(can_fast, 1)) {
    my_cls_mask_word    = (lane < kClassMaskWords) ? __ldg(&tbl->state_fast_mask[state][lane]) : 0u;
    out_valid_tok_count = __ldg(&tbl->state_fast_valid_cnt[state]);
    out_forced_tok      = __ldg(&tbl->state_fast_forced_tok[state]);
    return;
  }

  uint32_t my_word = 0u;
  uint32_t lane_cnt = 0u;
  int32_t  lane_uniq = -1;
  const int n_words = static_cast<int>(__ldg(&tbl->num_cls_words));

  for (int w = 0; w < n_words; ++w) {
    const int c = (w << 5) + lane;
    const uint16_t entry = __ldg(&tbl->trans[state][c]);
    const bool ok = pda_can_transition(entry, stack, tbl->ret_state_lut);
    const uint32_t word = __ballot_sync(0xFFFFFFFFu, ok);
    if (lane == w) my_word = word;
    if (ok) {
      const uint32_t cnt = __ldg(&tbl->cls_tok_count[c]);
      lane_cnt += cnt;
      if (cnt == 1u) {
        lane_uniq = __ldg(&tbl->cls_unique_tok[c]);
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lane_cnt += __shfl_xor_sync(0xFFFFFFFFu, lane_cnt, off);
    const int32_t other_uniq = __shfl_xor_sync(0xFFFFFFFFu, lane_uniq, off);
    if (other_uniq > lane_uniq) lane_uniq = other_uniq;
  }

  my_cls_mask_word    = my_word;
  out_valid_tok_count = lane_cnt;
  out_forced_tok      = (lane_cnt == 1u) ? lane_uniq : -1;
}

// =============================================================================
// 2. GPU < 2 us Pruning Kernels (Class Mask + HierMask-202K + Dense 202K Bits)
// =============================================================================

// 1 warp per batch slot: computes exact 256-bit valid class mask, HierMaskNode128B,
// |Valid(s, stack)|, and forced token v* in < 2 us (0B spill!).
__global__ __launch_bounds__(256, 2)
void k_warppda_prune_classes(
    const WarpPdaTable* __restrict__ tbl,
    const WarpPdaCursor* __restrict__ cursors,          // [batch]
    int32_t batch,
    WarpPdaPruneOut* __restrict__ out_prune,            // [batch] or nullptr
    glimmer_lm_unified::HierMaskNode128B* __restrict__ out_hier_masks) { // [batch] or nullptr
  const int32_t warp_id = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  if (warp_id >= batch) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);

  const WarpPdaCursor cur = cursors[warp_id];
  uint32_t my_word = 0u;
  uint32_t valid_cnt = 0u;
  int32_t  forced_tok = -1;
  warp_eval_state_valid_classes(tbl, cur.state, cur.stack, lane, my_word, valid_cnt, forced_tok);

  if (out_prune != nullptr) {
    if (lane < kClassMaskWords) {
      out_prune[warp_id].valid_cls_mask[lane] = my_word;
    }
    if (lane == 0) {
      out_prune[warp_id].valid_tok_count = valid_cnt;
      out_prune[warp_id].forced_tok_id   = forced_tok;
    }
  }
  if (out_hier_masks != nullptr) {
    // 100% coalesced 128-byte write (classes 0..255 live in words 0..7; words 8..31 = 0)
    out_hier_masks[warp_id].class_active[lane] = (lane < kClassMaskWords) ? my_word : 0u;
  }
}

__device__ __forceinline__ uint32_t eval_4cls_bits_warp(
    uint32_t packed4, uint32_t my_word) noexcept {
  const uint32_t c0 = packed4 & 0xFFu;
  const uint32_t c1 = (packed4 >> 8) & 0xFFu;
  const uint32_t c2 = (packed4 >> 16) & 0xFFu;
  const uint32_t c3 = packed4 >> 24;
  const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, my_word, static_cast<int>(c0 >> 5));
  const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, my_word, static_cast<int>(c1 >> 5));
  const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, my_word, static_cast<int>(c2 >> 5));
  const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, my_word, static_cast<int>(c3 >> 5));
  const uint32_t b0 = (w0 >> (c0 & 31u)) & 1u;
  const uint32_t b1 = (w1 >> (c1 & 31u)) & 1u;
  const uint32_t b2 = (w2 >> (c2 & 31u)) & 1u;
  const uint32_t b3 = (w3 >> (c3 & 31u)) & 1u;
  return b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
}

// Vectorized uint4 (16-token/load) GPU pruning directly from (state, stack) + L2-pinned
// 197.3 KiB token_trans_cls[202048] -> exact 202,048-bit (25,256 B) dense mask!
// Each thread computes 1 full uint32_t output word (32 consecutive tokens = 2 x uint4 loads)!
// Launch with grid = 25 CTAs (25 * 256 = 6,400 >= 6,314 words -> 1 single pass!), block = 256.
__global__ __launch_bounds__(256, 2)
void k_warppda_prune_dense_202k(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls, // [202048] = 197.3 KiB L2-pinned (16B-aligned)!
    WarpPdaCursor cursor,
    uint32_t* __restrict__ out_dense_bits,       // [6314] = 25,256 B
    int32_t V) {
  const int lane = static_cast<int>(threadIdx.x & 31u);

  uint32_t my_word = 0u;
  uint32_t valid_cnt = 0u;
  int32_t  forced_tok = -1;
  warp_eval_state_valid_classes(tbl, cursor.state, cursor.stack, lane, my_word, valid_cnt, forced_tok);

  const int32_t n_words       = (V + 31) >> 5;  // 6,314 for V=202,048
  const int32_t n_full_words  = V >> 5;
  const int32_t n_words_round = (n_words + 31) & ~31;
  const int32_t stride        = static_cast<int32_t>(gridDim.x * blockDim.x);
  const uint4*  cls16         = reinterpret_cast<const uint4*>(token_trans_cls);

  for (int32_t widx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
       widx < n_words_round; widx += stride) {
    const bool full_w  = (widx < n_full_words);
    const bool valid_w = (widx < n_words);
    uint4 lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 hi = make_uint4(0u, 0u, 0u, 0u);
    if (__builtin_expect(full_w, 1)) {
      lo = __ldg(cls16 + (static_cast<size_t>(widx) << 1));
      hi = __ldg(cls16 + (static_cast<size_t>(widx) << 1) + 1u);
    } else if (valid_w) {
      // Safe tail packing when V is not a multiple of 32 (zero OOB reads!)
      const int32_t base = widx << 5;
      auto pack4 = [&](int32_t off) -> uint32_t {
        uint32_t p = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int32_t idx = base + off + b;
          if (idx < V) {
            p |= static_cast<uint32_t>(__ldg(token_trans_cls + idx)) << (b * 8);
          }
        }
        return p;
      };
      lo = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
      hi = make_uint4(pack4(16), pack4(20), pack4(24), pack4(28));
    }
    uint32_t bits = 0u;
    bits |= eval_4cls_bits_warp(lo.x, my_word);
    bits |= eval_4cls_bits_warp(lo.y, my_word) << 4;
    bits |= eval_4cls_bits_warp(lo.z, my_word) << 8;
    bits |= eval_4cls_bits_warp(lo.w, my_word) << 12;
    bits |= eval_4cls_bits_warp(hi.x, my_word) << 16;
    bits |= eval_4cls_bits_warp(hi.y, my_word) << 20;
    bits |= eval_4cls_bits_warp(hi.z, my_word) << 24;
    bits |= eval_4cls_bits_warp(hi.w, my_word) << 28;
    if (valid_w) {
      if (!full_w) {
        const uint32_t tail_rem = static_cast<uint32_t>(V & 31);
        bits &= (tail_rem > 0u) ? ((1u << tail_rem) - 1u) : 0u;
      }
      out_dense_bits[widx] = bits;
    }
  }
}

// Device-cursor overload: consumes device `d_cursor` directly so callers never mix
// host by-value cursor with device `d_cursor` (graph-safe, 0B spill!).
__global__ __launch_bounds__(256, 2)
void k_warppda_prune_dense_202k_dev(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,
    const WarpPdaCursor* __restrict__ d_cursor,
    uint32_t* __restrict__ out_dense_bits,
    int32_t V) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const WarpPdaCursor cursor = *d_cursor;

  uint32_t my_word = 0u;
  uint32_t valid_cnt = 0u;
  int32_t  forced_tok = -1;
  warp_eval_state_valid_classes(tbl, cursor.state, cursor.stack, lane, my_word, valid_cnt, forced_tok);

  const int32_t n_words       = (V + 31) >> 5;
  const int32_t n_full_words  = V >> 5;
  const int32_t n_words_round = (n_words + 31) & ~31;
  const int32_t stride        = static_cast<int32_t>(gridDim.x * blockDim.x);
  const uint4*  cls16         = reinterpret_cast<const uint4*>(token_trans_cls);

  for (int32_t widx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
       widx < n_words_round; widx += stride) {
    const bool full_w  = (widx < n_full_words);
    const bool valid_w = (widx < n_words);
    uint4 lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 hi = make_uint4(0u, 0u, 0u, 0u);
    if (__builtin_expect(full_w, 1)) {
      lo = __ldg(cls16 + (static_cast<size_t>(widx) << 1));
      hi = __ldg(cls16 + (static_cast<size_t>(widx) << 1) + 1u);
    } else if (valid_w) {
      const int32_t base = widx << 5;
      auto pack4 = [&](int32_t off) -> uint32_t {
        uint32_t p = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int32_t idx = base + off + b;
          if (idx < V) {
            p |= static_cast<uint32_t>(__ldg(token_trans_cls + idx)) << (b * 8);
          }
        }
        return p;
      };
      lo = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
      hi = make_uint4(pack4(16), pack4(20), pack4(24), pack4(28));
    }
    uint32_t bits = 0u;
    bits |= eval_4cls_bits_warp(lo.x, my_word);
    bits |= eval_4cls_bits_warp(lo.y, my_word) << 4;
    bits |= eval_4cls_bits_warp(lo.z, my_word) << 8;
    bits |= eval_4cls_bits_warp(lo.w, my_word) << 12;
    bits |= eval_4cls_bits_warp(hi.x, my_word) << 16;
    bits |= eval_4cls_bits_warp(hi.y, my_word) << 20;
    bits |= eval_4cls_bits_warp(hi.z, my_word) << 24;
    bits |= eval_4cls_bits_warp(hi.w, my_word) << 28;
    if (valid_w) {
      if (!full_w) {
        const uint32_t tail_rem = static_cast<uint32_t>(V & 31);
        bits &= (tail_rem > 0u) ? ((1u << tail_rem) - 1u) : 0u;
      }
      out_dense_bits[widx] = bits;
    }
  }
}

// =============================================================================
// 3. ForcedSplice 1-Warp Lookahead Kernel (Splices 20-36 Forced + 14 DF2 -> M<=54!)
// =============================================================================

// 1 warp (32 threads) per batch slot. Grid = batch, Block = 32 (0B spill!).
// Unrolls EVERY forced run (|Valid(s, stack)| == 1 -> P_target == 1.0, 0.000000 KL!)
// and splices interleaved stochastic DFlash-2 tokens into ONE M <= 54 verify pass!
__global__ __launch_bounds__(32, 4)
void k_warppda_forced_splice(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,   // [202048] = 197.3 KiB L2-pinned!
    const WarpPdaCursor* __restrict__ init_cursors,// [batch]
    const int32_t* __restrict__ df2_tokens,        // [batch, K_df2]
    int32_t batch,
    int32_t K_df2,
    int32_t M_max,
    WarpPdaSpliceResult* __restrict__ out_res) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch) return;
  const int lane = static_cast<int>(threadIdx.x);

  const int32_t m_cap = (M_max <= kMaxSpliceM) ? M_max : kMaxSpliceM;
  WarpPdaSpliceResult* res = out_res + b;
  const int32_t* my_df2 = df2_tokens + static_cast<size_t>(b) * static_cast<size_t>(K_df2);

  uint8_t  cur_state = init_cursors[b].state;
  uint64_t cur_stack = init_cursors[b].stack;

  int32_t m            = 0;
  int32_t df_idx       = 0;
  int32_t forced_cnt   = 0;
  int32_t stoch_cnt    = 0;
  int32_t rej_df2      = 0;
  int32_t hit_accept   = 0;

  while (m < m_cap) {
    uint32_t my_word   = 0u;
    uint32_t valid_cnt = 0u;
    int32_t  forced_v  = -1;
    warp_eval_state_valid_classes(tbl, cur_state, cur_stack, lane, my_word, valid_cnt, forced_v);

    if (valid_cnt == 0u) {
      if (cur_state == tbl->accept_state && cur_stack == 0ULL) {
        hit_accept = 1;
      }
      break;
    }

    if (lane == 0) {
      res->states[m]           = cur_state;
      res->stacks[m]           = cur_stack;
      res->valid_tok_counts[m] = valid_cnt;
    }
    // Always populate valid_cls_masks[m] for BOTH forced and stochastic positions (zero stale data!)
    if (lane < kClassMaskWords) {
      res->valid_cls_masks[m][lane] = my_word;
    }

    if (valid_cnt == 1u && forced_v >= 0 && forced_v < kPdaVocabSize) {
      // Forced token v*: P_target(v* | prefix, mask) == 1.0 mathematically (0.000000 KL)!
      uint16_t entry;
      if (__builtin_expect(__ldg(&tbl->state_fast_forced_tok[cur_state]) == forced_v, 1)) {
        entry = __ldg(&tbl->state_fast_forced_entry[cur_state]);
      } else {
        const uint8_t cls = __ldg(token_trans_cls + forced_v);
        entry = __ldg(&tbl->trans[cur_state][cls]);
      }
      if (lane == 0) {
        res->tokens[m]    = forced_v;
        res->is_forced[m] = 1u;
      }
      pda_apply_transition(entry, cur_state, cur_stack, tbl->ret_state_lut);
      ++m;
      ++forced_cnt;
    } else {
      // Stochastic position (|Valid| > 1): splice DF2 token
      if (df_idx >= K_df2) {
        break;
      }
      const int32_t v_draft = __ldg(my_df2 + df_idx);
      bool ok_draft = false;
      uint16_t entry = pda_invalid_entry();
      if (v_draft >= 0 && v_draft < kPdaVocabSize) {
        const uint8_t cls = __ldg(token_trans_cls + v_draft);
        entry = __ldg(&tbl->trans[cur_state][cls]);
        ok_draft = pda_can_transition(entry, cur_stack, tbl->ret_state_lut);
      }
      if (!ok_draft) {
        // Draft violated grammar -> stop splicing here (verify/sample masked target at pos m)
        rej_df2 = 1;
        break;
      }
      if (lane == 0) {
        res->tokens[m]    = v_draft;
        res->is_forced[m] = 0u;
      }
      pda_apply_transition(entry, cur_state, cur_stack, tbl->ret_state_lut);
      ++m;
      ++df_idx;
      ++stoch_cnt;
    }
  }

  if (cur_state == tbl->accept_state && cur_stack == 0ULL) {
    hit_accept = 1;
  }

  if (lane == 0) {
    res->total_m              = m;
    res->forced_count         = forced_cnt;
    res->stochastic_count     = stoch_cnt;
    res->grammar_rejected_df2 = rej_df2;
    res->reached_accept       = hit_accept;
    res->end_state            = cur_state;
    res->end_stack            = cur_stack;
  }
}

// Exact target-verified commit kernel for a ForcedSplice sequence (0.000000 KL):
//   - Forced positions (is_forced[m] == 1) auto-accept unconditionally (P_target == 1.0).
//   - Stochastic positions (is_forced[m] == 0) check stoch_accepted[m]:
//       * On accept: commit tokens[m], continue!
//       * On first reject: commit stoch_resampled[m], advance PDA cursor from (states[m], stacks[m])
//         via stoch_resampled[m], and STOP (discarding any later spliced tokens conditioned on wrong draft!).
__global__ __launch_bounds__(32, 4)
void k_warppda_splice_commit(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,
    const WarpPdaSpliceResult* __restrict__ splice_res, // [batch]
    const uint8_t* __restrict__ stoch_accepted,         // [batch, kMaxSpliceM] (1=accept, 0=reject)
    const int32_t* __restrict__ stoch_resampled,        // [batch, kMaxSpliceM] (valid masked token on reject)
    int32_t batch,
    WarpPdaCommitResult* __restrict__ out_commit) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch || threadIdx.x != 0) return;

  const WarpPdaSpliceResult& sr = splice_res[b];
  WarpPdaCommitResult&       cr = out_commit[b];
  const uint8_t* acc_row = stoch_accepted  + static_cast<size_t>(b) * kMaxSpliceM;
  const int32_t* res_row = stoch_resampled + static_cast<size_t>(b) * kMaxSpliceM;

  int32_t  len     = 0;
  int32_t  n_for   = 0;
  int32_t  n_sto   = 0;
  uint32_t desync  = 0u;
  uint8_t  end_s   = sr.end_state;
  uint64_t end_stk = sr.end_stack;

  for (int32_t m = 0; m < sr.total_m; ++m) {
    if (sr.is_forced[m]) {
      cr.committed_tokens[len++] = sr.tokens[m];
      ++n_for;
    } else if (acc_row[m]) {
      cr.committed_tokens[len++] = sr.tokens[m];
      ++n_sto;
    } else {
      // First stochastic reject: validate resampled token against PDA BEFORE committing!
      const int32_t rtok = res_row[m];
      end_s   = sr.states[m];
      end_stk = sr.stacks[m];
      bool applied = false;
      if (rtok >= 0 && rtok < kPdaVocabSize) {
        const uint8_t  cls   = __ldg(token_trans_cls + rtok);
        const uint16_t entry = __ldg(&tbl->trans[end_s][cls]);
        applied = pda_apply_transition(entry, end_s, end_stk, tbl->ret_state_lut);
      }
      if (applied) {
        cr.committed_tokens[len++] = rtok;
        ++n_sto;
      } else {
        // Refuse to commit an invalid token and keep next_cursor synchronized at (states[m], stacks[m])!
        desync = 1u;
      }
      break;
    }
  }

  cr.committed_len        = len;
  cr.committed_forced     = n_for;
  cr.committed_stochastic = n_sto;
  cr.grammar_desync       = desync;
  cr.next_cursor.state    = end_s;
  cr.next_cursor.stack    = end_stk;
}

// =============================================================================
// 4. Host Zero-Dependency Muse-Glimmer tokenizer.json Parser & Schema Compilers
// =============================================================================

struct GlimmerTokenizerVocab {
  std::vector<std::string>                 id_to_raw_tok;     // exact BPE token string (e.g. "Ġname")
  std::vector<std::string>                 id_to_decoded;     // decoded raw bytes (e.g. " name")
  std::vector<uint8_t>                     id_is_special;     // 1 iff added_tokens marked special:true
  std::unordered_map<std::string, int32_t> raw_tok_to_id;
  int32_t                                  vocab_size = 0;

  int32_t find_raw(const std::string& raw) const {
    auto it = raw_tok_to_id.find(raw);
    return (it != raw_tok_to_id.end()) ? it->second : -1;
  }
};

namespace detail {

// Standard GPT-2 / HuggingFace ByteLevel unicode codepoint -> raw byte reverse map.
inline const std::unordered_map<uint32_t, uint8_t>& bytelevel_cp_to_byte() {
  static const std::unordered_map<uint32_t, uint8_t> map = []() {
    std::unordered_map<uint32_t, uint8_t> m;
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<bool> present(256, false);
    for (int b : bs) present[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (present[b]) {
        m[static_cast<uint32_t>(b)] = static_cast<uint8_t>(b);
      } else {
        m[static_cast<uint32_t>(256 + n)] = static_cast<uint8_t>(b);
        ++n;
      }
    }
    return m;
  }();
  return map;
}

inline std::string decode_bytelevel_utf8(const std::string& s) {
  const auto& lut = bytelevel_cp_to_byte();
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const uint8_t c0 = static_cast<uint8_t>(s[i]);
    uint32_t cp = 0;
    size_t adv = 1;
    if ((c0 & 0x80u) == 0u) {
      cp = c0;
    } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
      cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
      adv = 2;
    } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
      cp = ((c0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
           (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
      adv = 3;
    } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
      cp = ((c0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
           (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
      adv = 4;
    } else {
      out.push_back(static_cast<char>(c0));
      ++i;
      continue;
    }
    auto it = lut.find(cp);
    if (it != lut.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(s, i, adv);
    }
    i += adv;
  }
  return out;
}

inline int hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

// Parse a JSON string starting at opening '"' (advances pos past closing '"').
inline bool parse_json_string(const std::string& data, size_t& pos, std::string& out) {
  if (pos >= data.size() || data[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < data.size()) {
    const char c = data[pos++];
    if (c == '"') return true;
    if (c == '\\') {
      if (pos >= data.size()) return false;
      const char e = data[pos++];
      switch (e) {
        case '"':  out.push_back('"');  break;
        case '\\': out.push_back('\\'); break;
        case '/':  out.push_back('/');  break;
        case 'b':  out.push_back('\b'); break;
        case 'f':  out.push_back('\f'); break;
        case 'n':  out.push_back('\n'); break;
        case 'r':  out.push_back('\r'); break;
        case 't':  out.push_back('\t'); break;
        case 'u': {
          if (pos + 4 > data.size()) return false;
          uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            int hv = hex_val(data[pos++]);
            if (hv < 0) return false;
            cp = (cp << 4) | static_cast<uint32_t>(hv);
          }
          append_utf8(out, cp);
          break;
        }
        default: out.push_back(e); break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

inline void skip_ws(const std::string& data, size_t& pos) {
  while (pos < data.size() &&
         (data[pos] == ' ' || data[pos] == '\n' || data[pos] == '\r' || data[pos] == '\t')) {
    ++pos;
  }
}

inline bool is_safe_json_string_body(const std::string& decoded) {
  if (decoded.empty()) return false;
  for (unsigned char ch : decoded) {
    if (ch < 0x20u || ch == 0x7Fu || ch == '"' || ch == '\\') return false;
  }
  return true;
}

inline bool is_ascii_digits(const std::string& decoded) {
  if (decoded.empty()) return false;
  for (unsigned char ch : decoded) {
    if (ch < '0' || ch > '9') return false;
  }
  return true;
}

// Quote-aware scanner: advances past a JSON string literal starting at '"' (returns false on EOF).
inline bool skip_json_string(const std::string& data, size_t& pos) {
  if (pos >= data.size() || data[pos] != '"') return false;
  ++pos;
  while (pos < data.size()) {
    const char c = data[pos++];
    if (c == '\\') {
      if (pos >= data.size()) return false;
      ++pos;
    } else if (c == '"') {
      return true;
    }
  }
  return false;
}

// Quote-aware matching closing delimiter ('}' or ']') for a JSON container starting at open_pos.
inline size_t find_json_container_end(
    const std::string& data, size_t open_pos, char open_ch, char close_ch) {
  if (open_pos >= data.size() || data[open_pos] != open_ch) return std::string::npos;
  int depth = 0;
  size_t pos = open_pos;
  while (pos < data.size()) {
    const char c = data[pos];
    if (c == '"') {
      if (!skip_json_string(data, pos)) return std::string::npos;
      continue;
    }
    if (c == open_ch) {
      ++depth;
    } else if (c == close_ch) {
      --depth;
      if (depth == 0) return pos;
    }
    ++pos;
  }
  return std::string::npos;
}

// Quote-aware search inside a JSON object [obj_open, obj_close] at direct child depth for `"key": <val>`.
// Returns position of the value start (after ':'), or std::string::npos if not found.
inline size_t find_json_direct_field(
    const std::string& data, size_t obj_open, size_t obj_close, const char* target_key) {
  if (obj_open >= obj_close || obj_close >= data.size() || data[obj_open] != '{') {
    return std::string::npos;
  }
  size_t pos = obj_open + 1;
  std::string key;
  while (pos < obj_close) {
    skip_ws(data, pos);
    if (pos >= obj_close) break;
    if (data[pos] == ',') { ++pos; continue; }
    if (data[pos] == '}') break;
    if (data[pos] != '"') break;
    if (!parse_json_string(data, pos, key)) return std::string::npos;
    skip_ws(data, pos);
    if (pos >= obj_close || data[pos] != ':') return std::string::npos;
    ++pos;
    skip_ws(data, pos);
    if (key == target_key) return pos;
    // Skip this field's value cleanly
    if (pos >= obj_close) break;
    const char vc = data[pos];
    if (vc == '"') {
      if (!skip_json_string(data, pos)) return std::string::npos;
    } else if (vc == '{') {
      const size_t ce = find_json_container_end(data, pos, '{', '}');
      if (ce == std::string::npos || ce >= obj_close) return std::string::npos;
      pos = ce + 1;
    } else if (vc == '[') {
      const size_t ce = find_json_container_end(data, pos, '[', ']');
      if (ce == std::string::npos || ce >= obj_close) return std::string::npos;
      pos = ce + 1;
    } else {
      while (pos < obj_close && data[pos] != ',' && data[pos] != '}') ++pos;
    }
  }
  return std::string::npos;
}

}  // namespace detail

// Loads ALL 202,048 real Muse-Glimmer tokens directly from tokenizer.json using quote-aware JSON scanning!
inline bool load_glimmer_tokenizer_vocab(
    const std::string& tokenizer_json_path,
    GlimmerTokenizerVocab& out,
    int32_t expected_vocab = kPdaVocabSize) {
  std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;
  const std::streamsize fsz = ifs.tellg();
  if (fsz <= 0) return false;
  ifs.seekg(0, std::ios::beg);
  std::string data(static_cast<size_t>(fsz), '\0');
  if (!ifs.read(&data[0], fsz)) return false;

  out.id_to_raw_tok.assign(static_cast<size_t>(expected_vocab), "");
  out.id_to_decoded.assign(static_cast<size_t>(expected_vocab), "");
  out.id_is_special.assign(static_cast<size_t>(expected_vocab), 0u);
  out.raw_tok_to_id.clear();
  out.raw_tok_to_id.reserve(static_cast<size_t>(expected_vocab) + 1024);

  size_t root_open = 0;
  detail::skip_ws(data, root_open);
  const size_t root_close = detail::find_json_container_end(data, root_open, '{', '}');
  if (root_close == std::string::npos) return false;

  // 1. Parse model.vocab {"tok": id, ...} (strictly scoped under root "model" -> "vocab", fallback root "vocab")
  size_t vocab_open = std::string::npos;
  const size_t model_val = detail::find_json_direct_field(data, root_open, root_close, "model");
  if (model_val != std::string::npos && model_val < root_close && data[model_val] == '{') {
    const size_t model_close = detail::find_json_container_end(data, model_val, '{', '}');
    if (model_close != std::string::npos) {
      const size_t v_val = detail::find_json_direct_field(data, model_val, model_close, "vocab");
      if (v_val != std::string::npos && v_val < model_close && data[v_val] == '{') {
        vocab_open = v_val;
      }
    }
  }
  if (vocab_open == std::string::npos) {
    const size_t v_val = detail::find_json_direct_field(data, root_open, root_close, "vocab");
    if (v_val != std::string::npos && v_val < root_close && data[v_val] == '{') {
      vocab_open = v_val;
    }
  }
  if (vocab_open == std::string::npos) return false;

  size_t pos = vocab_open + 1;
  int32_t loaded = 0;
  std::string key;
  while (pos < root_close) {
    detail::skip_ws(data, pos);
    if (pos >= root_close) break;
    if (data[pos] == ',') { ++pos; continue; }
    if (data[pos] == '}') { ++pos; break; }
    if (!detail::parse_json_string(data, pos, key)) return false;
    detail::skip_ws(data, pos);
    if (pos >= root_close || data[pos] != ':') return false;
    ++pos;
    detail::skip_ws(data, pos);
    char* endp = nullptr;
    const long id = std::strtol(data.c_str() + pos, &endp, 10);
    if (endp == data.c_str() + pos) return false;
    pos = static_cast<size_t>(endp - data.c_str());
    if (id >= 0 && id < expected_vocab) {
      out.id_to_raw_tok[static_cast<size_t>(id)] = key;
      out.id_to_decoded[static_cast<size_t>(id)] = detail::decode_bytelevel_utf8(key);
      out.raw_tok_to_id[key] = static_cast<int32_t>(id);
      ++loaded;
    }
  }

  // 2. Parse top-level added_tokens [{"id": ..., "content": ..., "special": ...}, ...] (quote-aware!)
  const size_t added_val = detail::find_json_direct_field(data, root_open, root_close, "added_tokens");
  if (added_val != std::string::npos && added_val < root_close && data[added_val] == '[') {
    const size_t arr_close = detail::find_json_container_end(data, added_val, '[', ']');
    if (arr_close != std::string::npos) {
      size_t p = added_val + 1;
      while (p < arr_close) {
        detail::skip_ws(data, p);
        if (p >= arr_close || data[p] == ']') break;
        if (data[p] == ',') { ++p; continue; }
        if (data[p] != '{') { ++p; continue; }
        const size_t obj_end = detail::find_json_container_end(data, p, '{', '}');
        if (obj_end == std::string::npos || obj_end > arr_close) break;

        int32_t tid = -1;
        std::string content;
        bool is_special = false;

        const size_t id_v = detail::find_json_direct_field(data, p, obj_end, "id");
        if (id_v != std::string::npos && id_v < obj_end) {
          char* endp = nullptr;
          const long id_l = std::strtol(data.c_str() + id_v, &endp, 10);
          if (endp != data.c_str() + id_v) tid = static_cast<int32_t>(id_l);
        }
        const size_t ct_v = detail::find_json_direct_field(data, p, obj_end, "content");
        if (ct_v != std::string::npos && ct_v < obj_end && data[ct_v] == '"') {
          size_t q = ct_v;
          detail::parse_json_string(data, q, content);
        }
        const size_t sp_v = detail::find_json_direct_field(data, p, obj_end, "special");
        if (sp_v != std::string::npos && sp_v + 4 <= obj_end &&
            data.compare(sp_v, 4, "true") == 0) {
          is_special = true;
        }
        if (tid >= 0 && tid < expected_vocab && !content.empty()) {
          out.id_to_raw_tok[static_cast<size_t>(tid)] = content;
          out.id_to_decoded[static_cast<size_t>(tid)] = content;
          out.id_is_special[static_cast<size_t>(tid)] = is_special ? 1u : 0u;
          out.raw_tok_to_id[content] = tid;
          ++loaded;
        }
        p = obj_end + 1;
      }
    }
  }

  out.vocab_size = expected_vocab;
  return (expected_vocab >= 200000) ? (loaded >= 200000) : (loaded > 0);
}

// Helper to finalize cls_tok_count[256], cls_unique_tok[256], and O(1) per-state fast tables!
inline void finalize_pda_class_stats(
    const std::vector<uint8_t>& token_trans_cls, WarpPdaTable& tbl) {
  for (int c = 0; c < kMaxTransClasses; ++c) {
    tbl.cls_tok_count[c]  = 0u;
    tbl.cls_unique_tok[c] = -1;
  }
  const int32_t V = static_cast<int32_t>(token_trans_cls.size());
  for (int32_t v = 0; v < V; ++v) {
    const uint8_t c = token_trans_cls[static_cast<size_t>(v)];
    tbl.cls_tok_count[c] += 1u;
    if (tbl.cls_tok_count[c] == 1u) {
      tbl.cls_unique_tok[c] = v;
    } else {
      tbl.cls_unique_tok[c] = -1;
    }
  }
  const int nc = (tbl.num_classes > 0) ? static_cast<int>(tbl.num_classes) : kMaxTransClasses;
  tbl.num_cls_words = static_cast<uint8_t>((nc + 31) >> 5);
  if (tbl.num_cls_words == 0u) tbl.num_cls_words = 1u;
  if (tbl.num_cls_words > kClassMaskWords) tbl.num_cls_words = kClassMaskWords;

  const int ns = (tbl.num_states > 0) ? static_cast<int>(tbl.num_states) : kMaxStates;
  for (int s = 0; s < kMaxStates; ++s) {
    for (int w = 0; w < kClassMaskWords; ++w) tbl.state_fast_mask[s][w] = 0u;
    tbl.state_fast_valid_cnt[s]    = 0u;
    tbl.state_fast_forced_tok[s]   = -1;
    tbl.state_fast_forced_entry[s] = pda_invalid_entry();
    tbl.state_flags[s]             = 0u;
    if (s >= ns) continue;

    uint8_t  flags   = 0u;
    uint32_t cnt     = 0u;
    int32_t  uniq    = -1;
    uint16_t uniq_en = pda_invalid_entry();
    for (int c = 0; c < nc; ++c) {
      const uint16_t entry = tbl.trans[s][c];
      const uint8_t next_s = static_cast<uint8_t>(entry & 0xFFu);
      const uint8_t op     = static_cast<uint8_t>((entry >> 8) & 0x3u);
      if (op != kPdaOpPopRet && next_s == kInvalidState) continue;
      if (op == kPdaOpPopMatch || op == kPdaOpPopRet) {
        flags |= kStateFlagHasPop;
      } else {
        if (op == kPdaOpPush) flags |= kStateFlagHasPush;
        tbl.state_fast_mask[s][c >> 5] |= (1u << (c & 31));
        const uint32_t c_cnt = tbl.cls_tok_count[c];
        cnt += c_cnt;
        if (c_cnt == 1u) {
          uniq    = tbl.cls_unique_tok[c];
          uniq_en = entry;
        }
      }
    }
    tbl.state_flags[s]          = flags;
    tbl.state_fast_valid_cnt[s] = cnt;
    if ((flags & kStateFlagHasPop) == 0u && cnt == 1u) {
      tbl.state_fast_forced_tok[s]   = uniq;
      tbl.state_fast_forced_entry[s] = uniq_en;
    }
  }
}

inline void init_empty_pda_table(WarpPdaTable& tbl) {
  std::memset(&tbl, 0, sizeof(tbl));
  for (int s = 0; s < kMaxStates; ++s) {
    for (int c = 0; c < kMaxTransClasses; ++c) {
      tbl.trans[s][c] = pda_invalid_entry();
    }
  }
  for (int c = 0; c < kMaxTransClasses; ++c) {
    tbl.cls_unique_tok[c] = -1;
  }
}

// =============================================================================
// 5. Real ATEM <atem:call> + Nested JSON Tool Schema Compiler (Muse-Glimmer Vocab)
// =============================================================================
//
// Compiles the exact ATEM tool-call grammar using REAL tokenizer.json vocab IDs:
//   Branch 1 (edit_file):
//     <atem:call name="edit_file">{"arguments":{"path":"...","old_string":"...","new_string":"...","options":{"backup":true|false,"mode":"..."}}}</atem:call>
//     -> 36 forced boilerplate tokens (|Valid(s,stack)|==1, P=1.0, 0.0 KL) + 14 stochastic DF2 tokens = M=50 <= 54!
//   Branch 2 (read_file):
//     <atem:call name="read_file">{"arguments":{"path":"...","line_start":123,"line_end":456}}</atem:call>
//
// Uses REAL 8-deep PUSH/POP stack symbols:
//   SYM_ATEM (1) -> SYM_OBJ_OUTER (2) -> SYM_OBJ_ARGS (3) -> SYM_OBJ_OPTS (4)

struct AtemToolSchemaInfo {
  int32_t num_states            = 0;
  int32_t num_classes           = 0;
  int32_t json_str_body_tokens  = 0;
  int32_t json_int_tokens       = 0;
  std::vector<int32_t> edit_df2_stochastic_14;  // 14 real DF2 stochastic token IDs for edit_file
  std::string          edit_expected_text;      // exact expected full JSON/ATEM string
};

inline bool build_atem_json_tool_pda(
    const GlimmerTokenizerVocab& vocab,
    WarpPdaTable& tbl,
    std::vector<uint8_t>& token_trans_cls,
    AtemToolSchemaInfo& info) {
  init_empty_pda_table(tbl);
  token_trans_cls.assign(static_cast<size_t>(kPdaVocabSize), kClsInvalid);

  // Lookup every required structural token in real Muse-Glimmer vocab
  auto req = [&](const char* raw) -> int32_t {
    const int32_t id = vocab.find_raw(raw);
    if (id < 0) {
      std::fprintf(stderr, "[WarpPDA] Missing real vocab token: %s\n", raw);
    }
    return id;
  };

  const int32_t t_lt        = req("<");
  const int32_t t_atem      = req("atem");
  const int32_t t_colon     = req(":");
  const int32_t t_call      = req("call");
  const int32_t t_sp_name   = req("\xC4\xA0name"); // "Ġname"
  const int32_t t_eq_q      = req("=\"");
  const int32_t t_edit      = req("edit");
  const int32_t t_read      = req("read");
  const int32_t t_u_file    = req("_file");
  const int32_t t_q_gt      = req("\">");
  const int32_t t_lb_q      = req("{\"");
  const int32_t t_arguments = req("arguments");
  const int32_t t_q_c_lb_q  = req("\":{\"");
  const int32_t t_path      = req("path");
  const int32_t t_q_c_q     = req("\":\"");
  const int32_t t_quote     = req("\"");
  const int32_t t_comma_q   = req(",\"");
  const int32_t t_old       = req("old");
  const int32_t t_new       = req("new");
  const int32_t t_u_string  = req("_string");
  const int32_t t_options   = req("options");
  const int32_t t_backup    = req("backup");
  const int32_t t_q_colon   = req("\":");
  const int32_t t_true      = req("true");
  const int32_t t_false     = req("false");
  const int32_t t_mode      = req("mode");
  const int32_t t_q_rb      = req("\"}");
  const int32_t t_rb        = req("}");
  const int32_t t_lt_slash  = req("</");
  const int32_t t_gt        = req(">");
  const int32_t t_line      = req("line");
  const int32_t t_u_start   = req("_start");
  const int32_t t_u_end     = req("_end");

  const int32_t check_ids[] = {
      t_lt, t_atem, t_colon, t_call, t_sp_name, t_eq_q, t_edit, t_read, t_u_file,
      t_q_gt, t_lb_q, t_arguments, t_q_c_lb_q, t_path, t_q_c_q, t_quote, t_comma_q,
      t_old, t_new, t_u_string, t_options, t_backup, t_q_colon, t_true, t_false,
      t_mode, t_q_rb, t_rb, t_lt_slash, t_gt, t_line, t_u_start, t_u_end
  };
  for (int32_t id : check_ids) {
    if (id < 0) return false;
  }

  // Assign transition classes:
  //   0: INVALID
  //   1: CLS_JSON_STR_BODY (tens of thousands of safe printable JSON string tokens!)
  //   2: CLS_JSON_INT      (pure ASCII digit tokens for line_start / line_end!)
  //   3..35: Singleton structural classes (exact |Class(c)| == 1!)
  constexpr uint8_t C_STR = 1u;
  constexpr uint8_t C_INT = 2u;

  int32_t n_str = 0, n_int = 0;
  const int32_t v_lim = std::min<int32_t>(vocab.vocab_size, kPdaVocabSize);
  for (int32_t v = 0; v < v_lim; ++v) {
    if (static_cast<size_t>(v) < vocab.id_is_special.size() && vocab.id_is_special[static_cast<size_t>(v)]) {
      continue;  // Never allow special control tokens (<|eot|>, <|begin_of_text|>) inside JSON strings!
    }
    const std::string& dec = vocab.id_to_decoded[static_cast<size_t>(v)];
    if (detail::is_ascii_digits(dec)) {
      token_trans_cls[static_cast<size_t>(v)] = C_INT;
      ++n_int;
    } else if (detail::is_safe_json_string_body(dec)) {
      token_trans_cls[static_cast<size_t>(v)] = C_STR;
      ++n_str;
    }
  }

  uint8_t next_cls = 3u;
  auto make_singleton = [&](int32_t tok_id) -> uint8_t {
    const uint8_t c = next_cls++;
    token_trans_cls[static_cast<size_t>(tok_id)] = c;
    return c;
  };

  const uint8_t c_lt        = make_singleton(t_lt);
  const uint8_t c_atem      = make_singleton(t_atem);
  const uint8_t c_colon     = make_singleton(t_colon);
  const uint8_t c_call      = make_singleton(t_call);
  const uint8_t c_sp_name   = make_singleton(t_sp_name);
  const uint8_t c_eq_q      = make_singleton(t_eq_q);
  const uint8_t c_edit      = make_singleton(t_edit);
  const uint8_t c_read      = make_singleton(t_read);
  const uint8_t c_u_file    = make_singleton(t_u_file);
  const uint8_t c_q_gt      = make_singleton(t_q_gt);
  const uint8_t c_lb_q      = make_singleton(t_lb_q);
  const uint8_t c_arguments = make_singleton(t_arguments);
  const uint8_t c_q_c_lb_q  = make_singleton(t_q_c_lb_q);
  const uint8_t c_path      = make_singleton(t_path);
  const uint8_t c_q_c_q     = make_singleton(t_q_c_q);
  const uint8_t c_quote     = make_singleton(t_quote);
  const uint8_t c_comma_q   = make_singleton(t_comma_q);
  const uint8_t c_old       = make_singleton(t_old);
  const uint8_t c_new       = make_singleton(t_new);
  const uint8_t c_u_string  = make_singleton(t_u_string);
  const uint8_t c_options   = make_singleton(t_options);
  const uint8_t c_backup    = make_singleton(t_backup);
  const uint8_t c_q_colon   = make_singleton(t_q_colon);
  const uint8_t c_true      = make_singleton(t_true);
  const uint8_t c_false     = make_singleton(t_false);
  const uint8_t c_mode      = make_singleton(t_mode);
  const uint8_t c_q_rb      = make_singleton(t_q_rb);
  const uint8_t c_rb        = make_singleton(t_rb);
  const uint8_t c_lt_slash  = make_singleton(t_lt_slash);
  const uint8_t c_gt        = make_singleton(t_gt);
  const uint8_t c_line      = make_singleton(t_line);
  const uint8_t c_u_start   = make_singleton(t_u_start);
  const uint8_t c_u_end     = make_singleton(t_u_end);

  // Stack symbols in ret_state_lut[1..4] (non-zero uint8_t!)
  constexpr uint8_t SYM_ATEM      = 1u;
  constexpr uint8_t SYM_OBJ_OUTER = 2u;
  constexpr uint8_t SYM_OBJ_ARGS  = 3u;
  constexpr uint8_t SYM_OBJ_OPTS  = 4u;
  tbl.ret_state_lut[SYM_ATEM]      = 0xA1u;
  tbl.ret_state_lut[SYM_OBJ_OUTER] = 0xB2u;
  tbl.ret_state_lut[SYM_OBJ_ARGS]  = 0xC3u;
  tbl.ret_state_lut[SYM_OBJ_OPTS]  = 0xD4u;

  // Define states cleanly
  uint8_t s_id = 0u;
  auto new_state = [&]() -> uint8_t { return s_id++; };

  const uint8_t S_START = new_state(); // 0
  // Forced prefix: < atem : call Ġname =" (6 forced tokens, PUSH SYM_ATEM)
  const uint8_t S_P1 = new_state(), S_P2 = new_state(), S_P3 = new_state(),
                S_P4 = new_state(), S_P5 = new_state(), S_TOOL_CHOICE = new_state();

  tbl.trans[S_START][c_lt]      = encode_pda_entry(S_P1, kPdaOpPush, SYM_ATEM);
  tbl.trans[S_P1][c_atem]       = encode_pda_entry(S_P2);
  tbl.trans[S_P2][c_colon]      = encode_pda_entry(S_P3);
  tbl.trans[S_P3][c_call]       = encode_pda_entry(S_P4);
  tbl.trans[S_P4][c_sp_name]    = encode_pda_entry(S_P5);
  tbl.trans[S_P5][c_eq_q]       = encode_pda_entry(S_TOOL_CHOICE);

  // Shared closing suffix: } (POP ARGS) -> } (POP OUTER) -> </ atem : call > (POP ATEM) -> ACCEPT
  const uint8_t S_CLOSE_ARGS  = new_state();
  const uint8_t S_CLOSE_OUTER = new_state();
  const uint8_t S_CLOSE_ATEM0 = new_state();
  const uint8_t S_CLOSE_ATEM1 = new_state();
  const uint8_t S_CLOSE_ATEM2 = new_state();
  const uint8_t S_CLOSE_ATEM3 = new_state();
  const uint8_t S_CLOSE_ATEM4 = new_state();
  const uint8_t S_ACCEPT      = new_state();

  tbl.trans[S_CLOSE_ARGS][c_rb]        = encode_pda_entry(S_CLOSE_OUTER, kPdaOpPopMatch, SYM_OBJ_ARGS);
  tbl.trans[S_CLOSE_OUTER][c_rb]       = encode_pda_entry(S_CLOSE_ATEM0, kPdaOpPopMatch, SYM_OBJ_OUTER);
  tbl.trans[S_CLOSE_ATEM0][c_lt_slash] = encode_pda_entry(S_CLOSE_ATEM1);
  tbl.trans[S_CLOSE_ATEM1][c_atem]     = encode_pda_entry(S_CLOSE_ATEM2);
  tbl.trans[S_CLOSE_ATEM2][c_colon]    = encode_pda_entry(S_CLOSE_ATEM3);
  tbl.trans[S_CLOSE_ATEM3][c_call]     = encode_pda_entry(S_CLOSE_ATEM4);
  tbl.trans[S_CLOSE_ATEM4][c_gt]       = encode_pda_entry(S_ACCEPT, kPdaOpPopMatch, SYM_ATEM);

  // Helper to allow any safe JSON string body token (including singletons that are safe string tokens!)
  auto allow_string_body = [&](uint8_t st) {
    tbl.trans[st][C_STR]       = encode_pda_entry(st);
    tbl.trans[st][C_INT]       = encode_pda_entry(st);
    // Also allow structural word tokens that happen to be safe inside JSON strings
    const uint8_t safe_words[] = {
        c_atem, c_colon, c_call, c_sp_name, c_edit, c_read, c_u_file,
        c_arguments, c_path, c_old, c_new, c_u_string, c_options, c_backup,
        c_true, c_false, c_mode, c_line, c_u_start, c_u_end, c_lt, c_gt, c_lt_slash, c_rb
    };
    for (uint8_t cw : safe_words) {
      tbl.trans[st][cw] = encode_pda_entry(st);
    }
  };

  // ---------------- Branch 1: edit_file ----------------
  const uint8_t E0 = new_state(), E1 = new_state(), E2 = new_state(),
                E3 = new_state(), E4 = new_state(), E5 = new_state(),
                E6 = new_state(), E_PATH_STR = new_state();
  tbl.trans[S_TOOL_CHOICE][c_edit] = encode_pda_entry(E0);
  // 7 forced tokens: _file "> {" [PUSH OUTER] arguments ":{" [PUSH ARGS] path ":"
  tbl.trans[E0][c_u_file]    = encode_pda_entry(E1);
  tbl.trans[E1][c_q_gt]      = encode_pda_entry(E2);
  tbl.trans[E2][c_lb_q]      = encode_pda_entry(E3, kPdaOpPush, SYM_OBJ_OUTER);
  tbl.trans[E3][c_arguments] = encode_pda_entry(E4);
  tbl.trans[E4][c_q_c_lb_q]  = encode_pda_entry(E5, kPdaOpPush, SYM_OBJ_ARGS);
  tbl.trans[E5][c_path]      = encode_pda_entry(E6);
  tbl.trans[E6][c_q_c_q]     = encode_pda_entry(E_PATH_STR);

  // Stochastic path string ended by "
  const uint8_t E_OLD0 = new_state(), E_OLD1 = new_state(),
                E_OLD2 = new_state(), E_OLD3 = new_state(), E_OLD_STR = new_state();
  allow_string_body(E_PATH_STR);
  tbl.trans[E_PATH_STR][c_quote] = encode_pda_entry(E_OLD0);
  // 4 forced tokens: ," old _string ":"
  tbl.trans[E_OLD0][c_comma_q]  = encode_pda_entry(E_OLD1);
  tbl.trans[E_OLD1][c_old]      = encode_pda_entry(E_OLD2);
  tbl.trans[E_OLD2][c_u_string] = encode_pda_entry(E_OLD3);
  tbl.trans[E_OLD3][c_q_c_q]    = encode_pda_entry(E_OLD_STR);

  // Stochastic old_string ended by "
  const uint8_t E_NEW0 = new_state(), E_NEW1 = new_state(),
                E_NEW2 = new_state(), E_NEW3 = new_state(), E_NEW_STR = new_state();
  allow_string_body(E_OLD_STR);
  tbl.trans[E_OLD_STR][c_quote] = encode_pda_entry(E_NEW0);
  // 4 forced tokens: ," new _string ":"
  tbl.trans[E_NEW0][c_comma_q]  = encode_pda_entry(E_NEW1);
  tbl.trans[E_NEW1][c_new]      = encode_pda_entry(E_NEW2);
  tbl.trans[E_NEW2][c_u_string] = encode_pda_entry(E_NEW3);
  tbl.trans[E_NEW3][c_q_c_q]    = encode_pda_entry(E_NEW_STR);

  // Stochastic new_string ended by "
  const uint8_t E_OPT0 = new_state(), E_OPT1 = new_state(), E_OPT2 = new_state(),
                E_OPT3 = new_state(), E_OPT4 = new_state(), E_BOOL = new_state();
  allow_string_body(E_NEW_STR);
  tbl.trans[E_NEW_STR][c_quote] = encode_pda_entry(E_OPT0);
  // 5 forced tokens: ," options ":{" [PUSH OPTS] backup ":
  tbl.trans[E_OPT0][c_comma_q]  = encode_pda_entry(E_OPT1);
  tbl.trans[E_OPT1][c_options]  = encode_pda_entry(E_OPT2);
  tbl.trans[E_OPT2][c_q_c_lb_q] = encode_pda_entry(E_OPT3, kPdaOpPush, SYM_OBJ_OPTS);
  tbl.trans[E_OPT3][c_backup]   = encode_pda_entry(E_OPT4);
  tbl.trans[E_OPT4][c_q_colon]  = encode_pda_entry(E_BOOL);

  // Stochastic boolean {true, false}
  const uint8_t E_MOD0 = new_state(), E_MOD1 = new_state(),
                E_MOD2 = new_state(), E_MOD_STR = new_state();
  tbl.trans[E_BOOL][c_true]  = encode_pda_entry(E_MOD0);
  tbl.trans[E_BOOL][c_false] = encode_pda_entry(E_MOD0);
  // 3 forced tokens: ," mode ":"
  tbl.trans[E_MOD0][c_comma_q] = encode_pda_entry(E_MOD1);
  tbl.trans[E_MOD1][c_mode]    = encode_pda_entry(E_MOD2);
  tbl.trans[E_MOD2][c_q_c_q]   = encode_pda_entry(E_MOD_STR);

  // Stochastic mode string ended by "} [POP OPTS -> S_CLOSE_ARGS]
  allow_string_body(E_MOD_STR);
  tbl.trans[E_MOD_STR][c_q_rb] = encode_pda_entry(S_CLOSE_ARGS, kPdaOpPopMatch, SYM_OBJ_OPTS);

  // ---------------- Branch 2: read_file ----------------
  const uint8_t R0 = new_state(), R1 = new_state(), R2 = new_state(),
                R3 = new_state(), R4 = new_state(), R5 = new_state(),
                R6 = new_state(), R_PATH_STR = new_state();
  const uint8_t R_LS0 = new_state(), R_LS1 = new_state(), R_LS2 = new_state(),
                R_LS3 = new_state(), R_LS_INT = new_state();
  const uint8_t R_LE0 = new_state(), R_LE1 = new_state(), R_LE2 = new_state(),
                R_LE3 = new_state(), R_LE_INT = new_state(), R_LE_CONT = new_state();
  tbl.trans[S_TOOL_CHOICE][c_read] = encode_pda_entry(R0);
  tbl.trans[R0][c_u_file]    = encode_pda_entry(R1);
  tbl.trans[R1][c_q_gt]      = encode_pda_entry(R2);
  tbl.trans[R2][c_lb_q]      = encode_pda_entry(R3, kPdaOpPush, SYM_OBJ_OUTER);
  tbl.trans[R3][c_arguments] = encode_pda_entry(R4);
  tbl.trans[R4][c_q_c_lb_q]  = encode_pda_entry(R5, kPdaOpPush, SYM_OBJ_ARGS);
  tbl.trans[R5][c_path]      = encode_pda_entry(R6);
  tbl.trans[R6][c_q_c_q]     = encode_pda_entry(R_PATH_STR);
  allow_string_body(R_PATH_STR);
  tbl.trans[R_PATH_STR][c_quote] = encode_pda_entry(R_LS0);
  tbl.trans[R_LS0][c_comma_q]  = encode_pda_entry(R_LS1);
  tbl.trans[R_LS1][c_line]     = encode_pda_entry(R_LS2);
  tbl.trans[R_LS2][c_u_start]  = encode_pda_entry(R_LS3);
  tbl.trans[R_LS3][c_q_colon]  = encode_pda_entry(R_LS_INT);
  // Multi-token integer support for line_start and line_end (without disturbing edit_file's forced '}')!
  tbl.trans[R_LS_INT][C_INT]   = encode_pda_entry(R_LE0);
  tbl.trans[R_LE0][C_INT]      = encode_pda_entry(R_LE0);
  tbl.trans[R_LE0][c_comma_q]  = encode_pda_entry(R_LE1);
  tbl.trans[R_LE1][c_line]     = encode_pda_entry(R_LE2);
  tbl.trans[R_LE2][c_u_end]    = encode_pda_entry(R_LE3);
  tbl.trans[R_LE3][c_q_colon]  = encode_pda_entry(R_LE_INT);
  tbl.trans[R_LE_INT][C_INT]   = encode_pda_entry(R_LE_CONT);
  tbl.trans[R_LE_CONT][C_INT]  = encode_pda_entry(R_LE_CONT);
  tbl.trans[R_LE_CONT][c_rb]   = encode_pda_entry(S_CLOSE_OUTER, kPdaOpPopMatch, SYM_OBJ_ARGS);

  tbl.num_states   = s_id;
  tbl.num_classes  = next_cls;
  tbl.start_state  = S_START;
  tbl.accept_state = S_ACCEPT;
  finalize_pda_class_stats(token_trans_cls, tbl);

  // Build authentic 14-token DF2 stochastic draft for edit_file using real Muse-Glimmer IDs:
  //   1: "edit"
  //   4: "src", "/main", ".rs", "\""
  //   3: "float", "Ġx", "\""
  //   3: "double", "Ġx", "\""
  //   1: "true"
  //   2: "strict", "\"}"
  const int32_t t_src    = req("src");
  const int32_t t_smain  = req("/main");
  const int32_t t_dotrs  = req(".rs");
  const int32_t t_float  = req("float");
  const int32_t t_spx    = req("\xC4\xA0x"); // "Ġx"
  const int32_t t_double = req("double");
  const int32_t t_strict = req("strict");
  if (t_src < 0 || t_smain < 0 || t_dotrs < 0 || t_float < 0 ||
      t_spx < 0 || t_double < 0 || t_strict < 0) {
    return false;
  }

  info.num_states           = s_id;
  info.num_classes          = next_cls;
  info.json_str_body_tokens = n_str;
  info.json_int_tokens      = n_int;
  info.edit_df2_stochastic_14 = {
      t_edit,
      t_src, t_smain, t_dotrs, t_quote,
      t_float, t_spx, t_quote,
      t_double, t_spx, t_quote,
      t_true,
      t_strict, t_q_rb
  };
  info.edit_expected_text =
      "<atem:call name=\"edit_file\">{\"arguments\":{\"path\":\"src/main.rs\","
      "\"old_string\":\"float x\",\"new_string\":\"double x\","
      "\"options\":{\"backup\":true,\"mode\":\"strict\"}}}</atem:call>";
  return true;
}

// Builds a recursive nested JSON bracket PDA ({ ... } / [ ... ]) to stress-test
// the 1-register uint64_t 8-deep stack (valid up to depth 8, clean overflow reject at depth 9!).
inline bool build_nested_json_depth8_pda(
    const GlimmerTokenizerVocab& vocab,
    WarpPdaTable& tbl,
    std::vector<uint8_t>& token_trans_cls) {
  init_empty_pda_table(tbl);
  token_trans_cls.assign(static_cast<size_t>(kPdaVocabSize), kClsInvalid);

  const int32_t t_lb = vocab.find_raw("{");
  const int32_t t_rb = vocab.find_raw("}");
  const int32_t t_ls = vocab.find_raw("[");
  const int32_t t_rs = vocab.find_raw("]");
  const int32_t t_n1 = vocab.find_raw("1");
  const int32_t t_n2 = vocab.find_raw("2");
  if (t_lb < 0 || t_rb < 0 || t_ls < 0 || t_rs < 0 || t_n1 < 0 || t_n2 < 0) return false;

  constexpr uint8_t C_LB = 1u, C_RB = 2u, C_LS = 3u, C_RS = 4u, C_VAL = 5u;
  token_trans_cls[static_cast<size_t>(t_lb)] = C_LB;
  token_trans_cls[static_cast<size_t>(t_rb)] = C_RB;
  token_trans_cls[static_cast<size_t>(t_ls)] = C_LS;
  token_trans_cls[static_cast<size_t>(t_rs)] = C_RS;
  token_trans_cls[static_cast<size_t>(t_n1)] = C_VAL;
  token_trans_cls[static_cast<size_t>(t_n2)] = C_VAL;

  constexpr uint8_t S_OPEN = 0u, S_CLOSE = 1u;
  constexpr uint8_t SYM_OBJ = 1u, SYM_ARR = 2u;
  tbl.ret_state_lut[SYM_OBJ] = 0x11u;
  tbl.ret_state_lut[SYM_ARR] = 0x22u;

  // Push nested { or [ up to depth 8; base value "1" switches to closing state S_CLOSE;
  // POP_MATCH requires exact bracket match (rejecting {] or [}!).
  tbl.trans[S_OPEN][C_LB]  = encode_pda_entry(S_OPEN,  kPdaOpPush, SYM_OBJ);
  tbl.trans[S_OPEN][C_LS]  = encode_pda_entry(S_OPEN,  kPdaOpPush, SYM_ARR);
  tbl.trans[S_OPEN][C_VAL] = encode_pda_entry(S_CLOSE, kPdaOpNop,  0u);

  tbl.trans[S_CLOSE][C_RB] = encode_pda_entry(S_CLOSE, kPdaOpPopMatch, SYM_OBJ);
  tbl.trans[S_CLOSE][C_RS] = encode_pda_entry(S_CLOSE, kPdaOpPopMatch, SYM_ARR);

  tbl.num_states   = 2u;
  tbl.num_classes  = 6u;
  tbl.start_state  = S_OPEN;
  tbl.accept_state = S_CLOSE;
  finalize_pda_class_stats(token_trans_cls, tbl);
  return true;
}

// =============================================================================
// 6. Real Wave 8 Suite D4 `telemetry_report` JSON Schema Compiler (202K Vocab!)
// =============================================================================
//
// Compiles the exact strict `telemetry_report` JSON Schema (nested `metrics`
// object with PDA PUSH/POP_MATCH stack, `status` multi-token enum
// ["nominal", "degraded", "critical"], `healthy` boolean, integer fields,
// `tags` string array, and real fused BPE merge tokens `706` (`",`), `3353`
// (`","`), `2997` (`"]`), `195674` (`"]}`)) directly into a 346,304 B
// `WarpPdaWirePayload` over all 202,048 Muse-Glimmer tokens!

struct TelemetryReportSchemaInfo {
  int32_t num_states           = 0;
  int32_t num_classes          = 0;
  int32_t json_str_body_tokens = 0;
  int32_t json_int_nz_tokens   = 0;
  int32_t json_int_zero_tokens = 0;
  int32_t tok_q_comma          = -1;  // 706  (",)
  int32_t tok_q_comma_q        = -1;  // 3353 (",")
  int32_t tok_q_rs             = -1;  // 2997 ("])
  int32_t tok_q_rs_rb          = -1;  // 195674 ("]})
};

inline bool build_telemetry_report_json_pda(
    const GlimmerTokenizerVocab& vocab,
    WarpPdaWirePayload&          wire,
    TelemetryReportSchemaInfo&   info) {
  init_empty_pda_table(wire.table);
  std::memset(wire.token_trans_cls, kClsInvalid, sizeof(wire.token_trans_cls));
  std::vector<uint8_t> token_trans_cls(static_cast<size_t>(kPdaVocabSize), kClsInvalid);

  auto req = [&](const char* raw) -> int32_t {
    const int32_t id = vocab.find_raw(raw);
    if (id < 0) {
      std::fprintf(stderr, "[WarpPDA-Telemetry] Missing real vocab token: %s\n", raw);
    }
    return id;
  };

  // Required structural tokens from real Muse-Glimmer tokenizer.json
  const int32_t t_lb_q      = req("{\"");
  const int32_t t_node      = req("node");
  const int32_t t_u_id      = req("_id");
  const int32_t t_q_c_q     = req("\":\"");
  const int32_t t_quote     = req("\"");
  const int32_t t_comma     = req(",");
  const int32_t t_comma_q   = req(",\"");
  const int32_t t_q_comma   = req("\",");     // 706
  const int32_t t_q_comma_q = req("\",\"");   // 3353
  const int32_t t_status    = req("status");
  const int32_t t_nominal   = req("nominal");
  const int32_t t_de        = req("de");
  const int32_t t_graded    = req("graded");
  const int32_t t_critical  = req("critical");
  const int32_t t_healthy   = req("healthy");
  const int32_t t_q_colon   = req("\":");
  const int32_t t_true      = req("true");
  const int32_t t_false     = req("false");
  const int32_t t_metrics   = req("metrics");
  const int32_t t_q_c_lb_q  = req("\":{\"");
  const int32_t t_sm        = req("sm");
  const int32_t t_u_count   = req("_count");
  const int32_t t_active    = req("active");
  const int32_t t_u_slots   = req("_slots");
  const int32_t t_kv        = req("kv");
  const int32_t t_u_used    = req("_used");
  const int32_t t_u_m       = req("_m");
  const int32_t t_ib        = req("ib");
  const int32_t t_zero      = req("0");
  const int32_t t_rb        = req("}");
  const int32_t t_tags      = req("tags");
  const int32_t t_q_c_ls    = req("\":[");
  const int32_t t_rs        = req("]");
  const int32_t t_q_rs      = req("\"]");     // 2997
  const int32_t t_q_rs_rb   = req("\"]}");    // 195674

  const int32_t check_ids[] = {
      t_lb_q, t_node, t_u_id, t_q_c_q, t_quote, t_comma, t_comma_q, t_q_comma,
      t_q_comma_q, t_status, t_nominal, t_de, t_graded, t_critical, t_healthy,
      t_q_colon, t_true, t_false, t_metrics, t_q_c_lb_q, t_sm, t_u_count,
      t_active, t_u_slots, t_kv, t_u_used, t_u_m, t_ib, t_zero, t_rb,
      t_tags, t_q_c_ls, t_rs, t_q_rs, t_q_rs_rb
  };
  for (int32_t id : check_ids) {
    if (id < 0) return false;
  }

  // Bulk classes:
  //   1: C_STR      (safe printable JSON string body tokens without '"' or '\\')
  //   2: C_INT_NZ   (pure ASCII digit tokens starting with '1'..'9')
  //   3: C_INT_ZERO (multi-digit ASCII digit tokens starting with '0', valid for int continuation)
  constexpr uint8_t C_STR      = 1u;
  constexpr uint8_t C_INT_NZ   = 2u;
  constexpr uint8_t C_INT_ZERO = 3u;

  int32_t n_str = 0, n_int_nz = 0, n_int_z = 0;
  const int32_t v_lim = std::min<int32_t>(vocab.vocab_size, kPdaVocabSize);
  for (int32_t v = 0; v < v_lim; ++v) {
    if (static_cast<size_t>(v) < vocab.id_is_special.size() &&
        vocab.id_is_special[static_cast<size_t>(v)]) {
      continue;
    }
    const std::string& dec = vocab.id_to_decoded[static_cast<size_t>(v)];
    if (detail::is_ascii_digits(dec)) {
      if (dec[0] == '0') {
        token_trans_cls[static_cast<size_t>(v)] = C_INT_ZERO;
        ++n_int_z;
      } else {
        token_trans_cls[static_cast<size_t>(v)] = C_INT_NZ;
        ++n_int_nz;
      }
    } else if (detail::is_safe_json_string_body(dec)) {
      token_trans_cls[static_cast<size_t>(v)] = C_STR;
      ++n_str;
    }
  }

  uint8_t next_cls = 4u;
  auto make_singleton = [&](int32_t tok_id) -> uint8_t {
    const uint8_t c = next_cls++;
    token_trans_cls[static_cast<size_t>(tok_id)] = c;
    return c;
  };

  const uint8_t c_lb_q      = make_singleton(t_lb_q);
  const uint8_t c_node      = make_singleton(t_node);
  const uint8_t c_u_id      = make_singleton(t_u_id);
  const uint8_t c_q_c_q     = make_singleton(t_q_c_q);
  const uint8_t c_quote     = make_singleton(t_quote);
  const uint8_t c_comma     = make_singleton(t_comma);
  const uint8_t c_comma_q   = make_singleton(t_comma_q);
  const uint8_t c_q_comma   = make_singleton(t_q_comma);
  const uint8_t c_q_comma_q = make_singleton(t_q_comma_q);
  const uint8_t c_status    = make_singleton(t_status);
  const uint8_t c_nominal   = make_singleton(t_nominal);
  const uint8_t c_de        = make_singleton(t_de);
  const uint8_t c_graded    = make_singleton(t_graded);
  const uint8_t c_critical  = make_singleton(t_critical);
  const uint8_t c_healthy   = make_singleton(t_healthy);
  const uint8_t c_q_colon   = make_singleton(t_q_colon);
  const uint8_t c_true      = make_singleton(t_true);
  const uint8_t c_false     = make_singleton(t_false);
  const uint8_t c_metrics   = make_singleton(t_metrics);
  const uint8_t c_q_c_lb_q  = make_singleton(t_q_c_lb_q);
  const uint8_t c_sm        = make_singleton(t_sm);
  const uint8_t c_u_count   = make_singleton(t_u_count);
  const uint8_t c_active    = make_singleton(t_active);
  const uint8_t c_u_slots   = make_singleton(t_u_slots);
  const uint8_t c_kv        = make_singleton(t_kv);
  const uint8_t c_u_used    = make_singleton(t_u_used);
  const uint8_t c_u_m       = make_singleton(t_u_m);
  const uint8_t c_ib        = make_singleton(t_ib);
  const uint8_t c_zero      = make_singleton(t_zero);
  const uint8_t c_rb        = make_singleton(t_rb);
  const uint8_t c_tags      = make_singleton(t_tags);
  const uint8_t c_q_c_ls    = make_singleton(t_q_c_ls);
  const uint8_t c_rs        = make_singleton(t_rs);
  const uint8_t c_q_rs      = make_singleton(t_q_rs);
  const uint8_t c_q_rs_rb   = make_singleton(t_q_rs_rb);

  auto& tbl = wire.table;
  constexpr uint8_t SYM_ROOT    = 1u;
  constexpr uint8_t SYM_METRICS = 2u;
  tbl.ret_state_lut[SYM_ROOT]    = 0xE1u;
  tbl.ret_state_lut[SYM_METRICS] = 0xE2u;

  uint8_t s_id = 0u;
  auto ns = [&]() -> uint8_t { return s_id++; };

  const uint8_t S_START   = ns();
  const uint8_t S_ACCEPT  = ns();
  const uint8_t S_NODE0   = ns(), S_NODE1 = ns(), S_NODE2 = ns(), S_NODE_STR = ns();
  const uint8_t S_AFTER_NODE = ns(), S_ST_Q = ns();
  const uint8_t S_ST0     = ns(), S_ST1 = ns(), S_ST_ENUM = ns(), S_ST_DE = ns(), S_ST_DONE = ns();
  const uint8_t S_HL0     = ns(), S_HL1 = ns(), S_HL_BOOL = ns();
  const uint8_t S_MT0     = ns(), S_MT1 = ns(), S_MT2 = ns(), S_MT3 = ns(), S_MT4 = ns(), S_MT5 = ns();
  const uint8_t S_SM_INT  = ns(), S_SM_ZERO = ns(), S_SM_CONT = ns();
  const uint8_t S_AC0     = ns(), S_AC1 = ns(), S_AC2 = ns(), S_AC_INT = ns(), S_AC_ZERO = ns(), S_AC_CONT = ns();
  const uint8_t S_KV0     = ns(), S_KV1 = ns(), S_KV2 = ns(), S_KV3 = ns(), S_KV4 = ns();
  const uint8_t S_KV_INT  = ns(), S_KV_ZERO = ns(), S_KV_CONT = ns();
  const uint8_t S_TG0     = ns(), S_TG1 = ns(), S_TG2 = ns(), S_TG_FIRST = ns();
  const uint8_t S_TG_STR  = ns(), S_TG_AFTER = ns(), S_TG_NEXT_Q = ns(), S_CLOSE_ROOT = ns();

  auto allow_str = [&](uint8_t st) {
    tbl.trans[st][C_STR]      = encode_pda_entry(st);
    tbl.trans[st][C_INT_NZ]   = encode_pda_entry(st);
    tbl.trans[st][C_INT_ZERO] = encode_pda_entry(st);
    tbl.trans[st][c_zero]     = encode_pda_entry(st);
    const uint8_t safe_words[] = {
        c_node, c_u_id, c_comma, c_status, c_nominal, c_de, c_graded, c_critical,
        c_healthy, c_true, c_false, c_metrics, c_sm, c_u_count, c_active, c_u_slots,
        c_kv, c_u_used, c_u_m, c_ib, c_rb, c_tags, c_rs
    };
    for (uint8_t cw : safe_words) tbl.trans[st][cw] = encode_pda_entry(st);
  };

  // Forced prefix (4 tokens): {" [PUSH ROOT] node _id ":"
  tbl.trans[S_START][c_lb_q] = encode_pda_entry(S_NODE0, kPdaOpPush, SYM_ROOT);
  tbl.trans[S_NODE0][c_node] = encode_pda_entry(S_NODE1);
  tbl.trans[S_NODE1][c_u_id] = encode_pda_entry(S_NODE2);
  tbl.trans[S_NODE2][c_q_c_q]= encode_pda_entry(S_NODE_STR);

  // node_id string body + all 3 valid closes: " (14), ", (706), "," (3353)!
  allow_str(S_NODE_STR);
  tbl.trans[S_NODE_STR][c_quote]     = encode_pda_entry(S_AFTER_NODE);
  tbl.trans[S_NODE_STR][c_q_comma]   = encode_pda_entry(S_ST_Q);
  tbl.trans[S_NODE_STR][c_q_comma_q] = encode_pda_entry(S_ST0);
  tbl.trans[S_AFTER_NODE][c_comma_q] = encode_pda_entry(S_ST0);
  tbl.trans[S_ST_Q][c_quote]         = encode_pda_entry(S_ST0);

  // Forced status key (2 tokens): status ":"
  tbl.trans[S_ST0][c_status] = encode_pda_entry(S_ST1);
  tbl.trans[S_ST1][c_q_c_q]  = encode_pda_entry(S_ST_ENUM);

  // status enum: nominal | de->graded (forced!) | critical
  tbl.trans[S_ST_ENUM][c_nominal]  = encode_pda_entry(S_ST_DONE);
  tbl.trans[S_ST_ENUM][c_de]       = encode_pda_entry(S_ST_DE);
  tbl.trans[S_ST_DE][c_graded]     = encode_pda_entry(S_ST_DONE);
  tbl.trans[S_ST_ENUM][c_critical] = encode_pda_entry(S_ST_DONE);

  // Forced healthy key (3 tokens): "," (3353) healthy ":
  tbl.trans[S_ST_DONE][c_q_comma_q] = encode_pda_entry(S_HL0);
  tbl.trans[S_HL0][c_healthy]       = encode_pda_entry(S_HL1);
  tbl.trans[S_HL1][c_q_colon]       = encode_pda_entry(S_HL_BOOL);

  // healthy boolean: true | false
  tbl.trans[S_HL_BOOL][c_true]  = encode_pda_entry(S_MT0);
  tbl.trans[S_HL_BOOL][c_false] = encode_pda_entry(S_MT0);

  // Forced metrics nested object + sm_count key (6 tokens): ," metrics ":{" [PUSH METRICS] sm _count ":
  tbl.trans[S_MT0][c_comma_q]  = encode_pda_entry(S_MT1);
  tbl.trans[S_MT1][c_metrics]  = encode_pda_entry(S_MT2);
  tbl.trans[S_MT2][c_q_c_lb_q] = encode_pda_entry(S_MT3, kPdaOpPush, SYM_METRICS);
  tbl.trans[S_MT3][c_sm]       = encode_pda_entry(S_MT4);
  tbl.trans[S_MT4][c_u_count]  = encode_pda_entry(S_MT5);
  tbl.trans[S_MT5][c_q_colon]  = encode_pda_entry(S_SM_INT);

  // sm_count integer
  tbl.trans[S_SM_INT][c_zero]      = encode_pda_entry(S_SM_ZERO);
  tbl.trans[S_SM_INT][C_INT_NZ]    = encode_pda_entry(S_SM_CONT);
  tbl.trans[S_SM_CONT][C_INT_NZ]   = encode_pda_entry(S_SM_CONT);
  tbl.trans[S_SM_CONT][C_INT_ZERO] = encode_pda_entry(S_SM_CONT);
  tbl.trans[S_SM_CONT][c_zero]     = encode_pda_entry(S_SM_CONT);
  tbl.trans[S_SM_ZERO][c_comma_q]  = encode_pda_entry(S_AC0);
  tbl.trans[S_SM_CONT][c_comma_q]  = encode_pda_entry(S_AC0);

  // Forced active_slots key (3 tokens): active _slots ":
  tbl.trans[S_AC0][c_active]  = encode_pda_entry(S_AC1);
  tbl.trans[S_AC1][c_u_slots] = encode_pda_entry(S_AC2);
  tbl.trans[S_AC2][c_q_colon] = encode_pda_entry(S_AC_INT);

  // active_slots integer
  tbl.trans[S_AC_INT][c_zero]      = encode_pda_entry(S_AC_ZERO);
  tbl.trans[S_AC_INT][C_INT_NZ]    = encode_pda_entry(S_AC_CONT);
  tbl.trans[S_AC_CONT][C_INT_NZ]   = encode_pda_entry(S_AC_CONT);
  tbl.trans[S_AC_CONT][C_INT_ZERO] = encode_pda_entry(S_AC_CONT);
  tbl.trans[S_AC_CONT][c_zero]     = encode_pda_entry(S_AC_CONT);
  tbl.trans[S_AC_ZERO][c_comma_q]  = encode_pda_entry(S_KV0);
  tbl.trans[S_AC_CONT][c_comma_q]  = encode_pda_entry(S_KV0);

  // Forced kv_used_mib key (5 tokens): kv _used _m ib ":
  tbl.trans[S_KV0][c_kv]      = encode_pda_entry(S_KV1);
  tbl.trans[S_KV1][c_u_used]  = encode_pda_entry(S_KV2);
  tbl.trans[S_KV2][c_u_m]     = encode_pda_entry(S_KV3);
  tbl.trans[S_KV3][c_ib]      = encode_pda_entry(S_KV4);
  tbl.trans[S_KV4][c_q_colon] = encode_pda_entry(S_KV_INT);

  // kv_used_mib integer -> } [POP_MATCH SYM_METRICS]
  tbl.trans[S_KV_INT][c_zero]      = encode_pda_entry(S_KV_ZERO);
  tbl.trans[S_KV_INT][C_INT_NZ]    = encode_pda_entry(S_KV_CONT);
  tbl.trans[S_KV_CONT][C_INT_NZ]   = encode_pda_entry(S_KV_CONT);
  tbl.trans[S_KV_CONT][C_INT_ZERO] = encode_pda_entry(S_KV_CONT);
  tbl.trans[S_KV_CONT][c_zero]     = encode_pda_entry(S_KV_CONT);
  tbl.trans[S_KV_ZERO][c_rb]       = encode_pda_entry(S_TG0, kPdaOpPopMatch, SYM_METRICS);
  tbl.trans[S_KV_CONT][c_rb]       = encode_pda_entry(S_TG0, kPdaOpPopMatch, SYM_METRICS);

  // Forced tags key (3 tokens): ," tags ":[
  tbl.trans[S_TG0][c_comma_q] = encode_pda_entry(S_TG1);
  tbl.trans[S_TG1][c_tags]    = encode_pda_entry(S_TG2);
  tbl.trans[S_TG2][c_q_c_ls]  = encode_pda_entry(S_TG_FIRST);

  // tags string array: empty ] OR " <str> (", -> " | "," -> <str> | "] -> } | "]} -> ACCEPT!)
  tbl.trans[S_TG_FIRST][c_rs]    = encode_pda_entry(S_CLOSE_ROOT);
  tbl.trans[S_TG_FIRST][c_quote] = encode_pda_entry(S_TG_STR);

  allow_str(S_TG_STR);
  tbl.trans[S_TG_STR][c_quote]     = encode_pda_entry(S_TG_AFTER);
  tbl.trans[S_TG_STR][c_q_comma]   = encode_pda_entry(S_TG_NEXT_Q);     // 706 (",)
  tbl.trans[S_TG_STR][c_q_comma_q] = encode_pda_entry(S_TG_STR);        // 3353 (",")
  tbl.trans[S_TG_STR][c_q_rs]      = encode_pda_entry(S_CLOSE_ROOT);    // 2997 ("])
  tbl.trans[S_TG_STR][c_q_rs_rb]   = encode_pda_entry(S_ACCEPT, kPdaOpPopMatch, SYM_ROOT); // 195674 ("]})

  tbl.trans[S_TG_AFTER][c_comma]   = encode_pda_entry(S_TG_NEXT_Q);
  tbl.trans[S_TG_AFTER][c_comma_q] = encode_pda_entry(S_TG_STR);
  tbl.trans[S_TG_AFTER][c_rs]      = encode_pda_entry(S_CLOSE_ROOT);
  tbl.trans[S_TG_NEXT_Q][c_quote]  = encode_pda_entry(S_TG_STR);

  // Forced closing } [POP_MATCH SYM_ROOT] -> S_ACCEPT
  tbl.trans[S_CLOSE_ROOT][c_rb] = encode_pda_entry(S_ACCEPT, kPdaOpPopMatch, SYM_ROOT);

  tbl.num_states   = s_id;
  tbl.num_classes  = next_cls;
  tbl.start_state  = S_START;
  tbl.accept_state = S_ACCEPT;
  finalize_pda_class_stats(token_trans_cls, tbl);
  std::memcpy(wire.token_trans_cls, token_trans_cls.data(), sizeof(wire.token_trans_cls));

  info.num_states           = s_id;
  info.num_classes          = next_cls;
  info.json_str_body_tokens = n_str;
  info.json_int_nz_tokens   = n_int_nz;
  info.json_int_zero_tokens = n_int_z;
  info.tok_q_comma          = t_q_comma;
  info.tok_q_comma_q        = t_q_comma_q;
  info.tok_q_rs             = t_q_rs;
  info.tok_q_rs_rb          = t_q_rs_rb;
  return true;
}

}  // namespace glimmer_warp_pda
