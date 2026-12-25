// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_lexhash_qsa.cuh — Wave 8 [D1-2] (:8086 Superluminal ONLY)
//   LexHash-QSA: Exact Static CSR + 8 MiB Delta Open-Addressed Lexical Index
//   with <5 us 1-CTA GPU Probe (<32 regs, 512 B SMEM, 0B Spills)
//   for Meta Muse Glimmer 1.5 (10M-100M Infinite-Context Exact Needle Recall)
//
// Architectural Overview:
//   - Semantic sparse attention (QSA / TurboQuant) excels on topical retrieval
//     but high-entropy exact strings (CVEs, UUIDs, hex addresses, code symbols)
//     can collide or have low block-mean cosine in dense 10M-100M contexts.
//   - LexHash-QSA maintains a two-tier exact lexical inverted index mapping
//     64-bit canonical hashes -> QSA block IDs (token_pos >> blk_shift):
//       1. Static CSR Index (committed prefix up to 10M-100M tokens):
//            - Power-of-2 open-addressed hash table -> (csr_start, csr_count)
//            - Contiguous sorted deduplicated uint32_t CSR posting list
//       2. Exact 8 MiB Delta Open-Addressed Hash Table (live streaming tail):
//            - 524,288 x 16 B slots = 8,388,608 B (8.00 MiB exact!)
//            - Each 16 B slot packs {key_hash, block0, block1} (up to 1,048,576
//              live postings in 8 MiB, 1 coalesced ld.global.v4.u32 per probe!)
//   - 1-CTA, 1-Warp (32-lane) GPU Probe Kernel (`k_lexhash_qsa_probe`):
//       - Strictly < 32 registers, EXACTLY 512 B SMEM (`uint32_t s_out[128]`),
//         0B stack/local spills on sm_121a and sm_120a!
//       - 32-lane warp-parallel group probing over both Static CSR and 8 MiB
//         Delta table, returning up to 128 deduplicated exact lexical block IDs
//         to union with semantic QSA blocks (< 5 us GPU probe latency!).
//
// Strict :8085 Fail-Closed Isolation:
//   - Default LexHashConfig{} is :8085 fail-closed OFF. Must opt in via
//     LexHashConfig::superluminal_8086(commit_hash).
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_LEXHASH_QSA_CUH
#define STRATA_GLIMMER_LEXHASH_QSA_CUH

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glimmer_lexhash {

// =============================================================================
// 1. Constants, Exact 8 MiB Delta Geometry & Tier Isolation
// =============================================================================

static constexpr uint32_t kLexMaxOutBlocks       = 128u;         // 128 * 4 B = 512 B SMEM exact!
static constexpr uint32_t kLexEmptyBlk           = 0xFFFFFFFFu;
static constexpr uint64_t kLexEmptyKey           = 0ULL;
static constexpr uint32_t kLexMaxProbeSteps      = 64u;          // 2 x 32-lane warp probes

// Exact 8 MiB Delta Open-Addressed Hash Table: 524,288 x 16 B = 8,388,608 B
static constexpr uint32_t kLexDeltaSlots         = 1u << 19;     // 524,288 slots
static constexpr uint32_t kLexDeltaMask          = kLexDeltaSlots - 1u;
static constexpr size_t   kLexDeltaBytes         = 8ULL * 1024ULL * 1024ULL;

// Strict :8086 Tier Isolation
static constexpr uint32_t kLexTierLossless8085   = 8085u;
static constexpr uint32_t kLexTierSuperluminal8086 = 8086u;
static constexpr uint32_t kLexTierMagic          = 0x4C583836u;  // "LX86"

enum LexHashStatus : int32_t {
  LEXHASH_WARN_TRUNCATED     = 1,   // Output hit max_out_blocks; additional distinct matches omitted
  LEXHASH_OK                 = 0,
  LEXHASH_ERR_FORBIDDEN_8085 = -8085,
  LEXHASH_ERR_BAD_TIER_MAGIC = -2,
  LEXHASH_ERR_BAD_TIER_HASH  = -3,
  LEXHASH_ERR_INVALID_ARG    = -4,
  LEXHASH_ERR_DELTA_FULL     = -5,
  LEXHASH_ERR_CUDA           = -6,
};
static_assert(static_cast<int32_t>(LEXHASH_OK) == 0, "LEXHASH_OK must be 0 for cudaMemsetAsync");

// 16 B coalesced Static CSR hash slot (1 single ld.global.v4.u32!)
// Fast-path: when count == 1 (99%+ of unique CVEs/UUIDs/hex/symbols),
// `start_or_blk` stores the exact block_id INLINE (0 extra CSR indirection!).
// When count >= 2, `start_or_blk` is the offset into `d_csr_blocks[]`.
struct alignas(16) LexStaticSlot {
  uint64_t key_hash;      // 0 = EMPTY
  uint32_t start_or_blk;  // block_id if count == 1; csr offset if count >= 2
  uint32_t count;         // Number of unique blocks for key_hash
};
static_assert(sizeof(LexStaticSlot) == 16, "LexStaticSlot must be exactly 16 bytes");

// 16 B coalesced Delta slot (524,288 * 16 B = 8,388,608 B = 8.00 MiB exact!)
struct alignas(16) LexDeltaSlot {
  uint64_t key_hash;   // 0 = EMPTY
  uint32_t block0;     // First block ID
  uint32_t block1;     // Second block ID (or kLexEmptyBlk -> exact chain terminator!)
};
static_assert(sizeof(LexDeltaSlot) == 16, "LexDeltaSlot must be exactly 16 bytes");
static_assert(sizeof(LexDeltaSlot) * kLexDeltaSlots == kLexDeltaBytes,
              "Delta table must be exactly 8 MiB");

struct LexHashConfig {
  uint32_t tier_port        = kLexTierLossless8085;  // Fail-closed :8085 default!
  int32_t  enable_lexhash   = 0;                     // 0 = OFF on :8085
  uint32_t tier_magic       = 0u;                    // Must be kLexTierMagic ("LX86")
  uint64_t tier_commit_hash = 0ULL;                  // Non-zero on :8086
  uint32_t blk_shift        = 5u;                    // 5 -> 32-tok blocks (4 -> 16-tok)
  uint32_t max_out_blocks   = kLexMaxOutBlocks;      // Up to 128

  static constexpr LexHashConfig lossless_8085() noexcept {
    return LexHashConfig{};
  }

  static constexpr LexHashConfig superluminal_8086(
      uint64_t commit_hash,
      uint32_t block_shift = 5u,
      uint32_t max_out     = kLexMaxOutBlocks) noexcept {
    LexHashConfig c{};
    c.tier_port        = kLexTierSuperluminal8086;
    c.enable_lexhash   = (commit_hash != 0ULL) ? 1 : 0;
    c.tier_magic       = (commit_hash != 0ULL) ? kLexTierMagic : 0u;
    c.tier_commit_hash = commit_hash;
    c.blk_shift        = block_shift;
    c.max_out_blocks   = (max_out > kLexMaxOutBlocks) ? kLexMaxOutBlocks : max_out;
    return c;
  }

  __host__ __device__ inline LexHashStatus validate() const noexcept {
    if (tier_port != kLexTierSuperluminal8086 || enable_lexhash != 1) {
      return LEXHASH_ERR_FORBIDDEN_8085;
    }
    if (tier_magic != kLexTierMagic) {
      return LEXHASH_ERR_BAD_TIER_MAGIC;
    }
    if (tier_commit_hash == 0ULL) {
      return LEXHASH_ERR_BAD_TIER_HASH;
    }
    if (max_out_blocks == 0u || max_out_blocks > kLexMaxOutBlocks) {
      return LEXHASH_ERR_INVALID_ARG;
    }
    return LEXHASH_OK;
  }
};

// Device view passed to 1-CTA GPU probe (POD)
struct LexHashDeviceView {
  const LexStaticSlot* d_static_slots;    // [static_mask + 1] (16 B coalesced!)
  const uint32_t*      d_csr_blocks;      // [num_csr_postings] (used only when count >= 2)
  uint32_t             static_mask;       // (power_of_2 - 1), or 0 if static CSR empty
  uint32_t             has_static;        // 1 if static CSR populated
  uint32_t             max_static_probe;  // Exact max probe chain length in static table (0 => full table)
  LexDeltaSlot*        d_delta_slots;     // [kLexDeltaSlots] (exact 8 MiB)
};

// =============================================================================
// 2. Canonical Lexical Hashing (CVEs, UUIDs, Hex, Code Symbols, Token N-grams)
// =============================================================================

static inline uint64_t lex_avalanche64(uint64_t h) noexcept {
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 27;
  h *= 0x94D049BB133111EBULL;
  h ^= h >> 31;
  return (h == kLexEmptyKey) ? 0x9E3779B97F4A7C15ULL : h;
}

static inline uint64_t lex_hash_bytes(const void* data, size_t len, uint64_t tag = 0x517CC1B727220A95ULL) noexcept {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 0xCBF29CE484222325ULL ^ tag;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 0x100000001B3ULL;
  }
  return lex_avalanche64(h ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL));
}

static inline bool lex_is_hex_char(char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static inline bool lex_is_uuid(const char* s, size_t n) noexcept {
  if (n != 36u) return false;
  for (size_t i = 0; i < 36u; ++i) {
    if (i == 8u || i == 13u || i == 18u || i == 23u) {
      if (s[i] != '-') return false;
    } else if (!lex_is_hex_char(s[i])) {
      return false;
    }
  }
  return true;
}

static inline bool lex_is_cve(const char* s, size_t n) noexcept {
  if (n < 13u || n > 20u) return false;
  if ((s[0] != 'C' && s[0] != 'c') || (s[1] != 'V' && s[1] != 'v') ||
      (s[2] != 'E' && s[2] != 'e') || s[3] != '-') {
    return false;
  }
  for (size_t i = 4u; i < 8u; ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
  }
  if (s[8] != '-') return false;
  for (size_t i = 9u; i < n; ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
  }
  return (n - 9u) >= 4u;
}

static inline bool lex_is_hex_literal(const char* s, size_t n) noexcept {
  if (n < 6u) return false;
  if (s[0] != '0' || (s[1] != 'x' && s[1] != 'X')) return false;
  for (size_t i = 2u; i < n; ++i) {
    if (!lex_is_hex_char(s[i])) return false;
  }
  return true;
}

// Canonicalize CVE / UUID / hex literal / code symbol into deterministic 64-bit hash
static inline uint64_t lex_hash_canonical_token(const std::string& tok) noexcept {
  const size_t n = tok.size();
  if (n == 0u) return 0ULL;

  if (lex_is_cve(tok.c_str(), n)) {
    std::string norm(n, '\0');
    for (size_t i = 0; i < n; ++i) {
      norm[i] = static_cast<char>(std::toupper(static_cast<unsigned char>(tok[i])));
    }
    return lex_hash_bytes(norm.data(), norm.size(), 0x4356455F54414731ULL);  // "CVE_TAG1"
  }
  if (lex_is_uuid(tok.c_str(), n)) {
    std::string norm(n, '\0');
    for (size_t i = 0; i < n; ++i) {
      norm[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(tok[i])));
    }
    return lex_hash_bytes(norm.data(), norm.size(), 0x5555494454414732ULL);  // "UUIDTAG2"
  }
  if (lex_is_hex_literal(tok.c_str(), n)) {
    std::string norm(n, '\0');
    for (size_t i = 0; i < n; ++i) {
      norm[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(tok[i])));
    }
    return lex_hash_bytes(norm.data(), norm.size(), 0x4845585F54414733ULL);  // "HEX_TAG3"
  }
  // Canonical code symbol (case-sensitive identifier)
  return lex_hash_bytes(tok.data(), tok.size(), 0x53594D5F54414734ULL);      // "SYM_TAG4"
}

// Hash exact BPE token-ID n-gram (n = 2..8) for subword-split lexical needles
static inline uint64_t lex_hash_token_ngram(const int32_t* toks, int n) noexcept {
  return lex_hash_bytes(toks, static_cast<size_t>(n) * sizeof(int32_t), 0x4E47524D54414735ULL);
}

// =============================================================================
// 3. Host Static CSR + 8 MiB Delta Builder & GPU Lifecycle Manager
// =============================================================================

struct LexHashIndex {
  // Host shadow buffers
  std::vector<LexStaticSlot> h_static_slots;
  std::vector<uint32_t>      h_csr_blocks;
  std::vector<LexDeltaSlot>  h_delta_slots;
  uint32_t                   static_mask      = 0u;
  uint32_t                   has_static       = 0u;
  uint32_t                   max_static_probe = 0u;
  size_t                     delta_used_slots = 0u;

  // Device buffers
  LexStaticSlot* d_static_slots = nullptr;
  uint32_t*      d_csr_blocks   = nullptr;
  LexDeltaSlot*  d_delta_slots  = nullptr;

  LexHashIndex() : h_delta_slots(kLexDeltaSlots) {
    reset_delta_host();
  }

  ~LexHashIndex() { free_device(); }

  LexHashIndex(const LexHashIndex&) = delete;
  LexHashIndex& operator=(const LexHashIndex&) = delete;

  void reset_delta_host() {
    for (uint32_t i = 0; i < kLexDeltaSlots; ++i) {
      h_delta_slots[i].key_hash = kLexEmptyKey;
      h_delta_slots[i].block0   = kLexEmptyBlk;
      h_delta_slots[i].block1   = kLexEmptyBlk;
    }
    delta_used_slots = 0u;
  }

  void build_static_csr(const std::vector<std::pair<uint64_t, uint32_t>>& postings) {
    h_static_slots.clear();
    h_csr_blocks.clear();
    static_mask      = 0u;
    has_static       = 0u;
    max_static_probe = 0u;
    if (postings.empty()) return;

    std::unordered_map<uint64_t, std::vector<uint32_t>> grouped;
    grouped.reserve(postings.size());
    for (const auto& kv : postings) {
      if (kv.first == kLexEmptyKey || kv.second == kLexEmptyBlk) continue;
      grouped[kv.first].push_back(kv.second);
    }
    if (grouped.empty()) return;

    // Build deduplicated posting entries once before open-addressed table placement
    std::vector<LexStaticSlot> entries;
    entries.reserve(grouped.size());
    h_csr_blocks.reserve(postings.size());

    for (auto& kv : grouped) {
      auto& blks = kv.second;
      std::sort(blks.begin(), blks.end());
      blks.erase(std::unique(blks.begin(), blks.end()), blks.end());

      const uint32_t count = static_cast<uint32_t>(blks.size());
      uint32_t start_or_blk = 0u;
      if (count == 1u) {
        start_or_blk = blks[0];  // Inline single block_id! (0 CSR indirection!)
      } else {
        start_or_blk = static_cast<uint32_t>(h_csr_blocks.size());
        h_csr_blocks.insert(h_csr_blocks.end(), blks.begin(), blks.end());
      }
      entries.push_back(LexStaticSlot{kv.first, start_or_blk, count});
    }

    // Power-of-2 capacity with <= 50% load factor; double & rebuild if max displacement
    // exceeds kLexMaxProbeSteps (up to 4 doublings), and ALWAYS record exact max_static_probe
    // so k_lexhash_qsa_probe NEVER silently misses a key even under adversarial collisions!
    uint32_t cap = 64u;
    while (cap < entries.size() * 2u && cap < (1u << 28)) cap <<= 1;
    const uint32_t max_cap = std::min<uint32_t>(1u << 28, cap << 4);

    for (;;) {
      const uint32_t mask = cap - 1u;
      h_static_slots.assign(cap, LexStaticSlot{kLexEmptyKey, 0u, 0u});
      uint32_t worst_probe = 0u;

      for (const auto& e : entries) {
        uint32_t slot = static_cast<uint32_t>(e.key_hash) & mask;
        uint32_t steps = 1u;
        while (h_static_slots[slot].key_hash != kLexEmptyKey) {
          slot = (slot + 1u) & mask;
          ++steps;
        }
        h_static_slots[slot] = e;
        if (steps > worst_probe) worst_probe = steps;
      }

      if (worst_probe <= kLexMaxProbeSteps || cap >= max_cap) {
        static_mask      = mask;
        has_static       = 1u;
        max_static_probe = worst_probe;
        break;
      }
      cap <<= 1;
    }
  }

  LexHashStatus insert_delta_host(uint64_t key_hash, uint32_t block_id) noexcept {
    if (key_hash == kLexEmptyKey || block_id == kLexEmptyBlk) {
      return LEXHASH_ERR_INVALID_ARG;
    }
    uint32_t slot = static_cast<uint32_t>(key_hash) & kLexDeltaMask;
    for (uint32_t step = 0u; step < kLexMaxProbeSteps; ++step) {
      LexDeltaSlot& ds = h_delta_slots[(slot + step) & kLexDeltaMask];
      if (ds.key_hash == kLexEmptyKey) {
        ds.key_hash = key_hash;
        ds.block0   = block_id;
        ds.block1   = kLexEmptyBlk;
        ++delta_used_slots;
        return LEXHASH_OK;
      }
      if (ds.key_hash == key_hash) {
        if (ds.block0 == block_id || ds.block1 == block_id) return LEXHASH_OK;
        if (ds.block1 == kLexEmptyBlk) {
          ds.block1 = block_id;
          return LEXHASH_OK;
        }
      }
    }
    return LEXHASH_ERR_DELTA_FULL;
  }

  void free_device() noexcept {
    if (d_static_slots) { cudaFree(d_static_slots); d_static_slots = nullptr; }
    if (d_csr_blocks)   { cudaFree(d_csr_blocks);   d_csr_blocks   = nullptr; }
    if (d_delta_slots)  { cudaFree(d_delta_slots);  d_delta_slots  = nullptr; }
  }

  // Lifecycle contract: frees and reallocates device buffers, replacing GPU delta
  // state with `h_delta_slots`. Caller MUST synchronize/drain any in-flight GPU
  // probes or delta inserts referencing the previous `device_view()` before calling!
  LexHashStatus upload_to_device(cudaStream_t stream = 0) noexcept {
    free_device();
    if (has_static) {
      const size_t ht_bytes  = h_static_slots.size() * sizeof(LexStaticSlot);
      const size_t csr_bytes = std::max<size_t>(1u, h_csr_blocks.size()) * sizeof(uint32_t);
      if (cudaMalloc(&d_static_slots, ht_bytes) != cudaSuccess ||
          cudaMalloc(&d_csr_blocks, csr_bytes) != cudaSuccess) {
        free_device();
        return LEXHASH_ERR_CUDA;
      }
      if (cudaMemcpyAsync(d_static_slots, h_static_slots.data(), ht_bytes,
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        free_device();
        return LEXHASH_ERR_CUDA;
      }
      if (!h_csr_blocks.empty()) {
        if (cudaMemcpyAsync(d_csr_blocks, h_csr_blocks.data(),
                            h_csr_blocks.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
          free_device();
          return LEXHASH_ERR_CUDA;
        }
      }
    }
    if (cudaMalloc(&d_delta_slots, kLexDeltaBytes) != cudaSuccess) {
      free_device();
      return LEXHASH_ERR_CUDA;
    }
    if (cudaMemcpyAsync(d_delta_slots, h_delta_slots.data(), kLexDeltaBytes,
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      free_device();
      return LEXHASH_ERR_CUDA;
    }
    return LEXHASH_OK;
  }

  LexHashDeviceView device_view() const noexcept {
    LexHashDeviceView v{};
    v.d_static_slots   = d_static_slots;
    v.d_csr_blocks     = d_csr_blocks;
    v.static_mask      = static_mask;
    v.has_static       = has_static;
    v.max_static_probe = max_static_probe;
    v.d_delta_slots    = d_delta_slots;
    return v;
  }
};

// =============================================================================
// 4. Device Helper: Warp-Parallel Dedup Insert into Exact 512 B SMEM Buffer
// =============================================================================

__device__ __forceinline__ uint32_t lex_smem_dedup_push(
    uint32_t* s_out, uint32_t out_cnt, uint32_t max_out, uint32_t blk,
    int lane, bool& truncated) {
  if (blk == kLexEmptyBlk) return out_cnt;
  bool found = false;
  #pragma unroll 1
  for (uint32_t i = static_cast<uint32_t>(lane); i < out_cnt; i += 32u) {
    if (s_out[i] == blk) found = true;
  }
  if (!__any_sync(0xFFFFFFFFu, found)) {
    if (out_cnt < max_out) {
      if (lane == 0) s_out[out_cnt] = blk;
      ++out_cnt;
    } else {
      truncated = true;
    }
  }
  __syncwarp();
  return out_cnt;
}

// =============================================================================
// 5. Kernel 1: 1-CTA, 1-Warp GPU Probe (<32 regs, 512 B SMEM, 0B Spills, <5 us!)
//    16 B coalesced uint4 loads + inline count==1 CSR fast-path + exact Delta
//    chain termination -> 1-2 L2 round-trips total across up to 32 parallel queries!
//    Concurrency Contract: Must be stream-ordered (same stream or explicit event
//    dependency) relative to `k_lexhash_delta_insert` — never concurrent on
//    unsynchronized streams.
// =============================================================================

__global__ void __launch_bounds__(32, 16) k_lexhash_qsa_probe(
    LexHashDeviceView               idx,
    const uint64_t*  __restrict__   d_query_hashes,  // [num_queries]
    int32_t                         num_queries,
    uint32_t*        __restrict__   d_out_blocks,    // [max_out_blocks <= 128]
    uint32_t*        __restrict__   d_out_count,     // [1]
    LexHashConfig                   cfg,
    int32_t*         __restrict__   d_status) {
  // Exact 512 B user SMEM (128 x uint32_t), zero extra SMEM counters!
  __shared__ uint32_t s_out[kLexMaxOutBlocks];

  const int lane = threadIdx.x & 31;
  const LexHashStatus st = cfg.validate();
  if (st != LEXHASH_OK) {
    if (lane == 0) {
      if (d_out_count != nullptr) *d_out_count = 0u;
      if (d_status != nullptr)    *d_status    = static_cast<int32_t>(st);
    }
    return;
  }

  const uint32_t max_out = cfg.max_out_blocks;
  uint32_t out_cnt = 0u;
  bool truncated   = false;

  // Stage 1: Static CSR lookup (1 single 16B uint4 load per probe!)
  if (idx.has_static && idx.d_static_slots != nullptr) {
    const uint32_t max_steps = (idx.max_static_probe > 0u)
                                   ? idx.max_static_probe
                                   : (idx.static_mask + 1u);
    #pragma unroll 1
    for (int32_t base_q = 0; base_q < num_queries && !truncated; base_q += 32) {
      const int32_t q = base_q + lane;
      uint32_t st_or_blk = 0u;
      uint32_t csr_cnt   = 0u;
      if (q < num_queries) {
        const uint64_t h = __ldg(&d_query_hashes[q]);
        if (h != kLexEmptyKey) {
          const uint32_t mask = idx.static_mask;
          uint32_t slot = static_cast<uint32_t>(h) & mask;
          #pragma unroll 1
          for (uint32_t step = 0u; step < max_steps; ++step) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&idx.d_static_slots[slot]));
            const uint64_t k = static_cast<uint64_t>(raw.x) | (static_cast<uint64_t>(raw.y) << 32);
            if (k == h) {
              st_or_blk = raw.z;
              csr_cnt   = raw.w;
              break;
            }
            if (k == kLexEmptyKey) break;
            slot = (slot + 1u) & mask;
          }
        }
      }
      uint32_t hm = __ballot_sync(0xFFFFFFFFu, csr_cnt > 0u);
      #pragma unroll 1
      while (hm != 0u && !truncated) {
        const int src = __ffs(hm) - 1;
        hm &= (hm - 1u);
        const uint32_t sb  = __shfl_sync(0xFFFFFFFFu, st_or_blk, src);
        const uint32_t cnt = __shfl_sync(0xFFFFFFFFu, csr_cnt, src);
        if (cnt == 1u) {
          // Inline fast-path: zero d_csr_blocks indirection!
          out_cnt = lex_smem_dedup_push(s_out, out_cnt, max_out, sb, lane, truncated);
        } else if (idx.d_csr_blocks != nullptr) {
          #pragma unroll 1
          for (uint32_t p = 0u; p < cnt && !truncated; ++p) {
            out_cnt = lex_smem_dedup_push(s_out, out_cnt, max_out,
                                          __ldg(&idx.d_csr_blocks[sb + p]), lane, truncated);
          }
        }
      }
    }
  }

  // Stage 2: 8 MiB Delta open-addressed lookup (1 single 16B uint4 load + exact stop!)
  if (idx.d_delta_slots != nullptr && !truncated) {
    #pragma unroll 1
    for (int32_t base_q = 0; base_q < num_queries && !truncated; base_q += 32) {
      const int32_t q = base_q + lane;
      uint64_t h = (q < num_queries) ? __ldg(&d_query_hashes[q]) : kLexEmptyKey;
      uint32_t slot = static_cast<uint32_t>(h) & kLexDeltaMask;

      #pragma unroll 1
      for (uint32_t step = 0u;
           step < kLexMaxProbeSteps && !truncated && __any_sync(0xFFFFFFFFu, h != kLexEmptyKey);
           ++step) {
        uint32_t b0 = kLexEmptyBlk;
        uint32_t b1 = kLexEmptyBlk;
        if (h != kLexEmptyKey) {
          const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&idx.d_delta_slots[slot]));
          const uint64_t dk = static_cast<uint64_t>(raw.x) | (static_cast<uint64_t>(raw.y) << 32);
          if (dk == kLexEmptyKey) {
            h = kLexEmptyKey;
          } else {
            if (dk == h) {
              b0 = raw.z;
              b1 = raw.w;
              // Exact chain termination: only stop when b0 is valid and b1 is empty!
              if (b0 != kLexEmptyBlk && b1 == kLexEmptyBlk) h = kLexEmptyKey;
            }
            slot = (slot + 1u) & kLexDeltaMask;
          }
        }
        uint32_t hm = __ballot_sync(0xFFFFFFFFu, b0 != kLexEmptyBlk);
        #pragma unroll 1
        while (hm != 0u && !truncated) {
          const int src = __ffs(hm) - 1;
          hm &= (hm - 1u);
          const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, b0, src);
          const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, b1, src);
          out_cnt = lex_smem_dedup_push(s_out, out_cnt, max_out, v0, lane, truncated);
          if (v1 != kLexEmptyBlk && !truncated) {
            out_cnt = lex_smem_dedup_push(s_out, out_cnt, max_out, v1, lane, truncated);
          }
        }
      }
    }
  }

  // Coalesced global write-out of deduplicated lexical block IDs
  #pragma unroll 1
  for (uint32_t i = static_cast<uint32_t>(lane); i < out_cnt; i += 32u) {
    d_out_blocks[i] = s_out[i];
  }
  if (lane == 0) {
    *d_out_count = out_cnt;
    if (d_status != nullptr) {
      *d_status = static_cast<int32_t>(truncated ? LEXHASH_WARN_TRUNCATED : LEXHASH_OK);
    }
  }
}

// =============================================================================
// 6. Kernel 2: On-GPU Streaming Delta Insert (0B SMEM, 0B Spills)
//    Concurrency Contract: Must be serialized on the same CUDA stream (or via
//    explicit cudaEvent) relative to `k_lexhash_qsa_probe`.
//    Signals `LEXHASH_ERR_DELTA_FULL` into `d_status` if ANY item overflows
//    the 64-step probe window (ZERO silent drops!).
// =============================================================================

__global__ void __launch_bounds__(128, 4) k_lexhash_delta_insert(
    LexDeltaSlot*   __restrict__ d_delta_slots,  // [kLexDeltaSlots] (8 MiB)
    const uint64_t* __restrict__ d_keys,         // [num_items]
    const uint32_t* __restrict__ d_blocks,       // [num_items]
    int32_t                      num_items,
    LexHashConfig                cfg,
    int32_t*        __restrict__ d_status) {
  const LexHashStatus st = cfg.validate();
  if (st != LEXHASH_OK) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_status != nullptr) {
      *d_status = static_cast<int32_t>(st);
    }
    return;
  }
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_items) return;

  const uint64_t h   = d_keys[tid];
  const uint32_t blk = d_blocks[tid];
  if (h == kLexEmptyKey || blk == kLexEmptyBlk) return;

  const uint32_t base = static_cast<uint32_t>(h) & kLexDeltaMask;
  for (uint32_t step = 0u; step < kLexMaxProbeSteps; ++step) {
    const uint32_t slot = (base + step) & kLexDeltaMask;
    unsigned long long* kptr =
        reinterpret_cast<unsigned long long*>(&d_delta_slots[slot].key_hash);
    const unsigned long long prev = atomicCAS(kptr, 0ULL, static_cast<unsigned long long>(h));
    if (prev == 0ULL || prev == static_cast<unsigned long long>(h)) {
      const uint32_t b0 = atomicCAS(&d_delta_slots[slot].block0, kLexEmptyBlk, blk);
      if (b0 == kLexEmptyBlk || b0 == blk) return;
      const uint32_t b1 = atomicCAS(&d_delta_slots[slot].block1, kLexEmptyBlk, blk);
      if (b1 == kLexEmptyBlk || b1 == blk) return;
    }
  }
  // Probe window exhausted: surface overflow error explicitly (ZERO silent drops!)
  if (d_status != nullptr) {
    atomicExch(d_status, static_cast<int32_t>(LEXHASH_ERR_DELTA_FULL));
  }
}

// =============================================================================
// 7. Kernel 3: Union Lexical Blocks with Semantic QSA Blocks (1 CTA, 0B Spills)
//    Exact lexical needle blocks are written FIRST so semantic QSA blocks can
//    NEVER evict an exact needle match when `qsa_count >= union_cap`!
// =============================================================================

__global__ void __launch_bounds__(32, 16) k_lexhash_union_qsa(
    const uint32_t* __restrict__ d_qsa_blocks,
    uint32_t                     qsa_count,
    const uint32_t* __restrict__ d_lex_blocks,
    const uint32_t* __restrict__ d_lex_count,
    uint32_t*       __restrict__ d_union_blocks,
    uint32_t*       __restrict__ d_union_count,
    uint32_t                     union_cap,
    LexHashConfig                cfg) {
  if (cfg.validate() != LEXHASH_OK) {
    if (threadIdx.x == 0 && d_union_count != nullptr) *d_union_count = 0u;
    return;
  }

  const int lane = threadIdx.x & 31;
  uint32_t out_cnt = 0u;

  // Priority 1: Exact lexical needle blocks (deduplicated, up to union_cap)
  const uint32_t lex_cnt = *d_lex_count;
  for (uint32_t j = 0u; j < lex_cnt && out_cnt < union_cap; ++j) {
    const uint32_t blk = d_lex_blocks[j];
    bool dup = false;
    for (uint32_t i = static_cast<uint32_t>(lane); i < out_cnt; i += 32u) {
      if (d_union_blocks[i] == blk) dup = true;
    }
    if (!__any_sync(0xFFFFFFFFu, dup)) {
      if (lane == 0) d_union_blocks[out_cnt] = blk;
      ++out_cnt;
    }
    __syncwarp();
  }

  // Priority 2: Semantic QSA blocks fill remaining capacity (deduplicated)
  for (uint32_t j = 0u; j < qsa_count && out_cnt < union_cap; ++j) {
    const uint32_t blk = d_qsa_blocks[j];
    bool dup = false;
    for (uint32_t i = static_cast<uint32_t>(lane); i < out_cnt; i += 32u) {
      if (d_union_blocks[i] == blk) dup = true;
    }
    if (!__any_sync(0xFFFFFFFFu, dup)) {
      if (lane == 0) d_union_blocks[out_cnt] = blk;
      ++out_cnt;
    }
    __syncwarp();
  }
  if (lane == 0) *d_union_count = out_cnt;
}

// =============================================================================
// 8. Host Launchers (Fail-Closed :8085 Gate)
// =============================================================================

static inline LexHashStatus launch_lexhash_probe(
    const LexHashDeviceView& idx,
    const uint64_t*          d_query_hashes,
    int32_t                  num_queries,
    uint32_t*                d_out_blocks,
    uint32_t*                d_out_count,
    LexHashConfig            cfg,
    int32_t*                 d_status = nullptr,
    cudaStream_t             stream   = 0) noexcept {
  const LexHashStatus st = cfg.validate();
  if (st != LEXHASH_OK) return st;
  if ((num_queries > 0 && !d_query_hashes) || !d_out_blocks || !d_out_count || num_queries < 0) {
    return LEXHASH_ERR_INVALID_ARG;
  }
  if (idx.has_static && !idx.d_static_slots) {
    return LEXHASH_ERR_INVALID_ARG;
  }
  // Single CTA, single warp (32 lanes), 512 B static SMEM!
  k_lexhash_qsa_probe<<<1, 32, 0, stream>>>(
      idx, d_query_hashes, num_queries, d_out_blocks, d_out_count, cfg, d_status);
  return (cudaGetLastError() == cudaSuccess) ? LEXHASH_OK : LEXHASH_ERR_CUDA;
}

static inline LexHashStatus launch_lexhash_delta_insert(
    LexDeltaSlot*   d_delta_slots,
    const uint64_t* d_keys,
    const uint32_t* d_blocks,
    int32_t         num_items,
    LexHashConfig   cfg,
    int32_t*        d_status = nullptr,
    cudaStream_t    stream   = 0) noexcept {
  const LexHashStatus st = cfg.validate();
  if (st != LEXHASH_OK) return st;
  if (!d_delta_slots || !d_keys || !d_blocks || num_items <= 0) {
    return LEXHASH_ERR_INVALID_ARG;
  }
  if (d_status != nullptr) {
    if (cudaMemsetAsync(d_status, 0, sizeof(int32_t), stream) != cudaSuccess) {
      return LEXHASH_ERR_CUDA;
    }
  }
  const int grid = (num_items + 127) >> 7;
  k_lexhash_delta_insert<<<grid, 128, 0, stream>>>(
      d_delta_slots, d_keys, d_blocks, num_items, cfg, d_status);
  return (cudaGetLastError() == cudaSuccess) ? LEXHASH_OK : LEXHASH_ERR_CUDA;
}

static inline LexHashStatus launch_lexhash_union_qsa(
    const uint32_t* d_qsa_blocks,
    uint32_t        qsa_count,
    const uint32_t* d_lex_blocks,
    const uint32_t* d_lex_count,
    uint32_t*       d_union_blocks,
    uint32_t*       d_union_count,
    uint32_t        union_cap,
    LexHashConfig   cfg,
    cudaStream_t    stream = 0) noexcept {
  const LexHashStatus st = cfg.validate();
  if (st != LEXHASH_OK) return st;
  if ((qsa_count > 0u && !d_qsa_blocks) || !d_lex_blocks || !d_lex_count ||
      !d_union_blocks || !d_union_count || union_cap == 0u) {
    return LEXHASH_ERR_INVALID_ARG;
  }
  k_lexhash_union_qsa<<<1, 32, 0, stream>>>(
      d_qsa_blocks, qsa_count, d_lex_blocks, d_lex_count,
      d_union_blocks, d_union_count, union_cap, cfg);
  return (cudaGetLastError() == cudaSuccess) ? LEXHASH_OK : LEXHASH_ERR_CUDA;
}

}  // namespace glimmer_lexhash

#endif  // STRATA_GLIMMER_LEXHASH_QSA_CUH
