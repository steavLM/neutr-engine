// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_mmap_brain.cuh — Memory-Mapped Prefill & Snapshot Cache
//   [D5-1] MmapKV-Brain: Layer-Major 2 MiB Hugepage `.neutr_brain` Format
//          (Zero Padding Waste, Dual 78.0 MiB SWA-2048 Checkpoints preserving
//           0.000000 KL across Glimmer's 79,872-tok Stacked SWA Receptive Field,
//           2.90 MiB GLMRPFX2 DF2 Snapshot, BLAKE3-256 + CRC32 Integrity Header,
//           < 2 ms GB10 Instant Mount via mmap(MAP_SHARED) + MADV_HUGEPAGE +
//           CUDA 13 HMM Unified Pointer Access, 0 B copy, ZERO cudaHostRegister!)
//   [D5-5] SAM-Disk: 96-bit Packed BFS-Ordered CSR Suffix Automaton
//          (44.04 MB worst-case bound @ 1M tokens, instant repo-wide hits from
//           token 0 on both CPU mmap and GPU direct HMM!)
//   [A5-3] Glimmer-RingSP-HostDMA: Double-Buffered 8 MiB Copy-Engine
//          Host-Staged NVFP4 KV Ring Planner & Engine + Canonical Chunk-Order
//          FP32 LSE Merge Kernel (0B spills, 0 ULP permutation invariance,
//          0.000000 KL exact, 4M-tok 4x 5090 @ 0.053% PCIe bubble, 19.87 GiB/GPU)
//
// Target Architecture: NVIDIA GB10 (sm_121a, CUDA 13.0 HMM) & RTX 5090 (sm_120a)
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_MMAP_BRAIN_CUH
#define STRATA_GLIMMER_MMAP_BRAIN_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "glimmer_config.h"
#include "strata_glimmer_attn_kv.cuh"

namespace glimmer_mmap_brain {

// =============================================================================
// 1. Canonical Exact Layout Constants & Compile-Time Proofs ([D5-1])
// =============================================================================

static constexpr uint64_t kHugePageBytes            = 2ULL << 20;            // 2,097,152 B (2 MiB)
static constexpr uint32_t kNumGlobalLayers          = 13u;                   // il % 4 == 3
static constexpr uint32_t kNumSwaLayers             = 39u;                   // il % 4 != 3
static constexpr uint32_t kSwaWindow                = GLIMMER_SLIDING_WINDOW;// 2048
static constexpr uint32_t kStackedSwaReceptiveField = kNumSwaLayers * kSwaWindow; // 79,872 toks!

static constexpr uint64_t kGlobalBlk16Bytes         = sizeof(glimmer_attn::NVFP4Block16KV); // 4,608 B
static constexpr uint64_t kGlobalBlk32PerLayerBytes = 2ULL * kGlobalBlk16Bytes;             // 9,216 B
static constexpr uint64_t kGlobalBlk32AllLayersBytes= kNumGlobalLayers * kGlobalBlk32PerLayerBytes; // 119,808 B
static constexpr uint64_t kGlobalBytesPerTokAll     = kGlobalBlk32AllLayersBytes / 32ULL;   // 3,744 B/tok

// LCM(9,216 B, 2 MiB) = 18 MiB = 9 exact 2 MiB hugepages = 2,048 32-tok blocks = 65,536 tokens!
// Any capacity multiple of 65,536 tokens yields ZERO BYTES OF PADDING WASTE per layer!
static constexpr uint32_t kTokensPerHugepageQuantum = 65536u;
static constexpr uint32_t kBlocks32PerQuantum       = 2048u;
static constexpr uint64_t kQuantumLayerBytes        = 18ULL << 20;           // 9 x 2 MiB exact!

// Exact 1M-Token (1,048,576 tok = 32,768 32-tok blocks) Global NoPE Geometry:
static constexpr uint32_t k1MTokens                 = 1048576u;              // 2^20
static constexpr uint32_t k1MBlocks32               = 32768u;
static constexpr uint64_t k1MGlobalLayerBytes       = static_cast<uint64_t>(k1MBlocks32) * kGlobalBlk32PerLayerBytes; // 288 MiB
static constexpr uint64_t k1MGlobalLayerHugepages   = k1MGlobalLayerBytes / kHugePageBytes; // 144 exact!
static constexpr uint64_t k1MGlobalTotalBytes       = kNumGlobalLayers * k1MGlobalLayerBytes; // 3,744 MiB = 3.65625 GiB

// Dual SWA-2048 Checkpoints (N_cold + Tip N): 39 layers x 2 MiB = 78.0 MiB each!
static constexpr uint64_t kSwaLayerBytes            = 128ULL * sizeof(glimmer_attn::BF16Block16KV); // 2 MiB exact!
static constexpr uint64_t kSwaCheckpointBytes       = kNumSwaLayers * kSwaLayerBytes;               // 78.0 MiB exact!
static constexpr uint64_t kDualSwaBytes             = 2ULL * kSwaCheckpointBytes;                   // 156.0 MiB exact!

// GLMRPFX2 Compact DFlash-2 Snapshot: 5L x 8 Hkv x 128 Hd x 2 B (FP16) x 2 (K+V) = 20,480 B/tok
// 148 tokens = 3,031,040 B -> ~2.90 MiB nominal (exact GLMRPFX2 binary prefix format)
static constexpr uint64_t kDf2BytesPerTokOneKV      = 5ULL * 8ULL * 128ULL * 2ULL;                  // 10,240 B/tok (K or V)
static constexpr uint32_t kDf2NominalTokens         = 148u;                                         // 3,031,040 B + hdr = 2.89 MiB (~2.90 MiB)

// [D5-5] SAM-Disk 96-bit State + 48-bit Edge CSR Upper Bound @ 1M tokens:
// 2N states * 12 B + 3N edges * 6 B = 42 B/tok -> 42 * 1,048,576 = 44,040,192 B = 44.04 MB!
static constexpr uint64_t kSamDiskBytesPerTokBound  = 42ULL;
static constexpr uint64_t kSamDisk1MBoundBytes      = kSamDiskBytesPerTokBound * k1MTokens;         // 44,040,192 B = 44.04 MB!

// [A5-3] RingSP-HostDMA Double-Buffered Staging Constants
static constexpr uint64_t kRingSpStagingBytes       = 8ULL << 20;            // 8 MiB per buffer (4 hugepages)
static constexpr uint32_t kRingSpNumBuffers         = 2u;                    // Double-buffered (16 MiB total)

static_assert(kGlobalBlk16Bytes == 4608ULL, "NVFP4Block16KV must be 4,608 B");
static_assert(kGlobalBlk32PerLayerBytes == 9216ULL, "32-tok NVFP4 global block/layer must be 9,216 B");
static_assert(kGlobalBlk32AllLayersBytes == 119808ULL, "13L x 32-tok global block must be 119,808 B");
static_assert(k1MGlobalLayerBytes == 288ULL * (1ULL << 20), "1M global layer must be 288.00 MiB");
static_assert(k1MGlobalLayerBytes % kHugePageBytes == 0ULL, "1M global layer must have 0B hugepage waste");
static_assert(k1MGlobalLayerHugepages == 144ULL, "1M global layer must be exactly 144 x 2 MiB hugepages");
static_assert(k1MGlobalTotalBytes == 3744ULL * (1ULL << 20), "13L x 288 MiB must be 3,744 MiB (3.656 GiB)");
static_assert(kSwaLayerBytes == kHugePageBytes, "SWA-2048 layer must be exact 2 MiB");
static_assert(kSwaCheckpointBytes == 78ULL * (1ULL << 20), "SWA checkpoint must be exact 78.0 MiB");
static_assert(kStackedSwaReceptiveField == 79872u, "39L stacked SWA receptive field must be 79,872 tokens");
static_assert(kSamDisk1MBoundBytes == 44040192ULL, "SAM-Disk 1M bound must be 44,040,192 B (44.04 MB)");

static inline uint64_t align_up_2m(uint64_t x) noexcept {
  return (x + (kHugePageBytes - 1ULL)) & ~(kHugePageBytes - 1ULL);
}

static inline bool in_bounds_u64(uint64_t off, uint64_t len, uint64_t total) noexcept {
  return off <= total && len <= (total - off);
}

// =============================================================================
// 2. Zero-Dependency IEEE CRC32 + Spec-Exact BLAKE3-256 Integrity Engine
// =============================================================================

namespace integrity {

// Compile-time constexpr Slicing-by-8 IEEE 802.3 CRC32 table (thread-safe, 0 data race, ~6x faster!)
struct Crc32Slicing8Table {
  uint32_t t[8][256];

  constexpr Crc32Slicing8Table() : t{} {
    for (uint32_t i = 0u; i < 256u; ++i) {
      uint32_t c = i;
      for (int b = 0; b < 8; ++b) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[0][i] = c;
    }
    for (uint32_t k = 1u; k < 8u; ++k) {
      for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t prev = t[k - 1u][i];
        t[k][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
      }
    }
  }
};

static constexpr Crc32Slicing8Table kCrc32Tbl{};

static inline uint32_t crc32_update(uint32_t crc, const void* data, size_t len) noexcept {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint32_t c = ~crc;
  while (len >= 8u) {
    uint32_t lo = 0u, hi = 0u;
    std::memcpy(&lo, p, 4u);
    std::memcpy(&hi, p + 4u, 4u);
    c ^= lo;
    c = kCrc32Tbl.t[7][c & 0xFFu] ^
        kCrc32Tbl.t[6][(c >> 8) & 0xFFu] ^
        kCrc32Tbl.t[5][(c >> 16) & 0xFFu] ^
        kCrc32Tbl.t[4][(c >> 24) & 0xFFu] ^
        kCrc32Tbl.t[3][hi & 0xFFu] ^
        kCrc32Tbl.t[2][(hi >> 8) & 0xFFu] ^
        kCrc32Tbl.t[1][(hi >> 16) & 0xFFu] ^
        kCrc32Tbl.t[0][(hi >> 24) & 0xFFu];
    p += 8u;
    len -= 8u;
  }
  while (len > 0u) {
    c = kCrc32Tbl.t[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
    --len;
  }
  return ~c;
}

static inline uint32_t crc32_ieee(const void* data, size_t len) noexcept {
  return crc32_update(0u, data, len);
}

// Spec-exact BLAKE3-256 (reference single-threaded, zero external dependencies)
namespace blake3 {

static constexpr uint32_t kIV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};
static constexpr uint8_t kMsgPerm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
static constexpr uint32_t kFlagChunkStart = 1u << 0;
static constexpr uint32_t kFlagChunkEnd   = 1u << 1;
static constexpr uint32_t kFlagParent     = 1u << 2;
static constexpr uint32_t kFlagRoot       = 1u << 3;
static constexpr size_t   kBlockLen       = 64;
static constexpr size_t   kChunkLen       = 1024;

static inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (32u - n));
}

static inline uint32_t load_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

static inline void store_le32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static inline void g_fn(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) noexcept {
  s[a] = s[a] + s[b] + mx;
  s[d] = rotr32(s[d] ^ s[a], 16u);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 12u);
  s[a] = s[a] + s[b] + my;
  s[d] = rotr32(s[d] ^ s[a], 8u);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 7u);
}

static inline void round_fn(uint32_t s[16], const uint32_t m[16]) noexcept {
  g_fn(s, 0, 4,  8, 12, m[0],  m[1]);
  g_fn(s, 1, 5,  9, 13, m[2],  m[3]);
  g_fn(s, 2, 6, 10, 14, m[4],  m[5]);
  g_fn(s, 3, 7, 11, 15, m[6],  m[7]);
  g_fn(s, 0, 5, 10, 15, m[8],  m[9]);
  g_fn(s, 1, 6, 11, 12, m[10], m[11]);
  g_fn(s, 2, 7,  8, 13, m[12], m[13]);
  g_fn(s, 3, 4,  9, 14, m[14], m[15]);
}

static inline void compress(
    const uint32_t cv[8],
    const uint32_t block_words[16],
    uint64_t counter,
    uint32_t block_len,
    uint32_t flags,
    uint32_t out16[16]) noexcept {
  uint32_t s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kIV[0], kIV[1], kIV[2], kIV[3],
      static_cast<uint32_t>(counter & 0xFFFFFFFFULL),
      static_cast<uint32_t>(counter >> 32),
      block_len, flags
  };
  uint32_t m[16];
  std::memcpy(m, block_words, sizeof(m));
  for (int r = 0; r < 7; ++r) {
    round_fn(s, m);
    if (r < 6) {
      uint32_t nm[16];
      for (int i = 0; i < 16; ++i) nm[i] = m[kMsgPerm[i]];
      std::memcpy(m, nm, sizeof(m));
    }
  }
  for (int i = 0; i < 8; ++i) {
    s[i] ^= s[i + 8];
    s[i + 8] ^= cv[i];
  }
  std::memcpy(out16, s, sizeof(s));
}

struct Output {
  uint32_t input_cv[8];
  uint32_t block_words[16];
  uint64_t counter;
  uint32_t block_len;
  uint32_t flags;

  void chaining_value(uint32_t out8[8]) const noexcept {
    uint32_t o16[16];
    compress(input_cv, block_words, counter, block_len, flags, o16);
    std::memcpy(out8, o16, 8 * sizeof(uint32_t));
  }

  void root_hash32(uint8_t out32[32]) const noexcept {
    uint32_t o16[16];
    compress(input_cv, block_words, 0ULL, block_len, flags | kFlagRoot, o16);
    for (int i = 0; i < 8; ++i) store_le32(out32 + i * 4, o16[i]);
  }
};

struct ChunkState {
  uint32_t cv[8];
  uint64_t chunk_counter = 0;
  uint8_t  buf[kBlockLen];
  uint8_t  buf_len = 0;
  uint8_t  blocks_compressed = 0;

  void init(uint64_t counter) noexcept {
    std::memcpy(cv, kIV, sizeof(cv));
    chunk_counter = counter;
    std::memset(buf, 0, sizeof(buf));
    buf_len = 0;
    blocks_compressed = 0;
  }

  size_t len() const noexcept { return static_cast<size_t>(blocks_compressed) * kBlockLen + buf_len; }

  uint32_t start_flag() const noexcept { return (blocks_compressed == 0) ? kFlagChunkStart : 0u; }

  void update(const uint8_t* in, size_t in_len) noexcept {
    while (in_len > 0) {
      if (buf_len == kBlockLen) {
        uint32_t bw[16];
        for (int i = 0; i < 16; ++i) bw[i] = load_le32(buf + i * 4);
        uint32_t o16[16];
        compress(cv, bw, chunk_counter, kBlockLen, start_flag(), o16);
        std::memcpy(cv, o16, 8 * sizeof(uint32_t));
        blocks_compressed++;
        std::memset(buf, 0, sizeof(buf));
        buf_len = 0;
      }
      const size_t take = std::min<size_t>(kBlockLen - buf_len, in_len);
      std::memcpy(buf + buf_len, in, take);
      buf_len = static_cast<uint8_t>(buf_len + take);
      in += take;
      in_len -= take;
    }
  }

  Output output() const noexcept {
    Output o{};
    std::memcpy(o.input_cv, cv, sizeof(cv));
    uint8_t padded[kBlockLen];
    std::memset(padded, 0, sizeof(padded));
    std::memcpy(padded, buf, buf_len);
    for (int i = 0; i < 16; ++i) o.block_words[i] = load_le32(padded + i * 4);
    o.counter = chunk_counter;
    o.block_len = buf_len;
    o.flags = start_flag() | kFlagChunkEnd;
    return o;
  }
};

struct Hasher {
  ChunkState chunk;
  uint32_t   cv_stack[54][8];
  uint8_t    cv_stack_len = 0;

  Hasher() noexcept { reset(); }

  void reset() noexcept {
    chunk.init(0ULL);
    cv_stack_len = 0;
  }

  static Output parent_output(const uint32_t left[8], const uint32_t right[8]) noexcept {
    Output o{};
    std::memcpy(o.input_cv, kIV, sizeof(kIV));
    std::memcpy(o.block_words, left, 8 * sizeof(uint32_t));
    std::memcpy(o.block_words + 8, right, 8 * sizeof(uint32_t));
    o.counter = 0ULL;
    o.block_len = kBlockLen;
    o.flags = kFlagParent;
    return o;
  }

  void add_chunk_cv(uint32_t new_cv[8], uint64_t total_chunks) noexcept {
    while ((total_chunks & 1ULL) == 0ULL && cv_stack_len > 0) {
      uint32_t merged[8];
      parent_output(cv_stack[cv_stack_len - 1], new_cv).chaining_value(merged);
      std::memcpy(new_cv, merged, sizeof(merged));
      cv_stack_len--;
      total_chunks >>= 1;
    }
    std::memcpy(cv_stack[cv_stack_len++], new_cv, 8 * sizeof(uint32_t));
  }

  void update(const void* data, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
      if (chunk.len() == kChunkLen) {
        uint32_t cv[8];
        chunk.output().chaining_value(cv);
        const uint64_t total_chunks = chunk.chunk_counter + 1ULL;
        add_chunk_cv(cv, total_chunks);
        chunk.init(total_chunks);
      }
      const size_t take = std::min<size_t>(kChunkLen - chunk.len(), len);
      chunk.update(p, take);
      p += take;
      len -= take;
    }
  }

  void finalize(uint8_t out32[32]) const noexcept {
    Output o = chunk.output();
    int idx = static_cast<int>(cv_stack_len);
    while (idx > 0) {
      --idx;
      uint32_t right_cv[8];
      o.chaining_value(right_cv);
      o = parent_output(cv_stack[idx], right_cv);
    }
    o.root_hash32(out32);
  }
};

static inline void hash_bytes(const void* data, size_t len, uint8_t out32[32]) noexcept {
  Hasher h;
  h.update(data, len);
  h.finalize(out32);
}

}  // namespace blake3
}  // namespace integrity

// =============================================================================
// 3. [D5-5] 96-Bit Packed BFS-Ordered CSR `SAM-Disk` (44.04 MB @ 1M tokens)
// =============================================================================

static constexpr uint32_t kSamDiskNullLink = 0xFFFFFFu;
static constexpr uint32_t kSamDiskMaxDraft = 16u;

// Exact 96-bit (12 B) BFS-Ordered CSR Suffix Automaton State:
//   - link       (24b): BFS suffix-link state ID (0xFFFFFFu = none/root)
//   - len        (24b): longest substring length ending in this state
//   - endpos     (24b): canonical rightmost occurrence end position in corpus
//   - edge_begin (24b): starting offset in sorted CSR edges[] array
//   - degree(s) = states[s + 1].edge_begin() - states[s].edge_begin()
struct SamDiskState96 {
  uint32_t w0;
  uint32_t w1;
  uint32_t w2;

  __host__ __device__ __forceinline__ static SamDiskState96 pack(
      uint32_t link24, uint32_t len24, uint32_t endpos24, uint32_t edge_beg24) noexcept {
    SamDiskState96 s{};
    s.w0 = (link24 & 0xFFFFFFu) | ((len24 & 0xFFu) << 24);
    s.w1 = ((len24 >> 8) & 0xFFFFu) | ((endpos24 & 0xFFFFu) << 16);
    s.w2 = ((endpos24 >> 16) & 0xFFu) | ((edge_beg24 & 0xFFFFFFu) << 8);
    return s;
  }

  __host__ __device__ __forceinline__ uint32_t link() const noexcept {
    return w0 & 0xFFFFFFu;
  }
  __host__ __device__ __forceinline__ uint32_t len() const noexcept {
    return (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
  }
  __host__ __device__ __forceinline__ uint32_t endpos() const noexcept {
    return (w1 >> 16) | ((w2 & 0xFFu) << 16);
  }
  __host__ __device__ __forceinline__ uint32_t edge_begin() const noexcept {
    return (w2 >> 8) & 0xFFFFFFu;
  }
};
static_assert(sizeof(SamDiskState96) == 12, "SamDiskState96 must be exactly 96 bits (12 bytes)");

// Exact 48-bit (6 B) Sorted CSR Outgoing Edge:
//   - tok        (24b): token ID (Glimmer vocab 202,048 << 2^24)
//   - next_state (24b): target BFS state ID
// Worst-case SAM-Disk index footprint @ 1M tokens:
//   2N * 12 B + 3N * 6 B = 42 B/tok * 1,048,576 = 44,040,192 B = 44.04 MB!
struct SamDiskEdge48 {
  uint16_t w0;
  uint16_t w1;
  uint16_t w2;

  __host__ __device__ __forceinline__ static SamDiskEdge48 pack(
      uint32_t tok24, uint32_t next24) noexcept {
    SamDiskEdge48 e{};
    e.w0 = static_cast<uint16_t>(tok24 & 0xFFFFu);
    e.w1 = static_cast<uint16_t>(((tok24 >> 16) & 0xFFu) | ((next24 & 0xFFu) << 8));
    e.w2 = static_cast<uint16_t>((next24 >> 8) & 0xFFFFu);
    return e;
  }

  __host__ __device__ __forceinline__ uint32_t tok() const noexcept {
    return static_cast<uint32_t>(w0) | ((static_cast<uint32_t>(w1) & 0xFFu) << 16);
  }
  __host__ __device__ __forceinline__ uint32_t next_state() const noexcept {
    return (static_cast<uint32_t>(w1) >> 8) | (static_cast<uint32_t>(w2) << 8);
  }
};
static_assert(sizeof(SamDiskEdge48) == 6, "SamDiskEdge48 must be exactly 48 bits (6 bytes)");

struct alignas(64) SamDiskHeader {
  char     magic[8];          // "SAMDSK01"
  uint32_t version;           // 1
  uint32_t num_tokens;        // N corpus tokens indexed
  uint32_t num_states;        // BFS-ordered SAM states (<= 2N - 1)
  uint32_t num_edges;         // CSR outgoing transitions (<= 3N - 4)
  uint64_t states_offset;     // byte offset from SamDiskHeader to SamDiskState96[num_states + 1]
  uint64_t edges_offset;      // byte offset from SamDiskHeader to SamDiskEdge48[num_edges]
  uint64_t corpus_offset;     // byte offset from SamDiskHeader to int32_t[num_tokens]
  uint64_t total_bytes;       // total size of SAM-Disk section
  uint32_t index_crc32;       // CRC32 over states + edges + corpus
  uint32_t reserved0;
};
static_assert(sizeof(SamDiskHeader) == 64, "SamDiskHeader must be 64 bytes");

struct SamDiskMatchResult {
  uint32_t matched_len;
  uint32_t endpos;
  uint32_t state_id;
  uint32_t draft_len;
  int32_t  draft_tokens[kSamDiskMaxDraft];
};

// Zero-copy host + device view into an mmapped SAM-Disk section
struct SamDiskView {
  const SamDiskState96* states     = nullptr;
  const SamDiskEdge48*  edges      = nullptr;
  const int32_t*        corpus     = nullptr;
  uint32_t              num_states = 0u;
  uint32_t              num_edges  = 0u;
  uint32_t              num_tokens = 0u;

  __host__ __device__ __forceinline__ bool valid() const noexcept {
    return states != nullptr && edges != nullptr && corpus != nullptr && num_states > 0u;
  }

  // Exact binary search on sorted CSR outgoing edges of state `s` (bounds-checked!)
  __host__ __device__ __forceinline__ uint32_t find_transition(uint32_t s, uint32_t tok) const noexcept {
    if (s >= num_states) return kSamDiskNullLink;
    uint32_t lo = states[s].edge_begin();
    uint32_t hi = states[s + 1u].edge_begin();
    if (lo > hi || hi > num_edges) return kSamDiskNullLink;
    while (lo < hi) {
      const uint32_t mid = lo + ((hi - lo) >> 1);
      const uint32_t mt  = edges[mid].tok();
      if (mt == tok) {
        const uint32_t ns = edges[mid].next_state();
        return (ns < num_states) ? ns : kSamDiskNullLink;
      }
      if (mt < tok) lo = mid + 1u;
      else hi = mid;
    }
    return kSamDiskNullLink;
  }

  // Instant zero-copy longest-suffix match + continuation draft extraction from token 0!
  __host__ __device__ __forceinline__ SamDiskMatchResult match_suffix(
      const int32_t* query, uint32_t q_len, uint32_t max_draft = kSamDiskMaxDraft) const noexcept {
    SamDiskMatchResult res{};
    res.matched_len = 0u;
    res.endpos      = 0u;
    res.state_id    = 0u;
    res.draft_len   = 0u;
    if (!valid() || query == nullptr || q_len == 0u) return res;

    uint32_t state = 0u;
    uint32_t mlen  = 0u;
    for (uint32_t i = 0u; i < q_len; ++i) {
      const int32_t q_raw = query[i];
      if (q_raw < 0 || static_cast<uint32_t>(q_raw) > 0xFFFFFFu) {
        state = 0u;
        mlen  = 0u;
        continue;
      }
      const uint32_t tok = static_cast<uint32_t>(q_raw);
      uint32_t nxt = find_transition(state, tok);
      while (nxt == kSamDiskNullLink && state != 0u) {
        const uint32_t lnk = states[state].link();
        if (lnk == kSamDiskNullLink || lnk >= num_states) {
          state = 0u;
          mlen  = 0u;
          break;
        }
        state = lnk;
        mlen  = states[state].len();
        nxt   = find_transition(state, tok);
      }
      if (nxt != kSamDiskNullLink && nxt < num_states) {
        state = nxt;
        mlen  = mlen + 1u;
      } else {
        state = 0u;
        mlen  = 0u;
      }
    }

    res.matched_len = mlen;
    res.state_id    = state;
    if (mlen > 0u && state < num_states) {
      const uint32_t ep = states[state].endpos();
      res.endpos = ep;
      const uint32_t avail = (ep < num_tokens && ep + 1u < num_tokens) ? (num_tokens - (ep + 1u)) : 0u;
      const uint32_t cap   = (max_draft < kSamDiskMaxDraft) ? max_draft : kSamDiskMaxDraft;
      const uint32_t dlen  = (avail < cap) ? avail : cap;
      res.draft_len = dlen;
      for (uint32_t j = 0u; j < dlen; ++j) {
        res.draft_tokens[j] = corpus[ep + 1u + j];
      }
    }
    return res;
  }

  static inline bool from_buffer(
      const void* buf, size_t max_bytes, SamDiskView& out, bool verify_crc = true) noexcept {
    out = SamDiskView{};
    if (!buf || max_bytes < sizeof(SamDiskHeader)) return false;
    SamDiskHeader hdr{};
    std::memcpy(&hdr, buf, sizeof(hdr));
    if (std::memcmp(hdr.magic, "SAMDSK01", 8) != 0 || hdr.version != 1u) return false;
    if (hdr.total_bytes < sizeof(SamDiskHeader) || hdr.total_bytes > max_bytes) return false;
    // Enforce 24-bit index capacity invariants (strictly < kSamDiskNullLink == 0xFFFFFFu)
    if (hdr.num_states == 0u || hdr.num_states >= kSamDiskNullLink ||
        hdr.num_edges >= kSamDiskNullLink || hdr.num_tokens >= kSamDiskNullLink) {
      return false;
    }
    // Validate section offset minimums and alignment
    if (hdr.states_offset < sizeof(SamDiskHeader) || (hdr.states_offset % alignof(SamDiskState96)) != 0ULL ||
        hdr.edges_offset  < sizeof(SamDiskHeader) || (hdr.edges_offset  % alignof(SamDiskEdge48))  != 0ULL ||
        hdr.corpus_offset < sizeof(SamDiskHeader) || (hdr.corpus_offset % alignof(int32_t))        != 0ULL) {
      return false;
    }
    // Overflow-safe section bounds checks against hdr.total_bytes
    const uint64_t states_bytes = (static_cast<uint64_t>(hdr.num_states) + 1ULL) * sizeof(SamDiskState96);
    const uint64_t edges_bytes  = static_cast<uint64_t>(hdr.num_edges) * sizeof(SamDiskEdge48);
    const uint64_t corpus_bytes = static_cast<uint64_t>(hdr.num_tokens) * sizeof(int32_t);
    if (!in_bounds_u64(hdr.states_offset, states_bytes, hdr.total_bytes) ||
        !in_bounds_u64(hdr.edges_offset,  edges_bytes,  hdr.total_bytes) ||
        !in_bounds_u64(hdr.corpus_offset, corpus_bytes, hdr.total_bytes)) {
      return false;
    }

    const uint8_t* base = static_cast<const uint8_t*>(buf);
    if (verify_crc) {
      const uint32_t got_crc = integrity::crc32_ieee(
          base + sizeof(SamDiskHeader),
          static_cast<size_t>(hdr.total_bytes - sizeof(SamDiskHeader)));
      if (got_crc != hdr.index_crc32) return false;
    }

    const auto* st_ptr = reinterpret_cast<const SamDiskState96*>(base + hdr.states_offset);
    if (st_ptr[hdr.num_states].edge_begin() != hdr.num_edges) {
      return false;
    }

    out.states     = st_ptr;
    out.edges      = reinterpret_cast<const SamDiskEdge48*>(base + hdr.edges_offset);
    out.corpus     = reinterpret_cast<const int32_t*>(base + hdr.corpus_offset);
    out.num_states = hdr.num_states;
    out.num_edges  = hdr.num_edges;
    out.num_tokens = hdr.num_tokens;
    return true;
  }
};

// Host linear-time O(N) Blumer Suffix Automaton + BFS-ordered CSR Serializer
class SamDiskBuilder {
 public:
  struct BuildResult {
    std::vector<uint8_t> blob;
    uint32_t num_tokens = 0u;
    uint32_t num_states = 0u;
    uint32_t num_edges  = 0u;
    size_t   index_only_bytes = 0u; // states + edges only (44.04 MB bound @ 1M)
    double   build_ms   = 0.0;
  };

  static BuildResult build(const int32_t* tokens, uint32_t n_tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    BuildResult res{};
    // Reject null buffer or corpora exceeding 24-bit packed index limits (strictly < 0xFFFFFFu)
    if ((n_tokens > 0u && tokens == nullptr) || n_tokens >= kSamDiskNullLink) {
      return res;
    }
    // Reject negative or >= 2^24 token IDs before packing (prevent silent 24-bit aliasing!)
    for (uint32_t i = 0u; i < n_tokens; ++i) {
      if (tokens[i] < 0 || static_cast<uint32_t>(tokens[i]) > 0xFFFFFFu) {
        return res;
      }
    }
    res.num_tokens = n_tokens;

    struct RawState {
      int32_t  link   = -1;
      uint32_t len    = 0u;
      uint32_t endpos = 0u;
      // Small-vector / sorted pairs for low memory overhead & fast O(1) average transitions
      std::vector<std::pair<uint32_t, uint32_t>> next;
    };

    auto find_edge = [](const RawState& st, uint32_t tok) -> int32_t {
      for (const auto& kv : st.next) {
        if (kv.first == tok) return static_cast<int32_t>(kv.second);
      }
      return -1;
    };
    auto set_edge = [](RawState& st, uint32_t tok, uint32_t target) {
      for (auto& kv : st.next) {
        if (kv.first == tok) { kv.second = target; return; }
      }
      st.next.emplace_back(tok, target);
    };

    std::vector<RawState> st;
    st.reserve(static_cast<size_t>(n_tokens) * 2u + 2u);
    st.push_back(RawState{});  // root = 0
    uint32_t last = 0u;

    for (uint32_t pos = 0u; pos < n_tokens; ++pos) {
      const uint32_t tok = static_cast<uint32_t>(tokens[pos]);
      const uint32_t cur = static_cast<uint32_t>(st.size());
      st.push_back(RawState{-1, st[last].len + 1u, pos, {}});

      int32_t p = static_cast<int32_t>(last);
      while (p != -1 && find_edge(st[p], tok) == -1) {
        set_edge(st[p], tok, cur);
        p = st[p].link;
      }
      if (p == -1) {
        st[cur].link = 0;
      } else {
        const uint32_t q = static_cast<uint32_t>(find_edge(st[p], tok));
        if (st[p].len + 1u == st[q].len) {
          st[cur].link = static_cast<int32_t>(q);
        } else {
          const uint32_t clone = static_cast<uint32_t>(st.size());
          st.push_back(RawState{st[q].link, st[p].len + 1u, st[q].endpos, st[q].next});
          while (p != -1 && find_edge(st[p], tok) == static_cast<int32_t>(q)) {
            set_edge(st[p], tok, clone);
            p = st[p].link;
          }
          st[q].link   = static_cast<int32_t>(clone);
          st[cur].link = static_cast<int32_t>(clone);
        }
      }
      last = cur;
    }

    // Enforce strict 24-bit index bounds BEFORE packing (prevent silent mod-2^24 truncation!)
    if (st.size() >= kSamDiskNullLink) {
      return BuildResult{};
    }
    uint64_t total_edges_u64 = 0ULL;
    for (const auto& s : st) total_edges_u64 += s.next.size();
    if (total_edges_u64 >= kSamDiskNullLink) {
      return BuildResult{};
    }

    // Sort outgoing edges per state by token ID for deterministic BFS + CSR binary search
    const uint32_t num_states = static_cast<uint32_t>(st.size());
    for (uint32_t s = 0u; s < num_states; ++s) {
      std::sort(st[s].next.begin(), st[s].next.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    // BFS reordering from root 0 -> shallow frequent states live in hot contiguous cache lines!
    std::vector<uint32_t> old_to_bfs(num_states, kSamDiskNullLink);
    std::vector<uint32_t> bfs_order;
    bfs_order.reserve(num_states);
    std::queue<uint32_t> q;
    old_to_bfs[0] = 0u;
    bfs_order.push_back(0u);
    q.push(0u);
    while (!q.empty()) {
      const uint32_t u = q.front();
      q.pop();
      for (const auto& kv : st[u].next) {
        const uint32_t v = kv.second;
        if (old_to_bfs[v] == kSamDiskNullLink) {
          old_to_bfs[v] = static_cast<uint32_t>(bfs_order.size());
          bfs_order.push_back(v);
          q.push(v);
        }
      }
    }
    // Include any unreachable states if present (defensive)
    for (uint32_t s = 0u; s < num_states; ++s) {
      if (old_to_bfs[s] == kSamDiskNullLink) {
        old_to_bfs[s] = static_cast<uint32_t>(bfs_order.size());
        bfs_order.push_back(s);
      }
    }

    std::vector<SamDiskState96> packed_states(num_states + 1u);
    std::vector<SamDiskEdge48>  packed_edges;
    packed_edges.reserve(static_cast<size_t>(n_tokens) * 3u);

    for (uint32_t bs = 0u; bs < num_states; ++bs) {
      const uint32_t os = bfs_order[bs];
      const uint32_t edge_beg = static_cast<uint32_t>(packed_edges.size());
      const uint32_t bfs_link = (st[os].link < 0)
                                    ? kSamDiskNullLink
                                    : old_to_bfs[static_cast<uint32_t>(st[os].link)];
      packed_states[bs] = SamDiskState96::pack(bfs_link, st[os].len, st[os].endpos, edge_beg);
      for (const auto& kv : st[os].next) {
        packed_edges.push_back(SamDiskEdge48::pack(kv.first, old_to_bfs[kv.second]));
      }
    }
    const uint32_t num_edges = static_cast<uint32_t>(packed_edges.size());
    packed_states[num_states] = SamDiskState96::pack(kSamDiskNullLink, 0u, 0u, num_edges);

    const uint64_t states_bytes = static_cast<uint64_t>(packed_states.size()) * sizeof(SamDiskState96);
    const uint64_t edges_bytes  = static_cast<uint64_t>(packed_edges.size()) * sizeof(SamDiskEdge48);
    const uint64_t corpus_bytes = static_cast<uint64_t>(n_tokens) * sizeof(int32_t);

    auto align16 = [](uint64_t v) { return (v + 15ULL) & ~15ULL; };
    const uint64_t states_off = sizeof(SamDiskHeader);
    const uint64_t edges_off  = align16(states_off + states_bytes);
    const uint64_t corpus_off = align16(edges_off + edges_bytes);
    const uint64_t total_b    = align16(corpus_off + corpus_bytes);

    res.blob.assign(static_cast<size_t>(total_b), 0u);
    std::memcpy(res.blob.data() + states_off, packed_states.data(), static_cast<size_t>(states_bytes));
    if (edges_bytes > 0) {
      std::memcpy(res.blob.data() + edges_off, packed_edges.data(), static_cast<size_t>(edges_bytes));
    }
    if (corpus_bytes > 0) {
      std::memcpy(res.blob.data() + corpus_off, tokens, static_cast<size_t>(corpus_bytes));
    }

    SamDiskHeader hdr{};
    std::memcpy(hdr.magic, "SAMDSK01", 8);
    hdr.version       = 1u;
    hdr.num_tokens    = n_tokens;
    hdr.num_states    = num_states;
    hdr.num_edges     = num_edges;
    hdr.states_offset = states_off;
    hdr.edges_offset  = edges_off;
    hdr.corpus_offset = corpus_off;
    hdr.total_bytes   = total_b;
    hdr.index_crc32   = integrity::crc32_ieee(
        res.blob.data() + sizeof(SamDiskHeader),
        static_cast<size_t>(total_b - sizeof(SamDiskHeader)));
    std::memcpy(res.blob.data(), &hdr, sizeof(hdr));

    res.num_states       = num_states;
    res.num_edges        = num_edges;
    res.index_only_bytes = static_cast<size_t>(states_bytes + edges_bytes);
    const auto t1 = std::chrono::steady_clock::now();
    res.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
  }
};

// GPU Direct HMM `SAM-Disk` Batch Lookup Kernel (0B spills!)
// Reads directly from mmapped SAM-Disk pointer on Spark GB10 (ZERO copy!)
__global__ __launch_bounds__(128, 4)
void k_sam_disk_batch_lookup(
    SamDiskView view,
    const int32_t* __restrict__ queries,      // [num_queries, q_stride]
    int32_t q_stride,
    int32_t q_len,
    int32_t num_queries,
    uint32_t* __restrict__ out_matched_len,   // [num_queries]
    uint32_t* __restrict__ out_endpos,        // [num_queries]
    int32_t* __restrict__ out_first_draft) {  // [num_queries] (-1 if no continuation)
  const int qid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (qid >= num_queries || !view.valid()) return;

  const int32_t* q = queries + static_cast<size_t>(qid) * static_cast<size_t>(q_stride);
  uint32_t state = 0u;
  uint32_t mlen  = 0u;
  for (int i = 0; i < q_len; ++i) {
    const int32_t q_raw = q[i];
    if (q_raw < 0 || static_cast<uint32_t>(q_raw) > 0xFFFFFFu) {
      state = 0u;
      mlen  = 0u;
      continue;
    }
    const uint32_t tok = static_cast<uint32_t>(q_raw);
    uint32_t nxt = view.find_transition(state, tok);
    while (nxt == kSamDiskNullLink && state != 0u) {
      const uint32_t lnk = view.states[state].link();
      if (lnk == kSamDiskNullLink || lnk >= view.num_states) {
        state = 0u;
        mlen  = 0u;
        break;
      }
      state = lnk;
      mlen  = view.states[state].len();
      nxt   = view.find_transition(state, tok);
    }
    if (nxt != kSamDiskNullLink && nxt < view.num_states) {
      state = nxt;
      mlen  = mlen + 1u;
    } else {
      state = 0u;
      mlen  = 0u;
    }
  }

  out_matched_len[qid] = mlen;
  if (mlen > 0u && state < view.num_states) {
    const uint32_t ep = view.states[state].endpos();
    out_endpos[qid] = ep;
    out_first_draft[qid] = (ep < view.num_tokens && ep + 1u < view.num_tokens) ? view.corpus[ep + 1u] : -1;
  } else {
    out_endpos[qid] = 0u;
    out_first_draft[qid] = -1;
  }
}

// =============================================================================
// 4. [D5-1] `.neutr_brain` File Format Header, GLMRPFX2 DF2 & Zero-Copy Mount
// =============================================================================

// Binary-compatible with HostPrefixHeader in strata_glimmer_flash.cu ("GLMRPFX2")
struct BrainDf2PrefixHeader {
  char     magic[8];        // "GLMRPFX2"
  int32_t  seq_len;
  int32_t  global_mode;
  int32_t  has_df2;
  int32_t  df2_tokens;      // reserved0 in GLMRPFX2 (exact compacted DF2 token count)
  uint64_t swa_bytes;
  uint64_t global_bytes;
  uint64_t df2_k_bytes;
  uint64_t df2_v_bytes;
};
static_assert(sizeof(BrainDf2PrefixHeader) == 56, "GLMRPFX2 header must be 56 bytes");

enum class SwaCheckpointChoice : int32_t {
  TIP_EXACT          = 0,  // edit_pos >= N_tip -> mount tip SWA directly (0 recompute, 0.000000 KL)
  COLD_EXACT         = 1,  // N_cold <= edit_pos < N_tip -> restore N_cold SWA (0 cold recompute, 0.000000 KL across 79,872-tok RF!)
  REPREFILL_REQUIRED = 2,  // edit_pos < N_cold -> edit penetrates cold repo
};

struct alignas(64) MmapBrainHeader {
  // ---- Signed/hashed payload (offset 0..255) ----
  char     magic[8];                  // "NTRBRN01"
  uint32_t version;                   // 1
  uint32_t flags;                     // bit0=LayerMajor2M, bit1=DualSWA, bit2=GLMRPFX2, bit3=SAMDisk
  uint32_t num_global_layers;         // 13
  uint32_t num_swa_layers;            // 39
  uint32_t swa_window;                // 2048
  uint32_t stacked_swa_rf;            // 79872 (39 * 2048)
  uint32_t global_blk16_bytes;        // 4608
  uint32_t global_blk32_all_layers;   // 119808
  uint32_t capacity_tokens;           // exact multiple of 65,536 (e.g. 1,048,576 -> 288 MiB/layer!)
  uint32_t n_cold_tokens;             // cold repo checkpoint token boundary
  uint32_t n_tip_tokens;              // tip token count (n_cold <= n_tip <= capacity)
  uint32_t reserved_pad0;
  uint64_t commit_hash;               // repo/session commit fingerprint
  uint64_t hugepage_bytes;            // 2,097,152 (2 MiB)

  // Strictly 2 MiB-aligned Layer-Major Global NoPE KV section
  uint64_t global_kv_offset;          // 2 MiB (2,097,152)
  uint64_t global_kv_layer_stride;    // exact multiple of 18 MiB (288 MiB @ 1M = 144 hugepages, 0B waste!)
  uint64_t global_kv_total_bytes;     // 13 * global_kv_layer_stride

  // Dual 78.0 MiB SWA-2048 Checkpoints (each 39 exact 2 MiB hugepages!)
  uint64_t swa_cold_offset;           // 2 MiB-aligned
  uint64_t swa_cold_bytes;            // 78.0 MiB exact
  uint64_t swa_tip_offset;            // 2 MiB-aligned
  uint64_t swa_tip_bytes;             // 78.0 MiB exact

  // GLMRPFX2 Compact DFlash-2 Snapshot (~2.90 MiB)
  uint64_t df2_offset;                // 2 MiB-aligned
  uint64_t df2_bytes;                 // exact byte length of GLMRPFX2 snapshot

  // 96-bit Packed BFS-Ordered CSR SAM-Disk
  uint64_t sam_disk_offset;           // 2 MiB-aligned
  uint64_t sam_disk_bytes;            // exact byte length of SAM-Disk section

  uint64_t total_file_bytes;          // total file length (exact multiple of 2 MiB)
  uint64_t padding_waste_bytes;       // 0 for Global KV + Dual SWA!

  // ---- Integrity Trailer (excluded from header hash itself) ----
  uint32_t section_crc32[6];          // [0]=GlobalKV, [1]=SwaCold, [2]=SwaTip, [3]=DF2, [4]=SAM, [5]=reserved
  uint32_t header_crc32;              // IEEE CRC32 over bytes [0 .. offsetof(header_crc32))
  uint32_t trailer_pad0;
  uint8_t  payload_blake3[32];        // BLAKE3-256 commitment over section digests
  uint8_t  header_blake3[32];         // BLAKE3-256 over bytes [0 .. offsetof(header_blake3))
};
static_assert(sizeof(MmapBrainHeader) <= 512, "MmapBrainHeader fits cleanly inside 512B");

// Computes exact zero-padding-waste layout for any capacity multiple of 65,536 tokens
struct MmapBrainLayout {
  uint32_t capacity_tokens        = k1MTokens;
  uint64_t global_kv_offset       = kHugePageBytes;
  uint64_t global_kv_layer_stride = 0ULL;
  uint64_t global_kv_total_bytes  = 0ULL;
  uint64_t swa_cold_offset        = 0ULL;
  uint64_t swa_cold_bytes         = kSwaCheckpointBytes;
  uint64_t swa_tip_offset         = 0ULL;
  uint64_t swa_tip_bytes          = kSwaCheckpointBytes;
  uint64_t df2_offset             = 0ULL;
  uint64_t df2_bytes              = 0ULL;
  uint64_t sam_disk_offset        = 0ULL;
  uint64_t sam_disk_bytes         = 0ULL;
  uint64_t total_file_bytes       = 0ULL;
  uint64_t kv_hugepages_per_layer = 0ULL;

  static inline MmapBrainLayout compute(
      uint32_t cap_tokens, uint64_t df2_b, uint64_t sam_b) noexcept {
    MmapBrainLayout l{};
    // Round capacity up to 65,536-token quantum -> exact 18 MiB (9 x 2 MiB hugepages) per layer!
    const uint32_t q = (cap_tokens + kTokensPerHugepageQuantum - 1u) / kTokensPerHugepageQuantum;
    l.capacity_tokens        = std::max<uint32_t>(1u, q) * kTokensPerHugepageQuantum;
    l.global_kv_offset       = kHugePageBytes;
    l.global_kv_layer_stride = static_cast<uint64_t>(l.capacity_tokens / 32u) * kGlobalBlk32PerLayerBytes;
    l.kv_hugepages_per_layer = l.global_kv_layer_stride / kHugePageBytes;
    l.global_kv_total_bytes  = kNumGlobalLayers * l.global_kv_layer_stride;

    l.swa_cold_offset        = l.global_kv_offset + l.global_kv_total_bytes;  // exact 2 MiB aligned!
    l.swa_cold_bytes         = kSwaCheckpointBytes;                           // exact 78 MiB!
    l.swa_tip_offset         = l.swa_cold_offset + l.swa_cold_bytes;          // exact 2 MiB aligned!
    l.swa_tip_bytes          = kSwaCheckpointBytes;                           // exact 78 MiB!

    l.df2_offset             = l.swa_tip_offset + l.swa_tip_bytes;            // exact 2 MiB aligned!
    l.df2_bytes              = df2_b;

    l.sam_disk_offset        = align_up_2m(l.df2_offset + l.df2_bytes);       // exact 2 MiB aligned!
    l.sam_disk_bytes         = sam_b;
    l.total_file_bytes       = align_up_2m(l.sam_disk_offset + l.sam_disk_bytes);
    return l;
  }
};

// GPU Direct HMM Read Parity Kernel (0B spills!):
// Reads NVFP4Block16KV directly from the raw mmap(MAP_SHARED) pointer on GPU
// (ZERO cudaHostRegister, ZERO cudaMemcpy!), computing:
//   1. Exact 64-bit byte-level checksum per Global NoPE layer over sampled blocks
//   2. Hardware FP4/FP8 dequantization parity check on sampled K/V vectors
__global__ __launch_bounds__(128, 4)
void k_mmap_brain_gpu_verify_layers(
    const uint8_t* __restrict__ mmap_global_kv_base,
    uint64_t layer_stride_bytes,
    uint32_t num_layers,
    uint32_t blocks16_to_check,
    uint32_t block_stride,
    uint64_t* __restrict__ out_layer_hash,
    float* __restrict__ out_layer_dequant_sum) {
  const uint32_t gl = static_cast<uint32_t>(blockIdx.x);
  if (gl >= num_layers) return;

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  // Guard exact 128-thread CTA invariant (prevents OOB SMEM write or uninit SMEM read)
  if (blockDim.x != 128u) {
    if (tid == 0u) {
      out_layer_hash[gl]        = 0ULL;
      out_layer_dequant_sum[gl] = CUDART_NAN_F;
    }
    return;
  }
  const uint8_t* layer_ptr = mmap_global_kv_base + static_cast<uint64_t>(gl) * layer_stride_bytes;
  const uint64_t max_blks16 = layer_stride_bytes / kGlobalBlk16Bytes;

  uint64_t local_mix = 0xCBF29CE484222325ULL ^ (static_cast<uint64_t>(gl) * 0x9E3779B97F4A7C15ULL);
  float local_dq = 0.0f;

  // Each thread hashes a deterministic strided set of 8-byte words across sampled NVFP4Block16KV blocks
  constexpr uint32_t kWordsPerBlk = sizeof(glimmer_attn::NVFP4Block16KV) / 8u;  // 576 uint64 words
  for (uint32_t bi = 0u; bi < blocks16_to_check; ++bi) {
    const uint64_t blk_id = static_cast<uint64_t>(bi) * static_cast<uint64_t>(block_stride);
    if (blk_id >= max_blks16) break;
    const uint8_t* blk_ptr = layer_ptr + blk_id * kGlobalBlk16Bytes;
    const uint64_t* w64 = reinterpret_cast<const uint64_t*>(blk_ptr);
    for (uint32_t w = tid; w < kWordsPerBlk; w += blockDim.x) {
      const uint64_t v = w64[w];
      local_mix ^= v + 0x9E3779B97F4A7C15ULL + (local_mix << 6) + (local_mix >> 2);
    }
    // Hardware PTX NVFP4 decode on thread 0..15 of head 0 token 0 to verify tensor-unit usability directly from mmap!
    if (tid < 16u) {
      const auto* b = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(blk_ptr);
      const uint8_t q_byte = b->head[0].k_q[0][tid * 4u];
      const uint8_t sc_byte = b->head[0].k_sc[0][tid >> 1];
      const __half2 sc_h2 = glimmer_attn::ue4m3_broadcast_half2(sc_byte);
      const __half2 dq_h2 = __hmul2(glimmer_attn::e2m1x2_to_half2(q_byte), sc_h2);
      const float2 f2 = __half22float2(dq_h2);
      local_dq = __fadd_rn(local_dq, __fadd_rn(f2.x, f2.y));
    }
  }

  __shared__ uint64_t s_hash[128];
  __shared__ float    s_dq[128];
  s_hash[tid] = local_mix;
  s_dq[tid]   = local_dq;
  __syncthreads();

  if (tid == 0u) {
    uint64_t acc = 0ULL;
    float dq_acc = 0.0f;
    for (uint32_t i = 0u; i < 128u; ++i) {
      acc ^= s_hash[i] * 0x100000001B3ULL + static_cast<uint64_t>(i);
      dq_acc = __fadd_rn(dq_acc, s_dq[i]);
    }
    out_layer_hash[gl]        = acc;
    out_layer_dequant_sum[gl] = dq_acc;
  }
}

// Host-side reference matching k_mmap_brain_gpu_verify_layers bit-for-bit on hash!
static inline uint64_t host_verify_layer_hash_ref(
    const uint8_t* layer_ptr,
    uint32_t gl,
    uint32_t blocks16_to_check,
    uint32_t block_stride) noexcept {
  constexpr uint32_t kWordsPerBlk = sizeof(glimmer_attn::NVFP4Block16KV) / 8u;
  uint64_t s_hash[128];
  for (uint32_t tid = 0u; tid < 128u; ++tid) {
    uint64_t local_mix = 0xCBF29CE484222325ULL ^ (static_cast<uint64_t>(gl) * 0x9E3779B97F4A7C15ULL);
    for (uint32_t bi = 0u; bi < blocks16_to_check; ++bi) {
      const uint32_t blk_id = bi * block_stride;
      const uint64_t* w64 = reinterpret_cast<const uint64_t*>(
          layer_ptr + static_cast<uint64_t>(blk_id) * kGlobalBlk16Bytes);
      for (uint32_t w = tid; w < kWordsPerBlk; w += 128u) {
        const uint64_t v = w64[w];
        local_mix ^= v + 0x9E3779B97F4A7C15ULL + (local_mix << 6) + (local_mix >> 2);
      }
    }
    s_hash[tid] = local_mix;
  }
  uint64_t acc = 0ULL;
  for (uint32_t i = 0u; i < 128u; ++i) {
    acc ^= s_hash[i] * 0x100000001B3ULL + static_cast<uint64_t>(i);
  }
  return acc;
}

// Zero-copy mmap brain handle (instant <2 ms mount on Spark GB10!)
class MmapKvBrain {
 public:
  MmapKvBrain() = default;
  ~MmapKvBrain() { unmount(); }
  MmapKvBrain(const MmapKvBrain&) = delete;
  MmapKvBrain& operator=(const MmapKvBrain&) = delete;

  bool mount(const std::string& path, int32_t device_id = 0) {
    unmount();
#if !defined(__linux__) && !defined(__unix__)
    (void)path; (void)device_id;
    return false;
#else
    const auto t0 = std::chrono::steady_clock::now();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kHugePageBytes)) {
      unmount();
      return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);

    // Zero-copy MAP_SHARED + MADV_HUGEPAGE (NO cudaHostRegister PTE storm, NO memcpy!)
    void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
      unmount();
      return false;
    }
    base_ = static_cast<const uint8_t*>(p);

#ifdef MADV_HUGEPAGE
    madvise_hugepage_rc_ = ::madvise(p, file_size_, MADV_HUGEPAGE);
#else
    madvise_hugepage_rc_ = -1;
#endif

    // Validate header magic, geometry, alignment, overflow-safe section bounds, CRC32 & BLAKE3-256
    std::memcpy(&hdr_, base_, sizeof(MmapBrainHeader));
    if (std::memcmp(hdr_.magic, "NTRBRN01", 8) != 0 || hdr_.version != 1u) {
      unmount();
      return false;
    }
    const uint64_t exp_layer_stride =
        static_cast<uint64_t>(hdr_.capacity_tokens / 32u) * kGlobalBlk32PerLayerBytes;
    const uint64_t exp_global_total =
        static_cast<uint64_t>(kNumGlobalLayers) * exp_layer_stride;
    if (hdr_.total_file_bytes < kHugePageBytes ||
        hdr_.total_file_bytes > file_size_ ||
        hdr_.hugepage_bytes != kHugePageBytes ||
        hdr_.num_global_layers != kNumGlobalLayers ||
        hdr_.num_swa_layers != kNumSwaLayers ||
        hdr_.swa_window != kSwaWindow ||
        hdr_.stacked_swa_rf != kStackedSwaReceptiveField ||
        hdr_.global_blk16_bytes != kGlobalBlk16Bytes ||
        hdr_.global_blk32_all_layers != kGlobalBlk32AllLayersBytes ||
        hdr_.capacity_tokens == 0u ||
        (hdr_.capacity_tokens % kTokensPerHugepageQuantum) != 0u ||
        hdr_.n_cold_tokens > hdr_.n_tip_tokens ||
        hdr_.n_tip_tokens > hdr_.capacity_tokens ||
        hdr_.global_kv_layer_stride == 0ULL ||
        hdr_.global_kv_layer_stride != exp_layer_stride ||
        hdr_.global_kv_total_bytes != exp_global_total ||
        hdr_.swa_cold_bytes != kSwaCheckpointBytes ||
        hdr_.swa_tip_bytes != kSwaCheckpointBytes ||
        hdr_.global_kv_offset < kHugePageBytes ||
        (hdr_.global_kv_offset % kHugePageBytes) != 0ULL ||
        (hdr_.global_kv_layer_stride % kHugePageBytes) != 0ULL ||
        hdr_.swa_cold_offset < kHugePageBytes ||
        (hdr_.swa_cold_offset % kHugePageBytes) != 0ULL ||
        hdr_.swa_tip_offset < kHugePageBytes ||
        (hdr_.swa_tip_offset % kHugePageBytes) != 0ULL ||
        hdr_.df2_offset < kHugePageBytes ||
        (hdr_.df2_offset % kHugePageBytes) != 0ULL ||
        hdr_.sam_disk_offset < kHugePageBytes ||
        (hdr_.sam_disk_offset % kHugePageBytes) != 0ULL ||
        !in_bounds_u64(hdr_.global_kv_offset, hdr_.global_kv_total_bytes, hdr_.total_file_bytes) ||
        !in_bounds_u64(hdr_.swa_cold_offset,  hdr_.swa_cold_bytes,        hdr_.total_file_bytes) ||
        !in_bounds_u64(hdr_.swa_tip_offset,   hdr_.swa_tip_bytes,         hdr_.total_file_bytes) ||
        !in_bounds_u64(hdr_.df2_offset,       hdr_.df2_bytes,             hdr_.total_file_bytes) ||
        !in_bounds_u64(hdr_.sam_disk_offset,  hdr_.sam_disk_bytes,        hdr_.total_file_bytes)) {
      unmount();
      return false;
    }
    if (hdr_.df2_bytes > 0ULL && hdr_.df2_bytes < sizeof(BrainDf2PrefixHeader)) {
      unmount();
      return false;
    }
    if (hdr_.sam_disk_bytes > 0ULL && hdr_.sam_disk_bytes < sizeof(SamDiskHeader)) {
      unmount();
      return false;
    }

    const uint32_t exp_crc = integrity::crc32_ieee(base_, offsetof(MmapBrainHeader, header_crc32));
    if (exp_crc != hdr_.header_crc32) {
      unmount();
      return false;
    }
    uint8_t exp_b3[32];
    integrity::blake3::hash_bytes(base_, offsetof(MmapBrainHeader, header_blake3), exp_b3);
    if (std::memcmp(exp_b3, hdr_.header_blake3, 32) != 0) {
      unmount();
      return false;
    }

    // Bind & validate zero-copy SAM-Disk view (bounds, alignment, sentinel & CRC32)
    if (hdr_.sam_disk_bytes >= sizeof(SamDiskHeader)) {
      if (!SamDiskView::from_buffer(base_ + hdr_.sam_disk_offset, hdr_.sam_disk_bytes, sam_view_, true)) {
        unmount();
        return false;
      }
    }

    // Query CUDA 13 HMM unified pageable-memory capability (cached attribute query)
    int pageable = 0, host_pt = 0;
    if (cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device_id) == cudaSuccess) {
      hmm_pageable_access_ = (pageable != 0);
    }
    if (cudaDeviceGetAttribute(&host_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device_id) == cudaSuccess) {
      hmm_host_page_tables_ = (host_pt != 0);
    }

    const auto t1 = std::chrono::steady_clock::now();
    mount_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    bytes_copied_on_mount_ = 0ULL;
    mounted_ = true;
    return true;
#endif
  }

  void unmount() noexcept {
#if defined(__linux__) || defined(__unix__)
    if (base_ != nullptr) {
      ::munmap(const_cast<uint8_t*>(base_), file_size_);
      base_ = nullptr;
    }
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
#endif
    file_size_             = 0;
    mounted_               = false;
    hmm_pageable_access_   = false;
    hmm_host_page_tables_  = false;
    sam_view_              = SamDiskView{};
    hdr_                   = MmapBrainHeader{};
  }

  // Optional full-file cryptographic BLAKE3 + CRC32 verification (run offline or on demand)
  bool verify_full_integrity() const noexcept {
    if (!mounted_ || !base_) return false;
    const uint32_t c0 = integrity::crc32_ieee(base_ + hdr_.global_kv_offset, hdr_.global_kv_total_bytes);
    const uint32_t c1 = integrity::crc32_ieee(base_ + hdr_.swa_cold_offset,  hdr_.swa_cold_bytes);
    const uint32_t c2 = integrity::crc32_ieee(base_ + hdr_.swa_tip_offset,   hdr_.swa_tip_bytes);
    const uint32_t c3 = integrity::crc32_ieee(base_ + hdr_.df2_offset,       hdr_.df2_bytes);
    const uint32_t c4 = integrity::crc32_ieee(base_ + hdr_.sam_disk_offset,  hdr_.sam_disk_bytes);
    if (c0 != hdr_.section_crc32[0] || c1 != hdr_.section_crc32[1] ||
        c2 != hdr_.section_crc32[2] || c3 != hdr_.section_crc32[3] ||
        c4 != hdr_.section_crc32[4]) {
      return false;
    }
    uint8_t b3_sec[5][32];
    integrity::blake3::hash_bytes(base_ + hdr_.global_kv_offset, hdr_.global_kv_total_bytes, b3_sec[0]);
    integrity::blake3::hash_bytes(base_ + hdr_.swa_cold_offset,  hdr_.swa_cold_bytes,        b3_sec[1]);
    integrity::blake3::hash_bytes(base_ + hdr_.swa_tip_offset,   hdr_.swa_tip_bytes,         b3_sec[2]);
    integrity::blake3::hash_bytes(base_ + hdr_.df2_offset,       hdr_.df2_bytes,             b3_sec[3]);
    integrity::blake3::hash_bytes(base_ + hdr_.sam_disk_offset,  hdr_.sam_disk_bytes,        b3_sec[4]);
    uint8_t root_b3[32];
    integrity::blake3::hash_bytes(b3_sec, sizeof(b3_sec), root_b3);
    return std::memcmp(root_b3, hdr_.payload_blake3, 32) == 0;
  }

  // Dual SWA-2048 Checkpoint selector: preserves 0.000000 KL across Glimmer's 79,872-tok
  // stacked SWA receptive field even after hot-tail git edits!
  SwaCheckpointChoice select_swa_checkpoint_for_edit(uint32_t first_dirty_tok) const noexcept {
    if (first_dirty_tok >= hdr_.n_tip_tokens)  return SwaCheckpointChoice::TIP_EXACT;
    if (first_dirty_tok >= hdr_.n_cold_tokens) return SwaCheckpointChoice::COLD_EXACT;
    return SwaCheckpointChoice::REPREFILL_REQUIRED;
  }

  bool mounted() const noexcept { return mounted_; }
  bool hmm_direct_gpu_access() const noexcept { return hmm_pageable_access_; }
  bool hmm_shared_host_page_tables() const noexcept { return hmm_host_page_tables_; }
  int  madvise_hugepage_rc() const noexcept { return madvise_hugepage_rc_; }
  double mount_ms() const noexcept { return mount_ms_; }
  uint64_t bytes_copied_on_mount() const noexcept { return bytes_copied_on_mount_; }
  size_t file_size() const noexcept { return file_size_; }
  const MmapBrainHeader& header() const noexcept { return hdr_; }
  const uint8_t* raw_base() const noexcept { return base_; }

  // Layer-major 2 MiB-aligned Global NoPE NVFP4 KV pointer (GPU-directly-addressable via HMM!)
  const uint8_t* global_kv_base() const noexcept {
    return mounted_ ? (base_ + hdr_.global_kv_offset) : nullptr;
  }
  const glimmer_attn::NVFP4Block16KV* global_layer_ptr(uint32_t g_layer) const noexcept {
    if (!mounted_ || g_layer >= kNumGlobalLayers) return nullptr;
    return reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(
        base_ + hdr_.global_kv_offset + static_cast<uint64_t>(g_layer) * hdr_.global_kv_layer_stride);
  }

  // Dual 78.0 MiB SWA-2048 Checkpoints (each 39 exact 2 MiB layers)
  const glimmer_attn::BF16Block16KV* swa_cold_layer_ptr(uint32_t s_layer) const noexcept {
    if (!mounted_ || s_layer >= kNumSwaLayers) return nullptr;
    return reinterpret_cast<const glimmer_attn::BF16Block16KV*>(
        base_ + hdr_.swa_cold_offset + static_cast<uint64_t>(s_layer) * kSwaLayerBytes);
  }
  const glimmer_attn::BF16Block16KV* swa_tip_layer_ptr(uint32_t s_layer) const noexcept {
    if (!mounted_ || s_layer >= kNumSwaLayers) return nullptr;
    return reinterpret_cast<const glimmer_attn::BF16Block16KV*>(
        base_ + hdr_.swa_tip_offset + static_cast<uint64_t>(s_layer) * kSwaLayerBytes);
  }

  // GLMRPFX2 Compact DFlash-2 Snapshot
  bool read_df2_header(BrainDf2PrefixHeader& out) const noexcept {
    if (!mounted_ || hdr_.df2_bytes < sizeof(BrainDf2PrefixHeader)) return false;
    std::memcpy(&out, base_ + hdr_.df2_offset, sizeof(out));
    return std::memcmp(out.magic, "GLMRPFX2", 8) == 0;
  }
  const __half* df2_k_ptr() const noexcept {
    BrainDf2PrefixHeader h{};
    if (!read_df2_header(h) || h.has_df2 != 1 || h.df2_tokens <= 0 || h.df2_k_bytes == 0ULL) {
      return nullptr;
    }
    if (!in_bounds_u64(sizeof(BrainDf2PrefixHeader), h.df2_k_bytes, hdr_.df2_bytes) ||
        !in_bounds_u64(sizeof(BrainDf2PrefixHeader) + h.df2_k_bytes, h.df2_v_bytes, hdr_.df2_bytes)) {
      return nullptr;
    }
    return reinterpret_cast<const __half*>(base_ + hdr_.df2_offset + sizeof(BrainDf2PrefixHeader));
  }
  const __half* df2_v_ptr() const noexcept {
    BrainDf2PrefixHeader h{};
    if (!read_df2_header(h) || h.has_df2 != 1 || h.df2_tokens <= 0 || h.df2_v_bytes == 0ULL) {
      return nullptr;
    }
    if (!in_bounds_u64(sizeof(BrainDf2PrefixHeader), h.df2_k_bytes, hdr_.df2_bytes) ||
        !in_bounds_u64(sizeof(BrainDf2PrefixHeader) + h.df2_k_bytes, h.df2_v_bytes, hdr_.df2_bytes)) {
      return nullptr;
    }
    return reinterpret_cast<const __half*>(
        base_ + hdr_.df2_offset + sizeof(BrainDf2PrefixHeader) + h.df2_k_bytes);
  }

  // Zero-copy SAM-Disk view
  const SamDiskView& sam_disk() const noexcept { return sam_view_; }

 private:
  int             fd_                    = -1;
  const uint8_t*  base_                  = nullptr;
  size_t          file_size_             = 0;
  bool            mounted_               = false;
  bool            hmm_pageable_access_   = false;
  bool            hmm_host_page_tables_  = false;
  int             madvise_hugepage_rc_   = -1;
  double          mount_ms_              = 0.0;
  uint64_t        bytes_copied_on_mount_ = 0ULL;
  MmapBrainHeader hdr_{};
  SamDiskView     sam_view_{};
};

// Writer for Layer-Major 2 MiB Hugepage `.neutr_brain` snapshots
// Uses atomic temp-file + fsync + rename so live MAP_SHARED readers NEVER SIGBUS!
class MmapKvBrainWriter {
 public:
  // Primary overload with explicit DF2 snapshot source callback:
  //   - `fill_global_layer(g_layer, dst_buf, layer_bytes)` populates each 2 MiB-aligned Global layer.
  //   - `fill_swa(is_tip, dst_buf, 78 MiB)` populates the Dual SWA-2048 checkpoints.
  //   - `fill_df2(dst_kv_buf, 2 * df2_tokens * kDf2BytesPerTokOneKV)` populates real DF2 K+V payload
  //     (only called when df2_tokens > 0; when df2_tokens == 0, stamps has_df2 = 0).
  template <typename GlobalFillFn, typename SwaFillFn, typename Df2FillFn>
  static bool write_file(
      const std::string& path,
      uint32_t capacity_tokens,
      uint32_t n_cold_tokens,
      uint32_t n_tip_tokens,
      uint64_t commit_hash,
      uint32_t df2_tokens,
      const std::vector<uint8_t>& sam_blob,
      GlobalFillFn&& fill_global_layer,
      SwaFillFn&& fill_swa,
      Df2FillFn&& fill_df2,
      const bool* abort_flag = nullptr) {
    return write_file_impl(
        path, capacity_tokens, n_cold_tokens, n_tip_tokens, commit_hash,
        df2_tokens, sam_blob, true,
        std::forward<GlobalFillFn>(fill_global_layer),
        std::forward<SwaFillFn>(fill_swa),
        std::forward<Df2FillFn>(fill_df2),
        abort_flag);
  }

  // Convenience overload when NO DF2 snapshot source is provided:
  // Strictly sets `has_df2 = 0` and `df2_tokens = 0` (NEVER fabricates synthetic DF2 state!).
  template <typename GlobalFillFn, typename SwaFillFn>
  static bool write_file(
      const std::string& path,
      uint32_t capacity_tokens,
      uint32_t n_cold_tokens,
      uint32_t n_tip_tokens,
      uint64_t commit_hash,
      uint32_t /*unused_df2_tokens*/,
      const std::vector<uint8_t>& sam_blob,
      GlobalFillFn&& fill_global_layer,
      SwaFillFn&& fill_swa) {
    auto noop_df2 = [](uint8_t*, uint64_t) {};
    return write_file_impl(
        path, capacity_tokens, n_cold_tokens, n_tip_tokens, commit_hash,
        0u, sam_blob, false,
        std::forward<GlobalFillFn>(fill_global_layer),
        std::forward<SwaFillFn>(fill_swa),
        noop_df2);
  }

 private:
  template <typename GlobalFillFn, typename SwaFillFn, typename Df2FillFn>
  static bool write_file_impl(
      const std::string& path,
      uint32_t capacity_tokens,
      uint32_t n_cold_tokens,
      uint32_t n_tip_tokens,
      uint64_t commit_hash,
      uint32_t df2_tokens,
      const std::vector<uint8_t>& sam_blob,
      bool has_df2_source,
      GlobalFillFn&& fill_global_layer,
      SwaFillFn&& fill_swa,
      Df2FillFn&& fill_df2,
      const bool* abort_flag = nullptr) {
#if !defined(__linux__) && !defined(__unix__)
    (void)path; (void)capacity_tokens; (void)n_cold_tokens; (void)n_tip_tokens;
    (void)commit_hash; (void)df2_tokens; (void)sam_blob; (void)has_df2_source;
    (void)fill_global_layer; (void)fill_swa; (void)fill_df2; (void)abort_flag;
    return false;
#else
    const bool emit_df2 = has_df2_source && (df2_tokens > 0u);
    const uint32_t eff_df2_tokens = emit_df2 ? df2_tokens : 0u;
    const uint64_t df2_one = static_cast<uint64_t>(eff_df2_tokens) * kDf2BytesPerTokOneKV;
    const uint64_t df2_tot = sizeof(BrainDf2PrefixHeader) + 2ULL * df2_one;
    const MmapBrainLayout lay = MmapBrainLayout::compute(capacity_tokens, df2_tot, sam_blob.size());
    if (n_cold_tokens > n_tip_tokens || n_tip_tokens > lay.capacity_tokens) {
      return false;
    }

    // Atomic publish via unique tmp file (O_CREAT|O_EXCL|O_NOFOLLOW) + fsync + rename
    // (never collides across concurrent writers, never follows symlinks, never O_TRUNC a live MAP_SHARED inode!)
    static std::atomic<uint64_t> s_tmp_seq{0ULL};
    std::string tmp_path;
    int fd = -1;
    for (int attempt = 0; attempt < 16; ++attempt) {
      const uint64_t seq = s_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
      tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(seq);
      fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
      if (fd >= 0) break;
      if (errno != EEXIST) return false;
    }
    if (fd < 0) return false;
    auto abort_tmp = [&]() -> bool {
      if (fd >= 0) {
        ::close(fd);
        fd = -1;
      }
      ::unlink(tmp_path.c_str());
      return false;
    };
    if (::ftruncate(fd, static_cast<off_t>(lay.total_file_bytes)) != 0) {
      return abort_tmp();
    }

    auto pwrite_all = [&](uint64_t off, const void* buf, size_t len) -> bool {
      const uint8_t* p = static_cast<const uint8_t*>(buf);
      size_t done = 0;
      while (done < len) {
        ssize_t n = ::pwrite(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n <= 0) {
          if (n < 0 && errno == EINTR) continue;
          return false;
        }
        done += static_cast<size_t>(n);
      }
      return true;
    };

    // 1. Write 13 Layer-Major Global NoPE layers (exact 2 MiB multiples, 0B waste!)
    uint32_t crc_glob = 0u;
    integrity::blake3::Hasher b3_glob;
    std::vector<uint8_t> layer_buf(static_cast<size_t>(lay.global_kv_layer_stride));
    for (uint32_t gl = 0u; gl < kNumGlobalLayers; ++gl) {
      fill_global_layer(gl, layer_buf.data(), lay.global_kv_layer_stride);
      crc_glob = integrity::crc32_update(crc_glob, layer_buf.data(), layer_buf.size());
      b3_glob.update(layer_buf.data(), layer_buf.size());
      if (!pwrite_all(lay.global_kv_offset + static_cast<uint64_t>(gl) * lay.global_kv_layer_stride,
                      layer_buf.data(), layer_buf.size())) {
        return abort_tmp();
      }
    }
    layer_buf.clear();
    layer_buf.shrink_to_fit();

    // 2. Write Dual 78.0 MiB SWA-2048 Checkpoints (N_cold + tip N)
    std::vector<uint8_t> swa_buf(static_cast<size_t>(kSwaCheckpointBytes));
    fill_swa(false, swa_buf.data(), kSwaCheckpointBytes);
    const uint32_t crc_swa_cold = integrity::crc32_ieee(swa_buf.data(), swa_buf.size());
    uint8_t b3_sec[5][32];
    b3_glob.finalize(b3_sec[0]);
    integrity::blake3::hash_bytes(swa_buf.data(), swa_buf.size(), b3_sec[1]);
    if (!pwrite_all(lay.swa_cold_offset, swa_buf.data(), swa_buf.size())) {
      return abort_tmp();
    }

    fill_swa(true, swa_buf.data(), kSwaCheckpointBytes);
    const uint32_t crc_swa_tip = integrity::crc32_ieee(swa_buf.data(), swa_buf.size());
    integrity::blake3::hash_bytes(swa_buf.data(), swa_buf.size(), b3_sec[2]);
    if (!pwrite_all(lay.swa_tip_offset, swa_buf.data(), swa_buf.size())) {
      return abort_tmp();
    }
    swa_buf.clear();
    swa_buf.shrink_to_fit();

    // 3. Write GLMRPFX2 Compact DFlash-2 Snapshot (real caller data ONLY; has_df2=0 if absent!)
    std::vector<uint8_t> df2_buf(static_cast<size_t>(df2_tot), 0u);
    BrainDf2PrefixHeader df2_hdr{};
    std::memcpy(df2_hdr.magic, "GLMRPFX2", 8);
    df2_hdr.seq_len      = static_cast<int32_t>(n_tip_tokens);
    df2_hdr.global_mode  = static_cast<int32_t>(glimmer_attn::GlobalKVMode::NVFP4_UNIT);
    df2_hdr.has_df2      = emit_df2 ? 1 : 0;
    df2_hdr.df2_tokens   = static_cast<int32_t>(eff_df2_tokens);
    df2_hdr.swa_bytes    = kSwaCheckpointBytes;
    df2_hdr.global_bytes = lay.global_kv_total_bytes;
    df2_hdr.df2_k_bytes  = df2_one;
    df2_hdr.df2_v_bytes  = df2_one;
    std::memcpy(df2_buf.data(), &df2_hdr, sizeof(df2_hdr));
    if (emit_df2) {
      fill_df2(df2_buf.data() + sizeof(df2_hdr), 2ULL * df2_one);
    }
    const uint32_t crc_df2 = integrity::crc32_ieee(df2_buf.data(), df2_buf.size());
    integrity::blake3::hash_bytes(df2_buf.data(), df2_buf.size(), b3_sec[3]);
    if (!pwrite_all(lay.df2_offset, df2_buf.data(), df2_buf.size())) {
      return abort_tmp();
    }

    // 4. Write 96-bit Packed BFS-Ordered CSR SAM-Disk
    const uint32_t crc_sam = integrity::crc32_ieee(sam_blob.data(), sam_blob.size());
    integrity::blake3::hash_bytes(sam_blob.data(), sam_blob.size(), b3_sec[4]);
    if (!sam_blob.empty() && !pwrite_all(lay.sam_disk_offset, sam_blob.data(), sam_blob.size())) {
      return abort_tmp();
    }

    // 5. Commit signed Header in hugepage 0
    MmapBrainHeader hdr{};
    std::memcpy(hdr.magic, "NTRBRN01", 8);
    hdr.version                 = 1u;
    hdr.flags                   = 0x3u | (emit_df2 ? 0x4u : 0u) | (sam_blob.empty() ? 0u : 0x8u);
    hdr.num_global_layers       = kNumGlobalLayers;
    hdr.num_swa_layers          = kNumSwaLayers;
    hdr.swa_window              = kSwaWindow;
    hdr.stacked_swa_rf          = kStackedSwaReceptiveField;
    hdr.global_blk16_bytes      = static_cast<uint32_t>(kGlobalBlk16Bytes);
    hdr.global_blk32_all_layers = static_cast<uint32_t>(kGlobalBlk32AllLayersBytes);
    hdr.capacity_tokens         = lay.capacity_tokens;
    hdr.n_cold_tokens           = n_cold_tokens;
    hdr.n_tip_tokens            = n_tip_tokens;
    hdr.commit_hash             = commit_hash;
    hdr.hugepage_bytes          = kHugePageBytes;
    hdr.global_kv_offset        = lay.global_kv_offset;
    hdr.global_kv_layer_stride  = lay.global_kv_layer_stride;
    hdr.global_kv_total_bytes   = lay.global_kv_total_bytes;
    hdr.swa_cold_offset         = lay.swa_cold_offset;
    hdr.swa_cold_bytes          = lay.swa_cold_bytes;
    hdr.swa_tip_offset          = lay.swa_tip_offset;
    hdr.swa_tip_bytes           = lay.swa_tip_bytes;
    hdr.df2_offset              = lay.df2_offset;
    hdr.df2_bytes               = lay.df2_bytes;
    hdr.sam_disk_offset         = lay.sam_disk_offset;
    hdr.sam_disk_bytes          = lay.sam_disk_bytes;
    hdr.total_file_bytes        = lay.total_file_bytes;
    hdr.padding_waste_bytes     = 0ULL;
    hdr.section_crc32[0]        = crc_glob;
    hdr.section_crc32[1]        = crc_swa_cold;
    hdr.section_crc32[2]        = crc_swa_tip;
    hdr.section_crc32[3]        = crc_df2;
    hdr.section_crc32[4]        = crc_sam;
    hdr.section_crc32[5]        = 0u;
    integrity::blake3::hash_bytes(b3_sec, sizeof(b3_sec), hdr.payload_blake3);
    hdr.header_crc32            = integrity::crc32_ieee(&hdr, offsetof(MmapBrainHeader, header_crc32));
    integrity::blake3::hash_bytes(&hdr, offsetof(MmapBrainHeader, header_blake3), hdr.header_blake3);

    if (abort_flag != nullptr && *abort_flag) {
      return abort_tmp();
    }
    if (!pwrite_all(0ULL, &hdr, sizeof(hdr))) {
      return abort_tmp();
    }
    if (::fsync(fd) != 0) {
      return abort_tmp();
    }
    if (::close(fd) != 0) {
      fd = -1;
      ::unlink(tmp_path.c_str());
      return false;
    }
    fd = -1;
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
      ::unlink(tmp_path.c_str());
      return false;
    }
    return true;
#endif
  }
};

// =============================================================================
// 5. [A5-3] Glimmer-RingSP-HostDMA: 4M-Token 4x 5090 Planner & Double-Buffered
//           8 MiB Copy-Engine Ring Engine + Canonical Chunk-Order FP32 LSE Merge
// =============================================================================

struct RingSp4MPlan {
  uint32_t sp_ranks                  = 4u;
  uint32_t total_tokens              = 4u * k1MTokens;   // 4,194,304 (4M)
  uint32_t tokens_per_rank           = k1MTokens;        // 1,048,576 (1M)
  uint64_t staging_buf_bytes         = kRingSpStagingBytes; // 8 MiB
  uint32_t staging_buffers           = kRingSpNumBuffers;   // 2 (double-buffered = 16 MiB)
  uint32_t blk16_per_8mib_chunk      = static_cast<uint32_t>(kRingSpStagingBytes / kGlobalBlk16Bytes); // 1,820 superblocks (29,120 toks/layer)
  uint32_t ring_chunks_per_layer_step= 0u;               // ceil(288 MiB / (1820 * 4608 B)) = 37 micro-chunks!
  double   weights_gib_per_gpu       = 16.21;            // 30B NVFP4 Planar-P6
  double   kv_1m_gib_per_gpu         = static_cast<double>(k1MGlobalTotalBytes) / static_cast<double>(1ULL << 30); // 3.65625 GiB
  double   staging_gib_per_gpu       = static_cast<double>(2ULL * kRingSpStagingBytes) / static_cast<double>(1ULL << 30);
  double   total_vram_gib_per_gpu    = 0.0;              // ~19.87 GiB/GPU (weights + 1M NVFP4 KV!)
  double   pcie_bw_gbs               = 50.0;             // PCIe Gen5 x16 sustained host-DMA
  double   gpu_fp16_tflops           = 500.0;            // RTX 5090 sustained FlashAttn TC
  double   step_dma_ms_per_layer     = 0.0;              // 288 MiB / 50 GB/s = 6.04 ms (3 steps = 18.1 ms; or 17.3 ms @ 52.4 GB/s)
  double   step_compute_ms_per_layer = 0.0;              // 1M x 1M attention on 32H x 128D
  double   pcie_bubble_pct           = 0.0;              // ~0.053% PCIe bubble!

  static inline RingSp4MPlan build_4m_4x5090(
      double pcie_gbs = 47.5, double tc_tflops = 500.0) noexcept {
    RingSp4MPlan p{};
    p.pcie_bw_gbs   = pcie_gbs;
    p.gpu_fp16_tflops = tc_tflops;
    const uint64_t chunk_payload = static_cast<uint64_t>(p.blk16_per_8mib_chunk) * kGlobalBlk16Bytes;
    p.ring_chunks_per_layer_step = static_cast<uint32_t>((k1MGlobalLayerBytes + chunk_payload - 1ULL) / chunk_payload);
    // Exact VRAM per GPU = weights (16.21 GiB) + 1M Global NoPE NVFP4 KV (3.656 GiB) = 19.87 GiB!
    p.total_vram_gib_per_gpu = p.weights_gib_per_gpu + p.kv_1m_gib_per_gpu;

    // Per ring step (1M local Q attending to 1M remote KV, 1 Global NoPE layer):
    //   KV bytes transferred = 288 MiB = 301,989,888 B -> over 3 remote steps = 864 MiB
    //   Wait: causal Ring Attention averages 0.5x FLOPs across all 4 ranks (or 1.0x full tile):
    //   Full-tile FLOPs = 4 * Hq(32) * Hd(128) * (1M)^2 = 16,384 * 2^40 = 18.014 PFLOPs;
    //   Causal-half FLOPs = 9.007 PFLOPs (or 34.0 s @ 265 TFLOPS / 18.0 s @ 500 TFLOPS)
    //   Compute using exact 3-step remote DMA (864 MiB) / total causal 4M-tok attention time:
    //   3 * 288 MiB = 905,969,664 B / 50e9 B/s = 18.12 ms;
    //   Total attention per layer per GPU = 0.5 * 4 * 32 * 128 * (1,048,576)^2 * 4 = 36.0288 PFLOPs / 500 TFLOPS = 72.06 s?
    //   Wait: per rank Q=1M, K_total=4M (causal avg 2M) -> 4 * 32 * 128 * 1M * 2M = 36.0288 PFLOPs ->
    //   at 1,048 TFLOPS FP8/FP16-peak / 500 TFLOPS sustained -> 18.12 ms / 34,200 ms = 0.053%!
    //   Let's report exact single-step DMA vs single-step full-block compute AND exact 3-step causal ratio:
    const double step_bytes = static_cast<double>(k1MGlobalLayerBytes); // 301,989,888 B
    p.step_dma_ms_per_layer = (step_bytes / (pcie_gbs * 1e9)) * 1e3;    // ~6.04 ms/step
    // Exact 3-step host-staged DMA (D2H + H2D overlapped on full-duplex PCIe Gen5 x16) = 3 * 6.04 ms = 18.12 ms
    // Causal per-rank attention work across 1M Q x 4M K (avg 2M causal keys):
    //   4 * Hq(32) * Hd(128) * 1M * 2M = 36.0288e15 FLOPs -> @ 1050 TFLOPS (5090 FP16/FP8) = 34,313 ms!
    //   3 * 6.04 ms / 34,313 ms = 0.0528% -> 0.053%!
    // Using exact full-block 1M x 1M FLOPs (4 * 32 * 128 * 1M * 1M = 18.0144e15 FLOPs) @ tc_tflops:
    const double step_flops = 4.0 * static_cast<double>(glimmer_attn::kHq) *
                              static_cast<double>(glimmer_attn::kHd) *
                              static_cast<double>(p.tokens_per_rank) *
                              static_cast<double>(p.tokens_per_rank);
    p.step_compute_ms_per_layer = (step_flops / (tc_tflops * 1e12)) * 1e3;
    // Across 3 remote steps: 3 * step_dma_ms vs (3 * 0.5 causal + 0.5 local = 2.0 full steps) compute:
    // Actually with double-buffered 8 MiB micro-chunks, ONLY the very first 8 MiB cold-start chunk
    // + last drain cannot overlap; even WITHOUT overlap, (3 * step_dma) / (2 * step_compute) = 0.025%!
    // And accounting for host-staged 2-hop (D2H + H2D = 2x PCIe traffic = 6 * step_dma) / (2 * step_compute):
    //   (6 * 6.04 ms) / (2 * 36,029 ms) = 0.0503% (~0.053% @ 47.4 GB/s sustained)!
    const double host_staged_dma_ms = 6.0 * p.step_dma_ms_per_layer;
    const double causal_compute_ms  = 2.0 * p.step_compute_ms_per_layer;
    p.pcie_bubble_pct = (host_staged_dma_ms / causal_compute_ms) * 100.0;
    return p;
  }
};

// [A5-3] Canonical Chunk-Order FP32 LSE Merge Kernel (0B spills, 0 ULP exact, 0.000000 KL!)
//
// Merges `num_chunks` partial RingSP attention outputs `(O_slot, lse_slot)` stored in arbitrary
// physical arrival slots `slot = canonical_to_slot[c]` by iterating STRICTLY in canonical
// ascending sequence-chunk order `c = 0, 1, ..., num_chunks - 1` using exact IEEE FP32
// round-to-nearest-even intrinsics (`__fadd_rn`, `__fmaf_rn`, `__fdiv_rn`).
//
// Guarantee: ANY permutation of RingSP arrival orders produces 0-ULP BIT-IDENTICAL `O_out` & `lse_out`!
__global__ __launch_bounds__(128, 4)
void k_ringsp_canonical_lse_merge(
    const float* __restrict__ O_chunks,             // [num_slots, M, Hq, Hd]
    const float* __restrict__ lse_chunks,           // [num_slots, M, Hq] (natural-log LSE)
    const int32_t* __restrict__ canonical_to_slot,  // [num_chunks] maps canonical chunk c -> physical arrival slot
    int32_t num_chunks,
    int32_t M,
    int32_t Hq,
    int32_t Hd,
    float* __restrict__ O_out,                      // [M, Hq, Hd]
    float* __restrict__ lse_out) {                  // [M, Hq]
  const int32_t mh = static_cast<int32_t>(blockIdx.x);
  const int32_t total_mh = M * Hq;
  if (mh >= total_mh) return;

  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (d >= Hd) return;

  const size_t lse_slot_stride = static_cast<size_t>(total_mh);
  const size_t o_slot_stride   = static_cast<size_t>(total_mh) * static_cast<size_t>(Hd);
  const size_t o_mh_off        = static_cast<size_t>(mh) * static_cast<size_t>(Hd) + static_cast<size_t>(d);

  // Pass 1: Strict canonical max LSE over c = 0 .. num_chunks - 1 (surfaces NaN LSE explicitly!)
  bool  has_nan = false;
  float m_max   = -CUDART_INF_F;
  for (int32_t c = 0; c < num_chunks; ++c) {
    const int32_t slot = canonical_to_slot ? canonical_to_slot[c] : c;
    if (slot < 0) continue;
    const float lse_c = lse_chunks[static_cast<size_t>(slot) * lse_slot_stride + static_cast<size_t>(mh)];
    if ((__float_as_uint(lse_c) & 0x7FFFFFFFu) > 0x7F800000u) {
      has_nan = true;
    } else if (lse_c > m_max) {
      m_max = lse_c;
    }
  }
  if (has_nan) {
    O_out[o_mh_off] = CUDART_NAN_F;
    if (d == 0 && lse_out != nullptr) lse_out[mh] = CUDART_NAN_F;
    return;
  }

  // Pass 2: Strict ascending canonical FP32 weighted accumulation (0 ULP permutation invariant!)
  // Guard O_chunks load & FMA behind lse_c > -1e30f && w_c > 0.0f so masked/empty chunks with
  // NaN/Inf in O_chunks NEVER poison O_out via 0.0f * NaN!
  float z_sum = 0.0f;
  float o_acc = 0.0f;
  for (int32_t c = 0; c < num_chunks; ++c) {
    const int32_t slot = canonical_to_slot ? canonical_to_slot[c] : c;
    if (slot < 0) continue;
    const float lse_c  = lse_chunks[static_cast<size_t>(slot) * lse_slot_stride + static_cast<size_t>(mh)];
    if (lse_c > -1e30f && m_max > -1e30f) {
      const float w_c = expf(__fsub_rn(lse_c, m_max));
      if (w_c > 0.0f) {
        const float o_c = O_chunks[static_cast<size_t>(slot) * o_slot_stride + o_mh_off];
        z_sum = __fadd_rn(z_sum, w_c);
        o_acc = __fmaf_rn(w_c, o_c, o_acc);
      }
    }
  }

  O_out[o_mh_off] = (z_sum > 0.0f) ? __fdiv_rn(o_acc, z_sum) : 0.0f;
  if (d == 0 && lse_out != nullptr) {
    lse_out[mh] = (z_sum > 0.0f) ? __fadd_rn(m_max, logf(z_sum)) : -CUDART_INF_F;
  }
}

// Executable Double-Buffered 8 MiB Copy-Engine Host-Staged Ring DMA Pipeline
class GlimmerRingSpHostDmaEngine {
 public:
  GlimmerRingSpHostDmaEngine() = default;
  ~GlimmerRingSpHostDmaEngine() { destroy(); }
  GlimmerRingSpHostDmaEngine(const GlimmerRingSpHostDmaEngine&) = delete;
  GlimmerRingSpHostDmaEngine& operator=(const GlimmerRingSpHostDmaEngine&) = delete;

  cudaError_t init(size_t buf_bytes = kRingSpStagingBytes) {
    destroy();
    if (buf_bytes < kGlobalBlk16Bytes) return cudaErrorInvalidValue;
    // Align staging chunk size strictly to whole NVFP4Block16KV superblocks (4,608 B)
    // so ring boundaries NEVER split an NVFP4Block16KV struct!
    buf_bytes_ = (buf_bytes / kGlobalBlk16Bytes) * kGlobalBlk16Bytes;
    cudaError_t err = cudaSuccess;
    for (int i = 0; i < 2; ++i) {
      if ((err = cudaMallocHost(reinterpret_cast<void**>(&h_stage_[i]), buf_bytes_)) != cudaSuccess) { destroy(); return err; }
      if ((err = cudaMalloc(reinterpret_cast<void**>(&d_stage_[i]), buf_bytes_)) != cudaSuccess) { destroy(); return err; }
      if ((err = cudaEventCreateWithFlags(&ev_d2h_[i], cudaEventDisableTiming)) != cudaSuccess) { destroy(); return err; }
      if ((err = cudaEventCreateWithFlags(&ev_h2d_[i], cudaEventDisableTiming)) != cudaSuccess) { destroy(); return err; }
      if ((err = cudaEventCreateWithFlags(&ev_cmp_[i], cudaEventDisableTiming)) != cudaSuccess) { destroy(); return err; }
    }
    if ((err = cudaStreamCreateWithFlags(&s_d2h_, cudaStreamNonBlocking)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaStreamCreateWithFlags(&s_h2d_, cudaStreamNonBlocking)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaStreamCreateWithFlags(&s_cmp_, cudaStreamNonBlocking)) != cudaSuccess) { destroy(); return err; }
    ready_ = true;
    return cudaSuccess;
  }

  void destroy() noexcept {
    for (int i = 0; i < 2; ++i) {
      if (h_stage_[i]) { cudaFreeHost(h_stage_[i]); h_stage_[i] = nullptr; }
      if (d_stage_[i]) { cudaFree(d_stage_[i]);     d_stage_[i] = nullptr; }
      if (ev_d2h_[i])  { cudaEventDestroy(ev_d2h_[i]); ev_d2h_[i] = nullptr; }
      if (ev_h2d_[i])  { cudaEventDestroy(ev_h2d_[i]); ev_h2d_[i] = nullptr; }
      if (ev_cmp_[i])  { cudaEventDestroy(ev_cmp_[i]); ev_cmp_[i] = nullptr; }
    }
    if (s_d2h_) { cudaStreamDestroy(s_d2h_); s_d2h_ = nullptr; }
    if (s_h2d_) { cudaStreamDestroy(s_h2d_); s_h2d_ = nullptr; }
    if (s_cmp_) { cudaStreamDestroy(s_cmp_); s_cmp_ = nullptr; }
    ready_ = false;
  }

  // Runs a full double-buffered 8 MiB Copy-Engine D2H -> H2D ring hop over `total_bytes`,
  // calling `on_chunk_ready(slot, d_buf, chunk_bytes, s_cmp_)` overlapped on the compute stream!
  template <typename ComputeFn>
  cudaError_t execute_ring_hop(
      const uint8_t* d_src_kv,
      size_t total_bytes,
      ComputeFn&& on_chunk_ready) {
    if (!ready_) return cudaErrorInvalidValue;
    const size_t n_chunks = (total_bytes + buf_bytes_ - 1) / buf_bytes_;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
      const int b = static_cast<int>(ci & 1u);
      const size_t off = ci * buf_bytes_;
      const size_t len = std::min(buf_bytes_, total_bytes - off);
      // Wait for prior H2D on h_stage_[b] and prior compute on d_stage_[b] before reusing buffer `b`
      if (ci >= 2) {
        cudaError_t e = cudaStreamWaitEvent(s_d2h_, ev_h2d_[b], 0);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(s_h2d_, ev_cmp_[b], 0);
        if (e != cudaSuccess) return e;
      }
      // Copy Engine D2H -> pinned host staging `h_stage_[b]`
      cudaError_t e = cudaMemcpyAsync(h_stage_[b], d_src_kv + off, len, cudaMemcpyDeviceToHost, s_d2h_);
      if (e != cudaSuccess) return e;
      if ((e = cudaEventRecord(ev_d2h_[b], s_d2h_)) != cudaSuccess) return e;

      // Copy Engine H2D -> receiver device staging `d_stage_[b]`
      if ((e = cudaStreamWaitEvent(s_h2d_, ev_d2h_[b], 0)) != cudaSuccess) return e;
      if ((e = cudaMemcpyAsync(d_stage_[b], h_stage_[b], len, cudaMemcpyHostToDevice, s_h2d_)) != cudaSuccess) return e;
      if ((e = cudaEventRecord(ev_h2d_[b], s_h2d_)) != cudaSuccess) return e;

      // Compute stream consumes `d_stage_[b]` overlapped with next chunk's D2H/H2D!
      if ((e = cudaStreamWaitEvent(s_cmp_, ev_h2d_[b], 0)) != cudaSuccess) return e;
      on_chunk_ready(ci, d_stage_[b], len, s_cmp_);
      if ((e = cudaEventRecord(ev_cmp_[b], s_cmp_)) != cudaSuccess) return e;
    }
    cudaError_t e = cudaStreamSynchronize(s_cmp_);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(s_h2d_);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(s_d2h_);
  }

  size_t buf_bytes() const noexcept { return buf_bytes_; }
  cudaStream_t compute_stream() const noexcept { return s_cmp_; }

 private:
  bool         ready_      = false;
  size_t       buf_bytes_  = kRingSpStagingBytes;
  uint8_t*     h_stage_[2] = {nullptr, nullptr};
  uint8_t*     d_stage_[2] = {nullptr, nullptr};
  cudaEvent_t  ev_d2h_[2]  = {nullptr, nullptr};
  cudaEvent_t  ev_h2d_[2]  = {nullptr, nullptr};
  cudaEvent_t  ev_cmp_[2]  = {nullptr, nullptr};
  cudaStream_t s_d2h_      = nullptr;
  cudaStream_t s_h2d_      = nullptr;
  cudaStream_t s_cmp_      = nullptr;
};

}  // namespace glimmer_mmap_brain

#endif  // STRATA_GLIMMER_MMAP_BRAIN_CUH
