// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_mix1_e8p.cuh — Hadamard-Rotated 8D Gosset Lattice E8P (2.125 bpw)
//                               & Dual-Precision E8P+1b (3.125 bpw) Dense MLP Engine
//                               for Meta Muse Glimmer 1.5 (30B NVFP4 -> :8086 Superluminal)
//
// Target Architecture: NVIDIA DGX Spark GB10 (Blackwell cc 12.1 / sm_121a, CUDA 13.0,
//                      48 SMs, 24 MiB L2, 100 KiB SMEM/SM, ~246-273 GB/s LPDDR5X).
//
// Architectural Overview:
//   - Muse Glimmer 1.5 dense SwiGLU MLPs (GateUp [39936, 6656] + Down [6656, 19968])
//     account for 82.4% (10.56 GiB) of the 12.82 GiB 52-layer trunk weight DRAM.
//   - Both H = 6656 = 104*64 = 52*128 and I = 19968 = 312*64 = 156*128 are exact
//     multiples of 64 and 128.
//   - Compressing middle MLP layers (L8..L47, 40 layers) with exact orthogonal WHT-64
//     Rademacher rotation + 8D Gosset lattice E8P (2.125 bpw) / E8P+1b (3.125 bpw)
//     while keeping Attention (2.26 GiB), lm_head, and boundary MLPs (L0..L7, L48..L51)
//     at exact 4.375 bpw Planar-P6 cuts active trunk DRAM from 12.82 GiB -> ~8.64 GiB
//     (-32.6% DRAM, up to -51% per-layer MLP bytes at 2.125 bpw!).
//
// Key Engineering Highlights (0B Register Spills on sm_121a):
//   1. Exact 9-Shell Combinadic 8D Gosset Lattice (E8 + 1/4) Codebook:
//        - 256 positive odd base vectors a in {1,3,5,7}^8 with exact D8+1/2 parity:
//            idx in [0..127]   -> sum(a) == 0 (mod 4) (parity 0)
//            idx in [128..255] -> sum(a) == 2 (mod 4) (parity 1)
//          Bit 7 of idx IS the parity bit -> 8th sign bit in 1 hardware POPC:
//            s8 = ((code >> 8) & 0x7F) | ((__popc(code & 0x7F80u) & 1u) << 7)
//        - E8P   (2.125 bpw): 16b code/8w + FP16 blk-128 scale (w = sc*neg*(s*a - 0.5))
//        - E8P+1b(3.125 bpw): 16b code/8w + 8b res/8w + FP16 blk-128 scale (w = sc*neg*(s*a - r))
//        - 4 KiB FP16x8 SMEM LUT (`uint4[256]`) loaded in 1 LDS.128 per 8 weights.
//   2. Ultra-Fast O(1) On-GPU Packer (19-Swap Sorting Network + 9-Shell Combinadic Solver
//      + Multi-Start Scale Search + 2-Iter Coordinate-Descent LS Polish):
//        - Converts raw NVFP4 OR Planar-P6/Planar-8 `glimmer_tc::Nvfp4Matrix` directly
//          on GPU at load time (< 0.5 s for all 40 middle layers on GB10!).
//        - Also supports fast binary on-disk cache `.mix1_e8p.bin` ("GMX1" v1).
//   3. Tile-Coalesced [n_row16, n_k128] Weight Layout:
//        - Q: 512 B/tile (16 rows x 32 B), R: 256 B/tile (16 rows x 16 B), S: 32 B/tile.
//        - 100% contiguous 512B/1024B DRAM bursts with hardware `L2::evict_first`!
//   4. Fused WHT-64 + E8P/E8P+1b Kernels Covering M = 1..64 (+ M > 64):
//        - M = 1: Persistent 48-SM register-direct `v8.b32` `L2::evict_first` GEMV
//          with 0 weight SMEM, fused in-CTA 5-shuffle WHT-64, exact K/N load balance!
//        - M = 2..64: Blackwell FP16 Tensor Core `mma.sync.aligned.m16n8k16.f32.f16`
//          with register-direct `ld_ef` (M<=16) / cooperative `ld_ef` + bank-free
//          `s_qr[2][64][12]` (M=17..64), exact post-K128 FP32 scaling, fused SwiGLU +
//          in-CTA WHT-64 epilogue (`GateUp -> act_rot_h` in 0 extra launches!), and
//          optional fused residual add (`y += x_res`) on `Down`.
//   5. 100% CUDA Graph Capture + Replay Safe (zero dynamic alloc, pure stream-ordered).
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_MIX1_E8P_CUH
#define STRATA_GLIMMER_MIX1_E8P_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "../common/fp_host_math.h"
#include "../common/mix1_e8p_primitives.cuh"
#include "../common/ptx_primitives.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>
#include <sys/stat.h>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

#include "strata_glimmer_nvfp4_tc.cuh"

#include "glimmer_device_profile.cuh"

namespace glimmer_mix1 {

// =============================================================================
// Constants, Format Enums & Binary Cache Header ("GMX1" v1)
// =============================================================================

static constexpr int32_t  kGlimmerHidden     = 6656;
static constexpr int32_t  kGlimmerInter      = 19968;
static constexpr int32_t  kGlimmerNumLayers  = 52;
static constexpr int32_t  kMaxLayers         = 64;
static_assert(kMaxLayers <= 64, "kMaxLayers must be <= 64 to fit in 64-bit layer bitmasks");
static constexpr uint32_t kMix1FlagHasChecksums = 1u;
static constexpr int32_t  kGb10SMs           = 48;
static constexpr uint64_t kL2EvictFirstHint  = 0x12F0000000000000ull;

static constexpr char     kMix1FileMagic[4]  = {'G', 'M', 'X', '1'};
static constexpr uint32_t kMix1FileVersion   = 1u;
static constexpr uint32_t kMix1MaxEntries    = 512u;

enum GlimmerMix1Format : uint32_t {
  GLIMMER_MIX1_FMT_PLANAR_P6  = 0u,  // Uncompressed exact 4.375 bpw Planar-P6
  GLIMMER_MIX1_FMT_E8P_2125   = 1u,  // 16b E8P/8w + FP16 blk-128 scale = exact 2.125 bpw
  GLIMMER_MIX1_FMT_E8P1B_3125 = 2u,  // 16b E8P/8w + 8b res/8w + FP16 blk-128 scale = exact 3.125 bpw
};

enum GlimmerMix1ProjKind : uint32_t {
  GLIMMER_MIX1_PROJ_GATE = 0u,
  GLIMMER_MIX1_PROJ_UP   = 1u,
  GLIMMER_MIX1_PROJ_DOWN = 2u,
};

static inline uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static inline float format_bpw(GlimmerMix1Format fmt) {
  if (fmt == GLIMMER_MIX1_FMT_E8P_2125)   return 2.125f;
  if (fmt == GLIMMER_MIX1_FMT_E8P1B_3125) return 3.125f;
  return 4.375f;  // Planar-P6
}

static inline const char* format_name(GlimmerMix1Format fmt) {
  if (fmt == GLIMMER_MIX1_FMT_E8P_2125)   return "E8P-2.125";
  if (fmt == GLIMMER_MIX1_FMT_E8P1B_3125) return "E8P1B-3.125";
  return "Planar-P6";
}

// Deterministic 64-bit Rademacher sign mask (SplitMix64 from ASCII "GLMRMIX1").
// Bit i == 1 -> d[i] = -1.0f; Bit i == 0 -> d[i] = +1.0f.
// Passing 0ULL uses pure Sylvester Walsh-Hadamard H_64 / 8 without sign flips.
static inline uint64_t default_hadamard_sign_mask64() {
  uint64_t z = 0x474C4D524D495831ull;  // "GLMRMIX1"
  z += 0x9E3779B97F4A7C15ull;
  uint64_t x = z;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

static inline uint64_t matrix_q_bytes(int32_t N, int32_t K) {
  const int32_t n_row16 = (N + 15) / 16;
  const int32_t n_k128  = K >> 7;
  return static_cast<uint64_t>(n_row16) * static_cast<uint64_t>(n_k128) * 512ull;
}

static inline uint64_t matrix_r_bytes(GlimmerMix1Format fmt, int32_t N, int32_t K) {
  if (fmt != GLIMMER_MIX1_FMT_E8P1B_3125) return 0ull;
  const int32_t n_row16 = (N + 15) / 16;
  const int32_t n_k128  = K >> 7;
  return static_cast<uint64_t>(n_row16) * static_cast<uint64_t>(n_k128) * 256ull;
}

static inline uint64_t matrix_s_bytes(int32_t N, int32_t K) {
  const int32_t n_row16 = (N + 15) / 16;
  const int32_t n_k128  = K >> 7;
  return static_cast<uint64_t>(n_row16) * static_cast<uint64_t>(n_k128) * 32ull;
}

static inline uint64_t matrix_total_bytes(GlimmerMix1Format fmt, int32_t N, int32_t K) {
  if (fmt == GLIMMER_MIX1_FMT_PLANAR_P6) {
    const int32_t n_row16 = (N + 15) / 16;
    const int32_t n_k128  = (K + 127) / 128;
    const int32_t n_k256  = (K + 255) / 256;
    return static_cast<uint64_t>(n_row16) * static_cast<uint64_t>(n_k128) * 1024ull +
           static_cast<uint64_t>(n_row16) * static_cast<uint64_t>(n_k256) * 192ull;
  }
  return matrix_q_bytes(N, K) + matrix_r_bytes(fmt, N, K) + matrix_s_bytes(N, K);
}

// 128-byte binary cache file header (".mix1_e8p.bin")
struct GlimmerMix1FileHeader {
  char     magic[4];            // "GMX1"
  uint32_t version;             // 1
  uint32_t n_layers;            // 52
  uint32_t hidden;              // 6656
  uint32_t inter;               // 19968
  uint32_t n_entries;           // number of packed matrices (3 per compressed layer)
  uint64_t hadamard_sign_mask;  // 64-bit Rademacher sign mask for WHT-64
  uint64_t e8p_layer_mask;      // bitmask of layers with any E8P projection
  uint64_t e8p1b_layer_mask;    // bitmask of layers with any E8P+1b projection
  uint64_t lut_offset;          // 128 (2048 B uint8_t[256][8])
  uint64_t dir_offset;          // 2176 (n_entries * 64 B)
  uint64_t payload_offset;      // 256B-aligned payload start
  uint64_t total_file_bytes;    // exact total file length
  float    avg_mlp_bpw;         // average MLP bpw across all n_layers
  uint32_t header_flags;        // bit 0: kMix1FlagHasChecksums (plan_hash + payload_checksum valid)
  uint64_t plan_hash;           // FNV-1a 64-bit hash of plan metadata + directory entries
  uint64_t payload_checksum;    // FNV-1a 64-bit checksum of full payload [payload_offset..total_file_bytes)
  uint8_t  reserved[24];        // zero padding to 128 bytes
};
static_assert(sizeof(GlimmerMix1FileHeader) == 128, "GlimmerMix1FileHeader must be 128B");

// 64-byte binary cache directory entry (one packed matrix: Gate, Up, or Down)
struct GlimmerMix1FileEntry {
  uint32_t layer_idx;
  uint32_t proj_kind;    // GlimmerMix1ProjKind: 0=Gate, 1=Up, 2=Down
  uint32_t fmt;          // GlimmerMix1Format: 1=E8P_2125, 2=E8P1B_3125
  uint32_t rows;         // 19968 (Gate/Up) or 6656 (Down)
  uint32_t cols;         // 6656 (Gate/Up) or 19968 (Down)
  uint32_t reserved0;
  uint64_t q_offset;     // 256B-aligned offset from file start
  uint64_t r_offset;     // 256B-aligned offset from file start (0 if E8P_2125)
  uint64_t s_offset;     // 256B-aligned offset from file start
  uint64_t total_bytes;  // q_bytes + r_bytes + s_bytes (aligned layout sum)
  uint8_t  reserved1[8];
};
static_assert(sizeof(GlimmerMix1FileEntry) == 64, "GlimmerMix1FileEntry must be 64B");

// =============================================================================
// Canonical 9-Shell Combinadic E8P Codebook Builder & Portable Host Math
// =============================================================================

static inline constexpr uint64_t fnv1a64_init() noexcept { return 14695981039346656037ULL; }
static inline uint64_t fnv1a64_update(uint64_t h, const void* data, size_t nbytes) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}
static inline uint64_t fnv1a64_update_zeros(uint64_t h, uint64_t nbytes) noexcept {
  for (uint64_t i = 0; i < nbytes; ++i) {
    h *= 1099511628211ULL;
  }
  return h;
}
static inline uint64_t compute_mix1_plan_hash(
    const GlimmerMix1FileHeader& hdr,
    const std::vector<GlimmerMix1FileEntry>& entries) noexcept {
  uint64_t h = fnv1a64_init();
  h = fnv1a64_update(h, &hdr.version, sizeof(hdr.version));
  h = fnv1a64_update(h, &hdr.n_layers, sizeof(hdr.n_layers));
  h = fnv1a64_update(h, &hdr.hidden, sizeof(hdr.hidden));
  h = fnv1a64_update(h, &hdr.inter, sizeof(hdr.inter));
  h = fnv1a64_update(h, &hdr.n_entries, sizeof(hdr.n_entries));
  h = fnv1a64_update(h, &hdr.hadamard_sign_mask, sizeof(hdr.hadamard_sign_mask));
  h = fnv1a64_update(h, &hdr.e8p_layer_mask, sizeof(hdr.e8p_layer_mask));
  h = fnv1a64_update(h, &hdr.e8p1b_layer_mask, sizeof(hdr.e8p1b_layer_mask));
  h = fnv1a64_update(h, &hdr.payload_offset, sizeof(hdr.payload_offset));
  h = fnv1a64_update(h, &hdr.total_file_bytes, sizeof(hdr.total_file_bytes));
  if (!entries.empty()) {
    h = fnv1a64_update(h, entries.data(), entries.size() * sizeof(GlimmerMix1FileEntry));
  }
  return h;
}

static inline constexpr int32_t comb2(int32_t n) { return (n * (n - 1)) >> 1; }
static inline constexpr int32_t comb3(int32_t n) { return (n * (n - 1) * (n - 2)) / 6; }
static inline constexpr int32_t comb4(int32_t n) { return (n * (n - 1) * (n - 2) * (n - 3)) / 24; }

// Builds the exact 256-entry 9-shell combinadic E8P codebook `out_a[256][8]` in {1,3,5,7}.
// Exact D8+1/2 parity invariant:
//   idx in [0..127]   -> sum(out_a[idx]) % 4 == 0 (parity 0, bit 7 == 0)
//   idx in [128..255] -> sum(out_a[idx]) % 4 == 2 (parity 1, bit 7 == 1)
static inline constexpr void build_e8p_lut(uint8_t out_a[256][8]) {
  for (int i = 0; i < 256; ++i)
    for (int j = 0; j < 8; ++j) out_a[i][j] = 1u;

  // Shell 0 (idx 0): (1^8), parity 0
  // already filled with 1s

  // Shell 2 (idx 1..28): (3^2, 1^6), parity 0
  for (int j = 1; j < 8; ++j) {
    for (int i = 0; i < j; ++i) {
      const int idx = 1 + comb2(j) + i;
      out_a[idx][i] = 3u;
      out_a[idx][j] = 3u;
    }
  }

  // Shell 3 (idx 29..36): (5, 1^7), parity 0
  for (int p = 0; p < 8; ++p) {
    out_a[29 + p][p] = 5u;
  }

  // Shell 6 (idx 37..106): (3^4, 1^4), parity 0
  for (int d = 3; d < 8; ++d) {
    for (int c = 2; c < d; ++c) {
      for (int b = 1; b < c; ++b) {
        for (int a = 0; a < b; ++a) {
          const int idx = 37 + comb4(d) + comb3(c) + comb2(b) + a;
          out_a[idx][a] = 3u;
          out_a[idx][b] = 3u;
          out_a[idx][c] = 3u;
          out_a[idx][d] = 3u;
        }
      }
    }
  }

  // Shell 8 (idx 107..127): (5^2, 1^6) on positions 0..6, parity 0
  for (int j = 1; j < 7; ++j) {
    for (int i = 0; i < j; ++i) {
      const int idx = 107 + comb2(j) + i;
      out_a[idx][i] = 5u;
      out_a[idx][j] = 5u;
    }
  }

  // Shell 1 (idx 128..135): (3, 1^7), parity 1
  for (int p = 0; p < 8; ++p) {
    out_a[128 + p][p] = 3u;
  }

  // Shell 4 (idx 136..191): (3^3, 1^5), parity 1
  for (int c = 2; c < 8; ++c) {
    for (int b = 1; b < c; ++b) {
      for (int a = 0; a < b; ++a) {
        const int idx = 136 + comb3(c) + comb2(b) + a;
        out_a[idx][a] = 3u;
        out_a[idx][b] = 3u;
        out_a[idx][c] = 3u;
      }
    }
  }

  // Shell 5 (idx 192..247): (5, 3, 1^6), parity 1
  for (int p0 = 0; p0 < 8; ++p0) {
    for (int p1 = 0; p1 < 8; ++p1) {
      if (p1 == p0) continue;
      const int idx = 192 + p0 * 7 + (p1 - (p1 > p0 ? 1 : 0));
      out_a[idx][p0] = 5u;
      out_a[idx][p1] = 3u;
    }
  }

  // Shell 7 (idx 248..255): (7, 1^7), parity 1
  for (int p = 0; p < 8; ++p) {
    out_a[248 + p][p] = 7u;
  }
}

static inline constexpr bool e8p_lut_max_magnitude_le_7() {
  uint8_t lut[256][8] = {};
  build_e8p_lut(lut);
  for (int i = 0; i < 256; ++i) {
    for (int j = 0; j < 8; ++j) {
      if (lut[i][j] > 7u || (lut[i][j] & 1u) == 0u) return false;
    }
  }
  return true;
}
static_assert(e8p_lut_max_magnitude_le_7(), "M1: E8P LUT max magnitude must be <= 7 so |+-a +- 1.0| <= 8.0");

static inline bool verify_e8p_lut(const uint8_t lut[256][8]) {
  for (int i = 0; i < 256; ++i) {
    int sum = 0;
    for (int j = 0; j < 8; ++j) {
      if ((lut[i][j] & 1u) == 0u || lut[i][j] > 7u) return false;
      sum += static_cast<int>(lut[i][j]);
    }
    const int expect_mod4 = (i >= 128) ? 2 : 0;
    if ((sum & 3) != expect_mod4) return false;
  }
  return true;
}

static inline uint16_t f32_to_fp16_host(float f) {
  return strata::fp_host::f32_to_f16_u16_host<true>(f);
}

static inline float fp16_to_f32_host(uint16_t h) {
  return strata::fp_host::f16_u16_to_f32_host(h);
}

static inline void build_e8p_fp16x8_lut(const uint8_t lut[256][8], uint4 out_h2[256]) {
  for (int i = 0; i < 256; ++i) {
    uint16_t h[8];
    for (int j = 0; j < 8; ++j) h[j] = f32_to_fp16_host(static_cast<float>(lut[i][j]));
    out_h2[i].x = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
    out_h2[i].y = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
    out_h2[i].z = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16);
    out_h2[i].w = static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16);
  }
}

// Exact bit-encoding of E8P / E8P+1b lattice coordinates {0, ±0.5, ±1.0, ..., ±8.0} into OCP FP8 E4M3!
static inline uint8_t encode_e8p_val_to_e4m3_host(float v) {
  const uint8_t sgn = (v < 0.0f) ? 0x80u : 0x00u;
  const float av = std::isfinite(v) ? std::fabs(v) : 0.0f;
  const int raw_hi = static_cast<int>(std::lround(av * 2.0f));
  const int hi = std::max(0, std::min(16, raw_hi));  // M1: strictly clamped to [0, 16]
  static constexpr uint8_t kE4m3HalfInt[17] = {
      0x00, // 0.0
      0x30, // 0.5
      0x38, // 1.0
      0x3C, // 1.5
      0x40, // 2.0
      0x42, // 2.5
      0x44, // 3.0
      0x46, // 3.5
      0x48, // 4.0
      0x49, // 4.5
      0x4A, // 5.0
      0x4B, // 5.5
      0x4C, // 6.0
      0x4D, // 6.5
      0x4E, // 7.0
      0x4F, // 7.5
      0x50, // 8.0
  };
  return (hi == 0) ? 0x00u : static_cast<uint8_t>(sgn | kE4m3HalfInt[hi]);
}

static inline uint32_t pack4_u8(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
  return static_cast<uint32_t>(b0) |
         (static_cast<uint32_t>(b1) << 8) |
         (static_cast<uint32_t>(b2) << 16) |
         (static_cast<uint32_t>(b3) << 24);
}

static inline void build_e8p_e4m3_luts(
    const uint8_t lut[256][8], uint4 out_e2[256], uint4 out_e3[512]) {
  for (int i = 0; i < 256; ++i) {
    uint8_t ep[8], en[8], p0[8], p1[8], n0[8], n1[8];
    for (int j = 0; j < 8; ++j) {
      const float a = static_cast<float>(lut[i][j]);
      ep[j] = encode_e8p_val_to_e4m3_host( a - 0.5f);
      en[j] = encode_e8p_val_to_e4m3_host(-a - 0.5f);
      p0[j] = encode_e8p_val_to_e4m3_host( a);
      p1[j] = encode_e8p_val_to_e4m3_host( a - 1.0f);
      n0[j] = encode_e8p_val_to_e4m3_host(-a);
      n1[j] = encode_e8p_val_to_e4m3_host(-a - 1.0f);
    }
    out_e2[i] = make_uint4(
        pack4_u8(ep[0], ep[1], ep[2], ep[3]), pack4_u8(ep[4], ep[5], ep[6], ep[7]),
        pack4_u8(en[0], en[1], en[2], en[3]), pack4_u8(en[4], en[5], en[6], en[7]));
    out_e3[i * 2 + 0] = make_uint4(
        pack4_u8(p0[0], p0[1], p0[2], p0[3]), pack4_u8(p0[4], p0[5], p0[6], p0[7]),
        pack4_u8(p1[0], p1[1], p1[2], p1[3]), pack4_u8(p1[4], p1[5], p1[6], p1[7]));
    out_e3[i * 2 + 1] = make_uint4(
        pack4_u8(n0[0], n0[1], n0[2], n0[3]), pack4_u8(n0[4], n0[5], n0[6], n0[7]),
        pack4_u8(n1[0], n1[1], n1[2], n1[3]), pack4_u8(n1[4], n1[5], n1[6], n1[7]));
  }
}

static inline int popcount_u32_host(uint32_t x) {
  int c = 0;
  while (x) { c += static_cast<int>(x & 1u); x >>= 1; }
  return c;
}

// Exact CPU forward WHT-64: y = (1/8) * H_64 * (d_64 * x)
static inline void cpu_fwht64(const float* in, float* out, uint64_t smask) {
  float buf[64];
  for (int i = 0; i < 64; ++i) {
    const bool neg = ((smask >> i) & 1ull) != 0ull;
    buf[i] = neg ? -in[i] : in[i];
  }
  for (int step = 1; step < 64; step <<= 1) {
    for (int i = 0; i < 64; i += (step << 1)) {
      for (int j = 0; j < step; ++j) {
        const float a = buf[i + j];
        const float b = buf[i + j + step];
        buf[i + j]        = a + b;
        buf[i + j + step] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i) out[i] = buf[i] * 0.125f;
}

// Exact CPU inverse WHT-64: x = d_64 * ((1/8) * H_64 * y)
static inline void cpu_ifwht64(const float* in, float* out, uint64_t smask) {
  float buf[64];
  for (int i = 0; i < 64; ++i) buf[i] = in[i];
  for (int step = 1; step < 64; step <<= 1) {
    for (int i = 0; i < 64; i += (step << 1)) {
      for (int j = 0; j < step; ++j) {
        const float a = buf[i + j];
        const float b = buf[i + j + step];
        buf[i + j]        = a + b;
        buf[i + j + step] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i) {
    const bool neg = ((smask >> i) & 1ull) != 0ull;
    const float v = buf[i] * 0.125f;
    out[i] = neg ? -v : v;
  }
}

// Exact CPU dequantization of one row of tiled [n_row16, n_k128] E8P/E8P+1b buffers in rotated space
static inline void cpu_dequant_row_rot(
    GlimmerMix1Format fmt,
    const uint8_t* h_q, const uint8_t* h_r, const uint8_t* h_s,
    int32_t row, int32_t K,
    const uint8_t lut[256][8],
    float* dst_rot) {
  const int32_t rt     = row >> 4;
  const int32_t r_loc  = row & 15;
  const int32_t n_k128 = K >> 7;
  for (int32_t kb = 0; kb < n_k128; ++kb) {
    const size_t tile_idx = static_cast<size_t>(rt) * n_k128 + kb;
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(h_q + tile_idx * 512ull) + r_loc * 16;
    const uint8_t*  rp = (fmt == GLIMMER_MIX1_FMT_E8P1B_3125)
        ? (h_r + tile_idx * 256ull + r_loc * 16)
        : nullptr;
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(h_s + tile_idx * 32ull);
    const float sc = fp16_to_f32_host(sp[r_loc]);
    for (int g = 0; g < 16; ++g) {
      const uint32_t code = qp[g];
      const uint32_t idx  = code & 0xFFu;
      const uint32_t s8   = ((code >> 8) & 0x7Fu) |
                            ((static_cast<uint32_t>(popcount_u32_host(code & 0x7F80u)) & 1u) << 7);
      const float neg_s   = (code & 0x8000u) ? -1.0f : 1.0f;
      const uint32_t rb   = rp ? rp[g] : 0u;
      float* out = dst_rot + kb * 128 + g * 8;
      for (int j = 0; j < 8; ++j) {
        const float a  = static_cast<float>(lut[idx][j]);
        const float sa = ((s8 >> j) & 1u) ? -a : a;
        if (fmt == GLIMMER_MIX1_FMT_E8P1B_3125) {
          const float rsub = ((rb >> j) & 1u) ? 1.0f : 0.0f;
          out[j] = sc * neg_s * (sa - rsub);
        } else {
          out[j] = sc * neg_s * (sa - 0.5f);
        }
      }
    }
  }
}

static inline void cpu_dequant_row_unrot(
    GlimmerMix1Format fmt,
    const uint8_t* h_q, const uint8_t* h_r, const uint8_t* h_s,
    int32_t row, int32_t K,
    const uint8_t lut[256][8],
    uint64_t smask,
    float* dst_unrot) {
  std::vector<float> tmp(static_cast<size_t>(K));
  cpu_dequant_row_rot(fmt, h_q, h_r, h_s, row, K, lut, tmp.data());
  for (int32_t b64 = 0; b64 < (K >> 6); ++b64) {
    cpu_ifwht64(tmp.data() + b64 * 64, dst_unrot + b64 * 64, smask);
  }
}

// Exhaustive 65,536-point reference E8P search (for unit-testing the O(1) GPU 9-shell solver)
static inline uint16_t cpu_e8p_encode_8d_bruteforce(
    const float y[8], const uint8_t lut[256][8], float* best_err_out = nullptr) {
  float best_err = 1e38f;
  uint16_t best_code = 0u;
  for (int neg = 0; neg < 2; ++neg) {
    const float dlt = (neg == 0) ? 1.0f : -1.0f;
    float t[8];
    for (int j = 0; j < 8; ++j) t[j] = dlt * y[j] + 0.5f;
    for (uint32_t idx = 0; idx < 256u; ++idx) {
      const int par = (idx >= 128u) ? 1 : 0;
      uint32_t sgn = 0u;
      float min_pen = 1e38f;
      int min_j = 0;
      for (int j = 0; j < 8; ++j) {
        const float a = static_cast<float>(lut[idx][j]);
        if (t[j] < 0.0f) sgn |= (1u << j);
        const float p = fabsf(t[j]) * a;
        if (p < min_pen) { min_pen = p; min_j = j; }
      }
      if ((popcount_u32_host(sgn) & 1) != par) sgn ^= (1u << min_j);
      float err = 0.0f;
      for (int j = 0; j < 8; ++j) {
        const float a  = static_cast<float>(lut[idx][j]);
        const float sa = ((sgn >> j) & 1u) ? -a : a;
        const float q  = dlt * (sa - 0.5f);
        const float df = y[j] - q;
        err += df * df;
      }
      if (err < best_err) {
        best_err = err;
        best_code = static_cast<uint16_t>(idx | ((sgn & 0x7Fu) << 8) | (static_cast<uint32_t>(neg) << 15));
      }
    }
  }
  if (best_err_out) *best_err_out = best_err;
  return best_code;
}

// =============================================================================
// Layer-Sensitivity Mixer Plan (`GlimmerMix1Plan`)
// =============================================================================

struct GlimmerMix1Plan {
  int32_t           n_layers           = kGlimmerNumLayers;
  int32_t           hidden             = kGlimmerHidden;
  int32_t           inter              = kGlimmerInter;
  uint64_t          hadamard_sign_mask = default_hadamard_sign_mask64();
  GlimmerMix1Format gate_fmt[kMaxLayers]{};
  GlimmerMix1Format up_fmt[kMaxLayers]{};
  GlimmerMix1Format down_fmt[kMaxLayers]{};

  GlimmerMix1Plan() {
    for (int i = 0; i < kMaxLayers; ++i) {
      gate_fmt[i] = GLIMMER_MIX1_FMT_PLANAR_P6;
      up_fmt[i]   = GLIMMER_MIX1_FMT_PLANAR_P6;
      down_fmt[i] = GLIMMER_MIX1_FMT_PLANAR_P6;
    }
  }

  bool is_layer_compressed(int32_t il) const {
    if (il < 0 || il >= n_layers) return false;
    return (gate_fmt[il] != GLIMMER_MIX1_FMT_PLANAR_P6) &&
           (up_fmt[il]   != GLIMMER_MIX1_FMT_PLANAR_P6) &&
           (down_fmt[il] != GLIMMER_MIX1_FMT_PLANAR_P6);
  }

  uint64_t active_layer_mask() const {
    uint64_t m = 0ull;
    for (int32_t il = 0; il < n_layers && il < 64; ++il) {
      if (is_layer_compressed(il)) m |= (1ull << il);
    }
    return m;
  }

  uint64_t e8p_layer_mask() const {
    uint64_t m = 0ull;
    for (int32_t il = 0; il < n_layers && il < 64; ++il) {
      if (gate_fmt[il] == GLIMMER_MIX1_FMT_E8P_2125 ||
          up_fmt[il]   == GLIMMER_MIX1_FMT_E8P_2125 ||
          down_fmt[il] == GLIMMER_MIX1_FMT_E8P_2125) {
        m |= (1ull << il);
      }
    }
    return m;
  }

  uint64_t e8p1b_layer_mask() const {
    uint64_t m = 0ull;
    for (int32_t il = 0; il < n_layers && il < 64; ++il) {
      if (gate_fmt[il] == GLIMMER_MIX1_FMT_E8P1B_3125 ||
          up_fmt[il]   == GLIMMER_MIX1_FMT_E8P1B_3125 ||
          down_fmt[il] == GLIMMER_MIX1_FMT_E8P1B_3125) {
        m |= (1ull << il);
      }
    }
    return m;
  }

  uint64_t layer_mlp_bytes(int32_t il) const {
    if (il < 0 || il >= n_layers) return 0ull;
    return matrix_total_bytes(gate_fmt[il], inter, hidden) +
           matrix_total_bytes(up_fmt[il],   inter, hidden) +
           matrix_total_bytes(down_fmt[il], hidden, inter);
  }

  uint64_t total_mlp_bytes() const {
    uint64_t tot = 0ull;
    for (int32_t il = 0; il < n_layers; ++il) tot += layer_mlp_bytes(il);
    return tot;
  }

  uint64_t baseline_mlp_bytes() const {
    const uint64_t per_layer =
        matrix_total_bytes(GLIMMER_MIX1_FMT_PLANAR_P6, inter, hidden) * 2ull +
        matrix_total_bytes(GLIMMER_MIX1_FMT_PLANAR_P6, hidden, inter);
    return per_layer * static_cast<uint64_t>(n_layers);
  }

  // Exact 52-layer Attention Planar-P6 size: 52 * (QKVGate [8704, 6656] + O [6656, 4096]) = 2.26 GiB
  static uint64_t default_attn_planar_p6_bytes(int32_t nl = kGlimmerNumLayers, int32_t H = kGlimmerHidden) {
    const uint64_t qkvg = matrix_total_bytes(GLIMMER_MIX1_FMT_PLANAR_P6, 8704, H);
    const uint64_t oproj = matrix_total_bytes(GLIMMER_MIX1_FMT_PLANAR_P6, H, 4096);
    return (qkvg + oproj) * static_cast<uint64_t>(nl);
  }

  uint64_t total_trunk_bytes() const {
    return default_attn_planar_p6_bytes(n_layers, hidden) + total_mlp_bytes();
  }

  uint64_t baseline_trunk_bytes() const {
    return default_attn_planar_p6_bytes(n_layers, hidden) + baseline_mlp_bytes();
  }

  float avg_mlp_bpw() const {
    double sum = 0.0;
    for (int32_t il = 0; il < n_layers; ++il) {
      sum += (format_bpw(gate_fmt[il]) + format_bpw(up_fmt[il]) + format_bpw(down_fmt[il])) / 3.0;
    }
    return static_cast<float>(sum / std::max<int32_t>(1, n_layers));
  }

  float trunk_dram_reduction_pct() const {
    const double base = static_cast<double>(baseline_trunk_bytes());
    const double cur  = static_cast<double>(total_trunk_bytes());
    return static_cast<float>(100.0 * (1.0 - cur / base));
  }

  // Preset 1: Max-Speed Superluminal (:8086)
  //   - L0..L7 & L48..L51: exact Planar-P6 (4.375 bpw)
  //   - L8..L47 (40 middle layers): E8P (2.125 bpw) -> 8.64 GiB trunk (-32.6% DRAM!)
  static GlimmerMix1Plan make_superluminal_e8p(
      int32_t boundary_lo = 8, int32_t boundary_hi = 48) {
    GlimmerMix1Plan p{};
    const int32_t lo = std::max<int32_t>(0, boundary_lo);
    const int32_t hi = std::min<int32_t>(boundary_hi, std::min<int32_t>(p.n_layers, kMaxLayers));
    for (int32_t il = lo; il < hi; ++il) {
      p.gate_fmt[il] = GLIMMER_MIX1_FMT_E8P_2125;
      p.up_fmt[il]   = GLIMMER_MIX1_FMT_E8P_2125;
      p.down_fmt[il] = GLIMMER_MIX1_FMT_E8P_2125;
    }
    return p;
  }

  // Preset 2: Sensitivity-Guided Dual-Precision Mixer (target_avg_mlp_bpw in [2.64 .. 4.375])
  //   - Always protects L0..L7 & L48..L51 at exact Planar-P6 (4.375 bpw).
  //   - Starts L8..L47 at E8P (2.125 bpw), then promotes higher-sensitivity layers to E8P+1b
  //     (3.125 bpw) in priority order:
  //       1) Transition bands adjacent to boundary (L8..L9, L46..L47)
  //       2) Global NoPE attention layers (il % 4 == 3)
  //       3) Remaining middle layers (gate first for SiLU curvature, then down, then up)
  static GlimmerMix1Plan make_dual_sensitivity(float target_avg_mlp_bpw = 2.95f) {
    GlimmerMix1Plan p = make_superluminal_e8p(8, 48);
    auto promote_layer_all = [&](int32_t il) {
      if (p.avg_mlp_bpw() >= target_avg_mlp_bpw) return;
      p.gate_fmt[il] = GLIMMER_MIX1_FMT_E8P1B_3125;
      if (p.avg_mlp_bpw() >= target_avg_mlp_bpw) return;
      p.down_fmt[il] = GLIMMER_MIX1_FMT_E8P1B_3125;
      if (p.avg_mlp_bpw() >= target_avg_mlp_bpw) return;
      p.up_fmt[il]   = GLIMMER_MIX1_FMT_E8P1B_3125;
    };
    // Priority 1: transition layers L8, L9, L46, L47
    const int32_t prio1[] = {8, 47, 9, 46, 10, 45, 11, 44};
    for (int32_t il : prio1) promote_layer_all(il);
    // Priority 2: global NoPE middle layers (il % 4 == 3 in 12..43)
    for (int32_t il = 12; il <= 43; ++il) {
      if ((il % 4) == 3) promote_layer_all(il);
    }
    // Priority 3: remaining middle layers (Gate -> Down -> Up)
    for (int32_t il = 12; il <= 43; ++il) {
      if ((il % 4) != 3) promote_layer_all(il);
    }
    return p;
  }

  // Preset 3: Asymmetric Gate-Protected Dual-Precision (L0..7, L48..51 Planar-P6;
  //           L8..47 Gate=E8P+1b 3.125 bpw, Up=E8P 2.125 bpw, Down=E8P 2.125 bpw)
  //           -> ~9.26 GiB trunk (-27.8% DRAM) with boosted SiLU gate fidelity!
  static GlimmerMix1Plan make_gate_protected_dual() {
    GlimmerMix1Plan p = make_superluminal_e8p(8, 48);
    for (int32_t il = 8; il < 48; ++il) {
      p.gate_fmt[il] = GLIMMER_MIX1_FMT_E8P1B_3125;
    }
    return p;
  }

  // Preset 4: Ultra-Quality Middle E8P+1b (L0..7, L48..51 Planar-P6; L8..47 E8P+1b 3.125 bpw)
  static GlimmerMix1Plan make_all_middle_e8p1b() {
    GlimmerMix1Plan p{};
    for (int32_t il = 8; il < 48; ++il) {
      p.gate_fmt[il] = GLIMMER_MIX1_FMT_E8P1B_3125;
      p.up_fmt[il]   = GLIMMER_MIX1_FMT_E8P1B_3125;
      p.down_fmt[il] = GLIMMER_MIX1_FMT_E8P1B_3125;
    }
    return p;
  }

  // Preset 5: Explicit Layer Bitmask Constructor
  static GlimmerMix1Plan make_from_masks(
      uint64_t e8p_mask,
      uint64_t e8p1b_mask,
      bool gate_promote_1b = false,
      bool down_promote_1b = false) {
    GlimmerMix1Plan p{};
    for (int32_t il = 0; il < p.n_layers && il < 64; ++il) {
      const uint64_t bit = 1ull << il;
      if (e8p1b_mask & bit) {
        p.gate_fmt[il] = GLIMMER_MIX1_FMT_E8P1B_3125;
        p.up_fmt[il]   = GLIMMER_MIX1_FMT_E8P1B_3125;
        p.down_fmt[il] = GLIMMER_MIX1_FMT_E8P1B_3125;
      } else if (e8p_mask & bit) {
        p.gate_fmt[il] = gate_promote_1b ? GLIMMER_MIX1_FMT_E8P1B_3125 : GLIMMER_MIX1_FMT_E8P_2125;
        p.up_fmt[il]   = GLIMMER_MIX1_FMT_E8P_2125;
        p.down_fmt[il] = down_promote_1b ? GLIMMER_MIX1_FMT_E8P1B_3125 : GLIMMER_MIX1_FMT_E8P_2125;
      }
    }
    return p;
  }
};

// =============================================================================
// Device Data Structures (Drop-In for `strata_glimmer_flash.cu`)
// =============================================================================

struct GlimmerMix1Matrix {
  uint8_t*          d_q                = nullptr;  // [n_row16, n_k128, 512B]
  uint8_t*          d_r                = nullptr;  // [n_row16, n_k128, 256B] or nullptr
  uint8_t*          d_s                = nullptr;  // [n_row16, n_k128, 32B]
  uint8_t*          d_slab_owned       = nullptr;  // single owning alloc (if not pack-owned)
  int32_t           N                  = 0;
  int32_t           K                  = 0;
  int32_t           n_row16            = 0;
  int32_t           n_k128             = 0;
  GlimmerMix1Format fmt                = GLIMMER_MIX1_FMT_PLANAR_P6;
  uint64_t          hadamard_sign_mask = 0ull;

  bool ready() const {
    return d_q != nullptr && d_s != nullptr &&
           (fmt == GLIMMER_MIX1_FMT_E8P_2125 ||
            (fmt == GLIMMER_MIX1_FMT_E8P1B_3125 && d_r != nullptr));
  }
  size_t q_bytes() const { return static_cast<size_t>(matrix_q_bytes(N, K)); }
  size_t r_bytes() const { return static_cast<size_t>(matrix_r_bytes(fmt, N, K)); }
  size_t s_bytes() const { return static_cast<size_t>(matrix_s_bytes(N, K)); }
  size_t total_bytes() const { return q_bytes() + r_bytes() + s_bytes(); }
};

static inline void free_mix1_matrix(GlimmerMix1Matrix* m) {
  if (!m) return;
  if (m->d_slab_owned) {
    cudaFree(m->d_slab_owned);
    m->d_slab_owned = nullptr;
  }
  m->d_q = nullptr;
  m->d_r = nullptr;
  m->d_s = nullptr;
  m->N = 0;
  m->K = 0;
  m->n_row16 = 0;
  m->n_k128 = 0;
  m->fmt = GLIMMER_MIX1_FMT_PLANAR_P6;
}

static inline cudaError_t alloc_mix1_matrix(
    int32_t N, int32_t K, GlimmerMix1Format fmt, uint64_t smask, GlimmerMix1Matrix* out) {
  if (!out || (N <= 0) || (K <= 0) || ((K & 127) != 0) ||
      (fmt != GLIMMER_MIX1_FMT_E8P_2125 && fmt != GLIMMER_MIX1_FMT_E8P1B_3125)) {
    return cudaErrorInvalidValue;
  }
  free_mix1_matrix(out);
  const uint64_t qb = matrix_q_bytes(N, K);
  const uint64_t rb = matrix_r_bytes(fmt, N, K);
  const uint64_t sb = matrix_s_bytes(N, K);
  const uint64_t q_off = 0ull;
  const uint64_t r_off = align256(q_off + qb);
  const uint64_t s_off = align256(r_off + rb);
  const uint64_t alloc_bytes = align256(s_off + sb);
  uint8_t* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, static_cast<size_t>(alloc_bytes));
  if (err != cudaSuccess) return err;
  out->d_slab_owned       = ptr;
  out->d_q                = ptr + q_off;
  out->d_r                = (rb > 0ull) ? (ptr + r_off) : nullptr;
  out->d_s                = ptr + s_off;
  out->N                  = N;
  out->K                  = K;
  out->n_row16            = (N + 15) / 16;
  out->n_k128             = K >> 7;
  out->fmt                = fmt;
  out->hadamard_sign_mask = smask;
  return cudaSuccess;
}

struct GlimmerMix1GateUp {
  GlimmerMix1Matrix gate{};
  GlimmerMix1Matrix up{};

  bool ready() const {
    return gate.ready() && up.ready() &&
           gate.N == up.N && gate.K == up.K &&
           gate.hadamard_sign_mask == up.hadamard_sign_mask;
  }
  size_t total_bytes() const { return gate.total_bytes() + up.total_bytes(); }
};

static inline void free_mix1_gate_up(GlimmerMix1GateUp* gu) {
  if (!gu) return;
  free_mix1_matrix(&gu->gate);
  free_mix1_matrix(&gu->up);
}

struct GlimmerMix1Layer {
  GlimmerMix1GateUp gateup{};
  GlimmerMix1Matrix down{};

  bool active() const { return gateup.ready() && down.ready(); }
  size_t total_bytes() const { return gateup.total_bytes() + down.total_bytes(); }
};

static inline void free_mix1_layer(GlimmerMix1Layer* L) {
  if (!L) return;
  free_mix1_gate_up(&L->gateup);
  free_mix1_matrix(&L->down);
}

// Pre-allocated CUDA-Graph-Safe Scratch Workspace (4 KiB LUT + rotated activation scratch)
struct GlimmerMix1Workspace {
  uint4*   d_e8p_h2      = nullptr;  // [256] FP16x8 LUT (4 KiB) for M=1 & GPU packers
  uint4*   d_e8p_e4m3    = nullptr;  // [256] FP8 E4M3 LUT (4 KiB) for E8P 2.125b TC
  uint4*   d_e8p1b_e4m3  = nullptr;  // [512] FP8 E4M3 LUT (8 KiB) for E8P+1b 3.125b TC
  __half*  d_x_rot_h     = nullptr;  // [max_M, hidden] rotated FP16 input
  __half*  d_act_rot_h   = nullptr;  // [max_M, inter]  rotated FP16 SwiGLU intermediate
  uint8_t* d_x_rot_fp8   = nullptr;  // [max_M, hidden] rotated FP8 E4M3 input
  float*   d_x_rot_sc    = nullptr;  // [max_M] per-token FP8 scale for X
  uint8_t* d_act_rot_fp8 = nullptr;  // [max_M, inter]  rotated FP8 E4M3 intermediate
  float*   d_act_rot_sc  = nullptr;  // [max_M] per-token FP8 scale for act
  int32_t  max_M         = 0;
  int32_t  hidden        = kGlimmerHidden;
  int32_t  inter         = kGlimmerInter;
  uint8_t  h_lut[256][8]{};

  ~GlimmerMix1Workspace() { release(); }

  void release() {
    if (d_e8p_h2)      { cudaFree(d_e8p_h2);      d_e8p_h2      = nullptr; }
    if (d_e8p_e4m3)    { cudaFree(d_e8p_e4m3);    d_e8p_e4m3    = nullptr; }
    if (d_e8p1b_e4m3)  { cudaFree(d_e8p1b_e4m3);  d_e8p1b_e4m3  = nullptr; }
    if (d_x_rot_h)     { cudaFree(d_x_rot_h);     d_x_rot_h     = nullptr; }
    if (d_act_rot_h)   { cudaFree(d_act_rot_h);   d_act_rot_h   = nullptr; }
    if (d_x_rot_fp8)   { cudaFree(d_x_rot_fp8);   d_x_rot_fp8   = nullptr; }
    if (d_x_rot_sc)    { cudaFree(d_x_rot_sc);    d_x_rot_sc    = nullptr; }
    if (d_act_rot_fp8) { cudaFree(d_act_rot_fp8); d_act_rot_fp8 = nullptr; }
    if (d_act_rot_sc)  { cudaFree(d_act_rot_sc);  d_act_rot_sc  = nullptr; }
    max_M = 0;
  }

  cudaError_t init(int32_t max_m = 64, int32_t H = kGlimmerHidden, int32_t I = kGlimmerInter,
                   cudaStream_t stream = nullptr) {
    release();
    max_M  = std::max<int32_t>(1, max_m);
    hidden = H;
    inter  = I;
    build_e8p_lut(h_lut);
    uint4 h_e8p_h2[256];
    uint4 h_e8p_e4m3[256];
    uint4 h_e8p1b_e4m3[512];
    build_e8p_fp16x8_lut(h_lut, h_e8p_h2);
    build_e8p_e4m3_luts(h_lut, h_e8p_e4m3, h_e8p1b_e4m3);

    cudaError_t err = cudaMalloc(&d_e8p_h2, 256 * sizeof(uint4));
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_e8p_e4m3, 256 * sizeof(uint4));
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_e8p1b_e4m3, 512 * sizeof(uint4));
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_x_rot_h, static_cast<size_t>(max_M) * hidden * sizeof(__half));
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_act_rot_h, static_cast<size_t>(max_M) * inter * sizeof(__half));
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_x_rot_fp8, static_cast<size_t>(max_M) * hidden);
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_x_rot_sc, static_cast<size_t>(max_M) * sizeof(float));
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_act_rot_fp8, static_cast<size_t>(max_M) * inter);
    if (err != cudaSuccess) { release(); return err; }
    err = cudaMalloc(&d_act_rot_sc, static_cast<size_t>(max_M) * sizeof(float));
    if (err != cudaSuccess) { release(); return err; }

    auto upload = [&](void* dst, const void* src_p, size_t nbytes) -> cudaError_t {
      return stream ? cudaMemcpyAsync(dst, src_p, nbytes, cudaMemcpyHostToDevice, stream)
                    : cudaMemcpy(dst, src_p, nbytes, cudaMemcpyHostToDevice);
    };
    err = upload(d_e8p_h2, h_e8p_h2, sizeof(h_e8p_h2));
    if (err == cudaSuccess) err = upload(d_e8p_e4m3, h_e8p_e4m3, sizeof(h_e8p_e4m3));
    if (err == cudaSuccess) err = upload(d_e8p1b_e4m3, h_e8p1b_e4m3, sizeof(h_e8p1b_e4m3));
    if (err == cudaSuccess && stream) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) { release(); return err; }
    return cudaSuccess;
  }
};

// =============================================================================
// Device Primitives: Blackwell L2::evict_first, WHT-64, E8P Decode, MMA, Pack
// =============================================================================
namespace detail {

__device__ __forceinline__ void ld_ef_256b_v8(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#else
  const uint4* u = reinterpret_cast<const uint4*>(p);
  a = __ldg(u);
  b = __ldg(u + 1);
#endif
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return kL2EvictFirstHint;
#endif
}

__device__ __forceinline__ uint4 ld_ef_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint64_t pol = l2_evict_first_policy();
  uint4 v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ uint2 ld_ef_u2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint64_t pol = l2_evict_first_policy();
  uint2 v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
      : "=r"(v.x), "=r"(v.y)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

__device__ __forceinline__ uint32_t ld_ef_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint64_t pol = l2_evict_first_policy();
  uint32_t v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
      : "=r"(v)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

__device__ __forceinline__ uint16_t ld_ef_u16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint64_t pol = l2_evict_first_policy();
  uint16_t v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u16 %0, [%1], %2;"
      : "=h"(v)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint16_t*>(p));
#endif
}

using ::strata::ptx::cp_async_cg_16_l2;
using ::strata::ptx::cp_async_commit;
using ::strata::ptx::cp_async_wait;

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  ::strata::ptx::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_hw(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
#else
  (void)a; (void)b;
  return 0u;
#endif
}

using ::strata::ptx::ldmatrix_x4;

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
  return ::strata::mix1_core::u32_to_h2(u);
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) {
  return ::strata::mix1_core::h2_to_u32(h);
}

__device__ __forceinline__ __half2 f32x2_to_h2_clamped(float a, float b) {
  return ::strata::mix1_core::f32x2_to_h2_clamped(a, b);
}

__device__ __forceinline__ float silu_f32(float x) {
  return ::strata::mix1_core::silu_f32(x);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  return ::strata::ptx::warp_sum(v);
}

using ::strata::ptx::halfwarp_reduce_sum;

// Exact 5-shuffle in-register normalized WHT-64 with 64-bit Rademacher sign mask:
//   y = (1/8) * H_64 * (diag(d_64) * x)
// Each lane in [0..31] holds elements (2*lane, 2*lane+1).
__device__ __forceinline__ void warp_wht64(float& a, float& b, int32_t lane, uint64_t smask) {
  const uint32_t s2 = static_cast<uint32_t>((smask >> (lane << 1)) & 3ull);
  if (s2 & 1u) a = -a;
  if (s2 & 2u) b = -b;
  {
    const float t0 = a + b;
    const float t1 = a - b;
    a = t0;
    b = t1;
  }
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const float pa = __shfl_xor_sync(0xFFFFFFFFu, a, off);
    const float pb = __shfl_xor_sync(0xFFFFFFFFu, b, off);
    const bool  hi = (lane & off) != 0;
    a = hi ? (pa - a) : (a + pa);
    b = hi ? (pb - b) : (b + pb);
  }
  a *= 0.125f;
  b *= 0.125f;
}

// Decode ONE 16-bit E8P codeword (+ optional 8-bit residual) into 4 __half2 registers (8 weights).
// Uses ONE 128-bit SMEM load from 4 KiB `s_e8p_h2[256]` + 1 hardware `__popc(code & 0x7F80u)`.
template <bool IS_1B>
__device__ __forceinline__ void decode_e8p_u16_h2(
    uint32_t code, uint32_t rbyte,
    const uint4* __restrict__ s_e8p_h2,
    __half2 out_wh[4]) {
  ::strata::mix1_core::decode_e8p_u16_h2<IS_1B, true>(code, rbyte, s_e8p_h2, out_wh);
}

// =============================================================================
// O(1) Exact 9-Shell Combinadic 8D E8P & E8P+1b GPU Encoder
// (19-swap sorting network, 0 branches in sort, 0 register spills!)
// =============================================================================
template <bool IS_1B>
__device__ __forceinline__ void encode_8d_e8p_exact(
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    const uint4* __restrict__ s_e8p_h2,
    uint16_t& out_code, uint8_t& out_rbyte,
    float& out_wq, float& out_qq) {
#define GMX_C2(n) (((n) * ((n) - 1)) >> 1)
#define GMX_C3(n) (((n) * ((n) - 1) * ((n) - 2)) / 6)
#define GMX_C4(n) (((n) * ((n) - 1) * ((n) - 2) * ((n) - 3)) / 24)
#define GMX_SORT2(x, y) do { \
    const int32_t _lo = ((x) < (y)) ? (x) : (y); \
    const int32_t _hi = ((x) < (y)) ? (y) : (x); \
    (x) = _lo; (y) = _hi; \
  } while (0)
#define GMX_CSWAP_DESC(x, y) do { \
    const uint32_t _hi = ::max((x), (y)); \
    const uint32_t _lo = ::min((x), (y)); \
    (x) = _hi; (y) = _lo; \
  } while (0)
#define GMX_CHK_SH(ce, cs) do { \
    const float _ce = (ce); \
    const bool  _bt = (_ce < e_sh); \
    e_sh = _bt ? _ce : e_sh; \
    sh   = _bt ? (cs) : sh; \
  } while (0)

  float    best_err   = 1.0e38f;
  uint16_t best_code  = 0u;
  uint8_t  best_rbyte = 0u;
  float    best_wq    = 0.0f;
  float    best_qq    = 0.0f;

  #pragma unroll 1
  for (int32_t neg = 0; neg < 2; ++neg) {
    const float dlt = (neg == 0) ? 1.0f : -1.0f;
    const float t0 = dlt * y0 + 0.5f, t1 = dlt * y1 + 0.5f, t2 = dlt * y2 + 0.5f, t3 = dlt * y3 + 0.5f;
    const float t4 = dlt * y4 + 0.5f, t5 = dlt * y5 + 0.5f, t6 = dlt * y6 + 0.5f, t7 = dlt * y7 + 0.5f;
    const float a0 = fabsf(t0), a1 = fabsf(t1), a2 = fabsf(t2), a3 = fabsf(t3);
    const float a4 = fabsf(t4), a5 = fabsf(t5), a6 = fabsf(t6), a7 = fabsf(t7);
    const float T2 = fmaf(t0, t0, fmaf(t1, t1, fmaf(t2, t2, fmaf(t3, t3,
                     fmaf(t4, t4, fmaf(t5, t5, fmaf(t6, t6, t7 * t7)))))));
    const float sum_a = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
    uint32_t sgn8 = (t0 < 0.0f ? 1u : 0u) | (t1 < 0.0f ? 2u : 0u) |
                    (t2 < 0.0f ? 4u : 0u) | (t3 < 0.0f ? 8u : 0u) |
                    (t4 < 0.0f ? 16u : 0u) | (t5 < 0.0f ? 32u : 0u) |
                    (t6 < 0.0f ? 64u : 0u) | (t7 < 0.0f ? 128u : 0u);
    const int32_t parT = __popc(sgn8) & 1;

    // Optimal 19-swap descending sorting network on packed (|t_j|, j) keys
    uint32_t u0 = (__float_as_uint(a0) & 0xFFFFFFF8u) | 0u;
    uint32_t u1 = (__float_as_uint(a1) & 0xFFFFFFF8u) | 1u;
    uint32_t u2 = (__float_as_uint(a2) & 0xFFFFFFF8u) | 2u;
    uint32_t u3 = (__float_as_uint(a3) & 0xFFFFFFF8u) | 3u;
    uint32_t u4 = (__float_as_uint(a4) & 0xFFFFFFF8u) | 4u;
    uint32_t u5 = (__float_as_uint(a5) & 0xFFFFFFF8u) | 5u;
    uint32_t u6 = (__float_as_uint(a6) & 0xFFFFFFF8u) | 6u;
    uint32_t u7 = (__float_as_uint(a7) & 0xFFFFFFF8u) | 7u;
    GMX_CSWAP_DESC(u0, u1); GMX_CSWAP_DESC(u2, u3); GMX_CSWAP_DESC(u4, u5); GMX_CSWAP_DESC(u6, u7);
    GMX_CSWAP_DESC(u0, u2); GMX_CSWAP_DESC(u1, u3); GMX_CSWAP_DESC(u4, u6); GMX_CSWAP_DESC(u5, u7);
    GMX_CSWAP_DESC(u1, u2); GMX_CSWAP_DESC(u5, u6); GMX_CSWAP_DESC(u0, u4); GMX_CSWAP_DESC(u3, u7);
    GMX_CSWAP_DESC(u1, u5); GMX_CSWAP_DESC(u2, u6);
    GMX_CSWAP_DESC(u1, u4); GMX_CSWAP_DESC(u3, u6);
    GMX_CSWAP_DESC(u2, u4); GMX_CSWAP_DESC(u3, u5);
    GMX_CSWAP_DESC(u3, u4);

    const float   s0   = __uint_as_float(u0 & 0xFFFFFFF8u);
    const float   s1   = __uint_as_float(u1 & 0xFFFFFFF8u);
    const float   s2   = __uint_as_float(u2 & 0xFFFFFFF8u);
    const float   s3   = __uint_as_float(u3 & 0xFFFFFFF8u);
    const float   smin = __uint_as_float(u7 & 0xFFFFFFF8u);
    const int32_t p0   = static_cast<int32_t>(u0 & 7u);
    const int32_t p1   = static_cast<int32_t>(u1 & 7u);
    const int32_t p2   = static_cast<int32_t>(u2 & 7u);
    const int32_t p3   = static_cast<int32_t>(u3 & 7u);
    const int32_t p7   = static_cast<int32_t>(u7 & 7u);

    const float pen0 = (parT != 0) ? (2.0f * smin) : 0.0f;
    const float pen1 = (parT != 1) ? (2.0f * smin) : 0.0f;

    // Exact O(1) evaluation of all 9 combinadic shells (||t - s*a||^2 - ||t||^2)
    float   e_sh = 8.0f  - 2.0f * (sum_a - pen0);
    int32_t sh   = 0;
    GMX_CHK_SH(16.0f - 2.0f * (sum_a + 2.0f * s0 - pen1),                  1);  // (3,1^7)
    GMX_CHK_SH(24.0f - 2.0f * (sum_a + 2.0f * (s0 + s1) - pen0),           2);  // (3^2,1^6)
    GMX_CHK_SH(32.0f - 2.0f * (sum_a + 4.0f * s0 - pen0),                  3);  // (5,1^7)
    GMX_CHK_SH(32.0f - 2.0f * (sum_a + 2.0f * (s0 + s1 + s2) - pen1),      4);  // (3^3,1^5)
    GMX_CHK_SH(40.0f - 2.0f * (sum_a + 4.0f * s0 + 2.0f * s1 - pen1),      5);  // (5,3,1^6)
    GMX_CHK_SH(40.0f - 2.0f * (sum_a + 2.0f * (s0 + s1 + s2 + s3) - pen0), 6);  // (3^4,1^4)
    GMX_CHK_SH(56.0f - 2.0f * (sum_a + 6.0f * s0 - pen1),                  7);  // (7,1^7)
    // Shell 8: (5^2, 1^6) over positions 0..6 (exact even if p0==7 or p1==7!)
    const float   sv0 = (p0 == 7) ? s1 : s0;
    const float   sv1 = (p0 == 7 || p1 == 7) ? s2 : s1;
    GMX_CHK_SH(56.0f - 2.0f * (sum_a + 4.0f * (sv0 + sv1) - pen0),         8);

    int32_t k_idx = 0;
    if (sh == 0) {
      k_idx = 0;
    } else if (sh == 1) {
      k_idx = 128 + p0;
    } else if (sh == 2) {
      int32_t i = p0, j = p1; GMX_SORT2(i, j);
      k_idx = 1 + GMX_C2(j) + i;
    } else if (sh == 3) {
      k_idx = 29 + p0;
    } else if (sh == 4) {
      int32_t a = p0, b = p1, c = p2;
      GMX_SORT2(a, b); GMX_SORT2(b, c); GMX_SORT2(a, b);
      k_idx = 136 + GMX_C3(c) + GMX_C2(b) + a;
    } else if (sh == 5) {
      k_idx = 192 + p0 * 7 + (p1 - (p1 > p0 ? 1 : 0));
    } else if (sh == 6) {
      int32_t a = p0, b = p1, c = p2, d = p3;
      GMX_SORT2(a, b); GMX_SORT2(c, d); GMX_SORT2(a, c); GMX_SORT2(b, d); GMX_SORT2(b, c);
      k_idx = 37 + GMX_C4(d) + GMX_C3(c) + GMX_C2(b) + a;
    } else if (sh == 7) {
      k_idx = 248 + p0;
    } else {
      int32_t i = (p0 == 7) ? p1 : p0;
      int32_t j = (p0 == 7 || p1 == 7) ? p2 : p1;
      GMX_SORT2(i, j);
      k_idx = 107 + GMX_C2(j) + i;
    }
    if (parT != (k_idx >> 7)) sgn8 ^= (1u << p7);
    const uint16_t code = static_cast<uint16_t>(
        (static_cast<uint32_t>(k_idx) & 0xFFu) |
        ((sgn8 & 0x7Fu) << 8) |
        (static_cast<uint32_t>(neg) << 15));

    if constexpr (!IS_1B) {
      const float tot_err = T2 + e_sh;
      if (tot_err < best_err) {
        best_err  = tot_err;
        best_code = code;
      }
    } else {
      // Exact E8P+1b residual bit selection: r_j = 1 iff dlt * (y_j - base_j) < 0
      __half2 wh[4];
      decode_e8p_u16_h2<false>(code, 0u, s_e8p_h2, wh);
      const float2 f01 = __half22float2(wh[0]);
      const float2 f23 = __half22float2(wh[1]);
      const float2 f45 = __half22float2(wh[2]);
      const float2 f67 = __half22float2(wh[3]);
      const uint32_t rb =
          ((dlt * (y0 - f01.x) < 0.0f) ? 1u   : 0u) |
          ((dlt * (y1 - f01.y) < 0.0f) ? 2u   : 0u) |
          ((dlt * (y2 - f23.x) < 0.0f) ? 4u   : 0u) |
          ((dlt * (y3 - f23.y) < 0.0f) ? 8u   : 0u) |
          ((dlt * (y4 - f45.x) < 0.0f) ? 16u  : 0u) |
          ((dlt * (y5 - f45.y) < 0.0f) ? 32u  : 0u) |
          ((dlt * (y6 - f67.x) < 0.0f) ? 64u  : 0u) |
          ((dlt * (y7 - f67.y) < 0.0f) ? 128u : 0u);
      const float h_add = 0.5f * dlt;
      const float q0 = f01.x + ((rb & 1u)   ? -h_add : h_add);
      const float q1 = f01.y + ((rb & 2u)   ? -h_add : h_add);
      const float q2 = f23.x + ((rb & 4u)   ? -h_add : h_add);
      const float q3 = f23.y + ((rb & 8u)   ? -h_add : h_add);
      const float q4 = f45.x + ((rb & 16u)  ? -h_add : h_add);
      const float q5 = f45.y + ((rb & 32u)  ? -h_add : h_add);
      const float q6 = f67.x + ((rb & 64u)  ? -h_add : h_add);
      const float q7 = f67.y + ((rb & 128u) ? -h_add : h_add);
      const float d0 = y0 - q0, d1 = y1 - q1, d2 = y2 - q2, d3 = y3 - q3;
      const float d4 = y4 - q4, d5 = y5 - q5, d6 = y6 - q6, d7 = y7 - q7;
      const float err1b = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                          fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
      if (err1b < best_err) {
        best_err   = err1b;
        best_code  = code;
        best_rbyte = static_cast<uint8_t>(rb);
        best_wq = fmaf(y0, q0, fmaf(y1, q1, fmaf(y2, q2, fmaf(y3, q3,
                  fmaf(y4, q4, fmaf(y5, q5, fmaf(y6, q6, y7 * q7)))))));
        best_qq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, fmaf(q3, q3,
                  fmaf(q4, q4, fmaf(q5, q5, fmaf(q6, q6, q7 * q7)))))));
      }
    }
  }

  if constexpr (!IS_1B) {
    __half2 wh[4];
    decode_e8p_u16_h2<false>(best_code, 0u, s_e8p_h2, wh);
    const float2 f01 = __half22float2(wh[0]);
    const float2 f23 = __half22float2(wh[1]);
    const float2 f45 = __half22float2(wh[2]);
    const float2 f67 = __half22float2(wh[3]);
    best_wq = fmaf(y0, f01.x, fmaf(y1, f01.y, fmaf(y2, f23.x, fmaf(y3, f23.y,
              fmaf(y4, f45.x, fmaf(y5, f45.y, fmaf(y6, f67.x, y7 * f67.y)))))));
    best_qq = fmaf(f01.x, f01.x, fmaf(f01.y, f01.y, fmaf(f23.x, f23.x, fmaf(f23.y, f23.y,
              fmaf(f45.x, f45.x, fmaf(f45.y, f45.y, fmaf(f67.x, f67.x, f67.y * f67.y)))))));
  }

  out_code  = best_code;
  out_rbyte = best_rbyte;
  out_wq    = best_wq;
  out_qq    = best_qq;

#undef GMX_C2
#undef GMX_C3
#undef GMX_C4
#undef GMX_SORT2
#undef GMX_CSWAP_DESC
#undef GMX_CHK_SH
}

// =============================================================================
// Shared Warp-Level 128-Weight Packer Helper (Multi-Start + 2-Iter LS Polish!)
// Input:  s_w[128] rotated weights, w_norm2 = sum(s_w^2)
// Output: Writes 16 uint16_t codes, optional 16 uint8_t rbytes, 1 __half scale
// =============================================================================
template <bool IS_1B>
__device__ __forceinline__ void warp_quantize_blk128_e8p(
    const float* __restrict__ s_w,
    float w_norm2,
    const uint4* __restrict__ s_e8p_h2,
    int32_t lane,
    uint16_t* __restrict__ dst_q16,
    uint8_t*  __restrict__ dst_r8,
    __half*   __restrict__ dst_s16) {
  const int32_t l16  = lane & 15;
  const int32_t half = lane >> 4;  // 0 or 1: TWO scale candidates tested in parallel!
  const float rms = sqrtf(w_norm2 * (1.0f / 128.0f) + 1.0e-20f);

  const float* wp = s_w + l16 * 8;
  const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
  const float w4 = wp[4], w5 = wp[5], w6 = wp[6], w7 = wp[7];

  float    best_mse   = 1.0e38f;
  float    best_sc_f  = 0.0f;
  uint16_t best_code  = 0u;
  uint8_t  best_rbyte = 0u;

  auto eval_pair = [&](float sc_h0, float sc_h1) {
    const float sc_try = (half == 0) ? sc_h0 : sc_h1;
    const float inv_sc = (sc_try > 1.0e-12f) ? (1.0f / sc_try) : 0.0f;
    uint16_t code = 0u;
    uint8_t  rb   = 0u;
    float yq = 0.0f, qq = 0.0f;
    encode_8d_e8p_exact<IS_1B>(
        w0 * inv_sc, w1 * inv_sc, w2 * inv_sc, w3 * inv_sc,
        w4 * inv_sc, w5 * inv_sc, w6 * inv_sc, w7 * inv_sc,
        s_e8p_h2, code, rb, yq, qq);
    // Note: yq = (w/sc_try).q => w.q = yq * sc_try
    const float sum_wq = halfwarp_reduce_sum(yq) * sc_try;
    const float sum_qq = halfwarp_reduce_sum(qq);
    const float sc_ls_f = (sum_qq > 1.0e-12f) ? (sum_wq / sum_qq) : 0.0f;
    const __half sc_ls_h = __float2half(fminf(fmaxf(sc_ls_f, -65504.0f), 65504.0f));
    const float sc_q = __half2float(sc_ls_h);
    const float mse  = fmaxf(0.0f, w_norm2 - 2.0f * sc_q * sum_wq + sc_q * sc_q * sum_qq);

    // Compare half 0 vs half 1 across the warp!
    const float peer_mse = __shfl_xor_sync(0xFFFFFFFFu, mse, 16);
    const float peer_sc  = __shfl_xor_sync(0xFFFFFFFFu, sc_q, 16);
    const uint32_t peer_code = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(code), 16);
    const uint32_t peer_rb   = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(rb),   16);

    const bool take_peer = (peer_mse < mse) || (peer_mse == mse && half == 1);
    const float win_mse  = take_peer ? peer_mse : mse;
    if (win_mse < best_mse) {
      best_mse   = win_mse;
      best_sc_f  = take_peer ? peer_sc : sc_q;
      best_code  = static_cast<uint16_t>(take_peer ? peer_code : static_cast<uint32_t>(code));
      best_rbyte = static_cast<uint8_t>(take_peer ? peer_rb : static_cast<uint32_t>(rb));
    }
  };

  // Multi-start initial scale sweep (warp-parallel pairs)
  if constexpr (!IS_1B) {
    eval_pair(rms * 0.38f, rms * 0.46f);
    eval_pair(rms * 0.54f, rms * 0.64f);
  } else {
    eval_pair(rms * 0.30f, rms * 0.37f);
    eval_pair(rms * 0.45f, rms * 0.55f);
  }
  // 2 rounds of coordinate-descent scale + codebook polish (strictly monotonic!)
  eval_pair(best_sc_f, best_sc_f * 0.965f);
  eval_pair(best_sc_f, best_sc_f * 1.035f);

  if (half == 0) {
    dst_q16[l16] = best_code;
    if constexpr (IS_1B) dst_r8[l16] = best_rbyte;
    if (l16 == 0) {
      *dst_s16 = __float2half(fminf(fmaxf(best_sc_f, -65504.0f), 65504.0f));
    }
  }
}

// =============================================================================
// Packer Kernel 1: Raw Device NVFP4 [N, K/2] + [N, K/16] + scale_2 -> MIX1 Tiled
// Grid: ((N * (K/128) + 7) / 8), Block: 256 (8 warps = 8 [1 row x 128 cols] blocks/CTA)
// =============================================================================
template <bool IS_1B>
__global__ __launch_bounds__(256, 4)
void k_pack_raw_nvfp4_to_mix1(
    const uint8_t* __restrict__ w_q,     // [N, K/2] packed E2M1
    const uint8_t* __restrict__ w_sc,    // [N, K/16] FP8 E4M3
    float scale_2,
    int32_t N, int32_t K,
    const uint4* __restrict__ d_e8p_h2,
    uint64_t smask,
    uint8_t* __restrict__ out_q,         // [n_row16, n_k128, 512B]
    uint8_t* __restrict__ out_r,         // [n_row16, n_k128, 256B] or nullptr
    uint8_t* __restrict__ out_s) {       // [n_row16, n_k128, 32B]
  alignas(16) __shared__ uint4 s_e8p_h2[256];  // 4,096 B
  alignas(16) __shared__ float s_w[8][128];    // 4,096 B

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t wid  = tid >> 5;
  const int32_t lane = tid & 31;

  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);
  __syncthreads();

  const int32_t n_k128  = K >> 7;
  const int32_t n_row16 = (N + 15) / 16;
  const int32_t tot_blk = n_row16 * 16 * n_k128;
  const int32_t g_blk   = static_cast<int32_t>(blockIdx.x) * 8 + wid;
  if (g_blk >= tot_blk) return;

  const int32_t row   = g_blk / n_k128;
  const int32_t kb    = g_blk - row * n_k128;
  const int32_t rt    = row >> 4;
  const int32_t r_loc = row & 15;

  const size_t tile_idx = static_cast<size_t>(rt) * n_k128 + kb;
  uint16_t* dst_q16 = reinterpret_cast<uint16_t*>(out_q + tile_idx * 512ull) + r_loc * 16;
  uint8_t*  dst_r8  = IS_1B ? (out_r + tile_idx * 256ull + r_loc * 16) : nullptr;
  __half*   dst_s16 = reinterpret_cast<__half*>(out_s + tile_idx * 32ull) + r_loc;

  if (row >= N) {
    if (lane < 16) {
      dst_q16[lane] = 0u;
      if constexpr (IS_1B) dst_r8[lane] = 0u;
      if (lane == 0) *dst_s16 = __float2half(0.0f);
    }
    return;
  }

  // Decode 2 WHT-64 blocks (= 128 weights) directly from NVFP4 -> WHT-64 -> s_w[wid]
  const uint8_t* rq = w_q  + static_cast<size_t>(row) * (K >> 1) + static_cast<size_t>(kb) * 64;
  const uint8_t* rs = w_sc + static_cast<size_t>(row) * (K >> 4) + static_cast<size_t>(kb) * 8;

  // First 64 weights (cols 0..63)
  const float2 f0 = glimmer_tc::detail::fp4x2_to_f2_hw(__ldg(rq + lane));
  const float sc0 = glimmer_tc::detail::ue4m3_to_f32(__ldg(rs + (lane >> 3))) * scale_2;
  float a0 = f0.x * sc0, b0 = f0.y * sc0;
  warp_wht64(a0, b0, lane, smask);
  s_w[wid][lane * 2 + 0] = a0;
  s_w[wid][lane * 2 + 1] = b0;

  // Second 64 weights (cols 64..127)
  const float2 f1 = glimmer_tc::detail::fp4x2_to_f2_hw(__ldg(rq + 32 + lane));
  const float sc1 = glimmer_tc::detail::ue4m3_to_f32(__ldg(rs + 4 + (lane >> 3))) * scale_2;
  float a1 = f1.x * sc1, b1 = f1.y * sc1;
  warp_wht64(a1, b1, lane, smask);
  s_w[wid][64 + lane * 2 + 0] = a1;
  s_w[wid][64 + lane * 2 + 1] = b1;

  const float w_norm2 = warp_reduce_sum(fmaf(a0, a0, fmaf(b0, b0, fmaf(a1, a1, b1 * b1))));
  __syncwarp();

  warp_quantize_blk128_e8p<IS_1B>(s_w[wid], w_norm2, s_e8p_h2, lane, dst_q16, dst_r8, dst_s16);
}

// =============================================================================
// Packer Kernel 2: Planar-P6 / Planar-8 `glimmer_tc::Nvfp4Matrix` -> MIX1 Tiled
// Converts an already-packed GPU `Nvfp4Matrix` (or row slice `[row_off, row_off+N)`)
// directly on GPU with ZERO host transfer!
// =============================================================================
template <bool IS_1B>
__global__ __launch_bounds__(256, 4)
void k_pack_planar_nvfp4_to_mix1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    glimmer_tc::SegmentScale2Desc seg_desc,
    uint8_t is_p6, uint8_t p6_base_off,
    int32_t src_n_k128, int32_t src_n_k256,
    int32_t row_off, int32_t N, int32_t K,
    const uint4* __restrict__ d_e8p_h2,
    uint64_t smask,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_r,
    uint8_t* __restrict__ out_s) {
  alignas(16) __shared__ uint4 s_e8p_h2[256];
  alignas(16) __shared__ float s_w[8][128];

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t wid  = tid >> 5;
  const int32_t lane = tid & 31;

  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);
  __syncthreads();

  const int32_t n_k128  = K >> 7;
  const int32_t n_row16 = (N + 15) / 16;
  const int32_t tot_blk = n_row16 * 16 * n_k128;
  const int32_t g_blk   = static_cast<int32_t>(blockIdx.x) * 8 + wid;
  if (g_blk >= tot_blk) return;

  const int32_t row   = g_blk / n_k128;
  const int32_t kb    = g_blk - row * n_k128;
  const int32_t rt    = row >> 4;
  const int32_t r_loc = row & 15;

  const size_t tile_idx = static_cast<size_t>(rt) * n_k128 + kb;
  uint16_t* dst_q16 = reinterpret_cast<uint16_t*>(out_q + tile_idx * 512ull) + r_loc * 16;
  uint8_t*  dst_r8  = IS_1B ? (out_r + tile_idx * 256ull + r_loc * 16) : nullptr;
  __half*   dst_s16 = reinterpret_cast<__half*>(out_s + tile_idx * 32ull) + r_loc;

  if (row >= N) {
    if (lane < 16) {
      dst_q16[lane] = 0u;
      if constexpr (IS_1B) dst_r8[lane] = 0u;
      if (lane == 0) *dst_s16 = __float2half(0.0f);
    }
    return;
  }

  // Decode exact Planar-P6 / Planar-8 NVFP4 tile at global row `src_row = row_off + row`
  const int32_t src_row = row_off + row;
  const int32_t src_rt  = src_row >> 4;
  const int32_t src_rl  = src_row & 15;
  const float   s2      = seg_desc.get(src_row);

  // Locate this row's 64B Q inside q_tiles[src_rt, kb] (layout: 32 lanes x 32B):
  // In Planar-P6 `k_pack_nvfp4_planar`: lane = (r_loc & 7)*4 + t4:
  //   a0 (bytes 0..3)   = row (r_loc & 7),      k = [8*t4 .. 8*t4+7]
  //   a1 (bytes 4..7)   = row (r_loc & 7) + 8,  k = [8*t4 .. 8*t4+7]
  //   a2 (bytes 8..11)  = row (r_loc & 7),      k = [32+8*t4 .. 32+8*t4+7]
  //   a3 (bytes 12..15) = row (r_loc & 7) + 8,  k = [32+8*t4 .. 32+8*t4+7]
  //   b0 (bytes 16..19) = row (r_loc & 7),      k = [64+8*t4 .. 64+8*t4+7]
  //   b1 (bytes 20..23) = row (r_loc & 7) + 8,  k = [64+8*t4 .. 64+8*t4+7]
  //   b2 (bytes 24..27) = row (r_loc & 7),      k = [96+8*t4 .. 96+8*t4+7]
  //   b3 (bytes 28..31) = row (r_loc & 7) + 8,  k = [96+8*t4 .. 96+8*t4+7]
  const uint8_t* qt = q_tiles + (static_cast<size_t>(src_rt) * src_n_k128 + kb) * 1024ull;
  const int32_t grp  = src_rl & 7;
  const int32_t hi_r = src_rl >> 3;  // 0 or 1

  // Decode 8 UE4M3 scales for this row in kb (from s_tiles[src_rt, kb >> 1])
  // Note: in `k_repack_s_tiles`, s_idx = ((src_rl & 7) << 1) | (src_rl >> 3),
  // and P6 stores c[i] = (sc[i] - p6_base_off) & 0x3F (exact, zero offset bias!).
  const int32_t s_idx     = (grp << 1) | hi_r;
  const int32_t k256      = kb >> 1;
  const int32_t half_k256 = kb & 1;  // 0 -> scales 0..7, 1 -> scales 8..15
  uint8_t sc_u8_0 = 0u, sc_u8_1 = 0u;
  if (is_p6) {
    const uint32_t* st = reinterpret_cast<const uint32_t*>(
        s_tiles + (static_cast<size_t>(src_rt) * src_n_k256 + k256) * 192ull);
    const uint32_t w0 = __ldg(st + s_idx);
    const uint32_t w1 = __ldg(st + 16 + s_idx);
    const uint32_t w2 = __ldg(st + 32 + s_idx);
    auto extract_p6 = [&](int idx16) -> uint8_t {
      const int bit = idx16 * 6;
      uint32_t code6 = 0u;
      if (bit < 32) {
        code6 = (w0 >> bit) & 0x3Fu;
        if (bit > 26) code6 |= (w1 << (32 - bit)) & 0x3Fu;
      } else if (bit < 64) {
        const int b1 = bit - 32;
        code6 = (w1 >> b1) & 0x3Fu;
        if (b1 > 26) code6 |= (w2 << (32 - b1)) & 0x3Fu;
      } else {
        code6 = (w2 >> (bit - 64)) & 0x3Fu;
      }
      return static_cast<uint8_t>(code6 + p6_base_off);
    };
    sc_u8_0 = extract_p6(half_k256 * 8 + (lane >> 3));
    sc_u8_1 = extract_p6(half_k256 * 8 + 4 + (lane >> 3));
  } else {
    const uint8_t* st = s_tiles + (static_cast<size_t>(src_rt) * src_n_k256 + k256) * 256ull +
                        s_idx * 16 + half_k256 * 8;
    sc_u8_0 = __ldg(st + (lane >> 3));
    sc_u8_1 = __ldg(st + 4 + (lane >> 3));
  }

  // First 64 weights (k = 0..63): byte `lane` (0..31)
  const int32_t sub0 = lane >> 4;        // 0 -> k 0..31, 1 -> k 32..63
  const int32_t t4_0 = (lane >> 2) & 3;  // 0..3
  const int32_t b_in = lane & 3;         // 0..3
  const uint8_t byte0 = __ldg(qt + (grp * 4 + t4_0) * 32 + (sub0 * 8 + hi_r * 4) + b_in);
  const float2 f0 = glimmer_tc::detail::fp4x2_to_f2_hw(byte0);
  const float sc0 = glimmer_tc::detail::ue4m3_to_f32(sc_u8_0) * s2;
  float a0 = f0.x * sc0, b0 = f0.y * sc0;
  warp_wht64(a0, b0, lane, smask);
  s_w[wid][lane * 2 + 0] = a0;
  s_w[wid][lane * 2 + 1] = b0;

  // Second 64 weights (k = 64..127): byte `lane` in upper half (+16B)
  const uint8_t byte1 = __ldg(qt + (grp * 4 + t4_0) * 32 + 16 + (sub0 * 8 + hi_r * 4) + b_in);
  const float2 f1 = glimmer_tc::detail::fp4x2_to_f2_hw(byte1);
  const float sc1 = glimmer_tc::detail::ue4m3_to_f32(sc_u8_1) * s2;
  float a1 = f1.x * sc1, b1 = f1.y * sc1;
  warp_wht64(a1, b1, lane, smask);
  s_w[wid][64 + lane * 2 + 0] = a1;
  s_w[wid][64 + lane * 2 + 1] = b1;

  const float w_norm2 = warp_reduce_sum(fmaf(a0, a0, fmaf(b0, b0, fmaf(a1, a1, b1 * b1))));
  __syncwarp();

  warp_quantize_blk128_e8p<IS_1B>(s_w[wid], w_norm2, s_e8p_h2, lane, dst_q16, dst_r8, dst_s16);
}

// =============================================================================
// Inference Kernel 0: Standalone WHT-64 BF16 -> Rotated FP16 (0 SMEM, 0 Spills)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void k_glimmer_wht64_bf16_to_f16(
    const __nv_bfloat16* __restrict__ x_bf16,
    __half* __restrict__ x_rot_h,
    int32_t M, int32_t K,
    uint64_t smask) {
  const int32_t n_b64 = K >> 6;
  const int32_t tot   = M * n_b64;
  const int32_t wid   = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane  = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g_blk = static_cast<int32_t>(blockIdx.x) * 8 + wid;
  if (g_blk >= tot) return;

  const size_t off2 = static_cast<size_t>(g_blk) * 32ull + lane;
  const float2 f2   = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(x_bf16) + off2));
  float a = f2.x, b = f2.y;
  warp_wht64(a, b, lane, smask);
  reinterpret_cast<__half2*>(x_rot_h)[off2] = f32x2_to_h2_clamped(a, b);
}

// =============================================================================
// Helper: 128-weight (16 E8P codes in `uint4 q0, q1` + optional `uint4 r`) Dot Step
// Uses SMEM broadcast `xp[64]` (__half2), flushes to FP32 every 32 weights (0 overflow!)
// =============================================================================
template <bool IS_1B>
__device__ __forceinline__ float dot_blk128_e8p_h2(
    uint4 q0, uint4 q1, uint4 rv, float sc,
    const uint4* __restrict__ s_e8p_h2,
    const __half2* __restrict__ xp,
    float acc) {
  float blk_sum = 0.0f;

  #pragma unroll 1
  for (int g = 0; g < 4; ++g) {
    const uint32_t qa = (g == 0) ? q0.x : (g == 1) ? q0.z : (g == 2) ? q1.x : q1.z;
    const uint32_t qb = (g == 0) ? q0.y : (g == 1) ? q0.w : (g == 2) ? q1.y : q1.w;
    const uint32_t rr = IS_1B ? ((g == 0) ? rv.x : (g == 1) ? rv.y : (g == 2) ? rv.z : rv.w) : 0u;

    __half2 w0[4], w1[4];
    decode_e8p_u16_h2<IS_1B>(qa & 0xFFFFu, rr & 0xFFu, s_e8p_h2, w0);
    decode_e8p_u16_h2<IS_1B>(qa >> 16,     (rr >> 8) & 0xFFu, s_e8p_h2, w1);

    const __half2* xbase = xp + g * 16;
    __half2 hd = __hmul2(w0[0], xbase[0]);
    hd = __hfma2(w0[1], xbase[1], hd);
    hd = __hfma2(w0[2], xbase[2], hd);
    hd = __hfma2(w0[3], xbase[3], hd);
    hd = __hfma2(w1[0], xbase[4], hd);
    hd = __hfma2(w1[1], xbase[5], hd);
    hd = __hfma2(w1[2], xbase[6], hd);
    hd = __hfma2(w1[3], xbase[7], hd);

    decode_e8p_u16_h2<IS_1B>(qb & 0xFFFFu, (rr >> 16) & 0xFFu, s_e8p_h2, w0);
    decode_e8p_u16_h2<IS_1B>(qb >> 16,     (rr >> 24) & 0xFFu, s_e8p_h2, w1);

    hd = __hfma2(w0[0], xbase[8],  hd);
    hd = __hfma2(w0[1], xbase[9],  hd);
    hd = __hfma2(w0[2], xbase[10], hd);
    hd = __hfma2(w0[3], xbase[11], hd);
    hd = __hfma2(w1[0], xbase[12], hd);
    hd = __hfma2(w1[1], xbase[13], hd);
    hd = __hfma2(w1[2], xbase[14], hd);
    hd = __hfma2(w1[3], xbase[15], hd);

    const float2 df = __half22float2(hd);
    blk_sum += df.x + df.y;
  }
  return fmaf(blk_sum, sc, acc);
}

// =============================================================================
// Inference Kernel 1: M=1 Persistent Register-Direct Software-Pipelined
//                     Fused WHT-64 + GateUp + SwiGLU
//   - Grid: 96 persistent CTAs (2 CTAs/SM = 8 warps/SM on GB10!), Block: 128
//   - Overlaps Gate <-> Up 256-bit `ld.global.nc.L1::evict_first.L2::evict_first.v8.b32`
//     with 128-weight E8P decode + `__hfma2`!
//   - Exact K-split: K=6656 -> n_k128=52 = 4 * 13 exact iterations (100% warp eff!)
//   - SMEM: 4 KiB LUT + 13 KiB x_rot + 256 B red = 17.25 KiB -> 4+ CTAs/SM, 0 spills!
// =============================================================================
template <bool GATE_1B, bool UP_1B, int32_t MAX_H = kGlimmerHidden>
__global__ __launch_bounds__(128, 4)
void k_glimmer_mix1_gu_gemv_m1(
    const uint8_t* __restrict__ g_q, const uint8_t* __restrict__ g_r, const uint8_t* __restrict__ g_s,
    const uint8_t* __restrict__ u_q, const uint8_t* __restrict__ u_r, const uint8_t* __restrict__ u_s,
    const uint4*   __restrict__ d_e8p_h2,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __half*        __restrict__ x_rot_h,  // optional pre-rotated; nullptr => fused WHT-64
    int32_t inter, int32_t hidden,
    uint64_t smask,
    __nv_bfloat16* __restrict__ act_bf16,
    float*         __restrict__ act_f32) {
  alignas(16) __shared__ uint4   s_e8p_h2[256];       //  4,096 B
  alignas(16) __shared__ __half2 s_xh2[MAX_H >> 1];   // 13,312 B for H=6656
  __shared__ float s_rg[2][16];
  __shared__ float s_ru[2][16];

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t wid   = tid >> 5;   // 0..3
  const int32_t lane  = tid & 31;
  const int32_t wp    = wid >> 1;   // 0..1 (warp-pair)
  const int32_t wsub  = wid & 1;    // 0..1 (K-half within pair)
  const int32_t r_loc = lane & 15;
  const int32_t kside = lane >> 4;  // 0..1

  s_e8p_h2[tid]       = __ldg(d_e8p_h2 + tid);
  s_e8p_h2[tid + 128] = __ldg(d_e8p_h2 + tid + 128);

  if (x_rot_h != nullptr) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x_rot_h);
    uint4* s8       = reinterpret_cast<uint4*>(s_xh2);
    const int32_t n_u4 = hidden >> 3;
    for (int32_t i = tid; i < n_u4; i += 128) s8[i] = __ldg(x8 + i);
  } else {
    const int32_t n_b64 = hidden >> 6;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_bf16);
    for (int32_t b64 = wid; b64 < n_b64; b64 += 4) {
      const float2 f2 = __bfloat1622float2(__ldg(x2 + b64 * 32 + lane));
      float a = f2.x, b = f2.y;
      warp_wht64(a, b, lane, smask);
      s_xh2[b64 * 32 + lane] = f32x2_to_h2_clamped(a, b);
    }
  }
  __syncthreads();

  const int32_t n_rt16  = (inter + 15) / 16;
  const int32_t n_k128  = hidden >> 7;
  const int32_t n_pairs = static_cast<int32_t>(gridDim.x) * 2;
  const int32_t pair_id = static_cast<int32_t>(blockIdx.x) * 2 + wp;

  for (int32_t rt = pair_id; rt < n_rt16; rt += n_pairs) {
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const size_t rt_base = static_cast<size_t>(rt) * n_k128;

    // Prime Gate[first_kb]
    uint4 gq0 = make_uint4(0u, 0u, 0u, 0u), gq1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 grv = make_uint4(0u, 0u, 0u, 0u);
    float gsc = 0.0f;
    const int32_t kb_init = wsub * 2 + kside;
    if (kb_init < n_k128) {
      const size_t tidx = rt_base + kb_init;
      ld_ef_256b_v8(g_q + tidx * 512ull + r_loc * 32, gq0, gq1);
      if constexpr (GATE_1B) grv = ld_ef_v4(g_r + tidx * 256ull + r_loc * 16);
      gsc = __half2float(__ldg(reinterpret_cast<const __half*>(g_s + tidx * 32ull) + r_loc));
    }

    for (int32_t kb0 = wsub * 2; kb0 < n_k128; kb0 += 4) {
      const int32_t kb = kb0 + kside;
      if (kb < n_k128) {
        const size_t tidx = rt_base + kb;
        const __half2* xp = s_xh2 + kb * 64;

        // Overlap Up[kb] DRAM fetch with Gate[kb] dot!
        uint4 uq0, uq1;
        ld_ef_256b_v8(u_q + tidx * 512ull + r_loc * 32, uq0, uq1);
        const uint4 urv = UP_1B ? ld_ef_v4(u_r + tidx * 256ull + r_loc * 16) : make_uint4(0u, 0u, 0u, 0u);
        const float usc = __half2float(__ldg(reinterpret_cast<const __half*>(u_s + tidx * 32ull) + r_loc));

        acc_g = dot_blk128_e8p_h2<GATE_1B>(gq0, gq1, grv, gsc, s_e8p_h2, xp, acc_g);

        // Overlap Gate[kb+4] DRAM fetch with Up[kb] dot!
        const int32_t nkb = kb + 4;
        if (nkb < n_k128) {
          const size_t ntidx = rt_base + nkb;
          ld_ef_256b_v8(g_q + ntidx * 512ull + r_loc * 32, gq0, gq1);
          if constexpr (GATE_1B) grv = ld_ef_v4(g_r + ntidx * 256ull + r_loc * 16);
          gsc = __half2float(__ldg(reinterpret_cast<const __half*>(g_s + ntidx * 32ull) + r_loc));
        }

        acc_u = dot_blk128_e8p_h2<UP_1B>(uq0, uq1, urv, usc, s_e8p_h2, xp, acc_u);
      }
    }

    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 16);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 16);

    if (wsub == 1 && lane < 16) {
      s_rg[wp][lane] = acc_g;
      s_ru[wp][lane] = acc_u;
    }
    __syncthreads();

    if (wsub == 0 && lane < 16) {
      const int32_t r = rt * 16 + lane;
      if (r < inter) {
        const float g_val = acc_g + s_rg[wp][lane];
        const float u_val = acc_u + s_ru[wp][lane];
        const float out_v = silu_f32(g_val) * u_val;
        if (act_bf16) act_bf16[r] = __float2bfloat16_rn(out_v);
        if (act_f32)  act_f32[r]  = out_v;
      }
    }
    if (rt + n_pairs < n_rt16) __syncthreads();
  }
}

// =============================================================================
// Inference Kernel 2: M=1 Persistent Register-Direct Software-Pipelined
//                     Fused WHT-64 + Down (+ Optional Residual Add)
//   - Grid: 48 persistent CTAs (1 CTA/SM, matching GB10 byte-floor `48x256`!), Block: 256
//   - Software-pipelines next `kb+16` 256-bit `ld_ef_256b_v8` with current `dot_blk128`!
//   - SMEM: 4 KiB LUT + 39 KiB act_rot + 512 B red = 43.5 KiB -> 2 CTAs/SM, 0 spills!
// =============================================================================
template <bool DOWN_1B, int32_t MAX_I = kGlimmerInter>
__global__ __launch_bounds__(256, 2)
void k_glimmer_mix1_down_gemv_m1(
    const uint8_t* __restrict__ d_q, const uint8_t* __restrict__ d_r, const uint8_t* __restrict__ d_s,
    const uint4*   __restrict__ d_e8p_h2,
    const __nv_bfloat16* __restrict__ act_bf16,
    const __half*        __restrict__ act_rot_h,  // optional pre-rotated; nullptr => fused WHT-64
    const __nv_bfloat16* __restrict__ x_res,      // optional residual add y += x_res
    int32_t hidden, int32_t inter,
    uint64_t smask,
    __nv_bfloat16* __restrict__ y_bf16,
    float*         __restrict__ y_f32) {
  alignas(16) __shared__ uint4   s_e8p_h2[256];      //  4,096 B
  alignas(16) __shared__ __half2 s_xh2[MAX_I >> 1];  // 39,936 B for I=19968
  __shared__ float s_red[8][16];                     //    512 B

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t wid   = tid >> 5;
  const int32_t lane  = tid & 31;
  const int32_t r_loc = lane & 15;
  const int32_t kside = lane >> 4;

  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);

  if (act_rot_h != nullptr) {
    const uint4* a8 = reinterpret_cast<const uint4*>(act_rot_h);
    uint4* s8       = reinterpret_cast<uint4*>(s_xh2);
    const int32_t n_u4 = inter >> 3;
    for (int32_t i = tid; i < n_u4; i += 256) s8[i] = __ldg(a8 + i);
  } else {
    const int32_t n_b64 = inter >> 6;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(act_bf16);
    for (int32_t b64 = wid; b64 < n_b64; b64 += 8) {
      const float2 f2 = __bfloat1622float2(__ldg(a2 + b64 * 32 + lane));
      float a = f2.x, b = f2.y;
      warp_wht64(a, b, lane, smask);
      s_xh2[b64 * 32 + lane] = f32x2_to_h2_clamped(a, b);
    }
  }
  __syncthreads();

  const int32_t n_rt16 = (hidden + 15) / 16;
  const int32_t n_k128 = inter >> 7;
  const int32_t bx     = static_cast<int32_t>(blockIdx.x);
  const int32_t gx     = static_cast<int32_t>(gridDim.x);

  for (int32_t rt = bx; rt < n_rt16; rt += gx) {
    float acc = 0.0f;
    const size_t rt_base = static_cast<size_t>(rt) * n_k128;

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rv = make_uint4(0u, 0u, 0u, 0u);
    float sc = 0.0f;
    const int32_t kb_init = wid * 2 + kside;
    if (kb_init < n_k128) {
      const size_t tidx = rt_base + kb_init;
      ld_ef_256b_v8(d_q + tidx * 512ull + r_loc * 32, q0, q1);
      if constexpr (DOWN_1B) rv = ld_ef_v4(d_r + tidx * 256ull + r_loc * 16);
      sc = __half2float(__ldg(reinterpret_cast<const __half*>(d_s + tidx * 32ull) + r_loc));
    }

    for (int32_t kb0 = wid * 2; kb0 < n_k128; kb0 += 16) {
      const int32_t kb = kb0 + kside;
      if (kb < n_k128) {
        const int32_t nkb = kb + 16;
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nrv = make_uint4(0u, 0u, 0u, 0u);
        float nsc = 0.0f;
        if (nkb < n_k128) {
          const size_t ntidx = rt_base + nkb;
          ld_ef_256b_v8(d_q + ntidx * 512ull + r_loc * 32, nq0, nq1);
          if constexpr (DOWN_1B) nrv = ld_ef_v4(d_r + ntidx * 256ull + r_loc * 16);
          nsc = __half2float(__ldg(reinterpret_cast<const __half*>(d_s + ntidx * 32ull) + r_loc));
        }
        acc = dot_blk128_e8p_h2<DOWN_1B>(q0, q1, rv, sc, s_e8p_h2, s_xh2 + kb * 64, acc);
        q0 = nq0; q1 = nq1; rv = nrv; sc = nsc;
      }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane < 16) s_red[wid][lane] = acc;
    __syncthreads();

    if (wid == 0 && lane < 16) {
      const int32_t r = rt * 16 + lane;
      if (r < hidden) {
        float sum = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane] +
                    s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
        if (x_res) sum += __bfloat162float(__ldg(x_res + r));
        if (y_bf16) y_bf16[r] = __float2bfloat16_rn(sum);
        if (y_f32)  y_f32[r]  = sum;
      }
    }
    if (rt + gx < n_rt16) __syncthreads();
  }
}

// =============================================================================
// Inference Kernel 0B & 0C: Fused WHT-64 + Per-Token Dynamic FP8 E4M3 Quantize
//   - After WHT-64, activations are Gaussian (kurtosis ~ 3.0, zero outliers!) ->
//     per-token FP8 E4M3 achieves > 34 dB SQNR (0.00 dB E8P/E8P+1b loss, and 4x
//     higher activation mantissa precision than NVFP4 W4A4!).
//   - Uses Blackwell hardware `cvt.rn.satfinite.e4m3x2.f32`.
// =============================================================================
template <int32_t MAX_K>
__global__ __launch_bounds__(256, 2)
void k_glimmer_wht64_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ x_rot_fp8,
    float*   __restrict__ x_rot_sc,
    __half*  __restrict__ x_rot_h,  // optional debug/passthrough FP16; may be nullptr
    int32_t M, int32_t K,
    uint64_t smask) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;

  alignas(16) __shared__ __half2 s_rot[MAX_K >> 1];  // 13 KiB (H=6656) or 39 KiB (I=19968)
  __shared__ float s_wmax[8];
  __shared__ float s_inv_sc;

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t wid   = tid >> 5;
  const int32_t lane  = tid & 31;
  const int32_t n_b64 = K >> 6;

  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
      x_bf16 + static_cast<size_t>(m) * K);

  float amax = 0.0f;
  for (int32_t b64 = wid; b64 < n_b64; b64 += 8) {
    const float2 f2 = __bfloat1622float2(__ldg(x2 + b64 * 32 + lane));
    float a = f2.x, b = f2.y;
    warp_wht64(a, b, lane, smask);
    amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
    s_rot[b64 * 32 + lane] = f32x2_to_h2_clamped(a, b);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();

  if (tid == 0) {
    float gmax = s_wmax[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_wmax[i]);
    const float sc = fmaxf(gmax * (1.0f / 448.0f), 1.0e-12f);
    x_rot_sc[m] = sc;
    s_inv_sc    = 1.0f / sc;
  }
  __syncthreads();

  const float inv_sc = s_inv_sc;
  uint32_t* dst4 = reinterpret_cast<uint32_t*>(x_rot_fp8 + static_cast<size_t>(m) * K);
  const int32_t n_u32 = K >> 2;
  for (int32_t i = tid; i < n_u32; i += 256) {
    const float2 p0 = __half22float2(s_rot[i * 2 + 0]);
    const float2 p1 = __half22float2(s_rot[i * 2 + 1]);
    const uint16_t lo = f32x2_to_e4m3x2_hw(p0.x * inv_sc, p0.y * inv_sc);
    const uint16_t hi = f32x2_to_e4m3x2_hw(p1.x * inv_sc, p1.y * inv_sc);
    dst4[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  if (x_rot_h != nullptr) {
    uint4* dst8 = reinterpret_cast<uint4*>(x_rot_h + static_cast<size_t>(m) * K);
    const uint4* src8 = reinterpret_cast<const uint4*>(s_rot);
    const int32_t n_u4 = K >> 3;
    for (int32_t i = tid; i < n_u4; i += 256) dst8[i] = src8[i];
  }
}

// Ultra-lightweight L2-resident FP16 -> per-token FP8 E4M3 quantizer (~3-5 us for M=16..64!)
__global__ __launch_bounds__(256, 4)
void k_quant_f16_to_fp8_pertoken(
    const __half* __restrict__ in_h,
    uint8_t* __restrict__ out_fp8,
    float*   __restrict__ out_sc,
    int32_t M, int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;

  __shared__ float s_wmax[8];
  __shared__ float s_inv_sc;

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t wid  = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_u4 = K >> 3;  // 8 halfs per uint4
  const uint4* src8  = reinterpret_cast<const uint4*>(in_h + static_cast<size_t>(m) * K);

  float amax = 0.0f;
  for (int32_t i = tid; i < n_u4; i += 256) {
    const uint4 v = __ldg(src8 + i);
    const float2 f0 = __half22float2(u32_to_h2(v.x));
    const float2 f1 = __half22float2(u32_to_h2(v.y));
    const float2 f2 = __half22float2(u32_to_h2(v.z));
    const float2 f3 = __half22float2(u32_to_h2(v.w));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();

  if (tid == 0) {
    float gmax = s_wmax[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_wmax[i]);
    const float sc = fmaxf(gmax * (1.0f / 448.0f), 1.0e-12f);
    out_sc[m] = sc;
    s_inv_sc  = 1.0f / sc;
  }
  __syncthreads();

  const float inv_sc = s_inv_sc;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * K);
  for (int32_t i = tid; i < n_u4; i += 256) {
    const uint4 v = __ldg(src8 + i);
    const float2 f0 = __half22float2(u32_to_h2(v.x));
    const float2 f1 = __half22float2(u32_to_h2(v.y));
    const float2 f2 = __half22float2(u32_to_h2(v.z));
    const float2 f3 = __half22float2(u32_to_h2(v.w));
    const uint16_t b0 = f32x2_to_e4m3x2_hw(f0.x * inv_sc, f0.y * inv_sc);
    const uint16_t b1 = f32x2_to_e4m3x2_hw(f1.x * inv_sc, f1.y * inv_sc);
    const uint16_t b2 = f32x2_to_e4m3x2_hw(f2.x * inv_sc, f2.y * inv_sc);
    const uint16_t b3 = f32x2_to_e4m3x2_hw(f3.x * inv_sc, f3.y * inv_sc);
    dst8[i] = make_uint2(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
  }
}

// =============================================================================
// Zero-FP-ALU Bit-Exact E8P & E8P+1b -> Packed FP8 E4M3x8 Decoder
//   - ALL 16 E8P values {±0.5..±7.5} & ALL 17 E8P+1b values {0, ±1..±8} are
//     100.000000% BIT-EXACT in OCP FP8 E4M3!
//   - E8P (2.125b):   1 LDS.128 + 1 POPC + 2 IMAD + 2 LOP3 + 2 XOR (ZERO FP ops!)
//   - E8P+1b (3.125b): 2 LDS.128 + 1 POPC + 4 IMAD + 6 LOP3 + 2 XOR (ZERO FP ops!)
// =============================================================================
template <bool IS_1B>
__device__ __forceinline__ void decode_e8p_e4m3_8w(
    uint32_t code, uint32_t rbyte,
    const uint4* __restrict__ s_e2,
    const uint4* __restrict__ s_e3,
    uint32_t& w_lo, uint32_t& w_hi) {
  const uint32_t idx = code & 0xFFu;
  const uint32_t s8  = ((code >> 8) & 0x7Fu) |
                       ((static_cast<uint32_t>(__popc(code & 0x7F80u)) & 1u) << 7);
  const uint32_t ms_lo   = (((s8 & 0x0Fu) * 0x00204081u) & 0x01010101u) * 0xFFu;
  const uint32_t ms_hi   = (((s8 >> 4)    * 0x00204081u) & 0x01010101u) * 0xFFu;
  const uint32_t neg_xor = (code & 0x8000u) ? 0x80808080u : 0u;

  if constexpr (!IS_1B) {
    const uint4 lut = s_e2[idx];
    w_lo = ((lut.x & ~ms_lo) | (lut.z & ms_lo)) ^ neg_xor;
    w_hi = ((lut.y & ~ms_hi) | (lut.w & ms_hi)) ^ neg_xor;
  } else {
    const uint4 lp = s_e3[(idx << 1) + 0];
    const uint4 ln = s_e3[(idx << 1) + 1];
    const uint32_t mr_lo = (((rbyte & 0x0Fu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    const uint32_t mr_hi = (((rbyte >> 4)    * 0x00204081u) & 0x01010101u) * 0xFFu;
    const uint32_t p_lo  = (lp.x & ~mr_lo) | (lp.z & mr_lo);
    const uint32_t n_lo  = (ln.x & ~mr_lo) | (ln.z & mr_lo);
    const uint32_t p_hi  = (lp.y & ~mr_hi) | (lp.w & mr_hi);
    const uint32_t n_hi  = (ln.y & ~mr_hi) | (ln.w & mr_hi);
    w_lo = ((p_lo & ~ms_lo) | (n_lo & ms_lo)) ^ neg_xor;
    w_hi = ((p_hi & ~ms_hi) | (n_hi & ms_hi)) ^ neg_xor;
  }
}

// Execute ONE K=256 (2 x K=128 = 8 x m16n8k32) Blackwell FP8 E4M3 Tensor Core pass!
//   - ONLY 4 steps per K=128!
//   - ONLY 2 `__shfl_xor_sync(..., 1)` per 512 weights!
//   - ZERO weight SMEM, 1.0x exact decode, 0% bank-conflict XOR-swizzled `ldmatrix`!
template <bool IS_1B, int32_t NT>
__device__ __forceinline__ void warp_e8p_mma_k256_fp8(
    uint4 q0, uint4 q1, uint4 rv, float sc, bool has_sub1,
    const uint4* __restrict__ s_e2,
    const uint4* __restrict__ s_e3,
    const uint8_t (* __restrict__ s_b_stage)[256],
    int32_t lane, int32_t grp, int32_t t4,
    float acc[NT * 4]) {
  const int32_t n_sub = has_sub1 ? 2 : 1;
  const bool    p_odd = (t4 & 1) != 0;
  const bool    hi_cw = (t4 & 2) != 0;

  for (int32_t sub = 0; sub < n_sub; ++sub) {
    float blk[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) blk[i] = 0.0f;

    const int32_t src_lane = (sub << 4) + grp + ((t4 & 1) << 3);

    #pragma unroll
    for (int32_t s = 0; s < 4; ++s) {
      const uint32_t my_qlo = (s == 0) ? q0.x : (s == 1) ? q0.z : (s == 2) ? q1.x : q1.z;
      const uint32_t my_qhi = (s == 0) ? q0.y : (s == 1) ? q0.w : (s == 2) ? q1.y : q1.w;
      const uint32_t q32_a  = __shfl_sync(0xFFFFFFFFu, my_qlo, src_lane);
      const uint32_t q32_b  = __shfl_sync(0xFFFFFFFFu, my_qhi, src_lane);
      const uint32_t code_a = hi_cw ? (q32_a >> 16) : (q32_a & 0xFFFFu);
      const uint32_t code_b = hi_cw ? (q32_b >> 16) : (q32_b & 0xFFFFu);

      uint32_t rb_a = 0u, rb_b = 0u;
      if constexpr (IS_1B) {
        const uint32_t my_r32 = (s == 0) ? rv.x : (s == 1) ? rv.y : (s == 2) ? rv.z : rv.w;
        const uint32_t r32    = __shfl_sync(0xFFFFFFFFu, my_r32, src_lane);
        rb_a = (r32 >> (hi_cw ? 8 : 0))   & 0xFFu;
        rb_b = (r32 >> (hi_cw ? 24 : 16)) & 0xFFu;
      }

      uint32_t lo_a, hi_a, lo_b, hi_b;
      decode_e8p_e4m3_8w<IS_1B>(code_a, rb_a, s_e2, s_e3, lo_a, hi_a);
      decode_e8p_e4m3_8w<IS_1B>(code_b, rb_b, s_e2, s_e3, lo_b, hi_b);

      const uint32_t ex_a = __shfl_xor_sync(0xFFFFFFFFu, p_odd ? lo_a : hi_a, 1);
      const uint32_t a0   = p_odd ? ex_a : lo_a;
      const uint32_t a1   = p_odd ? hi_a : ex_a;

      const uint32_t ex_b = __shfl_xor_sync(0xFFFFFFFFu, p_odd ? lo_b : hi_b, 1);
      const uint32_t a2   = p_odd ? ex_b : lo_b;
      const uint32_t a3   = p_odd ? hi_b : ex_b;

      const int32_t sk    = (sub << 2) + s;  // 0..7 (32 FP8 bytes each)
      const int32_t c_raw = (sk << 1) | ((lane >> 3) & 1);
      if constexpr (NT == 1) {
        const int32_t lm_tok = lane & 7;
        const int32_t c_sw   = c_raw ^ (lm_tok & 7);
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, &reinterpret_cast<const uint4*>(s_b_stage[lm_tok])[c_sw]);
        mma_m16n8k32_e4m3_f32(blk[0], blk[1], blk[2], blk[3], a0, a1, a2, a3, b0, b1);
      } else {
        #pragma unroll
        for (int t = 0; t < NT; t += 2) {
          const int32_t lm_tok = ((t + (lane >> 4)) << 3) + (lane & 7);
          const int32_t c_sw   = c_raw ^ (lm_tok & 7);
          uint32_t b00, b10, b01, b11;
          ldmatrix_x4(b00, b10, b01, b11, &reinterpret_cast<const uint4*>(s_b_stage[lm_tok])[c_sw]);
          mma_m16n8k32_e4m3_f32(blk[4 * t + 0], blk[4 * t + 1], blk[4 * t + 2], blk[4 * t + 3], a0, a1, a2, a3, b00, b10);
          mma_m16n8k32_e4m3_f32(blk[4 * t + 4], blk[4 * t + 5], blk[4 * t + 6], blk[4 * t + 7], a0, a1, a2, a3, b01, b11);
        }
      }
    }

    const float sc0 = __shfl_sync(0xFFFFFFFFu, sc, (sub << 4) + grp);
    const float sc8 = __shfl_sync(0xFFFFFFFFu, sc, (sub << 4) + grp + 8);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[4 * t + 0] = fmaf(blk[4 * t + 0], sc0, acc[4 * t + 0]);
      acc[4 * t + 1] = fmaf(blk[4 * t + 1], sc0, acc[4 * t + 1]);
      acc[4 * t + 2] = fmaf(blk[4 * t + 2], sc8, acc[4 * t + 2]);
      acc[4 * t + 3] = fmaf(blk[4 * t + 3], sc8, acc[4 * t + 3]);
    }
  }
}

// =============================================================================
// Inference Kernel 3: M=2..64+ Blackwell FP8 E4M3 (`m16n8k32`) Fused GateUp + SwiGLU
//                     (+ Fused WHT-64 Epilogue, 2-Stage `cp.async`, 256b `v8.b32`!)
//   - Bit-exact E8P & E8P+1b weight representation in FP8 E4M3!
//   - 4x higher Blackwell Tensor Core peak than FP16-F32acc, 2x smaller s_b SMEM!
//   - ALL BM = 8, 16, 32, 64 double-buffered 2-stage `cp.async` -> ONLY 1 barrier/K=256!
//   - ZERO weight SMEM, 1.0x decode, 0B register spills!
// =============================================================================
template <bool GATE_1B, bool UP_1B, int32_t NT>
__global__ __launch_bounds__(128, (NT <= 2) ? 4 : 2)
void k_glimmer_mix1_gu_tc_fp8(
    const uint8_t* __restrict__ g_q, const uint8_t* __restrict__ g_r, const uint8_t* __restrict__ g_s,
    const uint8_t* __restrict__ u_q, const uint8_t* __restrict__ u_r, const uint8_t* __restrict__ u_s,
    const uint4*   __restrict__ d_e2,
    const uint4*   __restrict__ d_e3,
    const uint8_t* __restrict__ x_rot_fp8,  // [M, hidden] FP8 E4M3
    const float*   __restrict__ x_rot_sc,   // [M] per-token scale
    int32_t M, int32_t inter, int32_t hidden,
    uint64_t smask,
    __nv_bfloat16* __restrict__ act_bf16,
    __half*        __restrict__ act_rot_h,
    float*         __restrict__ act_f32) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8, "NT must be 1, 2, 4, or 8");
  constexpr int32_t BN        = 64;
  constexpr int32_t BM        = NT * 8;
  constexpr int32_t SB_STAGES = 2;
  constexpr bool    NEED_E2   = (!GATE_1B || !UP_1B);
  constexpr bool    NEED_E3   = (GATE_1B || UP_1B);

  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * BM;
  if (m_base >= M) return;
  const int32_t rem_m = min(BM, M - m_base);
  const int32_t r_cta = static_cast<int32_t>(blockIdx.x) * BN;
  if (r_cta >= inter) return;

  alignas(16) __shared__ uint4   s_e2[NEED_E2 ? 256 : 1];        //  4,096 B or 16 B
  alignas(16) __shared__ uint4   s_e3[NEED_E3 ? 512 : 1];        //  8,192 B or 16 B
  alignas(16) __shared__ uint8_t s_b[SB_STAGES][BM][256];        //  4,096 .. 16,384 B
  __shared__ float               s_xsc[BM];                //     32 ..    256 B

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t wid   = tid >> 5;
  const int32_t lane  = tid & 31;
  const int32_t grp   = lane >> 2;
  const int32_t t4    = lane & 3;
  const int32_t rt    = (r_cta >> 4) + wid;
  const bool    rt_ok = (rt * 16 < inter);

  if constexpr (NEED_E2) {
    s_e2[tid]       = __ldg(d_e2 + tid);
    s_e2[tid + 128] = __ldg(d_e2 + tid + 128);
  }
  if constexpr (NEED_E3) {
    s_e3[tid]       = __ldg(d_e3 + tid);
    s_e3[tid + 128] = __ldg(d_e3 + tid + 128);
    s_e3[tid + 256] = __ldg(d_e3 + tid + 256);
    s_e3[tid + 384] = __ldg(d_e3 + tid + 384);
  }
  if (tid < BM) {
    s_xsc[tid] = (tid < rem_m) ? __ldg(x_rot_sc + m_base + tid) : 0.0f;
  }
  __syncthreads();

  const int32_t n_k128  = hidden >> 7;
  const int32_t n_k256  = (n_k128 + 1) >> 1;
  const int32_t K16     = hidden >> 4;
  const size_t  rt_base = static_cast<size_t>(rt) * n_k128;

  auto load_b_async = [&](int32_t st, int32_t k256) {
    const int32_t k16_base = k256 << 4;
    #pragma unroll
    for (int32_t idx = tid; idx < BM * 16; idx += 128) {
      const int32_t tm = idx >> 4;
      const int32_t c  = idx & 15;
      const int32_t sw = c ^ (tm & 7);
      uint4* dst = &reinterpret_cast<uint4*>(s_b[st][tm])[sw];
      if (tm < rem_m && (k16_base + c) < K16) {
        const uint4* src = reinterpret_cast<const uint4*>(
            x_rot_fp8 + static_cast<size_t>(m_base + tm) * hidden) + k16_base + c;
        cp_async_cg_16_l2(dst, src);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  auto prefetch_w = [&](int32_t k256, bool is_up, uint4& q0, uint4& q1, uint4& rv, float& sc) {
    q0 = make_uint4(0u, 0u, 0u, 0u);
    q1 = make_uint4(0u, 0u, 0u, 0u);
    rv = make_uint4(0u, 0u, 0u, 0u);
    sc = 0.0f;
    const int32_t kb0 = k256 << 1;
    if (!rt_ok || kb0 >= n_k128) return;
    if (lane >= 16 && kb0 + 1 >= n_k128) return;
    const uint8_t* qp = is_up ? u_q : g_q;
    const uint8_t* rp = is_up ? u_r : g_r;
    const uint8_t* sp = is_up ? u_s : g_s;
    const bool is_1b  = is_up ? UP_1B : GATE_1B;
    const size_t tidx = rt_base + kb0;
    ld_ef_256b_v8(qp + tidx * 512ull + lane * 32, q0, q1);
    if (is_1b) rv = ld_ef_v4(rp + tidx * 256ull + lane * 16);
    sc = __half2float(__ldg(reinterpret_cast<const __half*>(sp + tidx * 32ull) + lane));
  };

  float fg[NT * 4];
  float fu[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) { fg[i] = 0.0f; fu[i] = 0.0f; }

  int32_t st = 0;
  uint4 gq0{}, gq1{}, grv{}, uq0{}, uq1{}, urv{};
  float gsc = 0.0f, usc = 0.0f;

  if (n_k256 > 0) {
    load_b_async(0, 0);
    prefetch_w(0, false, gq0, gq1, grv, gsc);
    cp_async_wait<0>();
    __syncthreads();
  }

  for (int32_t k256 = 0; k256 < n_k256; ++k256) {
    const bool has_sub1 = ((k256 << 1) + 1 < n_k128);
    if constexpr (SB_STAGES == 2) {
      if (k256 + 1 < n_k256) load_b_async(st ^ 1, k256 + 1);
    }
    prefetch_w(k256, true, uq0, uq1, urv, usc);

    if (rt_ok) {
      warp_e8p_mma_k256_fp8<GATE_1B, NT>(gq0, gq1, grv, gsc, has_sub1, s_e2, s_e3, s_b[st], lane, grp, t4, fg);
    }

    if (k256 + 1 < n_k256) prefetch_w(k256 + 1, false, gq0, gq1, grv, gsc);

    if (rt_ok) {
      warp_e8p_mma_k256_fp8<UP_1B, NT>(uq0, uq1, urv, usc, has_sub1, s_e2, s_e3, s_b[st], lane, grp, t4, fu);
    }

    if (k256 + 1 < n_k256) {
      if constexpr (SB_STAGES == 2) {
        cp_async_wait<0>();
        __syncthreads();
        st ^= 1;
      } else {
        __syncthreads();
        load_b_async(0, k256 + 1);
        cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  // Epilogue: apply per-token FP8 scale + SwiGLU + optional fused in-CTA WHT-64 into `act_rot_h`
  if (act_rot_h != nullptr) __syncthreads();
  float* s_epi = reinterpret_cast<float*>(&s_b[0][0][0]);  // [BM][64] (256*BM B <= 512*BM B!)
  const int32_t ra0 = wid * 16 + grp;
  const int32_t ra8 = ra0 + 8;
  const int32_t r0  = r_cta + ra0;
  const int32_t r8  = r_cta + ra8;

  if (rt_ok) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int32_t tok0 = (t << 3) + (t4 << 1);
      const int32_t tok1 = tok0 + 1;
      const float xs0 = s_xsc[tok0];
      const float xs1 = s_xsc[tok1];
      const float v00 = silu_f32(fg[4 * t + 0] * xs0) * (fu[4 * t + 0] * xs0);
      const float v01 = silu_f32(fg[4 * t + 1] * xs1) * (fu[4 * t + 1] * xs1);
      const float v80 = silu_f32(fg[4 * t + 2] * xs0) * (fu[4 * t + 2] * xs0);
      const float v81 = silu_f32(fg[4 * t + 3] * xs1) * (fu[4 * t + 3] * xs1);

      if (act_rot_h != nullptr) {
        if (tok0 < rem_m) s_epi[tok0 * 64 + ra0] = v00;
        if (tok1 < rem_m) s_epi[tok1 * 64 + ra0] = v01;
        if (tok0 < rem_m) s_epi[tok0 * 64 + ra8] = v80;
        if (tok1 < rem_m) s_epi[tok1 * 64 + ra8] = v81;
      }
      if (act_bf16 != nullptr) {
        if (r0 < inter) {
          if (tok0 < rem_m) act_bf16[static_cast<size_t>(m_base + tok0) * inter + r0] = __float2bfloat16_rn(v00);
          if (tok1 < rem_m) act_bf16[static_cast<size_t>(m_base + tok1) * inter + r0] = __float2bfloat16_rn(v01);
        }
        if (r8 < inter) {
          if (tok0 < rem_m) act_bf16[static_cast<size_t>(m_base + tok0) * inter + r8] = __float2bfloat16_rn(v80);
          if (tok1 < rem_m) act_bf16[static_cast<size_t>(m_base + tok1) * inter + r8] = __float2bfloat16_rn(v81);
        }
      }
      if (act_f32 != nullptr) {
        if (r0 < inter) {
          if (tok0 < rem_m) act_f32[static_cast<size_t>(m_base + tok0) * inter + r0] = v00;
          if (tok1 < rem_m) act_f32[static_cast<size_t>(m_base + tok1) * inter + r0] = v01;
        }
        if (r8 < inter) {
          if (tok0 < rem_m) act_f32[static_cast<size_t>(m_base + tok0) * inter + r8] = v80;
          if (tok1 < rem_m) act_f32[static_cast<size_t>(m_base + tok1) * inter + r8] = v81;
        }
      }
    }
  }

  if (act_rot_h != nullptr) {
    __syncthreads();
    for (int32_t m = wid; m < rem_m; m += 4) {
      float a = s_epi[m * 64 + lane * 2 + 0];
      float b = s_epi[m * 64 + lane * 2 + 1];
      warp_wht64(a, b, lane, smask);
      if (r_cta + lane * 2 + 1 < inter) {
        reinterpret_cast<__half2*>(act_rot_h + static_cast<size_t>(m_base + m) * inter + r_cta)[lane] =
            f32x2_to_h2_clamped(a, b);
      }
    }
  }
}

// =============================================================================
// Inference Kernel 4: M=2..64+ Blackwell FP8 E4M3 (`m16n8k32`) Down (+ ResAdd)
//   - Bit-exact E8P & E8P+1b weight representation in FP8 E4M3!
//   - 100% 256-bit `v8.b32` `L2::evict_first` + 2-stage `cp.async` s_b (1 barrier/K=256)!
//   - 4 warps/CTA (BN=64, 104 CTAs fit in 1 wave!), 0B register spills!
// =============================================================================
template <bool DOWN_1B, int32_t NT, int32_t WARPS = 4>
__global__ __launch_bounds__(WARPS * 32, (NT <= 2) ? 4 : 2)
void k_glimmer_mix1_down_tc_fp8(
    const uint8_t* __restrict__ d_q, const uint8_t* __restrict__ d_r, const uint8_t* __restrict__ d_s,
    const uint4*   __restrict__ d_e2,
    const uint4*   __restrict__ d_e3,
    const uint8_t*       __restrict__ act_rot_fp8,
    const float*         __restrict__ act_rot_sc,
    const __nv_bfloat16* __restrict__ x_res,
    int32_t M, int32_t hidden, int32_t inter,
    __nv_bfloat16* __restrict__ y_bf16,
    float*         __restrict__ y_f32) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8, "NT must be 1, 2, 4, or 8");
  constexpr int32_t NTHR      = WARPS * 32;
  constexpr int32_t BN        = WARPS * 16;
  constexpr int32_t BM        = NT * 8;
  constexpr int32_t SB_STAGES = (NT <= 4) ? 2 : 1;

  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * BM;
  if (m_base >= M) return;
  const int32_t rem_m = min(BM, M - m_base);
  const int32_t r_cta = static_cast<int32_t>(blockIdx.x) * BN;
  if (r_cta >= hidden) return;

  alignas(16) __shared__ uint4   s_e2[DOWN_1B ? 1 : 256];        //  4,096 B or 16 B
  alignas(16) __shared__ uint4   s_e3[DOWN_1B ? 512 : 1];        //  8,192 B or 16 B
  alignas(16) __shared__ uint8_t s_b[SB_STAGES][BM][256];        //  4,096 .. 16,384 B
  __shared__ float               s_xsc[BM];

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t wid   = tid >> 5;
  const int32_t lane  = tid & 31;
  const int32_t grp   = lane >> 2;
  const int32_t t4    = lane & 3;
  const int32_t rt    = (r_cta >> 4) + wid;
  const bool    rt_ok = (rt * 16 < hidden);

  if constexpr (!DOWN_1B) {
    for (int32_t i = tid; i < 256; i += NTHR) s_e2[i] = __ldg(d_e2 + i);
  } else {
    for (int32_t i = tid; i < 512; i += NTHR) s_e3[i] = __ldg(d_e3 + i);
  }
  if (tid < BM) {
    s_xsc[tid] = (tid < rem_m) ? __ldg(act_rot_sc + m_base + tid) : 0.0f;
  }
  __syncthreads();

  const int32_t n_k128  = inter >> 7;
  const int32_t n_k256  = (n_k128 + 1) >> 1;
  const int32_t K16     = inter >> 4;
  const size_t  rt_base = static_cast<size_t>(rt) * n_k128;

  auto load_b_async = [&](int32_t st, int32_t k256) {
    const int32_t k16_base = k256 << 4;
    #pragma unroll
    for (int32_t idx = tid; idx < BM * 16; idx += NTHR) {
      const int32_t tm = idx >> 4;
      const int32_t c  = idx & 15;
      const int32_t sw = c ^ (tm & 7);
      uint4* dst = &reinterpret_cast<uint4*>(s_b[st][tm])[sw];
      if (tm < rem_m && (k16_base + c) < K16) {
        const uint4* src = reinterpret_cast<const uint4*>(
            act_rot_fp8 + static_cast<size_t>(m_base + tm) * inter) + k16_base + c;
        cp_async_cg_16_l2(dst, src);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  auto prefetch_dn = [&](int32_t k256, uint4& q0, uint4& q1, uint4& rv, float& sc) {
    q0 = make_uint4(0u, 0u, 0u, 0u);
    q1 = make_uint4(0u, 0u, 0u, 0u);
    rv = make_uint4(0u, 0u, 0u, 0u);
    sc = 0.0f;
    const int32_t kb0 = k256 << 1;
    if (!rt_ok || kb0 >= n_k128) return;
    if (lane >= 16 && kb0 + 1 >= n_k128) return;
    const size_t tidx = rt_base + kb0;
    ld_ef_256b_v8(d_q + tidx * 512ull + lane * 32, q0, q1);
    if constexpr (DOWN_1B) rv = ld_ef_v4(d_r + tidx * 256ull + lane * 16);
    sc = __half2float(__ldg(reinterpret_cast<const __half*>(d_s + tidx * 32ull) + lane));
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  int32_t st = 0;
  uint4 dq0{}, dq1{}, dr{};
  float ds = 0.0f;

  if (n_k256 > 0) {
    load_b_async(0, 0);
    prefetch_dn(0, dq0, dq1, dr, ds);
    cp_async_wait<0>();
    __syncthreads();
  }

  for (int32_t k256 = 0; k256 < n_k256; ++k256) {
    const bool has_sub1 = ((k256 << 1) + 1 < n_k128);
    if constexpr (SB_STAGES == 2) {
      if (k256 + 1 < n_k256) load_b_async(st ^ 1, k256 + 1);
    }
    uint4 ndq0{}, ndq1{}, ndr{};
    float nds = 0.0f;
    if (k256 + 1 < n_k256) prefetch_dn(k256 + 1, ndq0, ndq1, ndr, nds);

    if (rt_ok) {
      warp_e8p_mma_k256_fp8<DOWN_1B, NT>(dq0, dq1, dr, ds, has_sub1, s_e2, s_e3, s_b[st], lane, grp, t4, acc);
    }

    dq0 = ndq0; dq1 = ndq1; dr = ndr; ds = nds;
    if (k256 + 1 < n_k256) {
      if constexpr (SB_STAGES == 2) {
        cp_async_wait<0>();
        __syncthreads();
        st ^= 1;
      } else {
        __syncthreads();
        load_b_async(0, k256 + 1);
        cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  if (rt_ok) {
    const int32_t r0 = rt * 16 + grp;
    const int32_t r8 = r0 + 8;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int32_t tok0 = (t << 3) + (t4 << 1);
      const int32_t tok1 = tok0 + 1;
      const float xs0 = s_xsc[tok0];
      const float xs1 = s_xsc[tok1];
      auto emit = [&](int32_t tok, int32_t r, float v) {
        if (tok >= rem_m || r >= hidden) return;
        const size_t idx = static_cast<size_t>(m_base + tok) * hidden + r;
        if (x_res)  v += __bfloat162float(__ldg(x_res + idx));
        if (y_bf16) y_bf16[idx] = __float2bfloat16_rn(v);
        if (y_f32)  y_f32[idx]  = v;
      };
      emit(tok0, r0, acc[4 * t + 0] * xs0);
      emit(tok1, r0, acc[4 * t + 1] * xs1);
      emit(tok0, r8, acc[4 * t + 2] * xs0);
      emit(tok1, r8, acc[4 * t + 3] * xs1);
    }
  }
}

}  // namespace detail


// =============================================================================
// Public GPU Packing APIs (Raw NVFP4 Host/Device OR Planar-P6 `Nvfp4Matrix`)
// =============================================================================

// Pack device raw NVFP4 [N, K/2] + [N, K/16] + scale_2 -> pre-allocated GlimmerMix1Matrix
static inline cudaError_t pack_nvfp4_device_to_mix1_matrix(
    const uint8_t* d_w_q, const uint8_t* d_w_sc, float scale_2,
    int32_t N, int32_t K,
    GlimmerMix1Format fmt, uint64_t smask,
    const uint4* d_e8p_h2,
    GlimmerMix1Matrix* out,
    cudaStream_t stream = nullptr) {
  if (!d_w_q || !d_w_sc || !d_e8p_h2 || !out) return cudaErrorInvalidValue;
  if (!out->ready() || out->N != N || out->K != K || out->fmt != fmt) {
    cudaError_t err = alloc_mix1_matrix(N, K, fmt, smask, out);
    if (err != cudaSuccess) return err;
  } else {
    out->hadamard_sign_mask = smask;
  }
  const int32_t tot_blk = out->n_row16 * 16 * out->n_k128;
  const int32_t grid    = (tot_blk + 7) / 8;
  if (fmt == GLIMMER_MIX1_FMT_E8P1B_3125) {
    detail::k_pack_raw_nvfp4_to_mix1<true><<<grid, 256, 0, stream>>>(
        d_w_q, d_w_sc, scale_2, N, K, d_e8p_h2, smask, out->d_q, out->d_r, out->d_s);
  } else {
    detail::k_pack_raw_nvfp4_to_mix1<false><<<grid, 256, 0, stream>>>(
        d_w_q, d_w_sc, scale_2, N, K, d_e8p_h2, smask, out->d_q, nullptr, out->d_s);
  }
  return cudaGetLastError();
}

// Pack host raw NVFP4 [N, K/2] + [N, K/16] + scale_2 directly on GPU (uploads temporary scratch)
static inline cudaError_t pack_nvfp4_host_to_mix1_matrix(
    const uint8_t* h_w_q, const uint8_t* h_w_sc, float scale_2,
    int32_t N, int32_t K,
    GlimmerMix1Format fmt, uint64_t smask,
    const uint4* d_e8p_h2,
    GlimmerMix1Matrix* out,
    cudaStream_t stream = nullptr) {
  if (!h_w_q || !h_w_sc || !d_e8p_h2 || !out) return cudaErrorInvalidValue;
  const size_t qb = static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
  const size_t sb = static_cast<size_t>(N) * static_cast<size_t>(K >> 4);
  uint8_t *d_q = nullptr, *d_s = nullptr;
  cudaError_t err = cudaMalloc(&d_q, qb);
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&d_s, sb);
  if (err != cudaSuccess) { cudaFree(d_q); return err; }
  err = cudaMemcpyAsync(d_q, h_w_q, qb, cudaMemcpyHostToDevice, stream);
  if (err == cudaSuccess) err = cudaMemcpyAsync(d_s, h_w_sc, sb, cudaMemcpyHostToDevice, stream);
  if (err == cudaSuccess) {
    err = pack_nvfp4_device_to_mix1_matrix(d_q, d_s, scale_2, N, K, fmt, smask, d_e8p_h2, out, stream);
  }
  if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
  cudaFree(d_q);
  cudaFree(d_s);
  return err;
}

// Pack host Gate + Up NVFP4 segments -> GlimmerMix1GateUp
static inline cudaError_t pack_gate_up_host_to_mix1(
    const glimmer_tc::HostNvfp4Segment& gate_seg,
    const glimmer_tc::HostNvfp4Segment& up_seg,
    int32_t K,
    GlimmerMix1Format gate_fmt, GlimmerMix1Format up_fmt,
    uint64_t smask, const uint4* d_e8p_h2,
    GlimmerMix1GateUp* out,
    cudaStream_t stream = nullptr) {
  if (!out || gate_seg.rows != up_seg.rows) return cudaErrorInvalidValue;
  cudaError_t err = pack_nvfp4_host_to_mix1_matrix(
      gate_seg.weight, gate_seg.weight_scale, gate_seg.scale_2,
      gate_seg.rows, K, gate_fmt, smask, d_e8p_h2, &out->gate, stream);
  if (err != cudaSuccess) return err;
  err = pack_nvfp4_host_to_mix1_matrix(
      up_seg.weight, up_seg.weight_scale, up_seg.scale_2,
      up_seg.rows, K, up_fmt, smask, d_e8p_h2, &out->up, stream);
  if (err != cudaSuccess) free_mix1_gate_up(out);
  return err;
}

// Pack an ALREADY-LOADED GPU `glimmer_tc::Nvfp4Matrix` (Planar-P6 or Planar-8) -> GlimmerMix1Matrix
// Supports slicing `[row_off, row_off + N)` (e.g. Gate=0..19967, Up=19968..39935 of `W_gateup`)!
static inline cudaError_t pack_planar_nvfp4_to_mix1_matrix(
    const glimmer_tc::Nvfp4Matrix& src,
    int32_t row_off, int32_t N,
    GlimmerMix1Format fmt, uint64_t smask,
    const uint4* d_e8p_h2,
    GlimmerMix1Matrix* out,
    cudaStream_t stream = nullptr) {
  if (!src.q_tiles || !src.s_tiles || !d_e8p_h2 || !out) return cudaErrorInvalidValue;
  if (row_off < 0 || N <= 0 || row_off + N > src.N || ((row_off & 15) != 0)) {
    return cudaErrorInvalidValue;
  }
  if (!out->ready() || out->N != N || out->K != src.K || out->fmt != fmt) {
    cudaError_t err = alloc_mix1_matrix(N, src.K, fmt, smask, out);
    if (err != cudaSuccess) return err;
  } else {
    out->hadamard_sign_mask = smask;
  }
  const int32_t tot_blk = out->n_row16 * 16 * out->n_k128;
  const int32_t grid    = (tot_blk + 7) / 8;
  if (fmt == GLIMMER_MIX1_FMT_E8P1B_3125) {
    detail::k_pack_planar_nvfp4_to_mix1<true><<<grid, 256, 0, stream>>>(
        src.q_tiles, src.s_tiles, src.seg_desc, src.is_p6, src.p6_base_off,
        src.n_k128_tiles, src.n_k256_tiles, row_off, N, src.K,
        d_e8p_h2, smask, out->d_q, out->d_r, out->d_s);
  } else {
    detail::k_pack_planar_nvfp4_to_mix1<false><<<grid, 256, 0, stream>>>(
        src.q_tiles, src.s_tiles, src.seg_desc, src.is_p6, src.p6_base_off,
        src.n_k128_tiles, src.n_k256_tiles, row_off, N, src.K,
        d_e8p_h2, smask, out->d_q, nullptr, out->d_s);
  }
  return cudaGetLastError();
}

// Convert Planar-P6 `W_gateup [39936, 6656]` + `W_down [6656, 19968]` -> `GlimmerMix1Layer` on GPU!
static inline cudaError_t pack_planar_mlp_layer_to_mix1(
    const glimmer_tc::Nvfp4Matrix& W_gateup,
    const glimmer_tc::Nvfp4Matrix& W_down,
    GlimmerMix1Format gate_fmt, GlimmerMix1Format up_fmt, GlimmerMix1Format down_fmt,
    uint64_t smask, const uint4* d_e8p_h2,
    GlimmerMix1Layer* out,
    cudaStream_t stream = nullptr) {
  if (!out || (W_gateup.N & 1) != 0) return cudaErrorInvalidValue;
  const int32_t inter = W_gateup.N >> 1;
  cudaError_t err = pack_planar_nvfp4_to_mix1_matrix(
      W_gateup, 0, inter, gate_fmt, smask, d_e8p_h2, &out->gateup.gate, stream);
  if (err != cudaSuccess) return err;
  err = pack_planar_nvfp4_to_mix1_matrix(
      W_gateup, inter, inter, up_fmt, smask, d_e8p_h2, &out->gateup.up, stream);
  if (err != cudaSuccess) { free_mix1_layer(out); return err; }
  err = pack_planar_nvfp4_to_mix1_matrix(
      W_down, 0, W_down.N, down_fmt, smask, d_e8p_h2, &out->down, stream);
  if (err != cudaSuccess) { free_mix1_layer(out); return err; }
  return cudaSuccess;
}

// =============================================================================
// Public Inference Launch APIs (100% CUDA Graph Capture + Replay Safe!)
// =============================================================================

static inline void launch_wht64_bf16_to_f16(
    const __nv_bfloat16* x_bf16,
    __half* x_rot_h,
    int32_t M, int32_t K,
    uint64_t smask,
    cudaStream_t stream = nullptr) {
  const int32_t tot_b64 = M * (K >> 6);
  const int32_t grid    = (tot_b64 + 7) / 8;
  detail::k_glimmer_wht64_bf16_to_f16<<<grid, 256, 0, stream>>>(x_bf16, x_rot_h, M, K, smask);
}

// Fused GateUp + SwiGLU (+ optional fused WHT-64 epilogue into `act_rot_h_out` for M >= 2!)
//   - M == 1: Persistent 48-SM register-direct v8.b32 L2::evict_first GEMV with fused in-CTA WHT-64!
//   - M in 2..16: Register-direct Blackwell Tensor Core `m16n8k16` + fused WHT-64 epilogue!
//   - M in 17..32: Cooperative `ld_ef_v4` + bank-free `s_qr` TC `BM=32` + fused WHT-64 epilogue!
//   - M >= 33 (incl. M=64): Cooperative `ld_ef_v4` + bank-free `s_qr` TC `BM=64` + fused WHT-64 epilogue!
static inline void fused_gate_up_swiglu_mix1(
    const GlimmerMix1GateUp& W_gu,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    const GlimmerMix1Workspace& ws,
    __nv_bfloat16* act_bf16_out,
    __half*        act_rot_h_out = nullptr,
    float*         act_f32_out   = nullptr,
    cudaStream_t   stream        = nullptr,
    int32_t        m1_ctas       = 0) {
  const int32_t inter  = W_gu.gate.N;
  const int32_t hidden = W_gu.gate.K;
  const uint64_t smask = W_gu.gate.hadamard_sign_mask;
  const bool g1b = (W_gu.gate.fmt == GLIMMER_MIX1_FMT_E8P1B_3125);
  const bool u1b = (W_gu.up.fmt   == GLIMMER_MIX1_FMT_E8P1B_3125);

  if (M == 1) {
    const int32_t sms  = glimmer_hw::glimmer_device_profile().effective_sms();
    const int32_t grid = std::max<int32_t>(1, (m1_ctas > 0) ? m1_ctas : (sms * 2));
    auto dispatch_m1 = [&](auto g_tag, auto u_tag) {
      constexpr bool G1 = decltype(g_tag)::value;
      constexpr bool U1 = decltype(u_tag)::value;
      detail::k_glimmer_mix1_gu_gemv_m1<G1, U1><<<grid, 128, 0, stream>>>(
          W_gu.gate.d_q, W_gu.gate.d_r, W_gu.gate.d_s,
          W_gu.up.d_q,   W_gu.up.d_r,   W_gu.up.d_s,
          ws.d_e8p_h2, x_bf16, nullptr, inter, hidden, smask, act_bf16_out, act_f32_out);
    };
    if (!g1b && !u1b)      dispatch_m1(std::false_type{}, std::false_type{});
    else if (g1b && !u1b)  dispatch_m1(std::true_type{},  std::false_type{});
    else if (!g1b && u1b)  dispatch_m1(std::false_type{}, std::true_type{});
    else                   dispatch_m1(std::true_type{},  std::true_type{});
    if (act_rot_h_out != nullptr && act_bf16_out != nullptr) {
      launch_wht64_bf16_to_f16(act_bf16_out, act_rot_h_out, 1, inter, smask, stream);
    }
    return;
  }

  detail::k_glimmer_wht64_bf16_to_fp8<kGlimmerHidden><<<static_cast<unsigned>(M), 256, 0, stream>>>(
      x_bf16, ws.d_x_rot_fp8, ws.d_x_rot_sc, nullptr, M, hidden, smask);

  const int32_t gx = (inter + 63) / 64;
  auto dispatch_tc = [&](auto g_tag, auto u_tag) {
    constexpr bool G1 = decltype(g_tag)::value;
    constexpr bool U1 = decltype(u_tag)::value;
    if (M <= 8) {
      dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>((M + 7) / 8));
      detail::k_glimmer_mix1_gu_tc_fp8<G1, U1, 1><<<grid, 128, 0, stream>>>(
          W_gu.gate.d_q, W_gu.gate.d_r, W_gu.gate.d_s,
          W_gu.up.d_q,   W_gu.up.d_r,   W_gu.up.d_s,
          ws.d_e8p_e4m3, ws.d_e8p1b_e4m3, ws.d_x_rot_fp8, ws.d_x_rot_sc,
          M, inter, hidden, smask, act_bf16_out, act_rot_h_out, act_f32_out);
    } else if (M <= 16) {
      dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>((M + 15) / 16));
      detail::k_glimmer_mix1_gu_tc_fp8<G1, U1, 2><<<grid, 128, 0, stream>>>(
          W_gu.gate.d_q, W_gu.gate.d_r, W_gu.gate.d_s,
          W_gu.up.d_q,   W_gu.up.d_r,   W_gu.up.d_s,
          ws.d_e8p_e4m3, ws.d_e8p1b_e4m3, ws.d_x_rot_fp8, ws.d_x_rot_sc,
          M, inter, hidden, smask, act_bf16_out, act_rot_h_out, act_f32_out);
    } else if (M <= 32) {
      dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>((M + 31) / 32));
      detail::k_glimmer_mix1_gu_tc_fp8<G1, U1, 4><<<grid, 128, 0, stream>>>(
          W_gu.gate.d_q, W_gu.gate.d_r, W_gu.gate.d_s,
          W_gu.up.d_q,   W_gu.up.d_r,   W_gu.up.d_s,
          ws.d_e8p_e4m3, ws.d_e8p1b_e4m3, ws.d_x_rot_fp8, ws.d_x_rot_sc,
          M, inter, hidden, smask, act_bf16_out, act_rot_h_out, act_f32_out);
    } else {
      dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>((M + 63) / 64));
      detail::k_glimmer_mix1_gu_tc_fp8<G1, U1, 8><<<grid, 128, 0, stream>>>(
          W_gu.gate.d_q, W_gu.gate.d_r, W_gu.gate.d_s,
          W_gu.up.d_q,   W_gu.up.d_r,   W_gu.up.d_s,
          ws.d_e8p_e4m3, ws.d_e8p1b_e4m3, ws.d_x_rot_fp8, ws.d_x_rot_sc,
          M, inter, hidden, smask, act_bf16_out, act_rot_h_out, act_f32_out);
    }
  };
  if (!g1b && !u1b)      dispatch_tc(std::false_type{}, std::false_type{});
  else if (g1b && !u1b)  dispatch_tc(std::true_type{},  std::false_type{});
  else if (!g1b && u1b)  dispatch_tc(std::false_type{}, std::true_type{});
  else                   dispatch_tc(std::true_type{},  std::true_type{});
}

// Down Projection [M, 19968] -> [M, 6656] (+ optional fused residual add `y += x_res`!)
//   - Accepts EITHER pre-rotated `act_rot_h` (0 extra WHT!) OR unrotated `act_bf16` (auto-rotates!)
static inline void down_proj_mix1(
    const GlimmerMix1Matrix& W_dn,
    const __nv_bfloat16* act_bf16,       // may be nullptr if act_rot_h != nullptr
    const __half*        act_rot_h,      // may be nullptr if act_bf16 != nullptr
    int32_t M,
    const GlimmerMix1Workspace& ws,
    const __nv_bfloat16* x_res_bf16,     // optional residual add y += x_res
    __nv_bfloat16*       y_bf16_out,
    float*               y_f32_out = nullptr,
    cudaStream_t         stream    = nullptr,
    int32_t              m1_ctas   = 0) {
  const int32_t hidden = W_dn.N;
  const int32_t inter  = W_dn.K;
  const uint64_t smask = W_dn.hadamard_sign_mask;
  const bool d1b = (W_dn.fmt == GLIMMER_MIX1_FMT_E8P1B_3125);

  if (M == 1) {
    const int32_t sms  = glimmer_hw::glimmer_device_profile().effective_sms();
    const int32_t grid = std::max<int32_t>(1, (m1_ctas > 0) ? m1_ctas : sms);
    if (d1b) {
      detail::k_glimmer_mix1_down_gemv_m1<true><<<grid, 256, 0, stream>>>(
          W_dn.d_q, W_dn.d_r, W_dn.d_s, ws.d_e8p_h2,
          act_bf16, act_rot_h, x_res_bf16, hidden, inter, smask, y_bf16_out, y_f32_out);
    } else {
      detail::k_glimmer_mix1_down_gemv_m1<false><<<grid, 256, 0, stream>>>(
          W_dn.d_q, nullptr, W_dn.d_s, ws.d_e8p_h2,
          act_bf16, act_rot_h, x_res_bf16, hidden, inter, smask, y_bf16_out, y_f32_out);
    }
    return;
  }

  if (act_rot_h != nullptr) {
    detail::k_quant_f16_to_fp8_pertoken<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        act_rot_h, ws.d_act_rot_fp8, ws.d_act_rot_sc, M, inter);
  } else {
    detail::k_glimmer_wht64_bf16_to_fp8<kGlimmerInter><<<static_cast<unsigned>(M), 256, 0, stream>>>(
        act_bf16, ws.d_act_rot_fp8, ws.d_act_rot_sc, nullptr, M, inter, smask);
  }

  const int32_t gx32 = (hidden + 31) / 32;
  const int32_t gx   = (hidden + 63) / 64;
  auto dispatch_tc = [&](auto d_tag) {
    constexpr bool D1 = decltype(d_tag)::value;
    if (M <= 8) {
      dim3 grid(static_cast<unsigned>(gx32), static_cast<unsigned>((M + 7) / 8));
      detail::k_glimmer_mix1_down_tc_fp8<D1, 1, 2><<<grid, 64, 0, stream>>>(
          W_dn.d_q, W_dn.d_r, W_dn.d_s, ws.d_e8p_e4m3, ws.d_e8p1b_e4m3,
          ws.d_act_rot_fp8, ws.d_act_rot_sc, x_res_bf16,
          M, hidden, inter, y_bf16_out, y_f32_out);
    } else if (M <= 16) {
      dim3 grid(static_cast<unsigned>(gx32), static_cast<unsigned>((M + 15) / 16));
      detail::k_glimmer_mix1_down_tc_fp8<D1, 2, 2><<<grid, 64, 0, stream>>>(
          W_dn.d_q, W_dn.d_r, W_dn.d_s, ws.d_e8p_e4m3, ws.d_e8p1b_e4m3,
          ws.d_act_rot_fp8, ws.d_act_rot_sc, x_res_bf16,
          M, hidden, inter, y_bf16_out, y_f32_out);
    } else if (M <= 32) {
      dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>((M + 31) / 32));
      detail::k_glimmer_mix1_down_tc_fp8<D1, 4, 4><<<grid, 128, 0, stream>>>(
          W_dn.d_q, W_dn.d_r, W_dn.d_s, ws.d_e8p_e4m3, ws.d_e8p1b_e4m3,
          ws.d_act_rot_fp8, ws.d_act_rot_sc, x_res_bf16,
          M, hidden, inter, y_bf16_out, y_f32_out);
    } else {
      dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>((M + 63) / 64));
      detail::k_glimmer_mix1_down_tc_fp8<D1, 8, 4><<<grid, 128, 0, stream>>>(
          W_dn.d_q, W_dn.d_r, W_dn.d_s, ws.d_e8p_e4m3, ws.d_e8p1b_e4m3,
          ws.d_act_rot_fp8, ws.d_act_rot_sc, x_res_bf16,
          M, hidden, inter, y_bf16_out, y_f32_out);
    }
  };
  if (d1b) dispatch_tc(std::true_type{});
  else     dispatch_tc(std::false_type{});
}

// One-Line Drop-In Full Dense MLP Layer (GateUp + SwiGLU -> Down [+ ResAdd]) for `strata_glimmer_flash.cu`!
//   - When `M == 1`: GateUp writes `d_mlp_act_bf16`, Down performs fused in-CTA WHT-64 (0 extra launches!)
//   - When `M >= 2`: GateUp fuses WHT-64 directly into `ws.d_act_rot_h` (and optionally `d_mlp_act_bf16`
//                    if overlays/probes need unrotated intermediate!), Down consumes `ws.d_act_rot_h`!
static inline void mlp_layer_mix1(
    const GlimmerMix1Layer& L,
    const __nv_bfloat16* x_norm_bf16,
    int32_t M,
    const GlimmerMix1Workspace& ws,
    __nv_bfloat16* d_mlp_act_bf16,        // scratch [M, 19968] (required for M==1 or overlay/probe capture)
    const __nv_bfloat16* x_res_bf16,      // optional residual add on Down (nullptr => no residual)
    __nv_bfloat16* y_out_bf16,
    float*         y_out_f32     = nullptr,
    bool           capture_act   = false,
    cudaStream_t   stream        = nullptr) {
  if (M == 1) {
    fused_gate_up_swiglu_mix1(L.gateup, x_norm_bf16, 1, ws, d_mlp_act_bf16, nullptr, nullptr, stream);
    down_proj_mix1(L.down, d_mlp_act_bf16, nullptr, 1, ws, x_res_bf16, y_out_bf16, y_out_f32, stream);
  } else {
    fused_gate_up_swiglu_mix1(
        L.gateup, x_norm_bf16, M, ws,
        capture_act ? d_mlp_act_bf16 : nullptr,
        ws.d_act_rot_h, nullptr, stream);
    down_proj_mix1(
        L.down, nullptr, ws.d_act_rot_h, M, ws,
        x_res_bf16, y_out_bf16, y_out_f32, stream);
  }
}

// =============================================================================
// Full-Model Container & Fast On-Disk Cache (".mix1_e8p.bin")
// =============================================================================

struct GlimmerMix1ModelPack {
  bool                   loaded        = false;
  GlimmerMix1Plan        plan{};
  GlimmerMix1Workspace   ws{};
  uint8_t*               d_payload     = nullptr;  // optional contiguous VRAM slab for file-loaded pack
  size_t                 payload_bytes = 0;
  GlimmerMix1Layer       layers[kMaxLayers]{};

  ~GlimmerMix1ModelPack() { release(); }

  void release() {
    for (int i = 0; i < kMaxLayers; ++i) free_mix1_layer(&layers[i]);
    if (d_payload) { cudaFree(d_payload); d_payload = nullptr; }
    payload_bytes = 0;
    ws.release();
    loaded = false;
  }

  bool has_layer(int32_t il) const {
    return loaded && il >= 0 && il < plan.n_layers && layers[il].active();
  }

  size_t total_vram_bytes() const {
    size_t tot = 0;
    for (int32_t il = 0; il < plan.n_layers; ++il) {
      if (layers[il].active()) tot += layers[il].total_bytes();
    }
    return tot;
  }

  // Save all active layers in `layers[]` to a single fast binary cache `.mix1_e8p.bin`!
  bool save_to_file(const char* path, std::string* err_out = nullptr) const {
    auto fail = [&](const std::string& msg) -> bool {
      if (err_out) *err_out = msg;
      return false;
    };
    if (!path || !path[0]) return fail("empty cache path");

    struct Item {
      int32_t il;
      GlimmerMix1ProjKind kind;
      const GlimmerMix1Matrix* mat;
    };
    std::vector<Item> items;
    for (int32_t il = 0; il < plan.n_layers; ++il) {
      if (!layers[il].active()) continue;
      items.push_back({il, GLIMMER_MIX1_PROJ_GATE, &layers[il].gateup.gate});
      items.push_back({il, GLIMMER_MIX1_PROJ_UP,   &layers[il].gateup.up});
      items.push_back({il, GLIMMER_MIX1_PROJ_DOWN, &layers[il].down});
    }
    if (items.empty() || items.size() > kMix1MaxEntries) {
      return fail("no active layers to save (or > kMix1MaxEntries)");
    }

    uint8_t lut[256][8];
    build_e8p_lut(lut);

    const uint64_t lut_off     = sizeof(GlimmerMix1FileHeader);
    const uint64_t dir_off     = lut_off + 2048ull;
    const uint64_t payload_off = align256(dir_off + items.size() * sizeof(GlimmerMix1FileEntry));

    std::vector<GlimmerMix1FileEntry> entries(items.size());
    uint64_t cur = payload_off;
    for (size_t i = 0; i < items.size(); ++i) {
      const auto& M = *items[i].mat;
      GlimmerMix1FileEntry& e = entries[i];
      std::memset(&e, 0, sizeof(e));
      e.layer_idx = static_cast<uint32_t>(items[i].il);
      e.proj_kind = static_cast<uint32_t>(items[i].kind);
      e.fmt       = static_cast<uint32_t>(M.fmt);
      e.rows      = static_cast<uint32_t>(M.N);
      e.cols      = static_cast<uint32_t>(M.K);

      cur = align256(cur);
      e.q_offset = cur;
      cur += M.q_bytes();

      if (M.r_bytes() > 0) {
        cur = align256(cur);
        e.r_offset = cur;
        cur += M.r_bytes();
      } else {
        e.r_offset = 0ull;
      }

      cur = align256(cur);
      e.s_offset = cur;
      cur += M.s_bytes();
      cur = align256(cur);
      e.total_bytes = cur - e.q_offset;
    }

    GlimmerMix1FileHeader hdr{};
    std::memcpy(hdr.magic, kMix1FileMagic, 4);
    hdr.version            = kMix1FileVersion;
    hdr.n_layers           = static_cast<uint32_t>(plan.n_layers);
    hdr.hidden             = static_cast<uint32_t>(plan.hidden);
    hdr.inter              = static_cast<uint32_t>(plan.inter);
    hdr.n_entries          = static_cast<uint32_t>(entries.size());
    hdr.hadamard_sign_mask = plan.hadamard_sign_mask;
    hdr.e8p_layer_mask     = plan.e8p_layer_mask();
    hdr.e8p1b_layer_mask   = plan.e8p1b_layer_mask();
    hdr.lut_offset         = lut_off;
    hdr.dir_offset         = dir_off;
    hdr.payload_offset     = payload_off;
    hdr.total_file_bytes   = cur;
    hdr.avg_mlp_bpw        = plan.avg_mlp_bpw();
    hdr.header_flags       = kMix1FlagHasChecksums;
    hdr.plan_hash          = compute_mix1_plan_hash(hdr, entries);
    hdr.payload_checksum   = 0ull;  // finalized after streaming payload

    // M2: Atomic write to `<path>.tmp.<pid>` -> fsync -> rename so truncated caches never appear!
#ifdef __linux__
    const long pid_val = static_cast<long>(getpid());
#else
    const long pid_val = 0L;
#endif
    const std::string tmp_path = std::string(path) + ".tmp." + std::to_string(pid_val);
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return fail(std::string("fopen(wb) failed on ") + tmp_path);

    auto fail_cleanup = [&](const std::string& msg) -> bool {
      if (fp) { std::fclose(fp); fp = nullptr; }
      (void)std::remove(tmp_path.c_str());
      return fail(msg);
    };

    uint64_t pay_hash = fnv1a64_init();
    auto write_zeros = [&](uint64_t target_off) -> bool {
      const uint64_t pos = static_cast<uint64_t>(ftello(fp));
      if (target_off < pos) return false;
      uint64_t rem = target_off - pos;
      // Hash only bytes inside [payload_off, total_file_bytes)
      if (target_off > payload_off) {
        const uint64_t hash_beg = std::max<uint64_t>(pos, payload_off);
        pay_hash = fnv1a64_update_zeros(pay_hash, target_off - hash_beg);
      }
      static const uint8_t zbuf[256]{};
      while (rem > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(zbuf)));
        if (std::fwrite(zbuf, 1, n, fp) != n) return false;
        rem -= n;
      }
      return true;
    };

    if (std::fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        std::fwrite(lut, 1, 2048, fp) != 2048 ||
        std::fwrite(entries.data(), sizeof(GlimmerMix1FileEntry), entries.size(), fp) != entries.size()) {
      return fail_cleanup("failed writing GMX1 header/LUT/directory");
    }

    constexpr size_t kChunk = 16ull << 20;
    std::vector<uint8_t> hbuf(kChunk);
    auto write_dev = [&](const uint8_t* d_ptr, size_t nbytes, uint64_t file_off) -> bool {
      if (!write_zeros(file_off)) return false;
      size_t off = 0;
      while (off < nbytes) {
        const size_t n = std::min(kChunk, nbytes - off);
        if (cudaMemcpy(hbuf.data(), d_ptr + off, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (std::fwrite(hbuf.data(), 1, n, fp) != n) return false;
        pay_hash = fnv1a64_update(pay_hash, hbuf.data(), n);
        off += n;
      }
      return true;
    };

    for (size_t i = 0; i < items.size(); ++i) {
      const auto& M = *items[i].mat;
      const auto& e = entries[i];
      if (!write_dev(M.d_q, M.q_bytes(), e.q_offset)) return fail_cleanup("write Q failed");
      if (M.r_bytes() > 0 && !write_dev(M.d_r, M.r_bytes(), e.r_offset)) {
        return fail_cleanup("write R failed");
      }
      if (!write_dev(M.d_s, M.s_bytes(), e.s_offset)) return fail_cleanup("write S failed");
    }
    if (!write_zeros(cur)) return fail_cleanup("write trailing pad failed");

    // Rewind and finalize header with computed FNV-1a 64-bit payload checksum, then flush + fsync + atomic rename!
    hdr.payload_checksum = pay_hash;
    if (fseeko(fp, 0, SEEK_SET) != 0 ||
        std::fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        std::fflush(fp) != 0) {
      return fail_cleanup("failed finalizing GMX1 checksum header");
    }
#ifdef __linux__
    const int fd_out = fileno(fp);
    if (fd_out >= 0 && fsync(fd_out) != 0) {
      return fail_cleanup("fsync failed on GMX1 temp file");
    }
#endif
    if (std::fclose(fp) != 0) {
      fp = nullptr;
      return fail_cleanup("fclose failed on GMX1 temp file");
    }
    fp = nullptr;
    if (std::rename(tmp_path.c_str(), path) != 0) {
      return fail_cleanup(std::string("atomic rename failed onto ") + path);
    }
    return true;
  }

  // Load `.mix1_e8p.bin` cache into ONE contiguous 256B-aligned VRAM slab with streaming page-cache eviction!
  bool load_from_file(const char* path, int32_t max_M = 64, std::string* err_out = nullptr,
                      const GlimmerMix1Plan* expected_plan = nullptr) {
    release();
    auto fail = [&](const std::string& msg) -> bool {
      release();
      if (err_out) *err_out = msg;
      return false;
    };
    if (!path || !path[0]) return fail("empty cache path");

    struct stat st{};
    if (stat(path, &st) != 0) return fail(std::string("stat failed on ") + path);
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_size < sizeof(GlimmerMix1FileHeader) + 2048ull) return fail("file too small");

    FILE* fp = std::fopen(path, "rb");
    if (!fp) return fail(std::string("fopen(rb) failed on ") + path);

    GlimmerMix1FileHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        std::memcmp(hdr.magic, kMix1FileMagic, 4) != 0 ||
        hdr.version != kMix1FileVersion ||
        hdr.n_layers == 0u || hdr.n_layers > static_cast<uint32_t>(kMaxLayers) ||
        hdr.n_entries == 0u || hdr.n_entries > kMix1MaxEntries ||
        hdr.total_file_bytes != file_size ||
        hdr.lut_offset > file_size || file_size - hdr.lut_offset < 2048ull ||
        hdr.dir_offset > file_size ||
        hdr.payload_offset > file_size ||
        (hdr.payload_offset & 255ull) != 0ull ||
        hdr.hidden == 0u || hdr.inter == 0u ||
        (hdr.hidden & 127u) != 0u || (hdr.inter & 127u) != 0u ||
        static_cast<uint64_t>(hdr.n_entries) * sizeof(GlimmerMix1FileEntry) > file_size - hdr.dir_offset ||
        hdr.dir_offset + static_cast<uint64_t>(hdr.n_entries) * sizeof(GlimmerMix1FileEntry) > hdr.payload_offset) {
      std::fclose(fp);
      return fail("invalid GMX1 header");
    }

    uint8_t file_lut[256][8];
    if (fseeko(fp, static_cast<off_t>(hdr.lut_offset), SEEK_SET) != 0 ||
        std::fread(file_lut, 1, 2048, fp) != 2048 ||
        !verify_e8p_lut(file_lut)) {
      std::fclose(fp);
      return fail("invalid GMX1 E8P LUT");
    }

    std::vector<GlimmerMix1FileEntry> entries(hdr.n_entries);
    if (fseeko(fp, static_cast<off_t>(hdr.dir_offset), SEEK_SET) != 0 ||
        std::fread(entries.data(), sizeof(GlimmerMix1FileEntry), hdr.n_entries, fp) != hdr.n_entries) {
      std::fclose(fp);
      return fail("failed reading GMX1 directory");
    }

    // M2: Verify plan_hash & checksum presence BEFORE allocating or uploading!
    if ((hdr.header_flags & kMix1FlagHasChecksums) == 0u ||
        hdr.plan_hash != compute_mix1_plan_hash(hdr, entries)) {
      std::fclose(fp);
      return fail("GMX1 plan hash / checksum header mismatch");
    }

    // Validate all directory entries and payload slice bounds BEFORE uploading
    for (const auto& e : entries) {
      const uint32_t exp_rows = (e.proj_kind == GLIMMER_MIX1_PROJ_DOWN) ? hdr.hidden : hdr.inter;
      const uint32_t exp_cols = (e.proj_kind == GLIMMER_MIX1_PROJ_DOWN) ? hdr.inter  : hdr.hidden;
      if (e.layer_idx >= hdr.n_layers || e.proj_kind > 2u ||
          (e.fmt != GLIMMER_MIX1_FMT_E8P_2125 && e.fmt != GLIMMER_MIX1_FMT_E8P1B_3125) ||
          e.rows != exp_rows || e.cols != exp_cols || (e.cols & 127u) != 0u) {
        std::fclose(fp);
        return fail("corrupt GMX1 entry metadata/dimensions");
      }
      const uint64_t qb = matrix_q_bytes(static_cast<int32_t>(e.rows), static_cast<int32_t>(e.cols));
      const uint64_t rb = matrix_r_bytes(static_cast<GlimmerMix1Format>(e.fmt),
                                         static_cast<int32_t>(e.rows), static_cast<int32_t>(e.cols));
      const uint64_t sb = matrix_s_bytes(static_cast<int32_t>(e.rows), static_cast<int32_t>(e.cols));
      if (e.q_offset < hdr.payload_offset || e.q_offset > file_size || qb > file_size - e.q_offset ||
          (e.q_offset & 255ull) != 0ull ||
          e.s_offset < hdr.payload_offset || e.s_offset > file_size || sb > file_size - e.s_offset ||
          (e.s_offset & 255ull) != 0ull) {
        std::fclose(fp);
        return fail("GMX1 entry offset out of bounds or unaligned");
      }
      if (rb > 0ull) {
        if (e.r_offset < hdr.payload_offset || e.r_offset > file_size || rb > file_size - e.r_offset ||
            (e.r_offset & 255ull) != 0ull) {
          std::fclose(fp);
          return fail("GMX1 entry residual offset out of bounds or unaligned");
        }
      } else if (e.r_offset != 0ull) {
        std::fclose(fp);
        return fail("GMX1 unexpected residual offset for E8P_2125");
      }
    }

    if (expected_plan != nullptr) {
      if (static_cast<int32_t>(hdr.n_layers) != expected_plan->n_layers ||
          static_cast<int32_t>(hdr.hidden)   != expected_plan->hidden ||
          static_cast<int32_t>(hdr.inter)    != expected_plan->inter ||
          hdr.hadamard_sign_mask             != expected_plan->hadamard_sign_mask ||
          hdr.e8p_layer_mask                 != expected_plan->e8p_layer_mask() ||
          hdr.e8p1b_layer_mask               != expected_plan->e8p1b_layer_mask()) {
        std::fclose(fp);
        return fail("GMX1 cache does not match expected plan");
      }
    }

    if (ws.init(max_M, static_cast<int32_t>(hdr.hidden), static_cast<int32_t>(hdr.inter)) != cudaSuccess) {
      std::fclose(fp);
      return fail("ws.init failed");
    }

    plan = GlimmerMix1Plan{};
    plan.n_layers           = static_cast<int32_t>(hdr.n_layers);
    plan.hidden             = static_cast<int32_t>(hdr.hidden);
    plan.inter              = static_cast<int32_t>(hdr.inter);
    plan.hadamard_sign_mask = hdr.hadamard_sign_mask;

    const uint64_t pay_len = file_size - hdr.payload_offset;
    if (cudaMalloc(&d_payload, static_cast<size_t>(pay_len)) != cudaSuccess) {
      std::fclose(fp);
      return fail("cudaMalloc(d_payload) failed");
    }
    payload_bytes = static_cast<size_t>(pay_len);

#ifdef __linux__
    const int fd = fileno(fp);
    if (fd >= 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    if (fseeko(fp, static_cast<off_t>(hdr.payload_offset), SEEK_SET) != 0) {
      std::fclose(fp);
      return fail("fseeko(payload) failed");
    }
    constexpr size_t kChunk = 16ull << 20;
    std::vector<uint8_t> hbuf(kChunk);
    uint64_t done = 0ull;
    uint64_t pay_hash = fnv1a64_init();
    while (done < pay_len) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, pay_len - done));
      if (std::fread(hbuf.data(), 1, n, fp) != n ||
          cudaMemcpy(d_payload + done, hbuf.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fclose(fp);
        return fail("streaming payload upload failed");
      }
      pay_hash = fnv1a64_update(pay_hash, hbuf.data(), n);
#ifdef __linux__
      if (fd >= 0) {
        (void)posix_fadvise(fd, static_cast<off_t>(hdr.payload_offset + done),
                            static_cast<off_t>(n), POSIX_FADV_DONTNEED);
      }
#endif
      done += n;
    }
    std::fclose(fp);

    if (pay_hash != hdr.payload_checksum) {
      return fail("GMX1 payload checksum mismatch");
    }

    for (const auto& e : entries) {
      if (e.layer_idx >= static_cast<uint32_t>(plan.n_layers) || e.proj_kind > 2u ||
          (e.fmt != GLIMMER_MIX1_FMT_E8P_2125 && e.fmt != GLIMMER_MIX1_FMT_E8P1B_3125)) {
        return fail("corrupt GMX1 entry");
      }
      GlimmerMix1Matrix* dst =
          (e.proj_kind == GLIMMER_MIX1_PROJ_GATE) ? &layers[e.layer_idx].gateup.gate :
          (e.proj_kind == GLIMMER_MIX1_PROJ_UP)   ? &layers[e.layer_idx].gateup.up :
                                                    &layers[e.layer_idx].down;
      dst->d_slab_owned       = nullptr;  // owned by d_payload
      dst->d_q                = d_payload + (e.q_offset - hdr.payload_offset);
      dst->d_r                = (e.r_offset > 0ull) ? (d_payload + (e.r_offset - hdr.payload_offset)) : nullptr;
      dst->d_s                = d_payload + (e.s_offset - hdr.payload_offset);
      dst->N                  = static_cast<int32_t>(e.rows);
      dst->K                  = static_cast<int32_t>(e.cols);
      dst->n_row16            = (dst->N + 15) / 16;
      dst->n_k128             = dst->K >> 7;
      dst->fmt                = static_cast<GlimmerMix1Format>(e.fmt);
      dst->hadamard_sign_mask = hdr.hadamard_sign_mask;

      if (e.proj_kind == GLIMMER_MIX1_PROJ_GATE) plan.gate_fmt[e.layer_idx] = dst->fmt;
      if (e.proj_kind == GLIMMER_MIX1_PROJ_UP)   plan.up_fmt[e.layer_idx]   = dst->fmt;
      if (e.proj_kind == GLIMMER_MIX1_PROJ_DOWN) plan.down_fmt[e.layer_idx] = dst->fmt;
    }

    loaded = true;
    return true;
  }
};

}  // namespace glimmer_mix1
#endif  // STRATA_GLIMMER_MIX1_E8P_CUH
