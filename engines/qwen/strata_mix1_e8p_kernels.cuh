// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// [Tier 4A / Lane B1 / Wave 18] Asymmetric 2.125-3.125 bpw Hadamard-Rotated E8P / E8P+1b (MIX1 v1)
// Routed-MoE Compression, Loader (`StrataMix1MoePack`), and Dual-Target CUDA `sm_121a` + AMD ROCm/HIP
// `gfx1151` (Wave32) Kernels for Qwen4 (`E=256, H=2048, I=512`) and Inkling-2 (`E=128, H=2304, I=1152`).
//
// Design highlights:
//   - Keeps dense trunk, lm_head, routers, norms, and Shared Expert (ShExp) untouched.
//   - Compresses routed MoE experts (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` / Inkling-2 `w13`, `w2`) with:
//       * Exact orthogonal block-128 randomized Walsh-Hadamard transform:
//           R = (1 / sqrt(128)) * H_128 * diag(d),  d in {-1, +1}^128
//         so (R w)^T (R x) == w^T x identically, using 1-warp in-register 5-shuffle FWHT128 at decode.
//       * QuIP#-style 8D Gosset lattice E8P (`E8 + 1/4*1`):
//           - `MIX1_FMT_E8P_2125`   (2.125 bpw): 16b E8P code / 8w (2.000 bpw) + FP16 block-128 scale (0.125 bpw).
//           - `MIX1_FMT_E8P1B_3125` (3.125 bpw): 16b E8P code / 8w + 8b +/-0.25 residual / 8w + FP16 blk-128 scale.
//         Per-layer & per-projection format selection inside the same `.mix1` pack achieves ~2.32-2.59 bpw blended
//         (~8.7-9.7 GiB total 40L Qwen4-35B-A3B routed MoE vs 16.43 GiB Planar-P6 = 1.69-2.06x less MoE DRAM).
//       * 2 KiB `int8[256][8]` E8P base LUT -> 4 KiB `uint4[256]` FP16x8 SMEM/LDS table loaded in 1 128-bit load
//         per 8 weights (zero L1/SMEM thrashing, zero unaligned accesses, 0 spills on sm_121a & gfx1151).
#pragma once

#include <algorithm>
#include <cmath>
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

#include "../common/fp_host_math.h"
#include "../common/ptx_primitives.cuh"
#include "strata_gpu_compat.cuh"
#if defined(STRATA_CUDA_ONLY)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif
#include "../common/mix1_e8p_primitives.cuh"

namespace strata {
namespace mix1 {

static constexpr char     kMix1Magic[4]       = {'M', 'I', 'X', '1'};
static constexpr uint32_t kMix1Version        = 1u;
static constexpr uint32_t kMix1MaxEntries     = 4096u;
static constexpr float    kMix1InvSqrt128     = 0.08838834764831844564f; // 1 / sqrt(128)
static constexpr float    kMix1Ink2GateCap    = 4.0f;
static constexpr float    kMix1Ink2UpCap      = 25.0f;
static constexpr float    kMix1SafeDomainMax  = 1.0e4f;

enum Mix1Format : uint32_t {
  MIX1_FMT_NONE       = 0u,
  MIX1_FMT_E8P_2125   = 1u,  // 16b E8P / 8w + FP16 blk-128 scale = exact 2.125 bpw
  MIX1_FMT_E8P1B_3125 = 2u,  // 16b E8P / 8w + 8b residual / 8w + FP16 blk-128 scale = exact 3.125 bpw
};

enum Mix1ProjKind : uint32_t {
  MIX1_PROJ_GATE = 0u,
  MIX1_PROJ_UP   = 1u,
  MIX1_PROJ_DOWN = 2u,
};

enum Mix1ActKind : int32_t {
  MIX1_ACT_SWIGLU           = 0,  // Qwen4: silu(gate) * up
  MIX1_ACT_INKLING2_SOFTCAP = 1,  // Inkling-2: softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)
};

static constexpr uint32_t kMix1FlagRademacher = 1u << 0;
static constexpr uint32_t kMix1FlagHasE8p     = 1u << 1;
static constexpr uint32_t kMix1FlagHasE8p1b   = 1u << 2;

static inline uint64_t mix1_align256(uint64_t x) { return (x + 255ULL) & ~255ULL; }

static inline uint64_t mix1_q_plane_bytes(int32_t rows, int32_t cols) {
  return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols >> 2);
}

static inline uint64_t mix1_r_plane_bytes(Mix1Format fmt, int32_t rows, int32_t cols) {
  return (fmt == MIX1_FMT_E8P1B_3125)
      ? (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols >> 3))
      : 0ULL;
}

static inline uint64_t mix1_s_plane_bytes(int32_t rows, int32_t cols) {
  return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols >> 6);
}

static inline uint64_t mix1_expert_bytes(Mix1Format fmt, int32_t rows, int32_t cols) {
  return mix1_q_plane_bytes(rows, cols) +
         mix1_r_plane_bytes(fmt, rows, cols) +
         mix1_s_plane_bytes(rows, cols);
}

static inline float mix1_format_bpw(Mix1Format fmt) {
  if (fmt == MIX1_FMT_E8P_2125) return 2.125f;
  if (fmt == MIX1_FMT_E8P1B_3125) return 3.125f;
  return 0.0f;
}

// 128-byte little-endian MIX1 v1 file header
struct Mix1Header {
  char     magic[4];              // "MIX1"
  uint32_t version;               // 1
  uint32_t n_layers;              // model layer count (e.g. 40)
  uint32_t n_experts;             // routed experts per layer (e.g. 256)
  uint32_t hidden;                // hidden size H (e.g. 2048)
  uint32_t moe_inter;             // routed MoE intermediate size (e.g. 512)
  uint32_t n_entries;             // number of Mix1Entry directory records
  uint32_t flags;                 // bit0=rademacher, bit1=has_e8p, bit2=has_e8p1b
  uint32_t hadamard_sign_mask[4]; // 128-bit Rademacher sign mask d[0..127] (1 => -1.0f, 0 => +1.0f)
  uint64_t lut_offset;            // byte offset to int8_t[256][8] E8P abs LUT (= 128)
  uint64_t dir_offset;            // byte offset to Mix1Entry[n_entries] (= 2176)
  uint64_t payload_offset;        // 256B-aligned start of weight payload
  uint64_t total_file_bytes;      // exact file length in bytes
  float    avg_bpw;               // blended bpw across all packed entries
  uint8_t  reserved[44];          // zero padding to 128 bytes
};
static_assert(sizeof(Mix1Header) == 128, "Mix1Header must be exactly 128 bytes");

// 64-byte little-endian directory entry (one entry = one [n_experts, rows, cols] slab)
struct Mix1Entry {
  uint32_t layer_idx;    // 0 .. n_layers - 1
  uint32_t proj_kind;    // Mix1ProjKind: 0=gate, 1=up, 2=down
  uint32_t fmt;          // Mix1Format: 1=E8P_2125, 2=E8P1B_3125
  uint32_t n_experts;    // e.g. 256
  uint32_t rows;         // 512 (gate/up) or 2048 (down)
  uint32_t cols;         // 2048 (gate/up) or 512 (down)
  uint64_t expert_bytes; // exact bytes per expert (Q + optional R + S)
  uint64_t data_offset;  // 256B-aligned byte offset from file start
  uint64_t data_bytes;   // n_experts * expert_bytes
  float    rel_rmse;     // offline measured relative RMSE vs source
  float    cos_sim;      // offline measured cosine similarity vs source
  uint8_t  reserved[8];  // zero padding to 64 bytes
};
static_assert(sizeof(Mix1Entry) == 64, "Mix1Entry must be exactly 64 bytes");

// -----------------------------------------------------------------------------
// Canonical E8P 256-Entry Base LUT & Deterministic Rademacher Sign Mask
// -----------------------------------------------------------------------------

static inline void mix1_default_hadamard_sign_mask(uint32_t out_mask[4]) {
  // Deterministic SplitMix64 sequence from ASCII seed "MIX1STRA" (0x4D49583153545241ULL).
  // Exact bit-for-bit mirror of tools/pack_mix1_e8p_moe.py::default_hadamard_sign_mask().
  uint64_t z = 0x4D49583153545241ULL;
  auto next64 = [&]() -> uint64_t {
    z += 0x9E3779B97F4A7C15ULL;
    uint64_t x = z;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  };
  const uint64_t lo = next64();
  const uint64_t hi = next64();
  out_mask[0] = static_cast<uint32_t>(lo & 0xFFFFFFFFULL);
  out_mask[1] = static_cast<uint32_t>(lo >> 32);
  out_mask[2] = static_cast<uint32_t>(hi & 0xFFFFFFFFULL);
  out_mask[3] = static_cast<uint32_t>(hi >> 32);
}

// Builds the exact canonical 256-entry E8P abs codebook (2 KiB).
// Every row a[0..7] has odd entries in {1,3,5,7} (with a[7] pre-negated iff sum(a) % 4 != 0)
// so sum_{j=0..7} lut[idx][j] == 0 (mod 4) ALWAYS, guaranteeing that ANY even-popcount 8-bit sign
// flip produces a valid point of 2*(D8 + 1/2), and +/-((s*a) - 0.5) spans E8 + 1/4 with 65,536
// strictly distinct origin-symmetric 8D lattice points!
static inline void mix1_build_default_e8p_lut(int8_t out_lut[256][8]) {
  struct Cand {
    int32_t norm2;
    int32_t sum_a;
    uint32_t lex;
    int8_t v[8];
  };
  std::vector<Cand> cands;
  cands.reserve(65536);
  for (uint32_t code = 0; code < 65536u; ++code) {
    Cand c{};
    c.lex = code;
    int32_t n2 = 0, sa = 0;
    for (int j = 0; j < 8; ++j) {
      const int digit = static_cast<int>((code >> ((7 - j) * 2)) & 3u);
      const int val = 1 + 2 * digit; // 1, 3, 5, 7
      c.v[j] = static_cast<int8_t>(val);
      n2 += val * val;
      sa += val;
    }
    c.norm2 = n2;
    c.sum_a = sa;
    cands.push_back(c);
  }
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.norm2 != b.norm2) return a.norm2 < b.norm2;
    if (a.sum_a != b.sum_a) return a.sum_a < b.sum_a;
    return a.lex < b.lex;
  });
  for (int i = 0; i < 256; ++i) {
    int sum = 0;
    for (int j = 0; j < 8; ++j) {
      out_lut[i][j] = cands[i].v[j];
      sum += static_cast<int>(cands[i].v[j]);
    }
    if ((sum & 3) != 0) {
      out_lut[i][7] = static_cast<int8_t>(-out_lut[i][7]);
    }
  }
}

// -----------------------------------------------------------------------------
// Portable IEEE-754 FP16 <-> FP32 Host Helpers & Exact CPU Reference Math
// -----------------------------------------------------------------------------

static inline float mix1_fp16_to_f32_host(uint16_t h) {
  return strata::fp_host::f16_u16_to_f32_host(h);
}

static inline uint16_t mix1_f32_to_fp16_host(float f) {
  return strata::fp_host::f32_to_f16_u16_host<true>(f);
}

static inline int mix1_popcount7(uint32_t x) {
  int c = 0;
  for (int i = 0; i < 7; ++i) c += static_cast<int>((x >> i) & 1u);
  return c;
}

// Exact CPU FWHT128: y = (1/sqrt(128)) * H_128 * (d * x)
static inline void mix1_cpu_fwht128(const float* in, float* out, const uint32_t sign_mask[4]) {
  float buf[128];
  for (int i = 0; i < 128; ++i) {
    const bool neg = ((sign_mask[i >> 5] >> (i & 31)) & 1u) != 0u;
    buf[i] = neg ? -in[i] : in[i];
  }
  for (int step = 1; step < 128; step <<= 1) {
    for (int i = 0; i < 128; i += (step << 1)) {
      for (int j = 0; j < step; ++j) {
        const float a = buf[i + j];
        const float b = buf[i + j + step];
        buf[i + j]        = a + b;
        buf[i + j + step] = a - b;
      }
    }
  }
  for (int i = 0; i < 128; ++i) out[i] = buf[i] * kMix1InvSqrt128;
}

// Exact CPU inverse FWHT128: x = d * ((1/sqrt(128)) * H_128 * y)  (since R^T = D * H_128 / sqrt(128))
static inline void mix1_cpu_ifwht128(const float* in, float* out, const uint32_t sign_mask[4]) {
  float buf[128];
  for (int i = 0; i < 128; ++i) buf[i] = in[i];
  for (int step = 1; step < 128; step <<= 1) {
    for (int i = 0; i < 128; i += (step << 1)) {
      for (int j = 0; j < step; ++j) {
        const float a = buf[i + j];
        const float b = buf[i + j + step];
        buf[i + j]        = a + b;
        buf[i + j + step] = a - b;
      }
    }
  }
  for (int i = 0; i < 128; ++i) {
    const bool neg = ((sign_mask[i >> 5] >> (i & 31)) & 1u) != 0u;
    const float v = buf[i] * kMix1InvSqrt128;
    out[i] = neg ? -v : v;
  }
}

// Exact CPU dequantization of one row in rotated (FWHT128) space.
static inline void mix1_cpu_dequant_row_rot(
    Mix1Format fmt,
    const uint8_t* exp_base,
    int32_t row, int32_t rows, int32_t cols,
    const int8_t lut[256][8],
    float* dst_rot) {
  const uint64_t q_bytes = mix1_q_plane_bytes(rows, cols);
  const uint64_t r_bytes = mix1_r_plane_bytes(fmt, rows, cols);
  const uint16_t* qp = reinterpret_cast<const uint16_t*>(exp_base) + static_cast<size_t>(row) * (cols >> 3);
  const uint8_t*  rp = (fmt == MIX1_FMT_E8P1B_3125)
      ? (exp_base + q_bytes + static_cast<size_t>(row) * (cols >> 3))
      : nullptr;
  const uint16_t* sp = reinterpret_cast<const uint16_t*>(exp_base + q_bytes + r_bytes) +
                       static_cast<size_t>(row) * (cols >> 7);

  const int n_blk128 = cols >> 7;
  for (int b = 0; b < n_blk128; ++b) {
    const float sc_half = mix1_fp16_to_f32_host(sp[b]);
    for (int g = 0; g < 16; ++g) {
      const int idx8 = (b << 4) + g;
      const uint16_t code = qp[idx8];
      const uint32_t cb_idx = code & 0xFFu;
      const uint32_t s7 = (code >> 8) & 0x7Fu;
      const uint32_t s8 = s7 | (static_cast<uint32_t>(mix1_popcount7(s7) & 1) << 7);
      const float neg_sign = (code & 0x8000u) ? -1.0f : 1.0f;
      const uint8_t rb = rp ? rp[idx8] : 0u;
      float* out = dst_rot + (idx8 << 3);
      for (int j = 0; j < 8; ++j) {
        const float a = static_cast<float>(lut[cb_idx][j]);
        const float sa = ((s8 >> j) & 1u) ? -a : a;
        if (fmt == MIX1_FMT_E8P1B_3125) {
          const float r_sub = ((rb >> j) & 1u) ? 1.0f : 0.0f;
          out[j] = sc_half * neg_sign * (sa - r_sub);
        } else {
          out[j] = sc_half * neg_sign * (sa - 0.5f);
        }
      }
    }
  }
}

static inline void mix1_cpu_dequant_row_unrotated(
    Mix1Format fmt,
    const uint8_t* exp_base,
    int32_t row, int32_t rows, int32_t cols,
    const int8_t lut[256][8],
    const uint32_t sign_mask[4],
    float* dst_unrot) {
  std::vector<float> tmp(static_cast<size_t>(cols));
  mix1_cpu_dequant_row_rot(fmt, exp_base, row, rows, cols, lut, tmp.data());
  for (int b = 0; b < (cols >> 7); ++b) {
    mix1_cpu_ifwht128(tmp.data() + (b << 7), dst_unrot + (b << 7), sign_mask);
  }
}

static inline float mix1_cpu_silu(float x) {
  return x / (1.0f + std::exp(-x));
}

static inline float mix1_cpu_activate(float g, float u, Mix1ActKind act_kind = MIX1_ACT_SWIGLU) {
  if (act_kind == MIX1_ACT_INKLING2_SOFTCAP) {
    const float sc_g = std::tanh(g * (1.0f / kMix1Ink2GateCap)) * kMix1Ink2GateCap;
    const float sig_g = 1.0f / (1.0f + std::exp(-g));
    const float sc_u = std::tanh(u * (1.0f / kMix1Ink2UpCap)) * kMix1Ink2UpCap;
    return sc_g * sig_g * sc_u;
  }
  return mix1_cpu_silu(g) * u;
}

static inline void mix1_cpu_moe_expert_ref(
    Mix1Format gate_fmt, const uint8_t* gate_exp,
    Mix1Format up_fmt,   const uint8_t* up_exp,
    Mix1Format down_fmt, const uint8_t* down_exp,
    int32_t hidden, int32_t inter,
    const int8_t lut[256][8],
    const uint32_t sign_mask[4],
    const float* x_in,
    float* act_out,
    float* y_out,
    Mix1ActKind act_kind = MIX1_ACT_SWIGLU) {
  std::vector<float> x_rot(static_cast<size_t>(hidden));
  for (int b = 0; b < (hidden >> 7); ++b) {
    mix1_cpu_fwht128(x_in + (b << 7), x_rot.data() + (b << 7), sign_mask);
  }
  std::vector<float> w_row(static_cast<size_t>(std::max(hidden, inter)));
  for (int r = 0; r < inter; ++r) {
    mix1_cpu_dequant_row_rot(gate_fmt, gate_exp, r, inter, hidden, lut, w_row.data());
    double dg = 0.0;
    for (int c = 0; c < hidden; ++c) dg += static_cast<double>(w_row[c]) * static_cast<double>(x_rot[c]);
    mix1_cpu_dequant_row_rot(up_fmt, up_exp, r, inter, hidden, lut, w_row.data());
    double du = 0.0;
    for (int c = 0; c < hidden; ++c) du += static_cast<double>(w_row[c]) * static_cast<double>(x_rot[c]);
    act_out[r] = mix1_cpu_activate(static_cast<float>(dg), static_cast<float>(du), act_kind);
  }
  std::vector<float> act_rot(static_cast<size_t>(inter));
  for (int b = 0; b < (inter >> 7); ++b) {
    mix1_cpu_fwht128(act_out + (b << 7), act_rot.data() + (b << 7), sign_mask);
  }
  for (int r = 0; r < hidden; ++r) {
    mix1_cpu_dequant_row_rot(down_fmt, down_exp, r, hidden, inter, lut, w_row.data());
    double dd = 0.0;
    for (int c = 0; c < inter; ++c) dd += static_cast<double>(w_row[c]) * static_cast<double>(act_rot[c]);
    y_out[r] = static_cast<float>(dd);
  }
}

// =============================================================================
// Dual-Target CUDA `sm_121a` + AMD ROCm/HIP `gfx1151` Kernels & Host Pack Manager
// =============================================================================
#if defined(STRATA_GPU)

#ifdef STRATA_HIP_AMD
#define MIX1_LAUNCH_BOUNDS(thr, cuda_blks) __launch_bounds__(thr)
#else
#define MIX1_LAUNCH_BOUNDS(thr, cuda_blks) __launch_bounds__(thr, cuda_blks)
#endif

struct Mix1SignMask4 {
  uint32_t w[4];
};

// 16B async copy bypassing L1 with 256B L2 prefetch hint (sm_80+ / sm_121a) or 128-bit LDS store (HIP)
__device__ __forceinline__ void mix1_cp_async_cg_16_l2(void* smem_dst, const void* gmem_src) {
  ::strata::ptx::cp_async_cg_16_l2(smem_dst, gmem_src);
}

__device__ __forceinline__ void mix1_cp_async_commit() {
  ::strata::ptx::cp_async_commit();
}

template <int N_INFLIGHT>
__device__ __forceinline__ void mix1_cp_async_wait() {
  ::strata::ptx::cp_async_wait<N_INFLIGHT>();
}

__device__ __forceinline__ float mix1_warp_reduce_sum(float v) {
  return ::strata::ptx::warp_sum(v);
}

__device__ __forceinline__ float mix1_halfwarp_reduce_sum(float v) {
  return ::strata::ptx::halfwarp_reduce_sum(v);
}

__device__ __forceinline__ float mix1_silu_f32(float x) {
  return ::strata::mix1_core::silu_f32(x);
}

template <Mix1ActKind ACT_KIND>
__device__ __forceinline__ float mix1_activate_f32(
    float g, float u, float* __restrict__ d_unsafe_excess = nullptr) {
  if (d_unsafe_excess != nullptr) {
    float ex = 0.0f;
    if (!isfinite(g)) ex += 1.0f;
    else if (fabsf(g) > kMix1SafeDomainMax) ex += (fabsf(g) - kMix1SafeDomainMax);
    if (!isfinite(u)) ex += 1.0f;
    else if (fabsf(u) > kMix1SafeDomainMax) ex += (fabsf(u) - kMix1SafeDomainMax);
    if (__builtin_expect(ex > 0.0f, 0)) atomicAdd(d_unsafe_excess, ex);
  }
  if constexpr (ACT_KIND == MIX1_ACT_INKLING2_SOFTCAP) {
    const float sc_g = tanhf(g * (1.0f / kMix1Ink2GateCap)) * kMix1Ink2GateCap;
    const float sig_g = 1.0f / (1.0f + __expf(-g));
    const float sc_u = tanhf(u * (1.0f / kMix1Ink2UpCap)) * kMix1Ink2UpCap;
    return sc_g * sig_g * sc_u;
  } else {
    return mix1_silu_f32(g) * u;
  }
}

__device__ __forceinline__ __half2 mix1_u32_to_h2(uint32_t u) {
  return ::strata::mix1_core::u32_to_h2(u);
}

__device__ __forceinline__ uint32_t mix1_h2_to_u32(__half2 h) {
  return ::strata::mix1_core::h2_to_u32(h);
}

// Exact 1-warp (32 lanes x 4 floats = 128 floats) in-register FWHT128 with Rademacher sign flips.
// Input:  v0..v3 at indices 4*lane + {0,1,2,3} inside a 128-element chunk.
// Output: v0..v3 = ((1/sqrt(128)) * H_128 * (d * in))[4*lane + {0,1,2,3}].
__device__ __forceinline__ void mix1_warp_fwht128_reg(
    float& v0, float& v1, float& v2, float& v3,
    int lane, const Mix1SignMask4& smask) {
  const int widx = lane >> 3;
  const uint32_t mw = (widx == 0) ? smask.w[0]
                    : (widx == 1) ? smask.w[1]
                    : (widx == 2) ? smask.w[2] : smask.w[3];
  const uint32_t d4 = (mw >> ((lane & 7) << 2)) & 0xFu;
  if (d4 & 1u) v0 = -v0;
  if (d4 & 2u) v1 = -v1;
  if (d4 & 4u) v2 = -v2;
  if (d4 & 8u) v3 = -v3;

  // Stage 1 (stride 1)
  const float a0 = v0 + v1;
  const float a1 = v0 - v1;
  const float a2 = v2 + v3;
  const float a3 = v2 - v3;
  // Stage 2 (stride 2)
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

  // Stages 3..7 (strides 4, 8, 16, 32, 64 via 5 warp xor-shuffles)
  #pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    if (lane & mask) {
      v0 = p0 - v0;
      v1 = p1 - v1;
      v2 = p2 - v2;
      v3 = p3 - v3;
    } else {
      v0 = v0 + p0;
      v1 = v1 + p1;
      v2 = v2 + p2;
      v3 = v3 + p3;
    }
  }
  v0 *= kMix1InvSqrt128;
  v1 *= kMix1InvSqrt128;
  v2 *= kMix1InvSqrt128;
  v3 *= kMix1InvSqrt128;
}

// Clamp FP32 to safe FP16 range before packing to __half2
__device__ __forceinline__ __half2 mix1_f32x2_to_h2_clamped(float a, float b) {
  return ::strata::mix1_core::f32x2_to_h2_clamped(a, b);
}

// Standalone optional FWHT128 activation rotator: x_f32 [M, K] -> x_rot_h [M, K] (__half).
// Grid: (M * (K/128) + 7) / 8, Block: 256 (8 warps = 8 blocks of 128 per CTA).
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_fwht128_f32_to_f16(
    const float* __restrict__ x_f32,
    __half* __restrict__ x_rot_h,
    int32_t M, int32_t K,
    Mix1SignMask4 smask) {
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk_idx = static_cast<int>(blockIdx.x) * 8 + wid;
  const int n_blks_per_row = K >> 7;
  const int tot_blks = M * n_blks_per_row;
  if (blk_idx >= tot_blks) return;

  const size_t base4 = static_cast<size_t>(blk_idx) * 32u + static_cast<size_t>(lane);
  const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32) + base4);
  float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
  mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);

  const __half2 h01 = mix1_f32x2_to_h2_clamped(v0, v1);
  const __half2 h23 = mix1_f32x2_to_h2_clamped(v2, v3);
  uint2 out_u2;
  out_u2.x = mix1_h2_to_u32(h01);
  out_u2.y = mix1_h2_to_u32(h23);
  reinterpret_cast<uint2*>(x_rot_h)[base4] = out_u2;
}

// Exact FP32 FWHT128 rotator (for standalone orthogonality & parity verification on GPU).
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_fwht128_f32_to_f32(
    const float* __restrict__ x_f32,
    float* __restrict__ y_rot_f32,
    int32_t M, int32_t K,
    Mix1SignMask4 smask) {
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk_idx = static_cast<int>(blockIdx.x) * 8 + wid;
  const int tot_blks = M * (K >> 7);
  if (blk_idx >= tot_blks) return;
  const size_t base4 = static_cast<size_t>(blk_idx) * 32u + static_cast<size_t>(lane);
  const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32) + base4);
  float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
  mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);
  reinterpret_cast<float4*>(y_rot_f32)[base4] = make_float4(v0, v1, v2, v3);
}

// Exact FP32 inverse FWHT128: x = d * ((1/sqrt(128)) * H_128 * y).
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_ifwht128_f32_to_f32(
    const float* __restrict__ y_rot_f32,
    float* __restrict__ x_out_f32,
    int32_t M, int32_t K,
    Mix1SignMask4 smask) {
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk_idx = static_cast<int>(blockIdx.x) * 8 + wid;
  const int tot_blks = M * (K >> 7);
  if (blk_idx >= tot_blks) return;
  const size_t base4 = static_cast<size_t>(blk_idx) * 32u + static_cast<size_t>(lane);
  const float4 yv = __ldg(reinterpret_cast<const float4*>(y_rot_f32) + base4);
  float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
  const Mix1SignMask4 zero_mask{{0u, 0u, 0u, 0u}};
  mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, zero_mask);
  const int widx = lane >> 3;
  const uint32_t mw = (widx == 0) ? smask.w[0]
                    : (widx == 1) ? smask.w[1]
                    : (widx == 2) ? smask.w[2] : smask.w[3];
  const uint32_t d4 = (mw >> ((lane & 7) << 2)) & 0xFu;
  if (d4 & 1u) v0 = -v0;
  if (d4 & 2u) v1 = -v1;
  if (d4 & 4u) v2 = -v2;
  if (d4 & 8u) v3 = -v3;
  reinterpret_cast<float4*>(x_out_f32)[base4] = make_float4(v0, v1, v2, v3);
}

// Decode ONE 16-bit E8P codeword (+ optional 8-bit residual for E8P+1b) into 4 __half2 registers (8 weights).
// Uses ONE single 128-bit SMEM load from s_e8p_h2[256] (4 KiB total)!
template <bool IS_1B>
__device__ __forceinline__ void mix1_decode_e8p_u16_h2(
    uint32_t code,
    uint32_t rbyte,
    const uint4* __restrict__ s_e8p_h2,
    __half2 out_wh[4]) {
  ::strata::mix1_core::decode_e8p_u16_h2<IS_1B, false>(code, rbyte, s_e8p_h2, out_wh);
}

// Standalone E8P / E8P+1b GPU dequantizer (for bit-exact codebook decode verification vs CPU reference).
template <bool IS_1B>
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_dequant_rot_f32(
    const uint8_t* __restrict__ exp_base,
    const uint4*   __restrict__ d_e8p_h2,
    int32_t rows, int32_t cols,
    float* __restrict__ dst_rot_f32) {
  alignas(16) __shared__ uint4 s_e8p_h2[256];
  const int tid = static_cast<int>(threadIdx.x);
  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);
  __syncthreads();

  const int g8_per_row = cols >> 3;
  const int tot_g8 = rows * g8_per_row;
  const int idx = static_cast<int>(blockIdx.x) * 256 + tid;
  if (idx >= tot_g8) return;

  const int r = idx / g8_per_row;
  const int g = idx - r * g8_per_row;
  const int b128 = g >> 4;
  const uint64_t q_plane = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols >> 2);
  const uint64_t r_plane = IS_1B ? (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols >> 3)) : 0ULL;
  const uint16_t code = reinterpret_cast<const uint16_t*>(exp_base)[static_cast<size_t>(r) * g8_per_row + g];
  const uint8_t  rb   = IS_1B ? exp_base[q_plane + static_cast<size_t>(r) * g8_per_row + g] : 0u;
  const __half   sh   = reinterpret_cast<const __half*>(exp_base + q_plane + r_plane)[static_cast<size_t>(r) * (cols >> 7) + b128];
  const float sc = __half2float(sh);

  __half2 wh[4];
  mix1_decode_e8p_u16_h2<IS_1B>(code, rb, s_e8p_h2, wh);
  float* out = dst_rot_f32 + static_cast<size_t>(idx) * 8u;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(wh[j]);
    out[2 * j + 0] = f.x * sc;
    out[2 * j + 1] = f.y * sc;
  }
}

// =============================================================================
// Kernel 1: M=1 Fused FWHT128 + Gate||Up + SwiGLU/Softcap (2-Stage cp.async / LDS)
// Grid: 1D wave-aligned persistent grid (192 CTAs GB10 / 160 CTAs gfx1151, ZERO tail wave!),
// Block: 256 (8 warps = 4 gate + 4 up rows/tile).
//   - Supports BOTH Qwen4 (MAX_H=2048) AND Inkling-2 (MAX_H=2560, hidden=2304).
//   - SMEM/LDS: <= 25.2 KiB (MAX_H=2560), 0 register spills on sm_121a & gfx1151!
// =============================================================================
template <bool GATE_1B, bool UP_1B, int MAX_H = 2048, Mix1ActKind ACT_KIND = MIX1_ACT_SWIGLU>
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_moe_gate_up_swiglu_m1(
    const uint8_t* __restrict__ gate_base, uint64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   uint64_t up_exp_bytes,
    const uint4*   __restrict__ d_e8p_h2,
    const int32_t* __restrict__ sel_ids,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float*  __restrict__ x_f32,
    const __half* __restrict__ x_rot_h, // optional pre-rotated [1, hidden]; nullptr => fused in-CTA FWHT128!
    float* __restrict__ act_f32,
    Mix1SignMask4 smask,
    float* __restrict__ d_unsafe_excess = nullptr) {
  static_assert((MAX_H % 512) == 0, "MAX_H must be a multiple of 512");
  constexpr int MAX_KT = MAX_H / 512;
  constexpr int GATE_RB_MAX = (MAX_H / 4) + (GATE_1B ? (MAX_H / 8) : 0) + (MAX_H / 64);
  constexpr int UP_RB_MAX   = (MAX_H / 4) + (UP_1B   ? (MAX_H / 8) : 0) + (MAX_H / 64);
  constexpr int HALF_G_BYTES = 4 * GATE_RB_MAX;
  constexpr int STAGE_BYTES  = HALF_G_BYTES + 4 * UP_RB_MAX;

  const int r_tiles = inter >> 2;
  int active_sub = 0;
  for (int i = 0; i < K_exp; ++i) {
    if (sel_ids[i] >= 0) ++active_sub;
    else break;
  }
  const int tot_tiles = active_sub * r_tiles;
  const int cta_id = static_cast<int>(blockIdx.x);
  const int n_ctas = static_cast<int>(gridDim.x);
  if (cta_id >= tot_tiles) return;

  alignas(16) __shared__ uint4   s_e8p_h2[256];           // 4,096 B
  alignas(16) __shared__ uint8_t s_gu[2][STAGE_BYTES];    // 8,704 B (2.125) .. 12,800 B (3.125)
  alignas(16) __shared__ __half2 s_xh2[MAX_KT][8][32];    // 4,096 B for H=2048
  __shared__ float s_up[4];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int t128 = tid & 127;
  const bool is_u = (tid >= 128);

  // 1. Load 4 KiB E8P FP16x8 LUT into SMEM (1 uint4 per thread!)
  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);

  // 2. Load & rotate x into s_xh2 ONCE per CTA (fused 1-warp FWHT128 or direct load from x_rot_h)
  const int n_b128 = hidden >> 7;
  if (x_rot_h != nullptr) {
    const int cols8 = hidden >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x_rot_h);
    for (int j = tid; j < cols8; j += 256) {
      const int k16 = j >> 1;
      const int kt  = k16 >> 5;
      const int sl  = k16 & 31;
      const int sp  = (j & 1) << 2;
      const uint4 xv = __ldg(x8 + j);
      s_xh2[kt][sp + 0][sl] = mix1_u32_to_h2(xv.x);
      s_xh2[kt][sp + 1][sl] = mix1_u32_to_h2(xv.y);
      s_xh2[kt][sp + 2][sl] = mix1_u32_to_h2(xv.z);
      s_xh2[kt][sp + 3][sl] = mix1_u32_to_h2(xv.w);
    }
  } else {
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);
    for (int b128 = wid; b128 < n_b128; b128 += 8) {
      const float4 xv = __ldg(x4 + (b128 << 5) + lane);
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);
      const int k16 = (b128 << 3) + (lane >> 2);
      const int kt  = k16 >> 5;
      const int sl  = k16 & 31;
      const int sp  = (lane & 3) << 1;
      s_xh2[kt][sp + 0][sl] = mix1_f32x2_to_h2_clamped(v0, v1);
      s_xh2[kt][sp + 1][sl] = mix1_f32x2_to_h2_clamped(v2, v3);
    }
  }

  const int q_rb = hidden >> 2;
  const int r_rb = hidden >> 3;
  const int s_rb = hidden >> 6;
  const int q_u4_4 = (4 * q_rb) >> 4;
  const int r_u4_4 = (4 * r_rb) >> 4;
  const int s_u4_4 = (4 * s_rb) >> 4;
  const uint64_t q_plane_b = static_cast<uint64_t>(inter) * static_cast<uint64_t>(q_rb);
  const uint64_t r_plane_g = GATE_1B ? (static_cast<uint64_t>(inter) * static_cast<uint64_t>(r_rb)) : 0ULL;
  const uint64_t r_plane_u = UP_1B   ? (static_cast<uint64_t>(inter) * static_cast<uint64_t>(r_rb)) : 0ULL;
  const bool my_1b = is_u ? UP_1B : GATE_1B;
  const uint64_t my_r_plane = is_u ? r_plane_u : r_plane_g;

  // Partition contiguous tile ranges per CTA so consecutive tiles stay inside the same expert (L2 locality!)
  const int t_start = (cta_id * tot_tiles) / n_ctas;
  const int t_end   = ((cta_id + 1) * tot_tiles) / n_ctas;
  if (t_start >= t_end) return;

  auto issue_tile = [&](int tile, int st) {
    const int k_slot = tile / r_tiles;
    const int rt     = tile - k_slot * r_tiles;
    const int eid    = sel_ids[k_slot];
    const int row0   = rt << 2;
    uint8_t* dst = s_gu[st] + (is_u ? HALF_G_BYTES : 0);
    if (eid >= 0) {
      const uint8_t* exp_p = is_u
          ? (up_base   + static_cast<uint64_t>(eid) * up_exp_bytes)
          : (gate_base + static_cast<uint64_t>(eid) * gate_exp_bytes);
      const uint8_t* q_src = exp_p + static_cast<uint64_t>(row0) * q_rb;
      for (int i = t128; i < q_u4_4; i += 128) {
        mix1_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      }
      int off = 4 * q_rb;
      if (my_1b) {
        const uint8_t* r_src = exp_p + q_plane_b + static_cast<uint64_t>(row0) * r_rb;
        for (int i = t128; i < r_u4_4; i += 128) {
          mix1_cp_async_cg_16_l2(dst + off + (i << 4), r_src + (i << 4));
        }
        off += 4 * r_rb;
      }
      const uint8_t* s_src = exp_p + q_plane_b + my_r_plane + static_cast<uint64_t>(row0) * s_rb;
      for (int i = t128; i < s_u4_4; i += 128) {
        mix1_cp_async_cg_16_l2(dst + off + (i << 4), s_src + (i << 4));
      }
    }
    mix1_cp_async_commit();
  };

  issue_tile(t_start, 0);
  int st = 0;
  const int n_k16 = hidden >> 4;
  const int n_kt  = (n_k16 + 31) >> 5;

  for (int tile = t_start; tile < t_end; ++tile) {
    if (tile + 1 < t_end) {
      issue_tile(tile + 1, st ^ 1);
      mix1_cp_async_wait<1>();
    } else {
      mix1_cp_async_wait<0>();
    }
    __syncthreads();

    const int k_slot = tile / r_tiles;
    const int rt     = tile - k_slot * r_tiles;
    const int eid    = sel_ids[k_slot];
    if (eid >= 0) {
      const int w4 = wid & 3;
      const bool warp_u = (wid >= 4);
      const uint8_t* half_p = s_gu[st] + (warp_u ? HALF_G_BYTES : 0);
      const uint8_t* qp = half_p + w4 * q_rb;
      const bool w_1b = warp_u ? UP_1B : GATE_1B;
      const uint8_t* rp = w_1b ? (half_p + 4 * q_rb + w4 * r_rb) : nullptr;
      const __half*  sp = reinterpret_cast<const __half*>(
          half_p + 4 * q_rb + (w_1b ? (4 * r_rb) : 0) + w4 * s_rb);

      float acc = 0.0f;
      for (int kt = 0; kt < n_kt; ++kt) {
        const int k_blk = (kt << 5) + lane;
        if (k_blk < n_k16) {
          const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + (k_blk << 2));
          const uint32_t r2 = w_1b ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp + (k_blk << 1))) : 0u;
          const float sc = __half2float(sp[(kt << 2) + (lane >> 3)]);

          __half2 wh0[4], wh1[4];
          if (warp_u) {
            mix1_decode_e8p_u16_h2<UP_1B>(q2 & 0xFFFFu, r2 & 0xFFu, s_e8p_h2, wh0);
            mix1_decode_e8p_u16_h2<UP_1B>(q2 >> 16,     r2 >> 8,    s_e8p_h2, wh1);
          } else {
            mix1_decode_e8p_u16_h2<GATE_1B>(q2 & 0xFFFFu, r2 & 0xFFu, s_e8p_h2, wh0);
            mix1_decode_e8p_u16_h2<GATE_1B>(q2 >> 16,     r2 >> 8,    s_e8p_h2, wh1);
          }

          __half2 hd = __hmul2(wh0[0], s_xh2[kt][0][lane]);
          hd = __hfma2(wh0[1], s_xh2[kt][1][lane], hd);
          hd = __hfma2(wh0[2], s_xh2[kt][2][lane], hd);
          hd = __hfma2(wh0[3], s_xh2[kt][3][lane], hd);
          hd = __hfma2(wh1[0], s_xh2[kt][4][lane], hd);
          hd = __hfma2(wh1[1], s_xh2[kt][5][lane], hd);
          hd = __hfma2(wh1[2], s_xh2[kt][6][lane], hd);
          hd = __hfma2(wh1[3], s_xh2[kt][7][lane], hd);
          const float2 df = __half22float2(hd);
          acc = fmaf(df.x + df.y, sc, acc);
        }
      }

      const float v = mix1_warp_reduce_sum(acc);
      if (lane == 0 && warp_u) s_up[w4] = v;
      __syncthreads();
      if (lane == 0 && !warp_u) {
        act_f32[static_cast<size_t>(k_slot) * inter + (rt << 2) + w4] =
            mix1_activate_f32<ACT_KIND>(v, s_up[w4], d_unsafe_excess);
      }
    }
    st ^= 1;
    if (tile + 1 < t_end) __syncthreads();
  }
}

// =============================================================================
// Kernel 2: M=1 Fused FWHT128 + Down Projection (+ Optional Weighted Accumulate)
// Grid: dim3(n_blocks_x, K_exp) where n_blocks_x = 12 (GB10) / 10 (gfx1151)
//   - Supports BOTH Qwen4 (MAX_INTER=512) AND Inkling-2 (MAX_INTER=1280, inter=1152).
//   - SMEM/LDS: <= 22.6 KiB, 0 register spills on sm_121a & gfx1151!
// =============================================================================
template <bool DOWN_1B, int MAX_INTER = 512>
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_moe_down_proj_m1(
    const uint8_t* __restrict__ down_base, uint64_t down_exp_bytes,
    const uint4*   __restrict__ d_e8p_h2,
    const int32_t* __restrict__ sel_ids,
    const float*   __restrict__ sel_weights, // nullptr => write moe_down_tmp; non-null => weighted atomicAdd to moe_out_acc!
    int32_t K_exp, int32_t hidden, int32_t inter,
    const float*   __restrict__ act_f32,
    float* __restrict__ moe_down_tmp,
    float* __restrict__ moe_out_acc,
    Mix1SignMask4 smask) {
  static_assert((MAX_INTER % 256) == 0, "MAX_INTER must be a multiple of 256");
  constexpr int MAX_KT = MAX_INTER / 256;
  constexpr int DOWN_RB_MAX = (MAX_INTER / 4) + (DOWN_1B ? (MAX_INTER / 8) : 0) + (MAX_INTER / 64);

  const int k_slot = static_cast<int>(blockIdx.y);
  if (k_slot >= K_exp) return;
  const int eid = sel_ids[k_slot];
  if (eid < 0) return;

  const int tot_rt = hidden >> 4; // hidden / 16
  const int bx     = static_cast<int>(blockIdx.x);
  const int gx     = static_cast<int>(gridDim.x);
  const int rt0    = (bx * tot_rt) / gx;
  const int rt1    = ((bx + 1) * tot_rt) / gx;
  if (rt0 >= rt1) return;

  alignas(16) __shared__ uint4   s_e8p_h2[256];              // 4,096 B
  alignas(16) __shared__ uint8_t s_w[2][16 * DOWN_RB_MAX];   // 4,352 B (2.125) .. 6,400 B (3.125)
  alignas(16) __shared__ __half2 s_xh2[MAX_KT][8][16];       // 1,024 B for inter=512

  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;

  // 1. Load 4 KiB E8P LUT into SMEM
  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);

  // 2. Fused in-CTA FWHT128 on act_f32[k_slot, 0..inter-1] (warps 0..n_b128-1)
  const int n_b128 = inter >> 7;
  const float4* a4 = reinterpret_cast<const float4*>(act_f32 + static_cast<size_t>(k_slot) * inter);
  for (int b128 = wid; b128 < n_b128; b128 += 8) {
    const float4 xv = __ldg(a4 + (b128 << 5) + lane);
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);
    const int k16 = (b128 << 3) + (lane >> 2);
    const int kt  = k16 >> 4;
    const int sl  = k16 & 15;
    const int sp  = (lane & 3) << 1;
    s_xh2[kt][sp + 0][sl] = mix1_f32x2_to_h2_clamped(v0, v1);
    s_xh2[kt][sp + 1][sl] = mix1_f32x2_to_h2_clamped(v2, v3);
  }

  const int q_rb = inter >> 2;
  const int r_rb = inter >> 3;
  const int s_rb = inter >> 6;
  const int q_u4_16 = (16 * q_rb) >> 4;
  const int r_u4_16 = (16 * r_rb) >> 4;
  const int s_u4_16 = (16 * s_rb) >> 4;
  const uint64_t q_plane_b = static_cast<uint64_t>(hidden) * static_cast<uint64_t>(q_rb);
  const uint64_t r_plane_b = DOWN_1B ? (static_cast<uint64_t>(hidden) * static_cast<uint64_t>(r_rb)) : 0ULL;
  const uint8_t* d_exp = down_base + static_cast<uint64_t>(eid) * down_exp_bytes;
  const float sw = (sel_weights != nullptr) ? sel_weights[k_slot] : 1.0f;

  // Issue Q, R, S cp.async in parallel across distinct thread slices (0..127: Q, 128..191: R, 192..199: S for inter=512!)
  auto issue_w = [&](int rt, int st) {
    const int row0 = rt << 4;
    uint8_t* dst = s_w[st];
    const uint8_t* q_src = d_exp + static_cast<uint64_t>(row0) * q_rb;
    const uint8_t* r_src = d_exp + q_plane_b + static_cast<uint64_t>(row0) * r_rb;
    const uint8_t* s_src = d_exp + q_plane_b + r_plane_b + static_cast<uint64_t>(row0) * s_rb;
    const int tot_u4 = q_u4_16 + (DOWN_1B ? r_u4_16 : 0) + s_u4_16;
    for (int i = tid; i < tot_u4; i += 256) {
      if (i < q_u4_16) {
        mix1_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      } else if (DOWN_1B && i < q_u4_16 + r_u4_16) {
        const int j = i - q_u4_16;
        mix1_cp_async_cg_16_l2(dst + (16 * q_rb) + (j << 4), r_src + (j << 4));
      } else {
        const int j = i - q_u4_16 - (DOWN_1B ? r_u4_16 : 0);
        const int s_off = 16 * q_rb + (DOWN_1B ? (16 * r_rb) : 0);
        mix1_cp_async_cg_16_l2(dst + s_off + (j << 4), s_src + (j << 4));
      }
    }
    mix1_cp_async_commit();
  };

  issue_w(rt0, 0);
  int st = 0;
  const int n_k16 = inter >> 4;
  const int n_kt  = (n_k16 + 15) >> 4;

  for (int rt = rt0; rt < rt1; ++rt) {
    if (rt + 1 < rt1) {
      issue_w(rt + 1, st ^ 1);
      mix1_cp_async_wait<1>();
    } else {
      mix1_cp_async_wait<0>();
    }
    __syncthreads();

    const uint8_t* qp = s_w[st] + hw * q_rb;
    const uint8_t* rp = DOWN_1B ? (s_w[st] + 16 * q_rb + hw * r_rb) : nullptr;
    const __half*  sp = reinterpret_cast<const __half*>(
        s_w[st] + 16 * q_rb + (DOWN_1B ? (16 * r_rb) : 0) + hw * s_rb);

    float acc = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < MAX_KT; ++kt) {
      if (kt < n_kt) {
        const int k_blk = (kt << 4) + lane16;
        if (k_blk < n_k16) {
          const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + (k_blk << 2));
          const uint32_t r2 = DOWN_1B ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp + (k_blk << 1))) : 0u;
          const float sc = __half2float(sp[(kt << 1) + (lane16 >> 3)]);

          __half2 wh0[4], wh1[4];
          mix1_decode_e8p_u16_h2<DOWN_1B>(q2 & 0xFFFFu, r2 & 0xFFu, s_e8p_h2, wh0);
          mix1_decode_e8p_u16_h2<DOWN_1B>(q2 >> 16,     r2 >> 8,    s_e8p_h2, wh1);

          __half2 hd = __hmul2(wh0[0], s_xh2[kt][0][lane16]);
          hd = __hfma2(wh0[1], s_xh2[kt][1][lane16], hd);
          hd = __hfma2(wh0[2], s_xh2[kt][2][lane16], hd);
          hd = __hfma2(wh0[3], s_xh2[kt][3][lane16], hd);
          hd = __hfma2(wh1[0], s_xh2[kt][4][lane16], hd);
          hd = __hfma2(wh1[1], s_xh2[kt][5][lane16], hd);
          hd = __hfma2(wh1[2], s_xh2[kt][6][lane16], hd);
          hd = __hfma2(wh1[3], s_xh2[kt][7][lane16], hd);
          const float2 df = __half22float2(hd);
          acc = fmaf(df.x + df.y, sc, acc);
        }
      }
    }

    const float v = mix1_halfwarp_reduce_sum(acc);
    if (lane16 == 0) {
      const int r = (rt << 4) + hw;
      if (moe_out_acc != nullptr) {
        atomicAdd(moe_out_acc + r, v * sw);
      } else {
        moe_down_tmp[static_cast<size_t>(k_slot) * hidden + r] = v;
      }
    }
    st ^= 1;
    if (rt + 1 < rt1) __syncthreads();
  }
}

// =============================================================================
// Kernel 3: Grouped Batch (M >= 1: M=4..64) Fused Gate||Up + SwiGLU / Softcap
// Grid: dim3((inter + 63) / 64, max_groups), Block: 256
//   - Amortizes every weight read across up to BM=4 tokens routed to the same expert!
//   - Supports BOTH Qwen4 (MAX_H=2048) AND Inkling-2 (MAX_H=2560, hidden=2304).
//   - SMEM/LDS: <= 40.6 KiB (MAX_H=2560), 0 register spills on sm_121a & gfx1151!
// =============================================================================
template <bool GATE_1B, bool UP_1B, int MAX_H = 2048, Mix1ActKind ACT_KIND = MIX1_ACT_SWIGLU>
__global__ MIX1_LAUNCH_BOUNDS(256, 2)
void k_mix1_moe_gate_up_swiglu_grouped(
    const uint8_t* __restrict__ gate_base, uint64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   uint64_t up_exp_bytes,
    const uint4*   __restrict__ d_e8p_h2,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float*  __restrict__ x_f32,
    const __half* __restrict__ x_rot_h, // pre-rotated [M, hidden] or nullptr (in-CTA FWHT128)
    float* __restrict__ act_f32,
    Mix1SignMask4 smask,
    float* __restrict__ d_unsafe_excess = nullptr) {
  static_assert((MAX_H % 512) == 0, "MAX_H must be a multiple of 512");
  constexpr int MAX_KT = MAX_H / 512;
#ifndef STRATA_HIP_AMD
  constexpr int GATE_RB_MAX = (MAX_H / 4) + (GATE_1B ? (MAX_H / 8) : 0) + (MAX_H / 64);
  constexpr int UP_RB_MAX   = (MAX_H / 4) + (UP_1B   ? (MAX_H / 8) : 0) + (MAX_H / 64);
  constexpr int HALF_G_BYTES = 4 * GATE_RB_MAX;
  constexpr int STAGE_BYTES  = HALF_G_BYTES + 4 * UP_RB_MAX;
#endif

  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int r_base = static_cast<int>(blockIdx.x) * 64;
  if (r_base >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  alignas(16) __shared__ uint4   s_e8p_h2[256];              // 4,096 B
#ifndef STRATA_HIP_AMD
  alignas(16) __shared__ uint8_t s_gu[2][STAGE_BYTES];       // 8,704 .. 12,800 B (cp.async)
#endif
  alignas(16) __shared__ __half2 s_xh2[4][MAX_KT][8][32];    // 16,384 .. 20,480 B (BM <= 4)
  __shared__ float   s_up[4][4];
  __shared__ int32_t s_e[4];
  __shared__ int32_t s_tm[4];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
#ifndef STRATA_HIP_AMD
  const int t128 = tid & 127;
#endif
  const bool is_u = (tid >= 128);

  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);

  const int q_rb = hidden >> 2;
  const int r_rb = hidden >> 3;
  const int s_rb = hidden >> 6;
#ifndef STRATA_HIP_AMD
  const int q_u4_4 = (4 * q_rb) >> 4;
  const int r_u4_4 = (4 * r_rb) >> 4;
  const int s_u4_4 = (4 * s_rb) >> 4;
#endif
  const uint64_t q_plane_b = static_cast<uint64_t>(inter) * static_cast<uint64_t>(q_rb);
  const uint64_t r_plane_g = GATE_1B ? (static_cast<uint64_t>(inter) * static_cast<uint64_t>(r_rb)) : 0ULL;
  const uint64_t r_plane_u = UP_1B   ? (static_cast<uint64_t>(inter) * static_cast<uint64_t>(r_rb)) : 0ULL;

  const int off_g = grp_off[g];
  const int eid   = grp_eid[g];
  const uint8_t* g_exp = gate_base + static_cast<uint64_t>(eid) * gate_exp_bytes;
  const uint8_t* u_exp = up_base   + static_cast<uint64_t>(eid) * up_exp_bytes;
  const uint8_t* exp_p = is_u ? u_exp : g_exp;
#ifndef STRATA_HIP_AMD
  const bool my_1b     = is_u ? UP_1B : GATE_1B;
#endif
  const uint64_t my_r_plane = is_u ? r_plane_u : r_plane_g;

  const int n_rt = min(16, (inter - r_base) >> 2);
  if (n_rt <= 0) return;
  const int n_k16 = hidden >> 4;
  const int n_kt  = (n_k16 + 31) >> 5;
  const int n_b128 = hidden >> 7;
  const int cols4 = hidden >> 2;
  const int cols8 = hidden >> 3;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  const uint4*  x8 = reinterpret_cast<const uint4*>(x_rot_h);

#ifndef STRATA_HIP_AMD
  auto issue_tile = [&](int it, int st) {
    const int row0 = r_base + (it << 2);
    uint8_t* dst = s_gu[st] + (is_u ? HALF_G_BYTES : 0);
    const uint8_t* q_src = exp_p + static_cast<uint64_t>(row0) * q_rb;
    for (int i = t128; i < q_u4_4; i += 128) {
      mix1_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
    }
    int off = 4 * q_rb;
    if (my_1b) {
      const uint8_t* r_src = exp_p + q_plane_b + static_cast<uint64_t>(row0) * r_rb;
      for (int i = t128; i < r_u4_4; i += 128) {
        mix1_cp_async_cg_16_l2(dst + off + (i << 4), r_src + (i << 4));
      }
      off += 4 * r_rb;
    }
    const uint8_t* s_src = exp_p + q_plane_b + my_r_plane + static_cast<uint64_t>(row0) * s_rb;
    for (int i = t128; i < s_u4_4; i += 128) {
      mix1_cp_async_cg_16_l2(dst + off + (i << 4), s_src + (i << 4));
    }
    mix1_cp_async_commit();
  };
#endif

  auto run_chunk = [&](auto bm_tag, int rem) {
    constexpr int BM = decltype(bm_tag)::value;
    if (x_rot_h != nullptr) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint4* xrow = x8 + static_cast<size_t>(s_tm[m]) * cols8;
        for (int j = tid; j < cols8; j += 256) {
          const int k16 = j >> 1;
          const int kt  = k16 >> 5;
          const int sl  = k16 & 31;
          const int sp  = (j & 1) << 2;
          const uint4 xv = __ldg(xrow + j);
          s_xh2[m][kt][sp + 0][sl] = mix1_u32_to_h2(xv.x);
          s_xh2[m][kt][sp + 1][sl] = mix1_u32_to_h2(xv.y);
          s_xh2[m][kt][sp + 2][sl] = mix1_u32_to_h2(xv.z);
          s_xh2[m][kt][sp + 3][sl] = mix1_u32_to_h2(xv.w);
        }
      }
    } else {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float4* xrow = x4 + static_cast<size_t>(s_tm[m]) * cols4;
        for (int b128 = wid; b128 < n_b128; b128 += 8) {
          const float4 xv = __ldg(xrow + (b128 << 5) + lane);
          float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
          mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);
          const int k16 = (b128 << 3) + (lane >> 2);
          const int kt  = k16 >> 5;
          const int sl  = k16 & 31;
          const int sp  = (lane & 3) << 1;
          s_xh2[m][kt][sp + 0][sl] = mix1_f32x2_to_h2_clamped(v0, v1);
          s_xh2[m][kt][sp + 1][sl] = mix1_f32x2_to_h2_clamped(v2, v3);
        }
      }
    }

#ifndef STRATA_HIP_AMD
    issue_tile(0, 0);
    int st = 0;
#else
    __syncthreads();
#endif
    for (int it = 0; it < n_rt; ++it) {
#ifndef STRATA_HIP_AMD
      if (it + 1 < n_rt) {
        issue_tile(it + 1, st ^ 1);
        mix1_cp_async_wait<1>();
      } else {
        mix1_cp_async_wait<0>();
      }
      __syncthreads();
#endif

      const int w4 = wid & 3;
      const bool warp_u = (wid >= 4);
      const bool w_1b = warp_u ? UP_1B : GATE_1B;
#ifdef STRATA_HIP_AMD
      const int row_g = r_base + (it << 2) + w4;
      const uint8_t* qp = exp_p + static_cast<uint64_t>(row_g) * q_rb;
      const uint8_t* rp = w_1b ? (exp_p + q_plane_b + static_cast<uint64_t>(row_g) * r_rb) : nullptr;
      const __half*  sp = reinterpret_cast<const __half*>(
          exp_p + q_plane_b + my_r_plane + static_cast<uint64_t>(row_g) * s_rb);
#else
      const uint8_t* half_p = s_gu[st] + (warp_u ? HALF_G_BYTES : 0);
      const uint8_t* qp = half_p + w4 * q_rb;
      const uint8_t* rp = w_1b ? (half_p + 4 * q_rb + w4 * r_rb) : nullptr;
      const __half*  sp = reinterpret_cast<const __half*>(
          half_p + 4 * q_rb + (w_1b ? (4 * r_rb) : 0) + w4 * s_rb);
#endif

      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      for (int kt = 0; kt < n_kt; ++kt) {
        const int k_blk = (kt << 5) + lane;
        if (k_blk < n_k16) {
#ifdef STRATA_HIP_AMD
          const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(qp + (k_blk << 2)));
          const uint32_t r2 = w_1b ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(rp + (k_blk << 1)))) : 0u;
          const float sc = __half2float(__ldg(sp + (kt << 2) + (lane >> 3)));
#else
          const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + (k_blk << 2));
          const uint32_t r2 = w_1b ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp + (k_blk << 1))) : 0u;
          const float sc = __half2float(sp[(kt << 2) + (lane >> 3)]);
#endif

          __half2 wh0[4], wh1[4];
          if (warp_u) {
            mix1_decode_e8p_u16_h2<UP_1B>(q2 & 0xFFFFu, r2 & 0xFFu, s_e8p_h2, wh0);
            mix1_decode_e8p_u16_h2<UP_1B>(q2 >> 16,     r2 >> 8,    s_e8p_h2, wh1);
          } else {
            mix1_decode_e8p_u16_h2<GATE_1B>(q2 & 0xFFFFu, r2 & 0xFFu, s_e8p_h2, wh0);
            mix1_decode_e8p_u16_h2<GATE_1B>(q2 >> 16,     r2 >> 8,    s_e8p_h2, wh1);
          }

          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            __half2 hd = __hmul2(wh0[0], s_xh2[m][kt][0][lane]);
            hd = __hfma2(wh0[1], s_xh2[m][kt][1][lane], hd);
            hd = __hfma2(wh0[2], s_xh2[m][kt][2][lane], hd);
            hd = __hfma2(wh0[3], s_xh2[m][kt][3][lane], hd);
            hd = __hfma2(wh1[0], s_xh2[m][kt][4][lane], hd);
            hd = __hfma2(wh1[1], s_xh2[m][kt][5][lane], hd);
            hd = __hfma2(wh1[2], s_xh2[m][kt][6][lane], hd);
            hd = __hfma2(wh1[3], s_xh2[m][kt][7][lane], hd);
            const float2 df = __half22float2(hd);
            acc[m] = fmaf(df.x + df.y, sc, acc[m]);
          }
        }
      }

      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = mix1_warp_reduce_sum(acc[m]);
        acc[m] = v;
        if (lane == 0 && warp_u) s_up[m][w4] = v;
      }
      __syncthreads();
      if (lane == 0 && !warp_u) {
        const int r = r_base + (it << 2) + w4;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < rem) {
            act_f32[static_cast<size_t>(s_e[m]) * inter + r] =
                mix1_activate_f32<ACT_KIND>(acc[m], s_up[m][w4], d_unsafe_excess);
          }
        }
      }
#ifndef STRATA_HIP_AMD
      st ^= 1;
#endif
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev = sorted_entry[off_g + idx];
      s_e[tid]  = ev;
      s_tm[tid] = ev / K_exp;
    }
    __syncthreads();
    if (rem == 1)      run_chunk(std::integral_constant<int, 1>{}, 1);
    else if (rem == 2) run_chunk(std::integral_constant<int, 2>{}, 2);
    else if (rem == 3) run_chunk(std::integral_constant<int, 3>{}, 3);
    else               run_chunk(std::integral_constant<int, 4>{}, 4);
    if (base + 4 < cnt) __syncthreads();
  }
}

// =============================================================================
// Kernel 4: Grouped Batch (M >= 1) Fused FWHT128 + Down Projection (+ Weighted Acc)
// Grid: dim3((hidden + 255) / 256, max_groups), Block: 256 (16 half-warps = 16 rows/tile)
//   - Amortizes every weight read across up to BM=8 tokens routed to the same expert!
//   - Supports BOTH Qwen4 (MAX_INTER=512) AND Inkling-2 (MAX_INTER=1280, inter=1152).
//   - SMEM/LDS: <= 40.6 KiB (MAX_INTER=1280), 0 register spills on sm_121a & gfx1151!
// =============================================================================
template <bool DOWN_1B, int MAX_INTER = 512>
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_moe_down_proj_grouped(
    const uint8_t* __restrict__ down_base, uint64_t down_exp_bytes,
    const uint4*   __restrict__ d_e8p_h2,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32,
    float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    int32_t K_exp,
    float* __restrict__ moe_out_acc,
    Mix1SignMask4 smask) {
  static_assert((MAX_INTER % 256) == 0, "MAX_INTER must be a multiple of 256");
  constexpr int MAX_KT = MAX_INTER / 256;
#ifndef STRATA_HIP_AMD
  constexpr int DOWN_RB_MAX = (MAX_INTER / 4) + (DOWN_1B ? (MAX_INTER / 8) : 0) + (MAX_INTER / 64);
#endif

  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int r_base = static_cast<int>(blockIdx.x) * 256;
  if (r_base >= hidden) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  alignas(16) __shared__ uint4   s_e8p_h2[256];              // 4,096 B
#ifndef STRATA_HIP_AMD
  alignas(16) __shared__ uint8_t s_w[2][16 * DOWN_RB_MAX];   // 4,352 .. 16,000 B (cp.async)
#endif
  alignas(16) __shared__ __half2 s_xh2[8][MAX_KT][8][16];    // 8,192 .. 20,480 B (BM <= 8)
  __shared__ int32_t s_em[8];
  __shared__ int32_t s_tok[8];
  __shared__ float   s_sw[8];

  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;

  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);

  const int q_rb = inter >> 2;
  const int r_rb = inter >> 3;
  const int s_rb = inter >> 6;
#ifndef STRATA_HIP_AMD
  const int q_u4_16 = (16 * q_rb) >> 4;
  const int r_u4_16 = (16 * r_rb) >> 4;
  const int s_u4_16 = (16 * s_rb) >> 4;
#endif
  const uint64_t q_plane_b = static_cast<uint64_t>(hidden) * static_cast<uint64_t>(q_rb);
  const uint64_t r_plane_b = DOWN_1B ? (static_cast<uint64_t>(hidden) * static_cast<uint64_t>(r_rb)) : 0ULL;

  const int off_g = grp_off[g];
  const int eid   = grp_eid[g];
  const uint8_t* d_exp = down_base + static_cast<uint64_t>(eid) * down_exp_bytes;

  const int n_rt   = min(16, (hidden - r_base) >> 4);
  if (n_rt <= 0) return;
  const int n_k16  = inter >> 4;
  const int n_kt   = (n_k16 + 15) >> 4;
  const int n_b128 = inter >> 7;
  const int inter4 = inter >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(act_f32);

#ifndef STRATA_HIP_AMD
  auto issue_w = [&](int it, int st) {
    const int row0 = r_base + (it << 4);
    uint8_t* dst = s_w[st];
    const uint8_t* q_src = d_exp + static_cast<uint64_t>(row0) * q_rb;
    const uint8_t* r_src = d_exp + q_plane_b + static_cast<uint64_t>(row0) * r_rb;
    const uint8_t* s_src = d_exp + q_plane_b + r_plane_b + static_cast<uint64_t>(row0) * s_rb;
    const int tot_u4 = q_u4_16 + (DOWN_1B ? r_u4_16 : 0) + s_u4_16;
    for (int i = tid; i < tot_u4; i += 256) {
      if (i < q_u4_16) {
        mix1_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      } else if (DOWN_1B && i < q_u4_16 + r_u4_16) {
        const int j = i - q_u4_16;
        mix1_cp_async_cg_16_l2(dst + (16 * q_rb) + (j << 4), r_src + (j << 4));
      } else {
        const int j = i - q_u4_16 - (DOWN_1B ? r_u4_16 : 0);
        const int s_off = 16 * q_rb + (DOWN_1B ? (16 * r_rb) : 0);
        mix1_cp_async_cg_16_l2(dst + s_off + (j << 4), s_src + (j << 4));
      }
    }
    mix1_cp_async_commit();
  };
#endif

  auto run_chunk = [&](auto bm_tag, int rem) {
    constexpr int BM = decltype(bm_tag)::value;
    // Rotate all BM * n_b128 blocks in parallel across all 8 warps!
    const int tot_b = BM * n_b128;
    for (int idx = wid; idx < tot_b; idx += 8) {
      const int m    = idx / n_b128;
      const int b128 = idx - m * n_b128;
      const float4 xv = __ldg(x4 + static_cast<size_t>(s_em[m]) * inter4 + (b128 << 5) + lane);
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);
      const int k16 = (b128 << 3) + (lane >> 2);
      const int kt  = k16 >> 4;
      const int sl  = k16 & 15;
      const int sp  = (lane & 3) << 1;
      s_xh2[m][kt][sp + 0][sl] = mix1_f32x2_to_h2_clamped(v0, v1);
      s_xh2[m][kt][sp + 1][sl] = mix1_f32x2_to_h2_clamped(v2, v3);
    }

#ifndef STRATA_HIP_AMD
    issue_w(0, 0);
    int st = 0;
#else
    __syncthreads();
#endif
    for (int it = 0; it < n_rt; ++it) {
#ifndef STRATA_HIP_AMD
      if (it + 1 < n_rt) {
        issue_w(it + 1, st ^ 1);
        mix1_cp_async_wait<1>();
      } else {
        mix1_cp_async_wait<0>();
      }
      __syncthreads();
#endif

      const int r = r_base + (it << 4) + hw;
#ifdef STRATA_HIP_AMD
      const uint8_t* qp = d_exp + static_cast<uint64_t>(r) * q_rb;
      const uint8_t* rp = DOWN_1B ? (d_exp + q_plane_b + static_cast<uint64_t>(r) * r_rb) : nullptr;
      const __half*  sp = reinterpret_cast<const __half*>(
          d_exp + q_plane_b + r_plane_b + static_cast<uint64_t>(r) * s_rb);
#else
      const uint8_t* qp = s_w[st] + hw * q_rb;
      const uint8_t* rp = DOWN_1B ? (s_w[st] + 16 * q_rb + hw * r_rb) : nullptr;
      const __half*  sp = reinterpret_cast<const __half*>(
          s_w[st] + 16 * q_rb + (DOWN_1B ? (16 * r_rb) : 0) + hw * s_rb);
#endif

      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      #pragma unroll
      for (int kt = 0; kt < MAX_KT; ++kt) {
        if (kt < n_kt) {
          const int k_blk = (kt << 4) + lane16;
          if (k_blk < n_k16) {
#ifdef STRATA_HIP_AMD
            const uint32_t q2 = __ldg(reinterpret_cast<const uint32_t*>(qp + (k_blk << 2)));
            const uint32_t r2 = DOWN_1B ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(rp + (k_blk << 1)))) : 0u;
            const float sc = __half2float(__ldg(sp + (kt << 1) + (lane16 >> 3)));
#else
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + (k_blk << 2));
            const uint32_t r2 = DOWN_1B ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp + (k_blk << 1))) : 0u;
            const float sc = __half2float(sp[(kt << 1) + (lane16 >> 3)]);
#endif

            __half2 wh0[4], wh1[4];
            mix1_decode_e8p_u16_h2<DOWN_1B>(q2 & 0xFFFFu, r2 & 0xFFu, s_e8p_h2, wh0);
            mix1_decode_e8p_u16_h2<DOWN_1B>(q2 >> 16,     r2 >> 8,    s_e8p_h2, wh1);

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              __half2 hd = __hmul2(wh0[0], s_xh2[m][kt][0][lane16]);
              hd = __hfma2(wh0[1], s_xh2[m][kt][1][lane16], hd);
              hd = __hfma2(wh0[2], s_xh2[m][kt][2][lane16], hd);
              hd = __hfma2(wh0[3], s_xh2[m][kt][3][lane16], hd);
              hd = __hfma2(wh1[0], s_xh2[m][kt][4][lane16], hd);
              hd = __hfma2(wh1[1], s_xh2[m][kt][5][lane16], hd);
              hd = __hfma2(wh1[2], s_xh2[m][kt][6][lane16], hd);
              hd = __hfma2(wh1[3], s_xh2[m][kt][7][lane16], hd);
              const float2 df = __half22float2(hd);
              acc[m] = fmaf(df.x + df.y, sc, acc[m]);
            }
          }
        }
      }

      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = mix1_halfwarp_reduce_sum(acc[m]);
        if (lane16 == 0 && m < rem) {
          if (moe_out_acc != nullptr) {
            atomicAdd(moe_out_acc + static_cast<size_t>(s_tok[m]) * hidden + r, v * s_sw[m]);
          } else {
            moe_down_tmp[static_cast<size_t>(s_em[m]) * hidden + r] = v;
          }
        }
      }
#ifndef STRATA_HIP_AMD
      st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
#endif
    }
  };

  for (int base = 0; base < cnt; base += 8) {
    const int rem = min(8, cnt - base);
    if (tid < 8) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev = sorted_entry[off_g + idx];
      s_em[tid]  = ev;
      s_tok[tid] = (K_exp > 0) ? (ev / K_exp) : 0;
      s_sw[tid]  = (sel_weights != nullptr) ? sel_weights[ev] : 1.0f;
    }
    __syncthreads();
    if (rem == 1)      run_chunk(std::integral_constant<int, 1>{}, 1);
    else if (rem == 2) run_chunk(std::integral_constant<int, 2>{}, 2);
    else if (rem == 3) run_chunk(std::integral_constant<int, 3>{}, 3);
    else if (rem == 4) run_chunk(std::integral_constant<int, 4>{}, 4);
    else if (rem == 5) run_chunk(std::integral_constant<int, 5>{}, 5);
    else if (rem == 6) run_chunk(std::integral_constant<int, 6>{}, 6);
    else if (rem == 7) run_chunk(std::integral_constant<int, 7>{}, 7);
    else               run_chunk(std::integral_constant<int, 8>{}, 8);
    if (base + 8 < cnt) __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Host Loader & VRAM Descriptor: StrataMix1MoePack
// -----------------------------------------------------------------------------

struct Mix1SlabDesc {
  const uint8_t* ptr          = nullptr;
  Mix1Format     fmt          = MIX1_FMT_NONE;
  int32_t        n_experts    = 0;
  int32_t        rows         = 0;
  int32_t        cols         = 0;
  uint64_t       expert_bytes = 0;
  float          rel_rmse     = 0.0f;
  float          cos_sim      = 0.0f;
};

struct Mix1LayerDesc {
  Mix1SlabDesc gate;
  Mix1SlabDesc up;
  Mix1SlabDesc down;
  bool ready() const {
    return gate.ptr != nullptr && up.ptr != nullptr && down.ptr != nullptr;
  }
};

struct StrataMix1MoePack {
  bool           loaded        = false;
  Mix1Header     hdr{};
  Mix1SignMask4  smask{};
  int8_t         h_e8p_lut[256][8]{};
  uint4*         d_e8p_h2      = nullptr; // [256] pre-converted FP16x8 table on GPU (4 KiB)
  uint8_t*       d_payload     = nullptr; // ONE contiguous 256B-aligned VRAM slab for all packed MoE layers
  size_t         payload_bytes = 0;
  std::vector<Mix1LayerDesc> layers;

  ~StrataMix1MoePack() { release(); }

  void release() {
    if (d_payload) { (void)cudaFree(d_payload); d_payload = nullptr; }
    if (d_e8p_h2)  { (void)cudaFree(d_e8p_h2);  d_e8p_h2  = nullptr; }
    payload_bytes = 0;
    layers.clear();
    loaded = false;
  }

  bool has_layer(int32_t il) const {
    return loaded && il >= 0 && static_cast<size_t>(il) < layers.size() && layers[static_cast<size_t>(il)].ready();
  }

  // Upload 256x8 int8 E8P LUT as uint4[256] (__half2 x 4) to GPU.
  bool upload_lut_to_gpu(std::string* err_out = nullptr) {
    uint4 h_e8p_u4[256];
    for (int i = 0; i < 256; ++i) {
      uint16_t h8[8];
      for (int j = 0; j < 8; ++j) {
        h8[j] = mix1_f32_to_fp16_host(static_cast<float>(h_e8p_lut[i][j]));
      }
      h_e8p_u4[i].x = static_cast<uint32_t>(h8[0]) | (static_cast<uint32_t>(h8[1]) << 16);
      h_e8p_u4[i].y = static_cast<uint32_t>(h8[2]) | (static_cast<uint32_t>(h8[3]) << 16);
      h_e8p_u4[i].z = static_cast<uint32_t>(h8[4]) | (static_cast<uint32_t>(h8[5]) << 16);
      h_e8p_u4[i].w = static_cast<uint32_t>(h8[6]) | (static_cast<uint32_t>(h8[7]) << 16);
    }
    if (d_e8p_h2 == nullptr) {
      cudaError_t err = cudaMalloc(&d_e8p_h2, 256 * sizeof(uint4));
      if (err != cudaSuccess) {
        if (err_out) *err_out = std::string("cudaMalloc(d_e8p_h2) failed: ") + cudaGetErrorString(err);
        return false;
      }
    }
    cudaError_t err = cudaMemcpy(d_e8p_h2, h_e8p_u4, 256 * sizeof(uint4), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      if (err_out) *err_out = std::string("cudaMemcpy(d_e8p_h2) failed: ") + cudaGetErrorString(err);
      return false;
    }
    return true;
  }

  // Load `.mix1` pack file from disk directly into ONE contiguous VRAM buffer using streaming 16 MiB chunks.
  bool load_from_file(
      const char* path,
      int32_t expected_layers  = 0,
      int32_t expected_experts = 0,
      int32_t expected_hidden  = 0,
      int32_t expected_inter   = 0,
      std::string* err_out     = nullptr) {
    release();
    auto fail = [&](const std::string& msg) -> bool {
      release();
      if (err_out) *err_out = msg;
      return false;
    };
    if (!path || !path[0]) return fail("empty .mix1 path");

    struct stat st{};
    if (stat(path, &st) != 0) return fail(std::string("stat failed on ") + path);
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    if (file_size < sizeof(Mix1Header) + 2048ULL) return fail("file smaller than MIX1 header + LUT");

    FILE* fp = std::fopen(path, "rb");
    if (!fp) return fail(std::string("fopen failed on ") + path);

    if (std::fread(&hdr, 1, sizeof(Mix1Header), fp) != sizeof(Mix1Header)) {
      std::fclose(fp);
      return fail("short read on Mix1Header");
    }
    if (std::memcmp(hdr.magic, kMix1Magic, 4) != 0) {
      std::fclose(fp);
      return fail("invalid MIX1 magic");
    }
    if (hdr.version != kMix1Version) {
      std::fclose(fp);
      return fail("unsupported MIX1 version " + std::to_string(hdr.version));
    }
    if (hdr.n_entries == 0u || hdr.n_entries > kMix1MaxEntries) {
      std::fclose(fp);
      return fail("invalid MIX1 n_entries");
    }
    if (hdr.total_file_bytes != file_size) {
      std::fclose(fp);
      return fail("MIX1 file size mismatch");
    }
    if ((expected_layers > 0 && static_cast<int32_t>(hdr.n_layers) != expected_layers) ||
        (expected_experts > 0 && static_cast<int32_t>(hdr.n_experts) != expected_experts) ||
        (expected_hidden > 0 && static_cast<int32_t>(hdr.hidden) != expected_hidden) ||
        (expected_inter > 0 && static_cast<int32_t>(hdr.moe_inter) != expected_inter)) {
      std::fclose(fp);
      return fail("MIX1 model geometry mismatch");
    }

    for (int i = 0; i < 4; ++i) smask.w[i] = hdr.hadamard_sign_mask[i];

    if (fseeko(fp, static_cast<off_t>(hdr.lut_offset), SEEK_SET) != 0 ||
        std::fread(h_e8p_lut, 1, 2048, fp) != 2048) {
      std::fclose(fp);
      return fail("failed to read 2 KiB E8P LUT");
    }
    // Validate LUT parity invariant
    for (int i = 0; i < 256; ++i) {
      int sum = 0;
      for (int j = 0; j < 8; ++j) {
        if ((h_e8p_lut[i][j] & 1) == 0) {
          std::fclose(fp);
          return fail("E8P LUT contains even coordinate");
        }
        sum += static_cast<int>(h_e8p_lut[i][j]);
      }
      if ((sum & 3) != 0) {
        std::fclose(fp);
        return fail("E8P LUT violates D8+1/2 mod-4 parity invariant");
      }
    }

    std::vector<Mix1Entry> entries(hdr.n_entries);
    if (fseeko(fp, static_cast<off_t>(hdr.dir_offset), SEEK_SET) != 0 ||
        std::fread(entries.data(), sizeof(Mix1Entry), hdr.n_entries, fp) != hdr.n_entries) {
      std::fclose(fp);
      return fail("failed to read MIX1 directory");
    }

    // Compute total 256B-aligned VRAM size
    size_t vram_total = 0;
    std::vector<size_t> vram_offsets(hdr.n_entries, 0);
    for (uint32_t i = 0; i < hdr.n_entries; ++i) {
      const Mix1Entry& e = entries[i];
      if (e.layer_idx >= hdr.n_layers || e.proj_kind > 2u ||
          (e.fmt != MIX1_FMT_E8P_2125 && e.fmt != MIX1_FMT_E8P1B_3125)) {
        std::fclose(fp);
        return fail("invalid MIX1 directory entry");
      }
      const uint64_t expect_eb = mix1_expert_bytes(static_cast<Mix1Format>(e.fmt),
                                                   static_cast<int32_t>(e.rows),
                                                   static_cast<int32_t>(e.cols));
      if (e.expert_bytes != expect_eb || e.data_bytes != static_cast<uint64_t>(e.n_experts) * expect_eb ||
          e.data_offset + e.data_bytes > file_size) {
        std::fclose(fp);
        return fail("corrupt MIX1 entry byte bounds");
      }
      vram_total = static_cast<size_t>(mix1_align256(vram_total));
      vram_offsets[i] = vram_total;
      vram_total += static_cast<size_t>(e.data_bytes);
    }

    if (!upload_lut_to_gpu(err_out)) {
      std::fclose(fp);
      return false;
    }

    cudaError_t cerr = cudaMalloc(&d_payload, vram_total);
    if (cerr != cudaSuccess) {
      std::fclose(fp);
      return fail(std::string("cudaMalloc(d_payload) failed: ") + cudaGetErrorString(cerr));
    }
    payload_bytes = vram_total;
    layers.assign(hdr.n_layers, Mix1LayerDesc{});

#ifdef __linux__
    const int mix1_fd = fileno(fp);
    if (mix1_fd >= 0) (void)posix_fadvise(mix1_fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    constexpr size_t kChunk = 16ULL << 20;
    std::vector<uint8_t> hbuf(kChunk);
    for (uint32_t i = 0; i < hdr.n_entries; ++i) {
      const Mix1Entry& e = entries[i];
      if (fseeko(fp, static_cast<off_t>(e.data_offset), SEEK_SET) != 0) {
        std::fclose(fp);
        return fail("fseeko failed on MIX1 entry");
      }
      size_t rem = static_cast<size_t>(e.data_bytes);
      uint8_t* dst = d_payload + vram_offsets[i];
      while (rem > 0) {
        const size_t n = std::min(rem, kChunk);
        if (std::fread(hbuf.data(), 1, n, fp) != n) {
          std::fclose(fp);
          return fail("short read on MIX1 payload");
        }
        cerr = cudaMemcpy(dst, hbuf.data(), n, cudaMemcpyHostToDevice);
        if (cerr != cudaSuccess) {
          std::fclose(fp);
          return fail(std::string("cudaMemcpy(payload) failed: ") + cudaGetErrorString(cerr));
        }
        dst += n;
        rem -= n;
      }
#ifdef __linux__
      // [W12-C] Streaming eviction keeps Linux page cache bounded to ~16 MiB during upload!
      if (mix1_fd >= 0 && e.data_bytes > 0) {
        (void)posix_fadvise(mix1_fd, static_cast<off_t>(e.data_offset),
                            static_cast<off_t>(e.data_bytes), POSIX_FADV_DONTNEED);
      }
#endif
      Mix1SlabDesc sd{};
      sd.ptr          = d_payload + vram_offsets[i];
      sd.fmt          = static_cast<Mix1Format>(e.fmt);
      sd.n_experts    = static_cast<int32_t>(e.n_experts);
      sd.rows         = static_cast<int32_t>(e.rows);
      sd.cols         = static_cast<int32_t>(e.cols);
      sd.expert_bytes = e.expert_bytes;
      sd.rel_rmse     = e.rel_rmse;
      sd.cos_sim      = e.cos_sim;
      Mix1LayerDesc& L = layers[e.layer_idx];
      if (e.proj_kind == MIX1_PROJ_GATE)      L.gate = sd;
      else if (e.proj_kind == MIX1_PROJ_UP)   L.up   = sd;
      else if (e.proj_kind == MIX1_PROJ_DOWN) L.down = sd;
    }
#ifdef __linux__
    if (mix1_fd >= 0) (void)posix_fadvise(mix1_fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    std::fclose(fp);
    loaded = true;
    return true;
  }
};

// -----------------------------------------------------------------------------
// Clean Host Dispatchers (Drop-in for strata_qwen38_flash.cu, Inkling-2 & Bench)
// -----------------------------------------------------------------------------

template <int MAX_H, Mix1ActKind ACT_KIND>
static inline void dispatch_mix1_moe_gate_up_m1_impl(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_sel_ids,
    int32_t K_exp,
    const float* d_x_f32,
    const __half* d_x_rot_h,
    float* d_act_f32,
    cudaStream_t stream,
    float* d_unsafe_excess) {
  const int32_t inter  = L.gate.rows;
  const int32_t hidden = L.gate.cols;
  const int32_t tot_tiles = K_exp * (inter >> 2);
#ifdef STRATA_HIP_AMD
  const int32_t max_ctas = 160; // Exact 4x40 CUs on Strix Halo gfx1151
#else
  const int32_t max_ctas = 192; // Exact 4x48 SMs on DGX Spark GB10
#endif
  const int32_t n_ctas = std::min<int32_t>(max_ctas, std::max<int32_t>(1, tot_tiles));
  const bool g1b = (L.gate.fmt == MIX1_FMT_E8P1B_3125);
  const bool u1b = (L.up.fmt   == MIX1_FMT_E8P1B_3125);
  if (!g1b && !u1b) {
    k_mix1_moe_gate_up_swiglu_m1<false, false, MAX_H, ACT_KIND><<<n_ctas, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_sel_ids, K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  } else if (g1b && !u1b) {
    k_mix1_moe_gate_up_swiglu_m1<true, false, MAX_H, ACT_KIND><<<n_ctas, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_sel_ids, K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  } else if (!g1b && u1b) {
    k_mix1_moe_gate_up_swiglu_m1<false, true, MAX_H, ACT_KIND><<<n_ctas, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_sel_ids, K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  } else {
    k_mix1_moe_gate_up_swiglu_m1<true, true, MAX_H, ACT_KIND><<<n_ctas, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_sel_ids, K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  }
}

static inline void dispatch_mix1_moe_gate_up_m1(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_sel_ids,
    int32_t K_exp,
    const float* d_x_f32,
    const __half* d_x_rot_h,
    float* d_act_f32,
    cudaStream_t stream,
    Mix1ActKind act_kind = MIX1_ACT_SWIGLU,
    float* d_unsafe_excess = nullptr) {
  const int32_t hidden = L.gate.cols;
  if (act_kind == MIX1_ACT_INKLING2_SOFTCAP) {
    if (hidden <= 2048) {
      dispatch_mix1_moe_gate_up_m1_impl<2048, MIX1_ACT_INKLING2_SOFTCAP>(
          L, d_e8p_h2, smask, d_sel_ids, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    } else {
      dispatch_mix1_moe_gate_up_m1_impl<2560, MIX1_ACT_INKLING2_SOFTCAP>(
          L, d_e8p_h2, smask, d_sel_ids, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    }
  } else {
    if (hidden <= 2048) {
      dispatch_mix1_moe_gate_up_m1_impl<2048, MIX1_ACT_SWIGLU>(
          L, d_e8p_h2, smask, d_sel_ids, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    } else {
      dispatch_mix1_moe_gate_up_m1_impl<2560, MIX1_ACT_SWIGLU>(
          L, d_e8p_h2, smask, d_sel_ids, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    }
  }
}

static inline void dispatch_mix1_moe_down_m1(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_sel_ids,
    const float* d_sel_weights,
    int32_t K_exp,
    const float* d_act_f32,
    float* d_moe_down_tmp,
    float* d_moe_out_acc,
    cudaStream_t stream) {
  const int32_t hidden = L.down.rows;
  const int32_t inter  = L.down.cols;
#ifdef STRATA_HIP_AMD
  const int32_t target_gx = (K_exp == 8) ? 10 : 16; // 80 CTAs = 2x40 CUs on gfx1151
#else
  const int32_t target_gx = (K_exp == 8) ? 12 : 16; // 96 CTAs = 2x48 SMs on GB10
#endif
  const int32_t gx = std::min<int32_t>(target_gx, std::max<int32_t>(1, hidden >> 4));
  const dim3 grid(gx, K_exp);
  const bool d1b = (L.down.fmt == MIX1_FMT_E8P1B_3125);
  if (inter <= 512) {
    if (d1b) {
      k_mix1_moe_down_proj_m1<true, 512><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2, d_sel_ids, d_sel_weights,
          K_exp, hidden, inter, d_act_f32, d_moe_down_tmp, d_moe_out_acc, smask);
    } else {
      k_mix1_moe_down_proj_m1<false, 512><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2, d_sel_ids, d_sel_weights,
          K_exp, hidden, inter, d_act_f32, d_moe_down_tmp, d_moe_out_acc, smask);
    }
  } else {
    if (d1b) {
      k_mix1_moe_down_proj_m1<true, 1280><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2, d_sel_ids, d_sel_weights,
          K_exp, hidden, inter, d_act_f32, d_moe_down_tmp, d_moe_out_acc, smask);
    } else {
      k_mix1_moe_down_proj_m1<false, 1280><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2, d_sel_ids, d_sel_weights,
          K_exp, hidden, inter, d_act_f32, d_moe_down_tmp, d_moe_out_acc, smask);
    }
  }
}

template <int MAX_H, Mix1ActKind ACT_KIND>
static inline void dispatch_mix1_moe_gate_up_grouped_impl(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_n_unique,
    int32_t max_groups,
    const int32_t* d_grp_eid,
    const int32_t* d_grp_off,
    const int32_t* d_grp_cnt,
    const int32_t* d_sorted_entry,
    int32_t K_exp,
    const float* d_x_f32,
    const __half* d_x_rot_h,
    float* d_act_f32,
    cudaStream_t stream,
    float* d_unsafe_excess) {
  const int32_t inter  = L.gate.rows;
  const int32_t hidden = L.gate.cols;
  const dim3 grid((inter + 63) / 64, max_groups);
  const bool g1b = (L.gate.fmt == MIX1_FMT_E8P1B_3125);
  const bool u1b = (L.up.fmt   == MIX1_FMT_E8P1B_3125);
  if (!g1b && !u1b) {
    k_mix1_moe_gate_up_swiglu_grouped<false, false, MAX_H, ACT_KIND><<<grid, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  } else if (g1b && !u1b) {
    k_mix1_moe_gate_up_swiglu_grouped<true, false, MAX_H, ACT_KIND><<<grid, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  } else if (!g1b && u1b) {
    k_mix1_moe_gate_up_swiglu_grouped<false, true, MAX_H, ACT_KIND><<<grid, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  } else {
    k_mix1_moe_gate_up_swiglu_grouped<true, true, MAX_H, ACT_KIND><<<grid, 256, 0, stream>>>(
        L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
        d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, d_unsafe_excess);
  }
}

static inline void dispatch_mix1_moe_gate_up_grouped(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_n_unique,
    int32_t max_groups,
    const int32_t* d_grp_eid,
    const int32_t* d_grp_off,
    const int32_t* d_grp_cnt,
    const int32_t* d_sorted_entry,
    int32_t K_exp,
    const float* d_x_f32,
    const __half* d_x_rot_h,
    float* d_act_f32,
    cudaStream_t stream,
    Mix1ActKind act_kind = MIX1_ACT_SWIGLU,
    float* d_unsafe_excess = nullptr) {
  const int32_t hidden = L.gate.cols;
  if (act_kind == MIX1_ACT_INKLING2_SOFTCAP) {
    if (hidden <= 2048) {
      dispatch_mix1_moe_gate_up_grouped_impl<2048, MIX1_ACT_INKLING2_SOFTCAP>(
          L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt,
          d_sorted_entry, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    } else {
      dispatch_mix1_moe_gate_up_grouped_impl<2560, MIX1_ACT_INKLING2_SOFTCAP>(
          L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt,
          d_sorted_entry, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    }
  } else {
    if (hidden <= 2048) {
      dispatch_mix1_moe_gate_up_grouped_impl<2048, MIX1_ACT_SWIGLU>(
          L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt,
          d_sorted_entry, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    } else {
      dispatch_mix1_moe_gate_up_grouped_impl<2560, MIX1_ACT_SWIGLU>(
          L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt,
          d_sorted_entry, K_exp, d_x_f32, d_x_rot_h, d_act_f32, stream, d_unsafe_excess);
    }
  }
}

static inline void dispatch_mix1_moe_down_grouped(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_n_unique,
    int32_t max_groups,
    const int32_t* d_grp_eid,
    const int32_t* d_grp_off,
    const int32_t* d_grp_cnt,
    const int32_t* d_sorted_entry,
    int32_t K_exp,
    const float* d_act_f32,
    float* d_moe_down_tmp,
    const float* d_sel_weights,
    float* d_moe_out_acc,
    cudaStream_t stream) {
  const int32_t hidden = L.down.rows;
  const int32_t inter  = L.down.cols;
  const dim3 grid((hidden + 255) / 256, max_groups);
  const bool d1b = (L.down.fmt == MIX1_FMT_E8P1B_3125);
  if (inter <= 512) {
    if (d1b) {
      k_mix1_moe_down_proj_grouped<true, 512><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          hidden, inter, d_act_f32, d_moe_down_tmp, d_sel_weights, K_exp, d_moe_out_acc, smask);
    } else {
      k_mix1_moe_down_proj_grouped<false, 512><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          hidden, inter, d_act_f32, d_moe_down_tmp, d_sel_weights, K_exp, d_moe_out_acc, smask);
    }
  } else {
    if (d1b) {
      k_mix1_moe_down_proj_grouped<true, 1280><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          hidden, inter, d_act_f32, d_moe_down_tmp, d_sel_weights, K_exp, d_moe_out_acc, smask);
    } else {
      k_mix1_moe_down_proj_grouped<false, 1280><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          hidden, inter, d_act_f32, d_moe_down_tmp, d_sel_weights, K_exp, d_moe_out_acc, smask);
    }
  }
}

#endif // STRATA_GPU

} // namespace mix1
} // namespace strata
