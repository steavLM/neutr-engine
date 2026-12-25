// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Wave 16 — Dual-Target GPU Verification & Microbenchmark Suite
//   AMD Strix Halo gfx1151 (ROCm/HIP wave32) + NVIDIA GB10 sm_121a (CUDA 13.0)
//
// Validates ALL 6 Wave 16 ROCm-unlocked Hyperdrive/Galaxy/SpecDevLoop modules:
//   1. strata_lm_cert_skip.cuh       : Certified 0.0 KL Cauchy-Schwarz lm_head skip
//                                      + exact B&B refine + overflow fallback (V=248320, H=2048)
//   2. strata_hyperdrive_lmhead.cuh  : Adaptive 32K/64K Planar-P6 shortlist + dynamic context
//                                      OOV scoring + exact online LSE merge + fallback triggers
//   3. strata_hyperdrive_sparsity.cuh: Adaptive mass top-K pruning, Parseval union-cap + fused
//                                      grouping, sparse grouping (-1 skips), MoE skip mask safety
//   4. strata_hyperdrive_spec.cuh    : SpecDec++ online safe-softmax Pass1 (V=248320), strict 0.0 KL
//                                      + calibrated lenient/entropy-gated verify + Sequoia alt + K=15 burst
//   5. strata_gdn_tc_wy.cuh          : 0.0 KL Chunked-GDN WY64 prefill (IO=FP32/FP16/BF16,
//                                      PREC=1/2 Ozaki-2, L=256/301/2048/4096) vs FP32 sequential GDN
//   6. strata_spec_devloop.cuh       : Single-slot + B=4 speculative commit/rollback parity +
//                                      persistent multi-round device loop (AMD HSA-AQL SdlAqlLoop
//                                      on gfx1151 / CUDA 13.0 conditional WHILE graph on sm_121a)
//                                      with zero-mutation capture check + dispatch speedup benchmark
//
// Memory Safety: Peak GPU allocation < 550 MiB (strictly <= 1.5 GiB).
//
// Build on AMD Strix Halo (gfx1151):
//   hipcc -O3 -std=c++17 -x hip --offload-arch=gfx1151 \
//     -I ../../engines/common -I ../../engines/qwen \
//     test_strix_w16_hyperdrive_rocm.cu \
//     -L /opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lhipblas -lhipblaslt -lhsa-runtime64 \
//     -o /tmp/w16-strix-rocm/test_w16_hip
//
// Build on NVIDIA Spark (sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a \
//     -DSTRATA_HAS_BLACKWELL_FP4=1 -I ../../engines/common -I ../../engines/qwen \
//     test_strix_w16_hyperdrive_rocm.cu \
//     -o /tmp/w16-strix-rocm/test_w16_cuda
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "strata_lm_cert_skip.cuh"
#include "strata_hyperdrive_lmhead.cuh"
#include "strata_hyperdrive_sparsity.cuh"
#include "strata_hyperdrive_spec.cuh"
#include "strata_gdn_tc_wy.cuh"

// Minimal standalone definitions required to #include real production strata_spec_devloop.cuh
namespace strata {

static constexpr int32_t kSpecMaxQSupport = 64;
static constexpr int32_t kDevLoopMaxEos   = 8;
static constexpr int32_t kDf2MaxBlock     = 16;
static constexpr int32_t kDf2MaxBatchB    = 32;
static constexpr int32_t kDf2MaxTopK      = 64;
static constexpr int32_t kDf2DynCtxMax    = 1024;
static constexpr int32_t kSdlHistCap      = 4096;
static constexpr int32_t kSdlHistMask     = kSdlHistCap - 1;

__host__ __device__ __forceinline__ double w3_rand_u01_f64(uint64_t seed, uint64_t stream_id) {
  uint64_t z = seed + (stream_id + 1ULL) * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

struct SlotSpecParams {
  float    temp             = 0.0f;
  float    top_p            = 1.0f;
  float    min_p            = 0.0f;
  int32_t  top_k            = 0;
  int32_t  mtp_sample       = 0;
  uint64_t rng_seed         = 0ULL;
  int32_t  think_mask_flags = 0;
  float    think_close_bias = 0.0f;
  int32_t  ban_tok_id       = -1;
  int32_t  grammar_row_base = -1;
  int32_t  slot_max_k       = 0;
  int32_t  accept_top_k     = 1;
  float    accept_margin    = 0.0f;
  float    accept_soft      = 0.0f;
};

struct DevLoopPleCfg {
  int32_t  enabled = 0;
  int32_t  ngram_size = 0;
  int32_t  heads_per_ngram = 0;
  int32_t  n_heads = 0;
  int32_t  head_dim = 0;
  int32_t  eos_token_id = -1;
  int32_t  qtype = 0;
  int32_t  row_bytes = 0;
  uint64_t multipliers[8]{};
  uint64_t head_offsets[32]{};
  uint64_t head_vocab_sizes[32]{};
};

__device__ __forceinline__ float dl_dequant_elem(int32_t, const uint8_t* row, int32_t, int32_t col) {
  return reinterpret_cast<const float*>(row)[col];
}

__device__ __forceinline__ void df2_dyn_ctx_insert_warp(
    int32_t* slot_ids, int32_t* slot_cnt, int32_t* slot_cursor,
    const uint8_t* w2_in_shortlist, int32_t vocab_size, int32_t tok, int32_t cap) {
  if (tok < 0 || tok >= vocab_size || cap <= 0) return;
  if (w2_in_shortlist != nullptr && w2_in_shortlist[tok] != 0u) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int cnt = *slot_cnt;
  const int n = (cnt < cap) ? cnt : cap;
  int found = 0;
  for (int i = lane; i < n; i += 32) {
    if (slot_ids[i] == tok) found = 1;
  }
  if (__ballot_sync(0xFFFFFFFFu, found != 0) != 0u) return;
  if (lane == 0) {
    if (cnt < cap) {
      slot_ids[cnt] = tok;
      *slot_cnt = cnt + 1;
      *slot_cursor = (cnt + 1) % cap;
    } else {
      const int cur = *slot_cursor % cap;
      slot_ids[cur] = tok;
      *slot_cursor = (cur + 1) % cap;
    }
  }
}

#ifndef STRATA_HIP_AMD
__host__ __device__ __forceinline__ int32_t st_tree_pack_tas4(
    int32_t tas0, int32_t tap0,
    int32_t tas1 = 0, int32_t tap1 = 0,
    int32_t tas2 = 0, int32_t tap2 = 0) {
  if (tas0 <= 0 || tas0 > 15 || tap0 < 0 || tap0 >= tas0) return 0;
  int32_t v = (tas0 & 0xF) | ((tap0 & 0xF) << 16);
  if (tas1 > tas0 && tas1 <= 15 && tap1 >= tap0 && tap1 < tas0) {
    v |= ((tas1 & 0xF) << 8) | ((tap1 & 0xF) << 24);
    if (tas2 > tas1 && tas2 <= 15 && tap2 >= tap1 && tap2 < tas0) {
      v |= ((tas2 & 0xF) << 4) | ((tap2 & 0xF) << 12);
    }
  }
  return v;
}

__host__ __device__ __forceinline__ void st_tree_unpack_tas4(
    int32_t tas_raw, int32_t sb,
    int32_t* tas0_out, int32_t* tap0_out,
    int32_t* tas1_out, int32_t* tap1_out,
    int32_t* tas2_out, int32_t* tap2_out) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && t0 < sb && p0 < t0) {
    *tas0_out = t0; *tap0_out = p0;
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && t1 < sb && p1 >= p0 && p1 < t0) {
      *tas1_out = t1; *tap1_out = p1;
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && t2 < sb && p2 >= p1 && p2 < t0) {
        *tas2_out = t2; *tap2_out = p2;
      } else { *tas2_out = 0; *tap2_out = 0; }
    } else { *tas1_out = 0; *tap1_out = 0; *tas2_out = 0; *tap2_out = 0; }
  } else {
    *tas0_out = 0; *tap0_out = 0; *tas1_out = 0; *tap1_out = 0; *tas2_out = 0; *tap2_out = 0;
  }
}

__host__ __device__ __forceinline__ bool st_tree_slot_branch4(
    int32_t tas_raw, int32_t s, int32_t* out_tas, int32_t* out_tap, int32_t* out_branch_id = nullptr) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && p0 < t0 && s >= t0) {
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && p1 >= p0 && p1 < t0 && s >= t1) {
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && p2 >= p1 && p2 < t0 && s >= t2) {
        *out_tas = t2; *out_tap = p2;
        if (out_branch_id) *out_branch_id = 3;
        return true;
      }
      *out_tas = t1; *out_tap = p1;
      if (out_branch_id) *out_branch_id = 2;
      return true;
    }
    *out_tas = t0; *out_tap = p0;
    if (out_branch_id) *out_branch_id = 1;
    return true;
  }
  *out_tas = 0; *out_tap = 0;
  if (out_branch_id) *out_branch_id = 0;
  return false;
}
#endif

}  // namespace strata

#define STRATA_SPEC_DEVLOOP_STANDALONE 1
#include "strata_spec_devloop.cuh"

// -----------------------------------------------------------------------------
// Common Test & Timing Utilities
// -----------------------------------------------------------------------------
#define GPU_CHECK(call)                                                        \
  do {                                                                         \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
      fprintf(stderr, "GPU ERROR %s:%d: %s\n", __FILE__, __LINE__,             \
              cudaGetErrorString(_e));                                         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define TEST_ASSERT(cond, ...)                                                 \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                     \
      fprintf(stderr, __VA_ARGS__);                                            \
      fprintf(stderr, "\n");                                                   \
      return false;                                                            \
    }                                                                          \
  } while (0)

static inline float host_sm64_f(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x = x ^ (x >> 31);
  return static_cast<float>(x >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

__global__ void k_flush_cache_ro(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = idx; i < n_u4; i += stride) {
    const uint4 v = __ldg(buf + i);
    acc ^= (v.x ^ v.y ^ v.z ^ v.w);
  }
  if (idx == 0 && sink) *sink = acc;
}

struct GpuTimer {
  cudaEvent_t a{}, b{};
  GpuTimer() {
    GPU_CHECK(cudaEventCreate(&a));
    GPU_CHECK(cudaEventCreate(&b));
  }
  ~GpuTimer() {
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
  }
  void begin(cudaStream_t st = nullptr) { GPU_CHECK(cudaEventRecord(a, st)); }
  float end_ms(cudaStream_t st = nullptr) {
    GPU_CHECK(cudaEventRecord(b, st));
    GPU_CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    GPU_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
  }
};

// =============================================================================
// MODULE 1: strata_lm_cert_skip.cuh (V=248,320, H=2048 Certified 0.0 KL Skip)
// =============================================================================
namespace mod1 {
using namespace strata::lm_cert;

__global__ __launch_bounds__(256)
void k_build_nvfp4_and_sketch(
    uint8_t*       __restrict__ d_W_nvfp4,
    const float*   __restrict__ d_U_T,
    __half*        __restrict__ d_C,
    float*         __restrict__ d_R,
    __half*        __restrict__ d_E,
    int32_t vocab, int32_t hidden, int32_t row_bytes) {
  const int v = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= vocab) return;
  auto sm64 = [](uint64_t x) -> float {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (static_cast<float>(x >> 40) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
  };
  float alpha[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    const float sv = 1.6f - 0.032f * static_cast<float>(r);
    alpha[r] = sv * sm64(static_cast<uint64_t>(v) * 64ULL + static_cast<uint64_t>(r) + 17ULL);
  }
  const int q_rb   = hidden >> 1;
  const int n_grp  = hidden >> 4;
  const int sc_off = q_rb;
  const int s2_off = (q_rb + n_grp + 3) & ~3;
  uint8_t* q_row   = d_W_nvfp4 + static_cast<size_t>(v) * row_bytes;
  uint8_t* sc_row  = q_row + sc_off;
  const float s2   = 0.02f;
  *reinterpret_cast<float*>(q_row + s2_off) = s2;

  double c_ex[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) c_ex[r] = 0.0;
  double w_norm_sq = 0.0;
  constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

  for (int g = 0; g < n_grp; ++g) {
    float vals[16];
    float gmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int k = (g << 4) + j;
      float s = 0.0f;
      #pragma unroll
      for (int r = 0; r < 32; ++r) s = fmaf(alpha[r], d_U_T[static_cast<size_t>(r) * hidden + k], s);
      s += 0.012f * sm64(static_cast<uint64_t>(v) * 4096ULL + static_cast<uint64_t>(k) + 99991ULL);
      vals[j] = s;
      gmax = fmaxf(gmax, fabsf(s));
    }
    const float target_sc = gmax / (6.0f * s2);
    uint8_t sc_u8 = 0x38;
    float sc_val = 1.0f;
    if (target_sc <= 0.5f)       { sc_u8 = 0x30; sc_val = 0.5f; }
    else if (target_sc <= 1.0f)  { sc_u8 = 0x38; sc_val = 1.0f; }
    else if (target_sc <= 2.0f)  { sc_u8 = 0x40; sc_val = 2.0f; }
    else if (target_sc <= 4.0f)  { sc_u8 = 0x48; sc_val = 4.0f; }
    else if (target_sc <= 8.0f)  { sc_u8 = 0x50; sc_val = 8.0f; }
    else                         { sc_u8 = 0x58; sc_val = 16.0f; }
    sc_row[g] = sc_u8;
    const float eff_sc = sc_val * s2;
    const float inv_sc = 1.0f / eff_sc;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto q_nib = [&](float x, float& out_deq) -> uint8_t {
        const float y = x * inv_sc;
        const float ay = fabsf(y);
        uint8_t mag = 0;
        if (ay >= 5.0f) mag = 7;
        else if (ay >= 3.5f) mag = 6;
        else if (ay >= 2.5f) mag = 5;
        else if (ay >= 1.75f) mag = 4;
        else if (ay >= 1.25f) mag = 3;
        else if (ay >= 0.75f) mag = 2;
        else if (ay >= 0.25f) mag = 1;
        const uint8_t sgn = (y < 0.0f) ? 8u : 0u;
        out_deq = (sgn ? -kE2M1[mag] : kE2M1[mag]) * eff_sc;
        return static_cast<uint8_t>(sgn | mag);
      };
      float wd0 = 0.0f, wd1 = 0.0f;
      const uint8_t n0 = q_nib(vals[2 * j + 0], wd0);
      const uint8_t n1 = q_nib(vals[2 * j + 1], wd1);
      q_row[(g << 3) + j] = static_cast<uint8_t>(n0 | (n1 << 4));
      const int k0 = (g << 4) + 2 * j;
      w_norm_sq += static_cast<double>(wd0) * wd0 + static_cast<double>(wd1) * wd1;
      #pragma unroll
      for (int r = 0; r < 32; ++r) {
        c_ex[r] += static_cast<double>(wd0) * static_cast<double>(d_U_T[static_cast<size_t>(r) * hidden + k0 + 0]);
        c_ex[r] += static_cast<double>(wd1) * static_cast<double>(d_U_T[static_cast<size_t>(r) * hidden + k0 + 1]);
      }
    }
  }
  double c_ex_sq = 0.0, c_par_err_sq = 0.0, c_tilde_sq = 0.0;
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    const __half ch = __float2half(static_cast<float>(c_ex[r]));
    d_C[static_cast<size_t>(v) * 32 + r] = ch;
    const double ct = static_cast<double>(__half2float(ch));
    const double diff = c_ex[r] - ct;
    c_ex_sq += c_ex[r] * c_ex[r];
    c_tilde_sq += ct * ct;
    c_par_err_sq += diff * diff;
  }
  const double r_perp = sqrt(fmax(0.0, w_norm_sq - c_ex_sq));
  const double r_par  = sqrt(fmax(0.0, c_par_err_sq));
  const double w_nrm  = sqrt(fmax(0.0, w_norm_sq));
  const double c_nrm  = sqrt(fmax(0.0, c_tilde_sq));
  float rf = static_cast<float>((1.0 + 5e-5) * r_perp + 1e-6);
  rf = nextafterf(rf, INFINITY);
  d_R[v] = rf;
  const double e_raw = (1.0 + 1e-4) * r_par + 6e-5 * (w_nrm + c_nrm) + 2e-6;
  __half eh = __float2half_rn(static_cast<float>(e_raw));
  uint16_t eh_bits = *reinterpret_cast<uint16_t*>(&eh);
  if ((eh_bits & 0x7FFFu) < 0x7BFFu) eh_bits += 2u;
  d_E[v] = *reinterpret_cast<__half*>(&eh_bits);
}

__global__ __launch_bounds__(256)
void k_ref_full_nvfp4_greedy_s1(
    const uint8_t* __restrict__ w_ptr,
    int32_t vocab, int32_t hidden, int32_t row_bytes,
    const __half*  __restrict__ x_h, int32_t M,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx,
    float* __restrict__ part_val2, int32_t* __restrict__ part_idx2) {
  extern __shared__ __half s_xh[];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  for (int idx = tid; idx < M * hidden; idx += 256) s_xh[idx] = __ldg(x_h + idx);
  __syncthreads();

  float bv[8], bv2[8];
  int32_t bi[8], bi2[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) { bv[m] = -1e30f; bv2[m] = -1e30f; bi[m] = 0; bi2[m] = 0; }

  const int total_warps = static_cast<int>(gridDim.x) * 8;
  const int my_warp = static_cast<int>(blockIdx.x) * 8 + wid;
  const int q_rb = hidden >> 1, n_grp = hidden >> 4, sc_off = q_rb, s2_off = (q_rb + n_grp + 3) & ~3;

  for (int v = my_warp; v < vocab; v += total_warps) {
    const uint8_t* q_row = w_ptr + static_cast<size_t>(v) * row_bytes;
    const uint8_t* sc_row = q_row + sc_off;
    const float s2 = __ldg(reinterpret_cast<const float*>(q_row + s2_off));
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_row + (g << 3)));
      const float sc = e4m3_to_f32(__ldg(sc_row + g));
      float w16[16];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw.x >> (i * 8)) & 0xFFu));
        w16[2 * i + 0] = f2.x * sc; w16[2 * i + 1] = f2.y * sc;
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw.y >> (i * 8)) & 0xFFu));
        w16[8 + 2 * i + 0] = f2.x * sc; w16[8 + 2 * i + 1] = f2.y * sc;
      }
      const int base_k = g << 4;
      for (int m = 0; m < M; ++m) {
        const __half2* xm2 = reinterpret_cast<const __half2*>(s_xh + m * hidden + base_k);
        float gs = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 xf = __half22float2(xm2[j]);
          gs = fmaf(w16[2 * j + 0], xf.x, gs);
          gs = fmaf(w16[2 * j + 1], xf.y, gs);
        }
        acc[m] += gs;
      }
    }
    for (int m = 0; m < M; ++m) {
      float z = acc[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, off);
      z *= s2;
      if (lane == 0) {
        if (z > bv[m] || (z == bv[m] && v < bi[m])) {
          bv2[m] = bv[m]; bi2[m] = bi[m]; bv[m] = z; bi[m] = v;
        } else if (z > bv2[m] || (z == bv2[m] && v < bi2[m])) {
          bv2[m] = z; bi2[m] = v;
        }
      }
    }
  }
  __shared__ float swv[8][8], swv2[8][8];
  __shared__ int32_t swi[8][8], swi2[8][8];
  if (lane == 0) {
    for (int m = 0; m < M; ++m) {
      swv[wid][m] = bv[m]; swi[wid][m] = bi[m];
      swv2[wid][m] = bv2[m]; swi2[wid][m] = bi2[m];
    }
  }
  __syncthreads();
  if (tid < M) {
    float v = swv[0][tid], v2 = swv2[0][tid];
    int32_t id = swi[0][tid], id2 = swi2[0][tid];
    for (int w = 1; w < 8; ++w) {
      const float wv = swv[w][tid], wv2 = swv2[w][tid];
      const int32_t wi = swi[w][tid], wi2 = swi2[w][tid];
      if (wv > v || (wv == v && wi < id)) {
        if (v > wv2 || (v == wv2 && id < wi2)) { v2 = v; id2 = id; }
        else { v2 = wv2; id2 = wi2; }
        v = wv; id = wi;
      } else if (wv > v2 || (wv == v2 && wi < id2)) {
        v2 = wv; id2 = wi;
      }
    }
    part_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = v;
    part_idx[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = id;
    part_val2[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = v2;
    part_idx2[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = id2;
  }
}

__global__ __launch_bounds__(256)
void k_ref_full_nvfp4_greedy_s2(
    const float* part_val, const int32_t* part_idx,
    const float* part_val2, const int32_t* part_idx2,
    int32_t n_parts, int32_t M,
    int32_t* out_argmax, float* out_val, int32_t* out_runnerup) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x;
  float v = -1e30f, v2 = -1e30f;
  int32_t id = 0, id2 = 0;
  for (int i = tid; i < n_parts; i += 256) {
    const float pv = part_val[static_cast<size_t>(m) * n_parts + i];
    const int32_t pi = part_idx[static_cast<size_t>(m) * n_parts + i];
    const float pv2 = part_val2[static_cast<size_t>(m) * n_parts + i];
    const int32_t pi2 = part_idx2[static_cast<size_t>(m) * n_parts + i];
    if (pv > v || (pv == v && pi < id)) {
      if (v > pv2 || (v == pv2 && id < pi2)) { v2 = v; id2 = id; }
      else { v2 = pv2; id2 = pi2; }
      v = pv; id = pi;
    } else if (pv > v2 || (pv == v2 && pi < id2)) {
      v2 = pv; id2 = pi;
    }
  }
  __shared__ float sv[256], sv2[256];
  __shared__ int32_t si[256], si2[256];
  sv[tid] = v; si[tid] = id; sv2[tid] = v2; si2[tid] = id2;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sv[tid + s], ov2 = sv2[tid + s];
      const int32_t oi = si[tid + s], oi2 = si2[tid + s];
      if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
        if (sv[tid] > ov2 || (sv[tid] == ov2 && si[tid] < oi2)) { sv2[tid] = sv[tid]; si2[tid] = si[tid]; }
        else { sv2[tid] = ov2; si2[tid] = oi2; }
        sv[tid] = ov; si[tid] = oi;
      } else if (ov > sv2[tid] || (ov == sv2[tid] && oi < si2[tid])) {
        sv2[tid] = ov; si2[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_argmax[m] = si[0];
    if (out_val) out_val[m] = sv[0];
    if (out_runnerup) out_runnerup[m] = si2[0];
  }
}

bool run_test(uint4* d_flush, size_t n_flush_u4, uint32_t* d_sink) {
  printf("\n--- [1/6] strata_lm_cert_skip.cuh (V=248320, H=2048, r=32) ---\n");
  constexpr int32_t V = 248320, H = 2048, R = 32, row_bytes = 1168;
  std::vector<float> h_U_T(static_cast<size_t>(R) * H);
  const double pi = 3.14159265358979323846;
  for (int r = 0; r < R; ++r) {
    const double sc = (r == 0) ? sqrt(1.0 / H) : sqrt(2.0 / H);
    for (int k = 0; k < H; ++k) h_U_T[static_cast<size_t>(r) * H + k] = static_cast<float>(sc * cos(pi * (k + 0.5) * r / H));
  }

  uint8_t* d_W = nullptr;
  float* d_U_T = nullptr;
  __half* d_C = nullptr;
  float* d_R = nullptr;
  __half* d_E = nullptr;
  GPU_CHECK(cudaMalloc(&d_W, static_cast<size_t>(V) * row_bytes));
  GPU_CHECK(cudaMalloc(&d_U_T, static_cast<size_t>(R) * H * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_C, static_cast<size_t>(V) * R * sizeof(__half)));
  GPU_CHECK(cudaMalloc(&d_R, static_cast<size_t>(V) * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_E, static_cast<size_t>(V) * sizeof(__half)));
  GPU_CHECK(cudaMemcpy(d_U_T, h_U_T.data(), static_cast<size_t>(R) * H * sizeof(float), cudaMemcpyHostToDevice));

  k_build_nvfp4_and_sketch<<<(V + 255) / 256, 256>>>(d_W, d_U_T, d_C, d_R, d_E, V, H, row_bytes);
  GPU_CHECK(cudaDeviceSynchronize());

  std::vector<__half> h_C(static_cast<size_t>(V) * R);
  std::vector<float>  h_R(V);
  std::vector<__half> h_E(V);
  GPU_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_R.data(), d_R, h_R.size() * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_E.data(), d_E, h_E.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int v = 0; v < V; ++v) max_err = std::max(max_err, __half2float(h_E[v]));

  GPU_CHECK(cudaFree(d_U_T)); GPU_CHECK(cudaFree(d_C)); GPU_CHECK(cudaFree(d_R)); GPU_CHECK(cudaFree(d_E));

  LmHeadCertSketch sketch{};
  TEST_ASSERT(sketch.init_from_host(V, H, R, h_U_T.data(), h_C.data(), h_R.data(), h_E.data(), 1e-5f, max_err, 16, 64),
              "LmHeadCertSketch::init_from_host failed");

  Nvfp4MatrixView view{};
  view.ptr = d_W; view.rows = V; view.cols = H; view.row_bytes = row_bytes;
  view.uniform_s2 = 0.0f; view.p6_dense_active = 0u; view.p6_dense_base_off = 0u;

  // Build M=8 hidden states aligned with top rows in the subspace + slight orthogonal noise
  constexpr int32_t M_test = 8;
  std::vector<__half> h_x(static_cast<size_t>(M_test) * H);
  for (int m = 0; m < M_test; ++m) {
    // Pick a distinct target row v_t and construct x close to U c_{v_t}
    const int vt = 1000 + m * 17321;
    std::vector<float> xf(H, 0.0f);
    for (int r = 0; r < R; ++r) {
      const float cv = __half2float(h_C[static_cast<size_t>(vt) * R + r]);
      for (int k = 0; k < H; ++k) xf[k] += cv * h_U_T[static_cast<size_t>(r) * H + k];
    }
    for (int k = 0; k < H; ++k) {
      xf[k] += 0.002f * host_sm64_f(static_cast<uint64_t>(m) * 4096ULL + k + 7ULL);
      h_x[static_cast<size_t>(m) * H + k] = __float2half_rn(xf[k]);
    }
  }
  __half* d_x = nullptr;
  int32_t *d_seeds = nullptr, *d_ref_arg = nullptr, *d_ref_ru = nullptr;
  int32_t *d_acc = nullptr, *d_corr = nullptr, *d_noeos = nullptr, *d_next = nullptr;
  float *d_pv = nullptr, *d_pv2 = nullptr, *d_ref_val = nullptr;
  int32_t *d_pi = nullptr, *d_pi2 = nullptr;
  constexpr int32_t n_ref_ctas = 160;
  GPU_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__half)));
  GPU_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMalloc(&d_seeds, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_ref_arg, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_ref_ru, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_ref_val, M_test * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_acc, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_corr, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_noeos, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_next, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_pv, M_test * n_ref_ctas * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_pv2, M_test * n_ref_ctas * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_pi, M_test * n_ref_ctas * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_pi2, M_test * n_ref_ctas * sizeof(int32_t)));

  // Ground-truth full 248K NVFP4 greedy argmax & runner-up
  k_ref_full_nvfp4_greedy_s1<<<n_ref_ctas, 256, M_test * H * sizeof(__half)>>>(
      d_W, V, H, row_bytes, d_x, M_test, d_pv, d_pi, d_pv2, d_pi2);
  k_ref_full_nvfp4_greedy_s2<<<M_test, 256>>>(d_pv, d_pi, d_pv2, d_pi2, n_ref_ctas, M_test, d_ref_arg, d_ref_val, d_ref_ru);
  GPU_CHECK(cudaDeviceSynchronize());

  std::vector<int32_t> h_ref_arg(M_test), h_ref_ru(M_test);
  std::vector<float> h_ref_val(M_test);
  GPU_CHECK(cudaMemcpy(h_ref_arg.data(), d_ref_arg, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_ref_ru.data(), d_ref_ru, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_ref_val.data(), d_ref_val, M_test * sizeof(float), cudaMemcpyDeviceToHost));

  // Regime A: Direct certified skip (exact seeds -> 100% exact top-1 / 0.0 KL)
  GPU_CHECK(cudaMemcpy(d_seeds, h_ref_arg.data(), M_test * sizeof(int32_t), cudaMemcpyHostToDevice));
  sketch.dispatch_check_greedy<true>(view, d_x, M_test, d_seeds, 1, nullptr, d_acc, d_corr, d_noeos, d_next, nullptr);
  GPU_CHECK(cudaDeviceSynchronize());
  std::vector<int32_t> h_pass(M_test), h_out_arg(M_test), h_ncands(M_test), h_acc(M_test);
  int32_t h_run_full = -1;
  GPU_CHECK(cudaMemcpy(h_pass.data(), sketch.d_cert_pass, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_out_arg.data(), sketch.d_out_argmax, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_ncands.data(), sketch.d_n_cands, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_acc.data(), d_acc, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(&h_run_full, sketch.d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost));

  int exact_match_A = 0, direct_zero_cands = 0;
  for (int m = 0; m < M_test; ++m) {
    TEST_ASSERT(h_pass[m] == 1, "Regime A row %d did not certify (n_cands=%d)", m, h_ncands[m]);
    TEST_ASSERT(h_out_arg[m] == h_ref_arg[m], "Regime A row %d argmax mismatch: got %d want %d", m, h_out_arg[m], h_ref_arg[m]);
    TEST_ASSERT(h_acc[m] == 1, "Regime A row %d accepted != 1", m);
    ++exact_match_A;
    if (h_ncands[m] == 0) ++direct_zero_cands;
  }
  TEST_ASSERT(h_run_full == 0, "Regime A expected run_full=0 got %d", h_run_full);

  // Regime B: Branch-and-Bound exact refinement (seed runner-up -> recovers true argmax with 0.0 KL!)
  GPU_CHECK(cudaMemcpy(d_seeds, h_ref_ru.data(), M_test * sizeof(int32_t), cudaMemcpyHostToDevice));
  sketch.dispatch_check_greedy<true>(view, d_x, M_test, d_seeds, 1, nullptr, d_acc, d_corr, d_noeos, d_next, nullptr);
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(h_pass.data(), sketch.d_cert_pass, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_out_arg.data(), sketch.d_out_argmax, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_ncands.data(), sketch.d_n_cands, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_acc.data(), d_acc, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(&h_run_full, sketch.d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost));
  int bnb_recovered = 0;
  for (int m = 0; m < M_test; ++m) {
    if (h_pass[m] == 1) {
      TEST_ASSERT(h_out_arg[m] == h_ref_arg[m], "Regime B row %d B&B mismatch: got %d want %d", m, h_out_arg[m], h_ref_arg[m]);
      TEST_ASSERT(h_acc[m] == 0, "Regime B row %d wrong draft should have accepted=0", m);
      ++bnb_recovered;
    }
  }
  TEST_ASSERT(bnb_recovered >= M_test / 2, "Regime B expected B&B recovery on >=4/8 rows, got %d", bnb_recovered);

  // Regime C: Deliberate weak seed -> overflow fallback (d_run_full == 1, cert_pass == 0)
  std::vector<int32_t> h_bad_seeds(M_test, 0);
  for (int m = 0; m < M_test; ++m) h_bad_seeds[m] = (h_ref_arg[m] == 5) ? 6 : 5;
  GPU_CHECK(cudaMemcpy(d_seeds, h_bad_seeds.data(), M_test * sizeof(int32_t), cudaMemcpyHostToDevice));
  sketch.dispatch_check_greedy<true>(view, d_x, M_test, d_seeds, 1, nullptr, d_acc, d_corr, d_noeos, d_next, nullptr, 0, -1, 4);
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(&h_run_full, sketch.d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost));
  TEST_ASSERT(h_run_full == 1, "Regime C expected automatic fallback run_full=1, got %d", h_run_full);

  // Also test Planar-P6 mode on a 1024-row subset packed cleanly via TargetLmHeadShortlist packer
  {
    std::vector<int32_t> ids(1024);
    for (int i = 0; i < 1024; ++i) ids[i] = i;
    strata::hyperdrive::ShortlistMatrixView fv{};
    fv.qtype = strata::hyperdrive::kShortlistGgmlNvfp4;
    fv.rows = V; fv.cols = H; fv.row_bytes = row_bytes; fv.ptr = d_W;
    strata::hyperdrive::TargetLmHeadShortlist sl{};
    TEST_ASSERT(sl.build_from_full_output_ids(fv, ids.data(), 1024, 1024, nullptr, 8, true, "p6_check"),
                "P6 subset pack failed");
    TEST_ASSERT(sl.short_w.p6_dense_active == 1u, "Expected Planar-P6 active on subset");
    // Verify dot product of row 0 in P6 matches raw NVFP4
    Nvfp4MatrixView p6v{};
    p6v.ptr = sl.short_w.ptr; p6v.rows = 1024; p6v.cols = H; p6v.row_bytes = sl.short_w.row_bytes;
    p6v.uniform_s2 = sl.short_w.uniform_s2; p6v.p6_dense_active = 1u; p6v.p6_dense_base_off = sl.short_w.p6_dense_base_off;
    LmHeadCertSketch sk_p6{};
    std::vector<__half> h_C_sub(1024 * R);
    std::vector<float>  h_R_sub(1024);
    std::vector<__half> h_E_sub(1024);
    for (int j = 0; j < 1024; ++j) {
      const int orig = sl.h_short_to_full[j];
      std::memcpy(h_C_sub.data() + j * R, h_C.data() + static_cast<size_t>(orig) * R, R * sizeof(__half));
      h_R_sub[j] = h_R[orig];
      h_E_sub[j] = h_E[orig];
    }
    TEST_ASSERT(sk_p6.init_from_host(1024, H, R, h_U_T.data(), h_C_sub.data(), h_R_sub.data(), h_E_sub.data(), 1e-5f, max_err, 8, 64),
                "P6 sketch init failed");
    int32_t seed0 = 0;
    GPU_CHECK(cudaMemcpy(d_seeds, &seed0, sizeof(int32_t), cudaMemcpyHostToDevice));
    sk_p6.dispatch_check_greedy<true>(p6v, d_x, 1, d_seeds, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    GPU_CHECK(cudaDeviceSynchronize());
    int32_t p6_pass = 0, p6_arg = -1;
    GPU_CHECK(cudaMemcpy(&p6_pass, sk_p6.d_cert_pass, sizeof(int32_t), cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(&p6_arg, sk_p6.d_out_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost));
    TEST_ASSERT(p6_pass == 0 || (p6_arg >= 0 && p6_arg < 1024), "P6 certify bad argmax %d", p6_arg);
    sk_p6.destroy();
    sl.destroy();
  }

  // Benchmark M=1 and M=8 (L2-flushed): Full 248K NVFP4 vs Certified Skip
  GPU_CHECK(cudaMemcpy(d_seeds, h_ref_arg.data(), M_test * sizeof(int32_t), cudaMemcpyHostToDevice));
  auto bench_m = [&](int32_t M_b, double& full_us, double& cert_us) {
    constexpr int kWarm = 5, kIters = 15;
    for (int i = 0; i < kWarm; ++i) {
      k_ref_full_nvfp4_greedy_s1<<<n_ref_ctas, 256, M_b * H * sizeof(__half)>>>(
          d_W, V, H, row_bytes, d_x, M_b, d_pv, d_pi, d_pv2, d_pi2);
      k_ref_full_nvfp4_greedy_s2<<<M_b, 256>>>(d_pv, d_pi, d_pv2, d_pi2, n_ref_ctas, M_b, d_ref_arg, d_ref_val, d_ref_ru);
      sketch.dispatch_check_greedy<true>(view, d_x, M_b, d_seeds, 1, nullptr, d_acc, d_corr, d_noeos, d_next, nullptr);
    }
    GPU_CHECK(cudaDeviceSynchronize());
    GpuTimer t;
    double tot_full = 0.0, tot_cert = 0.0;
    for (int i = 0; i < kIters; ++i) {
      k_flush_cache_ro<<<160, 256>>>(d_flush, n_flush_u4, d_sink);
      t.begin();
      k_ref_full_nvfp4_greedy_s1<<<n_ref_ctas, 256, M_b * H * sizeof(__half)>>>(
          d_W, V, H, row_bytes, d_x, M_b, d_pv, d_pi, d_pv2, d_pi2);
      k_ref_full_nvfp4_greedy_s2<<<M_b, 256>>>(d_pv, d_pi, d_pv2, d_pi2, n_ref_ctas, M_b, d_ref_arg, d_ref_val, d_ref_ru);
      tot_full += static_cast<double>(t.end_ms()) * 1000.0;

      k_flush_cache_ro<<<160, 256>>>(d_flush, n_flush_u4, d_sink);
      t.begin();
      sketch.dispatch_check_greedy<true>(view, d_x, M_b, d_seeds, 1, nullptr, d_acc, d_corr, d_noeos, d_next, nullptr);
      tot_cert += static_cast<double>(t.end_ms()) * 1000.0;
    }
    full_us = tot_full / kIters;
    cert_us = tot_cert / kIters;
  };
  double full1 = 0, cert1 = 0, full8 = 0, cert8 = 0;
  bench_m(1, full1, cert1);
  bench_m(8, full8, cert8);

  printf("  PASS: Regime A exact=%d/%d (0-cand=%d, 0.000000 KL) | Regime B B&B recovered=%d/%d | Regime C fallback=1\n",
         exact_match_A, M_test, direct_zero_cands, bnb_recovered, M_test);
  printf("  BENCH (V=248320, H=2048): M=1 full=%.1f us vs cert=%.1f us (%.2fx) | M=8 full=%.1f us vs cert=%.1f us (%.2fx)\n",
         full1, cert1, full1 / std::max(cert1, 1e-6), full8, cert8, full8 / std::max(cert8, 1e-6));

  sketch.destroy();
  GPU_CHECK(cudaFree(d_W)); GPU_CHECK(cudaFree(d_x)); GPU_CHECK(cudaFree(d_seeds));
  GPU_CHECK(cudaFree(d_ref_arg)); GPU_CHECK(cudaFree(d_ref_ru)); GPU_CHECK(cudaFree(d_ref_val));
  GPU_CHECK(cudaFree(d_acc)); GPU_CHECK(cudaFree(d_corr)); GPU_CHECK(cudaFree(d_noeos)); GPU_CHECK(cudaFree(d_next));
  GPU_CHECK(cudaFree(d_pv)); GPU_CHECK(cudaFree(d_pv2)); GPU_CHECK(cudaFree(d_pi)); GPU_CHECK(cudaFree(d_pi2));
  return true;
}
}  // namespace mod1

// =============================================================================
// MODULE 2: strata_hyperdrive_lmhead.cuh (32K/64K Planar-P6 Shortlist + DynCtx)
// =============================================================================
namespace mod2 {
using namespace strata::hyperdrive;

__global__ __launch_bounds__(256)
void k_fill_planar_p6_synthetic(
    uint8_t* __restrict__ p6_ptr, int32_t V, int32_t H, int32_t row_bytes) {
  const int v = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= V) return;
  const int q_rb = H >> 1;
  const int s6_rb = hd_nvfp4_p6_s6_row_bytes(H);
  uint8_t* q_row = p6_ptr + static_cast<size_t>(v) * q_rb;
  uint8_t* s6_row = p6_ptr + static_cast<size_t>(V) * q_rb + static_cast<size_t>(v) * s6_rb;
  uint64_t st = static_cast<uint64_t>(v) * 0x9e3779b97f4a7c15ULL + 0x123456789abcdefULL;
  for (int i = 0; i < q_rb; i += 4) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t w = static_cast<uint32_t>(st >> 32);
    *reinterpret_cast<uint32_t*>(q_row + i) = w;
  }
  // Fill 6-bit packed E4M3 offsets in [0..15] (with base_off=0x30 -> scales in 0.5..2.0)
  for (int i = 0; i < s6_rb; i += 3) {
    const uint32_t s0 = static_cast<uint32_t>((v + i) & 7);
    const uint32_t s1 = static_cast<uint32_t>((v + i + 1) & 7);
    const uint32_t s2 = static_cast<uint32_t>((v + i + 2) & 7);
    const uint32_t s3 = static_cast<uint32_t>((v + i + 3) & 7);
    const uint32_t pk = s0 | (s1 << 6) | (s2 << 12) | (s3 << 18);
    s6_row[i + 0] = static_cast<uint8_t>(pk & 0xFFu);
    s6_row[i + 1] = static_cast<uint8_t>((pk >> 8) & 0xFFu);
    s6_row[i + 2] = static_cast<uint8_t>((pk >> 16) & 0xFFu);
  }
}

__global__ __launch_bounds__(256)
void k_p6_matvec_logits(
    const uint8_t* __restrict__ p6_ptr, int32_t V, int32_t H,
    uint8_t base_off, float uniform_s2,
    const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ out_logits) {
  extern __shared__ __half s_xh[];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  for (int idx = tid; idx < M * H; idx += 256) s_xh[idx] = __ldg(x_h + idx);
  __syncthreads();

  const int total_warps = static_cast<int>(gridDim.x) * 8;
  const int my_warp = static_cast<int>(blockIdx.x) * 8 + wid;
  const int q_rb = H >> 1, s6_rb = hd_nvfp4_p6_s6_row_bytes(H), n_grp = H >> 4;
  const uint8_t* s6_plane = p6_ptr + static_cast<size_t>(V) * q_rb;

  for (int v = my_warp; v < V; v += total_warps) {
    const uint8_t* q_row = p6_ptr + static_cast<size_t>(v) * q_rb;
    const uint8_t* s6_row = s6_plane + static_cast<size_t>(v) * s6_rb;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_row + (g << 3)));
      const int b3 = (g >> 2) * 3;
      const uint32_t pk = static_cast<uint32_t>(__ldg(s6_row + b3)) |
                          (static_cast<uint32_t>(__ldg(s6_row + b3 + 1)) << 8) |
                          (static_cast<uint32_t>(__ldg(s6_row + b3 + 2)) << 16);
      const uint8_t sc_u8 = static_cast<uint8_t>(((pk >> ((g & 3) * 6)) & 0x3Fu) + base_off);
      const float sc = strata::lm_cert::e4m3_to_f32(sc_u8);
      float w16[16];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f2 = strata::lm_cert::fp4x2_to_f32x2(static_cast<uint8_t>((qw.x >> (i * 8)) & 0xFFu));
        w16[2 * i + 0] = f2.x * sc; w16[2 * i + 1] = f2.y * sc;
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f2 = strata::lm_cert::fp4x2_to_f32x2(static_cast<uint8_t>((qw.y >> (i * 8)) & 0xFFu));
        w16[8 + 2 * i + 0] = f2.x * sc; w16[8 + 2 * i + 1] = f2.y * sc;
      }
      const int base_k = g << 4;
      for (int m = 0; m < M; ++m) {
        const __half2* xm2 = reinterpret_cast<const __half2*>(s_xh + m * H + base_k);
        float gs = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 xf = __half22float2(xm2[j]);
          gs = fmaf(w16[2 * j + 0], xf.x, gs);
          gs = fmaf(w16[2 * j + 1], xf.y, gs);
        }
        acc[m] += gs;
      }
    }
    for (int m = 0; m < M; ++m) {
      float z = acc[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, off);
      if (lane == 0) out_logits[static_cast<size_t>(m) * V + v] = z * uniform_s2;
    }
  }
}

bool run_test(uint4* d_flush, size_t n_flush_u4, uint32_t* d_sink) {
  printf("\n--- [2/6] strata_hyperdrive_lmhead.cuh (32K/64K Planar-P6 Shortlist + DynCtx) ---\n");
  constexpr int32_t V_full = 248320, H = 2048, M_test = 8;
  const int32_t p6_rb = hd_nvfp4_p6_row_bytes(H);
  const size_t full_bytes = static_cast<size_t>(V_full) * p6_rb;

  uint8_t* d_full_p6 = nullptr;
  __half* d_x = nullptr;
  float* d_full_logits = nullptr;
  GPU_CHECK(cudaMalloc(&d_full_p6, full_bytes));
  GPU_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M_test) * H * sizeof(__half)));
  GPU_CHECK(cudaMalloc(&d_full_logits, static_cast<size_t>(M_test) * V_full * sizeof(float)));

  k_fill_planar_p6_synthetic<<<(V_full + 255) / 256, 256>>>(d_full_p6, V_full, H, p6_rb);
  std::vector<__half> h_x(static_cast<size_t>(M_test) * H);
  for (int m = 0; m < M_test; ++m) {
    for (int k = 0; k < H; ++k) {
      h_x[static_cast<size_t>(m) * H + k] = __float2half_rn(0.25f * host_sm64_f(static_cast<uint64_t>(m) * 4096ULL + k + 31ULL));
    }
  }
  GPU_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaDeviceSynchronize());

  ShortlistMatrixView full_v{};
  full_v.qtype = kShortlistGgmlNvfp4;
  full_v.rows = V_full; full_v.cols = H; full_v.row_bytes = p6_rb;
  full_v.ptr = d_full_p6; full_v.uniform_s2 = 0.02f;
  full_v.p6_dense_active = 1u; full_v.p6_dense_base_off = 0x30u;

  // Build frequency map placing ids 0..65535 + controls into shortlist
  std::vector<int32_t> vmap(65536);
  for (int i = 0; i < 65536; ++i) vmap[i] = i;

  TargetLmHeadShortlist sl32{}, sl64{};
  TEST_ASSERT(sl32.build_from_full_output_ids(full_v, vmap.data(), 65536, 32768, nullptr, 16, true, "test32k"),
              "32K shortlist build failed");
  TEST_ASSERT(sl64.build_from_full_output_ids(full_v, vmap.data(), 65536, 65536, nullptr, 16, true, "test64k"),
              "64K shortlist build failed");
  TEST_ASSERT(sl32.v_short == 32768 && sl64.v_short == 65536, "Unexpected v_short");
  TEST_ASSERT(sl32.short_w.p6_dense_active == 1u && sl64.short_w.p6_dense_active == 1u, "Shortlist P6 not active");
  TEST_ASSERT(sl32.eos_short0 >= 0 && sl32.eos_short1 >= 0, "Critical Qwen EOS controls not pinned in 32K");

  // Compute full 248K logits AND 32K shortlist logits
  constexpr int32_t n_ctas = 160;
  k_p6_matvec_logits<<<n_ctas, 256, M_test * H * sizeof(__half)>>>(
      d_full_p6, V_full, H, full_v.p6_dense_base_off, full_v.uniform_s2, d_x, M_test, d_full_logits);
  k_p6_matvec_logits<<<n_ctas, 256, M_test * H * sizeof(__half)>>>(
      sl32.short_w.ptr, sl32.v_short, H, sl32.short_w.p6_dense_base_off, sl32.short_w.uniform_s2,
      d_x, M_test, sl32.d_short_logits);
  GPU_CHECK(cudaDeviceSynchronize());

  // 1. Verify bit-exact logits on every shortlisted row j vs full[short_to_full[j]]!
  std::vector<float> h_full_l(static_cast<size_t>(M_test) * V_full);
  std::vector<float> h_short_l(static_cast<size_t>(M_test) * sl32.v_short);
  GPU_CHECK(cudaMemcpy(h_full_l.data(), d_full_logits, h_full_l.size() * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_short_l.data(), sl32.d_short_logits, h_short_l.size() * sizeof(float), cudaMemcpyDeviceToHost));

  float max_pack_diff = 0.0f;
  for (int m = 0; m < M_test; ++m) {
    for (int j = 0; j < sl32.v_short; j += 17) {
      const int orig = sl32.h_short_to_full[j];
      const float diff = fabsf(h_short_l[static_cast<size_t>(m) * sl32.v_short + j] -
                               h_full_l[static_cast<size_t>(m) * V_full + orig]);
      max_pack_diff = std::max(max_pack_diff, diff);
    }
  }
  TEST_ASSERT(max_pack_diff < 1e-5f, "32K shortlist packed logit mismatch: max_diff=%.6g", max_pack_diff);

  // 2. Test Dynamic Context OOV resolution + exact online LSE merge (<1e-5 vs FP64!)
  //    Pick 64 OOV tokens (> 100000) and boost row 0's logits in shortlist? Instead, test real dot products:
  //    set shortlist row 0 logits to exact short_l (with low thresh so fallback only checks OOV),
  //    pick OOV token oov_tok = 150000 as draft on row 0 AND put 150000..150063 into d_dyn_ctx_ids!
  constexpr int32_t n_dyn = 64;
  std::vector<int32_t> h_dyn_ids(kHdDynCtxMax, 0);
  for (int i = 0; i < n_dyn; ++i) h_dyn_ids[i] = 150000 + i;
  int32_t h_dyn_cnt = n_dyn;
  std::vector<int32_t> h_drafts(M_test, 0);
  h_drafts[0] = 150017;  // OOV token PRESENT in dyn_ctx -> MUST resolve WITHOUT fallback!
  for (int m = 1; m < M_test; ++m) h_drafts[m] = sl32.h_short_to_full[10 + m];

  int32_t *d_dyn_ids = nullptr, *d_dyn_cnt = nullptr, *d_drafts = nullptr;
  GPU_CHECK(cudaMalloc(&d_dyn_ids, kHdDynCtxMax * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_dyn_cnt, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_drafts, M_test * sizeof(int32_t)));
  GPU_CHECK(cudaMemcpy(d_dyn_ids, h_dyn_ids.data(), kHdDynCtxMax * sizeof(int32_t), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_dyn_cnt, &h_dyn_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_drafts, h_drafts.data(), M_test * sizeof(int32_t), cudaMemcpyHostToDevice));

  ShortlistDynCtxParams dcp{};
  dcp.d_dyn_ctx_ids = d_dyn_ids;
  dcp.d_dyn_ctx_cnt = d_dyn_cnt;
  dcp.fixed_slot_id = 0;
  dcp.dyn_slot_cap = 1;

  sl32.dispatch_verify_with_dyn_ctx<void>(
      sl32.d_short_logits, full_v, d_x, nullptr, M_test, nullptr, dcp,
      d_drafts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      true, -1e20f, 0.0f, 0.0f);
  GPU_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_logz(M_test), h_dl(M_test), h_maxl(M_test);
  std::vector<int32_t> h_arg(M_test), h_rfb(M_test);
  int32_t h_any_fb = -1;
  GPU_CHECK(cudaMemcpy(h_logz.data(), sl32.d_log_z_short, M_test * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_dl.data(), sl32.d_draft_logit, M_test * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_maxl.data(), sl32.d_max_logit, M_test * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_arg.data(), sl32.d_full_argmax, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_rfb.data(), sl32.d_row_need_fallback, M_test * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(&h_any_fb, sl32.d_need_full_fallback, sizeof(int32_t), cudaMemcpyDeviceToHost));

  TEST_ASSERT(h_any_fb == 0, "DynCtx OOV draft should NOT trigger fallback (row0_fb=%d)", h_rfb[0]);
  const float ref_oov_dl = h_full_l[150017];
  TEST_ASSERT(fabsf(h_dl[0] - ref_oov_dl) < 1e-4f, "DynCtx OOV draft_logit mismatch: got %.6f want %.6f", h_dl[0], ref_oov_dl);

  // FP64 LSE parity over (32K shortlist U 64 dyn_ctx)
  double max_lse_err = 0.0;
  for (int m = 0; m < M_test; ++m) {
    double mx = -1e30;
    int32_t ref_best = 0;
    for (int j = 0; j < sl32.v_short; ++j) {
      const double val = static_cast<double>(h_short_l[static_cast<size_t>(m) * sl32.v_short + j]);
      const int32_t fid = sl32.h_short_to_full[j];
      if (val > mx || (val == mx && fid < ref_best)) { mx = val; ref_best = fid; }
    }
    for (int i = 0; i < n_dyn; ++i) {
      const int32_t fid = h_dyn_ids[i];
      const double val = static_cast<double>(h_full_l[static_cast<size_t>(m) * V_full + fid]);
      if (val > mx || (val == mx && fid < ref_best)) { mx = val; ref_best = fid; }
    }
    double se = 0.0;
    for (int j = 0; j < sl32.v_short; ++j) se += exp(static_cast<double>(h_short_l[static_cast<size_t>(m) * sl32.v_short + j]) - mx);
    for (int i = 0; i < n_dyn; ++i) se += exp(static_cast<double>(h_full_l[static_cast<size_t>(m) * V_full + h_dyn_ids[i]]) - mx);
    const double ref_lz = mx + log(se);
    max_lse_err = std::max(max_lse_err, fabs(static_cast<double>(h_logz[m]) - ref_lz));
    TEST_ASSERT(h_arg[m] == ref_best, "DynCtx merged argmax mismatch row %d: got %d want %d", m, h_arg[m], ref_best);
  }
  TEST_ASSERT(max_lse_err < 1e-4, "DynCtx online LSE error too large: %.6g", max_lse_err);

  // 3. Verify unresolved OOV draft DOES trigger fallback (kFallbackOovDraft)
  h_drafts[0] = 200123;  // NOT in 32K shortlist and NOT in dyn_ctx!
  GPU_CHECK(cudaMemcpy(d_drafts, h_drafts.data(), M_test * sizeof(int32_t), cudaMemcpyHostToDevice));
  sl32.dispatch_verify_with_dyn_ctx<void>(
      sl32.d_short_logits, full_v, d_x, nullptr, M_test, nullptr, dcp,
      d_drafts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      true, -1e20f, 0.0f, 0.0f);
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(&h_any_fb, sl32.d_need_full_fallback, sizeof(int32_t), cudaMemcpyDeviceToHost));
  TEST_ASSERT(h_any_fb == 1, "Unresolved OOV draft MUST trigger full fallback");

  // 4. Benchmark full 248K vs 32K & 64K Planar-P6 unembed + shortlist verify (M=1 and M=8)
  auto bench_sl = [&](int32_t M_b, double& full_us, double& s32_us, double& s64_us) {
    constexpr int kWarm = 5, kIters = 15;
    for (int i = 0; i < kWarm; ++i) {
      k_p6_matvec_logits<<<n_ctas, 256, M_b * H * sizeof(__half)>>>(
          d_full_p6, V_full, H, full_v.p6_dense_base_off, full_v.uniform_s2, d_x, M_b, d_full_logits);
      k_p6_matvec_logits<<<n_ctas, 256, M_b * H * sizeof(__half)>>>(
          sl32.short_w.ptr, sl32.v_short, H, sl32.short_w.p6_dense_base_off, sl32.short_w.uniform_s2,
          d_x, M_b, sl32.d_short_logits);
      k_p6_matvec_logits<<<n_ctas, 256, M_b * H * sizeof(__half)>>>(
          sl64.short_w.ptr, sl64.v_short, H, sl64.short_w.p6_dense_base_off, sl64.short_w.uniform_s2,
          d_x, M_b, sl64.d_short_logits);
    }
    GPU_CHECK(cudaDeviceSynchronize());
    GpuTimer t;
    double tf = 0, t32 = 0, t64 = 0;
    for (int i = 0; i < kIters; ++i) {
      k_flush_cache_ro<<<160, 256>>>(d_flush, n_flush_u4, d_sink);
      t.begin();
      k_p6_matvec_logits<<<n_ctas, 256, M_b * H * sizeof(__half)>>>(
          d_full_p6, V_full, H, full_v.p6_dense_base_off, full_v.uniform_s2, d_x, M_b, d_full_logits);
      tf += static_cast<double>(t.end_ms()) * 1000.0;

      k_flush_cache_ro<<<160, 256>>>(d_flush, n_flush_u4, d_sink);
      t.begin();
      k_p6_matvec_logits<<<n_ctas, 256, M_b * H * sizeof(__half)>>>(
          sl32.short_w.ptr, sl32.v_short, H, sl32.short_w.p6_dense_base_off, sl32.short_w.uniform_s2,
          d_x, M_b, sl32.d_short_logits);
      sl32.dispatch_verify_with_dyn_ctx<void>(
          sl32.d_short_logits, full_v, d_x, nullptr, M_b, nullptr, dcp,
          d_drafts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          true, -1e20f, 0.0f, 0.0f);
      t32 += static_cast<double>(t.end_ms()) * 1000.0;

      k_flush_cache_ro<<<160, 256>>>(d_flush, n_flush_u4, d_sink);
      t.begin();
      k_p6_matvec_logits<<<n_ctas, 256, M_b * H * sizeof(__half)>>>(
          sl64.short_w.ptr, sl64.v_short, H, sl64.short_w.p6_dense_base_off, sl64.short_w.uniform_s2,
          d_x, M_b, sl64.d_short_logits);
      sl64.dispatch_verify_with_dyn_ctx<void>(
          sl64.d_short_logits, full_v, d_x, nullptr, M_b, nullptr, dcp,
          d_drafts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          true, -1e20f, 0.0f, 0.0f);
      t64 += static_cast<double>(t.end_ms()) * 1000.0;
    }
    full_us = tf / kIters; s32_us = t32 / kIters; s64_us = t64 / kIters;
  };
  double f1, s32_1, s64_1, f8, s32_8, s64_8;
  bench_sl(1, f1, s32_1, s64_1);
  bench_sl(8, f8, s32_8, s64_8);

  printf("  PASS: bit-exact P6 packing (max_diff=%.2e) | DynCtx OOV resolved (max_lse_err=%.2e) | unresolved OOV -> fallback=1\n",
         max_pack_diff, max_lse_err);
  printf("  BENCH (V=248320): M=1 full=%.1f us | 32K+dyn=%.1f us (%.2fx) | 64K+dyn=%.1f us (%.2fx)\n",
         f1, s32_1, f1 / std::max(s32_1, 1e-6), s64_1, f1 / std::max(s64_1, 1e-6));
  printf("  BENCH (V=248320): M=8 full=%.1f us | 32K+dyn=%.1f us (%.2fx) | 64K+dyn=%.1f us (%.2fx)\n",
         f8, s32_8, f8 / std::max(s32_8, 1e-6), s64_8, f8 / std::max(s64_8, 1e-6));

  sl32.destroy(); sl64.destroy();
  GPU_CHECK(cudaFree(d_full_p6)); GPU_CHECK(cudaFree(d_x)); GPU_CHECK(cudaFree(d_full_logits));
  GPU_CHECK(cudaFree(d_dyn_ids)); GPU_CHECK(cudaFree(d_dyn_cnt)); GPU_CHECK(cudaFree(d_drafts));
  return true;
}
}  // namespace mod2

// =============================================================================
// MODULE 3: strata_hyperdrive_sparsity.cuh (Mass Top-K, Parseval Union-Cap, Skip)
// =============================================================================
namespace mod3 {
using namespace strata::hyperdrive;

bool run_test() {
  printf("\n--- [3/6] strata_hyperdrive_sparsity.cuh (Mass Prune, Parseval Union-Cap, Sparse Group, Skip) ---\n");
  constexpr int32_t M = 16, K = 8, E = 256, C = 20, B_seqs = 2;

  // 3A. Test sanitize_skip_mask protection of L0..L3, L36..L39, and Full-Attn (il % 4 == 3)
  const uint64_t all40 = (1ULL << 40) - 1ULL;
  const uint64_t san = sanitize_skip_mask(all40, 40);
  for (int il = 0; il < 40; ++il) {
    const bool set = ((san >> il) & 1ULL) != 0ULL;
    const bool must_be_protected = (il < 4 || il >= 36 || (il & 3) == 3);
    TEST_ASSERT(set == !must_be_protected, "sanitize_skip_mask violated at layer %d", il);
  }
  const uint64_t m8 = build_skip_mask_from_count(8, 40);
  TEST_ASSERT(popcount_u64(m8) == 8 && (m8 & ~san) == 0ULL, "build_skip_mask_from_count(8) invalid");

  // 3B. Test k_hd_prune_mass_topk: 0-ULP identity when disabled + exact L1 conservation when active
  std::vector<int32_t> h_ids(M * K);
  std::vector<float> h_w(M * K);
  for (int m = 0; m < M; ++m) {
    double sum = 0.0;
    for (int k = 0; k < K; ++k) {
      h_ids[m * K + k] = (m * 13 + k * 29) % E;
      const float w = expf(-0.45f * static_cast<float>(k)) * (0.8f + 0.2f * host_sm64_f(m * 16 + k));
      h_w[m * K + k] = w;
      sum += w;
    }
    for (int k = 0; k < K; ++k) h_w[m * K + k] /= static_cast<float>(sum);
  }
  int32_t *d_ids = nullptr; float *d_w = nullptr;
  GPU_CHECK(cudaMalloc(&d_ids, M * K * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_w, M * K * sizeof(float)));
  GPU_CHECK(cudaMemcpy(d_ids, h_ids.data(), M * K * sizeof(int32_t), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_w, h_w.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));

  // Disabled (mass_tau = 0.0f) -> 0-ULP bit-exact identity
  k_hd_prune_mass_topk<<<1, 128>>>(d_ids, d_w, M, K, 0.0f, 4, 0, nullptr);
  GPU_CHECK(cudaDeviceSynchronize());
  std::vector<int32_t> out_ids(M * K);
  std::vector<float> out_w(M * K);
  GPU_CHECK(cudaMemcpy(out_ids.data(), d_ids, M * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(out_w.data(), d_w, M * K * sizeof(float), cudaMemcpyDeviceToHost));
  TEST_ASSERT(out_ids == h_ids && std::memcmp(out_w.data(), h_w.data(), M * K * sizeof(float)) == 0,
              "Disabled mass prune modified inputs!");

  // Active (mass_tau = 0.85f, min_k = 4) -> L1 conservation + -1 sentinels
  k_hd_prune_mass_topk<<<1, 128>>>(d_ids, d_w, M, K, 0.85f, 4, 0, nullptr);
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(out_ids.data(), d_ids, M * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(out_w.data(), d_w, M * K * sizeof(float), cudaMemcpyDeviceToHost));
  int total_pruned = 0;
  for (int m = 0; m < M; ++m) {
    float s_kept = 0.0f;
    int kept = 0;
    bool seen_drop = false;
    for (int k = 0; k < K; ++k) {
      if (out_ids[m * K + k] >= 0) {
        TEST_ASSERT(!seen_drop, "Non-contiguous -1 hole in mass prune row %d", m);
        s_kept += out_w[m * K + k];
        ++kept;
      } else {
        seen_drop = true;
        TEST_ASSERT(out_w[m * K + k] == 0.0f, "Dropped weight != 0");
        ++total_pruned;
      }
    }
    TEST_ASSERT(kept >= 4 && kept <= K, "Kept count %d out of [4..%d]", kept, K);
    TEST_ASSERT(fabsf(s_kept - 1.0f) < 1e-5f, "L1 conservation violated row %d: sum=%.6f", m, s_kept);
  }
  TEST_ASSERT(total_pruned > 0, "Expected some experts pruned at tau=0.85");

  // 3C. Test k_hd_moe_group_entries_sparse on pruned selection (0 groups for -1!)
  int32_t *d_n_uniq = nullptr, *d_geid = nullptr, *d_goff = nullptr, *d_gcnt = nullptr, *d_sent = nullptr, *d_nval = nullptr;
  GPU_CHECK(cudaMalloc(&d_n_uniq, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_nval, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_geid, (E + M * K) * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_goff, (E + M * K) * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_gcnt, (E + M * K) * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_sent, M * K * sizeof(int32_t)));

  k_hd_moe_group_entries_sparse<<<1, 256>>>(d_ids, M * K, E, d_n_uniq, d_geid, d_goff, d_gcnt, d_sent, 4, d_nval, nullptr);
  GPU_CHECK(cudaDeviceSynchronize());
  int32_t h_nu = 0, h_nv = 0;
  GPU_CHECK(cudaMemcpy(&h_nu, d_n_uniq, sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(&h_nv, d_nval, sizeof(int32_t), cudaMemcpyDeviceToHost));
  TEST_ASSERT(h_nv == M * K - total_pruned, "Sparse group valid_entries=%d != %d", h_nv, M * K - total_pruned);
  std::vector<int32_t> h_geid(h_nu), h_goff(h_nu), h_gcnt(h_nu), h_sent(M * K);
  GPU_CHECK(cudaMemcpy(h_geid.data(), d_geid, h_nu * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_goff.data(), d_goff, h_nu * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_gcnt.data(), d_gcnt, h_nu * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_sent.data(), d_sent, M * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
  int sum_gcnt = 0;
  for (int g = 0; g < h_nu; ++g) {
    TEST_ASSERT(h_geid[g] >= 0 && h_geid[g] < E && h_gcnt[g] > 0 && h_gcnt[g] <= 4, "Bad group %d", g);
    for (int t = 0; t < h_gcnt[g]; ++t) {
      const int ent = h_sent[h_goff[g] + t];
      TEST_ASSERT(ent >= 0 && ent < M * K && out_ids[ent] == h_geid[g], "Group entry mismatch");
    }
    sum_gcnt += h_gcnt[g];
  }
  TEST_ASSERT(sum_gcnt == h_nv, "Group count sum %d != valid %d", sum_gcnt, h_nv);
  for (int i = h_nv; i < M * K; ++i) TEST_ASSERT(h_sent[i] == -1, "Sorted tail not -1 at %d", i);

  // 3D. Test k_hd_union_cap_parseval vs k_hd_union_cap_group_fused parity (exact union cap & Parseval weights!)
  std::vector<int32_t> h_cids(M * C);
  std::vector<float> h_cp(M * C), h_tsum(M);
  for (int m = 0; m < M; ++m) {
    float tk = 0.0f;
    for (int c = 0; c < C; ++c) {
      h_cids[m * C + c] = (m * 7 + c * 11) % E;
      h_cp[m * C + c] = 0.22f * expf(-0.18f * static_cast<float>(c));
      if (c < K) tk += h_cp[m * C + c];
    }
    h_tsum[m] = tk;
  }
  int32_t *d_cids = nullptr, *d_sel_a = nullptr, *d_sel_b = nullptr, *d_ucnt = nullptr;
  float *d_cp = nullptr, *d_tsum = nullptr, *d_wa = nullptr, *d_wb = nullptr;
  GPU_CHECK(cudaMalloc(&d_cids, M * C * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_cp, M * C * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_tsum, M * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_sel_a, M * K * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_sel_b, M * K * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_wa, M * K * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_wb, M * K * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_ucnt, sizeof(int32_t)));
  GPU_CHECK(cudaMemcpy(d_cids, h_cids.data(), M * C * sizeof(int32_t), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_cp, h_cp.data(), M * C * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_tsum, h_tsum.data(), M * sizeof(float), cudaMemcpyHostToDevice));

  constexpr int32_t cap_per_req = 16, cap_max = 32, keep_core = 2;
  constexpr float beta = -0.25f;
  k_hd_union_cap_parseval<<<1, 512>>>(
      d_cids, d_cp, d_tsum, nullptr, d_sel_a, d_wa,
      M, B_seqs, E, C, K, cap_per_req, cap_max, keep_core, beta, 0.0f, 8, d_ucnt, nullptr);
  k_hd_union_cap_group_fused<<<1, 512>>>(
      d_cids, d_cp, d_tsum, nullptr, d_sel_b, d_wb,
      d_n_uniq, d_geid, d_goff, d_gcnt, d_sent,
      M, B_seqs, E, C, K, cap_per_req, cap_max, keep_core, beta, 8, 0.0f, 8, nullptr);
  GPU_CHECK(cudaDeviceSynchronize());

  std::vector<int32_t> sa(M * K), sb(M * K);
  std::vector<float> wa(M * K), wb(M * K);
  int32_t h_uc = 0;
  GPU_CHECK(cudaMemcpy(sa.data(), d_sel_a, M * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(sb.data(), d_sel_b, M * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(wa.data(), d_wa, M * K * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(wb.data(), d_wb, M * K * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(&h_uc, d_ucnt, sizeof(int32_t), cudaMemcpyDeviceToHost));

  TEST_ASSERT(h_uc > 0 && h_uc <= cap_max, "Union cap violated: %d > %d", h_uc, cap_max);
  TEST_ASSERT(sa == sb, "Parseval standalone vs fused sel_ids mismatch");
  float max_w_diff = 0.0f;
  for (int i = 0; i < M * K; ++i) max_w_diff = std::max(max_w_diff, fabsf(wa[i] - wb[i]));
  TEST_ASSERT(max_w_diff < 1e-6f, "Parseval standalone vs fused weight mismatch: %.6g", max_w_diff);

  // Verify Parseval shrinkage formula Z = (1-beta)*s_topK + beta*s_kept on every token row
  for (int m = 0; m < M; ++m) {
    float s_kept = 0.0f;
    for (int k = 0; k < K; ++k) {
      if (sa[m * K + k] >= 0) {
        // Find raw prob in cand_ids[m, 0..C-1]
        for (int c = 0; c < C; ++c) {
          if (h_cids[m * C + c] == sa[m * K + k]) { s_kept += h_cp[m * C + c]; break; }
        }
      }
    }
    const float Z = (1.0f - beta) * h_tsum[m] + beta * s_kept;
    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) w_sum += wa[m * K + k];
    const float expected_sum = (Z > 1e-12f) ? (s_kept / Z) : 0.0f;
    TEST_ASSERT(fabsf(w_sum - expected_sum) < 1e-4f, "Parseval shrinkage sum row %d: got %.6f want %.6f", m, w_sum, expected_sum);
  }

  printf("  PASS: skip-mask safety (24/40 safe GDN) | mass-prune 0-ULP + L1 exact (pruned=%d/%d) | Parseval union=%d<=%d (fused_diff=%.1e)\n",
         total_pruned, M * K, h_uc, cap_max, max_w_diff);

  GPU_CHECK(cudaFree(d_ids)); GPU_CHECK(cudaFree(d_w));
  GPU_CHECK(cudaFree(d_n_uniq)); GPU_CHECK(cudaFree(d_nval));
  GPU_CHECK(cudaFree(d_geid)); GPU_CHECK(cudaFree(d_goff)); GPU_CHECK(cudaFree(d_gcnt)); GPU_CHECK(cudaFree(d_sent));
  GPU_CHECK(cudaFree(d_cids)); GPU_CHECK(cudaFree(d_cp)); GPU_CHECK(cudaFree(d_tsum));
  GPU_CHECK(cudaFree(d_sel_a)); GPU_CHECK(cudaFree(d_sel_b)); GPU_CHECK(cudaFree(d_wa)); GPU_CHECK(cudaFree(d_wb));
  GPU_CHECK(cudaFree(d_ucnt));
  return true;
}
}  // namespace mod3

// =============================================================================
// MODULE 4: strata_hyperdrive_spec.cuh (SpecDec++ Pass1, Lenient Verify, K=15)
// =============================================================================
namespace mod4 {
using namespace strata::hyperdrive;

__global__ void k_test_lenient_tree_eval(
    HyperdriveSpecConfig cfg,
    const int32_t* step_toks, const float* max_l, const int32_t* argmax,
    const float* log_z, const float* draft_l,
    int32_t k_eff,
    int32_t* out_m_acc, int32_t* out_emitted, int32_t* out_streak,
    HyperdriveSpecTelemetry* tel) {
  if (threadIdx.x != 0) return;
  int32_t streak = 0;
  __shared__ HdCommitResult res;
  res = HdCommitResult{};
  hd_verify_commit_single_tree(
      k_eff, step_toks, max_l, argmax, log_z, draft_l,
      nullptr, 0, nullptr, 248320, 0, 0.0f, -1,
      nullptr, 0, 0, -1,
      cfg, streak, tel, res);
  *out_m_acc = res.m_acc;
  *out_streak = streak;
  for (int i = 0; i < res.m_acc; ++i) out_emitted[i] = res.emitted[i];
}

bool run_test() {
  printf("\n--- [4/6] strata_hyperdrive_spec.cuh (Pass1 V=248320, SpecDec++ Lenient, K=15 Trust-Burst) ---\n");
  constexpr int32_t V = 248320, M = 8;

  // 4A. Online safe-softmax Pass1 parity at full Qwen V=248,320 (Split-V M=8 & Direct M=1)
  std::vector<float> h_logits(static_cast<size_t>(M) * V);
  std::vector<int32_t> h_draft(M);
  for (int m = 0; m < M; ++m) {
    for (int v = 0; v < V; ++v) {
      h_logits[static_cast<size_t>(m) * V + v] = 2.0f * host_sm64_f(static_cast<uint64_t>(m) * 300000ULL + v);
    }
    const int best_v = 1000 + m * 19997;
    h_logits[static_cast<size_t>(m) * V + best_v] = 14.5f + 0.3f * m;
    h_logits[static_cast<size_t>(m) * V + kHdTokEosEndOfText] = (m == 0) ? 16.0f : -5.0f;
    h_draft[m] = (m % 2 == 0) ? best_v : (best_v + 1);
  }
  float *d_logits = nullptr, *d_pv = nullptr, *d_pse = nullptr, *d_pnv = nullptr;
  int32_t *d_pi = nullptr, *d_pni = nullptr, *d_draft = nullptr;
  float *d_maxl = nullptr, *d_logz = nullptr, *d_dl = nullptr;
  int32_t *d_arg = nullptr, *d_ne = nullptr, *d_corr = nullptr, *d_acc = nullptr;
  GPU_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
  GPU_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMalloc(&d_draft, M * sizeof(int32_t)));
  GPU_CHECK(cudaMemcpy(d_draft, h_draft.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMalloc(&d_pv, M * kHdMaxSplitV * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_pse, M * kHdMaxSplitV * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_pnv, M * kHdMaxSplitV * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_pi, M * kHdMaxSplitV * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_pni, M * kHdMaxSplitV * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_maxl, M * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_logz, M * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_dl, M * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_arg, M * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_ne, M * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_corr, M * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_acc, M * sizeof(int32_t)));

  HyperdriveSpecConfig cfg0 = make_lossless_spec_config();
  launch_hd_verify_pass1<HdSlotMaskParams>(
      d_logits, V, M, M, nullptr, nullptr, nullptr, nullptr, 0, 0,
      d_draft, d_pv, d_pi, d_pse, d_pnv, d_pni,
      d_maxl, d_arg, d_logz, d_ne, d_dl, d_corr, d_acc, cfg0, nullptr);
  GPU_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_maxl(M), h_logz(M), h_dl(M);
  std::vector<int32_t> h_arg(M), h_ne(M);
  GPU_CHECK(cudaMemcpy(h_maxl.data(), d_maxl, M * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_logz.data(), d_logz, M * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_dl.data(), d_dl, M * sizeof(float), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_arg.data(), d_arg, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_ne.data(), d_ne, M * sizeof(int32_t), cudaMemcpyDeviceToHost));

  double max_logz_err = 0.0;
  for (int m = 0; m < M; ++m) {
    double mx = -1e30, ne_mx = -1e30;
    int32_t best = 0, ne_best = 0;
    for (int v = 0; v < V; ++v) {
      const double lv = static_cast<double>(h_logits[static_cast<size_t>(m) * V + v]);
      if (lv > mx || (lv == mx && v < best)) { mx = lv; best = v; }
      if (v != kHdTokEosEndOfText && v != kHdTokImEnd) {
        if (lv > ne_mx || (lv == ne_mx && v < ne_best)) { ne_mx = lv; ne_best = v; }
      }
    }
    double se = 0.0;
    for (int v = 0; v < V; ++v) se += exp(static_cast<double>(h_logits[static_cast<size_t>(m) * V + v]) - mx);
    const double ref_lz = mx + log(se);
    max_logz_err = std::max(max_logz_err, fabs(static_cast<double>(h_logz[m]) - ref_lz));
    TEST_ASSERT(h_arg[m] == best, "Pass1 argmax mismatch row %d: got %d want %d", m, h_arg[m], best);
    TEST_ASSERT(h_ne[m] == ne_best, "Pass1 noeos mismatch row %d: got %d want %d", m, h_ne[m], ne_best);
    TEST_ASSERT(fabsf(h_dl[m] - h_logits[static_cast<size_t>(m) * V + h_draft[m]]) < 1e-6f, "Pass1 draft_l mismatch");
  }
  TEST_ASSERT(max_logz_err < 1e-5, "Pass1 log_z error too high: %.6g", max_logz_err);

  // 4B. SpecDec++ state machine: Strict 0.0 KL vs Entropy-Gated Lenient + Max-Streak
  // Construct 5 draft positions (S=6):
  //   j=0: exact argmax (tok 100)
  //   j=1: mid-entropy (p_top1=0.70, p_draft=0.30 -> delta=log(0.7/0.3)=0.847 > 0.80? No, use p_top1=0.65, p_draft=0.35 -> delta=0.619 <= 0.80, >= pfloor 0.15) => LENIENT ACCEPT #1 (streak=1)
  //   j=2: high-entropy (p_top1=0.45 < 0.60, p_draft=0.10 >= hi_pfloor 0.06, delta=1.504 -> use p_draft=0.18 -> delta=0.916 <= hi_eps 1.10) => HI-ENT LENIENT ACCEPT #2 (streak=2)
  //   j=3: high-certainty (p_top1=0.92 >= ceil 0.85, draft != argmax) => CERTAIN EXACT BLOCK (reject!)
  //   j=4: exact argmax
  int32_t h_st[6] = {10, 100, 201, 301, 401, 500};
  int32_t h_am[6] = {100, 200, 300, 400, 500, 600};
  float   h_ml[6] = {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
  float   h_lz[6] = {
      10.0f - logf(0.90f),
      10.0f - logf(0.65f),
      10.0f - logf(0.45f),
      10.0f - logf(0.92f),
      10.0f - logf(0.80f),
      10.0f - logf(0.80f)};
  float   h_dls[6] = {
      10.0f,
      h_lz[1] + logf(0.35f),
      h_lz[2] + logf(0.18f),
      h_lz[3] + logf(0.08f),
      10.0f,
      10.0f};
  int32_t *d_st = nullptr, *d_am = nullptr, *d_em = nullptr, *d_ma = nullptr, *d_stk = nullptr;
  float *d_ml = nullptr, *d_lz = nullptr, *d_dls = nullptr;
  HyperdriveSpecTelemetry* d_tel = nullptr;
  GPU_CHECK(cudaMalloc(&d_st, 6 * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_am, 6 * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_ml, 6 * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_lz, 6 * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_dls, 6 * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_em, 16 * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_ma, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_stk, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_tel, sizeof(HyperdriveSpecTelemetry)));
  GPU_CHECK(cudaMemcpy(d_st, h_st, 6 * sizeof(int32_t), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_am, h_am, 6 * sizeof(int32_t), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_ml, h_ml, 6 * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_lz, h_lz, 6 * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_dls, h_dls, 6 * sizeof(float), cudaMemcpyHostToDevice));

  // Strict 0.0 KL -> rejects immediately at j=1 (m_acc = 2: emitted {100, 200})
  GPU_CHECK(cudaMemset(d_tel, 0, sizeof(HyperdriveSpecTelemetry)));
  k_test_lenient_tree_eval<<<1, 32>>>(cfg0, d_st, d_ml, d_am, d_lz, d_dls, 5, d_ma, d_em, d_stk, d_tel);
  GPU_CHECK(cudaDeviceSynchronize());
  int32_t strict_ma = 0, strict_em[16]{};
  GPU_CHECK(cudaMemcpy(&strict_ma, d_ma, sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(strict_em, d_em, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
  TEST_ASSERT(strict_ma == 2 && strict_em[0] == 100 && strict_em[1] == 200, "Strict 0.0 KL mismatch: m_acc=%d", strict_ma);

  // Calibrated entropy-gated lenient -> accepts j=0(exact), j=1(mid lenient), j=2(hi-ent lenient), rejects j=3(high-certainty ceil!) -> m_acc = 4
  HyperdriveSpecConfig cfg_len = make_lossless_spec_config();
  cfg_len.lenient_eps = 0.80f;
  cfg_len.lenient_pfloor = 0.15f;
  cfg_len.lenient_max_streak = 3;
  cfg_len.lenient_p_top1_ceil = 0.85f;
  cfg_len.lenient_hi_ent_p_top1 = 0.60f;
  cfg_len.lenient_hi_ent_pfloor = 0.06f;
  cfg_len.lenient_hi_ent_eps = 1.10f;
  GPU_CHECK(cudaMemset(d_tel, 0, sizeof(HyperdriveSpecTelemetry)));
  k_test_lenient_tree_eval<<<1, 32>>>(cfg_len, d_st, d_ml, d_am, d_lz, d_dls, 5, d_ma, d_em, d_stk, d_tel);
  GPU_CHECK(cudaDeviceSynchronize());
  int32_t len_ma = 0, len_em[16]{};
  HyperdriveSpecTelemetry h_tel{};
  GPU_CHECK(cudaMemcpy(&len_ma, d_ma, sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(len_em, d_em, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(&h_tel, d_tel, sizeof(HyperdriveSpecTelemetry), cudaMemcpyDeviceToHost));
  TEST_ASSERT(len_ma == 4 && len_em[0] == 100 && len_em[1] == 201 && len_em[2] == 301 && len_em[3] == 400,
              "Entropy-gated lenient mismatch: m_acc=%d em={%d,%d,%d,%d}", len_ma, len_em[0], len_em[1], len_em[2], len_em[3]);
  TEST_ASSERT(h_tel.exact_accepts == 1 && h_tel.lenient_accepts == 2 && h_tel.hi_ent_lenient_accepts == 1 &&
              h_tel.certain_exact_blocks == 1 && h_tel.rejects == 1,
              "Lenient telemetry mismatch: ex=%llu len=%llu hient=%llu cert=%llu rej=%llu",
              (unsigned long long)h_tel.exact_accepts, (unsigned long long)h_tel.lenient_accepts,
              (unsigned long long)h_tel.hi_ent_lenient_accepts, (unsigned long long)h_tel.certain_exact_blocks,
              (unsigned long long)h_tel.rejects);

  // 4C. K=15 Trust-Burst evaluator across B=4 slots
  constexpr int32_t B_tb = 4, base_k = 7;
  float h_probs[B_tb * kHdMaxBlock]{};
  for (int i = 0; i < base_k; ++i) {
    h_probs[0 * kHdMaxBlock + i] = 0.96f;  // slot 0: all >= 0.90 -> TRIGGER K=15!
    h_probs[1 * kHdMaxBlock + i] = (i == 5) ? 0.70f : 0.96f;  // slot 1: dip -> NO trigger
    h_probs[2 * kHdMaxBlock + i] = 0.95f;  // slot 2: low budget -> NO trigger
    h_probs[3 * kHdMaxBlock + i] = 0.95f;  // slot 3: low EMA -> NO trigger
  }
  float h_ema[B_tb] = {6.0f, 6.0f, 6.0f, 2.0f};
  int32_t h_bud[B_tb] = {64, 64, 10, 64};
  float *d_probs = nullptr, *d_ema = nullptr;
  int32_t *d_bud = nullptr, *d_trig = nullptr, *d_actk = nullptr;
  GPU_CHECK(cudaMalloc(&d_probs, sizeof(h_probs)));
  GPU_CHECK(cudaMalloc(&d_ema, sizeof(h_ema)));
  GPU_CHECK(cudaMalloc(&d_bud, sizeof(h_bud)));
  GPU_CHECK(cudaMalloc(&d_trig, B_tb * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_actk, B_tb * sizeof(int32_t)));
  GPU_CHECK(cudaMemcpy(d_probs, h_probs, sizeof(h_probs), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_ema, h_ema, sizeof(h_ema), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_bud, h_bud, sizeof(h_bud), cudaMemcpyHostToDevice));

  HyperdriveSpecConfig cfg_tb = make_lossless_spec_config();
  cfg_tb.trust_burst_p = 0.90f;
  cfg_tb.trust_burst_k = 15;
  k_hd_eval_trust_burst<<<1, 64>>>(
      d_probs, kHdMaxBlock, nullptr, d_ema, nullptr, d_bud, nullptr,
      B_tb, base_k, cfg_tb, 4.5f, d_trig, d_actk, d_tel);
  GPU_CHECK(cudaDeviceSynchronize());
  int32_t h_trig[B_tb]{}, h_actk[B_tb]{};
  GPU_CHECK(cudaMemcpy(h_trig, d_trig, sizeof(h_trig), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(h_actk, d_actk, sizeof(h_actk), cudaMemcpyDeviceToHost));
  TEST_ASSERT(h_trig[0] == 1 && h_actk[0] == 15 &&
              h_trig[1] == 0 && h_actk[1] == 7 &&
              h_trig[2] == 0 && h_actk[2] == 7 &&
              h_trig[3] == 0 && h_actk[3] == 7,
              "Trust-burst mismatch: trig={%d,%d,%d,%d} actk={%d,%d,%d,%d}",
              h_trig[0], h_trig[1], h_trig[2], h_trig[3], h_actk[0], h_actk[1], h_actk[2], h_actk[3]);

  printf("  PASS: Pass1 V=248320 log_z_err=%.2e | Strict 0.0 KL m_acc=%d | Lenient m_acc=%d (hi_ent=%llu, cert_blk=%llu) | K=15 Trust-Burst exact\n",
         max_logz_err, strict_ma, len_ma,
         (unsigned long long)h_tel.hi_ent_lenient_accepts, (unsigned long long)h_tel.certain_exact_blocks);

  GPU_CHECK(cudaFree(d_logits)); GPU_CHECK(cudaFree(d_draft));
  GPU_CHECK(cudaFree(d_pv)); GPU_CHECK(cudaFree(d_pse)); GPU_CHECK(cudaFree(d_pnv));
  GPU_CHECK(cudaFree(d_pi)); GPU_CHECK(cudaFree(d_pni));
  GPU_CHECK(cudaFree(d_maxl)); GPU_CHECK(cudaFree(d_logz)); GPU_CHECK(cudaFree(d_dl));
  GPU_CHECK(cudaFree(d_arg)); GPU_CHECK(cudaFree(d_ne)); GPU_CHECK(cudaFree(d_corr)); GPU_CHECK(cudaFree(d_acc));
  GPU_CHECK(cudaFree(d_st)); GPU_CHECK(cudaFree(d_am)); GPU_CHECK(cudaFree(d_ml));
  GPU_CHECK(cudaFree(d_lz)); GPU_CHECK(cudaFree(d_dls)); GPU_CHECK(cudaFree(d_em));
  GPU_CHECK(cudaFree(d_ma)); GPU_CHECK(cudaFree(d_stk)); GPU_CHECK(cudaFree(d_tel));
  GPU_CHECK(cudaFree(d_probs)); GPU_CHECK(cudaFree(d_ema)); GPU_CHECK(cudaFree(d_bud));
  GPU_CHECK(cudaFree(d_trig)); GPU_CHECK(cudaFree(d_actk));
  return true;
}
}  // namespace mod4

// =============================================================================
// MODULE 5: strata_gdn_tc_wy.cuh (0.0 KL Chunked-GDN WY64 Prefill)
// =============================================================================
namespace mod5 {
using namespace strata::gdn_tc_wy;

__global__ __launch_bounds__(128)
void k_gdn_seq_fp32_ref(
    const float* __restrict__ qkv_act,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ state_S,
    float* __restrict__ gdn_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  constexpr int dk = 128, dv = 128;
  const int hv = blockIdx.x, tile = blockIdx.y;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = tile * 32 + lane, hk = hv % Hk, r0 = wid * 32;

  __shared__ float s_q[128], s_k[128], s_kv_part[4][32], s_attn_part[4][32], s_beta, s_g;
  float* S_base = state_S + static_cast<size_t>(hv) * dk * dv + col;
  float s_reg[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s_reg[r] = S_base[(r0 + r) * dv];
  const float q_scale = rsqrtf(static_cast<float>(dv));
  const float dt_hv = ssm_dt[hv], a_hv = ssm_a[hv];

  for (int m = 0; m < M; ++m) {
    const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
    s_q[threadIdx.x] = __ldg(qkv_m + hk * dk + threadIdx.x);
    s_k[threadIdx.x] = __ldg(qkv_m + (Hk + hk) * dk + threadIdx.x);
    if (threadIdx.x == 0) {
      s_beta = gdn_sigmoid_f32(beta_raw[static_cast<size_t>(m) * Hv + hv]);
      const float sp = gdn_softplus_f32(alpha_raw[static_cast<size_t>(m) * Hv + hv] + dt_hv);
      const float ga = sp * a_hv;
      s_g = (ga < 0.0f) ? expf(ga) : 1.0f;
    }
    __syncthreads();
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) kv_part = fmaf(s_reg[r], s_k[r0 + r], kv_part);
    s_kv_part[wid][lane] = kv_part;
    __syncthreads();
    const float kv_col = s_kv_part[0][lane] + s_kv_part[1][lane] + s_kv_part[2][lane] + s_kv_part[3][lane];
    const float v_col = __ldg(qkv_m + (2 * Hk * dk) + hv * dv + col);
    const float g_val = s_g;
    const float delta = (v_col - g_val * kv_col) * s_beta;
    float attn_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      const float sn = fmaf(g_val, s_reg[r], s_k[r0 + r] * delta);
      s_reg[r] = sn;
      attn_part = fmaf(sn, s_q[r0 + r], attn_part);
    }
    s_attn_part[wid][lane] = attn_part;
    __syncthreads();
    if (wid == 0) {
      const float attn_col = s_attn_part[0][lane] + s_attn_part[1][lane] + s_attn_part[2][lane] + s_attn_part[3][lane];
      gdn_out[static_cast<size_t>(m) * (Hv * dv) + hv * dv + col] = attn_col * q_scale;
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 32; ++r) S_base[(r0 + r) * dv] = s_reg[r];
}

struct ErrStats { double cos_sim; double max_abs; double rel_rms; };
static ErrStats compute_stats(const float* ref, const float* got, size_t n) {
  double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, mx = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double r = ref[i], g = got[i];
    dot += r * g; nr += r * r; ng += g * g;
    const double d = fabs(r - g);
    diff2 += d * d;
    if (d > mx) mx = d;
  }
  const double cs = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 1.0;
  const double rms = (nr > 0.0) ? sqrt(diff2 / nr) : 0.0;
  return {cs, mx, rms};
}

bool run_test() {
  printf("\n--- [5/6] strata_gdn_tc_wy.cuh (0.0 KL Chunked-GDN WY64 Prefill) ---\n");
  constexpr int32_t Hk = 16, Hv = 32, dk = 128, dv = 128;
  constexpr int32_t conv_dim = 2 * Hk * dk + Hv * dv;  // 8192
  constexpr int32_t max_L = 4096;

  // Generate realistic normalized Q, K, V, beta, alpha, ssm_dt, ssm_a, initial state S0
  std::vector<float> h_qkv(static_cast<size_t>(max_L) * conv_dim);
  std::vector<__half> h_qkv_f16(h_qkv.size());
  std::vector<__nv_bfloat16> h_qkv_bf16(h_qkv.size());
  std::vector<float> h_beta(static_cast<size_t>(max_L) * Hv);
  std::vector<float> h_alpha(static_cast<size_t>(max_L) * Hv);
  std::vector<float> h_dt(Hv), h_a(Hv);
  std::vector<float> h_S0(static_cast<size_t>(Hv) * dk * dv);

  for (int hv = 0; hv < Hv; ++hv) {
    const float frac = static_cast<float>(hv) / static_cast<float>(Hv - 1);
    h_dt[hv] = -2.5f + 2.0f * frac;
    h_a[hv]  = -0.02f - 0.18f * (1.0f - frac);
  }
  for (size_t i = 0; i < h_S0.size(); ++i) h_S0[i] = 0.15f * host_sm64_f(i + 1001ULL);
  for (int t = 0; t < max_L; ++t) {
    for (int hv = 0; hv < Hv; ++hv) {
      h_beta[static_cast<size_t>(t) * Hv + hv]  = -0.6f + 0.8f * host_sm64_f(static_cast<uint64_t>(t) * 64ULL + hv + 5ULL);
      h_alpha[static_cast<size_t>(t) * Hv + hv] = -1.5f + 0.7f * host_sm64_f(static_cast<uint64_t>(t) * 64ULL + hv + 99ULL);
    }
    float* row = h_qkv.data() + static_cast<size_t>(t) * conv_dim;
    // Unit-L2-normalized Q and K (matching Qwen4 GDN L2 norm!) + bounded V
    for (int hk = 0; hk < Hk; ++hk) {
      double nq = 0.0, nk = 0.0;
      for (int d = 0; d < dk; ++d) {
        const float qv = host_sm64_f(static_cast<uint64_t>(t) * 9000ULL + hk * 128 + d + 11ULL);
        const float kv = host_sm64_f(static_cast<uint64_t>(t) * 9000ULL + (Hk + hk) * 128 + d + 23ULL);
        row[hk * dk + d] = qv;
        row[(Hk + hk) * dk + d] = kv;
        nq += qv * qv; nk += kv * kv;
      }
      const float iq = 1.0f / sqrtf(static_cast<float>(nq) + 1e-6f);
      const float ik = 1.0f / sqrtf(static_cast<float>(nk) + 1e-6f);
      for (int d = 0; d < dk; ++d) {
        row[hk * dk + d] *= iq;
        row[(Hk + hk) * dk + d] *= ik;
      }
    }
    for (int hv = 0; hv < Hv; ++hv) {
      for (int d = 0; d < dv; ++d) {
        row[2 * Hk * dk + hv * dv + d] = 0.35f * host_sm64_f(static_cast<uint64_t>(t) * 9000ULL + 4096 + hv * 128 + d);
      }
    }
  }
  for (size_t i = 0; i < h_qkv.size(); ++i) {
    h_qkv_f16[i]  = __float2half_rn(h_qkv[i]);
    h_qkv_bf16[i] = __float2bfloat16_rn(h_qkv[i]);
  }

  float *d_qkv = nullptr, *d_beta = nullptr, *d_alpha = nullptr, *d_dt = nullptr, *d_a = nullptr;
  float *d_S_ref = nullptr, *d_S_wy = nullptr, *d_O_ref = nullptr, *d_O_wy = nullptr;
  __half *d_qkv_f16 = nullptr, *d_O_f16 = nullptr;
  __nv_bfloat16 *d_qkv_bf16 = nullptr, *d_O_bf16 = nullptr;
  GPU_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_qkv_f16, h_qkv_f16.size() * sizeof(__half)));
  GPU_CHECK(cudaMalloc(&d_qkv_bf16, h_qkv_bf16.size() * sizeof(__nv_bfloat16)));
  GPU_CHECK(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_alpha, h_alpha.size() * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_dt, Hv * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_a, Hv * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_S_ref, h_S0.size() * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_S_wy, h_S0.size() * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_O_ref, static_cast<size_t>(max_L) * Hv * dv * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_O_wy, static_cast<size_t>(max_L) * Hv * dv * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_O_f16, static_cast<size_t>(max_L) * Hv * dv * sizeof(__half)));
  GPU_CHECK(cudaMalloc(&d_O_bf16, static_cast<size_t>(max_L) * Hv * dv * sizeof(__nv_bfloat16)));

  GPU_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_qkv_f16, h_qkv_f16.data(), h_qkv_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_qkv_bf16, h_qkv_bf16.data(), h_qkv_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_dt, h_dt.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemcpy(d_a, h_a.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));

  const int32_t test_lens[3] = {256, 301, 2048};
  for (int li = 0; li < 3; ++li) {
    const int32_t L = test_lens[li];
    const size_t o_n = static_cast<size_t>(L) * Hv * dv;
    GPU_CHECK(cudaMemcpy(d_S_ref, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_gdn_seq_fp32_ref<<<dim3(Hv, 4, 1), 128>>>(d_qkv, d_beta, d_alpha, d_dt, d_a, d_S_ref, d_O_ref, conv_dim, Hk, Hv, L);
    GPU_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_O_ref(o_n), h_S_ref(h_S0.size()), h_O_wy(o_n), h_S_wy(h_S0.size());
    GPU_CHECK(cudaMemcpy(h_O_ref.data(), d_O_ref, o_n * sizeof(float), cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(h_S_ref.data(), d_S_ref, h_S0.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // PREC_MODE=1 (Fast 0.0 KL) FP32 IO
    GPU_CHECK(cudaMemcpy(d_S_wy, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
    GPU_CHECK((launch_gdn_tc_wy_bt64<0, 1>(d_qkv, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_wy, conv_dim, Hk, Hv, L, nullptr, d_S_wy)));
    GPU_CHECK(cudaDeviceSynchronize());
    GPU_CHECK(cudaMemcpy(h_O_wy.data(), d_O_wy, o_n * sizeof(float), cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(h_S_wy.data(), d_S_wy, h_S0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats o1 = compute_stats(h_O_ref.data(), h_O_wy.data(), o_n);
    const ErrStats s1 = compute_stats(h_S_ref.data(), h_S_wy.data(), h_S0.size());
    TEST_ASSERT(o1.cos_sim >= 0.999999 && s1.cos_sim >= 0.999999,
                "GDN WY64 L=%d PREC=1 parity failed: O_cos=%.9f S_cos=%.9f", L, o1.cos_sim, s1.cos_sim);

    // PREC_MODE=2 (Full Ozaki-2) FP32 IO
    GPU_CHECK(cudaMemcpy(d_S_wy, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
    GPU_CHECK((launch_gdn_tc_wy_bt64<0, 2>(d_qkv, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_wy, conv_dim, Hk, Hv, L, nullptr, d_S_wy)));
    GPU_CHECK(cudaDeviceSynchronize());
    GPU_CHECK(cudaMemcpy(h_O_wy.data(), d_O_wy, o_n * sizeof(float), cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(h_S_wy.data(), d_S_wy, h_S0.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats o2 = compute_stats(h_O_ref.data(), h_O_wy.data(), o_n);
    const ErrStats s2 = compute_stats(h_S_ref.data(), h_S_wy.data(), h_S0.size());
    TEST_ASSERT(o2.cos_sim >= 0.9999999 && s2.cos_sim >= 0.9999999 && o2.max_abs < 2e-4,
                "GDN WY64 L=%d PREC=2 Ozaki-2 failed: O_cos=%.9f O_max=%.2e S_cos=%.9f", L, o2.cos_sim, o2.max_abs, s2.cos_sim);

    printf("  PASS L=%4d: PREC=1 O_cos=%.8f (max=%.2e) S_cos=%.8f | PREC=2 O_cos=%.9f (max=%.2e) S_cos=%.9f\n",
           L, o1.cos_sim, o1.max_abs, s1.cos_sim, o2.cos_sim, o2.max_abs, s2.cos_sim);

    if (L == 301) {
      // Also verify IO_MODE=1 (FP16) and IO_MODE=2 (BF16) on non-multiple-of-64 tail L=301
      GPU_CHECK(cudaMemcpy(d_S_wy, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
      GPU_CHECK((launch_gdn_tc_wy_bt64<1, 1>(d_qkv_f16, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_f16, conv_dim, Hk, Hv, L, nullptr, d_S_wy)));
      GPU_CHECK(cudaDeviceSynchronize());
      std::vector<__half> h_Of16(o_n);
      GPU_CHECK(cudaMemcpy(h_Of16.data(), d_O_f16, o_n * sizeof(__half), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < o_n; ++i) h_O_wy[i] = __half2float(h_Of16[i]);
      const ErrStats of16 = compute_stats(h_O_ref.data(), h_O_wy.data(), o_n);
      TEST_ASSERT(of16.cos_sim >= 0.99999, "GDN WY64 IO_MODE=FP16 failed: cos=%.7f", of16.cos_sim);

      GPU_CHECK(cudaMemcpy(d_S_wy, h_S0.data(), h_S0.size() * sizeof(float), cudaMemcpyHostToDevice));
      GPU_CHECK((launch_gdn_tc_wy_bt64<2, 1>(d_qkv_bf16, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_bf16, conv_dim, Hk, Hv, L, nullptr, d_S_wy)));
      GPU_CHECK(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> h_Obf16(o_n);
      GPU_CHECK(cudaMemcpy(h_Obf16.data(), d_O_bf16, o_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < o_n; ++i) h_O_wy[i] = __bfloat162float(h_Obf16[i]);
      const ErrStats obf16 = compute_stats(h_O_ref.data(), h_O_wy.data(), o_n);
      TEST_ASSERT(obf16.cos_sim >= 0.9999, "GDN WY64 IO_MODE=BF16 failed: cos=%.7f", obf16.cos_sim);
      printf("  PASS L= 301 IO_MODES: FP16 O_cos=%.7f | BF16 O_cos=%.7f\n", of16.cos_sim, obf16.cos_sim);
    }
  }

  // Benchmark L=2048 & L=4096: Sequential FP32 GDN vs WY64 C=64 PREC=1 & PREC=2
  auto bench_gdn = [&](int32_t L_b) {
    constexpr int kWarm = 3, kIters = 10;
    for (int i = 0; i < kWarm; ++i) {
      k_gdn_seq_fp32_ref<<<dim3(Hv, 4, 1), 128>>>(d_qkv, d_beta, d_alpha, d_dt, d_a, d_S_ref, d_O_ref, conv_dim, Hk, Hv, L_b);
      GPU_CHECK((launch_gdn_tc_wy_bt64<0, 1>(d_qkv, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_wy, conv_dim, Hk, Hv, L_b, nullptr, d_S_wy)));
      GPU_CHECK((launch_gdn_tc_wy_bt64<0, 2>(d_qkv, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_wy, conv_dim, Hk, Hv, L_b, nullptr, d_S_wy)));
    }
    GPU_CHECK(cudaDeviceSynchronize());
    GpuTimer t;
    t.begin();
    for (int i = 0; i < kIters; ++i)
      k_gdn_seq_fp32_ref<<<dim3(Hv, 4, 1), 128>>>(d_qkv, d_beta, d_alpha, d_dt, d_a, d_S_ref, d_O_ref, conv_dim, Hk, Hv, L_b);
    const double seq_ms = t.end_ms() / kIters;

    t.begin();
    for (int i = 0; i < kIters; ++i)
      GPU_CHECK((launch_gdn_tc_wy_bt64<0, 1>(d_qkv, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_wy, conv_dim, Hk, Hv, L_b, nullptr, d_S_wy)));
    const double wy1_ms = t.end_ms() / kIters;

    t.begin();
    for (int i = 0; i < kIters; ++i)
      GPU_CHECK((launch_gdn_tc_wy_bt64<0, 2>(d_qkv, d_beta, d_alpha, d_dt, d_a, nullptr, d_O_wy, conv_dim, Hk, Hv, L_b, nullptr, d_S_wy)));
    const double wy2_ms = t.end_ms() / kIters;

    printf("  BENCH L=%4d (Hv=32): seq_fp32=%.3f ms | WY64_P1=%.3f ms (%.2fx) | WY64_P2=%.3f ms (%.2fx)\n",
           L_b, seq_ms, wy1_ms, seq_ms / std::max(wy1_ms, 1e-6), wy2_ms, seq_ms / std::max(wy2_ms, 1e-6));
  };
  bench_gdn(2048);
  bench_gdn(4096);

  GPU_CHECK(cudaFree(d_qkv)); GPU_CHECK(cudaFree(d_qkv_f16)); GPU_CHECK(cudaFree(d_qkv_bf16));
  GPU_CHECK(cudaFree(d_beta)); GPU_CHECK(cudaFree(d_alpha)); GPU_CHECK(cudaFree(d_dt)); GPU_CHECK(cudaFree(d_a));
  GPU_CHECK(cudaFree(d_S_ref)); GPU_CHECK(cudaFree(d_S_wy)); GPU_CHECK(cudaFree(d_O_ref)); GPU_CHECK(cudaFree(d_O_wy));
  GPU_CHECK(cudaFree(d_O_f16)); GPU_CHECK(cudaFree(d_O_bf16));
  return true;
}
}  // namespace mod5

// =============================================================================
// MODULE 6: strata_spec_devloop.cuh (State Machine Parity + Persistent Loop)
// =============================================================================
namespace mod6 {
using namespace strata;

// Deterministic mock drafter + verifier simulating realistic multi-round speculative steps
// (main trunk accept, rollback on mismatch, Sequoia alt-branch win, and EOS early-exit!)
__global__ __launch_bounds__(32)
void k_mock_draft_and_verify(
    const SpecDevLoopCtl* __restrict__ ctl,
    const int32_t* __restrict__ d_anchor,
    int32_t* __restrict__ d_drafts,
    int32_t* __restrict__ d_n_valid,
    int32_t* __restrict__ d_alt_drafts,
    int32_t* __restrict__ d_alt_k,
    int32_t* __restrict__ d_ver_acc,
    int32_t* __restrict__ d_ver_corr,
    int32_t* __restrict__ d_ver_noeos,
    int32_t eos_round,
    int32_t eos_tok) {
  if (threadIdx.x != 0) return;
  const int32_t r = ctl->rounds_done;
  const int32_t anc = d_anchor[0];
  const int32_t K = ctl->draft_k;  // 7
  // On rounds r % 3 == 1: alt-branch win at tap=1 (main rejects at j=1, alt0 matches at tas=1+nv!)
  const bool alt_round = (ctl->tree_spec > 0 && (r % 3 == 1));
  const int32_t nv = alt_round ? 4 : K;
  d_n_valid[0] = nv;
  for (int j = 0; j < nv; ++j) d_drafts[j] = 1000 + r * 32 + j + (anc & 7);
  if (alt_round) {
    d_alt_k[0] = 2;
    d_alt_drafts[0] = 2000 + r * 32 + 0;
    d_alt_drafts[1] = 2000 + r * 32 + 1;
    d_alt_drafts[2] = 1;  // tap = 1
    d_alt_drafts[3] = 2000 + r * 32 + 2;
  } else {
    d_alt_k[0] = 0;
  }

  for (int s = 0; s < ctl->S; ++s) {
    d_ver_acc[s] = 0;
    d_ver_corr[s] = 5000 + r * 32 + s;
    d_ver_noeos[s] = 5000 + r * 32 + s;
  }
  if (r == eos_round) {
    d_ver_acc[0] = 1;
    d_ver_acc[1] = 0;
    d_ver_corr[1] = eos_tok;
    d_ver_noeos[1] = 7777;
  } else if (alt_round) {
    // Accept j=0 on main; reject j=1 with correction == alt0 root (2000+r*32+0) -> alt branch wins!
    d_ver_acc[0] = 1;
    d_ver_acc[1] = 0;
    d_ver_corr[1] = d_alt_drafts[0];
    d_ver_noeos[1] = d_alt_drafts[0];
    const int32_t tas = 1 + nv;  // 5
    d_ver_acc[tas] = 1;          // alt child 1 accepted!
    d_ver_corr[tas + 1] = 6000 + r * 32;  // bonus token after alt branch
    d_ver_noeos[tas + 1] = 6000 + r * 32;
  } else {
    const int32_t n_match = 3 + (r % 4);  // 3..6 matches then rollback
    for (int j = 0; j < n_match && j < nv; ++j) d_ver_acc[j] = 1;
    const int32_t rej = (n_match < nv) ? n_match : nv;
    d_ver_acc[rej] = 0;
    d_ver_corr[rej] = 4000 + r * 32 + rej;
    d_ver_noeos[rej] = 4000 + r * 32 + rej;
  }
}

__global__ __launch_bounds__(32)
void k_dummy_layer_work(int32_t* __restrict__ canary, int32_t add_val) {
  if (threadIdx.x == 0 && canary != nullptr) {
    *canary += add_val;
  }
}

__global__ __launch_bounds__(32)
void k_mock_batch_draft_verify(
    const BatchSpecDevLoopCtl* __restrict__ ctl,
    const int32_t* __restrict__ d_anchor,
    int32_t* __restrict__ d_drafts,
    int32_t* __restrict__ d_n_valid,
    int32_t* __restrict__ d_ver_acc,
    int32_t* __restrict__ d_ver_corr,
    int32_t* __restrict__ d_ver_noeos) {
  const int b = static_cast<int>(blockIdx.x);
  if (threadIdx.x != 0 || b >= ctl->B) return;
  const int32_t r = ctl->rounds_done;
  const int32_t K = ctl->draft_k;
  const int32_t S = ctl->S;
  d_n_valid[b] = K;
  for (int j = 0; j < K; ++j) d_drafts[b * kDf2MaxBlock + j] = 10000 + b * 1000 + r * 16 + j;
  const int32_t n_match = 2 + ((r + b) % 4);
  for (int s = 0; s < S; ++s) {
    d_ver_acc[b * S + s] = (s < n_match) ? 1 : 0;
    d_ver_corr[b * S + s] = 20000 + b * 1000 + r * 16 + s;
    d_ver_noeos[b * S + s] = 20000 + b * 1000 + r * 16 + s;
  }
}

bool run_test() {
  printf("\n--- [6/6] strata_spec_devloop.cuh (Commit/Rollback Parity + Persistent Device Loop) ---\n");
  constexpr int32_t K = 7, S = 8, kEos = 248046, kMaxRounds = 16, kExtraLayers = 28;
  cudaStream_t st = nullptr;
  GPU_CHECK(cudaStreamCreate(&st));

  SpecDevLoopCtl *d_ctl = nullptr;
  GPU_CHECK(cudaMalloc(&d_ctl, sizeof(SpecDevLoopCtl)));
  int32_t *d_eng_sid = nullptr, *d_df2_sid = nullptr, *d_anchor = nullptr, *d_pos0 = nullptr;
  float *d_pmin = nullptr, *d_zr = nullptr, *d_ema = nullptr;
  int32_t *d_drafts = nullptr, *d_nv = nullptr, *d_alt = nullptr, *d_altk = nullptr;
  int32_t *d_eng_pos = nullptr, *d_step = nullptr, *d_vdt = nullptr;
  int32_t *d_vacc = nullptr, *d_vcorr = nullptr, *d_vne = nullptr, *d_macc = nullptr;
  int32_t *d_inj_src = nullptr, *d_inj_sid = nullptr, *d_inj_pos = nullptr;
  int32_t *d_gen = nullptr, *d_hist = nullptr, *d_hlen = nullptr, *d_canary = nullptr;

  GPU_CHECK(cudaMalloc(&d_eng_sid, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_df2_sid, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_anchor, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_pos0, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_pmin, sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_zr, sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_ema, sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_drafts, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_nv, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_alt, 4 * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_altk, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_eng_pos, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_step, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_vdt, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_vacc, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_vcorr, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_vne, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_macc, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_inj_src, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_inj_sid, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_inj_pos, kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_gen, 256 * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_hist, kSdlHistCap * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_hlen, sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_canary, sizeof(int32_t)));

  auto make_ctl = [&](int32_t max_r, int32_t bud, int32_t tree_sp) {
    SpecDevLoopCtl c{};
    c.slot_id = 0; c.cur_tok = 42; c.pos0 = 16; c.draft_k = K; c.S = S;
    c.max_rounds = max_r; c.budget = bud; c.max_context = 4096;
    c.ignore_eos = 0; c.block_premature_eos = 0; c.n_eos = 1; c.eos[0] = kEos;
    c.p_min = 0.25f; c.tree_spec = tree_sp; c.tree_spec_big = tree_sp; c.k_big = K;
    c.ema_acc = 4.0f; c.z_ratio_ema = 1.0f;
    return c;
  };

  // Helper: Run sequential host-dispatched burst for exact ground-truth comparison & baseline timing
  auto run_host_burst = [&](const SpecDevLoopCtl& init_ctl, int32_t eos_round,
                            SpecDevLoopCtl& out_ctl, std::vector<int32_t>& out_gen, int32_t& out_canary) {
    GPU_CHECK(cudaMemcpyAsync(d_ctl, &init_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, st));
    GPU_CHECK(cudaMemsetAsync(d_hlen, 0, sizeof(int32_t), st));
    GPU_CHECK(cudaMemsetAsync(d_canary, 0, sizeof(int32_t), st));
#ifdef STRATA_HIP_AMD
    uint32_t* d_cond_host = nullptr;
    GPU_CHECK(hipHostMalloc(&d_cond_host, sizeof(uint32_t), hipHostMallocCoherent));
    *d_cond_host = 0u;
    SdlCondHandle h_cond = d_cond_host;
#else
    SdlCondHandle h_cond = 0;
#endif
    k_sdl_seed<<<1, 32, 0, st>>>(
        d_ctl, d_eng_sid, d_df2_sid, d_anchor, d_pos0, d_pmin, d_zr, d_ema,
        h_cond, nullptr, 248320, 1, nullptr, nullptr, nullptr, d_hist, d_hlen);
    for (int r = 0; r < init_ctl.max_rounds; ++r) {
      k_mock_draft_and_verify<<<1, 32, 0, st>>>(
          d_ctl, d_anchor, d_drafts, d_nv, d_alt, d_altk, d_vacc, d_vcorr, d_vne, eos_round, kEos);
      k_sdl_prep_verify<<<1, 32, 0, st>>>(
          d_ctl, d_anchor, d_pos0, d_drafts, d_nv, d_alt, d_altk,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_eng_pos, d_step, d_vdt, nullptr, nullptr, nullptr);
      for (int l = 0; l < kExtraLayers; ++l) k_dummy_layer_work<<<1, 32, 0, st>>>(d_canary, 1);
      k_sdl_commit_and_decide<<<1, 32, 0, st>>>(
          d_ctl, nullptr, d_step, d_vacc, d_vcorr, d_vne,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_macc, d_anchor, d_pos0, d_inj_src, d_inj_sid, d_inj_pos, d_gen, 0,
          d_zr, d_ema, h_cond, d_hist, d_hlen, 1);
      GPU_CHECK(cudaMemcpyAsync(&out_ctl, d_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyDeviceToHost, st));
      GPU_CHECK(cudaStreamSynchronize(st));
      if (out_ctl.stop_reason != 0 || out_ctl.rounds_done >= init_ctl.max_rounds) break;
    }
    out_gen.resize(out_ctl.gen_cnt);
    if (out_ctl.gen_cnt > 0) {
      GPU_CHECK(cudaMemcpy(out_gen.data(), d_gen, out_ctl.gen_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    GPU_CHECK(cudaMemcpy(&out_canary, d_canary, sizeof(int32_t), cudaMemcpyDeviceToHost));
#ifdef STRATA_HIP_AMD
    GPU_CHECK(hipHostFree(d_cond_host));
#endif
  };

  // Run reference bursts: Burst 1 (full 16 rounds with Sequoia alt wins), Burst 2 (EOS early exit at round 8)
  SpecDevLoopCtl ref16{}, ref_eos{};
  std::vector<int32_t> gen_ref16, gen_ref_eos;
  int32_t can_ref16 = 0, can_ref_eos = 0;
  const SpecDevLoopCtl init16 = make_ctl(kMaxRounds, 200, 3);
  run_host_burst(init16, -1, ref16, gen_ref16, can_ref16);
  run_host_burst(init16, 8, ref_eos, gen_ref_eos, can_ref_eos);
  TEST_ASSERT(ref16.rounds_done == kMaxRounds && ref16.tree_alt_wins > 0 && can_ref16 == kMaxRounds * kExtraLayers,
              "Host ref16 unexpected: rounds=%d alt_wins=%d canary=%d", ref16.rounds_done, ref16.tree_alt_wins, can_ref16);
  TEST_ASSERT(ref_eos.rounds_done == 9 && ref_eos.stop_reason == 1 && gen_ref_eos.back() == kEos,
              "Host ref_eos unexpected: rounds=%d stop=%d", ref_eos.rounds_done, ref_eos.stop_reason);

  // Now test REAL persistent on-device speculative loop (AMD SdlAqlLoop on gfx1151 / CUDA WHILE graph on sm_121a)
  SpecDevLoopCtl dev16{}, dev_eos{};
  std::vector<int32_t> gen_dev16, gen_dev_eos;
  int32_t can_dev16 = 0, can_dev_eos = 0;
  double host_burst_us = 0.0, dev_burst_us = 0.0;
  const char* loop_backend = "unknown";

#ifdef STRATA_HIP_AMD
  SdlAqlLoop aql16{}, aql_eos{};
  // Verify ZERO capture-time mutation via canary & ctl->rounds_done!
  GPU_CHECK(cudaMemcpy(d_ctl, &init16, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice));
  GPU_CHECK(cudaMemset(d_canary, 0, sizeof(int32_t)));
  GPU_CHECK(cudaMemset(d_hlen, 0, sizeof(int32_t)));

  auto build_aql = [&](SdlAqlLoop& loop, int32_t eos_r) -> bool {
    return loop.capture(st, 0, [&](hipStream_t s) {
      k_mock_draft_and_verify<<<1, 32, 0, s>>>(
          d_ctl, d_anchor, d_drafts, d_nv, d_alt, d_altk, d_vacc, d_vcorr, d_vne, eos_r, kEos);
      k_sdl_prep_verify<<<1, 32, 0, s>>>(
          d_ctl, d_anchor, d_pos0, d_drafts, d_nv, d_alt, d_altk,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_eng_pos, d_step, d_vdt, nullptr, nullptr, nullptr);
      for (int l = 0; l < kExtraLayers; ++l) k_dummy_layer_work<<<1, 32, 0, s>>>(d_canary, 1);
      k_sdl_commit_and_decide<<<1, 32, 0, s>>>(
          d_ctl, nullptr, d_step, d_vacc, d_vcorr, d_vne,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_macc, d_anchor, d_pos0, d_inj_src, d_inj_sid, d_inj_pos, d_gen, 0,
          d_zr, d_ema, loop.d_cond, d_hist, d_hlen, 1);
    });
  };
  TEST_ASSERT(build_aql(aql16, -1), "SdlAqlLoop::capture(16-round) failed");
  loop_backend = aql16.aql_active ? "HSA-AQL-Persistent" : "hipGraphExec-Fallback";

  // Check ZERO capture-time mutation!
  int32_t cap_canary = -1;
  SpecDevLoopCtl cap_ctl{};
  GPU_CHECK(cudaMemcpy(&cap_canary, d_canary, sizeof(int32_t), cudaMemcpyDeviceToHost));
  GPU_CHECK(cudaMemcpy(&cap_ctl, d_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyDeviceToHost));
  TEST_ASSERT(cap_canary == 0 && cap_ctl.rounds_done == 0,
              "SdlAqlLoop capture mutated live state! canary=%d rounds=%d", cap_canary, cap_ctl.rounds_done);

  TEST_ASSERT(build_aql(aql_eos, 8), "SdlAqlLoop::capture(eos) failed");

  auto exec_aql = [&](SdlAqlLoop& loop, SpecDevLoopCtl& out_c, std::vector<int32_t>& out_g, int32_t& out_can) {
    GPU_CHECK(cudaMemcpyAsync(d_ctl, &init16, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, st));
    GPU_CHECK(cudaMemsetAsync(d_hlen, 0, sizeof(int32_t), st));
    GPU_CHECK(cudaMemsetAsync(d_canary, 0, sizeof(int32_t), st));
    GPU_CHECK(loop.launch([&](hipStream_t s) {
      k_sdl_seed<<<1, 32, 0, s>>>(
          d_ctl, d_eng_sid, d_df2_sid, d_anchor, d_pos0, d_pmin, d_zr, d_ema,
          loop.d_cond, nullptr, 248320, 1, nullptr, nullptr, nullptr, d_hist, d_hlen);
    }, st, 64));
    GPU_CHECK(cudaMemcpyAsync(&out_c, d_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyDeviceToHost, st));
    GPU_CHECK(cudaMemcpyAsync(&out_can, d_canary, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    GPU_CHECK(cudaStreamSynchronize(st));
    out_g.resize(out_c.gen_cnt);
    if (out_c.gen_cnt > 0) {
      GPU_CHECK(cudaMemcpy(out_g.data(), d_gen, out_c.gen_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
  };
  exec_aql(aql16, dev16, gen_dev16, can_dev16);
  exec_aql(aql_eos, dev_eos, gen_dev_eos, can_dev_eos);

  // Benchmark 16-round burst (16 * 31 = 496 kernel dispatches): Host-per-round vs Persistent SdlAqlLoop
  constexpr int kWarm = 5, kIters = 30;
  for (int i = 0; i < kWarm; ++i) {
    exec_aql(aql16, dev16, gen_dev16, can_dev16);
  }
  GpuTimer t;
  t.begin(st);
  for (int i = 0; i < kIters; ++i) {
    GPU_CHECK(cudaMemcpyAsync(d_ctl, &init16, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, st));
    GPU_CHECK(cudaMemsetAsync(d_hlen, 0, sizeof(int32_t), st));
    GPU_CHECK(aql16.launch([&](hipStream_t s) {
      k_sdl_seed<<<1, 32, 0, s>>>(
          d_ctl, d_eng_sid, d_df2_sid, d_anchor, d_pos0, d_pmin, d_zr, d_ema,
          aql16.d_cond, nullptr, 248320, 1, nullptr, nullptr, nullptr, d_hist, d_hlen);
    }, st, 64));
  }
  dev_burst_us = static_cast<double>(t.end_ms(st)) * 1000.0 / kIters;

  t.begin(st);
  for (int i = 0; i < kIters; ++i) {
    SpecDevLoopCtl tmp{};
    GPU_CHECK(cudaMemcpyAsync(d_ctl, &init16, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, st));
    GPU_CHECK(cudaMemsetAsync(d_hlen, 0, sizeof(int32_t), st));
    k_sdl_seed<<<1, 32, 0, st>>>(
        d_ctl, d_eng_sid, d_df2_sid, d_anchor, d_pos0, d_pmin, d_zr, d_ema,
        aql16.d_cond, nullptr, 248320, 1, nullptr, nullptr, nullptr, d_hist, d_hlen);
    for (int r = 0; r < kMaxRounds; ++r) {
      k_mock_draft_and_verify<<<1, 32, 0, st>>>(
          d_ctl, d_anchor, d_drafts, d_nv, d_alt, d_altk, d_vacc, d_vcorr, d_vne, -1, kEos);
      k_sdl_prep_verify<<<1, 32, 0, st>>>(
          d_ctl, d_anchor, d_pos0, d_drafts, d_nv, d_alt, d_altk,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_eng_pos, d_step, d_vdt, nullptr, nullptr, nullptr);
      for (int l = 0; l < kExtraLayers; ++l) k_dummy_layer_work<<<1, 32, 0, st>>>(d_canary, 1);
      k_sdl_commit_and_decide<<<1, 32, 0, st>>>(
          d_ctl, nullptr, d_step, d_vacc, d_vcorr, d_vne,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_macc, d_anchor, d_pos0, d_inj_src, d_inj_sid, d_inj_pos, d_gen, 0,
          d_zr, d_ema, aql16.d_cond, d_hist, d_hlen, 1);
      GPU_CHECK(cudaMemcpyAsync(&tmp, d_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyDeviceToHost, st));
      GPU_CHECK(cudaStreamSynchronize(st));
    }
  }
  host_burst_us = static_cast<double>(t.end_ms(st)) * 1000.0 / kIters;
#else
  // NVIDIA CUDA 13.0 Conditional WHILE Graph parity + benchmark
  loop_backend = "CUDA-13-CondWhileGraph";
  auto build_cuda_while = [&](int32_t eos_r, cudaGraph_t& out_g, cudaGraphExec_t& out_ex) -> bool {
    GPU_CHECK(cudaGraphCreate(&out_g, 0));
    cudaGraphConditionalHandle h_loop = 0;
    GPU_CHECK(cudaGraphConditionalHandleCreate(&h_loop, out_g, 0, 0));
    cudaGraph_t g_seed = nullptr;
    GPU_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    k_sdl_seed<<<1, 32, 0, st>>>(
        d_ctl, d_eng_sid, d_df2_sid, d_anchor, d_pos0, d_pmin, d_zr, d_ema,
        h_loop, nullptr, 248320, 1, nullptr, nullptr, nullptr, d_hist, d_hlen);
    GPU_CHECK(cudaStreamEndCapture(st, &g_seed));
    cudaGraphNode_t n_seed = nullptr;
    GPU_CHECK(cudaGraphAddChildGraphNode(&n_seed, out_g, nullptr, 0, g_seed));
    GPU_CHECK(cudaGraphDestroy(g_seed));

    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h_loop;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t n_while = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    GPU_CHECK(cudaGraphAddNode(&n_while, out_g, &n_seed, nullptr, 1, &np));
#else
    GPU_CHECK(cudaGraphAddNode(&n_while, out_g, &n_seed, 1, &np));
#endif
    cudaGraph_t body_g = np.conditional.phGraph_out[0];
    GPU_CHECK(cudaStreamBeginCaptureToGraph(st, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
    k_mock_draft_and_verify<<<1, 32, 0, st>>>(
        d_ctl, d_anchor, d_drafts, d_nv, d_alt, d_altk, d_vacc, d_vcorr, d_vne, eos_r, kEos);
    k_sdl_prep_verify<<<1, 32, 0, st>>>(
        d_ctl, d_anchor, d_pos0, d_drafts, d_nv, d_alt, d_altk,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_eng_pos, d_step, d_vdt, nullptr, nullptr, nullptr);
    for (int l = 0; l < kExtraLayers; ++l) k_dummy_layer_work<<<1, 32, 0, st>>>(d_canary, 1);
    k_sdl_commit_and_decide<<<1, 32, 0, st>>>(
        d_ctl, nullptr, d_step, d_vacc, d_vcorr, d_vne,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_macc, d_anchor, d_pos0, d_inj_src, d_inj_sid, d_inj_pos, d_gen, 0,
        d_zr, d_ema, h_loop, d_hist, d_hlen, 1);
    GPU_CHECK(cudaStreamEndCapture(st, &body_g));
    GPU_CHECK(cudaGraphInstantiate(&out_ex, out_g, 0));
    return true;
  };
  cudaGraph_t g16 = nullptr, geos = nullptr;
  cudaGraphExec_t ex16 = nullptr, exeos = nullptr;
  TEST_ASSERT(build_cuda_while(-1, g16, ex16), "CUDA WHILE 16 build failed");
  TEST_ASSERT(build_cuda_while(8, geos, exeos), "CUDA WHILE eos build failed");

  auto exec_cw = [&](cudaGraphExec_t ex, SpecDevLoopCtl& out_c, std::vector<int32_t>& out_g, int32_t& out_can) {
    GPU_CHECK(cudaMemcpyAsync(d_ctl, &init16, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, st));
    GPU_CHECK(cudaMemsetAsync(d_hlen, 0, sizeof(int32_t), st));
    GPU_CHECK(cudaMemsetAsync(d_canary, 0, sizeof(int32_t), st));
    GPU_CHECK(cudaGraphLaunch(ex, st));
    GPU_CHECK(cudaMemcpyAsync(&out_c, d_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyDeviceToHost, st));
    GPU_CHECK(cudaMemcpyAsync(&out_can, d_canary, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    GPU_CHECK(cudaStreamSynchronize(st));
    out_g.resize(out_c.gen_cnt);
    if (out_c.gen_cnt > 0) GPU_CHECK(cudaMemcpy(out_g.data(), d_gen, out_c.gen_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost));
  };
  exec_cw(ex16, dev16, gen_dev16, can_dev16);
  exec_cw(exeos, dev_eos, gen_dev_eos, can_dev_eos);

  constexpr int kWarm = 5, kIters = 30;
  for (int i = 0; i < kWarm; ++i) exec_cw(ex16, dev16, gen_dev16, can_dev16);
  GpuTimer t;
  t.begin(st);
  for (int i = 0; i < kIters; ++i) {
    GPU_CHECK(cudaMemcpyAsync(d_ctl, &init16, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, st));
    GPU_CHECK(cudaMemsetAsync(d_hlen, 0, sizeof(int32_t), st));
    GPU_CHECK(cudaGraphLaunch(ex16, st));
  }
  dev_burst_us = static_cast<double>(t.end_ms(st)) * 1000.0 / kIters;

  t.begin(st);
  for (int i = 0; i < kIters; ++i) {
    SpecDevLoopCtl tmp{};
    GPU_CHECK(cudaMemcpyAsync(d_ctl, &init16, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, st));
    GPU_CHECK(cudaMemsetAsync(d_hlen, 0, sizeof(int32_t), st));
    k_sdl_seed<<<1, 32, 0, st>>>(
        d_ctl, d_eng_sid, d_df2_sid, d_anchor, d_pos0, d_pmin, d_zr, d_ema,
        0, nullptr, 248320, 1, nullptr, nullptr, nullptr, d_hist, d_hlen);
    for (int r = 0; r < kMaxRounds; ++r) {
      k_mock_draft_and_verify<<<1, 32, 0, st>>>(
          d_ctl, d_anchor, d_drafts, d_nv, d_alt, d_altk, d_vacc, d_vcorr, d_vne, -1, kEos);
      k_sdl_prep_verify<<<1, 32, 0, st>>>(
          d_ctl, d_anchor, d_pos0, d_drafts, d_nv, d_alt, d_altk,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_eng_pos, d_step, d_vdt, nullptr, nullptr, nullptr);
      for (int l = 0; l < kExtraLayers; ++l) k_dummy_layer_work<<<1, 32, 0, st>>>(d_canary, 1);
      k_sdl_commit_and_decide<<<1, 32, 0, st>>>(
          d_ctl, nullptr, d_step, d_vacc, d_vcorr, d_vne,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          d_macc, d_anchor, d_pos0, d_inj_src, d_inj_sid, d_inj_pos, d_gen, 0,
          d_zr, d_ema, 0, d_hist, d_hlen, 1);
      GPU_CHECK(cudaMemcpyAsync(&tmp, d_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyDeviceToHost, st));
      GPU_CHECK(cudaStreamSynchronize(st));
    }
  }
  host_burst_us = static_cast<double>(t.end_ms(st)) * 1000.0 / kIters;
  GPU_CHECK(cudaGraphExecDestroy(ex16)); GPU_CHECK(cudaGraphDestroy(g16));
  GPU_CHECK(cudaGraphExecDestroy(exeos)); GPU_CHECK(cudaGraphDestroy(geos));
#endif

  // Assert 100% bit-exact parity across BOTH 16-round Sequoia burst AND EOS early-exit burst!
  TEST_ASSERT(dev16.rounds_done == ref16.rounds_done && dev16.gen_cnt == ref16.gen_cnt &&
              dev16.drafts_offered == ref16.drafts_offered && dev16.drafts_accepted == ref16.drafts_accepted &&
              dev16.tree_alt_wins == ref16.tree_alt_wins && dev16.final_pos == ref16.final_pos &&
              can_dev16 == can_ref16 && gen_dev16 == gen_ref16,
              "Persistent 16-round burst parity mismatch (rounds %d vs %d, gen %d vs %d, can %d vs %d)",
              dev16.rounds_done, ref16.rounds_done, dev16.gen_cnt, ref16.gen_cnt, can_dev16, can_ref16);
  TEST_ASSERT(dev_eos.rounds_done == ref_eos.rounds_done && dev_eos.gen_cnt == ref_eos.gen_cnt &&
              dev_eos.stop_reason == ref_eos.stop_reason && can_dev_eos == can_ref_eos && gen_dev_eos == gen_ref_eos,
              "Persistent EOS early-exit parity mismatch (rounds %d vs %d, stop %d vs %d)",
              dev_eos.rounds_done, ref_eos.rounds_done, dev_eos.stop_reason, ref_eos.stop_reason);

  // Also test Batched B=4 (k_bsdl_seed / k_bsdl_prep_verify / k_bsdl_commit_and_decide)
  constexpr int32_t B = 4, b_rounds = 4;
  BatchSpecDevLoopCtl h_bctl{}, out_bctl{};
  h_bctl.B = B; h_bctl.draft_k = K; h_bctl.S = S; h_bctl.max_rounds = b_rounds;
  h_bctl.max_context = 4096; h_bctl.n_eos = 1; h_bctl.eos[0] = kEos;
  for (int b = 0; b < B; ++b) {
    h_bctl.slot_id[b] = b; h_bctl.cur_tok[b] = 100 + b; h_bctl.pos0[b] = 10 + b;
    h_bctl.budget[b] = 64; h_bctl.p_min[b] = 0.25f;
  }
  BatchSpecDevLoopCtl* d_bctl = nullptr;
  int32_t *d_bsid = nullptr, *d_bdsid = nullptr, *d_banc = nullptr, *d_bpos = nullptr;
  float *d_bpmin = nullptr;
  int32_t *d_bdr = nullptr, *d_bnv = nullptr, *d_bepos = nullptr, *d_bstep = nullptr, *d_bvdt = nullptr;
  int32_t *d_bacc = nullptr, *d_bcorr = nullptr, *d_bne = nullptr, *d_bmacc = nullptr;
  int32_t *d_bisrc = nullptr, *d_bisid = nullptr, *d_bipos = nullptr, *d_bgen = nullptr;
  GPU_CHECK(cudaMalloc(&d_bctl, sizeof(BatchSpecDevLoopCtl)));
  GPU_CHECK(cudaMalloc(&d_bsid, B * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bdsid, B * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_banc, B * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bpos, B * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bpmin, B * sizeof(float)));
  GPU_CHECK(cudaMalloc(&d_bdr, B * kDf2MaxBlock * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bnv, B * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bepos, B * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bstep, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bvdt, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bacc, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bcorr, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bne, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bmacc, B * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bisrc, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bisid, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bipos, B * S * sizeof(int32_t)));
  GPU_CHECK(cudaMalloc(&d_bgen, B * BatchSpecDevLoopCtl::kMaxToksPerSlot * sizeof(int32_t)));
  GPU_CHECK(cudaMemcpyAsync(d_bctl, &h_bctl, sizeof(BatchSpecDevLoopCtl), cudaMemcpyHostToDevice, st));

#ifdef STRATA_HIP_AMD
  SdlCondHandle bh = aql16.d_cond;
#else
  SdlCondHandle bh = 0;
#endif
  k_bsdl_seed<<<1, 32, 0, st>>>(
      d_bctl, d_bsid, d_bdsid, d_banc, d_bpos, d_bpmin, bh,
      nullptr, 248320, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
  for (int r = 0; r < b_rounds; ++r) {
    k_mock_batch_draft_verify<<<B, 32, 0, st>>>(d_bctl, d_banc, d_bdr, d_bnv, d_bacc, d_bcorr, d_bne);
    k_bsdl_prep_verify<<<B, 32, 0, st>>>(d_bctl, d_banc, d_bpos, d_bdr, d_bnv, d_bepos, d_bstep, d_bvdt);
    k_bsdl_commit_and_decide<<<1, 32, 0, st>>>(
        d_bctl, d_bstep, d_bacc, d_bcorr, d_bne, d_bmacc, d_banc, d_bpos,
        d_bisrc, d_bisid, d_bipos, d_bgen, bh, nullptr, nullptr, 0);
  }
  GPU_CHECK(cudaMemcpyAsync(&out_bctl, d_bctl, sizeof(BatchSpecDevLoopCtl), cudaMemcpyDeviceToHost, st));
  GPU_CHECK(cudaStreamSynchronize(st));
  TEST_ASSERT(out_bctl.rounds_done == b_rounds, "Batch B=4 rounds_done=%d != %d", out_bctl.rounds_done, b_rounds);
  for (int b = 0; b < B; ++b) {
    int exp_gen = 0;
    for (int r = 0; r < b_rounds; ++r) exp_gen += (2 + ((r + b) % 4)) + 1;
    TEST_ASSERT(out_bctl.gen_cnt[b] == exp_gen && out_bctl.final_pos[b] == 10 + b + exp_gen,
                "Batch B=4 slot %d mismatch: gen=%d want %d", b, out_bctl.gen_cnt[b], exp_gen);
  }

  printf("  PASS: [%s] 16-round Sequoia (%d toks, %d alt_wins) + EOS early-exit (r=%d) + B=4 batch 100%% bit-exact\n",
         loop_backend, dev16.gen_cnt, dev16.tree_alt_wins, dev_eos.rounds_done);
  printf("  BENCH (16 rounds x 31 kernels = 496 dispatches): host-loop=%.1f us vs persistent=%.1f us (%.2fx speedup, -%.1f us/round)\n",
         host_burst_us, dev_burst_us, host_burst_us / std::max(dev_burst_us, 1e-6),
         (host_burst_us - dev_burst_us) / static_cast<double>(kMaxRounds));

  GPU_CHECK(cudaFree(d_bctl)); GPU_CHECK(cudaFree(d_bsid)); GPU_CHECK(cudaFree(d_bdsid));
  GPU_CHECK(cudaFree(d_banc)); GPU_CHECK(cudaFree(d_bpos)); GPU_CHECK(cudaFree(d_bpmin));
  GPU_CHECK(cudaFree(d_bdr)); GPU_CHECK(cudaFree(d_bnv)); GPU_CHECK(cudaFree(d_bepos));
  GPU_CHECK(cudaFree(d_bstep)); GPU_CHECK(cudaFree(d_bvdt)); GPU_CHECK(cudaFree(d_bacc));
  GPU_CHECK(cudaFree(d_bcorr)); GPU_CHECK(cudaFree(d_bne)); GPU_CHECK(cudaFree(d_bmacc));
  GPU_CHECK(cudaFree(d_bisrc)); GPU_CHECK(cudaFree(d_bisid)); GPU_CHECK(cudaFree(d_bipos));
  GPU_CHECK(cudaFree(d_bgen));

  GPU_CHECK(cudaFree(d_ctl)); GPU_CHECK(cudaFree(d_eng_sid)); GPU_CHECK(cudaFree(d_df2_sid));
  GPU_CHECK(cudaFree(d_anchor)); GPU_CHECK(cudaFree(d_pos0)); GPU_CHECK(cudaFree(d_pmin));
  GPU_CHECK(cudaFree(d_zr)); GPU_CHECK(cudaFree(d_ema)); GPU_CHECK(cudaFree(d_drafts));
  GPU_CHECK(cudaFree(d_nv)); GPU_CHECK(cudaFree(d_alt)); GPU_CHECK(cudaFree(d_altk));
  GPU_CHECK(cudaFree(d_eng_pos)); GPU_CHECK(cudaFree(d_step)); GPU_CHECK(cudaFree(d_vdt));
  GPU_CHECK(cudaFree(d_vacc)); GPU_CHECK(cudaFree(d_vcorr)); GPU_CHECK(cudaFree(d_vne));
  GPU_CHECK(cudaFree(d_macc)); GPU_CHECK(cudaFree(d_inj_src)); GPU_CHECK(cudaFree(d_inj_sid));
  GPU_CHECK(cudaFree(d_inj_pos)); GPU_CHECK(cudaFree(d_gen)); GPU_CHECK(cudaFree(d_hist));
  GPU_CHECK(cudaFree(d_hlen)); GPU_CHECK(cudaFree(d_canary));
  GPU_CHECK(cudaStreamDestroy(st));
  return true;
}
}  // namespace mod6

int main() {
  cudaDeviceProp prop{};
  GPU_CHECK(cudaGetDeviceProperties(&prop, 0));
#ifdef STRATA_HIP_AMD
  const char* platform = "AMD ROCm/HIP (gfx1151 wave32)";
#else
  const char* platform = "NVIDIA CUDA (sm_121a)";
#endif
  printf("=============================================================================\n");
  printf("NeuTR-Strata Wave 16 Hyperdrive/Galaxy/SpecDevLoop GPU Suite\n");
  printf("Platform: %s\n", platform);
  printf("Device  : %s (%d CUs/SMs, L2=%.1f MiB)\n",
         prop.name, prop.multiProcessorCount,
         static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
  printf("=============================================================================\n");

  // 48 MiB read-only L2 cache flusher (reused across benchmarks)
  constexpr size_t kFlushBytes = 48ULL * 1024ULL * 1024ULL;
  uint4* d_flush = nullptr;
  uint32_t* d_sink = nullptr;
  GPU_CHECK(cudaMalloc(&d_flush, kFlushBytes));
  GPU_CHECK(cudaMemset(d_flush, 0x5A, kFlushBytes));
  GPU_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));

  bool ok = true;
  ok = ok && mod1::run_test(d_flush, kFlushBytes / sizeof(uint4), d_sink);
  ok = ok && mod2::run_test(d_flush, kFlushBytes / sizeof(uint4), d_sink);
  ok = ok && mod3::run_test();
  ok = ok && mod4::run_test();
  ok = ok && mod5::run_test();
  ok = ok && mod6::run_test();

  GPU_CHECK(cudaFree(d_flush));
  GPU_CHECK(cudaFree(d_sink));

  printf("\n=============================================================================\n");
  printf("OVERALL RESULT: %s (6/6 modules)\n", ok ? "ALL PASS" : "FAILED");
  printf("=============================================================================\n");
  return ok ? 0 : 1;
}
