// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_streamk_gemm.cu — Wave 8 Tier-1 Silicon Speedup Pack
//                                Unit, 0-ULP Parity, Accuracy & Roofline Suite
//                                for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Verifies ALL 4 Wave 8 modules on NVIDIA Blackwell (GB10 sm_121a & RTX 5090 sm_120a):
//   1. [F5-1] <1.8s Roofline Hardware Fingerprinter + GPU-UUID JSON round-trip
//   2. [A2-1] GlimmerL2InversionPolicy budget caps, L2_PROMOTION_NONE & next-shard prefetch toggle
//   3. [A1-3] Bitwise 0 ULP parity: Stream-K (48 CTAs) vs (170 CTAs) vs TP=2 vs TP=4
//             on Down [6656, 19968] (12x1664 / 6x1664 / 3x1664=4992) & O [6656, 4096]
//   4. [A2-2] Exact FP32 reference accuracy (cos >= 0.999999) across M in {1,4,16,32,64}
//             on QKVGate, O, GateUp, Down + batch-size invariance (0 ULP)
//   5. Live GB10 clean-L2 bandwidth & latency benchmark vs Wave 4 strata_glimmer_tma_fast.cuh
//      + projected RTX 5090 170-SM occupancy table
// =============================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "strata_glimmer_streamk_gemm.cuh"

using namespace glimmer_tc;
using namespace glimmer_tma;
using namespace glimmer_streamk;

#define CHECK_CUDA(x)                                                        \
  do {                                                                       \
    cudaError_t err__ = (x);                                                 \
    if (err__ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(err__));                                    \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

#define ASSERT_TRUE(cond, ...)                                               \
  do {                                                                       \
    if (!(cond)) {                                                           \
      fprintf(stderr, "ASSERT FAILED (%s:%d): ", __FILE__, __LINE__);        \
      fprintf(stderr, __VA_ARGS__);                                          \
      fprintf(stderr, "\n");                                                 \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

// =============================================================================
// Zero-Spill Test & Exact FP32 Reference Kernels
// =============================================================================

__global__ __launch_bounds__(256, 2)
void k_clean_l2_flush(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = tid; i < n_u4; i += stride) {
    const uint4 v = buf[i];
    acc ^= v.x ^ v.w;
  }
  if (acc == 0xdeadbeefu) sink[tid & 63] = acc;
}

__device__ __forceinline__ float decode_e2m1_nib(uint8_t nib) {
  const uint32_t m = nib & 7u;
  float v = 0.0f;
  if (m == 1u)      v = 0.5f;
  else if (m == 2u) v = 1.0f;
  else if (m == 3u) v = 1.5f;
  else if (m == 4u) v = 2.0f;
  else if (m == 5u) v = 3.0f;
  else if (m == 6u) v = 4.0f;
  else if (m == 7u) v = 6.0f;
  return (nib & 8u) ? -v : v;
}

// Exact IEEE FP32 reference for W4A16 (raw ModelOpt row-major weight_q + weight_sc + x_bf16)
__global__ __launch_bounds__(256, 2)
void k_exact_f32_ref_w4a16(
    const uint8_t* __restrict__ w_q,   // [N, K/2]
    const uint8_t* __restrict__ w_sc,  // [N, K/16]
    float scale_2,
    const __nv_bfloat16* __restrict__ x_bf16,  // [M, K]
    float* __restrict__ y_ref,                 // [M, N]
    int32_t M, int32_t N, int32_t K,
    float out_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (m >= M || n >= N) return;

  const uint8_t* wq_row = w_q  + static_cast<size_t>(n) * (K >> 1);
  const uint8_t* ws_row = w_sc + static_cast<size_t>(n) * (K >> 4);
  const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(m) * K;

  const int32_t n_blk16 = K >> 4;
  float sum = 0.0f;
  for (int32_t b = lane; b < n_blk16; b += 32) {
    const float sc = glimmer_tc::detail::ue4m3_to_f32(ws_row[b]);
    float blk = 0.0f;
    const int32_t kb = b << 3;
    const int32_t k0 = b << 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = wq_row[kb + j];
      const float w0 = decode_e2m1_nib(byte & 0x0Fu);
      const float w1 = decode_e2m1_nib(byte >> 4);
      const float x0 = __bfloat162float(x_row[k0 + j * 2 + 0]);
      const float x1 = __bfloat162float(x_row[k0 + j * 2 + 1]);
      blk = fmaf(w0, x0, blk);
      blk = fmaf(w1, x1, blk);
    }
    sum = fmaf(blk, sc, sum);
  }
  sum = glimmer_tc::detail::warp_reduce_sum(sum);
  if (lane == 0) {
    y_ref[static_cast<size_t>(m) * N + n] = sum * scale_2 * out_scale;
  }
}

// Exact IEEE FP32 reference for W4A4 (raw ModelOpt weight_q/sc + Nvfp4ActMatrix x_nv)
__global__ __launch_bounds__(256, 2)
void k_exact_f32_ref_w4a4(
    const uint8_t* __restrict__ w_q,   // [N, K/2]
    const uint8_t* __restrict__ w_sc,  // [N, K/16]
    float w_scale_2,
    const uint8_t* __restrict__ x_q,   // [M, K_pad/2]
    const uint8_t* __restrict__ x_sc,  // [M, K_pad/16]
    const float* __restrict__ x_s2,    // [M]
    float* __restrict__ y_ref,         // [M, N]
    int32_t M, int32_t N, int32_t K, int32_t K_pad,
    float out_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (m >= M || n >= N) return;

  const uint8_t* wq_row = w_q  + static_cast<size_t>(n) * (K >> 1);
  const uint8_t* ws_row = w_sc + static_cast<size_t>(n) * (K >> 4);
  const uint8_t* xq_row = x_q  + static_cast<size_t>(m) * (K_pad >> 1);
  const uint8_t* xs_row = x_sc + static_cast<size_t>(m) * (K_pad >> 4);

  const int32_t n_blk16 = K >> 4;
  float sum = 0.0f;
  for (int32_t b = lane; b < n_blk16; b += 32) {
    const float sw = glimmer_tc::detail::ue4m3_to_f32(ws_row[b]);
    const float sx = glimmer_tc::detail::ue4m3_to_f32(xs_row[b]);
    float blk = 0.0f;
    const int32_t kb = b << 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint8_t wb = wq_row[kb + j];
      const uint8_t xb = xq_row[kb + j];
      blk = fmaf(decode_e2m1_nib(wb & 0x0Fu), decode_e2m1_nib(xb & 0x0Fu), blk);
      blk = fmaf(decode_e2m1_nib(wb >> 4),    decode_e2m1_nib(xb >> 4),    blk);
    }
    sum = fmaf(blk, sw * sx, sum);
  }
  sum = glimmer_tc::detail::warp_reduce_sum(sum);
  if (lane == 0) {
    y_ref[static_cast<size_t>(m) * N + n] = sum * w_scale_2 * x_s2[m] * out_scale;
  }
}

// [Wave 8 Hardening] Exhaustive 256 UE4M3 x 16 E2M1 GPU self-test for Stream-K unpack
__global__ __launch_bounds__(256, 2)
void k_verify_streamk_unpack_all256(float* __restrict__ out_4096) {
  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (tid >= 256 * 16) return;
  const uint8_t sc  = static_cast<uint8_t>(tid >> 4);
  const uint32_t nb = static_cast<uint32_t>(tid & 15);
  uint32_t sc0_bf2 = 0u, sc8_bf2 = 0u;
  glimmer_streamk::ptx::ue4m3_pair_to_bf16x2_2p118(sc, sc, sc0_bf2, sc8_bf2);
  const uint32_t packed_nib = nb | (nb << 4);
  const uint32_t bf2 = glimmer_streamk::ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(packed_nib, 0, sc0_bf2);
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
  out_4096[tid] = f.x * glimmer_streamk::kW4A16Power2Restore;
}

// =============================================================================
// Host Helpers: Deterministic PRNG, Synthetic Planar-P6 Generator & Metrics
// =============================================================================

static inline uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

struct SyntheticNvfp4Host {
  int32_t N = 0;
  int32_t K = 0;
  float   scale_2 = 0.0125f;
  std::vector<uint8_t> h_q;   // [N, K/2]
  std::vector<uint8_t> h_sc;  // [N, K/16] (UE4M3 within 6-bit P6 span [0x24..0x5B])
  uint8_t* d_raw_q  = nullptr;
  uint8_t* d_raw_sc = nullptr;
  Nvfp4Matrix mat   = {};

  void build(int32_t n_, int32_t k_, uint32_t seed, float s2_, cudaStream_t stream, bool keep_raw_gpu) {
    N = n_;
    K = k_;
    scale_2 = s2_;
    const size_t q_sz  = static_cast<size_t>(N) * (K >> 1);
    const size_t sc_sz = static_cast<size_t>(N) * (K >> 4);
    h_q.resize(q_sz);
    h_sc.resize(sc_sz);

    uint32_t st = seed;
    uint32_t* q32 = reinterpret_cast<uint32_t*>(h_q.data());
    for (size_t i = 0; i < (q_sz >> 2); ++i) {
      q32[i] = xorshift32(st);
    }
    // Realistic ModelOpt UE4M3 block scales within a 48-code span (0x24..0x53 -> fits Planar-P6!)
    for (size_t i = 0; i < sc_sz; ++i) {
      h_sc[i] = static_cast<uint8_t>(0x24u + (xorshift32(st) % 48u));
    }

    CHECK_CUDA(repack_single_nvfp4(
        h_q.data(), h_sc.data(), N, K, scale_2, 0.0f, true /*allow_p6*/, false, &mat, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    ASSERT_TRUE(mat.is_p6 == 1u, "Expected Planar-P6 repacking for [%d, %d]", N, K);

    if (keep_raw_gpu) {
      CHECK_CUDA(cudaMalloc(&d_raw_q, q_sz));
      CHECK_CUDA(cudaMalloc(&d_raw_sc, sc_sz));
      CHECK_CUDA(cudaMemcpyAsync(d_raw_q, h_q.data(), q_sz, cudaMemcpyHostToDevice, stream));
      CHECK_CUDA(cudaMemcpyAsync(d_raw_sc, h_sc.data(), sc_sz, cudaMemcpyHostToDevice, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
    }
  }

  // Extract an exact K-shard [N, k_len] starting at k_beg (for TP=2 / TP=4 proof!)
  Nvfp4Matrix build_k_shard(int32_t k_beg, int32_t k_len, cudaStream_t stream) const {
    std::vector<uint8_t> sq(static_cast<size_t>(N) * (k_len >> 1));
    std::vector<uint8_t> ss(static_cast<size_t>(N) * (k_len >> 4));
    const size_t full_qb = K >> 1,     sh_qb = k_len >> 1, off_qb = k_beg >> 1;
    const size_t full_sb = K >> 4,     sh_sb = k_len >> 4, off_sb = k_beg >> 4;
    for (int32_t r = 0; r < N; ++r) {
      std::memcpy(sq.data() + static_cast<size_t>(r) * sh_qb,
                  h_q.data() + static_cast<size_t>(r) * full_qb + off_qb, sh_qb);
      std::memcpy(ss.data() + static_cast<size_t>(r) * sh_sb,
                  h_sc.data() + static_cast<size_t>(r) * full_sb + off_sb, sh_sb);
    }
    Nvfp4Matrix out{};
    CHECK_CUDA(repack_single_nvfp4(
        sq.data(), ss.data(), N, k_len, scale_2, 0.0f, true /*allow_p6*/, false, &out, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return out;
  }

  void destroy() {
    free_nvfp4_matrix(&mat);
    if (d_raw_q)  { cudaFree(d_raw_q);  d_raw_q  = nullptr; }
    if (d_raw_sc) { cudaFree(d_raw_sc); d_raw_sc = nullptr; }
    h_q.clear();
    h_sc.clear();
  }
};

static void fill_bf16_random(std::vector<__nv_bfloat16>& dst, size_t n, uint32_t seed) {
  dst.resize(n);
  uint32_t st = seed;
  for (size_t i = 0; i < n; ++i) {
    float u = 0.0f;
    for (int k = 0; k < 4; ++k) {
      u += (static_cast<float>(xorshift32(st) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    float v = u * 0.75f;
    if ((i & 255) == 13) v *= 3.0f;
    dst[i] = __float2bfloat16_rn(v);
  }
}

struct BitCmpStats {
  uint64_t bit_mismatches = 0;
  float    max_abs_diff   = 0.0f;
  uint32_t max_ulp_diff   = 0u;
};

static BitCmpStats compare_f32_bitwise(const std::vector<float>& a, const std::vector<float>& b) {
  BitCmpStats s{};
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], sizeof(uint32_t));
    std::memcpy(&ub, &b[i], sizeof(uint32_t));
    if (ua != ub) {
      ++s.bit_mismatches;
      const float d = std::fabs(a[i] - b[i]);
      if (d > s.max_abs_diff) s.max_abs_diff = d;
      const uint32_t ulp = (ua > ub) ? (ua - ub) : (ub - ua);
      if (ulp > s.max_ulp_diff) s.max_ulp_diff = ulp;
    }
  }
  return s;
}

struct AccStats {
  double cos_sim = 0.0;
  double rel_l2  = 0.0;
  double max_abs = 0.0;
};

static AccStats compare_f32_acc(const std::vector<float>& ref, const std::vector<float>& got) {
  double dot = 0.0, nr = 0.0, ng = 0.0, d2 = 0.0, ma = 0.0;
  const size_t n = std::min(ref.size(), got.size());
  for (size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    const double d = std::fabs(r - g);
    if (d > ma) ma = d;
    d2  += d * d;
    dot += r * g;
    nr  += r * r;
    ng  += g * g;
  }
  AccStats s{};
  s.max_abs = ma;
  s.rel_l2  = (nr > 0.0) ? std::sqrt(d2 / nr) : 0.0;
  s.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
  return s;
}

template <typename Fn>
static float bench_median_us(
    cudaStream_t stream,
    const uint4* d_flush, size_t flush_u4, uint32_t* d_sink,
    int warmup, int trials, Fn fn) {
  for (int i = 0; i < warmup; ++i) {
    k_clean_l2_flush<<<96, 256, 0, stream>>>(d_flush, flush_u4, d_sink);
    fn();
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  std::vector<float> ms_list;
  ms_list.reserve(trials);
  for (int i = 0; i < trials; ++i) {
    k_clean_l2_flush<<<96, 256, 0, stream>>>(d_flush, flush_u4, d_sink);
    CHECK_CUDA(cudaEventRecord(e0, stream));
    fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    ms_list.push_back(ms * 1000.0f);
  }
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  std::sort(ms_list.begin(), ms_list.end());
  return ms_list[trials / 2];
}

// =============================================================================
// Main Verification & Roofline Benchmark Suite
// =============================================================================

int main() {
  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  const auto& hw = glimmer_hw::glimmer_device_profile();
  printf("================================================================================\n");
  printf("Wave 8 Tier-1 Silicon Speedup Pack Verification (sm_%d, %d SMs, %.1f MiB L2)\n",
         hw.sm_arch_tag, hw.num_sms, static_cast<double>(hw.l2_cache_bytes) / (1024.0 * 1024.0));
  printf("================================================================================\n\n");

  // ---------------------------------------------------------------------------
  // 0. Compile-Time SMEM Budget Verification (strict <= 101,376 B / 99 KiB)
  // ---------------------------------------------------------------------------
  printf("[0] Compile-Time Dynamic SMEM Budget Verification (Ceiling: %zu B = 99.0 KiB)\n",
         kMaxOptInSmemBytes);
  const size_t w4a16_m1_p6  = glimmer_streamk::detail::streamk_w4a16_m1_smem_bytes<true>();
  const size_t w4a16_m16_p6 = glimmer_streamk::detail::streamk_w4a16_mb_smem_bytes<2, 2, true>();
  const size_t w4a16_m32_p6 = glimmer_streamk::detail::streamk_w4a16_mb_smem_bytes<4, 2, true>();
  const size_t w4a16_m64_p6 = glimmer_streamk::detail::streamk_w4a16_mb_smem_bytes<8, 1, true>();
  const size_t w4a4_m1_p6   = glimmer_streamk::detail::streamk_w4a4_m1_smem_bytes<true>();
  const size_t w4a4_m16_p6  = glimmer_streamk::detail::streamk_w4a4_mb_smem_bytes<2, true>();
  const size_t w4a4_m32_p6  = glimmer_streamk::detail::streamk_w4a4_mb_smem_bytes<4, true>();
  const size_t w4a4_m64_p6  = glimmer_streamk::detail::streamk_w4a4_mb_smem_bytes<8, true>();
  printf("  W4A16-HMMA (P6): M=1: %6zu B (%.2f KiB) | M<=16: %6zu B (%.2f KiB) | M<=32: %6zu B (%.2f KiB) | M<=64: %6zu B (%.2f KiB)\n",
         w4a16_m1_p6, w4a16_m1_p6 / 1024.0, w4a16_m16_p6, w4a16_m16_p6 / 1024.0,
         w4a16_m32_p6, w4a16_m32_p6 / 1024.0, w4a16_m64_p6, w4a16_m64_p6 / 1024.0);
  printf("  W4A4-FP4   (P6): M=1: %6zu B (%.2f KiB) | M<=16: %6zu B (%.2f KiB) | M<=32: %6zu B (%.2f KiB) | M<=64: %6zu B (%.2f KiB)\n\n",
         w4a4_m1_p6, w4a4_m1_p6 / 1024.0, w4a4_m16_p6, w4a4_m16_p6 / 1024.0,
         w4a4_m32_p6, w4a4_m32_p6 / 1024.0, w4a4_m64_p6, w4a4_m64_p6 / 1024.0);
  ASSERT_TRUE(w4a16_m1_p6 <= kMaxOptInSmemBytes && w4a16_m16_p6 <= kMaxOptInSmemBytes &&
              w4a16_m32_p6 <= kMaxOptInSmemBytes && w4a16_m64_p6 <= kMaxOptInSmemBytes,
              "W4A16 SMEM budget exceeded!");
  ASSERT_TRUE(w4a4_m1_p6 <= kMaxOptInSmemBytes && w4a4_m16_p6 <= kMaxOptInSmemBytes &&
              w4a4_m32_p6 <= kMaxOptInSmemBytes && w4a4_m64_p6 <= kMaxOptInSmemBytes,
              "W4A4 SMEM budget exceeded!");

  // ---------------------------------------------------------------------------
  // 1. [F5-1] <1.8s Roofline Hardware Fingerprinter + UUID JSON Round-Trip
  // ---------------------------------------------------------------------------
  printf("[1] [F5-1] Roofline Hardware Fingerprinter (<1.8s probe + JSON per GPU UUID)\n");
  GlimmerRooflineProfile roof{};
  CHECK_CUDA(calibrate_roofline_profile(&roof, hw.device_id, stream));
  printf("  Device: %s (%s)\n", roof.device_name, roof.gpu_uuid);
  printf("  SMs=%d  L2=%.1f MiB  L2PersistCap=%.1f MiB  ProbeTime=%.2f ms (<1800 ms PASS)\n",
         roof.sm_count, roof.l2_bytes / (1024.0 * 1024.0),
         roof.l2_persist_budget / (1024.0 * 1024.0), roof.probe_elapsed_ms);
  printf("  SustainedBW=%.2f GB/s (%.1f%% of 273 GB/s)  FP4=%.1f TFLOPS  BF16=%.1f TFLOPS\n",
         roof.sustained_bw_gbs, (roof.sustained_bw_gbs / 273.0) * 100.0,
         roof.peak_fp4_tflops, roof.peak_bf16_tflops);
  printf("  OptimalSplitK: O=%d  QKV=%d  Down=%d  M_ridge=%d\n",
         roof.optimal_splitk_o, roof.optimal_splitk_qkv, roof.optimal_splitk_down,
         roof.optimal_m_ridge);
  ASSERT_TRUE(roof.probe_elapsed_ms < 1800.0, "Roofline probe exceeded 1.8s: %.2f ms", roof.probe_elapsed_ms);
  ASSERT_TRUE(roof.sustained_bw_gbs > 50.0, "Unexpected low BW: %.2f GB/s", roof.sustained_bw_gbs);
  ASSERT_TRUE(roof.optimal_splitk_o == 8 && roof.optimal_splitk_qkv == 8 && roof.optimal_splitk_down == 12,
              "Unexpected canonical split-K parameters");

  const std::string json_path = "/tmp/glimmer_roofline_probe_test.json";
  ASSERT_TRUE(roof.save_json(json_path), "Failed to save roofline JSON");
  GlimmerRooflineProfile roof_loaded{};
  ASSERT_TRUE(GlimmerRooflineProfile::load_json_for_uuid(json_path, roof.gpu_uuid, &roof_loaded),
              "Failed to reload roofline JSON by UUID");
  ASSERT_TRUE(roof_loaded.sm_count == roof.sm_count &&
              roof_loaded.l2_bytes == roof.l2_bytes &&
              roof_loaded.optimal_splitk_down == roof.optimal_splitk_down &&
              std::fabs(roof_loaded.sustained_bw_gbs - roof.sustained_bw_gbs) < 1e-2,
              "JSON round-trip mismatch!");
  std::remove(json_path.c_str());
  printf("  JSON per-UUID serialize/reload round-trip: PASS\n\n");

  // ---------------------------------------------------------------------------
  // 2. [A2-1] L2 Working-Set Inversion Controller Verification
  // ---------------------------------------------------------------------------
  printf("[2] [A2-1] GlimmerL2InversionPolicy Verification\n");
  GlimmerL2InversionPolicy l2pol{};
  l2pol.init(hw.device_id);
  int hw_persist_max_i = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&hw_persist_max_i, cudaDevAttrMaxPersistingL2CacheSize, hw.device_id));
  const size_t hw_persist_max = (hw_persist_max_i > 0) ? static_cast<size_t>(hw_persist_max_i) : 0ULL;
  const size_t expected_tier_cap =
      (l2pol.l2_total_bytes >= (64ULL << 20)) ? std::min<size_t>(l2pol.l2_total_bytes >> 1, kL2PersistCap5090Bytes) :
                                                std::min<size_t>(l2pol.l2_total_bytes >> 1, kL2PersistCapGb10Bytes);
  const size_t dynamic_upper_bound =
      (hw_persist_max > 0) ? std::max<size_t>(hw_persist_max, expected_tier_cap) : expected_tier_cap;
  ASSERT_TRUE(l2pol.policy_budget_bytes > 0 && l2pol.policy_budget_bytes <= expected_tier_cap,
              "L2 policy budget (%.2f MiB) exceeded expected tier cap (%.2f MiB, hw_persist_max=%.2f MiB)!",
              l2pol.policy_budget_bytes / (1024.0 * 1024.0),
              expected_tier_cap / (1024.0 * 1024.0),
              hw_persist_max / (1024.0 * 1024.0));
  ASSERT_TRUE(l2pol.policy_budget_bytes <= dynamic_upper_bound &&
              l2pol.policy_budget_bytes <= kL2PersistCap5090Bytes,
              "L2 policy budget (%.2f MiB) exceeded dynamic upper bound (%.2f MiB)!",
              l2pol.policy_budget_bytes / (1024.0 * 1024.0),
              dynamic_upper_bound / (1024.0 * 1024.0));

  // Allocate shared StreamK workspace (48 MiB supports up to M=64 GateUp & all shapes)
  StreamKWorkspace sk_ws{};
  CHECK_CUDA(alloc_streamk_workspace(12ULL * 1024ULL * 1024ULL, &sk_ws));  // 48 MiB = 12M floats
  void* d_dummy_act = nullptr;
  void* d_dummy_df2 = nullptr;
  void* d_dummy_kv  = nullptr;
  CHECK_CUDA(cudaMalloc(&d_dummy_act, 1ULL << 20));
  CHECK_CUDA(cudaMalloc(&d_dummy_df2, kCompactDf2SnapshotBytes));
  CHECK_CUDA(cudaMalloc(&d_dummy_kv,  16ULL << 20));

  l2pol.register_region(L2HotRegionKind::ACTIVATIONS, d_dummy_act, 1ULL << 20);
  l2pol.register_region(L2HotRegionKind::SPLITK_PARTIAL_RING, sk_ws.d_partials, 3407872ULL);  // 3.25 MiB
  l2pol.register_region(L2HotRegionKind::DF2_SNAPSHOT, d_dummy_df2, kCompactDf2SnapshotBytes);
  l2pol.register_region(L2HotRegionKind::SLOT0_NOPE_KV, d_dummy_kv, 16ULL << 20);

  ASSERT_TRUE(l2pol.total_admitted_bytes() <= l2pol.policy_budget_bytes,
              "Admitted L2 working set exceeded policy budget!");
  ASSERT_TRUE(l2pol.weight_tma_l2_promotion(false) == CU_TENSOR_MAP_L2_PROMOTION_NONE,
              "Default streaming weights must use CU_TENSOR_MAP_L2_PROMOTION_NONE!");
  ASSERT_TRUE(l2pol.weight_tma_l2_promotion(true) == CU_TENSOR_MAP_L2_PROMOTION_NONE,
              "Prefetch promotion must be NONE when next-shard L2 prefetch toggle is OFF!");

  (void)l2pol.apply_region(stream, L2HotRegionKind::SPLITK_PARTIAL_RING, 1.0f);
  l2pol.set_tp_next_shard_prefetch(true, 4ULL << 20);
  ASSERT_TRUE(l2pol.weight_tma_l2_promotion(false) == CU_TENSOR_MAP_L2_PROMOTION_NONE,
              "Non-prefetched streaming weights must ALWAYS stay L2_PROMOTION_NONE!");
  ASSERT_TRUE(l2pol.weight_tma_l2_promotion(true) == CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              "Prefetched next-shard carve-out must enable L2_PROMOTION_L2_256B!");
  ASSERT_TRUE(l2pol.total_admitted_bytes() <= l2pol.effective_hot_budget_bytes(),
              "Carve-out must bound hot admissions!");
  l2pol.set_tp_next_shard_prefetch(false, 0);
  l2pol.reset_window(stream);
  CHECK_CUDA(cudaStreamSynchronize(stream));
  printf("  L2Total=%.1f MiB  PolicyCap=%.1f MiB  Admitted=%.2f MiB (Act+Ring+DF2+NoPE-KV)\n",
         l2pol.l2_total_bytes / (1024.0 * 1024.0),
         l2pol.policy_budget_bytes / (1024.0 * 1024.0),
         l2pol.total_admitted_bytes() / (1024.0 * 1024.0));
  printf("  Streaming Weight Policy: L2_PROMOTION_NONE + .L2::evict_first | Next-Shard L2 Carve-out Toggle: PASS\n\n");
  cudaFree(d_dummy_act);
  cudaFree(d_dummy_df2);
  cudaFree(d_dummy_kv);

  // ---------------------------------------------------------------------------
  // 3. [A1-3] Bitwise 0 ULP Cross-Silicon (48 vs 170 CTAs) & Cross-TP (TP=1/2/4)
  // ---------------------------------------------------------------------------
  printf("[3] [A1-3] Bitwise 0 ULP Parity Proof: 48 CTAs vs 170 CTAs vs TP=2 vs TP=4\n");

  // 3A. Down [6656, 19968] (W4A4-mxf4nvf4, 12x1664 -> TP=2 6x1664 -> TP=4 3x1664=4992!)
  {
    const int32_t N = GLIMMER_HIDDEN_SIZE;        // 6656
    const int32_t K = GLIMMER_INTERMEDIATE_SIZE;  // 19968
    SyntheticNvfp4Host W_down;
    W_down.build(N, K, 0x12345678u, 0.015625f, stream, false);

    // Build exact TP=2 (2 x 9984) and TP=4 (4 x 4992) shards
    Nvfp4Matrix W_tp2[2], W_tp4[4];
    for (int r = 0; r < 2; ++r) W_tp2[r] = W_down.build_k_shard(r * 9984, 9984, stream);
    for (int r = 0; r < 4; ++r) W_tp4[r] = W_down.build_k_shard(r * 4992, 4992, stream);

    const int32_t test_Ms[2] = {1, 16};
    for (int mi = 0; mi < 2; ++mi) {
      const int32_t M = test_Ms[mi];
      std::vector<__nv_bfloat16> h_x;
      fill_bf16_random(h_x, static_cast<size_t>(M) * K, 0xA5A50001u + mi);
      __nv_bfloat16* d_xbf = nullptr;
      CHECK_CUDA(cudaMalloc(&d_xbf, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMemcpy(d_xbf, h_x.data(), static_cast<size_t>(M) * K * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice));

      Nvfp4ActMatrix x_nv{};
      CHECK_CUDA(alloc_nvfp4_act(M, K, &x_nv));
      quantize_bf16_to_nvfp4(d_xbf, M, K, 0.0f, x_nv, stream);
      CHECK_CUDA(cudaStreamSynchronize(stream));

      // Extract exact TP=2 and TP=4 activation shards (exact global s2, exact K slice of q and sc!)
      std::vector<uint8_t> h_xq(static_cast<size_t>(M) * (x_nv.K_pad >> 1));
      std::vector<uint8_t> h_xs(static_cast<size_t>(M) * (x_nv.K_pad >> 4));
      std::vector<float>   h_s2(M);
      CHECK_CUDA(cudaMemcpy(h_xq.data(), x_nv.q,  h_xq.size(), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_xs.data(), x_nv.sc, h_xs.size(), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_s2.data(), x_nv.s2, M * sizeof(float), cudaMemcpyDeviceToHost));

      auto make_act_shard = [&](int32_t k_beg, int32_t k_len) -> Nvfp4ActMatrix {
        Nvfp4ActMatrix a{};
        CHECK_CUDA(alloc_nvfp4_act(M, k_len, &a));
        std::vector<uint8_t> sq(static_cast<size_t>(M) * (a.K_pad >> 1), 0u);
        std::vector<uint8_t> ss(static_cast<size_t>(M) * (a.K_pad >> 4), 0u);
        for (int32_t m = 0; m < M; ++m) {
          std::memcpy(sq.data() + static_cast<size_t>(m) * (a.K_pad >> 1),
                      h_xq.data() + static_cast<size_t>(m) * (x_nv.K_pad >> 1) + (k_beg >> 1), k_len >> 1);
          std::memcpy(ss.data() + static_cast<size_t>(m) * (a.K_pad >> 4),
                      h_xs.data() + static_cast<size_t>(m) * (x_nv.K_pad >> 4) + (k_beg >> 4), k_len >> 4);
        }
        CHECK_CUDA(cudaMemcpy(a.q,  sq.data(), sq.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(a.sc, ss.data(), ss.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(a.s2, h_s2.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        return a;
      };

      const size_t out_n = static_cast<size_t>(M) * N;
      float *d_y48 = nullptr, *d_y170 = nullptr, *d_ytp2 = nullptr, *d_ytp4 = nullptr;
      float *d_r[4] = {};
      CHECK_CUDA(cudaMalloc(&d_y48,  out_n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_y170, out_n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_ytp2, out_n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_ytp4, out_n * sizeof(float)));
      for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaMalloc(&d_r[r], out_n * sizeof(float)));

      const SplitKPlan plan1 = SplitKPlan::canonical_for_shape(N, K, 1, true);
      const SplitKPlan plan2 = SplitKPlan::canonical_for_shape(N, 9984, 2, true);
      const SplitKPlan plan4 = SplitKPlan::canonical_for_shape(N, 4992, 4, true);

      // TP=1 (48 CTAs) vs TP=1 (170 CTAs)
      gemm_streamk_w4a4(W_down.mat, x_nv, M, plan1, &sk_ws, &l2pol, nullptr, d_y48,  stream, 1.0f, 48);
      gemm_streamk_w4a4(W_down.mat, x_nv, M, plan1, &sk_ws, &l2pol, nullptr, d_y170, stream, 1.0f, 170);

      // TP=2 (2 x 9984 shards, 6x1664 each + pairwise AllReduce)
      for (int r = 0; r < 2; ++r) {
        Nvfp4ActMatrix xs = make_act_shard(r * 9984, 9984);
        gemm_streamk_w4a4(W_tp2[r], xs, M, plan2, &sk_ws, &l2pol, nullptr, d_r[r], stream, 1.0f, (r == 0) ? 48 : 170);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        free_nvfp4_act(&xs);
      }
      glimmer_streamk::detail::k_tp2_allreduce_pairwise_f32<<<(out_n + 255) / 256, 256, 0, stream>>>(
          d_r[0], d_r[1], d_ytp2, out_n);

      // TP=4 (4 x 4992 shards, 3x1664 each + pairwise AllReduce ((R0+R1)+(R2+R3)))
      for (int r = 0; r < 4; ++r) {
        Nvfp4ActMatrix xs = make_act_shard(r * 4992, 4992);
        gemm_streamk_w4a4(W_tp4[r], xs, M, plan4, &sk_ws, &l2pol, nullptr, d_r[r], stream, 1.0f, (r & 1) ? 170 : 48);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        free_nvfp4_act(&xs);
      }
      glimmer_streamk::detail::k_tp4_allreduce_pairwise_f32<<<(out_n + 255) / 256, 256, 0, stream>>>(
          d_r[0], d_r[1], d_r[2], d_r[3], d_ytp4, out_n);
      CHECK_CUDA(cudaStreamSynchronize(stream));

      std::vector<float> h48(out_n), h170(out_n), htp2(out_n), htp4(out_n);
      CHECK_CUDA(cudaMemcpy(h48.data(),  d_y48,  out_n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h170.data(), d_y170, out_n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(htp2.data(), d_ytp2, out_n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(htp4.data(), d_ytp4, out_n * sizeof(float), cudaMemcpyDeviceToHost));

      const BitCmpStats c170 = compare_f32_bitwise(h48, h170);
      const BitCmpStats ctp2 = compare_f32_bitwise(h48, htp2);
      const BitCmpStats ctp4 = compare_f32_bitwise(h48, htp4);
      printf("  Down [6656,19968] M=%2d (12x1664): 48vs170 mismatches=%llu (max=%.1e) | TP=2 mismatches=%llu | TP=4 mismatches=%llu\n",
             M, (unsigned long long)c170.bit_mismatches, c170.max_abs_diff,
             (unsigned long long)ctp2.bit_mismatches, (unsigned long long)ctp4.bit_mismatches);
      ASSERT_TRUE(c170.bit_mismatches == 0 && c170.max_abs_diff == 0.0f, "Down 48 vs 170 CTA 0-ULP FAILED!");
      ASSERT_TRUE(ctp2.bit_mismatches == 0 && ctp2.max_abs_diff == 0.0f, "Down TP=1 vs TP=2 0-ULP FAILED!");
      ASSERT_TRUE(ctp4.bit_mismatches == 0 && ctp4.max_abs_diff == 0.0f, "Down TP=1 vs TP=4 0-ULP FAILED!");

      cudaFree(d_xbf);
      free_nvfp4_act(&x_nv);
      cudaFree(d_y48); cudaFree(d_y170); cudaFree(d_ytp2); cudaFree(d_ytp4);
      for (int r = 0; r < 4; ++r) cudaFree(d_r[r]);
    }
    for (int r = 0; r < 2; ++r) free_nvfp4_matrix(&W_tp2[r]);
    for (int r = 0; r < 4; ++r) free_nvfp4_matrix(&W_tp4[r]);
    W_down.destroy();
  }

  // 3B. O [6656, 4096] (W4A16-HMMA, 8x512 -> TP=2 4x512 -> TP=4 2x512=1024!)
  {
    const int32_t N = GLIMMER_HIDDEN_SIZE;  // 6656
    const int32_t K = GLIMMER_ATTN_Q_DIM;   // 4096
    SyntheticNvfp4Host W_o;
    W_o.build(N, K, 0x87654321u, 0.015625f, stream, false);

    Nvfp4Matrix W_tp2[2], W_tp4[4];
    for (int r = 0; r < 2; ++r) W_tp2[r] = W_o.build_k_shard(r * 2048, 2048, stream);
    for (int r = 0; r < 4; ++r) W_tp4[r] = W_o.build_k_shard(r * 1024, 1024, stream);

    const int32_t test_Ms[2] = {1, 16};
    for (int mi = 0; mi < 2; ++mi) {
      const int32_t M = test_Ms[mi];
      std::vector<__nv_bfloat16> h_x;
      fill_bf16_random(h_x, static_cast<size_t>(M) * K, 0xB1B10001u + mi);
      __nv_bfloat16* d_xbf = nullptr;
      CHECK_CUDA(cudaMalloc(&d_xbf, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMemcpy(d_xbf, h_x.data(), static_cast<size_t>(M) * K * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice));

      auto make_bf16_shard = [&](int32_t k_beg, int32_t k_len) -> __nv_bfloat16* {
        std::vector<__nv_bfloat16> sub(static_cast<size_t>(M) * k_len);
        for (int32_t m = 0; m < M; ++m) {
          std::memcpy(sub.data() + static_cast<size_t>(m) * k_len,
                      h_x.data() + static_cast<size_t>(m) * K + k_beg,
                      static_cast<size_t>(k_len) * sizeof(__nv_bfloat16));
        }
        __nv_bfloat16* dp = nullptr;
        CHECK_CUDA(cudaMalloc(&dp, sub.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(dp, sub.data(), sub.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        return dp;
      };

      const size_t out_n = static_cast<size_t>(M) * N;
      float *d_y48 = nullptr, *d_y170 = nullptr, *d_ytp2 = nullptr, *d_ytp4 = nullptr;
      float *d_r[4] = {};
      CHECK_CUDA(cudaMalloc(&d_y48,  out_n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_y170, out_n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_ytp2, out_n * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_ytp4, out_n * sizeof(float)));
      for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaMalloc(&d_r[r], out_n * sizeof(float)));

      const SplitKPlan plan1 = SplitKPlan::canonical_for_shape(N, K, 1, true);
      const SplitKPlan plan2 = SplitKPlan::canonical_for_shape(N, 2048, 2, true);
      const SplitKPlan plan4 = SplitKPlan::canonical_for_shape(N, 1024, 4, true);

      gemm_streamk_w4a16(W_o.mat, d_xbf, M, plan1, &sk_ws, &l2pol, nullptr, d_y48,  stream, 1.0f, 48);
      gemm_streamk_w4a16(W_o.mat, d_xbf, M, plan1, &sk_ws, &l2pol, nullptr, d_y170, stream, 1.0f, 170);

      for (int r = 0; r < 2; ++r) {
        __nv_bfloat16* xs = make_bf16_shard(r * 2048, 2048);
        gemm_streamk_w4a16(W_tp2[r], xs, M, plan2, &sk_ws, &l2pol, nullptr, d_r[r], stream, 1.0f, (r == 0) ? 48 : 170);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaFree(xs);
      }
      glimmer_streamk::detail::k_tp2_allreduce_pairwise_f32<<<(out_n + 255) / 256, 256, 0, stream>>>(
          d_r[0], d_r[1], d_ytp2, out_n);

      for (int r = 0; r < 4; ++r) {
        __nv_bfloat16* xs = make_bf16_shard(r * 1024, 1024);
        gemm_streamk_w4a16(W_tp4[r], xs, M, plan4, &sk_ws, &l2pol, nullptr, d_r[r], stream, 1.0f, (r & 1) ? 170 : 48);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaFree(xs);
      }
      glimmer_streamk::detail::k_tp4_allreduce_pairwise_f32<<<(out_n + 255) / 256, 256, 0, stream>>>(
          d_r[0], d_r[1], d_r[2], d_r[3], d_ytp4, out_n);
      CHECK_CUDA(cudaStreamSynchronize(stream));

      std::vector<float> h48(out_n), h170(out_n), htp2(out_n), htp4(out_n);
      CHECK_CUDA(cudaMemcpy(h48.data(),  d_y48,  out_n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h170.data(), d_y170, out_n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(htp2.data(), d_ytp2, out_n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(htp4.data(), d_ytp4, out_n * sizeof(float), cudaMemcpyDeviceToHost));

      const BitCmpStats c170 = compare_f32_bitwise(h48, h170);
      const BitCmpStats ctp2 = compare_f32_bitwise(h48, htp2);
      const BitCmpStats ctp4 = compare_f32_bitwise(h48, htp4);
      printf("  O    [6656, 4096] M=%2d ( 8x 512): 48vs170 mismatches=%llu (max=%.1e) | TP=2 mismatches=%llu | TP=4 mismatches=%llu\n",
             M, (unsigned long long)c170.bit_mismatches, c170.max_abs_diff,
             (unsigned long long)ctp2.bit_mismatches, (unsigned long long)ctp4.bit_mismatches);
      ASSERT_TRUE(c170.bit_mismatches == 0 && c170.max_abs_diff == 0.0f, "O 48 vs 170 CTA 0-ULP FAILED!");
      ASSERT_TRUE(ctp2.bit_mismatches == 0 && ctp2.max_abs_diff == 0.0f, "O TP=1 vs TP=2 0-ULP FAILED!");
      ASSERT_TRUE(ctp4.bit_mismatches == 0 && ctp4.max_abs_diff == 0.0f, "O TP=1 vs TP=4 0-ULP FAILED!");

      cudaFree(d_xbf);
      cudaFree(d_y48); cudaFree(d_y170); cudaFree(d_ytp2); cudaFree(d_ytp4);
      for (int r = 0; r < 4; ++r) cudaFree(d_r[r]);
    }
    for (int r = 0; r < 2; ++r) free_nvfp4_matrix(&W_tp2[r]);
    for (int r = 0; r < 4; ++r) free_nvfp4_matrix(&W_tp4[r]);
    W_o.destroy();
  }
  printf("  Bitwise 0 ULP Cross-Silicon & Cross-TP Parity Proof: ALL 0 BIT MISMATCHES PASS!\n\n");

  // ---------------------------------------------------------------------------
  // 4. Reference Accuracy Proof (cos >= 0.999999) + 5. GB10 Benchmark vs Wave 4
  // ---------------------------------------------------------------------------
  struct ShapeSpec {
    const char* name;
    int32_t     N;
    int32_t     K;
    bool        is_w4a4;
    bool        row_parallel;
    uint32_t    seed;
  };
  const ShapeSpec shapes[4] = {
      {"QKVGate", 8704,  6656,  false, false, 0x10101010u},
      {"O",       6656,  4096,  false, true,  0x20202020u},
      {"GateUp",  39936, 6656,  true,  false, 0x30303030u},
      {"Down",    6656,  19968, true,  true,  0x40404040u},
  };

  // Clean L2 flush buffer (48 MiB = 2x GB10 L2)
  const size_t flush_bytes = 48ULL << 20;
  const size_t flush_u4    = flush_bytes >> 4;
  uint4* d_flush = nullptr;
  uint32_t* d_sink = nullptr;
  CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
  CHECK_CUDA(cudaMalloc(&d_sink, 64 * sizeof(uint32_t)));
  CHECK_CUDA(cudaMemset(d_flush, 0x3C, flush_bytes));

  W4A16Workspace w4a16_ws{};
  CHECK_CUDA(alloc_w4a16_workspace(64, 19968, &w4a16_ws));

  struct BenchRow {
    const char* name;
    int32_t N, K, M;
    const char* mode;
    float w4_us, w8_us;
    double w4_gbs, w8_gbs;
  };
  std::vector<BenchRow> bench_rows;

  printf("[4] Exact FP32 Reference Accuracy Proof across M in {1, 4, 16, 32, 64} (cos >= 0.999999)\n");
  const int32_t acc_Ms[5] = {1, 4, 16, 32, 64};

  for (int si = 0; si < 4; ++si) {
    const ShapeSpec& sp = shapes[si];
    SyntheticNvfp4Host W;
    W.build(sp.N, sp.K, sp.seed, 0.015625f, stream, true);
    const SplitKPlan plan = SplitKPlan::canonical_for_shape(sp.N, sp.K, 1, sp.row_parallel);

    // Prepare M=64 input buffer (reused across M=1,4,16,32,64 so we also check M=1 vs M=64 tok0 0 ULP!)
    std::vector<__nv_bfloat16> h_x;
    fill_bf16_random(h_x, static_cast<size_t>(64) * sp.K, sp.seed ^ 0x55AAu);
    __nv_bfloat16* d_xbf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xbf, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_xbf, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    Nvfp4ActMatrix x_nv{};
    if (sp.is_w4a4) {
      CHECK_CUDA(alloc_nvfp4_act(64, sp.K, &x_nv));
      quantize_bf16_to_nvfp4(d_xbf, 64, sp.K, 0.0f, x_nv, stream);
      CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    float *d_y_got = nullptr, *d_y_ref = nullptr;
    __nv_bfloat16* d_y_bf16 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_y_got,  static_cast<size_t>(64) * sp.N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_ref,  static_cast<size_t>(64) * sp.N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_bf16, static_cast<size_t>(64) * sp.N * sizeof(__nv_bfloat16)));

    std::vector<float> h_tok0_m1;

    for (int mi = 0; mi < 5; ++mi) {
      const int32_t M = acc_Ms[mi];
      const size_t out_n = static_cast<size_t>(M) * sp.N;

      if (!sp.is_w4a4) {
        gemm_streamk_w4a16(W.mat, d_xbf, M, plan, &sk_ws, &l2pol, nullptr, d_y_got, stream, 1.0f);
        dim3 rgrid((sp.N + 7) / 8, M);
        k_exact_f32_ref_w4a16<<<rgrid, 256, 0, stream>>>(
            W.d_raw_q, W.d_raw_sc, W.scale_2, d_xbf, d_y_ref, M, sp.N, sp.K, 1.0f);
      } else {
        gemm_streamk_w4a4(W.mat, x_nv, M, plan, &sk_ws, &l2pol, nullptr, d_y_got, stream, 1.0f);
        dim3 rgrid((sp.N + 7) / 8, M);
        k_exact_f32_ref_w4a4<<<rgrid, 256, 0, stream>>>(
            W.d_raw_q, W.d_raw_sc, W.scale_2, x_nv.q, x_nv.sc, x_nv.s2, d_y_ref,
            M, sp.N, sp.K, x_nv.K_pad, 1.0f);
      }
      CHECK_CUDA(cudaStreamSynchronize(stream));

      std::vector<float> h_got(out_n), h_ref(out_n);
      CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_got, out_n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_ref.data(), d_y_ref, out_n * sizeof(float), cudaMemcpyDeviceToHost));

      const AccStats st = compare_f32_acc(h_ref, h_got);
      if (M == 1) {
        h_tok0_m1 = h_got;
      } else {
        std::vector<float> h_tok0_cur(h_got.begin(), h_got.begin() + sp.N);
        const BitCmpStats bsi = compare_f32_bitwise(h_tok0_m1, h_tok0_cur);
        ASSERT_TRUE(bsi.bit_mismatches == 0, "%s batch invariance FAILED at M=%d (%llu mismatches)",
                    sp.name, M, (unsigned long long)bsi.bit_mismatches);
      }
      printf("  %-8s [%5d,%5d] %-5s G=%2d M=%2d | cos=%.9f  rel_l2=%.3e  max_abs=%.3e  (tok0_0ULP=OK)\n",
             sp.name, sp.N, sp.K, sp.is_w4a4 ? "W4A4" : "W4A16", plan.num_groups, M,
             st.cos_sim, st.rel_l2, st.max_abs);
      ASSERT_TRUE(st.cos_sim >= 0.999999, "%s M=%d cosine %.9f < 0.999999!", sp.name, M, st.cos_sim);
    }

    // Live GB10 Clean-L2 Benchmark: Wave 8 Stream-K vs Wave 4 TMA48 at M=1 and M=16
    const int32_t bench_Ms[2] = {1, 16};
    for (int bi = 0; bi < 2; ++bi) {
      const int32_t M = bench_Ms[bi];
      const double w_bytes = static_cast<double>(W.mat.total_bytes());
      const double x_bytes = sp.is_w4a4
          ? static_cast<double>(M) * (static_cast<double>(sp.K) * 0.5625)
          : static_cast<double>(M) * static_cast<double>(sp.K) * 2.0;
      const double y_bytes = static_cast<double>(M) * static_cast<double>(sp.N) * 2.0;
      const double total_bytes = w_bytes + x_bytes + y_bytes;

      float w4_us = 0.0f, w8_us = 0.0f;
      if (!sp.is_w4a4) {
        w4_us = bench_median_us(stream, d_flush, flush_u4, d_sink, 3, 11, [&]() {
          glimmer_tma::gemm_nvfp4_w4a16_best(W.mat, d_xbf, M, &w4a16_ws, d_y_bf16, nullptr, stream, 1.0f);
        });
        w8_us = bench_median_us(stream, d_flush, flush_u4, d_sink, 3, 11, [&]() {
          glimmer_streamk::gemm_streamk_w4a16(W.mat, d_xbf, M, plan, &sk_ws, &l2pol, d_y_bf16, nullptr, stream, 1.0f);
        });
      } else {
        w4_us = bench_median_us(stream, d_flush, flush_u4, d_sink, 3, 11, [&]() {
          glimmer_tma::gemm_nvfp4_w4a4_fast(W.mat, x_nv, M, d_y_bf16, nullptr, stream, 1.0f);
        });
        w8_us = bench_median_us(stream, d_flush, flush_u4, d_sink, 3, 11, [&]() {
          glimmer_streamk::gemm_streamk_w4a4(W.mat, x_nv, M, plan, &sk_ws, &l2pol, d_y_bf16, nullptr, stream, 1.0f);
        });
      }
      const double w4_gbs = total_bytes / (static_cast<double>(w4_us) * 1e3);
      const double w8_gbs = total_bytes / (static_cast<double>(w8_us) * 1e3);
      bench_rows.push_back({sp.name, sp.N, sp.K, M, sp.is_w4a4 ? "W4A4" : "W4A16", w4_us, w8_us, w4_gbs, w8_gbs});
    }

    // Verify next-shard L2 prefetch helper executes cleanly on a real Nvfp4Matrix
    if (si == 0) {
      l2pol.set_tp_next_shard_prefetch(true, 4ULL << 20);
      const size_t pref_b = l2pol.prefetch_next_shard_during_allreduce(W.mat, stream);
      CHECK_CUDA(cudaStreamSynchronize(stream));
      ASSERT_TRUE(pref_b > 0, "Next-shard L2 prefetch returned 0 bytes!");
      l2pol.set_tp_next_shard_prefetch(false, 0);
    }

    cudaFree(d_xbf);
    if (sp.is_w4a4) free_nvfp4_act(&x_nv);
    cudaFree(d_y_got);
    cudaFree(d_y_ref);
    cudaFree(d_y_bf16);
    W.destroy();
  }

  printf("\n[5] Live Spark GB10 Clean-L2 Bandwidth & Latency Benchmark (Peak = 273.0 GB/s)\n");
  printf("  %-8s %-5s %3s | %10s %9s %7s | %10s %9s %7s | %7s\n",
         "Shape", "Mode", "M",
         "Wave4(us)", "W4 GB/s", "%273",
         "Wave8(us)", "W8 GB/s", "%273", "Speedup");
  printf("  --------------------------------------------------------------------------------------\n");
  for (const auto& r : bench_rows) {
    printf("  %-8s %-5s %3d | %10.2f %9.2f %6.1f%% | %10.2f %9.2f %6.1f%% | %6.2fx\n",
           r.name, r.mode, r.M,
           r.w4_us, r.w4_gbs, (r.w4_gbs / 273.0) * 100.0,
           r.w8_us, r.w8_gbs, (r.w8_gbs / 273.0) * 100.0,
           r.w4_us / r.w8_us);
  }

  // ---------------------------------------------------------------------------
  // 6. Projected RTX 5090 (170-SM) Occupancy Table
  // ---------------------------------------------------------------------------
  printf("\n[6] Projected RTX 5090 (170-SM) Occupancy: Naive/BN=128 vs Wave 8 Stream-K (BN=64 + Split-K)\n");
  struct OccCase {
    const char* label;
    int32_t N, K, tp;
    bool row_par;
  };
  const OccCase occ_cases[] = {
      {"QKVGate TP=1",   8704,   6656,  1, false},
      {"QKVGate TP=4",   2304,   6656,  4, false},
      {"O       TP=1",   6656,   4096,  1, true},
      {"O       TP=4",   6656,   1024,  4, true},
      {"GateUp  TP=1",   39936,  6656,  1, false},
      {"GateUp  TP=4",   9984,   6656,  4, false},
      {"Down    TP=1",   6656,   19968, 1, true},
      {"Down    TP=4",   6656,   4992,  4, true},
      {"LM-Head TP=1",   202048, 6656,  1, false},
  };
  printf("  %-14s [%6s,%5s] | %-13s | %-11s | %-10s | %s\n",
         "Projection", "N", "K", "Naive BN=128", "Wave8 Plan", "WorkTiles", "RTX 5090 170-SM Active");
  printf("  --------------------------------------------------------------------------------------\n");
  for (const auto& c : occ_cases) {
    const int32_t naive_tiles = (c.N + 127) / 128;
    const int32_t naive_act   = std::min<int32_t>(naive_tiles, 170);
    const SplitKPlan p        = SplitKPlan::canonical_for_shape(c.N, c.K, c.tp, c.row_par);
    const int32_t sk_tiles    = p.total_work_tiles(c.N);
    const int32_t sk_act      = std::min<int32_t>(sk_tiles, 170);
    printf("  %-14s [%6d,%5d] | %3d/170 (%5.1f%%) | G=%2d Q=%d    | %10d | %3d/170 (%5.1f%%)\n",
           c.label, c.N, c.K,
           naive_act, (100.0 * naive_act) / 170.0,
           p.num_groups, p.num_quadrants,
           sk_tiles, sk_act, (100.0 * sk_act) / 170.0);
    ASSERT_TRUE(sk_act == 170, "Expected 100%% 170-SM occupancy for %s!", c.label);
  }

  // ---------------------------------------------------------------------------
  // 7. Wave 8 Hardening Regression Suite (P0/P1 Fixes)
  // ---------------------------------------------------------------------------
  printf("\n[7] Wave 8 P0/P1 Hardening Regression Suite\n");
  fflush(stdout);

  // 7A. Exhaustive 256 UE4M3 x 16 E2M1 unpack self-test (subnormals, 0x7F/0xFF NaN -> 0, 0x80..0xFE unsigned)
  {
    float* d_u4096 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_u4096, 256 * 16 * sizeof(float)));
    k_verify_streamk_unpack_all256<<<16, 256, 0, stream>>>(d_u4096);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<float> h_u4096(256 * 16);
    CHECK_CUDA(cudaMemcpy(h_u4096.data(), d_u4096, 256 * 16 * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_u4096);

    auto host_ue4m3 = [](uint8_t b) -> float {
      const uint32_t u = static_cast<uint32_t>(b) & 0x7Fu;
      if (u == 0x7Fu) return 0.0f;
      const uint32_t e = (u >> 3) & 0xFu;
      const uint32_t m = u & 0x7u;
      if (e == 0u) return static_cast<float>(m) * std::ldexp(1.0f, -9);
      return (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, static_cast<int>(e) - 7);
    };
    auto host_e2m1 = [](uint32_t nb) -> float {
      static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
      const float v = kLut[nb & 7u];
      return (nb & 8u) ? -v : v;
    };

    int bad_cnt = 0;
    for (int s = 0; s < 256; ++s) {
      const float fs = host_ue4m3(static_cast<uint8_t>(s));
      for (int nb = 0; nb < 16; ++nb) {
        const float got = h_u4096[s * 16 + nb];
        const float ref = fs * host_e2m1(static_cast<uint32_t>(nb));
        if (std::isnan(got)) { ++bad_cnt; continue; }
        if ((s == 0x7F || s == 0xFF) && got != 0.0f) { ++bad_cnt; continue; }
        if (std::fabs(got - ref) > 0.0f) {
          // Exact BF16 product must match float product with 0 error for all E2M1 (2-bit) x UE4M3 (4-bit) = 6-bit mantissa <= 7-bit BF16!
          ++bad_cnt;
        }
      }
    }
    ASSERT_TRUE(bad_cnt == 0, "Stream-K 256x16 unpack audit had %d mismatches!", bad_cnt);
    printf("  [7A] 256x16 UE4M3*E2M1 unpack (subnormals + 0x7F/0xFF->0 + 0x80..0xFE unsigned): 0/4096 err PASS\n");
  }

  // 7B. Canonical QKV (8,4) invariance & TP-shard row_parallel=false trap + unlisted (G,Q) rejection
  {
    const SplitKPlan qkv_4 = SplitKPlan::canonical_for_shape(8704, 6656, 1, false, 4);
    const SplitKPlan qkv_8 = SplitKPlan::canonical_for_shape(8704, 6656, 1, false, 8);
    ASSERT_TRUE(qkv_4.num_groups == 8 && qkv_4.num_quadrants == 4 &&
                qkv_8.num_groups == 8 && qkv_8.num_quadrants == 4,
                "QKV canonical plan diverged: (%d,%d) vs (%d,%d)!",
                qkv_4.num_groups, qkv_4.num_quadrants, qkv_8.num_groups, qkv_8.num_quadrants);

    const SplitKPlan dn_tp2_badflag = SplitKPlan::canonical_for_shape(6656, 9984, 2, false);
    const SplitKPlan dn_tp4_badflag = SplitKPlan::canonical_for_shape(6656, 4992, 4, false);
    const SplitKPlan o_tp2_badflag  = SplitKPlan::canonical_for_shape(6656, 2048, 2, false);
    const SplitKPlan o_tp4_badflag  = SplitKPlan::canonical_for_shape(6656, 1024, 4, false);
    ASSERT_TRUE(dn_tp2_badflag.num_groups == 6 && dn_tp2_badflag.num_quadrants == 2, "Down TP=2 badflag trap failed");
    ASSERT_TRUE(dn_tp4_badflag.num_groups == 3 && dn_tp4_badflag.num_quadrants == 1, "Down TP=4 badflag trap failed");
    ASSERT_TRUE(o_tp2_badflag.num_groups  == 4 && o_tp2_badflag.num_quadrants  == 2, "O TP=2 badflag trap failed");
    ASSERT_TRUE(o_tp4_badflag.num_groups  == 2 && o_tp4_badflag.num_quadrants  == 1, "O TP=4 badflag trap failed");

    // Unlisted (G, Q) plans MUST be rejected (not silently reduced by 1/G!)
    const int bad_pairs[4][2] = {{12, 1}, {6, 1}, {3, 3}, {5, 1}};
    SyntheticNvfp4Host W_small;
    W_small.build(128, 1024, 0xCAFE1234u, 0.015625f, stream, true);
    std::vector<__nv_bfloat16> h_xs;
    fill_bf16_random(h_xs, 4 * 1024, 0x77112233u);
    __nv_bfloat16* d_xs = nullptr;
    float* d_ys = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xs, h_xs.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ys, 4 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int i = 0; i < 4; ++i) {
      SplitKPlan bp{};
      bp.num_groups    = bad_pairs[i][0];
      bp.num_quadrants = bad_pairs[i][1];
      bp.n_k128        = W_small.mat.n_k128_tiles;
      ASSERT_TRUE(!bp.is_supported_reduction(), "Bad plan (%d,%d) should be unsupported!", bp.num_groups, bp.num_quadrants);
      cudaError_t err = gemm_streamk_w4a16(W_small.mat, d_xs, 1, bp, &sk_ws, nullptr, nullptr, d_ys, stream);
      ASSERT_TRUE(err == cudaErrorInvalidValue, "Expected cudaErrorInvalidValue for unlisted (%d,%d), got %d",
                  bp.num_groups, bp.num_quadrants, static_cast<int>(err));
    }

    // Stale plan.n_k128 mismatch MUST be rejected
    SplitKPlan stale_p = SplitKPlan::canonical_for_shape(128, 1024, 1, false);
    stale_p.n_k128 = W_small.mat.n_k128_tiles + 4;
    ASSERT_TRUE(gemm_streamk_w4a16(W_small.mat, d_xs, 1, stale_p, &sk_ws, nullptr, nullptr, d_ys, stream) == cudaErrorInvalidValue,
                "Expected cudaErrorInvalidValue for stale plan.n_k128!");

    // Workspace overflow MUST be rejected (tiny workspace < needed floats)
    StreamKWorkspace tiny_ws{};
    CHECK_CUDA(alloc_streamk_workspace(64, &tiny_ws));
    SplitKPlan ok_p = SplitKPlan::canonical_for_shape(128, 1024, 1, false);
    ASSERT_TRUE(gemm_streamk_w4a16(W_small.mat, d_xs, 1, ok_p, &tiny_ws, nullptr, nullptr, d_ys, stream) == cudaErrorInvalidValue,
                "Expected cudaErrorInvalidValue for undersized StreamK workspace!");
    ASSERT_TRUE(lm_head_streamk_w4a16(W_small.mat, d_xs, 1, &tiny_ws, nullptr, d_ys, stream) == cudaErrorInvalidValue,
                "Expected cudaErrorInvalidValue for undersized lm_head workspace (< 1 strip)!");

    // Explicit (1, 1) plan MUST succeed with exact accuracy
    SplitKPlan p11{};
    p11.num_groups = 1; p11.num_quadrants = 1; p11.n_k128 = W_small.mat.n_k128_tiles;
    ASSERT_TRUE(p11.is_supported_reduction(), "(1,1) plan must be supported!");
    CHECK_CUDA(gemm_streamk_w4a16(W_small.mat, d_xs, 1, p11, &sk_ws, nullptr, nullptr, d_ys, stream));
    float* d_yref = nullptr;
    CHECK_CUDA(cudaMalloc(&d_yref, 128 * sizeof(float)));
    k_exact_f32_ref_w4a16<<<dim3((128 + 7) / 8, 1), 256, 0, stream>>>(
        W_small.d_raw_q, W_small.d_raw_sc, W_small.scale_2, d_xs, d_yref, 1, 128, 1024, 1.0f);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<float> h_got(128), h_ref(128);
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_ys,   128 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_yref, 128 * sizeof(float), cudaMemcpyDeviceToHost));
    const AccStats st11 = compare_f32_acc(h_ref, h_got);
    ASSERT_TRUE(st11.cos_sim >= 0.999999, "(1,1) plan accuracy failed: cos=%.9f", st11.cos_sim);

    // W4A4 x_nv.K_pad < W.K MUST be rejected
    Nvfp4ActMatrix short_x{};
    CHECK_CUDA(alloc_nvfp4_act(1, 512, &short_x));
    ASSERT_TRUE(gemm_streamk_w4a4(W_small.mat, short_x, 1, ok_p, &sk_ws, nullptr, nullptr, d_ys, stream) == cudaErrorInvalidValue,
                "Expected cudaErrorInvalidValue when x_nv.K_pad < W.K!");

    free_nvfp4_act(&short_x);
    free_streamk_workspace(&tiny_ws);
    cudaFree(d_yref); cudaFree(d_xs); cudaFree(d_ys);
    W_small.destroy();
    printf("  [7B] Canonical QKV/TP-shard plans, unlisted (G,Q) reject, (1,1) exec & workspace bounds: PASS\n");
  }

  // 7C. L2 accessPolicyWindow non-clobbering, right-sized hw limit & cache hit count
  {
    GlimmerL2InversionPolicy lp{};
    lp.init(hw.device_id);
    void* d_arena = nullptr;
    CHECK_CUDA(cudaMalloc(&d_arena, 2ULL << 20));
    lp.register_contiguous_arena(d_arena, 2ULL << 20);
    lp.register_region(L2HotRegionKind::SPLITK_PARTIAL_RING, sk_ws.d_partials, 3ULL << 20);

    // Pin arena first -> verify hw limit is right-sized (<= 2 MiB, NOT 12 MiB cap!)
    const size_t arena_win = lp.apply_arena(stream, 1.0f);
    if (lp.persisting_hw_max_bytes > 0 && lp.access_policy_max_window > 0) {
      ASSERT_TRUE(arena_win == (2ULL << 20), "Expected 2 MiB arena window, got %zu", arena_win);
      ASSERT_TRUE(lp.cached_hw_limit_bytes <= arena_win && lp.cached_hw_limit_bytes > 0,
                  "HW L2 persisting limit (%zu) should be right-sized to window (%zu)!",
                  lp.cached_hw_limit_bytes, arena_win);
    }
    const uint64_t attr_after_arena  = lp.stat_set_attr_calls;
    const uint64_t limit_after_arena = lp.stat_set_limit_calls;

    // Running GEMMs with active caller arena MUST NOT clobber the stream window!
    SyntheticNvfp4Host W_l2;
    W_l2.build(256, 512, 0x99887766u, 0.015625f, stream, false);
    __nv_bfloat16* d_xl2 = nullptr;
    float* d_yl2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xl2, 16 * 512 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_yl2, 16 * 256 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_xl2, 0, 16 * 512 * sizeof(__nv_bfloat16)));
    const SplitKPlan pl2 = SplitKPlan::canonical_for_shape(256, 512, 1, false);
    CHECK_CUDA(gemm_streamk_w4a16(W_l2.mat, d_xl2, 1,  pl2, &sk_ws, &lp, nullptr, d_yl2, stream));
    CHECK_CUDA(gemm_streamk_w4a16(W_l2.mat, d_xl2, 16, pl2, &sk_ws, &lp, nullptr, d_yl2, stream));
    ASSERT_TRUE(lp.stat_set_attr_calls  == attr_after_arena &&
                lp.stat_set_limit_calls == limit_after_arena,
                "gemm_streamk_w4a16 clobbered caller-pinned L2 arena! attr %llu->%llu limit %llu->%llu",
                (unsigned long long)attr_after_arena, (unsigned long long)lp.stat_set_attr_calls,
                (unsigned long long)limit_after_arena, (unsigned long long)lp.stat_set_limit_calls);

    // Reset window, clear arena -> GEMM pins partial ring ONCE at fixed size across M=1 and M=16!
    lp.reset_window(stream);
    lp.register_contiguous_arena(nullptr, 0);
    const uint64_t a0 = lp.stat_set_attr_calls;
    const uint64_t l0 = lp.stat_set_limit_calls;
    CHECK_CUDA(gemm_streamk_w4a16(W_l2.mat, d_xl2, 1,  pl2, &sk_ws, &lp, nullptr, d_yl2, stream));
    CHECK_CUDA(gemm_streamk_w4a16(W_l2.mat, d_xl2, 16, pl2, &sk_ws, &lp, nullptr, d_yl2, stream));
    ASSERT_TRUE((lp.stat_set_attr_calls - a0) <= 1 && (lp.stat_set_limit_calls - l0) <= 1,
                "Partial ring window churned across M=1/M=16! d_attr=%llu d_limit=%llu",
                (unsigned long long)(lp.stat_set_attr_calls - a0),
                (unsigned long long)(lp.stat_set_limit_calls - l0));

    lp.reset_window(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaFree(d_xl2); cudaFree(d_yl2); cudaFree(d_arena);
    W_l2.destroy();
    printf("  [7C] L2 accessPolicyWindow non-clobbering, right-sized limit & 0-churn cache: PASS\n");
  }

  // 7D. Multi-segment lm_head_streamk_w4a16 forced multi-strip + softcap=0 logit_scale preservation
  {
    const int32_t K = 6656;  // n_k128 = 52 -> plan (8, 4) -> 512 floats per BN=64 N-tile
    const int32_t seg_rows[3] = {128, 128, 128};
    const float   seg_s2[3]   = {0.010f, 0.055f, 0.230f};
    const int32_t N_tot = 384;
    std::vector<uint8_t> hq[3], hs[3];
    HostNvfp4Segment segs[3]{};
    uint32_t st = 0x51525354u;
    for (int i = 0; i < 3; ++i) {
      hq[i].resize(static_cast<size_t>(seg_rows[i]) * (K >> 1));
      hs[i].resize(static_cast<size_t>(seg_rows[i]) * (K >> 4));
      for (size_t j = 0; j < hq[i].size(); ++j) hq[i][j] = static_cast<uint8_t>(xorshift32(st) & 0xFFu);
      for (size_t j = 0; j < hs[i].size(); ++j) hs[i][j] = static_cast<uint8_t>(0x28u + (xorshift32(st) % 32u));
      segs[i].weight       = hq[i].data();
      segs[i].weight_scale = hs[i].data();
      segs[i].rows         = seg_rows[i];
      segs[i].scale_2      = seg_s2[i];
    }
    Nvfp4Matrix W_ms{};
    CHECK_CUDA(repack_nvfp4_matrix(segs, 3, K, true, false, &W_ms, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    ASSERT_TRUE(W_ms.seg_desc.num_segments == 3u, "Expected 3 segments in multi-segment LM-head test!");

    const int32_t M_lm = 2;
    std::vector<__nv_bfloat16> h_xlm;
    fill_bf16_random(h_xlm, static_cast<size_t>(M_lm) * K, 0x88119922u);
    __nv_bfloat16* d_xlm = nullptr;
    float *d_full = nullptr, *d_strip = nullptr, *d_sc0 = nullptr, *d_sc30 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xlm,   h_xlm.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_full,  static_cast<size_t>(M_lm) * N_tot * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_strip, static_cast<size_t>(M_lm) * N_tot * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc0,   static_cast<size_t>(M_lm) * N_tot * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc30,  static_cast<size_t>(M_lm) * N_tot * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_xlm, h_xlm.data(), h_xlm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Tiny workspace of 1024 floats -> strip_ntiles = 1024 / 512 = 2 tiles (128 rows) -> forces 3 strips across 3 segments!
    // Use 768 floats -> strip_ntiles = 1 tile (64 rows) -> forces 6 strips spanning every segment boundary!
    StreamKWorkspace strip_ws{};
    CHECK_CUDA(alloc_streamk_workspace(768, &strip_ws));

    const float test_scale = 0.375f;
    CHECK_CUDA(lm_head_streamk_w4a16(W_ms, d_xlm, M_lm, &sk_ws,    nullptr, d_full,  stream, false, test_scale, 30.0f));
    CHECK_CUDA(lm_head_streamk_w4a16(W_ms, d_xlm, M_lm, &strip_ws, nullptr, d_strip, stream, false, test_scale, 30.0f));
    // Regression guard: apply_softcap=true with softcap=0.0f MUST still apply logit_scale!
    CHECK_CUDA(lm_head_streamk_w4a16(W_ms, d_xlm, M_lm, &sk_ws,    nullptr, d_sc0,   stream, true,  test_scale, 0.0f));
    CHECK_CUDA(lm_head_streamk_w4a16(W_ms, d_xlm, M_lm, &strip_ws, nullptr, d_sc30,  stream, true,  test_scale, 30.0f));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const size_t n_lm = static_cast<size_t>(M_lm) * N_tot;
    std::vector<float> h_full(n_lm), h_strip(n_lm), h_sc0(n_lm), h_sc30(n_lm);
    CHECK_CUDA(cudaMemcpy(h_full.data(),  d_full,  n_lm * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_strip.data(), d_strip, n_lm * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc0.data(),   d_sc0,   n_lm * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc30.data(),  d_sc30,  n_lm * sizeof(float), cudaMemcpyDeviceToHost));

    const BitCmpStats cmp_strip = compare_f32_bitwise(h_full, h_strip);
    const BitCmpStats cmp_sc0   = compare_f32_bitwise(h_full, h_sc0);
    ASSERT_TRUE(cmp_strip.bit_mismatches == 0,
                "Multi-segment lm_head forced strip diverged (%llu mismatches, max=%.3e)!",
                (unsigned long long)cmp_strip.bit_mismatches, cmp_strip.max_abs_diff);
    ASSERT_TRUE(cmp_sc0.bit_mismatches == 0,
                "lm_head apply_softcap=true with softcap=0 dropped logit_scale (%llu mismatches)!",
                (unsigned long long)cmp_sc0.bit_mismatches);
    double max_sc_err = 0.0;
    std::vector<float> h_sc30_ref(n_lm);
    for (size_t i = 0; i < n_lm; ++i) {
      const double ref_sc = 30.0 * std::tanh(static_cast<double>(h_full[i]) / 30.0);
      h_sc30_ref[i] = static_cast<float>(ref_sc);
      max_sc_err = std::max(max_sc_err, std::fabs(ref_sc - static_cast<double>(h_sc30[i])));
    }
    const AccStats st_sc30 = compare_f32_acc(h_sc30_ref, h_sc30);
    ASSERT_TRUE(st_sc30.cos_sim >= 0.999999 && max_sc_err < 5e-4,
                "lm_head softcap=30 failed: cos=%.9f max_err=%.3e!", st_sc30.cos_sim, max_sc_err);

    free_streamk_workspace(&strip_ws);
    free_nvfp4_matrix(&W_ms);
    cudaFree(d_xlm); cudaFree(d_full); cudaFree(d_strip); cudaFree(d_sc0); cudaFree(d_sc30);
    printf("  [7D] Multi-segment lm_head forced 6-strip (0 ULP) + softcap=0 logit_scale preservation: PASS\n");
  }

  // 7E. Unaligned / odd N (N % 4 != 0 -> N = 130, M = 4) reducer store alignment guard
  {
    const int32_t N_odd = 130, K_odd = 512, M_odd = 4;
    SyntheticNvfp4Host W_odd;
    W_odd.build(N_odd, K_odd, 0xDEAD130u, 0.015625f, stream, true);
    std::vector<__nv_bfloat16> h_xodd;
    fill_bf16_random(h_xodd, static_cast<size_t>(M_odd) * K_odd, 0x130130u);
    __nv_bfloat16 *d_xodd = nullptr, *d_ybf_odd = nullptr;
    float *d_yf32_odd = nullptr, *d_yref_odd = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xodd,    h_xodd.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ybf_odd, static_cast<size_t>(M_odd) * N_odd * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_yf32_odd, static_cast<size_t>(M_odd) * N_odd * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yref_odd, static_cast<size_t>(M_odd) * N_odd * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_xodd, h_xodd.data(), h_xodd.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    const SplitKPlan podd = SplitKPlan::canonical_for_shape(N_odd, K_odd, 1, false);
    CHECK_CUDA(gemm_streamk_w4a16(W_odd.mat, d_xodd, M_odd, podd, &sk_ws, nullptr, d_ybf_odd, d_yf32_odd, stream));
    k_exact_f32_ref_w4a16<<<dim3((N_odd + 7) / 8, M_odd), 256, 0, stream>>>(
        W_odd.d_raw_q, W_odd.d_raw_sc, W_odd.scale_2, d_xodd, d_yref_odd, M_odd, N_odd, K_odd, 1.0f);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<float> h_got(M_odd * N_odd), h_ref(M_odd * N_odd);
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_yf32_odd, M_odd * N_odd * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_yref_odd, M_odd * N_odd * sizeof(float), cudaMemcpyDeviceToHost));
    const AccStats st_odd = compare_f32_acc(h_ref, h_got);
    ASSERT_TRUE(st_odd.cos_sim >= 0.999999, "Odd-N=%d alignment test cos=%.9f < 0.999999", N_odd, st_odd.cos_sim);

    cudaFree(d_xodd); cudaFree(d_ybf_odd); cudaFree(d_yf32_odd); cudaFree(d_yref_odd);
    W_odd.destroy();
    printf("  [7E] Misaligned odd-N (N=130, M=4) BF16+FP32 reducer store guard (cos=%.9f): PASS\n", st_odd.cos_sim);
  }

  free_w4a16_workspace(&w4a16_ws);
  free_streamk_workspace(&sk_ws);
  cudaFree(d_flush);
  cudaFree(d_sink);
  CHECK_CUDA(cudaStreamDestroy(stream));

  printf("\nALL WAVE 8 TIER-1 VERIFICATION GATES PASSED!\n");
  return 0;
}
