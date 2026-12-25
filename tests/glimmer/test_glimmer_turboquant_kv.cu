// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_turboquant_kv.cu — Wave 8 Verification Gate (:8086 Superluminal)
//   Verifies:
//     1. Strict :8085 fail-closed isolation (host + device) for TurboQuant & LexHash
//     2. Unbiasedness & ~9x variance reduction (3-bit) / ~2.8x (2-bit) vs
//        BitPlane-QSA on N = 1,048,576 (1M) random Gaussian keys
//     3. Killing BitPlane-QSA's 9.03x spiky-needle underestimation on q = k = e_1
//        (and spiky+noise / 2-sparse adversarial banks) at N = 1,048,576 keys
//     4. 0.0625 B/tok Cauchy-Schwarz attention-mass & KL certificate:
//        100% upper-bound coverage D_KL(p_S || p) <= -ln(1 - delta) +
//        automatic Pass-2 fallback needle recovery
//     5. LexHash-QSA at 1M tokens (Static CSR + 8 MiB Delta):
//        100% CVE/UUID/hex/symbol recall + < 5 us 1-CTA GPU probe latency
//
// Build & Audit (0B spills on BOTH sm_121a and sm_120a):
//   nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a \
//        test_glimmer_turboquant_kv.cu -o test_glimmer_turboquant_kv
//   python3 ../audit_ptx_spills.py ./test_glimmer_turboquant_kv --strict
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "strata_glimmer_lexhash_qsa.cuh"
#include "strata_glimmer_turboquant_kv.cuh"

#define CHECK_CUDA(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,           \
              cudaGetErrorString(_e));                                        \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

// =============================================================================
// Test-Only GPU Kernels (ALL 0B Spills, 0 Local Arrays!)
// =============================================================================

__device__ __forceinline__ uint64_t dev_splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float dev_u01(uint64_t h) {
  return (static_cast<float>((h >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
}

// Generate N x 128 Gaussian keys N(0, 1/128) on GPU (unit expected norm)
__global__ void __launch_bounds__(256, 4) k_gen_gaussian_keys(
    float* __restrict__ d_keys,
    int32_t             num_keys,
    uint64_t            seed) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_pairs = num_keys * 64;
  if (tid >= total_pairs) return;

  const uint64_t h0 = dev_splitmix64(seed ^ (static_cast<uint64_t>(tid) * 2ULL));
  const uint64_t h1 = dev_splitmix64(seed ^ (static_cast<uint64_t>(tid) * 2ULL + 1ULL));
  const float u1 = fmaxf(dev_u01(h0), 1e-7f);
  const float u2 = dev_u01(h1);
  const float r  = sqrtf(-2.0f * logf(u1)) * glimmer_tq::kTqInvSqrtD;
  const float th = 6.2831853071795864769f * u2;

  d_keys[static_cast<size_t>(tid) * 2ULL]     = r * cosf(th);
  d_keys[static_cast<size_t>(tid) * 2ULL + 1] = r * sinf(th);
}

// Generate N x 128 spiky+noise keys: k_t = e_1 + sigma_noise * g_t
__global__ void __launch_bounds__(256, 4) k_gen_spiky_noise_keys(
    float* __restrict__ d_keys,
    int32_t             num_keys,
    float               noise_std,
    int32_t             two_sparse,
    uint64_t            seed) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_pairs = num_keys * 64;
  if (tid >= total_pairs) return;

  const int dim_pair = tid & 63;  // 0..63 -> dims (2*dim_pair, 2*dim_pair+1)
  const uint64_t h0 = dev_splitmix64(seed ^ (static_cast<uint64_t>(tid) * 2ULL));
  const uint64_t h1 = dev_splitmix64(seed ^ (static_cast<uint64_t>(tid) * 2ULL + 1ULL));
  const float u1 = fmaxf(dev_u01(h0), 1e-7f);
  const float u2 = dev_u01(h1);
  const float r  = sqrtf(-2.0f * logf(u1)) * glimmer_tq::kTqInvSqrtD * noise_std;
  const float th = 6.2831853071795864769f * u2;

  float v0 = r * cosf(th);
  float v1 = r * sinf(th);
  if (dim_pair == 0) {
    if (two_sparse) {
      v0 += 0.7071067811865475f;
      v1 += 0.7071067811865475f;
    } else {
      v0 += 1.0f;
    }
  }
  d_keys[static_cast<size_t>(tid) * 2ULL]     = v0;
  d_keys[static_cast<size_t>(tid) * 2ULL + 1] = v1;
}

// Generate clustered realistic NoPE keys for block-32 certificate verification
// Each block B has a random centroid c_B (norm ~ 1.0) plus small intra-block spread
__global__ void __launch_bounds__(256, 4) k_gen_clustered_nope_keys(
    float* __restrict__ d_keys,
    int32_t             num_keys,
    float               intra_std,
    uint64_t            seed) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_pairs = num_keys * 64;
  if (tid >= total_pairs) return;

  const int key_idx  = tid >> 6;
  const int dim_pair = tid & 63;
  const int blk_idx  = key_idx >> 5;  // 32-token block

  // Block centroid component
  const uint64_t c0 = dev_splitmix64(seed ^ (static_cast<uint64_t>(blk_idx) * 131ULL + dim_pair * 2));
  const uint64_t c1 = dev_splitmix64(seed ^ (static_cast<uint64_t>(blk_idx) * 131ULL + dim_pair * 2 + 1));
  const float cu1 = fmaxf(dev_u01(c0), 1e-7f);
  const float cu2 = dev_u01(c1);
  const float cr  = sqrtf(-2.0f * logf(cu1)) * glimmer_tq::kTqInvSqrtD;
  const float cth = 6.2831853071795864769f * cu2;

  // Token residual component
  const uint64_t t0 = dev_splitmix64((seed ^ 0xCAFEBABE12345678ULL) + static_cast<uint64_t>(tid) * 2ULL);
  const uint64_t t1 = dev_splitmix64((seed ^ 0xCAFEBABE12345678ULL) + static_cast<uint64_t>(tid) * 2ULL + 1ULL);
  const float tu1 = fmaxf(dev_u01(t0), 1e-7f);
  const float tu2 = dev_u01(t1);
  const float tr  = sqrtf(-2.0f * logf(tu1)) * glimmer_tq::kTqInvSqrtD * intra_std;
  const float tth = 6.2831853071795864769f * tu2;

  d_keys[static_cast<size_t>(tid) * 2ULL]     = cr * cosf(cth) + tr * cosf(tth);
  d_keys[static_cast<size_t>(tid) * 2ULL + 1] = cr * sinf(cth) + tr * sinf(tth);
}

// Plain 1-bit unrotated BitPlane-QSA baseline encoder (0B SMEM, 0B spill)
__global__ void __launch_bounds__(128, 4) k_bitplane_encode(
    const float* __restrict__ d_keys,
    uint4*       __restrict__ d_signs,
    float*       __restrict__ d_norms,
    int32_t                   num_keys) {
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane        = threadIdx.x & 31;
  const int key_idx     = (blockIdx.x << 2) + warp_in_cta;
  if (key_idx >= num_keys) return;

  const float* kp = d_keys + static_cast<size_t>(key_idx) * 128ULL;
  const float k0 = kp[lane];
  const float k1 = kp[lane + 32];
  const float k2 = kp[lane + 64];
  const float k3 = kp[lane + 96];

  const uint32_t w0 = __ballot_sync(0xFFFFFFFFu, k0 >= 0.0f);
  const uint32_t w1 = __ballot_sync(0xFFFFFFFFu, k1 >= 0.0f);
  const uint32_t w2 = __ballot_sync(0xFFFFFFFFu, k2 >= 0.0f);
  const uint32_t w3 = __ballot_sync(0xFFFFFFFFu, k3 >= 0.0f);

  const float nsq = glimmer_tq::warp_allreduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
  if (lane == 0) {
    d_signs[key_idx] = make_uint4(w0, w1, w2, w3);
    d_norms[key_idx] = sqrtf(fmaxf(nsq, 0.0f));
  }
}

// Plain 1-bit unrotated BitPlane-QSA baseline scorer (0B spill)
__global__ void __launch_bounds__(256, 4) k_bitplane_score(
    const float* __restrict__ d_q,
    const uint4* __restrict__ d_signs,
    const float* __restrict__ d_norms,
    float*       __restrict__ d_scores,
    int32_t                   num_keys) {
  __shared__ float s_q[128];
  if (threadIdx.x < 128) s_q[threadIdx.x] = d_q[threadIdx.x];
  __syncthreads();

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_keys) return;

  const uint4 s = d_signs[idx];
  float acc = 0.0f;
  #pragma unroll 8
  for (int b = 0; b < 32; ++b) {
    acc = fmaf(s_q[b],      ((s.x >> b) & 1u) ? 1.0f : -1.0f, acc);
    acc = fmaf(s_q[b + 32], ((s.y >> b) & 1u) ? 1.0f : -1.0f, acc);
    acc = fmaf(s_q[b + 64], ((s.z >> b) & 1u) ? 1.0f : -1.0f, acc);
    acc = fmaf(s_q[b + 96], ((s.w >> b) & 1u) ? 1.0f : -1.0f, acc);
  }
  d_scores[idx] = d_norms[idx] * glimmer_tq::kTqSqrtPiOver2D * acc;
}

// Exact FP32 inner product ground truth <q, k_t> for all N keys (0B spill)
__global__ void __launch_bounds__(128, 4) k_exact_ip_f32(
    const float* __restrict__ d_q,
    const float* __restrict__ d_keys,
    float*       __restrict__ d_exact,
    int32_t                   num_keys) {
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane        = threadIdx.x & 31;
  const int key_idx     = (blockIdx.x << 2) + warp_in_cta;
  if (key_idx >= num_keys) return;

  const float* kp = d_keys + static_cast<size_t>(key_idx) * 128ULL;
  const float dot = glimmer_tq::warp_allreduce_sum(
      d_q[lane]      * kp[lane]      +
      d_q[lane + 32] * kp[lane + 32] +
      d_q[lane + 64] * kp[lane + 64] +
      d_q[lane + 96] * kp[lane + 96]);
  if (lane == 0) d_exact[key_idx] = dot;
}

// Regression test helper for tq_round_up_bf16 (0B spills)
__global__ void __launch_bounds__(32, 4) k_test_tq_round_up_bf16(
    const float* __restrict__ d_in,
    uint16_t*    __restrict__ d_out_raw,
    int32_t                   n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    d_out_raw[i] = __bfloat16_as_ushort(glimmer_tq::tq_round_up_bf16(d_in[i]));
  }
}

// =============================================================================
// Host Statistics Helpers
// =============================================================================

struct ErrorStats {
  double bias;
  double rmse;
  double var;
  double max_abs;
};

static ErrorStats compute_error_stats(
    const std::vector<float>& exact,
    const std::vector<float>& est) {
  const size_t n = exact.size();
  double sum_e = 0.0, sum_e2 = 0.0, max_a = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double e = static_cast<double>(est[i]) - static_cast<double>(exact[i]);
    sum_e  += e;
    sum_e2 += e * e;
    if (std::fabs(e) > max_a) max_a = std::fabs(e);
  }
  const double mean = sum_e / static_cast<double>(n);
  const double mse  = sum_e2 / static_cast<double>(n);
  const double var  = std::max(0.0, mse - mean * mean);
  return ErrorStats{mean, std::sqrt(mse), var, max_a};
}

// =============================================================================
// Main Verification Suite
// =============================================================================

int main() {
  using namespace glimmer_tq;
  using namespace glimmer_lexhash;

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("===========================================================================\n");
  printf("Wave 8 Track 6 Verification: TurboQuant Residual-QJL + Cert + LexHash-QSA\n");
  printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount);
  printf("===========================================================================\n\n");

  int failures = 0;
  const uint64_t kCommitHash8086 = 0x8086CAFE20261219ULL;

  // ---------------------------------------------------------------------------
  // TEST 1: Strict :8085 Fail-Closed Tier Isolation Guard (Host + Device)
  // ---------------------------------------------------------------------------
  printf("[TEST 1] Strict :8085 Fail-Closed Isolation Guard (TurboQuant + LexHash)\n");
  {
    int32_t* d_status = nullptr;
    float* d_dummy_q  = nullptr;
    float* d_dummy_r  = nullptr;
    float* d_dummy_j  = nullptr;
    CHECK_CUDA(cudaMalloc(&d_status, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dummy_q, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dummy_r, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dummy_j, 128 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_dummy_q, 0, 128 * sizeof(float)));
    const float canary = -12345.0f;
    CHECK_CUDA(cudaMemcpy(d_dummy_r, &canary, sizeof(float), cudaMemcpyHostToDevice));

    TurboQuantRotation rot = make_rotation(0x1337ULL, 3, 0);

    // 1A: Default config (lossless :8085)
    TurboQuantConfig cfg_def{};
    TurboQuantStatus s_def = launch_turboquant_prep_query(d_dummy_q, d_dummy_r, d_dummy_j, nullptr, rot, cfg_def);
    // 1B: Explicit lossless_8085()
    TurboQuantConfig cfg_8085 = TurboQuantConfig::lossless_8085();
    TurboQuantStatus s_8085 = launch_turboquant_prep_query(d_dummy_q, d_dummy_r, d_dummy_j, nullptr, rot, cfg_8085);
    // 1C: Forged magic on :8086
    TurboQuantConfig cfg_bad_magic = TurboQuantConfig::superluminal_8086(kCommitHash8086, 2);
    cfg_bad_magic.tier_magic = 0xDEADBEEFu;
    TurboQuantStatus s_bad_magic = launch_turboquant_prep_query(d_dummy_q, d_dummy_r, d_dummy_j, nullptr, rot, cfg_bad_magic);
    // 1D: Zero commit hash
    TurboQuantConfig cfg_zero_hash = TurboQuantConfig::superluminal_8086(0ULL, 2);
    TurboQuantStatus s_zero_hash = launch_turboquant_prep_query(d_dummy_q, d_dummy_r, d_dummy_j, nullptr, rot, cfg_zero_hash);
    // 1E: Invalid bits (4)
    TurboQuantConfig cfg_bad_bits = TurboQuantConfig::superluminal_8086(kCommitHash8086, 4);
    TurboQuantStatus s_bad_bits = launch_turboquant_prep_query(d_dummy_q, d_dummy_r, d_dummy_j, nullptr, rot, cfg_bad_bits);

    // 1F: Direct kernel bypass attempt with :8085 config -> device-side fail-closed!
    int32_t init_st = 999;
    CHECK_CUDA(cudaMemcpy(d_status, &init_st, sizeof(int32_t), cudaMemcpyHostToDevice));
    k_turboquant_prep_query<<<1, 32>>>(d_dummy_q, d_dummy_r, d_dummy_j, nullptr, rot, cfg_8085, d_status);
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t dev_st = 0;
    float got_canary = 0.0f;
    CHECK_CUDA(cudaMemcpy(&dev_st, d_status, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&got_canary, d_dummy_r, sizeof(float), cudaMemcpyDeviceToHost));

    // 1G: LexHash :8085 fail-closed
    LexHashDeviceView empty_view{};
    LexHashConfig lcfg_8085 = LexHashConfig::lossless_8085();
    uint64_t* d_qh = nullptr;
    uint32_t* d_ob = nullptr;
    uint32_t* d_oc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qh, sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_ob, 128 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_oc, sizeof(uint32_t)));
    LexHashStatus ls_8085 = launch_lexhash_probe(empty_view, d_qh, 1, d_ob, d_oc, lcfg_8085);

    bool ok = (s_def == TQ_ERR_FORBIDDEN_8085) &&
              (s_8085 == TQ_ERR_FORBIDDEN_8085) &&
              (s_bad_magic == TQ_ERR_BAD_TIER_MAGIC) &&
              (s_zero_hash == TQ_ERR_FORBIDDEN_8085) &&
              (s_bad_bits == TQ_ERR_BAD_MODE) &&
              (dev_st == TQ_ERR_FORBIDDEN_8085) &&
              (got_canary == canary) &&
              (ls_8085 == LEXHASH_ERR_FORBIDDEN_8085);

    printf("  Host default(:8085)=%d, lossless_8085=%d, bad_magic=%d, zero_hash=%d, bad_bits=%d\n",
           static_cast<int>(s_def), static_cast<int>(s_8085), static_cast<int>(s_bad_magic),
           static_cast<int>(s_zero_hash), static_cast<int>(s_bad_bits));
    printf("  Device direct :8085 guard=%d (canary preserved=%s), LexHash :8085=%d -> [%s]\n\n",
           dev_st, (got_canary == canary) ? "YES" : "NO", static_cast<int>(ls_8085),
           ok ? "PASS" : "FAIL");
    if (!ok) ++failures;

    CHECK_CUDA(cudaFree(d_status));
    CHECK_CUDA(cudaFree(d_dummy_q));
    CHECK_CUDA(cudaFree(d_dummy_r));
    CHECK_CUDA(cudaFree(d_dummy_j));
    CHECK_CUDA(cudaFree(d_qh));
    CHECK_CUDA(cudaFree(d_ob));
    CHECK_CUDA(cudaFree(d_oc));
  }

  // ---------------------------------------------------------------------------
  // Shared 1M Key Buffers (N = 1,048,576, HD = 128 -> 512 MiB FP32 keys)
  // ---------------------------------------------------------------------------
  constexpr int32_t kN     = 1048576;
  constexpr int32_t kBlks  = kN >> kTqCertBlkShift;  // 32,768 blocks of 32 tokens
  constexpr int32_t kBmWds = (kBlks + 31) >> 5;

  float* d_keys = nullptr;
  uint4* d_lm_lo = nullptr;
  uint4* d_lm_hi = nullptr;
  uint4* d_qjl   = nullptr;
  __half2* d_scales = nullptr;
  __half* d_blk_mu = nullptr;
  __nv_bfloat16* d_blk_rad = nullptr;

  uint4* d_bp_signs = nullptr;
  float* d_bp_norms = nullptr;
  float* d_q = nullptr;
  float* d_q_rot = nullptr;
  float* d_q_qjl = nullptr;
  float* d_scores_exact = nullptr;
  float* d_scores_bp    = nullptr;
  float* d_scores_tq2   = nullptr;
  float* d_scores_tq3   = nullptr;

  CHECK_CUDA(cudaMalloc(&d_keys, static_cast<size_t>(kN) * 128ULL * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_lm_lo, static_cast<size_t>(kN) * sizeof(uint4)));
  CHECK_CUDA(cudaMalloc(&d_lm_hi, static_cast<size_t>(kN) * sizeof(uint4)));
  CHECK_CUDA(cudaMalloc(&d_qjl, static_cast<size_t>(kN) * sizeof(uint4)));
  CHECK_CUDA(cudaMalloc(&d_scales, static_cast<size_t>(kN) * sizeof(__half2)));
  CHECK_CUDA(cudaMalloc(&d_blk_mu, static_cast<size_t>(kBlks) * 128ULL * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_blk_rad, static_cast<size_t>(kBlks) * sizeof(__nv_bfloat16)));

  CHECK_CUDA(cudaMalloc(&d_bp_signs, static_cast<size_t>(kN) * sizeof(uint4)));
  CHECK_CUDA(cudaMalloc(&d_bp_norms, static_cast<size_t>(kN) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_q, 128 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_q_rot, 128 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_q_qjl, 128 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scores_exact, static_cast<size_t>(kN) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scores_bp, static_cast<size_t>(kN) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scores_tq2, static_cast<size_t>(kN) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scores_tq3, static_cast<size_t>(kN) * sizeof(float)));

  TurboQuantKeyView view{};
  view.d_lm_lo      = d_lm_lo;
  view.d_lm_hi      = d_lm_hi;
  view.d_qjl        = d_qjl;
  view.d_scales     = d_scales;
  view.d_blk_mu     = d_blk_mu;
  view.d_blk_radius = d_blk_rad;
  view.num_keys     = kN;
  view.num_blks     = kBlks;

  TurboQuantConfig cfg2 = TurboQuantConfig::superluminal_8086(kCommitHash8086, kTqMode2Bit, 1e-3f);
  TurboQuantConfig cfg3 = TurboQuantConfig::superluminal_8086(kCommitHash8086, kTqMode3Bit, 1e-3f);
  TurboQuantRotation rot = make_rotation(0x20261219BEEFULL, 3, 0);

  std::vector<float> h_exact(kN), h_bp(kN), h_tq2(kN), h_tq3(kN);
  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));

  // Print exact memory footprint accounting
  {
    TurboQuantFootprint fp2 = compute_footprint_10m(2);
    TurboQuantFootprint fp3 = compute_footprint_10m(3);
    printf("[MEMORY ACCOUNTING] Glimmer 1.5 (13 Global NoPE layers x 2 KV heads x HD=128)\n");
    printf("  TurboQuant 2-bit: %zu B/key-vec (2.25 b/coord) | Cert radius: %.4f B/tok/head (%.2f MiB @ 10M)\n",
           fp2.k_bytes_per_vec, fp2.cert_bytes_per_tok_head,
           static_cast<double>(fp2.cert_radius_bytes_10m) / (1024.0 * 1024.0));
    printf("  TurboQuant 3-bit: %zu B/key-vec (3.25 b/coord) | Cert radius: %.4f B/tok/head (%.2f MiB @ 10M)\n\n",
           fp3.k_bytes_per_vec, fp3.cert_bytes_per_tok_head,
           static_cast<double>(fp3.cert_radius_bytes_10m) / (1024.0 * 1024.0));
  }

  // ---------------------------------------------------------------------------
  // TEST 2: N = 1,048,576 Random Gaussian Keys (Unbiasedness & ~9x Var Reduction)
  // ---------------------------------------------------------------------------
  printf("[TEST 2] Random Gaussian Keys (N = %d = 1M, HD = 128): BitPlane vs TurboQuant\n", kN);
  {
    const int gen_grid = (kN * 64 + 255) >> 8;
    k_gen_gaussian_keys<<<gen_grid, 256>>>(d_keys, kN, 0x1122334455667788ULL);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Build random unit query q ~ N(0, I/128)
    std::mt19937_64 rng(2026);
    std::normal_distribution<float> nd(0.0f, kTqInvSqrtD);
    std::vector<float> h_q(128);
    double qn2 = 0.0;
    for (int i = 0; i < 128; ++i) { h_q[i] = nd(rng); qn2 += h_q[i] * h_q[i]; }
    const float inv_qn = 1.0f / static_cast<float>(std::sqrt(qn2));
    for (int i = 0; i < 128; ++i) h_q[i] *= inv_qn;
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

    // Exact FP32 reference
    k_exact_ip_f32<<<(kN + 3) >> 2, 128>>>(d_q, d_keys, d_scores_exact, kN);

    // BitPlane-QSA baseline
    k_bitplane_encode<<<(kN + 3) >> 2, 128>>>(d_keys, d_bp_signs, d_bp_norms, kN);
    k_bitplane_score<<<(kN + 255) >> 8, 256>>>(d_q, d_bp_signs, d_bp_norms, d_scores_bp, kN);

    // TurboQuant 2-bit (timed!)
    CHECK_CUDA(cudaEventRecord(ev0));
    if (launch_turboquant_encode(d_keys, view, rot, cfg2) != TQ_OK) ++failures;
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_enc2 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_enc2, ev0, ev1));

    if (launch_turboquant_prep_query(d_q, d_q_rot, d_q_qjl, nullptr, rot, cfg2) != TQ_OK) ++failures;
    CHECK_CUDA(cudaEventRecord(ev0));
    if (launch_turboquant_score(d_q_rot, d_q_qjl, view, d_scores_tq2, cfg2) != TQ_OK) ++failures;
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_sc2 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_sc2, ev0, ev1));

    // TurboQuant 3-bit (timed!)
    CHECK_CUDA(cudaEventRecord(ev0));
    if (launch_turboquant_encode(d_keys, view, rot, cfg3) != TQ_OK) ++failures;
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_enc3 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_enc3, ev0, ev1));

    if (launch_turboquant_prep_query(d_q, d_q_rot, d_q_qjl, nullptr, rot, cfg3) != TQ_OK) ++failures;
    CHECK_CUDA(cudaEventRecord(ev0));
    if (launch_turboquant_score(d_q_rot, d_q_qjl, view, d_scores_tq3, cfg3) != TQ_OK) ++failures;
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_sc3 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_sc3, ev0, ev1));

    CHECK_CUDA(cudaMemcpy(h_exact.data(), d_scores_exact, kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_bp.data(),    d_scores_bp,    kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tq2.data(),   d_scores_tq2,   kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tq3.data(),   d_scores_tq3,   kN * sizeof(float), cudaMemcpyDeviceToHost));

    ErrorStats s_bp  = compute_error_stats(h_exact, h_bp);
    ErrorStats s_tq2 = compute_error_stats(h_exact, h_tq2);
    ErrorStats s_tq3 = compute_error_stats(h_exact, h_tq3);

    const double vr2 = s_bp.var / std::max(s_tq2.var, 1e-18);
    const double vr3 = s_bp.var / std::max(s_tq3.var, 1e-18);

    printf("  %-18s | mean_err(bias) |   RMSE   |  Variance  | Var Red vs BP | Enc(ms) | Score(ms)\n", "Method");
    printf("  -------------------+----------------+----------+------------+---------------+---------+----------\n");
    printf("  %-18s | %+14.6f | %8.6f | %10.7f | %12.2fx |   --    |    --\n",
           "BitPlane-QSA (1b)", s_bp.bias, s_bp.rmse, s_bp.var, 1.0);
    printf("  %-18s | %+14.6f | %8.6f | %10.7f | %12.2fx | %7.3f | %8.3f\n",
           "TurboQuant (2-bit)", s_tq2.bias, s_tq2.rmse, s_tq2.var, vr2, ms_enc2, ms_sc2);
    printf("  %-18s | %+14.6f | %8.6f | %10.7f | %12.2fx | %7.3f | %8.3f\n",
           "TurboQuant (3-bit)", s_tq3.bias, s_tq3.rmse, s_tq3.var, vr3, ms_enc3, ms_sc3);

    bool ok = (std::fabs(s_tq2.bias) < 0.002) && (std::fabs(s_tq3.bias) < 0.002) &&
              (vr2 > 2.5) && (vr3 > 8.0);
    printf("  Gate (unbiased |bias|<0.002, TQ2>2.5x, TQ3>8.0x var reduction): [%s]\n\n",
           ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
  }

  // ---------------------------------------------------------------------------
  // TEST 3: Adversarial Spiky-Needle Proof (q = k = e_1 + Spiky+Noise + 2-Sparse)
  // ---------------------------------------------------------------------------
  printf("[TEST 3] Adversarial Spiky-Needle Proof at N = %d (1M) Keys\n", kN);
  {
    // 3A: Plant exact spiky needle k[524288] = e_1 inside 1,048,575 random Gaussian distractors!
    constexpr int32_t kNeedleIdx = 524288;
    std::vector<float> h_e1(128, 0.0f);
    h_e1[0] = 1.0f;
    CHECK_CUDA(cudaMemcpy(d_keys + static_cast<size_t>(kNeedleIdx) * 128ULL,
                          h_e1.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_e1.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

    k_exact_ip_f32<<<(kN + 3) >> 2, 128>>>(d_q, d_keys, d_scores_exact, kN);
    k_bitplane_encode<<<(kN + 3) >> 2, 128>>>(d_keys, d_bp_signs, d_bp_norms, kN);
    k_bitplane_score<<<(kN + 255) >> 8, 256>>>(d_q, d_bp_signs, d_bp_norms, d_scores_bp, kN);

    launch_turboquant_encode(d_keys, view, rot, cfg2);
    launch_turboquant_prep_query(d_q, d_q_rot, d_q_qjl, nullptr, rot, cfg2);
    launch_turboquant_score(d_q_rot, d_q_qjl, view, d_scores_tq2, cfg2);

    launch_turboquant_encode(d_keys, view, rot, cfg3);
    launch_turboquant_prep_query(d_q, d_q_rot, d_q_qjl, nullptr, rot, cfg3);
    launch_turboquant_score(d_q_rot, d_q_qjl, view, d_scores_tq3, cfg3);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_exact.data(), d_scores_exact, kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_bp.data(),    d_scores_bp,    kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tq2.data(),   d_scores_tq2,   kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tq3.data(),   d_scores_tq3,   kN * sizeof(float), cudaMemcpyDeviceToHost));

    auto rank_of = [&](const std::vector<float>& sc, int32_t idx) -> int32_t {
      const float v = sc[idx];
      int32_t r = 1;
      for (int32_t i = 0; i < kN; ++i) {
        if (sc[i] > v) ++r;
      }
      return r;
    };

    const float true_n = h_exact[kNeedleIdx];
    const float bp_n   = h_bp[kNeedleIdx];
    const float tq2_n  = h_tq2[kNeedleIdx];
    const float tq3_n  = h_tq3[kNeedleIdx];
    const int32_t rk_bp  = rank_of(h_bp, kNeedleIdx);
    const int32_t rk_tq2 = rank_of(h_tq2, kNeedleIdx);
    const int32_t rk_tq3 = rank_of(h_tq3, kNeedleIdx);

    printf("  3A. Spiky Needle q = k = e_1 buried in 1,048,575 random keys:\n");
    printf("      Exact FP32       : est = %8.6f | underest = %5.2fx | rank = #%d / 1,048,576\n",
           true_n, true_n / true_n, 1);
    printf("      BitPlane-QSA (1b): est = %8.6f | underest = %5.2fx | rank = #%d / 1,048,576 (BURIED!)\n",
           bp_n, true_n / std::max(bp_n, 1e-9f), rk_bp);
    printf("      TurboQuant 2-bit : est = %8.6f | underest = %5.2fx | rank = #%d / 1,048,576\n",
           tq2_n, true_n / std::max(tq2_n, 1e-9f), rk_tq2);
    printf("      TurboQuant 3-bit : est = %8.6f | underest = %5.2fx | rank = #%d / 1,048,576\n",
           tq3_n, true_n / std::max(tq3_n, 1e-9f), rk_tq3);

    // 3B: Full 1M Spiky+Noise Bank (k = e_1 + 0.2*g, q = e_1) to prove residual-QJL unbiasedness!
    const int gen_grid = (kN * 64 + 255) >> 8;
    k_gen_spiky_noise_keys<<<gen_grid, 256>>>(d_keys, kN, 0.20f, 0, 0x9988776655443322ULL);
    k_exact_ip_f32<<<(kN + 3) >> 2, 128>>>(d_q, d_keys, d_scores_exact, kN);
    k_bitplane_encode<<<(kN + 3) >> 2, 128>>>(d_keys, d_bp_signs, d_bp_norms, kN);
    k_bitplane_score<<<(kN + 255) >> 8, 256>>>(d_q, d_bp_signs, d_bp_norms, d_scores_bp, kN);

    launch_turboquant_encode(d_keys, view, rot, cfg2);
    launch_turboquant_score(d_q_rot, d_q_qjl, view, d_scores_tq2, cfg2);
    launch_turboquant_encode(d_keys, view, rot, cfg3);
    launch_turboquant_score(d_q_rot, d_q_qjl, view, d_scores_tq3, cfg3);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_exact.data(), d_scores_exact, kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_bp.data(),    d_scores_bp,    kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tq2.data(),   d_scores_tq2,   kN * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tq3.data(),   d_scores_tq3,   kN * sizeof(float), cudaMemcpyDeviceToHost));

    ErrorStats sn_bp  = compute_error_stats(h_exact, h_bp);
    ErrorStats sn_tq2 = compute_error_stats(h_exact, h_tq2);
    ErrorStats sn_tq3 = compute_error_stats(h_exact, h_tq3);

    printf("  3B. 1M Spiky+Noise Bank (q = e_1, k = e_1 + 0.2*g):\n");
    printf("      BitPlane-QSA (1b): bias = %+9.6f | RMSE = %8.6f\n", sn_bp.bias, sn_bp.rmse);
    printf("      TurboQuant 2-bit : bias = %+9.6f | RMSE = %8.6f\n", sn_tq2.bias, sn_tq2.rmse);
    printf("      TurboQuant 3-bit : bias = %+9.6f | RMSE = %8.6f\n", sn_tq3.bias, sn_tq3.rmse);

    bool ok = (std::fabs(true_n / bp_n - 9.027f) < 0.05f) &&
              (std::fabs(tq2_n - 1.0f) < 1e-3f) && (std::fabs(tq3_n - 1.0f) < 1e-3f) &&
              (rk_tq2 == 1) && (rk_tq3 == 1) &&
              (std::fabs(sn_tq2.bias) < 0.005) && (std::fabs(sn_tq3.bias) < 0.005);
    printf("  Gate (kills 9.03x bias -> rank #1/1M, |spiky+noise bias|<0.005): [%s]\n\n",
           ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
  }

  // ---------------------------------------------------------------------------
  // TEST 4: 0.0625 B/tok Cauchy-Schwarz Attention-Mass & KL Certificate (100%!)
  // ---------------------------------------------------------------------------
  printf("[TEST 4] 0.0625 B/tok Cauchy-Schwarz Attention-Mass Certificate (N = 1M, 32,768 blks)\n");
  {
    // Generate realistic clustered NoPE keys (intra-block spread = 0.08, Glimmer-like)
    const int gen_grid = (kN * 64 + 255) >> 8;
    k_gen_clustered_nope_keys<<<gen_grid, 256>>>(d_keys, kN, 0.08f, 0xABCD1234EF567890ULL);

    // Plant 16 high-salience spiky needles (norm = 8.5, Glimmer RMSNorm scale ~11.31;
    // aligned logit = 0.342 * 8.5^2 = 24.7 >> ln(1M) = 13.86!) across distant blocks
    std::vector<int32_t> needle_blks(16);
    std::vector<std::vector<float>> needle_vecs(16, std::vector<float>(128, 0.0f));
    for (int i = 0; i < 16; ++i) {
      needle_blks[i] = 1000 + i * 1900;
      const int tok_pos = (needle_blks[i] << kTqCertBlkShift) + (i & 31);
      needle_vecs[i][i * 8] = 8.5f;  // Strong orthogonal spiky needle
      CHECK_CUDA(cudaMemcpy(d_keys + static_cast<size_t>(tok_pos) * 128ULL,
                            needle_vecs[i].data(), 128 * sizeof(float),
                            cudaMemcpyHostToDevice));
    }

    // Build block-32 (mu_B, r_B) metadata on GPU (r_B = BF16 = 0.0625 B/tok!)
    TurboQuantConfig cfg_cert = TurboQuantConfig::superluminal_8086(
        kCommitHash8086, kTqMode3Bit, 1e-2f, kTqGlimmerAttnScale);
    if (launch_build_blk32_cert(d_keys, view, cfg_cert) != TQ_OK) ++failures;
    CHECK_CUDA(cudaDeviceSynchronize());

    // Allocate certificate scratch buffers
    uint32_t* d_sel_bitmap = nullptr;
    int32_t*  d_sel_blks   = nullptr;
    float*    d_blk_ub     = nullptr;
    float*    d_log_z_s    = nullptr;
    TurboQuantCertResult* d_cert = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sel_bitmap, kBmWds * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_sel_blks, 256 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_blk_ub, kBlks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_log_z_s, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cert, sizeof(TurboQuantCertResult)));

    std::mt19937_64 rng(777);
    std::normal_distribution<float> nd(0.0f, kTqInvSqrtD);

    constexpr int kNumQueries = 64;
    int bound_ok_cnt        = 0;
    int hidden_needle_trig  = 0;
    int hidden_needle_recov = 0;
    double max_ratio_kl     = 0.0;

    std::vector<float> h_ub(kBlks);

    for (int qi = 0; qi < kNumQueries; ++qi) {
      std::vector<float> h_q(128, 0.0f);
      std::vector<int32_t> sel_blks;
      std::vector<uint32_t> sel_bm(kBmWds, 0u);

      auto add_blk = [&](int32_t b) {
        if (((sel_bm[b >> 5] >> (b & 31)) & 1u) == 0u) {
          sel_bm[b >> 5] |= (1u << (b & 31));
          sel_blks.push_back(b);
        }
      };

      // Always include sink [0..3] and local [kBlks-16..kBlks-1]
      for (int32_t b = 0; b < 4; ++b) add_blk(b);
      for (int32_t b = kBlks - 16; b < kBlks; ++b) add_blk(b);

      int hidden_blk = -1;
      if (qi < 32) {
        // 32 random unit queries
        double n2 = 0.0;
        for (int d = 0; d < 128; ++d) { h_q[d] = nd(rng); n2 += h_q[d] * h_q[d]; }
        const float inv = 1.0f / static_cast<float>(std::sqrt(n2));
        for (int d = 0; d < 128; ++d) h_q[d] *= inv;
        // Also select 44 random blocks
        for (int k = 0; k < 44; ++k) add_blk((qi * 997 + k * 733) % kBlks);
      } else if (qi < 48) {
        // 16 queries targeting a planted needle INCLUDED in S (cert should be tight!)
        const int ni = qi - 32;
        h_q = needle_vecs[ni];  // aligned with needle (norm 3.5 -> strong peak!)
        add_blk(needle_blks[ni]);
      } else {
        // 16 adversarial queries where planted needle is INTENTIONALLY OMITTED from S!
        const int ni = qi - 48;
        h_q = needle_vecs[ni];
        hidden_blk = needle_blks[ni];
        // Do NOT include hidden_blk in initial S -> cert MUST trigger Pass-2!
      }

      CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_sel_bitmap, sel_bm.data(), kBmWds * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_sel_blks, sel_blks.data(), sel_blks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

      // Compute exact full-1M FP64 log_Z_true and log_Z_S
      k_exact_ip_f32<<<(kN + 3) >> 2, 128>>>(d_q, d_keys, d_scores_exact, kN);
      if (launch_eval_attention_cert(
              d_q, d_keys, view, d_sel_blks, static_cast<int32_t>(sel_blks.size()),
              d_sel_bitmap, d_blk_ub, d_log_z_s, d_cert, cfg_cert) != TQ_OK) {
        ++failures;
      }
      CHECK_CUDA(cudaDeviceSynchronize());

      CHECK_CUDA(cudaMemcpy(h_exact.data(), d_scores_exact, kN * sizeof(float), cudaMemcpyDeviceToHost));
      TurboQuantCertResult h_cert{};
      CHECK_CUDA(cudaMemcpy(&h_cert, d_cert, sizeof(TurboQuantCertResult), cudaMemcpyDeviceToHost));

      // Exact FP64 D_KL(p_S || p) = log_Z_true - log_Z_S
      double max_all = -1e300, max_sel = -1e300;
      for (int32_t t = 0; t < kN; ++t) {
        const double l = static_cast<double>(cfg_cert.attn_scale) * static_cast<double>(h_exact[t]);
        if (l > max_all) max_all = l;
        const int32_t b = t >> kTqCertBlkShift;
        if (((sel_bm[b >> 5] >> (b & 31)) & 1u) != 0u) {
          if (l > max_sel) max_sel = l;
        }
      }
      double sum_all = 0.0, sum_sel = 0.0;
      for (int32_t t = 0; t < kN; ++t) {
        const double l = static_cast<double>(cfg_cert.attn_scale) * static_cast<double>(h_exact[t]);
        sum_all += std::exp(l - max_all);
        const int32_t b = t >> kTqCertBlkShift;
        if (((sel_bm[b >> 5] >> (b & 31)) & 1u) != 0u) {
          sum_sel += std::exp(l - max_sel);
        }
      }
      const double log_z_true = max_all + std::log(sum_all);
      const double log_z_sel  = max_sel + std::log(sum_sel);
      const double kl_true    = std::max(0.0, log_z_true - log_z_sel);
      const double kl_ub      = static_cast<double>(h_cert.kl_upper_bound);

      // Soundness check: D_KL(p_S || p) <= -ln(1 - delta_cert) (allow 1e-6 FP32 noise floor)
      if (kl_true <= kl_ub + 1e-6) {
        ++bound_ok_cnt;
      } else {
        printf("    VIOLATION q=%d: kl_true=%.8f > kl_ub=%.8f (delta=%.6f)\n",
               qi, kl_true, kl_ub, h_cert.delta_cert);
      }
      if (kl_ub > 1e-9) {
        max_ratio_kl = std::max(max_ratio_kl, kl_true / kl_ub);
      }

      // Verify automatic Pass-2 fallback on hidden-needle queries!
      if (hidden_blk >= 0) {
        if (h_cert.need_pass2_fallback == 1) {
          ++hidden_needle_trig;
          // Real Pass-2 promotion: copy d_blk_ub and promote top-32 unselected blocks
          // with highest Cauchy-Schwarz upper bound U_B(q) (0.098% of 32,768 blocks!)
          CHECK_CUDA(cudaMemcpy(h_ub.data(), d_blk_ub, kBlks * sizeof(float), cudaMemcpyDeviceToHost));
          std::vector<std::pair<float, int32_t>> cand;
          cand.reserve(kBlks);
          for (int32_t b = 0; b < kBlks; ++b) {
            if (h_ub[b] > -1e30f) cand.emplace_back(h_ub[b], b);
          }
          constexpr size_t kPass2Top = 32u;
          std::partial_sort(cand.begin(), cand.begin() + std::min(kPass2Top, cand.size()), cand.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
          bool found_hidden = false;
          for (size_t k = 0; k < std::min(kPass2Top, cand.size()); ++k) {
            add_blk(cand[k].second);
            if (cand[k].second == hidden_blk) found_hidden = true;
          }
          if (found_hidden) {
            CHECK_CUDA(cudaMemcpy(d_sel_bitmap, sel_bm.data(), kBmWds * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sel_blks, sel_blks.data(), sel_blks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_eval_attention_cert(
                d_q, d_keys, view, d_sel_blks, static_cast<int32_t>(sel_blks.size()),
                d_sel_bitmap, d_blk_ub, d_log_z_s, d_cert, cfg_cert);
            CHECK_CUDA(cudaDeviceSynchronize());
            TurboQuantCertResult h_cert2{};
            CHECK_CUDA(cudaMemcpy(&h_cert2, d_cert, sizeof(TurboQuantCertResult), cudaMemcpyDeviceToHost));
            if (h_cert2.delta_cert <= cfg_cert.cert_eps && h_cert2.need_pass2_fallback == 0) {
              ++hidden_needle_recov;
            }
          }
        }
      }
    }

    const bool ok = (bound_ok_cnt == kNumQueries) &&
                    (hidden_needle_trig == 16) &&
                    (hidden_needle_recov == 16);
    printf("  Upper-bound coverage (D_KL <= -ln(1-delta)): %d / %d (%.1f%%) | max(kl_true/kl_ub)=%.4f\n",
           bound_ok_cnt, kNumQueries, 100.0 * bound_ok_cnt / kNumQueries, max_ratio_kl);
    printf("  Hidden-needle Pass-2 auto-trigger: %d / 16 | Worst-UB Pass-2 recovery: %d / 16 -> [%s]\n\n",
           hidden_needle_trig, hidden_needle_recov, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;

    CHECK_CUDA(cudaFree(d_sel_bitmap));
    CHECK_CUDA(cudaFree(d_sel_blks));
    CHECK_CUDA(cudaFree(d_blk_ub));
    CHECK_CUDA(cudaFree(d_log_z_s));
    CHECK_CUDA(cudaFree(d_cert));
  }

  // ---------------------------------------------------------------------------
  // TEST 5: LexHash-QSA (1M Tokens, Static CSR + 8 MiB Delta, <5 us, 100% Recall!)
  // ---------------------------------------------------------------------------
  printf("[TEST 5] LexHash-QSA (1M Tokens, Static CSR + 8 MiB Delta, <5 us GPU Probe)\n");
  {
    LexHashIndex lex;
    LexHashConfig lcfg = LexHashConfig::superluminal_8086(kCommitHash8086, kTqCertBlkShift, 128u);

    constexpr int32_t kPrefixTokens = 983040;   // 30,720 blocks in Static CSR
    constexpr int32_t kTotalTokens  = 1048576;  // 32,768 blocks total (65,536 tail in 8 MiB Delta)

    struct Needle {
      std::string text;
      std::string query_variant;  // tests canonical case-insensitivity for CVE/UUID/hex
      uint32_t    expected_blk;
      bool        in_delta;
    };
    std::vector<Needle> needles;
    std::vector<std::pair<uint64_t, uint32_t>> csr_postings;
    csr_postings.reserve(60000);

    // 50,000 realistic background code symbols spread across 983,040 prefix tokens
    for (int i = 0; i < 50000; ++i) {
      char buf[64];
      snprintf(buf, sizeof(buf), "sym_bg_func_%05d", i);
      const uint32_t tok_pos = static_cast<uint32_t>((static_cast<uint64_t>(i) * 19ULL + 7ULL) % kPrefixTokens);
      csr_postings.emplace_back(lex_hash_canonical_token(buf), tok_pos >> kTqCertBlkShift);
    }

    // Plant 256 synthetic CVEs, UUIDs, hex literals, and code symbols in Static CSR
    for (int i = 0; i < 64; ++i) {
      char buf[64], qbuf[64];
      // CVE (including CVE-2025-68700 at i==0!)
      snprintf(buf,  sizeof(buf),  "CVE-2025-%05d", 68700 + i);
      snprintf(qbuf, sizeof(qbuf), "cve-2025-%05d", 68700 + i);
      uint32_t pos = static_cast<uint32_t>(1000 + i * 15100);
      uint32_t blk = pos >> kTqCertBlkShift;
      csr_postings.emplace_back(lex_hash_canonical_token(buf), blk);
      needles.push_back({buf, qbuf, blk, false});

      // UUID
      snprintf(buf,  sizeof(buf),  "550e8400-e29b-41d4-a716-44665544%04x", i);
      snprintf(qbuf, sizeof(qbuf), "550E8400-E29B-41D4-A716-44665544%04X", i);
      pos = static_cast<uint32_t>(2000 + i * 15100);
      blk = pos >> kTqCertBlkShift;
      csr_postings.emplace_back(lex_hash_canonical_token(buf), blk);
      needles.push_back({buf, qbuf, blk, false});

      // Hex address
      snprintf(buf,  sizeof(buf),  "0xDEAD%04XCAFE", i);
      snprintf(qbuf, sizeof(qbuf), "0xdead%04xcafe", i);
      pos = static_cast<uint32_t>(3000 + i * 15100);
      blk = pos >> kTqCertBlkShift;
      csr_postings.emplace_back(lex_hash_canonical_token(buf), blk);
      needles.push_back({buf, qbuf, blk, false});

      // Code symbol
      snprintf(buf, sizeof(buf), "k_glimmer_kernel_symbol_%03d", i);
      pos = static_cast<uint32_t>(4000 + i * 15100);
      blk = pos >> kTqCertBlkShift;
      csr_postings.emplace_back(lex_hash_canonical_token(buf), blk);
      needles.push_back({buf, buf, blk, false});
    }

    lex.build_static_csr(csr_postings);

    // Plant 128 live streaming tail needles in the 8 MiB Delta table (112 host + 16 GPU insert!)
    std::vector<uint64_t> gpu_ins_keys;
    std::vector<uint32_t> gpu_ins_blks;

    for (int i = 0; i < 32; ++i) {
      char buf[64], qbuf[64];
      const uint32_t base_pos = static_cast<uint32_t>(kPrefixTokens + i * 2000);

      snprintf(buf,  sizeof(buf),  "CVE-2026-%05d", 90000 + i);
      snprintf(qbuf, sizeof(qbuf), "cve-2026-%05d", 90000 + i);
      uint32_t blk = (base_pos + 10) >> kTqCertBlkShift;
      if (i < 28) lex.insert_delta_host(lex_hash_canonical_token(buf), blk);
      else { gpu_ins_keys.push_back(lex_hash_canonical_token(buf)); gpu_ins_blks.push_back(blk); }
      needles.push_back({buf, qbuf, blk, true});

      snprintf(buf,  sizeof(buf),  "990f1122-cc33-44dd-88ee-77665544%04x", i);
      snprintf(qbuf, sizeof(qbuf), "990F1122-CC33-44DD-88EE-77665544%04X", i);
      blk = (base_pos + 200) >> kTqCertBlkShift;
      if (i < 28) lex.insert_delta_host(lex_hash_canonical_token(buf), blk);
      else { gpu_ins_keys.push_back(lex_hash_canonical_token(buf)); gpu_ins_blks.push_back(blk); }
      needles.push_back({buf, qbuf, blk, true});

      snprintf(buf,  sizeof(buf),  "0xBEEF%04X1234", i);
      snprintf(qbuf, sizeof(qbuf), "0xbeef%04x1234", i);
      blk = (base_pos + 400) >> kTqCertBlkShift;
      if (i < 28) lex.insert_delta_host(lex_hash_canonical_token(buf), blk);
      else { gpu_ins_keys.push_back(lex_hash_canonical_token(buf)); gpu_ins_blks.push_back(blk); }
      needles.push_back({buf, qbuf, blk, true});

      snprintf(buf, sizeof(buf), "strata_delta_live_sym_%03d", i);
      blk = (base_pos + 600) >> kTqCertBlkShift;
      if (i < 28) lex.insert_delta_host(lex_hash_canonical_token(buf), blk);
      else { gpu_ins_keys.push_back(lex_hash_canonical_token(buf)); gpu_ins_blks.push_back(blk); }
      needles.push_back({buf, buf, blk, true});
    }

    if (lex.upload_to_device() != LEXHASH_OK) {
      fprintf(stderr, "LexHash upload_to_device failed!\n");
      return 1;
    }

    // Exercise on-GPU streaming delta insert kernel for the final 16 needles!
    uint64_t* d_ins_k = nullptr;
    uint32_t* d_ins_b = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ins_k, gpu_ins_keys.size() * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_ins_b, gpu_ins_blks.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_ins_k, gpu_ins_keys.data(), gpu_ins_keys.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ins_b, gpu_ins_blks.data(), gpu_ins_blks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (launch_lexhash_delta_insert(lex.d_delta_slots, d_ins_k, d_ins_b,
                                    static_cast<int32_t>(gpu_ins_keys.size()), lcfg) != LEXHASH_OK) {
      ++failures;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaFree(d_ins_k));
    CHECK_CUDA(cudaFree(d_ins_b));

    // Probe ALL 384 buried needles in batches of 8 query hashes and verify 100% recall!
    uint64_t* d_qh    = nullptr;
    uint32_t* d_ob    = nullptr;
    uint32_t* d_oc    = nullptr;
    uint32_t* d_qsa_b = nullptr;
    uint32_t* d_uni_b = nullptr;
    uint32_t* d_uni_c = nullptr;
    CHECK_CUDA(cudaMalloc(&d_qh, 32 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_ob, 128 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_oc, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_qsa_b, 256 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_uni_b, 512 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_uni_c, sizeof(uint32_t)));

    LexHashDeviceView dview = lex.device_view();
    int recalled = 0;
    const int total_needles = static_cast<int>(needles.size());

    for (int base = 0; base < total_needles; base += 8) {
      const int cnt = std::min(8, total_needles - base);
      uint64_t h_qh[8];
      for (int j = 0; j < cnt; ++j) {
        h_qh[j] = lex_hash_canonical_token(needles[base + j].query_variant);
      }
      CHECK_CUDA(cudaMemcpy(d_qh, h_qh, cnt * sizeof(uint64_t), cudaMemcpyHostToDevice));
      if (launch_lexhash_probe(dview, d_qh, cnt, d_ob, d_oc, lcfg) != LEXHASH_OK) ++failures;
      CHECK_CUDA(cudaDeviceSynchronize());

      uint32_t out_cnt = 0;
      uint32_t out_blks[128];
      CHECK_CUDA(cudaMemcpy(&out_cnt, d_oc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(out_blks, d_ob, out_cnt * sizeof(uint32_t), cudaMemcpyDeviceToHost));

      std::set<uint32_t> got(out_blks, out_blks + out_cnt);
      for (int j = 0; j < cnt; ++j) {
        if (got.count(needles[base + j].expected_blk) > 0u) ++recalled;
      }
    }

    // Verify union with semantic QSA blocks (4 semantic + 4 lexical with 1 overlap -> 7 unique!)
    uint32_t h_qsa[4] = {0u, 1u, needles[0].expected_blk, 999u};
    uint64_t h_mix_qh[4] = {
        lex_hash_canonical_token(needles[0].query_variant),    // overlaps with h_qsa[2]
        lex_hash_canonical_token(needles[1].query_variant),    // CSR UUID
        lex_hash_canonical_token(needles[256].query_variant),  // Delta CVE
        lex_hash_canonical_token(needles[380].query_variant),  // GPU-inserted Delta symbol
    };
    CHECK_CUDA(cudaMemcpy(d_qsa_b, h_qsa, sizeof(h_qsa), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qh, h_mix_qh, sizeof(h_mix_qh), cudaMemcpyHostToDevice));
    launch_lexhash_probe(dview, d_qh, 4, d_ob, d_oc, lcfg);
    launch_lexhash_union_qsa(d_qsa_b, 4u, d_ob, d_oc, d_uni_b, d_uni_c, 512u, lcfg);
    CHECK_CUDA(cudaDeviceSynchronize());
    uint32_t uni_cnt = 0;
    CHECK_CUDA(cudaMemcpy(&uni_cnt, d_uni_c, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const bool union_ok = (uni_cnt == 7u);

    // Benchmark warm 1-CTA GPU probe latency (CUDA-Graph captured 256-node burst ->
    // exact GPU kernel execution time without host CPU cudaLaunchKernel overhead,
    // plus eager standalone median!)
    cudaStream_t bstream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&bstream));
    constexpr int kGraphNodes = 256;
    cudaGraph_t     graph     = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    CHECK_CUDA(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < kGraphNodes; ++i) {
      launch_lexhash_probe(dview, d_qh, 4, d_ob, d_oc, lcfg, nullptr, bstream);
    }
    CHECK_CUDA(cudaStreamEndCapture(bstream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup
    for (int i = 0; i < 20; ++i) {
      CHECK_CUDA(cudaGraphLaunch(graph_exec, bstream));
    }
    CHECK_CUDA(cudaStreamSynchronize(bstream));

    constexpr int kGraphRuns = 40;
    CHECK_CUDA(cudaEventRecord(ev0, bstream));
    for (int i = 0; i < kGraphRuns; ++i) {
      CHECK_CUDA(cudaGraphLaunch(graph_exec, bstream));
    }
    CHECK_CUDA(cudaEventRecord(ev1, bstream));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float graph_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&graph_ms, ev0, ev1));
    const double graph_us =
        (static_cast<double>(graph_ms) * 1000.0) / static_cast<double>(kGraphNodes * kGraphRuns);

    // Also measure eager single-launch latency distribution
    std::vector<float> single_us(500);
    for (int i = 0; i < 500; ++i) {
      CHECK_CUDA(cudaEventRecord(ev0, bstream));
      launch_lexhash_probe(dview, d_qh, 4, d_ob, d_oc, lcfg, nullptr, bstream);
      CHECK_CUDA(cudaEventRecord(ev1, bstream));
      CHECK_CUDA(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
      single_us[i] = ms * 1000.0f;
    }
    std::sort(single_us.begin(), single_us.end());
    const float med_us = single_us[250];
    const float p95_us = single_us[475];

    CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(bstream));

    const bool ok = (recalled == total_needles) && union_ok && (graph_us < 5.0);
    printf("  Indexed tokens: %d (Static CSR slots=%zu, 8 MiB Delta=%zu B exact)\n",
           kTotalTokens, lex.h_static_slots.size(), kLexDeltaBytes);
    printf("  Buried CVE/UUID/Hex/Symbol Recall: %d / %d (%.1f%%) | QSA Union dedup: %u/7 (%s)\n",
           recalled, total_needles, 100.0 * recalled / total_needles, uni_cnt,
           union_ok ? "OK" : "FAIL");
    printf("  1-CTA GPU Probe Latency (4-needle CSR+Delta): graphed=%.3f us | eager_med=%.3f us | eager_p95=%.3f us -> [%s]\n\n",
           graph_us, med_us, p95_us, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;

    CHECK_CUDA(cudaFree(d_qh));
    CHECK_CUDA(cudaFree(d_ob));
    CHECK_CUDA(cudaFree(d_oc));
    CHECK_CUDA(cudaFree(d_qsa_b));
    CHECK_CUDA(cudaFree(d_uni_b));
    CHECK_CUDA(cudaFree(d_uni_c));
  }

  // ---------------------------------------------------------------------------
  // TEST 6: Wave 8 Hardening Regression Suite (TurboQuant + LexHash P0/P1/P2)
  // ---------------------------------------------------------------------------
  printf("[TEST 6] Wave 8 Hardening Regressions (Cert NaN/Inf, Bitmap Partition, LexHash P0/P1)\n");
  {
    int reg_pass = 0;
    int reg_tot  = 0;
    auto reg_chk = [&](const char* name, bool ok) {
      ++reg_tot;
      if (ok) {
        ++reg_pass;
      } else {
        ++failures;
        printf("  [FAIL] regression %s\n", name);
      }
    };

    // 6A: tq_round_up_bf16 edge cases ((bf16_max, FLT_MAX] -> +Inf, NaN -> +Inf, -Inf -> 0)
    {
      const float h_in[5] = {3.40e38f, NAN, INFINITY, -INFINITY, 1.0001f};
      float* d_in = nullptr;
      uint16_t* d_out = nullptr;
      CHECK_CUDA(cudaMalloc(&d_in, sizeof(h_in)));
      CHECK_CUDA(cudaMalloc(&d_out, 5 * sizeof(uint16_t)));
      CHECK_CUDA(cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice));
      k_test_tq_round_up_bf16<<<1, 32>>>(d_in, d_out, 5);
      CHECK_CUDA(cudaDeviceSynchronize());
      uint16_t h_out[5] = {};
      CHECK_CUDA(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(d_in));
      CHECK_CUDA(cudaFree(d_out));
      const float r4 = __bfloat162float(__ushort_as_bfloat16(h_out[4]));
      reg_chk("tq_round_up_bf16_cap_and_nan",
              h_out[0] == 0x7F80u && h_out[1] == 0x7F80u &&
              h_out[2] == 0x7F80u && h_out[3] == 0x0000u && r4 >= 1.0001f);
    }

    // 6B: Config attn_scale=+Inf/NaN, launcher null-pointer checks, mu_B footprint accounting
    {
      TurboQuantConfig c_inf = TurboQuantConfig::superluminal_8086(kCommitHash8086, 2, 1e-3f, INFINITY);
      TurboQuantConfig c_nan = TurboQuantConfig::superluminal_8086(kCommitHash8086, 2, 1e-3f, NAN);
      TurboQuantKeyView bad_v = view;
      bad_v.d_lm_lo = nullptr;
      TurboQuantStatus s_nlo = launch_turboquant_score(d_q_rot, d_q_qjl, bad_v, d_scores_tq2, cfg2);
      bad_v = view;
      bad_v.d_lm_hi = nullptr;
      TurboQuantStatus s_nhi = launch_turboquant_score(d_q_rot, d_q_qjl, bad_v, d_scores_tq3, cfg3);
      bad_v = view;
      bad_v.d_blk_mu = nullptr;
      uint32_t dummy_bm = 1u;
      float dummy_f = 0.0f;
      TurboQuantCertResult dummy_c{};
      TurboQuantStatus s_nmu = launch_eval_attention_cert(
          d_q, d_keys, bad_v, nullptr, 0, &dummy_bm, &dummy_f, &dummy_f, &dummy_c, cfg2);
      TurboQuantFootprint fp2 = compute_footprint_10m(2);
      reg_chk("tq_validate_and_null_checks_and_footprint",
              c_inf.validate() == TQ_ERR_INVALID_ARG &&
              c_nan.validate() == TQ_ERR_INVALID_ARG &&
              s_nlo == TQ_ERR_INVALID_ARG &&
              s_nhi == TQ_ERR_INVALID_ARG &&
              s_nmu == TQ_ERR_INVALID_ARG &&
              std::fabs(fp2.cert_mu_bytes_per_tok_head - 8.0) < 1e-9 &&
              fp2.cert_total_bytes_10m == fp2.cert_radius_bytes_10m + fp2.cert_mu_bytes_10m);
    }

    // 6C: Cert fail-closed on NaN query, FP16-mu overflow (>65504), NaN key, direct NaN/+Inf d_blk_ub,
    //     AND duplicate/negative d_sel_blks ignored via authoritative d_sel_bitmap partition!
    {
      constexpr int32_t kSmallN = 128;  // 4 blocks of 32 tokens
      constexpr int32_t kSmallB = 4;
      float* d_sk = nullptr;
      __half* d_smu = nullptr;
      __nv_bfloat16* d_srad = nullptr;
      uint32_t* d_sbm = nullptr;
      int32_t* d_sblks = nullptr;
      float* d_sub = nullptr;
      float* d_slz = nullptr;
      TurboQuantCertResult* d_sc = nullptr;
      CHECK_CUDA(cudaMalloc(&d_sk, kSmallN * 128 * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_smu, kSmallB * 128 * sizeof(__half)));
      CHECK_CUDA(cudaMalloc(&d_srad, kSmallB * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&d_sbm, sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d_sblks, 8 * sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_sub, kSmallB * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_slz, sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_sc, sizeof(TurboQuantCertResult)));

      std::vector<float> h_sk(kSmallN * 128, 0.0f);
      for (int t = 0; t < kSmallN; ++t) {
        h_sk[t * 128 + (t & 127)] = 1.0f;
      }
      CHECK_CUDA(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(float), cudaMemcpyHostToDevice));

      TurboQuantKeyView sv{};
      sv.d_blk_mu     = d_smu;
      sv.d_blk_radius = d_srad;
      sv.num_keys     = kSmallN;
      sv.num_blks     = kSmallB;
      TurboQuantConfig scfg = TurboQuantConfig::superluminal_8086(kCommitHash8086, 2, 0.5f, kTqInvSqrtD);
      CHECK_CUDA(launch_build_blk32_cert(d_sk, sv, scfg) == TQ_OK ? cudaSuccess : cudaErrorUnknown);

      // (i) NaN query -> MUST fail closed (delta=1, fallback=1) even with cert_eps=1.0!
      TurboQuantConfig scfg_eps1 = TurboQuantConfig::superluminal_8086(kCommitHash8086, 2, 1.0f, kTqInvSqrtD);
      std::vector<float> h_qnan(128, 0.0f);
      h_qnan[0] = NAN;
      uint32_t bm = 0x1u;  // select block 0 only
      int32_t sel0 = 0;
      CHECK_CUDA(cudaMemcpy(d_q, h_qnan.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_sbm, &bm, sizeof(uint32_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_sblks, &sel0, sizeof(int32_t), cudaMemcpyHostToDevice));
      launch_eval_attention_cert(d_q, d_sk, sv, d_sblks, 1, d_sbm, d_sub, d_slz, d_sc, scfg_eps1);
      CHECK_CUDA(cudaDeviceSynchronize());
      TurboQuantCertResult r_qnan{};
      CHECK_CUDA(cudaMemcpy(&r_qnan, d_sc, sizeof(r_qnan), cudaMemcpyDeviceToHost));
      reg_chk("cert_nan_query_fail_closed",
              r_qnan.delta_cert == 1.0f && r_qnan.kl_upper_bound == FLT_MAX &&
              r_qnan.need_pass2_fallback == 1);

      // (ii) FP16-mu overflow (1e5 in block 2) + NaN key (block 3) -> radius = +Inf -> fail closed!
      std::vector<float> h_sk_bad = h_sk;
      for (int t = 64; t < 96; ++t) h_sk_bad[t * 128] = 1e5f;  // overflows FP16 mu > 65504
      h_sk_bad[96 * 128 + 3] = NAN;
      CHECK_CUDA(cudaMemcpy(d_sk, h_sk_bad.data(), h_sk_bad.size() * sizeof(float), cudaMemcpyHostToDevice));
      launch_build_blk32_cert(d_sk, sv, scfg);
      std::vector<float> h_qok(128, 0.1f);
      CHECK_CUDA(cudaMemcpy(d_q, h_qok.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
      launch_eval_attention_cert(d_q, d_sk, sv, d_sblks, 1, d_sbm, d_sub, d_slz, d_sc, scfg_eps1);
      CHECK_CUDA(cudaDeviceSynchronize());
      uint16_t h_srad_raw[kSmallB] = {};
      CHECK_CUDA(cudaMemcpy(h_srad_raw, d_srad, kSmallB * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      TurboQuantCertResult r_badblk{};
      CHECK_CUDA(cudaMemcpy(&r_badblk, d_sc, sizeof(r_badblk), cudaMemcpyDeviceToHost));
      reg_chk("cert_fp16_mu_overflow_and_nan_key_fail_closed",
              h_srad_raw[2] == 0x7F80u && h_srad_raw[3] == 0x7F80u &&
              r_badblk.delta_cert == 1.0f && r_badblk.need_pass2_fallback == 1);

      // (iii) Direct NaN / +Inf passed to k_turboquant_cert_finalize -> fail closed!
      float h_bad_ub[kSmallB] = {-FLT_MAX, NAN, 1.0f, 1.0f};
      float h_ok_lz = 5.0f;
      CHECK_CUDA(cudaMemcpy(d_sub, h_bad_ub, sizeof(h_bad_ub), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_slz, &h_ok_lz, sizeof(float), cudaMemcpyHostToDevice));
      k_turboquant_cert_finalize<<<1, 256>>>(d_sub, d_slz, kSmallN, kSmallB, scfg_eps1, d_sc);
      CHECK_CUDA(cudaDeviceSynchronize());
      TurboQuantCertResult r_dirnan{};
      CHECK_CUDA(cudaMemcpy(&r_dirnan, d_sc, sizeof(r_dirnan), cudaMemcpyDeviceToHost));
      reg_chk("cert_finalize_direct_nan_fail_closed",
              r_dirnan.delta_cert == 1.0f && r_dirnan.need_pass2_fallback == 1);

      // (iv) Duplicate + negative/OOB entries in d_sel_blks do NOT corrupt bitmap-authoritative Z_S!
      CHECK_CUDA(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(float), cudaMemcpyHostToDevice));
      launch_build_blk32_cert(d_sk, sv, scfg);
      launch_eval_attention_cert(d_q, d_sk, sv, d_sblks, 1, d_sbm, d_sub, d_slz, d_sc, scfg);
      CHECK_CUDA(cudaDeviceSynchronize());
      TurboQuantCertResult r_clean{};
      CHECK_CUDA(cudaMemcpy(&r_clean, d_sc, sizeof(r_clean), cudaMemcpyDeviceToHost));

      int32_t bad_list[5] = {0, 0, 0, -7, 9999};
      CHECK_CUDA(cudaMemcpy(d_sblks, bad_list, sizeof(bad_list), cudaMemcpyHostToDevice));
      launch_eval_attention_cert(d_q, d_sk, sv, d_sblks, 5, d_sbm, d_sub, d_slz, d_sc, scfg);
      CHECK_CUDA(cudaDeviceSynchronize());
      TurboQuantCertResult r_dup{};
      CHECK_CUDA(cudaMemcpy(&r_dup, d_sc, sizeof(r_dup), cudaMemcpyDeviceToHost));

      // Also verify standalone list kernel rejects negative blk_id with NaN
      k_turboquant_exact_selected_lse<float><<<1, 256>>>(d_q, d_sk, d_sblks, 5, kSmallN, d_slz, scfg, nullptr);
      CHECK_CUDA(cudaDeviceSynchronize());
      float h_bad_lz = 0.0f;
      CHECK_CUDA(cudaMemcpy(&h_bad_lz, d_slz, sizeof(float), cudaMemcpyDeviceToHost));
      reg_chk("cert_bitmap_single_source_and_oob_reject",
              r_clean.log_z_sel == r_dup.log_z_sel &&
              r_clean.delta_cert == r_dup.delta_cert &&
              std::isnan(h_bad_lz));

      // (v) Large-norm nearly-orthogonal q & mu_B + large-norm tight cluster cancellation soundness
      std::vector<float> h_sk_big(kSmallN * 128, 0.0f);
      for (int t = 0; t < kSmallN; ++t) {
        for (int d = 0; d < 128; ++d) {
          h_sk_big[t * 128 + d] = ((d & 1) ? 50.0f : -50.0f) + 1e-3f * static_cast<float>((t + d) & 7);
        }
      }
      std::vector<float> h_q_orth(128, 0.0f);
      for (int d = 0; d < 128; ++d) h_q_orth[d] = (d < 64) ? 1.0f : -1.0f;  // <q, +-50> == 0!
      CHECK_CUDA(cudaMemcpy(d_sk, h_sk_big.data(), h_sk_big.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_q, h_q_orth.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
      launch_build_blk32_cert(d_sk, sv, scfg);
      launch_eval_attention_cert(d_q, d_sk, sv, nullptr, 0, d_sbm, d_sub, d_slz, d_sc, scfg);
      CHECK_CUDA(cudaDeviceSynchronize());
      TurboQuantCertResult r_orth{};
      CHECK_CUDA(cudaMemcpy(&r_orth, d_sc, sizeof(r_orth), cudaMemcpyDeviceToHost));
      // Compute exact FP64 KL for h_sk_big / h_q_orth
      double l_all[kSmallN];
      double ma = -1e300, ms = -1e300;
      for (int t = 0; t < kSmallN; ++t) {
        double dot = 0.0;
        for (int d = 0; d < 128; ++d) dot += static_cast<double>(h_q_orth[d]) * static_cast<double>(h_sk_big[t * 128 + d]);
        l_all[t] = static_cast<double>(scfg.attn_scale) * dot;
        ma = std::max(ma, l_all[t]);
        if (t < 32) ms = std::max(ms, l_all[t]);
      }
      double za = 0.0, zs = 0.0;
      for (int t = 0; t < kSmallN; ++t) {
        za += std::exp(l_all[t] - ma);
        if (t < 32) zs += std::exp(l_all[t] - ms);
      }
      const double kl_orth = std::max(0.0, (ma + std::log(za)) - (ms + std::log(zs)));
      reg_chk("cert_cancellation_abs_dot_margin",
              kl_orth <= static_cast<double>(r_orth.kl_upper_bound) + 1e-6);

      CHECK_CUDA(cudaFree(d_sk));
      CHECK_CUDA(cudaFree(d_smu));
      CHECK_CUDA(cudaFree(d_srad));
      CHECK_CUDA(cudaFree(d_sbm));
      CHECK_CUDA(cudaFree(d_sblks));
      CHECK_CUDA(cudaFree(d_sub));
      CHECK_CUDA(cudaFree(d_slz));
      CHECK_CUDA(cudaFree(d_sc));
    }

    // 6D: LexHash Static CSR >64-step adversarial cluster (100% recall via max_static_probe!),
    //     GPU Delta overflow -> LEXHASH_ERR_DELTA_FULL, Probe truncation -> LEXHASH_WARN_TRUNCATED,
    //     Union lexical priority when qsa_count >= union_cap, and null-pointer checks!
    {
      LexHashIndex lex_adv;
      LexHashConfig lcfg = LexHashConfig::superluminal_8086(kCommitHash8086, kTqCertBlkShift, 128u);

      // 80 keys colliding on the exact same low 16 bits -> guarantees probe cluster >= 80 > 64!
      std::vector<std::pair<uint64_t, uint32_t>> adv_postings;
      std::vector<uint64_t> adv_keys(80);
      for (uint32_t i = 0; i < 80; ++i) {
        adv_keys[i] = (static_cast<uint64_t>(i + 1u) << 32) | 0x0000002Au;
        adv_postings.emplace_back(adv_keys[i], 1000u + i);
      }
      lex_adv.build_static_csr(adv_postings);
      CHECK_CUDA(lex_adv.upload_to_device() == LEXHASH_OK ? cudaSuccess : cudaErrorUnknown);
      LexHashDeviceView aview = lex_adv.device_view();

      uint64_t* d_aqh = nullptr;
      uint32_t* d_aob = nullptr;
      uint32_t* d_aoc = nullptr;
      int32_t*  d_ast = nullptr;
      CHECK_CUDA(cudaMalloc(&d_aqh, 160 * sizeof(uint64_t)));
      CHECK_CUDA(cudaMalloc(&d_aob, 128 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d_aoc, sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d_ast, sizeof(int32_t)));

      // Probe all 80 colliding keys -> must recall 80/80!
      CHECK_CUDA(cudaMemcpy(d_aqh, adv_keys.data(), 80 * sizeof(uint64_t), cudaMemcpyHostToDevice));
      launch_lexhash_probe(aview, d_aqh, 80, d_aob, d_aoc, lcfg, d_ast);
      CHECK_CUDA(cudaDeviceSynchronize());
      uint32_t got_cnt = 0;
      int32_t got_st = -999;
      CHECK_CUDA(cudaMemcpy(&got_cnt, d_aoc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&got_st, d_ast, sizeof(int32_t), cudaMemcpyDeviceToHost));
      reg_chk("lexhash_static_csr_over64_probe_recall",
              aview.max_static_probe >= 80u && got_cnt == 80u && got_st == LEXHASH_OK);

      // Probe truncation visibility: max_out_blocks = 4 on 6 distinct keys -> LEXHASH_WARN_TRUNCATED;
      // on 4 distinct keys -> LEXHASH_OK!
      LexHashConfig lcfg_cap4 = LexHashConfig::superluminal_8086(kCommitHash8086, kTqCertBlkShift, 4u);
      launch_lexhash_probe(aview, d_aqh, 6, d_aob, d_aoc, lcfg_cap4, d_ast);
      CHECK_CUDA(cudaDeviceSynchronize());
      uint32_t trunc_cnt = 0;
      int32_t trunc_st = 0;
      CHECK_CUDA(cudaMemcpy(&trunc_cnt, d_aoc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&trunc_st, d_ast, sizeof(int32_t), cudaMemcpyDeviceToHost));

      launch_lexhash_probe(aview, d_aqh, 4, d_aob, d_aoc, lcfg_cap4, d_ast);
      CHECK_CUDA(cudaDeviceSynchronize());
      uint32_t exact_cnt = 0;
      int32_t exact_st = 0;
      CHECK_CUDA(cudaMemcpy(&exact_cnt, d_aoc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&exact_st, d_ast, sizeof(int32_t), cudaMemcpyDeviceToHost));
      reg_chk("lexhash_probe_truncation_status",
              trunc_cnt == 4u && trunc_st == LEXHASH_WARN_TRUNCATED &&
              exact_cnt == 4u && exact_st == LEXHASH_OK);

      // GPU delta overflow -> MUST write LEXHASH_ERR_DELTA_FULL into d_status!
      std::vector<uint64_t> ov_k(80);
      std::vector<uint32_t> ov_b(80);
      for (uint32_t i = 0; i < 80; ++i) {
        ov_k[i] = (static_cast<uint64_t>(i + 100u) << 32) | 0x00000100u;  // all map to delta slot 0x100
        ov_b[i] = 5000u + i;
      }
      uint32_t* d_ovb = nullptr;
      CHECK_CUDA(cudaMalloc(&d_ovb, 80 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMemcpy(d_aqh, ov_k.data(), 80 * sizeof(uint64_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_ovb, ov_b.data(), 80 * sizeof(uint32_t), cudaMemcpyHostToDevice));
      launch_lexhash_delta_insert(lex_adv.d_delta_slots, d_aqh, d_ovb, 80, lcfg, d_ast);
      CHECK_CUDA(cudaDeviceSynchronize());
      int32_t delta_st = 0;
      CHECK_CUDA(cudaMemcpy(&delta_st, d_ast, sizeof(int32_t), cudaMemcpyDeviceToHost));
      reg_chk("lexhash_gpu_delta_overflow_status", delta_st == LEXHASH_ERR_DELTA_FULL);
      CHECK_CUDA(cudaFree(d_ovb));

      // Union lexical priority when qsa_count >= union_cap (ALL 3 lexical blocks preserved!)
      uint32_t h_qsa8[8] = {10, 11, 12, 13, 14, 15, 16, 17};
      uint32_t h_lex3[3] = {9001, 9002, 9003};
      uint32_t h_lc = 3u;
      uint32_t *d_q8 = nullptr, *d_l3 = nullptr, *d_lc = nullptr, *d_u8 = nullptr, *d_uc = nullptr;
      CHECK_CUDA(cudaMalloc(&d_q8, sizeof(h_qsa8)));
      CHECK_CUDA(cudaMalloc(&d_l3, sizeof(h_lex3)));
      CHECK_CUDA(cudaMalloc(&d_lc, sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d_u8, 8 * sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&d_uc, sizeof(uint32_t)));
      CHECK_CUDA(cudaMemcpy(d_q8, h_qsa8, sizeof(h_qsa8), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_l3, h_lex3, sizeof(h_lex3), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_lc, &h_lc, sizeof(uint32_t), cudaMemcpyHostToDevice));
      launch_lexhash_union_qsa(d_q8, 8u, d_l3, d_lc, d_u8, d_uc, 8u, lcfg);
      CHECK_CUDA(cudaDeviceSynchronize());
      uint32_t h_u8[8] = {}, h_uc = 0;
      CHECK_CUDA(cudaMemcpy(h_u8, d_u8, sizeof(h_u8), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&h_uc, d_uc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      std::set<uint32_t> uset(h_u8, h_u8 + h_uc);
      LexHashStatus s_unull = launch_lexhash_union_qsa(nullptr, 8u, d_l3, d_lc, d_u8, d_uc, 8u, lcfg);
      reg_chk("lexhash_union_lexical_priority_and_null_check",
              h_uc == 8u && uset.count(9001u) && uset.count(9002u) && uset.count(9003u) &&
              s_unull == LEXHASH_ERR_INVALID_ARG);

      CHECK_CUDA(cudaFree(d_q8));
      CHECK_CUDA(cudaFree(d_l3));
      CHECK_CUDA(cudaFree(d_lc));
      CHECK_CUDA(cudaFree(d_u8));
      CHECK_CUDA(cudaFree(d_uc));
      CHECK_CUDA(cudaFree(d_aqh));
      CHECK_CUDA(cudaFree(d_aob));
      CHECK_CUDA(cudaFree(d_aoc));
      CHECK_CUDA(cudaFree(d_ast));
    }

    printf("  Wave 8 P0/P1/P2 Hardening Regressions: %d / %d -> [%s]\n\n",
           reg_pass, reg_tot, (reg_pass == reg_tot) ? "PASS" : "FAIL");
  }

  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));
  CHECK_CUDA(cudaFree(d_keys));
  CHECK_CUDA(cudaFree(d_lm_lo));
  CHECK_CUDA(cudaFree(d_lm_hi));
  CHECK_CUDA(cudaFree(d_qjl));
  CHECK_CUDA(cudaFree(d_scales));
  CHECK_CUDA(cudaFree(d_blk_mu));
  CHECK_CUDA(cudaFree(d_blk_rad));
  CHECK_CUDA(cudaFree(d_bp_signs));
  CHECK_CUDA(cudaFree(d_bp_norms));
  CHECK_CUDA(cudaFree(d_q));
  CHECK_CUDA(cudaFree(d_q_rot));
  CHECK_CUDA(cudaFree(d_q_qjl));
  CHECK_CUDA(cudaFree(d_scores_exact));
  CHECK_CUDA(cudaFree(d_scores_bp));
  CHECK_CUDA(cudaFree(d_scores_tq2));
  CHECK_CUDA(cudaFree(d_scores_tq3));

  printf("===========================================================================\n");
  printf("SUMMARY: %s (failures = %d)\n", (failures == 0) ? "ALL TESTS PASSED" : "FAILED", failures);
  printf("===========================================================================\n");
  return (failures == 0) ? 0 : 1;
}
