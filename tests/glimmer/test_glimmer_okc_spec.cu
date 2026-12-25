// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_okc_spec.cu
//
// Standalone GPU verification & benchmark suite for strata_glimmer_okc_spec.cuh
// on DGX Spark GB10 (sm_121a). Peak GPU VRAM strictly < 100 MiB (<< 512 MiB).
//
// Compile:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a --use_fast_math -Xptxas -v \
//     -I. \
//     test_glimmer_okc_spec.cu -o /tmp/test_glimmer_okc_spec
// =============================================================================

#include "strata_glimmer_okc_spec.cuh"
#include "glimmer_safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,       \
                   cudaGetErrorString(_e));                                    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// =============================================================================
// Statistical Helpers: Chi-Square p-value (exact regularized upper incomplete gamma)
// =============================================================================
static double gammaincc(double a, double x) {
  if (x <= 0.0) return 1.0;
  if (a <= 0.0) return 0.0;
  const double gln = std::lgamma(a);
  if (x < a + 1.0) {
    // Series representation for P(a, x), return 1 - P
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 1; n <= 400; ++n) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1.0e-14) break;
    }
    double p = sum * std::exp(-x + a * std::log(x) - gln);
    return std::max(0.0, std::min(1.0, 1.0 - p));
  } else {
    // Lentz continued fraction for Q(a, x)
    double b = x + 1.0 - a;
    double c = 1.0 / 1.0e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
      double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
      b += 2.0;
      d = an * d + b;
      if (std::fabs(d) < 1.0e-30) d = 1.0e-30;
      c = b + an / c;
      if (std::fabs(c) < 1.0e-30) c = 1.0e-30;
      d = 1.0 / d;
      double del = d * c;
      h *= del;
      if (std::fabs(del - 1.0) < 1.0e-14) break;
    }
    return std::max(0.0, std::min(1.0, std::exp(-x + a * std::log(x) - gln) * h));
  }
}

struct ChiSqResult {
  double chi2;
  int    dof;
  double pval;
  double tv;
  double max_abs_diff;
};

static ChiSqResult compute_chisq_tv(
    const std::vector<int64_t>& counts,
    const std::vector<double>&  probs) {
  const int V = static_cast<int>(probs.size());
  double N = 0.0;
  for (int64_t c : counts) N += static_cast<double>(c);

  double tv = 0.0, max_ad = 0.0;
  for (int i = 0; i < V; ++i) {
    double emp = static_cast<double>(counts[i]) / N;
    double d   = std::fabs(emp - probs[i]);
    tv += 0.5 * d;
    if (d > max_ad) max_ad = d;
  }

  // Merge tiny expected-count bins (< 5.0) into one tail bucket for valid chi-square
  double chi2 = 0.0;
  int bins = 0;
  double tail_obs = 0.0, tail_exp = 0.0;
  for (int i = 0; i < V; ++i) {
    double exp_c = N * probs[i];
    if (exp_c == 0.0 && counts[i] == 0) continue;
    if (exp_c == 0.0 && counts[i] > 0) {
      chi2 += 1.0e9;
      ++bins;
      continue;
    }
    if (exp_c < 5.0) {
      tail_obs += static_cast<double>(counts[i]);
      tail_exp += exp_c;
    } else {
      double diff = static_cast<double>(counts[i]) - exp_c;
      chi2 += (diff * diff) / exp_c;
      ++bins;
    }
  }
  if (tail_exp > 0.0) {
    double diff = tail_obs - tail_exp;
    chi2 += (diff * diff) / tail_exp;
    ++bins;
  }
  int dof = std::max(1, bins - 1);
  double pval = gammaincc(0.5 * static_cast<double>(dof), 0.5 * chi2);
  return {chi2, dof, pval, tv, max_ad};
}

static std::vector<double> host_softmax(
    const std::vector<float>& logits, double temp, int top_k = 0, double top_p = 1.0) {
  const int V = static_cast<int>(logits.size());
  std::vector<int> ord(V);
  for (int i = 0; i < V; ++i) ord[i] = i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    return logits[a] > logits[b];
  });

  std::vector<bool> keep(V, true);
  if (top_k > 0 && top_k < V) {
    float piv = logits[ord[top_k - 1]];
    for (int i = 0; i < V; ++i) keep[i] = (logits[i] >= piv);
  }
  double max_l = logits[ord[0]];
  std::vector<double> e(V, 0.0);
  double Z = 0.0;
  for (int i = 0; i < V; ++i) {
    if (keep[i]) {
      e[i] = std::exp((static_cast<double>(logits[i]) - max_l) / temp);
      Z += e[i];
    }
  }
  if (top_p > 0.0 && top_p < 1.0 && Z > 0.0) {
    double cum = 0.0;
    float piv = logits[ord[0]];
    for (int r = 0; r < V; ++r) {
      int idx = ord[r];
      if (!keep[idx]) continue;
      cum += e[idx] / Z;
      piv = logits[idx];
      if (cum >= top_p) break;
    }
    Z = 0.0;
    for (int i = 0; i < V; ++i) {
      if (keep[i] && logits[i] >= piv) {
        Z += e[i];
      } else {
        e[i] = 0.0;
      }
    }
  }
  std::vector<double> p(V, 0.0);
  for (int i = 0; i < V; ++i) p[i] = (Z > 0.0) ? (e[i] / Z) : 0.0;
  return p;
}

// =============================================================================
// Baseline BF16 M=16 Tensor Core GEMM (matching strata_glimmer_dflash2.cuh!)
// =============================================================================
__device__ __forceinline__ void ref_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_ptr) : "memory");
}

__global__ __launch_bounds__(128, 4)
void k_ref_gemm_bf16_m16_n32(
    const float*    __restrict__ x_f32,
    const uint16_t* __restrict__ w_bf16,
    float*          __restrict__ y_out,
    int32_t M, int32_t N, int32_t K) {
  const int n_cta = static_cast<int>(blockIdx.x) * 32;
  const int m0    = static_cast<int>(blockIdx.y) * 16;
  if (n_cta >= N || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int grp = lane >> 2, t4 = lane & 3;

  alignas(16) __shared__ uint16_t s_w[2][32][64];
  alignas(16) __shared__ uint16_t s_x[16][72];

  const int n_ktiles  = K >> 6;
  const int w_r_local = tid >> 3;
  const int w_c_u4    = tid & 7;

  auto prefetch_w = [&](int stage, int kt) {
    const int k_off = (kt << 6) + (w_c_u4 << 3);
    #pragma unroll
    for (int ro = 0; ro < 32; ro += 16) {
      const int r_loc = ro + w_r_local;
      const int rg    = min(n_cta + r_loc, N - 1);
      ref_cp_async_16(&s_w[stage][r_loc][(w_c_u4 ^ (r_loc & 7)) << 3],
                      w_bf16 + static_cast<size_t>(rg) * K + k_off);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  if (n_ktiles > 0) prefetch_w(0, 0);

  for (int kt = 0; kt < n_ktiles; ++kt) {
    const int stage = kt & 1, next = stage ^ 1;
    const int xm = w_r_local, xc = w_c_u4 << 3;
    if (xm < rem_m) {
      const float4* xp = reinterpret_cast<const float4*>(
          x_f32 + static_cast<size_t>(m0 + xm) * K + (kt << 6) + xc);
      const float4 f0 = __ldg(xp + 0);
      const float4 f1 = __ldg(xp + 1);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
      *reinterpret_cast<uint4*>(&s_x[xm][xc]) = make_uint4(
          *reinterpret_cast<const uint32_t*>(&b0),
          *reinterpret_cast<const uint32_t*>(&b1),
          *reinterpret_cast<const uint32_t*>(&b2),
          *reinterpret_cast<const uint32_t*>(&b3));
    } else {
      *reinterpret_cast<uint4*>(&s_x[xm][xc]) = make_uint4(0u, 0u, 0u, 0u);
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    if (kt + 1 < n_ktiles) prefetch_w(next, kt + 1);

    const int ra0 = grp, ra8 = grp + 8;
    const int rb  = wid * 8 + grp;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff + 8]);
      const int c0 = (ks << 1), c1 = c0 | 1;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[stage][rb][((c0 ^ (rb & 7)) << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[stage][rb][((c1 ^ (rb & 7)) << 3) + (t4 << 1)]);
      glimmer_okc::okc_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
    if (kt + 1 < n_ktiles) __syncthreads();
  }

  const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
  const int n_col = n_cta + wid * 8 + (t4 << 1);
  if (n_col + 1 < N) {
    if (gm0 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) = make_float2(acc0, acc1);
    if (gm8 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) = make_float2(acc2, acc3);
  }
}

__global__ __launch_bounds__(128, 4)
void k_ref_gemm_bf16_m16_n8_sk4(
    const float*    __restrict__ x_f32,
    const uint16_t* __restrict__ w_bf16,
    float*          __restrict__ y_out,
    int32_t M, int32_t N, int32_t K) {
  const int n0 = static_cast<int>(blockIdx.x) * 8;
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  if (n0 >= N || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int grp = lane >> 2, t4 = lane & 3;

  alignas(16) __shared__ uint16_t s_x[4][16][72];
  alignas(16) __shared__ float    s_red[4][32][4];

  const int rg = min(n0 + grp, N - 1);
  const uint16_t* rw = w_bf16 + static_cast<size_t>(rg) * K;
  const int n_ktiles = K >> 6;
  const int ra0 = grp, ra8 = grp + 8;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int kt = wid; kt < n_ktiles; kt += 4) {
    const int k_base = kt << 6;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int xm = pass * 4 + (lane >> 3);
      const int xc = (lane & 7) << 3;
      if (xm < rem_m) {
        const float4* xp = reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + xm) * K + k_base + xc);
        const float4 f0 = __ldg(xp + 0);
        const float4 f1 = __ldg(xp + 1);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
        *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
      } else {
        *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncwarp();
    // 4 k16 steps: each lane reads 2 uint16 at (ks*16 + 2*t4) and (ks*16 + 8 + 2*t4)
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra8][xoff + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(rw + k_base + xoff);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(rw + k_base + xoff + 8);
      glimmer_okc::okc_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
  }

  s_red[wid][lane][0] = acc0;
  s_red[wid][lane][1] = acc1;
  s_red[wid][lane][2] = acc2;
  s_red[wid][lane][3] = acc3;
  __syncthreads();
  if (wid == 0) {
    const float r0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
    const float r1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
    const float r2 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
    const float r3 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];
    const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
    const int n_col = n0 + (t4 << 1);
    if (n_col + 1 < N) {
      if (gm0 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) = make_float2(r0, r1);
      if (gm8 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) = make_float2(r2, r3);
    }
  }
}

__global__ __launch_bounds__(256)
void k_l2_readonly_flush(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = idx; i < n_u4; i += stride) {
    uint4 v = buf[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (idx == 0) *sink = acc;
}

static float bench_median_ms(int warmup, int iters, cudaStream_t stream,
                             const std::function<void()>& fn, float* out_min = nullptr) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<float> ts;
  ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(e0, stream));
    fn();
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ts.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(ts.begin(), ts.end());
  if (out_min) *out_min = ts.front();
  return ts[ts.size() / 2];
}

// =============================================================================
// TEST 1: Exact Sampled Copy Draft Verifier (50,000 trials, V=64, T=1.0)
// =============================================================================
static bool test_sampled_copy_draft(cudaStream_t stream) {
  std::printf("\n=== TEST 1: Exact Sampled Copy Draft Verifier (50,000 trials, V=64, T=1.0) ===\n");
  constexpr int V = 64;
  constexpr int K = 4;
  constexpr int TRIALS = 50000;
  constexpr int CHUNK  = 2500;  // Keeps GPU buffer < 3 MiB!

  std::mt19937_64 rng(20261219ULL);
  std::normal_distribution<float> nd(0.0f, 1.35f);
  std::uniform_real_distribution<float> ud(0.0f, 1.0f);

  // Realistic LLM-peaked Zipf+Gaussian V=64 target logits (T=1.0, ~25-40 active bins,
  // high non-trivial entropy while keeping 50,000-trial multinomial TV floor < 0.005!)
  std::vector<std::vector<float>> base_logits(K + 1, std::vector<float>(V));
  std::vector<std::vector<double>> target_p(K + 1);
  for (int k = 0; k <= K; ++k) {
    for (int v = 0; v < V; ++v) {
      int rank = (v + k * 7) % V;
      base_logits[k][v] = 4.2f - 2.15f * std::log1p(static_cast<float>(rank)) + nd(rng) * 0.45f;
    }
    target_p[k] = host_softmax(base_logits[k], 1.0);
  }

  // Pick a fixed deterministic copy draft (high-prob, medium-prob, low-prob, high-prob)
  std::vector<int32_t> h_draft_single(K);
  for (int k = 0; k < K; ++k) {
    int best = 0;
    for (int v = 1; v < V; ++v) if (base_logits[k][v] > base_logits[k][best]) best = v;
    h_draft_single[k] = (k == 1) ? ((best + 5) % V) : best;
  }

  // Allocate chunk buffers
  float   *d_logits = nullptr, *d_unif = nullptr;
  int32_t *d_draft  = nullptr, *d_out  = nullptr, *d_nacc = nullptr, *d_bonus = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(CHUNK) * (K + 1) * V * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_draft,  static_cast<size_t>(CHUNK) * K * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_unif,   static_cast<size_t>(CHUNK) * (K + 1) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out,    static_cast<size_t>(CHUNK) * (K + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_nacc,   static_cast<size_t>(CHUNK) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bonus,  static_cast<size_t>(CHUNK) * sizeof(int32_t)));

  std::vector<float>   h_logits(static_cast<size_t>(CHUNK) * (K + 1) * V);
  std::vector<int32_t> h_draft(static_cast<size_t>(CHUNK) * K);
  for (int b = 0; b < CHUNK; ++b) {
    for (int k = 0; k <= K; ++k) {
      std::memcpy(&h_logits[(static_cast<size_t>(b) * (K + 1) + k) * V], base_logits[k].data(), V * sizeof(float));
    }
    std::memcpy(&h_draft[static_cast<size_t>(b) * K], h_draft_single.data(), K * sizeof(int32_t));
  }
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_draft,  h_draft.data(),  h_draft.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  std::vector<float>   h_unif(static_cast<size_t>(CHUNK) * (K + 1));
  std::vector<int32_t> h_out(static_cast<size_t>(CHUNK) * (K + 1));
  std::vector<int32_t> h_nacc(CHUNK);

  // Subtest 1a: Full vocab (top_k=0, top_p=1.0)
  std::vector<int64_t> counts_pos0(V, 0);
  std::vector<int64_t> counts_pos1_cond(V, 0);
  int64_t total_acc = 0, pos1_n = 0;

  for (int done = 0; done < TRIALS; done += CHUNK) {
    for (size_t i = 0; i < h_unif.size(); ++i) h_unif[i] = ud(rng);
    CUDA_CHECK(cudaMemcpyAsync(d_unif, h_unif.data(), h_unif.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(glimmer_okc::launch_verify_sampled_copy_draft(
        d_logits, d_draft, nullptr, K, V, 1.0f, 0, 1.0f,
        d_unif, d_out, d_nacc, d_bonus, CHUNK, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out.data(),  d_out,  h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_nacc.data(), d_nacc, h_nacc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int b = 0; b < CHUNK; ++b) {
      int32_t tok0 = h_out[static_cast<size_t>(b) * (K + 1) + 0];
      counts_pos0[tok0]++;
      total_acc += h_nacc[b];
      if (h_nacc[b] >= 1) {
        int32_t tok1 = h_out[static_cast<size_t>(b) * (K + 1) + 1];
        counts_pos1_cond[tok1]++;
        ++pos1_n;
      }
    }
  }

  ChiSqResult r0 = compute_chisq_tv(counts_pos0, target_p[0]);
  ChiSqResult r1 = compute_chisq_tv(counts_pos1_cond, target_p[1]);
  std::printf("  [1a Full V=64] pos0: chi2=%.2f (dof=%d) p=%.4f | TV=%.5f | max_diff=%.5f | mean_acc=%.4f\n",
              r0.chi2, r0.dof, r0.pval, r0.tv, r0.max_abs_diff, static_cast<double>(total_acc) / TRIALS);
  std::printf("  [1a Full V=64] pos1 (n=%lld): chi2=%.2f (dof=%d) p=%.4f | TV=%.5f\n",
              static_cast<long long>(pos1_n), r1.chi2, r1.dof, r1.pval, r1.tv);

  // Subtest 1b: top_k=16, top_p=0.90 + CUDA Graph capture test!
  std::vector<double> target_p0_kp = host_softmax(base_logits[0], 1.0, 16, 0.90);
  std::vector<int64_t> counts_kp(V, 0);

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t gexec = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  CUDA_CHECK(glimmer_okc::launch_verify_sampled_copy_draft(
      d_logits, d_draft, nullptr, K, V, 1.0f, 16, 0.90f,
      d_unif, d_out, d_nacc, d_bonus, CHUNK, stream));
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

  for (int done = 0; done < TRIALS; done += CHUNK) {
    for (size_t i = 0; i < h_unif.size(); ++i) h_unif[i] = ud(rng);
    CUDA_CHECK(cudaMemcpyAsync(d_unif, h_unif.data(), h_unif.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int b = 0; b < CHUNK; ++b) {
      counts_kp[h_out[static_cast<size_t>(b) * (K + 1) + 0]]++;
    }
  }
  CUDA_CHECK(cudaGraphExecDestroy(gexec));
  CUDA_CHECK(cudaGraphDestroy(graph));

  ChiSqResult rkp = compute_chisq_tv(counts_kp, target_p0_kp);
  std::printf("  [1b TopK=16+TopP=0.90 + CUDA-Graph] chi2=%.2f (dof=%d) p=%.4f | TV=%.5f\n",
              rkp.chi2, rkp.dof, rkp.pval, rkp.tv);

  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_draft));
  CUDA_CHECK(cudaFree(d_unif));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_nacc));
  CUDA_CHECK(cudaFree(d_bonus));

  bool pass = (r0.pval > 0.05 && r0.tv < 0.01 && rkp.pval > 0.05 && rkp.tv < 0.01);
  std::printf("  -> TEST 1 %s\n", pass ? "PASS" : "FAIL");
  return pass;
}

// =============================================================================
// TEST 2: Online Per-Depth Calibration + Exact Sampled Block Verification
// =============================================================================
static bool test_online_calib_and_block_verify(cudaStream_t stream) {
  std::printf("\n=== TEST 2: Online Per-Depth Calibration + Exact Sampled Block Verification ===\n");
  constexpr int V   = 64;
  constexpr int K   = 15;
  constexpr int K_Q = 16;

  std::mt19937_64 rng(998244353ULL);
  std::normal_distribution<float> nd(0.0f, 1.4f);
  std::uniform_real_distribution<float> ud(0.0f, 1.0f);

  // Build K=15 target distributions where:
  //   depths 0..4:  draft scores = 2.0 * target_logits (OVERCONFIDENT -> tau should RISE > 1.25!)
  //   depths 5..9:  draft scores = 1.0 * target_logits (CALIBRATED    -> tau stays ~ 1.0!)
  //   depths 10..14: draft scores = 0.45 * target_logits (TOO FLAT     -> tau should DROP < 0.78!)
  // Wait: to ensure depths 10..14 are reached frequently during online calibration,
  // give all depths high base peak logit + realistic tail so acceptance runs deep!
  std::vector<std::vector<float>> t_logits(K + 1, std::vector<float>(V));
  std::vector<int32_t> h_cids_1(K * K_Q);
  std::vector<float>   h_csc_1(K * K_Q);
  for (int d = 0; d <= K; ++d) {
    for (int v = 0; v < V; ++v) t_logits[d][v] = -3.5f + nd(rng) * 0.35f;
    // Realistic DFlash-2 acceptance profile (~0.88 per-step overlap) so all depths 0..14 are observed!
    t_logits[d][0] = 3.8f;
    t_logits[d][1] = 2.5f;
    t_logits[d][2] = 1.7f;
    t_logits[d][3] = 1.0f;
    t_logits[d][4] = 0.3f;
    if (d < K) {
      std::vector<int> ord(V);
      for (int v = 0; v < V; ++v) ord[v] = v;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return t_logits[d][a] > t_logits[d][b]; });
      float miscalib = (d < 5) ? 2.2f : ((d < 10) ? 1.0f : 0.45f);
      for (int c = 0; c < K_Q; ++c) {
        h_cids_1[d * K_Q + c] = ord[c];
        h_csc_1[d * K_Q + c]  = t_logits[d][ord[c]] * miscalib;
      }
    }
  }

  glimmer_okc::GlimmerProposalCalib calib;
  CUDA_CHECK(calib.allocate(stream));
  calib.view.lr          = 0.35f;
  calib.view.min_samples = 8.0f;

  constexpr int B_CAL = 64;
  float   *d_logits = nullptr, *d_csc = nullptr, *d_q = nullptr, *d_ud = nullptr, *d_uv = nullptr;
  float   *d_ea = nullptr, *d_oa = nullptr, *d_gr = nullptr;
  uint8_t *d_val = nullptr;
  int32_t *d_cids = nullptr, *d_draft = nullptr, *d_out = nullptr, *d_nacc = nullptr, *d_bonus = nullptr;

  CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(B_CAL) * (K + 1) * V * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cids,   static_cast<size_t>(B_CAL) * K * K_Q * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_csc,    static_cast<size_t>(B_CAL) * K * K_Q * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_q,      static_cast<size_t>(B_CAL) * K * K_Q * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ud,     static_cast<size_t>(B_CAL) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_uv,     static_cast<size_t>(B_CAL) * (K + 1) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_draft,  static_cast<size_t>(B_CAL) * K * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out,    static_cast<size_t>(B_CAL) * (K + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_nacc,   static_cast<size_t>(B_CAL) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bonus,  static_cast<size_t>(B_CAL) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ea,     static_cast<size_t>(B_CAL) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_oa,     static_cast<size_t>(B_CAL) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gr,     static_cast<size_t>(B_CAL) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_val,    static_cast<size_t>(B_CAL) * K * sizeof(uint8_t)));

  std::vector<float>   h_logits(static_cast<size_t>(B_CAL) * (K + 1) * V);
  std::vector<int32_t> h_cids(static_cast<size_t>(B_CAL) * K * K_Q);
  std::vector<float>   h_csc(static_cast<size_t>(B_CAL) * K * K_Q);
  for (int b = 0; b < B_CAL; ++b) {
    for (int d = 0; d <= K; ++d) {
      std::memcpy(&h_logits[(static_cast<size_t>(b) * (K + 1) + d) * V], t_logits[d].data(), V * sizeof(float));
    }
    std::memcpy(&h_cids[static_cast<size_t>(b) * K * K_Q], h_cids_1.data(), K * K_Q * sizeof(int32_t));
    std::memcpy(&h_csc[static_cast<size_t>(b) * K * K_Q],  h_csc_1.data(),  K * K_Q * sizeof(float));
  }
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cids,   h_cids.data(),   h_cids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc,    h_csc.data(),    h_csc.size() * sizeof(float),    cudaMemcpyHostToDevice));

  std::vector<float> h_ud(static_cast<size_t>(B_CAL) * K);
  std::vector<float> h_uv(static_cast<size_t>(B_CAL) * (K + 1));
  std::vector<int32_t> h_nacc(B_CAL);

  double acc_early = 0.0, acc_late = 0.0;
  constexpr int CAL_STEPS = 80;
  glimmer_okc::GlimmerProposalCalibView null_cv{};

  for (int step = 0; step < CAL_STEPS; ++step) {
    for (auto& x : h_ud) x = ud(rng);
    for (auto& x : h_uv) x = ud(rng);
    CUDA_CHECK(cudaMemcpyAsync(d_ud, h_ud.data(), h_ud.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_uv, h_uv.data(), h_uv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    glimmer_okc::k_sample_calibrated_dflash_proposal<<<dim3(B_CAL, K), 32, 0, stream>>>(
        d_cids, d_csc, calib.view.d_tau_depth, d_ud, K, K_Q, 1.0f, d_draft, d_q);
    glimmer_okc::k_verify_sampled_dflash_block<<<B_CAL, 256, 0, stream>>>(
        d_logits, d_draft, d_cids, d_q, K, K_Q, V, 1.0f, 0, 1.0f,
        d_uv, 1, d_out, d_nacc, d_bonus, null_cv, d_ea, d_oa, d_gr, d_val);
    glimmer_okc::k_update_proposal_calib<<<K, 32, 0, stream>>>(
        calib.view, d_ea, d_oa, d_gr, d_val, B_CAL, K);

    if (step < 5 || step >= CAL_STEPS - 5) {
      CUDA_CHECK(cudaMemcpyAsync(h_nacc.data(), d_nacc, B_CAL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      double s = 0.0;
      for (int32_t a : h_nacc) s += static_cast<double>(a);
      if (step < 5) acc_early += s / (B_CAL * 5.0);
      else          acc_late  += s / (B_CAL * 5.0);
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> h_tau(K), h_ema_e(K), h_ema_o(K);
  CUDA_CHECK(cudaMemcpy(h_tau.data(),   calib.view.d_tau_depth,   K * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_ema_e.data(), calib.view.d_ema_exp_acc, K * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_ema_o.data(), calib.view.d_ema_obs_acc, K * sizeof(float), cudaMemcpyDeviceToHost));

  std::printf("  [2a Calib] d_tau_depth[0..4]   (overconf -> UP):   [%.3f, %.3f, %.3f, %.3f, %.3f]\n",
              h_tau[0], h_tau[1], h_tau[2], h_tau[3], h_tau[4]);
  std::printf("  [2a Calib] d_tau_depth[5..9]   (calib    -> ~1):   [%.3f, %.3f, %.3f, %.3f, %.3f]\n",
              h_tau[5], h_tau[6], h_tau[7], h_tau[8], h_tau[9]);
  std::printf("  [2a Calib] d_tau_depth[10..14] (too flat -> DOWN): [%.3f, %.3f, %.3f, %.3f, %.3f]\n",
              h_tau[10], h_tau[11], h_tau[12], h_tau[13], h_tau[14]);
  std::printf("  [2a Calib] Mean accepted length: before=%.3f -> after=%.3f (+%.1f%%)\n",
              acc_early, acc_late, 100.0 * (acc_late - acc_early) / std::max(acc_early, 1e-6));

  bool calib_ok = true;
  for (int d = 0; d < 5; ++d)  if (!(h_tau[d] > 1.25f && h_tau[d] <= 1.651f)) calib_ok = false;
  for (int d = 5; d < 10; ++d) if (!(h_tau[d] >= 0.80f && h_tau[d] <= 1.20f)) calib_ok = false;
  for (int d = 10; d < 15; ++d) if (!(h_tau[d] >= 0.549f && h_tau[d] < 0.82f)) calib_ok = false;
  if (!(acc_late > acc_early)) calib_ok = false;

  // Subtest 2b: 50,000 Monte Carlo trials verifying EXACT target distribution under
  // Block Verification (Alg 2) with active calibrated d_tau_depth!
  constexpr int MC_K      = 4;
  constexpr int MC_TRIALS = 50000;
  constexpr int MC_CHUNK  = 2000;
  std::vector<std::vector<float>> mc_logits(MC_K + 1, std::vector<float>(V));
  std::vector<std::vector<double>> mc_p(MC_K + 1);
  std::vector<int32_t> mc_cids_1(MC_K * K_Q);
  std::vector<float>   mc_csc_1(MC_K * K_Q);
  for (int d = 0; d <= MC_K; ++d) {
    for (int v = 0; v < V; ++v) {
      int rank = (v + d * 5) % V;
      mc_logits[d][v] = 4.0f - 2.1f * std::log1p(static_cast<float>(rank)) + nd(rng) * 0.4f;
    }
    mc_p[d] = host_softmax(mc_logits[d], 1.0);
    if (d < MC_K) {
      std::vector<int> ord(V);
      for (int v = 0; v < V; ++v) ord[v] = v;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return mc_logits[d][a] > mc_logits[d][b]; });
      for (int c = 0; c < K_Q; ++c) {
        mc_cids_1[d * K_Q + c] = ord[c];
        // Intentionally perturbed draft scores so residual resampling is heavily exercised!
        mc_csc_1[d * K_Q + c]  = mc_logits[d][ord[c]] * 0.8f + ((c & 1) ? 0.35f : -0.25f);
      }
    }
  }

  float   *dm_l = nullptr, *dm_sc = nullptr, *dm_q = nullptr, *dm_ud = nullptr, *dm_uv = nullptr;
  int32_t *dm_ci = nullptr, *dm_dr = nullptr, *dm_out = nullptr, *dm_na = nullptr, *dm_bn = nullptr;
  CUDA_CHECK(cudaMalloc(&dm_l,   static_cast<size_t>(MC_CHUNK) * (MC_K + 1) * V * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dm_ci,  static_cast<size_t>(MC_CHUNK) * MC_K * K_Q * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&dm_sc,  static_cast<size_t>(MC_CHUNK) * MC_K * K_Q * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dm_q,   static_cast<size_t>(MC_CHUNK) * MC_K * K_Q * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dm_ud,  static_cast<size_t>(MC_CHUNK) * MC_K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dm_uv,  static_cast<size_t>(MC_CHUNK) * (MC_K + 1) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dm_dr,  static_cast<size_t>(MC_CHUNK) * MC_K * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&dm_out, static_cast<size_t>(MC_CHUNK) * (MC_K + 1) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&dm_na,  static_cast<size_t>(MC_CHUNK) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&dm_bn,  static_cast<size_t>(MC_CHUNK) * sizeof(int32_t)));

  std::vector<float>   hm_l(static_cast<size_t>(MC_CHUNK) * (MC_K + 1) * V);
  std::vector<int32_t> hm_ci(static_cast<size_t>(MC_CHUNK) * MC_K * K_Q);
  std::vector<float>   hm_sc(static_cast<size_t>(MC_CHUNK) * MC_K * K_Q);
  for (int b = 0; b < MC_CHUNK; ++b) {
    for (int d = 0; d <= MC_K; ++d) {
      std::memcpy(&hm_l[(static_cast<size_t>(b) * (MC_K + 1) + d) * V], mc_logits[d].data(), V * sizeof(float));
    }
    std::memcpy(&hm_ci[static_cast<size_t>(b) * MC_K * K_Q], mc_cids_1.data(), MC_K * K_Q * sizeof(int32_t));
    std::memcpy(&hm_sc[static_cast<size_t>(b) * MC_K * K_Q], mc_csc_1.data(),  MC_K * K_Q * sizeof(float));
  }
  CUDA_CHECK(cudaMemcpy(dm_l,  hm_l.data(),  hm_l.size() * sizeof(float),    cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dm_ci, hm_ci.data(), hm_ci.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dm_sc, hm_sc.data(), hm_sc.size() * sizeof(float),   cudaMemcpyHostToDevice));

  std::vector<float>   hm_ud(static_cast<size_t>(MC_CHUNK) * MC_K);
  std::vector<float>   hm_uv(static_cast<size_t>(MC_CHUNK) * (MC_K + 1));
  std::vector<int32_t> hm_out(static_cast<size_t>(MC_CHUNK) * (MC_K + 1));
  std::vector<int32_t> hm_na(MC_CHUNK);
  std::vector<int64_t> cnt_bv0(V, 0), cnt_bv1(V, 0);
  int64_t bv_acc = 0, tw_acc = 0, n_bv1 = 0;

  for (int done = 0; done < MC_TRIALS; done += MC_CHUNK) {
    for (auto& x : hm_ud) x = ud(rng);
    for (auto& x : hm_uv) x = ud(rng);
    CUDA_CHECK(cudaMemcpyAsync(dm_ud, hm_ud.data(), hm_ud.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dm_uv, hm_uv.data(), hm_uv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    // Sample using LIVE calibrated d_tau_depth!
    glimmer_okc::k_sample_calibrated_dflash_proposal<<<dim3(MC_CHUNK, MC_K), 32, 0, stream>>>(
        dm_ci, dm_sc, calib.view.d_tau_depth, dm_ud, MC_K, K_Q, 1.0f, dm_dr, dm_q);
    // Block Verify (Alg 2)
    glimmer_okc::k_verify_sampled_dflash_block<<<MC_CHUNK, 256, 0, stream>>>(
        dm_l, dm_dr, dm_ci, dm_q, MC_K, K_Q, V, 1.0f, 0, 1.0f,
        dm_uv, 1, dm_out, dm_na, dm_bn, null_cv, nullptr, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(hm_out.data(), dm_out, hm_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hm_na.data(),  dm_na,  hm_na.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int b = 0; b < MC_CHUNK; ++b) {
      cnt_bv0[hm_out[static_cast<size_t>(b) * (MC_K + 1) + 0]]++;
      bv_acc += hm_na[b];
      if (hm_na[b] >= 1) {
        cnt_bv1[hm_out[static_cast<size_t>(b) * (MC_K + 1) + 1]]++;
        ++n_bv1;
      }
    }
    // Also measure token-wise acceptance length on the exact same draws
    glimmer_okc::k_verify_sampled_dflash_block<<<MC_CHUNK, 256, 0, stream>>>(
        dm_l, dm_dr, dm_ci, dm_q, MC_K, K_Q, V, 1.0f, 0, 1.0f,
        dm_uv, 0, dm_out, dm_na, dm_bn, null_cv, nullptr, nullptr, nullptr, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(hm_na.data(), dm_na, hm_na.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int b = 0; b < MC_CHUNK; ++b) tw_acc += hm_na[b];
  }

  ChiSqResult r_bv0 = compute_chisq_tv(cnt_bv0, mc_p[0]);
  ChiSqResult r_bv1 = compute_chisq_tv(cnt_bv1, mc_p[1]);
  double mean_bv = static_cast<double>(bv_acc) / MC_TRIALS;
  double mean_tw = static_cast<double>(tw_acc) / MC_TRIALS;
  std::printf("  [2b BlockVerify Exactness] pos0: chi2=%.2f (dof=%d) p=%.4f | TV=%.5f\n",
              r_bv0.chi2, r_bv0.dof, r_bv0.pval, r_bv0.tv);
  std::printf("  [2b BlockVerify Exactness] pos1 (n=%lld): chi2=%.2f (dof=%d) p=%.4f | TV=%.5f\n",
              static_cast<long long>(n_bv1), r_bv1.chi2, r_bv1.dof, r_bv1.pval, r_bv1.tv);
  std::printf("  [2b BlockVerify Gain]      mean_acc: BlockVerify=%.4f vs TokenWise=%.4f (+%.2f%%)\n",
              mean_bv, mean_tw, 100.0 * (mean_bv - mean_tw) / std::max(mean_tw, 1e-6));

  calib.free_buffers();
  CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_cids)); CUDA_CHECK(cudaFree(d_csc));
  CUDA_CHECK(cudaFree(d_q));      CUDA_CHECK(cudaFree(d_ud));   CUDA_CHECK(cudaFree(d_uv));
  CUDA_CHECK(cudaFree(d_draft));  CUDA_CHECK(cudaFree(d_out));  CUDA_CHECK(cudaFree(d_nacc));
  CUDA_CHECK(cudaFree(d_bonus));  CUDA_CHECK(cudaFree(d_ea));   CUDA_CHECK(cudaFree(d_oa));
  CUDA_CHECK(cudaFree(d_gr));     CUDA_CHECK(cudaFree(d_val));
  CUDA_CHECK(cudaFree(dm_l));     CUDA_CHECK(cudaFree(dm_ci));  CUDA_CHECK(cudaFree(dm_sc));
  CUDA_CHECK(cudaFree(dm_q));     CUDA_CHECK(cudaFree(dm_ud));  CUDA_CHECK(cudaFree(dm_uv));
  CUDA_CHECK(cudaFree(dm_dr));    CUDA_CHECK(cudaFree(dm_out)); CUDA_CHECK(cudaFree(dm_na));
  CUDA_CHECK(cudaFree(dm_bn));

  bool pass = calib_ok && (r_bv0.pval > 0.05 && r_bv0.tv < 0.01) && (r_bv1.pval > 0.05) && (mean_bv >= mean_tw);
  std::printf("  -> TEST 2 %s\n", pass ? "PASS" : "FAIL");
  return pass;
}

// =============================================================================
// TEST 3: M=16 Token-Tree Builder & Verifiers (Golden Greedy + ZE + MZE)
// =============================================================================
#pragma pack(push, 1)
struct GoldenHdr {
  char     magic[8];
  uint32_t version;
  uint32_t flags;
  int32_t  hidden_size;
  int32_t  vocab_size;
  int32_t  num_layers;
  int32_t  n_prompt_tokens;
  int32_t  n_checkpoints;
  int32_t  top_k_logits;
  int32_t  dflash_k;
  int32_t  dflash_anchor_tok;
  int32_t  dflash_selector_topk;
  float    w4a4_static_cos;
  float    w4a4_dynamic_cos;
  uint32_t reserved0;
};
#pragma pack(pop)

// Deterministic Markov target logits for tree coupling tests:
// logit_v(i) depends on (depth, prev_tok) so ancestor paths matter!
static void fill_markov_logits(
    int32_t depth, int32_t prev_tok, int V, float* out_logits) {
  for (int i = 0; i < V; ++i) {
    uint64_t h = glimmer_okc::stateless_hash64(0x13579BDF2468ACE0ULL, depth * 1009 + prev_tok * 37, i);
    double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    // Smooth Zipf-like logits with prev_tok-dependent peak shift
    int shift = (prev_tok + depth * 3) % V;
    int dist  = (i - shift + V) % V;
    float base = (dist == 0) ? 2.8f : ((dist == 1) ? 2.5f : ((dist == 2) ? 2.1f : ((dist == 3) ? 1.6f : 0.0f)));
    out_logits[i] = base + static_cast<float>(u - 0.5) * 0.8f;
  }
}

static bool test_tree16_greedy_ze_mze(cudaStream_t stream) {
  std::printf("\n=== TEST 3: M=16 DFlash-2 Token Tree (Golden Greedy + ZE 0.0 KL + MZE Hyperdrive) ===\n");
  constexpr int DK = 15;
  constexpr int SK = 16;

  // --- 3a: Load REAL Phase 0 golden p1=[0.996, 1.0, 0.5039, 0.9952, ...] ---
  int32_t anchor = 328;
  std::vector<float>   g_p1(DK);
  std::vector<int32_t> g_top16_ids(DK * SK);
  std::vector<float>   g_top16_vals(DK * SK);
  std::vector<float>   g_q(DK * SK);

  const std::string model_dir =
      std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR"))
                                     : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4");
  const std::string gpath_str = model_dir + "/glimmer_golden.bin";
  const char* gpath = gpath_str.c_str();
  std::FILE* gf = std::fopen(gpath, "rb");
  if (!gf) {
    std::fprintf(stderr, "FAIL: cannot open %s\n", gpath);
    return false;
  }
  GoldenHdr gh{};
  bool ok_rd = (std::fread(&gh, sizeof(gh), 1, gf) == 1);
  const long df_off = 64L + gh.n_prompt_tokens * 4L + gh.n_checkpoints * 8L +
                      static_cast<long>(gh.n_checkpoints) * gh.hidden_size * 4L +
                      gh.top_k_logits * 8L + static_cast<long>(gh.vocab_size) * 4L;
  std::fseek(gf, df_off, SEEK_SET);
  std::vector<int32_t> g_raw(DK), g_sel(DK);
  ok_rd = ok_rd && (std::fread(g_raw.data(),        4, DK,      gf) == DK);
  ok_rd = ok_rd && (std::fread(g_sel.data(),        4, DK,      gf) == DK);
  ok_rd = ok_rd && (std::fread(g_p1.data(),         4, DK,      gf) == DK);
  ok_rd = ok_rd && (std::fread(g_top16_ids.data(),  4, DK * SK, gf) == DK * SK);
  ok_rd = ok_rd && (std::fread(g_top16_vals.data(), 4, DK * SK, gf) == DK * SK);
  std::fclose(gf);
  if (!ok_rd) {
    std::fprintf(stderr, "FAIL: short read on golden file\n");
    return false;
  }
  anchor = gh.dflash_anchor_tok;

  // Convert top16_vals to exact normalized probabilities q[15, 16]
  for (int k = 0; k < DK; ++k) {
    float mx = g_top16_vals[k * SK];
    for (int c = 1; c < SK; ++c) mx = std::max(mx, g_top16_vals[k * SK + c]);
    double z = 0.0;
    for (int c = 0; c < SK; ++c) z += std::exp(static_cast<double>(g_top16_vals[k * SK + c] - mx));
    for (int c = 0; c < SK; ++c) {
      g_q[k * SK + c] = static_cast<float>(std::exp(static_cast<double>(g_top16_vals[k * SK + c] - mx)) / z);
    }
  }

  glimmer_okc::GlimmerDFlashTree16 tree;
  CUDA_CHECK(tree.allocate(1));
  int32_t *d_cids = nullptr, *d_targ = nullptr;
  float   *d_q    = nullptr, *d_p1   = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cids, DK * SK * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_q,    DK * SK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_p1,   DK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_targ, 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMemcpy(d_cids, g_top16_ids.data(), DK * SK * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q,    g_q.data(),         DK * SK * sizeof(float),   cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_p1,   g_p1.data(),        DK * sizeof(float),        cudaMemcpyHostToDevice));

  // Subtest 3a-i: Linear chain fallback when all p1 >= branch_thresh (e.g. thresh=0.40)
  glimmer_okc::k_build_dflash_tree16<<<1, 32, 0, stream>>>(
      nullptr, anchor, d_cids, d_q, d_p1, DK, SK,
      static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
      0.40f, 0.85f, 4, nullptr, 0ULL, nullptr, 0, 1.0f, tree.view);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  int32_t  h_par[16], h_dep[16], h_tok[16], h_acc_idx[16], h_out[16], h_nacc = 0, h_bonus = 0;
  uint16_t h_mask[16];
  CUDA_CHECK(cudaMemcpy(h_par,  tree.view.d_tree_parent, 16 * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_dep,  tree.view.d_tree_depth,  16 * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_mask, tree.view.d_tree_mask,   16 * 2, cudaMemcpyDeviceToHost));
  bool chain_ok = true;
  for (int i = 0; i < 16; ++i) {
    if (h_par[i] != i - 1 || h_dep[i] != i || h_mask[i] != static_cast<uint16_t>((1u << (i + 1)) - 1u)) {
      chain_ok = false;
    }
  }
  std::printf("  [3a-i  Golden Linear Fallback (thresh=0.40)] exact 16-node chain: %s\n", chain_ok ? "OK" : "FAIL");

  // Subtest 3a-ii: Confidence-branched tree on REAL Phase 0 golden p1 (thresh=0.70)!
  // At pos=2, p1=0.5039 < 0.70 with top-1=3668, top-2=1087, top-3=2991!
  glimmer_okc::k_build_dflash_tree16<<<1, 32, 0, stream>>>(
      nullptr, anchor, d_cids, d_q, d_p1, DK, SK,
      static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
      0.70f, 0.85f, 4, nullptr, 0ULL, nullptr, 0, 1.0f, tree.view);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(h_tok,  tree.view.d_tree_tokens, 16 * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_par,  tree.view.d_tree_parent, 16 * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_dep,  tree.view.d_tree_depth,  16 * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_mask, tree.view.d_tree_mask,   16 * 2, cudaMemcpyDeviceToHost));

  // Verify mask invariants & inspect branch at pos=2 (depth=3, parent=2)
  bool mask_ok = (h_par[0] == -1 && h_dep[0] == 0 && h_mask[0] == 1u);
  int branch2_node = -1, branch2_max_depth = 0;
  int pos2_children = 0;
  for (int i = 1; i < 16; ++i) {
    if (h_par[i] < 0 || h_par[i] >= i) mask_ok = false;
    if (h_dep[i] != h_dep[h_par[i]] + 1) mask_ok = false;
    uint16_t exp_m = static_cast<uint16_t>(h_mask[h_par[i]] | static_cast<uint16_t>(1u << i));
    if (h_mask[i] != exp_m) mask_ok = false;
    if (h_dep[i] == 3 && h_par[i] == 2) {
      ++pos2_children;
      if (h_tok[i] == g_top16_ids[2 * SK + 1]) branch2_node = i;
    }
  }
  // Find deepest node in branch2_node's subtree
  int deepest_b2_node = branch2_node;
  if (branch2_node >= 0) {
    for (int i = 0; i < 16; ++i) {
      if ((h_mask[i] >> branch2_node) & 1u) {
        if (h_dep[i] > branch2_max_depth) {
          branch2_max_depth = h_dep[i];
          deepest_b2_node   = i;
        }
      }
    }
  }

  // Construct target argmax where top-1 FAILS at pos=2 (target chooses cand[2,1]=1087 instead of 3668!)
  // and follows branch 2 all the way to deepest_b2_node + bonus token 7777!
  std::vector<int32_t> h_targ(16, 99999);
  std::vector<int32_t> b2_path;
  for (int cur = deepest_b2_node; cur >= 0; cur = h_par[cur]) b2_path.push_back(cur);
  std::reverse(b2_path.begin(), b2_path.end());
  for (size_t i = 0; i + 1 < b2_path.size(); ++i) {
    h_targ[b2_path[i]] = h_tok[b2_path[i + 1]];
  }
  h_targ[deepest_b2_node] = 7777;  // bonus token!

  CUDA_CHECK(cudaMemcpy(d_targ, h_targ.data(), 16 * 4, cudaMemcpyHostToDevice));
  glimmer_okc::k_verify_greedy_tree16<<<1, 32, 0, stream>>>(tree.view, d_targ);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(h_out,     tree.view.d_out_toks,              16 * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_acc_idx, tree.view.d_accepted_tree_indices, 16 * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_nacc,   tree.view.d_n_accepted,            4,      cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_bonus,  tree.view.d_bonus_tok,             4,      cudaMemcpyDeviceToHost));

  bool greedy_b2_ok = mask_ok && (pos2_children >= 2) && (branch2_node >= 0) &&
                      (h_nacc == branch2_max_depth) && (h_nacc >= 5) && (h_bonus == 7777);
  for (int i = 0; i <= h_nacc && greedy_b2_ok; ++i) {
    if (h_acc_idx[i] != b2_path[i]) greedy_b2_ok = false;
  }
  std::printf("  [3a-ii Golden Branched Tree (p1[2]=%.4f)] pos2_siblings=%d | b2_node=%d (tok=%d) | accepted=%d tokens (+bonus=%d) vs linear=2 | mask_ok=%d\n",
              g_p1[2], pos2_children, branch2_node, g_top16_ids[2 * SK + 1], h_nacc, h_bonus, (int)mask_ok);

  tree.free_buffers();
  CUDA_CHECK(cudaFree(d_cids));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_p1));
  CUDA_CHECK(cudaFree(d_targ));

  // --- 3b: Zero Entropy Speculation (ZE) Token-for-Token Coupling + Chi-Square Exactness ---
  constexpr int V = 64;
  constexpr int ZE_COUPLE_SEEDS = 1000;
  glimmer_okc::GlimmerDFlashTree16 ztree;
  CUDA_CHECK(ztree.allocate(1));
  int32_t *dz_cids = nullptr;
  float   *dz_q    = nullptr, *dz_tlog = nullptr;
  CUDA_CHECK(cudaMalloc(&dz_cids, DK * SK * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&dz_q,    DK * SK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dz_tlog, 16 * V * sizeof(float)));

  // Build imperfect draft candidates for Markov process (at pos k, predict from most likely path)
  std::vector<int32_t> z_cids(DK * SK);
  std::vector<float>   z_q(DK * SK);
  std::vector<float>   tmp_l(V);
  int32_t draft_prev = 7;
  for (int k = 0; k < DK; ++k) {
    fill_markov_logits(k, draft_prev, V, tmp_l.data());
    auto p = host_softmax(tmp_l, 1.0);
    std::vector<int> ord(V);
    for (int v = 0; v < V; ++v) ord[v] = v;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return p[a] > p[b]; });
    double s = 0.0;
    for (int c = 0; c < SK; ++c) s += p[ord[c]];
    for (int c = 0; c < SK; ++c) {
      z_cids[k * SK + c] = ord[c];
      z_q[k * SK + c]    = static_cast<float>(p[ord[c]] / s);
    }
    draft_prev = ord[0];
  }
  CUDA_CHECK(cudaMemcpy(dz_cids, z_cids.data(), DK * SK * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dz_q,    z_q.data(),    DK * SK * sizeof(float),   cudaMemcpyHostToDevice));

  int64_t ze_couple_total_toks = 0, ze_couple_mismatches = 0;
  int64_t ze_couple_acc_sum = 0;
  std::vector<float> h_tlog(16 * V);
  constexpr int32_t POS0 = 42;

  for (int s = 0; s < ZE_COUPLE_SEEDS; ++s) {
    const uint64_t seed = 0xCAFEBABE00000000ULL + static_cast<uint64_t>(s) * 1315423911ULL;
    // Build ZE tree using Phi_beta(q; u_t)
    glimmer_okc::k_build_dflash_tree16<<<1, 32, 0, stream>>>(
        nullptr, 7, dz_cids, dz_q, nullptr, DK, SK,
        static_cast<int32_t>(glimmer_okc::TreeBuildMode::ZERO_ENTROPY),
        1.01f, 1.0f, 4, nullptr, seed, nullptr, POS0, 1.0f, ztree.view);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_tok, ztree.view.d_tree_tokens, 16 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dep, ztree.view.d_tree_depth,  16 * 4, cudaMemcpyDeviceToHost));

    // Evaluate Markov target logits at every tree node v (depends on depth[v] & tok[v]!)
    for (int v = 0; v < 16; ++v) {
      fill_markov_logits(h_dep[v], h_tok[v], V, &h_tlog[v * V]);
    }
    CUDA_CHECK(cudaMemcpyAsync(dz_tlog, h_tlog.data(), 16 * V * sizeof(float), cudaMemcpyHostToDevice, stream));

    glimmer_okc::k_verify_ze_tree16<<<1, 512, 0, stream>>>(
        ztree.view, dz_tlog, V, 1.0f, 0, 1.0f, nullptr, seed, nullptr, POS0);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_out,   ztree.view.d_out_toks,   16 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_nacc, ztree.view.d_n_accepted, 4,      cudaMemcpyDeviceToHost));
    ze_couple_acc_sum += h_nacc;

    // Independently run sequential autoregressive fixed-randomness Gumbel-Max sampling on CPU!
    int32_t cur_tok = 7;
    for (int step = 0; step <= h_nacc; ++step) {
      fill_markov_logits(step, cur_tok, V, tmp_l.data());
      double best_g = -1.0e300;
      int32_t ref_tok = 0;
      for (int i = 0; i < V; ++i) {
        double g = static_cast<double>(tmp_l[i]) + glimmer_okc::gumbel_noise_f64(seed, POS0 + step, i);
        if (g > best_g) { best_g = g; ref_tok = i; }
      }
      ++ze_couple_total_toks;
      if (h_out[step] != ref_tok) ++ze_couple_mismatches;
      cur_tok = ref_tok;
    }
  }
  std::printf("  [3b-i  ZE Exact Coupling] 1,000 seeds (%lld emitted tokens): mismatches=%lld (%.2f%% exact) | mean_acc=%.3f\n",
              static_cast<long long>(ze_couple_total_toks), static_cast<long long>(ze_couple_mismatches),
              100.0 * (1.0 - static_cast<double>(ze_couple_mismatches) / ze_couple_total_toks),
              static_cast<double>(ze_couple_acc_sum) / ZE_COUPLE_SEEDS);

  // Subtest 3b-ii: ZE Chi-Square Exact Distribution across 50,000 random seeds + 3c MZE comparison!
  constexpr int ZE_MC_TRIALS = 50000;
  constexpr int ZE_MC_BATCH  = 1000;
  glimmer_okc::GlimmerDFlashTree16 btree_ze, btree_mze;
  CUDA_CHECK(btree_ze.allocate(ZE_MC_BATCH));
  CUDA_CHECK(btree_mze.allocate(ZE_MC_BATCH));

  // Realistic high-entropy T=1.0 target distribution (H ~ 2.4 bits, top-4 competitive,
  // all 64 bins active, multinomial TV floor ~0.0045 at 50k trials!)
  std::mt19937_64 rng3(777888999ULL);
  std::normal_distribution<float> nd3(0.0f, 0.35f);
  std::vector<float> h_stat_logits(V);
  for (int v = 0; v < V; ++v) {
    h_stat_logits[v] = 4.2f - 2.2f * std::log1p(static_cast<float>(v)) + nd3(rng3);
  }
  // Keep top-4 competitive (high entropy T=1.0 where MZE shines over ZE!)
  h_stat_logits[0] = 3.60f; h_stat_logits[1] = 3.15f; h_stat_logits[2] = 2.65f; h_stat_logits[3] = 2.15f;
  auto stat_p = host_softmax(h_stat_logits, 1.0);

  // Realistic imperfect DFlash-2 draft q (logit noise sigma=0.85 vs T=1.0 high-entropy target)
  std::vector<int32_t> stat_cids_1(DK * SK);
  std::vector<float>   stat_q_1(DK * SK);
  {
    std::normal_distribution<double> dnoise(0.0, 0.85);
    for (int k = 0; k < DK; ++k) {
      std::vector<float> dl(V);
      for (int v = 0; v < V; ++v) {
        dl[v] = h_stat_logits[v] + static_cast<float>(dnoise(rng3));
      }
      auto qfull = host_softmax(dl, 1.0);
      std::vector<int> ord(V);
      for (int v = 0; v < V; ++v) ord[v] = v;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return qfull[a] > qfull[b]; });
      double z = 0.0;
      for (int c = 0; c < SK; ++c) z += qfull[ord[c]];
      for (int c = 0; c < SK; ++c) {
        stat_cids_1[k * SK + c] = ord[c];
        stat_q_1[k * SK + c]    = static_cast<float>(qfull[ord[c]] / z);
      }
    }
  }

  int32_t *db_cids = nullptr;
  float   *db_q = nullptr, *db_tlog = nullptr;
  CUDA_CHECK(cudaMalloc(&db_cids, static_cast<size_t>(ZE_MC_BATCH) * DK * SK * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&db_q,    static_cast<size_t>(ZE_MC_BATCH) * DK * SK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db_tlog, static_cast<size_t>(ZE_MC_BATCH) * 16 * V * sizeof(float)));

  std::vector<int32_t> hb_cids(static_cast<size_t>(ZE_MC_BATCH) * DK * SK);
  std::vector<float>   hb_q(static_cast<size_t>(ZE_MC_BATCH) * DK * SK);
  std::vector<float>   hb_tlog(static_cast<size_t>(ZE_MC_BATCH) * 16 * V);
  for (int b = 0; b < ZE_MC_BATCH; ++b) {
    std::memcpy(&hb_cids[static_cast<size_t>(b) * DK * SK], stat_cids_1.data(), DK * SK * sizeof(int32_t));
    std::memcpy(&hb_q[static_cast<size_t>(b) * DK * SK],    stat_q_1.data(),    DK * SK * sizeof(float));
    for (int n = 0; n < 16; ++n) {
      std::memcpy(&hb_tlog[(static_cast<size_t>(b) * 16 + n) * V], h_stat_logits.data(), V * sizeof(float));
    }
  }
  CUDA_CHECK(cudaMemcpy(db_cids, hb_cids.data(), hb_cids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db_q,    hb_q.data(),    hb_q.size() * sizeof(float),      cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db_tlog, hb_tlog.data(), hb_tlog.size() * sizeof(float),   cudaMemcpyHostToDevice));

  std::vector<int64_t> ze_counts(V, 0);
  std::vector<int32_t> hb_out(static_cast<size_t>(ZE_MC_BATCH) * 16);
  std::vector<int32_t> hb_nacc(ZE_MC_BATCH);
  int64_t ze_acc_tot = 0, mze_acc_tot = 0;
  int64_t mze_checked_toks = 0, mze_violations = 0;
  int64_t mze_trials = 0;

  for (int done = 0; done < ZE_MC_TRIALS; done += ZE_MC_BATCH) {
    const uint64_t base_seed = 0x1020304050607080ULL + static_cast<uint64_t>(done);
    glimmer_okc::k_build_dflash_tree16<<<ZE_MC_BATCH, 32, 0, stream>>>(
        nullptr, 0, db_cids, db_q, nullptr, DK, SK,
        static_cast<int32_t>(glimmer_okc::TreeBuildMode::ZERO_ENTROPY),
        1.01f, 1.0f, 4, nullptr, base_seed, nullptr, 100, 1.0f, btree_ze.view);
    glimmer_okc::k_verify_ze_tree16<<<ZE_MC_BATCH, 512, 0, stream>>>(
        btree_ze.view, db_tlog, V, 1.0f, 0, 1.0f, nullptr, base_seed, nullptr, 100);
    CUDA_CHECK(cudaMemcpyAsync(hb_out.data(),  btree_ze.view.d_out_toks,   hb_out.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hb_nacc.data(), btree_ze.view.d_n_accepted, ZE_MC_BATCH * 4,   cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int b = 0; b < ZE_MC_BATCH; ++b) {
      ze_counts[hb_out[static_cast<size_t>(b) * 16 + 0]]++;
      ze_acc_tot += hb_nacc[b];
    }

    // Also run MZE on first 5,000 trials (same seeds!) to verify p(a) >= p(z) & higher mean acc!
    if (done < 5000) {
      glimmer_okc::k_build_dflash_tree16<<<ZE_MC_BATCH, 32, 0, stream>>>(
          nullptr, 0, db_cids, db_q, nullptr, DK, SK,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::MONOTONE_ZE),
          1.01f, 1.0f, 2, nullptr, base_seed, nullptr, 100, 1.0f, btree_mze.view);
      glimmer_okc::k_verify_mze_tree16<<<ZE_MC_BATCH, 512, 0, stream>>>(
          btree_mze.view, db_tlog, V, 1.0f, 0, 1.0f, nullptr, base_seed, nullptr, 100);
      CUDA_CHECK(cudaMemcpyAsync(hb_out.data(),  btree_mze.view.d_out_toks,   hb_out.size() * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(hb_nacc.data(), btree_mze.view.d_n_accepted, ZE_MC_BATCH * 4,   cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (int b = 0; b < ZE_MC_BATCH; ++b) {
        const uint64_t seed = base_seed + static_cast<uint64_t>(b);
        const int32_t nacc = hb_nacc[b];
        mze_acc_tot += nacc;
        ++mze_trials;
        for (int step = 0; step < nacc; ++step) {
          // Compute exact target draw z at abs_pos = 100 + step
          double best_g = -1.0e300;
          int32_t z_tok = 0;
          for (int i = 0; i < V; ++i) {
            double g = static_cast<double>(h_stat_logits[i]) + glimmer_okc::gumbel_noise_f64(seed, 100 + step, i);
            if (g > best_g) { best_g = g; z_tok = i; }
          }
          int32_t a_tok = hb_out[static_cast<size_t>(b) * 16 + step];
          ++mze_checked_toks;
          if (stat_p[a_tok] + 1.0e-12 < stat_p[z_tok]) ++mze_violations;
        }
      }
    }
  }

  ChiSqResult r_ze = compute_chisq_tv(ze_counts, stat_p);
  double ze_mean_acc  = static_cast<double>(ze_acc_tot) / ZE_MC_TRIALS;
  double mze_mean_acc = static_cast<double>(mze_acc_tot) / mze_trials;
  std::printf("  [3b-ii ZE Exactness (50k seeds)] chi2=%.2f (dof=%d) p=%.4f | TV=%.5f | mean_acc=%.3f\n",
              r_ze.chi2, r_ze.dof, r_ze.pval, r_ze.tv, ze_mean_acc);
  std::printf("  [3c    MZE Hyperdrive (5k seeds)] mean_acc=%.3f vs ZE=%.3f (%.2fx tok/step: %.3f vs %.3f) | p(a)>=p(z) checked=%lld violations=%lld\n",
              mze_mean_acc, ze_mean_acc, (mze_mean_acc + 1.0) / (ze_mean_acc + 1.0),
              mze_mean_acc + 1.0, ze_mean_acc + 1.0,
              static_cast<long long>(mze_checked_toks), static_cast<long long>(mze_violations));

  ztree.free_buffers();
  btree_ze.free_buffers();
  btree_mze.free_buffers();
  CUDA_CHECK(cudaFree(dz_cids)); CUDA_CHECK(cudaFree(dz_q)); CUDA_CHECK(cudaFree(dz_tlog));
  CUDA_CHECK(cudaFree(db_cids)); CUDA_CHECK(cudaFree(db_q)); CUDA_CHECK(cudaFree(db_tlog));

  bool pass = chain_ok && greedy_b2_ok &&
              (ze_couple_mismatches == 0) &&
              (r_ze.pval > 0.05 && r_ze.tv < 0.01) &&
              (mze_violations == 0) &&
              (mze_mean_acc > ze_mean_acc);
  std::printf("  -> TEST 3 %s\n", pass ? "PASS" : "FAIL");
  return pass;
}

// =============================================================================
// TEST 4: Lossless BF12 on REAL DFlash-2 attention_conv.kernel_projection.weight
// =============================================================================
static bool test_bf12_lossless_real_weights(cudaStream_t stream) {
  std::printf("\n=== TEST 4: Lossless BF12 on REAL DFlash-2 attention_conv.kernel_projection.weight [1664, 6656] ===\n");
  const std::string dflash_dir =
      std::getenv("NEUTR_DFLASH_DIR")
          ? std::string(std::getenv("NEUTR_DFLASH_DIR"))
          : (std::getenv("NEUTR_MODEL_DIR")
                 ? (std::string(std::getenv("NEUTR_MODEL_DIR")) + "-assistant")
                 : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4-assistant"));
  const std::string sf_path = dflash_dir + "/model.safetensors";
  glimmer::SafetensorsStore store;
  if (!store.open(sf_path, false)) {
    std::fprintf(stderr, "FAIL: cannot open %s\n", sf_path.c_str());
    return false;
  }
  const char* tname = "layers.0.attention_conv.kernel_projection.weight";
  const glimmer::StTensorView* tv = store.find(tname);
  if (!tv || tv->dtype != glimmer::StDType::BF16 || tv->shape.size() != 2) {
    std::fprintf(stderr, "FAIL: missing BF16 tensor %s\n", tname);
    return false;
  }
  const int N = static_cast<int>(tv->shape[0]);
  const int K = static_cast<int>(tv->shape[1]);
  const size_t numel = static_cast<size_t>(N) * K;
  const uint16_t* h_w_orig = reinterpret_cast<const uint16_t*>(tv->ptr);

  // 4a. Adversarial edge-case BF16 test (0.0, -0.0, denormals, MH<15, max normal, +/-Inf, multi-outlier)
  {
    constexpr int AN = 64, AK = 128;
    std::vector<uint16_t> adv(AN * AK, 0u);
    for (int i = 0; i < AN * AK; ++i) adv[i] = static_cast<uint16_t>((i * 257) & 0xFFFFu);
    // Row 0: all +0.0 and -0.0
    for (int j = 0; j < AK; ++j) adv[j] = (j & 1) ? 0x8000u : 0x0000u;
    // Row 1: denormals + Inf + huge normals mixed in one 64-block
    for (int j = 0; j < 64; ++j) adv[AK + j] = (j % 4 == 0) ? 0x7F80u : ((j % 4 == 1) ? 0xFF80u : static_cast<uint16_t>(j));
    glimmer_okc::GlimmerBf12Matrix bf12_adv;
    if (!glimmer_okc::pack_bf12_lossless(reinterpret_cast<const __nv_bfloat16*>(adv.data()), AN, AK, bf12_adv)) {
      std::fprintf(stderr, "FAIL: adversarial BF12 pack failed\n");
      return false;
    }
    __nv_bfloat16* d_adv_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_adv_out, adv.size() * sizeof(uint16_t)));
    CUDA_CHECK(glimmer_okc::launch_bf12_unpack_to_bf16(bf12_adv, d_adv_out, stream));
    std::vector<uint16_t> adv_rec(adv.size());
    CUDA_CHECK(cudaMemcpyAsync(adv_rec.data(), d_adv_out, adv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int adv_mismatches = 0;
    for (size_t i = 0; i < adv.size(); ++i) if (adv_rec[i] != adv[i]) ++adv_mismatches;
    CUDA_CHECK(cudaFree(d_adv_out));
    bf12_adv.free_device();
    std::printf("  [4a Adversarial Edge-Case BF16 (%dx%d)] bit mismatches = %d / %zu\n", AN, AK, adv_mismatches, adv.size());
    if (adv_mismatches != 0) return false;
  }

  // 4b. Real DFlash-2 attention_conv.kernel_projection.weight [1664, 6656]
  glimmer_okc::GlimmerBf12Matrix bf12;
  if (!glimmer_okc::pack_bf12_lossless(reinterpret_cast<const __nv_bfloat16*>(h_w_orig), N, K, bf12)) {
    std::fprintf(stderr, "FAIL: pack_bf12_lossless failed on %s\n", tname);
    return false;
  }
  const size_t bf16_bytes = numel * sizeof(uint16_t);
  std::printf("  [4b Real Conv Weight] shape=[%d, %d] (%zu elems)\n", N, K, numel);
  std::printf("  [4b Compression]      BF16=%.2f MiB -> BF12=%.2f MiB | exact bpw=%.4f | patches=%u (%.4f%%) | savings=%.2f%%\n",
              bf16_bytes / (1024.0 * 1024.0),
              bf12.total_bytes / (1024.0 * 1024.0),
              bf12.bpw(),
              bf12.num_patches,
              100.0 * static_cast<double>(bf12.num_patches) / static_cast<double>(numel),
              100.0 * (1.0 - static_cast<double>(bf12.total_bytes) / static_cast<double>(bf16_bytes)));

  // Bit-exact GPU unpack verification (0 bit mismatches out of 11,075,584 weights!)
  __nv_bfloat16* d_unpacked = nullptr;
  CUDA_CHECK(cudaMalloc(&d_unpacked, bf16_bytes));
  CUDA_CHECK(glimmer_okc::launch_bf12_unpack_to_bf16(bf12, d_unpacked, stream));
  std::vector<uint16_t> h_rec(numel);
  CUDA_CHECK(cudaMemcpyAsync(h_rec.data(), d_unpacked, bf16_bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  int64_t bit_mismatches = 0;
  for (size_t i = 0; i < numel; ++i) {
    if (h_rec[i] != h_w_orig[i]) ++bit_mismatches;
  }
  CUDA_CHECK(cudaFree(d_unpacked));
  std::printf("  [4b Bit-Exact Unpack] mismatches = %lld / %zu\n", static_cast<long long>(bit_mismatches), numel);

  // 4c. Benchmark M=16 GEMM: BF12 vs BF16 TC GEMM on sm_121a!
  constexpr int M = 16;
  std::mt19937_64 rng4(424242ULL);
  std::normal_distribution<float> nd4(0.0f, 0.5f);
  std::vector<float> h_x(static_cast<size_t>(M) * K);
  for (auto& v : h_x) v = nd4(rng4);

  uint16_t* d_w_bf16 = nullptr;
  float *d_x = nullptr, *d_y_bf16 = nullptr, *d_y_n32 = nullptr, *d_y_sk4 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_w_bf16, bf16_bytes));
  CUDA_CHECK(cudaMalloc(&d_x,      static_cast<size_t>(M) * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y_bf16, static_cast<size_t>(M) * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y_n32,  static_cast<size_t>(M) * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y_sk4,  static_cast<size_t>(M) * N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w_orig, bf16_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x,      h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

  auto run_bf16 = [&]() {
    k_ref_gemm_bf16_m16_n32<<<dim3((N + 31) / 32, (M + 15) / 16), 128, 0, stream>>>(
        d_x, d_w_bf16, d_y_bf16, M, N, K);
  };
  auto run_bf12_n32 = [&]() {
    glimmer_okc::launch_bf12_gemm_m16(d_x, bf12, d_y_n32, M, stream, true);
  };
  auto run_bf12_sk4 = [&]() {
    glimmer_okc::launch_bf12_gemm_m16(d_x, bf12, d_y_sk4, M, stream, false);
  };

  run_bf16();
  run_bf12_n32();
  run_bf12_sk4();
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> hy_bf16(M * N), hy_n32(M * N), hy_sk4(M * N);
  CUDA_CHECK(cudaMemcpy(hy_bf16.data(), d_y_bf16, M * N * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy_n32.data(),  d_y_n32,  M * N * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy_sk4.data(),  d_y_sk4,  M * N * sizeof(float), cudaMemcpyDeviceToHost));

  double max_diff_n32 = 0.0, max_diff_sk4 = 0.0;
  int64_t exact_bits_n32 = 0;
  for (int i = 0; i < M * N; ++i) {
    max_diff_n32 = std::max(max_diff_n32, std::fabs(static_cast<double>(hy_n32[i]) - static_cast<double>(hy_bf16[i])));
    max_diff_sk4 = std::max(max_diff_sk4, std::fabs(static_cast<double>(hy_sk4[i]) - static_cast<double>(hy_bf16[i])));
    uint32_t u0, u1;
    std::memcpy(&u0, &hy_bf16[i], 4);
    std::memcpy(&u1, &hy_n32[i],  4);
    if (u0 == u1) ++exact_bits_n32;
  }

  auto run_bf16_sk4 = [&]() {
    k_ref_gemm_bf16_m16_n8_sk4<<<dim3((N + 7) / 8, (M + 15) / 16), 128, 0, stream>>>(
        d_x, d_w_bf16, d_y_bf16, M, N, K);
  };

  // Benchmark both warm-L2 and clean cold-DRAM (32 MiB read-only L2 flush between calls)
  uint4* d_l2_flush = nullptr;
  uint32_t* d_sink = nullptr;
  constexpr size_t FLUSH_BYTES = 32u * 1024u * 1024u;
  constexpr size_t FLUSH_U4    = FLUSH_BYTES / sizeof(uint4);
  CUDA_CHECK(cudaMalloc(&d_l2_flush, FLUSH_BYTES));
  CUDA_CHECK(cudaMalloc(&d_sink,     sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_l2_flush, 0x5A, FLUSH_BYTES));
  CUDA_CHECK(cudaDeviceSynchronize());

  auto bench_cold_ms = [&](const std::function<void()>& fn, float* out_min) {
    for (int i = 0; i < 5; ++i) {
      k_l2_readonly_flush<<<192, 256, 0, stream>>>(d_l2_flush, FLUSH_U4, d_sink);
      fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<float> ts;
    ts.reserve(40);
    for (int i = 0; i < 40; ++i) {
      k_l2_readonly_flush<<<192, 256, 0, stream>>>(d_l2_flush, FLUSH_U4, d_sink);
      CUDA_CHECK(cudaEventRecord(e0, stream));
      fn();
      CUDA_CHECK(cudaEventRecord(e1, stream));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      ts.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    std::sort(ts.begin(), ts.end());
    if (out_min) *out_min = ts.front();
    return ts[ts.size() / 2];
  };

  float min_bf16 = 0, min_bf16_sk4 = 0, min_n16 = 0, min_sk4 = 0;
  float med_bf16     = bench_median_ms(20, 80, stream, run_bf16,     &min_bf16);
  float med_bf16_sk4 = bench_median_ms(20, 80, stream, run_bf16_sk4, &min_bf16_sk4);
  float med_n16      = bench_median_ms(20, 80, stream, run_bf12_n32, &min_n16);
  float med_sk4      = bench_median_ms(20, 80, stream, run_bf12_sk4, &min_sk4);

  float cmin_bf16 = 0, cmin_bf16_sk4 = 0, cmin_n16 = 0, cmin_sk4 = 0;
  float cmed_bf16     = bench_cold_ms(run_bf16,     &cmin_bf16);
  float cmed_bf16_sk4 = bench_cold_ms(run_bf16_sk4, &cmin_bf16_sk4);
  float cmed_n16      = bench_cold_ms(run_bf12_n32, &cmin_n16);
  float cmed_sk4      = bench_cold_ms(run_bf12_sk4, &cmin_sk4);
  CUDA_CHECK(cudaFree(d_l2_flush));
  CUDA_CHECK(cudaFree(d_sink));

  const double bf16_gb = static_cast<double>(bf16_bytes) * 1.0e-9;
  const double bf12_gb = static_cast<double>(bf12.total_bytes) * 1.0e-9;
  std::printf("  [4c GEMM Accuracy]       n16(exact) max_abs_diff=%.6e (bitwise identical=%lld/%d) | sk4 max_abs_diff=%.6e\n",
              max_diff_n32, static_cast<long long>(exact_bits_n32), M * N, max_diff_sk4);
  std::printf("  [4c Warm-L2 M=16 GEMM]   BF16 (n32): min=%.4f ms med=%.4f ms (%.1f GB/s)\n",
              min_bf16, med_bf16, bf16_gb / (med_bf16 * 1.0e-3));
  std::printf("  [4c Warm-L2 M=16 GEMM]   BF16 (sk4): min=%.4f ms med=%.4f ms (%.1f GB/s)\n",
              min_bf16_sk4, med_bf16_sk4, bf16_gb / (med_bf16_sk4 * 1.0e-3));
  std::printf("  [4c Warm-L2 M=16 GEMM]   BF12 (n16): min=%.4f ms med=%.4f ms (%.1f GB/s act / %.1f GB/s eff) | vs BF16-n32=%.3fx\n",
              min_n16, med_n16, bf12_gb / (med_n16 * 1.0e-3), bf16_gb / (med_n16 * 1.0e-3), med_bf16 / med_n16);
  std::printf("  [4c Warm-L2 M=16 GEMM]   BF12 (sk4): min=%.4f ms med=%.4f ms (%.1f GB/s act / %.1f GB/s eff) | vs BF16-n32=%.3fx | vs BF16-sk4=%.3fx\n",
              min_sk4, med_sk4, bf12_gb / (med_sk4 * 1.0e-3), bf16_gb / (med_sk4 * 1.0e-3), med_bf16 / med_sk4, med_bf16_sk4 / med_sk4);
  std::printf("  [4c Cold-DRAM M=16 GEMM] BF16 (n32): min=%.4f ms med=%.4f ms (%.1f GB/s)\n",
              cmin_bf16, cmed_bf16, bf16_gb / (cmed_bf16 * 1.0e-3));
  std::printf("  [4c Cold-DRAM M=16 GEMM] BF16 (sk4): min=%.4f ms med=%.4f ms (%.1f GB/s)\n",
              cmin_bf16_sk4, cmed_bf16_sk4, bf16_gb / (cmed_bf16_sk4 * 1.0e-3));
  std::printf("  [4c Cold-DRAM M=16 GEMM] BF12 (n16): min=%.4f ms med=%.4f ms (%.1f GB/s act / %.1f GB/s eff) | vs BF16-n32=%.3fx\n",
              cmin_n16, cmed_n16, bf12_gb / (cmed_n16 * 1.0e-3), bf16_gb / (cmed_n16 * 1.0e-3), cmed_bf16 / cmed_n16);
  std::printf("  [4c Cold-DRAM M=16 GEMM] BF12 (sk4): min=%.4f ms med=%.4f ms (%.1f GB/s act / %.1f GB/s eff) | vs BF16-n32=%.3fx | vs BF16-sk4=%.3fx\n",
              cmin_sk4, cmed_sk4, bf12_gb / (cmed_sk4 * 1.0e-3), bf16_gb / (cmed_sk4 * 1.0e-3), cmed_bf16 / cmed_sk4, cmed_bf16_sk4 / cmed_sk4);

  CUDA_CHECK(cudaFree(d_w_bf16));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y_bf16));
  CUDA_CHECK(cudaFree(d_y_n32));
  CUDA_CHECK(cudaFree(d_y_sk4));
  bf12.free_device();

  bool pass = (bit_mismatches == 0) && (bf12.bpw() <= 13.0) &&
              (max_diff_n32 == 0.0) && (max_diff_sk4 < 1.0e-4);
  std::printf("  -> TEST 4 %s\n", pass ? "PASS" : "FAIL");
  return pass;
}

// =============================================================================
// Unpruned 1-CTA Naive ZE/MZE Reference Kernel (exact pre-upgrade baseline)
// =============================================================================
__global__ __launch_bounds__(512)
void k_ref_naive_tree16_gumbel_1cta(
    glimmer_okc::GlimmerDFlashTree16View tree,
    const float*   __restrict__ target_logits,
    int32_t                     vocab_size,
    float                       temperature,
    int32_t                     is_mze,
    uint64_t                    req_seed,
    int32_t                     pos0) {
  __shared__ int32_t s_z[16];
  __shared__ float   s_z_logit[16];
  __shared__ int32_t s_path[16];
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const double inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const int32_t abs_pos = pos0 + tree.d_tree_depth[wid];
  const float* row_v = target_logits + static_cast<size_t>(wid) * vocab_size;

  double best_s = -DBL_MAX;
  int32_t best_v = 0;
  float best_lv = -FLT_MAX;
  for (int32_t v = lane; v < vocab_size; v += 32) {
    const float lv = __ldg(row_v + v);
    const double g = static_cast<double>(lv) * inv_t + glimmer_okc::gumbel_noise_f64(req_seed, abs_pos, v);
    if (g > best_s || (g == best_s && v < best_v)) {
      best_s = g; best_v = v; best_lv = lv;
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  os  = __shfl_down_sync(0xFFFFFFFFu, best_s, o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (os > best_s || (os == best_s && ov < best_v)) {
      best_s = os; best_v = ov; best_lv = olv;
    }
  }
  if (lane == 0) { s_z[wid] = best_v; s_z_logit[wid] = best_lv; }
  __syncthreads();

  if (wid == 0 && lane == 0) {
    if (!is_mze) {
      int32_t cur = 0, acc = 0;
      uint32_t used = 1u;
      s_path[0] = 0;
      for (int32_t step = 0; step < 15; ++step) {
        int32_t want = s_z[cur];
        int32_t found = -1;
        for (int32_t c = 1; c < 16; ++c) {
          if (((used >> c) & 1u) == 0u && tree.d_tree_parent[c] == cur && tree.d_tree_tokens[c] == want) {
            found = c; break;
          }
        }
        if (found < 0) break;
        used |= (1u << found);
        cur = found;
        ++acc;
        s_path[acc] = cur;
        tree.d_out_toks[step] = want;
      }
      tree.d_out_toks[acc] = s_z[cur];
      for (int32_t i = 0; i < 16; ++i) tree.d_accepted_tree_indices[i] = (i <= acc) ? s_path[i] : -1;
      tree.d_n_accepted[0] = acc;
      tree.d_bonus_tok[0]  = s_z[cur];
    } else {
      uint32_t reach = 1u;
      int32_t best_node = 0, best_depth = 0;
      for (int32_t c = 1; c < 16; ++c) {
        int32_t p = tree.d_tree_parent[c];
        if (p < 0 || p >= c || ((reach >> p) & 1u) == 0u) continue;
        int32_t a = tree.d_tree_tokens[c];
        if (a < 0 || a >= vocab_size) continue;
        if (target_logits[static_cast<size_t>(p) * vocab_size + a] >= s_z_logit[p]) {
          reach |= (1u << c);
          if (tree.d_tree_depth[c] > best_depth) { best_depth = tree.d_tree_depth[c]; best_node = c; }
        }
      }
      int32_t acc = best_depth, cur = best_node;
      for (int32_t d = acc; d >= 0; --d) { s_path[d] = cur; cur = (cur > 0) ? tree.d_tree_parent[cur] : -1; }
      for (int32_t i = 0; i < 16; ++i) {
        tree.d_accepted_tree_indices[i] = (i <= acc) ? s_path[i] : -1;
        tree.d_out_toks[i] = (i < acc) ? tree.d_tree_tokens[s_path[i + 1]] : ((i == acc) ? s_z[best_node] : 0);
      }
      tree.d_n_accepted[0] = acc;
      tree.d_bonus_tok[0]  = s_z[best_node];
    }
  }
}

// =============================================================================
// TEST 5: Full-Vocab V=202,048 Multi-CTA (48-CTA) Bit-Exact Parity & Speedup!
// =============================================================================
static bool test_full_vocab_202048_fast_verify(cudaStream_t stream) {
  std::printf("\n=== TEST 5: Full-Vocab V=202,048 Multi-CTA (48-CTA) Bit-Exact Parity & Speedup ===\n");
  constexpr int V = 202048;
  constexpr int N = 16;
  constexpr int K = 15;
  constexpr int KQ = 16;

  // Allocate 16 x 202,048 FP32 logits (12.33 MiB) + adversarial flat logits (12.33 MiB) -> < 30 MiB VRAM!
  const size_t n_logits = static_cast<size_t>(N) * V;
  std::vector<float> h_logits(n_logits);
  std::mt19937_64 rng(2026121905ULL);
  std::normal_distribution<float> nd(0.0f, 1.8f);

  // Realistic peaked LLM logits across 202,048 vocab + planted top-16 candidates per node
  for (int r = 0; r < N; ++r) {
    float* row = h_logits.data() + static_cast<size_t>(r) * V;
    for (int v = 0; v < V; ++v) row[v] = -6.0f + nd(rng);
    // Plant high-probability cluster at known spread-out vocab indices
    row[(1000 + r * 7919) % V]   = 18.4f;
    row[(54321 + r * 4093) % V]  = 17.9f;
    row[(123456 + r * 2027) % V] = 17.2f;
    row[(199999 - r * 3001) % V] = 16.5f;
    row[r]                        = 15.8f;
  }

  float* d_logits = nullptr;
  float* d_flat   = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, n_logits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_flat,   n_logits * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), n_logits * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_flat, 0, n_logits * sizeof(float)));  // Adversarial flat 0.0f everywhere!

  glimmer_okc::GlimmerDFlashTree16 tree_ref, tree_fast;
  CUDA_CHECK(tree_ref.allocate(1));
  CUDA_CHECK(tree_fast.allocate(1));
  glimmer_okc::GlimmerFastVerifyScratch scratch;
  CUDA_CHECK(scratch.allocate(1));

  // Build a realistic branched 16-node tree matching our planted high-prob tokens
  int32_t  h_tok[16], h_par[16], h_dep[16];
  uint16_t h_mask[16];
  h_tok[0] = 42; h_par[0] = -1; h_dep[0] = 0; h_mask[0] = 1u;
  for (int i = 1; i < 16; ++i) {
    if (i == 4) {
      // Branch sibling at node 2
      h_par[i] = 2;
      h_dep[i] = h_dep[2] + 1;
      h_tok[i] = (54321 + 2 * 4093) % V;
    } else if (i == 5) {
      h_par[i] = 4;
      h_dep[i] = h_dep[4] + 1;
      h_tok[i] = (1000 + 4 * 7919) % V;
    } else {
      int p = (i == 6) ? 3 : (i - 1);
      h_par[i] = p;
      h_dep[i] = h_dep[p] + 1;
      h_tok[i] = (1000 + p * 7919) % V;
    }
    h_mask[i] = static_cast<uint16_t>(h_mask[h_par[i]] | static_cast<uint16_t>(1u << i));
  }
  auto upload_tree = [&](glimmer_okc::GlimmerDFlashTree16& tr) {
    CUDA_CHECK(cudaMemcpy(tr.view.d_tree_tokens, h_tok,  16 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(tr.view.d_tree_parent, h_par,  16 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(tr.view.d_tree_depth,  h_dep,  16 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(tr.view.d_tree_mask,   h_mask, 16 * 2, cudaMemcpyHostToDevice));
  };
  upload_tree(tree_ref);
  upload_tree(tree_fast);

  // 5a. Bit-Exact Parity Check: Naive Unpruned 1-CTA vs Pruned 1-CTA vs 48-CTA Fast (S=3)
  //     on BOTH realistic LLM logits AND adversarial all-zero flat logits!
  int64_t mismatches_ze = 0, mismatches_mze = 0, mismatches_flat = 0, mismatches_topk = 0;
  auto cmp_trees = [&](int32_t& out_acc_r) -> bool {
    int32_t nr = 0, nf = 0, br = 0, bf = 0;
    int32_t or_t[16], of_t[16], ir[16], if_[16];
    CUDA_CHECK(cudaMemcpy(&nr,  tree_ref.view.d_n_accepted,  4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&nf,  tree_fast.view.d_n_accepted, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&br,  tree_ref.view.d_bonus_tok,   4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&bf,  tree_fast.view.d_bonus_tok,  4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(or_t, tree_ref.view.d_out_toks,   64, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(of_t, tree_fast.view.d_out_toks,  64, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ir,   tree_ref.view.d_accepted_tree_indices,  64, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(if_,  tree_fast.view.d_accepted_tree_indices, 64, cudaMemcpyDeviceToHost));
    out_acc_r = nr;
    if (nr != nf || br != bf) return false;
    for (int i = 0; i <= nr; ++i) {
      if (or_t[i] != of_t[i] || ir[i] != if_[i]) return false;
    }
    return true;
  };

  for (int s = 0; s < 16; ++s) {
    const uint64_t seed = 0xDEADBEEF12340000ULL + static_cast<uint64_t>(s) * 2654435761ULL;
    const int32_t pos0 = 100 + s * 17;
    int32_t acc_tmp = 0;

    // ZE: Naive unpruned 1-CTA vs 48-CTA Fast (S=3)
    k_ref_naive_tree16_gumbel_1cta<<<1, 512, 0, stream>>>(tree_ref.view, d_logits, V, 1.0f, 0, seed, pos0);
    CUDA_CHECK(glimmer_okc::launch_verify_ze_tree16_fast(
        tree_fast.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, seed, nullptr, pos0, 1, stream, 3));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!cmp_trees(acc_tmp)) ++mismatches_ze;

    // ZE: Naive unpruned 1-CTA vs Pruned 1-CTA
    glimmer_okc::k_verify_ze_tree16<<<1, 512, 0, stream>>>(
        tree_fast.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, seed, nullptr, pos0);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!cmp_trees(acc_tmp)) ++mismatches_ze;

    // MZE: Naive unpruned 1-CTA vs 48-CTA Fast (S=3)
    k_ref_naive_tree16_gumbel_1cta<<<1, 512, 0, stream>>>(tree_ref.view, d_logits, V, 1.0f, 1, seed, pos0);
    CUDA_CHECK(glimmer_okc::launch_verify_mze_tree16_fast(
        tree_fast.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, seed, nullptr, pos0, 1, stream, 3));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!cmp_trees(acc_tmp)) ++mismatches_mze;

    // Adversarial flat 0.0f logits: Naive unpruned 1-CTA vs 48-CTA Fast (S=3)
    if (s < 4) {
      k_ref_naive_tree16_gumbel_1cta<<<1, 512, 0, stream>>>(tree_ref.view, d_flat, V, 1.0f, 0, seed, pos0);
      CUDA_CHECK(glimmer_okc::launch_verify_ze_tree16_fast(
          tree_fast.view, d_flat, V, 1.0f, 0, 1.0f, nullptr, seed, nullptr, pos0, 1, stream, 3));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (!cmp_trees(acc_tmp)) ++mismatches_flat;
    }

    // Truncated top_k=64, top_p=0.95: 1-CTA k_verify_mze_tree16 vs 16-CTA fast
    if (s < 4) {
      glimmer_okc::k_verify_mze_tree16<<<1, 512, 0, stream>>>(
          tree_ref.view, d_logits, V, 1.0f, 64, 0.95f, nullptr, seed, nullptr, pos0);
      CUDA_CHECK(glimmer_okc::launch_verify_mze_tree16_fast(
          tree_fast.view, d_logits, V, 1.0f, 64, 0.95f, nullptr, seed, nullptr, pos0, 1, stream, 3));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (!cmp_trees(acc_tmp)) ++mismatches_topk;
    }
  }
  std::printf("  [5a Bit-Exact Parity V=202,048] ZE=%lld/32 errs | MZE=%lld/16 errs | FlatUniform=%lld/4 errs | TopK64+P95=%lld/4 errs\n",
              static_cast<long long>(mismatches_ze), static_cast<long long>(mismatches_mze),
              static_cast<long long>(mismatches_flat), static_cast<long long>(mismatches_topk));

  // 5a-Wave4: Exact `min_p` Parity (1-CTA vs multi-CTA fast) + Support Check + Default Check!
  int64_t mismatches_minp_ze = 0, mismatches_minp_mze = 0, mismatches_minp_combo = 0, minp_support_errs = 0;
  float ms_fast_ze_minp = 0.0f, ms_fast_mze_minp = 0.0f;
  {
    const float test_min_p = 0.05f;
    const float test_temp  = 0.8f;
    float* d_mp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mp, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_mp, &test_min_p, sizeof(float), cudaMemcpyHostToDevice));

    // Compute per-node row_max on host for strict min_p support verification
    std::vector<float> h_logits_chk(static_cast<size_t>(16) * V);
    CUDA_CHECK(cudaMemcpy(h_logits_chk.data(), d_logits, h_logits_chk.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> h_rmax(16, -FLT_MAX);
    for (int n = 0; n < 16; ++n) {
      for (int v = 0; v < V; ++v) {
        if (h_logits_chk[static_cast<size_t>(n) * V + v] > h_rmax[n]) {
          h_rmax[n] = h_logits_chk[static_cast<size_t>(n) * V + v];
        }
      }
    }
    const float minp_delta = std::log(test_min_p) * test_temp;  // logit >= row_max + log(min_p)*T

    for (int s = 0; s < 16; ++s) {
      const uint64_t seed = 0xCAFEBABE12340000ULL + static_cast<uint64_t>(s) * 2654435761ULL;
      const int32_t  pos0 = 200 + s * 13;
      int32_t acc_tmp = 0;

      // ZE with immediate min_p=0.05 (1-CTA vs 16-CTA fast)
      glimmer_okc::k_verify_ze_tree16<<<1, 512, 0, stream>>>(
          tree_ref.view, d_logits, V, test_temp, 0, 1.0f, nullptr, seed, nullptr, pos0, test_min_p, nullptr);
      CUDA_CHECK(glimmer_okc::launch_verify_ze_tree16_fast(
          tree_fast.view, d_logits, V, test_temp, 0, 1.0f, nullptr, seed, nullptr, pos0, 1, stream, 3, &scratch, test_min_p, nullptr));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (!cmp_trees(acc_tmp)) ++mismatches_minp_ze;

      // Verify bonus token is strictly inside min_p support!
      int32_t acc_n = 0, b_tok = 0, acc_idx[16];
      CUDA_CHECK(cudaMemcpy(&acc_n, tree_fast.view.d_n_accepted, 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&b_tok, tree_fast.view.d_bonus_tok,  4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(acc_idx, tree_fast.view.d_accepted_tree_indices, 64, cudaMemcpyDeviceToHost));
      const int32_t last_node = acc_idx[acc_n];
      if (last_node < 0 || last_node >= 16 || b_tok < 0 || b_tok >= V ||
          h_logits_chk[static_cast<size_t>(last_node) * V + b_tok] < h_rmax[last_node] + minp_delta - 1e-4f) {
        ++minp_support_errs;
      }

      // MZE with device d_min_p=0.05 (1-CTA vs 16-CTA fast)
      glimmer_okc::k_verify_mze_tree16<<<1, 512, 0, stream>>>(
          tree_ref.view, d_logits, V, test_temp, 0, 1.0f, nullptr, seed, nullptr, pos0, 0.0f, d_mp);
      CUDA_CHECK(glimmer_okc::launch_verify_mze_tree16_fast(
          tree_fast.view, d_logits, V, test_temp, 0, 1.0f, nullptr, seed, nullptr, pos0, 1, stream, 3, &scratch, 0.0f, d_mp));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (!cmp_trees(acc_tmp)) ++mismatches_minp_mze;

      // Combined top_k=64 + min_p=0.05 + top_p=0.95 on BOTH ZE & MZE
      if (s < 8) {
        glimmer_okc::k_verify_ze_tree16<<<1, 512, 0, stream>>>(
            tree_ref.view, d_logits, V, test_temp, 64, 0.95f, nullptr, seed, nullptr, pos0, test_min_p, nullptr);
        CUDA_CHECK(glimmer_okc::launch_verify_ze_tree16_fast(
            tree_fast.view, d_logits, V, test_temp, 64, 0.95f, nullptr, seed, nullptr, pos0, 1, stream, 3, &scratch, test_min_p, nullptr));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!cmp_trees(acc_tmp)) ++mismatches_minp_combo;

        glimmer_okc::k_verify_mze_tree16<<<1, 512, 0, stream>>>(
            tree_ref.view, d_logits, V, test_temp, 64, 0.95f, nullptr, seed, nullptr, pos0, test_min_p, nullptr);
        CUDA_CHECK(glimmer_okc::launch_verify_mze_tree16_fast(
            tree_fast.view, d_logits, V, test_temp, 64, 0.95f, nullptr, seed, nullptr, pos0, 1, stream, 3, &scratch, test_min_p, nullptr));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!cmp_trees(acc_tmp)) ++mismatches_minp_combo;
      }
    }

    float dummy_min = 0.0f;
    ms_fast_ze_minp = bench_median_ms(10, 40, stream, [&]() {
      glimmer_okc::launch_verify_ze_tree16_fast(
          tree_fast.view, d_logits, V, test_temp, 0, 1.0f, nullptr, 7777ULL, nullptr, 100, 1, stream, 3, &scratch, test_min_p, nullptr);
    }, &dummy_min);
    ms_fast_mze_minp = bench_median_ms(10, 40, stream, [&]() {
      glimmer_okc::launch_verify_mze_tree16_fast(
          tree_fast.view, d_logits, V, test_temp, 0, 1.0f, nullptr, 7777ULL, nullptr, 100, 1, stream, 3, &scratch, test_min_p, nullptr);
    }, &dummy_min);

    std::printf("  [5a Wave4 min_p=0.05 Parity]    ZE=%lld/16 errs | MZE(d_min_p)=%lld/16 errs | TopK64+MinP+TopP=%lld/16 errs | SupportErrs=%lld | lat ZE=%.3f ms MZE=%.3f ms\n",
                static_cast<long long>(mismatches_minp_ze), static_cast<long long>(mismatches_minp_mze),
                static_cast<long long>(mismatches_minp_combo), static_cast<long long>(minp_support_errs),
                ms_fast_ze_minp, ms_fast_mze_minp);
    std::printf("  [5a Wave4 OKC Defaults]         ze_beta=%.2f (exp 0.25) | branch_thresh=%.2f (exp 0.80) | depth_decay=%.2f (exp 0.96)\n",
                glimmer_okc::kDefaultZeBeta, glimmer_okc::kDefaultTreeBranchThresh, glimmer_okc::kDefaultTreeDepthDecay);
    CUDA_CHECK(cudaFree(d_mp));
  }

  // Verify CUDA Graph capture & replay of launch_verify_ze_tree16_fast and launch_verify_mze_tree16_fast
  {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(glimmer_okc::launch_verify_ze_tree16_fast(
        tree_fast.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, 12345ULL, nullptr, 50, 1, stream, 3));
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(ge, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(g));
    std::printf("  [5a CUDA-Graph Capture]         48-CTA ZE 2-stage capture + replay: OK\n");
  }

  // 5b. Benchmark REJ (Copy Draft + DFlash Block) 1-CTA vs 48-CTA Fast on V=202,048
  int32_t *d_draft = nullptr, *d_cids = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
  int32_t *d_na1 = nullptr, *d_na2 = nullptr, *d_bn1 = nullptr, *d_bn2 = nullptr;
  float   *d_q = nullptr, *d_unif = nullptr;
  CUDA_CHECK(cudaMalloc(&d_draft, K * 4));
  CUDA_CHECK(cudaMalloc(&d_cids,  K * KQ * 4));
  CUDA_CHECK(cudaMalloc(&d_q,     K * KQ * 4));
  CUDA_CHECK(cudaMalloc(&d_unif,  (K + 1) * 4));
  CUDA_CHECK(cudaMalloc(&d_out1,  (K + 1) * 4));
  CUDA_CHECK(cudaMalloc(&d_out2,  (K + 1) * 4));
  CUDA_CHECK(cudaMalloc(&d_na1,   4));
  CUDA_CHECK(cudaMalloc(&d_na2,   4));
  CUDA_CHECK(cudaMalloc(&d_bn1,   4));
  CUDA_CHECK(cudaMalloc(&d_bn2,   4));

  std::vector<int32_t> h_dr(K), h_ci(K * KQ);
  std::vector<float>   h_qr(K * KQ), h_uf(K + 1);
  for (int d = 0; d < K; ++d) {
    h_dr[d] = (1000 + d * 7919) % V;
    h_ci[d * KQ + 0] = (1000 + d * 7919) % V;   h_qr[d * KQ + 0] = 0.50f;
    h_ci[d * KQ + 1] = (54321 + d * 4093) % V;  h_qr[d * KQ + 1] = 0.25f;
    h_ci[d * KQ + 2] = (123456 + d * 2027) % V; h_qr[d * KQ + 2] = 0.15f;
    h_ci[d * KQ + 3] = (199999 - d * 3001) % V; h_qr[d * KQ + 3] = 0.10f;
    for (int c = 4; c < KQ; ++c) { h_ci[d * KQ + c] = -1; h_qr[d * KQ + c] = 0.0f; }
    h_uf[d] = (d == 5) ? 0.99f : 0.12f;  // Force reject at step 5 so residual draw is exercised!
  }
  h_uf[K] = 0.42f;
  CUDA_CHECK(cudaMemcpy(d_draft, h_dr.data(), K * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cids,  h_ci.data(), K * KQ * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q,     h_qr.data(), K * KQ * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_unif,  h_uf.data(), (K + 1) * 4, cudaMemcpyHostToDevice));

  // Verify parity of REJ Copy Draft & Block Verify (1-CTA vs 48-CTA Fast)
  glimmer_okc::GlimmerProposalCalibView null_cv{};
  CUDA_CHECK(glimmer_okc::launch_verify_sampled_copy_draft(
      d_logits, d_draft, nullptr, K, V, 1.0f, 0, 1.0f, d_unif, d_out1, d_na1, d_bn1, 1, stream));
  CUDA_CHECK(glimmer_okc::launch_verify_sampled_copy_draft_fast(
      d_logits, d_draft, nullptr, K, V, 1.0f, 0, 1.0f, d_unif, d_out2, d_na2, d_bn2, &scratch, 1, stream, 3));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  int32_t na1 = 0, na2 = 0, bn1 = 0, bn2 = 0;
  CUDA_CHECK(cudaMemcpy(&na1, d_na1, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&na2, d_na2, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&bn1, d_bn1, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&bn2, d_bn2, 4, cudaMemcpyDeviceToHost));
  bool copy_parity = (na1 == na2 && bn1 == bn2);

  glimmer_okc::k_verify_sampled_dflash_block<<<1, 256, 0, stream>>>(
      d_logits, d_draft, d_cids, d_q, K, KQ, V, 1.0f, 0, 1.0f,
      d_unif, 1, d_out1, d_na1, d_bn1, null_cv, nullptr, nullptr, nullptr, nullptr);
  CUDA_CHECK(glimmer_okc::launch_verify_sampled_dflash_block_fast(
      d_logits, d_draft, d_cids, d_q, K, KQ, V, 1.0f, 0, 1.0f,
      d_unif, 1, d_out2, d_na2, d_bn2, null_cv, nullptr, nullptr, nullptr, nullptr, &scratch, 1, stream, 3));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  int32_t bna1 = 0, bna2 = 0, bbn1 = 0, bbn2 = 0;
  CUDA_CHECK(cudaMemcpy(&bna1, d_na1, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&bna2, d_na2, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&bbn1, d_bn1, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&bbn2, d_bn2, 4, cudaMemcpyDeviceToHost));
  bool blk_parity = (bna1 == bna2 && bbn1 == bbn2);
  std::printf("  [5b REJ Parity V=202,048]       CopyDraft: %s (nacc=%d bonus=%d) | BlockVerify: %s (nacc=%d bonus=%d)\n",
              copy_parity ? "EXACT" : "DIFF", na1, bn1, blk_parity ? "EXACT" : "DIFF", bna1, bbn1);

  // 5c. Latency Benchmark on 16 x 202,048 FP32 Logits (12.93 MB) on GB10!
  float min_v = 0.0f;
  float ms_naive_ze = bench_median_ms(2, 5, stream, [&]() {
    k_ref_naive_tree16_gumbel_1cta<<<1, 512, 0, stream>>>(tree_ref.view, d_logits, V, 1.0f, 0, 7777ULL, 100);
  }, &min_v);
  float ms_pruned_1cta_ze = bench_median_ms(5, 25, stream, [&]() {
    glimmer_okc::k_verify_ze_tree16<<<1, 512, 0, stream>>>(
        tree_ref.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, 7777ULL, nullptr, 100);
  }, &min_v);
  float ms_fast_ze_s3 = bench_median_ms(10, 60, stream, [&]() {
    glimmer_okc::launch_verify_ze_tree16_fast(
        tree_fast.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, 7777ULL, nullptr, 100, 1, stream, 3);
  }, &min_v);
  float ms_fast_ze_s6 = bench_median_ms(10, 60, stream, [&]() {
    glimmer_okc::launch_verify_ze_tree16_fast(
        tree_fast.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, 7777ULL, nullptr, 100, 1, stream, 6);
  }, &min_v);
  float ms_fast_mze_s3 = bench_median_ms(10, 60, stream, [&]() {
    glimmer_okc::launch_verify_mze_tree16_fast(
        tree_fast.view, d_logits, V, 1.0f, 0, 1.0f, nullptr, 7777ULL, nullptr, 100, 1, stream, 3);
  }, &min_v);
  float ms_fast_ze_flat_s3 = bench_median_ms(10, 40, stream, [&]() {
    glimmer_okc::launch_verify_ze_tree16_fast(
        tree_fast.view, d_flat, V, 1.0f, 0, 1.0f, nullptr, 7777ULL, nullptr, 100, 1, stream, 3);
  }, &min_v);
  float ms_1cta_copy = bench_median_ms(2, 6, stream, [&]() {
    glimmer_okc::launch_verify_sampled_copy_draft(
        d_logits, d_draft, nullptr, K, V, 1.0f, 0, 1.0f, d_unif, d_out1, d_na1, d_bn1, 1, stream);
  }, &min_v);
  float ms_fast_copy_s3 = bench_median_ms(10, 50, stream, [&]() {
    glimmer_okc::launch_verify_sampled_copy_draft_fast(
        d_logits, d_draft, nullptr, K, V, 1.0f, 0, 1.0f, d_unif, d_out2, d_na2, d_bn2, &scratch, 1, stream, 3);
  }, &min_v);
  float ms_1cta_blk = bench_median_ms(2, 6, stream, [&]() {
    glimmer_okc::k_verify_sampled_dflash_block<<<1, 256, 0, stream>>>(
        d_logits, d_draft, d_cids, d_q, K, KQ, V, 1.0f, 0, 1.0f,
        d_unif, 1, d_out1, d_na1, d_bn1, null_cv, nullptr, nullptr, nullptr, nullptr);
  }, &min_v);
  float ms_fast_blk_s3 = bench_median_ms(10, 50, stream, [&]() {
    glimmer_okc::launch_verify_sampled_dflash_block_fast(
        d_logits, d_draft, d_cids, d_q, K, KQ, V, 1.0f, 0, 1.0f,
        d_unif, 1, d_out2, d_na2, d_bn2, null_cv, nullptr, nullptr, nullptr, nullptr, &scratch, 1, stream, 3);
  }, &min_v);

  std::printf("  [5c Bench 16x202,048 ZE ]  Naive 1-CTA: %.3f ms -> Pruned 1-CTA: %.3f ms (%.1fx) -> 48-CTA S=3: %.3f ms (%.1fx) | 96-CTA S=6: %.3f ms (%.1fx)\n",
              ms_naive_ze, ms_pruned_1cta_ze, ms_naive_ze / ms_pruned_1cta_ze,
              ms_fast_ze_s3, ms_naive_ze / ms_fast_ze_s3,
              ms_fast_ze_s6, ms_naive_ze / ms_fast_ze_s6);
  std::printf("  [5c Bench 16x202,048 MZE]  48-CTA S=3: %.3f ms (%.1fx vs Naive) | Adversarial Flat-0.0 48-CTA S=3: %.3f ms\n",
              ms_fast_mze_s3, ms_naive_ze / ms_fast_mze_s3, ms_fast_ze_flat_s3);
  std::printf("  [5c Bench 16x202,048 REJ]  CopyDraft: 1-CTA %.3f ms -> 48-CTA S=3: %.3f ms (%.1fx) | BlockVerify: 1-CTA %.3f ms -> 48-CTA S=3: %.3f ms (%.1fx)\n",
              ms_1cta_copy, ms_fast_copy_s3, ms_1cta_copy / ms_fast_copy_s3,
              ms_1cta_blk, ms_fast_blk_s3, ms_1cta_blk / ms_fast_blk_s3);

  tree_ref.free_buffers();
  tree_fast.free_buffers();
  scratch.free_buffers();
  CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_flat));
  CUDA_CHECK(cudaFree(d_draft));  CUDA_CHECK(cudaFree(d_cids)); CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_unif));   CUDA_CHECK(cudaFree(d_out1)); CUDA_CHECK(cudaFree(d_out2));
  CUDA_CHECK(cudaFree(d_na1));    CUDA_CHECK(cudaFree(d_na2));  CUDA_CHECK(cudaFree(d_bn1));
  CUDA_CHECK(cudaFree(d_bn2));

  bool pass = (mismatches_ze == 0) && (mismatches_mze == 0) && (mismatches_flat == 0) &&
              (mismatches_topk == 0) && (mismatches_minp_ze == 0) && (mismatches_minp_mze == 0) &&
              (mismatches_minp_combo == 0) && (minp_support_errs == 0) &&
              (std::fabs(glimmer_okc::kDefaultZeBeta - 0.25f) < 1e-6f) &&
              (std::fabs(glimmer_okc::kDefaultTreeBranchThresh - 0.80f) < 1e-6f) &&
              (std::fabs(glimmer_okc::kDefaultTreeDepthDecay - 0.96f) < 1e-6f) &&
              copy_parity && blk_parity &&
              (ms_fast_ze_s3 < 1.5f) && (ms_fast_mze_s3 < 1.5f) &&
              (ms_fast_copy_s3 < 1.5f) && (ms_fast_blk_s3 < 1.5f);
  std::printf("  -> TEST 5 %s\n", pass ? "PASS" : "FAIL");
  return pass;
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  bool ok1 = test_sampled_copy_draft(stream);
  bool ok2 = test_online_calib_and_block_verify(stream);
  bool ok3 = test_tree16_greedy_ze_mze(stream);
  bool ok4 = test_bf12_lossless_real_weights(stream);
  bool ok5 = test_full_vocab_202048_fast_verify(stream);

  CUDA_CHECK(cudaStreamDestroy(stream));

  std::printf("\n================ SUMMARY ================\n");
  std::printf("TEST 1 (Sampled Copy Draft 0.0 KL):  %s\n", ok1 ? "PASS" : "FAIL");
  std::printf("TEST 2 (Online Calib + BlockVerify): %s\n", ok2 ? "PASS" : "FAIL");
  std::printf("TEST 3 (Tree16 Greedy + ZE + MZE):   %s\n", ok3 ? "PASS" : "FAIL");
  std::printf("TEST 4 (Lossless BF12 + M=16 GEMM):  %s\n", ok4 ? "PASS" : "FAIL");
  std::printf("TEST 5 (V=202,048 48-CTA FastVerify):%s\n", ok5 ? "PASS" : "FAIL");
  return (ok1 && ok2 && ok3 && ok4 && ok5) ? 0 : 1;
}
