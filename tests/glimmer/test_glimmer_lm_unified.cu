// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_lm_unified.cu
//
// Wave 8 Track 3 Comprehensive GPU Verification & Benchmark Suite for:
//   - strata_glimmer_lm_unified.cuh (Philox-4x32-10 64-bit Exponential-Race,
//     SpecTr exact sequential residual coupling, HierMask-202K + escape>=1024,
//     1-Reg Associative Online Shannon Entropy (m,l,e) + DeepConf C_t,
//     FP64 528 B/slot 64-bin Log-Histogram TP=4 top_p/min_p merge)
//   - strata_glimmer_warp_pda.cuh   (Schema-static GPU WarpPDA 197.3 KiB +
//     130.1 KiB table + 1-reg 8-deep uint64_t stack + ForcedSplice 1-warp
//     lookahead verified against real Muse-Glimmer-1.5-30B-NVFP4 tokenizer.json)
//
// Compile (sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode=arch=compute_121a,code=sm_121a \
//     -I. -I.. test_glimmer_lm_unified.cu -o test_glimmer_lm_unified
// =============================================================================

#include "strata_glimmer_lm_unified.cuh"
#include "strata_glimmer_warp_pda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace glimmer_lm_unified;
using namespace glimmer_warp_pda;

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,       \
                   cudaGetErrorString(_e));                                    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_TRUE(cond, msg, ...)                                             \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[FAIL] " msg "\n", ##__VA_ARGS__);                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// =============================================================================
// Exact Chi-Square Upper-Tail P-Value (Regularized Upper Incomplete Gamma Q(a, x))
// =============================================================================

static double gammp_series(double a, double x) {
  double ap = a;
  double sum = 1.0 / a;
  double del = sum;
  for (int n = 1; n <= 400; ++n) {
    ap += 1.0;
    del *= x / ap;
    sum += del;
    if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
  }
  return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

static double gammq_cf(double a, double x) {
  constexpr double FPMIN = 1e-300;
  double b = x + 1.0 - a;
  double c = 1.0 / FPMIN;
  double d = 1.0 / b;
  double h = d;
  for (int i = 1; i <= 400; ++i) {
    const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
    b += 2.0;
    d = an * d + b;
    if (std::fabs(d) < FPMIN) d = FPMIN;
    c = b + an / c;
    if (std::fabs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < 1e-15) break;
  }
  return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
}

static double chi2_pvalue(double chi2, int df) {
  if (df <= 0 || chi2 < 0.0) return 0.0;
  if (chi2 == 0.0) return 1.0;
  const double a = 0.5 * static_cast<double>(df);
  const double x = 0.5 * chi2;
  if (x < a + 1.0) {
    return std::max(0.0, std::min(1.0, 1.0 - gammp_series(a, x)));
  }
  return std::max(0.0, std::min(1.0, gammq_cf(a, x)));
}

// =============================================================================
// CPU FP64 Golden Helpers
// =============================================================================

static EntropyDeepConfOut cpu_fp64_entropy_ref(
    const float* logits, int32_t V, double inv_t,
    const uint8_t* mask_opt = nullptr) {
  double m = -INFINITY;
  int32_t valid_cnt = 0;
  for (int32_t v = 0; v < V; ++v) {
    if (mask_opt && !mask_opt[v]) continue;
    const float z = logits[v];
    if (!std::isfinite(z)) continue;
    const double s = static_cast<double>(z) * inv_t;
    if (s > m) m = s;
    ++valid_cnt;
  }
  double l = 0.0;
  double e = 0.0;
  for (int32_t v = 0; v < V; ++v) {
    if (mask_opt && !mask_opt[v]) continue;
    const float z = logits[v];
    if (!std::isfinite(z)) continue;
    const double d = static_cast<double>(z) * inv_t - m;
    const double w = (d > -700.0) ? std::exp(d) : 0.0;
    l += w;
    e += d * w;
  }
  OnlineEntropyState64 st{m, l, e};
  return entropy_state_finalize(st, valid_cnt);
}

static uint32_t cpu_tp1_exact_tau_key(
    const float* logits, int32_t V, double temperature, float top_p, float min_p,
    const uint8_t* mask_opt = nullptr, float softcap = 0.0f) {
  const double inv_t = (temperature > 0.0) ? (1.0 / temperature) : 0.0;
  float z_max = -INFINITY;
  uint32_t min_k = 0xFFFFFFFFu;
  uint32_t max_k = 0u;
  for (int32_t v = 0; v < V; ++v) {
    if (mask_opt && !mask_opt[v]) continue;
    const float z = apply_logit_softcap(logits[v], softcap);
    if (!std::isfinite(z)) continue;
    if (z > z_max) z_max = z;
    const uint32_t k = float_to_ord_u32(z);
    if (k < min_k) min_k = k;
    if (k > max_k) max_k = k;
  }
  if (!(temperature > 0.0)) return max_k;
  uint32_t tau_k = min_k;
  if (min_p > 0.0f) {
    const double z_mp = static_cast<double>(z_max) + std::log(static_cast<double>(min_p)) * temperature;
    uint32_t mk = float_to_ord_u32(static_cast<float>(z_mp));
    if (mk < max_k) {
      const float z_cand = ord_u32_to_float(mk);
      if (std::exp((static_cast<double>(z_cand) - static_cast<double>(z_max)) * inv_t) < static_cast<double>(min_p)) {
        ++mk;
      }
    }
    if (mk > tau_k) tau_k = std::min(mk, max_k);
  }
  if (top_p > 0.0f && top_p < 1.0f) {
    // Exact O(V log V) single-exp descending key scan (bit-identical to binary search!)
    std::vector<std::pair<uint32_t, double>> kw;
    kw.reserve(static_cast<size_t>(V));
    double Z = 0.0;
    for (int32_t v = 0; v < V; ++v) {
      if (mask_opt && !mask_opt[v]) continue;
      const float z = apply_logit_softcap(logits[v], softcap);
      if (!std::isfinite(z)) continue;
      const uint32_t k = float_to_ord_u32(z);
      if (k >= tau_k) {
        const double w = std::exp((static_cast<double>(z) - static_cast<double>(z_max)) * inv_t);
        Z += w;
        kw.emplace_back(k, w);
      }
    }
    std::sort(kw.begin(), kw.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    const double target = static_cast<double>(top_p) * Z;
    double cum = 0.0;
    size_t i = 0;
    uint32_t best_k = tau_k;
    while (i < kw.size()) {
      const uint32_t cur_k = kw[i].first;
      while (i < kw.size() && kw[i].first == cur_k) {
        cum += kw[i].second;
        ++i;
      }
      best_k = cur_k;
      if (cum >= target) break;
    }
    tau_k = best_k;
  }
  return tau_k;
}

static int32_t cpu_tp1_exp_race_sample(
    const float* logits, int32_t V, double inv_t,
    uint64_t req_seed, uint32_t abs_pos, uint32_t stream_tag,
    uint32_t tau_k, const uint8_t* mask_opt = nullptr, float softcap = 0.0f) {
  double  best_sc = -INFINITY;
  int32_t best_tk = -1;
  for (int32_t v = 0; v < V; ++v) {
    if (mask_opt && !mask_opt[v]) continue;
    const float z = apply_logit_softcap(logits[v], softcap);
    if (!std::isfinite(z)) continue;
    if (tau_k != 0u && float_to_ord_u32(z) < tau_k) continue;
    const double sc = exp_race_score_f64(z, inv_t, req_seed, abs_pos,
                                         static_cast<uint32_t>(v), stream_tag);
    if (best_tk < 0 || sc > best_sc || (sc == best_sc && v < best_tk)) {
      best_sc = sc;
      best_tk = v;
    }
  }
  return best_tk;
}

// =============================================================================
// GATE 0: Philox-4x32-10 Vector, 64-bit Exp-Race Safety & Packing Contracts
// =============================================================================

static void run_gate0_philox_and_packing() {
  std::printf("=== GATE 0: Philox-4x32-10 Reference Vector, Boundary Safety & 8B Key Packing ===\n");
  // Official Salmon et al. (SC'11) Random123 Philox-4x32-10 test vector
  const uint4 tv = philox4x32_10(make_uint4(0u, 0u, 0u, 0u), make_uint2(0u, 0u));
  CHECK_TRUE(tv.x == 0x6627e8d5u && tv.y == 0xe169c58du &&
             tv.z == 0xbc57ac4cu && tv.w == 0x9b00dbd8u,
             "Philox-4x32-10 test vector mismatch: %08x %08x %08x %08x",
             tv.x, tv.y, tv.z, tv.w);

  // Boundary u64 extremes: 0, 2^64-1, top-codepoint rounding guard
  const uint64_t extremes[] = {
      0ULL, 1ULL, (1ULL << 11) - 1ULL, 0xFFFFFFFFFFFFF800ULL, 0xFFFFFFFFFFFFFFFFULL
  };
  for (uint64_t u64 : extremes) {
    const double u_v = u64_to_uniform_f64_53(u64);
    const double E_v = -std::log(u_v);
    const double g   = exp_race_neg_log_e_f64(u64);
    CHECK_TRUE(u_v > 0.0 && u_v < 1.0, "u_v out of (0,1): %.17g", u_v);
    CHECK_TRUE(E_v > 0.0 && std::isfinite(E_v), "E_v non-positive/non-finite: %.17g", E_v);
    CHECK_TRUE(std::isfinite(g) && g <= kExpRacePruneMargin, "neg_log_e out of bound: %.17g", g);
  }

  // Deterministic lowest-token_id tie-break and monotonicity of 8-byte key
  const uint64_t k_a = pack_exp_race_key64(12.3456789, 100u);
  const uint64_t k_b = pack_exp_race_key64(12.3456789, 202047u);
  const uint64_t k_c = pack_exp_race_key64(12.3456790, 202047u);
  const uint64_t k_neg1 = pack_exp_race_key64(-42.5, 5u);
  const uint64_t k_neg2 = pack_exp_race_key64(-10.25, 999u);
  CHECK_TRUE(k_a > k_b, "Tie-break failed: lower token_id must produce larger packed key");
  CHECK_TRUE(k_c > k_a, "Monotonicity failed for positive scores");
  CHECK_TRUE(k_neg2 > k_neg1 && k_neg1 > 0ULL, "Monotonicity failed for negative scores");
  double s_out = 0.0;
  int32_t t_out = -1;
  unpack_exp_race_key64(k_b, s_out, t_out);
  CHECK_TRUE(t_out == 202047 && std::fabs(s_out - 12.3456789) < 1e-8,
             "Unpack mismatch: tok=%d score=%.10f", t_out, s_out);

  // Quantify FP32 Gumbel leak vs 64-bit Exp-Race tail cap over V=202,048
  const double fp32_leak_per_tok = 1.0 - std::pow(1.0 - std::ldexp(1.0, -24), static_cast<double>(kVocabSize));
  const double fp64_single_cap   = std::ldexp(1.0, -53);
  const double fp64_union_cap    = static_cast<double>(kVocabSize) * fp64_single_cap;
  std::printf("  Philox-4x32-10 vector: PASS (0x%08x 0x%08x 0x%08x 0x%08x)\n", tv.x, tv.y, tv.z, tv.w);
  std::printf("  8B Exp-Race key @ M=64: %zu B total TP=4 AllReduce (44-bit FP64 + 20-bit ~tok_id)\n",
              static_cast<size_t>(64) * sizeof(uint64_t));
  std::printf("  Tail cap comparison @ V=202,048: FP32 Gumbel hit-rate=%.3f%%/tok vs FP64 single-tok=%.2e (union=%.2e)\n",
              fp32_leak_per_tok * 100.0, fp64_single_cap, fp64_union_cap);
}

// =============================================================================
// GATE 1: 1,000,000-Draw Chi-Squared Exactness (64-bit Exp-Race + SpecTr)
// =============================================================================

static void run_gate1_monte_carlo_exactness() {
  std::printf("\n=== GATE 1: 1,000,000-Draw Chi-Squared Exactness (64-bit Exp-Race & SpecTr) ===\n");
  constexpr int32_t K = 8;
  constexpr int32_t N_DRAWS = 1000000;
  constexpr double  T = 0.7;
  constexpr double  inv_t = 1.0 / T;

  // Realistic peaked+tail 8-category LLM target logits (oracle E[TV] ~ 5.5e-4 << 1e-3 at 10^6 draws)
  std::vector<float> h_logits(K);
  for (int i = 0; i < K; ++i) {
    h_logits[i] = 4.6f - 0.68f * static_cast<float>(i) + 0.16f * std::sin(static_cast<float>(i) * 1.1f);
  }
  double max_s = -INFINITY;
  for (int i = 0; i < K; ++i) max_s = std::max(max_s, static_cast<double>(h_logits[i]) * inv_t);
  std::vector<double> p_exact(K);
  double Z = 0.0;
  for (int i = 0; i < K; ++i) {
    p_exact[i] = std::exp(static_cast<double>(h_logits[i]) * inv_t - max_s);
    Z += p_exact[i];
  }
  for (int i = 0; i < K; ++i) p_exact[i] /= Z;

  float*    d_logits = nullptr;
  double*   d_p      = nullptr;
  double*   d_q1     = nullptr;
  double*   d_q2     = nullptr;
  uint32_t* d_counts = nullptr;
  uint32_t* d_stages = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_p,      K * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_q1,     K * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_q2,     K * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_counts, K * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_stages, 3 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), K * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_p,      p_exact.data(),  K * sizeof(double), cudaMemcpyHostToDevice));

  const int32_t grid = (N_DRAWS + 255) / 256;
  std::vector<uint32_t> h_counts(K);

  auto eval_chi2 = [&](const char* label) {
    CUDA_CHECK(cudaMemcpy(h_counts.data(), d_counts, K * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint64_t tot = 0;
    double chi2 = 0.0;
    double tv   = 0.0;
    for (int i = 0; i < K; ++i) {
      tot += h_counts[i];
      const double exp_c = static_cast<double>(N_DRAWS) * p_exact[i];
      const double diff  = static_cast<double>(h_counts[i]) - exp_c;
      chi2 += (diff * diff) / exp_c;
      tv   += 0.5 * std::fabs(static_cast<double>(h_counts[i]) / static_cast<double>(N_DRAWS) - p_exact[i]);
    }
    const double pval = chi2_pvalue(chi2, K - 1);
    std::printf("  %-36s draws=%llu chi2=%.3f (df=%d) p=%.4f TV=%.6f\n",
                label, static_cast<unsigned long long>(tot), chi2, K - 1, pval, tv);
    CHECK_TRUE(tot == static_cast<uint64_t>(N_DRAWS), "%s draw count mismatch", label);
    CHECK_TRUE(pval > 0.05, "%s chi-squared p=%.6f <= 0.05", label, pval);
    CHECK_TRUE(tv < 1e-3, "%s TV distance %.6f >= 1e-3", label, tv);
  };

  // --- Test 1A: 64-Bit Exponential-Race ---
  CUDA_CHECK(cudaMemset(d_counts, 0, K * sizeof(uint32_t)));
  k_mc_exp_race_hist<<<grid, 256>>>(d_logits, K, inv_t, 0x1337C0DE20260001ULL, N_DRAWS, d_counts);
  CUDA_CHECK(cudaDeviceSynchronize());
  eval_chi2("1A. 64-bit Exp-Race (Philox-4x32-10)");

  // --- Test 1B-i: SpecTr Stage 1 (DFlash-2 mismatched q1) + Stage 2 (SAM point-mass s) ---
  // Construct realistic DFlash-2 proposal q1 that underestimates token 1 (where SAM shines!)
  std::vector<double> q1(K), q2(K);
  double z1 = 0.0, z2 = 0.0;
  for (int i = 0; i < K; ++i) {
    // q1 shifts mass slightly away from token 1 & 2 onto token 0 & 4..8
    double bias1 = (i == 0) ? 0.55 : ((i == 1 || i == 2) ? -1.4 : ((i >= 4 && i <= 8) ? 0.45 : 0.0));
    q1[i] = std::exp((static_cast<double>(h_logits[i]) + bias1) * inv_t - max_s);
    z1 += q1[i];
    // q2 (Beam-4 style) concentrates heavily on tokens 1, 2, 3, 0
    double bias2 = (i == 1) ? 1.2 : ((i == 2) ? 0.9 : ((i == 3) ? 0.5 : -0.6));
    q2[i] = std::exp((static_cast<double>(h_logits[i]) + bias2) * inv_t - max_s);
    z2 += q2[i];
  }
  for (int i = 0; i < K; ++i) { q1[i] /= z1; q2[i] /= z2; }
  CUDA_CHECK(cudaMemcpy(d_q1, q1.data(), K * sizeof(double), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q2, q2.data(), K * sizeof(double), cudaMemcpyHostToDevice));

  // Analytical alpha_1 and r_1(s) for SAM token s = 1
  double alpha1_exact = 0.0;
  for (int i = 0; i < K; ++i) alpha1_exact += std::min(p_exact[i], q1[i]);
  const int32_t sam_s = 1;
  const double r1_sam = std::max(0.0, p_exact[sam_s] - q1[sam_s]) / (1.0 - alpha1_exact);
  CHECK_TRUE(r1_sam > p_exact[sam_s], "Expected r1(s) > p(s) for SAM uplift");

  CUDA_CHECK(cudaMemset(d_counts, 0, K * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_stages, 0, 3 * sizeof(uint32_t)));
  k_mc_spectr_2stage_hist<<<grid, 256>>>(
      d_p, d_q1, nullptr, K, 1, sam_s, 0x9988776655443322ULL, N_DRAWS, d_counts, d_stages);
  CUDA_CHECK(cudaDeviceSynchronize());
  eval_chi2("1B-i. SpecTr (DF2 q1 + SAM delta_s)");

  uint32_t h_st[3] = {};
  CUDA_CHECK(cudaMemcpy(h_st, d_stages, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  const double emp_a1  = static_cast<double>(h_st[0]) / N_DRAWS;
  const double emp_a2  = static_cast<double>(h_st[1]) / N_DRAWS;
  const double emp_tot = emp_a1 + emp_a2;
  // Expected accepted block length tau for K=15 geometric draft run: (1 - alpha^16)/(1 - alpha)
  auto geom_tau = [](double a) { return (1.0 - std::pow(a, 16.0)) / (1.0 - a); };
  const double tau_df2    = geom_tau(emp_a1);
  const double tau_spectr = geom_tau(emp_tot);
  std::printf("    SAM point-mass s=%d: p(s)=%.4f -> r_1(s)=%.4f (%.2fx higher accept!)\n",
              sam_s, p_exact[sam_s], r1_sam, r1_sam / p_exact[sam_s]);
  std::printf("    Accept rate: DF2-only=%.4f -> SpecTr(DF2+SAM)=%.4f (+%.4f) | E[tau@K=15]: %.3f -> %.3f (+%.3f tok/step!)\n",
              emp_a1, emp_tot, emp_a2, tau_df2, tau_spectr, tau_spectr - tau_df2);
  CHECK_TRUE(emp_a2 > 0.05 && tau_spectr > tau_df2, "SpecTr SAM must strictly increase acceptance & tau");

  // --- Test 1B-ii: SpecTr Stage 1 (DF2 q1) + Stage 2 (Beam-4 general q2) ---
  CUDA_CHECK(cudaMemset(d_counts, 0, K * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_stages, 0, 3 * sizeof(uint32_t)));
  k_mc_spectr_2stage_hist<<<grid, 256>>>(
      d_p, d_q1, d_q2, K, 0, -1, 0x123456789ABCDEF0ULL, N_DRAWS, d_counts, d_stages);
  CUDA_CHECK(cudaDeviceSynchronize());
  eval_chi2("1B-ii. SpecTr (DF2 q1 + Beam-4 q2)");
  CUDA_CHECK(cudaMemcpy(h_st, d_stages, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  const double b_a1  = static_cast<double>(h_st[0]) / N_DRAWS;
  const double b_tot = static_cast<double>(h_st[0] + h_st[1]) / N_DRAWS;
  std::printf("    Accept rate: DF2-only=%.4f -> SpecTr(DF2+Beam4)=%.4f (+%.4f) | E[tau@K=15]: %.3f -> %.3f (+%.3f tok/step!)\n",
              b_a1, b_tot, b_tot - b_a1, geom_tau(b_a1), geom_tau(b_tot), geom_tau(b_tot) - geom_tau(b_a1));
  CHECK_TRUE(b_tot > b_a1 + 0.05, "SpecTr Beam-4 must strictly increase acceptance");

  // --- Test 1C: Full V=202,048 Pruned vs Unpruned Exp-Race Bit-Exactness + k_spectr_verify_sparse ---
  constexpr int32_t M_EXACT = 16;
  std::vector<float> h_full(static_cast<size_t>(M_EXACT) * kVocabSize);
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 2.2f);
  for (int32_t m = 0; m < M_EXACT; ++m) {
    for (int32_t v = 0; v < kVocabSize; ++v) {
      h_full[static_cast<size_t>(m) * kVocabSize + v] = nd(rng) - 0.00003f * static_cast<float>(v);
    }
    h_full[static_cast<size_t>(m) * kVocabSize + (m * 7919 + 17) % kVocabSize] = 11.5f;
    h_full[static_cast<size_t>(m) * kVocabSize + (m * 3571 + 42) % kVocabSize] = 10.8f;
  }
  float* d_full = nullptr;
  uint64_t* d_keys = nullptr;
  ExpRacePair* d_cta_race = nullptr;
  int32_t* d_toks = nullptr;
  uint32_t* d_abs_pos = nullptr;
  std::vector<uint32_t> h_abs_pos(M_EXACT);
  for (int32_t m = 0; m < M_EXACT; ++m) h_abs_pos[m] = 1000u + static_cast<uint32_t>(m);
  CUDA_CHECK(cudaMalloc(&d_full, h_full.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_keys, M_EXACT * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_cta_race, static_cast<size_t>(M_EXACT) * 16 * sizeof(ExpRacePair)));
  CUDA_CHECK(cudaMalloc(&d_toks, M_EXACT * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_abs_pos, M_EXACT * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_full, h_full.data(), h_full.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_abs_pos, h_abs_pos.data(), M_EXACT * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_keys, 0, M_EXACT * sizeof(uint64_t)));

  HierMask202KView no_mask{};
  const uint64_t seed_full = 0xDEADBEEFCAFE1234ULL;
  const uint32_t tag_full  = 0x77u;
  dim3 g_full(16, M_EXACT);
  k_lm_unified_epilogue_sample<true><<<g_full, 256>>>(
      d_full, M_EXACT, kVocabSize, 0, 0.0f, 1.0 / 0.8, seed_full, d_abs_pos, tag_full,
      no_mask, nullptr, nullptr, nullptr, d_keys, d_cta_race);
  k_lm_unified_finalize<<<M_EXACT, 32>>>(
      nullptr, M_EXACT, 16, kVocabSize, d_keys, nullptr, d_toks, nullptr, d_cta_race, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<int32_t> gpu_toks(M_EXACT);
  CUDA_CHECK(cudaMemcpy(gpu_toks.data(), d_toks, M_EXACT * sizeof(int32_t), cudaMemcpyDeviceToHost));
  int32_t exact_matches = 0;
  for (int32_t m = 0; m < M_EXACT; ++m) {
    const int32_t ref_tok = cpu_tp1_exp_race_sample(
        h_full.data() + static_cast<size_t>(m) * kVocabSize, kVocabSize, 1.0 / 0.8,
        seed_full, h_abs_pos[m], tag_full, 0u, nullptr);
    if (gpu_toks[m] == ref_tok) ++exact_matches;
  }
  std::printf("  1C. Full V=202,048 pruned vs unpruned Exp-Race parity: %d/%d exact bit-match\n",
              exact_matches, M_EXACT);
  CHECK_TRUE(exact_matches == M_EXACT, "Pruned Exp-Race mismatch at V=202,048");

  // Also smoke-test full V=202,048 k_spectr_verify_sparse kernel (2 stages: sparse DF2 + point-mass SAM)
  std::vector<SpecTrSparseProposal> h_props(2);
  std::memset(h_props.data(), 0, 2 * sizeof(SpecTrSparseProposal));
  h_props[0].draft_tok     = 17;
  h_props[0].n_support     = 4;
  h_props[0].supp_ids[0]   = 17;   h_props[0].supp_probs[0] = 0.50f;
  h_props[0].supp_ids[1]   = 42;   h_props[0].supp_probs[1] = 0.25f;
  h_props[0].supp_ids[2]   = 100;  h_props[0].supp_probs[2] = 0.15f;
  h_props[0].supp_ids[3]   = 200;  h_props[0].supp_probs[3] = 0.10f;
  h_props[1].draft_tok     = 42;
  h_props[1].n_support     = 1;
  h_props[1].supp_ids[0]   = 42;   h_props[1].supp_probs[0] = 1.00f;

  SpecTrSparseProposal* d_props = nullptr;
  SpecTrVerifyOut*      d_sp_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_props,  2 * sizeof(SpecTrSparseProposal)));
  CUDA_CHECK(cudaMalloc(&d_sp_out, sizeof(SpecTrVerifyOut)));
  CUDA_CHECK(cudaMemcpy(d_props, h_props.data(), 2 * sizeof(SpecTrSparseProposal), cudaMemcpyHostToDevice));
  k_spectr_verify_sparse<<<1, 256>>>(
      d_full, 1, kVocabSize, 1.0 / 0.8, d_props, 2, 0xABCDEULL, d_abs_pos, 0x55u,
      no_mask, nullptr, d_sp_out);
  CUDA_CHECK(cudaDeviceSynchronize());
  SpecTrVerifyOut sp_out{};
  CUDA_CHECK(cudaMemcpy(&sp_out, d_sp_out, sizeof(SpecTrVerifyOut), cudaMemcpyDeviceToHost));
  CHECK_TRUE(sp_out.out_token >= 0 && sp_out.out_token < kVocabSize, "k_spectr_verify_sparse invalid token");
  std::printf("  1D. Full V=202,048 k_spectr_verify_sparse smoke: PASS (out_tok=%d stage=%d)\n",
              sp_out.out_token, sp_out.accepted_stage);

  CUDA_CHECK(cudaFree(d_props));
  CUDA_CHECK(cudaFree(d_sp_out));
  CUDA_CHECK(cudaFree(d_full));
  CUDA_CHECK(cudaFree(d_keys));
  CUDA_CHECK(cudaFree(d_cta_race));
  CUDA_CHECK(cudaFree(d_toks));
  CUDA_CHECK(cudaFree(d_abs_pos));
  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_p));
  CUDA_CHECK(cudaFree(d_q1));
  CUDA_CHECK(cudaFree(d_q2));
  CUDA_CHECK(cudaFree(d_counts));
  CUDA_CHECK(cudaFree(d_stages));
}

// =============================================================================
// GATE 2: Exact Online Shannon Entropy (m, l, e) + DeepConf C_t (V = 202,048)
// =============================================================================

static void run_gate2_online_entropy_parity() {
  std::printf("\n=== GATE 2: Associative Online Shannon Entropy (m, l, e) + DeepConf C_t (V=202,048) ===\n");
  constexpr int32_t N_CASES = 6;
  const char* case_names[N_CASES] = {
      "Zipfian LLM (T=0.8)",
      "Sharp Peaked (T=0.15)",
      "Flat Near-Uniform (T=2.0)",
      "Adversarial Bimodal (-e/l~8.5)",
      "Shifted Logits (+500.0)",
      "HierMask-202K Sparse (~1K valid)"
  };
  const double case_temps[N_CASES] = {0.8, 0.15, 2.0, 1.0, 0.8, 0.7};

  std::vector<float> h_logits(static_cast<size_t>(N_CASES) * kVocabSize);
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Build HierMask-202K for Case 5 (allow classes 0..4 = ~1,000 tokens out of 202,048)
  std::vector<uint16_t> h_tok_cls(kVocabSize);
  std::vector<uint8_t>  h_case5_mask(kVocabSize, 0u);
  HierMaskNode128B      h_node_mask{};
  std::memset(&h_node_mask, 0, sizeof(h_node_mask));
  h_node_mask.class_active[0] = 0x0000001Fu; // classes 0..4 active
  int32_t case5_valid_cnt = 0;
  for (int32_t v = 0; v < kVocabSize; ++v) {
    const uint16_t c = static_cast<uint16_t>(v % 1024);
    h_tok_cls[v] = c;
    if (c < 5) {
      h_case5_mask[v] = 1u;
      ++case5_valid_cnt;
    }
  }

  for (int32_t v = 0; v < kVocabSize; ++v) {
    const float z = nd(rng);
    // 0: Realistic Zipfian LLM
    h_logits[0 * kVocabSize + v] = -3.0f * std::log1p(static_cast<float>(v) * 0.05f) + 0.8f * z;
    // 1: Sharp peaked
    h_logits[1 * kVocabSize + v] = (v == 1234) ? 14.0f : ((v == 5678) ? 13.4f : -2.0f + 0.5f * z);
    // 2: Flat near-uniform (H_t ~ 12.2 nats!)
    h_logits[2 * kVocabSize + v] = 0.15f * z;
    // 3: Adversarial bimodal peak + flat tail maximizing |e/l| ~ 8.5!
    h_logits[3 * kVocabSize + v] = (v == 777) ? 0.0f : (-10.97f + 0.02f * z);
    // 4: Shifted +500
    h_logits[4 * kVocabSize + v] = 500.0f + h_logits[0 * kVocabSize + v];
    // 5: Masked sparse
    h_logits[5 * kVocabSize + v] = 2.5f * z;
  }

  float*              d_logits   = nullptr;
  uint16_t*           d_tok_cls  = nullptr;
  HierMaskNode128B*   d_nm       = nullptr;
  OnlineEntropyState* d_cta_ent  = nullptr;
  EntropyDeepConfOut* d_ent_out  = nullptr;
  uint64_t*           d_keys     = nullptr;

  const int32_t n_ctas = glimmer_hw::glimmer_device_profile().persistent_ctas(1, 48);
  CUDA_CHECK(cudaMalloc(&d_logits,  h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_tok_cls, kHierTokenClassBytes));
  CUDA_CHECK(cudaMalloc(&d_nm,      sizeof(HierMaskNode128B)));
  CUDA_CHECK(cudaMalloc(&d_cta_ent, static_cast<size_t>(n_ctas) * sizeof(OnlineEntropyState)));
  CUDA_CHECK(cudaMalloc(&d_ent_out, sizeof(EntropyDeepConfOut)));
  CUDA_CHECK(cudaMalloc(&d_keys,    sizeof(uint64_t)));

  CUDA_CHECK(cudaMemcpy(d_logits,  h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tok_cls, h_tok_cls.data(), kHierTokenClassBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nm,      &h_node_mask, sizeof(HierMaskNode128B), cudaMemcpyHostToDevice));
  CUDA_CHECK(pin_l2_persisting_window(0, d_tok_cls, kHierTokenClassBytes));

  double max_err_fp64_cta = 0.0;
  double max_err_fp32_1reg = 0.0;

  for (int c = 0; c < N_CASES; ++c) {
    const double inv_t = 1.0 / case_temps[c];
    const uint8_t* m_ref = (c == 5) ? h_case5_mask.data() : nullptr;
    const int32_t v_eff  = (c == 5) ? case5_valid_cnt : kVocabSize;
    const EntropyDeepConfOut ref = cpu_fp64_entropy_ref(
        h_logits.data() + static_cast<size_t>(c) * kVocabSize, kVocabSize, inv_t, m_ref);

    HierMask202KView hm{};
    const HierMaskNode128B* nm_ptr = nullptr;
    if (c == 5) {
      hm.token_class = d_tok_cls;
      hm.vocab_size  = kVocabSize;
      nm_ptr         = d_nm;
    }

    // Run 12 B/CTA high-precision inner accumulation (entropy-only: abs_pos_arr == nullptr allowed!)
    dim3 g(n_ctas, 1);
    CUDA_CHECK(cudaMemset(d_keys, 0, sizeof(uint64_t)));
    k_lm_unified_epilogue_sample<true><<<g, 256>>>(
        d_logits + static_cast<size_t>(c) * kVocabSize, 1, kVocabSize, 0, 0.0f, inv_t,
        0x111ULL, nullptr, 0u, hm, nm_ptr, nullptr, d_cta_ent, nullptr);
    k_lm_unified_finalize<<<1, 32>>>(d_cta_ent, 1, n_ctas, v_eff, nullptr, d_ent_out, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    EntropyDeepConfOut got64{};
    CUDA_CHECK(cudaMemcpy(&got64, d_ent_out, sizeof(EntropyDeepConfOut), cudaMemcpyDeviceToHost));
    const double err64 = std::fabs(static_cast<double>(got64.H_t) - static_cast<double>(ref.H_t));
    max_err_fp64_cta = std::max(max_err_fp64_cta, err64);

    // Run pure 1-Reg FP32 inner accumulation (12 B/CTA)
    CUDA_CHECK(cudaMemset(d_keys, 0, sizeof(uint64_t)));
    k_lm_unified_epilogue_sample<false><<<g, 256>>>(
        d_logits + static_cast<size_t>(c) * kVocabSize, 1, kVocabSize, 0, 0.0f, inv_t,
        0x111ULL, nullptr, 0u, hm, nm_ptr, nullptr, d_cta_ent, nullptr);
    k_lm_unified_finalize<<<1, 32>>>(d_cta_ent, 1, n_ctas, v_eff, nullptr, d_ent_out, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    EntropyDeepConfOut got32{};
    CUDA_CHECK(cudaMemcpy(&got32, d_ent_out, sizeof(EntropyDeepConfOut), cudaMemcpyDeviceToHost));
    const double err32 = std::fabs(static_cast<double>(got32.H_t) - static_cast<double>(ref.H_t));
    max_err_fp32_1reg = std::max(max_err_fp32_1reg, err32);

    std::printf("  %-32s H_ref=%.7f H_gpu=%.7f err=%.2e (1reg32=%.2e) p_max=%.5f C_t=%.5f\n",
                case_names[c], ref.H_t, got64.H_t, err64, err32, got64.p_max, got64.C_t);
    CHECK_TRUE(err64 < 1e-6, "Online entropy err=%.3e >= 1e-6 on %s", err64, case_names[c]);
    CHECK_TRUE(std::fabs(got64.p_max - ref.p_max) < 1e-6f, "p_max mismatch on %s", case_names[c]);
    CHECK_TRUE(std::fabs(got64.C_t - ref.C_t) < 1e-6f, "DeepConf C_t mismatch on %s", case_names[c]);
  }

  // Verify DeepConf Eq. 1 top-k confidence monotonicity (peaked > flat)
  std::vector<float> top20_peak(20, -2.0f), top20_flat(20, 0.1f);
  top20_peak[0] = 14.0f; top20_peak[1] = 13.4f;
  OnlineEntropyState64 st_p{14.0 / 0.15, 1.0 + std::exp(-0.6 / 0.15), 0.0};
  OnlineEntropyState64 st_f{0.1 / 2.0, 202048.0, 0.0};
  const float dc_peak = deepconf_topk_confidence(top20_peak.data(), 20, 1.0 / 0.15, st_p);
  const float dc_flat = deepconf_topk_confidence(top20_flat.data(), 20, 1.0 / 2.0,  st_f);
  CHECK_TRUE(dc_peak > dc_flat, "DeepConf top-k score must be higher for sharp distribution");

  std::printf("  Summary: sizeof(OnlineEntropyState)=%zu B/CTA | max_abs_err=%.2e (< 1e-6 PASS!) | 1-reg FP32 max_err=%.2e | DeepConf(peak=%.2f > flat=%.2f)\n",
              sizeof(OnlineEntropyState), max_err_fp64_cta, max_err_fp32_1reg, dc_peak, dc_flat);

  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_tok_cls));
  CUDA_CHECK(cudaFree(d_nm));
  CUDA_CHECK(cudaFree(d_cta_ent));
  CUDA_CHECK(cudaFree(d_ent_out));
  CUDA_CHECK(cudaFree(d_keys));
}

// In-device cycle-accurate WarpPDA prune latency timer (0B spill!)
__global__ __launch_bounds__(32, 4)
void k_bench_warppda_prune_cycles(
    const WarpPdaTable* __restrict__ tbl,
    WarpPdaCursor cur,
    int32_t iters,
    uint64_t* __restrict__ out_cycles,
    uint32_t* __restrict__ out_sink) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  uint32_t mw = 0u, vc = 0u;
  int32_t  ft = -1;
  warp_eval_state_valid_classes(tbl, cur.state, cur.stack, lane, mw, vc, ft);
  __syncwarp();
  uint32_t acc = 0u;
  const uint64_t t0 = clock64();
  for (int32_t i = 0; i < iters; ++i) {
    warp_eval_state_valid_classes(tbl, cur.state, cur.stack, lane, mw, vc, ft);
    acc ^= mw;
  }
  __syncwarp();
  const uint64_t t1 = clock64();
  if (lane == 0) {
    out_cycles[0] = t1 - t0;
    out_sink[0]   = acc ^ vc;
  }
}

// =============================================================================
// GATE 3: HierMask-202K (202,048/202,048 + 197.3x H2D) & WarpPDA-ForcedSplice
// =============================================================================

static void run_gate3_hiermask_and_warppda() {
  std::printf("\n=== GATE 3: HierMask-202K Exactness & WarpPDA-ForcedSplice (Real tokenizer.json) ===\n");

  // --- Test 3A: HierMask-202K static (<1024) + dynamic escape (>=1024 & 0xFFFF) ---
  constexpr int32_t N_WORDS = (kVocabSize + 31) / 32; // 6,314 words = 25,256 B
  std::vector<uint16_t> h_cls_static(kVocabSize);
  std::vector<uint16_t> h_cls_escape(kVocabSize);
  HierMaskNode128B      h_node_mask{};
  std::mt19937 rng(314159);
  for (int w = 0; w < kHierStaticWords; ++w) {
    h_node_mask.class_active[w] = rng();
  }
  constexpr int32_t EXT_CLASSES = 512; // classes 1024..1535!
  std::vector<uint32_t> h_ext_active(EXT_CLASSES / 32);
  for (auto& w : h_ext_active) w = rng();
  std::vector<uint32_t> h_esc_bits(N_WORDS);
  for (auto& w : h_esc_bits) w = rng();

  for (int32_t v = 0; v < kVocabSize; ++v) {
    h_cls_static[v] = static_cast<uint16_t>(rng() % 1024u);
    const uint32_t r = rng() % 100u;
    if (r < 75u)      h_cls_escape[v] = static_cast<uint16_t>(rng() % 1024u);
    else if (r < 95u) h_cls_escape[v] = static_cast<uint16_t>(1024u + (rng() % EXT_CLASSES));
    else              h_cls_escape[v] = kHierEscapeTokenCls; // 0xFFFF dynamic per-token escape!
  }

  uint16_t*         d_cls  = nullptr;
  HierMaskNode128B* d_nm   = nullptr;
  uint32_t*         d_ext  = nullptr;
  uint32_t*         d_esc  = nullptr;
  uint32_t*         d_bits = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cls,  kHierTokenClassBytes));
  CUDA_CHECK(cudaMalloc(&d_nm,   sizeof(HierMaskNode128B)));
  CUDA_CHECK(cudaMalloc(&d_ext,  h_ext_active.size() * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_esc,  h_esc_bits.size() * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_bits, N_WORDS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_nm,  &h_node_mask, sizeof(HierMaskNode128B), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ext, h_ext_active.data(), h_ext_active.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_esc, h_esc_bits.data(), h_esc_bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

  std::vector<uint32_t> got_bits(N_WORDS);
  // 3A-i: Static < 1024
  CUDA_CHECK(cudaMemcpy(d_cls, h_cls_static.data(), kHierTokenClassBytes, cudaMemcpyHostToDevice));
  HierMask202KView hm_static{d_cls, kVocabSize, {}};
  k_hier_mask_materialize_bits<<<48, 256>>>(hm_static, d_nm, d_bits, kVocabSize);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got_bits.data(), d_bits, N_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  int32_t static_match = 0;
  for (int32_t v = 0; v < kVocabSize; ++v) {
    const uint16_t c = h_cls_static[v];
    const bool exp_ok = ((h_node_mask.class_active[c >> 5] >> (c & 31)) & 1u) != 0u;
    const bool got_ok = ((got_bits[v >> 5] >> (v & 31)) & 1u) != 0u;
    if (exp_ok == got_ok) ++static_match;
  }

  // 3A-ii: Dynamic escape >= 1024 + 0xFFFF
  CUDA_CHECK(cudaMemcpy(d_cls, h_cls_escape.data(), kHierTokenClassBytes, cudaMemcpyHostToDevice));
  HierMask202KView hm_escape{d_cls, kVocabSize, {d_ext, EXT_CLASSES, d_esc}};
  k_hier_mask_materialize_bits<<<48, 256>>>(hm_escape, d_nm, d_bits, kVocabSize);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got_bits.data(), d_bits, N_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  int32_t escape_match = 0;
  for (int32_t v = 0; v < kVocabSize; ++v) {
    const uint16_t c = h_cls_escape[v];
    bool exp_ok = false;
    if (c < 1024u) {
      exp_ok = ((h_node_mask.class_active[c >> 5] >> (c & 31)) & 1u) != 0u;
    } else if (c == kHierEscapeTokenCls) {
      exp_ok = ((h_esc_bits[v >> 5] >> (v & 31)) & 1u) != 0u;
    } else {
      const int32_t e = static_cast<int32_t>(c) - 1024;
      exp_ok = ((h_ext_active[e >> 5] >> (e & 31)) & 1u) != 0u;
    }
    const bool got_ok = ((got_bits[v >> 5] >> (v & 31)) & 1u) != 0u;
    if (exp_ok == got_ok) ++escape_match;
  }

  const double h2d_ratio = static_cast<double>(kDenseMaskBytes202K) / static_cast<double>(sizeof(HierMaskNode128B));
  std::printf("  3A. HierMask-202K: table=%.1f KiB | H2D=%zu B vs %zu B (%.2fx cut!)\n",
              static_cast<double>(kHierTokenClassBytes) / 1024.0,
              sizeof(HierMaskNode128B), kDenseMaskBytes202K, h2d_ratio);
  std::printf("      Static (<1024) match: %d/%d | Escape (>=1024 + 0xFFFF) match: %d/%d\n",
              static_match, kVocabSize, escape_match, kVocabSize);
  CHECK_TRUE(static_match == kVocabSize && escape_match == kVocabSize, "HierMask-202K bitmask mismatch!");

  CUDA_CHECK(cudaFree(d_cls));
  CUDA_CHECK(cudaFree(d_nm));
  CUDA_CHECK(cudaFree(d_ext));
  CUDA_CHECK(cudaFree(d_esc));

  // --- Test 3B: Real Muse-Glimmer tokenizer.json + WarpPDA-ForcedSplice ---
  const std::string tok_path = (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4")) + "/tokenizer.json";
  GlimmerTokenizerVocab vocab;
  CHECK_TRUE(load_glimmer_tokenizer_vocab(tok_path, vocab),
             "Failed to load real tokenizer.json at %s", tok_path.c_str());

  WarpPdaTable h_tbl{};
  std::vector<uint8_t> h_trans_cls;
  AtemToolSchemaInfo schema_info{};
  CHECK_TRUE(build_atem_json_tool_pda(vocab, h_tbl, h_trans_cls, schema_info),
             "Failed to compile real ATEM JSON tool PDA");

  std::printf("  3B. WarpPDA real tokenizer.json: loaded=%d | token_trans_cls=%.1f KiB | table=%.1f KiB (<=256 KiB)\n",
              vocab.vocab_size,
              static_cast<double>(kTokenTransClsBytes) / 1024.0,
              static_cast<double>(sizeof(WarpPdaTable)) / 1024.0);
  std::printf("      Schema: states=%d classes=%d real_json_str_toks=%d real_json_int_toks=%d\n",
              schema_info.num_states, schema_info.num_classes,
              schema_info.json_str_body_tokens, schema_info.json_int_tokens);

  WarpPdaTable*        d_tbl       = nullptr;
  uint8_t*             d_trans_cls = nullptr;
  WarpPdaCursor*       d_cur       = nullptr;
  WarpPdaPruneOut*     d_prune     = nullptr;
  HierMaskNode128B*    d_hm_out    = nullptr;
  int32_t*             d_df2       = nullptr;
  WarpPdaSpliceResult* d_splice    = nullptr;
  uint8_t*             d_acc       = nullptr;
  int32_t*             d_resamp    = nullptr;
  WarpPdaCommitResult* d_commit    = nullptr;

  CUDA_CHECK(cudaMalloc(&d_tbl,       sizeof(WarpPdaTable)));
  CUDA_CHECK(cudaMalloc(&d_trans_cls, kTokenTransClsBytes));
  CUDA_CHECK(cudaMalloc(&d_cur,       sizeof(WarpPdaCursor)));
  CUDA_CHECK(cudaMalloc(&d_prune,     sizeof(WarpPdaPruneOut)));
  CUDA_CHECK(cudaMalloc(&d_hm_out,    sizeof(HierMaskNode128B)));
  CUDA_CHECK(cudaMalloc(&d_df2,       64 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_splice,    sizeof(WarpPdaSpliceResult)));
  CUDA_CHECK(cudaMalloc(&d_acc,       kMaxSpliceM * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&d_resamp,    kMaxSpliceM * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_commit,    sizeof(WarpPdaCommitResult)));

  CUDA_CHECK(cudaMemcpy(d_tbl,       &h_tbl, sizeof(WarpPdaTable), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_trans_cls, h_trans_cls.data(), kTokenTransClsBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(pin_l2_persisting_window(0, d_trans_cls, kTokenTransClsBytes));

  // Verify ForcedSplice 1-Warp Lookahead on real edit_file ATEM JSON tool call (14 DF2 stochastic tokens)
  const int32_t K_df2 = static_cast<int32_t>(schema_info.edit_df2_stochastic_14.size());
  CHECK_TRUE(K_df2 == 14, "Expected 14 stochastic DF2 tokens, got %d", K_df2);
  WarpPdaCursor init_cur{0ULL, h_tbl.start_state, {}};
  CUDA_CHECK(cudaMemcpy(d_cur, &init_cur, sizeof(WarpPdaCursor), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_df2, schema_info.edit_df2_stochastic_14.data(),
                        K_df2 * sizeof(int32_t), cudaMemcpyHostToDevice));

  k_warppda_forced_splice<<<1, 32>>>(d_tbl, d_trans_cls, d_cur, d_df2, 1, K_df2, kMaxSpliceM, d_splice);
  CUDA_CHECK(cudaDeviceSynchronize());

  WarpPdaSpliceResult h_sp{};
  CUDA_CHECK(cudaMemcpy(&h_sp, d_splice, sizeof(WarpPdaSpliceResult), cudaMemcpyDeviceToHost));

  std::string decoded_full;
  for (int32_t m = 0; m < h_sp.total_m; ++m) {
    CHECK_TRUE(h_sp.tokens[m] >= 0 && h_sp.tokens[m] < kVocabSize, "Invalid spliced token at m=%d", m);
    if (h_sp.is_forced[m]) {
      CHECK_TRUE(h_sp.valid_tok_counts[m] == 1u,
                 "Forced token at m=%d had |Valid|=%u != 1!", m, h_sp.valid_tok_counts[m]);
    } else {
      CHECK_TRUE(h_sp.valid_tok_counts[m] > 1u,
                 "Stochastic token at m=%d had |Valid|=%u", m, h_sp.valid_tok_counts[m]);
    }
    decoded_full += vocab.id_to_decoded[static_cast<size_t>(h_sp.tokens[m])];
  }

  const double comp_ratio = static_cast<double>(h_sp.total_m) / static_cast<double>(h_sp.stochastic_count);
  std::printf("      ForcedSplice edit_file: forced=%d + stochastic_df2=%d -> total M=%d (<=54), compression=%.2fx!\n",
              h_sp.forced_count, h_sp.stochastic_count, h_sp.total_m, comp_ratio);
  std::printf("      End state=%u (accept=%u), end_stack=0x%llx, reached_accept=%d\n",
              h_sp.end_state, h_tbl.accept_state,
              static_cast<unsigned long long>(h_sp.end_stack), h_sp.reached_accept);
  std::printf("      Decoded: %s\n", decoded_full.c_str());

  CHECK_TRUE(h_sp.forced_count >= 20 && h_sp.forced_count <= 36,
             "Expected 20-36 forced tokens, got %d", h_sp.forced_count);
  CHECK_TRUE(h_sp.stochastic_count == 14, "Expected 14 stochastic tokens, got %d", h_sp.stochastic_count);
  CHECK_TRUE(h_sp.total_m <= kMaxSpliceM, "Total M=%d > 54", h_sp.total_m);
  CHECK_TRUE(h_sp.reached_accept == 1 && h_sp.end_stack == 0ULL, "Did not reach clean ACCEPT with empty stack!");
  CHECK_TRUE(decoded_full == schema_info.edit_expected_text,
             "Decoded ATEM JSON mismatch!\n  got: %s\n  exp: %s",
             decoded_full.c_str(), schema_info.edit_expected_text.c_str());

  // Verify exact splice commit: (i) full accept (50/50), (ii) mid-stream reject at stochastic pos
  std::vector<uint8_t> h_acc_all(kMaxSpliceM, 1u);
  std::vector<int32_t> h_res_dummy(kMaxSpliceM, 0);
  CUDA_CHECK(cudaMemcpy(d_acc, h_acc_all.data(), kMaxSpliceM, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_resamp, h_res_dummy.data(), kMaxSpliceM * sizeof(int32_t), cudaMemcpyHostToDevice));
  k_warppda_splice_commit<<<1, 32>>>(d_tbl, d_trans_cls, d_splice, d_acc, d_resamp, 1, d_commit);
  CUDA_CHECK(cudaDeviceSynchronize());
  WarpPdaCommitResult h_cm{};
  CUDA_CHECK(cudaMemcpy(&h_cm, d_commit, sizeof(WarpPdaCommitResult), cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_cm.committed_len == h_sp.total_m && h_cm.committed_forced == h_sp.forced_count &&
             h_cm.next_cursor.stack == 0ULL, "Full-accept commit mismatch");

  // Mid-stream reject at first stochastic token in old_string ("float" -> resampled to "double")
  int32_t rej_m = -1;
  int32_t seen_sto = 0;
  for (int32_t m = 0; m < h_sp.total_m; ++m) {
    if (!h_sp.is_forced[m]) {
      if (seen_sto == 5) { rej_m = m; break; }
      ++seen_sto;
    }
  }
  CHECK_TRUE(rej_m > 0, "Could not locate mid-stream stochastic token");
  h_acc_all[rej_m] = 0u;
  h_res_dummy[rej_m] = vocab.find_raw("double");
  CUDA_CHECK(cudaMemcpy(d_acc, h_acc_all.data(), kMaxSpliceM, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_resamp, h_res_dummy.data(), kMaxSpliceM * sizeof(int32_t), cudaMemcpyHostToDevice));
  k_warppda_splice_commit<<<1, 32>>>(d_tbl, d_trans_cls, d_splice, d_acc, d_resamp, 1, d_commit);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&h_cm, d_commit, sizeof(WarpPdaCommitResult), cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_cm.committed_len == rej_m + 1 &&
             h_cm.committed_tokens[rej_m] == vocab.find_raw("double") &&
             h_cm.next_cursor.state == h_sp.states[rej_m] &&
             pda_stack_depth(h_cm.next_cursor.stack) == 3,
             "Mid-stream rejection commit rollback failed!");
  std::printf("      Splice commit: full-accept=%d/%d | mid-reject@m=%d -> rollback_len=%d stack_depth=%d PASS!\n",
              h_sp.total_m, h_sp.total_m, rej_m, h_cm.committed_len, pda_stack_depth(h_cm.next_cursor.stack));

  // Verify exact GPU dense-202K bitmask match for a real stochastic string state (E_PATH_STR)
  WarpPdaCursor path_cur{h_sp.stacks[14], h_sp.states[14], {}};
  CUDA_CHECK(cudaMemcpy(d_cur, &path_cur, sizeof(WarpPdaCursor), cudaMemcpyHostToDevice));
  k_warppda_prune_classes<<<1, 32>>>(d_tbl, d_cur, 1, d_prune, d_hm_out);
  k_warppda_prune_dense_202k<<<25, 256>>>(d_tbl, d_trans_cls, path_cur, d_bits, kVocabSize);
  CUDA_CHECK(cudaDeviceSynchronize());
  WarpPdaPruneOut h_pr{};
  CUDA_CHECK(cudaMemcpy(&h_pr, d_prune, sizeof(WarpPdaPruneOut), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got_bits.data(), d_bits, N_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  int32_t pda_dense_match = 0, pda_allowed_cnt = 0;
  for (int32_t v = 0; v < kVocabSize; ++v) {
    const uint8_t cls = h_trans_cls[v];
    const bool exp_ok = pda_can_transition(h_tbl.trans[path_cur.state][cls], path_cur.stack, h_tbl.ret_state_lut);
    const bool got_ok = ((got_bits[v >> 5] >> (v & 31)) & 1u) != 0u;
    if (exp_ok == got_ok) ++pda_dense_match;
    if (got_ok) ++pda_allowed_cnt;
  }
  CHECK_TRUE(pda_dense_match == kVocabSize && static_cast<uint32_t>(pda_allowed_cnt) == h_pr.valid_tok_count,
             "WarpPDA dense 202K mask mismatch: match=%d cnt=%d vs %u",
             pda_dense_match, pda_allowed_cnt, h_pr.valid_tok_count);

  // Benchmark GPU pruning latency (< 2 us!) via both in-device clock64() AND CUDA Graph (live :8085 path!)
  int clock_khz = 2418000;
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
  const double ghz = static_cast<double>(clock_khz) * 1e-6;

  uint64_t* d_cyc  = nullptr;
  uint32_t* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cyc,  sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));

  // Fast-path state (E_PATH_STR: 196,153 valid tokens) and POP-path state (S_CLOSE_ARGS: stack pop!)
  constexpr int32_t CYC_ITERS = 2000;
  k_bench_warppda_prune_cycles<<<1, 32>>>(d_tbl, path_cur, CYC_ITERS, d_cyc, d_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  uint64_t cyc_fast = 0;
  CUDA_CHECK(cudaMemcpy(&cyc_fast, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  const double us_dev_fast = (static_cast<double>(cyc_fast) / CYC_ITERS) / (ghz * 1000.0);

  // Find a POP state from the spliced edit_file trace (e.g. closing '}')
  WarpPdaCursor pop_cur{h_sp.stacks[h_sp.total_m - 7], h_sp.states[h_sp.total_m - 7], {}};
  k_bench_warppda_prune_cycles<<<1, 32>>>(d_tbl, pop_cur, CYC_ITERS, d_cyc, d_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  uint64_t cyc_pop = 0;
  CUDA_CHECK(cudaMemcpy(&cyc_pop, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  const double us_dev_pop = (static_cast<double>(cyc_pop) / CYC_ITERS) / (ghz * 1000.0);

  // CUDA Graph wall-clock latency (captures 200 back-to-back launches like live :8085!)
  cudaStream_t bstream;
  CUDA_CHECK(cudaStreamCreate(&bstream));
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  constexpr int G_NODES = 200;
  constexpr int G_REPS  = 10;

  auto bench_graph_us = [&](auto launch_fn) -> double {
    cudaGraph_t gr;
    cudaGraphExec_t ge;
    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < G_NODES; ++i) launch_fn(bstream);
    CUDA_CHECK(cudaStreamEndCapture(bstream, &gr));
    CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(ge, bstream));
    CUDA_CHECK(cudaStreamSynchronize(bstream));
    CUDA_CHECK(cudaEventRecord(ev0, bstream));
    for (int r = 0; r < G_REPS; ++r) CUDA_CHECK(cudaGraphLaunch(ge, bstream));
    CUDA_CHECK(cudaEventRecord(ev1, bstream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(gr));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(G_NODES * G_REPS);
  };

  CUDA_CHECK(cudaMemcpy(d_cur, &path_cur, sizeof(WarpPdaCursor), cudaMemcpyHostToDevice));
  const double us_graph_cls = bench_graph_us([&](cudaStream_t s) {
    k_warppda_prune_classes<<<1, 32, 0, s>>>(d_tbl, d_cur, 1, nullptr, d_hm_out);
  });
  // Also measure M=16 batched HierMask-202K pruning (per-node amortized latency!)
  WarpPdaCursor*    d_cur16 = nullptr;
  HierMaskNode128B* d_hm16  = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cur16, 16 * sizeof(WarpPdaCursor)));
  CUDA_CHECK(cudaMalloc(&d_hm16,  16 * sizeof(HierMaskNode128B)));
  std::vector<WarpPdaCursor> h_cur16(16, path_cur);
  CUDA_CHECK(cudaMemcpy(d_cur16, h_cur16.data(), 16 * sizeof(WarpPdaCursor), cudaMemcpyHostToDevice));
  const double us_graph_cls16_per_node = bench_graph_us([&](cudaStream_t s) {
    k_warppda_prune_classes<<<2, 256, 0, s>>>(d_tbl, d_cur16, 16, nullptr, d_hm16);
  }) / 16.0;

  const double us_graph_dense = bench_graph_us([&](cudaStream_t s) {
    k_warppda_prune_dense_202k<<<25, 256, 0, s>>>(d_tbl, d_trans_cls, path_cur, d_bits, kVocabSize);
  });
  CUDA_CHECK(cudaMemcpy(d_cur, &init_cur, sizeof(WarpPdaCursor), cudaMemcpyHostToDevice));
  const double us_graph_splice = bench_graph_us([&](cudaStream_t s) {
    k_warppda_forced_splice<<<1, 32, 0, s>>>(d_tbl, d_trans_cls, d_cur, d_df2, 1, K_df2, kMaxSpliceM, d_splice);
  });

  std::printf("      WarpPDA GPU prune latency: in-device fast=%.3f us (%.0f cyc) | POP=%.3f us (%.0f cyc)\n",
              us_dev_fast, static_cast<double>(cyc_fast) / CYC_ITERS,
              us_dev_pop,  static_cast<double>(cyc_pop)  / CYC_ITERS);
  std::printf("      WarpPDA CUDA-Graph latency: 1-node=%.3f us | M=16=%.3f us/node | dense-202K=%.3f us | ForcedSplice(50 tok)=%.3f us\n",
              us_graph_cls, us_graph_cls16_per_node, us_graph_dense, us_graph_splice);
  std::printf("      WarpPDA dense-202K bitmask parity: %d/%d (valid_toks=%d)\n",
              pda_dense_match, kVocabSize, pda_allowed_cnt);
  CHECK_TRUE(us_dev_fast < 2.0 && us_dev_pop < 2.0,
             "WarpPDA in-device prune latency >= 2.0 us (fast=%.3f pop=%.3f)!", us_dev_fast, us_dev_pop);
  CHECK_TRUE(us_graph_cls16_per_node < 2.0,
             "WarpPDA CUDA-Graph per-node prune latency %.3f us >= 2.0 us!", us_graph_cls16_per_node);

  CUDA_CHECK(cudaFree(d_cur16));
  CUDA_CHECK(cudaFree(d_hm16));
  CUDA_CHECK(cudaStreamDestroy(bstream));
  CUDA_CHECK(cudaFree(d_cyc));
  CUDA_CHECK(cudaFree(d_sink));

  // --- Test 3C: 1-Reg 8-Deep uint64_t Stack Stress Test ({[{[{[{[1]}]}]}]} + Depth-9 Overflow Reject!) ---
  WarpPdaTable h_d8_tbl{};
  std::vector<uint8_t> h_d8_cls;
  CHECK_TRUE(build_nested_json_depth8_pda(vocab, h_d8_tbl, h_d8_cls), "Failed to build depth-8 PDA");
  CUDA_CHECK(cudaMemcpy(d_tbl, &h_d8_tbl, sizeof(WarpPdaTable), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_trans_cls, h_d8_cls.data(), kTokenTransClsBytes, cudaMemcpyHostToDevice));

  const int32_t t_lb = vocab.find_raw("{"), t_ls = vocab.find_raw("["), t_one = vocab.find_raw("1");
  // 9 stochastic tokens: { [ { [ { [ { [ 1  -> ForcedSplice MUST auto-unroll all 8 closing brackets ] } ] } ] } ] } !
  const std::vector<int32_t> d8_draft = {t_lb, t_ls, t_lb, t_ls, t_lb, t_ls, t_lb, t_ls, t_one};
  WarpPdaCursor d8_cur{0ULL, h_d8_tbl.start_state, {}};
  CUDA_CHECK(cudaMemcpy(d_cur, &d8_cur, sizeof(WarpPdaCursor), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_df2, d8_draft.data(), d8_draft.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  k_warppda_forced_splice<<<1, 32>>>(d_tbl, d_trans_cls, d_cur, d_df2, 1, static_cast<int32_t>(d8_draft.size()), kMaxSpliceM, d_splice);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&h_sp, d_splice, sizeof(WarpPdaSpliceResult), cudaMemcpyDeviceToHost));
  std::string d8_dec;
  for (int32_t m = 0; m < h_sp.total_m; ++m) d8_dec += vocab.id_to_decoded[static_cast<size_t>(h_sp.tokens[m])];
  CHECK_TRUE(d8_dec == "{[{[{[{[1]}]}]}]}" && h_sp.forced_count == 8 && h_sp.end_stack == 0ULL,
             "Depth-8 stack auto-unroll failed: got '%s' forced=%d", d8_dec.c_str(), h_sp.forced_count);

  // Depth-9 overflow test: 9 opening braces -> 9th MUST be rejected cleanly!
  const std::vector<int32_t> d9_draft(9, t_lb);
  CUDA_CHECK(cudaMemcpy(d_df2, d9_draft.data(), d9_draft.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  k_warppda_forced_splice<<<1, 32>>>(d_tbl, d_trans_cls, d_cur, d_df2, 1, 9, kMaxSpliceM, d_splice);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&h_sp, d_splice, sizeof(WarpPdaSpliceResult), cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_sp.total_m == 8 && h_sp.grammar_rejected_df2 == 1 && pda_stack_depth(h_sp.end_stack) == 8,
             "Depth-9 overflow guard failed: total_m=%d rej=%d depth=%d",
             h_sp.total_m, h_sp.grammar_rejected_df2, pda_stack_depth(h_sp.end_stack));
  std::printf("  3C. 8-deep uint64_t stack stress: depth-8 '%s' (8 forced pops!) + depth-9 overflow cleanly rejected: PASS!\n",
              d8_dec.c_str());

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_bits));
  CUDA_CHECK(cudaFree(d_tbl));
  CUDA_CHECK(cudaFree(d_trans_cls));
  CUDA_CHECK(cudaFree(d_cur));
  CUDA_CHECK(cudaFree(d_prune));
  CUDA_CHECK(cudaFree(d_hm_out));
  CUDA_CHECK(cudaFree(d_df2));
  CUDA_CHECK(cudaFree(d_splice));
  CUDA_CHECK(cudaFree(d_acc));
  CUDA_CHECK(cudaFree(d_resamp));
  CUDA_CHECK(cudaFree(d_commit));
}

// =============================================================================
// GATE 4: TP=4 264 B/slot 64-Bin Log-Histogram top_p=0.95 (+ min_p) Exact Parity
// =============================================================================

static void run_gate4_tp4_loghist_top_p_parity() {
  std::printf("\n=== GATE 4: TP=4 64-Bin Log-Histogram (264 B/slot) top_p=0.95 Exact Parity ===\n");
  constexpr int32_t TP = 4;
  constexpr int32_t M  = 64;
  constexpr int32_t V_SHARD = kVocabSize / TP; // 50,512 exact!
  static_assert(V_SHARD * TP == kVocabSize, "V=202,048 must divide cleanly by TP=4");

  // Build M=64 diverse realistic LLM rows across V=202,048
  std::vector<float> h_global(static_cast<size_t>(M) * kVocabSize);
  std::vector<float> h_shards[TP];
  for (int r = 0; r < TP; ++r) h_shards[r].resize(static_cast<size_t>(M) * V_SHARD);

  std::mt19937 rng(8085);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int32_t m = 0; m < M; ++m) {
    const int regime = m % 4;
    for (int32_t v = 0; v < kVocabSize; ++v) {
      float z = 0.0f;
      if (regime == 0) {
        // Zipfian sharp LLM distribution (peaks spread across all 4 TP shards!)
        const int32_t perm_v = (v * 2654435761u) % kVocabSize;
        z = -2.2f * std::log1p(static_cast<float>(perm_v) * 0.08f) + 0.6f * nd(rng);
      } else if (regime == 1) {
        // Multi-modal top-50 nucleus scattered across all 4 ranks
        z = -4.0f + 1.1f * nd(rng);
        if ((v + m * 17) % 4096 == 0) z = 6.5f + 1.5f * nd(rng);
      } else if (regime == 2) {
        // Broad flat-ish distribution (large nucleus!)
        z = 1.6f * nd(rng);
      } else {
        // Peaked top-3 + long tail + shifted offset
        z = -20.0f + 0.9f * nd(rng);
        if (v == (m * 50513) % kVocabSize)      z = -6.0f;
        if (v == (m * 50513 + 70001) % kVocabSize) z = -6.4f;
        if (v == (m * 50513 + 140003) % kVocabSize) z = -7.1f;
      }
      h_global[static_cast<size_t>(m) * kVocabSize + v] = z;
      const int r = v / V_SHARD;
      const int vloc = v % V_SHARD;
      h_shards[r][static_cast<size_t>(m) * V_SHARD + vloc] = z;
    }
  }

  float*           d_shards[TP] = {};
  TpLogHist64Slot* d_rank_slots = nullptr; // [TP, M] -> 4 * 64 * 528 B = 132.0 KiB (FP64!)
  TpNucleusState*  d_nuc_state  = nullptr; // [M]
  uint32_t*        d_tau_keys   = nullptr; // [M]
  uint64_t*        d_rank_keys  = nullptr; // [TP, M] -> 4 * 512 B = 2 KiB
  uint64_t*        d_glob_keys  = nullptr; // [M] -> 512 B!
  ExpRacePair*     d_cta_race   = nullptr; // [M, 4] exact per-CTA FP64 pairs
  ExpRacePair*     d_rank_pairs = nullptr; // [TP, M] exact 16B/row -> 1 KiB @ M=64!
  ExpRacePair*     d_glob_pairs = nullptr; // [M]
  int32_t*         d_glob_toks  = nullptr; // [M]
  uint32_t*        d_abs_pos    = nullptr; // [M]

  std::vector<uint32_t> h_abs_pos(M);
  for (int32_t m = 0; m < M; ++m) h_abs_pos[m] = 4096u + static_cast<uint32_t>(m);

  for (int r = 0; r < TP; ++r) {
    CUDA_CHECK(cudaMalloc(&d_shards[r], h_shards[r].size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_shards[r], h_shards[r].data(), h_shards[r].size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  CUDA_CHECK(cudaMalloc(&d_rank_slots, static_cast<size_t>(TP) * M * sizeof(TpLogHist64Slot)));
  CUDA_CHECK(cudaMalloc(&d_nuc_state,  M * sizeof(TpNucleusState)));
  CUDA_CHECK(cudaMalloc(&d_tau_keys,   M * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_rank_keys,  static_cast<size_t>(TP) * M * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_glob_keys,  M * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_cta_race,   static_cast<size_t>(M) * 4 * sizeof(ExpRacePair)));
  CUDA_CHECK(cudaMalloc(&d_rank_pairs, static_cast<size_t>(TP) * M * sizeof(ExpRacePair)));
  CUDA_CHECK(cudaMalloc(&d_glob_pairs, M * sizeof(ExpRacePair)));
  CUDA_CHECK(cudaMalloc(&d_glob_toks,  M * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_abs_pos,    M * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_abs_pos, h_abs_pos.data(), M * sizeof(uint32_t), cudaMemcpyHostToDevice));

  // Also allocate a HierMask-202K mask for Case 4C
  std::vector<uint16_t> h_hm_cls(kVocabSize);
  std::vector<HierMaskNode128B> h_hm_nodes(M);
  std::vector<uint8_t> h_hm_flat(static_cast<size_t>(M) * kVocabSize, 0u);
  for (int32_t v = 0; v < kVocabSize; ++v) h_hm_cls[v] = static_cast<uint16_t>(v % 1024);
  for (int32_t m = 0; m < M; ++m) {
    for (int w = 0; w < kHierStaticWords; ++w) h_hm_nodes[m].class_active[w] = (w < 8) ? 0xAAAAAAAAu : 0x55555555u;
    for (int32_t v = 0; v < kVocabSize; ++v) {
      const uint16_t c = h_hm_cls[v];
      h_hm_flat[static_cast<size_t>(m) * kVocabSize + v] =
          static_cast<uint8_t>((h_hm_nodes[m].class_active[c >> 5] >> (c & 31)) & 1u);
    }
  }
  uint16_t*         d_hm_cls   = nullptr;
  HierMaskNode128B* d_hm_nodes = nullptr;
  CUDA_CHECK(cudaMalloc(&d_hm_cls,   kHierTokenClassBytes));
  CUDA_CHECK(cudaMalloc(&d_hm_nodes, M * sizeof(HierMaskNode128B)));
  CUDA_CHECK(cudaMemcpy(d_hm_cls,   h_hm_cls.data(), kHierTokenClassBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_hm_nodes, h_hm_nodes.data(), M * sizeof(HierMaskNode128B), cudaMemcpyHostToDevice));

  auto run_tp4_case = [&](const char* label, double T, float top_p, float min_p, bool use_hm) {
    const double inv_t = 1.0 / T;
    HierMask202KView hm{};
    const HierMaskNode128B* nm_ptr = nullptr;
    if (use_hm) {
      hm.token_class = d_hm_cls;
      hm.vocab_size  = kVocabSize;
      nm_ptr         = d_hm_nodes;
    }

    // Round 1: Coarse 264 B/slot log-histogram on each of the 4 TP ranks -> TP=4 merge
    for (int r = 0; r < TP; ++r) {
      k_tp_loghist64_coarse<<<M, 256>>>(
          d_shards[r], M, V_SHARD, r * V_SHARD, inv_t, hm, nm_ptr,
          d_rank_slots + static_cast<size_t>(r) * M);
    }
    k_tp_loghist64_merge_coarse<<<M, 64>>>(d_rank_slots, TP, M, T, top_p, min_p, d_nuc_state);

    // Zoom rounds (64x shrinkage per 264 B/slot round -> 1-ULP exact tau_key!)
    const int n_zooms = (min_p > 0.0f) ? 6 : 5;
    for (int z = 0; z < n_zooms; ++z) {
      for (int r = 0; r < TP; ++r) {
        k_tp_loghist64_zoom<<<M, 256>>>(
            d_shards[r], M, V_SHARD, r * V_SHARD, inv_t, hm, nm_ptr, d_nuc_state,
            d_rank_slots + static_cast<size_t>(r) * M);
      }
      const int refresh_z = (min_p > 0.0f && z == 0) ? 1 : 0;
      k_tp_loghist64_merge_zoom<<<M, 32>>>(
          d_rank_slots, TP, M, top_p, refresh_z, d_nuc_state, d_tau_keys);
    }

    // Per-rank exact 16B ExpRacePair filtered by global tau_key -> 1 KiB @ M=64 AllReduce!
    CUDA_CHECK(cudaMemset(d_rank_keys, 0, static_cast<size_t>(TP) * M * sizeof(uint64_t)));
    const uint64_t seed = 0x55AA12349876CAFEULL;
    const uint32_t tag  = 0x42u;
    dim3 g_samp(4, M);
    for (int r = 0; r < TP; ++r) {
      k_lm_unified_epilogue_sample<false><<<g_samp, 256>>>(
          d_shards[r], M, V_SHARD, r * V_SHARD, 0.0f, inv_t, seed, d_abs_pos, tag,
          hm, nm_ptr, d_tau_keys, nullptr, d_rank_keys + static_cast<size_t>(r) * M, d_cta_race);
      k_lm_unified_finalize<<<M, 32>>>(
          nullptr, M, 4, kVocabSize, nullptr, nullptr, nullptr, nullptr,
          d_cta_race, d_rank_pairs + static_cast<size_t>(r) * M);
    }
    k_tp_allreduce_exp_race_exact<<<(M + 255) / 256, 256>>>(
        d_rank_pairs, TP, M, d_glob_pairs, d_glob_toks, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> h_tau(M);
    std::vector<int32_t>  h_toks(M);
    std::vector<TpNucleusState> h_st(M);
    CUDA_CHECK(cudaMemcpy(h_tau.data(),  d_tau_keys,  M * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_toks.data(), d_glob_toks, M * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st.data(),   d_nuc_state, M * sizeof(TpNucleusState), cudaMemcpyDeviceToHost));

    int32_t tau_exact = 0, tok_exact = 0, nuc_exact = 0;
    double max_mass_err = 0.0;
    for (int32_t m = 0; m < M; ++m) {
      const float* row = h_global.data() + static_cast<size_t>(m) * kVocabSize;
      const uint8_t* mptr = use_hm ? (h_hm_flat.data() + static_cast<size_t>(m) * kVocabSize) : nullptr;
      const uint32_t ref_tau = cpu_tp1_exact_tau_key(row, kVocabSize, T, top_p, min_p, mptr);
      const int32_t  ref_tok = cpu_tp1_exp_race_sample(row, kVocabSize, inv_t, seed,
                                                       h_abs_pos[m], tag, ref_tau, mptr);
      if (h_tau[m] == ref_tau) ++tau_exact;
      if (h_toks[m] == ref_tok) ++tok_exact;

      // Verify exact kept nucleus token set match (even if tau falls in empty gap between logits!)
      bool set_match = true;
      double m_tp4 = 0.0, m_tp1 = 0.0;
      const double zmax = static_cast<double>(h_st[m].z_max_global);
      for (int32_t v = 0; v < kVocabSize; ++v) {
        if (mptr && !mptr[v]) continue;
        const uint32_t kv = float_to_ord_u32(row[v]);
        const bool in4 = (kv >= h_tau[m]);
        const bool in1 = (kv >= ref_tau);
        if (in4 != in1) set_match = false;
        if (in4) m_tp4 += std::exp((static_cast<double>(row[v]) - zmax) * inv_t);
        if (in1) m_tp1 += std::exp((static_cast<double>(row[v]) - zmax) * inv_t);
      }
      if (set_match) ++nuc_exact;
      const double denom = std::max(1e-12, static_cast<double>(h_st[m].Z_global));
      max_mass_err = std::max(max_mass_err, std::fabs(m_tp4 - m_tp1) / denom);
    }

    std::printf("  %-34s nucleus_set=%d/%d tau_key=%d/%d sampled_tok=%d/%d max_mass_err=%.2e\n",
                label, nuc_exact, M, tau_exact, M, tok_exact, M, max_mass_err);
    CHECK_TRUE(nuc_exact == M && tok_exact == M,
               "TP=4 vs TP=1 parity failed on %s: nuc=%d/%d tok=%d/%d", label, nuc_exact, M, tok_exact, M);
  };

  std::printf("  Packet contracts: TpLogHist64Slot=%zu B/slot (FP64!) | Exact ExpRacePair AllReduce @ M=64 = %zu B\n",
              sizeof(TpLogHist64Slot), static_cast<size_t>(M) * sizeof(ExpRacePair));
  run_tp4_case("4A. top_p=0.95 (T=0.8)",             0.8, 0.95f, 0.00f, false);
  run_tp4_case("4B. top_p=0.95 + min_p=0.05 (T=0.8)", 0.8, 0.95f, 0.05f, false);
  run_tp4_case("4C. top_p=0.95 + HierMask-202K",     0.8, 0.95f, 0.00f, true);

  for (int r = 0; r < TP; ++r) CUDA_CHECK(cudaFree(d_shards[r]));
  CUDA_CHECK(cudaFree(d_rank_slots));
  CUDA_CHECK(cudaFree(d_nuc_state));
  CUDA_CHECK(cudaFree(d_tau_keys));
  CUDA_CHECK(cudaFree(d_rank_keys));
  CUDA_CHECK(cudaFree(d_glob_keys));
  CUDA_CHECK(cudaFree(d_cta_race));
  CUDA_CHECK(cudaFree(d_rank_pairs));
  CUDA_CHECK(cudaFree(d_glob_pairs));
  CUDA_CHECK(cudaFree(d_glob_toks));
  CUDA_CHECK(cudaFree(d_abs_pos));
  CUDA_CHECK(cudaFree(d_hm_cls));
  CUDA_CHECK(cudaFree(d_hm_nodes));
}

// Helper kernel to unit-test HierMask-202K out-of-bounds guards (0B spill!)
__global__ __launch_bounds__(32, 4)
void k_test_hier_mask_oob_guard(
    HierMask202KView hm,
    const HierMaskNode128B* __restrict__ node_mask,
    int32_t* __restrict__ out_flags) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t my_w = hier_mask_load_warp_word(node_mask, lane);
  // Test valid v=0, negative v=-1, exact boundary v=vocab_size, and far OOB v=vocab_size+1000
  const int32_t test_v = (lane == 0) ? 0
                       : (lane == 1) ? -1
                       : (lane == 2) ? hm.vocab_size
                                     : (hm.vocab_size + 1000 + lane);
  const bool ok_w = hier_mask_is_allowed_warp(my_w, hm, test_v);
  if (lane < 4) {
    out_flags[lane] = ok_w ? 1 : 0;
  }
  if (lane == 0) {
    out_flags[4] = hier_mask_is_allowed_scalar(node_mask, hm, 0) ? 1 : 0;
    out_flags[5] = hier_mask_is_allowed_scalar(node_mask, hm, -1) ? 1 : 0;
    out_flags[6] = hier_mask_is_allowed_scalar(node_mask, hm, hm.vocab_size) ? 1 : 0;
    out_flags[7] = hier_mask_is_allowed_scalar(node_mask, hm, hm.vocab_size + 777) ? 1 : 0;
  }
}

// =============================================================================
// GATE 5: Wave 8 Adversarial Regression Suite
//   Explicitly tests EVERY fixed P0/P1/P2 bug in lm_unified.cuh & warp_pda.cuh!
// =============================================================================

static void run_gate5_wave8_hardening_regressions() {
  std::printf("\n=== GATE 5: Wave 8 Adversarial Regressions ===\n");
  HierMask202KView no_mask{};

  // --- REG-LM-1: 44-bit key truncation collision vs exact 64-bit ExpRacePair ---
  {
    // Find a (seed, abs_pos, tag) + logit pair where tok_hi=150000 beats tok_lo=10 strictly in
    // full FP64 by ~2^-38 (< 2^-32 truncation), so 44-bit pack_exp_race_key64 COLLIDES and
    // wrongly picks tok_lo=10, while exact 16B ExpRacePair picks tok_hi=150000 across TP=1 & TP=4!
    constexpr int32_t TP = 4;
    constexpr int32_t V_SHARD = kVocabSize / TP;  // 50,512
    constexpr int32_t tok_lo = 10;                // rank 0
    constexpr int32_t tok_hi = 150000;            // rank 2
    const uint64_t seed = 0xFAB1E1234ULL;
    const uint32_t tag  = 0x19u;
    uint32_t pos = 77u;
    float z_lo = 10.0f, z_hi = 11.0f;
    double inv_t = 1.0, sc_lo = 0.0, sc_hi = 0.0;
    bool found_collision = false;
    for (uint32_t cand_pos = 77u; cand_pos < 200u; ++cand_pos) {
      const double g_lo = exp_race_neg_log_e_f64(philox_u64(seed, cand_pos, static_cast<uint32_t>(tok_lo), tag));
      const double g_hi = exp_race_neg_log_e_f64(philox_u64(seed, cand_pos, static_cast<uint32_t>(tok_hi), tag));
      const double diff_g = g_lo - g_hi + 2.5e-11;
      if (std::fabs(diff_g) < 0.05) continue;
      z_lo = 10.0f;
      z_hi = (diff_g > 0.0) ? 11.0f : 9.0f;
      inv_t = diff_g / static_cast<double>(z_hi - z_lo);
      sc_lo = static_cast<double>(z_lo) * inv_t + g_lo;
      sc_hi = static_cast<double>(z_hi) * inv_t + g_hi;
      const uint64_t k_lo = pack_exp_race_key64(sc_lo, static_cast<uint32_t>(tok_lo));
      const uint64_t k_hi = pack_exp_race_key64(sc_hi, static_cast<uint32_t>(tok_hi));
      if (sc_hi > sc_lo && (sc_hi - sc_lo) < 1e-10 && k_lo > k_hi) {
        pos = cand_pos;
        found_collision = true;
        break;
      }
    }
    CHECK_TRUE(found_collision, "Expected to construct 44-bit packed key collision on 2^-35 gap");

    std::vector<float> h_row(kVocabSize, -1e9f);
    h_row[tok_lo] = z_lo;
    h_row[tok_hi] = z_hi;

    float* d_row = nullptr;
    uint32_t* d_pos = nullptr;
    ExpRacePair *d_cta1 = nullptr, *d_cta16 = nullptr, *d_rp = nullptr, *d_gp = nullptr;
    int32_t* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row, kVocabSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cta1, 1 * sizeof(ExpRacePair)));
    CUDA_CHECK(cudaMalloc(&d_cta16, 16 * sizeof(ExpRacePair)));
    CUDA_CHECK(cudaMalloc(&d_rp, TP * sizeof(ExpRacePair)));
    CUDA_CHECK(cudaMalloc(&d_gp, sizeof(ExpRacePair)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_row, h_row.data(), kVocabSize * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(uint32_t), cudaMemcpyHostToDevice));

    // TP=1 (1 CTA)
    k_lm_unified_epilogue_sample<false><<<dim3(1, 1), 256>>>(
        d_row, 1, kVocabSize, 0, 0.0f, inv_t, seed, d_pos, tag, no_mask, nullptr, nullptr, nullptr, nullptr, d_cta1);
    k_lm_unified_finalize<<<1, 32>>>(nullptr, 1, 1, kVocabSize, nullptr, nullptr, d_tok, nullptr, d_cta1, nullptr);
    int32_t got_tp1_1 = -1;
    CUDA_CHECK(cudaMemcpy(&got_tp1_1, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));

    // TP=1 (16 CTAs)
    k_lm_unified_epilogue_sample<false><<<dim3(16, 1), 256>>>(
        d_row, 1, kVocabSize, 0, 0.0f, inv_t, seed, d_pos, tag, no_mask, nullptr, nullptr, nullptr, nullptr, d_cta16);
    k_lm_unified_finalize<<<1, 32>>>(nullptr, 1, 16, kVocabSize, nullptr, nullptr, d_tok, nullptr, d_cta16, nullptr);
    int32_t got_tp1_16 = -1;
    CUDA_CHECK(cudaMemcpy(&got_tp1_16, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));

    // TP=4 (4 CTAs/rank)
    for (int r = 0; r < TP; ++r) {
      k_lm_unified_epilogue_sample<false><<<dim3(4, 1), 256>>>(
          d_row + r * V_SHARD, 1, V_SHARD, r * V_SHARD, 0.0f, inv_t, seed, d_pos, tag,
          no_mask, nullptr, nullptr, nullptr, nullptr, d_cta16);
      k_lm_unified_finalize<<<1, 32>>>(nullptr, 1, 4, kVocabSize, nullptr, nullptr, nullptr, nullptr, d_cta16, d_rp + r);
    }
    k_tp_allreduce_exp_race_exact<<<1, 32>>>(d_rp, TP, 1, d_gp, d_tok, nullptr);
    int32_t got_tp4 = -1;
    CUDA_CHECK(cudaMemcpy(&got_tp4, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));

    CHECK_TRUE(got_tp1_1 == tok_hi && got_tp1_16 == tok_hi && got_tp4 == tok_hi,
               "REG-LM-1 exact ExpRacePair failed on 2^-35 gap: tp1_1=%d tp1_16=%d tp4=%d exp=%d",
               got_tp1_1, got_tp1_16, got_tp4, tok_hi);
    std::printf("  [REG-LM-1] exact 64-bit ExpRacePair (gap=%.2e, 44b-key collided): TP1(1)=%d TP1(16)=%d TP4=%d -> PASS\n",
                sc_hi - sc_lo, got_tp1_1, got_tp1_16, got_tp4);

    // --- REG-LM-2: Mandatory abs_pos_arr refuses step-correlated sampling ---
    uint64_t* d_key0 = nullptr;
    SpecTrVerifyOut* d_sp_null = nullptr;
    CUDA_CHECK(cudaMalloc(&d_key0, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_sp_null, sizeof(SpecTrVerifyOut)));
    CUDA_CHECK(cudaMemset(d_key0, 0, sizeof(uint64_t)));
    k_lm_unified_epilogue_sample<false><<<dim3(1, 1), 256>>>(
        d_row, 1, kVocabSize, 0, 0.0f, inv_t, seed, nullptr /* MUST refuse! */, tag,
        no_mask, nullptr, nullptr, nullptr, d_key0, d_cta1);
    k_lm_unified_finalize<<<1, 32>>>(nullptr, 1, 1, kVocabSize, d_key0, nullptr, d_tok, nullptr, d_cta1, d_gp);
    k_spectr_verify_sparse<<<1, 256>>>(
        d_row, 1, kVocabSize, inv_t, nullptr, 0, seed, nullptr /* MUST refuse! */, tag, no_mask, nullptr, d_sp_null);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t got_k0 = 1ULL;
    ExpRacePair got_p0{};
    int32_t got_t0 = 0;
    SpecTrVerifyOut got_sp0{};
    CUDA_CHECK(cudaMemcpy(&got_k0, d_key0, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_p0, d_gp, sizeof(ExpRacePair), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_t0, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_sp0, d_sp_null, sizeof(SpecTrVerifyOut), cudaMemcpyDeviceToHost));
    CHECK_TRUE(got_k0 == 0ULL && got_p0.valid == 0 && got_t0 == -1 && got_sp0.out_token == -1,
               "REG-LM-2 nullptr abs_pos_arr was NOT rejected (k=%llu valid=%d tok=%d sp=%d)",
               static_cast<unsigned long long>(got_k0), got_p0.valid, got_t0, got_sp0.out_token);
    std::printf("  [REG-LM-2] mandatory abs_pos_arr guard (nullptr -> refuse sample): PASS\n");

    CUDA_CHECK(cudaFree(d_key0));
    CUDA_CHECK(cudaFree(d_sp_null));
    CUDA_CHECK(cudaFree(d_row));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_cta1));
    CUDA_CHECK(cudaFree(d_cta16));
    CUDA_CHECK(cudaFree(d_rp));
    CUDA_CHECK(cudaFree(d_gp));
    CUDA_CHECK(cudaFree(d_tok));
  }

  // --- REG-LM-3 & REG-LM-4: softcap=30, T<=0, FP64 boundary TP=4 parity ---
  {
    constexpr int32_t TP = 4;
    constexpr int32_t V_SHARD = kVocabSize / TP;
    constexpr int32_t M_REG = 3;
    std::vector<float> h_glob(static_cast<size_t>(M_REG) * kVocabSize, -50.0f);
    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 25.0f);
    // Row 0: large raw logits [-80, +120] where softcap=30 strongly compresses peaks!
    for (int32_t v = 0; v < kVocabSize; ++v) {
      h_glob[0 * kVocabSize + v] = -40.0f + nd(rng);
    }
    h_glob[0 * kVocabSize + 100]    = 120.0f;  // tanh(4) * 30 = 29.9799
    h_glob[0 * kVocabSize + 60000]  = 45.0f;   // tanh(1.5)*30 = 27.1544
    h_glob[0 * kVocabSize + 120000] = 44.0f;   // tanh(1.47)*30 = 26.976
    h_glob[0 * kVocabSize + 180000] = 43.0f;
    // Row 1: greedy T=0.0 test (unique max at rank 3!)
    for (int32_t v = 0; v < kVocabSize; ++v) h_glob[1 * kVocabSize + v] = -5.0f;
    h_glob[1 * kVocabSize + 190000] = 42.5f;
    // Row 2: tight FP32-drift boundary across TP=4 ranks!
    // 1 peak token on rank 0 (z=0.0 -> w=1.0), 1 boundary token on rank 1 (z=log(1e-6)),
    // and 100,000 tiny equal tokens on ranks 2 & 3 (z=log(1e-9) -> total tail = 1e-4) -> Z = 1.000101!
    const float z_bnd  = std::log(1.0e-6f);
    const float z_tail = std::log(1.0e-9f);
    for (int32_t v = 0; v < kVocabSize; ++v) h_glob[2 * kVocabSize + v] = -80.0f;
    h_glob[2 * kVocabSize + 5] = 0.0f;            // rank 0: w = 1.0
    h_glob[2 * kVocabSize + V_SHARD + 7] = z_bnd; // rank 1: w = 1e-6
    for (int32_t v = 2 * V_SHARD; v < 2 * V_SHARD + 100000; ++v) {
      h_glob[2 * kVocabSize + v] = z_tail;        // ranks 2 & 3: 100,000 * 1e-9 = 1e-4
    }

    float* d_sh[TP] = {};
    for (int r = 0; r < TP; ++r) {
      std::vector<float> sh(static_cast<size_t>(M_REG) * V_SHARD);
      for (int m = 0; m < M_REG; ++m) {
        std::memcpy(&sh[m * V_SHARD], &h_glob[m * kVocabSize + r * V_SHARD], V_SHARD * sizeof(float));
      }
      CUDA_CHECK(cudaMalloc(&d_sh[r], sh.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_sh[r], sh.data(), sh.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    TpLogHist64Slot* d_slots = nullptr;
    TpNucleusState*  d_st    = nullptr;
    uint32_t*        d_tau   = nullptr;
    uint32_t*        d_pos   = nullptr;
    ExpRacePair *d_cr = nullptr, *d_rp = nullptr, *d_gp = nullptr;
    int32_t* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slots, TP * M_REG * sizeof(TpLogHist64Slot)));
    CUDA_CHECK(cudaMalloc(&d_st, M_REG * sizeof(TpNucleusState)));
    CUDA_CHECK(cudaMalloc(&d_tau, M_REG * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, M_REG * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cr, M_REG * 4 * sizeof(ExpRacePair)));
    CUDA_CHECK(cudaMalloc(&d_rp, TP * M_REG * sizeof(ExpRacePair)));
    CUDA_CHECK(cudaMalloc(&d_gp, M_REG * sizeof(ExpRacePair)));
    CUDA_CHECK(cudaMalloc(&d_tok, M_REG * sizeof(int32_t)));
    uint32_t h_pos[M_REG] = {301u, 302u, 303u};
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));

    // Subtest 3a: Row 0 with softcap = 30.0f, T = 1.0, top_p = 0.90f
    const float sc = 30.0f;
    for (int r = 0; r < TP; ++r) {
      k_tp_loghist64_coarse<<<1, 256>>>(d_sh[r], 1, V_SHARD, r * V_SHARD, 1.0, no_mask, nullptr, d_slots + r, sc);
    }
    k_tp_loghist64_merge_coarse<<<1, 64>>>(d_slots, TP, 1, 1.0, 0.90f, 0.0f, d_st);
    for (int z = 0; z < 5; ++z) {
      for (int r = 0; r < TP; ++r) {
        k_tp_loghist64_zoom<<<1, 256>>>(d_sh[r], 1, V_SHARD, r * V_SHARD, 1.0, no_mask, nullptr, d_st, d_slots + r, sc);
      }
      k_tp_loghist64_merge_zoom<<<1, 32>>>(d_slots, TP, 1, 0.90f, 0, d_st, d_tau);
    }
    for (int r = 0; r < TP; ++r) {
      k_lm_unified_epilogue_sample<false><<<dim3(4, 1), 256>>>(
          d_sh[r], 1, V_SHARD, r * V_SHARD, sc, 1.0, 0x50F7ULL, d_pos, 1u, no_mask, nullptr, d_tau, nullptr, nullptr, d_cr);
      k_lm_unified_finalize<<<1, 32>>>(nullptr, 1, 4, kVocabSize, nullptr, nullptr, nullptr, nullptr, d_cr, d_rp + r);
    }
    k_tp_allreduce_exp_race_exact<<<1, 32>>>(d_rp, TP, 1, d_gp, d_tok, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t got_tau_sc = 0;
    int32_t  got_tok_sc = -1;
    CUDA_CHECK(cudaMemcpy(&got_tau_sc, d_tau, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_tok_sc, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const uint32_t ref_tau_sc = cpu_tp1_exact_tau_key(h_glob.data(), kVocabSize, 1.0, 0.90f, 0.0f, nullptr, sc);
    const int32_t  ref_tok_sc = cpu_tp1_exp_race_sample(h_glob.data(), kVocabSize, 1.0, 0x50F7ULL, h_pos[0], 1u, ref_tau_sc, nullptr, sc);
    CHECK_TRUE(got_tau_sc == ref_tau_sc && got_tok_sc == ref_tok_sc,
               "REG-LM-3a softcap=30 mismatch: tau=%u vs %u, tok=%d vs %d", got_tau_sc, ref_tau_sc, got_tok_sc, ref_tok_sc);

    // Subtest 3b: Row 1 with temperature = 0.0 (greedy limit -> zero NaN/Inf, exact z_max_global key!)
    for (int r = 0; r < TP; ++r) {
      k_tp_loghist64_coarse<<<1, 256>>>(d_sh[r] + V_SHARD, 1, V_SHARD, r * V_SHARD, 0.0, no_mask, nullptr, d_slots + r, 0.0f);
    }
    k_tp_loghist64_merge_coarse<<<1, 64>>>(d_slots, TP, 1, 0.0, 0.95f, 0.05f, d_st);
    k_tp_loghist64_merge_zoom<<<1, 32>>>(d_slots, TP, 1, 0.95f, 0, d_st, d_tau);
    CUDA_CHECK(cudaDeviceSynchronize());
    TpNucleusState st_t0{};
    uint32_t tau_t0 = 0;
    CUDA_CHECK(cudaMemcpy(&st_t0, d_st, sizeof(TpNucleusState), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tau_t0, d_tau, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(st_t0.converged == 1u && tau_t0 == float_to_ord_u32(42.5f) && std::isfinite(st_t0.Z_global),
               "REG-LM-3b T=0 guard failed: conv=%u tau=%u exp=%u", st_t0.converged, tau_t0, float_to_ord_u32(42.5f));

    // Subtest 4: Row 2 FP64 tight-boundary TP=4 vs TP=1 parity (top_p = 0.9999005f crosses right at z_bnd!)
    // Z = 1.0 + 1e-6 + 1e-4 = 1.000101; peak=1.0 (0.99989901 of Z), peak+bnd=1.000001 (0.99990001 of Z)!
    const float tight_top_p = 0.9998995f;  // strictly between 1.0/Z and (1.0+1e-6)/Z -> MUST stop at z_bnd!
    for (int r = 0; r < TP; ++r) {
      k_tp_loghist64_coarse<<<1, 256>>>(d_sh[r] + 2 * V_SHARD, 1, V_SHARD, r * V_SHARD, 1.0, no_mask, nullptr, d_slots + r, 0.0f);
    }
    k_tp_loghist64_merge_coarse<<<1, 64>>>(d_slots, TP, 1, 1.0, tight_top_p, 0.0f, d_st);
    for (int z = 0; z < 6; ++z) {
      for (int r = 0; r < TP; ++r) {
        k_tp_loghist64_zoom<<<1, 256>>>(d_sh[r] + 2 * V_SHARD, 1, V_SHARD, r * V_SHARD, 1.0, no_mask, nullptr, d_st, d_slots + r, 0.0f);
      }
      k_tp_loghist64_merge_zoom<<<1, 32>>>(d_slots, TP, 1, tight_top_p, 0, d_st, d_tau);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t tau_fp64 = 0;
    CUDA_CHECK(cudaMemcpy(&tau_fp64, d_tau, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const uint32_t ref_tau_fp64 = cpu_tp1_exact_tau_key(h_glob.data() + 2 * kVocabSize, kVocabSize, 1.0, tight_top_p, 0.0f);
    CHECK_TRUE(tau_fp64 == ref_tau_fp64 && tau_fp64 == float_to_ord_u32(z_bnd),
               "REG-LM-4 FP64 tight boundary mismatch: got=%u ref=%u z_bnd=%u",
               tau_fp64, ref_tau_fp64, float_to_ord_u32(z_bnd));
    std::printf("  [REG-LM-3/4] (softcap=30, T=0 guard, FP64 528B tight TP=4 parity): PASS\n");

    for (int r = 0; r < TP; ++r) CUDA_CHECK(cudaFree(d_sh[r]));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_st));
    CUDA_CHECK(cudaFree(d_tau));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_cr));
    CUDA_CHECK(cudaFree(d_rp));
    CUDA_CHECK(cudaFree(d_gp));
    CUDA_CHECK(cudaFree(d_tok));
  }

  // --- REG-LM-5: SpecTr union overflow + duplicate/truncated support ---
  {
    // 5a. Union table overflow test: 4 stages x 32 disjoint tokens = 128 support tokens + out-of-support draft_tok!
    // Target puts mass on tokens 0..127 (each p=1/256) and token 500 (p=0.5).
    // Each stage k proposes 32 disjoint tokens with q(v) = 1/32 (so S*q(v) >= 0.5/32 > 1/256 -> zeroes ALL 128!),
    // with out-of-support draft_tok = 900 + k (so every stage rejects cleanly -> residual MUST be 100% token 500!).
    constexpr int32_t V_SP = 1024;
    constexpr int32_t B_SP = 64;
    std::vector<float> h_log_sp(static_cast<size_t>(B_SP) * V_SP, -100.0f);
    for (int b = 0; b < B_SP; ++b) {
      for (int v = 0; v < 128; ++v) h_log_sp[b * V_SP + v] = 0.0f;
      h_log_sp[b * V_SP + 500] = std::log(128.0f);  // p(500) = 0.5, p(0..127) = 0.5/128 = 1/256 each!
    }
    std::vector<SpecTrSparseProposal> h_pr(static_cast<size_t>(B_SP) * 4);
    std::memset(h_pr.data(), 0, h_pr.size() * sizeof(SpecTrSparseProposal));
    std::vector<uint32_t> h_pos(B_SP);
    for (int b = 0; b < B_SP; ++b) {
      h_pos[b] = 7000u + static_cast<uint32_t>(b);
      for (int k = 0; k < 4; ++k) {
        SpecTrSparseProposal& p = h_pr[b * 4 + k];
        p.draft_tok = 900 + k;  // out-of-support -> previously consumed extra union slots!
        p.n_support = 32;
        for (int j = 0; j < 32; ++j) {
          p.supp_ids[j]   = k * 32 + j;
          p.supp_probs[j] = 1.0f / 32.0f;
        }
      }
    }
    float* d_log_sp = nullptr;
    SpecTrSparseProposal* d_pr = nullptr;
    uint32_t* d_pos_sp = nullptr;
    SpecTrVerifyOut* d_out_sp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_log_sp, h_log_sp.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pr, h_pr.size() * sizeof(SpecTrSparseProposal)));
    CUDA_CHECK(cudaMalloc(&d_pos_sp, B_SP * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_sp, B_SP * sizeof(SpecTrVerifyOut)));
    CUDA_CHECK(cudaMemcpy(d_log_sp, h_log_sp.data(), h_log_sp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pr, h_pr.data(), h_pr.size() * sizeof(SpecTrSparseProposal), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_sp, h_pos.data(), B_SP * sizeof(uint32_t), cudaMemcpyHostToDevice));

    k_spectr_verify_sparse<<<B_SP, 256>>>(
        d_log_sp, B_SP, V_SP, 1.0, d_pr, 4, 0xBEEF5AULL, d_pos_sp, 1u, no_mask, nullptr, d_out_sp);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<SpecTrVerifyOut> got_5a(B_SP);
    CUDA_CHECK(cudaMemcpy(got_5a.data(), d_out_sp, B_SP * sizeof(SpecTrVerifyOut), cudaMemcpyDeviceToHost));
    for (int b = 0; b < B_SP; ++b) {
      CHECK_TRUE(got_5a[b].accepted_stage == -1 && got_5a[b].out_token == 500,
                 "REG-LM-5a union overflow leaked zeroed support token: b=%d tok=%d stage=%d",
                 b, got_5a[b].out_token, got_5a[b].accepted_stage);
    }

    // 5b. Duplicate supp_ids & invalid n_support > 32 & sum_q > 1
    // Target: p(17)=0.7, p(42)=0.2, p(99)=0.1.
    // Stage 0 has DUPLICATE id=17: [17:0.4, 17:0.4, 42:0.2] with draft_tok=42 (forced reject when p(42)=0.2, q=0.2? No, make draft_tok=999 out-of-support so stage 0 rejects!).
    // After dedup: q=[17:0.4, 42:0.2] (sum=0.6 <= 1.0) -> u(17) = 0.7 - 0.4 = 0.3, u(42) = 0, u(99) = 0.1!
    // Previously double-subtracted 17 -> u(17) = max(0, 0.7 - 0.8) = 0.0 -> token 17 was NEVER sampled (0%) instead of 75%!
    constexpr int32_t B_DUP = 1000;
    std::vector<float> h_log_dup(static_cast<size_t>(B_DUP) * 128, -100.0f);
    std::vector<SpecTrSparseProposal> h_pr_dup(static_cast<size_t>(B_DUP) * 3);
    std::memset(h_pr_dup.data(), 0, h_pr_dup.size() * sizeof(SpecTrSparseProposal));
    std::vector<uint32_t> h_pos_dup(B_DUP);
    for (int b = 0; b < B_DUP; ++b) {
      h_log_dup[b * 128 + 17] = std::log(0.7f);
      h_log_dup[b * 128 + 42] = std::log(0.2f);
      h_log_dup[b * 128 + 99] = std::log(0.1f);
      h_pos_dup[b] = 8000u + static_cast<uint32_t>(b);
      // Stage 0: duplicate supp_ids [17:0.4, 17:0.4, 42:0.2]
      SpecTrSparseProposal& p0 = h_pr_dup[b * 3 + 0];
      p0.draft_tok = 120;  // out-of-support so stage 0 always tests residual subtraction
      p0.n_support = 3;
      p0.supp_ids[0] = 17; p0.supp_probs[0] = 0.4f;
      p0.supp_ids[1] = 17; p0.supp_probs[1] = 0.4f;
      p0.supp_ids[2] = 42; p0.supp_probs[2] = 0.2f;
      // Stage 1: invalid truncated n_support = 64 > 32 -> MUST be skipped!
      SpecTrSparseProposal& p1 = h_pr_dup[b * 3 + 1];
      p1.draft_tok = 17;
      p1.n_support = 64;
      p1.supp_ids[0] = 17; p1.supp_probs[0] = 0.9f;
      // Stage 2: invalid unnormalized sum_q = 1.5 > 1.0 -> MUST be skipped!
      SpecTrSparseProposal& p2 = h_pr_dup[b * 3 + 2];
      p2.draft_tok = 99;
      p2.n_support = 2;
      p2.supp_ids[0] = 17; p2.supp_probs[0] = 0.8f;
      p2.supp_ids[1] = 99; p2.supp_probs[1] = 0.7f;
    }
    float* d_log_dup = nullptr;
    SpecTrSparseProposal* d_pr_dup = nullptr;
    uint32_t* d_pos_dup = nullptr;
    SpecTrVerifyOut* d_out_dup = nullptr;
    CUDA_CHECK(cudaMalloc(&d_log_dup, h_log_dup.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pr_dup, h_pr_dup.size() * sizeof(SpecTrSparseProposal)));
    CUDA_CHECK(cudaMalloc(&d_pos_dup, B_DUP * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_dup, B_DUP * sizeof(SpecTrVerifyOut)));
    CUDA_CHECK(cudaMemcpy(d_log_dup, h_log_dup.data(), h_log_dup.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pr_dup, h_pr_dup.data(), h_pr_dup.size() * sizeof(SpecTrSparseProposal), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_dup, h_pos_dup.data(), B_DUP * sizeof(uint32_t), cudaMemcpyHostToDevice));

    k_spectr_verify_sparse<<<B_DUP, 256>>>(
        d_log_dup, B_DUP, 128, 1.0, d_pr_dup, 3, 0xC0FFEEULL, d_pos_dup, 2u, no_mask, nullptr, d_out_dup);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<SpecTrVerifyOut> got_5b(B_DUP);
    CUDA_CHECK(cudaMemcpy(got_5b.data(), d_out_dup, B_DUP * sizeof(SpecTrVerifyOut), cudaMemcpyDeviceToHost));
    int32_t cnt17 = 0, cnt99 = 0, cnt_bad = 0;
    for (int b = 0; b < B_DUP; ++b) {
      CHECK_TRUE(got_5b[b].accepted_stage == -1, "Malformed stages 1/2 must be skipped!");
      if (got_5b[b].out_token == 17) ++cnt17;
      else if (got_5b[b].out_token == 99) ++cnt99;
      else ++cnt_bad;
    }
    const double frac17 = static_cast<double>(cnt17) / static_cast<double>(B_DUP);
    CHECK_TRUE(cnt_bad == 0 && frac17 > 0.68 && frac17 < 0.82,
               "REG-LM-5b duplicate/invalid support failed: cnt17=%d cnt99=%d bad=%d (expected ~750/250)",
               cnt17, cnt99, cnt_bad);
    std::printf("  [REG-LM-5] SpecTr (union=132, dedup frac17=%.3f~0.75, skip n>32/sum>1, O(1) hash): PASS\n",
                frac17);

    CUDA_CHECK(cudaFree(d_log_sp)); CUDA_CHECK(cudaFree(d_pr)); CUDA_CHECK(cudaFree(d_pos_sp)); CUDA_CHECK(cudaFree(d_out_sp));
    CUDA_CHECK(cudaFree(d_log_dup)); CUDA_CHECK(cudaFree(d_pr_dup)); CUDA_CHECK(cudaFree(d_pos_dup)); CUDA_CHECK(cudaFree(d_out_dup));
  }

  // --- REG-LM-6: HierMask-202K strict global_v bounds checks ---
  {
    std::vector<uint16_t> h_cls(128, 0u);
    HierMaskNode128B h_nm{};
    std::memset(&h_nm, 0xFF, sizeof(h_nm));
    uint16_t* d_cls = nullptr;
    HierMaskNode128B* d_nm = nullptr;
    int32_t* d_fl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cls, 128 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_nm, sizeof(HierMaskNode128B)));
    CUDA_CHECK(cudaMalloc(&d_fl, 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_cls, h_cls.data(), 128 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nm, &h_nm, sizeof(HierMaskNode128B), cudaMemcpyHostToDevice));
    HierMask202KView hm{d_cls, 128, {}};
    k_test_hier_mask_oob_guard<<<1, 32>>>(hm, d_nm, d_fl);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t h_fl[8] = {};
    CUDA_CHECK(cudaMemcpy(h_fl, d_fl, sizeof(h_fl), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_fl[0] == 1 && h_fl[1] == 0 && h_fl[2] == 0 && h_fl[3] == 0 &&
               h_fl[4] == 1 && h_fl[5] == 0 && h_fl[6] == 0 && h_fl[7] == 0,
               "REG-LM-6 HierMask bounds check failed!");
    std::printf("  [REG-LM-6] HierMask warp+scalar OOB guard (v=-1, v=V, v>V -> false): PASS\n");
    CUDA_CHECK(cudaFree(d_cls)); CUDA_CHECK(cudaFree(d_nm)); CUDA_CHECK(cudaFree(d_fl));
  }

  // --- REG-PDA-1: WarpPDA full regression suite ---
  {
    // 7a. Quote-aware tokenizer.json parser (added_token containing '}' and decoy "vocab" string)
    const std::string tmp_tok = "/tmp/test_glimmer_quote_aware_tok.json";
    {
      std::ofstream ofs(tmp_tok, std::ios::binary);
      ofs << R"({
        "added_tokens": [
          {"id": 10, "content": "a}\"vocab\":{\"fake\":0}", "special": true},
          {"id": 11, "content": "ok}tok", "special": false}
        ],
        "model": {
          "type": "BPE",
          "vocab": {"hello": 0, "world": 1, "42": 2}
        }
      })";
    }
    GlimmerTokenizerVocab synth_v;
    CHECK_TRUE(load_glimmer_tokenizer_vocab(tmp_tok, synth_v, 16),
               "REG-PDA-1a quote-aware tokenizer loader failed!");
    CHECK_TRUE(synth_v.find_raw("hello") == 0 && synth_v.find_raw("world") == 1 &&
               synth_v.id_to_raw_tok[10] == "a}\"vocab\":{\"fake\":0}" &&
               synth_v.id_is_special[10] == 1u &&
               synth_v.id_to_raw_tok[11] == "ok}tok" &&
               synth_v.id_is_special[11] == 0u,
               "REG-PDA-1a quote-aware parsed fields mismatch!");
    std::remove(tmp_tok.c_str());

    // 7b. kPdaOpPopRet with next_s == kInvalidState
    uint8_t dummy_lut[64] = {};
    const uint16_t pop_ret_entry = encode_pda_entry(kInvalidState, kPdaOpPopRet, 0u);
    uint8_t st_pr = 5u;
    uint64_t stk_pr = 0x2Au;  // top return state = 42
    CHECK_TRUE(pda_can_transition(pop_ret_entry, stk_pr, dummy_lut),
               "REG-PDA-1b kPdaOpPopRet with next_s==kInvalidState must be valid when stack non-empty");
    CHECK_TRUE(pda_apply_transition(pop_ret_entry, st_pr, stk_pr, dummy_lut) && st_pr == 0x2Au && stk_pr == 0ULL,
               "REG-PDA-1b kPdaOpPopRet transition failed (st=%u stk=%llu)", st_pr, static_cast<unsigned long long>(stk_pr));
    CHECK_TRUE(!pda_can_transition(pda_invalid_entry(), 0x2Au, dummy_lut),
               "pda_invalid_entry must remain invalid");

    // 7c. Real tokenizer: (i) invalid rtok sets grammar_desync=1 & keeps cursor synced,
    //     (ii) forced positions get non-stale valid_cls_masks,
    //     (iii) non-multiple-of-32 V=77 prune_dense has 0 OOB & 0 trailing bits,
    //     (iv) special tokens (>=200000) not leaked into C_STR,
    //     (v) read_file multi-token integers accepted cleanly!
    const std::string tok_path = (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4")) + "/tokenizer.json";
    GlimmerTokenizerVocab vocab;
    CHECK_TRUE(load_glimmer_tokenizer_vocab(tok_path, vocab), "Real tokenizer reload failed");
    WarpPdaTable h_tbl{};
    std::vector<uint8_t> h_cls;
    AtemToolSchemaInfo info{};
    CHECK_TRUE(build_atem_json_tool_pda(vocab, h_tbl, h_cls, info), "build_atem_json_tool_pda failed");
    // Special tokens (e.g. 200000 <|begin_of_text|>, 200008 <|eot|>) MUST remain kClsInvalid!
    CHECK_TRUE(h_cls[200000] == kClsInvalid && h_cls[200008] == kClsInvalid,
               "Special control tokens leaked into valid transition classes!");

    WarpPdaTable*        d_tbl = nullptr;
    uint8_t*             d_cls = nullptr;
    WarpPdaCursor*       d_cur = nullptr;
    int32_t*             d_df2 = nullptr;
    WarpPdaSpliceResult* d_sp  = nullptr;
    uint8_t*             d_acc = nullptr;
    int32_t*             d_res = nullptr;
    WarpPdaCommitResult* d_cm  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tbl, sizeof(WarpPdaTable)));
    CUDA_CHECK(cudaMalloc(&d_cls, kTokenTransClsBytes));
    CUDA_CHECK(cudaMalloc(&d_cur, sizeof(WarpPdaCursor)));
    CUDA_CHECK(cudaMalloc(&d_df2, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sp,  sizeof(WarpPdaSpliceResult)));
    CUDA_CHECK(cudaMalloc(&d_acc, kMaxSpliceM * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_res, kMaxSpliceM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cm,  sizeof(WarpPdaCommitResult)));
    CUDA_CHECK(cudaMemcpy(d_tbl, &h_tbl, sizeof(WarpPdaTable), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cls, h_cls.data(), kTokenTransClsBytes, cudaMemcpyHostToDevice));

    // Poison d_sp with 0xAA before k_warppda_forced_splice -> forced positions MUST overwrite valid_cls_masks!
    CUDA_CHECK(cudaMemset(d_sp, 0xAA, sizeof(WarpPdaSpliceResult)));
    WarpPdaCursor cur0{0ULL, h_tbl.start_state, {}};
    CUDA_CHECK(cudaMemcpy(d_cur, &cur0, sizeof(WarpPdaCursor), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_df2, info.edit_df2_stochastic_14.data(),
                          info.edit_df2_stochastic_14.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_warppda_forced_splice<<<1, 32>>>(d_tbl, d_cls, d_cur, d_df2, 1,
                                       static_cast<int32_t>(info.edit_df2_stochastic_14.size()), kMaxSpliceM, d_sp);
    CUDA_CHECK(cudaDeviceSynchronize());
    WarpPdaSpliceResult h_sp{};
    CUDA_CHECK(cudaMemcpy(&h_sp, d_sp, sizeof(WarpPdaSpliceResult), cudaMemcpyDeviceToHost));
    for (int32_t m = 0; m < h_sp.total_m; ++m) {
      if (h_sp.is_forced[m]) {
        const uint8_t fcls = h_cls[static_cast<size_t>(h_sp.tokens[m])];
        int bit_cnt = 0;
        for (int w = 0; w < kClassMaskWords; ++w) bit_cnt += __builtin_popcount(h_sp.valid_cls_masks[m][w]);
        CHECK_TRUE(bit_cnt == 1 && ((h_sp.valid_cls_masks[m][fcls >> 5] >> (fcls & 31)) & 1u) == 1u,
                   "REG-PDA-1c forced pos m=%d had stale/wrong valid_cls_masks (popcnt=%d)", m, bit_cnt);
      }
    }

    // Invalid resampled token at E_BOOL (stochastic #11 = "true"): pass illegal token "edit"!
    int32_t bool_m = -1, seen_sto = 0;
    for (int32_t m = 0; m < h_sp.total_m; ++m) {
      if (!h_sp.is_forced[m]) {
        if (seen_sto == 11) { bool_m = m; break; }
        ++seen_sto;
      }
    }
    CHECK_TRUE(bool_m > 0, "Could not locate E_BOOL stochastic position");
    std::vector<uint8_t> h_acc(kMaxSpliceM, 1u);
    std::vector<int32_t> h_res(kMaxSpliceM, 0);
    h_acc[bool_m] = 0u;
    h_res[bool_m] = vocab.find_raw("edit");  // ILLEGAL at E_BOOL (only true|false allowed)!
    CUDA_CHECK(cudaMemcpy(d_acc, h_acc.data(), kMaxSpliceM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), kMaxSpliceM * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_warppda_splice_commit<<<1, 32>>>(d_tbl, d_cls, d_sp, d_acc, d_res, 1, d_cm);
    CUDA_CHECK(cudaDeviceSynchronize());
    WarpPdaCommitResult h_cm{};
    CUDA_CHECK(cudaMemcpy(&h_cm, d_cm, sizeof(WarpPdaCommitResult), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_cm.grammar_desync == 1u &&
               h_cm.committed_len == bool_m &&
               h_cm.next_cursor.state == h_sp.states[bool_m] &&
               h_cm.next_cursor.stack == h_sp.stacks[bool_m],
               "REG-PDA-1d invalid rtok did NOT trigger grammar_desync/sync rollback (desync=%u len=%d exp=%d)",
               h_cm.grammar_desync, h_cm.committed_len, bool_m);

    // Non-multiple-of-32 V=77 prune_dense_202k (exact 77B allocation -> zero OOB, zero garbage tail bits!)
    constexpr int32_t V_ODD = 77;
    uint8_t*  d_cls_odd  = nullptr;
    uint32_t* d_bits_odd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cls_odd, V_ODD * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_bits_odd, 3 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_cls_odd, h_cls.data(), V_ODD * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bits_odd, 0xFF, 3 * sizeof(uint32_t)));
    WarpPdaCursor path_cur{h_sp.stacks[14], h_sp.states[14], {}};
    k_warppda_prune_dense_202k<<<1, 256>>>(d_tbl, d_cls_odd, path_cur, d_bits_odd, V_ODD);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t h_bits_odd[3] = {};
    CUDA_CHECK(cudaMemcpy(h_bits_odd, d_bits_odd, sizeof(h_bits_odd), cudaMemcpyDeviceToHost));
    for (int32_t v = 0; v < V_ODD; ++v) {
      const bool exp_ok = pda_can_transition(h_tbl.trans[path_cur.state][h_cls[v]], path_cur.stack, h_tbl.ret_state_lut);
      const bool got_ok = ((h_bits_odd[v >> 5] >> (v & 31)) & 1u) != 0u;
      CHECK_TRUE(exp_ok == got_ok, "REG-PDA-1e V=77 odd tail bit mismatch at v=%d", v);
    }
    CHECK_TRUE((h_bits_odd[2] & ~((1u << (V_ODD & 31)) - 1u)) == 0u,
               "REG-PDA-1e V=77 garbage bits above bit 76: 0x%08x", h_bits_odd[2]);
    CUDA_CHECK(cudaFree(d_cls_odd));
    CUDA_CHECK(cudaFree(d_bits_odd));

    // read_file multi-token integers: line_start = "12" + "34", line_end = "56" + "78"
    const std::vector<int32_t> rf_df2 = {
        vocab.find_raw("read"),
        vocab.find_raw("src"), vocab.find_raw("\""),
        vocab.find_raw("12"), vocab.find_raw("34"), vocab.find_raw(",\""),
        vocab.find_raw("56"), vocab.find_raw("78"), vocab.find_raw("}")
    };
    CUDA_CHECK(cudaMemcpy(d_df2, rf_df2.data(), rf_df2.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_warppda_forced_splice<<<1, 32>>>(d_tbl, d_cls, d_cur, d_df2, 1,
                                       static_cast<int32_t>(rf_df2.size()), kMaxSpliceM, d_sp);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_sp, d_sp, sizeof(WarpPdaSpliceResult), cudaMemcpyDeviceToHost));
    std::string rf_dec;
    for (int32_t m = 0; m < h_sp.total_m; ++m) rf_dec += vocab.id_to_decoded[static_cast<size_t>(h_sp.tokens[m])];
    CHECK_TRUE(h_sp.reached_accept == 1 && h_sp.end_stack == 0ULL &&
               rf_dec == "<atem:call name=\"read_file\">{\"arguments\":{\"path\":\"src\",\"line_start\":1234,\"line_end\":5678}}</atem:call>",
               "REG-PDA-1f read_file multi-token int failed: '%s' acc=%d", rf_dec.c_str(), h_sp.reached_accept);
    std::printf("  [REG-PDA-1] WarpPDA (desync guard, forced mask, V=77 tail, quote JSON, PopRet, multi-int): PASS\n");

    CUDA_CHECK(cudaFree(d_tbl)); CUDA_CHECK(cudaFree(d_cls)); CUDA_CHECK(cudaFree(d_cur));
    CUDA_CHECK(cudaFree(d_df2)); CUDA_CHECK(cudaFree(d_sp));  CUDA_CHECK(cudaFree(d_acc));
    CUDA_CHECK(cudaFree(d_res)); CUDA_CHECK(cudaFree(d_cm));
  }
}

int main() {
  const auto& prof = glimmer_hw::glimmer_device_profile();
  std::printf("Wave 8 Track 3 Unified LM-Head + Exp-Race + SpecTr + HierMask-202K + WarpPDA Suite\n");
  std::printf("Device: sm_%d%d (%d SMs, L2=%.1f MiB, L2-persist=%d)\n\n",
              prof.major, prof.minor, prof.num_sms,
              static_cast<double>(prof.l2_cache_bytes) / (1024.0 * 1024.0),
              prof.l2_persist_enabled ? 1 : 0);

  run_gate0_philox_and_packing();
  run_gate1_monte_carlo_exactness();
  run_gate2_online_entropy_parity();
  run_gate3_hiermask_and_warppda();
  run_gate4_tp4_loghist_top_p_parity();
  run_gate5_wave8_hardening_regressions();

  std::printf("\nALL WAVE 8 TRACK 3 GATES + HARDENING REGRESSIONS PASSED (0.000000 KL VERIFIED)!\n");
  return 0;
}
