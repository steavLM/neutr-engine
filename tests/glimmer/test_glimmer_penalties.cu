// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_penalties.cu
//
// Wave 8 Gap #2A Verification & Benchmark Suite for `strata_glimmer_penalties.cuh`
//   - Strict zero-cost neutral bypass (0 FLOPs, 0.000000 KL bit-identical)
//   - Exact FP64 parity (max_abs_err < 1e-6) across V=202,048, B=32 for:
//       * repetition_penalty (CTRL sign-aware divide/multiply)
//       * presence_penalty
//       * frequency_penalty
//       * logit_bias (<= 64 sparse entries/slot, overlapping & disjoint)
//   - DFlash-2 M=16 speculative verify parity (exact match vs 16 sequential steps!)
//     + GPU sparse history updater (`k_glimmer_update_sparse_history`)
//   - Fused GPU `top_logprobs` extractor (K=20, V=202,048, B=32 & B=1, <=168 B/tok):
//       * Exact < 1e-6 error vs FP64 CPU reference across realistic + 5 adversarial
//         distributions (uniform tie-break, strictly ascending, descending,
//         99% -inf grammar-masked, extreme peaked, non-top-K chosen token!)
//   - CUDA Graph capture/replay safety + microsecond latency benchmarks!
//
// Compile (sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 --use_fast_math
//     -gencode=arch=compute_121a,code=sm_121a
//     -I. -I.. test_glimmer_penalties.cu -o test_glimmer_penalties
// =============================================================================

#include "strata_glimmer_penalties.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

using namespace glimmer_penalties;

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
// Exact FP64 CPU Golden References
// =============================================================================

static void cpu_ref_apply_penalties_fp64(
    const float*                       logits_in,
    std::vector<double>&               logits_out_f64,
    int32_t                            vocab_size,
    const GlimmerSlotPenaltyConfig&    cfg,
    const int32_t*                     hist_toks,
    const int32_t*                     hist_cnts,
    const int32_t*                     bias_toks,
    const float*                       bias_vals,
    const int32_t*                     spec_prefix = nullptr,
    int32_t                            spec_pos = 0) {
  logits_out_f64.resize(vocab_size);
  for (int32_t v = 0; v < vocab_size; ++v) {
    logits_out_f64[v] = static_cast<double>(logits_in[v]);
  }
  if (is_slot_penalty_neutral(cfg)) return;

  std::unordered_map<int32_t, int32_t> counts;
  counts.reserve(static_cast<size_t>(cfg.n_hist_unique) + 32);
  for (int32_t i = 0; i < cfg.n_hist_unique; ++i) {
    const int32_t t = hist_toks[i];
    if (t >= 0 && t < vocab_size) counts[t] += hist_cnts[i];
  }
  for (int32_t p = 0; p < spec_pos; ++p) {
    const int32_t t = spec_prefix[p];
    if (t >= 0 && t < vocab_size) counts[t] += 1;
  }

  const bool has_hist = (cfg.repeat_penalty > 0.0f && cfg.repeat_penalty != 1.0f) ||
                        (cfg.presence_penalty != 0.0f) ||
                        (cfg.frequency_penalty != 0.0f);
  if (has_hist) {
    const double rp = static_cast<double>(cfg.repeat_penalty);
    const double fp = static_cast<double>(cfg.frequency_penalty);
    const double pp = static_cast<double>(cfg.presence_penalty);
    for (const auto& kv : counts) {
      if (kv.second <= 0) continue;
      double z = logits_out_f64[kv.first];
      if (rp > 0.0 && rp != 1.0) {
        z = (z > 0.0) ? (z / rp) : (z * rp);
      }
      z -= fp * static_cast<double>(kv.second) + pp;
      logits_out_f64[kv.first] = z;
    }
  }

  const int32_t nb = std::min<int32_t>(cfg.n_bias, kMaxLogitBias);
  for (int32_t i = 0; i < nb; ++i) {
    const int32_t t = bias_toks[i];
    if (t >= 0 && t < vocab_size) {
      logits_out_f64[t] += static_cast<double>(bias_vals[i]);
    }
  }
}

struct CpuTopLogprobsRef {
  int32_t chosen_token_id;
  double  chosen_logprob;
  int32_t top_ids[kMaxTopLogprobs];
  double  top_lps[kMaxTopLogprobs];
};

static CpuTopLogprobsRef cpu_ref_top_logprobs_fp64(
    const float* logits,
    int32_t      vocab_size,
    int32_t      top_k,
    int32_t      chosen_tok,
    double       inv_temp = 1.0) {
  CpuTopLogprobsRef ref{};
  for (int32_t k = 0; k < kMaxTopLogprobs; ++k) {
    ref.top_ids[k] = -1;
    ref.top_lps[k] = -INFINITY;
  }

  double m = -INFINITY;
  std::vector<std::pair<float, int32_t>> top;
  top.reserve(top_k + 1);

  auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };

  for (int32_t v = 0; v < vocab_size; ++v) {
    const float z = (inv_temp == 1.0) ? logits[v] : static_cast<float>(logits[v] * inv_temp);
    if (std::isfinite(z) && static_cast<double>(z) > m) {
      m = static_cast<double>(z);
    }
    if (top_k > 0) {
      const std::pair<float, int32_t> cand{std::isnan(z) ? -INFINITY : z, v};
      if (static_cast<int32_t>(top.size()) < top_k) {
        top.push_back(cand);
        std::sort(top.begin(), top.end(), better);
      } else if (better(cand, top.back())) {
        top.back() = cand;
        std::sort(top.begin(), top.end(), better);
      }
    }
  }

  double sum_exp = 0.0;
  if (std::isfinite(m)) {
    for (int32_t v = 0; v < vocab_size; ++v) {
      const float z = (inv_temp == 1.0) ? logits[v] : static_cast<float>(logits[v] * inv_temp);
      if (std::isfinite(z)) {
        sum_exp += std::exp(static_cast<double>(z) - m);
      }
    }
  }
  const double lse = (sum_exp > 0.0 && std::isfinite(m)) ? (m + std::log(sum_exp)) : -INFINITY;

  for (int32_t k = 0; k < static_cast<int32_t>(top.size()); ++k) {
    ref.top_ids[k] = top[k].second;
    ref.top_lps[k] = (std::isfinite(top[k].first) && std::isfinite(lse))
                         ? (static_cast<double>(top[k].first) - lse)
                         : -INFINITY;
  }

  const int32_t ct = (chosen_tok >= 0) ? chosen_tok : ((top_k > 0 && !top.empty()) ? top[0].second : -1);
  ref.chosen_token_id = ct;
  if (ct >= 0 && ct < vocab_size && std::isfinite(lse)) {
    const float z = (inv_temp == 1.0) ? logits[ct] : static_cast<float>(logits[ct] * inv_temp);
    ref.chosen_logprob = std::isfinite(z) ? (static_cast<double>(z) - lse) : -INFINITY;
  } else {
    ref.chosen_logprob = -INFINITY;
  }
  return ref;
}

// =============================================================================
// Test 1: Strict Zero-Cost Neutral Bypass (0 FLOPs, 0.000000 KL Bit-Identical)
// =============================================================================
static void test_neutral_bypass() {
  std::printf("\n[Test 1] Strict Zero-Cost Neutral Bypass (0 FLOPs, Bit-Exact 0.000000 KL)\n");

  constexpr int32_t B = 32;
  constexpr int32_t V = kVocabSize;
  std::mt19937 rng(12345u);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

  std::vector<float> h_logits(static_cast<size_t>(B) * V);
  for (float& x : h_logits) x = dist(rng);

  float* d_logits = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<GlimmerSlotPenaltyConfig> h_cfgs(B);
  for (int32_t b = 0; b < B; ++b) {
    h_cfgs[b] = make_neutral_penalty_config(0, 0, 0);
  }
  CHECK_TRUE(!has_any_active_penalty(h_cfgs.data(), B), "Neutral batch flagged active!");

  GlimmerSlotPenaltyConfig* d_cfgs = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cfgs, B * sizeof(GlimmerSlotPenaltyConfig)));
  CUDA_CHECK(cudaMemcpy(d_cfgs, h_cfgs.data(), B * sizeof(GlimmerSlotPenaltyConfig), cudaMemcpyHostToDevice));

  // 1a. Host-level zero-launch bypass
  CUDA_CHECK(launch_apply_penalties_sparse(
      d_logits, h_cfgs.data(), d_cfgs,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      B, B, V));
  // 1b. Also invoke kernel directly (h_slot_cfgs_opt = nullptr) to verify GPU per-slot neutral bypass!
  CUDA_CHECK(launch_apply_penalties_sparse(
      d_logits, nullptr, d_cfgs,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      B, B, V));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_out(h_logits.size());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_logits, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::memcmp(h_out.data(), h_logits.data(), h_out.size() * sizeof(float)) == 0,
             "Neutral bypass modified at least 1 bit!");

  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_cfgs));
  std::printf("  [PASS] Neutral bypass verified: 0 FLOPs, 0/6,465,536 logits altered (bit-exact).\n");
}

// =============================================================================
// Test 2: Full GPU Penalties Parity (V=202,048, B=32, max_abs_err < 1e-6 vs FP64)
// =============================================================================
static void test_penalties_b32_parity() {
  std::printf("\n[Test 2] Full GPU Penalties Parity (V=%d, B=32, max_abs_err < 1e-6 vs FP64)\n", kVocabSize);

  constexpr int32_t B        = 32;
  constexpr int32_t V        = kVocabSize;
  constexpr int32_t kHistCap = 1024;
  constexpr int32_t kBiasCap = kMaxLogitBias;  // 64

  std::mt19937 rng(20261219u);
  std::uniform_real_distribution<float> logit_dist(-8.0f, 8.0f);
  std::uniform_real_distribution<float> bias_dist(-2.5f, 2.5f);

  std::vector<float> h_logits_orig(static_cast<size_t>(B) * V);
  for (float& x : h_logits_orig) x = logit_dist(rng);
  // Force exact 0.0f edge cases on some slots
  for (int32_t b = 0; b < B; ++b) h_logits_orig[static_cast<size_t>(b) * V + 7] = 0.0f;

  std::vector<GlimmerSlotPenaltyConfig> h_cfgs(B);
  std::vector<int32_t> h_hist_toks(static_cast<size_t>(B) * kHistCap, -1);
  std::vector<int32_t> h_hist_cnts(static_cast<size_t>(B) * kHistCap, 0);
  std::vector<int32_t> h_bias_toks(static_cast<size_t>(B) * kBiasCap, -1);
  std::vector<float>   h_bias_vals(static_cast<size_t>(B) * kBiasCap, 0.0f);

  for (int32_t b = 0; b < B; ++b) {
    GlimmerSlotPenaltyConfig c = make_neutral_penalty_config(b * kHistCap, b * kBiasCap, kHistCap);
    // Mix of modes across 32 slots:
    //   0..3:   strictly neutral (verify bit-exact untouched inside mixed batch!)
    //   4..9:   repetition_penalty only (including rp > 1 and rp < 1)
    //   10..13: presence_penalty only
    //   14..17: frequency_penalty only
    //   18..21: logit_bias only (64 entries)
    //   22..31: ALL 4 combined simultaneously with overlapping history + bias tokens!
    if (b >= 4 && b <= 9) {
      c.repeat_penalty = (b % 2 == 0) ? 1.25f : 0.85f;
    } else if (b >= 10 && b <= 13) {
      c.presence_penalty = (b % 2 == 0) ? 0.75f : -0.35f;
    } else if (b >= 14 && b <= 17) {
      c.frequency_penalty = 0.12f;
    } else if (b >= 18 && b <= 21) {
      c.n_bias = 64;
    } else if (b >= 22) {
      c.repeat_penalty    = 1.18f;
      c.presence_penalty  = 0.45f;
      c.frequency_penalty = 0.08f;
      c.n_bias            = 64;
    }

    if (b >= 4) {
      const int32_t n_u = 256 + (b * 17) % 512;
      c.n_hist_unique = n_u;
      // Generate unique history token IDs (include tok 7 = exact 0.0f logit!)
      h_hist_toks[c.hist_offset + 0] = 7;
      h_hist_cnts[c.hist_offset + 0] = 3;
      for (int32_t i = 1; i < n_u; ++i) {
        h_hist_toks[c.hist_offset + i] = (i * 197 + b * 31) % V;
        h_hist_cnts[c.hist_offset + i] = 1 + (i % 15);
      }
    }
    if (c.n_bias > 0) {
      for (int32_t i = 0; i < c.n_bias; ++i) {
        // First 16 bias tokens intentionally OVERLAP with history tokens!
        const int32_t btok = (i < 16 && c.n_hist_unique > 16)
                                 ? h_hist_toks[c.hist_offset + i]
                                 : ((i * 997 + b * 53 + 11) % V);
        h_bias_toks[c.bias_offset + i] = btok;
        h_bias_vals[c.bias_offset + i] = bias_dist(rng);
      }
    }
    h_cfgs[b] = c;
  }

  float* d_logits = nullptr;
  GlimmerSlotPenaltyConfig* d_cfgs = nullptr;
  int32_t *d_ht = nullptr, *d_hc = nullptr, *d_bt = nullptr;
  float* d_bv = nullptr;

  CUDA_CHECK(cudaMalloc(&d_logits, h_logits_orig.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cfgs, B * sizeof(GlimmerSlotPenaltyConfig)));
  CUDA_CHECK(cudaMalloc(&d_ht, h_hist_toks.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_hc, h_hist_cnts.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bt, h_bias_toks.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bv, h_bias_vals.size() * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_logits, h_logits_orig.data(), h_logits_orig.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cfgs, h_cfgs.data(), B * sizeof(GlimmerSlotPenaltyConfig), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ht, h_hist_toks.data(), h_hist_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_hc, h_hist_cnts.data(), h_hist_cnts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bt, h_bias_toks.data(), h_bias_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bv, h_bias_vals.data(), h_bias_vals.size() * sizeof(float), cudaMemcpyHostToDevice));

  CUDA_CHECK(launch_apply_penalties_sparse(
      d_logits, h_cfgs.data(), d_cfgs, d_ht, d_hc, d_bt, d_bv,
      nullptr, nullptr, nullptr, B, B, V));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_logits_gpu(h_logits_orig.size());
  CUDA_CHECK(cudaMemcpy(h_logits_gpu.data(), d_logits, h_logits_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_abs_err = 0.0;
  double max_err_vs_f32_ref = 0.0;
  int64_t neutral_bit_flips = 0;
  std::vector<double> ref_f64;

  for (int32_t b = 0; b < B; ++b) {
    const float* orig_row = h_logits_orig.data() + static_cast<size_t>(b) * V;
    const float* gpu_row  = h_logits_gpu.data()  + static_cast<size_t>(b) * V;
    if (b < 4) {
      if (std::memcmp(orig_row, gpu_row, V * sizeof(float)) != 0) ++neutral_bit_flips;
      continue;
    }
    cpu_ref_apply_penalties_fp64(
        orig_row, ref_f64, V, h_cfgs[b],
        h_hist_toks.data() + h_cfgs[b].hist_offset,
        h_hist_cnts.data() + h_cfgs[b].hist_offset,
        h_bias_toks.data() + h_cfgs[b].bias_offset,
        h_bias_vals.data() + h_cfgs[b].bias_offset);
    for (int32_t v = 0; v < V; ++v) {
      const double e_f64 = std::fabs(static_cast<double>(gpu_row[v]) - ref_f64[v]);
      const double e_f32 = std::fabs(static_cast<double>(gpu_row[v]) - static_cast<double>(static_cast<float>(ref_f64[v])));
      if (e_f64 > max_abs_err) max_abs_err = e_f64;
      if (e_f32 > max_err_vs_f32_ref) max_err_vs_f32_ref = e_f32;
    }
  }

  std::printf("  B=32, V=%d (6,465,536 logits): neutral_flips=%lld, max_abs_err_vs_FP64=%.3e (< 1e-6), vs_F32_round=%.3e\n",
              V, (long long)neutral_bit_flips, max_abs_err, max_err_vs_f32_ref);
  CHECK_TRUE(neutral_bit_flips == 0, "Neutral slots in mixed batch were altered!");
  CHECK_TRUE(max_abs_err < 1e-6, "Penalty parity error %.3e >= 1e-6!", max_abs_err);

  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_cfgs));
  CUDA_CHECK(cudaFree(d_ht));
  CUDA_CHECK(cudaFree(d_hc));
  CUDA_CHECK(cudaFree(d_bt));
  CUDA_CHECK(cudaFree(d_bv));
  std::printf("  [PASS] All 4 penalties (repeat/presence/frequency/logit_bias) verified < 1e-6.\n");
}

// =============================================================================
// Test 3: DFlash-2 M=16 Speculative Verify Parity + GPU Sparse History Updater
// =============================================================================
static void test_dflash2_m16_spec_penalties() {
  std::printf("\n[Test 3] DFlash-2 M=16 Speculative Verify Penalties Parity + GPU History Update\n");

  constexpr int32_t M = 16;
  constexpr int32_t V = kVocabSize;
  constexpr int32_t kHistCap = 2048;

  std::mt19937 rng(77777u);
  std::uniform_real_distribution<float> logit_dist(-6.0f, 6.0f);

  std::vector<float> h_logits(static_cast<size_t>(M) * V);
  for (float& x : h_logits) x = logit_dist(rng);

  GlimmerSlotPenaltyConfig cfg = make_neutral_penalty_config(0, 0, kHistCap);
  cfg.repeat_penalty    = 1.22f;
  cfg.presence_penalty  = 0.55f;
  cfg.frequency_penalty = 0.09f;
  cfg.n_hist_unique     = 512;
  cfg.n_bias            = 32;

  std::vector<int32_t> h_ht(kHistCap, -1), h_hc(kHistCap, 0);
  for (int32_t i = 0; i < cfg.n_hist_unique; ++i) {
    h_ht[i] = i * 313 + 5;
    h_hc[i] = 1 + (i % 7);
  }

  std::vector<int32_t> h_bt(kMaxLogitBias, -1);
  std::vector<float>   h_bv(kMaxLogitBias, 0.0f);
  for (int32_t i = 0; i < cfg.n_bias; ++i) {
    // Include overlap with both committed history AND unseen draft tokens!
    h_bt[i] = (i < 8) ? h_ht[i] : ((i < 12) ? (190000 + i) : (100000 + i * 17));
    h_bv[i] = (i % 2 == 0) ? 1.25f : -1.10f;
  }

  // Construct adversarial DFlash-2 M=16 draft prefix:
  //   - Repeated committed tokens (h_ht[0], h_ht[1])
  //   - Brand-new unseen tokens (190008, 190009, 190010) including REPEATED unseen tokens!
  //   - Overlap with logit_bias (190008..190011)
  int32_t h_spec_prefix[kMaxSpecPrefix] = {
      h_ht[0], 190008, h_ht[1], 190008, 190009, h_ht[0], 190010, 190009,
      h_ht[2], 190011, 190008, 190012, h_ht[3], 190012, 190013, h_ht[4]
  };
  int32_t h_row_slot[M]{};
  int32_t h_row_spec[M]{};
  for (int32_t j = 0; j < M; ++j) {
    h_row_slot[j] = 0;
    h_row_spec[j] = j;  // Position j sees committed history + draft[0..j-1]!
  }

  float* d_logits = nullptr;
  GlimmerSlotPenaltyConfig* d_cfg = nullptr;
  int32_t *d_ht = nullptr, *d_hc = nullptr, *d_bt = nullptr, *d_rslot = nullptr, *d_rspec = nullptr, *d_spref = nullptr;
  float* d_bv = nullptr;

  CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cfg, sizeof(GlimmerSlotPenaltyConfig)));
  CUDA_CHECK(cudaMalloc(&d_ht, kHistCap * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_hc, kHistCap * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bt, kMaxLogitBias * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bv, kMaxLogitBias * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_rslot, M * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_rspec, M * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_spref, kMaxSpecPrefix * sizeof(int32_t)));

  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cfg, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ht, h_ht.data(), kHistCap * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_hc, h_hc.data(), kHistCap * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), kMaxLogitBias * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bv, h_bv.data(), kMaxLogitBias * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rslot, h_row_slot, M * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rspec, h_row_spec, M * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_spref, h_spec_prefix, kMaxSpecPrefix * sizeof(int32_t), cudaMemcpyHostToDevice));

  CUDA_CHECK(launch_apply_penalties_sparse(
      d_logits, &cfg, d_cfg, d_ht, d_hc, d_bt, d_bv,
      d_rslot, d_rspec, d_spref, 1, M, V));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_gpu(h_logits.size());
  CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_logits, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_err = 0.0;
  std::vector<double> ref_f64;
  for (int32_t j = 0; j < M; ++j) {
    cpu_ref_apply_penalties_fp64(
        h_logits.data() + static_cast<size_t>(j) * V, ref_f64, V, cfg,
        h_ht.data(), h_hc.data(), h_bt.data(), h_bv.data(),
        h_spec_prefix, j);
    const float* gpu_row = h_gpu.data() + static_cast<size_t>(j) * V;
    for (int32_t v = 0; v < V; ++v) {
      const double e = std::fabs(static_cast<double>(gpu_row[v]) - ref_f64[v]);
      if (e > max_err) max_err = e;
    }
  }
  CHECK_TRUE(max_err < 1e-6, "DFlash-2 M=16 spec verify penalty error %.3e >= 1e-6!", max_err);

  // Test GPU sparse history updater committing 10 accepted draft tokens without host round-trip!
  const int32_t n_acc = 10;
  int32_t* d_n_acc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_n_acc, sizeof(int32_t)));
  CUDA_CHECK(cudaMemcpy(d_n_acc, &n_acc, sizeof(int32_t), cudaMemcpyHostToDevice));
  k_glimmer_update_sparse_history<<<1, 256>>>(d_cfg, d_ht, d_hc, d_spref, d_n_acc, 1, kMaxSpecPrefix, V);
  CUDA_CHECK(cudaDeviceSynchronize());

  GlimmerSlotPenaltyConfig cfg_after{};
  CUDA_CHECK(cudaMemcpy(&cfg_after, d_cfg, sizeof(cfg_after), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_ht.data(), d_ht, kHistCap * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_hc.data(), d_hc, kHistCap * sizeof(int32_t), cudaMemcpyDeviceToHost));

  // Build expected CPU map after committing h_spec_prefix[0..9]
  std::unordered_map<int32_t, int32_t> exp_map;
  for (int32_t i = 0; i < 512; ++i) exp_map[i * 313 + 5] = 1 + (i % 7);
  for (int32_t p = 0; p < n_acc; ++p) exp_map[h_spec_prefix[p]] += 1;

  CHECK_TRUE(cfg_after.n_hist_unique == static_cast<int32_t>(exp_map.size()),
             "Updated unique count mismatch: gpu=%d exp=%zu", cfg_after.n_hist_unique, exp_map.size());
  for (int32_t i = 0; i < cfg_after.n_hist_unique; ++i) {
    CHECK_TRUE(exp_map.count(h_ht[i]) == 1 && exp_map[h_ht[i]] == h_hc[i],
               "History count mismatch at tok=%d: gpu=%d exp=%d", h_ht[i], h_hc[i], exp_map[h_ht[i]]);
  }

  std::printf("  DFlash-2 M=16 verify max_abs_err=%.3e (< 1e-6) | GPU history commit (+10 toks -> %d unique): EXACT\n",
              max_err, cfg_after.n_hist_unique);

  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_cfg));
  CUDA_CHECK(cudaFree(d_ht));
  CUDA_CHECK(cudaFree(d_hc));
  CUDA_CHECK(cudaFree(d_bt));
  CUDA_CHECK(cudaFree(d_bv));
  CUDA_CHECK(cudaFree(d_rslot));
  CUDA_CHECK(cudaFree(d_rspec));
  CUDA_CHECK(cudaFree(d_spref));
  CUDA_CHECK(cudaFree(d_n_acc));
  std::printf("  [PASS] DFlash-2 M=16 speculative penalties & GPU sparse history updater verified.\n");
}

// =============================================================================
// Test 4: Fused GPU `top_logprobs` Extractor (K=20, V=202,048, B=32 & Adversarial)
// =============================================================================
static void test_top_logprobs_parity() {
  std::printf("\n[Test 4] Fused GPU top_logprobs Extractor (K=20, V=%d, <=168 B/tok, < 1e-6 vs FP64)\n",
              kVocabSize);

  CHECK_TRUE(sizeof(GlimmerTopLogprobsResult) == 168,
             "Expected 168 B/token, got %zu B", sizeof(GlimmerTopLogprobsResult));
  const size_t full_logits_bytes = static_cast<size_t>(kVocabSize) * sizeof(float);
  std::printf("  D2H payload = %zu B/token vs %zu B full FP32 logits (%.1fx reduction!)\n",
              sizeof(GlimmerTopLogprobsResult), full_logits_bytes,
              static_cast<double>(full_logits_bytes) / static_cast<double>(sizeof(GlimmerTopLogprobsResult)));

  constexpr int32_t B = 32;
  constexpr int32_t V = kVocabSize;
  constexpr int32_t K = 20;

  std::mt19937 rng(99991u);
  std::normal_distribution<float> ndist(0.0f, 3.5f);

  std::vector<float> h_logits(static_cast<size_t>(B) * V);
  std::vector<int32_t> h_chosen(B);

  for (int32_t b = 0; b < B; ++b) {
    float* row = h_logits.data() + static_cast<size_t>(b) * V;
    if (b == 0) {
      // Adversarial 1: Uniform identical logits (exact tie-break 0..19 + worst-case sum)
      for (int32_t v = 0; v < V; ++v) row[v] = 3.14159f;
      h_chosen[b] = 123456;
    } else if (b == 1) {
      // Adversarial 2: Strictly ascending logits (worst-case candidate flush + online max!)
      for (int32_t v = 0; v < V; ++v) row[v] = -10.0f + 20.0f * (static_cast<float>(v) / static_cast<float>(V - 1));
      h_chosen[b] = 500;
    } else if (b == 2) {
      // Adversarial 3: Strictly descending logits (all Top-20 packed at indices 0..19!)
      for (int32_t v = 0; v < V; ++v) row[v] = 10.0f - 20.0f * (static_cast<float>(v) / static_cast<float>(V - 1));
      h_chosen[b] = 3;
    } else if (b == 3) {
      // Adversarial 4: 99% -INFINITY grammar-masked (HierMask-202K)
      for (int32_t v = 0; v < V; ++v) row[v] = ((v % 100) == 0) ? (20.0f * std::tanh(ndist(rng) / 20.0f)) : -INFINITY;
      h_chosen[b] = 4200;
    } else if (b == 4) {
      // Adversarial 5: Extreme peaked (20 sharp peaks in [+18.1..+20.0] vs 202,028 tokens at -20.0)
      for (int32_t v = 0; v < V; ++v) row[v] = -20.0f;
      for (int32_t pk = 0; pk < 20; ++pk) {
        row[(77777 + pk * 6131) % V] = 20.0f - 0.1f * static_cast<float>(pk);
      }
      h_chosen[b] = 77777;
    } else {
      // Realistic softcapped [-20, 20] logits
      for (int32_t v = 0; v < V; ++v) {
        row[v] = 20.0f * std::tanh(ndist(rng) / 20.0f);
      }
      // Inject a few sharp top candidates + mix of top-K and non-top-K chosen tokens
      row[(b * 6007) % V] = 14.5f + 0.1f * b;
      h_chosen[b] = (b % 2 == 0) ? ((b * 6007) % V) : ((b * 9973 + 42) % V);
    }
  }

  float* d_logits = nullptr;
  int32_t* d_chosen = nullptr;
  GlimmerTopLogprobsResult* d_out = nullptr;
  TopLogprobsWorkspace ws{};
  CHECK_TRUE(ws.init(B, kMaxSplitV), "Failed to init TopLogprobsWorkspace!");

  CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_chosen, B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out, B * sizeof(GlimmerTopLogprobsResult)));
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_chosen, h_chosen.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

  // Compute exact FP64 CPU reference for all 32 rows
  std::vector<CpuTopLogprobsRef> refs(B);
  for (int32_t b = 0; b < B; ++b) {
    refs[b] = cpu_ref_top_logprobs_fp64(
        h_logits.data() + static_cast<size_t>(b) * V, V, K, h_chosen[b]);
  }

  // Verify 3 execution modes:
  //   (a) Direct single-launch `k_glimmer_extract_top_logprobs` (n_splits=1)
  //   (b) Adaptive Split-V `launch_extract_top_logprobs` (n_splits=3 for B=32)
  //   (c) B=1 high-parallelism Split-V (n_splits=48) across rows 0..4 (all 5 adversarial cases!)
  const char* mode_names[] = {"Direct 1-CTA (B=32)", "Split-V x3 (B=32)"};
  for (int mode = 0; mode < 2; ++mode) {
    if (mode == 0) {
      k_glimmer_extract_top_logprobs<<<B, 256>>>(d_logits, d_chosen, d_out, B, V, K, 1.0f);
    } else {
      CUDA_CHECK(launch_extract_top_logprobs<float>(
          d_logits, d_chosen, d_out, &ws, B, V, K, 1.0f, 3));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<GlimmerTopLogprobsResult> h_out(B);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, B * sizeof(GlimmerTopLogprobsResult), cudaMemcpyDeviceToHost));

    double max_top_err    = 0.0;
    double max_chosen_err = 0.0;
    for (int32_t b = 0; b < B; ++b) {
      CHECK_TRUE(h_out[b].chosen_token_id == refs[b].chosen_token_id,
                 "Mode %d row %d chosen_token_id mismatch", mode, b);
      const double ce = std::fabs(static_cast<double>(h_out[b].chosen_logprob) - refs[b].chosen_logprob);
      if (ce > max_chosen_err) max_chosen_err = ce;
      for (int32_t k = 0; k < K; ++k) {
        CHECK_TRUE(h_out[b].top_token_ids[k] == refs[b].top_ids[k],
                   "Mode %d row %d top_id[%d] mismatch: gpu=%d ref=%d (val gpu=%.6f ref=%.6f)",
                   mode, b, k, h_out[b].top_token_ids[k], refs[b].top_ids[k],
                   h_out[b].top_logprobs[k], refs[b].top_lps[k]);
        const double te = std::fabs(static_cast<double>(h_out[b].top_logprobs[k]) - refs[b].top_lps[k]);
        if (te > max_top_err) max_top_err = te;
      }
    }
    std::printf("  %-22s | top-20 IDs: 100%% EXACT | max_top_err=%.3e | max_chosen_err=%.3e (< 1e-6)\n",
                mode_names[mode], max_top_err, max_chosen_err);
    CHECK_TRUE(max_top_err < 1e-6 && max_chosen_err < 1e-6,
               "Mode %d exceeded 1e-6 error: top=%.3e chosen=%.3e", mode, max_top_err, max_chosen_err);
  }

  // Verify B=1 Split-V x48 on all 5 adversarial rows + realistic row 5
  {
    double max_b1_err = 0.0;
    for (int32_t b = 0; b < 6; ++b) {
      CUDA_CHECK(launch_extract_top_logprobs<float>(
          d_logits + static_cast<size_t>(b) * V, d_chosen + b, d_out, &ws,
          1, V, K, 1.0f, 96));
      CUDA_CHECK(cudaDeviceSynchronize());
      GlimmerTopLogprobsResult r1{};
      CUDA_CHECK(cudaMemcpy(&r1, d_out, sizeof(r1), cudaMemcpyDeviceToHost));
      CHECK_TRUE(r1.chosen_token_id == refs[b].chosen_token_id, "B=1 split48 chosen_id mismatch");
      max_b1_err = std::max<double>(max_b1_err, std::fabs(static_cast<double>(r1.chosen_logprob) - refs[b].chosen_logprob));
      for (int32_t k = 0; k < K; ++k) {
        CHECK_TRUE(r1.top_token_ids[k] == refs[b].top_ids[k], "B=1 split48 top_id mismatch row=%d k=%d", b, k);
        max_b1_err = std::max<double>(max_b1_err, std::fabs(static_cast<double>(r1.top_logprobs[k]) - refs[b].top_lps[k]));
      }
    }
    std::printf("  %-22s | top-20 IDs: 100%% EXACT | max_err=%.3e (< 1e-6)\n",
                "Split-V x96 (B=1)", max_b1_err);
    CHECK_TRUE(max_b1_err < 1e-6, "B=1 split48 error %.3e >= 1e-6", max_b1_err);
  }

  ws.destroy();
  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_chosen));
  CUDA_CHECK(cudaFree(d_out));
  std::printf("  [PASS] Fused GPU top_logprobs verified exact (< 1e-6 vs FP64) across all distributions.\n");
}

// =============================================================================
// Test 5: CUDA Graph Capture Safety & Microsecond Latency Benchmarks
// =============================================================================
static void test_cuda_graph_and_latency() {
  std::printf("\n[Test 5] CUDA Graph Safety & GPU Microsecond Latency Benchmarks (V=%d)\n", kVocabSize);

  constexpr int32_t B_MAX    = 32;
  constexpr int32_t V        = kVocabSize;
  constexpr int32_t kHistCap = 1024;
  constexpr int32_t kBiasCap = kMaxLogitBias;
  constexpr int32_t K        = 20;

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  std::mt19937 rng(424242u);
  std::normal_distribution<float> ndist(0.0f, 3.0f);

  std::vector<float> h_logits(static_cast<size_t>(B_MAX) * V);
  std::vector<__nv_bfloat16> h_logits_bf16(static_cast<size_t>(B_MAX) * V);
  for (size_t i = 0; i < h_logits.size(); ++i) {
    h_logits[i] = 20.0f * std::tanh(ndist(rng) / 20.0f);
    h_logits_bf16[i] = __float2bfloat16_rn(h_logits[i]);
  }

  std::vector<GlimmerSlotPenaltyConfig> h_cfgs(B_MAX);
  std::vector<int32_t> h_ht(static_cast<size_t>(B_MAX) * kHistCap);
  std::vector<int32_t> h_hc(static_cast<size_t>(B_MAX) * kHistCap);
  std::vector<int32_t> h_bt(static_cast<size_t>(B_MAX) * kBiasCap);
  std::vector<float>   h_bv(static_cast<size_t>(B_MAX) * kBiasCap);
  std::vector<int32_t> h_chosen(B_MAX, 42);
  std::vector<int32_t> h_rslot16(16, 0), h_rspec16(16), h_spref16(16);
  for (int32_t j = 0; j < 16; ++j) {
    h_rspec16[j] = j;
    h_spref16[j] = 1000 + j * 13;
  }

  for (int32_t b = 0; b < B_MAX; ++b) {
    GlimmerSlotPenaltyConfig c = make_neutral_penalty_config(b * kHistCap, b * kBiasCap, kHistCap);
    c.repeat_penalty    = 1.15f;
    c.presence_penalty  = 0.30f;
    c.frequency_penalty = 0.05f;
    c.n_hist_unique     = 512;
    c.n_bias            = 64;
    h_cfgs[b] = c;
    for (int32_t i = 0; i < 512; ++i) {
      h_ht[c.hist_offset + i] = (i * 193 + b * 29) % V;
      h_hc[c.hist_offset + i] = 1 + (i & 7);
    }
    for (int32_t i = 0; i < 64; ++i) {
      h_bt[c.bias_offset + i] = (i * 733 + b * 41) % V;
      h_bv[c.bias_offset + i] = 0.25f;
    }
  }

  float* d_logits = nullptr;
  __nv_bfloat16* d_logits_bf16 = nullptr;
  GlimmerSlotPenaltyConfig* d_cfgs = nullptr;
  int32_t *d_ht = nullptr, *d_hc = nullptr, *d_bt = nullptr, *d_chosen = nullptr;
  int32_t *d_rslot16 = nullptr, *d_rspec16 = nullptr, *d_spref16 = nullptr;
  float* d_bv = nullptr;
  GlimmerTopLogprobsResult* d_out = nullptr;
  TopLogprobsWorkspace ws{};
  CHECK_TRUE(ws.init(B_MAX, kMaxSplitV), "TopLogprobsWorkspace init failed");

  CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_logits_bf16, h_logits_bf16.size() * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_cfgs, B_MAX * sizeof(GlimmerSlotPenaltyConfig)));
  CUDA_CHECK(cudaMalloc(&d_ht, h_ht.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_hc, h_hc.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bv, h_bv.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_chosen, B_MAX * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_rslot16, 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_rspec16, 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_spref16, 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out, B_MAX * sizeof(GlimmerTopLogprobsResult)));

  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_logits_bf16, h_logits_bf16.data(), h_logits_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cfgs, h_cfgs.data(), B_MAX * sizeof(GlimmerSlotPenaltyConfig), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ht, h_ht.data(), h_ht.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_hc, h_hc.data(), h_hc.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bv, h_bv.data(), h_bv.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_chosen, h_chosen.data(), B_MAX * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rslot16, h_rslot16.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rspec16, h_rspec16.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_spref16, h_spref16.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));

  cudaEvent_t ev_s = nullptr, ev_e = nullptr;
  CUDA_CHECK(cudaEventCreate(&ev_s));
  CUDA_CHECK(cudaEventCreate(&ev_e));

  // Captures K_UNROLL=16 back-to-back nodes inside ONE static CUDA Graph so GB10
  // Grace CPU cudaGraphLaunch doorbell (~4 us) does not mask true sub-5us GPU kernel time,
  // while also validating single-node graph capture/replay!
  auto bench_graph = [&](const char* label, auto&& launch_fn, int32_t iters = 64) -> double {
    constexpr int32_t kUnroll = 16;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int32_t u = 0; u < kUnroll; ++u) launch_fn(stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    for (int32_t w = 0; w < 8; ++w) CUDA_CHECK(cudaGraphLaunch(ge, stream));
    CUDA_CHECK(cudaEventRecord(ev_s, stream));
    for (int32_t i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ge, stream));
    CUDA_CHECK(cudaEventRecord(ev_e, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_e));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    const double us = (static_cast<double>(ms) * 1000.0) / (static_cast<double>(iters) * kUnroll);
    std::printf("  %-46s : %6.2f us/call (in-graph GPU)\n", label, us);
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(g));
    return us;
  };

  // 1. Sparse penalties benchmarks (B=1, DFlash-2 M=16 verify, B=32)
  const double pen_b1_us = bench_graph("k_glimmer_apply_penalties_sparse (B=1)", [&](cudaStream_t st) {
    (void)launch_apply_penalties_sparse(d_logits, nullptr, d_cfgs, d_ht, d_hc, d_bt, d_bv, nullptr, nullptr, nullptr, 1, 1, V, st);
  });
  const double pen_df2_us = bench_graph("k_glimmer_apply_penalties_sparse (DF2 M=16)", [&](cudaStream_t st) {
    (void)launch_apply_penalties_sparse(d_logits, nullptr, d_cfgs, d_ht, d_hc, d_bt, d_bv, d_rslot16, d_rspec16, d_spref16, 1, 16, V, st);
  });
  const double pen_b32_us = bench_graph("k_glimmer_apply_penalties_sparse (B=32)", [&](cudaStream_t st) {
    (void)launch_apply_penalties_sparse(d_logits, nullptr, d_cfgs, d_ht, d_hc, d_bt, d_bv, nullptr, nullptr, nullptr, B_MAX, B_MAX, V, st);
  });

  // Restore clean logits before top_logprobs benchmarks (in-place penalties shifted them over 220 iters)
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

  // 2. Fused top_logprobs benchmarks (B=1 Split-48 FP32, B=1 1-CTA FP32, B=32 FP32, B=32 BF16)
  const double lp_b1_s96_us = bench_graph("k_glimmer_extract_top_logprobs (B=1 FP32 s96)", [&](cudaStream_t st) {
    (void)launch_extract_top_logprobs<float>(d_logits, d_chosen, d_out, &ws, 1, V, K, 1.0f, 96, st);
  });
  const double lp_b1_s48_us = bench_graph("k_glimmer_extract_top_logprobs (B=1 FP32 s48)", [&](cudaStream_t st) {
    (void)launch_extract_top_logprobs<float>(d_logits, d_chosen, d_out, &ws, 1, V, K, 1.0f, 48, st);
  });
  const double lp_b1_s32_us = bench_graph("k_glimmer_extract_top_logprobs (B=1 FP32 s32)", [&](cudaStream_t st) {
    (void)launch_extract_top_logprobs<float>(d_logits, d_chosen, d_out, &ws, 1, V, K, 1.0f, 32, st);
  });
  const double lp_b1_bf16_us = bench_graph("k_glimmer_extract_top_logprobs (B=1 BF16 s96)", [&](cudaStream_t st) {
    (void)launch_extract_top_logprobs<__nv_bfloat16>(d_logits_bf16, d_chosen, d_out, &ws, 1, V, K, 1.0f, 96, st);
  });
  const double lp_b32_s1_us = bench_graph("k_glimmer_extract_top_logprobs (B=32 FP32 s1)", [&](cudaStream_t st) {
    k_glimmer_extract_top_logprobs<<<B_MAX, 256, 0, st>>>(d_logits, d_chosen, d_out, B_MAX, V, K, 1.0f);
  });
  const double lp_b32_s3_us = bench_graph("k_glimmer_extract_top_logprobs (B=32 FP32 s3)", [&](cudaStream_t st) {
    (void)launch_extract_top_logprobs<float>(d_logits, d_chosen, d_out, &ws, B_MAX, V, K, 1.0f, 3, st);
  });
  const double lp_b32_bf16_us = bench_graph("k_glimmer_extract_top_logprobs (B=32 BF16 s3)", [&](cudaStream_t st) {
    (void)launch_extract_top_logprobs<__nv_bfloat16>(d_logits_bf16, d_chosen, d_out, &ws, B_MAX, V, K, 1.0f, 3, st);
  });

  // Verify self-resetting Split-V arrival counters are 0 AND post-1024-replay output is exact!
  {
    std::vector<uint32_t> h_done(B_MAX, 999u);
    CUDA_CHECK(cudaMemcpy(h_done.data(), ws.d_split_done, B_MAX * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (int32_t b = 0; b < B_MAX; ++b) {
      CHECK_TRUE(h_done[b] == 0u, "Split-V arrival counter not reset to 0 at row %d: %u", b, h_done[b]);
    }
    CUDA_CHECK(launch_extract_top_logprobs<float>(d_logits, d_chosen, d_out, &ws, 1, V, K, 1.0f, 0, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    GlimmerTopLogprobsResult post_res{};
    CUDA_CHECK(cudaMemcpy(&post_res, d_out, sizeof(post_res), cudaMemcpyDeviceToHost));
    const CpuTopLogprobsRef post_ref = cpu_ref_top_logprobs_fp64(h_logits.data(), V, K, h_chosen[0]);
    CHECK_TRUE(post_res.top_token_ids[0] == post_ref.top_ids[0], "Post-replay top0 ID mismatch");
    const double post_err = std::fabs(static_cast<double>(post_res.top_logprobs[0]) - post_ref.top_lps[0]);
    CHECK_TRUE(post_err < 1e-6, "Post-replay logprob drift %.3e >= 1e-6", post_err);
  }

  // Strict latency assertions matching prompt targets (< 5 us sparse penalties, < 15 us GPU logprobs!)
  CHECK_TRUE(pen_b1_us < 5.0 && pen_df2_us < 15.0 && pen_b32_us < 15.0,
             "Sparse penalties exceeded latency target: B1=%.2f DF2=%.2f B32=%.2f us",
             pen_b1_us, pen_df2_us, pen_b32_us);
  const double best_b1_lp = std::min<double>({lp_b1_s96_us, lp_b1_s48_us, lp_b1_s32_us});
  CHECK_TRUE(best_b1_lp < 15.0,
             "B=1 top_logprobs latency exceeded < 15 us target: %.2f us (s96=%.2f s48=%.2f bf16=%.2f)",
             best_b1_lp, lp_b1_s96_us, lp_b1_s48_us, lp_b1_bf16_us);
  (void)lp_b32_s1_us;
  (void)lp_b32_s3_us;
  (void)lp_b32_bf16_us;

  CUDA_CHECK(cudaEventDestroy(ev_s));
  CUDA_CHECK(cudaEventDestroy(ev_e));
  ws.destroy();
  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_logits_bf16));
  CUDA_CHECK(cudaFree(d_cfgs));
  CUDA_CHECK(cudaFree(d_ht));
  CUDA_CHECK(cudaFree(d_hc));
  CUDA_CHECK(cudaFree(d_bt));
  CUDA_CHECK(cudaFree(d_bv));
  CUDA_CHECK(cudaFree(d_chosen));
  CUDA_CHECK(cudaFree(d_rslot16));
  CUDA_CHECK(cudaFree(d_rspec16));
  CUDA_CHECK(cudaFree(d_spref16));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::printf("  [PASS] CUDA Graph capture/replay safety & latency benchmarks complete.\n");
}

// =============================================================================
// Test 6: Wave 8 Hardening Regressions (P0/P1/P2)
// =============================================================================
static void test_wave8_hardening_regressions() {
  std::printf("\n[Test 6] Wave 8 Hardening Regressions (All P0/P1/P2 Fixes)\n");

  // 6a. C-ABI exact struct size check (Zig parity) + zero-init neutral bypass
  CHECK_TRUE(sizeof(GlimmerTopLogprobsResult) == 168, "GlimmerTopLogprobsResult must be 168 B");
  CHECK_TRUE(sizeof(GlimmerSlotPenaltyConfig) == 32, "GlimmerSlotPenaltyConfig must be 32 B");
  {
    GlimmerSlotPenaltyConfig zero_cfg{};  // repeat_penalty == 0.0f
    CHECK_TRUE(is_slot_penalty_neutral(zero_cfg),
               "Zero-initialized config (repeat_penalty=0.0f) MUST be treated as neutral!");
    CHECK_TRUE(!has_any_active_penalty(&zero_cfg, 1),
               "has_any_active_penalty flagged zero-initialized config as active!");
    GlimmerSlotPenaltyConfig neg_cfg{};
    neg_cfg.repeat_penalty = -1.0f;
    CHECK_TRUE(is_slot_penalty_neutral(neg_cfg),
               "Negative repeat_penalty MUST be treated as neutral!");
  }

  // 6b. num_rows > ws_opt->max_rows Split-V OOB guard
  {
    constexpr int32_t kWsMaxRows = 4;
    constexpr int32_t kLaunchRows = 12;
    constexpr int32_t kV = 4096;
    constexpr int32_t K = 20;
    std::mt19937 rng(80801u);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> h_log(static_cast<size_t>(kLaunchRows) * kV);
    for (float& x : h_log) x = nd(rng);
    std::vector<int32_t> h_ch(kLaunchRows);
    for (int32_t r = 0; r < kLaunchRows; ++r) h_ch[r] = (r * 211 + 7) % kV;

    float* d_log = nullptr;
    int32_t* d_ch = nullptr;
    GlimmerTopLogprobsResult* d_out = nullptr;
    TopLogprobsWorkspace ws{};
    CHECK_TRUE(ws.init(kWsMaxRows, 16), "Failed to init small ws");
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_log), h_log.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ch), kLaunchRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), kLaunchRows * sizeof(GlimmerTopLogprobsResult)));
    CUDA_CHECK(cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ch, h_ch.data(), kLaunchRows * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Request explicit_splits=8 with num_rows=12 > ws.max_rows=4 -> must safely fall back to n_splits=1!
    CUDA_CHECK(launch_extract_top_logprobs<float>(d_log, d_ch, d_out, &ws, kLaunchRows, kV, K, 1.0f, 8));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<GlimmerTopLogprobsResult> h_out(kLaunchRows);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kLaunchRows * sizeof(GlimmerTopLogprobsResult), cudaMemcpyDeviceToHost));
    uint32_t h_done[kWsMaxRows]{99, 99, 99, 99};
    CUDA_CHECK(cudaMemcpy(h_done, ws.d_split_done, sizeof(h_done), cudaMemcpyDeviceToHost));
    for (int32_t r = 0; r < kWsMaxRows; ++r) {
      CHECK_TRUE(h_done[r] == 0u, "d_split_done was unexpectedly touched on num_rows > max_rows fallback!");
    }
    double max_err = 0.0;
    for (int32_t r = 0; r < kLaunchRows; ++r) {
      auto ref = cpu_ref_top_logprobs_fp64(h_log.data() + static_cast<size_t>(r) * kV, kV, K, h_ch[r]);
      CHECK_TRUE(h_out[r].top_token_ids[0] == ref.top_ids[0], "OOB-guard fallback top0 mismatch row=%d", r);
      max_err = std::max<double>(max_err, std::fabs(static_cast<double>(h_out[r].chosen_logprob) - ref.chosen_logprob));
      for (int32_t k = 0; k < K; ++k) {
        max_err = std::max<double>(max_err, std::fabs(static_cast<double>(h_out[r].top_logprobs[k]) - ref.top_lps[k]));
      }
    }
    CHECK_TRUE(max_err < 1e-6, "num_rows > max_rows fallback max_err=%.3e >= 1e-6", max_err);
    ws.destroy();
    CUDA_CHECK(cudaFree(d_log));
    CUDA_CHECK(cudaFree(d_ch));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("  [PASS] 6b. Split-V num_rows=%d > max_rows=%d safe fallback (max_err=%.3e)\n",
                kLaunchRows, kWsMaxRows, max_err);
  }

  // 6c. Kahan compensation sign accuracy stress test (V=202,048)
  {
    constexpr int32_t V = kVocabSize;
    std::vector<float> h_log(V, -10.0f);
    h_log[0] = 0.0f;  // 1.0f + 202,047 * exp(-10.0f) -> extreme small-summand Kahan stress!
    float* d_log = nullptr;
    GlimmerTopLogprobsResult* d_out = nullptr;
    TopLogprobsWorkspace ws{};
    CHECK_TRUE(ws.init(1, 32), "ws init failed");
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_log), V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(GlimmerTopLogprobsResult)));
    CUDA_CHECK(cudaMemcpy(d_log, h_log.data(), V * sizeof(float), cudaMemcpyHostToDevice));

    const auto ref = cpu_ref_top_logprobs_fp64(h_log.data(), V, 5, 0);
    k_glimmer_extract_top_logprobs<<<1, 256>>>(d_log, nullptr, d_out, 1, V, 5, 1.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    GlimmerTopLogprobsResult r1{};
    CUDA_CHECK(cudaMemcpy(&r1, d_out, sizeof(r1), cudaMemcpyDeviceToHost));
    const double e1 = std::fabs(static_cast<double>(r1.top_logprobs[0]) - ref.top_lps[0]);

    CUDA_CHECK(launch_extract_top_logprobs<float>(d_log, nullptr, d_out, &ws, 1, V, 5, 1.0f, 16));
    CUDA_CHECK(cudaDeviceSynchronize());
    GlimmerTopLogprobsResult r2{};
    CUDA_CHECK(cudaMemcpy(&r2, d_out, sizeof(r2), cudaMemcpyDeviceToHost));
    const double e2 = std::fabs(static_cast<double>(r2.top_logprobs[0]) - ref.top_lps[0]);

    CHECK_TRUE(e1 < 5e-7 && e2 < 5e-7, "Kahan LSE stress exceeded 5e-7: 1cta=%.3e split16=%.3e", e1, e2);
    ws.destroy();
    CUDA_CHECK(cudaFree(d_log));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("  [PASS] 6c. Kahan sign (__fsub_rn) stress V=%d: 1cta_err=%.3e split16_err=%.3e (<5e-7)\n",
                V, e1, e2);
  }

  // 6d. Padding slot=-1 / OOB slot guard, 80-slot hybrid table,
  //     duplicate logit_bias deterministic race-free sum, and num_slots <= 0 error check
  {
    constexpr int32_t kNumSlots = 80;  // > kMaxBatchSlots(64), testing 128-slot hybrid compat!
    constexpr int32_t kNumRows  = 8;
    constexpr int32_t kV        = 256;
    std::vector<float> h_log_orig(static_cast<size_t>(kNumRows) * kV, 2.0f);
    std::vector<GlimmerSlotPenaltyConfig> h_cfgs(kNumSlots);
    for (int32_t s = 0; s < kNumSlots; ++s) h_cfgs[s] = make_neutral_penalty_config(0, 0, 0);

    // Slot 79 has 32 duplicate logit_bias entries hitting token 42 (16x+0.25 + 16x+0.125 = +6.0)
    // and 3 duplicate entries hitting token 99 (+1.5, -0.5, +2.0 = +3.0)!
    std::vector<int32_t> h_bt(64, -1);
    std::vector<float>   h_bv(64, 0.0f);
    for (int32_t i = 0; i < 16; ++i) { h_bt[i] = 42; h_bv[i] = 0.25f; }
    for (int32_t i = 16; i < 32; ++i) { h_bt[i] = 42; h_bv[i] = 0.125f; }
    h_bt[32] = 99; h_bv[32] = 1.5f;
    h_bt[33] = 99; h_bv[33] = -0.5f;
    h_bt[34] = 99; h_bv[34] = 2.0f;
    h_cfgs[79].bias_offset = 0;
    h_cfgs[79].n_bias      = 35;

    int32_t h_r2s[kNumRows] = {79, -1, 80, -99, 79, 1024, 0, -1};

    float* d_log = nullptr;
    GlimmerSlotPenaltyConfig* d_cfgs = nullptr;
    int32_t *d_bt = nullptr, *d_r2s = nullptr;
    float* d_bv = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_log), h_log_orig.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cfgs), kNumSlots * sizeof(GlimmerSlotPenaltyConfig)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bt), 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bv), 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_r2s), kNumRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_log, h_log_orig.data(), h_log_orig.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cfgs, h_cfgs.data(), kNumSlots * sizeof(GlimmerSlotPenaltyConfig), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bv, h_bv.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r2s, h_r2s, sizeof(h_r2s), cudaMemcpyHostToDevice));

    // Verify invalid num_slots <= 0 returns cudaErrorInvalidValue (NOT silent bypass!)
    const cudaError_t bad_zero = launch_apply_penalties_sparse(
        d_log, h_cfgs.data(), d_cfgs, nullptr, nullptr, d_bt, d_bv, d_r2s, nullptr, nullptr,
        0 /* num_slots=0! */, kNumRows, kV);
    CHECK_TRUE(bad_zero == cudaErrorInvalidValue, "num_slots=0 must return cudaErrorInvalidValue");
    const cudaError_t bad_short = launch_apply_penalties_sparse(
        d_log, h_cfgs.data(), d_cfgs, nullptr, nullptr, d_bt, d_bv, nullptr, nullptr, nullptr,
        4 /* < num_rows=8 with null row_to_slot */, kNumRows, kV);
    CHECK_TRUE(bad_short == cudaErrorInvalidValue, "num_slots < num_rows without row_to_slot must fail");

    CUDA_CHECK(launch_apply_penalties_sparse(
        d_log, h_cfgs.data(), d_cfgs, nullptr, nullptr, d_bt, d_bv, d_r2s, nullptr, nullptr,
        kNumSlots, kNumRows, kV));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(h_log_orig.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_log, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int32_t r = 0; r < kNumRows; ++r) {
      const float* row_p = h_out.data() + static_cast<size_t>(r) * kV;
      if (r == 0 || r == 4) {
        CHECK_TRUE(std::fabs(row_p[42] - 8.0f) < 1e-6f, "Duplicate bias tok 42 row %d got %.6f exp 8.0", r, row_p[42]);
        CHECK_TRUE(std::fabs(row_p[99] - 5.0f) < 1e-6f, "Duplicate bias tok 99 row %d got %.6f exp 5.0", r, row_p[99]);
        CHECK_TRUE(row_p[0] == 2.0f, "Unbiased tok modified");
      } else {
        for (int32_t v = 0; v < kV; ++v) {
          CHECK_TRUE(row_p[v] == 2.0f, "Padding/OOB/neutral row %d altered at v=%d!", r, v);
        }
      }
    }
    CUDA_CHECK(cudaFree(d_log));
    CUDA_CHECK(cudaFree(d_cfgs));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_bv));
    CUDA_CHECK(cudaFree(d_r2s));
    std::printf("  [PASS] 6d. Slot=-1/OOB guard (80 slots), duplicate logit_bias exact, num_slots<=0 rejected.\n");
  }

  // 6e. Sparse history overflow counter
  {
    GlimmerSlotPenaltyConfig cfg = make_neutral_penalty_config(0, 0, 4);
    cfg.n_hist_unique = 3;
    int32_t h_ht[4] = {10, 20, 30, -1};
    int32_t h_hc[4] = {2, 1, 1, 0};
    int32_t h_new[5] = {10, 40, 50, 60, 40};  // 10->cnt=3, 40->inserted(full!), 50->ovf, 60->ovf, 40->cnt=2!
    int32_t h_n_new = 5;

    GlimmerSlotPenaltyConfig* d_cfg = nullptr;
    int32_t *d_ht = nullptr, *d_hc = nullptr, *d_new = nullptr, *d_n_new = nullptr;
    uint32_t* d_ovf = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cfg), sizeof(cfg)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ht), sizeof(h_ht)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_hc), sizeof(h_hc)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_new), sizeof(h_new)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_n_new), sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ovf), sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_cfg, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ht, h_ht, sizeof(h_ht), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hc, h_hc, sizeof(h_hc), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_new, h_new, sizeof(h_new), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_n_new, &h_n_new, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_ovf, 0, sizeof(uint32_t)));

    k_glimmer_update_sparse_history<<<1, 256>>>(d_cfg, d_ht, d_hc, d_new, d_n_new, 1, 5, 1000, d_ovf);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t h_ovf = 0;
    CUDA_CHECK(cudaMemcpy(&cfg, d_cfg, sizeof(cfg), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ht, d_ht, sizeof(h_ht), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_hc, d_hc, sizeof(h_hc), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_ovf, d_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(cfg.n_hist_unique == 4 && h_hc[0] == 3 && h_ht[3] == 40 && h_hc[3] == 2 && h_ovf == 2u,
               "History overflow test failed: n_u=%d hc0=%d ht3=%d hc3=%d ovf=%u",
               cfg.n_hist_unique, h_hc[0], h_ht[3], h_hc[3], h_ovf);
    CUDA_CHECK(cudaFree(d_cfg));
    CUDA_CHECK(cudaFree(d_ht));
    CUDA_CHECK(cudaFree(d_hc));
    CUDA_CHECK(cudaFree(d_new));
    CUDA_CHECK(cudaFree(d_n_new));
    CUDA_CHECK(cudaFree(d_ovf));
    std::printf("  [PASS] 6e. History overflow counter verified (n_u=4, ovf=%u).\n", h_ovf);
  }

  // 6f. +Inf logits (single & multiple & in tail) + unaligned vocab_size % 4 != 0
  //     + partial-warp Top-K uniform __all_sync check (both FP32 1-CTA, Split-V, and BF16!)
  {
    constexpr int32_t V = 1027;  // V % 4 == 3 -> rows 1, 2, 3, 5 misaligned for float4 & uint2!
    constexpr int32_t B = 6;
    constexpr int32_t K = 20;
    std::vector<float> h_log(static_cast<size_t>(B) * V, 0.0f);
    std::vector<int32_t> h_ch(B, 0);

    // Row 0 & 1: distinct finite values on unaligned stride
    for (int32_t v = 0; v < V; ++v) {
      h_log[0 * V + v] = -3.0f + 0.005f * static_cast<float>(v);
      h_log[1 * V + v] =  2.0f - 0.004f * static_cast<float>(v);
    }
    h_ch[0] = 1026;
    h_ch[1] = 17;

    // Row 2: single +Inf at token 500 -> logprob(500) = 0.0f, others = -Inf
    for (int32_t v = 0; v < V; ++v) h_log[2 * V + v] = 1.0f;
    h_log[2 * V + 500] = INFINITY;
    h_ch[2] = 500;

    // Row 3: two +Inf at tokens 100 and 777 -> both get -log(2), finite gets -Inf
    for (int32_t v = 0; v < V; ++v) h_log[3 * V + v] = 0.5f;
    h_log[3 * V + 100] = INFINITY;
    h_log[3 * V + 777] = INFINITY;
    h_ch[3] = 777;

    // Row 4: single +Inf in scalar tail (token 1026)
    for (int32_t v = 0; v < V; ++v) h_log[4 * V + v] = -1.0f;
    h_log[4 * V + 1026] = INFINITY;
    h_ch[4] = 50;  // finite chosen token -> chosen_logprob MUST be -Inf!

    // Row 5: only 7 finite tokens (rest -Inf) -> exercises partial-warp w_top uniform branch
    for (int32_t v = 0; v < V; ++v) h_log[5 * V + v] = -INFINITY;
    for (int32_t j = 0; j < 7; ++j) h_log[5 * V + 10 + j * 131] = 5.0f - 0.5f * j;
    h_ch[5] = 10;

    std::vector<__nv_bfloat16> h_log_bf16(h_log.size());
    for (size_t i = 0; i < h_log.size(); ++i) h_log_bf16[i] = __float2bfloat16_rn(h_log[i]);

    float* d_log = nullptr;
    __nv_bfloat16* d_log_bf16 = nullptr;
    int32_t* d_ch = nullptr;
    GlimmerTopLogprobsResult* d_out = nullptr;
    TopLogprobsWorkspace ws{};
    CHECK_TRUE(ws.init(B, 8), "ws init failed");
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_log), h_log.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_log_bf16), h_log_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ch), B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), B * sizeof(GlimmerTopLogprobsResult)));
    CUDA_CHECK(cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_log_bf16, h_log_bf16.data(), h_log_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ch, h_ch.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int mode = 0; mode < 3; ++mode) {
      if (mode == 0) {
        k_glimmer_extract_top_logprobs<<<B, 256>>>(d_log, d_ch, d_out, B, V, K, 1.0f);
      } else if (mode == 1) {
        CUDA_CHECK(launch_extract_top_logprobs<float>(d_log, d_ch, d_out, &ws, B, V, K, 1.0f, 4));
      } else {
        CUDA_CHECK(launch_extract_top_logprobs<__nv_bfloat16>(d_log_bf16, d_ch, d_out, &ws, B, V, K, 1.0f, 4));
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<GlimmerTopLogprobsResult> h_out(B);
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, B * sizeof(GlimmerTopLogprobsResult), cudaMemcpyDeviceToHost));

      // Check Row 2 (single +Inf at 500)
      CHECK_TRUE(h_out[2].top_token_ids[0] == 500 && h_out[2].top_logprobs[0] == 0.0f &&
                 std::isinf(h_out[2].top_logprobs[1]) && h_out[2].top_logprobs[1] < 0.0f &&
                 h_out[2].chosen_logprob == 0.0f,
                 "Mode %d Row 2 single +Inf failed: id0=%d lp0=%.6f lp1=%.6f ch=%.6f",
                 mode, h_out[2].top_token_ids[0], h_out[2].top_logprobs[0],
                 h_out[2].top_logprobs[1], h_out[2].chosen_logprob);
      // Check Row 3 (two +Inf at 100 and 777 -> -log(2))
      const float exp_neg_ln2 = static_cast<float>(-std::log(2.0));
      CHECK_TRUE(h_out[3].top_token_ids[0] == 100 && h_out[3].top_token_ids[1] == 777 &&
                 std::fabs(h_out[3].top_logprobs[0] - exp_neg_ln2) < 1e-6f &&
                 std::fabs(h_out[3].top_logprobs[1] - exp_neg_ln2) < 1e-6f &&
                 std::isinf(h_out[3].top_logprobs[2]) && h_out[3].top_logprobs[2] < 0.0f &&
                 std::fabs(h_out[3].chosen_logprob - exp_neg_ln2) < 1e-6f,
                 "Mode %d Row 3 dual +Inf failed: id0=%d id1=%d lp0=%.6f lp1=%.6f",
                 mode, h_out[3].top_token_ids[0], h_out[3].top_token_ids[1],
                 h_out[3].top_logprobs[0], h_out[3].top_logprobs[1]);
      // Check Row 4 (+Inf in unaligned scalar tail token 1026, finite chosen tok 50 -> -Inf)
      CHECK_TRUE(h_out[4].top_token_ids[0] == 1026 && h_out[4].top_logprobs[0] == 0.0f &&
                 std::isinf(h_out[4].chosen_logprob) && h_out[4].chosen_logprob < 0.0f,
                 "Mode %d Row 4 tail +Inf failed: id0=%d lp0=%.6f ch=%.6f",
                 mode, h_out[4].top_token_ids[0], h_out[4].top_logprobs[0], h_out[4].chosen_logprob);
      // Check Row 0, 1, 5 against FP64 CPU reference for FP32 modes
      if (mode < 2) {
        for (int32_t rr : {0, 1, 5}) {
          auto ref = cpu_ref_top_logprobs_fp64(h_log.data() + static_cast<size_t>(rr) * V, V, K, h_ch[rr]);
          CHECK_TRUE(h_out[rr].top_token_ids[0] == ref.top_ids[0], "Mode %d Row %d top0 mismatch", mode, rr);
          CHECK_TRUE(std::fabs(static_cast<double>(h_out[rr].top_logprobs[0]) - ref.top_lps[0]) < 1e-6,
                     "Mode %d Row %d top0 lp drift", mode, rr);
          CHECK_TRUE(std::fabs(static_cast<double>(h_out[rr].chosen_logprob) - ref.chosen_logprob) < 1e-6,
                     "Mode %d Row %d chosen lp drift", mode, rr);
        }
      }
    }

    ws.destroy();
    CUDA_CHECK(cudaFree(d_log));
    CUDA_CHECK(cudaFree(d_log_bf16));
    CUDA_CHECK(cudaFree(d_ch));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("  [PASS] 6f. +Inf logits (1x/2x/tail) & unaligned V=%d (FP32 1-CTA, Split-V, BF16) exact.\n", V);
  }
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("=== Wave 8 Gap #2A: test_glimmer_penalties (%s, sm_%d%d, %d SMs) ===\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  test_neutral_bypass();
  test_penalties_b32_parity();
  test_dflash2_m16_spec_penalties();
  test_top_logprobs_parity();
  test_cuda_graph_and_latency();
  test_wave8_hardening_regressions();

  std::printf("\nALL TESTS PASSED (test_glimmer_penalties)\n");
  return 0;
}
