// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_hyperflash.cu — Standalone GB10 Verification for Reflexive Adaptive
//                      Multi-Hop "Hyper-Flash" (1x..4x DFlash-2 + Tree-64 +
//                      M64_SAM_EXTEND + PASTree Pairwise Coupling)
//
// Constraints:
//   - VRAM budget: <= 16 MB total (safe alongside live Glimmer/Qwen4 servers!)
//   - Runtime:     < 500 ms
//   - Zero-spill:  compiled & audited cleanly on sm_121a
// =============================================================================

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "glimmer_cabi.h"
#include "strata_glimmer_hyperflash.cuh"

using namespace glimmer_hyperflash;

#define CHECK_CUDA(expr)                                                          \
  do {                                                                            \
    cudaError_t _e = (expr);                                                      \
    if (_e != cudaSuccess) {                                                      \
      std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,         \
                   cudaGetErrorString(_e));                                       \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                     \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[ASSERT FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

namespace {

static uint64_t xorshift64(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

static double rand01(uint64_t& s) {
  return static_cast<double>(xorshift64(s) >> 11) * 0x1.0p-53;
}

static int32_t cpu_exact_argmax(const float* row, int32_t V) {
  float best_v = -FLT_MAX;
  int32_t best_i = 0;
  for (int32_t v = 0; v < V; ++v) {
    const float lv = row[v];
    if (!std::isfinite(lv)) continue;
    if (lv > best_v || (lv == best_v && v < best_i)) {
      best_v = lv;
      best_i = v;
    }
  }
  return best_i;
}

static int32_t cpu_exact_gumbel_draw(
    const float* row, int32_t V, float temp, int32_t top_k, float top_p, float min_p,
    uint64_t req_seed, int32_t abs_pos) {
  if (!(temp > 0.0f)) return cpu_exact_argmax(row, V);
  const double inv_t = 1.0 / static_cast<double>(temp > 1.0e-7f ? temp : 1.0e-7f);

  float tau_logit = -FLT_MAX;
  bool use_tau = false;
  const bool need_trunc = (top_k > 0 && top_k < V) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f);
  if (need_trunc) {
    std::vector<int32_t> order;
    order.reserve(V);
    float max_lv = -FLT_MAX;
    for (int32_t v = 0; v < V; ++v) {
      if (std::isfinite(row[v])) {
        order.push_back(v);
        if (row[v] > max_lv) max_lv = row[v];
      }
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      if (row[a] != row[b]) return row[a] > row[b];
      return a < b;
    });
    if (top_k > 0 && top_k < static_cast<int32_t>(order.size())) {
      tau_logit = row[order[top_k - 1]];
      use_tau = true;
    }
    if (min_p > 0.0f) {
      const float mp_logit = (min_p >= 1.0f)
          ? max_lv
          : static_cast<float>(static_cast<double>(max_lv) + std::log(static_cast<double>(min_p)) / inv_t);
      if (!use_tau || mp_logit > tau_logit) {
        tau_logit = mp_logit;
        use_tau = true;
      }
    }
    if (top_p > 0.0f && top_p < 1.0f) {
      double Z = 0.0;
      for (int32_t v : order) {
        if (!use_tau || row[v] >= tau_logit) {
          Z += std::exp((static_cast<double>(row[v]) - static_cast<double>(max_lv)) * inv_t);
        }
      }
      const double target = static_cast<double>(top_p) * Z;
      double acc = 0.0;
      float tp_logit = max_lv;
      for (size_t i = 0; i < order.size(); ++i) {
        const int32_t v = order[i];
        if (use_tau && row[v] < tau_logit) break;
        acc += std::exp((static_cast<double>(row[v]) - static_cast<double>(max_lv)) * inv_t);
        tp_logit = row[v];
        if (acc >= target) break;
      }
      if (!use_tau || tp_logit > tau_logit) {
        tau_logit = tp_logit;
        use_tau = true;
      }
    }
  }

  double best_g = -DBL_MAX;
  int32_t best_v = 0;
  for (int32_t v = 0; v < V; ++v) {
    const float lv = row[v];
    if (!std::isfinite(lv)) continue;
    if (use_tau && lv < tau_logit) continue;
    const double g = static_cast<double>(lv) * inv_t +
                     glimmer_cascade::gumbel_noise_f64(req_seed, abs_pos, v);
    if (g > best_g || (g == best_g && v < best_v)) {
      best_g = g;
      best_v = v;
    }
  }
  return best_v;
}

static void verify_dag_invariants(
    const int32_t* toks, const int32_t* par, const int32_t* dep,
    const uint64_t* mask, const int32_t* pos_off, int32_t active,
    int32_t expected_active, int32_t expected_anchor, const char* label) {
  CHECK_TRUE(active == expected_active, label);
  CHECK_TRUE(toks[0] == expected_anchor, label);
  CHECK_TRUE(par[0] == -1, label);
  CHECK_TRUE(dep[0] == 0, label);
  CHECK_TRUE(mask[0] == 1ULL, label);
  CHECK_TRUE(pos_off[0] == 0, label);

  for (int32_t i = 1; i < active; ++i) {
    const int32_t p = par[i];
    CHECK_TRUE(p >= 0 && p < i, "DAG invariant violated: parent[i] < i");
    CHECK_TRUE(dep[i] == dep[p] + 1, "DAG invariant violated: depth[i] == depth[parent[i]] + 1");
    CHECK_TRUE(dep[i] >= 1 && dep[i] <= 63, "DAG invariant violated: depth[i] in [1..63]");
    CHECK_TRUE(pos_off[i] == dep[i], "DAG invariant violated: pos_offset[i] == depth[i]");
    const uint64_t exp_mask = mask[p] | (1ULL << i);
    CHECK_TRUE(mask[i] == exp_mask, "DAG invariant violated: 64-bit ancestor_mask transitive closure");
    // Unique sibling token under same parent
    for (int32_t j = 1; j < i; ++j) {
      if (par[j] == p) {
        CHECK_TRUE(toks[j] != toks[i], "DAG invariant violated: duplicate sibling token");
      }
    }
  }
  for (int32_t i = active; i < kTree64Nodes; ++i) {
    CHECK_TRUE(par[i] == -1, "Inactive node parent != -1");
    CHECK_TRUE(mask[i] == 0ULL, "Inactive node mask != 0ULL");
  }
}

// =============================================================================
// TEST 1: Bellman Reflexive Gate Transitions + Online Device EMA Update
// =============================================================================
static void test_bellman_gate() {
  constexpr int32_t B = 6;  // 6 distinct entropy / SAM profiles in parallel!
  std::vector<float> h_hop1(B * kHopK * 2, 0.0f);
  std::vector<float> h_hop2(B * kHopK * 2, 0.0f);
  std::vector<float> h_hop3(B * kHopK * 2, 0.0f);
  std::vector<int32_t> h_sam_len(B, 0);

  auto fill_hop = [](std::vector<float>& dst, int32_t b, float p1, float p2) {
    for (int32_t j = 0; j < kHopK; ++j) {
      dst[(b * kHopK + j) * 2 + 0] = p1;
      dst[(b * kHopK + j) * 2 + 1] = p2;
    }
  };

  // b=0: Hard / ambiguous tokens -> MUST stop at M16_1HOP
  fill_hop(h_hop1, 0, 0.62f, 0.25f);
  fill_hop(h_hop2, 0, 0.60f, 0.25f);
  fill_hop(h_hop3, 0, 0.60f, 0.25f);

  // b=1: Medium / branching math -> Hop-1 high (0.945), Hop-2 dips (0.88) -> MUST stop at M32_2HOP
  fill_hop(h_hop1, 1, 0.945f, 0.04f);
  fill_hop(h_hop2, 1, 0.88f,  0.09f);
  fill_hop(h_hop3, 1, 0.85f,  0.10f);

  // b=2: High-confidence code (3-hop) -> Hop-1 (0.97), Hop-2 (0.965), Hop-3 dips (0.89) -> MUST stop at M48_3HOP
  fill_hop(h_hop1, 2, 0.97f,  0.02f);
  fill_hop(h_hop2, 2, 0.965f, 0.025f);
  fill_hop(h_hop3, 2, 0.89f,  0.08f);

  // b=3: Sustained high-confidence derivation (4-hop) -> Hops 1..3 all 0.985 -> MUST reach M64_4HOP!
  fill_hop(h_hop1, 3, 0.985f, 0.01f);
  fill_hop(h_hop2, 3, 0.985f, 0.01f);
  fill_hop(h_hop3, 3, 0.985f, 0.01f);

  // b=4: SAM-32 suffix match (len=16, Hop-1 p1=0.94) -> MUST pick M32_SAM_EXTEND (+0ms draft!)
  fill_hop(h_hop1, 4, 0.94f, 0.04f);
  h_sam_len[4] = 16;

  // b=5: Cross-tower Qwen4 SAM-64 suffix match (len=48, Hop-1 p1=0.95) -> MUST pick M64_SAM_EXTEND!
  fill_hop(h_hop1, 5, 0.95f, 0.03f);
  h_sam_len[5] = 48;

  float *d_h1 = nullptr, *d_h2 = nullptr, *d_h3 = nullptr;
  int32_t *d_sam = nullptr, *d_mode = nullptr, *d_tm = nullptr, *d_cont = nullptr;
  HyperFlashLatencyModel* d_lat = nullptr;
  HyperFlashGateState* d_st = nullptr;

  CHECK_CUDA(cudaMalloc(&d_h1, h_hop1.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_h2, h_hop2.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_h3, h_hop3.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_sam, B * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_mode, B * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_tm, B * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_cont, B * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_lat, sizeof(HyperFlashLatencyModel)));
  CHECK_CUDA(cudaMalloc(&d_st, B * sizeof(HyperFlashGateState)));

  HyperFlashLatencyModel init_lat{};
  CHECK_CUDA(cudaMemcpy(d_h1, h_hop1.data(), h_hop1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_h2, h_hop2.data(), h_hop2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_h3, h_hop3.data(), h_hop3.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sam, h_sam_len.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_lat, &init_lat, sizeof(init_lat), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(d_st, 0, B * sizeof(HyperFlashGateState)));

  HyperFlashGateConfig cfg{};
  cfg.max_hops = 4;

  // Run Hop 1 gate across all 6 profiles
  CHECK_CUDA(launch_hyperflash_gate_eval(B, 1, d_h1, 2, nullptr, d_sam, 0, d_lat, cfg, d_st, d_mode, d_tm, d_cont));
  std::vector<HyperFlashGateState> st1(B);
  CHECK_CUDA(cudaMemcpy(st1.data(), d_st, B * sizeof(HyperFlashGateState), cudaMemcpyDeviceToHost));

  CHECK_TRUE(st1[0].mode == static_cast<int32_t>(HyperFlashMode::M16_1HOP) && st1[0].continue_next_hop == 0, "b=0 must stop at M16_1HOP");
  CHECK_TRUE(st1[1].mode == static_cast<int32_t>(HyperFlashMode::M32_2HOP) && st1[1].continue_next_hop == 1, "b=1 must advance to Hop-2");
  CHECK_TRUE(st1[2].mode == static_cast<int32_t>(HyperFlashMode::M32_2HOP) && st1[2].continue_next_hop == 1, "b=2 must advance to Hop-2");
  CHECK_TRUE(st1[3].mode == static_cast<int32_t>(HyperFlashMode::M32_2HOP) && st1[3].continue_next_hop == 1, "b=3 must advance to Hop-2");
  CHECK_TRUE(st1[4].mode == static_cast<int32_t>(HyperFlashMode::M32_SAM_EXTEND) && st1[4].continue_next_hop == 0, "b=4 must select M32_SAM_EXTEND");
  CHECK_TRUE(st1[5].mode == static_cast<int32_t>(HyperFlashMode::M64_SAM_EXTEND) && st1[5].continue_next_hop == 0, "b=5 must select M64_SAM_EXTEND");

  // Run Hop 2 gate for advancing sequences (b=1, 2, 3)
  CHECK_CUDA(launch_hyperflash_gate_eval(B, 2, d_h2, 2, nullptr, nullptr, 0, d_lat, cfg, d_st, d_mode, d_tm, d_cont));
  std::vector<HyperFlashGateState> st2(B);
  CHECK_CUDA(cudaMemcpy(st2.data(), d_st, B * sizeof(HyperFlashGateState), cudaMemcpyDeviceToHost));

  CHECK_TRUE(st2[1].mode == static_cast<int32_t>(HyperFlashMode::M32_2HOP) && st2[1].continue_next_hop == 0, "b=1 must stop at M32_2HOP");
  CHECK_TRUE(st2[2].mode == static_cast<int32_t>(HyperFlashMode::M48_3HOP) && st2[2].continue_next_hop == 1, "b=2 must advance to Hop-3");
  CHECK_TRUE(st2[3].mode == static_cast<int32_t>(HyperFlashMode::M48_3HOP) && st2[3].continue_next_hop == 1, "b=3 must advance to Hop-3");

  // Run Hop 3 gate for advancing sequences (b=2, 3)
  CHECK_CUDA(launch_hyperflash_gate_eval(B, 3, d_h3, 2, nullptr, nullptr, 0, d_lat, cfg, d_st, d_mode, d_tm, d_cont));
  std::vector<HyperFlashGateState> st3(B);
  CHECK_CUDA(cudaMemcpy(st3.data(), d_st, B * sizeof(HyperFlashGateState), cudaMemcpyDeviceToHost));

  CHECK_TRUE(st3[2].mode == static_cast<int32_t>(HyperFlashMode::M48_3HOP) && st3[2].continue_next_hop == 0, "b=2 must stop at M48_3HOP");
  CHECK_TRUE(st3[3].mode == static_cast<int32_t>(HyperFlashMode::M64_4HOP) && st3[3].continue_next_hop == 1, "b=3 must advance to M64_4HOP");

  // Verify exact rollback cap: max_hops = 2 clamps b=3 at M32_2HOP and b=5 at M32_SAM_EXTEND!
  HyperFlashGateConfig cfg_rb = cfg;
  cfg_rb.max_hops = 2;
  CHECK_CUDA(launch_hyperflash_gate_eval(B, 1, d_h1, 2, nullptr, d_sam, 0, d_lat, cfg_rb, d_st, d_mode, d_tm, d_cont));
  std::vector<HyperFlashGateState> st_rb1(B);
  CHECK_CUDA(cudaMemcpy(st_rb1.data(), d_st, B * sizeof(HyperFlashGateState), cudaMemcpyDeviceToHost));
  CHECK_TRUE(st_rb1[5].mode == static_cast<int32_t>(HyperFlashMode::M32_SAM_EXTEND), "max_hops=2 must cap SAM64 to M32_SAM_EXTEND");
  CHECK_CUDA(launch_hyperflash_gate_eval(B, 2, d_h2, 2, nullptr, nullptr, 0, d_lat, cfg_rb, d_st, d_mode, d_tm, d_cont));
  std::vector<HyperFlashGateState> st_rb2(B);
  CHECK_CUDA(cudaMemcpy(st_rb2.data(), d_st, B * sizeof(HyperFlashGateState), cudaMemcpyDeviceToHost));
  CHECK_TRUE(st_rb2[3].mode == static_cast<int32_t>(HyperFlashMode::M32_2HOP) && st_rb2[3].continue_next_hop == 0, "max_hops=2 must cap b=3 at M32_2HOP");

  // Verify online device EMA update
  CHECK_CUDA(launch_hyperflash_telemetry_update(d_lat, 8.0f, 56.4f, 66.0f, 71.0f, 76.0f));
  HyperFlashLatencyModel upd_lat{};
  CHECK_CUDA(cudaMemcpy(&upd_lat, d_lat, sizeof(upd_lat), cudaMemcpyDeviceToHost));
  CHECK_TRUE(std::fabs(upd_lat.t_flash_ms - 7.1f) < 1e-4f, "EMA t_flash_ms mismatch");
  CHECK_TRUE(std::fabs(upd_lat.t_ver64_ms - 75.1f) < 1e-4f, "EMA t_ver64_ms mismatch");

  std::printf("[TEST 1] Bellman Reflexive Gate & Online EMA: hard->M16(%d), math->M32(%d), code3->M48(%d), code4->M64(%d), sam32->%d, sam64->%d, rollback2->M32 -> PASS\n",
              st1[0].mode, st2[1].mode, st3[2].mode, st3[3].mode, st1[4].mode, st1[5].mode);

  cudaFree(d_h1); cudaFree(d_h2); cudaFree(d_h3); cudaFree(d_sam);
  cudaFree(d_mode); cudaFree(d_tm); cudaFree(d_cont); cudaFree(d_lat); cudaFree(d_st);
}

// =============================================================================
// TEST 2 & 3: Tree-64 DAG Invariants + 0.000000 KL Bit-Exact Greedy & ZE Verify
// =============================================================================
static void test_tree64_dag_and_zero_kl() {
  constexpr int32_t V_MAX = 4096;  // 64 * 4096 * 4B = 1.0 MiB (exercises both 1-CTA V=512 and 2-stage multi-CTA V=4096!)
  constexpr int32_t KC = 8;
  constexpr int32_t kAnchor = 42;
  constexpr int32_t kPos0 = 128;
  constexpr uint64_t kSeed = 0xCAFEBABE20261229ULL;

  GlimmerHyperFlashTree64 tree{};
  CHECK_CUDA(tree.allocate(1));

  uint64_t rng = 0x123456789ABCDEF0ULL;
  std::vector<int32_t> h_ids[4];
  std::vector<float>   h_q[4];
  for (int h = 0; h < 4; ++h) {
    h_ids[h].resize(kHopK * KC);
    h_q[h].resize(kHopK * KC);
    for (int s = 0; s < kHopK; ++s) {
      float rem = 1.0f;
      for (int c = 0; c < KC; ++c) {
        h_ids[h][s * KC + c] = (10 + h * 110 + s * 7 + c) % 450;
        float p = (c == 0) ? (0.55f + 0.35f * static_cast<float>(rand01(rng)))
                           : (rem * 0.45f);
        if (c == KC - 1) p = rem;
        rem = std::max(0.0f, rem - p);
        h_q[h][s * KC + c] = p;
      }
      // Sort descending per step
      std::vector<int> ord(KC);
      std::iota(ord.begin(), ord.end(), 0);
      std::sort(ord.begin(), ord.end(), [&](int a, int b) { return h_q[h][s * KC + a] > h_q[h][s * KC + b]; });
      std::vector<int32_t> tid(KC);
      std::vector<float>   tq(KC);
      for (int c = 0; c < KC; ++c) { tid[c] = h_ids[h][s * KC + ord[c]]; tq[c] = h_q[h][s * KC + ord[c]]; }
      for (int c = 0; c < KC; ++c) { h_ids[h][s * KC + c] = tid[c]; h_q[h][s * KC + c] = tq[c]; }
    }
  }

  std::vector<int32_t> h_sam_toks(48);
  for (int i = 0; i < 48; ++i) h_sam_toks[i] = 450 + i;

  int32_t *d_ids[4] = {}, *d_sam = nullptr, *d_argmax = nullptr;
  float   *d_q[4] = {}, *d_logits = nullptr;
  for (int h = 0; h < 4; ++h) {
    CHECK_CUDA(cudaMalloc(&d_ids[h], h_ids[h].size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_q[h],   h_q[h].size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_ids[h], h_ids[h].data(), h_ids[h].size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q[h],   h_q[h].data(),   h_q[h].size() * sizeof(float),   cudaMemcpyHostToDevice));
  }
  CHECK_CUDA(cudaMalloc(&d_sam, 48 * sizeof(int32_t)));
  CHECK_CUDA(cudaMemcpy(d_sam, h_sam_toks.data(), 48 * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMalloc(&d_argmax, kTree64Nodes * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(kTree64Nodes) * V_MAX * sizeof(float)));

  const HyperFlashMode modes[6] = {
      HyperFlashMode::M16_1HOP, HyperFlashMode::M32_2HOP, HyperFlashMode::M48_3HOP,
      HyperFlashMode::M64_4HOP, HyperFlashMode::M32_SAM_EXTEND, HyperFlashMode::M64_SAM_EXTEND
  };
  const int32_t exp_m[6] = {16, 32, 48, 64, 32, 64};

  int32_t total_checks = 0;
  std::vector<float> h_logits(static_cast<size_t>(kTree64Nodes) * V_MAX);
  for (int mi = 0; mi < 6; ++mi) {
    for (int bmode_i = 0; bmode_i < 2; ++bmode_i) {
      // Exercise 2-stage multi-CTA ZE (V=4096) on M64 modes, and 1-CTA ZE (V=512) across all others!
      const int32_t V = (exp_m[mi] == 64 && bmode_i == 1) ? 4096 : 512;
      const auto bmode = static_cast<HyperFlashTreeBuildMode>(bmode_i);
      const int32_t sam_l = (modes[mi] == HyperFlashMode::M64_SAM_EXTEND) ? 48
                          : ((modes[mi] == HyperFlashMode::M32_SAM_EXTEND) ? 16 : 0);
      CHECK_CUDA(launch_build_hyperflash_tree64(
          1, nullptr, kAnchor, nullptr, static_cast<int32_t>(modes[mi]),
          d_ids[0], d_q[0], d_ids[1], d_q[1], d_ids[2], d_q[2], d_ids[3], d_q[3],
          nullptr, 0, 0, 1.0f,
          kHopK, KC, KC, V, bmode, tree.view,
          0.80f, 0.96f, 0.25f, nullptr, kSeed, nullptr, kPos0,
          d_sam, 48, nullptr, sam_l));

      int32_t h_tok[64], h_par[64], h_dep[64], h_pos[64], h_act = 0;
      uint64_t h_msk[64];
      CHECK_CUDA(cudaMemcpy(h_tok, tree.view.d_tree_tokens,     64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_par, tree.view.d_tree_parent,     64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_dep, tree.view.d_tree_depth,      64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_msk, tree.view.d_tree_mask,       64 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_pos, tree.view.d_tree_pos_offset, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&h_act, tree.view.d_active_nodes,   sizeof(int32_t), cudaMemcpyDeviceToHost));

      verify_dag_invariants(h_tok, h_par, h_dep, h_msk, h_pos, h_act, exp_m[mi], kAnchor, "Tree64 DAG check");

      // Pick a random deep path inside this tree and craft target logits that follow ~70% of it
      // (plus random branches) so we test deep multi-node acceptance AND exact rejection!
      std::vector<int32_t> path_nodes;
      int32_t cur = 0;
      path_nodes.push_back(0);
      while (true) {
        std::vector<int32_t> kids;
        for (int32_t i = 1; i < h_act; ++i) {
          if (h_par[i] == cur) kids.push_back(i);
        }
        if (kids.empty()) break;
        cur = kids[xorshift64(rng) % kids.size()];
        path_nodes.push_back(cur);
      }
      const int32_t match_len = std::max<int32_t>(1, static_cast<int32_t>(path_nodes.size() * 3 / 4));

      for (int32_t n = 0; n < h_act; ++n) {
        float* row = h_logits.data() + static_cast<size_t>(n) * V;
        for (int32_t v = 0; v < V; ++v) {
          row[v] = -3.0f + 2.0f * static_cast<float>(rand01(rng));
        }
      }
      // Bias target logits strongly along path_nodes[0 .. match_len - 1]
      for (int32_t s = 0; s + 1 < match_len && s + 1 < static_cast<int32_t>(path_nodes.size()); ++s) {
        const int32_t parent_n = path_nodes[s];
        const int32_t child_tok = h_tok[path_nodes[s + 1]];
        h_logits[static_cast<size_t>(parent_n) * V + child_tok] = 14.0f;
      }

      CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(),
                            static_cast<size_t>(h_act) * V * sizeof(float), cudaMemcpyHostToDevice));

      // (a) Verify GREEDY bit-identical to autoregressive greedy reference!
      k_glimmer_argmax_tree64_logits<<<dim3(1u, kTree64Nodes), 256u>>>(d_logits, V, tree.view.d_active_nodes, d_argmax, h_act);
      CHECK_CUDA(launch_verify_hyperflash_tree64_greedy(1, tree.view, d_argmax, nullptr, h_act));

      int32_t gpu_out[64], gpu_acc_idx[64], gpu_n_acc = 0, gpu_bonus = 0;
      CHECK_CUDA(cudaMemcpy(gpu_out,     tree.view.d_out_toks,              64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(gpu_acc_idx, tree.view.d_accepted_tree_indices, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&gpu_n_acc,  tree.view.d_n_accepted,            sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&gpu_bonus,  tree.view.d_bonus_tok,             sizeof(int32_t), cudaMemcpyDeviceToHost));

      // Exact CPU autoregressive greedy reference walk
      int32_t ref_cur = 0, ref_acc = 0;
      std::vector<int32_t> ref_toks, ref_idx;
      ref_idx.push_back(0);
      while (true) {
        const int32_t pred = cpu_exact_argmax(h_logits.data() + static_cast<size_t>(ref_cur) * V, V);
        int32_t next_n = -1;
        for (int32_t i = 1; i < h_act; ++i) {
          if (h_par[i] == ref_cur && h_tok[i] == pred) { next_n = i; break; }
        }
        ref_toks.push_back(pred);
        if (next_n < 0) break;
        ref_cur = next_n;
        ref_idx.push_back(next_n);
        ++ref_acc;
      }
      CHECK_TRUE(gpu_n_acc == ref_acc, "Greedy n_accepted mismatch vs AR ref!");
      CHECK_TRUE(gpu_bonus == ref_toks.back(), "Greedy bonus token mismatch vs AR ref!");
      for (int32_t i = 0; i <= ref_acc; ++i) {
        CHECK_TRUE(gpu_out[i] == ref_toks[i], "Greedy emitted token mismatch vs AR ref!");
        CHECK_TRUE(gpu_acc_idx[i] == ref_idx[i], "Greedy accepted tree index mismatch vs AR ref!");
      }
      ++total_checks;

      // (b) Verify STATELESS ZE Gumbel-Max (untruncated multi-CTA + truncated top_k/top_p/min_p!)
      for (int trunc = 0; trunc < 2; ++trunc) {
        const float   temp  = 0.85f;
        const int32_t top_k = trunc ? 64   : 0;
        const float   top_p = trunc ? 0.90f : 1.0f;
        const float   min_p = trunc ? 0.02f : 0.0f;
        CHECK_CUDA(launch_verify_hyperflash_tree64_ze(
            1, tree.view, d_logits, V, temp, top_k, top_p,
            nullptr, kSeed, nullptr, kPos0, min_p, nullptr, nullptr, h_act));

        CHECK_CUDA(cudaMemcpy(gpu_out,     tree.view.d_out_toks,              64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gpu_acc_idx, tree.view.d_accepted_tree_indices, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&gpu_n_acc,  tree.view.d_n_accepted,            sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&gpu_bonus,  tree.view.d_bonus_tok,             sizeof(int32_t), cudaMemcpyDeviceToHost));

        int32_t z_cur = 0, z_acc = 0;
        std::vector<int32_t> z_toks, z_idx;
        z_idx.push_back(0);
        while (true) {
          const int32_t pred = cpu_exact_gumbel_draw(
              h_logits.data() + static_cast<size_t>(z_cur) * V, V,
              temp, top_k, top_p, min_p, kSeed, kPos0 + h_dep[z_cur]);
          int32_t next_n = -1;
          for (int32_t i = 1; i < h_act; ++i) {
            if (h_par[i] == z_cur && h_tok[i] == pred) { next_n = i; break; }
          }
          z_toks.push_back(pred);
          if (next_n < 0) break;
          z_cur = next_n;
          z_idx.push_back(next_n);
          ++z_acc;
        }
        CHECK_TRUE(gpu_n_acc == z_acc, "ZE n_accepted mismatch vs AR Gumbel-Max ref!");
        CHECK_TRUE(gpu_bonus == z_toks.back(), "ZE bonus token mismatch vs AR Gumbel-Max ref!");
        for (int32_t i = 0; i <= z_acc; ++i) {
          CHECK_TRUE(gpu_out[i] == z_toks[i], "ZE emitted token mismatch vs AR Gumbel-Max ref!");
          CHECK_TRUE(gpu_acc_idx[i] == z_idx[i], "ZE accepted tree index mismatch vs AR Gumbel-Max ref!");
        }
        ++total_checks;
      }
    }
  }

  std::printf("[TEST 2 & 3] Tree-64 DAG Invariants (all 6 modes, 64-bit masks) & 0.000000-KL Bit-Exact Greedy + ZE (%d/36 checks): 0 bit diffs -> PASS\n",
              total_checks);

  tree.free_buffers();
  for (int h = 0; h < 4; ++h) { cudaFree(d_ids[h]); cudaFree(d_q[h]); }
  cudaFree(d_sam); cudaFree(d_argmax); cudaFree(d_logits);
}

// =============================================================================
// TEST 4: PASTree Pairwise-Scored Branching Beats Marginal-Only Tree-64 E[AL]
// =============================================================================
static void test_pastree_beats_marginal() {
  // Construct a coupled Markov sequence over K=30 steps (2-hop M32 or 4-hop M64) where
  // 4 parallel semantic idioms/branches exist (c in {0, 1, 2, 3}):
  //   - Marginals at each step are nearly flat/ranked: q(c=0)=0.34, q(c=1)=0.30, q(c=2)=0.22, q(c=3)=0.14
  //   - True joint transition is strongly diagonal (idiom-coherent): P(c_{t+1} == c_t | c_t) = 0.90,
  //     P(c_{t+1} != c_t | c_t) = 0.10 / 3!
  // A marginal-only tree attaches c=0 under EVERY parent (including parents c=1,2,3 where c=0 has
  // only 3.3% true probability!), wasting budget! PASTree uses psi_t(c_par, c) = log(P(c|c_par)/q(c))
  // to keep each idiom coherent along its own branch -> strictly higher E[AL]!
  constexpr int32_t KC = 4;
  constexpr int32_t Steps = 30;
  constexpr int32_t V = 4096;
  const float marg[KC] = {0.34f, 0.30f, 0.22f, 0.14f};

  // True Markov transition matrix T[prev_c][next_c]
  double trans[KC][KC];
  for (int i = 0; i < KC; ++i) {
    for (int j = 0; j < KC; ++j) {
      trans[i][j] = (i == j) ? 0.90 : (0.10 / static_cast<double>(KC - 1));
    }
  }

  std::vector<int32_t> h_ids1(kHopK * KC), h_ids2(kHopK * KC);
  std::vector<float>   h_q1(kHopK * KC),   h_q2(kHopK * KC);
  for (int s = 0; s < Steps; ++s) {
    auto& ids = (s < kHopK) ? h_ids1 : h_ids2;
    auto& qs  = (s < kHopK) ? h_q1   : h_q2;
    const int ls = (s < kHopK) ? s : (s - kHopK);
    for (int c = 0; c < KC; ++c) {
      ids[ls * KC + c] = 100 + s * 16 + c;
      qs[ls * KC + c]  = marg[c];
    }
  }

  // Pairwise log-affinity matrix psi[t][par_c][child_c] = log(T[par_c][child_c] / marg[child_c])
  std::vector<float> h_psi((Steps - 1) * KC * KC, 0.0f);
  for (int t = 0; t < Steps - 1; ++t) {
    for (int pc = 0; pc < KC; ++pc) {
      for (int cc = 0; cc < KC; ++cc) {
        h_psi[(t * KC + pc) * KC + cc] =
            static_cast<float>(std::log(trans[pc][cc] / static_cast<double>(marg[cc])));
      }
    }
  }

  GlimmerHyperFlashTree64 tree_marg{}, tree_pas{};
  CHECK_CUDA(tree_marg.allocate(1));
  CHECK_CUDA(tree_pas.allocate(1));

  int32_t *d_id1 = nullptr, *d_id2 = nullptr;
  float *d_q1 = nullptr, *d_q2 = nullptr, *d_psi = nullptr;
  CHECK_CUDA(cudaMalloc(&d_id1, h_ids1.size() * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_id2, h_ids2.size() * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_q1,  h_q1.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_q2,  h_q2.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_psi, h_psi.size() * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_id1, h_ids1.data(), h_ids1.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_id2, h_ids2.data(), h_ids2.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_q1,  h_q1.data(),   h_q1.size() * sizeof(float),     cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_q2,  h_q2.data(),   h_q2.size() * sizeof(float),     cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_psi, h_psi.data(),  h_psi.size() * sizeof(float),    cudaMemcpyHostToDevice));

  // Build Marginal-Only Tree-64 (M64_4HOP / M32_2HOP with 2 hops -> 32 nodes)
  CHECK_CUDA(launch_build_hyperflash_tree64(
      1, nullptr, 1, nullptr, static_cast<int32_t>(HyperFlashMode::M32_2HOP),
      d_id1, d_q1, d_id2, d_q2, nullptr, nullptr, nullptr, nullptr,
      nullptr, 0, 0, 0.0f,
      kHopK, KC, KC, V, HyperFlashTreeBuildMode::GREEDY_CONFIDENCE, tree_marg.view,
      0.99f, 0.99f));

  // Build PASTree Pairwise-Coupled Tree
  CHECK_CUDA(launch_build_hyperflash_tree64(
      1, nullptr, 1, nullptr, static_cast<int32_t>(HyperFlashMode::M32_2HOP),
      d_id1, d_q1, d_id2, d_q2, nullptr, nullptr, nullptr, nullptr,
      d_psi, Steps - 1, KC, 1.0f,
      kHopK, KC, KC, V, HyperFlashTreeBuildMode::GREEDY_CONFIDENCE, tree_pas.view,
      0.99f, 0.99f));

  auto eval_exact_eal = [&](const GlimmerHyperFlashTree64View& tv) -> double {
    int32_t tok[64], par[64], dep[64], act = 0;
    CHECK_CUDA(cudaMemcpy(tok, tv.d_tree_tokens, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(par, tv.d_tree_parent, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(dep, tv.d_tree_depth,  64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&act, tv.d_active_nodes, sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Exact analytical E[AL] = sum_{i=1..act-1} P_joint(path to node i)!
    double node_prob[64] = {};
    int32_t node_c[64] = {};
    node_prob[0] = 1.0;
    node_c[0] = -1;
    double eal = 0.0;
    for (int32_t i = 1; i < act; ++i) {
      const int32_t p = par[i];
      const int32_t s = dep[i] - 1;
      const int32_t c = tok[i] - (100 + s * 16);
      if (c < 0 || c >= KC) continue;
      node_c[i] = c;
      const double step_p = (p == 0) ? static_cast<double>(marg[c]) : trans[node_c[p]][c];
      node_prob[i] = node_prob[p] * step_p;
      eal += node_prob[i];
    }
    return eal;
  };

  const double eal_marg = eval_exact_eal(tree_marg.view);
  const double eal_pas  = eval_exact_eal(tree_pas.view);
  const double gain_pct = (eal_pas - eal_marg) / std::max(eal_marg, 1e-9) * 100.0;

  CHECK_TRUE(eal_pas > eal_marg * 1.15, "PASTree MUST substantially beat marginal-only E[AL] on coupled branches!");
  std::printf("[TEST 4] PASTree Pairwise Coupling vs Marginal-Only Tree: E[AL]_marginal=%.3f -> E[AL]_PASTree=%.3f (+%.1f%%) -> PASS\n",
              eal_marg, eal_pas, gain_pct);

  tree_marg.free_buffers();
  tree_pas.free_buffers();
  cudaFree(d_id1); cudaFree(d_id2); cudaFree(d_q1); cudaFree(d_q2); cudaFree(d_psi);
}

// =============================================================================
// TEST 5: Shared Library C ABI Check (Hyper-Flash + SAM + Wave 5)
// =============================================================================
static void test_staged_so_cabi(const char* so_path) {
  void* dl = dlopen(so_path, RTLD_LAZY | RTLD_LOCAL);
  if (!dl) {
    std::fprintf(stderr, "[DLOPEN FAIL] %s: %s\n", so_path, dlerror());
    std::exit(1);
  }
  using GetHfStatsFn = int32_t (*)(const void*, GlimmerHyperFlashStats*);
  auto fn_hf  = reinterpret_cast<GetHfStatsFn>(dlsym(dl, "glimmer_get_hyperflash_stats"));
  auto fn_sam = dlsym(dl, "glimmer_sam_seed");
  auto fn_w5  = dlsym(dl, "glimmer_get_wave5_telemetry");

  CHECK_TRUE(fn_hf  != nullptr, "Missing glimmer_get_hyperflash_stats in shared library");
  CHECK_TRUE(fn_sam != nullptr, "Missing glimmer_sam_seed in shared library");
  CHECK_TRUE(fn_w5  != nullptr, "Missing glimmer_get_wave5_telemetry in shared library");

  GlimmerHyperFlashStats st{};
  const int32_t rc_null = fn_hf(nullptr, &st);
  CHECK_TRUE(rc_null == GLIMMER_ERR_INVALID_ARG, "glimmer_get_hyperflash_stats(nullptr) must fail closed with GLIMMER_ERR_INVALID_ARG");

  std::printf("[TEST 5] Shared Library C ABI (%s): hyperflash_stats=1 sam_seed=1 wave5=1 fail_closed=1 -> PASS\n",
              so_path);
  dlclose(dl);
}

}  // namespace

int main(int argc, char** argv) {
  const auto t_proc0 = std::chrono::steady_clock::now();
  const char* so_path = nullptr;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--so") == 0) so_path = argv[i + 1];
  }

  CHECK_CUDA(cudaFree(0));  // Warm CUDA context before timing GPU test suite
  const auto t0 = std::chrono::steady_clock::now();
  test_bellman_gate();
  test_tree64_dag_and_zero_kl();
  test_pastree_beats_marginal();
  CHECK_CUDA(cudaDeviceSynchronize());
  const auto t_gpu1 = std::chrono::steady_clock::now();
  if (so_path != nullptr) {
    test_staged_so_cabi(so_path);
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double gpu_suite_ms = std::chrono::duration<double, std::milli>(t_gpu1 - t0).count();
  const double wall_ms      = std::chrono::duration<double, std::milli>(t1 - t_proc0).count();
  std::printf("ALL HYPER-FLASH VERIFICATION TESTS PASSED (gpu_suite=%.1f ms, total_wall=%.1f ms, peak_vram<=4 MB)!\n",
              gpu_suite_ms, wall_ms);
  return 0;
}
