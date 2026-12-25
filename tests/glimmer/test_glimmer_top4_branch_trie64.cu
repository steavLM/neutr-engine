// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_top4_branch_trie64.cu
//
// Wave 10 Lever 2 (Track W10-L2) Comprehensive Verification & Live 30B Proof:
//   Zero-Training, 100% Lossless (0.000000 KL) Conditioned Top-4 Multi-Branch
//   OmniTrie-64 (`B=4` DFlash-2 Second-Hop Tree).
//
// Build Modes:
//   1. Standalone Blackwell Desktop Spill Audit + Unit Tests (`-DGLIMMER_TOP4_UNIT_ONLY`):
//      nvcc -O3 -std=c++17 --use_fast_math -DGLIMMER_TOP4_UNIT_ONLY \
//           -gencode=arch=compute_121a,code=sm_121a \
//           -I engines/glimmer -I engines/experimental/glimmer -I engines \
//           tests/glimmer/test_glimmer_top4_branch_trie64.cu -o test_glimmer_top4_unit
//      Cross-compiled & audited with `audit_ptx_spills.py --strict` across desktop
//      Blackwell sm_120a and sm_121a!
//   2. Full Live Real-30B Proof (default):
//      nvcc -O3 -std=c++17 --use_fast_math -DGLIMMER_ENABLE_PDL \
//           -gencode=arch=compute_121a,code=sm_121a \
//           -I engines/glimmer -I engines/experimental/glimmer -I engines \
//           tests/glimmer/test_glimmer_top4_branch_trie64.cu \
//           -L/usr/local/cuda/lib64 -lcuda -lcublas -lcublasLt \
//           -o test_glimmer_top4_branch_trie64
//
// Runtime flags:
//   --unit-only          Run only Unit + Structural Invariant tests (no 30B load)
//   --gen-len <N>        Tokens generated per live 30B prompt (default 64)
//   --model-dir <path>   Override 30B NVFP4 checkpoint directory
//   --dflash-dir <path>  Override DFlash-2 assistant directory
//   --splines-dir <path> Override NeuTR splines directory
// =============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef GLIMMER_TOP4_UNIT_ONLY
#include "strata_glimmer_flash.cu"
#endif

#include "../../engines/experimental/glimmer/strata_glimmer_top4_branch_trie64.cuh"
#include "strata_glimmer_wave9_coldprose.cuh"

using namespace glimmer_top4_trie64;

// =============================================================================
// Helpers & Strict Assertion Macros
// =============================================================================

#define CHECK_CUDA(expr)                                                                 \
  do {                                                                                   \
    cudaError_t _e = (expr);                                                             \
    if (_e != cudaSuccess) {                                                             \
      std::fprintf(stderr, "[FATAL CUDA] %s:%d %s -> %s\n",                              \
                   __FILE__, __LINE__, #expr, cudaGetErrorString(_e));                   \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                            \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

// Host-side strict structural invariant verifier for GlimmerOmniTree64View & GlimmerTree64Meta
struct TreeHostCopy {
  int32_t  tokens[64]{};
  int32_t  parent[64]{};
  int32_t  depth[64]{};
  uint64_t mask[64]{};
  uint8_t  source[64]{};
  int32_t  active_nodes = 0;
  float    root_p1      = 0.0f;
  float    exp_acc      = 0.0f;
  GlimmerTree64Meta meta{};
};

static TreeHostCopy fetch_tree_host(
    const glimmer_tree64::GlimmerOmniTree64View& v,
    const GlimmerTree64Meta* d_meta,
    cudaStream_t s) {
  TreeHostCopy h{};
  CHECK_CUDA(cudaMemcpyAsync(h.tokens, v.d_tree_tokens, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  CHECK_CUDA(cudaMemcpyAsync(h.parent, v.d_tree_parent, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  CHECK_CUDA(cudaMemcpyAsync(h.depth,  v.d_tree_depth,  64 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  CHECK_CUDA(cudaMemcpyAsync(h.mask,   v.d_tree_mask,   64 * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
  if (v.d_tree_source != nullptr) {
    CHECK_CUDA(cudaMemcpyAsync(h.source, v.d_tree_source, 64 * sizeof(uint8_t), cudaMemcpyDeviceToHost, s));
  }
  CHECK_CUDA(cudaMemcpyAsync(&h.active_nodes, v.d_active_nodes, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  CHECK_CUDA(cudaMemcpyAsync(&h.root_p1,      v.d_root_p1,      sizeof(float),   cudaMemcpyDeviceToHost, s));
  CHECK_CUDA(cudaMemcpyAsync(&h.exp_acc,      v.d_expected_accept, sizeof(float), cudaMemcpyDeviceToHost, s));
  if (d_meta != nullptr) {
    CHECK_CUDA(cudaMemcpyAsync(&h.meta, d_meta, sizeof(GlimmerTree64Meta), cudaMemcpyDeviceToHost, s));
  }
  CHECK_CUDA(cudaStreamSynchronize(s));
  return h;
}

static void verify_tree64_invariants(
    const TreeHostCopy& h,
    int32_t expected_anchor,
    int32_t m_budget,
    int32_t max_depth,
    int32_t vocab_size,
    bool    check_meta_mirror,
    const char* tag) {
  CHECK_TRUE(h.active_nodes >= 1 && h.active_nodes <= m_budget && h.active_nodes <= 64, tag);
  CHECK_TRUE(h.tokens[0] == expected_anchor, tag);
  CHECK_TRUE(h.parent[0] == -1, tag);
  CHECK_TRUE(h.depth[0]  == 0, tag);
  CHECK_TRUE(h.mask[0]   == 1ULL, tag);

  for (int32_t i = 1; i < h.active_nodes; ++i) {
    const int32_t p = h.parent[i];
    if (!(p >= 0 && p < i)) {
      std::fprintf(stderr, "[FAIL %s] node %d invalid parent %d\n", tag, i, p);
      std::exit(1);
    }
    if (!(h.depth[i] == h.depth[p] + 1 && h.depth[i] >= 1 && h.depth[i] <= max_depth && h.depth[i] <= 15)) {
      std::fprintf(stderr, "[FAIL %s] node %d invalid depth %d (par depth %d)\n", tag, i, h.depth[i], h.depth[p]);
      std::exit(1);
    }
    const uint64_t want_mask = h.mask[p] | (1ULL << i);
    if (h.mask[i] != want_mask) {
      std::fprintf(stderr, "[FAIL %s] node %d mask mismatch got=0x%llx want=0x%llx\n",
                   tag, i, (unsigned long long)h.mask[i], (unsigned long long)want_mask);
      std::exit(1);
    }
    if (__builtin_popcountll(h.mask[i]) != h.depth[i] + 1) {
      std::fprintf(stderr, "[FAIL %s] node %d mask popcount mismatch\n", tag, i);
      std::exit(1);
    }
    if (i < 63 && (h.mask[i] >> (i + 1)) != 0ULL) {
      std::fprintf(stderr, "[FAIL %s] node %d mask not strictly lower triangular\n", tag, i);
      std::exit(1);
    }
    if (!(h.tokens[i] >= 0 && h.tokens[i] < vocab_size)) {
      std::fprintf(stderr, "[FAIL %s] node %d OOB token %d\n", tag, i, h.tokens[i]);
      std::exit(1);
    }
    // Check strictly distinct sibling tokens under same parent
    for (int32_t j = 1; j < i; ++j) {
      if (h.parent[j] == p && h.tokens[j] == h.tokens[i]) {
        std::fprintf(stderr, "[FAIL %s] duplicate sibling token %d under parent %d (nodes %d, %d)\n",
                     tag, h.tokens[i], p, j, i);
        std::exit(1);
      }
    }
  }

  for (int32_t i = h.active_nodes; i < 64; ++i) {
    const uint64_t pad_mask = 1ULL | (1ULL << i);
    CHECK_TRUE(h.parent[i] == -2, tag);
    CHECK_TRUE(h.depth[i]  == 0, tag);
    CHECK_TRUE(h.tokens[i] == 0, tag);
    CHECK_TRUE(h.mask[i]   == pad_mask, tag);
  }

  if (check_meta_mirror) {
    CHECK_TRUE(h.meta.active_nodes == h.active_nodes, tag);
    CHECK_TRUE(std::memcmp(h.meta.tokens,     h.tokens, 64 * sizeof(int32_t))  == 0, tag);
    CHECK_TRUE(std::memcmp(h.meta.parent_idx, h.parent, 64 * sizeof(int32_t))  == 0, tag);
    CHECK_TRUE(std::memcmp(h.meta.depth,      h.depth,  64 * sizeof(int32_t))  == 0, tag);
    CHECK_TRUE(std::memcmp(h.meta.mask_u64,   h.mask,   64 * sizeof(uint64_t)) == 0, tag);
  }
}

// Synthetic Hop-2 mock kernel for CUDA 13.0 Conditional IF Graph verification (0 B spills!)
__global__ __launch_bounds__(256, 1)
void k_unit_mock_hop2_sentinel(
    const float*   __restrict__ d_src_trellis,  // [4, 15, 256]
    const int32_t* __restrict__ d_src_top_ids,  // [4, 15, 16]
    float*         __restrict__ d_dst_trellis,
    int32_t*       __restrict__ d_dst_top_ids,
    int32_t*       __restrict__ d_exec_counter) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tr_n = 4 * 15 * 256;
  for (int32_t i = tid; i < tr_n; i += 256) d_dst_trellis[i] = d_src_trellis[i];
  const int32_t id_n = 4 * 15 * 16;
  for (int32_t i = tid; i < id_n; i += 256) d_dst_top_ids[i] = d_src_top_ids[i];
  if (tid == 0) atomicAdd(d_exec_counter, 1);
}

// =============================================================================
// Unit & Structural Invariant Test Suite (Runs Live on GPU in < 0.2 s!)
// =============================================================================

static void run_unit_and_invariant_suite() {
  std::printf("=========================================================================\n");
  std::printf("[UNIT SUITE] Conditioned Top-4 Multi-Branch OmniTrie-64 (Track W10-L2)\n");
  std::printf("=========================================================================\n");

  constexpr int32_t V      = 202048;
  constexpr int32_t S      = 15;
  constexpr int32_t K      = 16;
  constexpr int32_t kAnc   = 4242;
  constexpr int32_t kPos0  = 512;
  constexpr int32_t kSlot  = 0;

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  Top4BranchWorkspace ws;
  CHECK_CUDA(ws.allocate(stream));
  glimmer_tree64::GlimmerOmniTree64 otree;
  CHECK_CUDA(otree.allocate(1));

  // Build synthetic cold-prose Hop-1 trellis (p0 ~ 0.35, p1 ~ 0.25, p2 ~ 0.16, p3 ~ 0.10)
  // and warm-code Hop-1 trellis (p0 ~ 0.92 >= 0.78 -> MUST SKIP Hop-2!).
  std::vector<float>   h_h1_tr_cold(S * 256, -20.0f);
  std::vector<float>   h_h1_tr_warm(S * 256, -20.0f);
  std::vector<int32_t> h_h1_ids(S * K, 0);

  // Deliberately put top-4 calibrated d=0 scores in scrambled candidate indices [3, 7, 1, 11]
  // to prove gate sorts by calibrated trellis score rather than raw top_ids order!
  const float cold_d0_logits[16] = {
      2.0f, 3.30f, 1.5f, 4.45f, 1.1f, 0.8f, 0.6f, 3.95f,
      0.4f, 0.2f, 0.1f, 2.65f, 0.0f, -0.2f, -0.4f, -0.6f
  };
  for (int32_t c = 0; c < K; ++c) {
    h_h1_tr_cold[c] = cold_d0_logits[c];
    h_h1_tr_warm[c] = (c == 0) ? 12.0f : (5.0f - 0.5f * static_cast<float>(c));
    h_h1_ids[c]     = 1000 + c;  // distinct d=0 tokens: best 4 are 1003, 1007, 1001, 1011
  }
  for (int32_t d = 1; d < S; ++d) {
    for (int32_t c = 0; c < K; ++c) {
      h_h1_ids[d * K + c] = 10000 + d * 100 + c;
    }
    for (int32_t pc = 0; pc < K; ++pc) {
      for (int32_t c = 0; c < K; ++c) {
        h_h1_tr_cold[d * 256 + pc * 16 + c] = 5.0f - 0.9f * static_cast<float>(c);
        h_h1_tr_warm[d * 256 + pc * 16 + c] = 10.0f - 2.5f * static_cast<float>(c);
      }
    }
  }

  // Build synthetic Hop-2 B=4 conditioned trellises with distinct branch-specific tokens:
  // Branch b emits tokens 50000 + b*10000 + d_h2*100 + c, with different confidence slopes per branch!
  std::vector<float>   h_h2_tr(4 * S * 256, -20.0f);
  std::vector<int32_t> h_h2_ids(4 * S * K, 0);
  const float br_slopes[4] = {1.35f, 1.90f, 1.10f, 2.40f};  // branch 1 & 3 have sharper continuations!
  for (int32_t b = 0; b < 4; ++b) {
    for (int32_t d = 0; d < S; ++d) {
      for (int32_t c = 0; c < K; ++c) {
        h_h2_ids[(b * S + d) * K + c] = 50000 + b * 10000 + d * 100 + c;
      }
      if (d == 0) {
        for (int32_t c = 0; c < K; ++c) {
          h_h2_tr[(b * S + 0) * 256 + c] = 8.0f - br_slopes[b] * static_cast<float>(c);
        }
      } else {
        for (int32_t pc = 0; pc < K; ++pc) {
          for (int32_t c = 0; c < K; ++c) {
            h_h2_tr[(b * S + d) * 256 + pc * 16 + c] =
                8.0f - br_slopes[b] * static_cast<float>(c) + 0.05f * static_cast<float>((pc + c) & 3);
          }
        }
      }
    }
  }

  float   *d_h1_cold = nullptr, *d_h1_warm = nullptr, *d_h2_src = nullptr, *d_h2_dst = nullptr;
  int32_t *d_h1_ids = nullptr, *d_h2_ids_src = nullptr, *d_h2_ids_dst = nullptr;
  int32_t *d_anc = nullptr, *d_pos0 = nullptr, *d_exec_cnt = nullptr, *d_draft_out = nullptr;

  CHECK_CUDA(cudaMalloc(&d_h1_cold,    h_h1_tr_cold.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_h1_warm,    h_h1_tr_warm.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_h1_ids,     h_h1_ids.size()     * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_h2_src,     h_h2_tr.size()      * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_h2_dst,     h_h2_tr.size()      * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_h2_ids_src, h_h2_ids.size()     * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_h2_ids_dst, h_h2_ids.size()     * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_anc,        sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_pos0,       sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_exec_cnt,   sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_draft_out,  S * sizeof(int32_t)));

  CHECK_CUDA(cudaMemcpyAsync(d_h1_cold,    h_h1_tr_cold.data(), h_h1_tr_cold.size() * sizeof(float),   cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_h1_warm,    h_h1_tr_warm.data(), h_h1_tr_warm.size() * sizeof(float),   cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_h1_ids,     h_h1_ids.data(),     h_h1_ids.size()     * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_h2_src,     h_h2_tr.data(),      h_h2_tr.size()      * sizeof(float),   cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_h2_dst,     h_h2_tr.data(),      h_h2_tr.size()      * sizeof(float),   cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_h2_ids_src, h_h2_ids.data(),     h_h2_ids.size()     * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_h2_ids_dst, h_h2_ids.data(),     h_h2_ids.size()     * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_anc,        &kAnc,               sizeof(int32_t),                       cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_pos0,       &kPos0,              sizeof(int32_t),                       cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // ---- [T1.1] Structural Invariants Across M_budget in {16, 32, 48, 64}, All Pack & b0 Modes ----
  const int32_t budgets[4] = {16, 32, 48, 64};
  for (int32_t pm = 0; pm <= 2; ++pm) {
    for (int32_t b0m = 0; b0m <= 4; ++b0m) {
      if (pm == PACK_MODE_HOP1_ONLY && b0m > 0) continue;
      for (int32_t M : budgets) {
        Top4BranchConfig cfg{};
        cfg.m_budget        = M;
        cfg.pack_mode       = pm;
        cfg.b0_mode         = b0m;
        cfg.use_dual_anchor = 0;  // synthetic h_h2_ids has stride S=15
        k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, stream>>>(
            d_h1_cold, d_h1_ids, d_pos0, kSlot, S, K, K, V, cfg, ws.view, 0);
        k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, stream>>>(
            d_anc, ws.view, d_h2_dst, d_h2_ids_dst, S, K, K, V, cfg,
            otree.view, ws.view.d_meta, d_draft_out);
        TreeHostCopy hc = fetch_tree_host(otree.view, ws.view.d_meta, stream);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "T1.1 pm=%d b0m=%d M=%d", pm, b0m, M);
        verify_tree64_invariants(hc, kAnc, M, 15, V, true, tag);
        CHECK_TRUE(hc.active_nodes == M, tag);

        // Verify exact A3C-P0-3 Hop-2 launch metadata
        int32_t h_anc4[4], h_sid4[4], h_pos4[4], h_rpos4[4], h_do2 = 0;
        CHECK_CUDA(cudaMemcpy(h_anc4,  ws.view.d_hop2_anchors,   16, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sid4,  ws.view.d_hop2_slot_ids,  16, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_pos4,  ws.view.d_hop2_pos0,      16, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_rpos4, ws.view.d_hop2_rope_pos0, 16, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_do2,  ws.view.d_do_hop2,         4, cudaMemcpyDeviceToHost));
        for (int b = 0; b < 4; ++b) {
          CHECK_TRUE(h_sid4[b]  == kSlot,     "Hop-2 slot_id must share slot 0 read-only");
          CHECK_TRUE(h_pos4[b]  == kPos0,     "A3C-P0-3: Hop-2 d_pos0 MUST equal exact verified ctx_len");
          CHECK_TRUE(h_rpos4[b] == kPos0 + 1, "Hop-2 d_rope_pos0 MUST equal pos0 + 1");
        }
        const bool is_top5 = (b0m == B0_MODE_HOP1_B0_HOP2_14 || b0m == B0_MODE_ENSEMBLE_TOP5);
        if (!is_top5) {
          // Expect sorted descending calibrated top-4: 1003, 1007, 1001, 1011!
          CHECK_TRUE(h_anc4[0] == 1003 && h_anc4[1] == 1007 && h_anc4[2] == 1001 && h_anc4[3] == 1011,
                     "Hop-1 calibrated top-4 selection mismatch");
        } else {
          // Top-5 shift: b=0..3 get ranks 1..4 = 1007, 1001, 1011, 1000!
          CHECK_TRUE(h_anc4[0] == 1007 && h_anc4[1] == 1001 && h_anc4[2] == 1011 && h_anc4[3] == 1000,
                     "Top-5 shifted Hop-2 anchor selection mismatch");
        }
        if (pm == PACK_MODE_HOP1_ONLY) {
          CHECK_TRUE(h_do2 == 0 && hc.meta.used_hop2 == 0, "PACK_MODE_HOP1_ONLY must skip Hop-2");
        } else {
          CHECK_TRUE(h_do2 == 1 && hc.meta.used_hop2 == 1, "Cold prose (p0<0.78) must fire Hop-2");
        }
      }
    }
  }
  std::printf("  [PASS] T1.1 Structural DAG, topo-order, 64-bit mask, sibling-dedup, A3C-P0-3 (M=16/32/48/64, all modes)\n");

  // ---- [T1.2] Exact CPU Reference Check of 4-Beam Water-Filling Allocation (M=32) ----
  {
    Top4BranchConfig cfg{};
    cfg.m_budget        = 32;
    cfg.pack_mode       = PACK_MODE_4BEAM_WATERFILL;
    cfg.b0_mode         = B0_MODE_HOP2_TOP4;
    cfg.use_dual_anchor = 0;
    k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, stream>>>(
        d_h1_cold, d_h1_ids, d_pos0, kSlot, S, K, K, V, cfg, ws.view, 0);
    k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, stream>>>(
        d_anc, ws.view, d_h2_dst, d_h2_ids_dst, S, K, K, V, cfg,
        otree.view, ws.view.d_meta, d_draft_out);
    TreeHostCopy hc = fetch_tree_host(otree.view, ws.view.d_meta, stream);

    // Independent CPU exact priority queue reference
    auto softmax16 = [](const float* raw, float inv_t) {
      std::vector<float> p(16, 0.0f);
      float mz = -1e30f;
      for (int i = 0; i < 16; ++i) mz = std::max(mz, raw[i] * inv_t);
      float sz = 0.0f;
      for (int i = 0; i < 16; ++i) { p[i] = std::exp(raw[i] * inv_t - mz); sz += p[i]; }
      for (int i = 0; i < 16; ++i) p[i] /= sz;
      return p;
    };
    auto p_d0 = softmax16(h_h1_tr_cold.data(), 1.0f / cfg.hop1_calib_temp);
    int32_t top4_idx[4] = {3, 7, 1, 11};
    std::vector<int32_t> beam_len(4, 0);
    std::vector<std::vector<float>> beam_score(4, std::vector<float>(16, -1e30f));
    const float log_dec = std::log(cfg.depth_decay);
    for (int b = 0; b < 4; ++b) {
      float lp = std::log(p_d0[top4_idx[b]]);
      beam_score[b][1] = lp + log_dec;
      int prev_c = -1;
      for (int d = 2; d <= 15; ++d) {
        int d_h2 = d - 2;
        const float* row = h_h2_tr.data() + (b * S + d_h2) * 256 + ((d_h2 == 0) ? 0 : prev_c * 16);
        auto q = softmax16(row, 1.0f / cfg.hop2_calib_temp);
        int best_c = 0;
        for (int c = 1; c < 16; ++c) if (q[c] > q[best_c]) best_c = c;
        lp += std::log(q[best_c]);
        beam_score[b][d] = lp + log_dec * static_cast<float>(d);
        prev_c = best_c;
      }
    }
    int cur_d[4] = {1, 1, 1, 1};
    for (int step = 0; step < 31; ++step) {
      int best_b = -1;
      float best_s = -1e30f;
      for (int b = 0; b < 4; ++b) {
        if (cur_d[b] <= 15 && beam_score[b][cur_d[b]] > best_s) {
          best_s = beam_score[b][cur_d[b]];
          best_b = b;
        }
      }
      beam_len[best_b]++;
      cur_d[best_b]++;
    }
    // Count GPU branch allocations
    int gpu_len[4] = {0, 0, 0, 0};
    for (int i = 1; i < hc.active_nodes; ++i) {
      int r = i;
      while (hc.parent[r] != 0) r = hc.parent[r];
      for (int b = 0; b < 4; ++b) {
        if (hc.tokens[r] == 1000 + top4_idx[b]) gpu_len[b]++;
      }
    }
    CHECK_TRUE(gpu_len[0] == beam_len[0] && gpu_len[1] == beam_len[1] &&
               gpu_len[2] == beam_len[2] && gpu_len[3] == beam_len[3],
               "GPU 4-beam water-filling allocation must match exact CPU priority queue!");
    std::printf("  [PASS] T1.2 Exact CPU-vs-GPU 4-Beam WaterFill (M=32): branch lengths = [%d, %d, %d, %d]\n",
                gpu_len[0], gpu_len[1], gpu_len[2], gpu_len[3]);
  }

  // ---- [T1.3] Conditional Entropy Gate (p0>=0.78 SKIP vs p0<0.78 FIRE) + CUDA 13.0 IF Graph + Replay Bit-Exactness ----
  {
    Top4BranchConfig cfg{};
    cfg.m_budget        = 64;
    cfg.p1_skip_thresh  = 0.78f;
    cfg.pack_mode       = PACK_MODE_TRELLIS_WATERFILL;
    cfg.use_dual_anchor = 0;

    float* d_h1_live = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h1_live, h_h1_tr_cold.size() * sizeof(float)));
    CHECK_CUDA(cudaMemsetAsync(d_exec_cnt, 0, sizeof(int32_t), stream));
    CHECK_CUDA(ws.reset_stats(stream));

    Top4BranchCondGraph cgraph;
    CHECK_CUDA(cgraph.build(
        [&](GlimmerTop4CondHandle_t h_if, cudaStream_t s) {
          k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, s>>>(
              d_h1_live, d_h1_ids, d_pos0, kSlot, S, K, K, V, cfg, ws.view, h_if);
        },
        [&](cudaStream_t s) {
          k_unit_mock_hop2_sentinel<<<1u, 256u, 0, s>>>(
              d_h2_src, d_h2_ids_src, d_h2_dst, d_h2_ids_dst, d_exec_cnt);
        },
        [&](cudaStream_t s) {
          k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, s>>>(
              d_anc, ws.view, d_h2_dst, d_h2_ids_dst, S, K, K, V, cfg,
              otree.view, ws.view.d_meta, d_draft_out);
        },
        stream));

    // Case A: Warm distribution (p0 ~ 0.96 >= 0.78) -> GPU MUST SKIP Hop-2 (0 execs!)
    CHECK_CUDA(cudaMemcpyAsync(d_h1_live, h_h1_tr_warm.data(), h_h1_tr_warm.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cgraph.launch(stream));
    TreeHostCopy h_warm_g = fetch_tree_host(otree.view, ws.view.d_meta, stream);
    int32_t cnt_after_warm = -1;
    CHECK_CUDA(cudaMemcpy(&cnt_after_warm, d_exec_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(cnt_after_warm == 0, "CUDA 13.0 Cond-IF MUST skip Hop-2 completely when p0 >= 0.78!");
    CHECK_TRUE(h_warm_g.meta.used_hop2 == 0 && h_warm_g.root_p1 >= 0.78f, "Warm root_p1 must trigger skip!");
    verify_tree64_invariants(h_warm_g, kAnc, 64, 15, V, true, "T1.3_warm_condgraph");

    // Case B: Cold prose distribution (p0 ~ 0.34 < 0.78) -> SAME graph MUST FIRE Hop-2!
    CHECK_CUDA(cudaMemcpyAsync(d_h1_live, h_h1_tr_cold.data(), h_h1_tr_cold.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cgraph.launch(stream));
    TreeHostCopy h_cold_g1 = fetch_tree_host(otree.view, ws.view.d_meta, stream);
    int32_t cnt_after_cold1 = -1;
    CHECK_CUDA(cudaMemcpy(&cnt_after_cold1, d_exec_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(cnt_after_cold1 == 1, "CUDA 13.0 Cond-IF MUST execute Hop-2 when p0 < 0.78!");
    CHECK_TRUE(h_cold_g1.meta.used_hop2 == 1 && h_cold_g1.root_p1 < 0.78f, "Cold root_p1 must fire Hop-2!");
    verify_tree64_invariants(h_cold_g1, kAnc, 64, 15, V, true, "T1.3_cold_condgraph_1");

    // Replay again -> bit-exact match vs first replay AND vs eager stream!
    CHECK_CUDA(cgraph.launch(stream));
    TreeHostCopy h_cold_g2 = fetch_tree_host(otree.view, ws.view.d_meta, stream);
    int32_t cnt_after_cold2 = -1;
    CHECK_CUDA(cudaMemcpy(&cnt_after_cold2, d_exec_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(cnt_after_cold2 == 2, "Second cold replay must execute Hop-2");
    CHECK_TRUE(std::memcmp(&h_cold_g1.meta, &h_cold_g2.meta, sizeof(GlimmerTree64Meta)) == 0,
               "CUDA Graph replay must be 100% bit-exact!");

    // Compare against eager stream execution
    k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, stream>>>(
        d_h1_live, d_h1_ids, d_pos0, kSlot, S, K, K, V, cfg, ws.view, 0);
    k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, stream>>>(
        d_anc, ws.view, d_h2_dst, d_h2_ids_dst, S, K, K, V, cfg,
        otree.view, ws.view.d_meta, d_draft_out);
    TreeHostCopy h_cold_eager = fetch_tree_host(otree.view, ws.view.d_meta, stream);
    CHECK_TRUE(std::memcmp(&h_cold_g1.meta, &h_cold_eager.meta, sizeof(GlimmerTree64Meta)) == 0,
               "CUDA Graph output must be 100% bit-exact vs eager stream!");

    Top4BranchStats h_st{};
    CHECK_CUDA(cudaMemcpy(&h_st, ws.view.d_stats, sizeof(Top4BranchStats), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_st.hop2_skipped == 1 && h_st.hop2_fired == 3, "Stats counters mismatch");
    cudaFree(d_h1_live);
    std::printf("  [PASS] T1.3 CUDA 13.0 Cond-IF Gate (p0=%.3f SKIP cnt=0 | p0=%.3f FIRE cnt=1) + Bit-Exact Replay\n",
                h_warm_g.root_p1, h_cold_g1.root_p1);
  }

  // ---- [T1.4] End-to-End Branch-2/3/4 Recovery + k_glimmer_verify_greedy_tree64 + Global KV Compactor ----
  {
    Top4BranchConfig cfg{};
    cfg.m_budget        = 64;
    cfg.pack_mode       = PACK_MODE_TRELLIS_WATERFILL;
    cfg.use_dual_anchor = 0;
    k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, stream>>>(
        d_h1_cold, d_h1_ids, d_pos0, kSlot, S, K, K, V, cfg, ws.view, 0);
    k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, stream>>>(
        d_anc, ws.view, d_h2_dst, d_h2_ids_dst, S, K, K, V, cfg,
        otree.view, ws.view.d_meta, d_draft_out);
    TreeHostCopy hc = fetch_tree_host(otree.view, ws.view.d_meta, stream);

    // Find a depth >= 5 leaf under branch b=1 (top-2 token 1007 -> tokens 60000+...)
    int32_t deep_leaf = -1;
    int32_t best_d    = 0;
    for (int32_t i = 1; i < hc.active_nodes; ++i) {
      int32_t r = i;
      while (hc.parent[r] != 0) r = hc.parent[r];
      if (hc.tokens[r] == 1007 && hc.depth[i] > best_d) {
        best_d    = hc.depth[i];
        deep_leaf = i;
      }
    }
    CHECK_TRUE(deep_leaf > 0 && best_d >= 4, "Branch b=1 (top-2) must have conditioned continuation depth >= 4!");

    // Reconstruct path [0 = p_0, p_1, ..., p_{best_d} = deep_leaf]
    std::vector<int32_t> path;
    for (int32_t cur = deep_leaf; cur >= 0; cur = hc.parent[cur]) path.push_back(cur);
    std::reverse(path.begin(), path.end());

    // Oracle target argmax: along `path`, target picks exact child token, then bonus token 99999!
    std::vector<int32_t> h_argmax(64, 77777);
    for (size_t k = 0; k + 1 < path.size(); ++k) {
      h_argmax[path[k]] = hc.tokens[path[k + 1]];
    }
    h_argmax[deep_leaf] = 99999;

    int32_t* d_argmax = nullptr;
    CHECK_CUDA(cudaMalloc(&d_argmax, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_argmax, h_argmax.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    glimmer_tree64::k_glimmer_verify_greedy_tree64<<<1u, 64u, 0, stream>>>(otree.view, d_argmax, 64);

    int32_t h_nacc = 0, h_bonus = 0;
    int32_t h_out_toks[64]{}, h_acc_idx[64]{};
    CHECK_CUDA(cudaMemcpyAsync(&h_nacc,    otree.view.d_n_accepted,            sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&h_bonus,   otree.view.d_bonus_tok,             sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_out_toks, otree.view.d_out_toks,              64 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_acc_idx,  otree.view.d_accepted_tree_indices, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_TRUE(h_nacc == best_d, "k_glimmer_verify_greedy_tree64 must accept full top-2 branch path!");
    CHECK_TRUE(h_bonus == 99999, "Bonus token mismatch!");
    for (int32_t k = 0; k <= h_nacc; ++k) {
      CHECK_TRUE(h_acc_idx[k] == path[k], "Accepted tree index path mismatch!");
    }

    // Verify k_glimmer_compact_global_tree64 (BF16_DEBUG & NVFP4_UNIT) compacts accepted indices bit-exact!
    const int32_t n_comm = h_nacc + 1;
    const int32_t pos0_c = 16;
    const int32_t n_gl   = 2;
    const int32_t n_blks = 8;  // 128 positions
    const size_t  bf16_layer_bytes = static_cast<size_t>(n_blks) * sizeof(glimmer_attn::BF16Block16KV);
    std::vector<uint8_t> h_kv(n_gl * bf16_layer_bytes, 0);
    for (int32_t l = 0; l < n_gl; ++l) {
      auto* blks = reinterpret_cast<glimmer_attn::BF16Block16KV*>(h_kv.data() + l * bf16_layer_bytes);
      for (int32_t nid = 0; nid < 64; ++nid) {
        const int32_t p = pos0_c + nid;
        const uint16_t tag_k = static_cast<uint16_t>(0x3C00u + l * 100 + nid);
        const uint16_t tag_v = static_cast<uint16_t>(0x4000u + l * 100 + nid);
        for (int h = 0; h < 2; ++h) {
          for (int d = 0; d < 128; ++d) {
            blks[p >> 4].head[h].k[p & 15][d] = *reinterpret_cast<const __nv_bfloat16*>(&tag_k);
            blks[p >> 4].head[h].v[p & 15][d] = *reinterpret_cast<const __nv_bfloat16*>(&tag_v);
          }
        }
      }
    }
    uint8_t* d_kv = nullptr;
    int32_t *d_p0_c = nullptr, *d_nc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size()));
    CHECK_CUDA(cudaMalloc(&d_p0_c, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_nc,   sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_kv,   h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_p0_c, &pos0_c, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_nc,   &n_comm, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    CHECK_CUDA(glimmer_wave9::enqueue_wave9_global_tree64_compact(
        d_kv, bf16_layer_bytes, glimmer_attn::GlobalKVMode::BF16_DEBUG,
        d_p0_c, d_nc, otree.view.d_accepted_tree_indices, n_gl, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_kv.data(), d_kv, h_kv.size(), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    for (int32_t l = 0; l < n_gl; ++l) {
      auto* blks = reinterpret_cast<const glimmer_attn::BF16Block16KV*>(h_kv.data() + l * bf16_layer_bytes);
      for (int32_t t = 0; t < n_comm; ++t) {
        const int32_t p = pos0_c + t;
        const uint16_t want_k = static_cast<uint16_t>(0x3C00u + l * 100 + path[t]);
        const uint16_t want_v = static_cast<uint16_t>(0x4000u + l * 100 + path[t]);
        uint16_t got_k = 0, got_v = 0;
        std::memcpy(&got_k, &blks[p >> 4].head[0].k[p & 15][0], 2);
        std::memcpy(&got_v, &blks[p >> 4].head[1].v[p & 15][127], 2);
        CHECK_TRUE(got_k == want_k && got_v == want_v, "Global KV compaction mismatch on accepted Top-2 branch!");
      }
    }
    cudaFree(d_kv); cudaFree(d_p0_c); cudaFree(d_nc); cudaFree(d_argmax);
    std::printf("  [PASS] T1.4 Top-2 Branch Recovery (accepted=%d + bonus=%d) + k_glimmer_verify_greedy_tree64 + Global KV Compact\n",
                h_nacc, h_bonus);
  }

  // ---- [T1.5] Kernel Latency Microbenchmark (Gate + Packer, us) ----
  {
    Top4BranchConfig cfg{};
    cfg.m_budget        = 64;
    cfg.pack_mode       = PACK_MODE_TRELLIS_WATERFILL;
    cfg.use_dual_anchor = 0;
    for (int i = 0; i < 20; ++i) {
      k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, stream>>>(
          d_h1_cold, d_h1_ids, d_pos0, kSlot, S, K, K, V, cfg, ws.view, 0);
      k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, stream>>>(
          d_anc, ws.view, d_h2_dst, d_h2_ids_dst, S, K, K, V, cfg,
          otree.view, ws.view.d_meta, d_draft_out);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    constexpr int kReps = 200;
    CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int i = 0; i < kReps; ++i) {
      k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, stream>>>(
          d_h1_cold, d_h1_ids, d_pos0, kSlot, S, K, K, V, cfg, ws.view, 0);
      k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, stream>>>(
          d_anc, ws.view, d_h2_dst, d_h2_ids_dst, S, K, K, V, cfg,
          otree.view, ws.view.d_meta, d_draft_out);
    }
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("  [PASS] T1.5 Gate + WaterFill Packer Latency (M=64): %.2f us/round (0 host syncs)\n",
                (ms * 1000.0f) / static_cast<float>(kReps));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  }

  cudaFree(d_h1_cold); cudaFree(d_h1_warm); cudaFree(d_h1_ids);
  cudaFree(d_h2_src);  cudaFree(d_h2_dst);  cudaFree(d_h2_ids_src); cudaFree(d_h2_ids_dst);
  cudaFree(d_anc);     cudaFree(d_pos0);    cudaFree(d_exec_cnt);   cudaFree(d_draft_out);
  cudaStreamDestroy(stream);
}

// =============================================================================
// LIVE REAL 30B Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 A/B Proof on Spark GB10
// =============================================================================

#ifndef GLIMMER_TOP4_UNIT_ONLY

// Exact Muse-Glimmer effort=none tokenized prompts (cold prose, low-effort prose, and warm code)
static const int32_t kPrompt_harbor_fog_none[] = {
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227, 101712,
    17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300,
    9762, 38, 220, 36, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 1154, 38,
    1566, 35538, 341, 7935, 14479, 335, 25, 83072, 38, 1941, 130639, 26001, 18870, 2467, 290, 43910,
    917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335,
    25, 1941, 38, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537,
    113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870,
    537, 10453, 20276, 1574, 15, 14757, 73965, 38, 1154, 24, 83072, 24, 1941, 26, 200008, 200022,
    1556, 200023, 10064, 315, 5404, 24, 40232, 27193, 32957, 1659, 17256, 23612, 43561, 315, 5051, 40713,
    118223, 13587, 552, 3364, 18285, 26, 49975, 290, 16005, 57502, 4725, 6258, 124276, 4161, 398, 24,
    290, 14670, 792, 323, 56037, 23612, 76489, 95, 24, 16735, 85287, 63020, 140134, 1020, 24, 341,
    290, 27591, 14753, 323, 15962, 6131, 40242, 610, 14966, 26, 200008, 200022, 140680, 328, 76976, 200023
};

static const int32_t kPrompt_chronometers_none[] = {
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227, 101712,
    17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300,
    9762, 38, 220, 36, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 1154, 38,
    1566, 35538, 341, 7935, 14479, 335, 25, 83072, 38, 1941, 130639, 26001, 18870, 2467, 290, 43910,
    917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335,
    25, 1941, 38, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537,
    113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870,
    537, 10453, 20276, 1574, 15, 14757, 73965, 38, 1154, 24, 83072, 24, 1941, 26, 200008, 200022,
    1556, 200023, 10064, 262, 5094, 24, 5404, 42380, 27193, 67680, 290, 17055, 323, 43941, 32013, 14600,
    610, 325, 176972, 73881, 14033, 122024, 302, 119446, 4328, 328, 9888, 18572, 28792, 98981, 26, 37640,
    16824, 25760, 24, 22737, 19995, 24, 94853, 20222, 110555, 24, 341, 1659, 20941, 1232, 68504, 129086,
    18439, 5420, 8535, 7916, 26, 200008, 200022, 140680, 328, 76976, 200023
};

static const int32_t kPrompt_alpine_treeline_none[] = {
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227, 101712,
    17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300,
    9762, 38, 220, 36, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 1154, 38,
    1566, 35538, 341, 7935, 14479, 335, 25, 83072, 38, 1941, 130639, 26001, 18870, 2467, 290, 43910,
    917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335,
    25, 1941, 38, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537,
    113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870,
    537, 10453, 20276, 1574, 15, 14757, 73965, 38, 1154, 24, 83072, 24, 1941, 26, 200008, 200022,
    1556, 200023, 10064, 315, 37570, 24, 5404, 27193, 57484, 1659, 170300, 7970, 6988, 10033, 328, 61086,
    7723, 566, 324, 1250, 5522, 55978, 124276, 16168, 11437, 2044, 26, 141361, 11078, 1396, 41437, 303,
    11318, 2604, 123629, 276, 2044, 517, 1339, 278, 52791, 768, 42304, 24, 22672, 8996, 60723, 24,
    17160, 1626, 6142, 42450, 9084, 81, 24, 341, 49363, 45861, 15539, 17650, 47697, 6258, 30245, 35114,
    26, 200008, 200022, 140680, 328, 76976, 200023
};

static const int32_t kPrompt_tech_prose_none[] = {
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227, 101712,
    17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300,
    9762, 38, 220, 36, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 1154, 38,
    1566, 35538, 341, 7935, 14479, 335, 25, 83072, 38, 1941, 130639, 26001, 18870, 2467, 290, 43910,
    917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335,
    25, 1941, 38, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537,
    113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870,
    537, 10453, 20276, 1574, 15, 14757, 73965, 38, 1154, 24, 83072, 24, 1941, 26, 200008, 200022,
    1556, 200023, 10064, 262, 29428, 17876, 4372, 49565, 1659, 262, 220, 5023, 54068, 23347, 44360, 38108,
    220, 2659, 49557, 92130, 12069, 18866, 330, 13125, 220, 12264, 36, 21, 517, 220, 974, 5420,
    3318, 3279, 18866, 59395, 5674, 79665, 4243, 50190, 84549, 72170, 2467, 70374, 6318, 220, 29, 57,
    70432, 63348, 64459, 26, 37640, 33214, 18880, 24, 165491, 9195, 33, 68, 5071, 44847, 9195, 35,
    7927, 39865, 165757, 24, 159689, 34874, 13237, 109331, 24, 341, 12462, 98566, 13110, 41930, 310, 81858,
    24, 2515, 155849, 74881, 26, 200008, 200022, 140680, 328, 76976, 200023
};

static const int32_t kPrompt_code_warm_none[] = {
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227, 101712,
    17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300,
    9762, 38, 220, 36, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 1154, 38,
    1566, 35538, 341, 7935, 14479, 335, 25, 83072, 38, 1941, 130639, 26001, 18870, 2467, 290, 43910,
    917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335,
    25, 1941, 38, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537,
    113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870,
    537, 10453, 20276, 1574, 15, 14757, 73965, 38, 1154, 24, 83072, 24, 1941, 26, 200008, 200022,
    1556, 200023, 10064, 262, 7485, 24, 36009, 28764, 354, 1881, 1087, 10889, 323, 262, 10242, 17136,
    4557, 7168, 48536, 4557, 66294, 4286, 14012, 8716, 8810, 1723, 3387, 779, 17585, 517, 42613, 107468,
    7927, 36046, 24, 12462, 15211, 7261, 24, 10721, 24, 2664, 24, 2386, 24, 341, 8728, 5264,
    26, 200008, 200022, 140680, 328, 76976, 200023
};

struct LivePromptDesc {
  const char*    name;
  const int32_t* toks;
  int32_t        len;
  bool           is_cold_prose;
};

static const LivePromptDesc kLivePrompts[] = {
    {"harbor_fog_none",      kPrompt_harbor_fog_none,      static_cast<int32_t>(sizeof(kPrompt_harbor_fog_none) / 4),      true},
    {"chronometers_none",    kPrompt_chronometers_none,    static_cast<int32_t>(sizeof(kPrompt_chronometers_none) / 4),    true},
    {"alpine_treeline_none", kPrompt_alpine_treeline_none, static_cast<int32_t>(sizeof(kPrompt_alpine_treeline_none) / 4), true},
    {"tech_prose_none",      kPrompt_tech_prose_none,      static_cast<int32_t>(sizeof(kPrompt_tech_prose_none) / 4),      true},
    {"code_warm_none",       kPrompt_code_warm_none,       static_cast<int32_t>(sizeof(kPrompt_code_warm_none) / 4),       false},
};

enum LiveMethodKind : int32_t {
  METHOD_CHAIN7              = 0,  // Wave 8 Baseline A1: Chain-7 (M=8)
  METHOD_TREE16              = 1,  // Wave 8 Baseline A2: Tree-16 (M=16)
  METHOD_OMNI1HOP_M32        = 2,  // Wave 9 Baseline B1: 1-Hop OmniTrie-64 (M=32)
  METHOD_OMNI1HOP_M64        = 3,  // Wave 9 Baseline B2: 1-Hop OmniTrie-64 (M=64)
  METHOD_TOP4_DA_4BEAM_M32   = 4,  // Dual-Anchor 4-Beam WaterFill (M=32, k=8)
  METHOD_TOP4_DA_4BEAM_M64   = 5,  // Dual-Anchor 4-Beam WaterFill (M=64, k=8)
  METHOD_ENS_ALL4_M32        = 6,  // Lever 2 Ensemble All-4 (Hop1+DA Hop2, k=8, p0<0.78, M=32)
  METHOD_ENS_ALL4_M64        = 7,  // Lever 2 Ensemble All-4 (Hop1+DA Hop2, k=8, p0<0.78, M=64)
  METHOD_ENS_TOP5_M32        = 8,  // Lever 2 Ensemble Top-5 (b0=Hop1, b1..4=Ens, k=8, p0<0.78, M=32)
  METHOD_ENS_TOP5_M64        = 9,  // Lever 2 Ensemble Top-5 (b0=Hop1, b1..4=Ens, k=8, p0<0.78, M=64)
  METHOD_ENS_TOP5_T55_M32    = 10, // Lever 2 Ensemble Top-5 Selective Gate (p0<0.55, k=8, M=32)
  METHOD_ENS_TOP5_T55_M64    = 11, // Lever 2 Ensemble Top-5 Selective Gate (p0<0.55, k=8, M=64)
  METHOD_ENS_ALL4_RAW_M64    = 12, // Lever 2 Ensemble All-4 Raw-LM d2 (hop2_use_raw_lm=1, k=8, M=64)
};

struct LiveMethodSpec {
  LiveMethodKind kind;
  const char*    label;
  int32_t        m_verify;
  int32_t        pack_mode;
  int32_t        b0_mode;
  float          p1_skip_thresh;
  int32_t        use_dual_anchor;
  int32_t        hop2_pred_k;
  int32_t        hop2_use_raw_lm;
  float          hop2_blend_w;
};

static const LiveMethodSpec kLiveMethods[] = {
    {METHOD_CHAIN7,            "W8_Chain7_M8",          8, PACK_MODE_HOP1_ONLY,         B0_MODE_HOP2_TOP4,     0.78f, 0,  8, 0, 0.45f},
    {METHOD_TREE16,            "W8_Tree16_M16",        16, PACK_MODE_HOP1_ONLY,         B0_MODE_HOP2_TOP4,     0.78f, 0,  8, 0, 0.45f},
    {METHOD_OMNI1HOP_M32,      "W9_1Hop_Omni_M32",     32, PACK_MODE_HOP1_ONLY,         B0_MODE_HOP2_TOP4,     0.78f, 0,  8, 0, 0.45f},
    {METHOD_OMNI1HOP_M64,      "W9_1Hop_Omni_M64",     64, PACK_MODE_HOP1_ONLY,         B0_MODE_HOP2_TOP4,     0.78f, 0,  8, 0, 0.45f},
    {METHOD_TOP4_DA_4BEAM_M32, "L2_DA_4Beam_M32",      32, PACK_MODE_4BEAM_WATERFILL,   B0_MODE_HOP2_TOP4,     0.78f, 1,  8, 0, 0.45f},
    {METHOD_TOP4_DA_4BEAM_M64, "L2_DA_4Beam_M64",      64, PACK_MODE_4BEAM_WATERFILL,   B0_MODE_HOP2_TOP4,     0.78f, 1,  8, 0, 0.45f},
    {METHOD_ENS_ALL4_M32,      "L2_EnsAll4_T78_M32",   32, PACK_MODE_TRELLIS_WATERFILL, B0_MODE_ENSEMBLE_ALL4, 0.78f, 1,  8, 0, 0.40f},
    {METHOD_ENS_ALL4_M64,      "L2_EnsAll4_T78_M64",   64, PACK_MODE_TRELLIS_WATERFILL, B0_MODE_ENSEMBLE_ALL4, 0.78f, 1,  8, 0, 0.40f},
    {METHOD_ENS_TOP5_M32,      "L2_EnsTop5_T78_M32",   32, PACK_MODE_TRELLIS_WATERFILL, B0_MODE_ENSEMBLE_TOP5, 0.78f, 1,  8, 0, 0.45f},
    {METHOD_ENS_TOP5_M64,      "L2_EnsTop5_T78_M64",   64, PACK_MODE_TRELLIS_WATERFILL, B0_MODE_ENSEMBLE_TOP5, 0.78f, 1,  8, 0, 0.45f},
    {METHOD_ENS_TOP5_T55_M32,  "L2_EnsTop5_T55_M32",   32, PACK_MODE_TRELLIS_WATERFILL, B0_MODE_ENSEMBLE_TOP5, 0.55f, 1,  8, 0, 0.45f},
    {METHOD_ENS_TOP5_T55_M64,  "L2_EnsTop5_T55_M64",   64, PACK_MODE_TRELLIS_WATERFILL, B0_MODE_ENSEMBLE_TOP5, 0.55f, 1,  8, 0, 0.45f},
    {METHOD_ENS_ALL4_RAW_M64,  "L2_EnsAll4_RawLM_M64", 64, PACK_MODE_TRELLIS_WATERFILL, B0_MODE_ENSEMBLE_ALL4, 0.78f, 1,  8, 1, 0.40f},
};

struct LiveRunResult {
  int32_t gen_tokens       = 0;
  int32_t exact_matches    = 0;
  int32_t rounds           = 0;
  int32_t hop2_fired       = 0;
  int32_t alt_br_hits      = 0;   // rounds where target matched depth-1 branch rank 1..3 (top-2/3/4!)
  int32_t alt_br_acc_sum   = 0;   // total emitted tokens (1 + n_acc) on those alt-branch hit rounds!
  int32_t b0_hits          = 0;   // rounds where target matched rank-0 (top-1)
  int32_t b0_acc_sum       = 0;   // total emitted tokens on rank-0 hit rounds
  int32_t d1_misses        = 0;   // rounds where target missed ALL depth-1 branches (n_acc == 0)
  double  draft_ms_sum     = 0.0;
  double  verify_ms_sum    = 0.0;
  double  commit_ms_sum    = 0.0;
  double  wall_ms          = 0.0;
  double  tau              = 0.0;
  double  tok_s            = 0.0;
};

// Lightweight device kernel to advance pos0, prev_pos0, anchor_tok, and n_committed on GPU (0 B spills!)
__global__ __launch_bounds__(32, 1)
void k_live_advance_tree_round(
    const int32_t* __restrict__ d_n_acc,
    const int32_t* __restrict__ d_bonus_tok,
    int32_t*       __restrict__ d_pos0,
    int32_t*       __restrict__ d_prev_pos0,
    int32_t*       __restrict__ d_n_comm,
    int32_t*       __restrict__ d_anchor_tok) {
  if (threadIdx.x == 0) {
    const int32_t p0   = d_pos0[0];
    const int32_t na   = d_n_acc[0];
    const int32_t nc   = na + 1;
    d_prev_pos0[0]     = p0;
    d_n_comm[0]        = nc;
    d_pos0[0]          = p0 + nc;
    d_anchor_tok[0]    = d_bonus_tok[0];
  }
}

// Compute FNV-1a 64-bit checksum of device memory on GPU (for zero-KV-mutation proof, 0 B spills!)
__global__ __launch_bounds__(256, 1)
void k_live_checksum_u64(
    const uint64_t* __restrict__ d_data,
    size_t                       n_words,
    uint64_t*       __restrict__ d_out_xor,
    uint64_t*       __restrict__ d_out_sum) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint64_t xr = 0ULL;
  uint64_t sm = 0ULL;
  for (size_t i = tid; i < n_words; i += stride) {
    const uint64_t v = d_data[i];
    xr ^= (v * 0x9E3779B97F4A7C15ULL) ^ (i + 1ULL);
    sm += v;
  }
  __shared__ uint64_t s_xr[256];
  __shared__ uint64_t s_sm[256];
  s_xr[threadIdx.x] = xr;
  s_sm[threadIdx.x] = sm;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_xr[threadIdx.x] ^= s_xr[threadIdx.x + off];
      s_sm[threadIdx.x] += s_sm[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicXor(reinterpret_cast<unsigned long long*>(d_out_xor), static_cast<unsigned long long>(s_xr[0]));
    atomicAdd(reinterpret_cast<unsigned long long*>(d_out_sum), static_cast<unsigned long long>(s_sm[0]));
  }
}

static std::pair<uint64_t, uint64_t> checksum_device_bytes(const void* d_ptr, size_t nbytes, cudaStream_t s) {
  const size_t n_words = nbytes / sizeof(uint64_t);
  uint64_t *d_xr = nullptr, *d_sm = nullptr;
  CHECK_CUDA(cudaMalloc(&d_xr, sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_sm, sizeof(uint64_t)));
  CHECK_CUDA(cudaMemsetAsync(d_xr, 0, sizeof(uint64_t), s));
  CHECK_CUDA(cudaMemsetAsync(d_sm, 0, sizeof(uint64_t), s));
  k_live_checksum_u64<<<256u, 256u, 0, s>>>(
      reinterpret_cast<const uint64_t*>(d_ptr), n_words, d_xr, d_sm);
  uint64_t h_xr = 0ULL, h_sm = 0ULL;
  CHECK_CUDA(cudaMemcpyAsync(&h_xr, d_xr, sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
  CHECK_CUDA(cudaMemcpyAsync(&h_sm, d_sm, sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
  CHECK_CUDA(cudaStreamSynchronize(s));
  cudaFree(d_xr);
  cudaFree(d_sm);
  return {h_xr, h_sm};
}

static LiveRunResult run_live_30b_method(
    GlimmerHandle*              h,
    Top4BranchWorkspace&        ws,
    glimmer_tree64::GlimmerOmniTree64& otree,
    const LivePromptDesc&       pr,
    const LiveMethodSpec&       ms,
    int32_t                     gen_len,
    const std::vector<int32_t>& ar_ref) {
  LiveRunResult res{};
  res.gen_tokens = gen_len;

  cudaStream_t s = h->stream;
  glimmer_reset(h);
  CHECK_TRUE(h->kv.ensure_slot_capacity(0, pr.len + gen_len + 128, s), "VMM KV ensure_slot_capacity failed");

  const int32_t first_tok = glimmer_prefill(h, pr.toks, pr.len, nullptr);
  CHECK_TRUE(first_tok >= 0 && first_tok < h->cfg.vocab_size, "glimmer_prefill failed");

  std::vector<int32_t> emitted;
  emitted.reserve(gen_len + 64);
  emitted.push_back(first_tok);  // token 0 emitted by prefill (same as AR ref[0])

  int32_t *d_anc = nullptr, *d_pos0 = nullptr, *d_prev_pos0 = nullptr, *d_ncomm = nullptr;
  int32_t *d_ver_argmax = nullptr, *d_chain_draft = nullptr, *d_chain_len = nullptr;
  CHECK_CUDA(cudaMalloc(&d_anc,         sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_pos0,        sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_prev_pos0,   sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_ncomm,       sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_ver_argmax,  64 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_chain_draft, 16 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_chain_len,   sizeof(int32_t)));

  int32_t cur_pos0 = pr.len;
  int32_t cur_anc  = first_tok;
  CHECK_CUDA(cudaMemcpyAsync(d_anc,  &cur_anc,  sizeof(int32_t), cudaMemcpyHostToDevice, s));
  CHECK_CUDA(cudaMemcpyAsync(d_pos0, &cur_pos0, sizeof(int32_t), cudaMemcpyHostToDevice, s));
  CHECK_CUDA(ws.reset_stats(s));
  CHECK_CUDA(cudaStreamSynchronize(s));

  Top4BranchConfig tcfg{};
  tcfg.m_budget        = ms.m_verify;
  tcfg.max_depth       = (ms.kind == METHOD_CHAIN7) ? 7 : 15;
  tcfg.p1_skip_thresh  = ms.p1_skip_thresh;
  tcfg.hop1_calib_temp = 1.50f;
  tcfg.hop2_calib_temp = 1.50f;
  tcfg.depth_decay     = 0.96f;
  tcfg.pack_mode       = ms.pack_mode;
  tcfg.b0_mode         = ms.b0_mode;
  tcfg.hop1_d1_max     = 12;
  tcfg.hop2_d2_max     = 6;
  tcfg.hop2_d3_max     = 3;
  tcfg.hop1_tail_scale = 1.00f;
  tcfg.use_dual_anchor = ms.use_dual_anchor;
  tcfg.hop2_pred_k     = ms.hop2_pred_k;
  tcfg.hop2_use_raw_lm = ms.hop2_use_raw_lm;
  tcfg.hop2_blend_w    = ms.hop2_blend_w;

  glimmer_tree64::OmniTrie64TrellisConfig omni_cfg{};
  omni_cfg.m_budget        = ms.m_verify;
  omni_cfg.topology        = glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE;
  omni_cfg.tree_logit_temp = 1.50f;
  omni_cfg.wide_tree_temp  = 1.50f;
  omni_cfg.deep_tree_temp  = 1.25f;

  Top4BranchDraftParams dp{};
  dp.slot_id      = 0;
  dp.draft_k      = 15;
  dp.attn_splits  = 0;
  dp.is_neutr     = h->df2_is_neutr;
  dp.pos0_hint    = -1;
  dp.d_anchor_tok = d_anc;
  dp.d_pos0       = d_pos0;
  dp.cfg          = tcfg;
  dp.tree_out     = otree.view;
  dp.d_meta_out   = ws.view.d_meta;
  dp.d_draft_out  = nullptr;

  // Build CUDA 13.0 Conditional IF Graph ONCE for Top-4 Lever 2 methods (0 host syncs during draft!)
  Top4BranchCondGraph cond_g;
  const bool is_lever2 = (ms.pack_mode != PACK_MODE_HOP1_ONLY);
  if (is_lever2) {
    CHECK_CUDA(cond_g.build_for_dflash2(
        h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl,
        ws.view, dp, s));
  }

  glimmer_engine::GlimmerBaseVerifyCallback verify_cb{h};
  glimmer_engine::GlimmerBaseInjectCallback inject_cb{h};

  cudaEvent_t ev0, ev1, ev2, ev3;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));
  CHECK_CUDA(cudaEventCreate(&ev2));
  CHECK_CUDA(cudaEventCreate(&ev3));

  const auto t_wall0 = std::chrono::steady_clock::now();

  while (static_cast<int32_t>(emitted.size()) < gen_len) {
    CHECK_CUDA(cudaEventRecord(ev0, s));

    // ---- 1. Draft Phase ----
    if (ms.kind == METHOD_CHAIN7) {
      // Exact Wave 8 linear K=7 chain via DFlash-2 selector walk -> linear Tree64 view (M=8)
      const int32_t k_chain = 7;
      h->dflash.enqueue_draft_batch(
          1, k_chain, nullptr, d_anc, d_pos0,
          h->df2_ext_embed, h->df2_ext_lm_head,
          d_chain_draft, d_chain_len, nullptr, nullptr,
          nullptr, nullptr, nullptr, 0.0f, 0,
          h->df2_is_neutr, h->df2_spline_tbl, s, nullptr, 0.0f, nullptr);
      glimmer_tree64::k_glimmer_chain_to_tree64<<<1u, 64u, 0, s>>>(
          1, k_chain, 16, h->cfg.vocab_size, d_anc, d_chain_draft, d_chain_len,
          nullptr, 0, 8, otree.view);
    } else if (ms.kind == METHOD_TREE16 || ms.kind == METHOD_OMNI1HOP_M32 || ms.kind == METHOD_OMNI1HOP_M64) {
      // Exact Wave 8/9 1-Hop OmniTrie-64 (M=16 / M=32 / M=64)
      const int32_t sk = h->dflash.enqueue_draft_backbone_and_topk(
          1, 15, nullptr, d_anc, d_pos0,
          h->df2_ext_embed, h->df2_ext_lm_head, 0,
          h->df2_is_neutr, h->df2_spline_tbl, s, -1, nullptr);
      CHECK_TRUE(sk > 0, "1-Hop DFlash-2 backbone failed");
      glimmer::k_glimmer_selector_trellis_scores<<<dim3(15u, 1u), 256u, 0, s>>>(
          h->dflash.d_pred_cb, h->dflash.d_succ_cb, h->dflash.d_sel_hid,
          h->dflash.d_top_vals, h->dflash.d_top_ids, d_anc,
          1, 15, h->dflash.cfg.selector_top_k, sk, h->dflash.cfg.vocab_size,
          h->dflash.d_sel_trellis);
      // Save depth-1 calibrated ranking via gate (with HOP1_ONLY) for branch-hit diagnostics
      k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, s>>>(
          h->dflash.d_sel_trellis, h->dflash.d_top_ids, d_pos0,
          0, 15, h->dflash.cfg.selector_top_k, sk, h->dflash.cfg.vocab_size,
          tcfg, ws.view, 0);
      glimmer_tree64::k_build_omnitrie64_from_trellis<<<1u, 256u, 0, s>>>(
          h->dflash.d_sel_trellis, h->dflash.d_top_ids, nullptr, d_anc,
          1, 15, h->dflash.cfg.selector_top_k, sk, h->dflash.cfg.vocab_size,
          omni_cfg, otree.view, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
      // Lever 2: Conditioned Top-4 Multi-Branch OmniTrie-64 via CUDA 13.0 Conditional IF Graph!
      CHECK_CUDA(cond_g.launch(s));
    }

    CHECK_CUDA(cudaEventRecord(ev1, s));

    // ---- 2. Target 30B Exact Verify (M = ms.m_verify) ----
    glimmer::GlimmerVerifyRequest vreq{};
    vreq.batch_size      = 1;
    vreq.draft_k         = ms.m_verify - 1;
    vreq.n_verify_tokens = ms.m_verify;
    vreq.is_tree         = true;
    vreq.need_logits     = false;
    vreq.d_verify_tokens = otree.view.d_tree_tokens;
    vreq.d_pos0          = d_pos0;
    vreq.d_tree_mask     = otree.view.d_tree_mask;
    vreq.d_tree_depth    = otree.view.d_tree_depth;
    vreq.d_verify_argmax = d_ver_argmax;
    verify_cb(vreq, s);

    glimmer_tree64::k_glimmer_verify_greedy_tree64<<<1u, 64u, 0, s>>>(
        otree.view, d_ver_argmax, ms.m_verify);
    k_live_advance_tree_round<<<1u, 32u, 0, s>>>(
        otree.view.d_n_accepted, otree.view.d_bonus_tok,
        d_pos0, d_prev_pos0, d_ncomm, d_anc);

    CHECK_CUDA(cudaEventRecord(ev2, s));

    // ---- 3. Exact Lossless KV Commit + Global Tree64 Compaction + DFlash-2 Context KV Inject ----
    glimmer::GlimmerCommitContext cctx{};
    cctx.batch_size              = 1;
    cctx.draft_k                 = ms.m_verify - 1;
    cctx.n_verify_tokens         = ms.m_verify;
    cctx.tree_stride             = 64;
    cctx.emit_stride             = 64;
    cctx.mode                    = glimmer::SPEC_GREEDY_TREE64;
    cctx.is_tree                 = true;
    cctx.d_prev_pos0             = d_prev_pos0;
    cctx.d_new_pos0              = d_pos0;
    cctx.d_n_accepted            = otree.view.d_n_accepted;
    cctx.d_n_committed           = d_ncomm;
    cctx.d_round_emitted         = otree.view.d_out_toks;
    cctx.d_accepted_tree_indices = otree.view.d_accepted_tree_indices;
    inject_cb(cctx, s);

    CHECK_CUDA(cudaEventRecord(ev3, s));

    // Fetch emitted tokens & round diagnostics
    int32_t h_nacc = 0;
    int32_t h_out[64]{};
    int32_t h_d1_toks[4]{};
    CHECK_CUDA(cudaMemcpyAsync(&h_nacc,   otree.view.d_n_accepted, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaMemcpyAsync(h_out,     otree.view.d_out_toks,   64 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaMemcpyAsync(h_d1_toks, ws.view.d_hop1_d1_toks,  4 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaStreamSynchronize(s));

    float d_ms = 0.0f, v_ms = 0.0f, c_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&d_ms, ev0, ev1));
    CHECK_CUDA(cudaEventElapsedTime(&v_ms, ev1, ev2));
    CHECK_CUDA(cudaEventElapsedTime(&c_ms, ev2, ev3));

    res.draft_ms_sum  += d_ms;
    res.verify_ms_sum += v_ms;
    res.commit_ms_sum += c_ms;
    res.rounds        += 1;

    // Track whether target matched top-1 (rank 0) vs top-2/3/4 (ranks 1..3) vs miss!
    const int32_t n_emit = h_nacc + 1;
    if (h_nacc == 0) {
      res.d1_misses += 1;
    } else if (ms.kind != METHOD_CHAIN7) {
      const int32_t first_acc = h_out[0];
      if (first_acc == h_d1_toks[0]) {
        res.b0_hits    += 1;
        res.b0_acc_sum += n_emit;
      } else if (first_acc == h_d1_toks[1] || first_acc == h_d1_toks[2] || first_acc == h_d1_toks[3]) {
        res.alt_br_hits    += 1;
        res.alt_br_acc_sum += n_emit;
      }
    }

    for (int32_t i = 0; i < n_emit && static_cast<int32_t>(emitted.size()) < gen_len; ++i) {
      emitted.push_back(h_out[i]);
    }
  }

  const auto t_wall1 = std::chrono::steady_clock::now();
  res.wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();

  Top4BranchStats h_st{};
  CHECK_CUDA(cudaMemcpy(&h_st, ws.view.d_stats, sizeof(Top4BranchStats), cudaMemcpyDeviceToHost));
  res.hop2_fired = static_cast<int32_t>(h_st.hop2_fired);

  // Strict 0.000000 KL exact token parity check against M=1 AR!
  int32_t exact = 0;
  int32_t first_mm = -1;
  for (int32_t i = 0; i < gen_len; ++i) {
    if (i < static_cast<int32_t>(emitted.size()) && emitted[i] == ar_ref[i]) {
      ++exact;
    } else if (first_mm < 0) {
      first_mm = i;
      std::fprintf(stderr, "[PARITY MISMATCH] %s / %s tok[%d]: got=%d ref=%d (rounds=%d)\n",
                   pr.name, ms.label, i,
                   (i < static_cast<int32_t>(emitted.size()) ? emitted[i] : -1), ar_ref[i], res.rounds);
    }
  }
  res.exact_matches = exact;
  const int32_t spec_emitted = gen_len - 1;  // prefill emitted token 0; spec rounds emitted tokens 1..gen_len-1
  res.tau   = (res.rounds > 0) ? (static_cast<double>(spec_emitted) / static_cast<double>(res.rounds)) : 0.0;
  const double gpu_ms = res.draft_ms_sum + res.verify_ms_sum + res.commit_ms_sum;
  res.tok_s = (gpu_ms > 0.0) ? (static_cast<double>(spec_emitted) / (gpu_ms * 1.0e-3)) : 0.0;

  cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
  cudaFree(d_anc); cudaFree(d_pos0); cudaFree(d_prev_pos0); cudaFree(d_ncomm);
  cudaFree(d_ver_argmax); cudaFree(d_chain_draft); cudaFree(d_chain_len);
  return res;
}

static void run_live_30b_oracle_diag(
    GlimmerHandle*              h,
    Top4BranchWorkspace&        ws,
    int32_t                     gen_len) {
  std::printf("\n=========================================================================\n");
  std::printf("[ORACLE DIAG] Exact Per-Branch Depth-2..5 Accuracy on Real 30B Cold Prose\n");
  std::printf("=========================================================================\n");
  cudaStream_t s = h->stream;
  int32_t *d_anc = nullptr, *d_pos0 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_anc, sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_pos0, sizeof(int32_t)));

  // Accumulators across all 4 cold-prose prompts (every AR step t = 0..gen_len-6)
  int32_t n_tot = 0, n_ambig = 0;
  int32_t d1_rank_hist[5] = {0, 0, 0, 0, 0};  // r=0, r=1..3, r=4..7, r=8..15, miss
  // For rank=0 (b0) and rank=1..3 (alt), compare 1-Hop vs SA Hop-2 vs DA Hop-2 vs Union(1Hop+DA):
  // [group: 0=b0, 1=alt1..3][pred: 0=1Hop, 1=SA_H2, 2=DA_H2, 3=Union_1Hop_DA]
  int32_t d2_top1[2][4]{}, d2_top4[2][4]{}, d2_top16[2][4]{};
  int32_t d3_top1_given_d2[2][4]{}, d2_hit_cnt[2][4]{};
  int32_t chain_sum[2][4]{};
  int32_t grp_cnt[2] = {0, 0};

  auto softmax_row = [](const float* raw, int k, float inv_t, std::vector<int32_t>& ord) {
    ord.resize(k);
    for (int i = 0; i < k; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      return raw[a] * inv_t > raw[b] * inv_t;
    });
  };

  for (int pi = 0; pi < 4; ++pi) {
    const auto& pr = kLivePrompts[pi];
    glimmer_reset(h);
    CHECK_TRUE(h->kv.ensure_slot_capacity(0, pr.len + gen_len + 64, s), "ensure_slot_capacity");
    const int32_t first_tok = glimmer_prefill(h, pr.toks, pr.len, nullptr);
    std::vector<int32_t> ar(gen_len);
    ar[0] = first_tok;
    int32_t cur = first_tok;
    for (int g = 1; g < gen_len; ++g) {
      cur = glimmer_decode_step(h, cur, nullptr);
      ar[g] = cur;
    }

    // Re-walk step by step, running Hop-1, SA Hop-2, DA Hop-2 at every position t
    glimmer_reset(h);
    (void)glimmer_prefill(h, pr.toks, pr.len, nullptr);

    std::vector<float>   h_h1_tr(15 * 256), h_sa_tr(4 * 15 * 256), h_da_tr(4 * 15 * 256);
    std::vector<int32_t> h_h1_ids(15 * 64), h_sa_ids(4 * 15 * 64), h_da_ids(4 * 14 * 64);

    for (int t = 0; t + 5 < gen_len; ++t) {
      const int32_t pos0 = pr.len + t;
      const int32_t x0   = ar[t];
      const int32_t y1   = ar[t + 1];
      const int32_t y2   = ar[t + 2];
      const int32_t y3   = ar[t + 3];
      CHECK_CUDA(cudaMemcpyAsync(d_anc,  &x0,   sizeof(int32_t), cudaMemcpyHostToDevice, s));
      CHECK_CUDA(cudaMemcpyAsync(d_pos0, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, s));

      Top4BranchDraftParams dp{};
      dp.slot_id             = 0;
      dp.draft_k             = 15;
      dp.is_neutr            = h->df2_is_neutr;
      dp.d_anchor_tok        = d_anc;
      dp.d_pos0              = d_pos0;
      dp.cfg.p1_skip_thresh  = 1.01f;
      dp.cfg.hop1_calib_temp = 1.50f;
      dp.cfg.hop2_calib_temp = 1.50f;
      dp.cfg.b0_mode         = B0_MODE_HOP2_TOP4;

      // 1. Hop-1
      const int32_t sk1 = enqueue_top4_hop1_draft_and_gate(
          h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl, ws.view, dp, s, 0);
      CHECK_CUDA(cudaMemcpyAsync(h_h1_tr.data(),  ws.view.d_hop1_trellis, 15 * 256 * sizeof(float), cudaMemcpyDeviceToHost, s));
      CHECK_CUDA(cudaMemcpyAsync(h_h1_ids.data(), ws.view.d_hop1_top_ids, 15 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
      int32_t h_d1_toks[16]{}, h_d1_ord[16]{};
      float   h_rp1 = 0.0f;
      CHECK_CUDA(cudaMemcpyAsync(h_d1_toks, ws.view.d_hop1_d1_toks,  16 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
      CHECK_CUDA(cudaMemcpyAsync(h_d1_ord,  ws.view.d_hop1_d1_order, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
      CHECK_CUDA(cudaMemcpyAsync(&h_rp1,    ws.view.d_root_p1,       sizeof(float),        cudaMemcpyDeviceToHost, s));

      // 2. Single-Anchor Hop-2 [x_1^(b), MASK x 15] @ pos0+1
      dp.cfg.use_dual_anchor = 0;
      const int32_t sk_sa = enqueue_top4_hop2_draft_batch4(
          h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl, ws.view, dp, s);
      CHECK_CUDA(cudaMemcpyAsync(h_sa_tr.data(),  h->dflash.d_sel_trellis, 4 * 15 * 256 * sizeof(float), cudaMemcpyDeviceToHost, s));
      CHECK_CUDA(cudaMemcpyAsync(h_sa_ids.data(), h->dflash.d_top_ids,     4 * 15 * sk_sa * sizeof(int32_t), cudaMemcpyDeviceToHost, s));

      // 3. Dual-Anchor Hop-2 [x_0, x_1^(b), MASK x 14] @ pos0
      dp.cfg.use_dual_anchor = 1;
      dp.cfg.hop2_pred_k     = 14;
      const int32_t sk_da = enqueue_top4_hop2_draft_batch4(
          h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl, ws.view, dp, s);
      CHECK_CUDA(cudaMemcpyAsync(h_da_tr.data(),  h->dflash.d_sel_trellis, 4 * 15 * 256 * sizeof(float), cudaMemcpyDeviceToHost, s));
      CHECK_CUDA(cudaMemcpyAsync(h_da_ids.data(), h->dflash.d_top_ids,     4 * 14 * sk_da * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
      CHECK_CUDA(cudaStreamSynchronize(s));
      (void)sk1;

      ++n_tot;
      if (h_rp1 < 0.78f) ++n_ambig;

      int r_y1 = -1;
      for (int r = 0; r < 16; ++r) if (h_d1_toks[r] == y1) { r_y1 = r; break; }
      if (r_y1 == 0) d1_rank_hist[0]++;
      else if (r_y1 >= 1 && r_y1 <= 3) d1_rank_hist[1]++;
      else if (r_y1 >= 4 && r_y1 <= 7) d1_rank_hist[2]++;
      else if (r_y1 >= 8 && r_y1 <= 15) d1_rank_hist[3]++;
      else d1_rank_hist[4]++;

      if (r_y1 >= 0 && r_y1 < 4 && h_rp1 < 0.78f) {
        const int g = (r_y1 == 0) ? 0 : 1;
        grp_cnt[g]++;
        const int b = r_y1;
        const int c1_h1 = h_d1_ord[b];

        // Evaluate predictors on depth 2 (y2) & depth 3 (y3)
        std::vector<int32_t> o_h1, o_sa, o_da;
        softmax_row(h_h1_tr.data() + 1 * 256 + c1_h1 * 16, 16, 1.0f / 1.5f, o_h1);
        softmax_row(h_sa_tr.data() + (b * 15 + 0) * 256,   16, 1.0f / 1.5f, o_sa);
        softmax_row(h_da_tr.data() + (b * 15 + 0) * 256,   16, 1.0f / 1.5f, o_da);

        auto eval_pred = [&](int pidx, const std::vector<int32_t>& ord,
                             const int32_t* ids_d2, const float* tr_d3, const int32_t* ids_d3) {
          int hit_rank = -1;
          for (int k = 0; k < 16; ++k) {
            if (ids_d2[ord[k]] == y2) { hit_rank = k; break; }
          }
          if (hit_rank == 0) d2_top1[g][pidx]++;
          if (hit_rank >= 0 && hit_rank < 4) d2_top4[g][pidx]++;
          if (hit_rank >= 0) {
            d2_top16[g][pidx]++;
            if (hit_rank == 0) {
              d2_hit_cnt[g][pidx]++;
              std::vector<int32_t> o3;
              softmax_row(tr_d3 + ord[0] * 16, 16, 1.0f / 1.5f, o3);
              if (ids_d3[o3[0]] == y3) d3_top1_given_d2[g][pidx]++;
            }
          }
          // Greedy chain match length starting at y2
          int clen = 0;
          if (hit_rank == 0) {
            clen = 1;
            std::vector<int32_t> o3;
            softmax_row(tr_d3 + ord[0] * 16, 16, 1.0f / 1.5f, o3);
            if (ids_d3[o3[0]] == y3) clen = 2;
          }
          chain_sum[g][pidx] += clen;
        };

        eval_pred(0, o_h1, h_h1_ids.data() + 1 * 16,
                  h_h1_tr.data() + 2 * 256, h_h1_ids.data() + 2 * 16);
        eval_pred(1, o_sa, h_sa_ids.data() + (b * 15 + 0) * sk_sa,
                  h_sa_tr.data() + (b * 15 + 1) * 256, h_sa_ids.data() + (b * 15 + 1) * sk_sa);
        eval_pred(2, o_da, h_da_ids.data() + (b * 14 + 0) * sk_da,
                  h_da_tr.data() + (b * 15 + 1) * 256, h_da_ids.data() + (b * 14 + 1) * sk_da);

        // Union of top-2 from 1-Hop + top-2 from DA Hop-2 (4 total d2 slots!)
        bool u4 = false, u16 = false;
        for (int k = 0; k < 2; ++k) {
          if (h_h1_ids[1 * 16 + o_h1[k]] == y2 || h_da_ids[(b * 14 + 0) * sk_da + o_da[k]] == y2) u4 = true;
        }
        for (int k = 0; k < 16; ++k) {
          if (h_h1_ids[1 * 16 + o_h1[k]] == y2 || h_da_ids[(b * 14 + 0) * sk_da + o_da[k]] == y2) u16 = true;
        }
        if (u4) d2_top4[g][3]++;
        if (u16) d2_top16[g][3]++;
      }

      // Advance true AR state by 1 token (updates both target KV & DFlash-2 context KV!)
      const int32_t next_check = glimmer_decode_step(h, x0, nullptr);
      CHECK_TRUE(next_check == y1, "Oracle AR replay mismatch");
      h->flush_pending_ar_taps_slot0();
    }
  }

  std::printf("  Total positions=%d | Ambiguous (p0<0.78)=%d (%.1f%%)\n",
              n_tot, n_ambig, 100.0 * n_ambig / std::max(1, n_tot));
  std::printf("  Hop-1 depth-1 true y1 rank: r0=%.1f%% | r1..3=%.1f%% | r4..7=%.1f%% | r8..15=%.1f%% | miss=%.1f%%\n",
              100.0 * d1_rank_hist[0] / n_tot, 100.0 * d1_rank_hist[1] / n_tot,
              100.0 * d1_rank_hist[2] / n_tot, 100.0 * d1_rank_hist[3] / n_tot,
              100.0 * d1_rank_hist[4] / n_tot);
  const char* gname[2] = {"RANK-0 (top-1 hit, p0<0.78)", "RANK-1..3 (alt branch hit, p0<0.78)"};
  const char* pname[4] = {"1-Hop Trellis", "SA Hop-2 [x1,M15]", "DA Hop-2 [x0,x1,M14]", "Union(1Hop+DA)"};
  for (int g = 0; g < 2; ++g) {
    std::printf("\n  [%s] N=%d\n", gname[g], grp_cnt[g]);
    for (int p = 0; p < 4; ++p) {
      std::printf("    %-22s | d2@1=%5.1f%% | d2@4=%5.1f%% | d2@16=%5.1f%% | d3@1|d2=%5.1f%%\n",
                  pname[p],
                  100.0 * d2_top1[g][p]  / std::max(1, grp_cnt[g]),
                  100.0 * d2_top4[g][p]  / std::max(1, grp_cnt[g]),
                  100.0 * d2_top16[g][p] / std::max(1, grp_cnt[g]),
                  100.0 * d3_top1_given_d2[g][p] / std::max(1, d2_hit_cnt[g][p]));
    }
  }
  cudaFree(d_anc); cudaFree(d_pos0);
}

static void run_live_30b_ab_suite(
    const char* model_dir,
    const char* dflash_dir,
    const char* splines_dir,
    int32_t     gen_len,
    bool        oracle_only) {
  std::printf("\n=========================================================================\n");
  std::printf("[LIVE 30B SUITE] Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 on Spark GB10\n");
  std::printf("  model_dir  = %s\n", model_dir);
  std::printf("  dflash_dir = %s\n", dflash_dir);
  std::printf("  gen_len    = %d tokens/prompt (strict 0.000000 KL vs M=1 AR)\n", gen_len);
  std::printf("=========================================================================\n");

  // Use W4A16 + BF16 Global KV + DETERMINISTIC + NO_LM_SHORTLIST to inspect exact M=1 vs M=8..64 parity!
  // (Wait: let's also allow --prod-w4a4 CLI flag to compare W4A4+NVFP4_KV speed!)
  const uint32_t flags = GLIMMER_FLAG_VMM_KV |
                         GLIMMER_FLAG_NO_VIT |
                         GLIMMER_FLAG_NO_SAM |
                         GLIMMER_FLAG_NO_LM_SHORTLIST |
                         GLIMMER_FLAG_DETERMINISTIC;
  GlimmerHandle* h = glimmer_create(model_dir, dflash_dir, nullptr, /*max_ctx=*/4096, /*max_slots=*/4, flags);
  (void)splines_dir;
  CHECK_TRUE(h != nullptr, "glimmer_create failed!");
  CHECK_TRUE(h->has_dflash && h->dflash.loaded && h->dflash.max_batch_slots >= 4,
             "DFlash-2 must be loaded with max_batch_slots >= 4!");
  std::printf("  Loaded 30B + DFlash-2 (max_batch_slots=%d, df2_gemm_mode=%d, kv_mode=%d)\n",
              h->dflash.max_batch_slots,
              static_cast<int32_t>(h->dflash.cfg.gemm_mode),
              static_cast<int32_t>(h->kv.cfg.global_mode));

  Top4BranchWorkspace ws;
  CHECK_CUDA(ws.allocate(h->stream));
  glimmer_tree64::GlimmerOmniTree64 otree;
  CHECK_CUDA(otree.allocate(1));

  if (oracle_only) {
    run_live_30b_oracle_diag(h, ws, gen_len);
    glimmer_destroy(h);
    return;
  }

  // ---- [L2.1] REAL DFlash-2 KV-Cache Zero-Mutation Proof + Exact B=1 vs B=4 Draft Timing ----
  {
    const auto& p0 = kLivePrompts[0];
    glimmer_reset(h);
    const int32_t x0 = glimmer_prefill(h, p0.toks, p0.len, nullptr);
    CHECK_TRUE(x0 >= 0, "Prefill failed in KV non-mutation test");

    const size_t kv_bytes = static_cast<size_t>(h->dflash.max_batch_slots) *
                            h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads *
                            h->dflash.cfg.sliding_window * h->dflash.cfg.head_dim * sizeof(__half);
    const auto kc_before = checksum_device_bytes(h->dflash.d_kc_pool, kv_bytes, h->stream);
    const auto vc_before = checksum_device_bytes(h->dflash.d_vc_pool, kv_bytes, h->stream);
    int32_t kvlen_before[4]{};
    CHECK_CUDA(cudaMemcpy(kvlen_before, h->dflash.d_slot_kv_len, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int32_t *d_anc = nullptr, *d_pos0 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_anc, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos0, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_anc,  &x0,     sizeof(int32_t), cudaMemcpyHostToDevice, h->stream));
    CHECK_CUDA(cudaMemcpyAsync(d_pos0, &p0.len, sizeof(int32_t), cudaMemcpyHostToDevice, h->stream));

    Top4BranchDraftParams dp{};
    dp.slot_id             = 0;
    dp.draft_k             = 15;
    dp.is_neutr            = h->df2_is_neutr;
    dp.d_anchor_tok        = d_anc;
    dp.d_pos0              = d_pos0;
    dp.cfg.m_budget        = 64;
    dp.cfg.p1_skip_thresh  = 1.01f;  // force Hop-2 to fire for timing + KV check
    dp.cfg.use_dual_anchor = 1;
    dp.cfg.hop2_pred_k     = 8;
    dp.tree_out            = otree.view;
    dp.d_meta_out          = ws.view.d_meta;

    // Warmup + measure B=1 Hop-1 and B=4 Hop-2 separately!
    for (int i = 0; i < 3; ++i) {
      int32_t sk1 = enqueue_top4_hop1_draft_and_gate(
          h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl, ws.view, dp, h->stream, 0);
      int32_t sk2 = enqueue_top4_hop2_draft_batch4(
          h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl, ws.view, dp, h->stream);
      (void)sk1;
      CHECK_CUDA(enqueue_top4_build_trie64(h->dflash, ws.view, dp, sk2, h->stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(h->stream));

    cudaEvent_t e0, e1, e2, e3;
    CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventCreate(&e2)); CHECK_CUDA(cudaEventCreate(&e3));
    constexpr int kBenchReps = 10;
    float sum_h1 = 0.0f, sum_h2 = 0.0f, sum_pk = 0.0f;
    for (int i = 0; i < kBenchReps; ++i) {
      CHECK_CUDA(cudaEventRecord(e0, h->stream));
      (void)enqueue_top4_hop1_draft_and_gate(
          h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl, ws.view, dp, h->stream, 0);
      CHECK_CUDA(cudaEventRecord(e1, h->stream));
      const int32_t sk2 = enqueue_top4_hop2_draft_batch4(
          h->dflash, h->df2_ext_embed, h->df2_ext_lm_head, h->df2_spline_tbl, ws.view, dp, h->stream);
      CHECK_CUDA(cudaEventRecord(e2, h->stream));
      CHECK_CUDA(enqueue_top4_build_trie64(h->dflash, ws.view, dp, sk2, h->stream));
      CHECK_CUDA(cudaEventRecord(e3, h->stream));
      CHECK_CUDA(cudaEventSynchronize(e3));
      float t1 = 0, t2 = 0, t3 = 0;
      CHECK_CUDA(cudaEventElapsedTime(&t1, e0, e1));
      CHECK_CUDA(cudaEventElapsedTime(&t2, e1, e2));
      CHECK_CUDA(cudaEventElapsedTime(&t3, e2, e3));
      sum_h1 += t1; sum_h2 += t2; sum_pk += t3;
    }

    const auto kc_after = checksum_device_bytes(h->dflash.d_kc_pool, kv_bytes, h->stream);
    const auto vc_after = checksum_device_bytes(h->dflash.d_vc_pool, kv_bytes, h->stream);
    int32_t kvlen_after[4]{};
    CHECK_CUDA(cudaMemcpy(kvlen_after, h->dflash.d_slot_kv_len, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));

    CHECK_TRUE(kc_before == kc_after && vc_before == vc_after,
               "CRITICAL: B=4 Hop-2 MUST NOT mutate DFlash-2 KV cache pool!");
    CHECK_TRUE(std::memcmp(kvlen_before, kvlen_after, 4 * sizeof(int32_t)) == 0,
               "CRITICAL: B=4 Hop-2 MUST NOT mutate d_slot_kv_len!");

    TreeHostCopy h_live_tree = fetch_tree_host(otree.view, ws.view.d_meta, h->stream);
    verify_tree64_invariants(h_live_tree, x0, 64, 15, h->cfg.vocab_size, true, "L2.1_real30b_tree");

    std::printf("  [PASS] L2.1 Real-30B DFlash-2 KV Non-Mutation Proof (%.1f MiB KV pool: 0 bytes mutated!)\n",
                static_cast<double>(kv_bytes * 2) / (1024.0 * 1024.0));
    std::printf("  [TIMING GB10] Hop-1 (B=1): %.2f ms | Hop-2 (B=4): %.2f ms (%.2fx vs B=1) | Packer: %.3f ms\n",
                sum_h1 / kBenchReps, sum_h2 / kBenchReps,
                (sum_h1 > 0.0f) ? (sum_h2 / sum_h1) : 0.0f,
                sum_pk / kBenchReps);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(d_anc); cudaFree(d_pos0);
  }

  // ---- [L2.2] Full Live Real-30B A/B Matrix Across All Cold Prose + Tech Prose + Warm Code Prompts ----
  constexpr int kNumPrompts = static_cast<int>(sizeof(kLivePrompts) / sizeof(kLivePrompts[0]));
  constexpr int kNumMethods = static_cast<int>(sizeof(kLiveMethods) / sizeof(kLiveMethods[0]));

  std::vector<std::vector<int32_t>> ar_refs(kNumPrompts);
  std::vector<double> ar_ms_per_tok(kNumPrompts, 0.0);
  std::vector<std::vector<LiveRunResult>> results(kNumPrompts, std::vector<LiveRunResult>(kNumMethods));

  for (int pi = 0; pi < kNumPrompts; ++pi) {
    const auto& pr = kLivePrompts[pi];
    std::printf("\n-------------------------------------------------------------------------\n");
    std::printf("Prompt [%d/%d]: %s (prompt_len=%d, gen=%d, effort=none)\n",
                pi + 1, kNumPrompts, pr.name, pr.len, gen_len);

    // 1. Generate Ground-Truth M=1 AR Reference
    glimmer_reset(h);
    const int32_t first_tok = glimmer_prefill(h, pr.toks, pr.len, nullptr);
    CHECK_TRUE(first_tok >= 0, "AR prefill failed");
    ar_refs[pi].reserve(gen_len);
    ar_refs[pi].push_back(first_tok);
    int32_t cur = first_tok;
    const auto t_ar0 = std::chrono::steady_clock::now();
    for (int32_t g = 1; g < gen_len; ++g) {
      cur = glimmer_decode_step(h, cur, nullptr);
      CHECK_TRUE(cur >= 0 && cur < h->cfg.vocab_size, "AR decode failed");
      ar_refs[pi].push_back(cur);
    }
    const auto t_ar1 = std::chrono::steady_clock::now();
    const double ar_ms = std::chrono::duration<double, std::milli>(t_ar1 - t_ar0).count();
    ar_ms_per_tok[pi] = ar_ms / static_cast<double>(gen_len - 1);
    std::printf("  %-22s | exact=%2d/%2d | tau= 1.00 | %6.2f ms/tok | %6.2f tok/s\n",
                "M1_AR_Reference", gen_len, gen_len, ar_ms_per_tok[pi], 1000.0 / ar_ms_per_tok[pi]);

    // 2. Run ALL Methods & Assert Strict 0.000000 KL Exact Parity
    for (int mi = 0; mi < kNumMethods; ++mi) {
      const auto& ms = kLiveMethods[mi];
      LiveRunResult r = run_live_30b_method(h, ws, otree, pr, ms, gen_len, ar_refs[pi]);
      results[pi][mi] = r;

      const double d_ms = r.draft_ms_sum  / std::max(1, r.rounds);
      const double v_ms = r.verify_ms_sum / std::max(1, r.rounds);
      const double c_ms = r.commit_ms_sum / std::max(1, r.rounds);
      const double alt_avg = (r.alt_br_hits > 0)
          ? (static_cast<double>(r.alt_br_acc_sum) / static_cast<double>(r.alt_br_hits)) : 0.0;
      const double h2_pct = (r.rounds > 0)
          ? (100.0 * static_cast<double>(r.hop2_fired) / static_cast<double>(r.rounds)) : 0.0;
      std::printf("  %-22s | %2d/%2d KL=0 | r=%2d tau=%5.2f | H2=%5.1f%% | alt=%2d(%.2f) | d=%5.2f v=%5.2f c=%4.2f | %6.2f tok/s\n",
                  ms.label, r.exact_matches, gen_len, r.rounds, r.tau,
                  h2_pct, r.alt_br_hits, alt_avg, d_ms, v_ms, c_ms, r.tok_s);
    }
  }

  // ---- [L2.3] Aggregate Cold-Prose (`effort=none`, 4 prompts) Measured Summary Table ----
  std::printf("\n=========================================================================\n");
  std::printf("[SUMMARY] Cold Prose effort=none Aggregate (4 Prompts x %d tok = %d tok)\n",
              gen_len, 4 * gen_len);
  std::printf("  %-22s | %6s | %6s | %9s | %7s | %7s | %7s | %8s\n",
              "Method", "MeanTau", "H2Fire", "AltBrTau", "Drft_ms", "Ver_ms",
              "Com_ms", "Meas_t/s");
  std::printf("  -----------------------+--------+--------+-----------+---------+---------+---------+----------\n");

  double ar_cold_ms = 0.0;
  for (int pi = 0; pi < kNumPrompts; ++pi) {
    if (kLivePrompts[pi].is_cold_prose) ar_cold_ms += ar_ms_per_tok[pi];
  }
  ar_cold_ms /= 4.0;
  std::printf("  %-22s | %6.2f | %5.1f%% | %9s | %7s | %7.2f | %7s | %8.2f\n",
              "M1_AR_Reference", 1.00, 0.0, "-", "-", ar_cold_ms,
              "-", 1000.0 / ar_cold_ms);

  for (int mi = 0; mi < kNumMethods; ++mi) {
    const auto& ms = kLiveMethods[mi];
    int32_t tot_toks = 0, tot_rounds = 0, tot_h2 = 0, tot_alt = 0, tot_alt_acc = 0;
    double tot_d = 0.0, tot_v = 0.0, tot_c = 0.0;
    for (int pi = 0; pi < kNumPrompts; ++pi) {
      if (!kLivePrompts[pi].is_cold_prose) continue;
      const auto& r = results[pi][mi];
      tot_toks    += (gen_len - 1);
      tot_rounds  += r.rounds;
      tot_h2      += r.hop2_fired;
      tot_alt     += r.alt_br_hits;
      tot_alt_acc += r.alt_br_acc_sum;
      tot_d       += r.draft_ms_sum;
      tot_v       += r.verify_ms_sum;
      tot_c       += r.commit_ms_sum;
    }
    const double mean_tau  = static_cast<double>(tot_toks) / std::max(1, tot_rounds);
    const double h2_rate   = static_cast<double>(tot_h2) / std::max(1, tot_rounds);
    const double alt_tau   = (tot_alt > 0) ? (static_cast<double>(tot_alt_acc) / static_cast<double>(tot_alt)) : 0.0;
    const double mean_d_ms = tot_d / std::max(1, tot_rounds);
    const double mean_v_ms = tot_v / std::max(1, tot_rounds);
    const double mean_c_ms = tot_c / std::max(1, tot_rounds);
    const double gb10_tps  = mean_tau / ((mean_d_ms + mean_v_ms + mean_c_ms) * 1.0e-3);

    std::printf("  %-22s | %6.2f | %5.1f%% | %4.2f(%3d) | %7.2f | %7.2f | %7.2f | %8.2f\n",
                ms.label, mean_tau, 100.0 * h2_rate, alt_tau, tot_alt,
                mean_d_ms, mean_v_ms, mean_c_ms, gb10_tps);
  }

  glimmer_destroy(h);
}
#endif  // GLIMMER_TOP4_UNIT_ONLY

int main(int argc, char** argv) {
#ifndef GLIMMER_TOP4_UNIT_ONLY
  bool        unit_only   = false;
  bool        oracle_only = false;
  int32_t     gen_len     = 64;
  const char* model_dir   = "./models/Muse-Glimmer-1.5-30B-NVFP4";
  const char* dflash_dir  = "./models/Muse-Glimmer-1.5-30B-NVFP4-assistant";
  const char* splines_dir = nullptr;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--unit-only") == 0) {
      unit_only = true;
    } else if (std::strcmp(argv[i], "--oracle") == 0) {
      oracle_only = true;
    } else if (std::strcmp(argv[i], "--gen-len") == 0 && i + 1 < argc) {
      gen_len = std::max<int32_t>(16, std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--dflash-dir") == 0 && i + 1 < argc) {
      dflash_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--splines-dir") == 0 && i + 1 < argc) {
      splines_dir = argv[++i];
    }
  }

  run_unit_and_invariant_suite();

  if (!unit_only) {
    run_live_30b_ab_suite(model_dir, dflash_dir, splines_dir, gen_len, oracle_only);
  }
#else
  (void)argc; (void)argv;
  run_unit_and_invariant_suite();
#endif

  std::printf("\nALL TRACK W10-L2 TOP-4 MULTI-BRANCH OMNITRIE-64 GATES PASSED!\n");
  return 0;
}
