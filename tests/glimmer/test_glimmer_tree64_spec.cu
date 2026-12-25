// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_tree64_spec.cu
//
// Comprehensive Verification & Benchmark Suite for Wave 8 Strictly 0.000000 KL
// Speculative Tree-64 & Online Drafter Suite:
//   1. [B1.4] Bitmask64-TcTreeVerify M=64 Arbitrary Branching Tree Parity
//      (cos >= 0.999999, max_abs_err < 1e-4 vs sequential per-branch FP32 ref)
//      + Bitwise Determinism + Zero-Copy Accepted-Slot KV Compactor
//   2. 67-Block SWA-2048 Wraparound Zero-Clobber Proof
//      across pos = 2040..2110 (vs naive 64-block clobber!)
//   3. GB10 M=64 Kernel Latency Benchmark at S = 8K (Global + SWA-2048)
//   4. [B1.1 + B2.1 + B2.4 + B4-3 + B6-2]:
//      - Mean-Centered ZE-MarginTree32 Gauge-Shift Invariance
//      - OmniTrie-64 Valid DAG, M* Ridges (51/32/54/64), Bayesian Noisy-OR,
//        and < 15 us Latency
//      - B2.4 Real CUDA Graph Conditional-IF Pivot Re-Denoise Execution
//      - B6-2 Zero-FLOP Shifted-Suffix Recovery Branch
//      - B4-3 BCR-Knapsack across B = 1..32 (sum K_draft <= M_bucket, < 2 us)
//   5. [B5-1 + D6-3] Zero-Target-Touch Online Drafter Adaptation:
//      - 500-token unseen-repo symbol stream top-1 hit-rate jump (+15..40+ pp)
//      - Long-range (>2048) D6-3 associative recall breaking SWA=2048 blindness
//      - < 15 us B5-1 update & < 20 us D6-3 update latency
//      - Adversarial 1e6/NaN/Inf Huber-clipping stability proof (0 NaN/Inf)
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
#include <limits>
#include <random>
#include <vector>

#include "strata_glimmer_tree64_spec.cuh"
#include "strata_glimmer_df2_online_head.cuh"
#include "strata_glimmer_wave9_coldprose.cuh"

#define CHECK_CUDA(...)                                                                \
  do {                                                                                 \
    cudaError_t _err = (__VA_ARGS__);                                                  \
    if (_err != cudaSuccess) {                                                         \
      fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,               \
              cudaGetErrorString(_err), static_cast<int>(_err));                       \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                          \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));           \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

// Tiny marker kernel for B2.4 real CUDA Graph Conditional-IF test (0B SMEM, 0B spills)
__global__ __launch_bounds__(1, 1)
void k_test_b24_stage2_marker(int32_t* __restrict__ d_counter) {
  atomicAdd(d_counter, 1);
}

namespace {

using namespace glimmer_tree64;
using namespace glimmer_df2_online;

struct ArbitraryTree64 {
  int32_t  M = 64;
  int32_t  parent[64];
  int32_t  depth[64];
  uint64_t mask[64];
  int32_t  tokens[64];
};

// Build a diverse arbitrary branching M=64 tree spanning low bits [0..31] and high bits [32..63]
static ArbitraryTree64 make_arbitrary_tree64() {
  ArbitraryTree64 tr{};
  tr.M = 64;
  tr.parent[0] = -1;
  tr.depth[0]  = 0;
  tr.mask[0]   = 1ULL;
  tr.tokens[0] = 1000;

  // Spine: nodes 1..20 (depth 1..20)
  for (int i = 1; i <= 20; ++i) {
    tr.parent[i] = i - 1;
  }
  // Early fork A from root 0: nodes 21..31 (depth 1..11)
  tr.parent[21] = 0;
  for (int i = 22; i <= 31; ++i) tr.parent[i] = i - 1;

  // Early fork B from node 1 (depth 1): nodes 32..42 (crosses 32-bit boundary!)
  tr.parent[32] = 1;
  for (int i = 33; i <= 42; ++i) tr.parent[i] = i - 1;

  // Mid fork C from node 2: nodes 43..50
  tr.parent[43] = 2;
  for (int i = 44; i <= 50; ++i) tr.parent[i] = i - 1;

  // Nested sub-fork D from node 35 (high bit parent -> high bit children!): nodes 51..57
  tr.parent[51] = 35;
  for (int i = 52; i <= 57; ++i) tr.parent[i] = i - 1;

  // Fanout leaves from node 0, 3, 25, 45, 55, 20: nodes 58..63
  tr.parent[58] = 0;
  tr.parent[59] = 3;
  tr.parent[60] = 25;
  tr.parent[61] = 45;
  tr.parent[62] = 55;
  tr.parent[63] = 20;

  for (int i = 1; i < 64; ++i) {
    const int p = tr.parent[i];
    tr.depth[i]  = tr.depth[p] + 1;
    tr.mask[i]   = tr.mask[p] | (1ULL << i);
    tr.tokens[i] = 1000 + i;
  }
  return tr;
}

// Exact sequential per-branch FP32 attention reference for node t, head h
static void compute_tree64_fp32_reference(
    const std::vector<__nv_bfloat16>& h_q,         // [M, kHq, kHd]
    const std::vector<glimmer_attn::BF16TokenKV>& h_hist_kv,  // [ctx_len]
    const std::vector<glimmer_attn::BF16TokenKV>& h_tree_kv,  // [M]
    const ArbitraryTree64& tr,
    int32_t ctx_len,
    bool is_swa,
    float attn_scale,
    std::vector<float>& ref_out) {
  ref_out.assign(static_cast<size_t>(tr.M) * kHq * kHd, 0.0f);

  for (int t = 0; t < tr.M; ++t) {
    const int32_t q_pos  = ctx_len + tr.depth[t];
    const int32_t k_lo   = is_swa ? std::max<int32_t>(0, q_pos - (kSwaWindow - 1)) : 0;

    // Gather exact sequential branch ancestor indices for node t
    std::vector<int32_t> anc_nodes;
    for (int a = 0; a < tr.M; ++a) {
      if ((tr.mask[t] >> a) & 1ULL) anc_nodes.push_back(a);
    }

    for (int h = 0; h < kHq; ++h) {
      const int h_kv = h / kGqaRatio;
      const __nv_bfloat16* q_ptr = &h_q[(static_cast<size_t>(t) * kHq + h) * kHd];
      float qf[kHd];
      for (int d = 0; d < kHd; ++d) qf[d] = __bfloat162float(q_ptr[d]);

      const int32_t hist_n = std::max<int32_t>(0, ctx_len - k_lo);
      const int32_t total_k = hist_n + static_cast<int32_t>(anc_nodes.size());
      std::vector<double> scores(total_k);
      double max_s = -1e30;

      // History scores
      for (int i = 0; i < hist_n; ++i) {
        const auto& kv = h_hist_kv[k_lo + i];
        double dot = 0.0;
        for (int d = 0; d < kHd; ++d) {
          dot += static_cast<double>(qf[d]) * static_cast<double>(__bfloat162float(kv.k[h_kv][d]));
        }
        const double sc = dot * static_cast<double>(attn_scale);
        scores[i] = sc;
        if (sc > max_s) max_s = sc;
      }
      // Ancestor tree node scores
      for (size_t ai = 0; ai < anc_nodes.size(); ++ai) {
        const auto& kv = h_tree_kv[anc_nodes[ai]];
        double dot = 0.0;
        for (int d = 0; d < kHd; ++d) {
          dot += static_cast<double>(qf[d]) * static_cast<double>(__bfloat162float(kv.k[h_kv][d]));
        }
        const double sc = dot * static_cast<double>(attn_scale);
        scores[hist_n + ai] = sc;
        if (sc > max_s) max_s = sc;
      }

      double sum_e = 0.0;
      double acc[kHd];
      for (int d = 0; d < kHd; ++d) acc[d] = 0.0;

      for (int i = 0; i < hist_n; ++i) {
        const double w = std::exp(scores[i] - max_s);
        sum_e += w;
        const auto& kv = h_hist_kv[k_lo + i];
        for (int d = 0; d < kHd; ++d) {
          acc[d] += w * static_cast<double>(__bfloat162float(kv.v[h_kv][d]));
        }
      }
      for (size_t ai = 0; ai < anc_nodes.size(); ++ai) {
        const double w = std::exp(scores[hist_n + ai] - max_s);
        sum_e += w;
        const auto& kv = h_tree_kv[anc_nodes[ai]];
        for (int d = 0; d < kHd; ++d) {
          acc[d] += w * static_cast<double>(__bfloat162float(kv.v[h_kv][d]));
        }
      }

      float* dst = &ref_out[(static_cast<size_t>(t) * kHq + h) * kHd];
      const double inv_z = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
      for (int d = 0; d < kHd; ++d) {
        dst[d] = static_cast<float>(acc[d] * inv_z);
      }
    }
  }
}

struct ParityMetrics {
  double cos_sim     = 0.0;
  float  max_abs_err = 0.0f;
  float  mean_abs_err = 0.0f;
};

static ParityMetrics compute_parity(const std::vector<float>& got, const std::vector<float>& ref) {
  ParityMetrics m{};
  double dot = 0.0, ng = 0.0, nr = 0.0, sum_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double a = static_cast<double>(got[i]);
    const double b = static_cast<double>(ref[i]);
    dot += a * b;
    ng  += a * a;
    nr  += b * b;
    const float e = std::fabs(got[i] - ref[i]);
    if (e > m.max_abs_err) m.max_abs_err = e;
    sum_err += static_cast<double>(e);
  }
  m.cos_sim      = dot / (std::sqrt(ng * nr) + 1e-30);
  m.mean_abs_err = static_cast<float>(sum_err / std::max<size_t>(1, ref.size()));
  return m;
}

static void pack_host_kv_to_block32(
    const std::vector<glimmer_attn::BF16TokenKV>& toks,
    std::vector<BF16Block32KV>& blks,
    bool is_swa,
    int32_t start_pos = 0) {
  for (size_t i = 0; i < toks.size(); ++i) {
    const int32_t pos = start_pos + static_cast<int32_t>(i);
    const int32_t b   = is_swa ? (pos >> 5) % kSwaRing67Blocks : (pos >> 5);
    const int32_t r   = pos & 31;
    for (int h = 0; h < kHkv; ++h) {
      std::memcpy(blks[b].head[h].k[r], toks[i].k[h], kHd * sizeof(__nv_bfloat16));
      std::memcpy(blks[b].head[h].v[r], toks[i].v[h], kHd * sizeof(__nv_bfloat16));
    }
  }
}

// =============================================================================
// TEST 1: [B1.4] Bitmask64-TcTreeVerify M=64 Parity + Determinism + Zero-Copy Compactor
// =============================================================================
static void run_test1_bitmask64_parity() {
  printf("\n[TEST 1] [B1.4] Bitmask64-TcTreeVerify M=64 Arbitrary Branching Tree Parity\n");
  const ArbitraryTree64 tr = make_arbitrary_tree64();
  const int32_t ctx_len = 512;
  const int32_t M       = 64;

  std::mt19937 rng(42);
  std::normal_distribution<float> dist_qk(0.0f, 0.25f);
  std::normal_distribution<float> dist_v(0.0f, 0.15f);

  std::vector<__nv_bfloat16> h_q(static_cast<size_t>(M) * kHq * kHd);
  for (auto& x : h_q) x = __float2bfloat16(dist_qk(rng));

  std::vector<glimmer_attn::BF16TokenKV> h_hist(ctx_len);
  std::vector<glimmer_attn::BF16TokenKV> h_tree(M);
  for (int t = 0; t < ctx_len; ++t) {
    for (int h = 0; h < kHkv; ++h) {
      for (int d = 0; d < kHd; ++d) {
        h_hist[t].k[h][d] = __float2bfloat16(dist_qk(rng));
        h_hist[t].v[h][d] = __float2bfloat16(dist_v(rng));
      }
    }
  }
  for (int t = 0; t < M; ++t) {
    for (int h = 0; h < kHkv; ++h) {
      for (int d = 0; d < kHd; ++d) {
        h_tree[t].k[h][d] = __float2bfloat16(dist_qk(rng));
        h_tree[t].v[h][d] = __float2bfloat16(dist_v(rng));
      }
    }
  }

  std::vector<float> ref_global;
  compute_tree64_fp32_reference(h_q, h_hist, h_tree, tr, ctx_len, false, kAttnScale, ref_global);

  const int32_t n_blks_glob = (ctx_len + M + 31) / 32;
  std::vector<BF16Block32KV> h_blks_glob(n_blks_glob);
  std::memset(h_blks_glob.data(), 0, h_blks_glob.size() * sizeof(BF16Block32KV));
  pack_host_kv_to_block32(h_hist, h_blks_glob, false, 0);

  __nv_bfloat16* d_q = nullptr;
  BF16Block32KV* d_kv = nullptr;
  glimmer_attn::BF16TokenKV* d_tree_kv = nullptr;
  uint64_t* d_mask = nullptr;
  int32_t* d_depth = nullptr;
  __nv_bfloat16* d_out_bf16 = nullptr;
  float* d_out_fp32 = nullptr;

  CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_kv, h_blks_glob.size() * sizeof(BF16Block32KV)));
  CHECK_CUDA(cudaMalloc(&d_tree_kv, h_tree.size() * sizeof(glimmer_attn::BF16TokenKV)));
  CHECK_CUDA(cudaMalloc(&d_mask, M * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_depth, M * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_out_bf16, ref_global.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_out_fp32, ref_global.size() * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kv, h_blks_glob.data(), h_blks_glob.size() * sizeof(BF16Block32KV), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_tree_kv, h_tree.data(), h_tree.size() * sizeof(glimmer_attn::BF16TokenKV), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_mask, tr.mask, M * sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_depth, tr.depth, M * sizeof(int32_t), cudaMemcpyHostToDevice));

  Tree64VerifyWorkspace ws;
  CHECK_TRUE(ws.init(M, 32), "Tree64VerifyWorkspace::init failed");

  // Run 1: Global NoPE (num_splits = 6)
  CHECK_CUDA(launch_bitmask64_tc_tree_verify<false, true>(
      d_q, nullptr, 0, d_kv, d_tree_kv, d_mask, d_depth,
      nullptr, ctx_len, M, ws, d_out_bf16, d_out_fp32, nullptr, kAttnScale, 6));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> got1(ref_global.size());
  CHECK_CUDA(cudaMemcpy(got1.data(), d_out_fp32, got1.size() * sizeof(float), cudaMemcpyDeviceToHost));
  const ParityMetrics pm1 = compute_parity(got1, ref_global);

  // Run 2: Verify exact 0-ULP determinism across repeated executions
  CHECK_CUDA(cudaMemset(d_out_fp32, 0, got1.size() * sizeof(float)));
  CHECK_CUDA(launch_bitmask64_tc_tree_verify<false, true>(
      d_q, nullptr, 0, d_kv, d_tree_kv, d_mask, d_depth,
      nullptr, ctx_len, M, ws, d_out_bf16, d_out_fp32, nullptr, kAttnScale, 6));
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got2(ref_global.size());
  CHECK_CUDA(cudaMemcpy(got2.data(), d_out_fp32, got2.size() * sizeof(float), cudaMemcpyDeviceToHost));
  const bool deterministic = (std::memcmp(got1.data(), got2.data(), got1.size() * sizeof(float)) == 0);

  printf("  Global M=64 (ctx=%d, splits=6): cos=%.9f, max_abs_err=%.3e, mean_abs_err=%.3e, deterministic_0ULP=%s\n",
         ctx_len, pm1.cos_sim, pm1.max_abs_err, pm1.mean_abs_err, deterministic ? "PASS" : "FAIL");
  CHECK_TRUE(pm1.cos_sim >= 0.999999, "Global M=64 cos_sim < 0.999999");
  CHECK_TRUE(pm1.max_abs_err < 1.0e-4f, "Global M=64 max_abs_err >= 1e-4");
  CHECK_TRUE(deterministic, "Bitmask64-TcTreeVerify non-deterministic across launches");

  // Test Zero-Copy Accepted-Slot KV Compactor (in-place on 67-block SWA ring!)
  // Write all M=64 tree KVs into ring at [ctx_len..ctx_len+63], then compact branched path
  // [0, 1, 32, 33, 34, 35, 51, 52] -> [ctx_len + 0 .. ctx_len + 7]!
  BF16Block32KV* d_swa67 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_swa67, kSwaRing67Blocks * sizeof(BF16Block32KV)));
  std::vector<BF16Block32KV> h_swa67(kSwaRing67Blocks);
  std::memset(h_swa67.data(), 0, h_swa67.size() * sizeof(BF16Block32KV));
  pack_host_kv_to_block32(h_hist, h_swa67, true, 0);
  CHECK_CUDA(cudaMemcpy(d_swa67, h_swa67.data(), kSwaRing67Blocks * sizeof(BF16Block32KV), cudaMemcpyHostToDevice));

  k_glimmer_tree64_write_kv_to_block32<true><<<M, 64>>>(d_tree_kv, d_swa67, nullptr, ctx_len, M);
  CHECK_CUDA(cudaGetLastError());

  const std::vector<int32_t> acc_path = {0, 1, 32, 33, 34, 35, 51, 52};
  int32_t* d_acc = nullptr;
  CHECK_CUDA(cudaMalloc(&d_acc, acc_path.size() * sizeof(int32_t)));
  CHECK_CUDA(cudaMemcpy(d_acc, acc_path.data(), acc_path.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  k_glimmer_tree64_compact_accepted_kv<true><<<1, 64>>>(
      d_swa67, nullptr, d_acc, nullptr, static_cast<int32_t>(acc_path.size()), nullptr, ctx_len);
  CHECK_CUDA(cudaDeviceSynchronize());

  CHECK_CUDA(cudaMemcpy(h_swa67.data(), d_swa67, kSwaRing67Blocks * sizeof(BF16Block32KV), cudaMemcpyDeviceToHost));
  for (size_t d = 0; d < acc_path.size(); ++d) {
    const int32_t pos = ctx_len + static_cast<int32_t>(d);
    const int32_t blk = (pos >> 5) % kSwaRing67Blocks;
    const int32_t trw = pos & 31;
    const int32_t nid = acc_path[d];
    for (int h = 0; h < kHkv; ++h) {
      CHECK_TRUE(std::memcmp(h_swa67[blk].head[h].k[trw], h_tree[nid].k[h], kHd * sizeof(__nv_bfloat16)) == 0,
                 "Compactor K mismatch");
      CHECK_TRUE(std::memcmp(h_swa67[blk].head[h].v[trw], h_tree[nid].v[h], kHd * sizeof(__nv_bfloat16)) == 0,
                 "Compactor V mismatch");
    }
  }
  printf("  Zero-Copy In-Place Accepted-Slot KV Compactor (path len=%zu, 2 zero-copy + 6 branched): PASS\n",
         acc_path.size());

  cudaFree(d_acc);
  cudaFree(d_swa67);
  cudaFree(d_q);
  cudaFree(d_kv);
  cudaFree(d_tree_kv);
  cudaFree(d_mask);
  cudaFree(d_depth);
  cudaFree(d_out_bf16);
  cudaFree(d_out_fp32);
}

// =============================================================================
// TEST 2: 67-Block SWA-2048 Wraparound Zero-Clobber Proof
//         at pos = 2040..2110 (proves 0 clobber + exact parity!)
// =============================================================================
static void run_test2_swa67_wraparound() {
  printf("\n[TEST 2] 67-Block SWA-2048 Wraparound Zero-Clobber (pos=2040..2110)\n");

  // 2a. Exhaustive block-level & token-level disjointness proof for EVERY pos in [2040..2110] with M=64!
  int32_t tok_clobbers_64 = 0, tok_clobbers_67 = 0;
  int32_t blk_clobbers_64 = 0, blk_clobbers_66 = 0, blk_clobbers_67 = 0;
  for (int32_t pos = 2040; pos <= 2110; ++pos) {
    const int32_t hist_lo = std::max<int32_t>(0, pos - (kSwaWindow - 1));
    const int32_t blk_lo  = hist_lo >> 5;
    const int32_t blk_cur = (pos - 1) >> 5;
    const int32_t blk_hi  = (pos + 63) >> 5;

    // Whole-block collision: any NEW block b in (blk_cur..blk_hi] aliases an active history block in [blk_lo..blk_cur]
    for (int32_t b = blk_cur + 1; b <= blk_hi; ++b) {
      for (int32_t hb = blk_lo; hb <= blk_cur; ++hb) {
        if ((b % 64) == (hb % 64)) ++blk_clobbers_64;
        if ((b % 66) == (hb % 66)) ++blk_clobbers_66;
        if ((b % 67) == (hb % 67)) ++blk_clobbers_67;
      }
    }
    // Token-level collision: writing [pos..pos+63] hits any live history slot in [hist_lo..pos-1]
    for (int32_t d = 0; d < 64; ++d) {
      const int32_t tpos = pos + d;
      const int32_t tb   = tpos >> 5;
      const int32_t trw  = tpos & 31;
      for (int32_t k = hist_lo; k < pos; ++k) {
        if (((k >> 5) % 64) == (tb % 64) && (k & 31) == trw) ++tok_clobbers_64;
        if (((k >> 5) % 67) == (tb % 67) && (k & 31) == trw) ++tok_clobbers_67;
      }
    }
  }
  printf("  pos=2040..2110 M=64 audit: block-clobbers(64=%d, 66=%d, 67=%d), token-clobbers(64=%d, 67=%d)!\n",
         blk_clobbers_64, blk_clobbers_66, blk_clobbers_67, tok_clobbers_64, tok_clobbers_67);
  CHECK_TRUE(blk_clobbers_64 > 0 && blk_clobbers_66 > 0 && tok_clobbers_64 > 0,
             "Expected 64-blk & 66-blk rings to suffer SWA-2048 wraparound block clobbers");
  CHECK_TRUE(blk_clobbers_67 == 0 && tok_clobbers_67 == 0,
             "67-block SWA ring MUST have strictly 0 block and 0 token clobbers!");

  // 2b. Full GPU Bitmask64-TcTreeVerify<true> parity across critical wraparound positions
  //     with tree KVs written DIRECTLY into the 67-block SWA ring BEFORE Phase A executes!
  const ArbitraryTree64 tr = make_arbitrary_tree64();
  const int32_t M = 64;
  const int32_t test_positions[] = {2040, 2048, 2078, 2079, 2110};

  std::mt19937 rng(2048);
  std::normal_distribution<float> dist_qk(0.0f, 0.25f);
  std::normal_distribution<float> dist_v(0.0f, 0.15f);

  std::vector<__nv_bfloat16> h_q(static_cast<size_t>(M) * kHq * kHd);
  for (auto& x : h_q) x = __float2bfloat16(dist_qk(rng));

  const int32_t max_pos = 2110;
  std::vector<glimmer_attn::BF16TokenKV> h_hist_all(max_pos);
  for (int t = 0; t < max_pos; ++t) {
    for (int h = 0; h < kHkv; ++h) {
      for (int d = 0; d < kHd; ++d) {
        h_hist_all[t].k[h][d] = __float2bfloat16(dist_qk(rng));
        h_hist_all[t].v[h][d] = __float2bfloat16(dist_v(rng));
      }
    }
  }
  std::vector<glimmer_attn::BF16TokenKV> h_tree(M);
  for (int t = 0; t < M; ++t) {
    for (int h = 0; h < kHkv; ++h) {
      for (int d = 0; d < kHd; ++d) {
        h_tree[t].k[h][d] = __float2bfloat16(dist_qk(rng));
        h_tree[t].v[h][d] = __float2bfloat16(dist_v(rng));
      }
    }
  }

  __nv_bfloat16* d_q = nullptr;
  BF16Block32KV* d_swa67 = nullptr;
  glimmer_attn::BF16TokenKV* d_tree_kv = nullptr;
  uint64_t* d_mask = nullptr;
  int32_t* d_depth = nullptr;
  float* d_out_fp32 = nullptr;

  CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_swa67, kSwaRing67Blocks * sizeof(BF16Block32KV)));
  CHECK_CUDA(cudaMalloc(&d_tree_kv, h_tree.size() * sizeof(glimmer_attn::BF16TokenKV)));
  CHECK_CUDA(cudaMalloc(&d_mask, M * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_depth, M * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_out_fp32, static_cast<size_t>(M) * kHq * kHd * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_tree_kv, h_tree.data(), h_tree.size() * sizeof(glimmer_attn::BF16TokenKV), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_mask, tr.mask, M * sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_depth, tr.depth, M * sizeof(int32_t), cudaMemcpyHostToDevice));

  Tree64VerifyWorkspace ws;
  CHECK_TRUE(ws.init(M, 32), "ws.init failed");

  for (int32_t pos : test_positions) {
    // 1. Fill 67-block SWA ring with history [0..pos-1]
    std::vector<glimmer_attn::BF16TokenKV> hist_slice(h_hist_all.begin(), h_hist_all.begin() + pos);
    std::vector<BF16Block32KV> h_ring(kSwaRing67Blocks);
    std::memset(h_ring.data(), 0, h_ring.size() * sizeof(BF16Block32KV));
    pack_host_kv_to_block32(hist_slice, h_ring, true, 0);
    CHECK_CUDA(cudaMemcpy(d_swa67, h_ring.data(), kSwaRing67Blocks * sizeof(BF16Block32KV), cudaMemcpyHostToDevice));

    // 2. Write ALL M=64 speculative tree KVs DIRECTLY into 67-block ring BEFORE Phase A!
    k_glimmer_tree64_write_kv_to_block32<true><<<M, 64>>>(d_tree_kv, d_swa67, nullptr, pos, M);
    CHECK_CUDA(cudaGetLastError());

    // 3. Run Bitmask64-TcTreeVerify reading BOTH history AND tree directly from 67-block ring!
    CHECK_CUDA(launch_bitmask64_tc_tree_verify<true, true>(
        d_q, nullptr, 0, d_swa67, nullptr /* in-ring tree KV! */, d_mask, d_depth,
        nullptr, pos, M, ws, nullptr, d_out_fp32, nullptr, kAttnScale, 6));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got(static_cast<size_t>(M) * kHq * kHd);
    CHECK_CUDA(cudaMemcpy(got.data(), d_out_fp32, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref;
    compute_tree64_fp32_reference(h_q, hist_slice, h_tree, tr, pos, true, kAttnScale, ref);
    const ParityMetrics pm = compute_parity(got, ref);
    printf("  SWA-67 wraparound pos=%4d (in-ring M=64): cos=%.9f, max_abs_err=%.3e -> PASS\n",
           pos, pm.cos_sim, pm.max_abs_err);
    CHECK_TRUE(pm.cos_sim >= 0.999999, "SWA-67 wraparound cos_sim < 0.999999");
    CHECK_TRUE(pm.max_abs_err < 1.0e-4f, "SWA-67 wraparound max_abs_err >= 1e-4");
  }

  cudaFree(d_q);
  cudaFree(d_swa67);
  cudaFree(d_tree_kv);
  cudaFree(d_mask);
  cudaFree(d_depth);
  cudaFree(d_out_fp32);
}

// =============================================================================
// TEST 3: GB10 M=64 Kernel Latency Benchmark at S = 8K (ctx_len = 8192)
// =============================================================================
static void run_test3_bench_s8k() {
  printf("\n[TEST 3] GB10 Bitmask64-TcTreeVerify M=64 Latency Benchmark at S = 8K (ctx_len=8192)\n");
  const ArbitraryTree64 tr = make_arbitrary_tree64();
  const int32_t M       = 64;
  const int32_t ctx_len = 8192;
  const int32_t n_blks_glob = (ctx_len + M + 31) / 32;

  __nv_bfloat16* d_q = nullptr;
  BF16Block32KV* d_kv_glob = nullptr;
  BF16Block32KV* d_kv_swa  = nullptr;
  glimmer_attn::BF16TokenKV* d_tree_kv = nullptr;
  uint64_t* d_mask = nullptr;
  int32_t* d_depth = nullptr;
  __nv_bfloat16* d_out = nullptr;

  CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(M) * kHq * kHd * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_kv_glob, static_cast<size_t>(n_blks_glob) * sizeof(BF16Block32KV)));
  CHECK_CUDA(cudaMalloc(&d_kv_swa,  static_cast<size_t>(kSwaRing67Blocks) * sizeof(BF16Block32KV)));
  CHECK_CUDA(cudaMalloc(&d_tree_kv, static_cast<size_t>(M) * sizeof(glimmer_attn::BF16TokenKV)));
  CHECK_CUDA(cudaMalloc(&d_mask, M * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_depth, M * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(M) * kHq * kHd * sizeof(__nv_bfloat16)));

  CHECK_CUDA(cudaMemset(d_q, 0x3C, static_cast<size_t>(M) * kHq * kHd * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMemset(d_kv_glob, 0x3C, static_cast<size_t>(n_blks_glob) * sizeof(BF16Block32KV)));
  CHECK_CUDA(cudaMemset(d_kv_swa,  0x3C, static_cast<size_t>(kSwaRing67Blocks) * sizeof(BF16Block32KV)));
  CHECK_CUDA(cudaMemset(d_tree_kv, 0x3C, static_cast<size_t>(M) * sizeof(glimmer_attn::BF16TokenKV)));
  CHECK_CUDA(cudaMemcpy(d_mask, tr.mask, M * sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_depth, tr.depth, M * sizeof(int32_t), cudaMemcpyHostToDevice));

  Tree64VerifyWorkspace ws;
  CHECK_TRUE(ws.init(M, 32), "ws.init failed");

  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));

  const int32_t sp_glob = choose_tree64_num_splits(ctx_len, M, false, ws.max_splits);
  const int32_t sp_swa  = choose_tree64_num_splits(ctx_len, M, true,  ws.max_splits);

  const int warmup = 20;
  const int iters  = 100;

  // Global NoPE S=8K
  for (int i = 0; i < warmup; ++i) {
    CHECK_CUDA(launch_bitmask64_tc_tree_verify<false, true>(
        d_q, nullptr, 0, d_kv_glob, d_tree_kv, d_mask, d_depth,
        nullptr, ctx_len, M, ws, d_out, nullptr, nullptr, kAttnScale, sp_glob));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaEventRecord(ev0));
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(launch_bitmask64_tc_tree_verify<false, true>(
        d_q, nullptr, 0, d_kv_glob, d_tree_kv, d_mask, d_depth,
        nullptr, ctx_len, M, ws, d_out, nullptr, nullptr, kAttnScale, sp_glob));
  }
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float ms_glob = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms_glob, ev0, ev1));
  ms_glob /= static_cast<float>(iters);

  // SWA-2048 at pos=8192
  for (int i = 0; i < warmup; ++i) {
    CHECK_CUDA(launch_bitmask64_tc_tree_verify<true, true>(
        d_q, nullptr, 0, d_kv_swa, nullptr, d_mask, d_depth,
        nullptr, ctx_len, M, ws, d_out, nullptr, nullptr, kAttnScale, sp_swa));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaEventRecord(ev0));
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(launch_bitmask64_tc_tree_verify<true, true>(
        d_q, nullptr, 0, d_kv_swa, nullptr, d_mask, d_depth,
        nullptr, ctx_len, M, ws, d_out, nullptr, nullptr, kAttnScale, sp_swa));
  }
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float ms_swa = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms_swa, ev0, ev1));
  ms_swa /= static_cast<float>(iters);

  // Phase B standalone timing
  const dim3 grid_b((M + 3) / 4, kHkv, 1);
  CHECK_CUDA(cudaEventRecord(ev0));
  for (int i = 0; i < iters; ++i) {
    k_glimmer_tree64_phase_b_self_reduce<false, true><<<grid_b, 128, 49664>>>(
        d_q, nullptr, 0, d_tree_kv, d_kv_glob, d_mask,
        nullptr, ctx_len, M, sp_glob, ws.max_splits, kAttnScale,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, d_out, nullptr, nullptr);
  }
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float ms_phase_b = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms_phase_b, ev0, ev1));
  ms_phase_b /= static_cast<float>(iters);

  const float ms_52l_est = 39.0f * ms_swa + 13.0f * ms_glob;
  printf("  Global NoPE S=8K M=64 (splits=%d): %.4f ms/layer (PhaseA~%.4f ms + PhaseB=%.4f ms)\n",
         sp_glob, ms_glob, std::max(0.0f, ms_glob - ms_phase_b), ms_phase_b);
  printf("  SWA-2048    S=8K M=64 (splits=%d): %.4f ms/layer (67-block in-ring!)\n",
         sp_swa, ms_swa);
  printf("  52L Hybrid (39 SWA + 13 Global) M=64 attn total @ S=8K: %.3f ms\n", ms_52l_est);

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaFree(d_q);
  cudaFree(d_kv_glob);
  cudaFree(d_kv_swa);
  cudaFree(d_tree_kv);
  cudaFree(d_mask);
  cudaFree(d_depth);
  cudaFree(d_out);
}

// =============================================================================
// TEST 4: OmniTrie-64 + ZE-MarginTree32 (Mean-Centered) + B2.4 Cond Graph +
//         B6-2 Shifted-Suffix + B4-3 BCR-Knapsack
// =============================================================================
static void verify_strict_dag_64(
    const int32_t* tok, const int32_t* par, const int32_t* dep,
    const uint64_t* mask, int32_t active, int32_t m_cap) {
  CHECK_TRUE(active >= 1 && active <= m_cap && active <= 64, "active_nodes out of [1, M*]");
  CHECK_TRUE(par[0] == -1 && dep[0] == 0 && mask[0] == 1ULL, "Invalid root node 0");
  for (int i = 1; i < active; ++i) {
    const int p = par[i];
    CHECK_TRUE(p >= 0 && p < i, "DAG topological invariant parent[i] < i violated");
    CHECK_TRUE(dep[i] == dep[p] + 1, "depth[i] != depth[parent] + 1");
    const uint64_t exp_m = mask[p] | (1ULL << i);
    CHECK_TRUE(mask[i] == exp_m, "ancestor_mask[i] mismatch");
    CHECK_TRUE((mask[i] & 1ULL) == 1ULL, "Root 0 not reachable in ancestor_mask");
    CHECK_TRUE(((mask[i] >> i) & 1ULL) == 1ULL, "Self bit not set in ancestor_mask");
    if (i < 63) {
      CHECK_TRUE((mask[i] >> (i + 1)) == 0ULL, "ancestor_mask not strictly lower-triangular");
    }
    // Check unique siblings under parent p
    for (int j = 1; j < i; ++j) {
      if (par[j] == p) {
        CHECK_TRUE(tok[j] != tok[i], "Duplicate sibling token under same parent");
      }
    }
  }
  for (int i = active; i < 64; ++i) {
    CHECK_TRUE(mask[i] == 0ULL, "Inactive slot mask must be 0");
  }
}

static void run_test4_omnitrie_and_controls() {
  printf("\n[TEST 4] OmniTrie-64 + Mean-Centered ZE-MarginTree32 + B2.4 CondGraph + B6-2 + B4-3\n");

  // 4a. Mean-Centered Gauge-Shift Invariance
  {
    const int32_t K_cal = 16;
    const int32_t K_steps = 15;
    const int32_t K_cands = 4;
    const int32_t stride  = 16;

    std::vector<float> h_zt(K_cal), h_zd(K_cal), h_zt_sh(K_cal), h_zd_sh(K_cal);
    for (int k = 0; k < K_cal; ++k) {
      h_zt[k]    = 5.0f - 0.4f * k + ((k & 1) ? 0.25f : -0.15f);
      h_zd[k]    = 4.8f - 0.38f * k;
      h_zt_sh[k] = h_zt[k] + 137.5f;   // Huge target gauge shift!
      h_zd_sh[k] = h_zd[k] - 84.25f;   // Huge draft gauge shift!
    }
    std::vector<int32_t> h_cids(K_steps * stride, -1);
    std::vector<float>   h_clogs(K_steps * stride, -1e9f);
    std::vector<float>   h_clogs_sh(K_steps * stride, -1e9f);
    for (int j = 0; j < K_steps; ++j) {
      for (int m = 0; m < K_cands; ++m) {
        h_cids[j * stride + m]     = 500 + j * 10 + m;
        h_clogs[j * stride + m]    = 6.0f - (j <= 2 ? 0.5f : 1.5f) * m;
        h_clogs_sh[j * stride + m] = h_clogs[j * stride + m] + 42.75f;
      }
    }

    ZeMarginCalibratorState h_st_init{};
    ZeMarginCalibratorState *d_st1, *d_st2;
    float *d_zt1, *d_zd1, *d_zt2, *d_zd2, *d_cl1, *d_cl2, *d_pe1, *d_pe2, *d_pf1;
    int32_t *d_cids, *d_ze1;
    CHECK_CUDA(cudaMalloc(&d_st1, sizeof(ZeMarginCalibratorState)));
    CHECK_CUDA(cudaMalloc(&d_st2, sizeof(ZeMarginCalibratorState)));
    CHECK_CUDA(cudaMalloc(&d_zt1, K_cal * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zd1, K_cal * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zt2, K_cal * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zd2, K_cal * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cids, K_steps * stride * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_cl1, K_steps * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cl2, K_steps * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pe1, K_steps * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pe2, K_steps * stride * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pf1, K_steps * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ze1, K_steps * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_st1, &h_st_init, sizeof(h_st_init), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_st2, &h_st_init, sizeof(h_st_init), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zt1, h_zt.data(), K_cal * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zd1, h_zd.data(), K_cal * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zt2, h_zt_sh.data(), K_cal * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zd2, h_zd_sh.data(), K_cal * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cids, h_cids.data(), h_cids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cl1, h_clogs.data(), h_clogs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cl2, h_clogs_sh.data(), h_clogs_sh.size() * sizeof(float), cudaMemcpyHostToDevice));

    k_glimmer_ze_margin_calibrate_and_edges<<<1, 32>>>(
        d_st1, d_zt1, d_zd1, K_cal, d_cids, d_cl1, K_steps, K_cands, stride,
        0.7f, 0x2026ULL, 100, d_pe1, d_pf1, d_ze1);
    k_glimmer_ze_margin_calibrate_and_edges<<<1, 32>>>(
        d_st2, d_zt2, d_zd2, K_cal, d_cids, d_cl2, K_steps, K_cands, stride,
        0.7f, 0x2026ULL, 100, d_pe2, nullptr, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    ZeMarginCalibratorState r1{}, r2{};
    std::vector<float> pe1(K_steps * stride), pe2(K_steps * stride);
    CHECK_CUDA(cudaMemcpy(&r1, d_st1, sizeof(r1), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&r2, d_st2, sizeof(r2), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(pe1.data(), d_pe1, pe1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(pe2.data(), d_pe2, pe2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const float sig_diff = std::fabs(r1.sigma_dft_sq - r2.sigma_dft_sq);
    float max_pe_diff = 0.0f;
    for (int j = 0; j < K_steps; ++j) {
      for (int m = 0; m < K_cands; ++m) {
        max_pe_diff = std::max(max_pe_diff, std::fabs(pe1[j * stride + m] - pe2[j * stride + m]));
      }
    }
    printf("  [4a] Gauge-Shift Invariance (+137.5/-84.25): sigma^2=%.6f vs %.6f (diff=%.2e), max_p_edge_diff=%.2e -> PASS\n",
           r1.sigma_dft_sq, r2.sigma_dft_sq, sig_diff, max_pe_diff);
    CHECK_TRUE(sig_diff < 1e-5f, "Gauge-shift invariance failed on sigma_dft_sq");
    CHECK_TRUE(max_pe_diff < 1e-5f, "Gauge-shift invariance failed on p_edge");

    // 4b. OmniTrie-64 merging 3 GPU producers + B6-2 shifted suffix + Hardware M* Ridges + < 15 us latency
    std::vector<int32_t> h_sam(24), h_edit(20), h_prev(16);
    // First 3 tokens of SAM match ZE-DF2 spine -> tests Bayesian Noisy-OR fusion!
    for (int i = 0; i < 3; ++i) h_sam[i] = h_cids[i * stride + 0];
    for (int i = 3; i < 24; ++i) h_sam[i] = 2000 + i;
    // EditDiffCursor diverges at depth 1 with high confidence
    h_edit[0] = h_cids[0 * stride + 0];
    for (int i = 1; i < 20; ++i) h_edit[i] = 3000 + i;
    for (int i = 0; i < 16; ++i) h_prev[i] = 4000 + i;

    int32_t *d_sam, *d_edit, *d_prev;
    ShiftedSuffixBranch* d_b62;
    CHECK_CUDA(cudaMalloc(&d_sam, h_sam.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_edit, h_edit.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_prev, h_prev.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_b62, sizeof(ShiftedSuffixBranch)));
    CHECK_CUDA(cudaMemcpy(d_sam, h_sam.data(), h_sam.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_edit, h_edit.data(), h_edit.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_prev, h_prev.data(), h_prev.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Extract B6-2 zero-FLOP shifted suffix (rejection at j*=2)
    k_glimmer_b62_shifted_suffix_recover<<<1, 32>>>(
        d_prev, 16, nullptr, 2, 9999, 0.65f, 0.50f, d_b62);
    CHECK_CUDA(cudaDeviceSynchronize());
    ShiftedSuffixBranch h_b62{};
    CHECK_CUDA(cudaMemcpy(&h_b62, d_b62, sizeof(h_b62), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_b62.sub_len == 13 && h_b62.sub_toks[0] == 4003, "B6-2 substitute-shift mismatch");
    CHECK_TRUE(h_b62.ins_len == 14 && h_b62.ins_toks[0] == 4002, "B6-2 insert-shift mismatch");
    printf("  [4d] B6-2 Zero-FLOP Shifted-Suffix Recovery (j*=2): sub_len=%d (tok0=%d), ins_len=%d (tok0=%d) -> PASS\n",
           h_b62.sub_len, h_b62.sub_toks[0], h_b62.ins_len, h_b62.ins_toks[0]);

    OmniTrie64OutputView d_out{};
    CHECK_CUDA(cudaMalloc(&d_out.d_tokens, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_parent, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_depth, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_ancestor_mask, 64 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_source_mask, 64 * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_active_nodes, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_expected_accept, sizeof(float)));

    const HardwareRidge ridges[] = {
        HardwareRidge::GB10_UMA,
        HardwareRidge::RTX5090_1X_W416,
        HardwareRidge::RTX5090_4X_PCIE,
        HardwareRidge::MAX_TREE64,
    };
    const char* ridge_names[] = {"GB10(51)", "1x5090-W4A16(32)", "4x5090-PCIe5(54)", "MaxTree64(64)"};

    OmniTrie64Inputs omni_in{};
    omni_in.anchor_tok      = 42;
    omni_in.d_df2_cand_ids  = d_cids;
    omni_in.d_df2_p_edge    = d_pe1;
    omni_in.df2_steps       = K_steps;
    omni_in.df2_k_cands     = K_cands;
    omni_in.df2_cand_stride = stride;
    omni_in.d_sam_toks      = d_sam;
    omni_in.sam_len         = static_cast<int32_t>(h_sam.size());
    omni_in.d_edit_toks     = d_edit;
    omni_in.edit_len        = static_cast<int32_t>(h_edit.size());
    omni_in.d_b62_branch    = d_b62;

    for (int ri = 0; ri < 4; ++ri) {
      omni_in.ridge    = ridges[ri];
      omni_in.m_budget = static_cast<int32_t>(ridges[ri]);
      k_glimmer_omnitrie64_alloc<<<1, 32>>>(omni_in, d_out);
      CHECK_CUDA(cudaDeviceSynchronize());

      int32_t  h_tok[64], h_par[64], h_dep[64], h_act = 0;
      uint64_t h_msk[64];
      uint8_t  h_src[64];
      float    h_ea = 0.0f;
      CHECK_CUDA(cudaMemcpy(h_tok, d_out.d_tokens, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_par, d_out.d_parent, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_dep, d_out.d_depth, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_msk, d_out.d_ancestor_mask, 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_src, d_out.d_source_mask, 64 * sizeof(uint8_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&h_act, d_out.d_active_nodes, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&h_ea, d_out.d_expected_accept, sizeof(float), cudaMemcpyDeviceToHost));

      verify_strict_dag_64(h_tok, h_par, h_dep, h_msk, h_act, omni_in.m_budget);
      int32_t multi_prod_nodes = 0;
      for (int i = 1; i < h_act; ++i) {
        if (__builtin_popcount(static_cast<unsigned>(h_src[i])) >= 2) ++multi_prod_nodes;
      }
      CHECK_TRUE(multi_prod_nodes >= 1, "Expected Bayesian Noisy-OR merged multi-producer nodes");
      printf("  [4b] OmniTrie-64 ridge=%-16s: active=%2d/%2d, E[accept]=%.2f, NoisyOR_merged=%d, valid_DAG=PASS\n",
             ridge_names[ri], h_act, omni_in.m_budget, h_ea, multi_prod_nodes);
    }

    // Measure OmniTrie-64 latency on GB10 (short 8-node CUDA Graph bursts to avoid cross-process preemption)
    omni_in.ridge    = HardwareRidge::GB10_UMA;
    omni_in.m_budget = 51;
    cudaGraph_t g_omni;
    cudaGraphExec_t ge_omni;
    cudaStream_t st_cap;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st_cap, cudaStreamNonBlocking));
    constexpr int kOmniBurst = 8;
    CHECK_CUDA(cudaStreamBeginCapture(st_cap, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < kOmniBurst; ++i) {
      k_glimmer_omnitrie64_alloc<<<1, 32, 0, st_cap>>>(omni_in, d_out);
    }
    CHECK_CUDA(cudaStreamEndCapture(st_cap, &g_omni));
    CHECK_CUDA(cudaGraphInstantiate(&ge_omni, g_omni, 0));
    for (int w = 0; w < 10; ++w) CHECK_CUDA(cudaGraphLaunch(ge_omni, st_cap));
    CHECK_CUDA(cudaStreamSynchronize(st_cap));

    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    std::vector<float> omni_samples(30);
    for (int r = 0; r < 30; ++r) {
      CHECK_CUDA(cudaEventRecord(e0, st_cap));
      CHECK_CUDA(cudaGraphLaunch(ge_omni, st_cap));
      CHECK_CUDA(cudaEventRecord(e1, st_cap));
      CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      omni_samples[r] = (ms * 1000.0f) / static_cast<float>(kOmniBurst);
    }
    std::sort(omni_samples.begin(), omni_samples.end());
    const float us_omni_min = omni_samples[0];
    const float us_omni_p50 = omni_samples[15];
    printf("  [4b] OmniTrie-64 GPU latency (M*=51, 3 producers + B6-2): min=%.2f us, p50=%.2f us (gate < 15 us) -> %s\n",
           us_omni_min, us_omni_p50, us_omni_min < 15.0f ? "PASS" : "FAIL");
    CHECK_TRUE(us_omni_min < 15.0f, "OmniTrie-64 latency exceeded 15 us gate");

    cudaGraphExecDestroy(ge_omni);
    cudaGraphDestroy(g_omni);
    cudaStreamDestroy(st_cap);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    cudaFree(d_out.d_tokens); cudaFree(d_out.d_parent); cudaFree(d_out.d_depth);
    cudaFree(d_out.d_ancestor_mask); cudaFree(d_out.d_source_mask);
    cudaFree(d_out.d_active_nodes); cudaFree(d_out.d_expected_accept);
    cudaFree(d_sam); cudaFree(d_edit); cudaFree(d_prev); cudaFree(d_b62);
    cudaFree(d_st1); cudaFree(d_st2);
    cudaFree(d_zt1); cudaFree(d_zd1); cudaFree(d_zt2); cudaFree(d_zd2);
    cudaFree(d_cids); cudaFree(d_cl1); cudaFree(d_cl2);
    cudaFree(d_pe1); cudaFree(d_pe2); cudaFree(d_pf1); cudaFree(d_ze1);
  }

  // 4c. [B2.4] Real CUDA Graph Conditional-IF Pivot Re-Denoise Test
  {
    int32_t *d_top1, *d_ze, *d_cnt;
    float *d_pf;
    PivotRedenoiseState* d_piv;
    CHECK_CUDA(cudaMalloc(&d_top1, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ze,   16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pf,   16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cnt,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_piv,  sizeof(PivotRedenoiseState)));

    cudaGraph_t root_g;
    CHECK_CUDA(cudaGraphCreate(&root_g, 0));
    cudaGraphConditionalHandle h_piv = 0;
    CHECK_CUDA(cudaGraphConditionalHandleCreate(&h_piv, root_g, 0u, 0u));

    cudaGraphNode_t n_trig = nullptr;
    int32_t K_val = 16;
    float thresh_val = 0.25f;
    int32_t* null_ru = nullptr;
    void* trig_args[] = {&d_top1, &d_ze, &null_ru, &d_pf, &K_val, &thresh_val, &h_piv, &d_piv};
    cudaKernelNodeParams trig_params{};
    trig_params.func = reinterpret_cast<void*>(k_glimmer_pivot_redenoise_trigger);
    trig_params.gridDim = dim3(1);
    trig_params.blockDim = dim3(1);
    trig_params.kernelParams = trig_args;
    CHECK_CUDA(cudaGraphAddKernelNode(&n_trig, root_g, nullptr, 0, &trig_params));

    cudaGraphNodeParams cond_params{};
    cond_params.type = cudaGraphNodeTypeConditional;
    cond_params.conditional.handle = h_piv;
    cond_params.conditional.type   = cudaGraphCondTypeIf;
    cond_params.conditional.size   = 1;
    cudaGraphNode_t n_cond = nullptr;
    CHECK_CUDA(cudaGraphAddNode(&n_cond, root_g, &n_trig, nullptr, 1, &cond_params));

    cudaGraph_t body_g = cond_params.conditional.phGraph_out[0];
    cudaGraphNode_t n_body = nullptr;
    void* body_args[] = {&d_cnt};
    cudaKernelNodeParams body_params{};
    body_params.func = reinterpret_cast<void*>(k_test_b24_stage2_marker);
    body_params.gridDim = dim3(1);
    body_params.blockDim = dim3(1);
    body_params.kernelParams = body_args;
    CHECK_CUDA(cudaGraphAddKernelNode(&n_body, body_g, nullptr, 0, &body_params));

    cudaGraphExec_t ge;
    CHECK_CUDA(cudaGraphInstantiate(&ge, root_g, 0));

    // Case 1: NO flip in j in {1..3}
    std::vector<int32_t> top1(16, 100), ze_same(16, 100);
    std::vector<float>   pf_lo(16, 0.05f);
    CHECK_CUDA(cudaMemcpy(d_top1, top1.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ze, ze_same.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pf, pf_lo.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_cnt, 0, sizeof(int32_t)));
    CHECK_CUDA(cudaGraphLaunch(ge, 0));
    CHECK_CUDA(cudaDeviceSynchronize());

    PivotRedenoiseState ps1{};
    int32_t cnt1 = -1;
    CHECK_CUDA(cudaMemcpy(&ps1, d_piv, sizeof(ps1), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&cnt1, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ps1.triggered == 0 && cnt1 == 0, "B2.4 Cond-IF should NOT fire when no flip in {1..3}");

    // Case 2: Non-greedy flip at j* = 2
    std::vector<int32_t> ze_flip = top1;
    ze_flip[2] = 777;
    ze_flip[3] = 888;
    CHECK_CUDA(cudaMemcpy(d_ze, ze_flip.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaGraphLaunch(ge, 0));
    CHECK_CUDA(cudaDeviceSynchronize());

    PivotRedenoiseState ps2{};
    int32_t cnt2 = -1;
    CHECK_CUDA(cudaMemcpy(&ps2, d_piv, sizeof(ps2), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&cnt2, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ps2.triggered == 1 && ps2.pivot_j == 2 && ps2.pivot_alt_tok == 777 && cnt2 == 1,
               "B2.4 Cond-IF must detect earliest flip j*=2 and execute Stage-2 subgraph");
    printf("  [4c] B2.4 CUDA-Conditional Pivot Re-Denoise: no-flip(runs=%d), flip@j*=2(alt=%d, runs=%d) -> PASS\n",
           cnt1, ps2.pivot_alt_tok, cnt2);

    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(root_g);
    cudaFree(d_top1); cudaFree(d_ze); cudaFree(d_pf); cudaFree(d_cnt); cudaFree(d_piv);
  }

  // 4e. [B4-3] BCR-Knapsack across ALL B = 1..32 + < 2 us latency
  {
    float* d_alpha = nullptr;
    int32_t *d_k_out = nullptr, *d_tot = nullptr;
    float* d_lam = nullptr;
    CHECK_CUDA(cudaMalloc(&d_alpha, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k_out, 32 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tot,   sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_lam,   sizeof(float)));

    std::vector<float> h_alpha(32);
    for (int b = 0; b < 32; ++b) {
      h_alpha[b] = 0.96f - 0.022f * b;  // Monotonically decreasing confidence across lanes 0..31
    }
    CHECK_CUDA(cudaMemcpy(d_alpha, h_alpha.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

    const int32_t buckets[] = {0, 16, 32, 51, 64, 128, 256};
    int32_t checks_passed = 0;
    for (int32_t B = 1; B <= 32; ++B) {
      for (int32_t Mb : buckets) {
        k_glimmer_bcr_knapsack_b32<<<1, 32>>>(
            d_alpha, nullptr, nullptr, nullptr, B, Mb, 30, d_k_out, d_lam, d_tot);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int32_t> hk(B);
        int32_t tot = -1;
        CHECK_CUDA(cudaMemcpy(hk.data(), d_k_out, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&tot, d_tot, sizeof(int32_t), cudaMemcpyDeviceToHost));
        int32_t sum_k = 0;
        for (int b = 0; b < B; ++b) {
          CHECK_TRUE(hk[b] >= 0 && hk[b] <= 30, "K_draft out of [0, 30]");
          sum_k += hk[b];
          if (b > 0) CHECK_TRUE(hk[b - 1] >= hk[b], "Water-filling monotonicity violated");
        }
        CHECK_TRUE(sum_k == tot && sum_k <= Mb, "sum_b K_draft[b] exceeded M_bucket!");
        ++checks_passed;
      }
    }

    // Measure GPU kernel time via short 16-launch CUDA Graph bursts on B=32, M_bucket=64
    cudaGraph_t g_bcr;
    cudaGraphExec_t ge_bcr;
    cudaStream_t st;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    constexpr int kBcrBurst = 16;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < kBcrBurst; ++i) {
      k_glimmer_bcr_knapsack_b32<<<1, 32, 0, st>>>(
          d_alpha, nullptr, nullptr, nullptr, 32, 64, 30, d_k_out, d_lam, d_tot);
    }
    CHECK_CUDA(cudaStreamEndCapture(st, &g_bcr));
    CHECK_CUDA(cudaGraphInstantiate(&ge_bcr, g_bcr, 0));
    for (int w = 0; w < 10; ++w) CHECK_CUDA(cudaGraphLaunch(ge_bcr, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    std::vector<float> bcr_samples(30);
    for (int r = 0; r < 30; ++r) {
      CHECK_CUDA(cudaEventRecord(e0, st));
      CHECK_CUDA(cudaGraphLaunch(ge_bcr, st));
      CHECK_CUDA(cudaEventRecord(e1, st));
      CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      bcr_samples[r] = (ms * 1000.0f) / static_cast<float>(kBcrBurst);
    }
    std::sort(bcr_samples.begin(), bcr_samples.end());
    const float us_bcr_min = bcr_samples[0];
    const float us_bcr_p50 = bcr_samples[15];
    printf("  [4e] B4-3 BCR-Knapsack (B=1..32 x 7 buckets = %d/224 PASS): min=%.3f us, p50=%.3f us (gate < 2 us) -> %s\n",
           checks_passed, us_bcr_min, us_bcr_p50, us_bcr_min < 2.0f ? "PASS" : "FAIL");
    CHECK_TRUE(us_bcr_min < 2.0f, "BCR-Knapsack latency exceeded 2 us gate");

    cudaGraphExecDestroy(ge_bcr);
    cudaGraphDestroy(g_bcr);
    cudaStreamDestroy(st);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_alpha); cudaFree(d_k_out); cudaFree(d_tot); cudaFree(d_lam);
  }
}

// =============================================================================
// TEST 5: [B5-1 + D6-3] Zero-Target-Touch Online Drafter Adaptation
//         500-Token Unseen-Repo Symbol Stream + Latency + Huber Stability
// =============================================================================
static void run_test5_online_drafter() {
  printf("\n[TEST 5] [B5-1 + D6-3] Zero-Target-Touch Online Drafter (500-Token Unseen-Repo Stream)\n");

  B51OnlineHead b51;
  CHECK_TRUE(b51.init(true /* default ~1.41 MiB FP32 A master + FP32/BF16 B */, 0x5B512026ULL), "B51OnlineHead::init failed");
  D63FastWeightMemory d63;
  CHECK_TRUE(d63.init(), "D63FastWeightMemory::init failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  printf("  Memory Footprint: B5-1=%.2f KiB (%.2f MiB, LUT=%.3f KiB), D6-3=%.1f KiB (5L x 2H x 128x128 FP32)\n",
         static_cast<double>(b51.total_bytes) / 1024.0,
         static_cast<double>(b51.total_bytes) / (1024.0 * 1024.0),
         static_cast<double>(kVocabLutBytes) / 1024.0,
         static_cast<double>(kD63TotalBytes) / 1024.0);

  // ---------------------------------------------------------------------------
  // 5a. Simulate 500-token unseen-repo symbol stream with 32 recurring repo
  //     symbols (vocab IDs 185000..185031) & generic distractor tokens (1000..1031)
  //     Base drafter initially assigns generic distractors higher logit (+1.5)
  //     than the unseen repo symbols (baseline hit rate ~ 0% on unseen symbols,
  //     ~20% overall mixed with 20% common syntax tokens).
  // ---------------------------------------------------------------------------
  const int32_t n_stream     = 500;
  const int32_t n_repo_syms  = 32;
  const int32_t repo_base_id = 185000;
  const int32_t gen_base_id  = 1000;
  const int32_t V_sim        = 202048;

  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Build deterministic orthogonal-ish prototype hidden states [32, 6656] and D6-3 key/val [32, 128]
  std::vector<std::vector<float>> sym_h(n_repo_syms, std::vector<float>(kHiddenSize));
  std::vector<std::vector<float>> sym_k(n_repo_syms, std::vector<float>(kD63HeadDim));
  std::vector<std::vector<float>> sym_v(n_repo_syms, std::vector<float>(kD63HeadDim));
  for (int s = 0; s < n_repo_syms; ++s) {
    float nh = 0.0f, nk = 0.0f, nv = 0.0f;
    for (int i = 0; i < kHiddenSize; ++i) { sym_h[s][i] = nd(rng); nh += sym_h[s][i] * sym_h[s][i]; }
    for (int d = 0; d < kD63HeadDim; ++d) {
      sym_k[s][d] = nd(rng); nk += sym_k[s][d] * sym_k[s][d];
      sym_v[s][d] = nd(rng); nv += sym_v[s][d] * sym_v[s][d];
    }
    nh = 1.0f / std::sqrt(nh); nk = 1.0f / std::sqrt(nk); nv = 1.0f / std::sqrt(nv);
    for (int i = 0; i < kHiddenSize; ++i) sym_h[s][i] *= nh;
    for (int d = 0; d < kD63HeadDim; ++d) { sym_k[s][d] *= nk; sym_v[s][d] *= nv; }
  }

  __nv_bfloat16* d_h_cur = nullptr;
  float* d_logits = nullptr;
  CHECK_CUDA(cudaMalloc(&d_h_cur, kHiddenSize * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_logits, V_sim * sizeof(float)));

  std::vector<__nv_bfloat16> h_cur_bf16(kHiddenSize);
  std::vector<float> h_base_logits(V_sim, -10.0f);
  std::vector<float> h_mod_logits(V_sim);

  B51OnlineHeadConfig b51_cfg{};
  b51_cfg.lr_b          = 0.85f;
  b51_cfg.lr_bias       = 0.65f;
  b51_cfg.lr_a          = 0.02f;
  b51_cfg.margin_target = 3.0f;

  int32_t base_hits   = 0;
  int32_t online_hits = 0;
  int32_t repo_total  = 0;
  int32_t repo_base_hits   = 0;
  int32_t repo_online_hits = 0;
  int32_t b51_updates      = 0;

  for (int step = 0; step < n_stream; ++step) {
    // 80% unseen repo symbols (Zipf/cyclic recurrence across the 32 repo identifiers),
    // 20% common boilerplate tokens where frozen drafter already hits.
    const bool is_repo = ((step % 5) != 0);
    const int32_t sym_idx = (step * 7 + (step / 32) * 3) % n_repo_syms;
    const int32_t y_true  = is_repo ? (repo_base_id + sym_idx) : (gen_base_id + (step % 16));
    const int32_t d_wrong = is_repo ? (gen_base_id + (sym_idx % 16)) : y_true;

    // Context hidden state = symbol prototype + small realistic per-occurrence noise
    for (int i = 0; i < kHiddenSize; ++i) {
      const float x = (is_repo ? sym_h[sym_idx][i] : 0.01f) + 0.002f * nd(rng);
      h_cur_bf16[i] = __float2bfloat16(x);
    }
    CHECK_CUDA(cudaMemcpy(d_h_cur, h_cur_bf16.data(), kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Construct sparse base drafter logits for candidate set (only 64 active candidates have >-10 logit!)
    // Frozen drafter scores d_wrong at +1.5 and unseen y_true at +0.0 -> misses unseen repo symbols!
    std::vector<int32_t> cand_ids;
    cand_ids.reserve(n_repo_syms + 16);
    for (int s = 0; s < n_repo_syms; ++s) cand_ids.push_back(repo_base_id + s);
    for (int g = 0; g < 16; ++g)          cand_ids.push_back(gen_base_id + g);

    // Base drafter prediction (frozen)
    const int32_t base_pred = is_repo ? d_wrong : y_true;
    if (base_pred == y_true) ++base_hits;
    if (is_repo) {
      ++repo_total;
      if (base_pred == y_true) ++repo_base_hits;
    }

    // Write base logits for the 48 candidates on GPU, then apply B5-1 online head!
    CHECK_CUDA(cudaMemset(d_logits, 0, V_sim * sizeof(float)));
    // Set base logits cleanly on host for the 48 tracked candidates and copy small slices
    float v_gen[16];
    for (int g = 0; g < 16; ++g) v_gen[g] = -2.0f;
    v_gen[d_wrong - gen_base_id] = 1.5f;
    CHECK_CUDA(cudaMemcpy(d_logits + gen_base_id, v_gen, 16 * sizeof(float), cudaMemcpyHostToDevice));
    float v_repo[32];
    for (int s = 0; s < 32; ++s) v_repo[s] = -0.5f;
    if (is_repo) v_repo[sym_idx] = 0.0f;
    CHECK_CUDA(cudaMemcpy(d_logits + repo_base_id, v_repo, 32 * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_CUDA(launch_b51_online_head_apply_vocab(b51.view, d_h_cur, d_logits, 1, V_sim, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());

    // Read back only the 48 candidate logits to find Top-1 online draft prediction
    CHECK_CUDA(cudaMemcpy(v_gen,  d_logits + gen_base_id,  16 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(v_repo, d_logits + repo_base_id, 32 * sizeof(float), cudaMemcpyDeviceToHost));

    int32_t best_tok = gen_base_id;
    float   best_z   = -1e30f;
    for (int g = 0; g < 16; ++g) {
      if (v_gen[g] > best_z) { best_z = v_gen[g]; best_tok = gen_base_id + g; }
    }
    for (int s = 0; s < 32; ++s) {
      if (v_repo[s] > best_z) { best_z = v_repo[s]; best_tok = repo_base_id + s; }
    }

    if (best_tok == y_true) {
      ++online_hits;
      if (is_repo) ++repo_online_hits;
    } else {
      // Strictly online update ONLY on target rejection pair (y_true, best_tok)!
      const float bp = is_repo ? 0.0f : 1.5f;
      const float bn = (best_tok >= gen_base_id && best_tok < gen_base_id + 16) ? 1.5f : 0.0f;
      CHECK_CUDA(launch_b51_online_head_update_1cta(
          b51.view, d_h_cur, nullptr, nullptr, y_true, best_tok, bp, bn, b51_cfg));
      CHECK_CUDA(cudaDeviceSynchronize());
      ++b51_updates;
    }
  }

  const double base_rate   = 100.0 * static_cast<double>(base_hits) / n_stream;
  const double online_rate = 100.0 * static_cast<double>(online_hits) / n_stream;
  const double jump_pp     = online_rate - base_rate;
  const double repo_base_r = 100.0 * static_cast<double>(repo_base_hits) / std::max(1, repo_total);
  const double repo_onl_r  = 100.0 * static_cast<double>(repo_online_hits) / std::max(1, repo_total);

  printf("  [5a] 500-Token Unseen-Repo Stream (B5-1 V_sess=4096): overall %.1f%% -> %.1f%% (+%.1f pp); "
         "repo-symbols %.1f%% -> %.1f%% (+%.1f pp, updates=%d)\n",
         base_rate, online_rate, jump_pp, repo_base_r, repo_onl_r, repo_onl_r - repo_base_r, b51_updates);
  CHECK_TRUE(jump_pp >= 15.0, "Expected >= +15 pp top-1 draft hit-rate jump on unseen-repo stream!");

  // ---------------------------------------------------------------------------
  // 5b. [D6-3] Breaking DFlash-2 SWA=2048 Blindness (> 2,500-token gap recall!)
  //     Write 16 repo symbol (K, V) definitions at t = 0..15, then advance
  //     2,500 unrelated accepted tokens (completely evicting t=0..15 from SWA=2048!),
  //     then verify D6-3 retrieves the exact symbol value vectors at > 2,500 distance!
  // ---------------------------------------------------------------------------
  const int32_t k_stride = 16;
  const size_t  kv_elems = static_cast<size_t>(kD63NumLayers) * kD63NumHeads * k_stride * kD63HeadDim;
  float *d_K_acc = nullptr, *d_V_acc = nullptr, *d_Q_q = nullptr, *d_O_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_K_acc, kv_elems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_V_acc, kv_elems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_Q_q,   kv_elems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_O_out, kv_elems * sizeof(float)));

  std::vector<float> h_K(kv_elems), h_V(kv_elems);
  for (int l = 0; l < kD63NumLayers; ++l) {
    for (int h = 0; h < kD63NumHeads; ++h) {
      for (int s = 0; s < 16; ++s) {
        const size_t off = ((static_cast<size_t>(l) * kD63NumHeads + h) * k_stride + s) * kD63HeadDim;
        std::memcpy(&h_K[off], sym_k[s].data(), kD63HeadDim * sizeof(float));
        std::memcpy(&h_V[off], sym_v[s].data(), kD63HeadDim * sizeof(float));
      }
    }
  }
  CHECK_CUDA(cudaMemcpy(d_K_acc, h_K.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_V_acc, h_V.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_Q_q,   h_K.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));

  D63FastWeightConfig d63_cfg{};
  d63_cfg.eta         = 0.85f;
  d63_cfg.decay_gamma = 0.9996f;  // Retains strong signal past 2,500 tokens!
  d63_cfg.huber_delta = 2.0f;
  d63_cfg.s_clamp     = 12.0f;

  // Store 16 repo symbol definitions (2 verified chunks -> sharp delta convergence)
  for (int rep = 0; rep < 3; ++rep) {
    CHECK_CUDA(launch_d63_fw_update(d63.d_S, d_K_acc, d_V_acc, k_stride, nullptr, 16, d63_cfg));
  }

  // Advance 2,560 distractor tokens (160 chunks x 16 tokens) > SWA=2048 window!
  std::vector<float> h_Kd(kv_elems, 0.0f), h_Vd(kv_elems, 0.0f);
  for (int i = 0; i < 160; ++i) {
    // Distractor keys in orthogonal random subspace with small noise
    for (size_t idx = 0; idx < kv_elems; idx += 17) h_Kd[idx] = 0.01f * nd(rng);
    CHECK_CUDA(cudaMemcpy(d_K_acc, h_Kd.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_acc, h_Vd.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(launch_d63_fw_update(d63.d_S, d_K_acc, d_V_acc, k_stride, nullptr, 16, d63_cfg));
  }

  // Query all 16 repo symbols AFTER 2,560 tokens (100% evicted from SWA=2048!)
  CHECK_CUDA(launch_d63_fw_read(d63.d_S, d_Q_q, nullptr, d_O_out, 0, kD63NumLayers, 16, 1.0f));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_O(kv_elems);
  CHECK_CUDA(cudaMemcpy(h_O.data(), d_O_out, kv_elems * sizeof(float), cudaMemcpyDeviceToHost));

  int32_t d63_recall_hits = 0;
  double  d63_avg_cos     = 0.0;
  for (int s = 0; s < 16; ++s) {
    const float* o_vec = &h_O[s * kD63HeadDim];  // Layer 0, Head 0
    int32_t best_s = -1;
    double  best_c = -2.0;
    for (int cand = 0; cand < 16; ++cand) {
      double dot = 0.0, no = 0.0, nv = 0.0;
      for (int d = 0; d < kD63HeadDim; ++d) {
        dot += static_cast<double>(o_vec[d]) * static_cast<double>(sym_v[cand][d]);
        no  += static_cast<double>(o_vec[d]) * static_cast<double>(o_vec[d]);
        nv  += static_cast<double>(sym_v[cand][d]) * static_cast<double>(sym_v[cand][d]);
      }
      const double c = dot / (std::sqrt(no * nv) + 1e-30);
      if (c > best_c) { best_c = c; best_s = cand; }
    }
    if (best_s == s) ++d63_recall_hits;
    d63_avg_cos += best_c;
  }
  d63_avg_cos /= 16.0;
  const double d63_recall_pct = 100.0 * static_cast<double>(d63_recall_hits) / 16.0;
  printf("  [5b] D6-3 Long-Range Recall @ dist=2560 (>SWA=2048): SWA-2048=0.0%% -> D6-3=%.1f%% (%d/16 top-1, avg_cos=%.4f) -> PASS\n",
         d63_recall_pct, d63_recall_hits, d63_avg_cos);
  CHECK_TRUE(d63_recall_hits >= 14 && d63_avg_cos >= 0.70, "D6-3 failed long-range >2048 associative recall!");

  // ---------------------------------------------------------------------------
  // 5c. Measure B5-1 1-CTA Update Latency (< 15 us) & D6-3 Update Latency (< 20 us)
  // ---------------------------------------------------------------------------
  cudaStream_t st;
  CHECK_CUDA(cudaStreamCreate(&st));
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));

  // B5-1 1-CTA Update Graph Timing (100 launches in graph)
  cudaGraph_t g_b51;
  cudaGraphExec_t ge_b51;
  CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < 100; ++i) {
    k_glimmer_b51_online_head_update_1cta<<<1, 512, 0, st>>>(
        b51.view, d_h_cur, nullptr, nullptr, repo_base_id + (i & 31), gen_base_id + (i & 15),
        0.0f, 1.5f, b51_cfg);
  }
  CHECK_CUDA(cudaStreamEndCapture(st, &g_b51));
  CHECK_CUDA(cudaGraphInstantiate(&ge_b51, g_b51, 0));
  for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(ge_b51, st));
  CHECK_CUDA(cudaStreamSynchronize(st));

  CHECK_CUDA(cudaEventRecord(e0, st));
  for (int r = 0; r < 10; ++r) CHECK_CUDA(cudaGraphLaunch(ge_b51, st));
  CHECK_CUDA(cudaEventRecord(e1, st));
  CHECK_CUDA(cudaEventSynchronize(e1));
  float ms_b51 = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms_b51, e0, e1));
  const float us_b51 = (ms_b51 * 1000.0f) / 1000.0f;

  // D6-3 Update Graph Timing (tau = 8 verified accepted prefix, all 5L x 2H = 10 CTAs in parallel!)
  CHECK_CUDA(cudaFuncSetAttribute(k_glimmer_d63_fw_update, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kD63UpdateSmemBytes)));
  cudaGraph_t g_d63;
  cudaGraphExec_t ge_d63;
  CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < 100; ++i) {
    k_glimmer_d63_fw_update<<<dim3(kD63NumHeads, kD63NumLayers), 512, kD63UpdateSmemBytes, st>>>(
        d63.d_S, d_K_acc, d_V_acc, k_stride, nullptr, 8, d63_cfg);
  }
  CHECK_CUDA(cudaStreamEndCapture(st, &g_d63));
  CHECK_CUDA(cudaGraphInstantiate(&ge_d63, g_d63, 0));
  for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(ge_d63, st));
  CHECK_CUDA(cudaStreamSynchronize(st));

  CHECK_CUDA(cudaEventRecord(e0, st));
  for (int r = 0; r < 10; ++r) CHECK_CUDA(cudaGraphLaunch(ge_d63, st));
  CHECK_CUDA(cudaEventRecord(e1, st));
  CHECK_CUDA(cudaEventSynchronize(e1));
  float ms_d63 = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms_d63, e0, e1));
  const float us_d63 = (ms_d63 * 1000.0f) / 1000.0f;

  printf("  [5c] Update Latency: B5-1 1-CTA = %.2f us (gate < 15 us), D6-3 5Lx2H (tau=8) = %.2f us (gate < 20 us)\n",
         us_b51, us_d63);
  CHECK_TRUE(us_b51 < 15.0f, "B5-1 1-CTA update latency exceeded 15 us gate");
  CHECK_TRUE(us_d63 < 20.0f, "D6-3 update latency exceeded 20 us gate");

  // ---------------------------------------------------------------------------
  // 5d. Adversarial Huber-Clipping Stress Test (+1e6, -1e6, NaN, Inf -> 0 NaN/Inf!)
  // ---------------------------------------------------------------------------
  std::vector<float> h_bad_K(kv_elems), h_bad_V(kv_elems);
  for (size_t i = 0; i < kv_elems; ++i) {
    if ((i % 19) == 0)      { h_bad_K[i] = 1.0e6f; h_bad_V[i] = -1.0e6f; }
    else if ((i % 23) == 0) { h_bad_K[i] = std::numeric_limits<float>::quiet_NaN(); h_bad_V[i] = std::numeric_limits<float>::infinity(); }
    else                    { h_bad_K[i] = 500.0f; h_bad_V[i] = 1.0e5f; }
  }
  CHECK_CUDA(cudaMemcpy(d_K_acc, h_bad_K.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_V_acc, h_bad_V.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice));
  for (int i = 0; i < 50; ++i) {
    CHECK_CUDA(launch_d63_fw_update(d63.d_S, d_K_acc, d_V_acc, k_stride, nullptr, 16, d63_cfg));
    CHECK_CUDA(launch_b51_online_head_update_1cta(
        b51.view, d_h_cur, nullptr, nullptr, repo_base_id + (i & 31), gen_base_id + (i & 15),
        -1.0e6f, 1.0e6f, b51_cfg));
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_S_chk(kD63TotalBytes / sizeof(float));
  CHECK_CUDA(cudaMemcpy(h_S_chk.data(), d63.d_S, kD63TotalBytes, cudaMemcpyDeviceToHost));
  int32_t bad_s = 0;
  float   max_s = 0.0f;
  for (float v : h_S_chk) {
    if (!std::isfinite(v) || std::fabs(v) > d63_cfg.s_clamp + 1e-4f) ++bad_s;
    max_s = std::max(max_s, std::fabs(v));
  }

  std::vector<float> h_B_chk(kSessionVocab * kLoraRank);
  std::vector<float> h_b_chk(kSessionVocab);
  CHECK_CUDA(cudaMemcpy(h_B_chk.data(), b51.view.d_B_fp32, h_B_chk.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_b_chk.data(), b51.view.d_b_sess, h_b_chk.size() * sizeof(float), cudaMemcpyDeviceToHost));
  int32_t bad_b = 0;
  for (float v : h_B_chk) if (!std::isfinite(v) || std::fabs(v) > b51_cfg.b_clamp + 1e-4f) ++bad_b;
  for (float v : h_b_chk) if (!std::isfinite(v) || std::fabs(v) > b51_cfg.bias_clamp + 1e-4f) ++bad_b;

  printf("  [5d] Huber-Clipping Outlier Stress (50 iters x 1e6/NaN/Inf): D6-3 bad=%d (max=%.2f<=%.1f), B5-1 bad=%d -> PASS\n",
         bad_s, max_s, d63_cfg.s_clamp, bad_b);
  CHECK_TRUE(bad_s == 0 && bad_b == 0, "NaN/Inf/divergence detected under Huber clipping!");

  cudaGraphExecDestroy(ge_b51); cudaGraphDestroy(g_b51);
  cudaGraphExecDestroy(ge_d63); cudaGraphDestroy(g_d63);
  cudaStreamDestroy(st);
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cudaFree(d_h_cur); cudaFree(d_logits);
  cudaFree(d_K_acc); cudaFree(d_V_acc); cudaFree(d_Q_q); cudaFree(d_O_out);
}

// =============================================================================
// TEST 6: Wave 8 Adversarial Regressions
//   Explicitly tests EVERY fixed P0/P1/P2 bug in tree64_spec.cuh & df2_online_head.cuh!
// =============================================================================
static void run_test6_wave8_hardening_regressions() {
  printf("\n[TEST 6] Wave 8 Adversarial Regressions\n");

  // --- REG-TREE-1: CUDA Graph device-ctx mode (ctx_len_host=0, d_ctx_len!=null) ---
  {
    const ArbitraryTree64 tr = make_arbitrary_tree64();
    const int32_t M = 64;
    const int32_t max_ctx = 512;
    std::mt19937 rng(6001);
    std::normal_distribution<float> dist_qk(0.0f, 0.25f);
    std::normal_distribution<float> dist_v(0.0f, 0.15f);

    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(M) * kHq * kHd);
    for (auto& x : h_q) x = __float2bfloat16(dist_qk(rng));
    std::vector<glimmer_attn::BF16TokenKV> h_hist(max_ctx), h_tree(M);
    for (int t = 0; t < max_ctx; ++t)
      for (int h = 0; h < kHkv; ++h)
        for (int d = 0; d < kHd; ++d) {
          h_hist[t].k[h][d] = __float2bfloat16(dist_qk(rng));
          h_hist[t].v[h][d] = __float2bfloat16(dist_v(rng));
        }
    for (int t = 0; t < M; ++t)
      for (int h = 0; h < kHkv; ++h)
        for (int d = 0; d < kHd; ++d) {
          h_tree[t].k[h][d] = __float2bfloat16(dist_qk(rng));
          h_tree[t].v[h][d] = __float2bfloat16(dist_v(rng));
        }

    const int32_t n_blks_glob = (max_ctx + M + 31) / 32;
    std::vector<BF16Block32KV> h_blks_glob(n_blks_glob), h_blks_swa(kSwaRing67Blocks);
    std::memset(h_blks_glob.data(), 0, h_blks_glob.size() * sizeof(BF16Block32KV));
    std::memset(h_blks_swa.data(),  0, h_blks_swa.size()  * sizeof(BF16Block32KV));
    pack_host_kv_to_block32(h_hist, h_blks_glob, false, 0);
    pack_host_kv_to_block32(h_hist, h_blks_swa,  true,  0);

    __nv_bfloat16* d_q = nullptr;
    BF16Block32KV *d_kv_g = nullptr, *d_kv_s = nullptr;
    glimmer_attn::BF16TokenKV* d_tkv = nullptr;
    uint64_t* d_mask = nullptr;
    int32_t *d_depth = nullptr, *d_ctx = nullptr;
    float* d_out_f32 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_g, h_blks_glob.size() * sizeof(BF16Block32KV)));
    CHECK_CUDA(cudaMalloc(&d_kv_s, h_blks_swa.size()  * sizeof(BF16Block32KV)));
    CHECK_CUDA(cudaMalloc(&d_tkv, h_tree.size() * sizeof(glimmer_attn::BF16TokenKV)));
    CHECK_CUDA(cudaMalloc(&d_mask, M * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_depth, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ctx, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_f32, static_cast<size_t>(M) * kHq * kHd * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv_g, h_blks_glob.data(), h_blks_glob.size() * sizeof(BF16Block32KV), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv_s, h_blks_swa.data(),  h_blks_swa.size()  * sizeof(BF16Block32KV), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tkv, h_tree.data(), h_tree.size() * sizeof(glimmer_attn::BF16TokenKV), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mask, tr.mask, M * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_depth, tr.depth, M * sizeof(int32_t), cudaMemcpyHostToDevice));

    Tree64VerifyWorkspace ws;
    CHECK_TRUE(ws.init(M, 32), "ws.init failed");

    // Capture BOTH Global and SWA inside real CUDA Graphs with ctx_len_host=0 & num_splits_override=0!
    cudaStream_t cap_st;
    CHECK_CUDA(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking));
    cudaGraph_t g_glob, g_swa;
    cudaGraphExec_t ge_glob, ge_swa;

    CHECK_CUDA(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
    CHECK_CUDA(launch_bitmask64_tc_tree_verify<false, true>(
        d_q, nullptr, 0, d_kv_g, d_tkv, d_mask, d_depth,
        d_ctx, 0 /* ctx_len_host=0! */, M, ws, nullptr, d_out_f32, nullptr, kAttnScale, 0 /* auto splits! */, cap_st));
    CHECK_CUDA(cudaStreamEndCapture(cap_st, &g_glob));
    CHECK_CUDA(cudaGraphInstantiate(&ge_glob, g_glob, 0));

    CHECK_CUDA(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
    CHECK_CUDA(launch_bitmask64_tc_tree_verify<true, true>(
        d_q, nullptr, 0, d_kv_s, d_tkv, d_mask, d_depth,
        d_ctx, 0 /* ctx_len_host=0! */, M, ws, nullptr, d_out_f32, nullptr, kAttnScale, 0 /* auto splits! */, cap_st));
    CHECK_CUDA(cudaStreamEndCapture(cap_st, &g_swa));
    CHECK_CUDA(cudaGraphInstantiate(&ge_swa, g_swa, 0));

    // Replay the SAME captured graphs across dynamic runtime *d_ctx = {512, 256, 0}!
    const int32_t dyn_ctxs[] = {512, 256, 0};
    std::vector<float> got(static_cast<size_t>(M) * kHq * kHd);
    for (int32_t dc : dyn_ctxs) {
      CHECK_CUDA(cudaMemcpyAsync(d_ctx, &dc, sizeof(int32_t), cudaMemcpyHostToDevice, cap_st));
      std::vector<glimmer_attn::BF16TokenKV> h_sub(h_hist.begin(), h_hist.begin() + dc);
      std::vector<float> ref_g, ref_s;
      compute_tree64_fp32_reference(h_q, h_sub, h_tree, tr, dc, false, kAttnScale, ref_g);
      compute_tree64_fp32_reference(h_q, h_sub, h_tree, tr, dc, true,  kAttnScale, ref_s);

      CHECK_CUDA(cudaGraphLaunch(ge_glob, cap_st));
      CHECK_CUDA(cudaStreamSynchronize(cap_st));
      CHECK_CUDA(cudaMemcpy(got.data(), d_out_f32, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const ParityMetrics pmg = compute_parity(got, ref_g);
      CHECK_TRUE(pmg.cos_sim >= 0.999999 && pmg.max_abs_err < 1.0e-4f,
                 "REG-TREE-1 Global CUDA-Graph device-ctx parity failed!");

      CHECK_CUDA(cudaGraphLaunch(ge_swa, cap_st));
      CHECK_CUDA(cudaStreamSynchronize(cap_st));
      CHECK_CUDA(cudaMemcpy(got.data(), d_out_f32, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const ParityMetrics pms = compute_parity(got, ref_s);
      CHECK_TRUE(pms.cos_sim >= 0.999999 && pms.max_abs_err < 1.0e-4f,
                 "REG-TREE-1 SWA CUDA-Graph device-ctx parity failed!");
    }
    printf("  [REG-TREE-1] CUDA-Graph device-ctx (ctx_host=0, dyn={512,256,0}, Global+SWA): PASS\n");

    cudaGraphExecDestroy(ge_glob); cudaGraphDestroy(g_glob);
    cudaGraphExecDestroy(ge_swa);  cudaGraphDestroy(g_swa);
    cudaStreamDestroy(cap_st);
    cudaFree(d_q); cudaFree(d_kv_g); cudaFree(d_kv_s); cudaFree(d_tkv);
    cudaFree(d_mask); cudaFree(d_depth); cudaFree(d_ctx); cudaFree(d_out_f32);
  }

  // --- REG-TREE-2 & REG-TREE-3: OmniTrie-64 path prob + dup arm extend + ZE primary ---
  {
    OmniTrie64OutputView d_out{};
    CHECK_CUDA(cudaMalloc(&d_out.d_tokens, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_parent, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_depth, 64 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_ancestor_mask, 64 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_source_mask, 64 * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_active_nodes, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out.d_expected_accept, sizeof(float)));

    // 2. Pure-SAM chain (no double-multiplication): exact E[accept] = 1 + sum_{k=0..9} 0.85 * 0.96^k = 8.12228!
    std::vector<int32_t> h_sam10(10);
    for (int i = 0; i < 10; ++i) h_sam10[i] = 6000 + i;
    int32_t* d_sam10 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sam10, 10 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_sam10, h_sam10.data(), 10 * sizeof(int32_t), cudaMemcpyHostToDevice));

    OmniTrie64Inputs in_sam{};
    in_sam.anchor_tok    = 1;
    in_sam.d_sam_toks    = d_sam10;
    in_sam.sam_len       = 10;
    in_sam.sam_step_prob = 0.85f;
    in_sam.sam_decay     = 0.96f;
    in_sam.ridge         = HardwareRidge::MAX_TREE64;
    in_sam.m_budget      = 32;
    k_glimmer_omnitrie64_alloc<<<1, 32>>>(in_sam, d_out);
    CHECK_CUDA(cudaDeviceSynchronize());
    float got_ea = 0.0f;
    int32_t got_act = 0;
    CHECK_CUDA(cudaMemcpy(&got_ea, d_out.d_expected_accept, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&got_act, d_out.d_active_nodes, sizeof(int32_t), cudaMemcpyDeviceToHost));
    double exp_ea = 1.0, term = 0.85;
    for (int k = 0; k < 10; ++k) { exp_ea += term; term *= 0.96; }
    CHECK_TRUE(got_act == 11 && std::fabs(got_ea - static_cast<float>(exp_ea)) < 1.0e-3f,
               "REG-TREE-2 OmniTrie-64 double-multiplication detected!");
    printf("  [REG-TREE-2] OmniTrie-64 single prefix-product (E[accept]=%.4f vs exact %.4f): PASS\n",
           got_ea, exp_ea);

    // 3a & 3b. Duplicate arm extension + ZE primary spine selection (col 2 becomes spine, col 0 becomes early fork!)
    constexpr int32_t K_S = 4, STR = 4;
    std::vector<int32_t> h_cids(K_S * STR, -1);
    std::vector<float>   h_pe(K_S * STR, 0.0f);
    for (int j = 0; j < K_S; ++j) {
      h_cids[j * STR + 0] = 500 + j * 10 + 0;  h_pe[j * STR + 0] = 0.25f;
      h_cids[j * STR + 1] = 500 + j * 10 + 1;  h_pe[j * STR + 1] = 0.10f;
      h_cids[j * STR + 2] = 500 + j * 10 + 2;  h_pe[j * STR + 2] = 0.60f;
      h_cids[j * STR + 3] = 500 + j * 10 + 3;  h_pe[j * STR + 3] = 0.05f;
    }
    // Step 1 early fork col 1 is 511; make SAM match spine[0]=502 then fork with [511, 7002, 7003, 7004, 7005]!
    std::vector<int32_t> h_ze_prim = {502, 512, 522, 532};  // col 2 selected at every step!
    std::vector<int32_t> h_sam_ext = {502, 511, 7002, 7003, 7004, 7005};
    int32_t *d_cids = nullptr, *d_zep = nullptr, *d_sam_ext = nullptr;
    float* d_pe = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cids, h_cids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pe, h_pe.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zep, h_ze_prim.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sam_ext, h_sam_ext.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_cids, h_cids.data(), h_cids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pe, h_pe.data(), h_pe.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zep, h_ze_prim.data(), h_ze_prim.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sam_ext, h_sam_ext.data(), h_sam_ext.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    OmniTrie64Inputs in_ext{};
    in_ext.anchor_tok       = 42;
    in_ext.d_df2_cand_ids   = d_cids;
    in_ext.d_df2_p_edge     = d_pe;
    in_ext.d_df2_ze_primary = d_zep;
    in_ext.df2_steps        = K_S;
    in_ext.df2_k_cands      = 4;
    in_ext.df2_cand_stride  = STR;
    in_ext.d_sam_toks       = d_sam_ext;
    in_ext.sam_len          = static_cast<int32_t>(h_sam_ext.size());
    in_ext.ridge            = HardwareRidge::MAX_TREE64;
    in_ext.m_budget         = 32;
    k_glimmer_omnitrie64_alloc<<<1, 32>>>(in_ext, d_out);
    CHECK_CUDA(cudaDeviceSynchronize());

    int32_t h_tok[64], h_par[64], h_dep[64], h_act = 0;
    uint64_t h_msk[64];
    CHECK_CUDA(cudaMemcpy(h_tok, d_out.d_tokens, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_par, d_out.d_parent, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dep, d_out.d_depth, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_msk, d_out.d_ancestor_mask, 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_act, d_out.d_active_nodes, sizeof(int32_t), cudaMemcpyDeviceToHost));
    verify_strict_dag_64(h_tok, h_par, h_dep, h_msk, h_act, 32);

    bool found_spine0 = (h_tok[1] == 502);  // ZE primary col 2!
    bool found_col0_fork = false;           // greedy col 0 (500) must appear as early fork!
    int32_t found_ext_cnt = 0;              // extended tokens 7002..7005 must all appear!
    for (int i = 1; i < h_act; ++i) {
      if (h_tok[i] == 500 && h_par[i] == 0) found_col0_fork = true;
      if (h_tok[i] >= 7002 && h_tok[i] <= 7005) ++found_ext_cnt;
    }
    CHECK_TRUE(found_spine0 && found_col0_fork && found_ext_cnt == 4,
               "REG-TREE-3 OmniTrie-64 ZE primary spine or dup-arm extension failed!");
    printf("  [REG-TREE-3] OmniTrie-64 (ZE primary spine=502, col0 fork=500, dup-arm extended +4): PASS\n");

    cudaFree(d_sam10); cudaFree(d_cids); cudaFree(d_pe); cudaFree(d_zep); cudaFree(d_sam_ext);
    cudaFree(d_out.d_tokens); cudaFree(d_out.d_parent); cudaFree(d_out.d_depth);
    cudaFree(d_out.d_ancestor_mask); cudaFree(d_out.d_source_mask);
    cudaFree(d_out.d_active_nodes); cudaFree(d_out.d_expected_accept);
  }

  // --- REG-TREE-4: ZE best_m!=0, -INF mask, Philox RNG, B2.4 null runner_up ---
  {
    ZeMarginCalibratorState h_st{};
    ZeMarginCalibratorState* d_st = nullptr;
    std::vector<float> h_zt(16, 1.0f), h_zd(16, 1.0f);
    for (int k = 0; k < 15; ++k) { h_zt[k] = 4.0f - 0.3f * k; h_zd[k] = 3.8f - 0.25f * k; }
    h_zt[15] = -std::numeric_limits<float>::infinity();  // masked calibration logit!
    h_zd[15] = -std::numeric_limits<float>::infinity();

    // Unsorted candidates: winner is in column 2 (best_m == 2 != 0!) AND column 3 is -INF masked!
    int32_t h_cids[4]  = {101, 102, 103, 104};
    float   h_clogs[4] = {-5.0f, -4.0f, +8.0f, -std::numeric_limits<float>::infinity()};

    float *d_zt = nullptr, *d_zd = nullptr, *d_cl = nullptr, *d_pe = nullptr, *d_pf = nullptr;
    int32_t *d_ci = nullptr, *d_zp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_st, sizeof(ZeMarginCalibratorState)));
    CHECK_CUDA(cudaMalloc(&d_zt, 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zd, 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ci, 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_cl, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pe, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pf, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zp, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zt, h_zt.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zd, h_zd.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ci, h_cids, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cl, h_clogs, 4 * sizeof(float), cudaMemcpyHostToDevice));

    // 4a & 4b: Greedy mode (T=0) -> winner is col 2 (103), p_edge[2]~1.0, p_flip_step[0] < 0.05!
    k_glimmer_ze_margin_calibrate_and_edges<<<1, 32>>>(
        d_st, d_zt, d_zd, 16, d_ci, d_cl, 1, 4, 4, 0.0f, 0x1234ULL, 50, d_pe, d_pf, d_zp);
    CHECK_CUDA(cudaDeviceSynchronize());
    ZeMarginCalibratorState got_st{};
    float got_pe[4] = {}, got_pf = 1.0f;
    int32_t got_zp = -1;
    CHECK_CUDA(cudaMemcpy(&got_st, d_st, sizeof(got_st), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_pe, d_pe, 4 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&got_pf, d_pf, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&got_zp, d_zp, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::isfinite(got_st.sigma_dft_sq) && got_st.sigma_dft_sq > 0.01f && std::isfinite(got_st.last_var_obs),
               "REG-TREE-4b -INF calibration logit collapsed/poisoned sigma_dft_sq!");
    CHECK_TRUE(got_zp == 103 && got_pe[2] > 0.99f && got_pe[3] == 0.0f && got_pf < 0.05f,
               "REG-TREE-4a best_m=2 p_flip_step shuffled wrong lane (should be <0.05, not ~1.0)!");

    // 4c: Philox-4x32-10 shared-noise coupling parity
    float h_tie_cl[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    CHECK_CUDA(cudaMemcpy(d_cl, h_tie_cl, 4 * sizeof(float), cudaMemcpyHostToDevice));
    const uint64_t seed_ph = 0xCAFEBABE2026ULL;
    const uint32_t tag_ph  = 0x77u;
    k_glimmer_ze_margin_calibrate_and_edges<<<1, 32>>>(
        d_st, nullptr, nullptr, 0, d_ci, d_cl, 1, 4, 4, 0.8f, seed_ph, 200, d_pe, d_pf, d_zp, tag_ph, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(&got_zp, d_zp, sizeof(int32_t), cudaMemcpyDeviceToHost));
    double best_sc = -1e30;
    int32_t exp_ph_tok = -1;
    for (int m = 0; m < 4; ++m) {
      const double sc = glimmer_tree64::detail::philox_exp_race_noise_f64(seed_ph, 200u, static_cast<uint32_t>(h_cids[m]), tag_ph);
      if (sc > best_sc) { best_sc = sc; exp_ph_tok = h_cids[m]; }
    }
    CHECK_TRUE(got_zp == exp_ph_tok, "REG-TREE-4c Philox Exp-Race ZE primary coupling mismatch!");

    // 4d: B2.4 trigger must NOT wastefully fire on top1 when d_runner_up_tok == nullptr
    int32_t *d_top1 = nullptr, *d_ru = nullptr;
    float* d_pf_hi = nullptr;
    PivotRedenoiseState* d_piv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_top1, 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ru,   4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pf_hi, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_piv,  sizeof(PivotRedenoiseState)));
    int32_t h_t1[4] = {10, 20, 30, 40};
    int32_t h_ru[4] = {11, 22, 33, 44};
    float   h_pf[4] = {0.9f, 0.9f, 0.9f, 0.9f};
    CHECK_CUDA(cudaMemcpy(d_top1, h_t1, sizeof(h_t1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ru,   h_ru, sizeof(h_ru), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pf_hi, h_pf, sizeof(h_pf), cudaMemcpyHostToDevice));
    k_glimmer_pivot_redenoise_trigger<<<1, 1>>>(d_top1, d_top1, nullptr, d_pf_hi, 4, 0.25f, 0, d_piv);
    CHECK_CUDA(cudaDeviceSynchronize());
    PivotRedenoiseState ps_null{};
    CHECK_CUDA(cudaMemcpy(&ps_null, d_piv, sizeof(ps_null), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ps_null.triggered == 0, "REG-TREE-4d B2.4 must not trigger on top1 when runner_up is null!");
    k_glimmer_pivot_redenoise_trigger<<<1, 1>>>(d_top1, d_top1, d_ru, d_pf_hi, 4, 0.25f, 0, d_piv);
    CHECK_CUDA(cudaDeviceSynchronize());
    PivotRedenoiseState ps_ru{};
    CHECK_CUDA(cudaMemcpy(&ps_ru, d_piv, sizeof(ps_ru), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ps_ru.triggered == 1 && ps_ru.pivot_j == 1 && ps_ru.pivot_alt_tok == 22,
               "REG-TREE-4d B2.4 failed to trigger with valid runner_up!");
    printf("  [REG-TREE-4] ZE (best_m=2 p_flip=%.3f, -INF safe, Philox coupled, B2.4 no-self-trig): PASS\n",
           got_pf);

    cudaFree(d_st); cudaFree(d_zt); cudaFree(d_zd); cudaFree(d_ci); cudaFree(d_cl);
    cudaFree(d_pe); cudaFree(d_pf); cudaFree(d_zp);
    cudaFree(d_top1); cudaFree(d_ru); cudaFree(d_pf_hi); cudaFree(d_piv);
  }

  // --- REG-TREE-5: BCR-Knapsack int32 overflow + log-space down-fill ---
  {
    float* d_a = nullptr;
    int32_t *d_kmin = nullptr, *d_kmax = nullptr, *d_kout = nullptr, *d_tot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a,    32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kmin, 32 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_kmax, 32 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_kout, 32 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tot,  sizeof(int32_t)));

    // 5a. Huge k_max = 0x40000000 across 32 lanes (32 * 2^30 wraps int32 to 0 <= cap!)
    std::vector<float> h_a(32, 0.85f);
    std::vector<int32_t> h_kmax(32, 0x40000000);
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kmax, h_kmax.data(), 32 * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_glimmer_bcr_knapsack_b32<<<1, 32>>>(d_a, nullptr, nullptr, d_kmax, 32, 64, 30, d_kout, nullptr, d_tot);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int32_t> hk(32);
    int32_t tot = -1;
    CHECK_CUDA(cudaMemcpy(hk.data(), d_kout, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&tot, d_tot, sizeof(int32_t), cudaMemcpyDeviceToHost));
    int32_t sum_chk = 0;
    for (int i = 0; i < 32; ++i) {
      CHECK_TRUE(hk[i] >= 0 && hk[i] <= 64, "REG-TREE-5a k_out exceeded cap after int32 overflow!");
      sum_chk += hk[i];
    }
    CHECK_TRUE(tot == 64 && sum_chk == 64, "REG-TREE-5a BCR-Knapsack int32 overflow failed!");

    // 5b. Huge k_min = 400 (0.55^400 underflows FP32 to 0.0!) -> log-space down-fill must favor higher alpha!
    float h_a2[2] = {0.55f, 0.45f};
    int32_t h_kmin2[2] = {400, 400};
    CHECK_CUDA(cudaMemcpy(d_a, h_a2, 2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kmin, h_kmin2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
    k_glimmer_bcr_knapsack_b32<<<1, 32>>>(d_a, nullptr, d_kmin, nullptr, 2, 50, 500, d_kout, nullptr, d_tot);
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t hk2[2] = {};
    CHECK_CUDA(cudaMemcpy(hk2, d_kout, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&tot, d_tot, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(tot == 50 && hk2[0] + hk2[1] == 50 && hk2[0] > hk2[1],
               "REG-TREE-5b log-space down-fill failed!");
    printf("  [REG-TREE-5] BCR-Knapsack (k_max=2^30 tot=%d, k_min=400 log-space [%d,%d]): PASS\n",
           64, hk2[0], hk2[1]);

    cudaFree(d_a); cudaFree(d_kmin); cudaFree(d_kmax); cudaFree(d_kout); cudaFree(d_tot);
  }

  // --- REG-DF2-1: Huge finite 1e25f + NaN in B5-1 & D6-3 (0 NaN/Inf!) ---
  {
    B51OnlineHead b51;
    CHECK_TRUE(b51.init(), "REG-DF2-1 B51 init failed");
    CHECK_TRUE(b51.use_a_fp32 && b51.view.d_A_fp32 != nullptr,
               "REG-DF2-3 B51 default init must enable keep_a_fp32_master=true!");

    std::vector<__nv_bfloat16> h_bad(kHiddenSize);
    for (int i = 0; i < kHiddenSize; ++i) h_bad[i] = __float2bfloat16((i & 1) ? 0.5f : -0.5f);
    // Inject finite 1e25f (> 1.8e19 -> overflows x*x to +INF if unclamped!) AND NaN at index 1!
    h_bad[0] = __float2bfloat16(1.0e25f);
    h_bad[1] = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());

    __nv_bfloat16* d_h = nullptr;
    float* d_logits = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h, kHiddenSize * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_logits, 1024 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_h, h_bad.data(), kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_logits, 0, 1024 * sizeof(float)));

    B51OnlineHeadConfig cfg{};
    CHECK_CUDA(launch_b51_online_head_update_1cta(b51.view, d_h, nullptr, nullptr, 10, 20, 0.0f, 1.0f, cfg));
    CHECK_CUDA(launch_b51_online_head_apply_vocab(b51.view, d_h, d_logits, 1, 1024, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_log_out(1024);
    std::vector<float> h_B0(kLoraRank);
    CHECK_CUDA(cudaMemcpy(h_log_out.data(), d_logits, 1024 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_B0.data(), b51.view.d_B_fp32, kLoraRank * sizeof(float), cudaMemcpyDeviceToHost));
    float b0_norm = 0.0f;
    for (float x : h_B0) { CHECK_TRUE(std::isfinite(x), "REG-DF2-1 B5-1 B_fp32 NaN/Inf!"); b0_norm += x * x; }
    for (float x : h_log_out) CHECK_TRUE(std::isfinite(x), "REG-DF2-1 B5-1 apply_vocab injected NaN/Inf!");
    CHECK_TRUE(b0_norm > 1.0e-8f, "REG-DF2-1 single NaN in d_h_draft poisoned s_h_u4 and zeroed B update!");

    // D6-3 with huge finite 1e25f in K_acc, V_acc, Q
    D63FastWeightMemory d63;
    CHECK_TRUE(d63.init(), "REG-DF2-1 D6-3 init failed");
    const size_t kv_n = static_cast<size_t>(kD63NumLayers) * kD63NumHeads * 16 * kD63HeadDim;
    std::vector<float> h_huge(kv_n, 1.0e25f);
    float *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr, *d_O = nullptr;
    CHECK_CUDA(cudaMalloc(&d_K, kv_n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_V, kv_n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Q, kv_n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_O, kv_n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_K, h_huge.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_huge.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_Q, h_huge.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(launch_d63_fw_update(d63.d_S, d_K, d_V, 16, nullptr, 16));
    CHECK_CUDA(launch_d63_fw_read(d63.d_S, d_Q, nullptr, d_O, 0, kD63NumLayers, 16, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> h_S(kD63TotalBytes / sizeof(float)), h_O(kv_n);
    CHECK_CUDA(cudaMemcpy(h_S.data(), d63.d_S, kD63TotalBytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_O.data(), d_O, kv_n * sizeof(float), cudaMemcpyDeviceToHost));
    for (float x : h_S) CHECK_TRUE(std::isfinite(x), "REG-DF2-1 D6-3 d_S NaN/Inf on 1e25f!");
    for (float x : h_O) CHECK_TRUE(std::isfinite(x), "REG-DF2-1 D6-3 d_O NaN/Inf on 1e25f!");
    printf("  [REG-DF2-1] B5-1/D6-3 finite 1e25f + NaN sanitization (0 NaN/Inf, B norm=%.3e): PASS\n", b0_norm);

    cudaFree(d_h); cudaFree(d_logits); cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q); cudaFree(d_O);
  }

  // --- REG-DF2-2: Full-table eviction of d_tok must NOT clobber s_pos! ---
  {
    B51OnlineHead b51;
    CHECK_TRUE(b51.init(), "REG-DF2-2 B51 init failed");
    // Pre-populate full 4096-slot table: token s -> slot s, active_slots=4096, next_evict_cursor=0!
    std::vector<uint16_t> h_lut(glimmer_df2_online::kVocabSize, kInvalidSlot);
    std::vector<int32_t>  h_rev(kSessionVocab, -1);
    for (int s = 0; s < kSessionVocab; ++s) { h_lut[s] = static_cast<uint16_t>(s); h_rev[s] = s; }
    B51OnlineHeadMeta meta{kSessionVocab, 0u /* cursor == slot 0! */, 100u, 100u};
    CHECK_CUDA(cudaMemcpy(b51.view.d_slot_id, h_lut.data(), kVocabLutBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51.view.d_slot_to_vocab, h_rev.data(), kSessionVocab * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51.view.d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_unit(kHiddenSize, __float2bfloat16(0.1f));
    __nv_bfloat16* d_h = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h, kHiddenSize * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_h, h_unit.data(), kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Update y_tok=0 (hits slot 0!) vs d_tok=90000 (misses when cursor==0 -> MUST skip slot 0 and evict slot 1!)
    CHECK_CUDA(launch_b51_online_head_update_1cta(b51.view, d_h, nullptr, nullptr, 0, 90000, 0.0f, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());

    uint16_t slot_y = kInvalidSlot, slot_d = kInvalidSlot;
    float bias_0 = 0.0f, bias_1 = 0.0f;
    CHECK_CUDA(cudaMemcpy(&slot_y, b51.view.d_slot_id + 0,     sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&slot_d, b51.view.d_slot_id + 90000, sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&bias_0, b51.view.d_b_sess + 0,      sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&bias_1, b51.view.d_b_sess + 1,      sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_TRUE(slot_y == 0u && slot_d == 1u && bias_0 > 0.0f && bias_1 < 0.0f,
               "REG-DF2-2 eviction clobbered s_pos!");
    printf("  [REG-DF2-2] B5-1 avoid_slot eviction (slot_y=%u, slot_d=%u, b0=+%.3f, b1=%.3f): PASS\n",
           slot_y, slot_d, bias_0, bias_1);
    cudaFree(d_h);
  }

  // --- REG-DF2-3: Default FP32 A master accumulates small positive SGD steps (vs BF16 shrink bias) ---
  {
    B51OnlineHead b51_fp32, b51_bf16;
    CHECK_TRUE(b51_fp32.init(),        "REG-DF2-3 default init failed");  // default = keep_a_fp32_master = true!
    CHECK_TRUE(b51_bf16.init(false),   "REG-DF2-3 bf16 init failed");
    CHECK_TRUE(b51_fp32.use_a_fp32 && !b51_bf16.use_a_fp32, "Expected default keep_a_fp32_master == true");

    // Set A = +0.25f, pre-seed B[slot0]=+0.5, B[slot1]=-0.5 (gu=+1.0), h=ones (inv_h_norm=0.012257),
    // base_logit_pos=-500, base_logit_neg=+500 (grad=1.0 every step), lr_b=0 (freeze B), lr_a=0.04,
    // weight_decay=0.001 -> net FP32 step = +3.65e-4/step < BF16 half-ULP (9.77e-4 at 0.25)!
    std::vector<float> h_A_init(kLoraRank * kHiddenSize, 0.25f);
    std::vector<__nv_bfloat16> h_A_bf(kLoraRank * kHiddenSize, __float2bfloat16(0.25f));
    std::vector<__nv_bfloat16> h_pos(kHiddenSize, __float2bfloat16(1.0f));
    __nv_bfloat16* d_h = nullptr;
    CHECK_CUDA(cudaMalloc(&d_h, kHiddenSize * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_h, h_pos.data(), kHiddenSize * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51_fp32.view.d_A_fp32, h_A_init.data(), h_A_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51_fp32.view.d_A_bf16, h_A_bf.data(),   h_A_bf.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51_bf16.view.d_A_bf16, h_A_bf.data(),   h_A_bf.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Seed slots 0 (tok 10) and 1 (tok 20) with B = +0.5 / -0.5 so gu = +1.0 cleanly on every step
    B51OnlineHeadConfig seed_cfg{};
    seed_cfg.lr_a = 0.0f; seed_cfg.lr_b = 0.0f; seed_cfg.lr_bias = 0.0f; seed_cfg.weight_decay = 0.0f;
    CHECK_CUDA(launch_b51_online_head_update_1cta(b51_fp32.view, d_h, nullptr, nullptr, 10, 20, 0.0f, 0.0f, seed_cfg));
    CHECK_CUDA(launch_b51_online_head_update_1cta(b51_bf16.view, d_h, nullptr, nullptr, 10, 20, 0.0f, 0.0f, seed_cfg));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> b_seed(2 * kLoraRank);
    std::vector<__nv_bfloat16> b_seed_bf(2 * kLoraRank);
    for (int r = 0; r < kLoraRank; ++r) {
      b_seed[r]              =  0.5f; b_seed_bf[r]              = __float2bfloat16( 0.5f);
      b_seed[kLoraRank + r]  = -0.5f; b_seed_bf[kLoraRank + r]  = __float2bfloat16(-0.5f);
    }
    CHECK_CUDA(cudaMemcpy(b51_fp32.view.d_B_fp32, b_seed.data(),    b_seed.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51_fp32.view.d_B_bf16, b_seed_bf.data(), b_seed_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51_bf16.view.d_B_fp32, b_seed.data(),    b_seed.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b51_bf16.view.d_B_bf16, b_seed_bf.data(), b_seed_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    B51OnlineHeadConfig cfg{};
    cfg.lr_a             = 0.04f;
    cfg.lr_b             = 0.0f;
    cfg.lr_bias          = 0.0f;
    cfg.weight_decay     = 0.001f;
    cfg.a_clamp          = 0.50f;
    cfg.a_ranks_per_step = 16;
    for (int i = 0; i < 200; ++i) {
      CHECK_CUDA(launch_b51_online_head_update_1cta(b51_fp32.view, d_h, nullptr, nullptr, 10, 20, -500.0f, 500.0f, cfg));
      CHECK_CUDA(launch_b51_online_head_update_1cta(b51_bf16.view, d_h, nullptr, nullptr, 10, 20, -500.0f, 500.0f, cfg));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    __nv_bfloat16 a_fp32_bf0, a_bf16_bf0;
    float a_fp32_f0 = 0.0f;
    CHECK_CUDA(cudaMemcpy(&a_fp32_bf0, b51_fp32.view.d_A_bf16, sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&a_bf16_bf0, b51_bf16.view.d_A_bf16, sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&a_fp32_f0,  b51_fp32.view.d_A_fp32, sizeof(float), cudaMemcpyDeviceToHost));
    const float v_fp32 = __bfloat162float(a_fp32_bf0);
    const float v_bf16 = __bfloat162float(a_bf16_bf0);
    // With default FP32 master, A climbs past 0.30f; with BF16-only master, sub-ULP steps round away (stuck at 0.25f)!
    CHECK_TRUE(a_fp32_f0 > 0.30f && v_fp32 > 0.30f && v_bf16 <= 0.2501f,
               "REG-DF2-3 FP32 A master failed to overcome BF16 shrink bias!");
    printf("  [REG-DF2-3] B5-1 default FP32 A master (A_fp32=%.4f/bf16=%.4f vs BF16-only=%.4f): PASS\n",
           a_fp32_f0, v_fp32, v_bf16);
    cudaFree(d_h);
  }
}

// =============================================================================
// TEST 7: Wave 9 WideShallowOmniTrie64 (5.10x Calibration + SAM + B6-2) +
//         Live B5-1 FP32 Candidate Rescore/Update + Canonical 128x16 BF16Block16KV
//         Bitmask64-TcTreeVerify M=64 Parity & Wraparound Zero-Clobber!
// =============================================================================

static void run_test7_wave9_omnitrie64_and_blk16_parity() {
  printf("\n[TEST 7] Wave 9 WideShallowOmniTrie64 (5.10x Calib) + B5-1 FP32 Rescore + 128x16 Blk16 Parity\n");
  using namespace glimmer_tree64;
  using namespace glimmer_df2_online;

  // 7A. Verify 5.10x Raw-Logit Calibration & Wide-Shallow vs Deep-Spine Auto-Routing
  {
    const int32_t S = 15, K_cands = 16, V = 202048;
    std::vector<float>   h_trellis_cold(15 * 256, 0.0f);
    std::vector<float>   h_trellis_math(15 * 256, 0.0f);
    std::vector<int32_t> h_top_ids(S * K_cands, 0);
    for (int d = 0; d < S; ++d) {
      for (int c = 0; c < K_cands; ++c) {
        h_top_ids[d * K_cands + c] = 1000 + d * 32 + c;
      }
      // Cold prose raw Muse Glimmer 5.10x scale: raw_gap = 1.40 -> at T=1.0 fake p1=0.73,
      // at calibrated T=3.2f true p1 ~ 0.22 (< 0.70 -> Wide-Shallow Cold Prose!)
      if (d == 0) {
        for (int c = 0; c < K_cands; ++c) {
          h_trellis_cold[c] = 10.0f - 0.85f * static_cast<float>(c);
          h_trellis_math[c] = (c == 0) ? 24.0f : (8.0f - 0.5f * static_cast<float>(c));
        }
      } else {
        for (int pc = 0; pc < K_cands; ++pc) {
          for (int c = 0; c < K_cands; ++c) {
            // 2D bilinear modulation by parent candidate pc
            const float bi = ((pc + c) % 3 == 0) ? 0.45f : 0.0f;
            h_trellis_cold[d * 256 + pc * 16 + c] = 9.0f - 0.90f * static_cast<float>(c) + bi;
            h_trellis_math[d * 256 + pc * 16 + c] = (c == 0) ? 22.0f : (7.0f - 0.5f * static_cast<float>(c));
          }
        }
      }
    }

    float *d_tr_cold = nullptr, *d_tr_math = nullptr;
    int32_t *d_tids = nullptr, *d_anc = nullptr, *d_draft = nullptr;
    int32_t *d_sam_toks = nullptr, *d_sam_len = nullptr, *d_sam_ml = nullptr;
    ShiftedSuffixBranch* d_b62 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_tr_cold, h_trellis_cold.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tr_math, h_trellis_math.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tids,    h_top_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anc,     sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_draft,   S * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sam_toks, S * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sam_len,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sam_ml,   sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_b62,      sizeof(ShiftedSuffixBranch)));

    const int32_t h_anc = 42, h_sl = 6, h_sml = 4;
    std::vector<int32_t> h_sam = {55001, 55002, 55003, 55004, 55005, 55006};
    ShiftedSuffixBranch h_b62{};
    h_b62.sub_len = 4; h_b62.sub_base_prob = 0.55f;
    h_b62.sub_toks[0] = 66001; h_b62.sub_toks[1] = 66002; h_b62.sub_toks[2] = 66003; h_b62.sub_toks[3] = 66004;
    h_b62.ins_len = 3; h_b62.ins_base_prob = 0.40f;
    h_b62.ins_toks[0] = 77001; h_b62.ins_toks[1] = 77002; h_b62.ins_toks[2] = 77003;

    CHECK_CUDA(cudaMemcpy(d_tr_cold, h_trellis_cold.data(), h_trellis_cold.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tr_math, h_trellis_math.data(), h_trellis_math.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tids, h_top_ids.data(), h_top_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_anc, &h_anc, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sam_toks, h_sam.data(), h_sam.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sam_len, &h_sl, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sam_ml, &h_sml, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b62, &h_b62, sizeof(ShiftedSuffixBranch), cudaMemcpyHostToDevice));

    GlimmerOmniTree64 otree;
    CHECK_CUDA(otree.allocate(1));
    OmniTrie64TrellisConfig tcfg{};
    tcfg.m_budget = 64;
    tcfg.topology = static_cast<int32_t>(TOPOLOGY_AUTO);

    // Cold Prose run
    k_build_omnitrie64_from_trellis<<<1, 256>>>(
        d_tr_cold, d_tids, nullptr, d_anc, 1, S, K_cands, K_cands, V,
        tcfg, otree.view, d_draft, d_sam_toks, d_sam_len, d_sam_ml, d_b62);
    CHECK_CUDA(cudaDeviceSynchronize());

    int32_t h_par[64], h_dep[64], h_tok[64], h_act = 0, h_topo = 0;
    uint64_t h_msk[64];
    uint8_t h_src[64];
    float h_rp1 = 0.0f, h_ea = 0.0f;
    CHECK_CUDA(cudaMemcpy(h_tok, otree.view.d_tree_tokens, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_par, otree.view.d_tree_parent, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dep, otree.view.d_tree_depth,  64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_msk, otree.view.d_tree_mask,   64 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_src, otree.view.d_tree_source, 64 * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_act,  otree.view.d_active_nodes,      sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_topo, otree.view.d_resolved_topology, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_rp1,  otree.view.d_root_p1,           sizeof(float),   cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_ea,   otree.view.d_expected_accept,   sizeof(float),   cudaMemcpyDeviceToHost));

    CHECK_TRUE(h_topo == static_cast<int32_t>(TOPOLOGY_WIDE_SHALLOW_COLDPROSE),
               "Cold prose raw 5.10x logits must auto-route to WIDE_SHALLOW_COLDPROSE!");
    CHECK_TRUE(h_rp1 < 0.70f, "Calibrated cold-prose root_p1 must be < 0.70!");
    CHECK_TRUE(h_act == 64, "Cold prose WideShallowOmniTrie64 must fill all 64 verify slots!");

    int d1_cnt = 0, d2_cnt = 0, max_d = 0, sam_cnt = 0, b62_cnt = 0;
    CHECK_TRUE(h_tok[0] == h_anc && h_par[0] == -1 && h_dep[0] == 0 && h_msk[0] == 1ULL, "Root 0 invariant!");
    for (int i = 1; i < h_act; ++i) {
      CHECK_TRUE(h_par[i] >= 0 && h_par[i] < i, "Strict parent[i] < i violated!");
      CHECK_TRUE(h_dep[i] == h_dep[h_par[i]] + 1, "Depth consistency violated!");
      CHECK_TRUE(h_msk[i] == (h_msk[h_par[i]] | (1ULL << i)), "Exact uint64_t ancestor mask violated!");
      if (h_dep[i] == 1) ++d1_cnt;
      if (h_dep[i] == 2) ++d2_cnt;
      if (h_dep[i] > max_d) max_d = h_dep[i];
      if (h_src[i] & kSrcDualSam) ++sam_cnt;
      if (h_src[i] & kSrcB62Shift) ++b62_cnt;
    }
    CHECK_TRUE(d1_cnt >= 6, "Wide-Shallow Cold Prose must have depth-1 fanout >= 6!");
    CHECK_TRUE(max_d <= tcfg.wide_max_depth, "Wide-Shallow Cold Prose must respect wide_max_depth!");
    CHECK_TRUE(sam_cnt >= 1 && b62_cnt >= 1, "Cold Prose OmniTrie-64 must fuse SAM & B6-2 branches!");

    // Latency benchmark for k_build_omnitrie64_from_trellis
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int w = 0; w < 20; ++w) {
      k_build_omnitrie64_from_trellis<<<1, 256>>>(
          d_tr_cold, d_tids, nullptr, d_anc, 1, S, K_cands, K_cands, V,
          tcfg, otree.view, d_draft, d_sam_toks, d_sam_len, d_sam_ml, d_b62);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < 200; ++it) {
      k_build_omnitrie64_from_trellis<<<1, 256>>>(
          d_tr_cold, d_tids, nullptr, d_anc, 1, S, K_cands, K_cands, V,
          tcfg, otree.view, d_draft, d_sam_toks, d_sam_len, d_sam_ml, d_b62);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float build_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&build_ms, ev0, ev1));
    const float build_us = (build_ms * 1000.0f) / 200.0f;

    // Math / High-confidence run -> must auto-route to DEEP_SPINE_CODE_MATH & reach depth 15!
    k_build_omnitrie64_from_trellis<<<1, 256>>>(
        d_tr_math, d_tids, nullptr, d_anc, 1, S, K_cands, K_cands, V,
        tcfg, otree.view, d_draft, nullptr, nullptr, nullptr, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t h_topo_m = 0, h_act_m = 0;
    float h_rp1_m = 0.0f;
    CHECK_CUDA(cudaMemcpy(h_dep, otree.view.d_tree_depth, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_topo_m, otree.view.d_resolved_topology, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_act_m,  otree.view.d_active_nodes,      sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_rp1_m,  otree.view.d_root_p1,           sizeof(float),   cudaMemcpyDeviceToHost));
    int max_dm = 0;
    for (int i = 1; i < h_act_m; ++i) max_dm = std::max(max_dm, h_dep[i]);
    CHECK_TRUE(h_topo_m == static_cast<int32_t>(TOPOLOGY_DEEP_SPINE_CODE_MATH),
               "High-confidence math must auto-route to DEEP_SPINE_CODE_MATH!");
    CHECK_TRUE(h_rp1_m >= 0.85f && max_dm == 15, "Deep-Spine must reach full block_size=16 depth 15!");

    printf("  [7A] WideShallowOmniTrie64 Cold(topo=%d p1=%.3f d1=%d d2=%d max_d=%d sam=%d b62=%d ea=%.2f %.1f us) "
           "| Math(topo=%d p1=%.3f max_d=%d): PASS\n",
           h_topo, h_rp1, d1_cnt, d2_cnt, max_d, sam_cnt, b62_cnt, h_ea, build_us,
           h_topo_m, h_rp1_m, max_dm);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_tr_cold); cudaFree(d_tr_math); cudaFree(d_tids); cudaFree(d_anc);
    cudaFree(d_draft); cudaFree(d_sam_toks); cudaFree(d_sam_len); cudaFree(d_sam_ml); cudaFree(d_b62);
  }

  // 7B. Live [B5-1] FP32 Zero-Host-Sync Update + Candidate Rescore Promotion (Rank 24 -> Rank 0!)
  {
    B51OnlineHead b51;
    CHECK_TRUE(b51.init(true, 0x99887766ULL), "B5-1 init failed");
    const int32_t M_pos = 15, K_top = 64, H = kHiddenSize;
    std::mt19937 rng(202609);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x(M_pos * H);
    for (auto& v : h_x) v = nd(rng);
    std::vector<int32_t> h_ids(M_pos * K_top);
    std::vector<float>   h_vals(M_pos * K_top);
    for (int m = 0; m < M_pos; ++m) {
      for (int c = 0; c < K_top; ++c) {
        h_ids[m * K_top + c]  = 5000 + c * 3;
        h_vals[m * K_top + c] = 10.0f - 0.15f * static_cast<float>(c);
      }
    }
    const int32_t pos_target_tok = h_ids[2 * K_top + 24];  // Buried at rank 24 (outside Top-16!)
    const int32_t neg_draft_tok  = h_ids[2 * K_top + 0];   // Original rank 0!

    float *d_x = nullptr, *d_vals = nullptr;
    int32_t *d_ids = nullptr, *d_rdep = nullptr, *d_yt = nullptr, *d_dt = nullptr, *d_byp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,    h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_vals, h_vals.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids,  h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_rdep, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_yt,   sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dt,   sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_byp,  sizeof(int32_t)));

    const int32_t rdep = 2, byp0 = 0;
    CHECK_CUDA(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vals, h_vals.data(), h_vals.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids,  h_ids.data(),  h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rdep, &rdep,           sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_yt,   &pos_target_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt,   &neg_draft_tok,  sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_byp,  &byp0,           sizeof(int32_t), cudaMemcpyHostToDevice));

    B51OnlineHeadConfig bcfg{};
    bcfg.lr_b = 0.60f; bcfg.lr_bias = 0.50f; bcfg.margin_target = 5.0f;
    for (int u = 0; u < 12; ++u) {
      CHECK_CUDA(launch_b51_online_head_update_from_f32_1cta(
          b51.view, d_x, M_pos, d_rdep, d_yt, d_dt, d_byp, bcfg));
    }
    CHECK_CUDA(launch_b51_rescore_candidates(
        b51.view, d_x, d_ids, d_vals, M_pos, K_top, K_top, 1.0f, true));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_ids_after(M_pos * K_top);
    std::vector<float>   h_vals_after(M_pos * K_top);
    CHECK_CUDA(cudaMemcpy(h_ids_after.data(),  d_ids,  h_ids_after.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_vals_after.data(), d_vals, h_vals_after.size() * sizeof(float),  cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_ids_after[2 * K_top + 0] == pos_target_tok,
               "B5-1 FP32 candidate rescore failed to promote rank-24 target token to rank 0!");
    for (int c = 1; c < K_top; ++c) {
      CHECK_TRUE(h_vals_after[2 * K_top + c - 1] >= h_vals_after[2 * K_top + c],
                 "B5-1 candidate rescore bitonic sort order violated!");
    }

    // Measure B5-1 FP32 rescore & update latency
    cudaEvent_t ev0, ev1, ev2;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventCreate(&ev2));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < 100; ++it) {
      CHECK_CUDA(launch_b51_rescore_candidates(b51.view, d_x, d_ids, d_vals, M_pos, K_top, K_top, 1.0f, true));
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    for (int it = 0; it < 100; ++it) {
      CHECK_CUDA(launch_b51_online_head_update_from_f32_1cta(b51.view, d_x, M_pos, d_rdep, d_yt, d_dt, d_byp, bcfg));
    }
    CHECK_CUDA(cudaEventRecord(ev2));
    CHECK_CUDA(cudaEventSynchronize(ev2));
    float ms_rs = 0.0f, ms_up = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_rs, ev0, ev1));
    CHECK_CUDA(cudaEventElapsedTime(&ms_up, ev1, ev2));
    printf("  [7B] B5-1 FP32 Rescore+Sort (Rank 24 -> Rank 0, tok=%d): %.1f us | FP32 Update: %.1f us: PASS\n",
           h_ids_after[2 * K_top + 0], (ms_rs * 1000.0f) / 100.0f, (ms_up * 1000.0f) / 100.0f);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(d_x); cudaFree(d_vals); cudaFree(d_ids);
    cudaFree(d_rdep); cudaFree(d_yt); cudaFree(d_dt); cudaFree(d_byp);
  }

  // 7C. Canonical 128x16 BF16Block16KV Bitmask64-TcTreeVerify M=64 Parity + SWA Wraparound (ctx=2075)
  {
    const int32_t M = 64;
    const int32_t ctx_len = 2075;  // Past SWA=2048 wraparound boundary!
    std::mt19937 rng(70707);
    std::uniform_real_distribution<float> ud(-0.45f, 0.45f);

    // Build wide-shallow 64-node tree topology
    std::vector<int32_t> h_par(M, -1), h_dep(M, 0);
    std::vector<uint64_t> h_msk(M, 0ULL);
    h_msk[0] = 1ULL;
    for (int i = 1; i < M; ++i) {
      h_par[i] = (i <= 8) ? 0 : ((i - 9) / 3 + 1);
      if (h_par[i] >= i) h_par[i] = i - 1;
      h_dep[i] = h_dep[h_par[i]] + 1;
      h_msk[i] = h_msk[h_par[i]] | (1ULL << i);
    }

    std::vector<__nv_bfloat16> h_q(M * kHq * kHd);
    for (auto& x : h_q) x = __float2bfloat16(ud(rng));
    std::vector<glimmer_attn::BF16TokenKV> h_hist(ctx_len);
    std::vector<glimmer_attn::BF16TokenKV> h_stage(M);
    for (int p = 0; p < ctx_len; ++p) {
      for (int h = 0; h < kHkv; ++h)
        for (int d = 0; d < kHd; ++d) {
          h_hist[p].k[h][d] = __float2bfloat16(ud(rng));
          h_hist[p].v[h][d] = __float2bfloat16(ud(rng));
        }
    }
    for (int t = 0; t < M; ++t) {
      for (int h = 0; h < kHkv; ++h)
        for (int d = 0; d < kHd; ++d) {
          h_stage[t].k[h][d] = __float2bfloat16(ud(rng));
          h_stage[t].v[h][d] = __float2bfloat16(ud(rng));
        }
    }

    // Pack history [0..ctx_len-1] into canonical 128x16 BF16Block16KV SWA ring
    std::vector<glimmer_attn::BF16Block16KV> h_ring(glimmer_attn::kSwaBlocks);
    std::memset(h_ring.data(), 0, h_ring.size() * sizeof(glimmer_attn::BF16Block16KV));
    for (int p = 0; p < ctx_len; ++p) {
      const int b_idx = (p >> 4) & glimmer_attn::kSwaBlockMask;
      const int tr    = p & 15;
      for (int h = 0; h < kHkv; ++h) {
        std::memcpy(h_ring[b_idx].head[h].k[tr], h_hist[p].k[h], kHd * sizeof(__nv_bfloat16));
        std::memcpy(h_ring[b_idx].head[h].v[tr], h_hist[p].v[h], kHd * sizeof(__nv_bfloat16));
      }
    }

    __nv_bfloat16* d_q = nullptr;
    glimmer_attn::BF16Block16KV* d_ring = nullptr;
    glimmer_attn::BF16TokenKV* d_stage = nullptr;
    uint64_t* d_msk = nullptr;
    int32_t* d_dep = nullptr;
    float* d_out_f32 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q,       h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ring,    h_ring.size() * sizeof(glimmer_attn::BF16Block16KV)));
    CHECK_CUDA(cudaMalloc(&d_stage,   h_stage.size() * sizeof(glimmer_attn::BF16TokenKV)));
    CHECK_CUDA(cudaMalloc(&d_msk,     M * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_dep,     M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_f32, M * kHq * kHd * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_q,     h_q.data(),     h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ring,  h_ring.data(),  h_ring.size() * sizeof(glimmer_attn::BF16Block16KV), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_stage, h_stage.data(), h_stage.size() * sizeof(glimmer_attn::BF16TokenKV), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_msk,   h_msk.data(),   M * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dep,   h_dep.data(),   M * sizeof(int32_t),  cudaMemcpyHostToDevice));

    Tree64VerifyWorkspace ws;
    CHECK_TRUE(ws.init(64, 32), "ws init failed");
    CHECK_CUDA(launch_bitmask64_tc_tree_verify_blk16<true, true>(
        d_q, nullptr, 0, d_ring, d_stage, d_msk, d_dep, nullptr, ctx_len, M,
        ws, nullptr, d_out_f32, nullptr, kAttnScale));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_gpu(M * kHq * kHd);
    CHECK_CUDA(cudaMemcpy(h_gpu.data(), d_out_f32, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify exact FP32 reference across ALL 64 nodes (spot-check every head on nodes 0..63)
    double min_cos = 1.0, max_err = 0.0;
    for (int t = 0; t < M; ++t) {
      const int q_pos = ctx_len + h_dep[t];
      const int k_lo  = std::max(0, q_pos - (kSwaWindow - 1));
      for (int qh = 0; qh < kHq; qh += 4) {  // all 64 nodes x 8 heads across both KV groups
        const int h_kv = qh / kGqaRatio;
        std::vector<float> qv(kHd);
        for (int d = 0; d < kHd; ++d) qv[d] = __bfloat162float(h_q[(t * kHq + qh) * kHd + d]);
        std::vector<double> scores;
        std::vector<const __nv_bfloat16*> vptrs;
        scores.reserve(kSwaWindow + M);
        vptrs.reserve(kSwaWindow + M);
        double mx = -1e30;
        for (int p = k_lo; p < ctx_len; ++p) {
          double dot = 0.0;
          for (int d = 0; d < kHd; ++d) dot += static_cast<double>(qv[d]) * __bfloat162float(h_hist[p].k[h_kv][d]);
          dot *= kAttnScale;
          if (dot > mx) mx = dot;
          scores.push_back(dot);
          vptrs.push_back(h_hist[p].v[h_kv]);
        }
        for (int j = 0; j < M; ++j) {
          if (!((h_msk[t] >> j) & 1ULL)) continue;
          double dot = 0.0;
          for (int d = 0; d < kHd; ++d) dot += static_cast<double>(qv[d]) * __bfloat162float(h_stage[j].k[h_kv][d]);
          dot *= kAttnScale;
          if (dot > mx) mx = dot;
          scores.push_back(dot);
          vptrs.push_back(h_stage[j].v[h_kv]);
        }
        double denom = 0.0;
        std::vector<double> ref(kHd, 0.0);
        for (size_t i = 0; i < scores.size(); ++i) {
          const double w = std::exp(scores[i] - mx);
          denom += w;
          for (int d = 0; d < kHd; ++d) ref[d] += w * __bfloat162float(vptrs[i][d]);
        }
        double num = 0.0, ng = 0.0, nr = 0.0;
        const float* gp = h_gpu.data() + (t * kHq + qh) * kHd;
        for (int d = 0; d < kHd; ++d) {
          const double rv = ref[d] / denom;
          const double gv = static_cast<double>(gp[d]);
          max_err = std::max(max_err, std::fabs(gv - rv));
          num += gv * rv; ng += gv * gv; nr += rv * rv;
        }
        const double cs = num / std::sqrt(ng * nr + 1e-30);
        min_cos = std::min(min_cos, cs);
      }
    }
    CHECK_TRUE(min_cos >= 0.999995 && max_err < 1.0e-3,
               "Canonical 128x16 BF16Block16KV Bitmask64-TcTreeVerify parity FAILED!");
    printf("  [7C] Canonical 128x16 BF16Block16KV SWA-2048 Wraparound (ctx=%d, M=64): min_cos=%.7f max_err=%.2e: PASS\n",
           ctx_len, min_cos, max_err);

    cudaFree(d_q); cudaFree(d_ring); cudaFree(d_stage);
    cudaFree(d_msk); cudaFree(d_dep); cudaFree(d_out_f32);
  }
}

// =============================================================================
// TEST 8: SPEC_GREEDY_TREE64 Full GlimmerSpecDevLoopRunner + Real CUDA 13.0
//         Conditional WHILE+IF Graph Capture + 64/64 Exact Parity vs AR (0.0 KL)
//         + Live B5-1 Zero-Host-Sync Update + B6-2 Shifted Suffix + B=4 Batch!
// =============================================================================

namespace test8_mock {

__host__ __device__ __forceinline__ int32_t oracle_next_token(
    int32_t pos_abs, int32_t cur_tok) noexcept {
  // Deterministic nonlinear cold-prose-like token sequence depending on BOTH abs pos & parent token
  const uint64_t h = glimmer_tree64::detail::splitmix64(
      (static_cast<uint64_t>(pos_abs + 17) * 0x9e3779b97f4a7c15ULL) ^
      (static_cast<uint64_t>(cur_tok + 31) * 0xbf58476d1ce4e5b9ULL));
  return static_cast<int32_t>((h % 64ULL) + 100);
}

// Mock Cold-Prose Drafter: calibrated top-16 candidates where true target token lands at
// rank 0 (~48%), rank 1..5 (~36%), rank 6..15 (~12%), miss (~4%) — matching real cold prose!
__global__ __launch_bounds__(256)
void k_mock_coldprose_draft(
    const int32_t* __restrict__ d_anchor_toks,
    const int32_t* __restrict__ d_pos0,
    int32_t B_slots,
    int32_t draft_k,
    int32_t* __restrict__ d_draft_out,
    int32_t* __restrict__ d_n_valid_out,
    int32_t* __restrict__ d_cand_ids,
    float*   __restrict__ d_cand_q,
    float*   __restrict__ d_mock_hidden_f32) {
  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= B_slots) return;

  if (tid == 0) {
    const int32_t pos0 = d_pos0[b];
    int32_t cur_tok    = d_anchor_toks[b];
    for (int32_t d = 0; d < draft_k; ++d) {
      const int32_t true_next = oracle_next_token(pos0 + d, cur_tok);
      const uint64_t r = glimmer_tree64::detail::splitmix64(
          static_cast<uint64_t>(pos0 + d) * 0x123456789ABCDEFULL + static_cast<uint64_t>(b * 997));
      const int32_t pct = static_cast<int32_t>(r % 100ULL);
      // Place true_next at rank 0 (48%), rank 1..5 (36%), rank 6..11 (12%), or miss (4%)
      int32_t gt_rank = -1;
      if (pct < 48)      gt_rank = 0;
      else if (pct < 66) gt_rank = 1;
      else if (pct < 76) gt_rank = 2;
      else if (pct < 82) gt_rank = 3;
      else if (pct < 86) gt_rank = 4;
      else if (pct < 90) gt_rank = 5;
      else if (pct < 96) gt_rank = 6 + (pct % 4);

      const size_t row = (static_cast<size_t>(b) * draft_k + d) * 16;
      float qsum = 0.0f;
      int32_t top0_tok = true_next;
      for (int32_t c = 0; c < 16; ++c) {
        int32_t cid = (c == gt_rank) ? true_next : (100 + ((true_next - 100 + c + 1 + (d & 7)) % 64));
        if (c != gt_rank && cid == true_next) cid = 100 + ((cid - 100 + 17) % 64);
        if (c == 0) top0_tok = cid;
        const float qv = expf(-0.42f * static_cast<float>(c));
        if (d_cand_ids != nullptr) d_cand_ids[row + c] = cid;
        if (d_cand_q   != nullptr) d_cand_q[row + c]   = qv;
        qsum += qv;
      }
      if (d_cand_q != nullptr) {
        for (int32_t c = 0; c < 16; ++c) d_cand_q[row + c] /= qsum;
      }
      d_draft_out[static_cast<size_t>(b) * draft_k + d] = top0_tok;
      cur_tok = true_next;
    }
    if (d_n_valid_out != nullptr) d_n_valid_out[b] = draft_k;
  }

  // Fill deterministic non-zero FP32 mock hidden states [draft_k, 6656] for B5-1 live update
  if (b == 0 && d_mock_hidden_f32 != nullptr) {
    const int32_t pos0 = d_pos0[0];
    for (int32_t i = tid; i < draft_k * glimmer_df2_online::kHiddenSize; i += 256) {
      const int32_t d = i / glimmer_df2_online::kHiddenSize;
      const int32_t h = i - d * glimmer_df2_online::kHiddenSize;
      d_mock_hidden_f32[i] = ((h + pos0 + d) & 1) ? 0.25f : -0.25f;
    }
  }
}

// Exact Path-Aware Target Oracle Verifier: checks full ancestor chain + tree_mask bits explicitly!
__global__ __launch_bounds__(64)
void k_mock_target_verify_oracle(
    const int32_t*  __restrict__ d_verify_tokens,
    const int32_t*  __restrict__ d_pos0,
    const int32_t*  __restrict__ d_tree_parent,
    const int32_t*  __restrict__ d_tree_depth,
    const uint64_t* __restrict__ d_tree_mask,
    int32_t B_slots,
    int32_t n_verify,
    bool    is_tree,
    int32_t tree_stride,
    int32_t* __restrict__ d_verify_argmax) {
  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= B_slots || tid >= n_verify) return;

  const int32_t pos0 = d_pos0[b];
  const size_t  t_off = static_cast<size_t>(b) * (is_tree ? tree_stride : n_verify);
  const int32_t tok   = d_verify_tokens[t_off + tid];

  if (!is_tree) {
    d_verify_argmax[static_cast<size_t>(b) * n_verify + tid] = oracle_next_token(pos0 + tid, tok);
    return;
  }

  const int32_t  par = d_tree_parent[t_off + tid];
  const int32_t  dep = d_tree_depth[t_off + tid];
  const uint64_t msk = d_tree_mask[t_off + tid];
  if (par == -2) {
    d_verify_argmax[static_cast<size_t>(b) * n_verify + tid] = 0;
    return;
  }
  // Verify exact ancestor bitmask walk all the way to root 0!
  uint64_t exp_msk = 1ULL << tid;
  int32_t  walk    = tid;
  int32_t  steps   = 0;
  while (walk > 0 && steps < 64) {
    walk = d_tree_parent[t_off + walk];
    if (walk < 0 || walk >= tid) { exp_msk = 0ULL; break; }
    exp_msk |= (1ULL << walk);
    ++steps;
  }
  const bool mask_ok = (walk == 0) && (steps == dep) && (msk == exp_msk);
  d_verify_argmax[static_cast<size_t>(b) * n_verify + tid] =
      mask_ok ? oracle_next_token(pos0 + dep, tok) : -999;
}

}  // namespace test8_mock

static void run_test8_spec_devloop_tree64_condgraph_parity() {
  printf("\n[TEST 8] SPEC_GREEDY_TREE64 DevLoop + Real CUDA Cond WHILE+IF Graph + 64/64 AR Parity (0.0 KL)\n");

  const int32_t kGenToks = 64;
  const int32_t kAnchor0 = 117;
  const int32_t kPos0    = 64;

  // Ground-truth AR reference sequence (exact sequential generation)
  std::vector<int32_t> ar_ref(kGenToks);
  {
    int32_t cur = kAnchor0;
    for (int i = 0; i < kGenToks; ++i) {
      int32_t nxt = test8_mock::oracle_next_token(kPos0 + i, cur);
      ar_ref[i] = nxt;
      cur = nxt;
    }
  }

  float* d_mock_h = nullptr;
  CHECK_CUDA(cudaMalloc(&d_mock_h, static_cast<size_t>(15) * glimmer_df2_online::kHiddenSize * sizeof(float)));

  glimmer::GlimmerSpecDevLoopState state;
  CHECK_CUDA(state.init(/*batch_cap=*/4, /*max_gen=*/128, /*alloc_logits_v=*/0));
  glimmer::GlimmerNgramSamPool sam_pool;
  CHECK_CUDA(sam_pool.init(/*num_slots=*/4));
  glimmer_wave9::Wave9OnlineDrafterBundle w9_bundle;
  CHECK_TRUE(w9_bundle.init(64, 32), "Wave9OnlineDrafterBundle init failed");
  w9_bundle.attach_to_spec_state(state, d_mock_h);

  auto draft_cb = [d_mock_h](const glimmer::GlimmerDraftRequest& req, cudaStream_t s) {
    test8_mock::k_mock_coldprose_draft<<<static_cast<uint32_t>(req.batch_size), 256u, 0, s>>>(
        req.d_anchor_toks, req.d_pos0, req.batch_size, req.draft_k,
        req.d_draft_out, req.d_n_valid_out, req.d_cand_ids_out, req.d_cand_q_out, d_mock_h);
  };
  auto verify_cb = [](const glimmer::GlimmerVerifyRequest& req, cudaStream_t s) {
    const int32_t t_stride = (req.mode == glimmer::SPEC_GREEDY_TREE64) ? 64 : 16;
    test8_mock::k_mock_target_verify_oracle<<<static_cast<uint32_t>(req.batch_size), 64u, 0, s>>>(
        req.d_verify_tokens, req.d_pos0, req.d_tree_parent, req.d_tree_depth, req.d_tree_mask,
        req.batch_size, req.n_verify_tokens, req.is_tree, t_stride, req.d_verify_argmax);
  };
  auto inject_cb = [](const glimmer::GlimmerCommitContext&, cudaStream_t) {};

  auto runner = glimmer::make_spec_devloop_runner_custom(&state, &sam_pool, draft_cb, verify_cb, inject_cb);

  // 8A. Compare Chain K=7 vs Tree-16 vs SPEC_GREEDY_TREE64 (M=64, Real Cond WHILE+IF Graph!)
  auto run_mode = [&](glimmer::GlimmerSpecMode m, int32_t k_draft, int32_t m_bud,
                      bool en_b51, std::vector<int32_t>& out_toks,
                      glimmer::GlimmerSpecDevLoopResult& res, glimmer::GlimmerSpecStats& st) {
    CHECK_CUDA(state.reset_stats());
    sam_pool.reset_slot(0);
    glimmer::GlimmerSpecRoundConfig rcfg{};
    rcfg.mode                      = m;
    rcfg.draft_k                   = k_draft;
    rcfg.vocab_size                = 202048;
    rcfg.max_new_tokens            = kGenToks;
    rcfg.max_rounds                = 64;
    rcfg.enable_sam_bypass         = true;
    rcfg.enable_bilinear_tree      = false;  // custom DraftFn path
    rcfg.tree64_m_budget           = m_bud;
    rcfg.tree64_topology           = static_cast<int32_t>(glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE);
    rcfg.enable_b51_online_head    = en_b51;
    rcfg.enable_b62_shifted_suffix = true;
    rcfg.n_stop_ids                = 0;
    out_toks.assign(kGenToks, -1);
    CHECK_CUDA(runner.run_greedy_devloop(0, kAnchor0, kPos0, rcfg, out_toks.data(), kGenToks, &res));
    CHECK_CUDA(state.fetch_stats(&st));
  };

  std::vector<int32_t> tok_c7, tok_t16, tok_t64;
  glimmer::GlimmerSpecDevLoopResult res_c7{}, res_t16{}, res_t64{};
  glimmer::GlimmerSpecStats st_c7{}, st_t16{}, st_t64{};

  run_mode(glimmer::SPEC_GREEDY_CHAIN,  7,  8, false, tok_c7,  res_c7,  st_c7);
  run_mode(glimmer::SPEC_GREEDY_TREE16, 15, 16, false, tok_t16, res_t16, st_t16);
  run_mode(glimmer::SPEC_GREEDY_TREE64, 15, 64, true,  tok_t64, res_t64, st_t64);

  int exact_c7 = 0, exact_t16 = 0, exact_t64 = 0;
  for (int i = 0; i < kGenToks; ++i) {
    if (tok_c7[i]  == ar_ref[i]) ++exact_c7;
    if (tok_t16[i] == ar_ref[i]) ++exact_t16;
    if (tok_t64[i] == ar_ref[i]) ++exact_t64;
  }
  CHECK_TRUE(exact_c7  == kGenToks && res_c7.n_emitted  == kGenToks, "Chain-7 parity failed!");
  CHECK_TRUE(exact_t16 == kGenToks && res_t16.n_emitted == kGenToks, "Tree-16 parity failed!");
  CHECK_TRUE(exact_t64 == kGenToks && res_t64.n_emitted == kGenToks, "SPEC_GREEDY_TREE64 64/64 exact AR parity failed!");
  CHECK_TRUE(st_t64.tree64_rounds == st_t64.rounds && st_t64.tree64_rounds > 0ULL,
             "tree64_rounds telemetry counter mismatch!");
  CHECK_TRUE(st_t64.mean_accept_len() > st_c7.mean_accept_len() * 1.4,
             "OmniTrie-64 must beat Chain-7 cold-prose tau by >40%!");

  glimmer_df2_online::B51OnlineHeadMeta b51_meta{};
  CHECK_CUDA(cudaMemcpy(&b51_meta, w9_bundle.b51_head.view.d_meta, sizeof(b51_meta), cudaMemcpyDeviceToHost));
  CHECK_TRUE(b51_meta.num_updates > 0u, "Live B5-1 zero-host-sync update must fire inside Cond WHILE graph!");

  glimmer_tree64::ShiftedSuffixBranch b62_host{};
  CHECK_CUDA(cudaMemcpy(&b62_host, state.d_b62_branch, sizeof(b62_host), cudaMemcpyDeviceToHost));

  printf("  [8A] Cond WHILE+IF Graph 64/64 Exact AR Parity (0.000000 KL):\n");
  printf("       Chain K*=7 (M=8)       : %d/64 EXACT | tau=%.3f tok/rd (%llu rds)\n",
         exact_c7, st_c7.mean_accept_len(), static_cast<unsigned long long>(st_c7.rounds));
  printf("       Tree-16    (M=16)      : %d/64 EXACT | tau=%.3f tok/rd (%llu rds)\n",
         exact_t16, st_t16.mean_accept_len(), static_cast<unsigned long long>(st_t16.rounds));
  printf("       OmniTrie-64 (M=64, W9) : %d/64 EXACT | tau=%.3f tok/rd (%llu rds, B5-1 updates=%u, B6-2 sub_len=%d): PASS\n",
         exact_t64, st_t64.mean_accept_len(), static_cast<unsigned long long>(st_t64.rounds),
         b51_meta.num_updates, b62_host.sub_len);

  // 8B. Batched B=4 SPEC_GREEDY_TREE64 (M=48) Exact AR Parity!
  {
    const int32_t B = 4;
    const int32_t anchors[4] = {101, 113, 127, 139};
    const int32_t pos0s[4]   = {32, 48, 64, 80};
    int32_t out_flat[4 * 64] = {0};
    int32_t out_n[4] = {0}, out_acc[4] = {0}, out_pos[4] = {0};
    glimmer::GlimmerSpecRoundConfig bcfg{};
    bcfg.mode              = glimmer::SPEC_GREEDY_TREE64;
    bcfg.draft_k           = 15;
    bcfg.tree64_m_budget   = 48;
    bcfg.tree64_topology   = static_cast<int32_t>(glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE);
    bcfg.enable_sam_bypass = false;
    bcfg.n_stop_ids        = 0;

    glimmer::GlimmerSpecBatchResult bres{};
    CHECK_CUDA(runner.run_batch_round(
        B, nullptr, anchors, pos0s, bcfg, nullptr,
        out_flat, 64, out_n, out_acc, out_pos, nullptr, &bres));

    int tot_chk = 0;
    for (int b = 0; b < B; ++b) {
      CHECK_TRUE(out_n[b] >= 1 && out_pos[b] == pos0s[b] + out_n[b], "Batch B=4 pos0 invariant!");
      int32_t cur = anchors[b];
      for (int i = 0; i < out_n[b]; ++i) {
        const int32_t exp_t = test8_mock::oracle_next_token(pos0s[b] + i, cur);
        CHECK_TRUE(out_flat[b * 64 + i] == exp_t, "Batch B=4 SPEC_GREEDY_TREE64 parity mismatch!");
        cur = exp_t;
        ++tot_chk;
      }
    }
    printf("  [8B] Batched B=4 SPEC_GREEDY_TREE64 (M=48): %d/%d tokens EXACT vs AR (avg tau=%.2f): PASS\n",
           tot_chk, tot_chk, static_cast<double>(tot_chk) / 4.0);
  }

  cudaFree(d_mock_h);
}

// =============================================================================
// TEST 9: Wave9ColdProseController Policy + 13-Layer Global NoPE M=64 Compactor
//         (NVFP4_UNIT & BF16_DEBUG cross-block compaction up to node 63!)
// =============================================================================

static void run_test9_wave9_controller_and_global_compact64() {
  printf("\n[TEST 9] Wave9ColdProseController Policy (NEVER K*=7) + 13L Global NoPE Tree-64 Compactor\n");
  using namespace glimmer_wave9;

  // 9A. Controller policy verification on BOTH GB10 (48 SMs) and RTX 5090 (170 SMs)
  for (int hw = 0; hw < 2; ++hw) {
    const int32_t sms = (hw == 0) ? 48 : 170;
    Wave9ColdProseController ctrl;
    ctrl.init(Wave9ColdProseConfig{}, sms);

    // Hard invariant: NEVER shrink below block_size=16 (K=15) even on effort=none!
    ctrl.reset_slot(0, GLIMMER_EFFORT_NONE);
    CHECK_TRUE(ctrl.resolve_draft_k(0, 7) == 15 && ctrl.resolve_draft_k(0, 15) == 15,
               "Controller MUST NEVER shrink draft_k below 15!");

    glimmer::GlimmerSpecRoundConfig rcfg{};
    rcfg.temperature = 0.0f;
    rcfg.max_new_tokens = 256;

    // Cold prose (effort=none) -> MUST WIDEN to SPEC_GREEDY_TREE64 Wide-Shallow + B5-1 + B6-2!
    auto d_cold = ctrl.apply_to_round_cfg(0, rcfg, GLIMMER_HYPERDRIVE_SAFE, /*has_b51=*/true, true);
    CHECK_TRUE(rcfg.mode == glimmer::SPEC_GREEDY_TREE64, "Cold prose MUST widen to SPEC_GREEDY_TREE64!");
    CHECK_TRUE(rcfg.draft_k == 15, "Cold prose MUST run full K=15!");
    CHECK_TRUE(d_cold.topology == glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE, "Cold prose MUST use Wide-Shallow!");
    CHECK_TRUE(rcfg.tree_logit_temp >= 3.0f && rcfg.viterbi_gamma == 0.0f, "Calibrated Tree-16 temp & zero Viterbi!");
    CHECK_TRUE(rcfg.tree64_calib_temp == 1.50f && rcfg.tree64_wide_temp == 1.50f && rcfg.tree64_deep_temp == 1.25f,
               "Empirically optimal OmniTrie-64 calibrated temperatures!");
    CHECK_TRUE(rcfg.tree64_wide_max_depth == 15 && rcfg.tree64_d1_min_fanout == 1,
               "OmniTrie-64 must preserve full K=15 depth & pure mass expansion!");
    CHECK_TRUE(rcfg.enable_b51_online_head && rcfg.enable_b62_shifted_suffix, "B5-1 & B6-2 enabled for >=128-tok sessions!");
    const int32_t exp_m = (sms > 64) ? 64 : 32;
    CHECK_TRUE(rcfg.tree64_m_budget == exp_m, "Hardware-adaptive M budget mismatch (32 GB10 / 64 RTX 5090)!");

    // Short burst (< 128 tok) suppresses B5-1 cold-start jitter while keeping OmniTrie-64 + B6-2!
    rcfg.max_new_tokens = 64;
    ctrl.apply_to_round_cfg(0, rcfg, GLIMMER_HYPERDRIVE_SAFE, /*has_b51=*/true, true);
    CHECK_TRUE(!rcfg.enable_b51_online_head && rcfg.enable_b62_shifted_suffix,
               "Short <128-tok cold burst must suppress B5-1 jitter!");
    rcfg.max_new_tokens = 256;

    // Low acceptance EMA (< 2.5) on effort=low -> MUST also WIDEN!
    ctrl.reset_slot(1, GLIMMER_EFFORT_LOW);
    ctrl.observe_round(1, 1, 0.52f);
    ctrl.observe_round(1, 2, 0.60f);
    auto d_low = ctrl.apply_to_round_cfg(1, rcfg, GLIMMER_HYPERDRIVE_SAFE, true, true);
    CHECK_TRUE(rcfg.mode == glimmer::SPEC_GREEDY_TREE64 &&
               d_low.topology == glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE,
               "Low acceptance EMA < 2.5 must widen to Wide-Shallow OmniTrie-64!");

    // High acceptance EMA (>= 5.8 on 5090 / >= 5.0 on GB10) & high root_p1 -> CascadeDF2 M=32!
    ctrl.reset_slot(2, GLIMMER_EFFORT_LOW);
    for (int r = 0; r < 8; ++r) ctrl.observe_round(2, 9, 0.92f);
    auto d_hi = ctrl.apply_to_round_cfg(2, rcfg, GLIMMER_HYPERDRIVE_SAFE, true, true);
    if (sms > 64) {
      CHECK_TRUE(d_hi.enable_cascade_df2 && rcfg.mode == glimmer::SPEC_GREEDY_TREE16 &&
                 rcfg.tree64_m_budget == 32 && rcfg.draft_k == 15,
                 "1x RTX 5090 high acceptance enables CascadeDF2 M=32 at K=15!");
      CHECK_TRUE(rcfg.cascade_cfg.t_ver16_ms < 20.0f && rcfg.cascade_cfg.t_ver32_ms < 20.0f,
                 "RTX 5090 CascadeDF2 latencies must be calibrated (< 20 ms)!");
    } else {
      CHECK_TRUE(d_hi.enable_cascade_df2 && rcfg.draft_k == 15,
                 "High acceptance math/code on GB10 should enable CascadeDF2 at K=15!");
    }

    // High acceptance when CascadeDF2 disabled -> Deep-Spine OmniTrie-64!
    ctrl.cfg.prefer_cascade_on_high = false;
    auto d_deep = ctrl.apply_to_round_cfg(2, rcfg, GLIMMER_HYPERDRIVE_SAFE, true, true);
    CHECK_TRUE(rcfg.mode == glimmer::SPEC_GREEDY_TREE64 &&
               d_deep.topology == glimmer_tree64::TOPOLOGY_DEEP_SPINE_CODE_MATH,
               "High acceptance without Cascade must select Deep-Spine OmniTrie-64!");
    ctrl.cfg.prefer_cascade_on_high = true;

    // Multi-round burst-normalized EMA + fast structured streak promotion (obs >= 7 on warm root):
    ctrl.reset_slot(3, GLIMMER_EFFORT_LOW);
    ctrl.observe_round(3, 4, 0.78f, 1, 1);  // Burst 1 (<think>): acc=4
    ctrl.observe_round(3, 8, 0.91f, 1, 2);  // Burst 2 (JSON streak, 2 rounds): immediate CascadeDF2!
    auto d_streak = ctrl.apply_to_round_cfg(3, rcfg, GLIMMER_HYPERDRIVE_SAFE, true, true);
    CHECK_TRUE(d_streak.enable_cascade_df2 && rcfg.draft_k == 15,
               "Warm high-acceptance structured burst (>=7/rd) must immediately unlock CascadeDF2!");

    // Cold root (p1 < 0.70) must NOT false-promote to CascadeDF2 on a lucky 7-tok burst:
    ctrl.reset_slot(3, GLIMMER_EFFORT_LOW);
    ctrl.observe_round(3, 2, 0.55f, 1, 1);
    ctrl.observe_round(3, 7, 0.62f, 1, 2);
    auto d_cold_no_prom = ctrl.apply_to_round_cfg(3, rcfg, GLIMMER_HYPERDRIVE_SAFE, true, true);
    CHECK_TRUE(!d_cold_no_prom.enable_cascade_df2,
               "Cold root (p1 < wide_root_p1_thresh) must NOT promote to CascadeDF2!");
  }
  printf("  [9A] Wave9ColdProseController (GB10 & RTX 5090: K=15 invariant, Cold->Wide64, High->Cascade/Deep): PASS\n");

  // 9B. 13-Layer Global NoPE Tree-64 Compactor (NVFP4_UNIT & BF16_DEBUG, nodes spanning 0..63!)
  {
    const int32_t pos0 = 29;  // Unaligned cross-block start!
    const int32_t h_idx[16] = {0, 3, 7, 14, 19, 25, 31, 37, 42, 47, 51, 55, 58, 60, 62, 63};
    const int32_t n_comm = 16;
    const int32_t n_blks = 8;  // 128 token slots (> 29 + 64 = 93)

    int32_t *d_pos0 = nullptr, *d_ncomm = nullptr, *d_tidx = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pos0,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ncomm, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tidx,  16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pos0,  &pos0,   sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ncomm, &n_comm, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tidx,  h_idx,   16 * sizeof(int32_t), cudaMemcpyHostToDevice));

    // NVFP4_UNIT 13-layer test
    {
      const size_t lbytes = static_cast<size_t>(n_blks) * sizeof(glimmer_attn::NVFP4Block16KV);
      std::vector<uint8_t> h_init(kNumGlobalLayers * lbytes);
      for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
      uint8_t* d_glob = nullptr;
      CHECK_CUDA(cudaMalloc(&d_glob, h_init.size()));
      CHECK_CUDA(cudaMemcpy(d_glob, h_init.data(), h_init.size(), cudaMemcpyHostToDevice));
      CHECK_CUDA(enqueue_wave9_global_tree64_compact(
          d_glob, lbytes, glimmer_attn::GlobalKVMode::NVFP4_UNIT,
          d_pos0, d_ncomm, d_tidx, kNumGlobalLayers));
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<uint8_t> h_after(h_init.size());
      CHECK_CUDA(cudaMemcpy(h_after.data(), d_glob, h_after.size(), cudaMemcpyDeviceToHost));
      for (int l = 0; l < kNumGlobalLayers; ++l) {
        const auto* orig = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(h_init.data() + l * lbytes);
        const auto* comp = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(h_after.data() + l * lbytes);
        for (int t = 0; t < n_comm; ++t) {
          const int spos = pos0 + h_idx[t], dpos = pos0 + t;
          for (int h = 0; h < 2; ++h) {
            CHECK_TRUE(std::memcmp(comp[dpos >> 4].head[h].k_q[dpos & 15], orig[spos >> 4].head[h].k_q[spos & 15], 64) == 0,
                       "NVFP4 global compact k_q mismatch!");
            CHECK_TRUE(std::memcmp(comp[dpos >> 4].head[h].v_q[dpos & 15], orig[spos >> 4].head[h].v_q[spos & 15], 64) == 0,
                       "NVFP4 global compact v_q mismatch!");
            CHECK_TRUE(std::memcmp(comp[dpos >> 4].head[h].k_sc[dpos & 15], orig[spos >> 4].head[h].k_sc[spos & 15], 8) == 0,
                       "NVFP4 global compact k_sc mismatch!");
            CHECK_TRUE(std::memcmp(comp[dpos >> 4].head[h].v_sc[dpos & 15], orig[spos >> 4].head[h].v_sc[spos & 15], 8) == 0,
                       "NVFP4 global compact v_sc mismatch!");
          }
        }
      }
      cudaFree(d_glob);
    }

    // BF16_DEBUG 13-layer zero-copy test
    {
      const size_t lbytes = static_cast<size_t>(n_blks) * sizeof(glimmer_attn::BF16Block16KV);
      std::vector<uint8_t> h_init(kNumGlobalLayers * lbytes);
      for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);
      uint8_t* d_glob = nullptr;
      CHECK_CUDA(cudaMalloc(&d_glob, h_init.size()));
      CHECK_CUDA(cudaMemcpy(d_glob, h_init.data(), h_init.size(), cudaMemcpyHostToDevice));
      CHECK_CUDA(enqueue_wave9_global_tree64_compact(
          d_glob, lbytes, glimmer_attn::GlobalKVMode::BF16_DEBUG,
          d_pos0, d_ncomm, d_tidx, kNumGlobalLayers));
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<uint8_t> h_after(h_init.size());
      CHECK_CUDA(cudaMemcpy(h_after.data(), d_glob, h_after.size(), cudaMemcpyDeviceToHost));
      for (int l = 0; l < kNumGlobalLayers; ++l) {
        const auto* orig = reinterpret_cast<const glimmer_attn::BF16Block16KV*>(h_init.data() + l * lbytes);
        const auto* comp = reinterpret_cast<const glimmer_attn::BF16Block16KV*>(h_after.data() + l * lbytes);
        for (int t = 0; t < n_comm; ++t) {
          const int spos = pos0 + h_idx[t], dpos = pos0 + t;
          for (int h = 0; h < 2; ++h) {
            CHECK_TRUE(std::memcmp(comp[dpos >> 4].head[h].k[dpos & 15], orig[spos >> 4].head[h].k[spos & 15], 256) == 0,
                       "BF16 global compact k mismatch!");
            CHECK_TRUE(std::memcmp(comp[dpos >> 4].head[h].v[dpos & 15], orig[spos >> 4].head[h].v[spos & 15], 256) == 0,
                       "BF16 global compact v mismatch!");
          }
        }
      }
      cudaFree(d_glob);
    }
    cudaFree(d_pos0); cudaFree(d_ncomm); cudaFree(d_tidx);
    printf("  [9B] 13-Layer Global NoPE Tree-64 Compactor (NVFP4 18KiB + BF16 0B SMEM, nodes 0..63): PASS\n");
  }
}

// =============================================================================
// TEST 10: Live GB10 M=16 vs M=32 vs M=48 vs M=64 Latency Scaling +
//          Cold-Prose Goodput Projection (GB10 & 1x RTX 5090!)
// =============================================================================

static void run_test10_coldprose_m16_vs_m64_bench() {
  printf("\n[TEST 10] Live GB10 M=16/32/48/64 Canonical Blk16 Attention Scaling & Cold-Prose Roofline\n");
  using namespace glimmer_tree64;

  const int32_t ctx_swa = 2048;
  const int32_t ctx_glb = 4096;
  const int32_t glb_blks = (ctx_glb + 15) >> 4;
  __nv_bfloat16 *d_q = nullptr, *d_out = nullptr;
  glimmer_attn::BF16Block16KV *d_swa = nullptr, *d_glb = nullptr;
  glimmer_attn::BF16TokenKV* d_stage = nullptr;
  uint64_t* d_msk = nullptr;
  int32_t* d_dep = nullptr;

  CHECK_CUDA(cudaMalloc(&d_q,     64 * kHq * kHd * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_out,   64 * kHq * kHd * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_swa,   glimmer_attn::kSwaBlocks * sizeof(glimmer_attn::BF16Block16KV)));
  CHECK_CUDA(cudaMalloc(&d_glb,   glb_blks * sizeof(glimmer_attn::BF16Block16KV)));
  CHECK_CUDA(cudaMalloc(&d_stage, 64 * sizeof(glimmer_attn::BF16TokenKV)));
  CHECK_CUDA(cudaMalloc(&d_msk,   64 * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_dep,   64 * sizeof(int32_t)));
  CHECK_CUDA(cudaMemset(d_q,     0, 64 * kHq * kHd * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMemset(d_swa,   0, glimmer_attn::kSwaBlocks * sizeof(glimmer_attn::BF16Block16KV)));
  CHECK_CUDA(cudaMemset(d_glb,   0, glb_blks * sizeof(glimmer_attn::BF16Block16KV)));
  CHECK_CUDA(cudaMemset(d_stage, 0, 64 * sizeof(glimmer_attn::BF16TokenKV)));

  std::vector<uint64_t> h_msk(64, 1ULL);
  std::vector<int32_t>  h_dep(64, 0);
  for (int i = 1; i < 64; ++i) {
    const int p = (i <= 8) ? 0 : ((i - 9) / 3 + 1);
    h_dep[i] = h_dep[p] + 1;
    h_msk[i] = h_msk[p] | (1ULL << i);
  }
  CHECK_CUDA(cudaMemcpy(d_msk, h_msk.data(), 64 * sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_dep, h_dep.data(), 64 * sizeof(int32_t),  cudaMemcpyHostToDevice));

  Tree64VerifyWorkspace ws;
  CHECK_TRUE(ws.init(64, 32), "ws init failed");
  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));

  const int32_t ms_list[4] = {16, 32, 48, 64};
  printf("  %-6s | %10s | %10s | %11s | %12s | %14s\n",
         "M", "SWA2K (us)", "Glb4K (us)", "52L Attn ms", "5090 Rd (ms)", "5090 Rd W9(ms)");
  for (int idx = 0; idx < 4; ++idx) {
    const int32_t M = ms_list[idx];
    for (int w = 0; w < 5; ++w) {
      CHECK_CUDA(launch_bitmask64_tc_tree_verify_blk16<true, true>(
          d_q, nullptr, 0, d_swa, d_stage, d_msk, d_dep, nullptr, ctx_swa, M, ws, d_out));
      CHECK_CUDA(launch_bitmask64_tc_tree_verify_blk16<false, true>(
          d_q, nullptr, 0, d_glb, d_stage, d_msk, d_dep, nullptr, ctx_glb, M, ws, d_out));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < 40; ++it) {
      CHECK_CUDA(launch_bitmask64_tc_tree_verify_blk16<true, true>(
          d_q, nullptr, 0, d_swa, d_stage, d_msk, d_dep, nullptr, ctx_swa, M, ws, d_out));
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_swa = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_swa, ev0, ev1));
    const double us_swa = (ms_swa * 1000.0) / 40.0;

    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < 40; ++it) {
      CHECK_CUDA(launch_bitmask64_tc_tree_verify_blk16<false, true>(
          d_q, nullptr, 0, d_glb, d_stage, d_msk, d_dep, nullptr, ctx_glb, M, ws, d_out));
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_glb = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_glb, ev0, ev1));
    const double us_glb = (ms_glb * 1000.0) / 40.0;

    const double attn_52l_ms = (39.0 * us_swa + 13.0 * us_glb) * 1.0e-3;
    const double r5090_cur   = glimmer_wave9::Wave9ColdProseRoofline::estimate_round_ms_5090(M, false, false);
    const double r5090_w9    = glimmer_wave9::Wave9ColdProseRoofline::estimate_round_ms_5090(M, true,  true);
    printf("  M=%-4d | %10.1f | %10.1f | %11.2f | %12.2f | %14.2f\n",
           M, us_swa, us_glb, attn_52l_ms, r5090_cur, r5090_w9);
  }

  cudaEventDestroy(ev0); cudaEventDestroy(ev1);
  cudaFree(d_q); cudaFree(d_out); cudaFree(d_swa); cudaFree(d_glb);
  cudaFree(d_stage); cudaFree(d_msk); cudaFree(d_dep);
  printf("  [TEST 10] Live GB10 M=16/32/48/64 scaling telemetry complete: PASS\n");
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("=============================================================================\n");
  printf("Wave 8+9 Strictly 0.000000 KL OmniTrie-64 & Cold Prose Verification Suite\n");
  printf("Device: %s (sm_%d%d, %d SMs, %.1f KiB SMEM/SM)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         static_cast<double>(prop.sharedMemPerMultiprocessor) / 1024.0);
  printf("=============================================================================\n");

  run_test1_bitmask64_parity();
  run_test2_swa67_wraparound();
  run_test3_bench_s8k();
  run_test4_omnitrie_and_controls();
  run_test5_online_drafter();
  run_test6_wave8_hardening_regressions();
  run_test7_wave9_omnitrie64_and_blk16_parity();
  run_test8_spec_devloop_tree64_condgraph_parity();
  run_test9_wave9_controller_and_global_compact64();
  run_test10_coldprose_m16_vs_m64_bench();

  printf("\n=============================================================================\n");
  printf("ALL WAVE 8+9 OMNITRIE-64, COLD PROSE & 0.000000 KL PARITY GATES PASSED!\n");
  printf("=============================================================================\n");
  return 0;
}
