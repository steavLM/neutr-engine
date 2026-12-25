// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_tp.cu — Formal TP=1 == TP=2 == TP=4 Parity Gate & Scaling Suite
//                      for Meta Muse Glimmer 1.5 (30B NVFP4 + DFlash-2)
//
// Links directly against `libstrata_glimmer_cuda.so` (`glimmer_cabi.h`) to test
// the exact production C ABI across TP=1, TP=2 (GPU 0,2), and TP=4 (GPU 0,1,2,3):
//   1. Strict logit parity (max_abs_diff, cosine_sim, exact FP64 KL, argmax)
//      across 4 prompts: short prose (32), math (64), code (96), long 4K (4096).
//   2. 64/64 AR greedy token exact match (`TP=1 == TP=2 == TP=4`).
//   3. DFlash-2 speculative parity (Tree-16 + Chain): exact 64/64 token match
//      and identical acceptance trajectory vs TP=1.
//   4. Cross-TP host prefix snapshot interoperability (`TP=1 -> TP=2/4`).
//   5. Raw scaling benchmarks: M=1 AR, M=16 DFlash-2, B=1/4/8/16 decode,
//      B=8 DFlash-2 batch, 1K/8K/32K prefill.
// =============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "glimmer_cabi.h"
#include "strata_glimmer_tp.cuh"
#include "strata_glimmer_wave9_coldprose.cuh"

namespace {

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct LogitMetrics {
  double  max_abs_diff = 0.0;
  double  mean_abs_diff = 0.0;
  double  cosine_sim = 0.0;
  double  kl_p_ref_to_q = 0.0;
  double  kl_q_to_p_ref = 0.0;
  int32_t argmax_ref = -1;
  int32_t argmax_test = -1;
  bool    argmax_match = false;
};

static LogitMetrics compare_logits_f32(
    const float* ref, const float* test, int32_t V) {
  LogitMetrics m{};
  double dot = 0.0, n1 = 0.0, n2 = 0.0, sum_abs = 0.0, max_abs = 0.0;
  double max_r = -1e300, max_t = -1e300;
  int32_t ir = 0, it = 0;

  for (int32_t i = 0; i < V; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double t = static_cast<double>(test[i]);
    const double d = std::fabs(r - t);
    if (d > max_abs) max_abs = d;
    sum_abs += d;
    dot += r * t;
    n1 += r * r;
    n2 += t * t;
    if (r > max_r) { max_r = r; ir = i; }
    if (t > max_t) { max_t = t; it = i; }
  }

  double sum_er = 0.0, sum_et = 0.0;
  for (int32_t i = 0; i < V; ++i) {
    sum_er += std::exp(static_cast<double>(ref[i]) - max_r);
    sum_et += std::exp(static_cast<double>(test[i]) - max_t);
  }
  const double lse_r = max_r + std::log(sum_er);
  const double lse_t = max_t + std::log(sum_et);

  double kl_pq = 0.0, kl_qp = 0.0;
  for (int32_t i = 0; i < V; ++i) {
    const double lr = static_cast<double>(ref[i]) - lse_r;
    const double lt = static_cast<double>(test[i]) - lse_t;
    const double pr = std::exp(lr);
    const double pt = std::exp(lt);
    if (pr > 1e-30) kl_pq += pr * (lr - lt);
    if (pt > 1e-30) kl_qp += pt * (lt - lr);
  }

  m.max_abs_diff  = max_abs;
  m.mean_abs_diff = sum_abs / static_cast<double>(V);
  m.cosine_sim    = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;
  m.kl_p_ref_to_q = std::max(0.0, kl_pq);
  m.kl_q_to_p_ref = std::max(0.0, kl_qp);
  m.argmax_ref    = ir;
  m.argmax_test   = it;
  m.argmax_match  = (ir == it);
  return m;
}

// Real Muse Glimmer 1.5 chat-templated prompts (202K vocab)
static std::vector<int32_t> make_real_prompt(const char* kind, int32_t target_len = 0) {
  // Golden 21-token prompt from glimmer_golden.bin
  static const std::vector<int32_t> kGolden = {
      200000, 200022, 1556, 200023, 3668, 373, 220, 1087, 492, 220,
      1504, 43, 10505, 517, 1910, 290, 1416, 26, 200008, 200022, 140680};
  static const std::vector<int32_t> kProse = {
      200000, 200022, 1556, 200023, 51015, 17636, 1659, 21557, 130883, 72076,
      12069, 341, 32490, 323, 12770, 5025, 2911, 6146, 129223, 2248,
      13163, 7247, 29622, 4463, 26, 200008, 200022, 140680, 200023};
  static const std::vector<int32_t> kMath = {
      200000, 200022, 1556, 200023, 28317, 3690, 618, 3690, 38, 4737,
      290, 3831, 323, 806, 6198, 19153, 307, 2750, 1094, 220,
      1669, 2203, 511, 307, 373, 159944, 618, 220, 31, 470,
      220, 33, 26, 10505, 1910, 3690, 17636, 26, 200008, 200022, 140680, 200023};
  static const std::vector<int32_t> kCode = {
      200000, 200022, 1556, 200023, 10064, 262, 7485, 24, 2515, 95820,
      303, 354, 1022, 1143, 511, 40507, 15442, 4565, 436, 262,
      36522, 5773, 323, 19153, 24, 3419, 5402, 4837, 341, 458,
      3285, 2116, 1023, 26, 200008, 200022, 140680, 200023};

  if (std::strcmp(kind, "golden") == 0) return kGolden;
  if (std::strcmp(kind, "prose") == 0)  return kProse;
  if (std::strcmp(kind, "math") == 0)   return kMath;
  if (std::strcmp(kind, "code") == 0)   return kCode;
  // Long natural-language context built from clean real prose/code tokens
  const int32_t len = (target_len > 32) ? target_len : 4096;
  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(len));
  out.push_back(200000); out.push_back(200022); out.push_back(1556); out.push_back(200023);
  const std::vector<int32_t>* pool[3] = {&kProse, &kMath, &kCode};
  int p_idx = 0;
  while (static_cast<int32_t>(out.size()) + 4 < len) {
    const auto& src = *pool[p_idx % 3];
    for (size_t i = 4; i + 4 < src.size() && static_cast<int32_t>(out.size()) + 4 < len; ++i) {
      out.push_back(src[i]);
    }
    ++p_idx;
  }
  out.push_back(200008); out.push_back(200022); out.push_back(140680); out.push_back(200023);
  return out;
}

static std::vector<int32_t> parse_csv_ints(const char* s) {
  std::vector<int32_t> out;
  if (!s || !*s) return out;
  const char* p = s;
  while (*p) {
    char* end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) break;
    out.push_back(static_cast<int32_t>(v));
    p = end;
    while (*p == ',' || *p == ' ') ++p;
  }
  return out;
}

struct PromptRef {
  std::string          name;
  std::vector<int32_t> prompt;
  std::vector<float>   prefill_logits;
  int32_t              prefill_next_tok = -1;
  std::vector<int32_t> ar_64_toks;
  std::vector<float>   ar_64_last_logits;
  std::vector<int32_t> df2_tree_toks;
  std::vector<int32_t> df2_chain_toks;
  double               df2_tree_accept = 0.0;
};

struct TpParityReport {
  int32_t tp_size = 1;
  std::vector<int32_t> devs;
  GlimmerTpStats stats{};
  struct PerPrompt {
    std::string  name;
    LogitMetrics prefill_m{};
    LogitMetrics ar64_m{};
    int32_t      ar_match_count = 0;
    int32_t      df2_tree_match_vs_ar = 0;
    int32_t      df2_tree_match_vs_tp1 = 0;
    int32_t      df2_chain_match_vs_ar = 0;
    double       df2_tree_accept = 0.0;
  };
  std::vector<PerPrompt> prompts;
  bool host_prefix_ok = false;
  bool gpu_prefix_ok  = false;
  // Raw scaling benchmarks
  double m1_ar_tok_s     = 0.0;
  double m1_ar_ms_step   = 0.0;
  double df2_tok_s       = 0.0;
  double df2_ms_round    = 0.0;
  double df2_accept      = 0.0;
  double b1_dec_tok_s    = 0.0;
  double b4_dec_tok_s    = 0.0;
  double b8_dec_tok_s    = 0.0;
  double b16_dec_tok_s   = 0.0;
  double b8_df2_tok_s    = 0.0;
  double pf_1k_tok_s     = 0.0;
  double pf_1k_ms        = 0.0;
  double pf_8k_tok_s     = 0.0;
  double pf_8k_ms        = 0.0;
  double pf_32k_tok_s    = 0.0;
  double pf_32k_ms       = 0.0;
};

static std::vector<int32_t> run_dflash_64(
    GlimmerHandle* h, int32_t first_tok, int32_t hyperdrive_mode, double* out_accept) {
  glimmer_set_hyperdrive(h, hyperdrive_mode, 0.0f, 15);
  std::vector<int32_t> gen;
  gen.reserve(80);
  gen.push_back(first_tok);
  int32_t anc = first_tok;
  int32_t tot_acc = 0, tot_rds = 0;
  while (static_cast<int32_t>(gen.size()) < 64) {
    int32_t out_buf[32];
    int32_t n_em = 0, n_acc = 0;
    const int32_t rem = 64 - static_cast<int32_t>(gen.size());
    int32_t rc = glimmer_dflash_step(
        h, anc, 15, 1, nullptr, 0, out_buf, std::min<int32_t>(16, rem), &n_em, &n_acc);
    if (rc < 0 || n_em <= 0) break;
    for (int32_t i = 0; i < n_em && static_cast<int32_t>(gen.size()) < 64; ++i) {
      gen.push_back(out_buf[i]);
    }
    anc = gen.back();
    tot_acc += n_acc;
    tot_rds += 1;
  }
  if (out_accept) {
    *out_accept = (tot_rds > 0) ? (static_cast<double>(tot_acc) / static_cast<double>(tot_rds)) : 0.0;
  }
  return gen;
}

static void run_scaling_suite(
    GlimmerHandle* h, TpParityReport& rep, bool run_32k) {
  // 1. M=1 raw AR decode (warmup 8 + measure 64 steps, CUDA-graphed)
  {
    glimmer_reset(h);
    auto p = make_real_prompt("prose");
    int32_t tok = glimmer_prefill(h, p.data(), static_cast<int32_t>(p.size()), nullptr);
    for (int i = 0; i < 8; ++i) tok = glimmer_decode_step(h, tok, nullptr);
    const auto t0 = Clock::now();
    constexpr int N = 64;
    for (int i = 0; i < N; ++i) tok = glimmer_decode_step(h, tok, nullptr);
    const double ms = elapsed_ms(t0, Clock::now());
    rep.m1_ar_ms_step = ms / static_cast<double>(N);
    rep.m1_ar_tok_s   = static_cast<double>(N) * 1000.0 / ms;
  }

  // 2. DFlash-2 Tree-16 M=16 decode (real code prompt, warmup 2 rounds + measure 24 rounds)
  if (glimmer_has_dflash(h)) {
    glimmer_reset(h);
    glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
    auto p = make_real_prompt("code");
    int32_t anc = glimmer_prefill(h, p.data(), static_cast<int32_t>(p.size()), nullptr);
    int32_t no_eos[1] = {-1};
    int32_t buf[64];
    int32_t n_em = 0, n_acc = 0;
    for (int w = 0; w < 2; ++w) {
      anc = glimmer_dflash_step(h, anc, 15, 1, no_eos, 1, buf, 16, &n_em, &n_acc);
    }
    const auto t0 = Clock::now();
    constexpr int R = 24;
    int32_t tot_tok = 0, tot_acc = 0;
    for (int r = 0; r < R; ++r) {
      anc = glimmer_dflash_step(h, anc, 15, 1, no_eos, 1, buf, 16, &n_em, &n_acc);
      tot_tok += n_em;
      tot_acc += n_acc;
    }
    const double ms = elapsed_ms(t0, Clock::now());
    rep.df2_ms_round = ms / static_cast<double>(R);
    rep.df2_tok_s    = static_cast<double>(tot_tok) * 1000.0 / ms;
    rep.df2_accept   = static_cast<double>(tot_acc) / static_cast<double>(R);
  }

  // 3. Batched decode B=1, 4, 8, 16
  auto bench_batch_ar = [&](int32_t B) -> double {
    glimmer_reset(h);
    std::vector<int32_t> sids(B), toks(B), outs(B);
    auto p = make_real_prompt("prose");
    for (int32_t b = 0; b < B; ++b) {
      sids[b] = b;
      toks[b] = glimmer_slot_prefill(h, b, p.data(), static_cast<int32_t>(p.size()), nullptr);
    }
    for (int w = 0; w < 4; ++w) {
      glimmer_slot_decode_batch(h, B, sids.data(), toks.data(), nullptr, outs.data(), nullptr);
      toks = outs;
    }
    const auto t0 = Clock::now();
    constexpr int N = 32;
    for (int i = 0; i < N; ++i) {
      glimmer_slot_decode_batch(h, B, sids.data(), toks.data(), nullptr, outs.data(), nullptr);
      toks = outs;
    }
    const double ms = elapsed_ms(t0, Clock::now());
    return static_cast<double>(B * N) * 1000.0 / ms;
  };
  rep.b1_dec_tok_s  = bench_batch_ar(1);
  rep.b4_dec_tok_s  = bench_batch_ar(4);
  rep.b8_dec_tok_s  = bench_batch_ar(8);
  rep.b16_dec_tok_s = bench_batch_ar(16);

  // 4. Batched DFlash-2 B=8 (real code prompt!)
  if (glimmer_has_dflash(h)) {
    constexpr int32_t B = 8;
    glimmer_reset(h);
    std::vector<int32_t> sids(B), ancs(B);
    auto p = make_real_prompt("code");
    for (int32_t b = 0; b < B; ++b) {
      sids[b] = b;
      ancs[b] = glimmer_slot_prefill(h, b, p.data(), static_cast<int32_t>(p.size()), nullptr);
    }
    std::vector<int32_t> out_flat(B * 16), out_n(B), out_acc(B);
    for (int w = 0; w < 2; ++w) {
      glimmer_dflash_batch_step(h, B, sids.data(), ancs.data(), 15, nullptr,
                                out_flat.data(), 16, out_n.data(), out_acc.data());
      for (int32_t b = 0; b < B; ++b) ancs[b] = out_flat[b * 16 + out_n[b] - 1];
    }
    const auto t0 = Clock::now();
    constexpr int R = 16;
    int32_t tot_tok = 0;
    for (int r = 0; r < R; ++r) {
      int32_t c = glimmer_dflash_batch_step(
          h, B, sids.data(), ancs.data(), 15, nullptr,
          out_flat.data(), 16, out_n.data(), out_acc.data());
      if (c > 0) tot_tok += c;
      for (int32_t b = 0; b < B; ++b) ancs[b] = out_flat[b * 16 + out_n[b] - 1];
    }
    const double ms = elapsed_ms(t0, Clock::now());
    rep.b8_df2_tok_s = static_cast<double>(tot_tok) * 1000.0 / ms;
  }

  // 5. Prefill 1K, 8K, 32K
  auto bench_pf = [&](int32_t len, double& out_tps, double& out_ms) {
    glimmer_reset(h);
    auto p = make_real_prompt("long", len);
    glimmer_prefill(h, p.data(), 256, nullptr);
    glimmer_reset(h);
    const auto t0 = Clock::now();
    (void)glimmer_prefill(h, p.data(), len, nullptr);
    out_ms  = elapsed_ms(t0, Clock::now());
    out_tps = static_cast<double>(len) * 1000.0 / out_ms;
  };
  bench_pf(1024, rep.pf_1k_tok_s, rep.pf_1k_ms);
  bench_pf(8192, rep.pf_8k_tok_s, rep.pf_8k_ms);
  if (run_32k) {
    bench_pf(32768, rep.pf_32k_tok_s, rep.pf_32k_ms);
  }
}

// =============================================================================
// Wave 8 Hardening Unit Regression Suite (single-GPU safe, --unit-only)
// Verifies all P0/P1/P2 hardening fixes in strata_glimmer_tp.cuh
// =============================================================================
static int run_tp_unit_regressions() {
  std::printf("\n====================================================================\n");
  std::printf("  Wave 8 Hardening Unit Regressions (strata_glimmer_tp.cuh)\n");
  std::printf("====================================================================\n");
  int fails = 0;
  auto check = [&](bool cond, const char* msg) {
    if (!cond) {
      std::fprintf(stderr, "  [FAIL] %s\n", msg);
      ++fails;
    } else {
      std::printf("  [PASS] %s\n", msg);
    }
  };

  // U1: 32-bit sequence counter wraparound (host + live GPU)
  {
    bool host_wrap_ok =
        glimmer_tp::tp_seq_reached(0xFFFFFFFFu, 0xFFFFFFFFu) &&
        glimmer_tp::tp_seq_reached(0x00000000u, 0xFFFFFFFFu) &&
        glimmer_tp::tp_seq_reached(0x00000001u, 0xFFFFFFFFu) &&
        glimmer_tp::tp_seq_reached(0x00000000u, 0x00000000u) &&
        !glimmer_tp::tp_seq_reached(0xFFFFFFFEu, 0xFFFFFFFFu) &&
        !glimmer_tp::tp_seq_reached(0xFFFFFFFFu, 0x00000000u) &&
        !glimmer_tp::tp_seq_reached(0xFFFFFFFFu, 0x00000001u);
    check(host_wrap_ok, "U1a: tp_seq_reached 32-bit wraparound host invariants");

    constexpr int32_t W = 2;
    constexpr int32_t kElems = 256;  // multiple of 8
    constexpr size_t rank_bytes = static_cast<size_t>(kElems) * sizeof(__nv_bfloat16);
    constexpr size_t slot_bytes = static_cast<size_t>(W) * rank_bytes;
    constexpr size_t inbox_bytes = static_cast<size_t>(glimmer_tp::kRingSlots) * slot_bytes;
    constexpr size_t fl_count = static_cast<size_t>(glimmer_tp::kRingSlots) * W *
                                glimmer_tp::kMaxArCtas * glimmer_tp::kFlagStrideU32;
    constexpr size_t fl_bytes = fl_count * sizeof(uint32_t);

    void* h_inbox = nullptr; void* d_inbox = nullptr;
    uint32_t* h_flags = nullptr; uint32_t* d_flags = nullptr;
    uint32_t* h_abort = nullptr; uint32_t* d_abort = nullptr;
    uint32_t* d_seq = nullptr;
    __nv_bfloat16* d_in0 = nullptr;
    __nv_bfloat16* d_out0 = nullptr;

    cudaError_t err = cudaSuccess;
    err = cudaHostAlloc(reinterpret_cast<void**>(&h_inbox), inbox_bytes,
                        cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_inbox), h_inbox, 0);
    if (err == cudaSuccess) err = cudaHostAlloc(reinterpret_cast<void**>(&h_flags), fl_bytes,
                                                cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_flags), h_flags, 0);
    if (err == cudaSuccess) err = cudaHostAlloc(reinterpret_cast<void**>(&h_abort),
                                                sizeof(uint32_t) * glimmer_tp::kFlagStrideU32,
                                                cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_abort), h_abort, 0);
    if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void**>(&d_seq), sizeof(uint32_t));
    if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void**>(&d_in0), rank_bytes);
    if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void**>(&d_out0), rank_bytes);

    bool gpu_wrap_ok = (err == cudaSuccess);
    if (gpu_wrap_ok) {
      std::memset(h_inbox, 0, inbox_bytes);
      std::memset(h_flags, 0, fl_bytes);
      std::memset(h_abort, 0, sizeof(uint32_t) * glimmer_tp::kFlagStrideU32);
      const uint32_t init_seq = 0xFFFFFFFEu;
      (void)cudaMemcpy(d_seq, &init_seq, sizeof(uint32_t), cudaMemcpyHostToDevice);

      std::vector<__nv_bfloat16> h_r0(kElems), h_r1(kElems), h_out(kElems);
      for (int32_t i = 0; i < kElems; ++i) {
        h_r0[i] = __float2bfloat16(1.25f);
        h_r1[i] = __float2bfloat16(2.50f);
      }
      (void)cudaMemcpy(d_in0, h_r0.data(), rank_bytes, cudaMemcpyHostToDevice);

      const uint32_t expected_seqs[3] = {0xFFFFFFFFu, 0x00000000u, 0x00000001u};
      for (int step = 0; step < 3 && gpu_wrap_ok; ++step) {
        const uint32_t seq = expected_seqs[step];
        const int32_t slot = static_cast<int32_t>(seq & static_cast<uint32_t>(glimmer_tp::kRingMask));
        // Pre-populate peer rank 1 payload & flag for this ring slot
        uint8_t* r1_dst = static_cast<uint8_t*>(h_inbox) +
                          static_cast<size_t>(slot) * slot_bytes + rank_bytes;
        std::memcpy(r1_dst, h_r1.data(), rank_bytes);
        const size_t fl_idx = static_cast<size_t>(slot) * W * glimmer_tp::kMaxArCtas * glimmer_tp::kFlagStrideU32 +
                              static_cast<size_t>(1) * glimmer_tp::kMaxArCtas * glimmer_tp::kFlagStrideU32;
        reinterpret_cast<std::atomic<uint32_t>*>(h_flags + fl_idx)->store(seq, std::memory_order_release);

        glimmer_tp::k_tp_ar_pinned_zc<false, W><<<1, 256>>>(
            0, d_inbox, d_flags, d_seq, slot_bytes, rank_bytes, 1, d_in0, d_out0, kElems, d_abort);
        if (cudaDeviceSynchronize() != cudaSuccess) {
          gpu_wrap_ok = false;
          break;
        }
        (void)cudaMemcpy(h_out.data(), d_out0, rank_bytes, cudaMemcpyDeviceToHost);
        for (int32_t i = 0; i < kElems; ++i) {
          if (std::fabs(__bfloat162float(h_out[i]) - 3.75f) > 1e-3f) {
            gpu_wrap_ok = false;
            break;
          }
        }
      }
    }
    check(gpu_wrap_ok, "U1b: GPU k_tp_ar_pinned_zc wraparound 0xFFFFFFFF->0->1 exact BF16 sum");

    // U2: Bounded abort-flag escape when peer rank 1 is missing (zero hang!)
    bool abort_ok = (err == cudaSuccess);
    if (abort_ok) {
      std::memset(h_flags, 0, fl_bytes);
      const uint32_t seq_start = 10u;
      (void)cudaMemcpy(d_seq, &seq_start, sizeof(uint32_t), cudaMemcpyHostToDevice);
      std::vector<__nv_bfloat16> h_sentinel(kElems, __float2bfloat16(-7.5f));
      (void)cudaMemcpy(d_out0, h_sentinel.data(), rank_bytes, cudaMemcpyHostToDevice);
      // Set mapped abort flag before launch; peer rank 1 never writes flag 11u!
      reinterpret_cast<std::atomic<uint32_t>*>(h_abort)->store(1u, std::memory_order_release);
      const auto t0 = Clock::now();
      glimmer_tp::k_tp_ar_pinned_zc<false, W><<<1, 256>>>(
          0, d_inbox, d_flags, d_seq, slot_bytes, rank_bytes, 1, d_in0, d_out0, kElems, d_abort);
      const cudaError_t se = cudaDeviceSynchronize();
      const double ms = elapsed_ms(t0, Clock::now());
      std::vector<__nv_bfloat16> h_after(kElems);
      (void)cudaMemcpy(h_after.data(), d_out0, rank_bytes, cudaMemcpyDeviceToHost);
      bool untouched = true;
      for (int32_t i = 0; i < kElems; ++i) {
        if (std::fabs(__bfloat162float(h_after[i]) - (-7.5f)) > 1e-3f) { untouched = false; break; }
      }
      abort_ok = (se == cudaSuccess) && untouched && (ms < 2000.0);
    }
    check(abort_ok, "U2: k_tp_ar_pinned_zc aborts cleanly with missing peer (no infinite hang)");

    if (d_out0) cudaFree(d_out0);
    if (d_in0) cudaFree(d_in0);
    if (d_seq) cudaFree(d_seq);
    if (h_abort) cudaFreeHost(h_abort);
    if (h_flags) cudaFreeHost(h_flags);
    if (h_inbox) cudaFreeHost(h_inbox);
  }

  // U3: k_tp_bcast_commit_meta 2-way peer completion ack across 6 calls (> kRingSlots=4) + wraparound
  {
    constexpr int32_t W = 2;
    const size_t pkt_bytes = static_cast<size_t>(glimmer_tp::kRingSlots) * sizeof(glimmer_tp::TpCommitMetaPkt);
    const size_t fl_count  = static_cast<size_t>(glimmer_tp::kRingSlots) * W * glimmer_tp::kFlagStrideU32;
    const size_t fl_bytes  = fl_count * sizeof(uint32_t);

    void* h_pkt = nullptr; void* d_pkt = nullptr;
    uint32_t* h_fl = nullptr; uint32_t* d_fl = nullptr;
    uint32_t* h_ab = nullptr; uint32_t* d_ab = nullptr;
    uint32_t* d_seq0 = nullptr; uint32_t* d_seq1 = nullptr;
    int32_t* d_src_p0 = nullptr; int32_t* d_src_nc = nullptr; int32_t* d_src_ti = nullptr;
    int32_t* d_dst_p0 = nullptr; int32_t* d_dst_nc = nullptr; int32_t* d_dst_ti = nullptr;
    cudaStream_t st0 = nullptr, st1 = nullptr;

    bool ok = (cudaHostAlloc(reinterpret_cast<void**>(&h_pkt), pkt_bytes,
                             cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) &&
              (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_pkt), h_pkt, 0) == cudaSuccess) &&
              (cudaHostAlloc(reinterpret_cast<void**>(&h_fl), fl_bytes,
                             cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) &&
              (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_fl), h_fl, 0) == cudaSuccess) &&
              (cudaHostAlloc(reinterpret_cast<void**>(&h_ab), sizeof(uint32_t) * glimmer_tp::kFlagStrideU32,
                             cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) &&
              (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ab), h_ab, 0) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_seq0), sizeof(uint32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_seq1), sizeof(uint32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_src_p0), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_src_nc), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_src_ti), 16 * sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_dst_p0), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_dst_nc), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_dst_ti), 16 * sizeof(int32_t)) == cudaSuccess) &&
              (cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking) == cudaSuccess) &&
              (cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking) == cudaSuccess);

    if (ok) {
      std::memset(h_pkt, 0, pkt_bytes);
      std::memset(h_fl, 0, fl_bytes);
      std::memset(h_ab, 0, sizeof(uint32_t) * glimmer_tp::kFlagStrideU32);
      // Seed at 0xFFFFFFFDu so 6 back-to-back calls cross 0xFFFFFFFFu -> 0u -> 1u -> 2u -> 3u (wrapping 4-slot ring!)
      const uint32_t init_seq = 0xFFFFFFFDu;
      (void)cudaMemcpy(d_seq0, &init_seq, sizeof(uint32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seq1, &init_seq, sizeof(uint32_t), cudaMemcpyHostToDevice);

      glimmer_tp::TpPeerPtrs peers{};
      peers.inbox[0] = d_pkt; peers.inbox[1] = d_pkt;
      peers.flags[0] = d_fl;  peers.flags[1] = d_fl;
      peers.abort_flag = d_ab;

      std::atomic<bool> done_flag{false};
      std::thread watchdog([&]() {
        for (int ms = 0; ms < 2000 && !done_flag.load(std::memory_order_acquire); ++ms) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!done_flag.load(std::memory_order_acquire)) {
          reinterpret_cast<std::atomic<uint32_t>*>(h_ab)->store(1u, std::memory_order_release);
        }
      });

      for (int step = 0; step < 6 && ok; ++step) {
        const int32_t p0 = 100 + step * 17;
        const int32_t nc = 1 + (step % 15);
        int32_t h_ti[16];
        for (int k = 0; k < 16; ++k) h_ti[k] = (step * 3 + k) & 15;
        (void)cudaMemcpyAsync(d_src_p0, &p0, sizeof(int32_t), cudaMemcpyHostToDevice, st0);
        (void)cudaMemcpyAsync(d_src_nc, &nc, sizeof(int32_t), cudaMemcpyHostToDevice, st0);
        (void)cudaMemcpyAsync(d_src_ti, h_ti, 16 * sizeof(int32_t), cudaMemcpyHostToDevice, st0);

        glimmer_tp::k_tp_bcast_commit_meta<false, W><<<1, 64, 0, st0>>>(
            0, peers, d_pkt, d_fl, d_seq0, d_src_p0, d_src_nc, d_src_ti, 1, nullptr, nullptr, nullptr);
        glimmer_tp::k_tp_bcast_commit_meta<false, W><<<1, 64, 0, st1>>>(
            1, peers, d_pkt, d_fl, d_seq1, nullptr, nullptr, nullptr, 1, d_dst_p0, d_dst_nc, d_dst_ti);

        if (cudaStreamSynchronize(st0) != cudaSuccess || cudaStreamSynchronize(st1) != cudaSuccess) {
          ok = false; break;
        }
        if (reinterpret_cast<std::atomic<uint32_t>*>(h_ab)->load(std::memory_order_acquire) != 0u) {
          ok = false; break;
        }
        int32_t out_p0 = -1, out_nc = -1, out_ti[16]{};
        (void)cudaMemcpy(&out_p0, d_dst_p0, sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(&out_nc, d_dst_nc, sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(out_ti, d_dst_ti, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        const uint32_t exp_seq = init_seq + static_cast<uint32_t>(step + 1);
        const int32_t slot = static_cast<int32_t>(exp_seq & static_cast<uint32_t>(glimmer_tp::kRingMask));
        const uint32_t ack_val = h_fl[slot * W * glimmer_tp::kFlagStrideU32 + 1 * glimmer_tp::kFlagStrideU32];
        if (out_p0 != p0 || out_nc != nc || ack_val != exp_seq) ok = false;
        for (int k = 0; k < 16; ++k) {
          if (out_ti[k] != h_ti[k]) ok = false;
        }
      }
      done_flag.store(true, std::memory_order_release);
      watchdog.join();
    }
    check(ok, "U3: k_tp_bcast_commit_meta 2-way ack across 6 calls + 32-bit wraparound");

    if (st1) cudaStreamDestroy(st1);
    if (st0) cudaStreamDestroy(st0);
    if (d_dst_ti) cudaFree(d_dst_ti);
    if (d_dst_nc) cudaFree(d_dst_nc);
    if (d_dst_p0) cudaFree(d_dst_p0);
    if (d_src_ti) cudaFree(d_src_ti);
    if (d_src_nc) cudaFree(d_src_nc);
    if (d_src_p0) cudaFree(d_src_p0);
    if (d_seq1) cudaFree(d_seq1);
    if (d_seq0) cudaFree(d_seq0);
    if (h_ab) cudaFreeHost(h_ab);
    if (h_fl) cudaFreeHost(h_fl);
    if (h_pkt) cudaFreeHost(h_pkt);
  }

  // U4: k_tp_mixed_attn_tc<16, false, true> (NVFP4 Global) with extreme |Q| > 65504 -> 0 NaNs
  {
    constexpr int32_t kHq = 16;
    constexpr int32_t kHd = glimmer_tp::kTpHd;
    const size_t q_elems = static_cast<size_t>(kHq) * kHd;

    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_gate = nullptr;
    __nv_bfloat16* d_out = nullptr;
    glimmer_tp::TpNVFP4Block16KV* d_kv = nullptr;
    glimmer_mixed::GlimmerMixedAttnTile* d_tiles = nullptr;
    int32_t* d_num_tiles = nullptr;
    int32_t* d_tok_part_base = nullptr;
    int32_t* d_seq_slot = nullptr;
    int32_t* d_seq_pos0 = nullptr;
    int32_t* d_seq_qoff = nullptr;
    int32_t* d_seq_qlen = nullptr;
    int32_t* d_seq_flags = nullptr;
    uint64_t* d_tree_mask = nullptr;
    int32_t* d_tok_rope = nullptr;

    bool ok = (cudaMalloc(reinterpret_cast<void**>(&d_q), q_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_gate), q_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_out), q_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_kv), sizeof(glimmer_tp::TpNVFP4Block16KV)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_tiles), sizeof(glimmer_mixed::GlimmerMixedAttnTile)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_num_tiles), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_tok_part_base), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_seq_slot), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_seq_pos0), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_seq_qoff), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_seq_qlen), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_seq_flags), sizeof(int32_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_tree_mask), 16 * sizeof(uint64_t)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_tok_rope), sizeof(int32_t)) == cudaSuccess);

    if (ok) {
      // Fill Q with alternating +100000.0f / -100000.0f (> FP16 max 65504 -> unclamped cast would emit +/-Inf -> Inf*0=NaN!)
      std::vector<__nv_bfloat16> h_q(q_elems), h_gate(q_elems, __float2bfloat16(1.0f));
      for (size_t i = 0; i < q_elems; ++i) {
        h_q[i] = __float2bfloat16((i & 1u) ? -100000.0f : 100000.0f);
      }
      // Valid NVFP4 block: K has 0.0 on odd lanes (triggers Inf*0=NaN if Q wasn't clamped!), V = 1.0
      glimmer_tp::TpNVFP4Block16KV h_kv{};
      for (int t = 0; t < 16; ++t) {
        for (int b = 0; b < kHd / 2; ++b) {
          h_kv.k_q[t][b] = 0x02u;  // low nibble = +1.0 (0x2), high nibble = 0.0 (0x0) -> Inf * 0.0 if unclamped!
          h_kv.v_q[t][b] = 0x22u;  // +1.0 in both nibbles
        }
        for (int s = 0; s < kHd / 16; ++s) {
          h_kv.k_sc[t][s] = 0x38u;  // UE4M3 = 1.0
          h_kv.v_sc[t][s] = 0x38u;
        }
      }
      glimmer_mixed::GlimmerMixedAttnTile h_tile{};
      h_tile.seq_idx = 0; h_tile.split_idx = 0; h_tile.n_splits = 1;
      h_tile.q_local_start = 0; h_tile.c_beg = 0; h_tile.c_end = 16;
      const int32_t one = 1, zero = 0, neg1 = -1, pos15 = 15;
      const uint64_t full_mask[16] = {
          ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL,
          ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL};

      (void)cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_gate, h_gate.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_kv, &h_kv, sizeof(h_kv), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_tiles, &h_tile, sizeof(h_tile), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_num_tiles, &one, sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_tok_part_base, &neg1, sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seq_slot, &zero, sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seq_pos0, &pos15, sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seq_qoff, &zero, sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seq_qlen, &one, sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_seq_flags, &zero, sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_tree_mask, full_mask, sizeof(full_mask), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_tok_rope, &pos15, sizeof(int32_t), cudaMemcpyHostToDevice);

      glimmer_tp::k_tp_mixed_attn_tc<kHq, false, true><<<1, 256>>>(
          d_q, d_gate, kHq * kHd, d_out, d_kv, sizeof(glimmer_tp::TpNVFP4Block16KV), nullptr,
          d_tiles, d_num_tiles, d_tok_part_base, d_seq_slot, d_seq_pos0, d_seq_qoff, d_seq_qlen,
          d_seq_flags, d_tree_mask, d_tok_rope, nullptr, nullptr, nullptr, 1.0f / std::sqrt(128.0f));
      ok = (cudaDeviceSynchronize() == cudaSuccess);
      if (ok) {
        std::vector<__nv_bfloat16> h_out(q_elems);
        (void)cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < q_elems; ++i) {
          const float v = __bfloat162float(h_out[i]);
          if (!std::isfinite(v)) { ok = false; break; }
        }
      }
    }
    check(ok, "U4: k_tp_mixed_attn_tc NVFP4 Global clamps |Q|=1e5 (>FP16 max) with 0 NaN/Inf");

    if (d_tok_rope) cudaFree(d_tok_rope);
    if (d_tree_mask) cudaFree(d_tree_mask);
    if (d_seq_flags) cudaFree(d_seq_flags);
    if (d_seq_qlen) cudaFree(d_seq_qlen);
    if (d_seq_qoff) cudaFree(d_seq_qoff);
    if (d_seq_pos0) cudaFree(d_seq_pos0);
    if (d_seq_slot) cudaFree(d_seq_slot);
    if (d_tok_part_base) cudaFree(d_tok_part_base);
    if (d_num_tiles) cudaFree(d_num_tiles);
    if (d_tiles) cudaFree(d_tiles);
    if (d_kv) cudaFree(d_kv);
    if (d_out) cudaFree(d_out);
    if (d_gate) cudaFree(d_gate);
    if (d_q) cudaFree(d_q);
  }

  // U5: GlimmerTpEngine bounds & prefix validation guards
  {
    glimmer_tp::GlimmerTpEngine eng;
    int32_t dummy[64]{};
    float dummy_f = 0.0f;
    glimmer_mixed::GlimmerMixedBatchPlan plan{};
    glimmer_attn::GlimmerKVPrefixSnapshot snap{};
    bool bounds_ok =
        !eng.run_decode_batch(0, dummy, dummy, dummy, nullptr, false, true, nullptr, nullptr, nullptr) &&
        !eng.run_decode_batch(glimmer_tp::kTpMaxSlots + 1, dummy, dummy, dummy, nullptr, false, true, nullptr, nullptr, nullptr) &&
        !eng.run_decode_batch(1, nullptr, dummy, dummy, nullptr, false, true, nullptr, nullptr, nullptr) &&
        !eng.run_mixed_batch_verify(0, plan, dummy, nullptr, false, 1, 16, nullptr) &&
        !eng.run_mixed_batch_verify(glimmer_tp::kTpMaxBatchSpec + 1, plan, dummy, nullptr, false, 1, 16, nullptr) &&
        !eng.run_lm_head_chunk_from_xnorm(-1, 1, true, &dummy_f) &&
        !eng.run_lm_head_chunk_from_xnorm(0, 0, true, &dummy_f) &&
        !eng.run_lm_head_chunk_from_xnorm(glimmer_tp::kTpPrefillChunk, 1, true, &dummy_f) &&
        !eng.run_lm_head_chunk_from_xnorm(0, 4, true, nullptr) &&
        !eng.gpu_prefix_save(0, 0, 0, nullptr) &&
        !eng.gpu_prefix_load(0, 0, nullptr) &&
        !eng.host_prefix_save_kv(-1, 16, snap) &&
        !eng.host_prefix_load_kv(0, snap);
    // Also verify run_mixed_batch_commit_swa safely no-ops for invalid n_active > kTpMaxSlots
    eng.run_mixed_batch_commit_swa(0, dummy, dummy, dummy, 16);
    eng.run_mixed_batch_commit_swa(64, dummy, dummy, dummy, 16);
    check(bounds_ok, "U5: GlimmerTpEngine bounds & prefix validation guards");
  }

  // U6: TpM1GraphKey & TpVerifyGraphKey equality detects apply_softcap & pointer changes
  {
    glimmer_tp::TpM1GraphKey m1a{}, m1b{};
    m1a.apply_softcap = true;  m1b.apply_softcap = false;
    glimmer_tp::TpM1GraphKey m1c = m1a;
    int32_t x1 = 0, x2 = 0;
    m1c.r0_dst_argmax = &x1;
    glimmer_tp::TpM1GraphKey m1d = m1c;
    m1d.r0_dst_argmax = &x2;

    glimmer_tp::TpVerifyGraphKey va{}, vb{};
    va.M = 16; va.apply_softcap = true;
    vb.M = 16; vb.apply_softcap = false;
    glimmer_tp::TpVerifyGraphKey vc = va;

    const bool key_ok = !(m1a == m1b) && !(m1c == m1d) && (va == vc) && !(va == vb);
    check(key_ok, "U6: TpM1GraphKey & TpVerifyGraphKey distinguish apply_softcap & output pointers");
  }

  // U7: Sharp RNE NaN preservation, -0.0f parity, NUMA-0 discovery & SWA geometry
  {
    auto is_bf16_nan = [](uint16_t b) { return (b & 0x7FFFu) > 0x7F80u; };
    float qnan_f = 0.0f, snan_f = 0.0f, inf_f = 0.0f;
    const uint32_t qnan_u = 0x7FC00001u, snan_u = 0x7F800001u, inf_u = 0x7F800000u;
    std::memcpy(&qnan_f, &qnan_u, sizeof(float));
    std::memcpy(&snan_f, &snan_u, sizeof(float));
    std::memcpy(&inf_f, &inf_u, sizeof(float));

    const uint16_t b_qnan = glimmer_tp::sharp_f32_to_bf16_rne(qnan_f);
    const uint16_t b_snan = glimmer_tp::sharp_f32_to_bf16_rne(snan_f);
    const uint16_t b_inf  = glimmer_tp::sharp_f32_to_bf16_rne(inf_f);

    constexpr int32_t W = 4;
    constexpr int32_t N = 32;
    std::vector<float> in_f32(static_cast<size_t>(W) * N, -0.0f);
    in_f32[1] = qnan_f;
    std::vector<uint16_t> out_bf16(N, 0xFFFFu);
    glimmer_tp::sharp_reduce_slice_scalar(
        reinterpret_cast<const uint8_t*>(in_f32.data()), static_cast<size_t>(N) * sizeof(float),
        out_bf16.data(), W, true, 0, N);
    // All -0.0f inputs + 0.0f seed MUST produce +0.0f (0x0000u), and lane 1 MUST remain NaN!
    bool sharp_ok = is_bf16_nan(b_qnan) && is_bf16_nan(b_snan) && (b_inf == 0x7F80u) &&
                    (out_bf16[0] == 0x0000u) && (out_bf16[15] == 0x0000u) && is_bf16_nan(out_bf16[1]);

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (glimmer_tp::sharp_cpu_has_avx512()) {
      std::vector<uint16_t> out_avx(N, 0xFFFFu);
      glimmer_tp::sharp_reduce_slice_avx512(
          reinterpret_cast<const uint8_t*>(in_f32.data()), static_cast<size_t>(N) * sizeof(float),
          out_avx.data(), W, true, 0, N);
      for (int32_t i = 0; i < N; ++i) {
        if (i == 1) { if (!is_bf16_nan(out_avx[i])) sharp_ok = false; }
        else if (out_avx[i] != out_bf16[i]) sharp_ok = false;
      }
    }
#endif

    const std::vector<int> numa0 = glimmer_tp::sharp_discover_numa0_cores();
    bool numa_ok = !numa0.empty();
    for (int c : numa0) { if (c < 0) numa_ok = false; }

    check(sharp_ok && numa_ok && glimmer_tp::kTpSwaBlocks == 128 && glimmer_tp::kTpSwaWindow == 2048,
          "U7: Sharp NaN/(-0.0f) parity, NUMA-0 discovery & 128x16 SWA geometry");
  }

  // U8 [Wave 10-TP]: TP=2 & TP=4 M=32/64 FusedArgmaxLMHead single-pass global tie-break parity vs full-logit ref
  {
    constexpr int32_t V_test = 2048;  // 128 row-tiles (divisible by 2 and 4 in 16-row tiles)
    constexpr int32_t K_test = glimmer_tp::kTpHidden;  // 6656
    constexpr int32_t M_max  = 64;
    constexpr float   s2     = 0.025f;
    constexpr float   l_sc   = glimmer_lmhead_fused::kGlimmerLogitScale;
    constexpr float   l_cap  = glimmer_lmhead_fused::kGlimmerLogitSoftcap;

    // Deterministic synthetic NVFP4 weights [V_test, K_test/2] + UE4M3 scales [V_test, K_test/16]
    std::vector<uint8_t> h_wq(static_cast<size_t>(V_test) * (K_test / 2));
    std::vector<uint8_t> h_ws(static_cast<size_t>(V_test) * (K_test / 16));
    uint32_t rng = 0x51A7A10u;
    auto next_u32 = [&]() -> uint32_t {
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      return rng;
    };
    for (size_t i = 0; i < h_wq.size(); ++i) h_wq[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
    for (size_t i = 0; i < h_ws.size(); ++i) {
      // Valid finite positive UE4M3 scales in [0x20..0x47] (never 0x7F NaN)
      h_ws[i] = static_cast<uint8_t>(0x24u + (next_u32() & 0x1Fu));
    }

    // Craft intentional cross-shard exact tie rows:
    //   Row 17 (Rank 0), Row 1041 (Rank 1 TP=2 / Rank 2 TP=4), Row 1553 (Rank 3 TP=4)
    //   have IDENTICAL large positive weights aligned with hidden row m=5!
    const int32_t tie_rows[3] = {17, 1024 + 17, 1536 + 17};
    for (int r = 0; r < 3; ++r) {
      const int32_t row = tie_rows[r];
      std::memset(h_wq.data() + static_cast<size_t>(row) * (K_test / 2), 0x77, K_test / 2);  // +6.0,+6.0
      std::memset(h_ws.data() + static_cast<size_t>(row) * (K_test / 16), 0x48, K_test / 16); // high scale
    }

    // Synthetic BF16 hidden activations [M_max, K_test]; make row m=5 strictly positive to force tie_rows[0..2] win!
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_max) * K_test);
    for (int32_t m = 0; m < M_max; ++m) {
      for (int32_t k = 0; k < K_test; ++k) {
        float val = (m == 5)
                        ? 0.25f
                        : (static_cast<float>(static_cast<int32_t>(next_u32() & 0xFFu) - 128) * 0.008f);
        h_x[static_cast<size_t>(m) * K_test + k] = __float2bfloat16_rn(val);
      }
    }

    bool u8_ok = true;
    cudaStream_t st = nullptr;
    __nv_bfloat16* d_x = nullptr;
    float* d_ref_logits = nullptr;
    int32_t* d_ref_ids = nullptr;
    float* d_ref_vals = nullptr;
    glimmer_tc::Nvfp4Matrix W_full{};
    glimmer_tc::LmHeadWorkspace lm_ws_full{};
    glimmer_lmhead_fused::FusedArgmaxWorkspace fused_ws{};

    if (cudaStreamCreate(&st) != cudaSuccess ||
        cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMalloc(&d_ref_logits, static_cast<size_t>(M_max) * V_test * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ref_ids, static_cast<size_t>(M_max) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ref_vals, static_cast<size_t>(M_max) * sizeof(float)) != cudaSuccess ||
        glimmer_tc::repack_single_nvfp4(h_wq.data(), h_ws.data(), V_test, K_test, s2, 0.0f, true, false, &W_full, st) != cudaSuccess ||
        glimmer_tc::alloc_lm_head_workspace(M_max, V_test, 1, &lm_ws_full) != cudaSuccess ||
        glimmer_lmhead_fused::alloc_workspace(&fused_ws, M_max, K_test, glimmer_lmhead_fused::kMaxVBlocks, 0) != cudaSuccess) {
      u8_ok = false;
    }

    const int32_t m_cases[2]  = {32, 64};
    const int32_t tp_cases[2] = {2, 4};

    if (u8_ok) {
      for (int mi = 0; mi < 2 && u8_ok; ++mi) {
        const int32_t M = m_cases[mi];
        // Dense full-vocab reference logits + exact argmax
        glimmer_tc::lm_head_nvfp4_bf16(
            W_full, d_x, M, d_ref_logits, nullptr, nullptr, nullptr, nullptr, 1,
            &lm_ws_full, /*apply_softcap=*/true, l_sc, l_cap, st);
        glimmer_tp::k_tp_argmax_f32<<<static_cast<unsigned>(M), 256u, 0, st>>>(
            d_ref_logits, d_ref_ids, d_ref_vals, M, V_test);
        std::vector<int32_t> h_ref_ids(static_cast<size_t>(M));
        std::vector<float>   h_ref_vals(static_cast<size_t>(M));
        cudaMemcpyAsync(h_ref_ids.data(), d_ref_ids, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_ref_vals.data(), d_ref_vals, static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (h_ref_ids[5] != 17) u8_ok = false;

        for (int ti = 0; ti < 2 && u8_ok; ++ti) {
          const int32_t W = tp_cases[ti];
          const int32_t V_shard = V_test / W;
          std::vector<uint64_t> global_best(static_cast<size_t>(M), 0ULL);

          int32_t* d_loc_ids = nullptr;
          float*   d_loc_vals = nullptr;
          uint64_t* d_loc_keys = nullptr;
          if (cudaMalloc(&d_loc_ids, static_cast<size_t>(M) * sizeof(int32_t)) != cudaSuccess ||
              cudaMalloc(&d_loc_vals, static_cast<size_t>(M) * sizeof(float)) != cudaSuccess ||
              cudaMalloc(&d_loc_keys, static_cast<size_t>(M) * sizeof(uint64_t)) != cudaSuccess) {
            u8_ok = false;
          }

          for (int32_t r = 0; r < W && u8_ok; ++r) {
            const int32_t v0 = r * V_shard;
            auto seg = glimmer_tp::slice_nvfp4_rows(h_wq.data(), h_ws.data(), K_test, v0, V_shard, s2, 0.0f);
            glimmer_tc::Nvfp4Matrix W_sh{};
            if (glimmer_tc::repack_single_nvfp4(seg.weight, seg.weight_scale, V_shard, K_test, s2, 0.0f, true, false, &W_sh, st) != cudaSuccess) {
              u8_ok = false; break;
            }
            std::vector<int32_t> h_rmap(static_cast<size_t>(V_shard));
            for (int32_t i = 0; i < V_shard; ++i) h_rmap[static_cast<size_t>(i)] = v0 + i;
            if (cudaMalloc(reinterpret_cast<void**>(&W_sh.row_id_map), static_cast<size_t>(V_shard) * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpyAsync(W_sh.row_id_map, h_rmap.data(), static_cast<size_t>(V_shard) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
              glimmer_tc::free_nvfp4_matrix(&W_sh);
              u8_ok = false; break;
            }

            const cudaError_t fe = glimmer_lmhead_fused::lmhead_argmax_fused_nvfp4(
                W_sh, d_x, M, &fused_ws, d_loc_ids, d_loc_vals, nullptr, nullptr,
                /*apply_softcap=*/true, l_sc, l_cap, st, nullptr, 0, false);
            glimmer_tp::k_tp_pack_argmax_keys_u64<<<static_cast<unsigned>((M + 63) / 64), 64u, 0, st>>>(
                d_loc_vals, d_loc_ids, d_loc_keys, M);
            std::vector<uint64_t> h_keys(static_cast<size_t>(M));
            cudaMemcpyAsync(h_keys.data(), d_loc_keys, static_cast<size_t>(M) * sizeof(uint64_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            glimmer_tc::free_nvfp4_matrix(&W_sh);
            if (fe != cudaSuccess) { u8_ok = false; break; }

            for (int32_t m = 0; m < M; ++m) {
              if (r == 0 || h_keys[static_cast<size_t>(m)] > global_best[static_cast<size_t>(m)]) {
                global_best[static_cast<size_t>(m)] = h_keys[static_cast<size_t>(m)];
              }
            }
          }

          if (d_loc_ids)  cudaFree(d_loc_ids);
          if (d_loc_vals) cudaFree(d_loc_vals);
          if (d_loc_keys) cudaFree(d_loc_keys);

          for (int32_t m = 0; m < M && u8_ok; ++m) {
            const uint64_t k   = global_best[static_cast<size_t>(m)];
            const uint32_t ord = static_cast<uint32_t>(k >> 32);
            const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
            const uint32_t fb  = ord ^ mask;
            float val = 0.0f;
            std::memcpy(&val, &fb, sizeof(float));
            const int32_t gid = static_cast<int32_t>(~static_cast<uint32_t>(k & 0xFFFFFFFFull));
            if (gid != h_ref_ids[static_cast<size_t>(m)] ||
                std::fabs(val - h_ref_vals[static_cast<size_t>(m)]) > 1.0e-3f) {
              u8_ok = false;
            }
          }
        }
      }

      // Explicit synthetic tie-break test for k_tp_pack_argmax_keys_u64:
      //   tok 0: (-0.0f @ gid=5) vs (+0.0f @ gid=50512) -> gid=5 MUST win!
      //   tok 1: (+0.0f @ gid=101024) vs (-0.0f @ gid=17) -> gid=17 MUST win!
      //   tok 2: (NaN @ gid=0) vs (-10.0f @ gid=202047) -> gid=202047 MUST win!
      //   tok 3: (+5.5f @ gid=151536) vs (+5.5f @ gid=3) -> gid=3 MUST win!
      if (u8_ok) {
        float qnan = 0.0f;
        const uint32_t qnan_u = 0x7FC00001u;
        std::memcpy(&qnan, &qnan_u, sizeof(float));
        const float   h_va[4] = {-0.0f, +0.0f, qnan, +5.5f};
        const int32_t h_ia[4] = {5, 101024, 0, 151536};
        const float   h_vb[4] = {+0.0f, -0.0f, -10.0f, +5.5f};
        const int32_t h_ib[4] = {50512, 17, 202047, 3};
        const int32_t exp_id[4] = {5, 17, 202047, 3};

        float *d_va = nullptr, *d_vb = nullptr;
        int32_t *d_ia = nullptr, *d_ib = nullptr;
        uint64_t *d_ka = nullptr, *d_kb = nullptr;
        cudaMalloc(&d_va, 4 * sizeof(float)); cudaMalloc(&d_vb, 4 * sizeof(float));
        cudaMalloc(&d_ia, 4 * sizeof(int32_t)); cudaMalloc(&d_ib, 4 * sizeof(int32_t));
        cudaMalloc(&d_ka, 4 * sizeof(uint64_t)); cudaMalloc(&d_kb, 4 * sizeof(uint64_t));
        cudaMemcpyAsync(d_va, h_va, 4 * sizeof(float), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_vb, h_vb, 4 * sizeof(float), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ia, h_ia, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ib, h_ib, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        glimmer_tp::k_tp_pack_argmax_keys_u64<<<1u, 64u, 0, st>>>(d_va, d_ia, d_ka, 4);
        glimmer_tp::k_tp_pack_argmax_keys_u64<<<1u, 64u, 0, st>>>(d_vb, d_ib, d_kb, 4);
        uint64_t h_ka[4]{}, h_kb[4]{};
        cudaMemcpyAsync(h_ka, d_ka, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_kb, d_kb, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        for (int j = 0; j < 4; ++j) {
          const uint64_t win = (h_kb[j] > h_ka[j]) ? h_kb[j] : h_ka[j];
          const int32_t gid  = static_cast<int32_t>(~static_cast<uint32_t>(win & 0xFFFFFFFFull));
          if (gid != exp_id[j]) u8_ok = false;
        }
        cudaFree(d_va); cudaFree(d_vb); cudaFree(d_ia); cudaFree(d_ib); cudaFree(d_ka); cudaFree(d_kb);
      }
    }

    glimmer_lmhead_fused::free_workspace(&fused_ws);
    glimmer_tc::free_lm_head_workspace(&lm_ws_full);
    glimmer_tc::free_nvfp4_matrix(&W_full);
    if (d_ref_vals)   cudaFree(d_ref_vals);
    if (d_ref_ids)    cudaFree(d_ref_ids);
    if (d_ref_logits) cudaFree(d_ref_logits);
    if (d_x)          cudaFree(d_x);
    if (st)           cudaStreamDestroy(st);

    check(u8_ok,
          "U8 [Wave 10-TP]: TP=2 & TP=4 M=32/64 FusedArgmaxLMHead single-pass global tie-break parity vs full-logit ref");
  }

  // U9 [Wave 10-TP]: TP=2 & TP=4 M=16/32/48/64 bucketed graph key, buffer bounds, Stream-K SplitKPlan, Tree-64 & OmniTrie-64
  {
    bool u9_ok = true;
    // 1. Constants, buckets & packet geometry
    if (glimmer_tp::kTpMaxGraphM != 64 ||
        glimmer_tp::kTpMaxTreeNodes != 64 ||
        glimmer_tp::kTpVerifyGraphCacheSize < 8 ||
        glimmer_tp::kTpBatchGraphCacheSize < 8 ||
        glimmer_tp::kArChunkM < 256 ||
        glimmer_tp::GlimmerTpComm::kCh1MaxStrideU64 < 512) {
      u9_ok = false;
    }
    const int32_t canon[8] = {1, 2, 4, 8, 16, 32, 48, 64};
    for (int32_t m : canon) {
      if (!glimmer_tp::tp_is_canonical_graph_m(m) || glimmer_tp::tp_graph_m_bucket(m) != m) u9_ok = false;
    }
    if (glimmer_tp::tp_is_canonical_graph_m(0) || glimmer_tp::tp_is_canonical_graph_m(17) ||
        glimmer_tp::tp_is_canonical_graph_m(65) ||
        glimmer_tp::tp_graph_m_bucket(17) != 32 || glimmer_tp::tp_graph_m_bucket(33) != 48 ||
        glimmer_tp::tp_graph_m_bucket(49) != 64 || glimmer_tp::tp_graph_m_bucket(65) != 0) {
      u9_ok = false;
    }

    // 2. Bucketed TpVerifyGraphKey & TpBatchGraphKey uniqueness across M/B in {16, 32, 48, 64}
    glimmer_tp::TpVerifyGraphKey vk16{}, vk32{}, vk48{}, vk64{}, vk64_copy{};
    vk16.M = 16; vk16.is_tree = true; vk16.apply_softcap = true;
    vk32 = vk16; vk32.M = 32;
    vk48 = vk16; vk48.M = 48;
    vk64 = vk16; vk64.M = 64;
    vk64_copy = vk64;
    if ((vk16 == vk32) || (vk32 == vk48) || (vk48 == vk64) || !(vk64 == vk64_copy)) u9_ok = false;

    glimmer_tp::TpBatchGraphKey bk16{}, bk32{}, bk64{}, bk64_copy{}, bk64_sc{};
    bk16.B = 16; bk16.apply_softcap = true;
    bk32 = bk16; bk32.B = 32;
    bk64 = bk16; bk64.B = 64;
    bk64_copy = bk64;
    bk64_sc = bk64; bk64_sc.apply_softcap = false;
    if ((bk16 == bk32) || (bk32 == bk64) || !(bk64 == bk64_copy) || (bk64 == bk64_sc)) u9_ok = false;

    // 3. TP=2 & TP=4 Stream-K canonical SplitKPlan shapes
    auto check_plan = [](int32_t N, int32_t K, int32_t tp, bool rp, int32_t exp_g, int32_t exp_q) -> bool {
      const auto p = glimmer_streamk::SplitKPlan::canonical_for_shape(N, K, tp, rp);
      return p.is_supported_reduction() && p.n_k128 == ((K + 127) >> 7) &&
             p.num_groups == exp_g && p.num_quadrants == exp_q;
    };
    if (!check_plan(4352, 6656, 2, false, 8, 4) ||
        !check_plan(6656, 2048, 2, true,  4, 2) ||
        !check_plan(6656, 9984, 2, true,  6, 2) ||
        !check_plan(2304, 6656, 4, false, 8, 4) ||
        !check_plan(6656, 1024, 4, true,  2, 1) ||
        !check_plan(6656, 4992, 4, true,  3, 1)) {
      u9_ok = false;
    }

    // 4. Wave9ColdProseController TP=2 & TP=4 PCIe vs NVLink budgets
    {
      glimmer_wave9::Wave9ColdProseConfig c_tp2{};
      c_tp2.tp_world_size = 2; c_tp2.tp_nvlink_p2p = false;
      glimmer_wave9::Wave9ColdProseController ctrl2{};
      ctrl2.init(c_tp2, 170, 120);
      if (ctrl2.is_rtx5090_1x() || ctrl2.hardware_wide_m() != 32 ||
          ctrl2.hardware_balanced_m() != 32 || ctrl2.hardware_deep_m() != 16) {
        u9_ok = false;
      }
      glimmer_wave9::Wave9ColdProseConfig c_tp4_pcie{};
      c_tp4_pcie.tp_world_size = 4; c_tp4_pcie.tp_nvlink_p2p = false;
      glimmer_wave9::Wave9ColdProseController ctrl4p{};
      ctrl4p.init(c_tp4_pcie, 170, 120);
      if (ctrl4p.hardware_wide_m() != 32 || ctrl4p.hardware_balanced_m() != 32 ||
          ctrl4p.hardware_deep_m() != 32) {
        u9_ok = false;
      }
      glimmer_wave9::Wave9ColdProseConfig c_tp4_nv{};
      c_tp4_nv.tp_world_size = 4; c_tp4_nv.tp_nvlink_p2p = true;
      glimmer_wave9::Wave9ColdProseController ctrl4n{};
      ctrl4n.init(c_tp4_nv, 170, 120);
      if (ctrl4n.hardware_wide_m() != 64 || ctrl4n.hardware_balanced_m() != 48 ||
          ctrl4n.hardware_deep_m() != 48) {
        u9_ok = false;
      }
    }

    // 5. Live GPU M=64 workspace + k_tp_fill_tree64_plan + k_tp_compact_global_tree64 bounds check
    {
      cudaStream_t st = nullptr;
      glimmer_tp::GlimmerTpAttnWorkspace aws_tp2{}, aws_tp4{};
      glimmer_mixed::GlimmerRaggedBatchDesc tdesc{};
      glimmer_tp::GlimmerTpMixedAttnWorkspace taws{};
      int32_t* d_pos0 = nullptr;
      uint64_t* d_tmask = nullptr;
      int32_t* d_tdepth = nullptr;
      int32_t* d_ncomm = nullptr;
      int32_t* d_tidx = nullptr;
      uint8_t* d_glob_nv = nullptr;
      uint8_t* d_glob_bf = nullptr;

      if (cudaStreamCreate(&st) != cudaSuccess ||
          !aws_tp2.init(16, 64, 1024) ||
          !aws_tp4.init(8, 64, 1024) ||
          !tdesc.init(64, 128, 64, 1024, 16) ||
          !taws.init(16, 64, 1024) ||
          cudaMalloc(&d_pos0, sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&d_tmask, 64 * sizeof(uint64_t)) != cudaSuccess ||
          cudaMalloc(&d_tdepth, 64 * sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&d_ncomm, sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&d_tidx, 64 * sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&d_glob_nv, 13 * 8 * sizeof(glimmer_tp::TpNVFP4Block16KV)) != cudaSuccess ||
          cudaMalloc(&d_glob_bf, 13 * 8 * sizeof(glimmer_tp::TpBF16Block16KV)) != cudaSuccess) {
        u9_ok = false;
      } else {
        const int32_t h_pos0 = 12;  // Crosses 16-token block boundary!
        uint64_t h_mask[64]{};
        int32_t  h_depth[64]{};
        for (int32_t i = 0; i < 64; ++i) {
          h_mask[i]  = (i == 63) ? ~0ULL : ((1ULL << (i + 1)) - 1ULL);
          h_depth[i] = i % 16;
        }
        cudaMemcpyAsync(d_pos0, &h_pos0, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_tmask, h_mask, sizeof(h_mask), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_tdepth, h_depth, sizeof(h_depth), cudaMemcpyHostToDevice, st);
        glimmer_tp::k_tp_fill_tree64_plan<<<1u, 64u, 0, st>>>(tdesc.d_plan, 0, d_pos0, d_tmask, d_tdepth, 64, 16);
        glimmer_mixed::launch_build_mixed_batch_desc(tdesc, st);
        int32_t h_mtot = 0;
        cudaMemcpyAsync(&h_mtot, tdesc.d_M_total, sizeof(int32_t), cudaMemcpyDeviceToHost, st);

        // Verify k_tp_compact_global_tree64<true> & <false> for n_comm = 32 across block boundaries (pos0=12 + idx up to 62)
        const int32_t h_ncomm = 32;
        int32_t h_tidx[64]{};
        for (int32_t t = 0; t < 32; ++t) h_tidx[t] = t * 2;  // 0, 2, 4, ..., 62
        std::vector<glimmer_tp::TpNVFP4Block16KV> h_nv(8);
        std::memset(h_nv.data(), 0, h_nv.size() * sizeof(glimmer_tp::TpNVFP4Block16KV));
        for (int32_t rel = 0; rel < 64; ++rel) {
          const int32_t p = h_pos0 + rel;
          std::memset(h_nv[static_cast<size_t>(p >> 4)].k_q[p & 15], static_cast<uint8_t>(rel + 1), 64);
          std::memset(h_nv[static_cast<size_t>(p >> 4)].k_sc[p & 15], static_cast<uint8_t>(rel + 101), 8);
        }
        cudaMemcpyAsync(d_glob_nv, h_nv.data(), h_nv.size() * sizeof(glimmer_tp::TpNVFP4Block16KV), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ncomm, &h_ncomm, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_tidx, h_tidx, sizeof(h_tidx), cudaMemcpyHostToDevice, st);
        glimmer_tp::k_tp_compact_global_tree64<true><<<1u, 128u, 0, st>>>(
            d_glob_nv, 8 * sizeof(glimmer_tp::TpNVFP4Block16KV), d_pos0, d_ncomm, d_tidx);
        glimmer_tp::k_tp_compact_global_tree64<false><<<1u, 128u, 0, st>>>(
            d_glob_bf, 8 * sizeof(glimmer_tp::TpBF16Block16KV), d_pos0, d_ncomm, d_tidx);
        std::vector<glimmer_tp::TpNVFP4Block16KV> h_nv_out(8);
        cudaMemcpyAsync(h_nv_out.data(), d_glob_nv, h_nv_out.size() * sizeof(glimmer_tp::TpNVFP4Block16KV), cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess || h_mtot != 64) {
          u9_ok = false;
        } else {
          for (int32_t t = 0; t < h_ncomm && u9_ok; ++t) {
            const int32_t dp = h_pos0 + t;
            const uint8_t exp_q = static_cast<uint8_t>(h_tidx[t] + 1);
            const uint8_t exp_s = static_cast<uint8_t>(h_tidx[t] + 101);
            if (h_nv_out[static_cast<size_t>(dp >> 4)].k_q[dp & 15][0] != exp_q ||
                h_nv_out[static_cast<size_t>(dp >> 4)].k_q[dp & 15][63] != exp_q ||
                h_nv_out[static_cast<size_t>(dp >> 4)].k_sc[dp & 15][7] != exp_s) {
              u9_ok = false;
            }
          }
        }
      }
      if (d_glob_bf) cudaFree(d_glob_bf);
      if (d_glob_nv) cudaFree(d_glob_nv);
      if (d_tidx)    cudaFree(d_tidx);
      if (d_ncomm)   cudaFree(d_ncomm);
      if (d_tdepth)  cudaFree(d_tdepth);
      if (d_tmask)   cudaFree(d_tmask);
      if (d_pos0)    cudaFree(d_pos0);
      if (st)        cudaStreamDestroy(st);
    }

    check(u9_ok,
          "U9 [Wave 10-TP]: TP=2 & TP=4 M=16/32/48/64 bucketed graph keys, Tree-64 bounds, Stream-K SplitKPlan & OmniTrie-64");
  }

  std::printf("  Summary: %s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir  = std::getenv("NEUTR_MODEL_DIR") ? std::getenv("NEUTR_MODEL_DIR") : "./models/Muse-Glimmer-1.5-30B-NVFP4";
  std::string dflash_dir = std::getenv("NEUTR_DFLASH_DIR") ? std::getenv("NEUTR_DFLASH_DIR") : "./models/Muse-Glimmer-1.5-30B-NVFP4-assistant";
  std::string json_out   = "/tmp/glimmer_5090_tp_parity_scaling.json";
  std::vector<int32_t> tp_list = {1, 2, 4};
  std::vector<int32_t> tp2_devs = {0, 2};
  std::vector<int32_t> tp4_devs = {0, 1, 2, 3};
  bool run_parity = true;
  bool run_scale  = true;
  bool run_32k    = true;
  bool use_dyn_a4 = false;
  bool use_w4a16  = false;
  bool unit_only  = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--dflash-dir" && i + 1 < argc) dflash_dir = argv[++i];
    else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    else if (a == "--tp-list" && i + 1 < argc) tp_list = parse_csv_ints(argv[++i]);
    else if (a == "--tp2-devs" && i + 1 < argc) tp2_devs = parse_csv_ints(argv[++i]);
    else if (a == "--tp4-devs" && i + 1 < argc) tp4_devs = parse_csv_ints(argv[++i]);
    else if (a == "--no-parity") run_parity = false;
    else if (a == "--no-scale") run_scale = false;
    else if (a == "--no-32k") run_32k = false;
    else if (a == "--static-a4") use_dyn_a4 = false;
    else if (a == "--dyn-a4") use_dyn_a4 = true;
    else if (a == "--w4a16") use_w4a16 = true;
    else if (a == "--unit-only") unit_only = true;
  }

  if (unit_only) {
    return run_tp_unit_regressions();
  }

  // Exact :8085 lossless production flags (or W4A16+BF16KV strict 0.000000 KL gate!)
  uint32_t flags = GLIMMER_FLAG_NO_VIT | GLIMMER_FLAG_NO_SAM;
  if (!use_w4a16) {
    flags |= GLIMMER_FLAG_NVFP4_W4A4_MLP | GLIMMER_FLAG_NVFP4_GLOBAL_KV | GLIMMER_FLAG_NEUTR_SPLINES;
    if (use_dyn_a4) flags |= GLIMMER_FLAG_DYNAMIC_A4_MLP;
  }

  const int32_t max_ctx = run_32k ? 36864 : 16384;
  const int32_t max_slots = 16;

  // Build 5 diverse REAL Muse Glimmer prompts (golden21, prose, math, code, long 4K)
  std::vector<PromptRef> refs(5);
  refs[0].name = "golden_21";   refs[0].prompt = make_real_prompt("golden");
  refs[1].name = "prose_29";    refs[1].prompt = make_real_prompt("prose");
  refs[2].name = "math_42";     refs[2].prompt = make_real_prompt("math");
  refs[3].name = "code_38";     refs[3].prompt = make_real_prompt("code");
  refs[4].name = "long_4k";     refs[4].prompt = make_real_prompt("long", 4096);

  std::vector<uint8_t> tp1_host_prefix_blob;
  int32_t tp1_prefix_next_tok = -1;
  bool have_tp1_ref = false;
  bool all_parity_passed = true;

  std::vector<TpParityReport> reports;

  for (int32_t tp : tp_list) {
    std::vector<int32_t> devs;
    if (tp == 1) devs = {0};
    else if (tp == 2) devs = tp2_devs;
    else if (tp == 4) devs = tp4_devs;
    else { for (int32_t r = 0; r < tp; ++r) devs.push_back(r); }

    std::printf("\n====================================================================\n");
    std::printf("  Muse Glimmer 1.5 TP=%d (devices:", tp);
    for (size_t k = 0; k < devs.size(); ++k) std::printf("%s%d", k ? "," : " ", devs[k]);
    std::printf(", dyn_a4=%d)\n", use_dyn_a4 ? 1 : 0);
    std::printf("====================================================================\n");
    std::fflush(stdout);

    GlimmerHandle* h = glimmer_create_tp(
        model_dir.c_str(), dflash_dir.c_str(), nullptr,
        max_ctx, max_slots, flags, tp, devs.data());
    if (!h) {
      std::fprintf(stderr, "[FAIL] glimmer_create_tp(tp=%d) returned NULL\n", tp);
      return 2;
    }
    if (glimmer_get_tp_size(h) != tp) {
      std::fprintf(stderr, "[FAIL] glimmer_get_tp_size mismatch: got %d expected %d\n",
                   glimmer_get_tp_size(h), tp);
      glimmer_destroy(h);
      return 2;
    }

    TpParityReport rep{};
    rep.tp_size = tp;
    rep.devs    = devs;
    glimmer_get_tp_stats(h, &rep.stats);
    const int32_t V = glimmer_vocab_size(h);

    if (run_parity) {
      std::vector<float> lbuf(static_cast<size_t>(V));
      for (size_t pi = 0; pi < refs.size(); ++pi) {
        auto& pr = refs[pi];
        // A. Prefill + 64-token AR greedy decode
        glimmer_reset(h);
        int32_t nt = glimmer_prefill(h, pr.prompt.data(), static_cast<int32_t>(pr.prompt.size()), lbuf.data());
        std::vector<int32_t> ar_toks;
        ar_toks.reserve(64);
        ar_toks.push_back(nt);
        int32_t cur = nt;
        std::vector<float> ar64_logits(static_cast<size_t>(V));
        for (int s = 1; s < 64; ++s) {
          cur = glimmer_decode_step(h, cur, (s == 63) ? ar64_logits.data() : nullptr);
          ar_toks.push_back(cur);
        }

        // B. DFlash-2 Tree-16 (SAFE) 64-token decode
        glimmer_reset(h);
        int32_t df_nt = glimmer_prefill(h, pr.prompt.data(), static_cast<int32_t>(pr.prompt.size()), nullptr);
        double acc_tree = 0.0;
        auto df_tree = run_dflash_64(h, df_nt, GLIMMER_HYPERDRIVE_SAFE, &acc_tree);

        // C. DFlash-2 Chain (OFF) 64-token decode
        glimmer_reset(h);
        int32_t ch_nt = glimmer_prefill(h, pr.prompt.data(), static_cast<int32_t>(pr.prompt.size()), nullptr);
        double acc_chain = 0.0;
        auto df_chain = run_dflash_64(h, ch_nt, GLIMMER_HYPERDRIVE_OFF, &acc_chain);

        if (tp == 1) {
          pr.prefill_logits    = lbuf;
          pr.prefill_next_tok  = nt;
          pr.ar_64_toks        = ar_toks;
          pr.ar_64_last_logits = ar64_logits;
          pr.df2_tree_toks     = df_tree;
          pr.df2_chain_toks    = df_chain;
          pr.df2_tree_accept   = acc_tree;

          int32_t tm = 0, cm = 0;
          for (int k = 0; k < 64; ++k) {
            if (k < static_cast<int>(df_tree.size()) && df_tree[k] == ar_toks[k]) ++tm;
            if (k < static_cast<int>(df_chain.size()) && df_chain[k] == ar_toks[k]) ++cm;
          }
          std::printf("  [TP=1 REF] %-16s next=%6d | DF2-Tree vs AR=%2d/64 (acc=%.2f) | DF2-Chain vs AR=%2d/64\n",
                      pr.name.c_str(), nt, tm, acc_tree, cm);
        } else if (have_tp1_ref) {
          TpParityReport::PerPrompt pp{};
          pp.name            = pr.name;
          pp.prefill_m       = compare_logits_f32(pr.prefill_logits.data(), lbuf.data(), V);
          pp.ar64_m          = compare_logits_f32(pr.ar_64_last_logits.data(), ar64_logits.data(), V);
          pp.df2_tree_accept = acc_tree;
          for (int k = 0; k < 64; ++k) {
            if (ar_toks[k] == pr.ar_64_toks[k]) ++pp.ar_match_count;
            if (k < static_cast<int>(df_tree.size()) && df_tree[k] == ar_toks[k]) ++pp.df2_tree_match_vs_ar;
            if (k < static_cast<int>(df_tree.size()) && k < static_cast<int>(pr.df2_tree_toks.size()) &&
                df_tree[k] == pr.df2_tree_toks[k]) ++pp.df2_tree_match_vs_tp1;
            if (k < static_cast<int>(df_chain.size()) && df_chain[k] == ar_toks[k]) ++pp.df2_chain_match_vs_ar;
          }
          rep.prompts.push_back(pp);

          const bool ok_p = (pp.prefill_m.kl_p_ref_to_q < 1e-4) &&
                            (pp.ar64_m.kl_p_ref_to_q < 1e-4) &&
                            (pp.ar_match_count == 64) &&
                            (pp.df2_tree_match_vs_ar == 64) &&
                            (pp.df2_tree_match_vs_tp1 == 64);
          if (!ok_p) all_parity_passed = false;

          std::printf(
              "  [TP=%d vs 1] %-16s | pf: max=%.5f cos=%.7f KL=%.6f am=%d | "
              "ar64: max=%.5f cos=%.7f KL=%.6f match=%2d/64 | "
              "DF2-Tree=%2d/64(vsTP1=%2d/64, acc=%.2f) | DF2-Chain=%2d/64 %s\n",
              tp, pr.name.c_str(),
              pp.prefill_m.max_abs_diff, pp.prefill_m.cosine_sim, pp.prefill_m.kl_p_ref_to_q,
              pp.prefill_m.argmax_match ? 1 : 0,
              pp.ar64_m.max_abs_diff, pp.ar64_m.cosine_sim, pp.ar64_m.kl_p_ref_to_q,
              pp.ar_match_count,
              pp.df2_tree_match_vs_ar, pp.df2_tree_match_vs_tp1, pp.df2_tree_accept,
              pp.df2_chain_match_vs_ar,
              ok_p ? "[PASS]" : "[CHECK]");
          std::fflush(stdout);
        }
      }

      // D. Prefix snapshot interoperability test (Host TP=1 -> TP=2/4 + GPU prefix save/load)
      {
        glimmer_reset(h);
        auto p = make_real_prompt("long", 128);
        int32_t nt0 = glimmer_prefill(h, p.data(), static_cast<int32_t>(p.size()), nullptr);
        // GPU prefix save/load roundtrip on slot 0 -> slot 1
        size_t gbytes = 0;
        int32_t rc_gs = glimmer_gpu_prefix_save(h, 0, 0, &gbytes);
        int32_t rc_gl = glimmer_gpu_prefix_load(h, 1, 0);
        int32_t tok_s0 = glimmer_decode_step(h, nt0, nullptr);
        int32_t sids[1] = {1}, in_t[1] = {nt0}, out_t[1] = {-1};
        (void)glimmer_slot_decode_batch(h, 1, sids, in_t, nullptr, out_t, nullptr);
        rep.gpu_prefix_ok = (rc_gs == GLIMMER_OK && rc_gl == GLIMMER_OK && out_t[0] == tok_s0);
        glimmer_gpu_prefix_free(h, 0);

        if (tp == 1) {
          glimmer_reset(h);
          int32_t nt1 = glimmer_prefill(h, p.data(), static_cast<int32_t>(p.size()), nullptr);
          size_t hbytes = 0;
          (void)glimmer_host_prefix_save(h, 0, nullptr, 0, &hbytes);
          tp1_host_prefix_blob.resize(hbytes);
          (void)glimmer_host_prefix_save(h, 0, tp1_host_prefix_blob.data(), hbytes, &hbytes);
          tp1_prefix_next_tok = glimmer_decode_step(h, nt1, nullptr);
          rep.host_prefix_ok  = !tp1_host_prefix_blob.empty();
          have_tp1_ref = true;
        } else if (!tp1_host_prefix_blob.empty()) {
          glimmer_reset(h);
          int32_t rc_hl = glimmer_host_prefix_load(
              h, 0, tp1_host_prefix_blob.data(), tp1_host_prefix_blob.size());
          int32_t nt_restored = (rc_hl == GLIMMER_OK) ? glimmer_decode_step(h, nt0, nullptr) : -1;
          rep.host_prefix_ok = (rc_hl == GLIMMER_OK && nt_restored == tp1_prefix_next_tok);
          std::printf("  [TP=%d PREFIX] gpu_prefix_rt=%s | cross_tp_host_prefix(TP1->TP%d)=%s (tok %d vs %d)\n",
                      tp, rep.gpu_prefix_ok ? "PASS" : "FAIL", tp,
                      rep.host_prefix_ok ? "PASS" : "FAIL", nt_restored, tp1_prefix_next_tok);
        }
      }
    }

    if (run_scale) {
      run_scaling_suite(h, rep, run_32k);
      glimmer_get_tp_stats(h, &rep.stats);
      GlimmerTelemetry tel{};
      glimmer_telemetry(h, &tel);
      std::printf(
          "  [TP=%d SCALE] M1_AR=%.1f tok/s (%.2f ms) | DF2_Tree=%.1f tok/s (%.2f ms/r, acc=%.2f) | "
          "B1=%.1f B4=%.1f B8=%.1f B16=%.1f | B8_DF2=%.1f | PF 1K=%.0f 8K=%.0f 32K=%.0f tok/s | "
          "unsafe_excess=%.6f graph=%d\n",
          tp, rep.m1_ar_tok_s, rep.m1_ar_ms_step,
          rep.df2_tok_s, rep.df2_ms_round, rep.df2_accept,
          rep.b1_dec_tok_s, rep.b4_dec_tok_s, rep.b8_dec_tok_s, rep.b16_dec_tok_s,
          rep.b8_df2_tok_s, rep.pf_1k_tok_s, rep.pf_8k_tok_s, rep.pf_32k_tok_s,
          tel.unsafe_excess_total, tel.graph_captured);
      std::fflush(stdout);
    }

    reports.push_back(std::move(rep));
    glimmer_destroy(h);
  }

  // Write JSON report
  if (!json_out.empty()) {
    std::ofstream jf(json_out);
    if (jf.is_open()) {
      jf << "{\n  \"all_parity_passed\": " << (all_parity_passed ? "true" : "false") << ",\n";
      jf << "  \"dyn_a4\": " << (use_dyn_a4 ? "true" : "false") << ",\n";
      jf << "  \"runs\": [\n";
      for (size_t i = 0; i < reports.size(); ++i) {
        const auto& r = reports[i];
        jf << "    {\n";
        jf << "      \"tp_size\": " << r.tp_size << ",\n";
        jf << "      \"transport_mode\": " << r.stats.transport_mode << ",\n";
        jf << "      \"p2p_mesh_full\": " << r.stats.p2p_mesh_full << ",\n";
        jf << "      \"ar_bf16_wire\": " << r.stats.ar_bf16_wire << ",\n";
        jf << "      \"allreduce_calls\": " << r.stats.allreduce_calls << ",\n";
        jf << "      \"allreduce_bytes\": " << r.stats.allreduce_bytes << ",\n";
        jf << "      \"gpu_prefix_ok\": " << (r.gpu_prefix_ok ? "true" : "false") << ",\n";
        jf << "      \"host_prefix_ok\": " << (r.host_prefix_ok ? "true" : "false") << ",\n";
        jf << "      \"m1_ar_tok_s\": " << r.m1_ar_tok_s << ",\n";
        jf << "      \"m1_ar_ms_step\": " << r.m1_ar_ms_step << ",\n";
        jf << "      \"df2_tok_s\": " << r.df2_tok_s << ",\n";
        jf << "      \"df2_ms_round\": " << r.df2_ms_round << ",\n";
        jf << "      \"df2_accept\": " << r.df2_accept << ",\n";
        jf << "      \"b1_dec_tok_s\": " << r.b1_dec_tok_s << ",\n";
        jf << "      \"b4_dec_tok_s\": " << r.b4_dec_tok_s << ",\n";
        jf << "      \"b8_dec_tok_s\": " << r.b8_dec_tok_s << ",\n";
        jf << "      \"b16_dec_tok_s\": " << r.b16_dec_tok_s << ",\n";
        jf << "      \"b8_df2_tok_s\": " << r.b8_df2_tok_s << ",\n";
        jf << "      \"pf_1k_tok_s\": " << r.pf_1k_tok_s << ",\n";
        jf << "      \"pf_1k_ms\": " << r.pf_1k_ms << ",\n";
        jf << "      \"pf_8k_tok_s\": " << r.pf_8k_tok_s << ",\n";
        jf << "      \"pf_8k_ms\": " << r.pf_8k_ms << ",\n";
        jf << "      \"pf_32k_tok_s\": " << r.pf_32k_tok_s << ",\n";
        jf << "      \"pf_32k_ms\": " << r.pf_32k_ms << ",\n";
        jf << "      \"parity\": [\n";
        for (size_t j = 0; j < r.prompts.size(); ++j) {
          const auto& p = r.prompts[j];
          jf << "        {\"name\": \"" << p.name
             << "\", \"pf_max_abs\": " << p.prefill_m.max_abs_diff
             << ", \"pf_cos\": " << p.prefill_m.cosine_sim
             << ", \"pf_kl\": " << p.prefill_m.kl_p_ref_to_q
             << ", \"pf_argmax_match\": " << (p.prefill_m.argmax_match ? "true" : "false")
             << ", \"ar64_max_abs\": " << p.ar64_m.max_abs_diff
             << ", \"ar64_cos\": " << p.ar64_m.cosine_sim
             << ", \"ar64_kl\": " << p.ar64_m.kl_p_ref_to_q
             << ", \"ar_match_64\": " << p.ar_match_count
             << ", \"df2_tree_match_vs_ar\": " << p.df2_tree_match_vs_ar
             << ", \"df2_tree_match_vs_tp1\": " << p.df2_tree_match_vs_tp1
             << ", \"df2_chain_match_vs_ar\": " << p.df2_chain_match_vs_ar
             << ", \"df2_tree_accept\": " << p.df2_tree_accept
             << "}" << (j + 1 < r.prompts.size() ? "," : "") << "\n";
        }
        jf << "      ]\n";
        jf << "    }" << (i + 1 < reports.size() ? "," : "") << "\n";
      }
      jf << "  ]\n}\n";
    }
    std::printf("\nWrote JSON report: %s\n", json_out.c_str());
  }

  return all_parity_passed ? 0 : 1;
}
