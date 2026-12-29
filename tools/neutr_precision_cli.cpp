// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_precision_cli.cpp — Zero-Dependency C++20 Offline Calibration & Planning
// CLI for NeuTR Engine NVFP4 Precision Recovery (`neutr_nvfp4_precision.hpp`)
// and Looped / Speculative Decoding Planning (`neutr_loop_spec.hpp`).
// =============================================================================
// Build:
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -Iengines/common \
//       tools/neutr_precision_cli.cpp -o neutr-precision-cli -lm
//
// Usage:
//   neutr-precision-cli --self-test
//   neutr-precision-cli uloop-plan [num_layers core_start core_end num_iters max_extra]
//   neutr-precision-cli loopkv-plan [num_loops num_layers max_damage]
//   neutr-precision-cli nvfp4-eval [M N K S]

#include "neutr_loop_spec.hpp"
#include "neutr_nvfp4_precision.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace {

int run_uloop_plan(int num_layers, int core_start, int core_end, int num_iters, int max_extra) {
  neutr::loopspec::ULoopConfig cfg{};
  cfg.num_layers            = num_layers;
  cfg.core_start            = core_start;
  cfg.core_end              = core_end;
  cfg.num_iterations        = num_iters;
  cfg.max_extra_layer_calls = max_extra;
  const auto schedules = neutr::loopspec::enumerate_uloop_schedules(cfg);
  std::printf("{\"count\":%zu,\"schedules\":[", schedules.size());
  for (size_t i = 0; i < schedules.size(); ++i) {
    if (i > 0) std::printf(",");
    std::printf("%s", schedules[i].to_json_string().c_str());
  }
  std::printf("]}\n");
  return schedules.empty() ? 1 : 0;
}

int run_loopkv_plan(int num_loops, int num_layers, double max_damage) {
  neutr::loopspec::LoopKVByteModel model{};
  model.num_loops  = num_loops;
  model.num_layers = num_layers;
  std::vector<neutr::loopspec::LoopKVCellProfile> profiles;
  profiles.reserve(static_cast<size_t>(num_loops) * static_cast<size_t>(num_layers));
  for (int t = 0; t < num_loops; ++t) {
    for (int l = 0; l < num_layers; ++l) {
      neutr::loopspec::LoopKVCellProfile p{};
      p.loop_idx     = t;
      p.layer_idx    = l;
      p.damage_int4  = 0.0;
      p.damage_int2  = 0.002 * static_cast<double>(t + 1) * (1.0 + 0.05 * static_cast<double>(l));
      p.damage_share = 0.004 * static_cast<double>(num_loops - t);
      profiles.push_back(p);
    }
  }
  const auto plan = neutr::loopspec::solve_loopkv_knapsack_dp(model, profiles, max_damage);
  std::printf("%s\n", plan.to_json_string().c_str());
  return plan.feasible ? 0 : 1;
}

int run_nvfp4_eval(size_t M, size_t N, size_t K, size_t S) {
  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> X(M * K), W(N * K);
  for (size_t m = 0; m < M; ++m) {
    for (size_t k = 0; k < K; ++k) {
      X[m * K + k] = norm(rng) * ((k % 16 == 3) ? 14.0f : 1.0f);
    }
  }
  for (auto& v : W) v = norm(rng) * 0.25f;

  const auto y_ref = neutr::nvfp4::gemm_fp32_nt(X.data(), W.data(), M, N, K);
  const auto y_plain = neutr::nvfp4::nvfp4_gemm_nt(
      neutr::nvfp4::quantize_nvfp4(X.data(), M, K),
      neutr::nvfp4::quantize_nvfp4(W.data(), N, K));
  neutr::nvfp4::ResServeConfig rcfg{};
  rcfg.m_ext_max_rows = 64;
  const auto y_mext = neutr::nvfp4::resserve_linear_forward(X.data(), W.data(), M, N, K, rcfg);
  const auto sel = neutr::nvfp4::select_sparse_bf16_channels(X.data(), M, K, S);
  const auto y_splice = neutr::nvfp4::splice_gemm(X.data(), W.data(), M, N, K, sel.hot_channels);

  const auto m_plain  = neutr::nvfp4::compute_precision_metrics(y_ref.data(), y_plain.data(), M * N);
  const auto m_mext   = neutr::nvfp4::compute_precision_metrics(y_ref.data(), y_mext.Y.data(), M * N);
  const auto m_splice = neutr::nvfp4::compute_precision_metrics(y_ref.data(), y_splice.Y.data(), M * N);

  neutr::nvfp4::FlipQuantConfig fcfg{};
  fcfg.epochs     = 10;
  fcfg.batch_size = M;
  const auto fq = neutr::nvfp4::optimize_flipquant_map(W.data(), X.data(), M, N, K, fcfg, false);
  const size_t rb_err = neutr::nvfp4::flipquant_verify_identity_readback(fq.packed_weight, fq.flip_map, 16, 64);

  std::printf(
      "{\"plain_nmse\":%.6f,\"resserve_mext_nmse\":%.6f,\"splice_nmse\":%.6f,"
      "\"flipquant_flipped_frac\":%.4f,\"flipquant_readback_errors\":%zu}\n",
      m_plain.nmse, m_mext.nmse, m_splice.nmse, fq.flipped_fraction, rb_err);
  return (m_mext.nmse < m_plain.nmse && m_splice.nmse < m_plain.nmse && rb_err == 0u) ? 0 : 1;
}

int run_self_test() {
  if (run_uloop_plan(24, 4, 19, 3, 20) != 0) return 1;
  if (run_loopkv_plan(4, 12, 0.25) != 0) return 1;
  if (run_nvfp4_eval(16, 32, 128, 8) != 0) return 1;
  neutr::loopspec::SpecDiagAnalyzer diag;
  neutr::loopspec::SpecDiagRoundEvent ev{};
  ev.proposed_block_B      = 7;
  ev.accepted_draft_tokens = 5;
  ev.had_rejection         = true;
  ev.first_reject_slot     = 5;
  ev.target_entropy_nats   = 0.3;
  ev.prefix_retrieval_dist = 4096;
  const auto sum = diag.summarize({ev}, 8.0, 9.5, 1.2);
  const std::string j = sum.to_json_string();
  if (j.find("SWA_distant_prefix_miss") == std::string::npos) return 1;
  std::printf("[PASS] neutr-precision-cli --self-test\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || std::strcmp(argv[1], "--self-test") == 0) {
      return run_self_test();
    }
    if (std::strcmp(argv[1], "uloop-plan") == 0) {
      const int nl = (argc > 2) ? std::atoi(argv[2]) : 24;
      const int cs = (argc > 3) ? std::atoi(argv[3]) : 4;
      const int ce = (argc > 4) ? std::atoi(argv[4]) : 19;
      const int ni = (argc > 5) ? std::atoi(argv[5]) : 3;
      const int mx = (argc > 6) ? std::atoi(argv[6]) : 20;
      return run_uloop_plan(nl, cs, ce, ni, mx);
    }
    if (std::strcmp(argv[1], "loopkv-plan") == 0) {
      const int nl  = (argc > 2) ? std::atoi(argv[2]) : 4;
      const int lay = (argc > 3) ? std::atoi(argv[3]) : 12;
      const double dm = (argc > 4) ? std::atof(argv[4]) : 0.25;
      return run_loopkv_plan(nl, lay, dm);
    }
    if (std::strcmp(argv[1], "nvfp4-eval") == 0) {
      const size_t M = (argc > 2) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 16u;
      const size_t N = (argc > 3) ? static_cast<size_t>(std::strtoull(argv[3], nullptr, 10)) : 64u;
      const size_t K = (argc > 4) ? static_cast<size_t>(std::strtoull(argv[4], nullptr, 10)) : 128u;
      const size_t S = (argc > 5) ? static_cast<size_t>(std::strtoull(argv[5], nullptr, 10)) : 8u;
      return run_nvfp4_eval(M, N, K, S);
    }
    std::fprintf(stderr, "Usage: %s [--self-test | uloop-plan | loopkv-plan | nvfp4-eval]\n", argv[0]);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "error: unknown exception\n");
    return 1;
  }
}
