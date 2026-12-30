// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_precision_cli.cpp — Zero-Dependency C++20 Offline Calibration & Planning
// CLI for NeuTR Engine NVFP4 Precision Recovery (`neutr_nvfp4_precision.hpp`),
// Looped / Speculative Decoding Planning (`neutr_loop_spec.hpp`), and Band 3
// Hadamard W3/W4, Low-Rank SVD Residual & Dead-Head Pruning Ridge Repair
// (`neutr_head_prune_ridge.hpp`), and Band 5-6 Certified Output-Ball & Exact
// Argmax Verification (`neutr_output_cert.hpp`).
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
//   neutr-precision-cli head-prune-ridge [n_heads head_dim drop_k n_samples alpha]
//   neutr-precision-cli output-cert-eval [n_groups head_dim n_heads vocab_k]

#include "neutr_head_prune_ridge.hpp"
#include "neutr_loop_spec.hpp"
#include "neutr_nvfp4_precision.hpp"
#include "neutr_output_cert.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace {

bool parse_size_arg(const char* s, size_t& out) {
  if (s == nullptr || s[0] == '\0') return false;
  const char* p = s;
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
  if (*p == '\0' || *p == '-') return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long long val = std::strtoull(p, &end, 10);
  if (errno != 0 || end == p || *end != '\0') return false;
  out = static_cast<size_t>(val);
  return true;
}

bool parse_double_arg(const char* s, double& out) {
  if (s == nullptr || s[0] == '\0') return false;
  char* end = nullptr;
  errno = 0;
  const double val = std::strtod(s, &end);
  if (errno != 0 || end == s || *end != '\0' || !std::isfinite(val)) return false;
  out = val;
  return true;
}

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

int run_head_prune_ridge(
    size_t n_heads,
    size_t head_dim,
    size_t drop_k,
    size_t n_samples,
    double alpha) {
  if (n_heads == 0 || head_dim == 0 || n_samples == 0 || drop_k >= n_heads ||
      !std::isfinite(alpha) || !(alpha > 0.0)) {
    std::fprintf(stderr, "invalid head-prune-ridge arguments\n");
    return 1;
  }
  const size_t d_out = std::max<size_t>(head_dim * 2, std::min<size_t>(n_heads * head_dim, 64u));
  std::mt19937 rng(2028);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // Mark the last `drop_k` heads as low-kappa dead/redundant heads with bias drift.
  const size_t first_dead = n_heads - drop_k;
  std::vector<float> W_heads(n_heads * d_out * head_dim);
  for (size_t h = 0; h < n_heads; ++h) {
    const float sc = (h >= first_dead) ? 0.12f : 1.0f;
    for (size_t i = 0; i < d_out * head_dim; ++i) {
      W_heads[h * d_out * head_dim + i] = nd(rng) * sc;
    }
  }
  std::vector<float> bias_b(d_out);
  for (auto& v : bias_b) v = nd(rng) * 0.25f;

  std::vector<float> mix(head_dim * head_dim);
  for (auto& v : mix) v = nd(rng) * 0.35f;

  std::vector<float> X_in(n_samples * d_out);
  std::vector<float> Y_heads(n_samples * n_heads * head_dim, 0.0f);
  for (size_t n = 0; n < n_samples; ++n) {
    for (size_t o = 0; o < d_out; ++o) X_in[n * d_out + o] = nd(rng);
    for (size_t h = 0; h < first_dead; ++h) {
      for (size_t j = 0; j < head_dim; ++j) {
        Y_heads[(n * n_heads + h) * head_dim + j] = nd(rng);
      }
    }
    for (size_t h = first_dead; h < n_heads; ++h) {
      const size_t src0 = (h - first_dead) % first_dead;
      const size_t src1 = (src0 + 1) % first_dead;
      const float bias_shift = ((h % 2) == 0) ? 1.1f : -0.85f;
      for (size_t j = 0; j < head_dim; ++j) {
        float acc = bias_shift + 0.03f * nd(rng);
        for (size_t k = 0; k < head_dim; ++k) {
          acc += 0.65f * mix[j * head_dim + k] * Y_heads[(n * n_heads + src0) * head_dim + k]
               + 0.35f * mix[k * head_dim + j] * Y_heads[(n * n_heads + src1) * head_dim + k];
        }
        Y_heads[(n * n_heads + h) * head_dim + j] = acc;
      }
    }
  }

  const auto res = neutr::headprune::prune_heads_and_ridge_repair(
      W_heads.data(), bias_b.data(), Y_heads.data(), X_in.data(),
      n_samples, n_heads, head_dim, d_out, drop_k, alpha);

  // Also verify Band 3 Hadamard W4 outlier reduction & balanced SVD perturbation bound
  const size_t q_rows = 16u, q_cols = 64u, q_blk = 64u;
  std::vector<float> W_out(q_rows * q_cols);
  for (size_t r = 0; r < q_rows; ++r) {
    for (size_t c = 0; c < q_cols; ++c) {
      W_out[r * q_cols + c] = nd(rng) * ((c == 5u) ? 28.0f : 1.0f);
    }
  }
  const auto tf_id = neutr::headprune::make_identity_transform(q_cols);
  const auto tf_had = neutr::headprune::make_hadamard_transform(q_cols, q_blk, 2028ULL);
  const auto q_plain = neutr::headprune::quantize_hadamard_wb(W_out.data(), q_rows, q_cols, q_blk, 4, tf_id);
  const auto q_had = neutr::headprune::quantize_hadamard_wb(W_out.data(), q_rows, q_cols, q_blk, 4, tf_had);

  const auto svd = neutr::headprune::balanced_low_rank_svd(W_out.data(), q_rows, q_cols, 4u);
  const double bound0 = neutr::headprune::low_rank_perturbation_bound(svd.sigma_r_plus_1, svd.sigma_1, 0.0, 0.0);
  const bool svd_ok = std::isfinite(bound0) && (bound0 >= 0.0) && (svd.sigma_1 >= svd.sigma_r_plus_1);

  std::printf(
      "{\"head_prune_ridge\":%s,\"hadamard_w4_nmse\":%.6f,\"plain_w4_nmse\":%.6f,"
      "\"hadamard_err_id_frob\":%.3e,\"svd_sigma1\":%.6f,\"svd_sigma_r1\":%.6f}\n",
      res.to_json_string().c_str(),
      q_had.nmse, q_plain.nmse, q_had.error_identity_frob,
      svd.sigma_1, svd.sigma_r_plus_1);

  const bool ok = (drop_k == 0 || res.nmse_after < res.nmse_before) &&
                  (res.residual_identity_error < 1.0e-7) &&
                  (q_had.nmse < q_plain.nmse) &&
                  (q_had.error_identity_frob < 1.0e-9) &&
                  svd_ok;
  return ok ? 0 : 1;
}

int run_output_cert_eval(int32_t n_groups, int32_t head_dim, int32_t n_heads, int32_t vocab_k) {
  if (n_groups < 2 || head_dim < 2 || n_heads < 1 || vocab_k < 2) {
    std::fprintf(stderr, "invalid output-cert-eval args\n");
    return 1;
  }
  const int32_t d_out = head_dim * 2;
  std::mt19937 rng(2029);
  std::normal_distribution<float> nd(0.0f, 0.35f);

  std::vector<std::vector<float>> centers(static_cast<size_t>(n_heads * n_groups),
                                          std::vector<float>(static_cast<size_t>(head_dim)));
  std::vector<std::vector<neutr_output_cert::OutputBallGroup>> per_head_groups(static_cast<size_t>(n_heads));
  std::vector<neutr_output_cert::HeadOutputGroups> head_views(static_cast<size_t>(n_heads));
  std::vector<std::vector<float>> W_storage(static_cast<size_t>(n_heads),
                                            std::vector<float>(static_cast<size_t>(d_out * head_dim)));
  std::vector<const float*> W_ptrs(static_cast<size_t>(n_heads));

  for (int32_t h = 0; h < n_heads; ++h) {
    for (auto& w : W_storage[static_cast<size_t>(h)]) w = nd(rng);
    W_ptrs[static_cast<size_t>(h)] = W_storage[static_cast<size_t>(h)].data();
    per_head_groups[static_cast<size_t>(h)].resize(static_cast<size_t>(n_groups));
    for (int32_t g = 0; g < n_groups; ++g) {
      auto& cvec = centers[static_cast<size_t>(h * n_groups + g)];
      for (int32_t d = 0; d < head_dim; ++d) cvec[static_cast<size_t>(d)] = nd(rng) * 0.25f;
      neutr_output_cert::OutputBallGroup grp{};
      grp.L = (g == 0) ? 10.0 : 0.05;
      grp.U = (g == 0) ? 10.5 : (0.15 + 0.02 * static_cast<double>(g));
      grp.c = cvec.data();
      grp.r = (g == 0) ? 0.01 : 0.03;
      grp.block_id = g;
      per_head_groups[static_cast<size_t>(h)][static_cast<size_t>(g)] = grp;
    }
    head_views[static_cast<size_t>(h)] = {per_head_groups[static_cast<size_t>(h)].data(), n_groups};
  }

  std::vector<float> bias_b(static_cast<size_t>(d_out), 0.0f);
  std::vector<float> W_vocab(static_cast<size_t>(vocab_k * d_out));
  std::vector<float> bias_vocab(static_cast<size_t>(vocab_k), 0.0f);
  std::vector<int32_t> cand_ids(static_cast<size_t>(vocab_k));
  for (int32_t v = 0; v < vocab_k; ++v) {
    cand_ids[static_cast<size_t>(v)] = v;
    for (int32_t d = 0; d < d_out; ++d) W_vocab[static_cast<size_t>(v * d_out + d)] = nd(rng);
    bias_vocab[static_cast<size_t>(v)] = (v == 0) ? 4.0f : -1.0f;
  }

  auto sigma_o = [&](const double* p, int32_t d) {
    return neutr_output_cert::eval_multihead_support(
        p, d, bias_b.data(), W_ptrs.data(), head_views.data(), n_heads, head_dim);
  };
  const auto cert = neutr_output_cert::certify_greedy_argmax(
      0, W_vocab.data(), bias_vocab.data(), cand_ids.data(), vocab_k, d_out, sigma_o);

  // Also check anytime pull shrinkage on head 0
  const double r_before = neutr_output_cert::eval_head_output_ball_radius_f64(
      10.0, centers[0].data(), per_head_groups[0].data() + 1, n_groups - 1, head_dim, 0.01);
  int32_t pull_idx = -1;
  const int32_t pull_blk = neutr_output_cert::select_anytime_pull_block(
      per_head_groups[0].data() + 1, n_groups - 1, centers[0].data(), head_dim, &pull_idx);

  std::printf(
      "{\"certified\":%s,\"worst_margin\":%.6f,\"worst_challenger\":%d,"
      "\"head0_output_radius\":%.6f,\"anytime_pull_block\":%d}\n",
      cert.certified ? "true" : "false", cert.worst_margin, cert.worst_challenger,
      r_before, pull_blk);
  return (cert.certified && cert.worst_margin < 0.0 && std::isfinite(r_before) && pull_blk >= 1) ? 0 : 1;
}

int run_self_test() {
  if (run_uloop_plan(24, 4, 19, 3, 20) != 0) return 1;
  if (run_loopkv_plan(4, 12, 0.25) != 0) return 1;
  if (run_nvfp4_eval(16, 32, 128, 8) != 0) return 1;
  if (run_head_prune_ridge(8, 8, 2, 128, 1.0e-2) != 0) return 1;
  if (run_output_cert_eval(6, 8, 2, 8) != 0) return 1;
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
      size_t M = 16u, N = 64u, K = 128u, S = 8u;
      if ((argc > 2 && !parse_size_arg(argv[2], M)) ||
          (argc > 3 && !parse_size_arg(argv[3], N)) ||
          (argc > 4 && !parse_size_arg(argv[4], K)) ||
          (argc > 5 && !parse_size_arg(argv[5], S))) {
        std::fprintf(stderr, "invalid unsigned integer argument for nvfp4-eval\n");
        return 2;
      }
      return run_nvfp4_eval(M, N, K, S);
    }
    if (std::strcmp(argv[1], "head-prune-ridge") == 0) {
      size_t n_heads = 8u, head_dim = 8u, drop_k = 2u, n_samples = 128u;
      double alpha = 1.0e-2;
      if ((argc > 2 && !parse_size_arg(argv[2], n_heads)) ||
          (argc > 3 && !parse_size_arg(argv[3], head_dim)) ||
          (argc > 4 && !parse_size_arg(argv[4], drop_k)) ||
          (argc > 5 && !parse_size_arg(argv[5], n_samples)) ||
          (argc > 6 && !parse_double_arg(argv[6], alpha))) {
        std::fprintf(stderr, "invalid numeric argument for head-prune-ridge\n");
        return 2;
      }
      return run_head_prune_ridge(n_heads, head_dim, drop_k, n_samples, alpha);
    }
    if (std::strcmp(argv[1], "output-cert-eval") == 0) {
      const int32_t ng = (argc > 2) ? std::atoi(argv[2]) : 6;
      const int32_t hd = (argc > 3) ? std::atoi(argv[3]) : 8;
      const int32_t nh = (argc > 4) ? std::atoi(argv[4]) : 2;
      const int32_t vk = (argc > 5) ? std::atoi(argv[5]) : 8;
      return run_output_cert_eval(ng, hd, nh, vk);
    }
    std::fprintf(stderr, "Usage: %s [--self-test | uloop-plan | loopkv-plan | nvfp4-eval | head-prune-ridge | output-cert-eval]\n", argv[0]);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "error: unknown exception\n");
    return 1;
  }
}
