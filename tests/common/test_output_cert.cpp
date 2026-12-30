// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_output_cert.cpp — Exhaustive Host C++20 Unit Tests for Certified
//                        Output-Ball, IR+Ortho Envelope, Exact Fractional
//                        Support sigma_Y(p), Multi-Head Minkowski Sum
//                        sigma_O(p), Exact Greedy Argmax Certificate (iff),
//                        Anytime Cold-Block Pull, and Fail-Closed Guards
// =============================================================================

#include "neutr_output_cert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define TEST_CHECK(cond)                                                               \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__,     \
                   #cond);                                                             \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

namespace {

using namespace neutr_output_cert;

// Deterministic PRNG (xorshift64*) for reproducible tests.
uint64_t next_u64(uint64_t& state) {
  state ^= state >> 12;
  state ^= state << 25;
  state ^= state >> 27;
  return state * 2685821657736338717ULL;
}

double rand_unit(uint64_t& state) {
  return static_cast<double>(next_u64(state) >> 11) * (1.0 / 9007199254740992.0);
}

double rand_uniform(uint64_t& state, double lo, double hi) {
  return lo + (hi - lo) * rand_unit(state);
}

int32_t rand_int(uint64_t& state, int32_t lo, int32_t hi) {
  const uint64_t span = static_cast<uint64_t>(hi - lo + 1);
  return lo + static_cast<int32_t>(next_u64(state) % span);
}

// Apply NeoX-style 2D RoPE rotation to pair [j] = (j, j + d_rope / 2).
void apply_neox_rope(
    const float* in_vec,
    const double* theta,
    int32_t d_rope,
    int32_t d_total,
    double pos,
    float* out_vec) {
  const int32_t half_r = d_rope >> 1;
  for (int32_t j = 0; j < half_r; ++j) {
    const double ang = theta[j] * pos;
    const double c = std::cos(ang);
    const double s = std::sin(ang);
    const double x0 = static_cast<double>(in_vec[j]);
    const double x1 = static_cast<double>(in_vec[j + half_r]);
    out_vec[j]          = static_cast<float>(x0 * c - x1 * s);
    out_vec[j + half_r] = static_cast<float>(x0 * s + x1 * c);
  }
  for (int32_t d = d_rope; d < d_total; ++d) {
    out_vec[d] = in_vec[d];
  }
}

double dot_f64_f32(const float* a, const float* b, int32_t dim) {
  double s = 0.0;
  for (int32_t d = 0; d < dim; ++d) {
    s += static_cast<double>(a[d]) * static_cast<double>(b[d]);
  }
  return s;
}

double l2_diff_f64(const std::vector<double>& a, const std::vector<double>& b) {
  double sq = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    sq += d * d;
  }
  return std::sqrt(sq);
}

void softmax_f64(const std::vector<double>& logits, std::vector<double>& probs) {
  const size_t n = logits.size();
  probs.resize(n);
  double mx = logits[0];
  for (size_t i = 1; i < n; ++i) {
    if (logits[i] > mx) mx = logits[i];
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    probs[i] = std::exp(logits[i] - mx);
    sum += probs[i];
  }
  const double inv = 1.0 / sum;
  for (size_t i = 0; i < n; ++i) {
    probs[i] *= inv;
  }
}

// =============================================================================
// Test 1: RoPE Shift Logit Bound + Sharp tanh(Delta/4) Bound vs Pinsker
// =============================================================================
void test_rope_shift_and_tanh_bound() {
  uint64_t rng = 0x51A7A1700001ULL;

  // Part 1a: Exact RoPE shift logit error bound across 1,000 randomized trials
  const int32_t rope_dims[4] = {0, 16, 64, 128};
  for (int trial = 0; trial < 1000; ++trial) {
    const int32_t d_rope  = rope_dims[trial & 3];
    const int32_t d_total = (d_rope == 128) ? 128 : ((trial & 4) ? 128 : 64);
    const int32_t half_r  = d_rope >> 1;

    std::vector<float>  q(static_cast<size_t>(d_total));
    std::vector<float>  k_hat(static_cast<size_t>(d_total));
    std::vector<double> theta(static_cast<size_t>(half_r));
    std::vector<float>  theta_f32(static_cast<size_t>(half_r));

    for (int32_t d = 0; d < d_total; ++d) {
      q[static_cast<size_t>(d)]     = static_cast<float>(rand_uniform(rng, -2.0, 2.0));
      k_hat[static_cast<size_t>(d)] = static_cast<float>(rand_uniform(rng, -2.0, 2.0));
    }
    const double base = (trial & 8) ? 500000.0 : 10000.0;
    for (int32_t j = 0; j < half_r; ++j) {
      theta[static_cast<size_t>(j)] = std::pow(base, -2.0 * static_cast<double>(j) / static_cast<double>(d_rope));
      theta_f32[static_cast<size_t>(j)] = static_cast<float>(theta[static_cast<size_t>(j)]);
    }

    const double delta_true = rand_uniform(rng, -512.0, 512.0);
    const double delta_comp = rand_uniform(rng, -512.0, 512.0);

    std::vector<float> k_true(static_cast<size_t>(d_total));
    std::vector<float> k_comp(static_cast<size_t>(d_total));
    apply_neox_rope(k_hat.data(), theta.data(), d_rope, d_total, delta_true, k_true.data());
    apply_neox_rope(k_hat.data(), theta.data(), d_rope, d_total, delta_comp, k_comp.data());

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_total));
    const double actual_err = std::fabs(
        (dot_f64_f32(q.data(), k_true.data(), d_total) -
         dot_f64_f32(q.data(), k_comp.data(), d_total)) * inv_sqrt_d);

    const double bound = rope_shift_logit_bound(
        q.data(), k_hat.data(), theta.data(), d_rope, d_total, delta_true, delta_comp);
    TEST_CHECK(std::isfinite(bound));
    TEST_CHECK(bound >= 0.0);
    TEST_CHECK(actual_err <= bound + 1.0e-5);

    if (d_rope == 0) {
      TEST_CHECK(bound == 0.0);
    } else {
      const double bound_f32 = rope_shift_logit_bound(
          q.data(), k_hat.data(), theta_f32.data(), d_rope, d_total, delta_true, delta_comp);
      TEST_CHECK(std::isfinite(bound_f32));
      TEST_CHECK(actual_err <= bound_f32 + 1.0e-4);
    }
  }

  // Part 1b: Sharp tanh(Delta/4) active output-ball bound across 2,000 randomized trials
  // AND strict superiority over Pinsker sqrt(KL/2).
  int strictly_tighter_count = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const int32_t n_active = rand_int(rng, 2, 40);
    const int32_t dv       = rand_int(rng, 2, 16);

    std::vector<float>  v_exact(static_cast<size_t>(n_active * dv));
    std::vector<float>  v_hat(static_cast<size_t>(n_active * dv));
    std::vector<double> z_hat(static_cast<size_t>(n_active));
    std::vector<double> delta_lo(static_cast<size_t>(n_active));
    std::vector<double> delta_hi(static_cast<size_t>(n_active));
    std::vector<double> z_true(static_cast<size_t>(n_active));

    const double v_noise = (trial % 3 == 0) ? 0.0 : rand_uniform(rng, 0.0, 0.15);
    const double d_scale = rand_uniform(rng, 0.02, 4.0);

    for (int32_t t = 0; t < n_active; ++t) {
      z_hat[static_cast<size_t>(t)] = rand_uniform(rng, -3.0, 3.0);
      const double lo = rand_uniform(rng, -d_scale, 0.5 * d_scale);
      const double hi = lo + rand_uniform(rng, 0.01, d_scale);
      delta_lo[static_cast<size_t>(t)] = lo;
      delta_hi[static_cast<size_t>(t)] = hi;
      // Adversarial extreme picks on half of trials, interior uniform on the rest.
      const double delta = (trial & 1) ? ((t & 1) ? hi : lo) : rand_uniform(rng, lo, hi);
      z_true[static_cast<size_t>(t)] = z_hat[static_cast<size_t>(t)] + delta;

      for (int32_t d = 0; d < dv; ++d) {
        const float ve = static_cast<float>(rand_uniform(rng, -2.0, 2.0));
        v_exact[static_cast<size_t>(t * dv + d)] = ve;
        v_hat[static_cast<size_t>(t * dv + d)] =
            ve + static_cast<float>(rand_uniform(rng, -v_noise, v_noise));
      }
    }

    std::vector<double> pi, p;
    softmax_f64(z_hat, pi);
    softmax_f64(z_true, p);

    std::vector<double> y_exact(static_cast<size_t>(dv), 0.0);
    std::vector<double> y_hat(static_cast<size_t>(dv), 0.0);
    for (int32_t t = 0; t < n_active; ++t) {
      for (int32_t d = 0; d < dv; ++d) {
        y_exact[static_cast<size_t>(d)] +=
            p[static_cast<size_t>(t)] * static_cast<double>(v_exact[static_cast<size_t>(t * dv + d)]);
        y_hat[static_cast<size_t>(d)] +=
            pi[static_cast<size_t>(t)] * static_cast<double>(v_hat[static_cast<size_t>(t * dv + d)]);
      }
    }

    const double actual_l2 = l2_diff_f64(y_exact, y_hat);
    const double r_exact = active_output_ball_radius(
        v_exact.data(), v_hat.data(), pi.data(),
        delta_lo.data(), delta_hi.data(), n_active, dv, false);
    const double r_fast = active_output_ball_radius(
        v_exact.data(), v_hat.data(), pi.data(),
        delta_lo.data(), delta_hi.data(), n_active, dv, true);

    TEST_CHECK(std::isfinite(r_exact) && std::isfinite(r_fast));
    TEST_CHECK(actual_l2 <= r_exact + 1.0e-11);
    TEST_CHECK(r_exact <= r_fast + 1.0e-12);

    // Check strict tightness of tanh(Delta/4) vs Pinsker sqrt(KL/2):
    double min_lo = delta_lo[0], max_hi = delta_hi[0];
    for (int32_t t = 1; t < n_active; ++t) {
      min_lo = std::min(min_lo, delta_lo[static_cast<size_t>(t)]);
      max_hi = std::max(max_hi, delta_hi[static_cast<size_t>(t)]);
    }
    const double span = max_hi - min_lo;
    TEST_CHECK(span > 0.0);

    const double tanh_tv = std::tanh(0.25 * span);
    // 1) Strictly tighter than standard logit-span Pinsker sqrt(span / 2)
    const double pinsker_span = std::sqrt(0.5 * span);
    // 2) Strictly tighter than Hoeffding-Pinsker sqrt((span^2 / 8) / 2) = span / 4
    const double pinsker_hoeff = 0.25 * span;
    // 3) Strictly tighter than exact Pinsker sqrt(KL(p* || pi*) / 2) at the
    //    worst-case 2-point logit-shift distribution q* = 1 / (1 + exp(span/2))!
    const double q_star = 1.0 / (1.0 + std::exp(0.5 * span));
    const double p_star = 1.0 - q_star;
    const double kl_star = p_star * std::log(p_star / q_star) +
                           (1.0 - p_star) * std::log((1.0 - p_star) / (1.0 - q_star));
    const double pinsker_exact_wc = std::sqrt(0.5 * kl_star);

    TEST_CHECK(std::fabs((p_star - q_star) - tanh_tv) < 1.0e-13);
    TEST_CHECK(tanh_tv < pinsker_span);
    TEST_CHECK(tanh_tv < pinsker_hoeff);
    TEST_CHECK(tanh_tv < pinsker_exact_wc);
    ++strictly_tighter_count;
  }
  TEST_CHECK(strictly_tighter_count == 2000);

  // Also test n_active > 256 automatic O(n) fast diameter path.
  {
    const int32_t n_big = 300;
    const int32_t dv = 8;
    std::vector<float>  v(static_cast<size_t>(n_big * dv));
    std::vector<double> pi(static_cast<size_t>(n_big), 1.0 / static_cast<double>(n_big));
    std::vector<double> dlo(static_cast<size_t>(n_big), -0.1);
    std::vector<double> dhi(static_cast<size_t>(n_big), 0.1);
    for (int32_t i = 0; i < n_big * dv; ++i) {
      v[static_cast<size_t>(i)] = static_cast<float>(rand_uniform(rng, -1.0, 1.0));
    }
    const double r_big = active_output_ball_radius(
        v.data(), v.data(), pi.data(), dlo.data(), dhi.data(), n_big, dv, false);
    const double exact_d = value_diameter_exact(v.data(), n_big, dv);
    TEST_CHECK(std::isfinite(r_big));
    TEST_CHECK(r_big >= exact_d * std::tanh(0.05) - 1.0e-12);
  }

  std::printf("[PASS] test_rope_shift_and_tanh_bound (1000 RoPE + 2000 tanh(Delta/4) vs Pinsker)\n");
}

// =============================================================================
// Test 2: Subspace-Split IR + Orthogonal Residual Key Envelope (1,000 trials)
// =============================================================================
void test_ir_ortho_key_envelope() {
  uint64_t rng = 0x51A7A1700002ULL;
  constexpr int32_t kDim     = 64;
  constexpr int32_t kRopeDim = 32;  // High-freq rotated RoPE dims [0..31], IR NoPE dims [32..63]
  constexpr int32_t kHalfR   = kRopeDim / 2;
  constexpr int32_t kBlkSize = 64;

  // High-frequency RoPE bands completing >= 1 full rotation across block size B=64
  std::vector<double> theta(kHalfR);
  for (int32_t j = 0; j < kHalfR; ++j) {
    theta[static_cast<size_t>(j)] =
        std::pow(0.15, static_cast<double>(j) / static_cast<double>(kHalfR - 1));
  }
  // IR subspace mask: coordinates [32..63] in word 1
  const uint32_t ir_mask_words[2] = {0x00000000u, 0xFFFFFFFFu};

  int ir_ortho_wins = 0;
  double sum_ir_width  = 0.0;
  double sum_box_width = 0.0;

  for (int trial = 0; trial < 1000; ++trial) {
    // Generate coherent pre-RoPE key block (RMS-normalized RoPE pairs + clustered IR dims)
    // and apply NeoX RoPE over consecutive token positions.
    std::vector<float> base_k(kDim);
    for (int32_t j = 0; j < kHalfR; ++j) {
      const double ang = rand_uniform(rng, 0.0, 6.283185307179586);
      base_k[static_cast<size_t>(j)]          = static_cast<float>(std::cos(ang));
      base_k[static_cast<size_t>(j + kHalfR)] = static_cast<float>(std::sin(ang));
    }
    for (int32_t c = kRopeDim; c < kDim; ++c) {
      base_k[static_cast<size_t>(c)] = static_cast<float>(rand_uniform(rng, -1.0, 1.0));
    }

    const int32_t pos0 = rand_int(rng, 0, 2048);
    std::vector<float> keys(static_cast<size_t>(kBlkSize * kDim));
    std::vector<float> min_k(kDim, std::numeric_limits<float>::infinity());
    std::vector<float> max_k(kDim, -std::numeric_limits<float>::infinity());

    for (int32_t t = 0; t < kBlkSize; ++t) {
      std::vector<float> pre_k(kDim);
      for (int32_t c = 0; c < kDim; ++c) {
        pre_k[static_cast<size_t>(c)] =
            base_k[static_cast<size_t>(c)] + static_cast<float>(rand_uniform(rng, -0.01, 0.01));
      }
      float* dst = keys.data() + static_cast<size_t>(t * kDim);
      apply_neox_rope(pre_k.data(), theta.data(), kRopeDim, kDim,
                      static_cast<double>(pos0 + t), dst);
      for (int32_t c = 0; c < kDim; ++c) {
        if (dst[c] < min_k[static_cast<size_t>(c)]) min_k[static_cast<size_t>(c)] = dst[c];
        if (dst[c] > max_k[static_cast<size_t>(c)]) max_k[static_cast<size_t>(c)] = dst[c];
      }
    }

    std::vector<float> mu_ir(kDim, 0.0f);
    double rho_ir = 0.0, ortho_d = 0.0;
    TEST_CHECK(compute_ir_ortho_block_envelope(
        keys.data(), kBlkSize, kDim, ir_mask_words, mu_ir.data(), &rho_ir, &ortho_d));

    std::vector<float> q(kDim);
    for (int32_t c = 0; c < kDim; ++c) {
      q[static_cast<size_t>(c)] = static_cast<float>(rand_uniform(rng, -1.5, 1.5));
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));

    double a_lo = 0.0, a_hi = 0.0, z_lo = 0.0, z_hi = 0.0;
    TEST_CHECK(ir_ortho_key_logit_bounds(
        q.data(), ir_mask_words, kDim, mu_ir.data(), rho_ir, ortho_d,
        kBlkSize, scale, &a_lo, &a_hi, &z_lo, &z_hi));
    TEST_CHECK(a_lo <= a_hi);
    TEST_CHECK(z_lo > 0.0 && z_lo <= z_hi);

    // Check strict 0-slack soundness for every token in the block and partition mass sum
    double exact_z = 0.0;
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int32_t t = 0; t < kBlkSize; ++t) {
      const float* kt = keys.data() + static_cast<size_t>(t * kDim);
      const double logit = dot_f64_f32(q.data(), kt, kDim) * scale;
      TEST_CHECK(logit >= a_lo);
      TEST_CHECK(logit <= a_hi);
      exact_z += std::exp(logit);
      if (logit > max_logit) max_logit = logit;
    }
    TEST_CHECK(exact_z >= z_lo);
    TEST_CHECK(exact_z <= z_hi);

    // Verify shifted variant matches unshifted identically after rescaling
    double a_lo_s = 0.0, a_hi_s = 0.0, z_lo_s = 0.0, z_hi_s = 0.0;
    TEST_CHECK(ir_ortho_key_logit_bounds_shifted(
        q.data(), ir_mask_words, kDim, mu_ir.data(), rho_ir, ortho_d,
        kBlkSize, scale, max_logit, &a_lo_s, &a_hi_s, &z_lo_s, &z_hi_s));
    TEST_CHECK(std::fabs(a_lo_s - a_lo) < 1.0e-14);
    TEST_CHECK(std::fabs(a_hi_s - a_hi) < 1.0e-14);
    TEST_CHECK(std::fabs(z_lo_s * std::exp(max_logit) - z_lo) <= 1.0e-11 * z_lo);
    TEST_CHECK(std::fabs(z_hi_s * std::exp(max_logit) - z_hi) <= 1.0e-11 * z_hi);

    // Compare logit interval width against axis-aligned bounding box
    double box_lo = 0.0, box_hi = 0.0;
    for (int32_t c = 0; c < kDim; ++c) {
      const double qc = static_cast<double>(q[static_cast<size_t>(c)]) * scale;
      const double p1 = qc * static_cast<double>(min_k[static_cast<size_t>(c)]);
      const double p2 = qc * static_cast<double>(max_k[static_cast<size_t>(c)]);
      box_lo += std::min(p1, p2);
      box_hi += std::max(p1, p2);
    }
    const double ir_w  = a_hi - a_lo;
    const double box_w = box_hi - box_lo;
    sum_ir_width  += ir_w;
    sum_box_width += box_w;
    if (ir_w < box_w) ++ir_ortho_wins;
  }

  // On rotated RoPE keys, subspace-split IR+Ortho beats axis-aligned box decisively!
  TEST_CHECK(ir_ortho_wins >= 990);
  TEST_CHECK(sum_ir_width < 0.85 * sum_box_width);

  // Additional 200 trials with full-RoPE mixed IR/ortho bitmask verifying 100% soundness
  {
    std::vector<double> full_theta(kDim / 2);
    uint32_t mixed_mask[2] = {0u, 0u};
    for (int32_t j = 0; j < kDim / 2; ++j) {
      full_theta[static_cast<size_t>(j)] =
          std::pow(10000.0, -2.0 * static_cast<double>(j) / static_cast<double>(kDim));
      if (full_theta[static_cast<size_t>(j)] * 31.0 < 1.5707963267948966) {
        mixed_mask[j >> 5] |= (1u << (j & 31));
        mixed_mask[(j + kDim / 2) >> 5] |= (1u << ((j + kDim / 2) & 31));
      }
    }
    for (int trial = 0; trial < 200; ++trial) {
      std::vector<float> keys(static_cast<size_t>(32 * kDim));
      std::vector<float> pre(kDim);
      for (int32_t t = 0; t < 32; ++t) {
        for (int32_t c = 0; c < kDim; ++c) pre[static_cast<size_t>(c)] = static_cast<float>(rand_uniform(rng, -2.0, 2.0));
        apply_neox_rope(pre.data(), full_theta.data(), kDim, kDim, static_cast<double>(t),
                        keys.data() + static_cast<size_t>(t * kDim));
      }
      std::vector<float> mu_ir(kDim, 0.0f);
      double rho_ir = 0.0, ortho_d = 0.0;
      TEST_CHECK(compute_ir_ortho_block_envelope(
          keys.data(), 32, kDim, mixed_mask, mu_ir.data(), &rho_ir, &ortho_d));
      std::vector<float> q(kDim);
      for (int32_t c = 0; c < kDim; ++c) q[static_cast<size_t>(c)] = static_cast<float>(rand_uniform(rng, -1.5, 1.5));
      double alo = 0.0, ahi = 0.0, zlo = 0.0, zhi = 0.0;
      const double sc = 1.0 / std::sqrt(static_cast<double>(kDim));
      TEST_CHECK(ir_ortho_key_logit_bounds(
          q.data(), mixed_mask, kDim, mu_ir.data(), rho_ir, ortho_d, 32, sc, &alo, &ahi, &zlo, &zhi));
      for (int32_t t = 0; t < 32; ++t) {
        const double l = dot_f64_f32(q.data(), keys.data() + static_cast<size_t>(t * kDim), kDim) * sc;
        TEST_CHECK(l >= alo && l <= ahi);
      }
    }
  }

  // Verify overflow-avoiding shifted variant when logits exceed +800
  {
    std::vector<float> q_big(kDim, 200.0f);
    std::vector<float> mu_big(kDim, 2.0f);
    double alo = 0.0, ahi = 0.0, zlo = 0.0, zhi = 0.0;
    // Unshifted exp(>800) overflows -> fails closed (false)
    TEST_CHECK(!ir_ortho_key_logit_bounds(
        q_big.data(), ir_mask_words, kDim, mu_big.data(), 0.1, 0.2, 32, 1.0,
        &alo, &ahi, &zlo, &zhi));
    TEST_CHECK(std::isfinite(alo) && std::isfinite(ahi) && std::isinf(zhi));
    // Shifted by ahi -> succeeds cleanly with finite z_lo <= z_hi
    TEST_CHECK(ir_ortho_key_logit_bounds_shifted(
        q_big.data(), ir_mask_words, kDim, mu_big.data(), 0.1, 0.2, 32, 1.0, ahi,
        &alo, &ahi, &zlo, &zhi));
    TEST_CHECK(std::isfinite(zlo) && std::isfinite(zhi) && zlo <= zhi && zhi <= 32.0 + 1e-12);
  }

  std::printf("[PASS] test_ir_ortho_key_envelope (1000+200 trials, wins vs box=%d/1000, width_ratio=%.3f)\n",
              ir_ortho_wins, sum_ir_width / sum_box_width);
}

// =============================================================================
// Test 3: Exact Fractional Support sigma_Y(p) vs Brute-Force & Dinkelbach (500)
// =============================================================================
void test_fractional_support_exact() {
  uint64_t rng = 0x51A7A1700003ULL;

  for (int trial = 0; trial < 500; ++trial) {
    const int32_t n   = rand_int(rng, 1, 10);
    const int32_t dim = rand_int(rng, 2, 12);

    std::vector<double> p(static_cast<size_t>(dim));
    for (int32_t d = 0; d < dim; ++d) {
      p[static_cast<size_t>(d)] = (trial == 0) ? 0.0 : rand_uniform(rng, -3.0, 3.0);
    }

    std::vector<std::vector<float>> centers(static_cast<size_t>(n), std::vector<float>(static_cast<size_t>(dim)));
    std::vector<OutputBallGroup> groups(static_cast<size_t>(n));
    std::vector<double> b(static_cast<size_t>(n));

    double p_norm_sq = 0.0;
    for (int32_t d = 0; d < dim; ++d) p_norm_sq += p[static_cast<size_t>(d)] * p[static_cast<size_t>(d)];
    const double p_norm = std::sqrt(p_norm_sq);

    for (int32_t j = 0; j < n; ++j) {
      for (int32_t d = 0; d < dim; ++d) {
        centers[static_cast<size_t>(j)][static_cast<size_t>(d)] =
            static_cast<float>(rand_uniform(rng, -2.5, 2.5));
      }
      // Exercise ties on trial 1 and L == U on trial 2
      if (trial == 1 && j > 0) {
        centers[static_cast<size_t>(j)] = centers[0];
      }
      const double L = rand_uniform(rng, 1.0e-3, 5.0);
      const double U = (trial == 2) ? L : (L + rand_uniform(rng, 0.0, 10.0));
      const double r = (trial == 1 && j > 0) ? groups[0].r : rand_uniform(rng, 0.0, 1.5);
      groups[static_cast<size_t>(j)] = OutputBallGroup{L, U, centers[static_cast<size_t>(j)].data(), r, j};

      double dot = 0.0;
      for (int32_t d = 0; d < dim; ++d) {
        dot += p[static_cast<size_t>(d)] * static_cast<double>(centers[static_cast<size_t>(j)][static_cast<size_t>(d)]);
      }
      b[static_cast<size_t>(j)] = dot + r * p_norm;
    }

    // 1. O(|J| log |J|) exact prefix-threshold support
    int32_t split_k = -1;
    std::vector<double> y_star(static_cast<size_t>(dim), 0.0);
    const double s_exact = eval_fractional_support(p.data(), dim, groups.data(), n, &split_k);
    const double s_wit   = eval_fractional_support_with_witness(
        p.data(), dim, groups.data(), n, y_star.data(), nullptr);
    TEST_CHECK(std::isfinite(s_exact));
    TEST_CHECK(split_k >= 0 && split_k <= n);
    TEST_CHECK(std::fabs(s_exact - s_wit) < 1.0e-13);

    // Witness achieves <p, y*> == sigma_Y(p)
    double witness_dot = 0.0;
    for (int32_t d = 0; d < dim; ++d) witness_dot += p[static_cast<size_t>(d)] * y_star[static_cast<size_t>(d)];
    TEST_CHECK(std::fabs(witness_dot - s_exact) < 1.0e-11);

    // 2. Brute-force 2^n corner enumeration
    double s_brute = -std::numeric_limits<double>::infinity();
    const uint32_t n_corners = 1u << static_cast<uint32_t>(n);
    for (uint32_t mask = 0u; mask < n_corners; ++mask) {
      double num = 0.0, den = 0.0;
      for (int32_t j = 0; j < n; ++j) {
        const double m = ((mask >> static_cast<uint32_t>(j)) & 1u)
                             ? groups[static_cast<size_t>(j)].U
                             : groups[static_cast<size_t>(j)].L;
        num += m * b[static_cast<size_t>(j)];
        den += m;
      }
      const double val = num / den;
      if (val > s_brute) s_brute = val;
    }

    // 3. Independent Dinkelbach root check
    double dink_res = 0.0;
    const double s_dink = eval_fractional_support_dinkelbach_check(
        p.data(), dim, groups.data(), n, &dink_res);
    TEST_CHECK(std::isfinite(s_dink));
    TEST_CHECK(std::fabs(s_exact - s_brute) < 1.0e-11);
    TEST_CHECK(std::fabs(s_exact - s_dink) < 1.0e-11);

    double sum_U = 0.0;
    for (int32_t j = 0; j < n; ++j) sum_U += groups[static_cast<size_t>(j)].U;
    TEST_CHECK(std::fabs(dink_res) <= 1.0e-10 * (1.0 + sum_U));

    // 4. Value-aware head output ball radius matches brute-force corner max too
    std::vector<float> c_act(static_cast<size_t>(dim));
    for (int32_t d = 0; d < dim; ++d) {
      c_act[static_cast<size_t>(d)] = static_cast<float>(rand_uniform(rng, -2.0, 2.0));
    }
    const double z_ex     = rand_uniform(rng, 0.5, 20.0);
    const double r_active = rand_uniform(rng, 0.0, 0.25);
    const double r_head   = eval_head_output_ball_radius_f64(
        z_ex, c_act.data(), groups.data(), n, dim, r_active);
    const double r_alias  = eval_value_weighted_output_radius(
        z_ex, c_act.data(), groups.data(), n, dim, r_active);
    TEST_CHECK(std::fabs(r_head - r_alias) < 1.0e-14);

    double r_brute = -std::numeric_limits<double>::infinity();
    std::vector<double> d_j(static_cast<size_t>(n));
    for (int32_t j = 0; j < n; ++j) {
      double sq = 0.0;
      for (int32_t d = 0; d < dim; ++d) {
        const double diff = static_cast<double>(centers[static_cast<size_t>(j)][static_cast<size_t>(d)]) -
                            static_cast<double>(c_act[static_cast<size_t>(d)]);
        sq += diff * diff;
      }
      d_j[static_cast<size_t>(j)] = std::sqrt(sq) + groups[static_cast<size_t>(j)].r;
    }
    for (uint32_t mask = 0u; mask < n_corners; ++mask) {
      double num = z_ex * r_active, den = z_ex;
      for (int32_t j = 0; j < n; ++j) {
        const double m = ((mask >> static_cast<uint32_t>(j)) & 1u)
                             ? groups[static_cast<size_t>(j)].U
                             : groups[static_cast<size_t>(j)].L;
        num += m * d_j[static_cast<size_t>(j)];
        den += m;
      }
      const double val = num / den;
      if (val > r_brute) r_brute = val;
    }
    TEST_CHECK(std::fabs(r_head - r_brute) < 1.0e-11);
  }

  std::printf("[PASS] test_fractional_support_exact (500 trials vs 2^n brute-force & Dinkelbach < 1e-11)\n");
}

// Helper to draw a random feasible multi-head output o' in O.
void sample_feasible_multihead(
    uint64_t& rng,
    int32_t d_out,
    const float* bias_b,
    const std::vector<std::vector<float>>& W_storage,
    const std::vector<std::vector<OutputBallGroup>>& h_groups,
    int32_t d_v,
    std::vector<double>& o_out) {
  const int32_t n_heads = static_cast<int32_t>(W_storage.size());
  o_out.assign(static_cast<size_t>(d_out), 0.0);
  if (bias_b != nullptr) {
    for (int32_t i = 0; i < d_out; ++i) o_out[static_cast<size_t>(i)] = static_cast<double>(bias_b[i]);
  }
  std::vector<double> y_h(static_cast<size_t>(d_v));
  std::vector<double> dir(static_cast<size_t>(d_v));

  for (int32_t h = 0; h < n_heads; ++h) {
    std::fill(y_h.begin(), y_h.end(), 0.0);
    double den = 0.0;
    for (const auto& g : h_groups[static_cast<size_t>(h)]) {
      // Mix corner weights and interior weights
      const double u_sel = rand_unit(rng);
      const double m = (u_sel < 0.35) ? g.L : ((u_sel < 0.70) ? g.U : rand_uniform(rng, g.L, g.U));
      den += m;

      double dsq = 0.0;
      for (int32_t c = 0; c < d_v; ++c) {
        const double dc = rand_uniform(rng, -1.0, 1.0);
        dir[static_cast<size_t>(c)] = dc;
        dsq += dc * dc;
      }
      const double rad_scale = (rand_unit(rng) < 0.6) ? g.r : rand_uniform(rng, 0.0, g.r);
      const double coeff = (dsq > 0.0) ? (rad_scale / std::sqrt(dsq)) : 0.0;
      for (int32_t c = 0; c < d_v; ++c) {
        const double v_c = static_cast<double>(g.c[c]) + coeff * dir[static_cast<size_t>(c)];
        y_h[static_cast<size_t>(c)] += m * v_c;
      }
    }
    const double inv_den = 1.0 / den;
    for (int32_t c = 0; c < d_v; ++c) y_h[static_cast<size_t>(c)] *= inv_den;

    const float* Wh = W_storage[static_cast<size_t>(h)].data();
    for (int32_t i = 0; i < d_out; ++i) {
      double acc = 0.0;
      for (int32_t c = 0; c < d_v; ++c) {
        acc += static_cast<double>(Wh[static_cast<size_t>(i * d_v + c)]) * y_h[static_cast<size_t>(c)];
      }
      o_out[static_cast<size_t>(i)] += acc;
    }
  }
}

// =============================================================================
// Test 4: Multi-Head Minkowski Sum sigma_O(p) Upper Bounds 2,000 Feasible Draws
// =============================================================================
void test_multihead_minkowski_support() {
  uint64_t rng = 0x51A7A1700004ULL;
  constexpr int32_t kHeads = 4;
  constexpr int32_t kDv    = 8;
  constexpr int32_t kDout  = 12;

  int total_draws = 0;
  for (int inst = 0; inst < 20; ++inst) {
    std::vector<float> bias_b(kDout);
    for (int32_t i = 0; i < kDout; ++i) {
      bias_b[static_cast<size_t>(i)] = static_cast<float>(rand_uniform(rng, -1.0, 1.0));
    }
    std::vector<std::vector<float>> W_storage(kHeads, std::vector<float>(kDout * kDv));
    std::vector<const float*> W_ptrs(kHeads);
    std::vector<std::vector<std::vector<float>>> c_storage(kHeads);
    std::vector<std::vector<OutputBallGroup>> h_groups(kHeads);
    std::vector<HeadOutputGroups> hg_desc(kHeads);

    for (int32_t h = 0; h < kHeads; ++h) {
      for (int32_t i = 0; i < kDout * kDv; ++i) {
        W_storage[static_cast<size_t>(h)][static_cast<size_t>(i)] =
            static_cast<float>(rand_uniform(rng, -0.8, 0.8));
      }
      W_ptrs[static_cast<size_t>(h)] = W_storage[static_cast<size_t>(h)].data();

      const int32_t ng = rand_int(rng, 2, 6);
      c_storage[static_cast<size_t>(h)].resize(static_cast<size_t>(ng), std::vector<float>(kDv));
      h_groups[static_cast<size_t>(h)].resize(static_cast<size_t>(ng));
      for (int32_t j = 0; j < ng; ++j) {
        for (int32_t c = 0; c < kDv; ++c) {
          c_storage[static_cast<size_t>(h)][static_cast<size_t>(j)][static_cast<size_t>(c)] =
              static_cast<float>(rand_uniform(rng, -1.5, 1.5));
        }
        const double L = rand_uniform(rng, 0.05, 2.0);
        const double U = L + rand_uniform(rng, 0.0, 3.0);
        const double r = rand_uniform(rng, 0.0, 0.5);
        h_groups[static_cast<size_t>(h)][static_cast<size_t>(j)] =
            OutputBallGroup{L, U, c_storage[static_cast<size_t>(h)][static_cast<size_t>(j)].data(), r, j};
      }
      hg_desc[static_cast<size_t>(h)] = HeadOutputGroups{
          h_groups[static_cast<size_t>(h)].data(), ng};
    }

    std::vector<double> p(kDout);
    for (int32_t i = 0; i < kDout; ++i) p[static_cast<size_t>(i)] = rand_uniform(rng, -2.0, 2.0);

    std::vector<double> o_star(kDout, 0.0);
    const double sup_val = eval_multihead_support(
        p.data(), kDout, bias_b.data(), W_ptrs.data(), hg_desc.data(), kHeads, kDv);
    const double sup_wit = eval_multihead_support_with_witness(
        p.data(), kDout, bias_b.data(), W_ptrs.data(), hg_desc.data(), kHeads, kDv, o_star.data());
    TEST_CHECK(std::isfinite(sup_val));
    TEST_CHECK(std::fabs(sup_val - sup_wit) < 1.0e-12);

    double wit_dot = 0.0;
    for (int32_t i = 0; i < kDout; ++i) wit_dot += p[static_cast<size_t>(i)] * o_star[static_cast<size_t>(i)];
    TEST_CHECK(std::fabs(wit_dot - sup_val) < 1.0e-11);

    std::vector<double> o_draw;
    for (int draw = 0; draw < 100; ++draw) {
      sample_feasible_multihead(rng, kDout, bias_b.data(), W_storage, h_groups, kDv, o_draw);
      double val = 0.0;
      for (int32_t i = 0; i < kDout; ++i) val += p[static_cast<size_t>(i)] * o_draw[static_cast<size_t>(i)];
      TEST_CHECK(val <= sup_val + 1.0e-11);
      ++total_draws;
    }
  }
  TEST_CHECK(total_draws == 2000);
  std::printf("[PASS] test_multihead_minkowski_support (2000 feasible draws, 0 violations)\n");
}

// =============================================================================
// Test 5: Exact Greedy Argmax Certificate (0 Flips When Certified + Concrete
//         Flip Witness When Uncertified => Proving IFF!)
// =============================================================================
void test_exact_greedy_argmax_certificate_iff() {
  uint64_t rng = 0x51A7A1700005ULL;
  constexpr int32_t kHeads = 3;
  constexpr int32_t kDv    = 6;
  constexpr int32_t kDout  = 10;
  constexpr int32_t kVocab = 16;

  std::vector<int32_t> cand_ids(kVocab);
  for (int32_t v = 0; v < kVocab; ++v) cand_ids[static_cast<size_t>(v)] = v;

  // Part 5a: Certified instance -> 0 flips across 2,000 adversarial draws
  {
    std::vector<float> bias_b(kDout);
    for (int32_t i = 0; i < kDout; ++i) bias_b[static_cast<size_t>(i)] = static_cast<float>(rand_uniform(rng, -0.5, 0.5));

    std::vector<std::vector<float>> W_storage(kHeads, std::vector<float>(kDout * kDv));
    std::vector<const float*> W_ptrs(kHeads);
    std::vector<std::vector<std::vector<float>>> c_storage(kHeads);
    std::vector<std::vector<OutputBallGroup>> h_groups(kHeads);
    std::vector<HeadOutputGroups> hg_desc(kHeads);

    for (int32_t h = 0; h < kHeads; ++h) {
      for (int32_t i = 0; i < kDout * kDv; ++i) {
        W_storage[static_cast<size_t>(h)][static_cast<size_t>(i)] =
            static_cast<float>(rand_uniform(rng, -0.6, 0.6));
      }
      W_ptrs[static_cast<size_t>(h)] = W_storage[static_cast<size_t>(h)].data();

      const int32_t ng = 4;
      c_storage[static_cast<size_t>(h)].resize(ng, std::vector<float>(kDv));
      h_groups[static_cast<size_t>(h)].resize(ng);
      // Dominant active group + small uncertain residual groups
      for (int32_t j = 0; j < ng; ++j) {
        for (int32_t c = 0; c < kDv; ++c) {
          c_storage[static_cast<size_t>(h)][static_cast<size_t>(j)][static_cast<size_t>(c)] =
              static_cast<float>(rand_uniform(rng, -1.0, 1.0));
        }
        const double L = (j == 0) ? 10.0 : rand_uniform(rng, 0.05, 0.25);
        const double U = (j == 0) ? 10.0 : (L + rand_uniform(rng, 0.05, 0.35));
        const double r = (j == 0) ? 0.01 : rand_uniform(rng, 0.02, 0.15);
        h_groups[static_cast<size_t>(h)][static_cast<size_t>(j)] =
            OutputBallGroup{L, U, c_storage[static_cast<size_t>(h)][static_cast<size_t>(j)].data(), r, j};
      }
      hg_desc[static_cast<size_t>(h)] = HeadOutputGroups{h_groups[static_cast<size_t>(h)].data(), ng};
    }

    std::vector<float> W_vocab(kVocab * kDout);
    std::vector<float> bias_vocab(kVocab);
    for (int32_t i = 0; i < kVocab * kDout; ++i) {
      W_vocab[static_cast<size_t>(i)] = static_cast<float>(rand_uniform(rng, -1.0, 1.0));
    }
    for (int32_t v = 0; v < kVocab; ++v) {
      bias_vocab[static_cast<size_t>(v)] = static_cast<float>(rand_uniform(rng, -0.5, 0.5));
    }
    const int32_t winner_k = 3;
    bias_vocab[winner_k] += 4.5f;  // Create genuine positive margin

    auto sigma_O_fn = [&](const double* p, int32_t d) -> double {
      return eval_multihead_support(p, d, bias_b.data(), W_ptrs.data(), hg_desc.data(), kHeads, kDv);
    };

    const ArgmaxCertResult cert = certify_greedy_argmax(
        winner_k, W_vocab.data(), bias_vocab.data(),
        cand_ids.data(), kVocab, kDout, sigma_O_fn);
    TEST_CHECK(cert.certified);
    TEST_CHECK(cert.worst_margin < 0.0);
    TEST_CHECK(cert.worst_challenger >= 0 && cert.worst_challenger != winner_k);

    // Tail guard checks on same certified instance
    const ArgmaxCertResult cert_tail_ok = certify_greedy_argmax(
        winner_k, W_vocab.data(), bias_vocab.data(),
        cand_ids.data(), kVocab, kDout, sigma_O_fn, -0.25);
    TEST_CHECK(cert_tail_ok.certified);
    const ArgmaxCertResult cert_tail_fail = certify_greedy_argmax(
        winner_k, W_vocab.data(), bias_vocab.data(),
        cand_ids.data(), kVocab, kDout, sigma_O_fn, 0.01);
    TEST_CHECK(!cert_tail_fail.certified && cert_tail_fail.worst_margin >= 0.01);

    // 2,000 adversarial draws (half random corners/balls, half worst-case witnesses for random challengers)
    std::vector<double> o_draw(kDout);
    std::vector<double> p_diff(kDout);
    for (int draw = 0; draw < 2000; ++draw) {
      if (draw < 1000) {
        sample_feasible_multihead(rng, kDout, bias_b.data(), W_storage, h_groups, kDv, o_draw);
      } else {
        int32_t ch = (draw % (kVocab - 1));
        if (ch >= winner_k) ++ch;
        for (int32_t d = 0; d < kDout; ++d) {
          p_diff[static_cast<size_t>(d)] =
              static_cast<double>(W_vocab[static_cast<size_t>(ch * kDout + d)]) -
              static_cast<double>(W_vocab[static_cast<size_t>(winner_k * kDout + d)]);
        }
        (void)eval_multihead_support_with_witness(
            p_diff.data(), kDout, bias_b.data(), W_ptrs.data(), hg_desc.data(), kHeads, kDv, o_draw.data());
      }

      int32_t argmax_id = -1;
      double  best_logit = -std::numeric_limits<double>::infinity();
      for (int32_t v = 0; v < kVocab; ++v) {
        double logit = static_cast<double>(bias_vocab[static_cast<size_t>(v)]);
        for (int32_t d = 0; d < kDout; ++d) {
          logit += static_cast<double>(W_vocab[static_cast<size_t>(v * kDout + d)]) * o_draw[static_cast<size_t>(d)];
        }
        if (logit > best_logit) {
          best_logit = logit;
          argmax_id  = v;
        }
      }
      TEST_CHECK(argmax_id == winner_k);
    }
  }

  // Part 5b: Uncertified instances -> concrete feasible flip witness proving IFF!
  int uncertified_witnesses = 0;
  for (int trial = 0; trial < 100; ++trial) {
    std::vector<float> bias_b(kDout, 0.0f);
    std::vector<std::vector<float>> W_storage(kHeads, std::vector<float>(kDout * kDv));
    std::vector<const float*> W_ptrs(kHeads);
    std::vector<std::vector<std::vector<float>>> c_storage(kHeads);
    std::vector<std::vector<OutputBallGroup>> h_groups(kHeads);
    std::vector<HeadOutputGroups> hg_desc(kHeads);

    for (int32_t h = 0; h < kHeads; ++h) {
      for (int32_t i = 0; i < kDout * kDv; ++i) {
        W_storage[static_cast<size_t>(h)][static_cast<size_t>(i)] =
            static_cast<float>(rand_uniform(rng, -1.0, 1.0));
      }
      W_ptrs[static_cast<size_t>(h)] = W_storage[static_cast<size_t>(h)].data();
      const int32_t ng = 4;
      c_storage[static_cast<size_t>(h)].resize(ng, std::vector<float>(kDv));
      h_groups[static_cast<size_t>(h)].resize(ng);
      for (int32_t j = 0; j < ng; ++j) {
        for (int32_t c = 0; c < kDv; ++c) {
          c_storage[static_cast<size_t>(h)][static_cast<size_t>(j)][static_cast<size_t>(c)] =
              static_cast<float>(rand_uniform(rng, -1.5, 1.5));
        }
        const double L = rand_uniform(rng, 0.5, 2.0);
        const double U = L + rand_uniform(rng, 0.5, 4.0);
        const double r = rand_uniform(rng, 0.2, 0.8);
        h_groups[static_cast<size_t>(h)][static_cast<size_t>(j)] =
            OutputBallGroup{L, U, c_storage[static_cast<size_t>(h)][static_cast<size_t>(j)].data(), r, j};
      }
      hg_desc[static_cast<size_t>(h)] = HeadOutputGroups{h_groups[static_cast<size_t>(h)].data(), ng};
    }

    std::vector<float> W_vocab(kVocab * kDout);
    std::vector<float> bias_vocab(kVocab);
    for (int32_t i = 0; i < kVocab * kDout; ++i) {
      W_vocab[static_cast<size_t>(i)] = static_cast<float>(rand_uniform(rng, -1.0, 1.0));
    }
    for (int32_t v = 0; v < kVocab; ++v) {
      bias_vocab[static_cast<size_t>(v)] = static_cast<float>(rand_uniform(rng, -0.2, 0.2));
    }
    const int32_t winner_k = trial % kVocab;

    auto sigma_O_fn = [&](const double* p, int32_t d) -> double {
      return eval_multihead_support(p, d, bias_b.data(), W_ptrs.data(), hg_desc.data(), kHeads, kDv);
    };

    const ArgmaxCertResult cert = certify_greedy_argmax(
        winner_k, W_vocab.data(), bias_vocab.data(),
        cand_ids.data(), kVocab, kDout, sigma_O_fn);
    if (!cert.certified) {
      const int32_t ch = cert.worst_challenger;
      TEST_CHECK(ch >= 0 && ch != winner_k);
      TEST_CHECK(cert.worst_margin >= 0.0);

      std::vector<double> p_diff(kDout);
      for (int32_t d = 0; d < kDout; ++d) {
        p_diff[static_cast<size_t>(d)] =
            static_cast<double>(W_vocab[static_cast<size_t>(ch * kDout + d)]) -
            static_cast<double>(W_vocab[static_cast<size_t>(winner_k * kDout + d)]);
      }
      std::vector<double> o_witness(kDout, 0.0);
      const double sup_w = eval_multihead_support_with_witness(
          p_diff.data(), kDout, bias_b.data(), W_ptrs.data(), hg_desc.data(),
          kHeads, kDv, o_witness.data());
      TEST_CHECK(std::isfinite(sup_w));

      double logit_k = static_cast<double>(bias_vocab[static_cast<size_t>(winner_k)]);
      double logit_ch = static_cast<double>(bias_vocab[static_cast<size_t>(ch)]);
      for (int32_t d = 0; d < kDout; ++d) {
        logit_k  += static_cast<double>(W_vocab[static_cast<size_t>(winner_k * kDout + d)]) * o_witness[static_cast<size_t>(d)];
        logit_ch += static_cast<double>(W_vocab[static_cast<size_t>(ch * kDout + d)]) * o_witness[static_cast<size_t>(d)];
      }
      // Concrete feasible flip/tie witness achieves exact margin >= 0!
      TEST_CHECK(std::fabs((logit_ch - logit_k) - cert.worst_margin) < 1.0e-11);
      TEST_CHECK(logit_ch >= logit_k - 1.0e-11);
      ++uncertified_witnesses;
    }
  }
  TEST_CHECK(uncertified_witnesses >= 80);

  std::printf("[PASS] test_exact_greedy_argmax_certificate_iff (2000 adversarial draws 0 flips, %d concrete flip witnesses)\n",
              uncertified_witnesses);
}

// =============================================================================
// Test 6: Anytime Cold-Block Pull Monotonically Shrinks Output Radius
// =============================================================================
void test_anytime_pull_monotonicity() {
  uint64_t rng = 0x51A7A1700006ULL;
  constexpr int32_t kDim       = 12;
  constexpr int32_t kColdBlks  = 12;

  for (int trial = 0; trial < 100; ++trial) {
    // Active block exact mass and exact value
    double z_ex = rand_uniform(rng, 25.0, 60.0);
    std::vector<double> o_ex(kDim);
    std::vector<float>  c_act0(kDim);
    for (int32_t d = 0; d < kDim; ++d) {
      c_act0[static_cast<size_t>(d)] = static_cast<float>(rand_uniform(rng, -1.0, 1.0));
      o_ex[static_cast<size_t>(d)]   = z_ex * static_cast<double>(c_act0[static_cast<size_t>(d)]);
    }

    // Generate kColdBlks cold blocks with true (m_b, v_b) strictly inside [L_b, U_b] x B(c_b, r_b)
    struct ColdBlock {
      int32_t id;
      double  L, U, m_true, r;
      std::vector<float> c;
      std::vector<float> v_true;
      bool pulled;
    };
    std::vector<ColdBlock> blocks(kColdBlks);

    double true_z_total = z_ex;
    std::vector<double> true_o_total = o_ex;

    for (int32_t b = 0; b < kColdBlks; ++b) {
      ColdBlock& cb = blocks[static_cast<size_t>(b)];
      cb.id = 100 + b;
      cb.L  = rand_uniform(rng, 0.05, 0.4);
      cb.U  = cb.L + rand_uniform(rng, 0.1, 1.5);
      cb.m_true = rand_uniform(rng, cb.L, cb.U);
      cb.r  = rand_uniform(rng, 0.05, 0.6);
      cb.c.resize(kDim);
      cb.v_true.resize(kDim);
      cb.pulled = false;

      std::vector<double> dir(kDim);
      double dsq = 0.0;
      for (int32_t d = 0; d < kDim; ++d) {
        cb.c[static_cast<size_t>(d)] = static_cast<float>(rand_uniform(rng, -1.5, 1.5));
        dir[static_cast<size_t>(d)]  = rand_uniform(rng, -1.0, 1.0);
        dsq += dir[static_cast<size_t>(d)] * dir[static_cast<size_t>(d)];
      }
      const double step = (dsq > 0.0) ? (rand_uniform(rng, 0.0, cb.r) / std::sqrt(dsq)) : 0.0;
      for (int32_t d = 0; d < kDim; ++d) {
        cb.v_true[static_cast<size_t>(d)] =
            static_cast<float>(static_cast<double>(cb.c[static_cast<size_t>(d)]) + step * dir[static_cast<size_t>(d)]);
        true_o_total[static_cast<size_t>(d)] += cb.m_true * static_cast<double>(cb.v_true[static_cast<size_t>(d)]);
      }
      true_z_total += cb.m_true;
    }

    std::vector<double> y_true(kDim);
    for (int32_t d = 0; d < kDim; ++d) y_true[static_cast<size_t>(d)] = true_o_total[static_cast<size_t>(d)] / true_z_total;

    // Fixed probe direction p for checking monotone shrinkage of exact support sigma_{Y^{(r)}}(p)
    std::vector<double> p_probe(kDim);
    for (int32_t d = 0; d < kDim; ++d) p_probe[static_cast<size_t>(d)] = rand_uniform(rng, -1.5, 1.5);

    double prev_r_act   = std::numeric_limits<double>::infinity();
    double prev_r_fixed = std::numeric_limits<double>::infinity();
    double prev_sup_p   = std::numeric_limits<double>::infinity();
    double prev_sup_neg = std::numeric_limits<double>::infinity();

    std::vector<double> p_neg(kDim);
    for (int32_t d = 0; d < kDim; ++d) p_neg[static_cast<size_t>(d)] = -p_probe[static_cast<size_t>(d)];

    for (int32_t round = 0; round <= kColdBlks; ++round) {
      std::vector<float> c_act(kDim);
      std::vector<double> c_act_d(kDim);
      for (int32_t d = 0; d < kDim; ++d) {
        c_act_d[static_cast<size_t>(d)] = o_ex[static_cast<size_t>(d)] / z_ex;
        c_act[static_cast<size_t>(d)]   = static_cast<float>(c_act_d[static_cast<size_t>(d)]);
      }

      std::vector<OutputBallGroup> rem_groups;
      std::vector<OutputBallGroup> all_groups_support;
      all_groups_support.push_back(OutputBallGroup{z_ex, z_ex, c_act.data(), 0.0, -1});

      // Fixed-center groups include exact singleton for pulled blocks + intervals for unpulled
      std::vector<OutputBallGroup> fixed_groups;
      for (int32_t b = 0; b < kColdBlks; ++b) {
        const ColdBlock& cb = blocks[static_cast<size_t>(b)];
        if (!cb.pulled) {
          OutputBallGroup g{cb.L, cb.U, cb.c.data(), cb.r, cb.id};
          rem_groups.push_back(g);
          all_groups_support.push_back(g);
          fixed_groups.push_back(g);
        } else {
          fixed_groups.push_back(OutputBallGroup{cb.m_true, cb.m_true, cb.v_true.data(), 0.0, cb.id});
        }
      }

      const double r_act = eval_head_output_ball_radius_f64(
          z_ex, c_act_d.data(), rem_groups.data(),
          static_cast<int32_t>(rem_groups.size()), kDim, 0.0);
      const double r_fixed = eval_head_output_ball_radius_f64(
          z_ex - [&]() {
            double pulled_m = 0.0;
            for (const auto& cb : blocks) if (cb.pulled) pulled_m += cb.m_true;
            return pulled_m;
          }(),
          c_act0.data(), fixed_groups.data(),
          static_cast<int32_t>(fixed_groups.size()), kDim, 0.0);
      const double sup_p = eval_fractional_support(
          p_probe.data(), kDim, all_groups_support.data(),
          static_cast<int32_t>(all_groups_support.size()));
      const double sup_neg = eval_fractional_support(
          p_neg.data(), kDim, all_groups_support.data(),
          static_cast<int32_t>(all_groups_support.size()));

      // Soundness at every step: true y lies inside certified ball!
      const double actual_err = l2_diff_f64(y_true, c_act_d);
      TEST_CHECK(actual_err <= r_act + 1.0e-11);

      // Strict/weak monotonic shrinkage at every round:
      TEST_CHECK(r_act <= prev_r_act + 1.0e-11);
      TEST_CHECK(r_fixed <= prev_r_fixed + 1.0e-11);
      TEST_CHECK(sup_p <= prev_sup_p + 1.0e-11);
      TEST_CHECK(sup_neg <= prev_sup_neg + 1.0e-11);
      prev_r_act   = r_act;
      prev_r_fixed = r_fixed;
      prev_sup_p   = sup_p;
      prev_sup_neg = sup_neg;

      if (round == kColdBlks) {
        TEST_CHECK(r_act == 0.0);
        TEST_CHECK(actual_err < 1.0e-11);
        break;
      }

      // Select next block via select_anytime_pull_block and verify argmax
      int32_t chosen_idx = -1;
      double  chosen_score = 0.0;
      const int32_t chosen_bid = select_anytime_pull_block(
          rem_groups.data(), static_cast<int32_t>(rem_groups.size()),
          c_act_d.data(), kDim, &chosen_idx, &chosen_score);
      TEST_CHECK(chosen_idx >= 0 && chosen_idx < static_cast<int32_t>(rem_groups.size()));
      TEST_CHECK(chosen_bid == rem_groups[static_cast<size_t>(chosen_idx)].block_id);

      // Verify chosen_score is true argmax over remaining blocks
      for (const auto& g : rem_groups) {
        double sq = 0.0;
        for (int32_t d = 0; d < kDim; ++d) {
          const double diff = static_cast<double>(g.c[d]) - c_act_d[static_cast<size_t>(d)];
          sq += diff * diff;
        }
        const double sc = g.U * (std::sqrt(sq) + g.r);
        TEST_CHECK(sc <= chosen_score + 1.0e-12);
      }

      // Pull chosen block into active set
      ColdBlock& pull_cb = blocks[static_cast<size_t>(chosen_bid - 100)];
      TEST_CHECK(!pull_cb.pulled);
      pull_cb.pulled = true;
      z_ex += pull_cb.m_true;
      for (int32_t d = 0; d < kDim; ++d) {
        o_ex[static_cast<size_t>(d)] += pull_cb.m_true * static_cast<double>(pull_cb.v_true[static_cast<size_t>(d)]);
      }
    }
  }

  std::printf("[PASS] test_anytime_pull_monotonicity (100 trials x 12 pulls, strictly monotone -> 0.0)\n");
}

// =============================================================================
// Test 7: Fail-Closed Validation on NaN / Inf / Invalid Bounds / Null Pointers
// =============================================================================
void test_fail_closed_guards() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  const float  fnan = std::numeric_limits<float>::quiet_NaN();
  const float  finf = std::numeric_limits<float>::infinity();

  float q[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float k[4] = {0.5f, -0.5f, 1.0f, -1.0f};
  double th[2] = {1.0, 0.1};

  // 1. rope_shift_logit_bound
  TEST_CHECK(std::isinf(rope_shift_logit_bound(q, k, th, 3, 4, 1.0, 0.0)));      // odd d_rope
  TEST_CHECK(std::isinf(rope_shift_logit_bound(q, k, th, 6, 4, 1.0, 0.0)));      // d_rope > d_total
  TEST_CHECK(std::isinf(rope_shift_logit_bound(q, k, th, 2, 0, 1.0, 0.0)));      // d_total <= 0
  TEST_CHECK(std::isinf(rope_shift_logit_bound(nullptr, k, th, 4, 4, 1.0, 0.0)));
  TEST_CHECK(std::isinf(rope_shift_logit_bound(q, k, th, 4, 4, qnan, 0.0)));
  TEST_CHECK(std::isinf(rope_shift_logit_bound(q, k, th, 4, 4, 1.0, pinf)));
  float q_nan[4] = {1.0f, fnan, 3.0f, 4.0f};
  TEST_CHECK(std::isinf(rope_shift_logit_bound(q_nan, k, th, 4, 4, 1.0, 0.0)));

  // 2. active_output_ball_radius
  float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  double pi_ok[2] = {0.5, 0.5};
  double pi_bad_sum[2] = {0.5, 0.6};
  double pi_neg[2] = {-0.1, 1.1};
  double dlo_ok[2] = {-0.1, -0.2};
  double dhi_ok[2] = {0.1, 0.2};
  double dlo_inv[2] = {0.5, -0.2};
  double dhi_nan[2] = {qnan, 0.2};
  TEST_CHECK(std::isinf(active_output_ball_radius(v, v, pi_bad_sum, dlo_ok, dhi_ok, 2, 2)));
  TEST_CHECK(std::isinf(active_output_ball_radius(v, v, pi_neg, dlo_ok, dhi_ok, 2, 2)));
  TEST_CHECK(std::isinf(active_output_ball_radius(v, v, pi_ok, dlo_inv, dhi_ok, 2, 2)));
  TEST_CHECK(std::isinf(active_output_ball_radius(v, v, pi_ok, dlo_ok, dhi_nan, 2, 2)));
  TEST_CHECK(std::isinf(active_output_ball_radius(q_nan, v, pi_ok, dlo_ok, dhi_ok, 2, 2)));
  TEST_CHECK(std::isinf(active_output_ball_radius(v, v, pi_ok, dlo_ok, dhi_ok, 0, 2)));

  // 3. ir_ortho_key_logit_bounds
  uint32_t mask[1] = {0x3u};
  float mu[4] = {0.1f, 0.2f, 0.0f, 0.0f};
  double alo = 0.0, ahi = 0.0, zlo = 0.0, zhi = 0.0;
  TEST_CHECK(!ir_ortho_key_logit_bounds(q_nan, mask, 4, mu, 0.1, 0.1, 4, 0.5, &alo, &ahi, &zlo, &zhi));
  TEST_CHECK(std::isinf(ahi) && std::isinf(zhi));
  TEST_CHECK(!ir_ortho_key_logit_bounds(q, mask, 4, mu, -0.1, 0.1, 4, 0.5, &alo, &ahi, &zlo, &zhi));
  TEST_CHECK(!ir_ortho_key_logit_bounds(q, mask, 4, mu, 0.1, qnan, 4, 0.5, &alo, &ahi, &zlo, &zhi));
  TEST_CHECK(!ir_ortho_key_logit_bounds(q, mask, 4, mu, 0.1, 0.1, 0, 0.5, &alo, &ahi, &zlo, &zhi));
  TEST_CHECK(!ir_ortho_key_logit_bounds(q, mask, 4, nullptr, 0.1, 0.1, 4, 0.5, &alo, &ahi, &zlo, &zhi));

  // 4. eval_fractional_support & Dinkelbach
  float c0[2] = {1.0f, 0.0f};
  float c_inf[2] = {finf, 0.0f};
  double p[2] = {1.0, 1.0};
  double p_nan[2] = {qnan, 1.0};
  OutputBallGroup g_zero_L{0.0, 1.0, c0, 0.1, 0};
  OutputBallGroup g_neg_L{-1.0, 1.0, c0, 0.1, 0};
  OutputBallGroup g_inverted{2.0, 1.0, c0, 0.1, 0};
  OutputBallGroup g_neg_r{1.0, 2.0, c0, -0.1, 0};
  OutputBallGroup g_nan_U{1.0, qnan, c0, 0.1, 0};
  OutputBallGroup g_inf_c{1.0, 2.0, c_inf, 0.1, 0};
  OutputBallGroup g_null_c{1.0, 2.0, nullptr, 0.1, 0};
  OutputBallGroup g_ok{1.0, 2.0, c0, 0.1, 0};

  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_zero_L, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_neg_L, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_inverted, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_neg_r, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_nan_U, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_inf_c, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_null_c, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p_nan, 2, &g_ok, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support(p, 2, &g_ok, 0)));

  TEST_CHECK(std::isinf(eval_fractional_support_dinkelbach_check(p, 2, &g_zero_L, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support_dinkelbach_check(p, 2, &g_inverted, 1)));
  TEST_CHECK(std::isinf(eval_fractional_support_dinkelbach_check(p_nan, 2, &g_ok, 1)));

  // 5. Value-aware radius helpers
  TEST_CHECK(std::isinf(eval_value_weighted_output_radius_scalar(0.0, 1.0, 0.5, 0.1)));
  TEST_CHECK(std::isinf(eval_value_weighted_output_radius_scalar(1.0, -0.1, 0.5, 0.1)));
  TEST_CHECK(std::isinf(eval_value_weighted_output_radius_scalar(1.0, 1.0, qnan, 0.1)));
  TEST_CHECK(std::isinf(eval_head_output_ball_radius_f64(0.0, c0, &g_ok, 1, 2)));
  TEST_CHECK(std::isinf(eval_head_output_ball_radius_f64(1.0, c0, &g_inverted, 1, 2)));
  TEST_CHECK(std::isinf(eval_head_output_ball_radius_f64(1.0, c_inf, &g_ok, 1, 2)));

  // 6. eval_multihead_support & certify_greedy_argmax
  float W0[4] = {1.0f, 0.0f, 0.0f, 1.0f};
  const float* Wp[1] = {W0};
  HeadOutputGroups hg[1] = {HeadOutputGroups{&g_ok, 1}};
  TEST_CHECK(std::isinf(eval_multihead_support(p_nan, 2, nullptr, Wp, hg, 1, 2)));
  TEST_CHECK(std::isinf(eval_multihead_support(p, 2, c_inf, Wp, hg, 1, 2)));
  TEST_CHECK(std::isinf(eval_multihead_support(p, 2, nullptr, Wp, hg, 0, 2)));

  float Wv[4] = {1.0f, 0.0f, 0.0f, 1.0f};
  int32_t cids[2] = {0, 1};
  auto nan_sigma = [&](const double*, int32_t) { return qnan; };
  auto ok_sigma  = [&](const double*, int32_t) { return -1.0; };
  const ArgmaxCertResult r_nan_s = certify_greedy_argmax(0, Wv, nullptr, cids, 2, 2, nan_sigma);
  TEST_CHECK(!r_nan_s.certified && std::isinf(r_nan_s.worst_margin));
  const ArgmaxCertResult r_nan_tail = certify_greedy_argmax(0, Wv, nullptr, cids, 2, 2, ok_sigma, qnan);
  TEST_CHECK(!r_nan_tail.certified && std::isinf(r_nan_tail.worst_margin));
  const ArgmaxCertResult r_inf_tail = certify_greedy_argmax(0, Wv, nullptr, cids, 2, 2, ok_sigma, pinf);
  TEST_CHECK(!r_inf_tail.certified && std::isinf(r_inf_tail.worst_margin));
  const ArgmaxCertResult r_bad_k = certify_greedy_argmax(-1, Wv, nullptr, cids, 2, 2, ok_sigma);
  TEST_CHECK(!r_bad_k.certified && std::isinf(r_bad_k.worst_margin));

  // 7. select_anytime_pull_block
  TEST_CHECK(select_anytime_pull_block(&g_inverted, 1, c0, 2) == -1);
  TEST_CHECK(select_anytime_pull_block(&g_nan_U, 1, c0, 2) == -1);
  TEST_CHECK(select_anytime_pull_block(&g_ok, 1, c_inf, 2) == -1);
  TEST_CHECK(select_anytime_pull_block(&g_ok, 0, c0, 2) == -1);
  TEST_CHECK(select_anytime_pull_block(nullptr, 1, c0, 2) == -1);

  std::printf("[PASS] test_fail_closed_guards (all NaN/Inf/invalid-domain paths fail closed)\n");
}

// =============================================================================
// Test 8: Security/Soundness Audit Regressions
//   - Singleton {winner_k} / duplicate {winner_k, winner_k} fail-closed
//   - n_vocab OOB rejection
//   - z_lo == 0 cold block with positive sum L
//   - Large constant-offset v with non-unit pi_sum = 1 +- 1e-4
//   - Strict 0-slack IR+ortho containment under exact Cauchy-Schwarz alignment
// =============================================================================
void test_audit_regressions() {
  // 8a. Singleton {winner_k} & duplicate {winner_k, winner_k} fail closed (P0-3)
  {
    float Wv[6] = {1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.5f};  // V=3, d_out=2
    float bv[3] = {0.5f, 0.0f, -0.5f};
    auto ok_sigma = [&](const double*, int32_t) { return -0.75; };

    int32_t singleton[1] = {0};
    const ArgmaxCertResult r_sing =
        certify_greedy_argmax(0, Wv, bv, singleton, 1, 2, ok_sigma);
    TEST_CHECK(!r_sing.certified && std::isinf(r_sing.worst_margin) && r_sing.worst_challenger == -1);

    int32_t dups[3] = {0, 0, 0};
    const ArgmaxCertResult r_dup =
        certify_greedy_argmax(0, Wv, bv, dups, 3, 2, ok_sigma);
    TEST_CHECK(!r_dup.certified && std::isinf(r_dup.worst_margin) && r_dup.worst_challenger == -1);

    // Explicit finite negative tail_upper_bound certifies singleton shortlist cleanly
    const ArgmaxCertResult r_sing_tail_ok =
        certify_greedy_argmax(0, Wv, bv, singleton, 1, 2, ok_sigma, -0.2);
    TEST_CHECK(r_sing_tail_ok.certified && std::fabs(r_sing_tail_ok.worst_margin - (-0.2)) < 1e-15);

    // Explicit non-negative tail_upper_bound rejects singleton shortlist
    const ArgmaxCertResult r_sing_tail_fail =
        certify_greedy_argmax(0, Wv, bv, singleton, 1, 2, ok_sigma, 0.0);
    TEST_CHECK(!r_sing_tail_fail.certified && r_sing_tail_fail.worst_margin == 0.0);

    // 8b. n_vocab OOB rejection
    int32_t valid_cands[3] = {0, 1, 2};
    const ArgmaxCertResult r_in_bounds = certify_greedy_argmax(
        0, Wv, bv, valid_cands, 3, 2, ok_sigma,
        -std::numeric_limits<double>::infinity(), /*n_vocab=*/3);
    TEST_CHECK(r_in_bounds.certified && r_in_bounds.worst_margin < 0.0);

    const ArgmaxCertResult r_oob_winner = certify_greedy_argmax(
        3, Wv, bv, valid_cands, 3, 2, ok_sigma,
        -std::numeric_limits<double>::infinity(), /*n_vocab=*/3);
    TEST_CHECK(!r_oob_winner.certified && std::isinf(r_oob_winner.worst_margin));

    int32_t oob_cands[2] = {0, 3};
    const ArgmaxCertResult r_oob_cand = certify_greedy_argmax(
        0, Wv, bv, oob_cands, 2, 2, ok_sigma,
        -std::numeric_limits<double>::infinity(), /*n_vocab=*/3);
    TEST_CHECK(!r_oob_cand.certified && std::isinf(r_oob_cand.worst_margin));

    const ArgmaxCertResult r_zero_vocab = certify_greedy_argmax(
        0, Wv, bv, valid_cands, 3, 2, ok_sigma,
        -std::numeric_limits<double>::infinity(), /*n_vocab=*/0);
    TEST_CHECK(!r_zero_vocab.certified && std::isinf(r_zero_vocab.worst_margin));

    const ArgmaxCertResult r_neg_vocab = certify_greedy_argmax(
        0, Wv, bv, valid_cands, 3, 2, ok_sigma,
        -std::numeric_limits<double>::infinity(), /*n_vocab=*/-2);
    TEST_CHECK(!r_neg_vocab.certified && std::isinf(r_neg_vocab.worst_margin));
  }

  // 8c. z_lo == 0 cold block with positive active sum L > 0 (P2-2)
  {
    float c_act[3]   = {1.0f, 0.0f, 0.0f};
    float c_cold1[3] = {4.0f, 2.0f, 0.0f};
    float c_cold2[3] = {-3.0f, -1.0f, 1.0f};
    double p[3]      = {1.0, 0.5, -0.25};

    OutputBallGroup groups[3] = {
        {5.0, 5.0, c_act,   0.0,  0},
        {0.0, 2.0, c_cold1, 0.3,  1},
        {0.0, 1.5, c_cold2, 0.25, 2},
    };
    int32_t split_k = -1;
    std::vector<double> y_star(3, 0.0);
    const double s_exact = eval_fractional_support(p, 3, groups, 3, &split_k);
    const double s_wit   = eval_fractional_support_with_witness(p, 3, groups, 3, y_star.data(), nullptr);
    double dink_res = 0.0;
    const double s_dink  = eval_fractional_support_dinkelbach_check(p, 3, groups, 3, &dink_res);
    TEST_CHECK(std::isfinite(s_exact) && std::isfinite(s_wit) && std::isfinite(s_dink));
    TEST_CHECK(std::fabs(s_exact - s_wit) < 1e-13);
    TEST_CHECK(std::fabs(s_exact - s_dink) < 1e-12);
    TEST_CHECK(std::fabs(dink_res) < 1e-11);

    // Brute-force verify across all 2^3 corners
    const double p_norm = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    double b[3];
    for (int j = 0; j < 3; ++j) {
      b[j] = p[0] * groups[j].c[0] + p[1] * groups[j].c[1] + p[2] * groups[j].c[2] + groups[j].r * p_norm;
    }
    double s_brute = -std::numeric_limits<double>::infinity();
    for (uint32_t m = 0; m < 8u; ++m) {
      double num = 0.0, den = 0.0;
      for (int j = 0; j < 3; ++j) {
        const double w = ((m >> j) & 1u) ? groups[j].U : groups[j].L;
        num += w * b[j];
        den += w;
      }
      if (den > 0.0) s_brute = std::max(s_brute, num / den);
    }
    TEST_CHECK(std::fabs(s_exact - s_brute) < 1e-12);

    // All-zero L_j (sum L == 0) MUST still fail closed (+inf)
    OutputBallGroup all_zero_L[2] = {
        {0.0, 2.0, c_cold1, 0.3, 1},
        {0.0, 1.5, c_cold2, 0.25, 2},
    };
    TEST_CHECK(std::isinf(eval_fractional_support(p, 3, all_zero_L, 2)));
    TEST_CHECK(std::isinf(eval_fractional_support_with_witness(p, 3, all_zero_L, 2, y_star.data())));
    TEST_CHECK(std::isinf(eval_fractional_support_dinkelbach_check(p, 3, all_zero_L, 2)));
  }

  // 8d. Large constant-offset v (diam == 0) with non-unit sum(pi) = 1.0 +- 1e-4 (P2-2)
  {
    const int32_t n = 4;
    const int32_t dv = 4;
    std::vector<float> v_const(static_cast<size_t>(n * dv));
    for (int32_t t = 0; t < n; ++t) {
      v_const[static_cast<size_t>(t * dv + 0)] = 10000.0f;
      v_const[static_cast<size_t>(t * dv + 1)] = -5000.0f;
      v_const[static_cast<size_t>(t * dv + 2)] = 2500.0f;
      v_const[static_cast<size_t>(t * dv + 3)] = 0.0f;
    }
    const double dlo[4] = {0.0, 0.0, 0.0, 0.0};
    const double dhi[4] = {0.0, 0.0, 0.0, 0.0};

    for (double eps : {-1.0e-4, 1.0e-4}) {
      const double pi_sum = 1.0 + eps;
      const double pi[4]  = {0.25 * pi_sum, 0.25 * pi_sum, 0.25 * pi_sum, 0.25 * pi_sum};
      std::vector<double> y_exact(dv, 0.0), y_hat(dv, 0.0);
      for (int32_t t = 0; t < n; ++t) {
        for (int32_t d = 0; d < dv; ++d) {
          y_exact[static_cast<size_t>(d)] += 0.25 * static_cast<double>(v_const[static_cast<size_t>(t * dv + d)]);
          y_hat[static_cast<size_t>(d)]   += pi[t] * static_cast<double>(v_const[static_cast<size_t>(t * dv + d)]);
        }
      }
      const double actual_l2 = l2_diff_f64(y_exact, y_hat);
      const double r_a = active_output_ball_radius(
          v_const.data(), v_const.data(), pi, dlo, dhi, n, dv, false);
      TEST_CHECK(std::isfinite(r_a));
      TEST_CHECK(actual_l2 > 1.0);  // Non-trivial error despite zero diameter & v_exact == v_hat!
      TEST_CHECK(actual_l2 <= r_a);
    }
  }

  // 8e. Strict 0-slack IR+ortho containment under exact Cauchy-Schwarz parallel alignment (P1-2)
  {
    constexpr int32_t kDim = 8;
    const uint32_t mask[1] = {0x0Fu};  // dims 0..3 IR, dims 4..7 ortho
    float keys[2 * kDim] = {
        // Token 0: IR = (1.3, -0.7, 0.4, 2.1), ortho = (0.6, -0.8, 0.3, -0.5)
        1.3f, -0.7f, 0.4f, 2.1f, 0.6f, -0.8f, 0.3f, -0.5f,
        // Token 1: IR = (1.7, -0.3, 0.8, 1.7), ortho = (-0.6, 0.8, -0.3, 0.5)
        1.7f, -0.3f, 0.8f, 1.7f, -0.6f, 0.8f, -0.3f, 0.5f,
    };
    float mu_ir[kDim] = {};
    double rho_ir = 0.0, ortho_d = 0.0;
    TEST_CHECK(compute_ir_ortho_block_envelope(keys, 2, kDim, mask, mu_ir, &rho_ir, &ortho_d));

    // Align query strictly parallel to (k_0 - mu_ir) on IR and k_0 on ortho (tightest possible corner!)
    float q_align[kDim];
    for (int32_t c = 0; c < 4; ++c) q_align[c] = keys[c] - mu_ir[c];
    for (int32_t c = 4; c < 8; ++c) q_align[c] = keys[c];

    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    double alo = 0.0, ahi = 0.0, zlo = 0.0, zhi = 0.0;
    TEST_CHECK(ir_ortho_key_logit_bounds(
        q_align, mask, kDim, mu_ir, rho_ir, ortho_d, 2, scale, &alo, &ahi, &zlo, &zhi));
    const double l0 = dot_f64_f32(q_align, keys, kDim) * scale;
    const double l1 = dot_f64_f32(q_align, keys + kDim, kDim) * scale;
    // Strict 0-slack containment (exact equality hits the boundary without 2-ULP nextafter!)
    TEST_CHECK(l0 >= alo && l0 <= ahi);
    TEST_CHECK(l1 >= alo && l1 <= ahi);
    const double ex_z = std::exp(l0) + std::exp(l1);
    TEST_CHECK(ex_z >= zlo && ex_z <= zhi);
  }

  std::printf("[PASS] test_audit_regressions (singleton fail-closed, n_vocab OOB, z_lo=0, pi_sum drift, 0-slack IR+ortho)\n");
}

}  // namespace

int main() {
  test_rope_shift_and_tanh_bound();
  test_ir_ortho_key_envelope();
  test_fractional_support_exact();
  test_multihead_minkowski_support();
  test_exact_greedy_argmax_certificate_iff();
  test_anytime_pull_monotonicity();
  test_fail_closed_guards();
  test_audit_regressions();
  std::printf("[ALL PASS] test_output_cert: 8/8 suites passed.\n");
  return 0;
}
