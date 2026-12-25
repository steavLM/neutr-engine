// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_lm_cert_core.cpp — Pure-Host Unit & Simulation Tests for lm_cert_core.cuh
// =============================================================================

#include "lm_cert_core.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

using namespace strata::lm_cert_core;

void test_slmc_header_layout() {
  CHECK(sizeof(SlmcHeader) == 64u);
  CHECK(kSlmcVersion == 1u);
  CHECK(kSlmcFlagPerRowE == 1u);
  CHECK(offsetof(SlmcHeader, magic) == 0u);
  CHECK(offsetof(SlmcHeader, version) == 6u);
  CHECK(offsetof(SlmcHeader, vocab) == 8u);
  CHECK(offsetof(SlmcHeader, hidden) == 12u);
  CHECK(offsetof(SlmcHeader, rank) == 16u);
  CHECK(offsetof(SlmcHeader, flags) == 20u);
  CHECK(offsetof(SlmcHeader, u_off) == 24u);
  CHECK(offsetof(SlmcHeader, c_off) == 32u);
  CHECK(offsetof(SlmcHeader, r_off) == 40u);
  CHECK(offsetof(SlmcHeader, e_off) == 48u);
  CHECK(offsetof(SlmcHeader, eps_ortho) == 56u);
  CHECK(offsetof(SlmcHeader, max_fp16_err) == 60u);
}

void test_exact_ru_primitives() {
  const float fmax = std::numeric_limits<float>::max();
  const float inf  = std::numeric_limits<float>::infinity();

  // Tiny positive increment below 0.5 ULP of 1.0f MUST bump up to nextafter(1.0f, +inf).
  const float one_plus_tiny = fmaf_ru_compat(1.0f, 1.0f, 1e-20f);
  CHECK(one_plus_tiny == std::nextafter(1.0f, inf));
  CHECK(static_cast<double>(one_plus_tiny) > 1.0 + 1e-20);

  // Tiny negative decrement below 0.5 ULP of 1.0f MUST stay at 1.0f (exact ceiling).
  const float one_minus_tiny = fmaf_ru_compat(1.0f, 1.0f, -1e-20f);
  CHECK(one_minus_tiny == 1.0f);

  // Exact product + zero stays exact.
  CHECK(fmaf_ru_compat(3.5f, 2.0f, 0.0f) == 7.0f);

  // Negative overflow rounds toward +infinity -> -FLT_MAX.
  CHECK(fmaf_ru_compat(-fmax, 1.0f, -fmax) == -fmax);
  CHECK(fmaf_ru_compat(-fmax, 1.0f, -1e20f) == -fmax);

  // Positive overflow -> +inf.
  CHECK(fmaf_ru_compat(fmax, 1.0f, fmax) == inf);

  // sqrtf_ru_compat: exact square stays exact; non-exact square satisfies f^2 >= x.
  CHECK(sqrtf_ru_compat(0.0f) == 0.0f);
  CHECK(sqrtf_ru_compat(9.0f) == 3.0f);
  const float sq2 = sqrtf_ru_compat(2.0f);
  CHECK(static_cast<double>(sq2) * static_cast<double>(sq2) >= 2.0);
  const float sq2_prev = std::nextafter(sq2, 0.0f);
  CHECK(static_cast<double>(sq2_prev) * static_cast<double>(sq2_prev) < 2.0);

  // Extreme positive float near FLT_MAX.
  const float sqmax = sqrtf_ru_compat(fmax);
  CHECK(static_cast<double>(sqmax) * static_cast<double>(sqmax) >= static_cast<double>(fmax));

  // Random exactness check on fmaf_ru_compat & sqrtf_ru_compat.
  std::mt19937 rng(0x51A7A001u);
  std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
  std::uniform_real_distribution<float> pdist(1e-6f, 1e6f);
  for (int i = 0; i < 4096; ++i) {
    const float a = dist(rng);
    const float b = dist(rng);
    const float c = dist(rng);
    const float ru = fmaf_ru_compat(a, b, c);
    const double exact_p = static_cast<double>(a) * static_cast<double>(b);
    const double exact_s = exact_p + static_cast<double>(c);
    const double v = exact_s - exact_p;
    const double err = (exact_p - (exact_s - v)) + (static_cast<double>(c) - v);
    const double diff = (static_cast<double>(ru) - exact_s) - err;
    CHECK(diff >= 0.0);

    const float x = pdist(rng);
    const float sr = sqrtf_ru_compat(x);
    CHECK(static_cast<double>(sr) * static_cast<double>(sr) >= static_cast<double>(x));
    const float sr_prev = std::nextafter(sr, 0.0f);
    CHECK(static_cast<double>(sr_prev) * static_cast<double>(sr_prev) < static_cast<double>(x));
  }
}

void test_scan_ub_qwen_vs_glimmer_parity_and_roundup() {
  std::mt19937 rng(0xC327B007u);
  std::normal_distribution<float> nrm(0.0f, 1.5f);
  std::uniform_real_distribution<float> u_pos(0.0f, 2.5f);
  std::uniform_real_distribution<float> u_eps(0.0f, 1e-2f);

  // Test both R=32 (Qwen & Glimmer) and R=64 (Glimmer).
  const int ranks[2] = {32, 64};
  for (int ri = 0; ri < 2; ++ri) {
    const int R = ranks[ri];
    constexpr int V = 256;
    std::vector<float> p(static_cast<size_t>(R));
    std::vector<float> C(static_cast<size_t>(V) * static_cast<size_t>(R));
    std::vector<float> Rv(static_cast<size_t>(V));
    std::vector<float> Ev(static_cast<size_t>(V));

    for (int trial = 0; trial < 32; ++trial) {
      for (int k = 0; k < R; ++k) p[static_cast<size_t>(k)] = nrm(rng);
      for (int v = 0; v < V; ++v) {
        for (int k = 0; k < R; ++k) {
          C[static_cast<size_t>(v) * static_cast<size_t>(R) + static_cast<size_t>(k)] = nrm(rng);
        }
        Rv[static_cast<size_t>(v)] = u_pos(rng);
        Ev[static_cast<size_t>(v)] = u_eps(rng);
      }

      const float x2 = 10.0f + u_pos(rng) * 20.0f;
      const float p2 = x2 * (0.2f + 0.79f * (static_cast<float>(trial) / 31.0f));
      const float eps_ortho = 1e-4f;

      float q_xn = 0.0f, q_xp = 0.0f;
      float g_xn = 0.0f, g_xp = 0.0f;
      compute_perp_norms<false>(x2, p2, eps_ortho, q_xn, q_xp);
      compute_perp_norms<true>(x2, p2, eps_ortho, g_xn, g_xp);

      CHECK(g_xn >= q_xn);
      CHECK(g_xp >= q_xp);
      CHECK(static_cast<double>(g_xn) * static_cast<double>(g_xn) >= static_cast<double>(x2));
      const float perp_sq_f32 = std::max(0.0f, x2 - p2) + eps_ortho * x2;
      CHECK(static_cast<double>(g_xp) * static_cast<double>(g_xp) >= static_cast<double>(perp_sq_f32));

      // Softcap saturation guard mirrors k_lm_cert_scan_ub_core (HAS_SOFTCAP=true).
      const float pre_tanh_scale = 0.19611613513818404f / 20.0f;
      const float sat_raw = 8.5f / pre_tanh_scale;
      const float seed_hi = sat_raw + 50.0f;
      const float thresh_glimmer = std::fmin(seed_hi, sat_raw);
      CHECK(thresh_glimmer == sat_raw);

      for (int v = 0; v < V; ++v) {
        const float* cv = C.data() + static_cast<size_t>(v) * static_cast<size_t>(R);
        // Simulate exact float dot product order used in scan_ub_dot_m<R>
        float d = 0.0f;
        for (int k = 0; k < R; k += 8) {
          float part = std::fmaf(cv[k + 0], p[static_cast<size_t>(k + 0)],
                                 cv[k + 1] * p[static_cast<size_t>(k + 1)]);
          part = std::fmaf(cv[k + 2], p[static_cast<size_t>(k + 2)], part);
          part = std::fmaf(cv[k + 3], p[static_cast<size_t>(k + 3)], part);
          part = std::fmaf(cv[k + 4], p[static_cast<size_t>(k + 4)], part);
          part = std::fmaf(cv[k + 5], p[static_cast<size_t>(k + 5)], part);
          part = std::fmaf(cv[k + 6], p[static_cast<size_t>(k + 6)], part);
          part = std::fmaf(cv[k + 7], p[static_cast<size_t>(k + 7)], part);
          d += part;
        }
        const float r_v = Rv[static_cast<size_t>(v)];
        const float e_v = Ev[static_cast<size_t>(v)];

        const float ub_qwen = compute_ub_scalar<false>(d, r_v, q_xp, e_v, q_xn);
        const float ub_qwen_ref = std::fmaf(r_v, q_xp, std::fmaf(e_v, q_xn, d));
        CHECK(std::memcmp(&ub_qwen, &ub_qwen_ref, sizeof(float)) == 0);

        const float ub_glimmer = compute_ub_scalar<true>(d, r_v, g_xp, e_v, g_xn);
        const double ub_exact_d =
            static_cast<double>(d) +
            static_cast<double>(e_v) * static_cast<double>(g_xn) +
            static_cast<double>(r_v) * static_cast<double>(g_xp);
        CHECK(ub_glimmer >= ub_qwen);
        CHECK(static_cast<double>(ub_glimmer) >= ub_exact_d);

        // Verify survivor superset invariant: if Qwen keeps v against seed, Glimmer keeps v.
        const float seed_val = 2.0f;
        if (ub_qwen >= seed_val) {
          CHECK(ub_glimmer >= seed_val);
        }
      }
    }
  }
}

void test_softcap_and_zero_vectors() {
  // Zero hidden vector & zero residual -> Glimmer UB still >= 1e-6f (strict slack).
  float xn = -1.0f, xp = -1.0f;
  compute_perp_norms<true>(0.0f, 0.0f, 1e-4f, xn, xp);
  CHECK(xn == 0.0f);
  CHECK(xp == 0.0f);

  const float ub_q = compute_ub_scalar<false>(0.0f, 0.0f, xp, 0.0f, xn);
  const float ub_g = compute_ub_scalar<true>(0.0f, 0.0f, xp, 0.0f, xn);
  CHECK(ub_q == 0.0f);
  CHECK(ub_g == 1e-6f);
  CHECK(ub_g >= ub_q);

  // Negative x2-p2 (FP rounding cancellation) clamps safely to 0 before adding eps_ortho*x2.
  compute_perp_norms<false>(10.0f, 10.5f, 1e-4f, xn, xp);
  CHECK(std::isfinite(xn) && std::isfinite(xp) && xp > 0.0f);
  float g_xn = 0.0f, g_xp = 0.0f;
  compute_perp_norms<true>(10.0f, 10.5f, 1e-4f, g_xn, g_xp);
  CHECK(g_xn >= xn && g_xp >= xp);
}

}  // namespace

int main() {
  test_slmc_header_layout();
  test_exact_ru_primitives();
  test_scan_ub_qwen_vs_glimmer_parity_and_roundup();
  test_softcap_and_zero_vectors();
  if (g_failures != 0) {
    std::fprintf(stderr, "[test_lm_cert_core] FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[test_lm_cert_core] PASS (%d checks)\n", g_checks);
  return 0;
}
