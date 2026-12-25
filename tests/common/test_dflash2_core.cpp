// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_dflash2_core.cpp — Pure-Host Unit & Simulation Tests for dflash2_core.cuh
// =============================================================================

#include "dflash2_core.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

using namespace strata::dflash2_core;

template <int MAX_K, bool CLAMP_SENTINEL>
void simulate_prune_rescored_topk(
    std::vector<float>& top_vals,
    std::vector<int32_t>& top_ids,
    int32_t n_pos,
    int32_t rescore_k) {
  static_assert(MAX_K >= 2 && (MAX_K & (MAX_K - 1)) == 0,
                "MAX_K must be a power of two >= 2");
  for (int32_t p = 0; p < n_pos; ++p) {
    float   s_v[MAX_K];
    int32_t s_i[MAX_K];
    const size_t base = static_cast<size_t>(p) * static_cast<size_t>(rescore_k);
    for (int tid = 0; tid < MAX_K; ++tid) {
      if (tid < rescore_k) {
        s_v[tid] = sanitize_topk_score(top_vals[base + static_cast<size_t>(tid)]);
        s_i[tid] = top_ids[base + static_cast<size_t>(tid)];
      } else {
        s_v[tid] = kTopkSentinelScore;
        s_i[tid] = kTopkSentinelId;
      }
    }
    // Parallel dedup snapshot (earlier lane wins).
    bool drop[MAX_K] = {};
    for (int tid = 0; tid < rescore_k; ++tid) {
      const int32_t my_id = s_i[tid];
      for (int prev = 0; prev < tid; ++prev) {
        if (s_i[prev] == my_id) {
          drop[tid] = true;
          break;
        }
      }
    }
    for (int tid = 0; tid < rescore_k; ++tid) {
      if (drop[tid]) {
        s_v[tid] = kTopkSentinelScore;
        s_i[tid] = kTopkSentinelId;
      }
    }
    // Exact MAX_K-element bitonic network matching prune_rescored_topk_impl.
    for (int k_bit = 2; k_bit <= MAX_K; k_bit <<= 1) {
      for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
        for (int tid = 0; tid < MAX_K; ++tid) {
          const int ixj = tid ^ j_bit;
          if (ixj > tid) {
            float   sa = s_v[tid], sb = s_v[ixj];
            int32_t ia = s_i[tid], ib = s_i[ixj];
            bitonic_pair_step(sa, ia, sb, ib, (tid & k_bit) == 0);
            s_v[tid] = sa; s_i[tid] = ia;
            s_v[ixj] = sb; s_i[ixj] = ib;
          }
        }
      }
    }
    for (int tid = 0; tid < rescore_k; ++tid) {
      top_vals[base + static_cast<size_t>(tid)] = s_v[tid];
      top_ids[base + static_cast<size_t>(tid)]  = finalize_topk_id<CLAMP_SENTINEL>(s_i[tid]);
    }
  }
}

void test_cand_better_basic_and_ties() {
  // Higher score wins regardless of ID order.
  CHECK(cand_better(2.5f, 100, 1.5f, 1));
  CHECK(!cand_better(1.5f, 1, 2.5f, 100));
  CHECK(cand_better(-1.0f, 5, -2.0f, 2));

  // Equal score tie-breaks toward smaller ID (irreflexive on identical pair).
  CHECK(cand_better(3.0f, 7, 3.0f, 8));
  CHECK(!cand_better(3.0f, 8, 3.0f, 7));
  CHECK(!cand_better(3.0f, 7, 3.0f, 7));

  // Signed zeros compare equal and tie-break by smaller ID.
  CHECK(cand_better(-0.0f, 3, +0.0f, 4));
  CHECK(cand_better(+0.0f, 3, -0.0f, 4));
  CHECK(!cand_better(-0.0f, 4, +0.0f, 3));

  // Valid ID (>= 0) always beats invalid ID (< 0).
  CHECK(cand_better(-1e30f, 0, 1e30f, -1));
  CHECK(!cand_better(1e30f, -1, -1e30f, 0));
  CHECK(!cand_better(1.0f, -2, 0.0f, -1));
  CHECK(!cand_better(1.0f, -1, 1.0f, -2));
  CHECK(cand_better(0.0f, 0, 0.0f, -100));
}

void test_cand_better_nan_and_inf() {
  const float inf  = std::numeric_limits<float>::infinity();
  const float ninf = -inf;
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  // +/-Inf ordering against finite values and ties.
  CHECK(cand_better(inf, 10, 1e30f, 1));
  CHECK(!cand_better(1e30f, 1, inf, 10));
  CHECK(cand_better(inf, 2, inf, 5));
  CHECK(!cand_better(inf, 5, inf, 2));
  CHECK(cand_better(-1e30f, 9, ninf, 1));
  CHECK(!cand_better(ninf, 1, -1e30f, 9));
  CHECK(cand_better(ninf, 1, ninf, 2));
  CHECK(!cand_better(ninf, 2, ninf, 1));
  CHECK(cand_better(inf, 9, ninf, 0));

  // NaN never beats finite, +/-inf, or another NaN when both IDs are valid.
  CHECK(!cand_better(qnan, 0, 0.0f, 1));
  CHECK(!cand_better(0.0f, 0, qnan, 1));
  CHECK(!cand_better(qnan, 0, ninf, 1));
  CHECK(!cand_better(ninf, 0, qnan, 1));
  CHECK(!cand_better(qnan, 0, inf, 1));
  CHECK(!cand_better(inf, 0, qnan, 1));
  CHECK(!cand_better(qnan, 0, qnan, 1));
  CHECK(!cand_better(qnan, 1, qnan, 0));

  // Validity guard still applies when comparing valid NaN against invalid ID.
  CHECK(cand_better(qnan, 0, 100.0f, -1));
  CHECK(!cand_better(qnan, -1, 0.0f, 0));
}

void test_bitonic_dedup_exact_and_randomized() {
  const float inf  = std::numeric_limits<float>::infinity();
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  // Two-position batch:
  //   pos 0: dup id=42 (earlier slot 1.0f MUST win over later 9.0f), dup id=10,
  //          tie on 5.0f (ids 9 vs 3), NaN, +Inf, -Inf.
  //   pos 1: heavy duplicates leaving sentinel slots at tail (tests n_pos > 1
  //          indexing and CLAMP_SENTINEL=false vs true).
  constexpr int32_t kRescore = 12;
  std::vector<float> v0 = {
      1.0f, 5.0f, 5.0f, 9.0f, 2.0f, qnan, inf, -inf, 4.0f, 4.0f, 7.5f, -2.0f,
      2.0f, 8.0f, 3.0f, 9.0f, 1.0f, 7.0f, 4.0f, 6.0f, 2.0f, 5.0f, 1.0f, 0.0f
  };
  std::vector<int32_t> i0 = {
      42, 9, 3, 42, 11, 77, 88, 99, 10, 10, 7, 12,
      100, 100, 100, 100, 200, 200, 200, 200, 100, 200, kTopkSentinelId, 300
  };
  auto v_nc = v0, v_cl = v0;
  auto i_nc = i0, i_cl = i0;
  simulate_prune_rescored_topk<64, false>(v_nc, i_nc, 2, kRescore);
  simulate_prune_rescored_topk<64, true>(v_cl, i_cl, 2, kRescore);

  const std::vector<float> exp_v = {
      // pos 0
      7.5f, 5.0f, 5.0f, 4.0f, 2.0f, 1.0f, -2.0f,
      kTopkSentinelScore, kTopkSentinelScore, kTopkSentinelScore,
      kTopkSentinelScore, kTopkSentinelScore,
      // pos 1 (surviving: (2.0,100), (1.0,200), (0.0,300), (1.0,SENT) + 8 dup->SENT)
      2.0f, 1.0f, 1.0f, 0.0f,
      kTopkSentinelScore, kTopkSentinelScore, kTopkSentinelScore, kTopkSentinelScore,
      kTopkSentinelScore, kTopkSentinelScore, kTopkSentinelScore, kTopkSentinelScore
  };
  const std::vector<int32_t> exp_id_nc = {
      7, 3, 9, 10, 11, 42, 12, 77, 88, 99, kTopkSentinelId, kTopkSentinelId,
      100, 200, kTopkSentinelId, 300,
      kTopkSentinelId, kTopkSentinelId, kTopkSentinelId, kTopkSentinelId,
      kTopkSentinelId, kTopkSentinelId, kTopkSentinelId, kTopkSentinelId
  };
  const std::vector<int32_t> exp_id_cl = {
      7, 3, 9, 10, 11, 42, 12, 77, 88, 99, 0, 0,
      100, 200, 0, 300,
      0, 0, 0, 0, 0, 0, 0, 0
  };
  for (int i = 0; i < 2 * kRescore; ++i) {
    CHECK(v_nc[static_cast<size_t>(i)] == exp_v[static_cast<size_t>(i)]);
    CHECK(v_cl[static_cast<size_t>(i)] == exp_v[static_cast<size_t>(i)]);
    CHECK(i_nc[static_cast<size_t>(i)] == exp_id_nc[static_cast<size_t>(i)]);
    CHECK(i_cl[static_cast<size_t>(i)] == exp_id_cl[static_cast<size_t>(i)]);
  }

  // Randomized 64-element stress test against std::sort reference (with dupes & ties).
  std::mt19937 rng(0xDF2C0AE1u);
  std::uniform_int_distribution<int32_t> score_bucket(-5, 5);
  std::uniform_int_distribution<int32_t> id_dist(1, 48);
  std::uniform_int_distribution<int32_t> k_dist(1, 64);

  for (int trial = 0; trial < 32; ++trial) {
    const int32_t rk = (trial == 0) ? 64 : k_dist(rng);
    std::vector<float>   in_v(static_cast<size_t>(rk));
    std::vector<int32_t> in_i(static_cast<size_t>(rk));
    for (int32_t t = 0; t < rk; ++t) {
      in_v[static_cast<size_t>(t)] = static_cast<float>(score_bucket(rng));
      in_i[static_cast<size_t>(t)] = id_dist(rng);
    }
    if (rk >= 3) {
      in_v[1] = qnan;
      in_v[2] = inf;
    }

    // Reference: sanitize -> earlier-wins dedup -> std::sort DESC score, ASC id.
    struct Entry { float v; int32_t id; };
    std::vector<Entry> ref(static_cast<size_t>(rk));
    for (int32_t t = 0; t < rk; ++t) {
      float   sv = sanitize_topk_score(in_v[static_cast<size_t>(t)]);
      int32_t si = in_i[static_cast<size_t>(t)];
      for (int32_t p = 0; p < t; ++p) {
        if (in_i[static_cast<size_t>(p)] == si) {
          sv = kTopkSentinelScore;
          si = kTopkSentinelId;
          break;
        }
      }
      ref[static_cast<size_t>(t)] = {sv, si};
    }
    std::sort(ref.begin(), ref.end(), [](const Entry& a, const Entry& b) {
      return (a.v > b.v) || (a.v == b.v && a.id < b.id);
    });

    auto sim_v_nc = in_v, sim_v_cl = in_v;
    auto sim_i_nc = in_i, sim_i_cl = in_i;
    simulate_prune_rescored_topk<64, false>(sim_v_nc, sim_i_nc, 1, rk);
    simulate_prune_rescored_topk<64, true>(sim_v_cl, sim_i_cl, 1, rk);

    for (int32_t t = 0; t < rk; ++t) {
      const size_t idx = static_cast<size_t>(t);
      CHECK(sim_v_nc[idx] == ref[idx].v);
      CHECK(sim_v_cl[idx] == ref[idx].v);
      CHECK(sim_i_nc[idx] == ref[idx].id);
      CHECK(sim_i_cl[idx] == ((ref[idx].id < kTopkSentinelId) ? ref[idx].id : 0));
    }
  }
}

}  // namespace

int main() {
  test_cand_better_basic_and_ties();
  test_cand_better_nan_and_inf();
  test_bitonic_dedup_exact_and_randomized();

  if (g_failures != 0) {
    std::fprintf(stderr, "[test_dflash2_core] FAIL (%d/%d checks failed)\n",
                 g_failures, g_checks);
    return 1;
  }
  std::printf("[test_dflash2_core] PASS (%d checks)\n", g_checks);
  return 0;
}
