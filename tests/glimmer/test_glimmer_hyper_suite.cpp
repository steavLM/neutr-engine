// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_hyper_suite.cpp — Host C++20 Verification Suite for:
//   1. Hyper-Flash Policy, Burst-1/ZE Unlock, Shared-SAM Ring & Telemetry EMA
//   2. Glimmer WarpPDA M=64 Unlock (`kWarpPdaMaxM == 64`)
//   3. Hyper-LMHead Tier A (0.000000 KL Zero-Mat Online ZE + Single-Row Fallback)
//   4. Hyper-LMHead Tier B (:8086 Ancestral Tree-Walk Guard, M_fb <= 2 Isolation)
//   5. Hyper-Prefill Path 1 (0.000000 KL MultiQ-32 Exact) & Path 2 (QSA-4M Certified)
//
// Compile & run (zero warnings, zero ASan/UBSan errors):
//   clang++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined -Iengines/common -Iengines/glimmer tests/glimmer/test_glimmer_hyper_suite.cpp -o /tmp/test_glimmer_hyper && /tmp/test_glimmer_hyper
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_hyperflash_policy.h"
#include "strata_glimmer_hyperlmhead.cuh"
#include "strata_glimmer_hyperprefill.cuh"
#include "strata_glimmer_qsa_4m.cuh"

// Include WarpPDA constants directly under host C++20 (GLIMMER_LM0KL_HAS_COND_GRAPH == 0)
#ifndef GLIMMER_LM0KL_HAS_COND_GRAPH
#define GLIMMER_LM0KL_HAS_COND_GRAPH 0
#endif
namespace glimmer_lmhead_0kl {
#include "lmhead_0kl_turbo/lmhead_0kl_turbo_constants.cuh"
}  // namespace glimmer_lmhead_0kl

// Always-evaluated test check (never stripped under -DNDEBUG)
static int g_tests_run    = 0;
static int g_tests_failed = 0;

#define TEST_CHECK(cond)                                                        \
  do {                                                                          \
    ++g_tests_run;                                                              \
    if (!(cond)) {                                                              \
      ++g_tests_failed;                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
    }                                                                           \
  } while (0)

namespace {

static uint64_t next_u64(uint64_t& s) noexcept {
  s += 0x9e3779b97f4a7c15ULL;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static float rand_f32(uint64_t& s, float lo, float hi) noexcept {
  const double u = static_cast<double>(next_u64(s) >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
}

// =============================================================================
// Test 1: Env Vars Default-OFF + Wave9 Burst-1 / Hint / SAM-Bypass / ZE Unlock
//         + Non-Shadowing d_hf_lat + drafts_accepted <= drafts_offered
// =============================================================================
void test_wave9_and_hyperflash_policy() {
  // 1a. Verify all 4 new env vars default strictly OFF and parse via glimmer_runtime_config_from_env()
  unsetenv("STRATA_HYPERLMHEAD_ZERO_MAT");
  unsetenv("STRATA_HYPERLMHEAD_TIERB");
  unsetenv("GLIMMER_HYPERPREFILL_MULTIQ32");
  unsetenv("GLIMMER_HYPERPREFILL_QSA4M");
  {
    const GlimmerRuntimeConfig rc = glimmer_runtime_config_from_env();
    TEST_CHECK(rc.hyperlmhead_zero_mat  == 0);
    TEST_CHECK(rc.hyperlmhead_tierb     == 0);
    TEST_CHECK(rc.hyperprefill_multiq32 == 0);
    TEST_CHECK(rc.hyperprefill_qsa4m    == 0);
  }
  setenv("STRATA_HYPERLMHEAD_ZERO_MAT", "1", 1);
  setenv("STRATA_HYPERLMHEAD_TIERB", "true", 1);
  setenv("GLIMMER_HYPERPREFILL_MULTIQ32", "on", 1);
  setenv("GLIMMER_HYPERPREFILL_QSA4M", "1", 1);
  {
    const GlimmerRuntimeConfig rc = glimmer_runtime_config_from_env();
    TEST_CHECK(rc.hyperlmhead_zero_mat  == 1);
    TEST_CHECK(rc.hyperlmhead_tierb     == 1);
    TEST_CHECK(rc.hyperprefill_multiq32 == 1);
    TEST_CHECK(rc.hyperprefill_qsa4m    == 1);
  }
  unsetenv("STRATA_HYPERLMHEAD_ZERO_MAT");
  unsetenv("STRATA_HYPERLMHEAD_TIERB");
  unsetenv("GLIMMER_HYPERPREFILL_MULTIQ32");
  unsetenv("GLIMMER_HYPERPREFILL_QSA4M");

  // 1b. Wave9 Burst-1 unlock for GLIMMER_HYPERFLASH_MAX_HOPS >= 3 and shared_sam_seeded
  // Note: on Burst 1 (rounds_seen == 0), default startup prior (last_root_p1=0.78 < 0.85) sets
  // is_cold_or_low = true; max_hops >= 3 and shared_sam_seeded MUST still unlock Burst 1!
  TEST_CHECK(!glimmer_hf_policy::should_unlock_greedy_hyperflash(
      /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/2,
      /*rounds_seen=*/0, /*effort_none_locked=*/false, /*is_cold_or_low=*/true,
      /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
      /*skip_cascade_1x_highsm=*/false, /*shared_sam_seeded=*/false));

  TEST_CHECK(glimmer_hf_policy::should_unlock_greedy_hyperflash(
      /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/3,
      /*rounds_seen=*/0, /*effort_none_locked=*/false, /*is_cold_or_low=*/true,
      /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
      /*skip_cascade_1x_highsm=*/false, /*shared_sam_seeded=*/false));

  TEST_CHECK(glimmer_hf_policy::should_unlock_greedy_hyperflash(
      /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/4,
      /*rounds_seen=*/0, /*effort_none_locked=*/false, /*is_cold_or_low=*/true,
      /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
      /*skip_cascade_1x_highsm=*/false, /*shared_sam_seeded=*/false));

  TEST_CHECK(glimmer_hf_policy::should_unlock_greedy_hyperflash(
      /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/2,
      /*rounds_seen=*/0, /*effort_none_locked=*/false, /*is_cold_or_low=*/true,
      /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
      /*skip_cascade_1x_highsm=*/false, /*shared_sam_seeded=*/true));

  TEST_CHECK(!glimmer_hf_policy::should_unlock_greedy_hyperflash(
      /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/4,
      /*rounds_seen=*/0, /*effort_none_locked=*/true, /*is_cold_or_low=*/true,
      /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
      /*skip_cascade_1x_highsm=*/false, /*shared_sam_seeded=*/true));

  TEST_CHECK(!glimmer_hf_policy::should_unlock_greedy_hyperflash(
      /*kv_allows_cascade=*/false, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/4,
      /*rounds_seen=*/0, /*effort_none_locked=*/false, /*is_cold_or_low=*/false,
      /*is_high_acc=*/true, /*prefer_cascade_on_high=*/true,
      /*skip_cascade_1x_highsm=*/false, /*shared_sam_seeded=*/true));

  // Observed cold prose on Burst 2+ (rounds_seen > 0, is_cold_or_low = true) drops back cleanly
  TEST_CHECK(!glimmer_hf_policy::should_unlock_greedy_hyperflash(
      /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/4,
      /*rounds_seen=*/1, /*effort_none_locked=*/false, /*is_cold_or_low=*/true,
      /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
      /*skip_cascade_1x_highsm=*/false, /*shared_sam_seeded=*/false));

  TEST_CHECK(glimmer_hf_policy::hyperflash_target_m_for_hops(1) == 16);
  TEST_CHECK(glimmer_hf_policy::hyperflash_target_m_for_hops(2) == 32);
  TEST_CHECK(glimmer_hf_policy::hyperflash_target_m_for_hops(3) == 48);
  TEST_CHECK(glimmer_hf_policy::hyperflash_target_m_for_hops(4) == 64);

  // 1c. SAM bypass rounds (`sam_bypass_rounds > 0`, `d_root_p1 < 0`) -> 0.99f confidence
  {
    float ema = 1.5f;
    float p1  = 0.55f;
    glimmer_hf_policy::update_wave9_sam_bypass_confidence(
        ema, p1, /*obs_avg_acc=*/5.0f, /*calibrated_root_p1=*/-1.0f,
        /*high_acc_ema_thresh=*/5.0f, /*wide_root_p1_thresh=*/0.85f,
        /*sam_bypass_rounds=*/0);
    TEST_CHECK(std::fabs(p1 - 0.55f) < 1e-6f);
    TEST_CHECK(std::fabs(ema - 1.5f) < 1e-6f);

    glimmer_hf_policy::update_wave9_sam_bypass_confidence(
        ema, p1, /*obs_avg_acc=*/5.0f, /*calibrated_root_p1=*/-1.0f,
        /*high_acc_ema_thresh=*/5.0f, /*wide_root_p1_thresh=*/0.85f,
        /*sam_bypass_rounds=*/1);
    TEST_CHECK(std::fabs(p1 - 0.99f) < 1e-6f);
    TEST_CHECK(ema >= 5.0f);
  }

  // 1d. SPEC_SAMPLED_ZE (T > 0) unlocks Hyper-Flash cleanly
  TEST_CHECK(glimmer_hf_policy::should_unlock_ze_hyperflash(
      /*is_ze_mode=*/true, /*kv_allows_cascade=*/true, /*max_new_tokens=*/64,
      /*skip_cascade_1x_highsm=*/false));
  TEST_CHECK(glimmer_hf_policy::should_unlock_ze_hyperflash(
      /*is_ze_mode=*/true, /*kv_allows_cascade=*/true, /*max_new_tokens=*/32,
      /*skip_cascade_1x_highsm=*/false));
  TEST_CHECK(!glimmer_hf_policy::should_unlock_ze_hyperflash(
      /*is_ze_mode=*/false, /*kv_allows_cascade=*/true, /*max_new_tokens=*/64,
      /*skip_cascade_1x_highsm=*/false));
  TEST_CHECK(!glimmer_hf_policy::should_unlock_ze_hyperflash(
      /*is_ze_mode=*/true, /*kv_allows_cascade=*/true, /*max_new_tokens=*/16,
      /*skip_cascade_1x_highsm=*/false));

  // 1e. Non-shadowing `d_hf_lat` vs `cfg.hyperflash_cfg.t_ver*_ms` + `%globaltimer` EMA
  {
    const glimmer_hf_policy::EffectiveHyperFlashLatencies cfg_lat{2.2f, 11.5f, 14.5f, 16.0f, 17.5f};
    glimmer_hf_policy::EffectiveHyperFlashLatencies live_lat{7.0f, 55.4f, 65.0f, 70.0f, 75.0f};
    uint32_t obs_mask = 0u;
    // Unmeasured `obs_mask == 0` MUST NOT shadow cfg_lat!
    const auto r0 = glimmer_hf_policy::resolve_hyperflash_latencies(
        /*has_live=*/true, obs_mask, /*live_mode_tag=*/0u, /*cfg_mode_tag=*/0u,
        live_lat.t_flash_ms, live_lat.t_ver16_ms, live_lat.t_ver32_ms,
        live_lat.t_ver48_ms, live_lat.t_ver64_ms,
        cfg_lat.t_flash_ms, cfg_lat.t_ver16_ms, cfg_lat.t_ver32_ms,
        cfg_lat.t_ver48_ms, cfg_lat.t_ver64_ms);
    TEST_CHECK(std::fabs(r0.t_flash_ms - 2.2f) < 1e-6f);
    TEST_CHECK(std::fabs(r0.t_ver64_ms - 17.5f) < 1e-6f);

    // Record real %globaltimer observations for flash + ver64 on greedy mode_tag=0
    glimmer_hf_policy::update_single_lat_ema(
        live_lat.t_flash_ms, obs_mask, glimmer_hf_policy::kLatObsFlashBit, 2.4f, 0.05f, 500.0f, 0.10f);
    glimmer_hf_policy::update_single_lat_ema(
        live_lat.t_ver64_ms, obs_mask, glimmer_hf_policy::kLatObsVer64Bit, 18.0f, 0.5f, 5000.0f, 0.10f);
    TEST_CHECK(std::fabs(live_lat.t_flash_ms - 2.4f) < 1e-6f);
    TEST_CHECK(std::fabs(live_lat.t_ver64_ms - 18.0f) < 1e-6f);

    // Second observation applies EMA (0.9 * 18.0 + 0.1 * 20.0 = 18.2)
    glimmer_hf_policy::update_single_lat_ema(
        live_lat.t_ver64_ms, obs_mask, glimmer_hf_policy::kLatObsVer64Bit, 20.0f, 0.5f, 5000.0f, 0.10f);
    TEST_CHECK(std::fabs(live_lat.t_ver64_ms - 18.2f) < 1e-5f);

    // Matching mode_tag uses observed flash & ver64, keeps cfg for unmeasured ver16/32/48!
    const auto r1 = glimmer_hf_policy::resolve_hyperflash_latencies(
        /*has_live=*/true, obs_mask, /*live_mode_tag=*/0u, /*cfg_mode_tag=*/0u,
        live_lat.t_flash_ms, live_lat.t_ver16_ms, live_lat.t_ver32_ms,
        live_lat.t_ver48_ms, live_lat.t_ver64_ms,
        cfg_lat.t_flash_ms, cfg_lat.t_ver16_ms, cfg_lat.t_ver32_ms,
        cfg_lat.t_ver48_ms, cfg_lat.t_ver64_ms);
    TEST_CHECK(std::fabs(r1.t_flash_ms - 2.4f)  < 1e-6f);
    TEST_CHECK(std::fabs(r1.t_ver16_ms - 11.5f) < 1e-6f);
    TEST_CHECK(std::fabs(r1.t_ver32_ms - 14.5f) < 1e-6f);
    TEST_CHECK(std::fabs(r1.t_ver48_ms - 16.0f) < 1e-6f);
    TEST_CHECK(std::fabs(r1.t_ver64_ms - 18.2f) < 1e-5f);

    // Mismatched mode_tag (ZE tag=1 vs greedy live tag=0) MUST NOT shadow cfg_lat!
    const auto r2 = glimmer_hf_policy::resolve_hyperflash_latencies(
        /*has_live=*/true, obs_mask, /*live_mode_tag=*/0u, /*cfg_mode_tag=*/1u,
        live_lat.t_flash_ms, live_lat.t_ver16_ms, live_lat.t_ver32_ms,
        live_lat.t_ver48_ms, live_lat.t_ver64_ms,
        cfg_lat.t_flash_ms, cfg_lat.t_ver16_ms, cfg_lat.t_ver32_ms,
        cfg_lat.t_ver48_ms, cfg_lat.t_ver64_ms);
    TEST_CHECK(std::fabs(r2.t_flash_ms - 2.2f)  < 1e-6f);
    TEST_CHECK(std::fabs(r2.t_ver64_ms - 17.5f) < 1e-6f);
  }

  // 1f. `drafts_accepted <= drafts_offered` accounting invariant across M=16..64
  {
    const uint64_t off_sam64 = glimmer_hf_policy::compute_burst_drafts_offered(
        /*rounds=*/1, /*draft_k=*/15, /*active_m=*/64, /*n_accepted=*/58);
    TEST_CHECK(off_sam64 == 63ULL);
    TEST_CHECK(58ULL <= off_sam64);

    const uint64_t off_4hop = glimmer_hf_policy::compute_burst_drafts_offered(
        /*rounds=*/4, /*draft_k=*/15, /*active_m=*/64, /*n_accepted=*/190);
    TEST_CHECK(off_4hop == 252ULL);
    TEST_CHECK(190ULL <= off_4hop);

    const uint64_t off_clamp = glimmer_hf_policy::compute_burst_drafts_offered(
        /*rounds=*/1, /*draft_k=*/15, /*active_m=*/16, /*n_accepted=*/40);
    TEST_CHECK(off_clamp == 40ULL);
    TEST_CHECK(40ULL <= off_clamp);

    // P2-9: Exact device `d_stats->drafted` overrides static worst-case `active_m - 1`
    // (e.g. dynamic M16_1HOP round under max_hops=4 reports exact 15 offered instead of 63!)
    const uint64_t off_exact_m16 = glimmer_hf_policy::compute_burst_drafts_offered(
        /*rounds=*/1, /*draft_k=*/15, /*active_m=*/64, /*n_accepted=*/11, /*exact_dev_offered=*/15ULL);
    TEST_CHECK(off_exact_m16 == 15ULL);
    const uint64_t off_exact_mixed = glimmer_hf_policy::compute_burst_drafts_offered(
        /*rounds=*/2, /*draft_k=*/15, /*active_m=*/64, /*n_accepted=*/50, /*exact_dev_offered=*/78ULL);
    TEST_CHECK(off_exact_mixed == 78ULL);
  }

  // 1g. Critical Fix: kMaxFront == 96 Popped-Slot Recycling + Min-Priority Eviction!
  //     Proves M64_4HOP (60 steps, KC=16, fanout >= 2) NEVER drops depth 49..60, and
  //     high-branching ZE/PASTree (all 96 slots live) retains Hop-3/Hop-4 high-priority nodes!
  {
    // Case A: M64_4HOP with fanout = 4 on steps 0..1, fanout = 3 on steps 2..4, fanout = 2 on steps 5..59.
    // Total pushed = 4+4+3+3+3 + 55*2 = 127 > 96!
    // Append-only 96-slot would stop accepting pushes after depth 45 (dropping depth 46..60!).
    // Recycled 96-slot MUST reach full depth 60 with ALL 60 primary-spine depths present!
    glimmer_hf_policy::HyperFlashFrontier96 fr;
    fr.reset();
    int32_t max_depth_reached = 0;
    int32_t popped_nodes      = 1;  // root node 0
    int32_t cur_nid           = 0;
    float   cur_lp            = 0.0f;

    auto push_step = [&](int32_t par_nid, int32_t step, float par_lp) {
      const int32_t fanout = (step <= 1) ? 4 : ((step <= 4) ? 3 : 2);
      for (int32_t c = 0; c < fanout; ++c) {
        // Primary child (c == 0) has high prob (~0.95 -> logp -0.05), siblings much lower (-3.0 - c)
        const float lw = (c == 0) ? -0.05f : (-3.0f - static_cast<float>(c));
        (void)fr.push(par_lp + lw, /*tok=*/1000 + step * 16 + c, par_nid, step + 1, c == 0);
      }
    };

    push_step(cur_nid, /*step=*/0, cur_lp);
    while (popped_nodes < 64) {
      const int32_t fi = fr.pop_best();
      TEST_CHECK(fi >= 0);
      const auto e = fr.slots[fi];
      const int32_t nid = popped_nodes++;
      if (e.dep > max_depth_reached) max_depth_reached = e.dep;
      if (e.dep < 60) {
        push_step(nid, e.dep, e.prio);
      }
    }
    TEST_CHECK(max_depth_reached == 60);  // Hop 4 depths 49..60 NEVER amputated!
    TEST_CHECK(fr.recycled_cnt > 0);      // Popped slots actively recycled!
    TEST_CHECK(fr.dropped_cnt == 0);      // Zero high-priority drops!

    // Case B: High-branching ZE / PASTree stress — push 140 live candidates BEFORE popping
    // (exceeds kMaxFront == 96 with ZERO popped slots, forcing min-priority eviction!).
    // Inject high-priority Hop-3/Hop-4 candidates at indices 100..139; verify top-96 are kept!
    glimmer_hf_policy::HyperFlashFrontier96 fr_ev;
    fr_ev.reset();
    for (int32_t i = 0; i < 96; ++i) {
      // Low-priority early siblings (-20.0 .. -10.5)
      TEST_CHECK(fr_ev.push(-20.0f + 0.1f * static_cast<float>(i), 2000 + i, 0, (i % 15) + 1, false));
    }
    // Now all 96 slots are LIVE unvisited! Push 24 higher-priority Hop-3/Hop-4 entries (-2.0 .. -0.85)
    for (int32_t h = 0; h < 24; ++h) {
      const float hp = -2.0f + 0.05f * static_cast<float>(h);
      TEST_CHECK(fr_ev.push(hp, 5000 + h, h, 37 + h, true));
    }
    TEST_CHECK(fr_ev.evicted_cnt == 24);
    // Push a worse-than-minimum entry (-50.0) -> MUST be rejected cleanly without corrupting frontier
    TEST_CHECK(!fr_ev.push(-50.0f, 9999, 0, 10, false));
    TEST_CHECK(fr_ev.dropped_cnt == 1);
    // Pop top 24 entries -> MUST be the exact 24 Hop-3/Hop-4 high-priority entries in descending order!
    for (int32_t k = 0; k < 24; ++k) {
      const int32_t fi = fr_ev.pop_best();
      TEST_CHECK(fi >= 0);
      TEST_CHECK(fr_ev.slots[fi].tok == 5000 + (23 - k));
      TEST_CHECK(fr_ev.slots[fi].dep == 37 + (23 - k));
    }
  }

  // 1h. Minor #1: `sam_shared_seeded` reset across requests + `effort=none` cold-prose guard
  {
    // Request 1 with spec_draft_hint -> sam_shared_seeded = true -> unlocks Burst 1 (when effort != none)
    bool sam_shared_seeded = true;
    TEST_CHECK(glimmer_hf_policy::should_unlock_greedy_hyperflash(
        /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/2,
        /*rounds_seen=*/0, /*effort_none_locked=*/false, /*is_cold_or_low=*/true,
        /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
        /*skip_cascade_1x_highsm=*/false, sam_shared_seeded));

    // Same request under effort=none -> MUST STAY LOCKED out of Hyper-Flash!
    TEST_CHECK(!glimmer_hf_policy::should_unlock_greedy_hyperflash(
        /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/2,
        /*rounds_seen=*/0, /*effort_none_locked=*/true, /*is_cold_or_low=*/true,
        /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
        /*skip_cascade_1x_highsm=*/false, sam_shared_seeded));

    // Request 2 starts after glimmer_slot_reset(0) clears sam_shared_seeded = false (no hint!)
    sam_shared_seeded = false;
    TEST_CHECK(!glimmer_hf_policy::should_unlock_greedy_hyperflash(
        /*kv_allows_cascade=*/true, /*max_new_tokens=*/128, /*hyperflash_max_hops=*/2,
        /*rounds_seen=*/0, /*effort_none_locked=*/false, /*is_cold_or_low=*/true,
        /*is_high_acc=*/false, /*prefer_cascade_on_high=*/true,
        /*skip_cascade_1x_highsm=*/false, sam_shared_seeded));
  }
}

// =============================================================================
// Test 2: Shared-SAM `-1` Boundary Sentinel & 131,072 Ring Capacity
// =============================================================================
void test_shared_sam_sentinel_and_capacity() {
  // P2-8: Verify packed atomic (tag32 << 32) | pos32 lossless round-trip
  {
    const uint32_t tags[] = {1u, 0x12345678u, 0xFFFFFFFFu};
    const uint32_t poss[] = {0u, 131071u, 0xFFFFFFFFu};
    for (uint32_t t : tags) {
      for (uint32_t p : poss) {
        const uint64_t ent = glimmer_hf_policy::sam_ng_pack(t, p);
        TEST_CHECK(glimmer_hf_policy::sam_ng_unpack_tag(ent) == t);
        TEST_CHECK(glimmer_hf_policy::sam_ng_unpack_pos(ent) == p);
      }
    }
  }

  glimmer_hf_policy::SharedSamHostModel sh;
  TEST_CHECK(!sh.enable_sam);
  TEST_CHECK(sh.ring_cap == 131072u);
  TEST_CHECK(sh.ng_mask  == 131071u);

  // Seed Hint A (40 tokens: 1000..1039) then Hint B (40 tokens: 2000..2039)
  std::vector<int32_t> hint_a(40), hint_b(40);
  for (int32_t i = 0; i < 40; ++i) {
    hint_a[static_cast<size_t>(i)] = 1000 + i;
    hint_b[static_cast<size_t>(i)] = 2000 + i;
  }
  sh.seed_shared(hint_a.data(), static_cast<int32_t>(hint_a.size()));
  sh.seed_shared(hint_b.data(), static_cast<int32_t>(hint_b.size()));

  TEST_CHECK(sh.ring_len == 81u);  // 40 + 1 sentinel + 40
  TEST_CHECK(sh.ring_toks[40] == glimmer_hf_policy::kSamBoundarySentinel);

  // Verify ZERO cross-hint 3..8-grams exist spanning Hint A -> Hint B or touching -1!
  for (int32_t n = 3; n <= 8; ++n) {
    for (int32_t a_cnt = 1; a_cnt < n; ++a_cnt) {
      std::vector<int32_t> cross(static_cast<size_t>(n));
      for (int32_t i = 0; i < a_cnt; ++i) {
        cross[static_cast<size_t>(i)] = hint_a[static_cast<size_t>(40 - a_cnt + i)];
      }
      for (int32_t i = a_cnt; i < n; ++i) {
        cross[static_cast<size_t>(i)] = hint_b[static_cast<size_t>(i - a_cnt)];
      }
      TEST_CHECK(!sh.has_ngram(cross.data(), n));

      // Also verify n-grams containing the -1 sentinel itself are never indexed
      std::vector<int32_t> with_sent(static_cast<size_t>(n));
      for (int32_t i = 0; i < n; ++i) {
        const int32_t pos = 40 - a_cnt + i;
        with_sent[static_cast<size_t>(i)] = sh.ring_toks[static_cast<size_t>(pos)];
      }
      TEST_CHECK(!sh.has_ngram(with_sent.data(), n));
    }
  }

  // Verify valid intra-hint n-grams ARE indexed in both hints!
  TEST_CHECK(sh.has_ngram(hint_a.data() + 10, 6));
  TEST_CHECK(sh.has_ngram(hint_b.data() + 10, 6));

  // Verify continuation stops strictly BEFORE `-1` (zero bleed from Hint A into Hint B!)
  {
    const int32_t query_near_end_a[8] = {1027, 1028, 1029, 1030, 1031, 1032, 1033, 1034};
    std::vector<int32_t> cont;
    const int32_t mlen = sh.probe_suffix(query_near_end_a, 8, /*min_match_len=*/3, /*max_cont=*/63, cont);
    TEST_CHECK(mlen == 8);
    TEST_CHECK(cont.size() == 5u);  // ONLY 1035..1039 (stops at -1, NEVER sees 2000!)
    for (size_t i = 0; i < cont.size(); ++i) {
      TEST_CHECK(cont[i] == 1035 + static_cast<int32_t>(i));
      TEST_CHECK(cont[i] >= 0);
    }
  }

  // Verify 131,072 ring capacity retains >16K tokens without wrap eviction + supports 63-tok continuation
  {
    std::vector<int32_t> big_hint(24000);
    for (int32_t i = 0; i < 24000; ++i) big_hint[static_cast<size_t>(i)] = 50000 + i;
    sh.seed_shared(big_hint.data(), static_cast<int32_t>(big_hint.size()));
    TEST_CHECK(sh.ring_len == 81u + 1u + 24000u);

    // Hint A (from >24,000 tokens ago!) MUST STILL BE LIVE in the 131,072 ring!
    std::vector<int32_t> cont_a;
    const int32_t mlen_a = sh.probe_suffix(hint_a.data(), 8, /*min_match_len=*/3, /*max_cont=*/63, cont_a);
    TEST_CHECK(mlen_a == 8);
    TEST_CHECK(cont_a.size() == 32u);  // 1008..1039

    // Long 63-token continuation inside big_hint (for M64_SAM_EXTEND!)
    std::vector<int32_t> cont_big;
    const int32_t mlen_big = sh.probe_suffix(big_hint.data() + 100, 12, /*min_match_len=*/3, /*max_cont=*/63, cont_big);
    TEST_CHECK(mlen_big == 12);
    TEST_CHECK(cont_big.size() == 63u);
    for (int32_t i = 0; i < 63; ++i) {
      TEST_CHECK(cont_big[static_cast<size_t>(i)] == 50112 + i);
    }
  }
}

// =============================================================================
// Test 3: #2 Glimmer WarpPDA `kWarpPdaMaxM == 64` Bounds Verification
// =============================================================================
void test_warppda_m64_bounds() {
  static_assert(glimmer_lmhead_0kl::kWarpPdaMaxM == 64, "kWarpPdaMaxM must be 64");
  TEST_CHECK(glimmer_lmhead_0kl::kWarpPdaMaxM == 64);

  const int32_t test_ms[] = {1, 8, 16, 32, 48, 64};
  for (int32_t M : test_ms) {
    TEST_CHECK(M <= glimmer_lmhead_0kl::kWarpPdaMaxM);
    // Verify 64-bit active row mask handles every row up to M-1 (including bit 63!) without UB
    uint64_t rm = 0ULL;
    for (int32_t m = 0; m < M; ++m) rm |= (1ULL << m);
    int32_t count = 0;
    int32_t last_m = -1;
    while (rm != 0ULL) {
      const int32_t m = __builtin_ctzll(rm);
      rm &= (rm - 1ULL);
      TEST_CHECK(m == count);
      last_m = m;
      ++count;
    }
    TEST_CHECK(count == M);
    TEST_CHECK(last_m == M - 1);

    // Verify 16-row chunking covers [0..M-1] exactly once with exact m_base_offset
    std::vector<int32_t> seen(static_cast<size_t>(M), 0);
    for (int32_t m0 = 0; m0 < M; m0 += 16) {
      const int32_t mc = std::min<int32_t>(16, M - m0);
      TEST_CHECK(mc >= 1 && mc <= 16);
      for (int32_t m = 0; m < mc; ++m) {
        seen[static_cast<size_t>(m0 + m)] += 1;
      }
    }
    for (int32_t m = 0; m < M; ++m) TEST_CHECK(seen[static_cast<size_t>(m)] == 1);
  }
}

// Helper: build a realistic Tree-64 DAG of size M (M in {16, 32, 48, 64})
static void build_test_tree(
    int32_t M,
    uint64_t& rng,
    int32_t V,
    std::vector<int32_t>& tokens,
    std::vector<int32_t>& parent,
    std::vector<int32_t>& depth) {
  tokens.assign(static_cast<size_t>(M), 0);
  parent.assign(static_cast<size_t>(M), -1);
  depth.assign(static_cast<size_t>(M), 0);
  tokens[0] = static_cast<int32_t>(next_u64(rng) % static_cast<uint64_t>(V));
  parent[0] = -1;
  depth[0]  = 0;

  // Build primary spine of length min(12, M-1) + branching off-path siblings up to M
  const int32_t spine = std::min<int32_t>(12, M - 1);
  for (int32_t i = 1; i <= spine; ++i) {
    parent[static_cast<size_t>(i)] = i - 1;
    depth[static_cast<size_t>(i)]  = i;
    tokens[static_cast<size_t>(i)] = static_cast<int32_t>((100 + i * 7) % V);
  }
  for (int32_t i = spine + 1; i < M; ++i) {
    const int32_t p = static_cast<int32_t>(next_u64(rng) % static_cast<uint64_t>(spine));
    parent[static_cast<size_t>(i)] = p;
    depth[static_cast<size_t>(i)]  = depth[static_cast<size_t>(p)] + 1;
    // Guarantee sibling uniqueness vs primary spine child
    int32_t tok = static_cast<int32_t>((300 + i * 13) % V);
    if (p + 1 <= spine && tok == tokens[static_cast<size_t>(p + 1)]) tok = (tok + 1) % V;
    tokens[static_cast<size_t>(i)] = tok;
  }
}

// Helper: reference materialized Tree-64 walk using exact materialized_row_ze_draw_cpu
static glimmer_hyperlmhead::Tree64OnlineZeResult run_materialized_ref_tree64(
    int32_t M,
    int32_t V,
    const std::vector<float>& logits,
    const std::vector<int32_t>& tree_tokens,
    const std::vector<int32_t>& tree_parent,
    const std::vector<int32_t>& tree_depth,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    uint64_t req_seed,
    int32_t pos0) {
  glimmer_hyperlmhead::Tree64OnlineZeResult ref{};
  for (int32_t i = 0; i < glimmer_hyperlmhead::kMaxM; ++i) ref.accepted_indices[i] = -1;

  std::vector<int32_t> preds(static_cast<size_t>(M), 0);
  for (int32_t m = 0; m < M; ++m) {
    const uint32_t abs_pos = static_cast<uint32_t>(pos0 + tree_depth[static_cast<size_t>(m)]);
    preds[static_cast<size_t>(m)] = glimmer_hyperlmhead::materialized_row_ze_draw_cpu(
        logits.data() + static_cast<size_t>(m) * static_cast<size_t>(V),
        V, temperature, top_k, top_p, min_p, req_seed, abs_pos);
  }
  bool visited[glimmer_hyperlmhead::kMaxM]{};
  int32_t cur = 0;
  visited[0] = true;
  ref.accepted_indices[0] = 0;
  int32_t acc = 0;
  for (int32_t step = 0; step < M; ++step) {
    const int32_t want = preds[static_cast<size_t>(cur)];
    int32_t nxt = -1;
    for (int32_t c = cur + 1; c < M; ++c) {
      if (!visited[c] && tree_parent[static_cast<size_t>(c)] == cur &&
          tree_tokens[static_cast<size_t>(c)] == want) {
        nxt = c;
        break;
      }
    }
    if (nxt < 0) {
      ref.out_toks[acc] = want;
      ref.bonus_tok     = want;
      break;
    }
    ref.out_toks[acc]             = want;
    visited[nxt]                  = true;
    ref.accepted_indices[acc + 1] = nxt;
    ++acc;
    cur = nxt;
    if (step == M - 1) {
      ref.out_toks[acc] = preds[static_cast<size_t>(cur)];
      ref.bonus_tok     = preds[static_cast<size_t>(cur)];
    }
  }
  ref.n_accepted = acc;
  return ref;
}

// =============================================================================
// Test 4: #5 Tier A Zero-Materialization Online ZE (`0.000000 KL` Bit-Exact)
//         + Single-Row Accepted-Path Fallback Isolation
// =============================================================================
void test_hyperlmhead_tier_a_zero_mat_ze() {
  // P1-2: Verify bit-exact SplitMix64 Gumbel(0, 1) parity with canonical
  // `glimmer_cascade::{splitmix64, stateless_hash64, stateless_u01_f64, gumbel_noise_f64}`!
  {
    auto ref_splitmix64 = [](uint64_t x) -> uint64_t {
      x += 0x9e3779b97f4a7c15ULL;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    };
    auto ref_gumbel = [&](uint64_t seed, int32_t abs_pos, int32_t tok_id) -> double {
      const uint64_t h0 = ref_splitmix64(
          seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ULL));
      const uint64_t h1 = ref_splitmix64(
          h0 ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok_id)) * 0xbf58476d1ce4e5b9ULL));
      const double u = (static_cast<double>(h1 >> 12) + 0.5) * 0x1.0p-52;
      return -std::log(-std::log(u));
    };
    const uint64_t seeds[] = {0ULL, 0x20261229BEEFCAFEULL, 0xDEADBEEFCAFEBABEULL};
    for (uint64_t sd : seeds) {
      for (int32_t pos = 0; pos < 16; ++pos) {
        for (int32_t tok = 0; tok < 128; tok += 17) {
          const double g_hlm = glimmer_hyperlmhead::ze_gumbel_noise_f64(sd, pos, tok);
          const double g_ref = ref_gumbel(sd, pos, tok);
          TEST_CHECK(std::memcmp(&g_hlm, &g_ref, sizeof(double)) == 0);
          // Verify upper bound < 38.0 (sound pruning invariant)
          TEST_CHECK(g_hlm < 38.0);
        }
      }
    }
  }

  uint64_t rng = 0xA1B2C3D4E5F60718ULL;
  constexpr int32_t V = 2048;
  const uint64_t req_seed = 0x20261229BEEFCAFEULL;
  const int32_t  pos0     = 512;

  // 4a. Unfiltered ZE (T=0.8) & Greedy with exact ties (T=0.0) across M = 16, 32, 48, 64
  const int32_t ms[] = {16, 32, 48, 64};
  for (int32_t M : ms) {
    std::vector<int32_t> t_tok, t_par, t_dep;
    build_test_tree(M, rng, V, t_tok, t_par, t_dep);

    std::vector<float> logits(static_cast<size_t>(M) * V, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t v = 0; v < V; ++v) {
        logits[static_cast<size_t>(m) * V + static_cast<size_t>(v)] = rand_f32(rng, -6.0f, 2.0f);
      }
      // Boost primary child logit so tree accepts several levels deep
      if (m < 8 && m + 1 < M && t_par[static_cast<size_t>(m + 1)] == m) {
        logits[static_cast<size_t>(m) * V + static_cast<size_t>(t_tok[static_cast<size_t>(m + 1)])] = 9.5f;
      }
    }
    // Inject exact tie on row 0 for greedy tie-break check
    logits[42]  = 11.0f;
    logits[142] = 11.0f;

    auto eval_fn = [&](int32_t m, int32_t v) -> float {
      return logits[static_cast<size_t>(m) * V + static_cast<size_t>(v)];
    };

    // Greedy T = 0.0f
    {
      const auto online = glimmer_hyperlmhead::run_tree64_online_ze_cpu(
          M, V, t_tok.data(), t_par.data(), t_dep.data(),
          /*temperature=*/0.0f, /*top_k=*/0, /*top_p=*/1.0f, /*min_p=*/0.0f,
          req_seed, pos0, eval_fn, /*tile_v=*/64);
      const auto ref = run_materialized_ref_tree64(
          M, V, logits, t_tok, t_par, t_dep,
          /*temperature=*/0.0f, /*top_k=*/0, /*top_p=*/1.0f, /*min_p=*/0.0f,
          req_seed, pos0);
      TEST_CHECK(online.n_accepted == ref.n_accepted);
      TEST_CHECK(online.bonus_tok  == ref.bonus_tok);
      TEST_CHECK(online.fallback_rows_executed == 0);
      for (int32_t i = 0; i <= ref.n_accepted; ++i) {
        TEST_CHECK(online.out_toks[i]         == ref.out_toks[i]);
        TEST_CHECK(online.accepted_indices[i] == ref.accepted_indices[i]);
      }
    }

    // Unfiltered ZE T = 0.85f
    {
      const auto online = glimmer_hyperlmhead::run_tree64_online_ze_cpu(
          M, V, t_tok.data(), t_par.data(), t_dep.data(),
          /*temperature=*/0.85f, /*top_k=*/0, /*top_p=*/1.0f, /*min_p=*/0.0f,
          req_seed, pos0, eval_fn, /*tile_v=*/64);
      const auto ref = run_materialized_ref_tree64(
          M, V, logits, t_tok, t_par, t_dep,
          /*temperature=*/0.85f, /*top_k=*/0, /*top_p=*/1.0f, /*min_p=*/0.0f,
          req_seed, pos0);
      TEST_CHECK(online.n_accepted == ref.n_accepted);
      TEST_CHECK(online.bonus_tok  == ref.bonus_tok);
      TEST_CHECK(online.fallback_rows_executed == 0);
      for (int32_t i = 0; i <= ref.n_accepted; ++i) {
        TEST_CHECK(online.out_toks[i]         == ref.out_toks[i]);
        TEST_CHECK(online.accepted_indices[i] == ref.accepted_indices[i]);
      }
    }
  }

  // 4b. Filtered Top-64 Certification + Single-Row Fallback Isolation on M = 64!
  {
    constexpr int32_t M = 64;
    std::vector<int32_t> t_tok, t_par, t_dep;
    build_test_tree(M, rng, V, t_tok, t_par, t_dep);

    std::vector<float> logits(static_cast<size_t>(M) * V, -12.0f);
    // Make rows 0..4 sharp along spine 0->1->2->3->4->5 (easily certified inside Top-64!)
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t v = 0; v < 16; ++v) {
        logits[static_cast<size_t>(m) * V + static_cast<size_t>(v)] = -1.0f - 0.1f * static_cast<float>(v);
      }
      if (m < 5) {
        logits[static_cast<size_t>(m) * V + static_cast<size_t>(t_tok[static_cast<size_t>(m + 1)])] = 12.0f;
      }
    }
    // Inject flat-entropy top_p tail (> 64 tokens needed) on 10 OFF-PATH leaves (rows 20..29)!
    for (int32_t m = 20; m < 30; ++m) {
      for (int32_t v = 0; v < 200; ++v) {
        logits[static_cast<size_t>(m) * V + static_cast<size_t>(v)] = 0.0f;
      }
    }

    auto eval_fn = [&](int32_t m, int32_t v) -> float {
      return logits[static_cast<size_t>(m) * V + static_cast<size_t>(v)];
    };

    // Case 1: Only off-path leaves are flat-entropy -> 0 fallback rows executed, bit-exact!
    {
      const auto online = glimmer_hyperlmhead::run_tree64_online_ze_cpu(
          M, V, t_tok.data(), t_par.data(), t_dep.data(),
          /*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/0.95f, /*min_p=*/0.0f,
          req_seed, pos0, eval_fn, /*tile_v=*/64);
      const auto ref = run_materialized_ref_tree64(
          M, V, logits, t_tok, t_par, t_dep,
          /*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/0.95f, /*min_p=*/0.0f,
          req_seed, pos0);
      TEST_CHECK(online.n_accepted == ref.n_accepted);
      TEST_CHECK(online.bonus_tok  == ref.bonus_tok);
      TEST_CHECK(online.fallback_rows_executed == 0);
      TEST_CHECK(online.offpath_uncertified == 10);
      for (int32_t i = 0; i <= ref.n_accepted; ++i) {
        TEST_CHECK(online.out_toks[i] == ref.out_toks[i]);
      }
    }

    // Case 2: Make bonus row 5 (on accepted path!) flat-entropy (> 64 tokens needed) too!
    // Must trigger EXACTLY 1 single-row fallback (never touching the 10 off-path rows!) and stay bit-exact!
    for (int32_t v = 0; v < 250; ++v) {
      logits[static_cast<size_t>(5) * V + static_cast<size_t>(v)] = 0.0f;
    }
    {
      const auto online = glimmer_hyperlmhead::run_tree64_online_ze_cpu(
          M, V, t_tok.data(), t_par.data(), t_dep.data(),
          /*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/0.95f, /*min_p=*/0.0f,
          req_seed, pos0, eval_fn, /*tile_v=*/64);
      const auto ref = run_materialized_ref_tree64(
          M, V, logits, t_tok, t_par, t_dep,
          /*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/0.95f, /*min_p=*/0.0f,
          req_seed, pos0);
      TEST_CHECK(online.n_accepted == ref.n_accepted);
      TEST_CHECK(online.bonus_tok  == ref.bonus_tok);
      TEST_CHECK(online.fallback_rows_executed == 1);
      TEST_CHECK(online.offpath_uncertified == 10);
      for (int32_t i = 0; i <= ref.n_accepted; ++i) {
        TEST_CHECK(online.out_toks[i] == ref.out_toks[i]);
      }
    }
  }
}

// =============================================================================
// Test 5: #5 Tier B (:8086) Ancestral Tree-Walk Fallback Isolation (`M_fb <= 2`)
// =============================================================================
void test_hyperlmhead_tier_b_ancestral_guard() {
  uint64_t rng = 0x5566778899AABBCCULL;
  constexpr int32_t M = 64;
  constexpr int32_t V = 202048;

  std::vector<int32_t> t_tok, t_par, t_dep;
  build_test_tree(M, rng, V, t_tok, t_par, t_dep);

  // Set shortlist argmax so spine 0 -> 1 -> ... -> 12 is accepted (12 accepts + bonus at node 12 => path_len = 13)
  std::vector<int32_t> short_am(M, 99999);
  std::vector<float>   short_m1(M, 10.0f);
  std::vector<float>   short_m2(M, 7.0f);   // margin = 3.0 >= 0.50
  std::vector<float>   short_lse(M, 10.1f); // exp(-0.1) ~= 0.90 >= 0.15
  std::vector<uint8_t> child_oov(M, 0u);

  for (int32_t i = 0; i < 12; ++i) {
    short_am[static_cast<size_t>(i)] = t_tok[static_cast<size_t>(i + 1)];
  }
  short_am[12] = 77777;  // bonus token (no child matches -> stop walk at node 12)

  // Corrupt ALL 51 off-path rejected leaves (rows 13..63) with tiny margin, low prob mass, and OOV child!
  for (int32_t i = 13; i < M; ++i) {
    short_m1[static_cast<size_t>(i)]  = 5.00f;
    short_m2[static_cast<size_t>(i)]  = 4.99f;  // margin = 0.01 < 0.50!
    short_lse[static_cast<size_t>(i)] = 12.0f;  // prob mass ~ 0.0009 < 0.15!
    child_oov[static_cast<size_t>(i)] = 1u;
  }

  glimmer_hyperlmhead::TierBTreeGuardConfig cfg{};
  cfg.margin_thresh    = 0.50f;
  cfg.min_p1_active    = 0.15f;
  cfg.max_compacted_fb = 2;

  // Case A: All 51 off-path leaves uncertain, 0 on-path rows uncertain -> 0 fallbacks!
  {
    const auto g = glimmer_hyperlmhead::tierb_ancestral_tree_walk_guard(
        M, t_tok.data(), t_par.data(),
        short_am.data(), short_m1.data(), short_m2.data(), short_lse.data(), child_oov.data(), cfg);
    TEST_CHECK(g.path_len == 13);
    TEST_CHECK(g.fb_count == 0);
    TEST_CHECK(!g.need_full_fallback);
  }

  // Case B: Make 2 on-path rows uncertain (row 4 low margin, row 12 OOV child) + 51 off-path uncertain
  // -> Compacted M_fb == 2 <= 2, NO full 64-row fallback!
  short_m2[4]  = 9.85f;  // margin = 0.15 < 0.50
  child_oov[12] = 1u;
  {
    const auto g = glimmer_hyperlmhead::tierb_ancestral_tree_walk_guard(
        M, t_tok.data(), t_par.data(),
        short_am.data(), short_m1.data(), short_m2.data(), short_lse.data(), child_oov.data(), cfg);
    TEST_CHECK(g.path_len == 13);
    TEST_CHECK(g.fb_count == 2);
    TEST_CHECK(g.fb_rows[0] == 4);
    TEST_CHECK(g.fb_rows[1] == 12);
    TEST_CHECK(!g.need_full_fallback);
  }

  // Case C: Make a 3rd on-path row (row 7) fail active-softmax mass check -> need_full_fallback == true
  short_lse[7] = 15.0f;  // exp(10 - 15) = 0.0067 < 0.15
  {
    const auto g = glimmer_hyperlmhead::tierb_ancestral_tree_walk_guard(
        M, t_tok.data(), t_par.data(),
        short_am.data(), short_m1.data(), short_m2.data(), short_lse.data(), child_oov.data(), cfg);
    TEST_CHECK(g.path_len == 13);
    TEST_CHECK(g.fb_count == 3);
    TEST_CHECK(g.need_full_fallback);
  }

  // Case D (P0-5): Verify DynCtx 5.10x logit-scale resolution for Tier B pre-softcap scaled merge!
  {
    // Tier B sets apply_softcap=false, inputs_are_softcapped=false, apply_logit_scale=true ->
    // dynamic OOV logits MUST be scaled by 5.10x output_multiplier (`score_scale == true`)
    // WITHOUT applying tanh softcap (`sc_cap == 0.0f`, `apply_out_cap == false`)!
    const auto d_tb = glimmer_hyperlmhead::resolve_tierb_dynctx_scale(
        /*apply_softcap=*/false, /*inputs_are_softcapped=*/false, /*apply_logit_scale=*/true, 20.0f);
    TEST_CHECK(d_tb.score_scale);
    TEST_CHECK(d_tb.sc_cap == 0.0f);
    TEST_CHECK(!d_tb.apply_out_cap);

    // Baseline non-Tier-B softcap mode still scales & softcaps output
    const auto d_base = glimmer_hyperlmhead::resolve_tierb_dynctx_scale(
        /*apply_softcap=*/true, /*inputs_are_softcapped=*/false, /*apply_logit_scale=*/false, 20.0f);
    TEST_CHECK(d_base.score_scale);
    TEST_CHECK(d_base.sc_cap == 0.0f);
    TEST_CHECK(d_base.apply_out_cap);

    // Verify softcap output helper for `d_out_maxval`
    const float sc20 = glimmer_hyperlmhead::apply_softcap_scalar_f32(10.0f, 20.0f);
    TEST_CHECK(std::fabs(sc20 - 20.0f * std::tanh(0.5f)) < 1e-6f);
    TEST_CHECK(std::fabs(glimmer_hyperlmhead::apply_softcap_scalar_f32(10.0f, 0.0f) - 10.0f) < 1e-6f);
  }

  // Case E (P0-2 + P1-3): Zero-stack-array inplace guard + Post-Rescore Ancestral Escalation!
  {
    // Restore row 7 LSE so Case B has exactly 2 uncertain rows (4 & 12), zero full fallback pre-rescore
    short_lse[7] = 10.1f;
    // Construct two explicit off-path sibling children of row 4:
    //   - row 20: UNCERTAIN (margin = 0.01 < 0.50)
    //   - row 21: CERTAIN   (margin = 3.0 >= 0.50, good LSE, not OOV, rejects its own children)
    t_par[20]      = 4;
    t_tok[20]      = 44444;
    short_m1[20]   = 5.00f;
    short_m2[20]   = 4.99f;
    short_lse[20]  = 5.10f;
    child_oov[20]  = 0u;

    t_par[21]      = 4;
    t_tok[21]      = 44445;
    short_am[21]   = 88888;  // no child matches -> bonus stop at row 21
    short_m1[21]   = 11.0f;
    short_m2[21]   = 7.5f;   // margin = 3.5 >= 0.50
    short_lse[21]  = 11.1f;  // exp(-0.1) ~= 0.90 >= 0.15
    child_oov[21]  = 0u;

    uint64_t oov_mask = 0ULL;
    for (int32_t m = 0; m < M; ++m) {
      if (child_oov[static_cast<size_t>(m)] != 0u) oov_mask |= (1ULL << m);
    }
    int32_t fb_rows_in[glimmer_hyperlmhead::kMaxM]{};
    const auto sum = glimmer_hyperlmhead::tierb_ancestral_tree_walk_guard_inplace(
        M, t_tok.data(), t_par.data(),
        short_am.data(), short_m1.data(), short_m2.data(), short_lse.data(),
        oov_mask, cfg, fb_rows_in, nullptr);
    TEST_CHECK(sum.path_len == 13);
    TEST_CHECK(sum.fb_count == 2);
    TEST_CHECK(sum.need_full_fallback == 0);
    TEST_CHECK(fb_rows_in[0] == 4 && fb_rows_in[1] == 12);
    // Rows 20 and 21 were off-path -> NOT in pre-rescore certified_mask!
    TEST_CHECK(((sum.certified_mask >> 20) & 1ULL) == 0ULL);
    TEST_CHECK(((sum.certified_mask >> 21) & 1ULL) == 0ULL);

    // Subcase E1: Rescored row 4 keeps accepting spine child 5 (already certified) -> NO escalation!
    TEST_CHECK(!glimmer_hyperlmhead::tierb_post_rescore_needs_full_fallback(
        M, t_tok.data(), t_par.data(), short_am.data(),
        short_m1.data(), short_m2.data(), short_lse.data(),
        oov_mask, sum.certified_mask, cfg));

    // Subcase E2: Rescored row 4 now accepts previously off-path UNCERTAIN sibling 20 -> MUST escalate!
    std::vector<int32_t> post_am_bad = short_am;
    post_am_bad[4] = t_tok[20];
    TEST_CHECK(glimmer_hyperlmhead::tierb_post_rescore_needs_full_fallback(
        M, t_tok.data(), t_par.data(), post_am_bad.data(),
        short_m1.data(), short_m2.data(), short_lse.data(),
        oov_mask, sum.certified_mask, cfg));

    // Subcase E3: Rescored row 4 now accepts previously off-path CERTAIN sibling 21 -> NO escalation!
    std::vector<int32_t> post_am_good = short_am;
    post_am_good[4] = t_tok[21];
    TEST_CHECK(!glimmer_hyperlmhead::tierb_post_rescore_needs_full_fallback(
        M, t_tok.data(), t_par.data(), post_am_good.data(),
        short_m1.data(), short_m2.data(), short_lse.data(),
        oov_mask, sum.certified_mask, cfg));
  }
}

// =============================================================================
// Test 6: #7 Hyper-Prefill `MultiQ-32` Exact Equivalence + `QSA-4M` Certified Bound
// =============================================================================
void test_hyperprefill_multiq32_and_qsa4m() {
  uint64_t rng = 0x1122334455667788ULL;

  // 6a. MultiQ-32 Global NoPE exact equivalence vs naive dense causal reference
  constexpr int32_t Hq  = 32;
  constexpr int32_t Hkv = 2;
  constexpr int32_t G   = Hq / Hkv;
  constexpr int32_t Hd  = 16;  // compact head_dim for fast ASan/UBSan runtime
  const float scale     = 3.87f / std::sqrt(static_cast<float>(Hd));

  const int32_t test_ms[]   = {1, 31, 32, 33, 64, 77};
  const int32_t test_pos0[] = {0, 17, 128};

  for (int32_t M : test_ms) {
    for (int32_t pos0 : test_pos0) {
      const int32_t total_kv = pos0 + M;
      std::vector<float> q(static_cast<size_t>(M) * Hq * Hd);
      std::vector<float> gate(static_cast<size_t>(M) * Hq * Hd);
      std::vector<float> k(static_cast<size_t>(total_kv) * Hkv * Hd);
      std::vector<float> v(static_cast<size_t>(total_kv) * Hkv * Hd);
      for (float& x : q)    x = rand_f32(rng, -1.0f, 1.0f);
      for (float& x : gate) x = rand_f32(rng, -2.0f, 2.0f);
      for (float& x : k)    x = rand_f32(rng, -1.0f, 1.0f);
      for (float& x : v)    x = rand_f32(rng, -1.0f, 1.0f);

      for (int use_gate = 0; use_gate < 2; ++use_gate) {
        std::vector<float> out_mq(static_cast<size_t>(M) * Hq * Hd, 0.0f);
        std::vector<float> out_ref(static_cast<size_t>(M) * Hq * Hd, 0.0f);

        glimmer_hyperprefill::multiq32_global_nope_attn_cpu(
            q.data(), k.data(), v.data(),
            use_gate ? gate.data() : nullptr,
            out_mq.data(), M, pos0, Hq, Hkv, Hd, scale);

        // Independent naive causal reference
        for (int32_t t = 0; t < M; ++t) {
          const int32_t k_lim = pos0 + t + 1;
          for (int32_t h = 0; h < Hq; ++h) {
            const int32_t hkv = h / G;
            const float* qr = q.data() + (static_cast<size_t>(t) * Hq + static_cast<size_t>(h)) * Hd;
            double m_val = -1.0e300;
            std::vector<double> scores(static_cast<size_t>(k_lim));
            for (int32_t j = 0; j < k_lim; ++j) {
              const float* kr = k.data() + (static_cast<size_t>(j) * Hkv + static_cast<size_t>(hkv)) * Hd;
              double dot = 0.0;
              for (int32_t d = 0; d < Hd; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
              scores[static_cast<size_t>(j)] = dot * static_cast<double>(scale);
              if (scores[static_cast<size_t>(j)] > m_val) m_val = scores[static_cast<size_t>(j)];
            }
            double l_val = 0.0;
            std::vector<double> acc(Hd, 0.0);
            for (int32_t j = 0; j < k_lim; ++j) {
              const double p = std::exp(scores[static_cast<size_t>(j)] - m_val);
              l_val += p;
              const float* vr = v.data() + (static_cast<size_t>(j) * Hkv + static_cast<size_t>(hkv)) * Hd;
              for (int32_t d = 0; d < Hd; ++d) acc[static_cast<size_t>(d)] += p * static_cast<double>(vr[d]);
            }
            float* dst = out_ref.data() + (static_cast<size_t>(t) * Hq + static_cast<size_t>(h)) * Hd;
            const float* gr = use_gate ? (gate.data() + (static_cast<size_t>(t) * Hq + static_cast<size_t>(h)) * Hd) : nullptr;
            for (int32_t d = 0; d < Hd; ++d) {
              float val = static_cast<float>(acc[static_cast<size_t>(d)] / l_val);
              if (gr != nullptr) val *= 1.0f / (1.0f + std::exp(-gr[d]));
              dst[d] = val;
            }
          }
        }

        float max_diff = 0.0f;
        for (size_t i = 0; i < out_mq.size(); ++i) {
          const float diff = std::fabs(out_mq[i] - out_ref[i]);
          if (diff > max_diff) max_diff = diff;
        }
        TEST_CHECK(max_diff < 1.0e-5f);
      }
    }
  }

  // 6b. QSA-4M Certified Sparse Prefill: Sinks [0..256) + Local 4096 + Tail-Mass <= 0.01!
  {
    constexpr int32_t pos0_qsa = 12288;  // 192 blocks of 64 tokens
    constexpr int32_t n_blocks = pos0_qsa / glimmer_hyperprefill::kQsaBlockSize;
    constexpr int32_t n_q      = 32;
    constexpr int32_t qsa_hd   = 32;
    const float qsa_scale      = 3.87f / std::sqrt(static_cast<float>(qsa_hd));

    std::vector<float> k_hist(static_cast<size_t>(pos0_qsa) * qsa_hd, 0.0f);
    std::vector<float> q_tile(static_cast<size_t>(n_q) * qsa_hd, 0.0f);

    // Query tile tightly clustered around direction e_0 with small jitter
    for (int32_t i = 0; i < n_q; ++i) {
      q_tile[static_cast<size_t>(i) * qsa_hd + 0] = 3.5f + rand_f32(rng, -0.05f, 0.05f);
      for (int32_t d = 1; d < qsa_hd; ++d) {
        q_tile[static_cast<size_t>(i) * qsa_hd + static_cast<size_t>(d)] = rand_f32(rng, -0.02f, 0.02f);
      }
    }

    // Distant distractor blocks point along -e_0 / orthogonal with tight radius;
    // Needle blocks c=25 & c=80 point strongly along +e_0!
    for (int32_t c = 0; c < n_blocks; ++c) {
      const bool is_needle = (c == 25 || c == 80);
      for (int32_t t = 0; t < glimmer_hyperprefill::kQsaBlockSize; ++t) {
        const int32_t tok = c * glimmer_hyperprefill::kQsaBlockSize + t;
        float* kr = k_hist.data() + static_cast<size_t>(tok) * qsa_hd;
        kr[0] = is_needle ? (4.5f + rand_f32(rng, -0.05f, 0.05f))
                          : (-2.5f + rand_f32(rng, -0.05f, 0.05f));
        for (int32_t d = 1; d < qsa_hd; ++d) {
          kr[d] = rand_f32(rng, -0.03f, 0.03f);
        }
      }
    }

    // Seal all 192 blocks and verify Cauchy-Schwarz upper bound holds for EVERY (q, block)!
    std::vector<glimmer_hyperprefill::Block64CentroidRadiusF32> metas(static_cast<size_t>(n_blocks));
    for (int32_t c = 0; c < n_blocks; ++c) {
      metas[static_cast<size_t>(c)] = glimmer_hyperprefill::seal_block64_meta_f32(
          k_hist.data() + static_cast<size_t>(c * glimmer_hyperprefill::kQsaBlockSize) * qsa_hd,
          /*block_idx=*/c, /*valid_tokens=*/glimmer_hyperprefill::kQsaBlockSize, /*head_dim=*/qsa_hd);
    }
    const auto q_geom = glimmer_hyperprefill::compute_query_tile_geometry_f32(q_tile.data(), n_q, qsa_hd);
    for (int32_t c = 0; c < n_blocks; ++c) {
      const double ub = glimmer_hyperprefill::compute_block_logit_upper_bound(
          q_geom, metas[static_cast<size_t>(c)], qsa_scale, qsa_hd);
      double exact_max = -1.0e30;
      for (int32_t i = 0; i < n_q; ++i) {
        const float* qr = q_tile.data() + static_cast<size_t>(i) * qsa_hd;
        for (int32_t t = 0; t < glimmer_hyperprefill::kQsaBlockSize; ++t) {
          const float* kr = k_hist.data() + static_cast<size_t>(c * glimmer_hyperprefill::kQsaBlockSize + t) * qsa_hd;
          double dot = 0.0;
          for (int32_t d = 0; d < qsa_hd; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
          const double sc = dot * static_cast<double>(qsa_scale);
          if (sc > exact_max) exact_max = sc;
        }
      }
      TEST_CHECK(ub + 1.0e-4 >= exact_max);
    }

    // Run certified QSA-4M selector with epsilon_attn = 0.01
    const auto sel = glimmer_hyperprefill::select_qsa4m_certified_blocks_cpu(
        q_tile.data(), n_q, k_hist.data(), metas.data(), n_blocks, pos0_qsa, qsa_hd, qsa_scale,
        glimmer_hyperprefill::kQsaDefaultEpsAttn);

    std::vector<int32_t> sorted_sel = sel.selected_blocks;
    std::sort(sorted_sel.begin(), sorted_sel.end());
    auto is_selected = [&](int32_t cid) -> bool {
      return std::binary_search(sorted_sel.begin(), sorted_sel.end(), cid);
    };

    // Exact sinks [0..256) (blocks 0..3) ALWAYS kept!
    for (int32_t c = 0; c < 4; ++c) TEST_CHECK(is_selected(c));
    // Exact local 4096 tokens (blocks 128..191) ALWAYS kept!
    for (int32_t c = 128; c < 192; ++c) TEST_CHECK(is_selected(c));
    // Both sharp distant needle blocks (25 and 80) MUST be selected!
    TEST_CHECK(is_selected(25));
    TEST_CHECK(is_selected(80));
    // Distant distractor blocks pruned!
    TEST_CHECK(sel.pruned_blocks >= 100);
    // Certified tail-mass upper bound AND actual omitted tail mass <= epsilon_attn (0.01)!
    TEST_CHECK(sel.certified_tail_ub <= static_cast<double>(glimmer_hyperprefill::kQsaDefaultEpsAttn));
    TEST_CHECK(sel.actual_tail_mass  <= sel.certified_tail_ub + 1.0e-12);
    TEST_CHECK(sel.actual_tail_mass  <= static_cast<double>(glimmer_hyperprefill::kQsaDefaultEpsAttn));
  }
}

// =============================================================================
// Test 7: NEW-P0-1 (`pos0 > 266,240` Fail-Closed Selector Bounds) +
//         NEW-P1-1 (`HyperPrefillSealTracker` Multi-Turn Catch-Up & Reset) +
//         NEW-P2-4 (Non-Sticky SM-Quota Override Preserving Physical `num_sms`)
// =============================================================================
void test_second_pass_audit_hardening() {
  // 7a. NEW-P0-1: Certified QSA-4M selector bounds guard at & beyond 256K (4096 x 64)
  {
    constexpr int32_t kStride = 4096;  // 262,144 tokens
    constexpr int32_t kCap    = glimmer_hyperprefill::kHyperPrefillQsa4MMaxSelBlk64;

    // Exact 256K boundary (hist_end_tok == 262,144 -> 4096 blocks): VALID, zero OOB!
    const auto b_ok = glimmer_hyperprefill::resolve_qsa4m_select_bounds(64, 262144, kStride, kCap);
    TEST_CHECK(!b_ok.fail_closed);
    TEST_CHECK(b_ok.total_blocks == 4096);
    TEST_CHECK(b_ok.n_blocks     == 4096);
    TEST_CHECK(b_ok.sink_blks    == 4);
    TEST_CHECK(b_ok.loc_beg_b    == 4032);
    TEST_CHECK(b_ok.n_mand       == 68);
    TEST_CHECK(b_ok.eff_cap      == 256);
    TEST_CHECK(b_ok.dist_budget  == 188);
    TEST_CHECK(b_ok.dist_budget  <= kCap);

    // Beyond 256K (`pos0 = 262,208`, `266,240`, `524,288`, `4,194,304`): MUST fail closed!
    const int32_t oob_hist[] = {262208, 266240, 266304, 524288, 4194304};
    for (int32_t h_end : oob_hist) {
      const auto b_oob = glimmer_hyperprefill::resolve_qsa4m_select_bounds(64, h_end, kStride, kCap);
      TEST_CHECK(b_oob.fail_closed);
    }

    // Excessive caller sel_cap > 256 MUST clamp `eff_cap` and `dist_budget` to <= 256!
    const auto b_clamp = glimmer_hyperprefill::resolve_qsa4m_select_bounds(32, 65536, kStride, 1024);
    TEST_CHECK(!b_clamp.fail_closed);
    TEST_CHECK(b_clamp.eff_cap     == kCap);
    TEST_CHECK(b_clamp.dist_budget == (kCap - b_clamp.n_mand));
    TEST_CHECK(b_clamp.dist_budget <= kCap);

    // History <= local window (4096) or cap < n_mand or n_q_sel <= 0 -> fail closed (exact dense)
    TEST_CHECK(glimmer_hyperprefill::resolve_qsa4m_select_bounds(64, 4096, kStride, kCap).fail_closed);
    TEST_CHECK(glimmer_hyperprefill::resolve_qsa4m_select_bounds(64, 65536, kStride, 32).fail_closed);
    TEST_CHECK(glimmer_hyperprefill::resolve_qsa4m_select_bounds(0, 65536, kStride, kCap).fail_closed);
    TEST_CHECK(glimmer_hyperprefill::resolve_qsa4m_select_bounds(64, 0, kStride, kCap).fail_closed);
  }

  // 7b. NEW-P1-1: Multi-turn prefill -> decode -> Turn 2 catch-up -> lifecycle resets
  {
    glimmer_hyperprefill::HyperPrefillSealTracker tr{};
    tr.init(/*slots=*/2, /*blk64_cap=*/4096);

    // Turn 1 chunked prefill 0..5000 across all 13 global layers on slot 0
    for (int32_t g = 0; g < glimmer_hyperprefill::HyperPrefillSealTracker::kNumGlobLayers; ++g) {
      tr.mark_sealed(0, g, 0,    1024);
      tr.mark_sealed(0, g, 1024, 2048);
      tr.mark_sealed(0, g, 2048, 3072);
      tr.mark_sealed(0, g, 3072, 4096);
      tr.mark_sealed(0, g, 4096, 5000);
      // Partial trailing block 78 [4992..5000) MUST NOT be marked sealed!
      TEST_CHECK(tr.get_sealed(0, g) == 4992);
      // Slot 1 untouched at 0
      TEST_CHECK(tr.get_sealed(1, g) == 0);
    }

    // Slot 1 prefill 0..8192
    for (int32_t g = 0; g < glimmer_hyperprefill::HyperPrefillSealTracker::kNumGlobLayers; ++g) {
      tr.mark_sealed(1, g, 0, 8192);
      TEST_CHECK(tr.get_sealed(1, g) == 8192);
    }

    // Slot 0 decodes 312 tokens (5000 -> 5312) without sealing -> clamp floor at pos0=5000 keeps 4992
    tr.clamp_slot_floor(0, 5000);
    TEST_CHECK(tr.get_sealed(0, 0) == 4992);

    // Turn 2 prefill arrives at pos0=5312, M=512:
    //   1. `mark_sealed(0, 0, 5312, 5824)` MUST NOT jump over unsealed gap [4992..5312)!
    tr.mark_sealed(0, 0, 5312, 5824);
    TEST_CHECK(tr.get_sealed(0, 0) == 4992);

    //   2. `plan_and_mark_catchup(0, 0, 5312)` catches up exact blocks [78..83) ([4992..5312))!
    const auto cu1 = tr.plan_and_mark_catchup(0, 0, 5312);
    TEST_CHECK(cu1.needed);
    TEST_CHECK(cu1.blk_beg == 78);
    TEST_CHECK(cu1.n_blks  == 5);
    TEST_CHECK(cu1.target_toks == 5312);
    TEST_CHECK(tr.get_sealed(0, 0) == 5312);

    //   3. Immediate re-check is a 0-launch no-op
    const auto cu2 = tr.plan_and_mark_catchup(0, 0, 5312);
    TEST_CHECK(!cu2.needed);

    // Lifecycle hook: `reset_slot(0)` (prefix_load / slot_reset / brain_load) clears ONLY slot 0
    tr.reset_slot(0);
    TEST_CHECK(tr.get_sealed(0, 0) == 0);
    TEST_CHECK(tr.get_sealed(1, 0) == 8192);

    // Next Turn prefill after prefix restore at pos0=40960 catches up [0..640) cleanly!
    const auto cu_restored = tr.plan_and_mark_catchup(0, 0, 40960);
    TEST_CHECK(cu_restored.needed);
    TEST_CHECK(cu_restored.blk_beg == 0);
    TEST_CHECK(cu_restored.n_blks  == 640);
    TEST_CHECK(tr.get_sealed(0, 0) == 40960);

    // Stage-3b / rollback floor clamp on slot 1 at pos0=2000 -> clamps to 2000 & ~63 = 1984
    tr.clamp_slot_floor(1, 2000);
    TEST_CHECK(tr.get_sealed(1, 0) == 1984);

    // Global reset (glimmer_sleep / glimmer_set_kv_mode) clears ALL slots & layers
    tr.reset_all();
    TEST_CHECK(tr.get_sealed(0, 0) == 0);
    TEST_CHECK(tr.get_sealed(1, 0) == 0);
  }

  // 7c. NEW-P2-4: Non-sticky SM-quota override preserves physical `num_sms` & chip-tier checks
  {
    glimmer_hf_policy::SmQuotaProfileState p{};
    p.num_sms = 170;  // RTX 5090 physical SM count
    TEST_CHECK(p.effective_sms() == 170);
    TEST_CHECK(p.is_high_sm_tier());

    // Apply 48-SM Green Context quota: persistent grids scale to 48 SMs, physical `num_sms` stays 170!
    p.set_override(48);
    TEST_CHECK(p.num_sms == 170);
    TEST_CHECK(p.is_high_sm_tier());
    TEST_CHECK(p.effective_sms() == 48);

    // Teardown (`set_override(0)`): restores full 170 SMs cleanly (non-sticky across handle recreate!)
    p.set_override(0);
    TEST_CHECK(p.num_sms == 170);
    TEST_CHECK(p.effective_num_sms == 0);
    TEST_CHECK(p.effective_sms() == 170);

    // Quota >= physical SMs clears override cleanly
    p.set_override(256);
    TEST_CHECK(p.effective_num_sms == 0);
    TEST_CHECK(p.effective_sms() == 170);
  }
}

// =============================================================================
// Test 8: IR-Band Mean-Centered Box Scoring + PR_* Adaptive Top-K +
//         Zero-Embedder Pre-RoPE IR Key Boundary Cuts (`strata_glimmer_qsa_4m.cuh`
//         & `strata_glimmer_hyperprefill.cuh`)
// =============================================================================
void test_qsa4m_ir_coherence_and_pr_topk() {
  // 8a. Strict :8085 Fail-Closed Qsa4MConfig + 64B Qsa4MSelectMeta ABI invariant
  {
    static_assert(sizeof(glimmer_qsa4m::Qsa4MSelectMeta) == 64,
                  "Qsa4MSelectMeta must remain exact 64B ABI");
    TEST_CHECK(sizeof(glimmer_qsa4m::Qsa4MSelectMeta) == 64);

    const auto cfg_8085 = glimmer_qsa4m::Qsa4MConfig::lossless_8085();
    TEST_CHECK(cfg_8085.enable_ir_centered == 0);
    TEST_CHECK(cfg_8085.enable_pr_topk     == 0);
    TEST_CHECK(cfg_8085.enable_ir_cut      == 0);
    TEST_CHECK(cfg_8085.score_mode         == glimmer_qsa4m::kQsa4MScoreBoxUpper);
    TEST_CHECK(!cfg_8085.is_superluminal_armed());

    // Even when coherence env vars are set, :8085 lossless config MUST remain fail-closed!
    setenv("STRATA_QSA_IR_BAND",       "1",    1);
    setenv("STRATA_QSA_IR_CENTROID_W", "0.75", 1);
    setenv("STRATA_QSA_PR_TOPK",       "1",    1);
    setenv("STRATA_QSA_PR_TAU",        "0.8",  1);
    setenv("STRATA_QSA_PR_GAMMA",      "1.75", 1);
    setenv("STRATA_QSA_PR_KMIN",       "12",   1);
    setenv("STRATA_QSA_IR_CUT",        "1",    1);

    auto cfg_8085_env = glimmer_qsa4m::Qsa4MConfig::lossless_8085();
    cfg_8085_env.apply_coherence_env_8086();
    TEST_CHECK(cfg_8085_env.enable_ir_centered == 0);
    TEST_CHECK(cfg_8085_env.enable_pr_topk     == 0);
    TEST_CHECK(cfg_8085_env.enable_ir_cut      == 0);
    TEST_CHECK(cfg_8085_env.score_mode         == glimmer_qsa4m::kQsa4MScoreBoxUpper);
    TEST_CHECK(!cfg_8085_env.is_superluminal_armed());

    // On armed :8086 Superluminal config, env opt-in activates cleanly via strata_env_*!
    auto cfg_8086 = glimmer_qsa4m::Qsa4MConfig::superluminal_8086(0xDEADBEEFCAFEBABEULL);
    TEST_CHECK(cfg_8086.is_superluminal_armed());
    TEST_CHECK(cfg_8086.enable_ir_centered == 0);
    TEST_CHECK(cfg_8086.enable_pr_topk     == 0);
    cfg_8086.apply_coherence_env_8086();
    TEST_CHECK(cfg_8086.enable_ir_centered == 1);
    TEST_CHECK(cfg_8086.score_mode         == glimmer_qsa4m::kQsa4MScoreIrCenteredBox);
    TEST_CHECK(std::fabs(cfg_8086.centroid_weight - 0.75f) < 1e-6f);
    TEST_CHECK(cfg_8086.enable_pr_topk     == 1);
    TEST_CHECK(std::fabs(cfg_8086.pr_tau   - 0.8f)  < 1e-6f);
    TEST_CHECK(std::fabs(cfg_8086.pr_gamma - 1.75f) < 1e-6f);
    TEST_CHECK(cfg_8086.pr_k_min           == 12);
    TEST_CHECK(cfg_8086.enable_ir_cut      == 1);

    unsetenv("STRATA_QSA_IR_BAND");
    unsetenv("STRATA_QSA_IR_CENTROID_W");
    unsetenv("STRATA_QSA_PR_TOPK");
    unsetenv("STRATA_QSA_PR_TAU");
    unsetenv("STRATA_QSA_PR_GAMMA");
    unsetenv("STRATA_QSA_PR_KMIN");
    unsetenv("STRATA_QSA_IR_CUT");

    // With env unset, :8086 stays default OFF for all coherence features
    auto cfg_8086_def = glimmer_qsa4m::Qsa4MConfig::superluminal_8086(0xDEADBEEFCAFEBABEULL);
    cfg_8086_def.apply_coherence_env_8086();
    TEST_CHECK(cfg_8086_def.enable_ir_centered == 0);
    TEST_CHECK(cfg_8086_def.enable_pr_topk     == 0);
    TEST_CHECK(cfg_8086_def.enable_ir_cut      == 0);
  }

  // 8b. Glimmer Global NoPE (HD=128, rope_dim=0) IR-Band Mean-Centered Box Scoring
  {
    const auto mask = strata::coherence::build_ir_rope_mask(128, /*rope_dim=*/0, 32);
    TEST_CHECK(mask.head_dim == 128);
    TEST_CHECK(mask.n_ir     == 128);

    std::vector<float> mu_h(128, 0.0f);
    mu_h[0] = 50.0f;  // Shared massive activation DC spike on dim 0
    std::vector<float> q(128, 0.0f);
    q[1] = 2.0f;
    std::vector<float> k_min_needle(128, 0.0f), k_max_needle(128, 0.0f), c_needle(128, 0.0f);
    std::vector<float> k_min_dist(128, 0.0f),   k_max_dist(128, 0.0f),   c_dist(128, 0.0f);
    c_needle[0] = 50.0f; c_needle[1] =  1.0f;
    c_dist[0]   = 50.0f; c_dist[1]   = -1.0f;
    for (int d = 0; d < 128; ++d) {
      k_min_needle[d] = c_needle[d] - 0.1f; k_max_needle[d] = c_needle[d] + 0.1f;
      k_min_dist[d]   = c_dist[d]   - 0.1f; k_max_dist[d]   = c_dist[d]   + 0.1f;
    }
    const float sc_needle = strata::coherence::score_ir_centered_envelope_host(
        q.data(), k_min_needle.data(), k_max_needle.data(), c_needle.data(), mu_h.data(), mask, 0.5f);
    const float sc_dist = strata::coherence::score_ir_centered_envelope_host(
        q.data(), k_min_dist.data(), k_max_dist.data(), c_dist.data(), mu_h.data(), mask, 0.5f);
    TEST_CHECK(sc_needle > sc_dist + 4.0f);
  }

  // 8c. HyperPrefill Path 2 with PrTopKConfig:
  //     - Disabled => 0-bit identical to baseline
  //     - Enabled on needle distribution => shrinks k_eff sharply while certifying <= epsilon_attn
  //     - Enabled on broad distribution  => expands k_eff cleanly while certifying <= epsilon_attn
  {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    constexpr int32_t pos0_qsa = 12288;  // 192 blocks (4 sink + 64 local + 124 distant)
    constexpr int32_t n_blocks = pos0_qsa / glimmer_hyperprefill::kQsaBlockSize;
    constexpr int32_t n_q      = 16;
    constexpr int32_t qsa_hd   = 32;
    const float qsa_scale      = 3.87f / std::sqrt(static_cast<float>(qsa_hd));

    std::vector<float> q_tile(static_cast<size_t>(n_q) * qsa_hd, 0.0f);
    for (int32_t i = 0; i < n_q; ++i) {
      q_tile[static_cast<size_t>(i) * qsa_hd + 0] = 3.5f + rand_f32(rng, -0.02f, 0.02f);
      for (int32_t d = 1; d < qsa_hd; ++d) {
        q_tile[static_cast<size_t>(i) * qsa_hd + static_cast<size_t>(d)] = rand_f32(rng, -0.01f, 0.01f);
      }
    }

    // Needle scenario: ONLY blocks 25 & 80 align with +e_0; remaining 122 distant blocks align with -e_0
    std::vector<float> k_needle(static_cast<size_t>(pos0_qsa) * qsa_hd, 0.0f);
    for (int32_t c = 0; c < n_blocks; ++c) {
      const bool is_needle = (c == 25 || c == 80);
      for (int32_t t = 0; t < glimmer_hyperprefill::kQsaBlockSize; ++t) {
        float* kr = k_needle.data() + static_cast<size_t>(c * glimmer_hyperprefill::kQsaBlockSize + t) * qsa_hd;
        kr[0] = is_needle ? (4.5f + rand_f32(rng, -0.02f, 0.02f))
                          : (-2.5f + rand_f32(rng, -0.02f, 0.02f));
        for (int32_t d = 1; d < qsa_hd; ++d) kr[d] = rand_f32(rng, -0.01f, 0.01f);
      }
    }
    std::vector<glimmer_hyperprefill::Block64CentroidRadiusF32> meta_needle(static_cast<size_t>(n_blocks));
    for (int32_t c = 0; c < n_blocks; ++c) {
      meta_needle[static_cast<size_t>(c)] = glimmer_hyperprefill::seal_block64_meta_f32(
          k_needle.data() + static_cast<size_t>(c * glimmer_hyperprefill::kQsaBlockSize) * qsa_hd,
          c, glimmer_hyperprefill::kQsaBlockSize, qsa_hd);
    }

    // Broad scenario: ALL distant blocks carry nearly uniform relevance along +e_0
    // (small deterministic spread across blocks without right-skewed extreme-value radius outliers)
    std::vector<float> k_broad(static_cast<size_t>(pos0_qsa) * qsa_hd, 0.0f);
    for (int32_t c = 0; c < n_blocks; ++c) {
      const float blk_val = 2.0f - 0.001f * static_cast<float>(c % 64);
      for (int32_t t = 0; t < glimmer_hyperprefill::kQsaBlockSize; ++t) {
        float* kr = k_broad.data() + static_cast<size_t>(c * glimmer_hyperprefill::kQsaBlockSize + t) * qsa_hd;
        kr[0] = blk_val;
        kr[1] = 0.01f * static_cast<float>((t & 1) ? 1 : -1);
      }
    }
    std::vector<glimmer_hyperprefill::Block64CentroidRadiusF32> meta_broad(static_cast<size_t>(n_blocks));
    for (int32_t c = 0; c < n_blocks; ++c) {
      meta_broad[static_cast<size_t>(c)] = glimmer_hyperprefill::seal_block64_meta_f32(
          k_broad.data() + static_cast<size_t>(c * glimmer_hyperprefill::kQsaBlockSize) * qsa_hd,
          c, glimmer_hyperprefill::kQsaBlockSize, qsa_hd);
    }

    const auto pr_off = strata::coherence::PrTopKConfig::defaults();
    strata::coherence::PrTopKConfig pr_on{};
    pr_on.enabled = true;
    pr_on.tau     = 1.0f;
    pr_on.gamma   = 1.5f;
    pr_on.k_min   = 8;

    // 0-bit diff check when PR_* disabled
    const auto base_n = glimmer_hyperprefill::select_qsa4m_certified_blocks_cpu(
        q_tile.data(), n_q, k_needle.data(), meta_needle.data(), n_blocks,
        pos0_qsa, qsa_hd, qsa_scale, glimmer_hyperprefill::kQsaDefaultEpsAttn);
    const auto off_n = glimmer_hyperprefill::select_qsa4m_certified_blocks_cpu(
        q_tile.data(), n_q, k_needle.data(), meta_needle.data(), n_blocks,
        pos0_qsa, qsa_hd, qsa_scale, glimmer_hyperprefill::kQsaDefaultEpsAttn,
        glimmer_hyperprefill::kQsaSinkTokens, glimmer_hyperprefill::kQsaLocalWindow, pr_off);
    TEST_CHECK(base_n.selected_blocks == off_n.selected_blocks);
    TEST_CHECK(off_n.pr_k_eff == 0);
    TEST_CHECK(off_n.pr_support == 0.0f);

    // Needle vs Broad with PR_* enabled
    const auto on_needle = glimmer_hyperprefill::select_qsa4m_certified_blocks_cpu(
        q_tile.data(), n_q, k_needle.data(), meta_needle.data(), n_blocks,
        pos0_qsa, qsa_hd, qsa_scale, glimmer_hyperprefill::kQsaDefaultEpsAttn,
        glimmer_hyperprefill::kQsaSinkTokens, glimmer_hyperprefill::kQsaLocalWindow, pr_on);
    const auto on_broad = glimmer_hyperprefill::select_qsa4m_certified_blocks_cpu(
        q_tile.data(), n_q, k_broad.data(), meta_broad.data(), n_blocks,
        pos0_qsa, qsa_hd, qsa_scale, glimmer_hyperprefill::kQsaDefaultEpsAttn,
        glimmer_hyperprefill::kQsaSinkTokens, glimmer_hyperprefill::kQsaLocalWindow, pr_on);

    // Needle shrinks `pr_k_eff` sharply (<= 12 out of 124), Broad expands (`>= 100`), both certified!
    TEST_CHECK(on_needle.pr_k_eff >= 8 && on_needle.pr_k_eff <= 12);
    TEST_CHECK(on_broad.pr_k_eff  >= 100);
    TEST_CHECK(on_broad.pr_k_eff  >  on_needle.pr_k_eff * 5);
    TEST_CHECK(on_needle.certified_tail_ub <= static_cast<double>(glimmer_hyperprefill::kQsaDefaultEpsAttn));
    TEST_CHECK(on_broad.certified_tail_ub  <= static_cast<double>(glimmer_hyperprefill::kQsaDefaultEpsAttn));

    // GPU-mirror fixed-budget PR_* tail pruning (`prune_qsa4m_topk_with_pr_floor`)
    std::vector<float> u_needle(124, -6.0f);
    u_needle[0] = 12.0f;
    u_needle[1] = 11.8f;
    std::vector<float> u_broad(124, 5.0f);
    for (int32_t i = 0; i < 124; ++i) u_broad[static_cast<size_t>(i)] -= 0.001f * static_cast<float>(i);

    double tail_off = 0.0, tail_n = 0.0, tail_b = 0.0;
    int32_t pk_off = -1, pk_n = 0, pk_b = 0;
    const int32_t keep_off = glimmer_hyperprefill::prune_qsa4m_topk_with_pr_floor(
        u_needle.data(), 124, 5.0f, 0.0, 0.01f, pr_off, &tail_off, &pk_off);
    const int32_t keep_needle = glimmer_hyperprefill::prune_qsa4m_topk_with_pr_floor(
        u_needle.data(), 124, 5.0f, 0.0, 0.01f, pr_on, &tail_n, &pk_n);
    const int32_t keep_broad = glimmer_hyperprefill::prune_qsa4m_topk_with_pr_floor(
        u_broad.data(), 124, 5.0f, 0.0, 0.01f, pr_on, &tail_b, &pk_b);

    TEST_CHECK(keep_off    == 124 && pk_off == 0);
    TEST_CHECK(keep_needle <= 12  && tail_n <= 0.01);
    TEST_CHECK(keep_broad  >= 100 && tail_b <= 0.01);
    TEST_CHECK(keep_needle <  keep_broad);
  }

  // 8d. Zero-Embedder Pre-RoPE IR Key Semantic Boundary Cut Hook (default OFF vs topic shift)
  {
    constexpr int32_t n_l1 = 160;
    constexpr int32_t hd   = 128;
    std::vector<float> l1_keys(static_cast<size_t>(n_l1) * hd, 0.0f);
    // Topic A on blocks [0..79], abrupt orthogonal Topic B on blocks [80..159]
    for (int32_t b = 0; b < n_l1; ++b) {
      float* k = l1_keys.data() + static_cast<size_t>(b) * hd;
      if (b < 80) {
        k[0] = 1.0f + 0.01f * static_cast<float>(b & 3);
        k[1] = 0.05f * static_cast<float>((b & 7) - 3);
      } else {
        k[2] = 1.0f + 0.01f * static_cast<float>(b & 3);
        k[3] = 0.05f * static_cast<float>((b & 7) - 3);
      }
    }

    // Default OFF -> 0 cuts, disabled
    const auto cut_off = glimmer_qsa4m::detect_ir_boundary_cuts_from_l1_f32(
        l1_keys.data(), n_l1, hd, strata::coherence::IrBoundaryConfig::defaults());
    TEST_CHECK(!cut_off.enabled);
    TEST_CHECK(cut_off.n_cuts == 0);
    TEST_CHECK(cut_off.cut_l1_blks.empty());

    // Enabled -> detects semantic boundary right at topic shift (>= 80)
    strata::coherence::IrBoundaryConfig cut_cfg{};
    cut_cfg.enabled  = true;
    cut_cfg.window_w = 8;
    cut_cfg.min_seg  = 32;
    cut_cfg.max_seg  = 256;
    cut_cfg.z_cut    = 1.5f;
    const auto cut_on = glimmer_qsa4m::detect_ir_boundary_cuts_from_l1_f32(
        l1_keys.data(), n_l1, hd, cut_cfg);
    TEST_CHECK(cut_on.enabled);
    TEST_CHECK(cut_on.n_cuts >= 1);
    TEST_CHECK(cut_on.cut_l1_blks[0] >= 80u && cut_on.cut_l1_blks[0] <= 96u);

    // Precomputed rho path (`detect_ir_boundary_cuts_from_rho`) agrees bit-for-bit!
    std::vector<float> rho_seq(static_cast<size_t>(n_l1), 1.0f);
    for (int32_t t = 2 * cut_cfg.window_w - 1; t < n_l1; ++t) {
      double dot = 0.0, na = 0.0, nb = 0.0;
      const int32_t a0 = t + 1 - 2 * cut_cfg.window_w;
      const int32_t b0 = t + 1 - cut_cfg.window_w;
      for (int32_t d = 0; d < hd; ++d) {
        double sa = 0.0, sb = 0.0;
        for (int32_t j = 0; j < cut_cfg.window_w; ++j) {
          sa += static_cast<double>(l1_keys[static_cast<size_t>(a0 + j) * hd + static_cast<size_t>(d)]);
          sb += static_cast<double>(l1_keys[static_cast<size_t>(b0 + j) * hd + static_cast<size_t>(d)]);
        }
        dot += sa * sb;
        na  += sa * sa;
        nb  += sb * sb;
      }
      rho_seq[static_cast<size_t>(t)] = static_cast<float>(dot / std::sqrt(na * nb));
    }
    const auto cut_rho = glimmer_qsa4m::detect_ir_boundary_cuts_from_rho(
        rho_seq.data(), n_l1, cut_cfg);
    TEST_CHECK(cut_rho.cut_l1_blks == cut_on.cut_l1_blks);
  }
}

// =============================================================================
// Test 9: Band 6 Exact Greedy Argmax Margin Certificate Gate in Glimmer Tier B
// =============================================================================
void test_glimmer_tierb_argmax_margin_cert() {
  using namespace glimmer_hyperlmhead;

  // 9a. Default-OFF + Dual-Port :8085 Lossless Firewall + Range Clamping
  unsetenv("STRATA_HYPERLMHEAD_ARGMAX_CERT");
  unsetenv("STRATA_HYPERLMHEAD_PERT_RADIUS");
  {
    const auto def = TierBTreeGuardConfig::defaults();
    TEST_CHECK(!def.argmax_cert_enabled);
    TEST_CHECK(std::fabs(def.argmax_pert_radius - 0.0f) < 1e-6f);

    const auto env_def = TierBTreeGuardConfig::from_env(/*allow_lossy_8086=*/true);
    TEST_CHECK(!env_def.argmax_cert_enabled);
    TEST_CHECK(std::fabs(env_def.argmax_pert_radius - 0.0f) < 1e-6f);
  }
  setenv("STRATA_HYPERLMHEAD_ARGMAX_CERT", "1", 1);
  setenv("STRATA_HYPERLMHEAD_PERT_RADIUS", "0.15", 1);
  {
    // :8085 Lossless MUST remain strictly OFF even when env vars are set!
    const auto cfg_8085 = TierBTreeGuardConfig::from_env(/*allow_lossy_8086=*/false);
    TEST_CHECK(!cfg_8085.argmax_cert_enabled);
    TEST_CHECK(std::fabs(cfg_8085.argmax_pert_radius - 0.0f) < 1e-6f);

    // :8086 Superluminal parses cleanly
    const auto cfg_8086 = TierBTreeGuardConfig::from_env(/*allow_lossy_8086=*/true);
    TEST_CHECK(cfg_8086.argmax_cert_enabled);
    TEST_CHECK(std::fabs(cfg_8086.argmax_pert_radius - 0.15f) < 1e-6f);
  }
  setenv("STRATA_HYPERLMHEAD_PERT_RADIUS", "50.0", 1);
  TEST_CHECK(std::fabs(TierBTreeGuardConfig::from_env(true).argmax_pert_radius - 10.0f) < 1e-6f);
  setenv("STRATA_HYPERLMHEAD_PERT_RADIUS", "-5.0", 1);
  TEST_CHECK(std::fabs(TierBTreeGuardConfig::from_env(true).argmax_pert_radius - 0.0f) < 1e-6f);
  unsetenv("STRATA_HYPERLMHEAD_ARGMAX_CERT");
  unsetenv("STRATA_HYPERLMHEAD_PERT_RADIUS");

  // 9b. Direct exact argmax certificate math (shortlist + complement + support + fail-closed)
  const float comp_logits[3]  = {9.65f, 9.20f, 8.50f};
  const float w_diff_norms[3] = {1.50f, 2.00f, 3.00f};
  // z_k=10.0, pert_radius=0.10:
  //   shortlist: max(-0.35+0.15, -0.80+0.20, -1.50+0.30) = -0.20 < 0
  //   complement: (9.20 + 0.10*2.0) - (10.0 - 0.10*1.5) = 9.40 - 9.85 = -0.45 < 0
  const auto c_ok = certify_shortlist_argmax_exact(
      10.0f, comp_logits, 3, w_diff_norms, 0.10f,
      /*has_comp_bound=*/true, /*z_comp_upper=*/9.20f, /*max_comp_w_norm=*/2.0f, /*w_k_norm=*/1.5f);
  TEST_CHECK(c_ok.certified);
  TEST_CHECK(c_ok.has_comp_bound);
  TEST_CHECK(std::fabs(c_ok.cert_margin - (-0.20f)) < 1e-5f);
  TEST_CHECK(std::fabs(c_ok.comp_margin - (-0.45f)) < 1e-5f);

  // Shortlist-only cert (`has_comp_bound=false`) explicitly sets has_comp_bound == false
  const auto c_short_only = certify_shortlist_argmax_exact(
      10.0f, comp_logits, 3, w_diff_norms, 0.10f, /*has_comp_bound=*/false);
  TEST_CHECK(c_short_only.certified);
  TEST_CHECK(!c_short_only.has_comp_bound);

  // Fails when shortlist margin flips positive under larger pert_radius
  const auto c_bad_short = certify_shortlist_argmax_exact(
      10.0f, comp_logits, 3, w_diff_norms, 0.30f, true, 8.0f, 1.0f, 1.0f);
  TEST_CHECK(!c_bad_short.certified);
  TEST_CHECK(c_bad_short.cert_margin > 0.0f);

  // Fails when complement upper bound exceeds perturbed winner lower bound
  const auto c_bad_comp = certify_shortlist_argmax_exact(
      10.0f, comp_logits, 3, w_diff_norms, 0.10f, true, 9.70f, 2.0f, 1.5f);
  TEST_CHECK(!c_bad_comp.certified);
  TEST_CHECK(c_bad_comp.comp_margin > 0.0f);

  // Exact zero tie (dyadic binary32: 9.75 - 10.0 + 0.125 * 2.0 == 0.0) -> MUST NOT certify!
  const float tie_logit[1] = {9.75f};
  const float tie_norm[1]  = {2.00f};
  const auto c_tie = certify_shortlist_argmax_exact(10.0f, tie_logit, 1, tie_norm, 0.125f);
  TEST_CHECK(!c_tie.certified);
  TEST_CHECK(std::fabs(c_tie.cert_margin) < 1e-7f);

  // Directional support form + NaN/Inf fail-closed checks
  const float sig[2]  = {-0.45f, -0.80f};
  const float beta[2] = { 0.10f,  0.20f};
  const auto s_ok = certify_shortlist_argmax_exact_support(
      sig, beta, 2, true, 10.0f, 9.20f, 0.10f, 2.0f, 1.5f);
  TEST_CHECK(s_ok.certified);
  TEST_CHECK(std::fabs(s_ok.cert_margin - (-0.35f)) < 1e-5f);

  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float bad_comp[1] = {qnan};
  const float neg_norm[1] = {-0.5f};
  TEST_CHECK(!certify_shortlist_argmax_exact(qnan, comp_logits, 3, w_diff_norms, 0.10f).certified);
  TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, bad_comp, 1, w_diff_norms, 0.10f).certified);
  TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, comp_logits, 1, neg_norm, 0.10f).certified);
  TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, comp_logits, 3, nullptr, 0.10f).certified);
  TEST_CHECK(!certify_shortlist_argmax_exact_support(bad_comp, nullptr, 1).certified);

  // 9c. Tier B Ancestral Tree-Walk Guard wiring (default OFF parity, cert pass, OOV/NaN fail-closed)
  constexpr int32_t M = 6;
  const int32_t t_tok[M] = {100, 101, 102, 103, 501, 502};
  const int32_t t_par[M] = { -1,   0,   1,   2,   1,   1};
  // Accepted spine 0 -> 1 -> 2 -> 3 (bonus stop at 3); siblings 4 & 5 off-path
  int32_t short_am[M]  = {101, 102, 103, 999, 888, 777};
  float   short_m1[M]  = {10.0f, 10.0f, 10.0f, 12.0f, 10.0f, 10.0f};
  float   short_m2[M]  = { 9.75f, 9.80f, 6.0f,  8.0f,  9.85f, 9.85f};  // rows 0 & 1 have tight margin < 0.50!
  float   short_lse[M] = {13.0f, 12.8f, 10.1f, 12.1f, 13.0f, 13.0f};   // rows 0 & 1 also have low p1 < 0.15!
  uint8_t child_oov[M] = {0u, 0u, 0u, 0u, 0u, 0u};
  float   cert_m[M]    = {c_ok.cert_margin, s_ok.cert_margin, -2.0f, -2.0f, c_ok.cert_margin, 0.25f};

  TierBTreeGuardConfig cfg_off = TierBTreeGuardConfig::defaults();
  cfg_off.margin_thresh       = 0.50f;
  cfg_off.min_p1_active       = 0.15f;
  cfg_off.max_compacted_fb    = 2;
  cfg_off.argmax_cert_enabled = false;
  cfg_off.argmax_pert_radius  = 0.10f;

  TierBTreeGuardConfig cfg_on = cfg_off;
  cfg_on.argmax_cert_enabled  = true;

  // Default OFF: exact 0-bit parity with baseline (ignores cert_m -> rows 0 & 1 fall back!)
  const auto g_off = tierb_ancestral_tree_walk_guard(
      M, t_tok, t_par, short_am, short_m1, short_m2, short_lse, child_oov, cfg_off, cert_m);
  TEST_CHECK(g_off.path_len == 4);
  TEST_CHECK(g_off.fb_count == 2);
  TEST_CHECK(g_off.fb_rows[0] == 0 && g_off.fb_rows[1] == 1);

  // Cert ON: rows 0 & 1 carry negative cert_m -> skip heuristic margin/p1 fallback -> fb_count == 0!
  const auto g_on = tierb_ancestral_tree_walk_guard(
      M, t_tok, t_par, short_am, short_m1, short_m2, short_lse, child_oov, cfg_on, cert_m);
  TEST_CHECK(g_on.path_len == 4);
  TEST_CHECK(g_on.fb_count == 0);
  TEST_CHECK(!g_on.need_full_fallback);

  // OOV child STILL fails closed even when cert_m is strictly negative!
  {
    uint8_t oov_row1[M] = {0u, 1u, 0u, 0u, 0u, 0u};
    const auto g_oov = tierb_ancestral_tree_walk_guard(
        M, t_tok, t_par, short_am, short_m1, short_m2, short_lse, oov_row1, cfg_on, cert_m);
    TEST_CHECK(g_oov.fb_count == 1 && g_oov.fb_rows[0] == 1);
  }

  // Non-finite inputs (NaN cert_m, NaN lse, NaN max2, NaN max1) STILL fail closed!
  {
    float cert_nan[M] = {c_ok.cert_margin, qnan, -2.0f, -2.0f, c_ok.cert_margin, 0.25f};
    const auto g_cnan = tierb_ancestral_tree_walk_guard(
        M, t_tok, t_par, short_am, short_m1, short_m2, short_lse, child_oov, cfg_on, cert_nan);
    TEST_CHECK(g_cnan.fb_count == 1 && g_cnan.fb_rows[0] == 1);

    float lse_nan[M] = {13.0f, qnan, 10.1f, 12.1f, 13.0f, 13.0f};
    const auto g_lnan = tierb_ancestral_tree_walk_guard(
        M, t_tok, t_par, short_am, short_m1, short_m2, lse_nan, child_oov, cfg_on, cert_m);
    TEST_CHECK(g_lnan.fb_count == 1 && g_lnan.fb_rows[0] == 1);

    float m2_nan[M] = {9.75f, qnan, 6.0f, 8.0f, 9.85f, 9.85f};
    const auto g_m2nan = tierb_ancestral_tree_walk_guard(
        M, t_tok, t_par, short_am, short_m1, m2_nan, short_lse, child_oov, cfg_on, cert_m);
    TEST_CHECK(g_m2nan.fb_count == 1 && g_m2nan.fb_rows[0] == 1);

    float m1_nan[M] = {qnan, 10.0f, 10.0f, 12.0f, 10.0f, 10.0f};
    const auto g_m1nan = tierb_ancestral_tree_walk_guard(
        M, t_tok, t_par, short_am, m1_nan, short_m2, short_lse, child_oov, cfg_on, cert_m);
    TEST_CHECK(g_m1nan.fb_count == 1 && g_m1nan.fb_rows[0] == 0);
  }

  // Post-rescore ancestral verification with Band 6 cert:
  //   - Switching row 1 onto sibling 4 (tight margin/p1, cert_m < 0): NO escalation with cert ON,
  //     DOES escalate with cert OFF!
  //   - Switching row 1 onto sibling 5 (cert_m = +0.25 >= 0): MUST escalate even with cert ON!
  {
    int32_t post_am_sib4[M] = {101, 501, 103, 999, 888, 777};
    int32_t post_am_sib5[M] = {101, 502, 103, 999, 888, 777};
    TEST_CHECK( tierb_post_rescore_needs_full_fallback(
        M, t_tok, t_par, post_am_sib4, short_m1, short_m2, short_lse, 0ULL, g_on.certified_mask, cfg_off, cert_m));
    TEST_CHECK(!tierb_post_rescore_needs_full_fallback(
        M, t_tok, t_par, post_am_sib4, short_m1, short_m2, short_lse, 0ULL, g_on.certified_mask, cfg_on,  cert_m));
    TEST_CHECK( tierb_post_rescore_needs_full_fallback(
        M, t_tok, t_par, post_am_sib5, short_m1, short_m2, short_lse, 0ULL, g_on.certified_mask, cfg_on,  cert_m));
  }

  // [P0-2 Regression] Failed OR missing Band 6 cert MUST NEVER be overruled by comfortable
  // unperturbed heuristic margins (m1=10.0, m2=9.4 [margin=0.60>=0.50], lse=10.2 [p1=0.819>=0.15])!
  {
    const int32_t p0_tok[1] = {100};
    const int32_t p0_par[1] = {-1};
    const int32_t p0_am[1]  = {999};
    const float   p0_m1[1]  = {10.0f};
    const float   p0_m2[1]  = { 9.4f};  // unperturbed margin 0.60 >= 0.50
    const float   p0_lse[1] = {10.2f};  // unperturbed p1 = exp(-0.2) ~ 0.819 >= 0.15
    const uint8_t p0_oov[1] = {0u};

    // (a) Failed cert_margin = +0.85f -> MUST return uncertain=true / fb_count==1 under cfg_on!
    const float fail_cm[1] = {0.85f};
    TEST_CHECK(!tierb_row_is_uncertain(0, p0_am, p0_m1, p0_m2, p0_lse, 0ULL, cfg_off, fail_cm));
    TEST_CHECK( tierb_row_is_uncertain(0, p0_am, p0_m1, p0_m2, p0_lse, 0ULL, cfg_on,  fail_cm));
    const auto g_fail_cm = tierb_ancestral_tree_walk_guard(
        1, p0_tok, p0_par, p0_am, p0_m1, p0_m2, p0_lse, p0_oov, cfg_on, fail_cm);
    TEST_CHECK(g_fail_cm.fb_count == 1 && g_fail_cm.fb_rows[0] == 0);

    // (b) Complement failure (`z_comp_upper = 12.0 > max1`) -> cert_margin >= 2.0 -> MUST fail closed!
    const auto c_comp_bad = certify_shortlist_argmax_exact(
        10.0f, p0_m2, 1, w_diff_norms, 0.10f,
        /*has_comp_bound=*/true, /*z_comp_upper=*/12.0f, /*max_comp_w_norm=*/1.0f, /*w_k_norm=*/1.0f);
    TEST_CHECK(!c_comp_bad.certified && c_comp_bad.has_comp_bound && c_comp_bad.cert_margin > 0.0f);
    const float comp_fail_cm[1] = {c_comp_bad.cert_margin};
    TEST_CHECK(tierb_row_is_uncertain(0, p0_am, p0_m1, p0_m2, p0_lse, 0ULL, cfg_on, comp_fail_cm));
    const auto g_fail_comp = tierb_ancestral_tree_walk_guard(
        1, p0_tok, p0_par, p0_am, p0_m1, p0_m2, p0_lse, p0_oov, cfg_on, comp_fail_cm);
    TEST_CHECK(g_fail_comp.fb_count == 1 && g_fail_comp.fb_rows[0] == 0);

    // (c) Missing cert buffer (`row_argmax_cert_margin_opt == nullptr`) under cfg_on -> MUST fail closed!
    TEST_CHECK(tierb_row_is_uncertain(0, p0_am, p0_m1, p0_m2, p0_lse, 0ULL, cfg_on, nullptr));
    const auto g_null_cm = tierb_ancestral_tree_walk_guard(
        1, p0_tok, p0_par, p0_am, p0_m1, p0_m2, p0_lse, p0_oov, cfg_on, nullptr);
    TEST_CHECK(g_null_cm.fb_count == 1 && g_null_cm.fb_rows[0] == 0);

    // (d) Post-rescore escalation onto a newly-accepted row with heuristic-OK logits + failed cert -> MUST escalate!
    const int32_t pr_tok[2] = {100, 200};
    const int32_t pr_par[2] = {-1, 0};
    const int32_t pr_am[2]  = {200, 999};
    const float   pr_m1[2]  = {12.0f, 10.0f};
    const float   pr_m2[2]  = { 8.0f,  9.4f};
    const float   pr_lse[2] = {12.1f, 10.2f};
    const float   pr_cm[2]  = {-2.0f,  0.85f};
    const uint64_t pre_cert_row0_only = 1ULL;
    TEST_CHECK(!tierb_post_rescore_needs_full_fallback(
        2, pr_tok, pr_par, pr_am, pr_m1, pr_m2, pr_lse, 0ULL, pre_cert_row0_only, cfg_off, pr_cm));
    TEST_CHECK( tierb_post_rescore_needs_full_fallback(
        2, pr_tok, pr_par, pr_am, pr_m1, pr_m2, pr_lse, 0ULL, pre_cert_row0_only, cfg_on,  pr_cm));
    TEST_CHECK( tierb_post_rescore_needs_full_fallback(
        2, pr_tok, pr_par, pr_am, pr_m1, pr_m2, pr_lse, 0ULL, pre_cert_row0_only, cfg_on,  nullptr));
  }
}

void test_hyperflash_default_hops_sm_policy() {
  using namespace glimmer_hf_policy;
  // <=64 SMs (e.g. 48-SM DGX Spark GB10): default to 1 hop when unset to avoid 2-hop graph overhead
  TEST_CHECK(resolve_default_hyperflash_max_hops(48, 1, 0) == 1);
  TEST_CHECK(resolve_default_hyperflash_max_hops(64, 1, 0) == 1);
  // >64 SMs (RTX 3090 82 SMs, RTX 4090 128 SMs, RTX 5090 170 SMs): preserve 2-hop default
  TEST_CHECK(resolve_default_hyperflash_max_hops(65, 1, 0) == 2);
  TEST_CHECK(resolve_default_hyperflash_max_hops(82, 1, 0) == 2);
  TEST_CHECK(resolve_default_hyperflash_max_hops(128, 1, 0) == 2);
  TEST_CHECK(resolve_default_hyperflash_max_hops(170, 1, 0) == 2);
  // Explicit GLIMMER_HYPERFLASH_MAX_HOPS=1..4 always wins when cascade_df2 is enabled
  TEST_CHECK(resolve_default_hyperflash_max_hops(48, 1, 2) == 2);
  TEST_CHECK(resolve_default_hyperflash_max_hops(48, 1, 4) == 4);
  TEST_CHECK(resolve_default_hyperflash_max_hops(170, 1, 1) == 1);
  TEST_CHECK(resolve_default_hyperflash_max_hops(170, 1, 3) == 3);
  // cascade_df2=0 ALWAYS clamps max_hops to 1 regardless of SM count or env override
  TEST_CHECK(resolve_default_hyperflash_max_hops(170, 0, 0) == 1);
  TEST_CHECK(resolve_default_hyperflash_max_hops(170, 0, 4) == 1);
  TEST_CHECK(resolve_default_hyperflash_max_hops(48, 0, 2) == 1);
}

}  // namespace

int main() {
  test_wave9_and_hyperflash_policy();
  test_shared_sam_sentinel_and_capacity();
  test_warppda_m64_bounds();
  test_hyperlmhead_tier_a_zero_mat_ze();
  test_hyperlmhead_tier_b_ancestral_guard();
  test_hyperprefill_multiq32_and_qsa4m();
  test_second_pass_audit_hardening();
  test_qsa4m_ir_coherence_and_pr_topk();
  test_glimmer_tierb_argmax_margin_cert();
  test_hyperflash_default_hops_sm_policy();

  std::printf("[test_glimmer_hyper_suite] checks=%d failed=%d\n", g_tests_run, g_tests_failed);
  return (g_tests_failed == 0) ? 0 : 1;
}
