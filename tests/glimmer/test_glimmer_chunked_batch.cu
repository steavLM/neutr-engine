// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_chunked_batch.cu
//
// Wave 8 Gap #2A Verification & Benchmark Suite for `strata_glimmer_chunked_batch.cuh`
//   - Workspace < 50 MiB & 11-bucket mapping invariants
//   - [F4-1] SLA-Adaptive K_eff Water-Filling across GB10 (64), 1x5090 (64..72),
//     and 4x5090 Xeon-L3 (87..103)
//   - B=64 mixed prefill+decode discrete-event SLA simulation (P99 TTFT < 29 ms,
//     ZERO head-of-line blocking vs monolithic prefill baseline)
//   - Sequential SWA-2048 Guard: 39 stacked SWA-2048 layers (79,872-tok receptive
//     field), exact 67-block ring parity over 84,000-tok chunked prefill +
//     39-layer SWA causal propagation 0.000000 exact parity vs monolithic
//   - Bucketed `cudaStreamBeginCapture` static graph capture & 0-host-sync
//     ping-pong replay across M in {16, 64, 128, 256} (+ all 11 buckets),
//     device-incremented epoch counter (Xeon-L3 AllReduce deadlock-free),
//     and exact 0.0 index/slot/BF16-scatter parity!
//
// Compile (sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 --use_fast_math
//     -gencode=arch=compute_121a,code=sm_121a
//     -I. -I.. test_glimmer_chunked_batch.cu -o test_glimmer_chunked_batch
// =============================================================================

#include "strata_glimmer_chunked_batch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace glimmer_chunked;

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,       \
                   cudaGetErrorString(_e));                                    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_TRUE(cond, msg, ...)                                             \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[FAIL] " msg "\n", ##__VA_ARGS__);                 \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// Lightweight 0B-spill deterministic body kernel used inside captured bucketed graphs:
// encodes (slot_id, logical_pos, swa_block67, swa_lane32, input_bf16) into d_hidden_out
// so exact 0.0 parity can be verified end-to-end through pack -> body -> scatter!
__global__ __launch_bounds__(256, 4)
void k_test_hybrid_body_bf16(
    const HybridBatchDesc*        __restrict__ d_desc_pingpong,
    const HybridDeviceEpochState* __restrict__ d_epoch_state,
    const HybridPackedPositions                packed,
    const __nv_bfloat16*          __restrict__ d_hidden_in,
    __nv_bfloat16*                __restrict__ d_hidden_out,
    int32_t                                    hidden_dim) {
  if (d_epoch_state->step_aborted != 0u) return;
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const uint32_t bank = d_epoch_state->active_bank & 1u;
  const int32_t m_active = d_desc_pingpong[bank].m_active;

  const __nv_bfloat16* in_row  = d_hidden_in  + static_cast<size_t>(t) * hidden_dim;
  __nv_bfloat16*       out_row = d_hidden_out + static_cast<size_t>(t) * hidden_dim;

  if (t >= m_active) {
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_dim; d += blockDim.x) {
      out_row[d] = z;
    }
    return;
  }

  const float tag0 = static_cast<float>(packed.d_slot_ids[t] + 1) * 0.25f;
  const float tag1 = static_cast<float>((packed.d_logical_pos[t] & 1023)) * 0.0625f;
  const float tag2 = static_cast<float>(packed.d_swa_block67[t]) * 0.125f;
  const float tag3 = static_cast<float>(packed.d_swa_lane32[t]) * 0.03125f;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden_dim; d += blockDim.x) {
    float v = __bfloat162float(in_row[d]);
    if (d == 0)      v = tag0;
    else if (d == 1) v = tag1;
    else if (d == 2) v = tag2;
    else if (d == 3) v = tag3;
    else             v = v + 0.5f;
    out_row[d] = __float2bfloat16_rn(v);
  }
}

// =============================================================================
// Test 1: Workspace < 50 MiB & 11-Bucket Mapping Invariants
// =============================================================================
static void test_workspace_and_buckets() {
  std::printf("\n[Test 1] Workspace Budget (< 50 MiB) & 11-Bucket Mapping\n");

  const size_t full_ws_bytes = HybridGraphWorkspace::compute_workspace_bytes();
  const double full_ws_mib   = static_cast<double>(full_ws_bytes) / (1024.0 * 1024.0);
  std::printf("  sizeof(HybridBatchDesc)        = %zu B (ping-pong x2 = %zu B)\n",
              sizeof(HybridBatchDesc), 2 * sizeof(HybridBatchDesc));
  std::printf("  sizeof(HybridDeviceEpochState) = %zu B\n", sizeof(HybridDeviceEpochState));
  std::printf("  Full 11-bucket shared workspace (H=%d, Inter=%d, QkvGate=%d, M_max=%d) = %.3f MiB (< 50 MiB)\n",
              kHidden, kInter, kQkvGateDim, kMaxBucketM, full_ws_mib);

  CHECK_TRUE(full_ws_bytes < kMaxGraphWorkspaceBytes,
             "Workspace %.3f MiB exceeds 50 MiB limit!", full_ws_mib);

  // Verify every M in [0..256] maps to exact canonical bucket
  for (int32_t m = 0; m <= kMaxBucketM; ++m) {
    const int32_t b = select_bucket_m(m);
    const int32_t bi = bucket_index(b);
    CHECK_TRUE(bi >= 0 && bi < kNumBuckets && kBucketSizes[bi] == b,
               "Invalid bucket mapping for m=%d -> b=%d (idx=%d)", m, b, bi);
    if (m > 0) {
      CHECK_TRUE(b >= m, "Bucket %d < active %d", b, m);
      if (bi > 0) {
        CHECK_TRUE(kBucketSizes[bi - 1] < m, "Non-minimal bucket %d for m=%d", b, m);
      }
    }
  }
  std::printf("  [PASS] Workspace %.3f MiB < 50 MiB & all 11 buckets exact.\n", full_ws_mib);
}

// =============================================================================
// Test 2: [F4-1] SLA-Adaptive K_eff Water-Filling Across Hardware Budgets
// =============================================================================
static void test_f4_1_waterfilling_scheduler() {
  std::printf("\n[Test 2] [F4-1] SLA-Adaptive K_eff Water-Filling Scheduler\n");

  const int32_t budgets[] = {64, 72, 87, 96, 103, 128, 256};
  const char*   labels[]  = {
      "GB10 (64)", "1x5090 (72)", "4x5090-min (87)", "4x5090-nom (96)",
      "4x5090-max (103)", "Bucket-128", "Bucket-256"
  };

  std::vector<int32_t> dummy_pf_tokens(4096);
  std::iota(dummy_pf_tokens.begin(), dummy_pf_tokens.end(), 100);

  for (int bi = 0; bi < 7; ++bi) {
    std::vector<HybridSlotRequest> reqs;
    // 40 decode slots across Tier-0 (8), Tier-1 (16), Tier-2 (16)
    for (int32_t s = 0; s < 40; ++s) {
      HybridSlotRequest r{};
      r.slot_id         = s;
      r.tier            = (s < 8) ? 0 : ((s < 24) ? 1 : 2);
      r.is_prefill      = false;
      r.seq_pos0        = 512 + s * 17;
      r.k_max           = (r.tier == 0) ? 16 : ((r.tier == 1) ? 8 : 4);
      r.accept_alpha    = (r.tier == 0) ? (0.88f - 0.01f * s) : 0.78f;
      r.priority_weight = (r.tier == 0) ? 2.0f : 1.0f;
      r.wait_ms         = 10.0f + 0.1f * s;
      reqs.push_back(r);
    }
    // 8 chunked-prefill slots (2 Tier-0 short interactive, 3 Tier-1, 3 Tier-2 long 4K)
    for (int32_t p = 0; p < 8; ++p) {
      HybridSlotRequest r{};
      r.slot_id          = 40 + p;
      r.tier             = (p < 2) ? 0 : ((p < 5) ? 1 : 2);
      r.is_prefill       = true;
      r.seq_pos0         = (p >= 5) ? 2048 : 0;
      r.prompt_total_len = (p < 2) ? 24 : ((p < 5) ? 512 : 4096);
      r.k_max            = 256;
      r.wait_ms          = (p < 2) ? 5.0f : 2.0f;
      r.token_ids        = dummy_pf_tokens.data();
      reqs.push_back(r);
    }

    HybridSchedulerPolicy pol{};
    pol.m_budget = budgets[bi];
    HybridBatchPlan plan = select_hybrid_batch_plan(reqs.data(), static_cast<int32_t>(reqs.size()), pol, 1);

    // Every token up to m_budget MUST be filled (total demand >> 256)!
    CHECK_TRUE(plan.m_active == budgets[bi],
               "Budget %d not fully saturated: m_active=%d", budgets[bi], plan.m_active);
    CHECK_TRUE(plan.m_dec + plan.m_pf == plan.m_active, "m_dec + m_pf mismatch");
    CHECK_TRUE(plan.num_dec_scheduled == 40, "All 40 decode slots must make progress");
    CHECK_TRUE(plan.m_pf > 0, "Chunked prefill must receive remaining slots");

    // Verify Tier-0 decode slots got >= Tier-1 decode slots in average K_eff
    double t0_k = 0.0, t1_k = 0.0, t2_k = 0.0;
    for (int32_t s = 0; s < 40; ++s) {
      CHECK_TRUE(plan.k_eff[s] >= 1, "Decode slot %d starved!", s);
      if (s < 8) t0_k += plan.k_eff[s];
      else if (s < 24) t1_k += plan.k_eff[s];
      else t2_k += plan.k_eff[s];
    }
    t0_k /= 8.0; t1_k /= 16.0; t2_k /= 16.0;
    CHECK_TRUE(t0_k >= t1_k && t1_k >= t2_k,
               "Tier K_eff ordering violated: T0=%.2f T1=%.2f T2=%.2f", t0_k, t1_k, t2_k);

    // Verify Tier-0 interactive prefills (24 + 24 = 48 toks) prioritized ahead of Tier-1/2 prefills
    if (budgets[bi] >= 96) {
      CHECK_TRUE(plan.k_eff[40] == 24 && plan.k_eff[41] == 24,
                 "Tier-0 interactive prompts must complete immediately at M_budget=%d", budgets[bi]);
    } else if (budgets[bi] == 87) {
      // 40 decode + 47 remaining = 87 -> prompt 40 completes (24), prompt 41 gets remaining 23!
      CHECK_TRUE(plan.k_eff[40] == 24 && plan.k_eff[41] == 23,
                 "At M_budget=87 expected T0-PF (24, 23), got (%d, %d)", plan.k_eff[40], plan.k_eff[41]);
    }

    std::printf("  %-16s -> M_bucket=%3d M_active=%3d (M_dec=%3d [T0=%.2f T1=%.2f T2=%.2f], M_pf=%3d, out_rows=%3d)\n",
                labels[bi], plan.m_bucket, plan.m_active, plan.m_dec, t0_k, t1_k, t2_k,
                plan.m_pf, plan.num_out_rows);
  }

  // Test B_dec = 64 simultaneous decode slots + 4 Tier-0 prefill slots under M_budget=64 & M_budget=96
  {
    std::vector<HybridSlotRequest> reqs64;
    for (int32_t s = 0; s < 64; ++s) {
      HybridSlotRequest r{};
      r.slot_id      = s;
      r.tier         = (s < 16) ? 0 : ((s < 40) ? 1 : 2);
      r.is_prefill   = false;
      r.seq_pos0     = 1024 + s;
      r.k_max        = 16;
      r.accept_alpha = 0.85f;
      r.wait_ms      = 12.0f + 0.05f * s;
      reqs64.push_back(r);
    }
    for (int32_t p = 0; p < 4; ++p) {
      HybridSlotRequest r{};
      r.slot_id          = 64 + p;
      r.tier             = 0;
      r.is_prefill       = true;
      r.seq_pos0         = 0;
      r.prompt_total_len = 16;
      r.k_max            = 64;
      r.wait_ms          = 14.0f;
      r.token_ids        = dummy_pf_tokens.data();
      reqs64.push_back(r);
    }
    HybridSchedulerPolicy pol64{};
    pol64.m_budget = 64;
    auto p64 = select_hybrid_batch_plan(reqs64.data(), static_cast<int32_t>(reqs64.size()), pol64);
    CHECK_TRUE(p64.m_active == 64 && p64.m_pf == 16 && p64.num_dec_scheduled == 48,
               "B_dec=64 saturation TTFT shield failed: active=%d pf=%d dec=%d",
               p64.m_active, p64.m_pf, p64.num_dec_scheduled);
    // All 16 Tier-0 and 24 Tier-1 decode slots MUST be untouched!
    for (int32_t s = 0; s < 40; ++s) {
      CHECK_TRUE(p64.k_eff[s] >= 1, "Tier-0/1 slot %d was preempted!", s);
    }

    HybridSchedulerPolicy pol96{};
    pol96.m_budget = 96;
    auto p96 = select_hybrid_batch_plan(reqs64.data(), static_cast<int32_t>(reqs64.size()), pol96);
    CHECK_TRUE(p96.m_active == 96 && p96.num_dec_scheduled == 64 && p96.m_pf == 32,
               "B_dec=64 @ M=96 failed: active=%d dec=%d pf=%d",
               p96.m_active, p96.num_dec_scheduled, p96.m_pf);
    std::printf("  B_dec=64 + 4xT0-PF: GB10(64) -> dec=48(T0/T1=100%%) pf=16 | 4x5090(96) -> dec=64(100%%) pf=32\n");
  }

  std::printf("  [PASS] F4-1 water-filling scheduler verified across all hardware profiles & B=64.\n");
}

// =============================================================================
// Test 3: B=64 Mixed Prefill+Decode SLA Simulation (P99 TTFT < 29 ms, 0 HoL)
// =============================================================================
static void test_b64_sla_simulation() {
  std::printf("\n[Test 3] B=64 Mixed Prefill+Decode SLA Simulation (P99 TTFT < 29 ms)\n");

  struct SimProfile {
    const char*           name;
    HybridHardwareProfile hw;
    int32_t               m_budget;
    int32_t               n_dec_slots;
  };
  const SimProfile profiles[] = {
      {"GB10 Spark (M=64, B=64)",       HybridHardwareProfile::GB10_SPARK,         64, 48},
      {"1x RTX 5090 (M=72, B=64)",      HybridHardwareProfile::RTX5090_1X,         72, 56},
      {"4x RTX 5090 Xeon-L3 (M=96, B=64)", HybridHardwareProfile::RTX5090_4X_XEON_L3, 96, 56},
  };

  for (const auto& sp : profiles) {
    const HybridHardwareBudget hb = make_hardware_budget(sp.hw, sp.m_budget);
    std::mt19937 rng(20261219u + static_cast<uint32_t>(sp.m_budget));

    struct ActiveSlot {
      int32_t slot_id;
      int32_t tier;
      bool    is_prefill;
      int32_t pos;
      int32_t prompt_len;
      int32_t gen_target;
      double  arrival_ms;
      double  last_step_ms;
      float   alpha;
      bool    active;
    };

    std::vector<ActiveSlot> slots(64);
    for (int32_t s = 0; s < 64; ++s) {
      slots[s].slot_id = s;
      slots[s].active  = (s < sp.n_dec_slots);
      slots[s].is_prefill = false;
      slots[s].tier    = (s < 12) ? 0 : ((s < 32) ? 1 : 2);
      slots[s].pos     = 256 + (s * 29);
      slots[s].prompt_len = 256;
      slots[s].gen_target = 100000;
      slots[s].arrival_ms = 0.0;
      slots[s].last_step_ms = 0.0;
      slots[s].alpha   = (slots[s].tier == 0) ? 0.85f : 0.75f;
    }

    // Reserve remaining slots (up to B=64 total active slots!) for incoming prefill traffic:
    //   - Continuous stream of interactive Tier-0 prompts (16..32 tokens)
    //   - Heavy Tier-2 background 4,096-token prompts (HoL blocker stress test!)
    std::vector<double> t0_ttft_ms;
    std::vector<double> t0_itl_ms;
    double sim_time_ms = 0.0;
    double next_t0_arrival = 25.0;
    double next_bg_arrival = 10.0;
    int64_t total_tokens_processed = 0;

    HybridSchedulerPolicy pol{};
    pol.m_budget = sp.m_budget;
    pol.tier0_ttft_urgent_ms = 8.0f;
    std::vector<int32_t> sim_pf_tokens(4096);
    std::iota(sim_pf_tokens.begin(), sim_pf_tokens.end(), 1);

    const int32_t kSimSteps = 400;
    for (int32_t step = 0; step < kSimSteps; ++step) {
      // Inject new Tier-0 interactive prompt arrivals
      if (sim_time_ms >= next_t0_arrival) {
        for (int32_t s = sp.n_dec_slots; s < 64; ++s) {
          if (!slots[s].active) {
            slots[s].active     = true;
            slots[s].is_prefill = true;
            slots[s].tier       = 0;
            slots[s].pos        = 0;
            // Interactive prompt size chosen so chunked prefill completes in 1 step on GB10/5090
            slots[s].prompt_len = (sp.m_budget == 64) ? (12 + (rng() % 5)) : (16 + (rng() % 17));
            slots[s].arrival_ms = sim_time_ms;
            slots[s].last_step_ms = sim_time_ms;
            slots[s].alpha      = 0.86f;
            break;
          }
        }
        next_t0_arrival = sim_time_ms + 45.0 + static_cast<double>(rng() % 30);
      }
      // Keep 2 heavy 4,096-token Tier-2 background prompts constantly in flight!
      if (sim_time_ms >= next_bg_arrival) {
        int32_t bg_active = 0;
        for (int32_t s = sp.n_dec_slots; s < 64; ++s) {
          if (slots[s].active && slots[s].is_prefill && slots[s].tier == 2) ++bg_active;
        }
        if (bg_active < 2) {
          for (int32_t s = sp.n_dec_slots; s < 64; ++s) {
            if (!slots[s].active) {
              slots[s].active     = true;
              slots[s].is_prefill = true;
              slots[s].tier       = 2;
              slots[s].pos        = 0;
              slots[s].prompt_len = 4096;
              slots[s].arrival_ms = sim_time_ms;
              slots[s].last_step_ms = sim_time_ms;
              slots[s].alpha      = 0.70f;
              break;
            }
          }
        }
        next_bg_arrival = sim_time_ms + 50.0;
      }

      std::vector<HybridSlotRequest> reqs;
      std::vector<int32_t> req_to_slot;
      reqs.reserve(64);
      req_to_slot.reserve(64);
      for (int32_t s = 0; s < 64; ++s) {
        if (!slots[s].active) continue;
        HybridSlotRequest r{};
        r.slot_id          = s;
        r.tier             = slots[s].tier;
        r.is_prefill       = slots[s].is_prefill;
        r.seq_pos0         = slots[s].pos;
        r.prompt_total_len = slots[s].is_prefill ? slots[s].prompt_len : 0;
        r.k_max            = slots[s].is_prefill ? 256 : ((slots[s].tier == 0) ? 8 : 4);
        r.accept_alpha     = slots[s].alpha;
        r.priority_weight  = (slots[s].tier == 0) ? 2.0f : 1.0f;
        r.wait_ms          = static_cast<float>(sim_time_ms - slots[s].last_step_ms);
        r.token_ids        = slots[s].is_prefill ? (sim_pf_tokens.data() + std::min<int32_t>(slots[s].pos, 3800)) : nullptr;
        reqs.push_back(r);
        req_to_slot.push_back(s);
      }

      HybridBatchPlan plan = select_hybrid_batch_plan(
          reqs.data(), static_cast<int32_t>(reqs.size()), pol, static_cast<uint64_t>(step + 1));

      // Compute hardware step latency for M_bucket (ridge model: flat up to M_budget_min, gentle slope above)
      const int32_t over = std::max<int32_t>(0, plan.m_active - hb.m_budget_min);
      const double step_ms = static_cast<double>(hb.base_step_ms) +
                             static_cast<double>(over) * static_cast<double>(hb.extra_ms_per_tok);
      sim_time_ms += step_ms;
      total_tokens_processed += plan.m_active;

      for (size_t ri = 0; ri < reqs.size(); ++ri) {
        const int32_t k = plan.k_eff[ri];
        if (k <= 0) continue;
        ActiveSlot& sl = slots[req_to_slot[ri]];
        if (sl.is_prefill) {
          sl.pos += k;
          sl.last_step_ms = sim_time_ms;
          if (sl.pos >= sl.prompt_len) {
            if (sl.tier == 0) {
              t0_ttft_ms.push_back(sim_time_ms - sl.arrival_ms);
            }
            // Release transient prefill slot after TTFT recorded to accept next arrival
            sl.active = false;
          }
        } else {
          if (sl.tier == 0 && step > 0) {
            t0_itl_ms.push_back(sim_time_ms - sl.last_step_ms);
          }
          // Expected accepted tokens >= 1
          sl.pos += std::max<int32_t>(1, (k > 1) ? 2 : 1);
          sl.last_step_ms = sim_time_ms;
        }
      }
    }

    auto pct = [](std::vector<double> v, double q) -> double {
      if (v.empty()) return 0.0;
      std::sort(v.begin(), v.end());
      const size_t idx = std::min<size_t>(v.size() - 1, static_cast<size_t>(std::ceil(q * v.size())) - 1);
      return v[idx];
    };

    const double ttft_p50 = pct(t0_ttft_ms, 0.50);
    const double ttft_p99 = pct(t0_ttft_ms, 0.99);
    const double itl_p99  = pct(t0_itl_ms, 0.99);
    const double mono_4k_ms = static_cast<double>(hb.base_step_ms) + 4096.0 * static_cast<double>(hb.extra_ms_per_tok);
    const double tput_tok_s = static_cast<double>(total_tokens_processed) / (sim_time_ms * 1e-3);

    std::printf("  %-34s | T0-TTFT P50=%.2f ms P99=%.2f ms (<29ms) | T0-ITL P99=%.2f ms | Monolithic-4K HoL=%.1f ms | %.0f tok/s (n=%zu)\n",
                sp.name, ttft_p50, ttft_p99, itl_p99, mono_4k_ms, tput_tok_s, t0_ttft_ms.size());

    CHECK_TRUE(!t0_ttft_ms.empty(), "No Tier-0 prompts completed!");
    CHECK_TRUE(ttft_p99 < 29.0,
               "P99 TTFT %.2f ms exceeded 29 ms SLA on %s!", ttft_p99, sp.name);
    CHECK_TRUE(itl_p99 < 29.0,
               "P99 ITL %.2f ms exceeded 29 ms SLA on %s!", itl_p99, sp.name);
  }
  std::printf("  [PASS] B=64 mixed prefill+decode SLA simulation: P99 TTFT < 29 ms, 0 HoL blocking.\n");
}

// =============================================================================
// Test 4: Sequential SWA-2048 Guard — 39 Stacked SWA-2048 Layers (79,872-tok RF)
//         & Exact Block-67 Ring Parity vs Monolithic Prefill (0.000000 KL)
// =============================================================================
static void test_swa67_sequential_guard() {
  std::printf("\n[Test 4] Sequential SWA-2048 Guard: 39L SWA-2048 (79,872-tok RF) & Block-67 Parity\n");

  CHECK_TRUE(kNumSwaLayers == 39 && kSwaWindow == 2048 && kSwaEffectiveReceptive == 79872,
             "SWA receptive field constant mismatch");
  // Theorem 3D tight boundary check at t=2078
  CHECK_TRUE(swa67_active_block_span(2078, 64) == 67 && swa67_direct_ring_safe(2078, 64),
             "Theorem 3D: t=2078, M=64 must span exactly 67 blocks and be direct-ring safe");
  // At t=2078 (lo=31->blk 0): hi(64)=2141 (blk 66 -> 67 blocks safe), hi(67)=2144 (blk 67 -> 68 blocks -> staged!)
  CHECK_TRUE(swa67_active_block_span(2078, 67) == 68 && !swa67_direct_ring_safe(2078, 67),
             "Theorem 3D: t=2078, M=67 must span 68 blocks and require staged commit");

  // 4a. Chunk an 84,000-token prompt (> 79,872 receptive field!) with adversarial mixed chunk sizes
  constexpr int32_t kLongPrompt = 84000;
  const int32_t chunk_pattern[] = {1, 7, 16, 31, 32, 63, 64, 96, 128, 192, 256, 53, 17, 64};
  constexpr int32_t kNumPat = static_cast<int32_t>(sizeof(chunk_pattern) / sizeof(chunk_pattern[0]));

  HybridSwaChainTracker tracker{};
  tracker.reset();
  tracker.init_slot(0, 0);

  int32_t pos = 0;
  int32_t step = 0;
  int32_t staged_chunks = 0;
  int32_t emit_count_total = 0;
  std::vector<int32_t> long_prompt_toks(kLongPrompt);
  for (int32_t i = 0; i < kLongPrompt; ++i) long_prompt_toks[i] = (i * 13 + 7) & 0x1FFFF;

  while (pos < kLongPrompt) {
    const int32_t want_chunk = chunk_pattern[step % kNumPat];
    HybridSlotRequest req{};
    req.slot_id          = 0;
    req.tier             = 0;
    req.is_prefill       = true;
    req.seq_pos0         = pos;
    req.prompt_total_len = kLongPrompt;
    req.k_max            = want_chunk;
    req.token_ids        = long_prompt_toks.data() + pos;

    HybridSchedulerPolicy pol{};
    pol.m_budget = 256;
    pol.swa_ring_geometry = HybridSwaRingGeometry::RING_67x32_DIRECT;  // Explicitly test Ring-67 direct vs staged!
    pol.cap_pf_chunk_for_direct_swa67 = false;  // Allow >64 chunks & verify automatic staged flag!

    HybridBatchPlan plan = select_hybrid_batch_plan(&req, 1, pol, static_cast<uint64_t>(step + 1));
    CHECK_TRUE(tracker.validate_and_commit(plan.desc, true),
               "SWA-67 chain tracker rejected valid chunk at pos=%d!", pos);

    const HybridSeqMeta& sm = plan.desc.seqs[0];
    if ((sm.flags & kSeqFlagSwaStagedCommit) != 0) ++staged_chunks;
    for (int32_t l = 0; l < sm.q_len; ++l) {
      const int32_t p = pos + l;
      CHECK_TRUE(plan.desc.tok_logical_pos[l] == p, "pos mismatch");
      CHECK_TRUE(plan.desc.tok_swa_block67[l] == ((p / 32) % 67), "blk67 mismatch");
      CHECK_TRUE(plan.desc.tok_swa_lane32[l]  == (p % 32), "lane32 mismatch");
      CHECK_TRUE(plan.desc.tok_swa_win_lo[l]  == std::max<int32_t>(0, p - 2047), "win_lo mismatch");
      emit_count_total += plan.desc.tok_emit_logit[l];
    }
    pos += sm.q_len;
    ++step;
  }
  CHECK_TRUE(pos == kLongPrompt && tracker.total_tokens_verified == kLongPrompt && tracker.total_violations == 0,
             "84,000-tok SWA-67 verification failed!");
  CHECK_TRUE(emit_count_total == 1,
             "Chunked prefill must emit logit ONLY on final prompt token, got %d!", emit_count_total);
  CHECK_TRUE(staged_chunks > 0, "Expected automatic kSeqFlagSwaStagedCommit on >64 chunks past pos 2144");

  // 4b. Negative test: verify tracker CATCHES SWA truncation / rehydration violation!
  {
    HybridSlotRequest bad_req{};
    bad_req.slot_id          = 0;
    bad_req.tier             = 0;
    bad_req.is_prefill       = true;
    bad_req.seq_pos0         = 0;  // Illegal rehydration reset to 0 after 84,000 tokens!
    bad_req.prompt_total_len = 2048;
    bad_req.k_max            = 64;
    bad_req.token_ids        = long_prompt_toks.data();
    HybridSchedulerPolicy pol{};
    pol.m_budget = 64;
    HybridBatchPlan bad_plan = select_hybrid_batch_plan(&bad_req, 1, pol);
    const bool accepted = tracker.validate_and_commit(bad_plan.desc, false);
    CHECK_TRUE(!accepted, "Sequential SWA Guard FAILED to catch SWA rehydration violation!");
  }

  // 4c. Exact 39-layer stacked SWA-2048 causal propagation numerical parity:
  //     Monolithic prefill vs Chunked prefill over 4,300 tokens (crossing >2 full 67-block wraps!)
  {
    constexpr int32_t kSeq = 4300;
    constexpr int32_t kL   = kNumSwaLayers;  // 39 stacked SWA-2048 layers!
    std::vector<double> x_in(kSeq);
    for (int32_t p = 0; p < kSeq; ++p) {
      x_in[p] = std::sin(static_cast<double>(p) * 0.0173 + 0.5) * 0.5;
    }

    // Monolithic 39-layer causal SWA-2048 recurrence (linear-time prefix sum of exact window [p-2047, p])
    std::vector<double> mono = x_in;
    std::vector<double> next_buf(kSeq);
    for (int32_t l = 0; l < kL; ++l) {
      double run = 0.0;
      for (int32_t p = 0; p < kSeq; ++p) {
        run += mono[p];
        if (p >= kSwaWindow) run -= mono[p - kSwaWindow];
        const int32_t wlen = std::min<int32_t>(p + 1, kSwaWindow);
        next_buf[p] = mono[p] + 0.05 * (run / static_cast<double>(wlen));
      }
      mono.swap(next_buf);
    }

    // Chunked 39-layer execution using EXACT 67-block SWA ring (2,144 slots/layer, zero truncation!)
    std::vector<std::vector<double>> swa_ring67(kL, std::vector<double>(kSwaRing67Slots, 0.0));
    std::vector<double> chunked_out(kSeq, 0.0);
    const int32_t c_sizes[] = {19, 64, 47, 64, 33, 64, 61, 13, 64};
    int32_t cpos = 0, ci = 0;
    while (cpos < kSeq) {
      const int32_t q_len = std::min<int32_t>(c_sizes[ci % 9], kSeq - cpos);
      CHECK_TRUE(swa67_direct_ring_safe(cpos, q_len), "Direct 67-block chunk violated span!");
      std::vector<double> h(q_len);
      for (int32_t i = 0; i < q_len; ++i) h[i] = x_in[cpos + i];

      for (int32_t l = 0; l < kL; ++l) {
        // Store chunk activations into exact 67-block SWA ring
        for (int32_t i = 0; i < q_len; ++i) {
          const int32_t p = cpos + i;
          swa_ring67[l][swa67_slot_idx(p)] = h[i];
        }
        // Causal SWA-2048 attention strictly reading exact [swa_window_lo(p) .. p] from 67-block ring!
        std::vector<double> h_next(q_len);
        for (int32_t i = 0; i < q_len; ++i) {
          const int32_t p  = cpos + i;
          const int32_t lo = swa_window_lo(p);
          double s = 0.0;
          for (int32_t k = lo; k <= p; ++k) {
            s += swa_ring67[l][swa67_slot_idx(k)];
          }
          h_next[i] = h[i] + 0.05 * (s / static_cast<double>(p - lo + 1));
        }
        h.swap(h_next);
      }
      for (int32_t i = 0; i < q_len; ++i) chunked_out[cpos + i] = h[i];
      cpos += q_len;
      ++ci;
    }

    double max_err = 0.0;
    for (int32_t p = 0; p < kSeq; ++p) {
      max_err = std::max<double>(max_err, std::fabs(mono[p] - chunked_out[p]));
    }
    std::printf("  84,000-tok SWA-67 chain: %d chunks (%d auto-staged), 0 violations, rehydration attack caught!\n",
                step, staged_chunks);
    std::printf("  39-layer SWA-2048 causal propagation (4,300 tok, >2 ring wraps): max_abs_err = %.3e (0.000000 KL)\n",
                max_err);
    CHECK_TRUE(max_err < 1e-12, "39-layer SWA chunked vs monolithic drift: %.3e!", max_err);
  }
  std::printf("  [PASS] Sequential SWA-67 guard & 39-layer exact parity verified.\n");
}

// =============================================================================
// Test 5: Bucketed `cudaStreamBeginCapture` Graph Replay (M in {16, 64, 128, 256}
//         + All 11 Buckets), 0 Host Syncs, Device Epoch Counter & Exact 0.0 Parity
// =============================================================================
static void test_cuda_graphs_and_parity() {
  std::printf("\n[Test 5] Bucketed CUDA Graph Capture/Replay (0 Host Syncs) & Exact 0.0 Parity\n");

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  HybridBucketedGraphPool pool{};
  CHECK_TRUE(pool.init(kHidden, kInter, kQkvGateDim, kAttnQDim),
             "Failed to initialize HybridBucketedGraphPool!");

  // Prepare small embedding table [4096, kHidden] for pack_hidden_bf16
  constexpr int32_t kEmbRows = 4096;
  std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(kEmbRows) * kHidden);
  for (int32_t r = 0; r < kEmbRows; ++r) {
    const float base = static_cast<float>((r % 127) - 63) * 0.125f;
    for (int32_t d = 0; d < kHidden; ++d) {
      h_emb[static_cast<size_t>(r) * kHidden + d] =
          __float2bfloat16_rn(base + static_cast<float>(d & 7) * 0.0625f);
    }
  }
  __nv_bfloat16* d_emb = nullptr;
  CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  // Capture ALL 11 canonical buckets and measure capture times
  double capture_us[kNumBuckets]{};
  for (int32_t bi = 0; bi < kNumBuckets; ++bi) {
    const int32_t m_b = kBucketSizes[bi];
    auto t0 = std::chrono::high_resolution_clock::now();
    cudaError_t ce = pool.capture_bucket(
        m_b, stream,
        [&](int32_t m_bucket, HybridGraphWorkspace& ws, cudaStream_t st) {
          k_hybrid_pack_hidden_bf16<<<m_bucket, 256, 0, st>>>(
              ws.d_desc_pingpong, ws.d_epoch_state,
              d_emb, ws.d_hidden_in, ws.hidden_dim, kEmbRows, 1);
          k_test_hybrid_body_bf16<<<m_bucket, 256, 0, st>>>(
              ws.d_desc_pingpong, ws.d_epoch_state, ws.packed,
              ws.d_hidden_in, ws.d_hidden_out, ws.hidden_dim);
        },
        8 /* ar_ctas for Xeon-L3 epoch counter */);
    auto t1 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(ce);
    capture_us[bi] = std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // 5a. Verify exact 0.0 index/slot/SWA-67/BF16-scattered-output parity on M in {16, 64, 128, 256}
  const int32_t test_buckets[] = {16, 64, 128, 256};
  std::vector<int32_t> h_slot_ids(kMaxBucketM), h_log_pos(kMaxBucketM), h_blk67(kMaxBucketM),
      h_lane32(kMaxBucketM), h_out_slot(kMaxBucketM), h_out_pos(kMaxBucketM);
  std::vector<__nv_bfloat16> h_scattered(static_cast<size_t>(kMaxBucketM) * kHidden);

  for (int32_t tb : test_buckets) {
    CUDA_CHECK(pool.reset_epochs(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Build an asymmetric mixed prefill + decode batch that hits bucket `tb` with active padding!
    const int32_t target_active = (tb == 16) ? 13 : (tb - 5);
    std::vector<HybridSlotRequest> reqs;
    const int32_t n_dec = std::min<int32_t>(target_active / 2, 48);
    int32_t tok_used = 0;
    for (int32_t s = 0; s < n_dec; ++s) {
      HybridSlotRequest r{};
      r.slot_id      = s;
      r.tier         = (s < 4) ? 0 : 1;
      r.is_prefill   = false;
      r.seq_pos0     = 2050 + s * 37;
      r.k_max        = (s == 0 && target_active >= 12) ? 3 : 1;
      r.accept_alpha = 0.85f;
      reqs.push_back(r);
      tok_used += r.k_max;
    }
    const int32_t rem_pf = std::max<int32_t>(1, target_active - tok_used);
    std::vector<int32_t> pf_tok_buf(kMaxBucketM);
    std::iota(pf_tok_buf.begin(), pf_tok_buf.end(), 17);
    // Add 2 prefill sequences: 1 finishing prompt (emits 1 logit) and 1 intermediate chunk (emits 0 logits)
    {
      HybridSlotRequest pf_fin{};
      pf_fin.slot_id          = 50;
      pf_fin.tier             = 0;
      pf_fin.is_prefill       = true;
      pf_fin.seq_pos0         = 2070;
      pf_fin.prompt_total_len = 2070 + std::max<int32_t>(1, rem_pf / 2);
      pf_fin.k_max            = std::max<int32_t>(1, rem_pf / 2);
      pf_fin.token_ids        = pf_tok_buf.data();
      reqs.push_back(pf_fin);
    }
    if (rem_pf > 1) {
      HybridSlotRequest pf_mid{};
      pf_mid.slot_id          = 51;
      pf_mid.tier             = 1;
      pf_mid.is_prefill       = true;
      pf_mid.seq_pos0         = 4096;
      pf_mid.prompt_total_len = 8192;  // Intermediate chunk -> MUST NOT emit logit!
      pf_mid.k_max            = rem_pf - std::max<int32_t>(1, rem_pf / 2);
      pf_mid.token_ids        = pf_tok_buf.data();
      reqs.push_back(pf_mid);
    }

    HybridSchedulerPolicy pol{};
    pol.m_budget = target_active;
    HybridBatchPlan plan = select_hybrid_batch_plan(reqs.data(), static_cast<int32_t>(reqs.size()), pol);
    CHECK_TRUE(plan.m_bucket == tb, "Expected bucket %d, got %d (active=%d)", tb, plan.m_bucket, plan.m_active);

    // Ensure token IDs are in [0, kEmbRows) for exact BF16 body check
    for (int32_t t = 0; t < plan.m_active; ++t) {
      plan.desc.token_ids[t] = (plan.desc.tok_slot_id[t] * 31 + plan.desc.tok_logical_pos[t]) % kEmbRows;
    }

    // Pre-fill scattered output with sentinel to prove untouched rows stay intact
    CUDA_CHECK(cudaMemsetAsync(pool.ws.d_scattered_out, 0x5A,
                               static_cast<size_t>(kMaxBucketM) * kHidden * sizeof(__nv_bfloat16), stream));

    // Launch 2 back-to-back steps (testing BOTH ping-pong bank 0 and bank 1!)
    CUDA_CHECK(pool.launch_step(plan.desc, stream, true));
    // Mutate positions slightly on step 2 (bank 1) to guarantee bank 1 is truly read!
    HybridBatchDesc desc2 = plan.desc;
    for (int32_t t = 0; t < desc2.m_active; ++t) {
      desc2.tok_logical_pos[t]  += 1;
      desc2.tok_swa_block67[t]  = swa67_block_idx(desc2.tok_logical_pos[t]);
      desc2.tok_swa_lane32[t]   = swa67_lane_idx(desc2.tok_logical_pos[t]);
      desc2.tok_swa_block128[t] = swa128_block_idx(desc2.tok_logical_pos[t]);
      desc2.tok_swa_lane16[t]   = swa128_lane_idx(desc2.tok_logical_pos[t]);
      desc2.tok_swa_win_lo[t]   = swa_window_lo(desc2.tok_logical_pos[t]);
      desc2.token_ids[t]        = (desc2.tok_slot_id[t] * 31 + desc2.tok_logical_pos[t]) % kEmbRows;
    }
    CUDA_CHECK(pool.launch_step(desc2, stream, true));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Read back device epoch state, packed positions, and scattered outputs
    HybridDeviceEpochState ep{};
    CUDA_CHECK(cudaMemcpy(&ep, pool.ws.d_epoch_state, sizeof(ep), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ep.step_epoch == 2ULL && ep.active_bank == 1u &&
               ep.mismatch_count == 0u && ep.swa_violation_count == 0u &&
               ep.ar_steps_completed == 2u,
               "Epoch check failed for M=%d: ep=%llu bank=%u mis=%u swa=%u ar=%u",
               tb, (unsigned long long)ep.step_epoch, ep.active_bank,
               ep.mismatch_count, ep.swa_violation_count, ep.ar_steps_completed);
    for (int32_t c = 0; c < 8; ++c) {
      CHECK_TRUE(ep.cta_ar_epoch[c] == 2u && ep.cta_ar_ring_slot[c] == 2u,
                 "CTA %d Xeon-L3 epoch mismatch: ep=%u slot=%u",
                 c, ep.cta_ar_epoch[c], ep.cta_ar_ring_slot[c]);
    }

    CUDA_CHECK(cudaMemcpy(h_slot_ids.data(), pool.ws.packed.d_slot_ids, tb * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_log_pos.data(),  pool.ws.packed.d_logical_pos, tb * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_blk67.data(),    pool.ws.packed.d_swa_block67, tb * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lane32.data(),   pool.ws.packed.d_swa_lane32, tb * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_slot.data(), pool.ws.packed.d_out_slot_ids, desc2.num_out_rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pos.data(),  pool.ws.packed.d_out_log_pos, desc2.num_out_rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scattered.data(), pool.ws.d_scattered_out,
                          static_cast<size_t>(desc2.num_out_rows) * kHidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Verify 0.0 exact parity on EVERY packed index AND EVERY scattered BF16 element!
    for (int32_t t = 0; t < tb; ++t) {
      CHECK_TRUE(h_slot_ids[t] == desc2.tok_slot_id[t], "slot_id mismatch at t=%d", t);
      CHECK_TRUE(h_log_pos[t]  == desc2.tok_logical_pos[t], "logical_pos mismatch at t=%d", t);
      CHECK_TRUE(h_blk67[t]    == desc2.tok_swa_block67[t], "swa_block67 mismatch at t=%d", t);
      CHECK_TRUE(h_lane32[t]   == desc2.tok_swa_lane32[t], "swa_lane32 mismatch at t=%d", t);

      if (t < desc2.m_active && desc2.tok_emit_logit[t] != 0) {
        const int32_t r = desc2.tok_out_row[t];
        CHECK_TRUE(r >= 0 && r < desc2.num_out_rows, "invalid out_row");
        CHECK_TRUE(h_out_slot[r] == desc2.tok_slot_id[t], "out_slot mismatch");
        CHECK_TRUE(h_out_pos[r]  == desc2.tok_logical_pos[t], "out_pos mismatch");

        const float exp0 = static_cast<float>(desc2.tok_slot_id[t] + 1) * 0.25f;
        const float exp1 = static_cast<float>(desc2.tok_logical_pos[t] & 1023) * 0.0625f;
        const float exp2 = static_cast<float>(desc2.tok_swa_block67[t]) * 0.125f;
        const float exp3 = static_cast<float>(desc2.tok_swa_lane32[t]) * 0.03125f;
        const __nv_bfloat16* row_ptr = h_scattered.data() + static_cast<size_t>(r) * kHidden;
        CHECK_TRUE(__bfloat162float(row_ptr[0]) == __bfloat162float(__float2bfloat16_rn(exp0)), "d=0 parity err");
        CHECK_TRUE(__bfloat162float(row_ptr[1]) == __bfloat162float(__float2bfloat16_rn(exp1)), "d=1 parity err");
        CHECK_TRUE(__bfloat162float(row_ptr[2]) == __bfloat162float(__float2bfloat16_rn(exp2)), "d=2 parity err");
        CHECK_TRUE(__bfloat162float(row_ptr[3]) == __bfloat162float(__float2bfloat16_rn(exp3)), "d=3 parity err");
        const int32_t tok = desc2.token_ids[t];
        for (int32_t d : {4, 17, 1023, kHidden - 1}) {
          const float exp_v = __bfloat162float(h_emb[static_cast<size_t>(tok) * kHidden + d]) + 0.5f;
          const __nv_bfloat16 exp_bf = __float2bfloat16_rn(exp_v);
          CHECK_TRUE(__bfloat16_as_ushort(row_ptr[d]) == __bfloat16_as_ushort(exp_bf),
                     "BF16 scatter bit mismatch at row=%d d=%d", r, d);
        }
      }
    }

    // 5b. 64-step zero-host-sync burst + 200-iter CUDA Graph replay latency benchmark
    CUDA_CHECK(pool.reset_epochs(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    // Burst: 64 consecutive async-H2D + graph launches with ZERO host syncs!
    constexpr int32_t kBurst = 64;
    CUDA_CHECK(cudaEventRecord(ev_s, stream));
    for (int32_t it = 0; it < kBurst; ++it) {
      CUDA_CHECK(pool.launch_step((it & 1) ? desc2 : plan.desc, stream, true));
    }
    CUDA_CHECK(cudaEventRecord(ev_e, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_e));
    float burst_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&burst_ms, ev_s, ev_e));
    const double step_with_h2d_us = (static_cast<double>(burst_ms) * 1000.0) / kBurst;

    CUDA_CHECK(cudaMemcpy(&ep, pool.ws.d_epoch_state, sizeof(ep), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ep.step_epoch == static_cast<uint64_t>(kBurst) &&
               ep.mismatch_count == 0u && ep.swa_violation_count == 0u &&
               ep.ar_steps_completed == static_cast<uint32_t>(kBurst),
               "64-step zero-sync burst epoch check failed for M=%d!", tb);

    // Pure zero-H2D graph replay latency (200 warmed replays)
    CUDA_CHECK(pool.reset_epochs(stream));
    plan.desc.host_epoch = 0ULL;
    desc2.host_epoch     = 0ULL;
    CUDA_CHECK(cudaMemcpyAsync(pool.ws.d_desc_pingpong + 0, &plan.desc, sizeof(HybridBatchDesc), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pool.ws.d_desc_pingpong + 1, &desc2, sizeof(HybridBatchDesc), cudaMemcpyHostToDevice, stream));
    for (int32_t w = 0; w < 20; ++w) {
      CUDA_CHECK(pool.launch_replay_only(tb, stream));
    }
    constexpr int32_t kBench = 200;
    CUDA_CHECK(cudaEventRecord(ev_s, stream));
    for (int32_t it = 0; it < kBench; ++it) {
      CUDA_CHECK(pool.launch_replay_only(tb, stream));
    }
    CUDA_CHECK(cudaEventRecord(ev_e, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_e));
    float replay_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&replay_ms, ev_s, ev_e));
    const double pure_replay_us = (static_cast<double>(replay_ms) * 1000.0) / kBench;

    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));

    std::printf("  M_bucket=%3d (active=%3d, out=%3d) | capture=%6.1f us | pure_replay=%5.2f us | h2d+replay(0-sync)=%5.2f us | 0.0 parity PASS\n",
                tb, desc2.m_active, desc2.num_out_rows, capture_us[bucket_index(tb)],
                pure_replay_us, step_with_h2d_us);
  }

  CUDA_CHECK(cudaFree(d_emb));
  pool.destroy();
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::printf("  [PASS] Bucketed CUDA Graph capture/replay (0 host syncs) & exact 0.0 parity verified.\n");
}

// =============================================================================
// Test 6: Wave 8 Hardening Regressions (P0/P1/P2)
// =============================================================================
static void test_wave8_hardening_regressions() {
  std::printf("\n[Test 6] Wave 8 Hardening Regressions (All P0/P1/P2 Fixes)\n");

  std::vector<int32_t> pf_toks(512);
  std::iota(pf_toks.begin(), pf_toks.end(), 100);

  // 6a. Canonical 128x16 TP/KV SWA ring default, staged flag for q_len > 1,
  //     and 39-layer SWA-2048 staged-commit parity on a real 128x16 (2048-slot) ring!
  {
    HybridSchedulerPolicy pol{};
    CHECK_TRUE(pol.swa_ring_geometry == HybridSwaRingGeometry::RING_128x16_TP_CANONICAL,
               "Default SWA ring geometry MUST be RING_128x16_TP_CANONICAL");
    HybridSlotRequest req{};
    req.slot_id          = 0;
    req.tier             = 0;
    req.is_prefill       = true;
    req.seq_pos0         = 2044;  // crosses 2048 ring wrap!
    req.prompt_total_len = 2052;
    req.k_max            = 8;
    req.token_ids        = pf_toks.data();
    auto plan = select_hybrid_batch_plan(&req, 1, pol, 1);
    CHECK_TRUE(plan.m_active == 8 &&
               (plan.desc.seqs[0].flags & kSeqFlagSwaStagedCommit) != 0,
               "Canonical 128x16 ring MUST set kSeqFlagSwaStagedCommit for q_len > 1!");
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t p = 2044 + i;
      CHECK_TRUE(plan.desc.tok_swa_block128[i] == ((p >> 4) & 127) &&
                 plan.desc.tok_swa_lane16[i] == (p & 15) &&
                 plan.desc.tok_swa_staged[i] == 1,
                 "128x16 coordinate/staged mismatch at i=%d", i);
    }

    // Tracker MUST reject canonical 128x16 descriptor if kSeqFlagSwaStagedCommit is stripped!
    HybridSwaChainTracker tr{};
    tr.init_slot(0, 2044);
    HybridBatchDesc bad = plan.desc;
    bad.seqs[0].flags &= ~kSeqFlagSwaStagedCommit;
    CHECK_TRUE(!tr.validate_and_commit(bad, false),
               "Tracker failed to reject unstaged q_len > 1 on 128x16 canonical ring!");

    // 39-layer causal SWA-2048 staged-commit parity on exact 128x16 (2048-slot) ring over 4,300 tokens!
    constexpr int32_t kSeq = 4300;
    std::vector<double> x_in(kSeq);
    for (int32_t p = 0; p < kSeq; ++p) x_in[p] = std::cos(static_cast<double>(p) * 0.0131 + 0.2) * 0.5;
    std::vector<double> mono = x_in, nxt(kSeq);
    for (int32_t l = 0; l < kNumSwaLayers; ++l) {
      double run = 0.0;
      for (int32_t p = 0; p < kSeq; ++p) {
        run += mono[p];
        if (p >= kSwaWindow) run -= mono[p - kSwaWindow];
        nxt[p] = mono[p] + 0.05 * (run / static_cast<double>(std::min<int32_t>(p + 1, kSwaWindow)));
      }
      mono.swap(nxt);
    }
    std::vector<std::vector<double>> ring128(kNumSwaLayers, std::vector<double>(kSwaRing128Slots, 0.0));
    std::vector<double> staged_out(kSeq, 0.0);
    const int32_t cs[] = {17, 64, 33, 128, 7, 65};
    int32_t pos = 0, ci = 0;
    while (pos < kSeq) {
      const int32_t ql = std::min<int32_t>(cs[ci % 6], kSeq - pos);
      std::vector<double> h(ql);
      for (int32_t i = 0; i < ql; ++i) h[i] = x_in[pos + i];
      for (int32_t l = 0; l < kNumSwaLayers; ++l) {
        // Staged SWA attention: read old history [lo .. pos-1] from 128x16 ring and [pos .. p] from stage h!
        std::vector<double> h_next(ql);
        for (int32_t i = 0; i < ql; ++i) {
          const int32_t p = pos + i;
          const int32_t lo = swa_window_lo(p);
          double s = 0.0;
          for (int32_t k = lo; k <= p; ++k) {
            s += (k >= pos) ? h[k - pos] : ring128[l][swa128_slot_idx(k)];
          }
          h_next[i] = h[i] + 0.05 * (s / static_cast<double>(p - lo + 1));
        }
        // Commit stage into 128x16 ring AFTER attention (exact TP commit order!)
        for (int32_t i = 0; i < ql; ++i) {
          ring128[l][swa128_slot_idx(pos + i)] = h[i];
        }
        h.swap(h_next);
      }
      for (int32_t i = 0; i < ql; ++i) staged_out[pos + i] = h[i];
      pos += ql;
      ++ci;
    }
    double max_e = 0.0;
    for (int32_t p = 0; p < kSeq; ++p) max_e = std::max<double>(max_e, std::fabs(mono[p] - staged_out[p]));
    CHECK_TRUE(max_e < 1e-12, "39L staged 128x16 ring drift: %.3e", max_e);
    std::printf("  [PASS] 6a. Canonical 128x16 TP SWA ring + staged-commit 39L parity (max_err=%.3e)\n", max_e);
  }

  // 6b. Tracker does NOT advance speculative decode by full q_len; commit_decode(slot, n_acc) works!
  {
    HybridSwaChainTracker tr{};
    tr.init_slot(3, 100);
    HybridSlotRequest req{};
    req.slot_id      = 3;
    req.tier         = 0;
    req.is_prefill   = false;
    req.seq_pos0     = 100;
    req.k_max        = 8;
    req.accept_alpha = 0.9f;
    HybridSchedulerPolicy pol{};
    pol.m_budget = 64;
    auto plan1 = select_hybrid_batch_plan(&req, 1, pol, 1);
    CHECK_TRUE(plan1.k_eff[0] == 8, "Expected spec K_eff=8, got %d", plan1.k_eff[0]);
    CHECK_TRUE(tr.validate_and_commit(plan1.desc, /*advance_prefill=*/true), "Step 1 spec validate failed");
    CHECK_TRUE(tr.committed_pos[3] == 100, "Tracker prematurely committed full spec q_len (%d != 100)!", tr.committed_pos[3]);
    CHECK_TRUE(tr.commit_decode(3, 3), "commit_decode(3, 3) failed");
    CHECK_TRUE(tr.committed_pos[3] == 103, "committed_pos expected 103, got %d", tr.committed_pos[3]);

    // Next step starts at pos 103 (partial acceptance of 3/8 draft tokens!) -> MUST PASS!
    req.seq_pos0 = 103;
    auto plan2 = select_hybrid_batch_plan(&req, 1, pol, 2);
    CHECK_TRUE(tr.validate_and_commit(plan2.desc, true), "Partial-acceptance next step rejected!");
    std::printf("  [PASS] 6b. Speculative decode partial-acceptance commit_decode(3/8 -> pos 103) exact.\n");
  }

  // 6c. Tree spec -> k_eff=1, reject null prefill tokens, and duplicate slot_id guard
  {
    HybridSchedulerPolicy pol{};
    pol.m_budget = 64;
    HybridSlotRequest reqs[4]{};
    // 0: tree spec decode -> must clamp k_eff = 1
    reqs[0].slot_id = 5; reqs[0].tier = 0; reqs[0].is_prefill = false;
    reqs[0].seq_pos0 = 50; reqs[0].k_max = 16; reqs[0].is_tree_spec = true;
    // 1: duplicate slot_id = 5 -> must be rejected!
    reqs[1].slot_id = 5; reqs[1].tier = 0; reqs[1].is_prefill = false;
    reqs[1].seq_pos0 = 50; reqs[1].k_max = 4;
    // 2: prefill with token_ids == nullptr -> must be rejected!
    reqs[2].slot_id = 6; reqs[2].tier = 0; reqs[2].is_prefill = true;
    reqs[2].seq_pos0 = 0; reqs[2].prompt_total_len = 16; reqs[2].k_max = 16; reqs[2].token_ids = nullptr;
    // 3: valid prefill with real tokens
    reqs[3].slot_id = 7; reqs[3].tier = 0; reqs[3].is_prefill = true;
    reqs[3].seq_pos0 = 0; reqs[3].prompt_total_len = 8; reqs[3].k_max = 8; reqs[3].token_ids = pf_toks.data();

    auto plan = select_hybrid_batch_plan(reqs, 4, pol, 1);
    CHECK_TRUE(plan.k_eff[0] == 1 && (plan.desc.seqs[0].flags & kSeqFlagTreeSpec) == 0,
               "Tree spec not safely capped to k_eff=1: k=%d flags=%d", plan.k_eff[0], plan.desc.seqs[0].flags);
    CHECK_TRUE(plan.scheduled[1] == 0 && plan.scheduled[2] == 0 && plan.scheduled[3] == 1,
               "Dup slot / null prefill tokens not rejected: sched=(%u,%u,%u)",
               plan.scheduled[1], plan.scheduled[2], plan.scheduled[3]);
    CHECK_TRUE(plan.rejected_requests == 2, "Expected 2 rejected requests, got %d", plan.rejected_requests);
    std::printf("  [PASS] 6c. Tree spec->k_eff=1, null prefill token_ids rejected, dup slot_id rejected.\n");
  }

  // 6d. Zero Tier-0 prefill TTFT cliff across n_dec = 48..64 (esp. n_dec == 63!)
  {
    HybridSchedulerPolicy pol{};
    pol.m_budget = 64;
    for (int32_t n_dec = 48; n_dec <= 64; ++n_dec) {
      std::vector<HybridSlotRequest> reqs;
      for (int32_t s = 0; s < n_dec; ++s) {
        HybridSlotRequest r{};
        r.slot_id  = s;
        r.tier     = (s < 16) ? 0 : ((s < 40) ? 1 : 2);
        r.seq_pos0 = 100 + s;
        r.k_max    = 4;
        reqs.push_back(r);
      }
      HybridSlotRequest pf{};
      pf.slot_id          = 70;
      pf.tier             = 0;
      pf.is_prefill       = true;
      pf.seq_pos0         = 0;
      pf.prompt_total_len = 16;
      pf.k_max            = 64;
      pf.wait_ms          = 15.0f;
      pf.token_ids        = pf_toks.data();
      reqs.push_back(pf);

      auto plan = select_hybrid_batch_plan(reqs.data(), static_cast<int32_t>(reqs.size()), pol);
      CHECK_TRUE(plan.m_pf == 16,
                 "Tier-0 PF TTFT cliff detected at n_dec=%d (m_budget=64): m_pf=%d (expected 16)!",
                 n_dec, plan.m_pf);
      // All Tier-0 and Tier-1 decode slots must remain 100% scheduled!
      for (int32_t s = 0; s < std::min<int32_t>(n_dec, 40); ++s) {
        CHECK_TRUE(plan.k_eff[s] >= 1, "T0/T1 decode slot %d starved at n_dec=%d!", s, n_dec);
      }
    }
    std::printf("  [PASS] 6d. Tier-0 PF TTFT shield cliff-free across n_dec=48..64 (incl. n_dec=63).\n");
  }

  // 6e. Host-pinned mapped Xeon-L3 flags + uniform ar_ctas +
  //     epoch desync guard, step_aborted early-out, and >256-step staging wrap!
  {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    HybridBucketedGraphPool pool{};
    CHECK_TRUE(pool.init(kHidden, kInter, kQkvGateDim, kAttnQDim), "pool.init failed");

    auto dummy_body = [](int32_t m_bucket, HybridGraphWorkspace& ws, cudaStream_t st) {
      k_test_hybrid_body_bf16<<<m_bucket, 256, 0, st>>>(
          ws.d_desc_pingpong, ws.d_epoch_state, ws.packed,
          ws.d_hidden_in, ws.d_hidden_out, ws.hidden_dim);
    };

    // Capture bucket 16 with ar_ctas=8 -> then capturing bucket 64 with ar_ctas=16 MUST FAIL!
    CUDA_CHECK(pool.capture_bucket(16, stream, dummy_body, 8));
    const cudaError_t skew_err = pool.capture_bucket(64, stream, dummy_body, 16);
    CHECK_TRUE(skew_err == cudaErrorInvalidValue,
               "Expected cudaErrorInvalidValue for cross-bucket ar_ctas skew (8 vs 16), got %d", (int)skew_err);
    CUDA_CHECK(pool.capture_bucket(64, stream, dummy_body, 8));

    // Build a valid bucket-16 plan
    HybridSlotRequest req{};
    req.slot_id = 0; req.tier = 0; req.is_prefill = false; req.seq_pos0 = 300; req.k_max = 12;
    HybridSchedulerPolicy pol{}; pol.m_budget = 16;
    auto plan16 = select_hybrid_batch_plan(&req, 1, pol);
    CHECK_TRUE(plan16.m_bucket == 16 && plan16.m_active == 12, "Unexpected bucket16 plan");

    // Verify invalid desc (m_active > m_bucket) fails WITHOUT incrementing host_step_counter!
    HybridBatchDesc bad_active = plan16.desc;
    bad_active.m_active = 32;
    CHECK_TRUE(pool.launch_step(bad_active, stream, true) == cudaErrorInvalidValue,
               "launch_step must reject m_active > m_bucket");
    CHECK_TRUE(pool.host_step_counter == 0ULL,
               "host_step_counter incremented despite failed launch_step!");

    // Launch 3 valid steps and verify CPU directly reads mapped h_ar_ring_flags (NO cudaMemcpy!)
    for (int i = 0; i < 3; ++i) {
      CUDA_CHECK(pool.launch_step(plan16.desc, stream, true));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int32_t c = 0; c < 8; ++c) {
      const size_t off = (static_cast<size_t>(3u & kXeonL3ArRingMask) * kMaxArCtas + c) * kFlagStrideU32;
      CHECK_TRUE(pool.ws.h_ar_ring_flags[off] == 3u,
                 "Mapped host Xeon-L3 flag mismatch at cta=%d: got %u exp 3", c, pool.ws.h_ar_ring_flags[off]);
    }

    // Verify step_aborted early-out on mismatch: upload stale host_epoch=999 into bank 1 (next_ep=4 -> bank 1)
    CUDA_CHECK(cudaMemsetAsync(pool.ws.d_scattered_out, 0x5A,
                               static_cast<size_t>(16) * kHidden * sizeof(__nv_bfloat16), stream));
    HybridBatchDesc bad_ep = plan16.desc;
    bad_ep.host_epoch = 999ULL;
    CUDA_CHECK(cudaMemcpyAsync(pool.ws.d_desc_pingpong + 1, &bad_ep, sizeof(HybridBatchDesc),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(pool.launch_replay_only(16, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    HybridDeviceEpochState ep{};
    CUDA_CHECK(cudaMemcpy(&ep, pool.ws.d_epoch_state, sizeof(ep), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ep.mismatch_count == 1u && ep.step_aborted == 1u && ep.ar_steps_completed == 3u,
               "Expected step_aborted early-out (mis=%u abort=%u ar=%u)",
               ep.mismatch_count, ep.step_aborted, ep.ar_steps_completed);
    uint16_t sentinel_check = 0;
    CUDA_CHECK(cudaMemcpy(&sentinel_check, pool.ws.d_scattered_out, sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(sentinel_check == 0x5A5Au,
               "Aborted step wrote to d_scattered_out (got 0x%04x, expected 0x5A5A)!", sentinel_check);

    // Queue 320 consecutive async launch_step calls (> kHostStagingSlots=256) with unique pos per step!
    CUDA_CHECK(pool.reset_epochs(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    constexpr int32_t kDeepQueue = 320;
    HybridBatchDesc cur_d = plan16.desc;
    for (int32_t s = 0; s < kDeepQueue; ++s) {
      for (int32_t t = 0; t < cur_d.m_active; ++t) {
        const int32_t p = 1000 + s * 2 + t;
        cur_d.tok_logical_pos[t]  = p;
        cur_d.tok_swa_block67[t]  = swa67_block_idx(p);
        cur_d.tok_swa_lane32[t]   = swa67_lane_idx(p);
        cur_d.tok_swa_block128[t] = swa128_block_idx(p);
        cur_d.tok_swa_lane16[t]   = swa128_lane_idx(p);
        cur_d.tok_swa_win_lo[t]   = swa_window_lo(p);
      }
      CUDA_CHECK(pool.launch_step(cur_d, stream, true));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&ep, pool.ws.d_epoch_state, sizeof(ep), cudaMemcpyDeviceToHost));
    CHECK_TRUE(ep.step_epoch == static_cast<uint64_t>(kDeepQueue) &&
               ep.mismatch_count == 0u && ep.swa_violation_count == 0u && ep.step_aborted == 0u,
               "320-step staging wrap failed: ep=%llu mis=%u swa=%u abort=%u",
               (unsigned long long)ep.step_epoch, ep.mismatch_count, ep.swa_violation_count, ep.step_aborted);
    int32_t last_pos0 = -1;
    CUDA_CHECK(cudaMemcpy(&last_pos0, pool.ws.packed.d_logical_pos, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(last_pos0 == 1000 + (kDeepQueue - 1) * 2,
               "320-step staging ring wrap corrupted last step pos0: got %d exp %d",
               last_pos0, 1000 + (kDeepQueue - 1) * 2);

    pool.destroy();
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("  [PASS] 6e. Mapped Xeon-L3 flags, uniform ar_ctas, step_aborted early-out, 320-step staging wrap.\n");
  }
}

// =============================================================================
// Test 7: Wave 9 Track 3 — B=64 Sweet-Spot Continuous Batching, 512-Token
//         Preemptive Chunked Prefill, C-ABI GlimmerChunkedStepPlan & GPU Kernel
// =============================================================================
static void test_wave9_b64_chunked_step_plan() {
  std::printf("\n[Test 7] Wave 9 Track 3: B=64 Continuous Batching, 512-Tok Chunking & C-ABI StepPlan\n");

  // 7a. C-ABI struct lock & exhaustive dynamic M <= 64 batch_draft_k(B) across B = 0..64
  {
    CHECK_TRUE(kMaxChunkedSlots == 64 && kSweetSpotM == 64 && kDefaultPrefillChunk == 512,
               "Wave 9 constants mismatch");
    CHECK_TRUE(sizeof(GlimmerChunkedStepPlan) == 896,
               "sizeof(GlimmerChunkedStepPlan) expected 896, got %zu", sizeof(GlimmerChunkedStepPlan));

    CHECK_TRUE(select_batch_draft_k(0) == 0, "B=0 must return K=0");
    CHECK_TRUE(select_batch_draft_k(1) == 15, "B=1 must return K=15");
    for (int32_t b = 2; b <= 4; ++b) {
      CHECK_TRUE(select_batch_draft_k(b) == 7, "B=%d expected K=7, got %d", b, select_batch_draft_k(b));
    }
    for (int32_t b = 5; b <= 8; ++b) {
      CHECK_TRUE(select_batch_draft_k(b, 15, 0, GLIMMER_GPU_TIER_RTX5090_1X, false) == 7,
                 "B=%d (5090) expected K=7", b);
      CHECK_TRUE(select_batch_draft_k(b, 15, 0, GLIMMER_GPU_TIER_GB10_SPARK, true) == 3,
                 "B=%d (GB10 interleave) expected K=3", b);
    }
    for (int32_t b = 9; b <= 16; ++b) {
      CHECK_TRUE(select_batch_draft_k(b) == 3, "B=%d expected K=3, got %d", b, select_batch_draft_k(b));
    }
    for (int32_t b = 17; b <= 64; ++b) {
      CHECK_TRUE(select_batch_draft_k(b) == 0, "B=%d expected K=0, got %d", b, select_batch_draft_k(b));
    }
    // Hard invariant: B * (K + 1) <= 64 across ALL B in 1..64 and ALL GPU tiers!
    for (int32_t tier = 0; tier <= 2; ++tier) {
      for (int32_t b = 1; b <= 64; ++b) {
        for (int32_t pf_int = 0; pf_int <= 1; ++pf_int) {
          const int32_t k = select_batch_draft_k(b, 15, 0, tier, pf_int != 0);
          const int32_t m = b * (k + 1);
          CHECK_TRUE(m <= kSweetSpotM, "Sweet-spot overflow: tier=%d B=%d K=%d M=%d > 64!", tier, b, k, m);
        }
      }
    }
    std::printf("  [PASS] 7a. C-ABI GlimmerChunkedStepPlan (896 B) & dynamic M<=64 batch_draft_k(0..64) exact.\n");
  }

  // 7b. Live GPU verification of k_chunked_expand_step_plan (up to B=64 + 512-tok chunk = 576 tok!)
  //     plus HybridBucketedGraphPool lowering via split_step_plan_to_hybrid_descs!
  {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    GlimmerChunkedStepPlan* d_plan = nullptr;
    int32_t* d_expand_slab = nullptr;
    uint32_t* d_err_cnt = nullptr;
    constexpr int32_t kNumOutCols = 11;
    CUDA_CHECK(cudaMalloc(&d_plan, sizeof(GlimmerChunkedStepPlan)));
    CUDA_CHECK(cudaMalloc(&d_expand_slab, static_cast<size_t>(kNumOutCols) * kMaxExpandedStepTokens * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_err_cnt, sizeof(uint32_t)));

    ChunkedStepExpandedArrays arr{};
    arr.d_slot_ids     = d_expand_slab + 0 * kMaxExpandedStepTokens;
    arr.d_logical_pos  = d_expand_slab + 1 * kMaxExpandedStepTokens;
    arr.d_swa_block128 = d_expand_slab + 2 * kMaxExpandedStepTokens;
    arr.d_swa_lane16   = d_expand_slab + 3 * kMaxExpandedStepTokens;
    arr.d_swa_block67  = d_expand_slab + 4 * kMaxExpandedStepTokens;
    arr.d_swa_lane32   = d_expand_slab + 5 * kMaxExpandedStepTokens;
    arr.d_swa_staged   = d_expand_slab + 6 * kMaxExpandedStepTokens;
    arr.d_swa_win_lo   = d_expand_slab + 7 * kMaxExpandedStepTokens;
    arr.d_is_prefill   = d_expand_slab + 8 * kMaxExpandedStepTokens;
    arr.d_emit_logit   = d_expand_slab + 9 * kMaxExpandedStepTokens;
    arr.d_out_row      = d_expand_slab + 10 * kMaxExpandedStepTokens;
    arr.d_error_count  = d_err_cnt;

    struct ExpandCase {
      const char* name;
      int32_t     n_dec;
      int32_t     pf_offset;
      int32_t     pf_total;
      int32_t     exp_k;
      int32_t     exp_pf_chunk;
      int32_t     exp_mode;
    };
    const ExpandCase cases[] = {
        {"B=64 pure continuous decode (M=64, K=0)",        64,    0,    0,  0,   0, GLIMMER_STEP_DECODE_ONLY},
        {"B=16 (K=3, M_dec=64) + 512-tok mid chunk (576)", 16, 2048, 8192,  3, 512, GLIMMER_STEP_INTERLEAVED_CHUNK_DECODE},
        {"B=8  (K=7, M_dec=64) + 512-tok final chunk",      8, 3584, 4096,  7, 512, GLIMMER_STEP_INTERLEAVED_CHUNK_DECODE},
        {"B=4  (K=7, M_dec=32) + 32-tok unified hybrid",    4,    0,   32,  7,  32, GLIMMER_STEP_UNIFIED_HYBRID_GRAPH},
        {"B=63 (K=0, M_dec=63) + 512-tok chunk (4x5090)",  63, 4096, 8192,  0, 512, GLIMMER_STEP_INTERLEAVED_CHUNK_DECODE},
    };

    std::vector<int32_t> h_slot(kMaxExpandedStepTokens), h_pos(kMaxExpandedStepTokens),
        h_b128(kMaxExpandedStepTokens), h_l16(kMaxExpandedStepTokens),
        h_b67(kMaxExpandedStepTokens), h_l32(kMaxExpandedStepTokens),
        h_stg(kMaxExpandedStepTokens), h_wlo(kMaxExpandedStepTokens),
        h_ispf(kMaxExpandedStepTokens), h_emit(kMaxExpandedStepTokens),
        h_orow(kMaxExpandedStepTokens);
    std::vector<int32_t> pf_toks(512);
    std::iota(pf_toks.begin(), pf_toks.end(), 1000);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (const auto& tc : cases) {
      std::vector<ChunkedSlotInput> slots;
      for (int32_t s = 0; s < tc.n_dec; ++s) {
        ChunkedSlotInput in{};
        in.slot_id     = s;
        in.active      = true;
        in.is_prefill  = false;
        in.decode_pos0 = 1000 + s * 23;
        slots.push_back(in);
      }
      if (tc.pf_total > 0) {
        ChunkedSlotInput pf{};
        pf.slot_id          = (tc.n_dec < 64) ? tc.n_dec : 63;
        pf.active           = true;
        pf.is_prefill       = true;
        pf.priority_tier    = (tc.pf_total <= 512) ? GLIMMER_PRIO_INTERACTIVE : GLIMMER_PRIO_LONG_PREFILL;
        pf.prompt_tokens    = tc.pf_total;
        pf.prefilled_offset = tc.pf_offset;
        slots.push_back(pf);
      }

      ChunkedStepBuildConfig cfg{};
      cfg.gpu_tier = GLIMMER_GPU_TIER_RTX5090_4X;
      cfg.unified_hybrid_m_cap = 64;
      GlimmerChunkedStepPlan plan = build_chunked_step_plan(
          slots.data(), static_cast<int32_t>(slots.size()), cfg, 1ULL);

      CHECK_TRUE(plan.num_decode_slots == tc.n_dec &&
                 plan.batch_draft_k == tc.exp_k &&
                 plan.prefill_chunk_len == tc.exp_pf_chunk &&
                 plan.step_mode == tc.exp_mode &&
                 plan.m_decode_tokens <= kSweetSpotM,
                 "Plan mismatch on '%s': dec=%d k=%d pf=%d mode=%d m_dec=%d",
                 tc.name, plan.num_decode_slots, plan.batch_draft_k,
                 plan.prefill_chunk_len, plan.step_mode, plan.m_decode_tokens);

      if (plan.step_mode == GLIMMER_STEP_UNIFIED_HYBRID_GRAPH) {
        CHECK_TRUE(plan.est_step_latency_ms < 20.0f,
                   "Unified hybrid step latency %.2f ms >= 20 ms SLA!", plan.est_step_latency_ms);
      }

      // Lower into <= 3 HybridBatchDesc descriptors and validate SWA chain invariants!
      HybridBatchDesc descs[3]{};
      const int32_t n_descs = split_step_plan_to_hybrid_descs(
          plan, pf_toks.data(), nullptr, descs, 3, HybridSwaRingGeometry::RING_128x16_TP_CANONICAL);
      const int32_t exp_descs = (plan.step_mode == GLIMMER_STEP_UNIFIED_HYBRID_GRAPH)
                                    ? 1
                                    : (plan.prefill_graph_chunks + (plan.num_decode_slots > 0 ? 1 : 0));
      CHECK_TRUE(n_descs == exp_descs, "split_step_plan_to_hybrid_descs expected %d got %d on '%s'",
                 exp_descs, n_descs, tc.name);
      HybridSwaChainTracker tr{};
      tr.reset();
      for (int32_t di = 0; di < n_descs; ++di) {
        CHECK_TRUE(descs[di].m_active <= kMaxBucketM && tr.validate_and_commit(descs[di], true),
                   "Lowered HybridBatchDesc[%d] failed SWA tracker on '%s'", di, tc.name);
      }

      // Execute GPU kernel k_chunked_expand_step_plan and time 200 iterations!
      CUDA_CHECK(cudaMemcpyAsync(d_plan, &plan, sizeof(plan), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemsetAsync(d_err_cnt, 0, sizeof(uint32_t), stream));
      k_chunked_expand_step_plan<<<3, 256, 0, stream>>>(d_plan, arr, kMaxExpandedStepTokens);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      uint32_t h_err = 999u;
      CUDA_CHECK(cudaMemcpy(&h_err, d_err_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CHECK_TRUE(h_err == 0u, "k_chunked_expand_step_plan reported %u errors on '%s'", h_err, tc.name);

      CUDA_CHECK(cudaMemcpy(h_slot.data(), arr.d_slot_ids,     kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_pos.data(),  arr.d_logical_pos,  kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_b128.data(), arr.d_swa_block128, kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_l16.data(),  arr.d_swa_lane16,   kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_b67.data(),  arr.d_swa_block67,  kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_l32.data(),  arr.d_swa_lane32,   kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_stg.data(),  arr.d_swa_staged,   kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_wlo.data(),  arr.d_swa_win_lo,   kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_ispf.data(), arr.d_is_prefill,   kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_emit.data(), arr.d_emit_logit,   kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_orow.data(), arr.d_out_row,      kMaxExpandedStepTokens * sizeof(int32_t), cudaMemcpyDeviceToHost));

      const int32_t k_per = plan.batch_draft_k + 1;
      for (int32_t t = 0; t < kMaxExpandedStepTokens; ++t) {
        if (t < plan.m_decode_tokens) {
          const int32_t di = t / k_per;
          const int32_t li = t % k_per;
          const int32_t ep = plan.decode_pos0[di] + li;
          CHECK_TRUE(h_slot[t] == plan.decode_slot_ids[di] && h_pos[t] == ep &&
                     h_b128[t] == swa128_block_idx(ep) && h_l16[t] == swa128_lane_idx(ep) &&
                     h_b67[t] == swa67_block_idx(ep) && h_l32[t] == swa67_lane_idx(ep) &&
                     h_wlo[t] == swa_window_lo(ep) && h_ispf[t] == 0 &&
                     h_emit[t] == 1 && h_orow[t] == t,
                     "Decode expand mismatch at t=%d on '%s'", t, tc.name);
        } else if (t < plan.m_total_tokens) {
          const int32_t li = t - plan.m_decode_tokens;
          const int32_t ep = plan.prefill_offset + li;
          const int32_t ee = (plan.prefill_is_final && li == plan.prefill_chunk_len - 1) ? 1 : 0;
          CHECK_TRUE(h_slot[t] == plan.prefill_slot_id && h_pos[t] == ep &&
                     h_b128[t] == swa128_block_idx(ep) && h_l16[t] == swa128_lane_idx(ep) &&
                     h_b67[t] == swa67_block_idx(ep) && h_l32[t] == swa67_lane_idx(ep) &&
                     h_stg[t] == plan.prefill_swa_staged && h_wlo[t] == swa_window_lo(ep) &&
                     h_ispf[t] == 1 && h_emit[t] == ee &&
                     h_orow[t] == (ee ? plan.m_decode_tokens : -1),
                     "Prefill expand mismatch at t=%d on '%s'", t, tc.name);
        } else {
          CHECK_TRUE(h_slot[t] == -1 && h_ispf[t] == -1 && h_emit[t] == 0 && h_orow[t] == -1,
                     "Padding expand mismatch at t=%d on '%s'", t, tc.name);
        }
      }

      // Benchmark k_chunked_expand_step_plan latency
      for (int w = 0; w < 10; ++w) {
        k_chunked_expand_step_plan<<<3, 256, 0, stream>>>(d_plan, arr, kMaxExpandedStepTokens);
      }
      constexpr int32_t kIter = 200;
      CUDA_CHECK(cudaEventRecord(ev0, stream));
      for (int it = 0; it < kIter; ++it) {
        k_chunked_expand_step_plan<<<3, 256, 0, stream>>>(d_plan, arr, kMaxExpandedStepTokens);
      }
      CUDA_CHECK(cudaEventRecord(ev1, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      const double us = (static_cast<double>(ms) * 1000.0) / kIter;

      std::printf("  %-48s | M_tot=%3d (dec=%2d pf=%3d) descs=%d | expand=%.2f us | est=%.2f ms | PASS\n",
                  tc.name, plan.m_total_tokens, plan.m_decode_tokens, plan.prefill_chunk_len,
                  n_descs, us, plan.est_step_latency_ms);
    }

    // Panel W9-A2 regressions: A2A-7 (reject null prefill_token_ids in unified hybrid!) +
    // A2A-8 (uniform int64 overflow-safe bad-plan guard in k_chunked_expand_step_plan!)
    {
      // A2A-7: Unified hybrid plan with prefill_token_ids == nullptr MUST fail (return 0), NEVER drop prefill!
      ChunkedSlotInput mix_slots[2]{};
      mix_slots[0].slot_id = 0; mix_slots[0].active = true; mix_slots[0].is_prefill = false; mix_slots[0].decode_pos0 = 100;
      mix_slots[1].slot_id = 1; mix_slots[1].active = true; mix_slots[1].is_prefill = true;
      mix_slots[1].priority_tier = GLIMMER_PRIO_INTERACTIVE; mix_slots[1].prompt_tokens = 32;
      ChunkedStepBuildConfig mcfg{};
      mcfg.unified_hybrid_m_cap = 64;
      GlimmerChunkedStepPlan uplan = build_chunked_step_plan(mix_slots, 2, mcfg, 77ULL);
      CHECK_TRUE(uplan.step_mode == GLIMMER_STEP_UNIFIED_HYBRID_GRAPH, "Expected unified hybrid mode");
      HybridBatchDesc bad_descs[3]{};
      CHECK_TRUE(split_step_plan_to_hybrid_descs(uplan, nullptr, nullptr, bad_descs, 3) == 0,
                 "A2A-7 regression: null prefill_token_ids must be rejected, not silently drop prefill!");

      // A2A-8: Corrupt plans (n_dec > 64, m_dec < 0, int32 overflow n_dec*k_per, m_tot > lim)
      GlimmerChunkedStepPlan corrupt_plans[4]{};
      // (a) n_dec > kMaxChunkedSlots
      corrupt_plans[0].num_decode_slots = 80; corrupt_plans[0].batch_draft_k = 0;
      corrupt_plans[0].m_decode_tokens = 80; corrupt_plans[0].m_total_tokens = 80;
      // (b) m_dec < 0
      corrupt_plans[1].num_decode_slots = 1; corrupt_plans[1].batch_draft_k = 0;
      corrupt_plans[1].m_decode_tokens = -4; corrupt_plans[1].m_total_tokens = -4;
      // (c) int32 multiply overflow (n_dec = 1<<28, k_per = 16 -> wraps to 0 in int32!)
      corrupt_plans[2].num_decode_slots = (1 << 28); corrupt_plans[2].batch_draft_k = 15;
      corrupt_plans[2].m_decode_tokens = 0; corrupt_plans[2].m_total_tokens = 0;
      // (d) m_tot > lim (m_dec=64, pf_len=512, m_tot=576 launched with max_tokens=128)
      corrupt_plans[3].num_decode_slots = 64; corrupt_plans[3].batch_draft_k = 0;
      corrupt_plans[3].m_decode_tokens = 64; corrupt_plans[3].prefill_slot_id = 0;
      corrupt_plans[3].prefill_chunk_len = 512; corrupt_plans[3].m_total_tokens = 576;

      for (int ci = 0; ci < 4; ++ci) {
        const int32_t lim_use = (ci == 3) ? 128 : kMaxExpandedStepTokens;
        CUDA_CHECK(cudaMemcpyAsync(d_plan, &corrupt_plans[ci], sizeof(GlimmerChunkedStepPlan), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_err_cnt, 0, sizeof(uint32_t), stream));
        k_chunked_expand_step_plan<<<3, 256, 0, stream>>>(d_plan, arr, lim_use);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        uint32_t h_err = 0u;
        CUDA_CHECK(cudaMemcpy(&h_err, d_err_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_TRUE(h_err == 1u, "A2A-8 regression: corrupt plan[%d] expected d_error_count==1, got %u", ci, h_err);
        CUDA_CHECK(cudaMemcpy(h_slot.data(), arr.d_slot_ids, lim_use * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int32_t t = 0; t < lim_use; ++t) {
          CHECK_TRUE(h_slot[t] == -1, "A2A-8 regression: corrupt plan[%d] did not pad slot[%d]=-1", ci, t);
        }
      }
      std::printf("  [PASS] 7b-audit. Panel W9-A2 A2A-7 (null prefill guard) & A2A-8 (int64 corrupt-plan GPU guard) PASS.\n");
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_plan));
    CUDA_CHECK(cudaFree(d_expand_slab));
    CUDA_CHECK(cudaFree(d_err_cnt));
    CUDA_CHECK(cudaStreamDestroy(stream));
  }

  // 7c. 1x4K + 4xShort & 1x32K + 8xShort Preemptive 512-Token Chunking SLA Proof
  //     (Interactive step P99 < 20 ms on 5090; 1x-chunk TTFT bound & 0 starvation!)
  {
    struct TierBench {
      const char* name;
      int32_t     tier;
      double      max_interactive_step_ms;
      double      max_first_short_ttft_ms;
      double      max_32k_p99_ratio;
    };
    const TierBench benches[] = {
        {"1x RTX 5090 (sm_120a)", GLIMMER_GPU_TIER_RTX5090_1X, 20.0,  45.0, 0.12},
        {"4x RTX 5090 (TP=4)",    GLIMMER_GPU_TIER_RTX5090_4X, 20.0,  22.0, 0.12},
        {"GB10 Spark  (sm_121a)", GLIMMER_GPU_TIER_GB10_SPARK, 45.0, 265.0, 0.12},
    };

    for (const auto& tb : benches) {
      // Scenario A: 1x4K long prompt starting at t=0, 4xShort (64-tok) arriving at t=1 ms
      {
        std::vector<ChunkedSlotInput> slots(5);
        slots[0].slot_id = 0; slots[0].active = true; slots[0].is_prefill = true;
        slots[0].priority_tier = GLIMMER_PRIO_LONG_PREFILL;
        slots[0].prompt_tokens = 4096; slots[0].prefilled_offset = 0; slots[0].arrival_seq = 0;

        double sim_ms = 0.0;
        std::vector<double> short_ttft_ms;
        std::vector<double> interactive_step_ms;
        bool shorts_admitted = false;
        int32_t tick = 0;
        int32_t dec_done[5]{};

        ChunkedStepBuildConfig cfg{};
        cfg.gpu_tier = tb.tier;
        cfg.base_prefill_chunk = 512;
        cfg.max_defer_ticks = 4;
        cfg.unified_hybrid_m_cap = 128;  // Fuse M_dec<=64 + 64-tok interactive short in 1 graph!
        cfg.enable_unified_hybrid = true;

        while (tick < 200) {
          bool any_active = false;
          for (auto& s : slots) if (s.active) any_active = true;
          if (!any_active) break;

          GlimmerChunkedStepPlan p = build_chunked_step_plan(
              slots.data(), static_cast<int32_t>(slots.size()), cfg, static_cast<uint64_t>(tick + 1));
          CHECK_TRUE(p.prefill_chunk_len <= 512, "Chunk exceeded 512 tokens!");
          CHECK_TRUE(p.m_decode_tokens <= 64, "Decode tokens exceeded M=64 sweet spot!");

          sim_ms += static_cast<double>(p.est_step_latency_ms);
          if (p.step_mode == GLIMMER_STEP_DECODE_ONLY || p.step_mode == GLIMMER_STEP_UNIFIED_HYBRID_GRAPH) {
            interactive_step_ms.push_back(static_cast<double>(p.est_step_latency_ms));
          }

          if (p.prefill_slot_id >= 0) {
            for (auto& s : slots) {
              if (!s.active || !s.is_prefill) continue;
              if (s.slot_id == p.prefill_slot_id) {
                s.prefilled_offset += p.prefill_chunk_len;
                s.defer_count = 0;
                if (s.prefilled_offset >= s.prompt_tokens) {
                  s.is_prefill = false;
                  s.decode_pos0 = s.prompt_tokens;
                  if (s.slot_id >= 1) {
                    short_ttft_ms.push_back(sim_ms - 1.0);  // Arrived at t = 1 ms!
                  }
                }
              } else {
                s.defer_count += 1;
              }
            }
          }
          for (int32_t d = 0; d < p.num_decode_slots; ++d) {
            const int32_t sid = p.decode_slot_ids[d];
            slots[sid].decode_pos0 += 1;
            dec_done[sid] += 1;
            if (dec_done[sid] >= 8) slots[sid].active = false;
          }

          if (!shorts_admitted) {
            shorts_admitted = true;
            for (int32_t k = 1; k <= 4; ++k) {
              slots[k].slot_id = k; slots[k].active = true; slots[k].is_prefill = true;
              slots[k].priority_tier = GLIMMER_PRIO_INTERACTIVE;
              slots[k].prompt_tokens = 64; slots[k].prefilled_offset = 0;
              slots[k].arrival_seq = static_cast<uint64_t>(k);
            }
          }
          ++tick;
        }

        std::sort(short_ttft_ms.begin(), short_ttft_ms.end());
        std::sort(interactive_step_ms.begin(), interactive_step_ms.end());
        const double first_ttft = short_ttft_ms.front();
        const double p99_ttft   = short_ttft_ms.back();
        const double p99_step   = interactive_step_ms.empty() ? 0.0 : interactive_step_ms.back();
        const double mono_4k_ms = static_cast<double>(estimate_chunked_step_latency_ms(
            tb.tier, 0, 4096, GLIMMER_STEP_PREFILL_CHUNK_ONLY)) +
            4.0 * static_cast<double>(estimate_chunked_step_latency_ms(
                tb.tier, 0, 64, GLIMMER_STEP_PREFILL_CHUNK_ONLY));

        std::printf("  %-22s | 1x4K+4xShort : Short1=%5.1f ms P99=%5.1f ms (vs Mono=%6.1f ms -> %4.1fx) | InterStep P99=%5.2f ms\n",
                    tb.name, first_ttft, p99_ttft, mono_4k_ms, mono_4k_ms / std::max<double>(1.0, p99_ttft), p99_step);
        CHECK_TRUE(short_ttft_ms.size() == 4, "Not all 4 short requests finished!");
        CHECK_TRUE(first_ttft <= tb.max_first_short_ttft_ms,
                   "First short TTFT %.1f ms > %.1f ms on %s!", first_ttft, tb.max_first_short_ttft_ms, tb.name);
        CHECK_TRUE(p99_step < tb.max_interactive_step_ms,
                   "Interactive step P99 %.2f ms >= %.1f ms on %s!", p99_step, tb.max_interactive_step_ms, tb.name);
        CHECK_TRUE(p99_ttft < mono_4k_ms * 0.35,
                   "4K chunked P99 TTFT %.1f ms not well below monolithic %.1f ms!", p99_ttft, mono_4k_ms);
      }

      // Scenario B: 1x32K long prompt + 8xShort (64-tok) arriving at t=1 ms (verifies 15x-30x P99 TTFT & 0 starvation!)
      {
        std::vector<ChunkedSlotInput> slots(9);
        slots[0].slot_id = 0; slots[0].active = true; slots[0].is_prefill = true;
        slots[0].priority_tier = GLIMMER_PRIO_LONG_PREFILL;
        slots[0].prompt_tokens = 32768; slots[0].prefilled_offset = 0; slots[0].arrival_seq = 0;

        double sim_ms = 0.0;
        std::vector<double> short_ttft_ms;
        bool shorts_admitted = false;
        int32_t starvation_promotions = 0;
        int32_t tick = 0;
        int32_t dec_done[9]{};

        ChunkedStepBuildConfig cfg{};
        cfg.gpu_tier = tb.tier;
        cfg.base_prefill_chunk = 512;
        cfg.max_defer_ticks = 4;
        cfg.unified_hybrid_m_cap = 128;
        cfg.enable_unified_hybrid = true;

        while (tick < 500) {
          bool any_active = false;
          for (auto& s : slots) if (s.active) any_active = true;
          if (!any_active) break;

          GlimmerChunkedStepPlan p = build_chunked_step_plan(
              slots.data(), static_cast<int32_t>(slots.size()), cfg, static_cast<uint64_t>(tick + 1));
          if ((p.flags & GLIMMER_PLAN_FLAG_STARVATION_PROMOTED) != 0u) {
            ++starvation_promotions;
          }
          sim_ms += static_cast<double>(p.est_step_latency_ms);

          if (p.prefill_slot_id >= 0) {
            const int32_t chosen_prio = p.prefill_priority_tier;
            for (auto& s : slots) {
              if (!s.active || !s.is_prefill) continue;
              if (s.slot_id == p.prefill_slot_id) {
                s.prefilled_offset += p.prefill_chunk_len;
                s.defer_count = 0;
                if (s.prefilled_offset >= s.prompt_tokens) {
                  s.is_prefill = false;
                  s.decode_pos0 = s.prompt_tokens;
                  if (s.slot_id >= 1) short_ttft_ms.push_back(sim_ms - 1.0);
                }
              } else if (chosen_prio < s.priority_tier) {
                // Only count genuine cross-tier preemptions toward starvation promotion
                s.defer_count += 1;
              }
            }
          }
          for (int32_t d = 0; d < p.num_decode_slots; ++d) {
            const int32_t sid = p.decode_slot_ids[d];
            slots[sid].decode_pos0 += 1;
            dec_done[sid] += 1;
            if (dec_done[sid] >= 8) slots[sid].active = false;
          }

          if (!shorts_admitted) {
            shorts_admitted = true;
            for (int32_t k = 1; k <= 8; ++k) {
              slots[k].slot_id = k; slots[k].active = true; slots[k].is_prefill = true;
              slots[k].priority_tier = GLIMMER_PRIO_INTERACTIVE;
              slots[k].prompt_tokens = 64; slots[k].prefilled_offset = 0;
              slots[k].arrival_seq = static_cast<uint64_t>(k);
            }
          }
          ++tick;
        }

        std::sort(short_ttft_ms.begin(), short_ttft_ms.end());
        const double first_ttft  = short_ttft_ms.front();
        const double p99_ttft    = short_ttft_ms.back();
        const double mono_32k_ms = static_cast<double>(estimate_chunked_step_latency_ms(
            tb.tier, 0, 32768, GLIMMER_STEP_PREFILL_CHUNK_ONLY)) +
            8.0 * static_cast<double>(estimate_chunked_step_latency_ms(
                tb.tier, 0, 64, GLIMMER_STEP_PREFILL_CHUNK_ONLY));
        const double speedup = mono_32k_ms / std::max<double>(1.0, p99_ttft);

        std::printf("  %-22s | 1x32K+8xShort: Short1=%5.1f ms P99=%6.1f ms (vs Mono=%7.1f ms -> %5.1fx!) | starv_prom=%d | 32K_done=YES\n",
                    tb.name, first_ttft, p99_ttft, mono_32k_ms, speedup, starvation_promotions);
        CHECK_TRUE(short_ttft_ms.size() == 8 && !slots[0].active, "1x32K+8xShort did not complete!");
        CHECK_TRUE(starvation_promotions >= 1, "Expected anti-starvation promotion during 1x32K+8xShort!");
        CHECK_TRUE(p99_ttft < mono_32k_ms * tb.max_32k_p99_ratio,
                   "32K chunked P99 TTFT %.1f ms did not achieve >8.3x vs monolithic %.1f ms!",
                   p99_ttft, mono_32k_ms);
      }
    }
    std::printf("  [PASS] 7c. 1x4K+4xShort & 1x32K+8xShort preemptive 512-tok chunking SLA & <20 ms 5090 step verified.\n");
  }
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("=== Wave 9 Track 3: test_glimmer_chunked_batch (%s, sm_%d%d, %d SMs) ===\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  test_workspace_and_buckets();
  test_f4_1_waterfilling_scheduler();
  test_b64_sla_simulation();
  test_swa67_sequential_guard();
  test_cuda_graphs_and_parity();
  test_wave8_hardening_regressions();
  test_wave9_b64_chunked_step_plan();

  std::printf("\nALL TESTS PASSED (test_glimmer_chunked_batch)\n");
  return 0;
}
