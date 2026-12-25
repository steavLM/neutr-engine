// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_sperling_ring.cu — Standalone Unit Test for F5 Sperling Retroactive
//                         Partial-Report KV Ring Buffer & Runtime Opt-In Gate
//
// Tests:
//   1. Disabled mode: 0 B allocated, all operations return SPERLING_DISABLED.
//   2. Lossless :8085 fail-closed gate (direct config + env wrapper).
//   3. k=100% exact equivalence fast path: every block retained, 0 dropped.
//   4. Retroactive Q_{t+1} causal-safe scoring vs CPU FP32 reference
//      (max_err < 1e-4) + selects exact target needle block over distractors.
//   5. Strict Q_cue rollback: KV cursor & ring state match pre-cue snapshot
//      bit-for-bit (diff == 0) both standalone and across commit.
//   6. TTL=2 expiry: un-promoted block survives turn 1, expires on turn 2;
//      promoted block persists across TTL expiry; sink/recent stay protected.
//   7. Zero CUDA leaks / errors (cudaGetLastError() == cudaSuccess).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata_glimmer_kivi2_runtime.cuh"
#include "strata_glimmer_sperling_ring.cuh"

#define CHECK_CUDA(expr)                                                        \
  do {                                                                          \
    cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(_e));                                     \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

using namespace glimmer_sperling;

__global__ void k_test_corrupt_cue_state(
    SperlingRingEntry* d_entries,
    int32_t*           d_state,
    int32_t            cue_tok_add,
    int32_t            dirty_slot) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  d_state[kStateHead]           = (d_state[kStateHead] + 3) & 15;
  d_state[kStateCount]          = d_state[kStateCount] + 7;
  d_state[kStateKvCursorTok]    = d_state[kStateKvCursorTok] + cue_tok_add;
  d_state[kStateLastLogicalBlk] = 999;
  d_entries[dirty_slot].logical_blk_id      = 777;
  d_entries[dirty_slot].ttl_turns_remaining = 99;
  d_entries[dirty_slot].valid               = 1u;
  d_entries[dirty_slot].pinned              = 1u;
}

static float deterministic_val(uint32_t seed) {
  seed ^= seed >> 16;
  seed *= 0x7feb352du;
  seed ^= seed >> 15;
  seed *= 0x846ca68bu;
  seed ^= seed >> 16;
  return (static_cast<float>(seed & 0xFFFFu) / 32767.5f - 1.0f) * 0.5f;
}

static float cpu_ref_score_block(
    const std::vector<__nv_bfloat16>& h_q,
    const std::vector<__nv_bfloat16>& h_ring_k,
    int32_t ring_slot,
    int32_t logical_blk_id,
    int32_t M_q,
    int32_t cue_pos_start,
    float   attn_scale,
    int32_t use_max_agg) {
  const int32_t blk_pos_start = logical_blk_id * kBlkTok;
  const size_t  blk_k_base    = static_cast<size_t>(ring_slot) * kBlkTok * kHkv * kHd;

  bool   has_any = false;
  double acc     = (use_max_agg != 0) ? -1.0e30 : 0.0;
  uint64_t cnt   = 0ULL;

  for (int32_t t = 0; t < kBlkTok; ++t) {
    const int32_t key_pos = blk_pos_start + t;
    for (int32_t h_kv = 0; h_kv < kHkv; ++h_kv) {
      const size_t k_row = blk_k_base + (static_cast<size_t>(t) * kHkv + h_kv) * kHd;
      for (int32_t qi = 0; qi < M_q; ++qi) {
        const int32_t q_pos = cue_pos_start + qi;
        if (key_pos > q_pos) continue;
        const size_t q_tok_base = static_cast<size_t>(qi) * kHq * kHd;
        for (int32_t g = 0; g < kGqaRatio; ++g) {
          const size_t q_row = q_tok_base + static_cast<size_t>(h_kv * kGqaRatio + g) * kHd;
          float dot = 0.0f;
          for (int32_t d = 0; d < kHd; ++d) {
            dot += __bfloat162float(h_q[q_row + d]) * __bfloat162float(h_ring_k[k_row + d]);
          }
          const float sc = dot * attn_scale;
          if (use_max_agg != 0) {
            acc = (!has_any) ? static_cast<double>(sc) : std::max(acc, static_cast<double>(sc));
          } else {
            acc += static_cast<double>(sc);
          }
          has_any = true;
          cnt += 1ULL;
        }
      }
    }
  }
  if (!has_any) return -FLT_MAX;
  return (use_max_agg != 0) ? static_cast<float>(acc) : static_cast<float>(acc / static_cast<double>(cnt));
}

static void test_disabled_mode() {
  SperlingRingRuntime rt{};
  SperlingConfig off_cfg = SperlingConfig::lossless_8085();
  CHECK_TRUE(rt.init(off_cfg, 2, 64) == SPERLING_DISABLED, "disabled init must return SPERLING_DISABLED");
  CHECK_TRUE(!rt.is_enabled(), "disabled runtime must report !is_enabled()");
  CHECK_TRUE(rt.total_allocated_bytes() == 0u, "disabled runtime must allocate 0 B");
  CHECK_TRUE(rt.append_ring_block(0, 0) == SPERLING_DISABLED, "disabled append must no-op");
  CHECK_TRUE(rt.begin_cue_snapshot(0) == SPERLING_DISABLED, "disabled snapshot must no-op");
  CHECK_TRUE(rt.rollback_cue_snapshot(0) == SPERLING_DISABLED, "disabled rollback must no-op");
  CHECK_TRUE(rt.commit_promoted_and_rollback_cue(0) == SPERLING_DISABLED, "disabled commit must no-op");

  // Env unset / 0 via GlimmerKivi2Runtime wrapper must add 0 B and leave sperling disabled.
  CHECK_TRUE(unsetenv("STRATA_SPERLING_RING") == 0, "unsetenv failed");
  glimmer_kivi2_rt::GlimmerKivi2Runtime krt{};
  CHECK_TRUE(krt.init(1, 1024, true, 64), "kivi2_rt init with Sperling OFF failed");
  CHECK_TRUE(!krt.sperling_enabled(), "kivi2_rt must default Sperling OFF");
  CHECK_TRUE(krt.sperling_ring.total_allocated_bytes() == 0u, "kivi2_rt Sperling OFF must use 0 B");
  krt.destroy();
  std::printf("[PASS] test_disabled_mode (0 B allocated, no-op)\n");
}

static void test_lossless_8085_fail_closed() {
  // Direct config check on :8085
  SperlingRingRuntime rt{};
  SperlingConfig bad_port = SperlingConfig::superluminal_8086(0xDEADBEEFULL, 512, 2, 20);
  bad_port.tier_port = kTierLossless8085;
  CHECK_TRUE(rt.init(bad_port, 1, 64) == SPERLING_ERR_FORBIDDEN_8085,
             "enabled config on :8085 must fail closed");
  CHECK_TRUE(rt.total_allocated_bytes() == 0u, "failed :8085 init must allocate 0 B");

  // Zero commit hash check
  SperlingConfig zero_hash = SperlingConfig::superluminal_8086(0ULL, 512, 2, 20);
  CHECK_TRUE(rt.init(zero_hash, 1, 64) == SPERLING_ERR_BAD_CONFIG,
             "zero commit hash must fail closed");

  // Env hook check through GlimmerKivi2Runtime: :8085 rejected, :8086 + non-keepkv20 rejected,
  // :8086 + zero hash rejected, :8086 + keepkv20 + non-zero hash accepted.
  CHECK_TRUE(setenv("STRATA_SPERLING_RING", "1", 1) == 0, "setenv failed");
  CHECK_TRUE(setenv("STRATA_SPERLING_RING_TOK", "1024", 1) == 0, "setenv failed");
  CHECK_TRUE(setenv("STRATA_SPERLING_TTL", "2", 1) == 0, "setenv failed");
  CHECK_TRUE(setenv("STRATA_SPERLING_KEEP_PCT", "20", 1) == 0, "setenv failed");

  glimmer_kivi2_rt::GlimmerKivi2Runtime krt{};
  CHECK_TRUE(!krt.init(1, 2048, true, 64, kTierLossless8085, 0x1234ULL),
             "kivi2_rt must reject STRATA_SPERLING_RING=1 on :8085 lossless");
  CHECK_TRUE(krt.total_physical_bytes() == 0u, "rejected init must leave 0 B allocated");

  CHECK_TRUE(!krt.init(1, 2048, true, 64, kTierSuperluminal8086, 0ULL),
             "kivi2_rt must reject STRATA_SPERLING_RING=1 with zero hash");
  CHECK_TRUE(!krt.init(1, 2048, false, 64, kTierSuperluminal8086, 0x1234ULL),
             "kivi2_rt must reject STRATA_SPERLING_RING=1 without keepkv20");

  CHECK_TRUE(krt.init(1, 2048, true, 64, kTierSuperluminal8086, 0xA5A55A5AULL),
             "kivi2_rt must accept STRATA_SPERLING_RING=1 on :8086 keepkv20");
  CHECK_TRUE(krt.sperling_enabled(), "sperling_enabled() must be true");
  CHECK_TRUE(krt.sperling_ring.cfg.ring_max_tok == 1024, "ring_max_tok env mismatch");
  CHECK_TRUE(krt.sperling_ring.cfg.ttl_turns == 2, "ttl_turns env mismatch");
  CHECK_TRUE(krt.sperling_ring.cfg.keep_pct == 20, "keep_pct env mismatch");
  CHECK_TRUE(krt.sperling_ring.ensure_slot_ready(0) == SPERLING_OK, "ensure_slot_ready failed");
  CHECK_TRUE(krt.sperling_ring.total_allocated_bytes() > 0u, "enabled slot must allocate metadata");
  CHECK_TRUE(krt.sperling_ring.append_ring_block(0, 0) == SPERLING_OK, "wrapper append failed");
  CHECK_TRUE(krt.sperling_begin_cue_snapshot(0, nullptr) == SPERLING_OK, "wrapper snap failed");
  CHECK_TRUE(krt.sperling_rollback_cue_only(0, nullptr) == SPERLING_OK, "wrapper rollback failed");
  krt.destroy();
  CHECK_TRUE(unsetenv("STRATA_SPERLING_RING") == 0, "unsetenv failed");
  CHECK_TRUE(unsetenv("STRATA_SPERLING_RING_TOK") == 0, "unsetenv failed");
  CHECK_TRUE(unsetenv("STRATA_SPERLING_TTL") == 0, "unsetenv failed");
  CHECK_TRUE(unsetenv("STRATA_SPERLING_KEEP_PCT") == 0, "unsetenv failed");
  std::printf("[PASS] test_lossless_8085_fail_closed (env + direct gates verified)\n");
}

static void test_k100_exact_equivalence() {
  static constexpr int32_t kRingBlks = 12;
  SperlingConfig cfg = SperlingConfig::superluminal_8086(
      0xC0FFEE1234ULL, kRingBlks * kBlkTok, /*ttl=*/2, /*keep_pct=*/100,
      /*sink_blks=*/1, /*recent_blks=*/1, /*max_agg=*/1);
  SperlingRingRuntime rt{};
  CHECK_TRUE(rt.init(cfg, 1, 64) == SPERLING_OK, "k100 init failed");

  for (int32_t b = 0; b < kRingBlks; ++b) {
    CHECK_TRUE(rt.append_ring_block(0, b) == SPERLING_OK, "append failed");
  }
  CHECK_TRUE(rt.begin_cue_snapshot(0) == SPERLING_OK, "snapshot failed");
  SperlingCommitStats stats{};
  CHECK_TRUE(rt.commit_promoted_and_rollback_cue(0, nullptr, &stats) == SPERLING_OK, "commit failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  CHECK_TRUE(stats.used_full_keep_fast_path == 1, "k=100% must take fast path");
  CHECK_TRUE(stats.n_candidates == kRingBlks, "candidate count mismatch");
  CHECK_TRUE(stats.n_promoted == kRingBlks, "all blocks must be promoted at k=100%");
  CHECK_TRUE(stats.n_expired_evicted == 0, "zero blocks may be evicted at k=100%");
  CHECK_TRUE(stats.kv_cursor_after_rollback == kRingBlks * kBlkTok, "cursor mismatch");

  std::vector<uint8_t> h_perm(64, 0u);
  CHECK_CUDA(cudaMemcpy(h_perm.data(), rt.slots[0].d_perm_keep, h_perm.size(), cudaMemcpyDeviceToHost));
  for (int32_t b = 0; b < kRingBlks; ++b) {
    CHECK_TRUE(h_perm[static_cast<size_t>(b)] == 1u, "every block must have permanent keep mark at k=100%");
  }
  rt.destroy();
  std::printf("[PASS] test_k100_exact_equivalence (promoted=%d/%d, evicted=0)\n",
              stats.n_promoted, kRingBlks);
}

static void test_retro_score_parity_and_needle_selection() {
  static constexpr int32_t kRingBlks   = 16;
  static constexpr int32_t kNeedleBlk  = 9;
  static constexpr int32_t kNeedleTok  = 37;
  static constexpr int32_t kMq         = 4;
  static constexpr int32_t kCuePos     = kRingBlks * kBlkTok;  // 1024

  SperlingConfig cfg = SperlingConfig::superluminal_8086(
      0xF5F5F5F5ULL, kRingBlks * kBlkTok, /*ttl=*/2, /*keep_pct=*/20,
      /*sink_blks=*/0, /*recent_blks=*/0, /*max_agg=*/1);
  SperlingRingRuntime rt{};
  CHECK_TRUE(rt.init(cfg, 1, 64) == SPERLING_OK, "retro init failed");
  for (int32_t b = 0; b < kRingBlks; ++b) {
    CHECK_TRUE(rt.append_ring_block(0, b) == SPERLING_OK, "append failed");
  }

  // Construct schema-identical distractor K vectors + exact needle vector aligned with Q_{t+1}[2, head 19]
  std::vector<__nv_bfloat16> h_q(static_cast<size_t>(kMq) * kHq * kHd);
  std::vector<__nv_bfloat16> h_ring_k(static_cast<size_t>(kRingBlks) * kBlkTok * kHkv * kHd);
  for (size_t i = 0; i < h_q.size(); ++i) {
    h_q[i] = __float2bfloat16_rn(deterministic_val(static_cast<uint32_t>(i) + 17u) * 0.2f);
  }
  for (int32_t b = 0; b < kRingBlks; ++b) {
    for (int32_t t = 0; t < kBlkTok; ++t) {
      for (int32_t h_kv = 0; h_kv < kHkv; ++h_kv) {
        const size_t dst = ((static_cast<size_t>(b) * kBlkTok + t) * kHkv + h_kv) * kHd;
        for (int32_t d = 0; d < kHd; ++d) {
          // Schema-identical distractor pattern across all blocks (tiny perturbation by block)
          const float base = deterministic_val(static_cast<uint32_t>(t * kHd + d) + 1009u) * 0.15f;
          const float pert = deterministic_val(static_cast<uint32_t>(b * 313 + h_kv * 71 + d)) * 0.01f;
          h_ring_k[dst + d] = __float2bfloat16_rn(base + pert);
        }
      }
    }
  }
  // Plant exact needle aligned with query token qi=2, head h_q=19 (h_kv=1)
  const int32_t needle_qi   = 2;
  const int32_t needle_hq   = 19;
  const int32_t needle_hkv  = needle_hq / kGqaRatio;
  const size_t  q_needle_off = (static_cast<size_t>(needle_qi) * kHq + needle_hq) * kHd;
  const size_t  k_needle_off = ((static_cast<size_t>(kNeedleBlk) * kBlkTok + kNeedleTok) * kHkv + needle_hkv) * kHd;
  for (int32_t d = 0; d < kHd; ++d) {
    const float v = (d & 1) ? 0.65f : -0.65f;
    h_q[q_needle_off + d]      = __float2bfloat16_rn(v);
    h_ring_k[k_needle_off + d] = __float2bfloat16_rn(v);
  }

  __nv_bfloat16* d_q = nullptr;
  __nv_bfloat16* d_ring_k = nullptr;
  CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_ring_k, h_ring_k.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_ring_k, h_ring_k.data(), h_ring_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  CHECK_TRUE(rt.begin_cue_snapshot(0) == SPERLING_OK, "snapshot failed");
  CHECK_TRUE(rt.retro_score_ring_blocks(0, d_q, d_ring_k, kMq, kCuePos) == SPERLING_OK,
             "retro_score failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_gpu_scores(kRingBlks, 0.0f);
  CHECK_CUDA(cudaMemcpy(h_gpu_scores.data(), rt.slots[0].d_scores,
                        kRingBlks * sizeof(float), cudaMemcpyDeviceToHost));

  float   max_err   = 0.0f;
  int32_t best_blk  = -1;
  float   best_sc   = -FLT_MAX;
  for (int32_t b = 0; b < kRingBlks; ++b) {
    const float ref = cpu_ref_score_block(h_q, h_ring_k, b, b, kMq, kCuePos, cfg.attn_scale, 1);
    const float err = std::fabs(h_gpu_scores[static_cast<size_t>(b)] - ref);
    if (err > max_err) max_err = err;
    if (h_gpu_scores[static_cast<size_t>(b)] > best_sc) {
      best_sc  = h_gpu_scores[static_cast<size_t>(b)];
      best_blk = b;
    }
  }
  CHECK_TRUE(max_err < 1.0e-4f, "GPU retro score max_err vs CPU FP32 ref must be < 1e-4");
  CHECK_TRUE(best_blk == kNeedleBlk, "retro scoring must select exact needle block");

  // Test causal masking: if cue_pos_start is inside block 8 (so blocks >= 9 are future!),
  // block 9 must score -FLT_MAX (strictly zero future leakage).
  CHECK_TRUE(rt.retro_score_ring_blocks(0, d_q, d_ring_k, /*M_q=*/2, /*cue_pos_start=*/8 * kBlkTok) == SPERLING_OK,
             "causal mask retro_score failed");
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> h_causal_scores(kRingBlks, 0.0f);
  CHECK_CUDA(cudaMemcpy(h_causal_scores.data(), rt.slots[0].d_scores,
                        kRingBlks * sizeof(float), cudaMemcpyDeviceToHost));
  for (int32_t b = 9; b < kRingBlks; ++b) {
    CHECK_TRUE(h_causal_scores[static_cast<size_t>(b)] <= -0.5f * FLT_MAX,
               "future block must be causally masked to -FLT_MAX");
  }

  // Also test mean agg parity
  SperlingConfig mean_cfg = cfg;
  mean_cfg.use_max_agg = 0;
  SperlingRingRuntime rt_mean{};
  CHECK_TRUE(rt_mean.init(mean_cfg, 1, 64) == SPERLING_OK, "mean init failed");
  for (int32_t b = 0; b < kRingBlks; ++b) {
    CHECK_TRUE(rt_mean.append_ring_block(0, b) == SPERLING_OK, "mean append failed");
  }
  CHECK_TRUE(rt_mean.retro_score_ring_blocks(0, d_q, d_ring_k, kMq, kCuePos) == SPERLING_OK,
             "mean retro_score failed");
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> h_mean_gpu(kRingBlks, 0.0f);
  CHECK_CUDA(cudaMemcpy(h_mean_gpu.data(), rt_mean.slots[0].d_scores,
                        kRingBlks * sizeof(float), cudaMemcpyDeviceToHost));
  float mean_max_err = 0.0f;
  for (int32_t b = 0; b < kRingBlks; ++b) {
    const float ref = cpu_ref_score_block(h_q, h_ring_k, b, b, kMq, kCuePos, mean_cfg.attn_scale, 0);
    mean_max_err = std::max(mean_max_err, std::fabs(h_mean_gpu[static_cast<size_t>(b)] - ref));
  }
  CHECK_TRUE(mean_max_err < 1.0e-4f, "mean agg GPU score max_err vs CPU FP32 ref must be < 1e-4");
  rt_mean.destroy();

  // Re-score full causal window and commit top-1 (k_budget_override=1) -> exact needle promoted!
  CHECK_TRUE(rt.retro_score_ring_blocks(0, d_q, d_ring_k, kMq, kCuePos) == SPERLING_OK,
             "rescore failed");
  SperlingCommitStats st{};
  CHECK_TRUE(rt.commit_promoted_and_rollback_cue(0, nullptr, &st, /*k_budget_override=*/1) == SPERLING_OK,
             "commit top-1 failed");
  CHECK_TRUE(st.n_promoted == 1, "expected exactly 1 promoted block");
  std::vector<uint8_t> h_perm(64, 0u);
  CHECK_CUDA(cudaMemcpy(h_perm.data(), rt.slots[0].d_perm_keep, h_perm.size(), cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_perm[kNeedleBlk] == 1u, "exact needle block must be promoted");

  CHECK_CUDA(cudaFree(d_q));
  CHECK_CUDA(cudaFree(d_ring_k));
  rt.destroy();
  std::printf("[PASS] test_retro_score_parity_and_needle_selection (max_err=%.2e, mean_err=%.2e, winner=blk%d)\n",
              max_err, mean_max_err, best_blk);
}

static void test_strict_cue_rollback_bit_exact() {
  static constexpr int32_t kRingBlks = 16;
  SperlingConfig cfg = SperlingConfig::superluminal_8086(
      0xB17B17B1ULL, kRingBlks * kBlkTok, /*ttl=*/2, /*keep_pct=*/25,
      /*sink_blks=*/1, /*recent_blks=*/1, /*max_agg=*/1);
  SperlingRingRuntime rt{};
  CHECK_TRUE(rt.init(cfg, 1, 64) == SPERLING_OK, "rollback init failed");
  for (int32_t b = 0; b < 8; ++b) {
    CHECK_TRUE(rt.append_ring_block(0, b) == SPERLING_OK, "append failed");
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  // Capture bit-exact host snapshot before cue
  std::vector<SperlingRingEntry> pre_entries(kRingBlks);
  int32_t pre_state[kStateWords]{};
  CHECK_CUDA(cudaMemcpy(pre_entries.data(), rt.slots[0].d_entries,
                        kRingBlks * sizeof(SperlingRingEntry), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(pre_state, rt.slots[0].d_state, sizeof(pre_state), cudaMemcpyDeviceToHost));

  // Snapshot -> simulate Q_cue dirtying cursor + ring entry -> rollback only
  CHECK_TRUE(rt.begin_cue_snapshot(0) == SPERLING_OK, "snapshot failed");
  k_test_corrupt_cue_state<<<1u, 1u>>>(rt.slots[0].d_entries, rt.slots[0].d_state, 37, 13);
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_TRUE(rt.rollback_cue_snapshot(0) == SPERLING_OK, "rollback failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<SperlingRingEntry> post_entries(kRingBlks);
  int32_t post_state[kStateWords]{};
  CHECK_CUDA(cudaMemcpy(post_entries.data(), rt.slots[0].d_entries,
                        kRingBlks * sizeof(SperlingRingEntry), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(post_state, rt.slots[0].d_state, sizeof(post_state), cudaMemcpyDeviceToHost));

  CHECK_TRUE(std::memcmp(pre_state, post_state, sizeof(pre_state)) == 0,
             "d_state rollback must be bit-for-bit identical (diff == 0)");
  CHECK_TRUE(std::memcmp(pre_entries.data(), post_entries.data(),
                         kRingBlks * sizeof(SperlingRingEntry)) == 0,
             "d_entries rollback must be bit-for-bit identical (diff == 0)");

  // Snapshot -> corrupt -> commit_promoted_and_rollback_cue -> cursor/head/last_blk stay bit-exact!
  CHECK_TRUE(rt.begin_cue_snapshot(0) == SPERLING_OK, "snapshot2 failed");
  k_test_corrupt_cue_state<<<1u, 1u>>>(rt.slots[0].d_entries, rt.slots[0].d_state, 129, 14);
  CHECK_CUDA(cudaDeviceSynchronize());
  SperlingCommitStats st{};
  CHECK_TRUE(rt.commit_promoted_and_rollback_cue(0, nullptr, &st, /*k_budget_override=*/1) == SPERLING_OK,
             "commit2 failed");
  CHECK_CUDA(cudaMemcpy(post_state, rt.slots[0].d_state, sizeof(post_state), cudaMemcpyDeviceToHost));
  CHECK_TRUE(post_state[kStateHead] == pre_state[kStateHead], "head must match pre-cue bit-for-bit");
  CHECK_TRUE(post_state[kStateKvCursorTok] == pre_state[kStateKvCursorTok],
             "kv_cursor_tok must match pre-cue bit-for-bit");
  CHECK_TRUE(post_state[kStateLastLogicalBlk] == pre_state[kStateLastLogicalBlk],
             "last_logical_blk must match pre-cue bit-for-bit");
  CHECK_TRUE(st.kv_cursor_after_rollback == pre_state[kStateKvCursorTok],
             "stats kv_cursor_after_rollback mismatch");

  // Second commit without snapshot must fail closed
  CHECK_TRUE(rt.commit_promoted_and_rollback_cue(0) == SPERLING_ERR_STATE,
             "commit without active cue snapshot must fail closed");

  rt.destroy();
  std::printf("[PASS] test_strict_cue_rollback_bit_exact (diff == 0 on cursor/head/entries)\n");
}

static void test_ttl2_expiry_and_protection() {
  static constexpr int32_t kRingBlks = 8;
  // sink_blocks=1 protects blk 0; recent_protect_blocks=1 protects latest valid blk (blk 5).
  // Blocks 1..4 are unpinned candidates with TTL=2.
  SperlingConfig cfg = SperlingConfig::superluminal_8086(
      0x77127712ULL, kRingBlks * kBlkTok, /*ttl=*/2, /*keep_pct=*/20,
      /*sink_blks=*/1, /*recent_blks=*/1, /*max_agg=*/1);
  SperlingRingRuntime rt{};
  CHECK_TRUE(rt.init(cfg, 1, 64) == SPERLING_OK, "ttl init failed");

  for (int32_t b = 0; b < 6; ++b) {
    CHECK_TRUE(rt.append_ring_block(0, b) == SPERLING_OK, "ttl append failed");
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  // Make block 2 the uniquely highest-scored block so Turn 1 promotes block 2.
  std::vector<float> h_scores(kRingBlks, 0.1f);
  h_scores[2] = 10.0f;
  CHECK_CUDA(cudaMemcpy(rt.slots[0].d_scores, h_scores.data(),
                        kRingBlks * sizeof(float), cudaMemcpyHostToDevice));

  // Turn 1: promote top-1 (block 2); un-promoted blocks {1,3,4} decay TTL 2 -> 1 (survive!);
  // sink blk 0 and recent blk 5 stay protected.
  CHECK_TRUE(rt.begin_cue_snapshot(0) == SPERLING_OK, "turn1 snap failed");
  SperlingCommitStats s1{};
  CHECK_TRUE(rt.commit_promoted_and_rollback_cue(0, nullptr, &s1, /*k_budget_override=*/1) == SPERLING_OK,
             "turn1 commit failed");
  CHECK_TRUE(s1.n_promoted == 1, "turn1 must promote 1 block");
  CHECK_TRUE(s1.n_survived_ttl == 3, "turn1 must have 3 un-promoted survivors (blks 1,3,4)");
  CHECK_TRUE(s1.n_expired_evicted == 0, "turn1 must evict 0 blocks at TTL=2");
  CHECK_TRUE(s1.n_pinned_kept == 2, "turn1 must protect sink(0) + recent(5)");

  std::vector<SperlingRingEntry> e1(kRingBlks);
  std::vector<uint8_t> perm1(64, 0u);
  CHECK_CUDA(cudaMemcpy(e1.data(), rt.slots[0].d_entries,
                        kRingBlks * sizeof(SperlingRingEntry), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(perm1.data(), rt.slots[0].d_perm_keep, perm1.size(), cudaMemcpyDeviceToHost));
  CHECK_TRUE(perm1[2] == 1u, "block 2 must be permanently promoted");
  CHECK_TRUE(e1[1].valid == 1u && e1[1].ttl_turns_remaining == 1, "blk 1 must survive turn 1 with ttl=1");
  CHECK_TRUE(e1[3].valid == 1u && e1[3].ttl_turns_remaining == 1, "blk 3 must survive turn 1 with ttl=1");
  CHECK_TRUE(e1[4].valid == 1u && e1[4].ttl_turns_remaining == 1, "blk 4 must survive turn 1 with ttl=1");

  // Turn 2 (k=0 override so {1,3,4} remain un-promoted): {1,3,4} decay TTL 1 -> 0 (expire!);
  // sink blk 0 and recent blk 5 stay protected; promoted blk 2 persists in d_perm_keep!
  CHECK_TRUE(rt.begin_cue_snapshot(0) == SPERLING_OK, "turn2 snap failed");
  SperlingCommitStats s2{};
  CHECK_TRUE(rt.commit_promoted_and_rollback_cue(0, nullptr, &s2, /*k_budget_override=*/0) == SPERLING_OK,
             "turn2 commit failed");
  CHECK_TRUE(s2.n_promoted == 0, "turn2 promoted mismatch");
  CHECK_TRUE(s2.n_expired_evicted == 3, "turn2 must expire blks 1,3,4");
  CHECK_TRUE(s2.n_survived_ttl == 0, "turn2 must have 0 ttl survivors");
  CHECK_TRUE(s2.n_pinned_kept == 2, "turn2 must keep sink(0) + recent(5)");

  std::vector<SperlingRingEntry> e2(kRingBlks);
  std::vector<uint8_t> perm2(64, 0u);
  CHECK_CUDA(cudaMemcpy(e2.data(), rt.slots[0].d_entries,
                        kRingBlks * sizeof(SperlingRingEntry), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(perm2.data(), rt.slots[0].d_perm_keep, perm2.size(), cudaMemcpyDeviceToHost));
  CHECK_TRUE(e2[0].valid == 1u && e2[0].logical_blk_id == 0, "sink blk 0 must remain valid");
  CHECK_TRUE(e2[5].valid == 1u && e2[5].logical_blk_id == 5, "recent blk 5 must remain valid");
  CHECK_TRUE(e2[1].valid == 0u && e2[3].valid == 0u && e2[4].valid == 0u,
             "un-promoted blks 1,3,4 must be evicted on turn 2");
  CHECK_TRUE(perm2[2] == 1u, "promoted blk 2 must persist across TTL expiry");
  CHECK_TRUE(perm2[1] == 0u && perm2[3] == 0u && perm2[4] == 0u,
             "evicted un-promoted blks must not be marked permanently kept");

  rt.destroy();
  std::printf("[PASS] test_ttl2_expiry_and_protection (survive_t1=3, expire_t2=3, perm_kept=blk2)\n");
}

int main() {
  // Warm up CUDA runtime/module pools before measuring steady-state leak delta.
  CHECK_CUDA(cudaFree(nullptr));
  test_k100_exact_equivalence();
  test_retro_score_parity_and_needle_selection();
  CHECK_CUDA(cudaDeviceSynchronize());

  size_t free_before = 0, total_mem = 0;
  CHECK_CUDA(cudaMemGetInfo(&free_before, &total_mem));

  test_disabled_mode();
  test_lossless_8085_fail_closed();
  test_k100_exact_equivalence();
  test_retro_score_parity_and_needle_selection();
  test_strict_cue_rollback_bit_exact();
  test_ttl2_expiry_and_protection();

  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_TRUE(cudaGetLastError() == cudaSuccess, "trailing CUDA error detected");

  size_t free_after = 0;
  CHECK_CUDA(cudaMemGetInfo(&free_after, &total_mem));
  std::printf("CUDA mem check: free_before=%zu free_after=%zu diff=%lld B\n",
              free_before, free_after,
              static_cast<long long>(free_after) - static_cast<long long>(free_before));
  CHECK_TRUE(free_after >= free_before, "potential CUDA memory leak detected");
  std::printf("ALL SPERLING RING TESTS PASSED.\n");
  return 0;
}
