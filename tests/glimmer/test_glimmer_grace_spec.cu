// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_grace_spec.cu — Standalone Verification, Live GB10 C2C
// Coherence, Conditional WHILE+IF Graph Cancel & Microbenchmark Suite for
// `glimmer/strata_glimmer_grace_spec.cuh` (Meta Muse Glimmer 1.5, Wave 4-N5)
//
// Build on DGX Spark GB10 (sm_121a, CUDA 13.0):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 \
//     -gencode=arch=compute_121a,code=sm_121a --use_fast_math -Xptxas -v \
//     -I. glimmer/test_glimmer_grace_spec.cu -o /tmp/test_glimmer_grace_spec
// =============================================================================

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "strata_glimmer_grace_spec.cuh"

using namespace glimmer_grace;

#define CUDA_CHECK(expr)                                                          \
  do {                                                                            \
    cudaError_t _err = (expr);                                                    \
    if (_err != cudaSuccess) {                                                    \
      std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(_err));                                     \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                     \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

// =============================================================================
// Tiny Helper Kernels for Conditional Graph Tests (0B spills!)
// =============================================================================

__global__ __launch_bounds__(32)
void k_test_dflash_dummy_counter(int32_t* __restrict__ d_dflash_runs) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_dflash_runs != nullptr) {
    *d_dflash_runs += 1;
  }
}

__global__ __launch_bounds__(32)
void k_test_gpu_delay_ns(uint64_t delay_ns, volatile uint64_t* __restrict__ d_sink) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint64_t t0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    uint64_t t1 = t0;
    while ((t1 - t0) < delay_ns) {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    }
    if (d_sink) *d_sink = t1;
  }
}

__global__ __launch_bounds__(32)
void k_test_empty_noop() {}

// On-SM pure C2C latency probe (measures exact warp-parallel poll & cancel execution
// via %globaltimer without inter-node graph dispatch overhead or cross-process preemption!)
__global__ __launch_bounds__(32)
void k_bench_c2c_pure_sm_ns(
    GlimmerCoherentSuffixMailbox* __restrict__ mbox,
    GlimmerCoherentCancelMask*    __restrict__ cancel,
    int32_t                                    cur_anchor,
    int32_t                                    eff_max_k,
    int32_t                                    iters,
    int32_t*                      __restrict__ d_draft_out,
    uint64_t*                     __restrict__ d_poll_ns_out,
    uint64_t*                     __restrict__ d_cancel_ns_out) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (blockIdx.x != 0 || lane >= 32) return;

  GlimmerMailboxSlot* slot = &mbox->slots[0];

  // Warmup
  for (int32_t w = 0; w < 16; ++w) {
    uint32_t s = (lane < 3) ? detail::ld_acquire_sys_u32(&slot->channels[lane].seq_ready) : 0u;
    (void)__shfl_sync(0xFFFFFFFFu, s, 0);
  }
  __syncwarp(0xFFFFFFFFu);

  // 1. Measure pure SM time of warp-parallel 3-channel poll + K-token C2C read + feedback
  uint64_t t0 = 0, t1 = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (int32_t it = 0; it < iters; ++it) {
    uint32_t lane_s1 = (lane < 3) ? detail::ld_acquire_sys_u32(&slot->channels[lane].seq_ready) : 0u;
    const uint32_t s1_c0 = __shfl_sync(0xFFFFFFFFu, lane_s1, 0);
    const uint32_t s1_c1 = __shfl_sync(0xFFFFFFFFu, lane_s1, 1);
    const uint32_t s1_c2 = __shfl_sync(0xFFFFFFFFu, lane_s1, 2);

    const int32_t my_ch = lane >> 3;
    const int32_t my_w  = lane & 7;
    int32_t my_val = 0;
    if (my_ch < 3 && my_w >= 1 && my_w <= 7) {
      my_val = detail::ld_relaxed_sys_i32(reinterpret_cast<const int32_t*>(&slot->channels[my_ch]) + my_w);
    }

    int32_t win_ch = -1, win_mlen = 0, win_len = 0;
    uint32_t win_seq = 0u, win_mxor = 0u;
    #pragma unroll
    for (int32_t c = 0; c < 3; ++c) {
      const uint32_t cs1 = (c == 0) ? s1_c0 : ((c == 1) ? s1_c1 : s1_c2);
      const int32_t base_l = c << 3;
      const int32_t anc  = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 1);
      const int32_t dlen = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 3);
      const int32_t mlen = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 4);
      if (cs1 != 0u && (cs1 & 1u) == 0u && anc == cur_anchor && mlen > win_mlen) {
        win_ch = c; win_mlen = mlen; win_len = (dlen > eff_max_k) ? eff_max_k : dlen;
        win_seq = cs1; win_mxor = static_cast<uint32_t>(anc ^ dlen ^ mlen);
      }
    }
    if (win_ch >= 0) {
      const GlimmerMailboxChannel* wch = &slot->channels[win_ch];
      const int32_t idx0 = lane << 1;
      const int32_t idx1 = idx0 + 1;
      uint64_t tp = 0ULL;
      if (idx0 < win_len) {
        tp = detail::ld_relaxed_sys_u64(reinterpret_cast<const uint64_t*>(&wch->tokens[0]) + lane);
      }
      const int32_t t_a = static_cast<int32_t>(static_cast<uint32_t>(tp & 0xFFFFFFFFULL));
      const int32_t t_b = static_cast<int32_t>(static_cast<uint32_t>(tp >> 32));
      const uint32_t wd = detail::warp_xor_all(static_cast<uint32_t>(t_a ^ t_b)) ^ win_mxor;
      const uintptr_t z = detail::dep_zero_bytes(wd);
      uint32_t v_chk = win_seq;
      if (lane == 0) {
        v_chk = detail::ld_acquire_sys_u32(reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&wch->seq_ready) + z));
      } else if (lane == 1) {
        v_chk = detail::ld_relaxed_sys_u32(reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&wch->seq_commit) + z));
      }
      if (__ballot_sync(0xFFFFFFFFu, v_chk == win_seq) == 0xFFFFFFFFu) {
        if (idx0 < win_len) d_draft_out[idx0] = t_a;
        if (idx1 < win_len) d_draft_out[idx1] = t_b;
      }
    }
  }
  __syncwarp(0xFFFFFFFFu);
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (lane == 0) *d_poll_ns_out = (t1 - t0);

  // 2. Measure pure SM time of C2C coherent cancel check (ld.acquire.sys + st.release.sys)
  uint64_t c0 = 0, c1 = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(c0));
  if (lane == 0) {
    uint32_t acc = 0u;
    for (int32_t it = 0; it < iters; ++it) {
      const uint32_t canc = detail::ld_acquire_sys_u32(&cancel->cancel_bits);
      const uint32_t act  = detail::ld_relaxed_sys_u32(&cancel->active_bits);
      const uint32_t ga   = detail::ld_relaxed_sys_u32(&cancel->global_abort);
      acc ^= (canc | act | ga);
      detail::st_release_sys_u32(&cancel->gpu_steps_done, static_cast<uint32_t>(it) ^ (acc & 0u));
    }
  }
  __syncwarp(0xFFFFFFFFu);
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(c1));
  if (lane == 0) *d_cancel_ns_out = (c1 - c0);
}

// =============================================================================
// Test 1: ABI Layout Parity & C2C Capability Probe
// =============================================================================
static void test_abi_and_caps(GlimmerGraceCoherentArena& arena) {
  std::printf("[Test 1] ABI Layout & GB10 NVLink-C2C Capabilities...\n");
  CHECK_TRUE(sizeof(GlimmerMailboxChannel)        == 320,   "channel size != 320");
  CHECK_TRUE(sizeof(GlimmerMailboxSlotFeedback)   == 64,    "feedback size != 64");
  CHECK_TRUE(sizeof(GlimmerMailboxSlot)           == 1024,  "slot size != 1024");
  CHECK_TRUE(sizeof(GlimmerCoherentSuffixMailbox) == 32768, "mailbox size != 32768");
  CHECK_TRUE(sizeof(GlimmerCoherentCancelMask)    == 64,    "cancel mask size != 64");
  CHECK_TRUE(sizeof(GlimmerGracePollMeta)         == 64,    "poll meta size != 64");
  CHECK_TRUE(sizeof(GlimmerWhileDecideState)      == 64,    "while state size != 64");
  CHECK_TRUE((reinterpret_cast<uintptr_t>(arena.h_mailbox) & 63u) == 0u, "mailbox not 64B aligned");
  CHECK_TRUE((reinterpret_cast<uintptr_t>(arena.h_cancel)  & 63u) == 0u, "cancel not 64B aligned");
  CHECK_TRUE(arena.h_mailbox != nullptr && arena.d_mailbox != nullptr, "mailbox pointers null");
  CHECK_TRUE(arena.h_cancel  != nullptr && arena.d_cancel  != nullptr, "cancel pointers null");

  const auto& c = arena.caps;
  std::printf("  dev=%d sm=%d integrated=%d pageableAccess=%d hostPT=%d hostNativeAtomic=%d unifiedAddr=%d\n",
              c.device_id, c.sm_count, c.integrated_soc, c.pageable_memory_access,
              c.pageable_uses_host_pt, c.host_native_atomic, c.unified_addressing);
  std::printf("  Mailbox=%zu B (32 slots x 3 engines x K_max=63), CancelMask=%zu B, GPU VRAM=0 B\n",
              sizeof(GlimmerCoherentSuffixMailbox), sizeof(GlimmerCoherentCancelMask));
  std::printf("  PASS\n");
}

// =============================================================================
// Test 2: Live C2C Mailbox Coherence, Trio Longest-Match Arbitration & Guards
// =============================================================================
static void test_trio_arbitration_and_guards(GlimmerGraceCoherentArena& arena, cudaStream_t stream) {
  std::printf("[Test 2] Trio Longest-Match Arbitration (Suffix256K vs AlphaSAM vs Corpus, K=63) & Safety Guards...\n");

  int32_t *d_anchor = nullptr, *d_pos0 = nullptr, *d_draft = nullptr, *d_len = nullptr, *d_bypass = nullptr;
  GlimmerGracePollMeta* d_meta = nullptr;
  CUDA_CHECK(cudaMalloc(&d_anchor, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_pos0,   sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_draft,  kTokenBufLen * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_len,    sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_bypass, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_meta,   sizeof(GlimmerGracePollMeta)));

  const int32_t anchor0 = 42123;
  const int32_t pos0    = 102400;  // 100K context!
  CUDA_CHECK(cudaMemcpy(d_anchor, &anchor0, sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos0,   &pos0,    sizeof(int32_t), cudaMemcpyHostToDevice));

  arena.h_mailbox->host_clear_slot(0);

  // Publish all 3 engines directly to host mapped memory (0 cudaMemcpy!)
  int32_t suf_toks[kMaxDraftK];
  int32_t alp_toks[kMaxDraftK];
  int32_t crp_toks[15];
  for (int i = 0; i < kMaxDraftK; ++i) {
    suf_toks[i] = 10000 + i * 3;
    alp_toks[i] = 50000 + i * 7;
  }
  for (int i = 0; i < 15; ++i) crp_toks[i] = 90000 + i;

  // 2A: AlphaSAM has match_len=24 > Suffix256K(12) > Corpus(8) -> AlphaSAM MUST win with all 63 tokens!
  const uint32_t seq_s = arena.h_mailbox->host_publish(
      0, 0, anchor0, pos0, suf_toks, 63, 12, 63, GLIMMER_GRACE_SRC_SUFFIX_256K, GLIMMER_GRACE_FLAG_DEEP_GT4K, 98000u, 0);
  const uint32_t seq_a = arena.h_mailbox->host_publish(
      0, 1, anchor0, pos0, alp_toks, 63, 24, 63, GLIMMER_GRACE_SRC_ALPHA_SAM, GLIMMER_GRACE_FLAG_RENAMED, 4096u, 0);
  const uint32_t seq_c = arena.h_mailbox->host_publish(
      0, 2, anchor0, pos0, crp_toks, 15, 8,  15, GLIMMER_GRACE_SRC_CORPUS, GLIMMER_GRACE_FLAG_TURN1_COLD, 1200u, 0);
  (void)seq_s; (void)seq_c;

  k_glimmer_poll_grace_mailbox<<<1, 32, 0, stream>>>(
      arena.d_mailbox, nullptr, d_anchor, d_pos0, 1, kMaxDraftK, kTokenBufLen,
      6, 4, d_draft, d_len, d_bypass, nullptr, 0, 0, d_meta);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  int32_t h_draft[kTokenBufLen] = {};
  int32_t h_len = 0, h_bypass = 0;
  GlimmerGracePollMeta h_meta{};
  CUDA_CHECK(cudaMemcpy(h_draft,  d_draft,  sizeof(h_draft), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_len,   d_len,    sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_bypass,d_bypass, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_meta,  d_meta,   sizeof(h_meta),  cudaMemcpyDeviceToHost));

  CHECK_TRUE(h_len == 63, "2A: expected draft_len == 63");
  CHECK_TRUE(h_bypass == 1, "2A: expected bypass == 1");
  CHECK_TRUE(h_meta.source_id == GLIMMER_GRACE_SRC_ALPHA_SAM, "2A: expected AlphaSAM winner");
  CHECK_TRUE(h_meta.match_len == 24, "2A: expected match_len == 24");
  CHECK_TRUE(h_meta.dflash_if_val == 0u, "2A: expected dflash_if_val == 0");
  CHECK_TRUE(arena.h_mailbox->host_load_consumed(0, 1) == seq_a, "2A: GPU seq_consumed feedback mismatch");
  for (int i = 0; i < 63; ++i) {
    CHECK_TRUE(h_draft[i] == alp_toks[i], "2A: AlphaSAM draft token mismatch");
  }

  // 2B: Suffix256K publishes deeper match_len=36 -> Suffix256K MUST take over (0 cudaMemcpy!)
  const uint32_t seq_s2 = arena.h_mailbox->host_publish(
      0, 0, anchor0, pos0, suf_toks, 63, 36, 63, GLIMMER_GRACE_SRC_SUFFIX_256K, GLIMMER_GRACE_FLAG_DEEP_GT4K, 100000u, 0);
  k_glimmer_poll_grace_mailbox<<<1, 32, 0, stream>>>(
      arena.d_mailbox, nullptr, d_anchor, d_pos0, 1, kMaxDraftK, kTokenBufLen,
      6, 4, d_draft, d_len, d_bypass, nullptr, 0, 0, d_meta);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(h_draft, d_draft, sizeof(h_draft), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_meta, d_meta,  sizeof(h_meta),  cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_meta.source_id == GLIMMER_GRACE_SRC_SUFFIX_256K, "2B: expected Suffix256K winner");
  CHECK_TRUE(h_meta.match_len == 36, "2B: expected match_len == 36");
  CHECK_TRUE(arena.h_mailbox->host_load_consumed(0, 0) == seq_s2, "2B: seq_consumed[0] mismatch");
  for (int i = 0; i < 63; ++i) {
    CHECK_TRUE(h_draft[i] == suf_toks[i], "2B: Suffix256K draft token mismatch");
  }

  // 2C: Stale anchor rejection (anchor changes on GPU, CPU hasn't caught up yet)
  const int32_t anchor_new = 99999;
  CUDA_CHECK(cudaMemcpy(d_anchor, &anchor_new, sizeof(int32_t), cudaMemcpyHostToDevice));
  k_glimmer_poll_grace_mailbox<<<1, 32, 0, stream>>>(
      arena.d_mailbox, nullptr, d_anchor, d_pos0, 1, kMaxDraftK, kTokenBufLen,
      6, 4, d_draft, d_len, d_bypass, nullptr, 0, 0, d_meta);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(&h_len,  d_len,  sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_meta, d_meta, sizeof(h_meta),  cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_len == 0 && h_meta.bypass_dflash == 0 && h_meta.dflash_if_val == 1u, "2C: stale anchor not rejected");
  CHECK_TRUE(h_meta.stale_skips == 3u, "2C: expected 3 stale skips across 3 channels");

  // 2D: Out-of-vocab token guard (>= 202048 MUST be rejected!)
  arena.h_mailbox->host_clear_slot(0);
  int32_t bad_toks[15];
  for (int i = 0; i < 15; ++i) bad_toks[i] = 100 + i;
  bad_toks[12] = kVocabSize;  // OOB!
  arena.h_mailbox->host_publish(
      0, 0, anchor_new, pos0, bad_toks, 15, 20, 15, GLIMMER_GRACE_SRC_SUFFIX_256K);
  k_glimmer_poll_grace_mailbox<<<1, 32, 0, stream>>>(
      arena.d_mailbox, nullptr, d_anchor, d_pos0, 1, 15, kTokenBufLen,
      6, 4, d_draft, d_len, d_bypass, nullptr, 0, 0, d_meta);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(&h_len, d_len, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_len == 0, "2D: out-of-vocab token >= 202048 MUST be rejected!");

  CUDA_CHECK(cudaFree(d_anchor));
  CUDA_CHECK(cudaFree(d_pos0));
  CUDA_CHECK(cudaFree(d_draft));
  CUDA_CHECK(cudaFree(d_len));
  CUDA_CHECK(cudaFree(d_bypass));
  CUDA_CHECK(cudaFree(d_meta));
  std::printf("  PASS (AlphaSAM/Suffix256K/Corpus arbitration + K=63 + stale/OOB guards verified)\n");
}

// =============================================================================
// Test 3: Full B=32 Heterogeneous Batch Poll + GPU 4K SAM Merge + Tip Ext (K=15->63)
// =============================================================================
static void test_batch32_merge_and_tip_ext(GlimmerGraceCoherentArena& arena, cudaStream_t stream) {
  std::printf("[Test 3] Full B=32 Heterogeneous Poll + GPU 4K SAM Merge + Tip Extension (K=15->63)...\n");

  constexpr int32_t B = kMaxSlots;
  std::vector<int32_t> h_slot_ids(B), h_anchors(B), h_pos0(B), h_gpu_mlen(B), h_bypass(B), h_len(B);
  std::vector<int32_t> h_draft(B * kTokenBufLen, 0);

  for (int32_t b = 0; b < B; ++b) {
    arena.h_mailbox->host_clear_slot(b);
    h_slot_ids[b] = b;
    h_anchors[b]  = 1000 + b * 17;
    h_pos0[b]     = 5000 + b * 100;

    if (b % 4 == 0) {
      // GPU 4K SAM has match_len=20, Grace has match_len=12 -> GPU SAM MUST be preserved!
      h_bypass[b]   = 1;
      h_len[b]      = 15;
      h_gpu_mlen[b] = 20;
      for (int i = 0; i < 15; ++i) h_draft[b * kTokenBufLen + i] = 77700 + b * 16 + i;
      int32_t gtok[15];
      for (int i = 0; i < 15; ++i) gtok[i] = 30000 + b * 16 + i;
      arena.h_mailbox->host_publish(b, 0, h_anchors[b], h_pos0[b], gtok, 15, 12, 15, GLIMMER_GRACE_SRC_SUFFIX_256K);
    } else if (b % 4 == 1) {
      // GPU 4K SAM has match_len=8, Grace Suffix256K has match_len=40 (K=63) -> Grace MUST overwrite!
      h_bypass[b]   = 1;
      h_len[b]      = 15;
      h_gpu_mlen[b] = 8;
      int32_t gtok[63];
      for (int i = 0; i < 63; ++i) gtok[i] = 40000 + b * 64 + i;
      arena.h_mailbox->host_publish(b, 0, h_anchors[b], h_pos0[b], gtok, 63, 40, 63, GLIMMER_GRACE_SRC_SUFFIX_256K, GLIMMER_GRACE_FLAG_DEEP_GT4K);
    } else if (b % 4 == 2) {
      // GPU SAM missed, Grace Corpus Turn-1 cold hit (K=32) -> Grace adopts!
      h_bypass[b]   = 0;
      h_len[b]      = 0;
      h_gpu_mlen[b] = 0;
      int32_t gtok[32];
      for (int i = 0; i < 32; ++i) gtok[i] = 60000 + b * 64 + i;
      arena.h_mailbox->host_publish(b, 2, h_anchors[b], -1, gtok, 32, 16, 32, GLIMMER_GRACE_SRC_CORPUS, GLIMMER_GRACE_FLAG_TURN1_COLD);
    } else {
      // Both miss
      h_bypass[b]   = 0;
      h_len[b]      = 0;
      h_gpu_mlen[b] = 0;
    }
  }

  int32_t *d_sids, *d_anc, *d_pos, *d_gml, *d_byp, *d_len, *d_drf, *d_add;
  GlimmerGracePollMeta* d_meta;
  CUDA_CHECK(cudaMalloc(&d_sids, B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_anc,  B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_pos,  B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_gml,  B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_byp,  B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_len,  B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_drf,  B * kTokenBufLen * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_add,  B * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_meta, B * sizeof(GlimmerGracePollMeta)));

  CUDA_CHECK(cudaMemcpy(d_sids, h_slot_ids.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_anc,  h_anchors.data(),  B * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos,  h_pos0.data(),     B * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gml,  h_gpu_mlen.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_byp,  h_bypass.data(),   B * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_len,  h_len.data(),      B * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_drf,  h_draft.data(),    B * kTokenBufLen * sizeof(int32_t), cudaMemcpyHostToDevice));

  k_glimmer_poll_grace_mailbox<<<B, 32, 0, stream>>>(
      arena.d_mailbox, d_sids, d_anc, d_pos, B, kMaxDraftK, kTokenBufLen,
      6, 4, d_drf, d_len, d_byp, d_gml, /*merge_with_existing=*/1, 0, d_meta);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<GlimmerGracePollMeta> h_meta(B);
  CUDA_CHECK(cudaMemcpy(h_draft.data(),  d_drf,  B * kTokenBufLen * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_len.data(),    d_len,  B * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bypass.data(), d_byp,  B * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_meta.data(),   d_meta, B * sizeof(GlimmerGracePollMeta), cudaMemcpyDeviceToHost));

  for (int32_t b = 0; b < B; ++b) {
    if (b % 4 == 0) {
      CHECK_TRUE(h_meta[b].grace_won == 0u && h_bypass[b] == 1 && h_len[b] == 15, "B32: GPU SAM should be preserved");
      for (int i = 0; i < 15; ++i) CHECK_TRUE(h_draft[b * kTokenBufLen + i] == 77700 + b * 16 + i, "B32: GPU SAM token corrupted");
    } else if (b % 4 == 1) {
      CHECK_TRUE(h_meta[b].grace_won == 1u && h_len[b] == 63 && h_meta[b].source_id == GLIMMER_GRACE_SRC_SUFFIX_256K, "B32: Grace Suffix256K should win");
      for (int i = 0; i < 63; ++i) CHECK_TRUE(h_draft[b * kTokenBufLen + i] == 40000 + b * 64 + i, "B32: Suffix256K token mismatch");
    } else if (b % 4 == 2) {
      CHECK_TRUE(h_meta[b].grace_won == 1u && h_len[b] == 32 && h_meta[b].source_id == GLIMMER_GRACE_SRC_CORPUS, "B32: Corpus should win");
      for (int i = 0; i < 32; ++i) CHECK_TRUE(h_draft[b * kTokenBufLen + i] == 60000 + b * 64 + i, "B32: Corpus token mismatch");
    } else {
      CHECK_TRUE(h_meta[b].grace_won == 0u && h_bypass[b] == 0 && h_len[b] == 0, "B32: expected miss");
    }
  }

  // Test Tip Extension on slot 0 (currently len=15, tip_tok = 77700 + 14 = 77714) -> extend to K=63!
  int32_t tip_toks[48];
  for (int i = 0; i < 48; ++i) tip_toks[i] = 120000 + i;
  arena.h_mailbox->host_publish(
      0, 1, /*tip_anchor=*/77714, /*tip_pos=*/h_pos0[0] + 15, tip_toks, 48, 18, 48,
      GLIMMER_GRACE_SRC_ALPHA_SAM, GLIMMER_GRACE_FLAG_TIP_EXT | GLIMMER_GRACE_FLAG_RENAMED);

  k_glimmer_grace_extend_tip<<<B, 32, 0, stream>>>(
      arena.d_mailbox, d_sids, d_pos, B, kMaxDraftK, kTokenBufLen, 6, d_drf, d_len, d_add);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<int32_t> h_add(B, 0);
  CUDA_CHECK(cudaMemcpy(h_draft.data(), d_drf, B * kTokenBufLen * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_len.data(),   d_len, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_add.data(),   d_add, B * sizeof(int32_t), cudaMemcpyDeviceToHost));

  CHECK_TRUE(h_add[0] == 48 && h_len[0] == 63, "TipExt: slot 0 should extend 15 -> 63!");
  for (int i = 0; i < 15; ++i) CHECK_TRUE(h_draft[i] == 77700 + i, "TipExt: base 15 tokens altered");
  for (int i = 0; i < 48; ++i) CHECK_TRUE(h_draft[15 + i] == 120000 + i, "TipExt: extended 48 tokens mismatch");

  CUDA_CHECK(cudaFree(d_sids)); CUDA_CHECK(cudaFree(d_anc));  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_gml));  CUDA_CHECK(cudaFree(d_byp));  CUDA_CHECK(cudaFree(d_len));
  CUDA_CHECK(cudaFree(d_drf));  CUDA_CHECK(cudaFree(d_add));  CUDA_CHECK(cudaFree(d_meta));
  std::printf("  PASS (all 32 slots + GPU SAM merge + K=15->63 tip extension 100%% bit-exact)\n");
}

// =============================================================================
// Test 4: Captured CUDA Graph Replay with Live CPU Updates (0 cudaMemcpy!)
//         + Concurrent CPU Writer vs GPU Reader Tear-Free Stress Test
// =============================================================================
static void test_captured_graph_c2c_and_stress(GlimmerGraceCoherentArena& arena, cudaStream_t stream) {
  std::printf("[Test 4] Captured CUDA Graph Live C2C Replay (0 cudaMemcpy!) & Concurrent Tear-Free Stress...\n");

  int32_t *d_anc, *d_draft, *d_len, *d_byp;
  GlimmerGracePollMeta* d_meta;
  CUDA_CHECK(cudaMalloc(&d_anc,   sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_draft, kTokenBufLen * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_len,   sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_byp,   sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_meta,  sizeof(GlimmerGracePollMeta)));

  const int32_t anc = 55555;
  CUDA_CHECK(cudaMemcpy(d_anc, &anc, sizeof(int32_t), cudaMemcpyHostToDevice));
  arena.h_mailbox->host_clear_slot(0);

  // Capture k_glimmer_poll_grace_mailbox ONCE into a CUDA Graph!
  cudaGraph_t     g    = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  k_glimmer_poll_grace_mailbox<<<1, 32, 0, stream>>>(
      arena.d_mailbox, nullptr, d_anc, nullptr, 1, kMaxDraftK, kTokenBufLen,
      6, 4, d_draft, d_len, d_byp, nullptr, 0, 0, d_meta);
  CUDA_CHECK(cudaStreamEndCapture(stream, &g));
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
  CUDA_CHECK(cudaGraphDestroy(g));

  // Replay the SAME captured graph 100 times while CPU writes fresh tokens with ZERO cudaMemcpy!
  int32_t h_draft[kTokenBufLen] = {};
  int32_t h_len = 0;
  for (int iter = 0; iter < 100; ++iter) {
    int32_t pat[kMaxDraftK];
    const int32_t k_now = 15 + (iter % 49);  // varies 15..63!
    const int32_t ch    = iter % 3;
    const int32_t src   = ch + 1;
    arena.h_mailbox->host_clear_slot(0);
    for (int i = 0; i < k_now; ++i) pat[i] = ((iter * 131 + i * 7) % 199000) + 1;
    arena.h_mailbox->host_publish(0, ch, anc, -1, pat, k_now, 10 + (iter % 20), k_now, src);

    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&h_len,  d_len,   sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_draft, d_draft, k_now * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_len == k_now, "GraphReplay: len mismatch");
    for (int i = 0; i < k_now; ++i) {
      CHECK_TRUE(h_draft[i] == pat[i], "GraphReplay: bit-exact mismatch across C2C");
    }
  }

  // 4A: Extreme back-to-back CPU hammering (~100M writes/s): proves 0 torn reads even under saturation!
  arena.h_mailbox->host_clear_slot(0);
  {
    std::atomic<bool> stop_writer{false};
    std::atomic<uint64_t> cpu_writes{0};
    std::thread writer([&]() {
      int32_t pat[kMaxDraftK];
      uint32_t gen = 1;
      while (!stop_writer.load(std::memory_order_relaxed)) {
        const int32_t base = static_cast<int32_t>((gen % 3000u) * 64u);  // strictly < 200,000!
        for (int i = 0; i < kMaxDraftK; ++i) pat[i] = base + i;
        arena.h_mailbox->host_publish(0, 0, anc, -1, pat, kMaxDraftK, 20, kMaxDraftK, GLIMMER_GRACE_SRC_SUFFIX_256K);
        ++gen;
        cpu_writes.fetch_add(1, std::memory_order_relaxed);
      }
    });

    int hits = 0, skips = 0;
    for (int r = 0; r < 200; ++r) {
      CUDA_CHECK(cudaGraphLaunch(exec, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(&h_len, d_len, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (h_len > 0) {
        CHECK_TRUE(h_len == kMaxDraftK, "Stress4A: unexpected partial length");
        CUDA_CHECK(cudaMemcpy(h_draft, d_draft, kMaxDraftK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const int32_t base = h_draft[0];
        CHECK_TRUE((base % 64) == 0, "Stress4A: TORN READ detected in token[0]!");
        for (int i = 1; i < kMaxDraftK; ++i) {
          CHECK_TRUE(h_draft[i] == base + i, "Stress4A: TORN READ detected across K=63 payload!");
        }
        ++hits;
      } else {
        ++skips;
      }
    }
    stop_writer.store(true, std::memory_order_relaxed);
    writer.join();
    std::printf("  4A saturation stress: cpu_writes=%llu, gpu_hits=%d, clean_skips=%d, torn_reads=0\n",
                static_cast<unsigned long long>(cpu_writes.load()), hits, skips);
  }

  // 4B: High-rate live streaming writer (~20 kHz, 1000x faster than real 20-50 Hz Glimmer rounds):
  // proves BOTH high coherent hit rate AND 0 torn reads!
  arena.h_mailbox->host_clear_slot(0);
  {
    std::atomic<bool> stop_writer{false};
    std::atomic<uint64_t> cpu_writes{0};
    std::thread writer([&]() {
      int32_t pat[kMaxDraftK];
      uint32_t gen = 1;
      while (!stop_writer.load(std::memory_order_relaxed)) {
        const int32_t base = static_cast<int32_t>((gen % 3000u) * 64u);
        for (int i = 0; i < kMaxDraftK; ++i) pat[i] = base + i;
        arena.h_mailbox->host_publish(0, 0, anc, -1, pat, kMaxDraftK, 20, kMaxDraftK, GLIMMER_GRACE_SRC_SUFFIX_256K);
        ++gen;
        cpu_writes.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    });

    // Wait for first publish before polling
    while (cpu_writes.load(std::memory_order_acquire) == 0) std::this_thread::yield();

    int hits = 0, skips = 0;
    for (int r = 0; r < 200; ++r) {
      CUDA_CHECK(cudaGraphLaunch(exec, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(&h_len, d_len, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (h_len > 0) {
        CHECK_TRUE(h_len == kMaxDraftK, "Stress4B: unexpected partial length");
        CUDA_CHECK(cudaMemcpy(h_draft, d_draft, kMaxDraftK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const int32_t base = h_draft[0];
        CHECK_TRUE((base % 64) == 0, "Stress4B: TORN READ detected in token[0]!");
        for (int i = 1; i < kMaxDraftK; ++i) {
          CHECK_TRUE(h_draft[i] == base + i, "Stress4B: TORN READ detected across K=63 payload!");
        }
        ++hits;
      } else {
        ++skips;
      }
    }
    stop_writer.store(true, std::memory_order_relaxed);
    writer.join();
    std::printf("  4B live 20 kHz stress: cpu_writes=%llu, gpu_hits=%d/200, clean_skips=%d, torn_reads=0\n",
                static_cast<unsigned long long>(cpu_writes.load()), hits, skips);
    CHECK_TRUE(hits >= 150, "Stress4B: expected >= 75% coherent hit rate at 20 kHz!");
  }

  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaFree(d_anc));  CUDA_CHECK(cudaFree(d_draft));
  CUDA_CHECK(cudaFree(d_len));  CUDA_CHECK(cudaFree(d_byp));
  CUDA_CHECK(cudaFree(d_meta));
  std::printf("  PASS\n");
}

// =============================================================================
// Test 5: Conditional CUDA 12.4+/13.0 WHILE + IF Graph:
//         DFlash-2 Bypass + Live 0-us C2C SSE Disconnect Cancel + K-Way Sibling Abort
// =============================================================================
static void test_conditional_while_and_cancel(GlimmerGraceCoherentArena& arena, cudaStream_t stream) {
  std::printf("[Test 5] Conditional CUDA WHILE+IF Graph: DFlash-2 Bypass + Live 0-us C2C Cancel + K-Way Sibling Abort...\n");

  // 5D First: Batched B=32 coherent cancel mask propagation
  {
    int32_t *d_stops = nullptr;
    CUDA_CHECK(cudaMalloc(&d_stops, kMaxSlots * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_stops, 0, kMaxSlots * sizeof(int32_t)));
    cancel_mask_reset_burst(arena.h_cancel, 0xFFFFFFFFu);
    cancel_mask_cancel_slot(arena.h_cancel, 3);
    cancel_mask_cancel_slot(arena.h_cancel, 17);
    cancel_mask_cancel_slot(arena.h_cancel, 31);
    k_glimmer_poll_cancel_batch<<<1, 32, 0, stream>>>(arena.d_cancel, nullptr, kMaxSlots, d_stops);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t h_stops[kMaxSlots] = {};
    CUDA_CHECK(cudaMemcpy(h_stops, d_stops, sizeof(h_stops), cudaMemcpyDeviceToHost));
    for (int s = 0; s < kMaxSlots; ++s) {
      const int expected = (s == 3 || s == 17 || s == 31) ? 1 : 0;
      CHECK_TRUE(h_stops[s] == expected, "BatchCancel: slot stop flag mismatch");
    }
    CUDA_CHECK(cudaFree(d_stops));
  }

  // 5C: K-Way Sibling Group Completion (slots {0,1,2,3}, slot 2 finishes -> {0,1,3} abort!)
  {
    GlimmerWhileDecideState* d_ws = nullptr;
    int32_t* d_stops = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, sizeof(GlimmerWhileDecideState)));
    CUDA_CHECK(cudaMalloc(&d_stops, 4 * sizeof(int32_t)));
    GlimmerWhileDecideState h_ws{};
    h_ws.max_steps = 100;
    CUDA_CHECK(cudaMemcpy(d_ws, &h_ws, sizeof(h_ws), cudaMemcpyHostToDevice));
    int32_t stops4[4] = {0, 0, 1, 0};  // branch 2 hits EOS!
    CUDA_CHECK(cudaMemcpy(d_stops, stops4, sizeof(stops4), cudaMemcpyHostToDevice));

    cancel_mask_reset_burst(arena.h_cancel, 0x0Fu);
    cancel_mask_register_kway_group(arena.h_cancel, 0, 0x0Fu);

    k_glimmer_while_decide<<<1, 32, 0, stream>>>(d_ws, arena.d_cancel, nullptr, d_stops, 4, 0, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&h_ws, d_ws, sizeof(h_ws), cudaMemcpyDeviceToHost));

    CHECK_TRUE(h_ws.still_running == 0u, "KWay: loop should stop immediately");
    CHECK_TRUE(h_ws.last_reason == GLIMMER_CANCEL_KWAY_SIBLING, "KWay: reason mismatch");
    CHECK_TRUE(h_ws.aborted_bits == 0x0Bu, "KWay: sibling bits {0,1,3} should be aborted");
    CHECK_TRUE(__atomic_load_n(&arena.h_cancel->gpu_aborted_bits, __ATOMIC_ACQUIRE) == 0x0Bu, "KWay: coherent feedback mismatch");
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_stops));
  }

#if GLIMMER_HAS_COND_GRAPH
  // 5A & 5B: Full Conditional CUDA 13.0 WHILE + IF Graph!
  GlimmerWhileDecideState* d_ws = nullptr;
  int32_t *d_anc = nullptr, *d_draft = nullptr, *d_len = nullptr, *d_byp = nullptr, *d_dflash_runs = nullptr;
  uint64_t* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ws, sizeof(GlimmerWhileDecideState)));
  CUDA_CHECK(cudaMalloc(&d_anc, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_draft, kTokenBufLen * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_len, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_byp, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_dflash_runs, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint64_t)));

  const int32_t anc = 7777;
  CUDA_CHECK(cudaMemcpy(d_anc, &anc, sizeof(int32_t), cudaMemcpyHostToDevice));

  auto run_cond_graph_case = [&](int32_t max_steps, uint64_t delay_ns, bool publish_hit, bool live_host_cancel) {
    CUDA_CHECK(cudaMemset(d_dflash_runs, 0, sizeof(int32_t)));
    arena.h_mailbox->host_clear_slot(0);
    if (publish_hit) {
      int32_t pat[15];
      for (int i = 0; i < 15; ++i) pat[i] = 2000 + i;
      arena.h_mailbox->host_publish(0, 0, anc, -1, pat, 15, 16, 15, GLIMMER_GRACE_SRC_SUFFIX_256K);
    }
    cancel_mask_reset_burst(arena.h_cancel, 1u);

    cudaGraph_t root_g = nullptr;
    CUDA_CHECK(cudaGraphCreate(&root_g, 0));
    CondHandle_t h_while = 0, h_dflash = 0;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_while,  root_g, 0u, 0u));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_dflash, root_g, 1u, 0u));

    // Seed node
    cudaGraphNode_t n_seed = nullptr;
    {
      GlimmerWhileDecideState*   a_ws = d_ws;
      GlimmerCoherentCancelMask* a_cm = arena.d_cancel;
      int32_t                    a_ms = max_steps;
      CondHandle_t               a_hw = h_while;
      void* args[] = {&a_ws, &a_cm, &a_ms, &a_hw};
      cudaKernelNodeParams kp{};
      kp.func = reinterpret_cast<void*>(k_glimmer_while_seed_coherent);
      kp.gridDim = dim3(1, 1, 1); kp.blockDim = dim3(32, 1, 1); kp.kernelParams = args;
      CUDA_CHECK(cudaGraphAddKernelNode(&n_seed, root_g, nullptr, 0, &kp));
    }

    // WHILE(h_while) node
    cudaGraphNode_t n_while = nullptr;
    cudaGraph_t while_body = nullptr;
    {
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeConditional;
      np.conditional.handle = h_while;
      np.conditional.type = cudaGraphCondTypeWhile;
      np.conditional.size = 1;
      CUDA_CHECK(detail::graph_add_node_compat(&n_while, root_g, &n_seed, 1, &np));
      while_body = np.conditional.phGraph_out[0];
    }

    // Body node 1: k_glimmer_poll_grace_mailbox -> sets h_dflash (0=bypass, 1=run DFlash)
    cudaGraphNode_t n_poll = nullptr;
    {
      GlimmerCoherentSuffixMailbox* a_mb   = arena.d_mailbox;
      const int32_t*                a_sids = nullptr;
      const int32_t*                a_anc  = d_anc;
      const int32_t*                a_pos  = nullptr;
      int32_t                       a_B    = 1;
      int32_t                       a_mk   = 15;
      int32_t                       a_str  = kTokenBufLen;
      int32_t                       a_mh   = 6;
      int32_t                       a_mm   = 4;
      int32_t*                      a_drf  = d_draft;
      int32_t*                      a_len  = d_len;
      int32_t*                      a_byp  = d_byp;
      const int32_t*                a_eml  = nullptr;
      int32_t                       a_mrg  = 0;
      CondHandle_t                  a_if   = h_dflash;
      GlimmerGracePollMeta*         a_meta = nullptr;
      void* args[] = {&a_mb, &a_sids, &a_anc, &a_pos, &a_B, &a_mk, &a_str, &a_mh, &a_mm,
                      &a_drf, &a_len, &a_byp, &a_eml, &a_mrg, &a_if, &a_meta};
      cudaKernelNodeParams kp{};
      kp.func = reinterpret_cast<void*>(k_glimmer_poll_grace_mailbox);
      kp.gridDim = dim3(1, 1, 1); kp.blockDim = dim3(32, 1, 1); kp.kernelParams = args;
      CUDA_CHECK(cudaGraphAddKernelNode(&n_poll, while_body, nullptr, 0, &kp));
    }

    // Body node 2: IF(h_dflash) -> runs dummy DFlash counter ONLY on mailbox miss!
    cudaGraphNode_t n_if = nullptr;
    cudaGraph_t if_body = nullptr;
    {
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeConditional;
      np.conditional.handle = h_dflash;
      np.conditional.type = cudaGraphCondTypeIf;
      np.conditional.size = 1;
      CUDA_CHECK(detail::graph_add_node_compat(&n_if, while_body, &n_poll, 1, &np));
      if_body = np.conditional.phGraph_out[0];
    }
    {
      int32_t* a_cnt = d_dflash_runs;
      void* args[] = {&a_cnt};
      cudaKernelNodeParams kp{};
      kp.func = reinterpret_cast<void*>(k_test_dflash_dummy_counter);
      kp.gridDim = dim3(1, 1, 1); kp.blockDim = dim3(32, 1, 1); kp.kernelParams = args;
      cudaGraphNode_t n_df = nullptr;
      CUDA_CHECK(cudaGraphAddKernelNode(&n_df, if_body, nullptr, 0, &kp));
    }

    // Body node 3: Delay kernel (simulates 52L verify pass latency in cancel test)
    cudaGraphNode_t n_delay = nullptr;
    {
      uint64_t a_ns = delay_ns;
      volatile uint64_t* a_sk = d_sink;
      void* args[] = {&a_ns, &a_sk};
      cudaKernelNodeParams kp{};
      kp.func = reinterpret_cast<void*>(k_test_gpu_delay_ns);
      kp.gridDim = dim3(1, 1, 1); kp.blockDim = dim3(32, 1, 1); kp.kernelParams = args;
      CUDA_CHECK(cudaGraphAddKernelNode(&n_delay, while_body, &n_if, 1, &kp));
    }

    // Body node 4: k_glimmer_while_decide (polls GlimmerCoherentCancelMask via ld.acquire.sys!)
    {
      GlimmerWhileDecideState*   a_ws  = d_ws;
      GlimmerCoherentCancelMask* a_cm  = arena.d_cancel;
      const int32_t*             a_byp = d_byp;
      const int32_t*             a_stp = nullptr;
      int32_t                    a_B   = 1;
      CondHandle_t               a_hw  = h_while;
      const int32_t*             a_sid = nullptr;
      void* args[] = {&a_ws, &a_cm, &a_byp, &a_stp, &a_B, &a_hw, &a_sid};
      cudaKernelNodeParams kp{};
      kp.func = reinterpret_cast<void*>(k_glimmer_while_decide);
      kp.gridDim = dim3(1, 1, 1); kp.blockDim = dim3(32, 1, 1); kp.kernelParams = args;
      cudaGraphNode_t n_dec = nullptr;
      CUDA_CHECK(cudaGraphAddKernelNode(&n_dec, while_body, &n_delay, 1, &kp));
    }

    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, root_g, 0));
    CUDA_CHECK(cudaGraphDestroy(root_g));

    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaGraphLaunch(exec, stream));

    uint32_t step_at_cancel = 0;
    if (live_host_cancel) {
      // Wait coherently on CPU until GPU executes >= 5 steps, then fire 0-us C2C SSE cancel!
      while (true) {
        const uint32_t s = __atomic_load_n(&arena.h_cancel->gpu_steps_done, __ATOMIC_ACQUIRE);
        if (s >= 5u) {
          step_at_cancel = s;
          cancel_mask_cancel_slot(arena.h_cancel, 0);  // ZERO cudaMemcpy!
          break;
        }
        std::this_thread::yield();
      }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    GlimmerWhileDecideState h_ws{};
    int32_t h_df_runs = 0;
    CUDA_CHECK(cudaMemcpy(&h_ws, d_ws, sizeof(h_ws), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_df_runs, d_dflash_runs, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaGraphExecDestroy(exec));

    if (!live_host_cancel) {
      CHECK_TRUE(h_ws.step_counter == max_steps, "5A: step count mismatch");
      if (publish_hit) {
        CHECK_TRUE(h_df_runs == 0 && h_ws.grace_bypass_cnt == max_steps, "5A: Grace hit MUST bypass DFlash-2 100%!");
      } else {
        CHECK_TRUE(h_df_runs == max_steps && h_ws.dflash_run_cnt == max_steps, "5A: Grace miss MUST run DFlash-2!");
      }
    } else {
      const uint32_t final_steps = static_cast<uint32_t>(h_ws.step_counter);
      const uint32_t reason      = __atomic_load_n(&arena.h_cancel->gpu_abort_reason, __ATOMIC_ACQUIRE);
      std::printf("  5B Live 0-us SSE Cancel: cancelled at step=%u -> GPU exited at step=%u / %d in %.2f ms (reason=%u)\n",
                  step_at_cancel, final_steps, max_steps, elapsed_ms, reason);
      CHECK_TRUE(final_steps < 50u, "5B: GPU failed to abort promptly on C2C cancel!");
      CHECK_TRUE(reason == GLIMMER_CANCEL_HOST_SLOT, "5B: expected GLIMMER_CANCEL_HOST_SLOT");
      CHECK_TRUE(final_steps - step_at_cancel <= 4u, "5B: cancel latency exceeded 4 steps");
    }
  };

  run_cond_graph_case(/*max_steps=*/6,    /*delay_ns=*/1000ULL,   /*publish_hit=*/true,  /*live_cancel=*/false);
  run_cond_graph_case(/*max_steps=*/4,    /*delay_ns=*/1000ULL,   /*publish_hit=*/false, /*live_cancel=*/false);
  // 2000 steps x 200 us = 400 ms full burst; live host cancel at step 5 aborts in ~1.2 ms!
  run_cond_graph_case(/*max_steps=*/2000, /*delay_ns=*/200000ULL, /*publish_hit=*/true,  /*live_cancel=*/true);

  CUDA_CHECK(cudaFree(d_ws));    CUDA_CHECK(cudaFree(d_anc));
  CUDA_CHECK(cudaFree(d_draft)); CUDA_CHECK(cudaFree(d_len));
  CUDA_CHECK(cudaFree(d_byp));   CUDA_CHECK(cudaFree(d_dflash_runs));
  CUDA_CHECK(cudaFree(d_sink));
#else
  std::printf("  (Conditional CUDA Graph requires CUDA >= 12.4; skipped 5A/5B)\n");
#endif
  std::printf("  PASS\n");
}

// =============================================================================
// Test 6: Captured CUDA Graph Latency Microbenchmark (< 2 us kernel / < 5 us!)
// =============================================================================
static void bench_c2c_latency(GlimmerGraceCoherentArena& arena, cudaStream_t stream) {
  std::printf("[Test 6] GB10 NVLink-C2C Captured Graph Microbenchmark...\n");

  int32_t *d_anc, *d_draft, *d_len, *d_byp;
  GlimmerWhileDecideState* d_ws;
  CUDA_CHECK(cudaMalloc(&d_anc,   kMaxSlots * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_draft, kMaxSlots * kTokenBufLen * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_len,   kMaxSlots * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_byp,   kMaxSlots * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ws,    sizeof(GlimmerWhileDecideState)));

  std::vector<int32_t> h_anc(kMaxSlots, 12345);
  CUDA_CHECK(cudaMemcpy(d_anc, h_anc.data(), kMaxSlots * sizeof(int32_t), cudaMemcpyHostToDevice));

  int32_t pat[kMaxDraftK];
  for (int i = 0; i < kMaxDraftK; ++i) pat[i] = 5000 + i;
  for (int s = 0; s < kMaxSlots; ++s) {
    arena.h_mailbox->host_clear_slot(s);
    arena.h_mailbox->host_publish(s, 0, 12345, -1, pat, kMaxDraftK, 32, kMaxDraftK, GLIMMER_GRACE_SRC_SUFFIX_256K);
    arena.h_mailbox->host_publish(s, 1, 12345, -1, pat, kMaxDraftK, 16, kMaxDraftK, GLIMMER_GRACE_SRC_ALPHA_SAM);
    arena.h_mailbox->host_publish(s, 2, 12345, -1, pat, 15,         8,  15,         GLIMMER_GRACE_SRC_CORPUS);
  }

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // 6A: Pure on-SM %globaltimer C2C execution time (best of 5 trials to reject transient
  // GPU DVFS ramp / background process time-slicing noise!)
  uint64_t *d_poll_ns = nullptr, *d_cancel_ns = nullptr;
  CUDA_CHECK(cudaMalloc(&d_poll_ns, sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_cancel_ns, sizeof(uint64_t)));
  cancel_mask_reset_burst(arena.h_cancel, 1u);

  constexpr int32_t kPureIters = 1000;
  double pure_poll15_us = 1e9, pure_poll63_us = 1e9, pure_cancel_us = 1e9;
  for (int trial = 0; trial < 5; ++trial) {
    uint64_t h_poll_ns = 0, h_cancel_ns = 0;
    k_bench_c2c_pure_sm_ns<<<1, 32, 0, stream>>>(
        arena.d_mailbox, arena.d_cancel, 12345, 15, kPureIters, d_draft, d_poll_ns, d_cancel_ns);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&h_poll_ns,   d_poll_ns,   sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_cancel_ns, d_cancel_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    const double p15 = static_cast<double>(h_poll_ns)   / static_cast<double>(kPureIters) / 1000.0;
    const double pc  = static_cast<double>(h_cancel_ns) / static_cast<double>(kPureIters) / 1000.0;
    if (p15 < pure_poll15_us) pure_poll15_us = p15;
    if (pc  < pure_cancel_us) pure_cancel_us = pc;

    k_bench_c2c_pure_sm_ns<<<1, 32, 0, stream>>>(
        arena.d_mailbox, arena.d_cancel, 12345, 63, kPureIters, d_draft, d_poll_ns, d_cancel_ns);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&h_poll_ns, d_poll_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    const double p63 = static_cast<double>(h_poll_ns) / static_cast<double>(kPureIters) / 1000.0;
    if (p63 < pure_poll63_us) pure_poll63_us = p63;
  }

  std::printf("  [Pure SM %%globaltimer C2C, min/5] poll(B=1,K=15)=%.3f us | poll(B=1,K=63)=%.3f us | cancel_check=%.3f us\n",
              pure_poll15_us, pure_poll63_us, pure_cancel_us);

  constexpr int kInner = 200;
  constexpr int kOuter = 20;

  // Empty graph node baseline (measures graph launch floor + any background GPU sharing)
  float empty_us = 0.0f;
  {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kInner; ++i) k_test_empty_noop<<<1, 32, 0, stream>>>();
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
    for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int r = 0; r < kOuter; ++r) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    empty_us = (ms * 1000.0f) / static_cast<float>(kInner * kOuter);
    std::printf("  %-34s : %6.3f us / node (graph launch floor)\n", "k_test_empty_noop (baseline)", empty_us);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
  }

  auto bench_poll = [&](const char* label, int32_t B, int32_t K) -> float {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kInner; ++i) {
      k_glimmer_poll_grace_mailbox<<<B, 32, 0, stream>>>(
          arena.d_mailbox, nullptr, d_anc, nullptr, B, K, kTokenBufLen,
          6, 4, d_draft, d_len, d_byp, nullptr, 0, 0, nullptr);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));

    for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int r = 0; r < kOuter; ++r) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    const float us = (ms * 1000.0f) / static_cast<float>(kInner * kOuter);
    const float delta_us = (us > empty_us) ? (us - empty_us) : 0.0f;
    std::printf("  %-34s : %6.3f us / node (net +%5.3f us over empty)\n", label, us, delta_us);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    return us;
  };

  const float us_b1_k15  = bench_poll("k_glimmer_poll_grace_mailbox B=1 K=15",  1, 15);
  const float us_b1_k63  = bench_poll("k_glimmer_poll_grace_mailbox B=1 K=63",  1, 63);
  const float us_b8_k15  = bench_poll("k_glimmer_poll_grace_mailbox B=8 K=15",  8, 15);
  const float us_b32_k63 = bench_poll("k_glimmer_poll_grace_mailbox B=32 K=63", 32, 63);

  // Benchmark k_glimmer_while_decide (0-us C2C cancel check)
  cancel_mask_reset_burst(arena.h_cancel, 1u);
  GlimmerWhileDecideState h_ws{};
  h_ws.max_steps = 1000000;
  CUDA_CHECK(cudaMemcpy(d_ws, &h_ws, sizeof(h_ws), cudaMemcpyHostToDevice));
  {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kInner; ++i) {
      k_glimmer_while_decide<<<1, 32, 0, stream>>>(d_ws, arena.d_cancel, d_byp, nullptr, 1, 0, nullptr);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
    for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int r = 0; r < kOuter; ++r) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    const float us = (ms * 1000.0f) / static_cast<float>(kInner * kOuter);
    const float delta_us = (us > empty_us) ? (us - empty_us) : 0.0f;
    std::printf("  %-34s : %6.3f us / node (net +%5.3f us over empty)\n", "k_glimmer_while_decide (C2C cancel)", us, delta_us);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
  }

  // Enforce strict < 5 us pure SM C2C latency targets (< 2 us expected on uncontended GB10!)
  CHECK_TRUE(pure_poll15_us < 5.0, "Bench: pure SM C2C poll (K=15) exceeded 5 us!");
  CHECK_TRUE(pure_poll63_us < 5.0, "Bench: pure SM C2C poll (K=63) exceeded 5 us!");
  CHECK_TRUE(pure_cancel_us < 5.0, "Bench: pure SM C2C cancel check exceeded 5 us!");
  (void)us_b1_k15; (void)us_b1_k63; (void)us_b8_k15; (void)us_b32_k63;

  CUDA_CHECK(cudaFree(d_poll_ns));
  CUDA_CHECK(cudaFree(d_cancel_ns));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_anc));  CUDA_CHECK(cudaFree(d_draft));
  CUDA_CHECK(cudaFree(d_len));  CUDA_CHECK(cudaFree(d_byp));
  CUDA_CHECK(cudaFree(d_ws));
  std::printf("  PASS\n");
}

int main() {
  std::printf("===========================================================================\n");
  std::printf("  Wave 4-N5: Glimmer 1.5 Grace Coherent C2C Speculation & Cancel Suite\n");
  std::printf("===========================================================================\n");

  GlimmerGraceCoherentArena arena{};
  CUDA_CHECK(arena.init(0));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  test_abi_and_caps(arena);
  test_trio_arbitration_and_guards(arena, stream);
  test_batch32_merge_and_tip_ext(arena, stream);
  test_captured_graph_c2c_and_stress(arena, stream);
  test_conditional_while_and_cancel(arena, stream);
  // Hardening Checks (OOB Length Clamp + Cancel Generation Guard):
  //   1) Corrupted/torn draft_len=9999 & match_len=9999 in mailbox MUST clamp to [0, 63] / <= max_k (no OOB!)
  //   2) Stale generation cancel MUST be rejected by cancel_mask_cancel_slot_gen & k_glimmer_poll_cancel_batch!
  {
    std::printf("[Test 5b] Hardening Checks (OOB Length Clamp + Cancel Generation Guard)...\n");
    int32_t *d_anc = nullptr, *d_pos = nullptr, *d_draft = nullptr, *d_len = nullptr, *d_byp = nullptr, *d_stops = nullptr;
    GlimmerGracePollMeta* d_meta = nullptr;
    CUDA_CHECK(cudaMalloc(&d_anc,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_draft, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_len,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_byp,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_stops, 32 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_meta,  sizeof(GlimmerGracePollMeta)));

    const int32_t anc_v = 7777, pos_v = 1234;
    CUDA_CHECK(cudaMemcpy(d_anc, &anc_v, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, &pos_v, sizeof(int32_t), cudaMemcpyHostToDevice));
    arena.h_mailbox->host_clear_slot(0);
    int32_t toks[63];
    for (int i = 0; i < 63; ++i) toks[i] = 500 + i;
    arena.h_mailbox->host_publish(0, 0, anc_v, pos_v, toks, 63, 63, 63, GLIMMER_GRACE_SRC_SUFFIX_256K);
    // Inject an out-of-range raw draft_len & match_len directly (simulating torn/corrupt length)
    arena.h_mailbox->slots[0].channels[0].draft_len = 9999;
    arena.h_mailbox->slots[0].channels[0].match_len = 9999;
    host_c2c_store_fence();

    k_glimmer_poll_grace_mailbox<<<1, 32, 0, stream>>>(
        arena.d_mailbox, nullptr, d_anc, d_pos, 1, /*max_k=*/15, /*draft_stride=*/15,
        6, 4, d_draft, d_len, d_byp, nullptr, 0, 0, d_meta);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t h_len_clamped = -1;
    GlimmerGracePollMeta h_m{};
    CUDA_CHECK(cudaMemcpy(&h_len_clamped, d_len, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_m, d_meta, sizeof(h_m), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_len_clamped == 15, "P1: torn draft_len=9999 must clamp to eff_max_k=15");
    CHECK_TRUE(h_m.match_len == 63, "P1: torn match_len=9999 must clamp to 63");

    // Generation guard: stale cancel from gen1 must NOT cancel gen2!
    const uint32_t gen1 = cancel_mask_reset_burst(arena.h_cancel, 0x1u);
    const uint32_t gen2 = cancel_mask_reset_burst(arena.h_cancel, 0x1u);
    CHECK_TRUE(gen2 != gen1 && gen2 == cancel_mask_load_generation(arena.h_cancel), "P1: generation counter did not advance");
    const bool stale_rejected = !cancel_mask_cancel_slot_gen(arena.h_cancel, 0, gen1);
    CHECK_TRUE(stale_rejected, "P1: stale generation cancel_slot_gen must return false");

    // Stale expected_gen in k_glimmer_poll_cancel_batch must ignore cancel bits from another generation
    cancel_mask_cancel_slot(arena.h_cancel, 0);
    CUDA_CHECK(cudaMemset(d_stops, 0, 32 * sizeof(int32_t)));
    k_glimmer_poll_cancel_batch<<<1, 32, 0, stream>>>(arena.d_cancel, nullptr, 1, d_stops, gen1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t stop0_stale = -1;
    CUDA_CHECK(cudaMemcpy(&stop0_stale, d_stops, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(stop0_stale == 0, "P1: mismatched expected_gen must not set stop flag");
    k_glimmer_poll_cancel_batch<<<1, 32, 0, stream>>>(arena.d_cancel, nullptr, 1, d_stops, gen2);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t stop0_cur = -1;
    CUDA_CHECK(cudaMemcpy(&stop0_cur, d_stops, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(stop0_cur == 1, "P1: matching expected_gen must set stop flag");

    CUDA_CHECK(cudaFree(d_anc));  CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_draft)); CUDA_CHECK(cudaFree(d_len));
    CUDA_CHECK(cudaFree(d_byp));  CUDA_CHECK(cudaFree(d_stops));
    CUDA_CHECK(cudaFree(d_meta));
    std::printf("  PASS (clamped_len=%d, clamped_mlen=%d, stale_gen_rejected=1)\n",
                h_len_clamped, h_m.match_len);
  }

  bench_c2c_latency(arena, stream);

  CUDA_CHECK(cudaStreamDestroy(stream));
  arena.destroy();

  std::printf("===========================================================================\n");
  std::printf("  ALL GLIMMER GRACE C2C COHERENCE TESTS PASSED!\n");
  std::printf("===========================================================================\n");
  return 0;
}
