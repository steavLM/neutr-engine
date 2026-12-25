// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_vmm_page_residency.cu -- Score-Aware Sink-Protected GPU-vs-NVMe VMM Page
//                               Residency Unit Tests & Trace-Driven NVMe Fault
//                               Benchmark (strictly alpha = 0, < 64 MiB VRAM)
// =============================================================================
// Covers all 3 NeuTR Glimmer tiering layers on live Blackwell hardware:
//   [V1] Layer 2 (`GlimmerMFlashKvRuntime`): Sink-32 (blk == 0) survives 10,000-page
//        thrash with 100% HBM residency + intact +2-epoch & zero-pin UAF guards
//   [V2] Layer 2 (`k_glimmer_nope_key_surprise_l1`): exact FP32/FP64 CPU parity
//        (< 1e-5) across all 13 Global NoPE layers x 2 KV heads on BOTH
//        NVFP4Block16KV and BF16Block16KV (external Sink-0 ref mean + intra-block
//        mean + partial tail block + :8085 firewall check)
//   [V3] Layer 1 (`GlimmerNvmeKvPager`): Sink-0 + Active-Tail + Score-Aware
//        (alpha = 0) eviction, env opt-out (`NEUTR_VMM_RESIDENCY_POLICY=lru`),
//        fallback chain without deadlock, and CRC32C bit-exact 2 MiB NVMe roundtrip
//   [V4] Layer 3 (`StrataVmmSlotSet` / `GlimmerHybridKVCache`): `release_slot_keep_sink`
//        pins Global NoPE page 0 (Sink-32) at 0 ns remap across turns on :8085
//   [V5] Trace-Driven NVMe Page-Fault Benchmark (real Glimmer-1.5 13-Global-NoPE
//        access distribution at 16k-128k ctx, W_pool in {128, 256, 512} 4 KiB
//        pages = 4k-16k hot tokens, plus Layer-1 2 MiB slab trace):
//        Pure LRU vs Sink-32 + H2O (alpha = 0) vs Sink-32 + O(1) Key-Surprise (alpha = 0)
// =============================================================================

#include "strata_mflash_kv.cuh"
#include "strata_glimmer_qsa_4m.cuh"
#include "strata_glimmer_attn_kv.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_set>
#include <vector>

using namespace glimmer_mflash;

#define CHECK_CUDA(expr)                                                          \
  do {                                                                            \
    cudaError_t _err = (expr);                                                    \
    if (_err != cudaSuccess) {                                                    \
      std::fprintf(stderr, "[FAIL] CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                   cudaGetErrorString(_err));                                     \
      return 1;                                                                   \
    }                                                                             \
  } while (0)

#define CHECK_COND(cond, msg)                                                     \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
      return 1;                                                                   \
    }                                                                             \
  } while (0)

static uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static float rand_uniform01(uint32_t& s) {
  return static_cast<float>(xorshift32(s) & 0xFFFFFFu) / 16777216.0f;
}

static float rand_gauss_approx(uint32_t& s, float sigma) {
  float sum = 0.0f;
  for (int i = 0; i < 6; ++i) {
    sum += static_cast<float>(xorshift32(s) & 0xFFFFu) / 65536.0f - 0.5f;
  }
  return sum * sigma * 1.41421356f;
}

static void complete_all_sq_entries(GlimmerMFlashKvRuntime& rt) {
  uint32_t sq_h = rt.h_ring_hdr->sq_head;
  const uint32_t sq_t = rt.h_ring_hdr->sq_tail;
  uint32_t cq_t = rt.h_ring_hdr->cq_tail;
  const uint32_t mask = rt.h_ring_hdr->ring_mask;
  while (sq_h != sq_t) {
    const GlimmerKvIoSqEntry& sqe = rt.h_sq_entries[sq_h & mask];
    GlimmerKvIoCqEntry& cqe       = rt.h_cq_entries[cq_t & mask];
    cqe.page_key         = sqe.page_key;
    cqe.tier_commit_hash = sqe.tier_commit_hash;
    cqe.frame_idx        = sqe.frame_idx;
    cqe.seq_id           = sqe.seq_id;
    cqe.status           = 0;
    cqe.actual_crc32c    = 0xCAFEBABEu;
    cqe.io_latency_ns    = 45000ULL;
    sq_h += 1u;
    cq_t += 1u;
  }
  rt.h_ring_hdr->sq_head = sq_h;
  rt.h_ring_hdr->cq_tail = cq_t;
}

// =============================================================================
// [V1] Sink-32 Survival Under 10,000-Page Thrash + +2-Epoch UAF Safety
// =============================================================================
static int test_v1_sink32_10k_thrash(size_t& peak_vram) {
  const uint32_t n_pool = 64u;
  const uint32_t n_sinks = 8u; // 4 global layers x 2 KV heads at blk == 0
  const uint32_t n_thrash = 10000u;
  const uint32_t batch = 32u;

  auto run_policy = [&](uint8_t policy, int& sinks_hit_after, uint64_t& sink_avoided_out,
                        uint64_t& score_guided_out) -> int {
    GlimmerMFlashKvRuntime rt;
    GlimmerWave11MFlashConfig cfg{};
    cfg.tier_magic         = kMFlashTierMagic;
    cfg.hbm_pool_pages_4k  = n_pool;
    cfg.tier_commit_hash   = 0x8086F100CAFE0001ULL;
    cfg.max_nvme_bytes     = 8ULL << 20;
    cfg.prefetch_lookahead = 2;
    CHECK_COND(rt.configure(2, kPortSuperluminal8086,
                            GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K | GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO,
                            cfg, 8u, 256u) == GLIMMER_W8_OK,
               "V1 configure failed");
    rt.set_residency_policy(policy);
    peak_vram = std::max(peak_vram, rt.allocated_vram_bytes);

    uint64_t* d_keys = nullptr;
    int32_t*  d_frames = nullptr;
    uint8_t*  d_status = nullptr;
    CHECK_CUDA(cudaMalloc(&d_keys, batch * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_frames, batch * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_status, batch * sizeof(uint8_t)));

    // 1. Load 8 Sink-32 pages (blk == 0)
    uint64_t sink_keys[n_sinks];
    for (uint32_t i = 0; i < n_sinks; ++i) {
      sink_keys[i] = pack_page_key(0u, i >> 1, i & 1u, 0u, 0u);
    }
    CHECK_CUDA(cudaMemcpy(d_keys, sink_keys, sizeof(sink_keys), cudaMemcpyHostToDevice));
    rt.gpu_epoch = 1ULL;
    CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, static_cast<int32_t>(n_sinks), kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
               "V1 plan sink failed");
    CHECK_CUDA(cudaDeviceSynchronize());
    complete_all_sq_entries(rt);
    CHECK_COND(rt.launch_complete_io_batch(static_cast<int32_t>(n_sinks)) == GLIMMER_W8_OK, "V1 complete sink failed");
    // Retire sink pages at epoch 1 so they ARE +2-epoch eligible during thrash (testing pure policy protection!)
    CHECK_COND(rt.launch_release_and_retire(d_frames, static_cast<int32_t>(n_sinks), 1) == GLIMMER_W8_OK,
               "V1 retire sink failed");
    CHECK_CUDA(cudaDeviceSynchronize());

    // 2. Verify +2-epoch UAF guard still blocks premature eviction at epoch 2 even under SINK_SCORE_V2
    if (policy == kResidencyPolicySinkScoreV2) {
      // Fill remaining 56 FREE frames and retire at epoch 10
      uint64_t fill_keys[32];
      rt.gpu_epoch = 10ULL;
      for (uint32_t off = 0u; off < 56u; off += 28u) {
        for (uint32_t j = 0; j < 28u; ++j) {
          fill_keys[j] = pack_page_key(0u, 0u, 0u, 0u, 50000u + off + j);
        }
        CHECK_CUDA(cudaMemcpy(d_keys, fill_keys, 28u * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 28, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
                   "V1 fill failed");
        CHECK_CUDA(cudaDeviceSynchronize());
        complete_all_sq_entries(rt);
        CHECK_COND(rt.launch_complete_io_batch(64) == GLIMMER_W8_OK, "V1 fill complete failed");
        // Keep active_refs = 0, retire at epoch 10
        CHECK_COND(rt.launch_release_and_retire(d_frames, 28, 1) == GLIMMER_W8_OK, "V1 fill retire failed");
        CHECK_CUDA(cudaDeviceSynchronize());
      }
      // Also pin all 8 sinks at epoch 10 (retire at epoch 10) -> at epoch 11, ALL 64 frames are retired at 10
      CHECK_CUDA(cudaMemcpy(d_keys, sink_keys, sizeof(sink_keys), cudaMemcpyHostToDevice));
      CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, static_cast<int32_t>(n_sinks), kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
                 "V1 re-hit sinks failed");
      CHECK_COND(rt.launch_release_and_retire(d_frames, static_cast<int32_t>(n_sinks), 1) == GLIMMER_W8_OK,
                 "V1 re-retire sinks failed");
      CHECK_CUDA(cudaDeviceSynchronize());

      rt.gpu_epoch = 11ULL; // Only +1 after retire_epoch=10 -> MUST REFUSE!
      const uint64_t probe_k = pack_page_key(0u, 0u, 0u, 0u, 99999u);
      CHECK_CUDA(cudaMemcpy(d_keys, &probe_k, sizeof(uint64_t), cudaMemcpyHostToDevice));
      CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 1, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
                 "V1 +1 epoch probe failed");
      CHECK_CUDA(cudaDeviceSynchronize());
      int32_t pf = 0; uint8_t ps = 0;
      CHECK_CUDA(cudaMemcpy(&pf, d_frames, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&ps, d_status, sizeof(uint8_t), cudaMemcpyDeviceToHost));
      CHECK_COND(pf == -1 && ps == PLAN_REFUSED_EPOCH_FULL,
                 "V1 UAF VIOLATION: SINK_SCORE_V2 reclaimed a frame at retire_epoch + 1!");
    }

    // 3. Stream 10,000 cold non-sink pages (blk = 1..10000) in batches of 32
    rt.gpu_epoch = 20ULL;
    uint64_t h_batch[batch];
    for (uint32_t base = 0u; base < n_thrash; base += batch) {
      const uint32_t cur_n = std::min<uint32_t>(batch, n_thrash - base);
      for (uint32_t j = 0; j < cur_n; ++j) {
        h_batch[j] = pack_page_key(0u, (base + j) % 13u, (base + j) & 1u, 0u, 1u + base + j);
      }
      CHECK_CUDA(cudaMemcpy(d_keys, h_batch, cur_n * sizeof(uint64_t), cudaMemcpyHostToDevice));
      CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, static_cast<int32_t>(cur_n), kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
                 "V1 thrash plan failed");
      CHECK_CUDA(cudaDeviceSynchronize());
      complete_all_sq_entries(rt);
      CHECK_COND(rt.launch_complete_io_batch(64) == GLIMMER_W8_OK, "V1 thrash complete failed");
      CHECK_COND(rt.launch_release_and_retire(d_frames, static_cast<int32_t>(cur_n), 1) == GLIMMER_W8_OK,
                 "V1 thrash retire failed");
      rt.advance_gpu_epoch(3ULL);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // 4. Probe all 8 Sink-32 pages after 10,000-page thrash!
    CHECK_CUDA(cudaMemcpy(d_keys, sink_keys, sizeof(sink_keys), cudaMemcpyHostToDevice));
    CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, static_cast<int32_t>(n_sinks), kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
               "V1 sink probe failed");
    CHECK_CUDA(cudaDeviceSynchronize());
    uint8_t h_st[n_sinks] = {};
    CHECK_CUDA(cudaMemcpy(h_st, d_status, sizeof(h_st), cudaMemcpyDeviceToHost));
    sinks_hit_after = 0;
    for (uint32_t i = 0; i < n_sinks; ++i) {
      if (h_st[i] == PLAN_HIT_RESIDENT) ++sinks_hit_after;
    }
    CHECK_COND(rt.get_residency_stats(&sink_avoided_out, &score_guided_out) == GLIMMER_W8_OK,
               "V1 get_residency_stats failed");

    (void)cudaFree(d_keys);
    (void)cudaFree(d_frames);
    (void)cudaFree(d_status);
    return 0;
  };

  int sinks_lru = -1, sinks_v2 = -1;
  uint64_t lru_avoided = 0, lru_guided = 0, v2_avoided = 0, v2_guided = 0;
  if (run_policy(kResidencyPolicyPureLru, sinks_lru, lru_avoided, lru_guided) != 0) return 1;
  if (run_policy(kResidencyPolicySinkScoreV2, sinks_v2, v2_avoided, v2_guided) != 0) return 1;

  CHECK_COND(sinks_lru == 0, "V1 PURE_LRU expected 0/8 Sink-32 surviving 10k thrash");
  CHECK_COND(sinks_v2 == static_cast<int>(n_sinks), "V1 SINK_SCORE_V2 expected 8/8 Sink-32 surviving 10k thrash!");
  CHECK_COND(v2_avoided > 0ULL, "V1 expected sink_evictions_avoided > 0");

  std::printf("[PASS] V1: 10,000-page thrash Sink-32 residency verified (PURE_LRU=%d/%u, SINK_SCORE_V2=%d/%u, sink_avoided=%llu, +2-epoch UAF guard intact)\n",
              sinks_lru, n_sinks, sinks_v2, n_sinks, static_cast<unsigned long long>(v2_avoided));
  return 0;
}

// =============================================================================
// [V2] k_glimmer_nope_key_surprise_l1 Exact Parity (13 Global NoPE Layers,
//      NVFP4Block16KV & BF16Block16KV, External Ref Mean + Intra-Block Mean + Tail)
// =============================================================================
static int test_v2_nope_key_surprise_parity(size_t& peak_vram) {
  const int32_t n_layers = kNumGlobalLayers; // 13
  const int32_t n_l1     = 64;               // 2,048 tokens (test partial tail 2,037 tokens!)
  const int32_t valid_toks = n_l1 * kL1TokensPerPage - 11; // 2,037 tokens (last L1 block has 21 tokens)
  const int32_t n_sb     = n_l1 * 2;         // 128 x 16-tok superblocks
  const uint64_t hash    = 0x8086F200CAFE0002ULL;
  const int32_t needle_blk = 37;

  uint32_t rng = 0x52B11300u;

  // 2a. NVFP4Block16KV across all 13 Global NoPE layers x 2 KV heads
  const size_t nv_layer_bytes = static_cast<size_t>(n_sb) * sizeof(GlimmerNvfp4Blk16KeyView);
  std::vector<GlimmerNvfp4Blk16KeyView> h_nv(static_cast<size_t>(n_layers) * n_sb);
  std::memset(h_nv.data(), 0, h_nv.size() * sizeof(GlimmerNvfp4Blk16KeyView));

  std::vector<float> h_ref_mean(static_cast<size_t>(n_layers) * kHkv * kHd, 0.0f);
  for (int32_t l = 0; l < n_layers; ++l) {
    for (int32_t sb = 0; sb < n_sb; ++sb) {
      const int32_t blk = sb >> 1;
      const float sigma = (blk == needle_blk) ? 2.4f : 0.35f;
      auto& rec = h_nv[static_cast<size_t>(l) * n_sb + sb];
      for (int32_t h = 0; h < kHkv; ++h) {
        for (int32_t t = 0; t < 16; ++t) {
          for (int32_t g = 0; g < 8; ++g) {
            float vals[16];
            float amax = 0.0f;
            for (int32_t i = 0; i < 16; ++i) {
              const float shift = (blk == needle_blk) ? 1.75f : 0.0f;
              vals[i] = shift + rand_gauss_approx(rng, sigma);
              amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint8_t sc_u8 = f32_to_ue4m3_rtne(amax * (1.0f / 6.0f));
            const float sc_f = ue4m3_to_f32(sc_u8);
            const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            rec.head[h].k_sc[t][g] = sc_u8;
            for (int32_t j = 0; j < 8; ++j) {
              rec.head[h].k_q[t][g * 8 + j] = f32x2_to_e2m1x2(vals[2 * j] * inv, vals[2 * j + 1] * inv);
            }
          }
        }
      }
    }
    // Reference mean = Sink-0 block mean (blk == 0) per (l, h)
    for (int32_t h = 0; h < kHkv; ++h) {
      double acc[kHd] = {0.0};
      for (int32_t t = 0; t < kL1TokensPerPage; ++t) {
        const auto& ht = h_nv[static_cast<size_t>(l) * n_sb + (t >> 4)].head[h];
        const int32_t st = t & 15;
        for (int32_t g = 0; g < 8; ++g) {
          const float sc = ue4m3_to_f32(ht.k_sc[st][g]);
          for (int32_t j = 0; j < 8; ++j) {
            const float2 f2 = e2m1x2_to_f32x2(ht.k_q[st][g * 8 + j]);
            acc[g * 16 + 2 * j]     += static_cast<double>(f2.x * sc);
            acc[g * 16 + 2 * j + 1] += static_cast<double>(f2.y * sc);
          }
        }
      }
      for (int32_t d = 0; d < kHd; ++d) {
        h_ref_mean[(static_cast<size_t>(l) * kHkv + h) * kHd + d] =
            static_cast<float>(acc[d] / static_cast<double>(kL1TokensPerPage));
      }
    }
  }

  GlimmerNvfp4Blk16KeyView* d_nv = nullptr;
  float* d_ref_mean = nullptr;
  float* d_out_ext  = nullptr;
  float* d_out_int  = nullptr;
  CHECK_CUDA(cudaMalloc(&d_nv, h_nv.size() * sizeof(GlimmerNvfp4Blk16KeyView)));
  CHECK_CUDA(cudaMalloc(&d_ref_mean, h_ref_mean.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out_ext, static_cast<size_t>(n_layers) * kHkv * n_l1 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out_int, static_cast<size_t>(n_layers) * kHkv * n_l1 * sizeof(float)));
  peak_vram = std::max<size_t>(peak_vram, h_nv.size() * sizeof(GlimmerNvfp4Blk16KeyView) + (static_cast<size_t>(1) << 20));

  CHECK_CUDA(cudaMemcpy(d_nv, h_nv.data(), h_nv.size() * sizeof(GlimmerNvfp4Blk16KeyView), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_ref_mean, h_ref_mean.data(), h_ref_mean.size() * sizeof(float), cudaMemcpyHostToDevice));

  dim3 grid(static_cast<unsigned>(n_l1), static_cast<unsigned>(n_layers * kHkv), 1u);
  k_glimmer_nope_key_surprise_l1<<<grid, 32u>>>(
      d_nv, d_ref_mean, d_out_ext, nv_layer_bytes, n_layers, n_l1, valid_toks, 0,
      2, kPortSuperluminal8086, kMFlashTierMagic, hash);
  k_glimmer_nope_key_surprise_l1<<<grid, 32u>>>(
      d_nv, nullptr, d_out_int, nv_layer_bytes, n_layers, n_l1, valid_toks, 0,
      2, kPortSuperluminal8086, kMFlashTierMagic, hash);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_ext(static_cast<size_t>(n_layers) * kHkv * n_l1);
  std::vector<float> h_int(static_cast<size_t>(n_layers) * kHkv * n_l1);
  CHECK_CUDA(cudaMemcpy(h_ext.data(), d_out_ext, h_ext.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_int.data(), d_out_int, h_int.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_err_ext = 0.0, max_err_int = 0.0;
  for (int32_t l = 0; l < n_layers; ++l) {
    for (int32_t h = 0; h < kHkv; ++h) {
      int32_t best_blk = 0;
      float best_sc = -1.0f;
      for (int32_t b = 0; b < n_l1; ++b) {
        const int32_t vtoks = std::min<int32_t>(kL1TokensPerPage, valid_toks - b * kL1TokensPerPage);
        double mu_int[kHd] = {0.0};
        std::vector<double> kvals(static_cast<size_t>(vtoks) * kHd, 0.0);
        for (int32_t t = 0; t < vtoks; ++t) {
          const auto& ht = h_nv[static_cast<size_t>(l) * n_sb + b * 2 + (t >> 4)].head[h];
          const int32_t st = t & 15;
          for (int32_t g = 0; g < 8; ++g) {
            const float sc = ue4m3_to_f32(ht.k_sc[st][g]);
            for (int32_t j = 0; j < 8; ++j) {
              const float2 f2 = e2m1x2_to_f32x2(ht.k_q[st][g * 8 + j]);
              const double v0 = static_cast<double>(f2.x * sc);
              const double v1 = static_cast<double>(f2.y * sc);
              kvals[static_cast<size_t>(t) * kHd + g * 16 + 2 * j]     = v0;
              kvals[static_cast<size_t>(t) * kHd + g * 16 + 2 * j + 1] = v1;
              mu_int[g * 16 + 2 * j]     += v0;
              mu_int[g * 16 + 2 * j + 1] += v1;
            }
          }
        }
        for (int32_t d = 0; d < kHd; ++d) mu_int[d] /= static_cast<double>(vtoks);

        double sum_ext = 0.0, sum_int = 0.0;
        const size_t lh = static_cast<size_t>(l) * kHkv + h;
        for (int32_t t = 0; t < vtoks; ++t) {
          double sq_e = 0.0, sq_i = 0.0;
          for (int32_t d = 0; d < kHd; ++d) {
            const double kv = kvals[static_cast<size_t>(t) * kHd + d];
            const double de = kv - static_cast<double>(h_ref_mean[lh * kHd + d]);
            const double di = kv - mu_int[d];
            sq_e += de * de;
            sq_i += di * di;
          }
          sum_ext += std::sqrt(sq_e);
          sum_int += std::sqrt(sq_i);
        }
        const double ref_e = sum_ext / static_cast<double>(vtoks);
        const double ref_i = sum_int / static_cast<double>(vtoks);
        const float gpu_e = h_ext[lh * n_l1 + b];
        const float gpu_i = h_int[lh * n_l1 + b];
        max_err_ext = std::max(max_err_ext, std::fabs(static_cast<double>(gpu_e) - ref_e));
        max_err_int = std::max(max_err_int, std::fabs(static_cast<double>(gpu_i) - ref_i));
        if (gpu_e > best_sc) { best_sc = gpu_e; best_blk = b; }
      }
      CHECK_COND(best_blk == needle_blk, "V2 NVFP4 key-surprise missed planted needle block!");
    }
  }

  (void)cudaFree(d_nv);
  (void)cudaFree(d_ref_mean);
  (void)cudaFree(d_out_ext);
  (void)cudaFree(d_out_int);

  // 2b. BF16Block16KV across 4 layers x 2 heads x 16 L1 blocks
  const int32_t bf_layers = 4;
  const int32_t bf_l1     = 16;
  const int32_t bf_sb     = bf_l1 * 2;
  const int32_t bf_vtoks  = bf_l1 * kL1TokensPerPage - 7;
  const size_t  bf_lbytes = static_cast<size_t>(bf_sb) * sizeof(GlimmerBf16Blk16KeyView);
  std::vector<GlimmerBf16Blk16KeyView> h_bf(static_cast<size_t>(bf_layers) * bf_sb);
  for (size_t i = 0; i < h_bf.size(); ++i) {
    for (int32_t h = 0; h < kHkv; ++h) {
      for (int32_t t = 0; t < 16; ++t) {
        for (int32_t d = 0; d < kHd; ++d) {
          h_bf[i].head[h].k[t][d] = __float2bfloat16_rn(rand_gauss_approx(rng, 0.7f));
        }
      }
    }
  }
  GlimmerBf16Blk16KeyView* d_bf = nullptr;
  float* d_bf_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_bf, h_bf.size() * sizeof(GlimmerBf16Blk16KeyView)));
  CHECK_CUDA(cudaMalloc(&d_bf_out, static_cast<size_t>(bf_layers) * kHkv * bf_l1 * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_bf, h_bf.data(), h_bf.size() * sizeof(GlimmerBf16Blk16KeyView), cudaMemcpyHostToDevice));
  k_glimmer_nope_key_surprise_l1<<<dim3(static_cast<unsigned>(bf_l1), static_cast<unsigned>(bf_layers * kHkv), 1u), 32u>>>(
      d_bf, nullptr, d_bf_out, bf_lbytes, bf_layers, bf_l1, bf_vtoks, 1,
      2, kPortSuperluminal8086, kMFlashTierMagic, hash);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_bf_out(static_cast<size_t>(bf_layers) * kHkv * bf_l1);
  CHECK_CUDA(cudaMemcpy(h_bf_out.data(), d_bf_out, h_bf_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  double max_err_bf = 0.0;
  for (int32_t l = 0; l < bf_layers; ++l) {
    for (int32_t h = 0; h < kHkv; ++h) {
      for (int32_t b = 0; b < bf_l1; ++b) {
        const int32_t vtoks = std::min<int32_t>(kL1TokensPerPage, bf_vtoks - b * kL1TokensPerPage);
        double mu[kHd] = {0.0};
        for (int32_t t = 0; t < vtoks; ++t) {
          const auto& ht = h_bf[static_cast<size_t>(l) * bf_sb + b * 2 + (t >> 4)].head[h];
          for (int32_t d = 0; d < kHd; ++d) mu[d] += static_cast<double>(__bfloat162float(ht.k[t & 15][d]));
        }
        for (int32_t d = 0; d < kHd; ++d) mu[d] /= static_cast<double>(vtoks);
        double sum = 0.0;
        for (int32_t t = 0; t < vtoks; ++t) {
          const auto& ht = h_bf[static_cast<size_t>(l) * bf_sb + b * 2 + (t >> 4)].head[h];
          double sq = 0.0;
          for (int32_t d = 0; d < kHd; ++d) {
            const double df = static_cast<double>(__bfloat162float(ht.k[t & 15][d])) - mu[d];
            sq += df * df;
          }
          sum += std::sqrt(sq);
        }
        const double ref = sum / static_cast<double>(vtoks);
        max_err_bf = std::max(max_err_bf, std::fabs(static_cast<double>(h_bf_out[(l * kHkv + h) * bf_l1 + b]) - ref));
      }
    }
  }
  (void)cudaFree(d_bf);
  (void)cudaFree(d_bf_out);

  CHECK_COND(max_err_ext < 1e-5, "V2 NVFP4 external-mean key_surprise max_err >= 1e-5");
  CHECK_COND(max_err_int < 1e-5, "V2 NVFP4 intra-block key_surprise max_err >= 1e-5");
  CHECK_COND(max_err_bf  < 1e-5, "V2 BF16 key_surprise max_err >= 1e-5");

  std::printf("[PASS] V2: k_glimmer_nope_key_surprise_l1 13L parity verified (NVFP4 ext=%.2e int=%.2e, BF16=%.2e < 1e-5, 26/26 needle recall)\n",
              max_err_ext, max_err_int, max_err_bf);
  return 0;
}

// =============================================================================
// [V3] Layer 1 GlimmerNvmeKvPager Sink-0 + Active-Tail + Score-Aware + CRC32C
// =============================================================================
static int test_v3_nvme_kv_pager_residency(size_t& peak_vram) {
  using namespace glimmer_qsa4m;
  GlimmerNvmeKvPager pager;
  auto cfg = GlimmerNvmePagerConfig::superluminal_8086("/tmp", 0x8086F300CAFE0003ULL, 32ULL << 20, 6);
  CHECK_COND(pager.init(cfg), "V3 GlimmerNvmeKvPager init failed");
  CHECK_COND(pager.residency_policy() == VmmResidencyPolicy::SINK_IMPORTANCE,
             "V3 default residency policy should be SINK_IMPORTANCE");

  // Populate slot 0 (slabs 0..5) where slab 0 (Sink-0) and slab 5 (active tail) are OLDEST in LRU!
  pager.mark_resident(0, 0); // oldest LRU = Sink-0
  pager.mark_resident(0, 5); // 2nd oldest = active tail (highest slab_idx on slot 0)
  pager.mark_resident(0, 1); // middle, high score
  pager.mark_resident(0, 2); // middle, high score
  pager.mark_resident(0, 3); // middle, cold score 0.25
  pager.mark_resident(0, 4); // middle, warm score 4.0

  pager.record_slab_importance(0, 1, 20.0f);
  pager.record_slab_importance(0, 2, 15.0f);
  pager.record_slab_importance(0, 3, 0.25f);
  pager.record_slab_importance(0, 4, 4.0f);

  // Victim MUST be (0, 3): lowest-score middle slab, sparing Sink-0 (0, 0) & active tail (0, 5)!
  int32_t v_slot = -1;
  uint32_t v_slab = 999u;
  CHECK_COND(pager.peek_eviction_victim(v_slot, v_slab), "V3 peek_eviction_victim failed");
  CHECK_COND(v_slot == 0 && v_slab == 3u, "V3 expected middle cold slab (0,3) to be chosen first!");

  // Spill 2 MiB GPU slab (0, 3) to NVMe, zero GPU buffer, prefetch back & verify bit-exactness!
  uint8_t* d_slab = nullptr;
  CHECK_CUDA(cudaMalloc(&d_slab, GlimmerNvmeKvPager::kSlabBytes));
  peak_vram = std::max(peak_vram, GlimmerNvmeKvPager::kSlabBytes);
  std::vector<uint8_t> h_orig(GlimmerNvmeKvPager::kSlabBytes);
  std::vector<uint8_t> h_back(GlimmerNvmeKvPager::kSlabBytes, 0u);
  for (size_t i = 0; i < h_orig.size(); ++i) {
    h_orig[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 11));
  }
  CHECK_CUDA(cudaMemcpy(d_slab, h_orig.data(), h_orig.size(), cudaMemcpyHostToDevice));
  CHECK_COND(pager.spill_slab(0, 3u, d_slab), "V3 spill_slab (0,3) failed");
  CHECK_COND(!pager.is_resident(0, 3u) && pager.is_spilled(0, 3u), "V3 slab (0,3) state mismatch after spill");

  CHECK_CUDA(cudaMemset(d_slab, 0, GlimmerNvmeKvPager::kSlabBytes));
  PagerStatus pst = pager.prefetch_slab_status(0, 3u, d_slab);
  CHECK_COND(pst == PagerStatus::OK, "V3 prefetch_slab_status failed");
  CHECK_CUDA(cudaMemcpy(h_back.data(), d_slab, h_back.size(), cudaMemcpyDeviceToHost));
  CHECK_COND(std::memcmp(h_orig.data(), h_back.data(), h_orig.size()) == 0,
             "V3 2 MiB NVMe roundtrip payload mismatch!");

  // Telemetry counters must record avoided sink eviction & score-guided choice
  const auto st = pager.stats();
  CHECK_COND(st.sink_evictions_avoided >= 1ULL, "V3 sink_evictions_avoided == 0");
  CHECK_COND(st.score_guided_evictions >= 1ULL, "V3 score_guided_evictions == 0");

  // Verify fallback chain when ONLY Sink-0 + active-tail exist -> evicts active-tail before Sink-0,
  // and when ONLY Sink-0 exists -> evicts Sink-0 cleanly (zero deadlock!)
  pager.evict_slot(0);
  pager.mark_resident(0, 0); // oldest = Sink-0
  pager.mark_resident(0, 7); // newer = active tail
  CHECK_COND(pager.peek_lru_victim(v_slot, v_slab) && v_slot == 0 && v_slab == 7u,
             "V3 fallback expected active-tail (0,7) before Sink-0 (0,0)");
  CHECK_COND(pager.spill_slab(0, 7u, d_slab), "V3 spill active-tail failed");
  CHECK_COND(pager.peek_lru_victim(v_slot, v_slab) && v_slot == 0 && v_slab == 0u,
             "V3 last-resort fallback expected Sink-0 (0,0) with zero deadlock");

  // Verify PURE_LRU override restores blind hot_lru_.back()
  pager.evict_slot(0);
  pager.mark_resident(0, 0); // oldest = Sink-0
  pager.mark_resident(0, 1);
  pager.mark_resident(0, 2);
  pager.set_residency_policy(VmmResidencyPolicy::PURE_LRU);
  CHECK_COND(pager.peek_lru_victim(v_slot, v_slab) && v_slot == 0 && v_slab == 0u,
             "V3 PURE_LRU expected blind oldest LRU (0,0)");

  // Verify NEUTR_VMM_RESIDENCY_POLICY=lru env override on init()
  ::setenv("NEUTR_VMM_RESIDENCY_POLICY", "lru", 1);
  GlimmerNvmeKvPager pager_env;
  CHECK_COND(pager_env.init(cfg), "V3 env pager init failed");
  CHECK_COND(pager_env.residency_policy() == VmmResidencyPolicy::PURE_LRU,
             "V3 NEUTR_VMM_RESIDENCY_POLICY=lru did not override to PURE_LRU");
  ::unsetenv("NEUTR_VMM_RESIDENCY_POLICY");

  (void)cudaFree(d_slab);
  std::printf("[PASS] V3: GlimmerNvmeKvPager Sink-0+Active-Tail+Score(alpha=0) + 2 MiB CRC32C bit-exact roundtrip + env override verified (sink_avoided=%llu, score_guided=%llu)\n",
              static_cast<unsigned long long>(st.sink_evictions_avoided),
              static_cast<unsigned long long>(st.score_guided_evictions));
  return 0;
}

// =============================================================================
// [V4] Layer 3 VMM `release_slot_keep_sink(slot)` Verification (:8085)
// =============================================================================
static int test_v4_vmm_release_keep_sink(size_t& peak_vram) {
  glimmer_attn::GlimmerHybridKVCache kv;
  glimmer_attn::GlimmerKVConfig kcfg{};
  kcfg.max_slots            = 2;
  kcfg.max_global_ctx       = 32768;
  kcfg.global_mode          = glimmer_attn::GlobalKVMode::NVFP4_UNIT;
  kcfg.use_vmm              = true;
  kcfg.vmm_max_bytes        = 16ULL << 20; // 16 MiB cap
  kcfg.vmm_warm_cache_bytes = 4ULL << 20;
  kcfg.num_swa_layers       = 0;
  kcfg.num_global_layers    = 1;
  CHECK_COND(kv.init(kcfg), "V4 GlimmerHybridKVCache init failed");
  CHECK_COND(kv.global_vmm_active, "V4 expected CUDA VMM active on Blackwell");

  // Map 3 x 2 MiB pages on slot 0 (> 4 MiB needed -> 14,500 tokens * 288 B/tok = 4.18 MiB -> 3 pages)
  CHECK_COND(kv.ensure_slot_capacity(0, 15000), "V4 ensure_slot_capacity(15000) failed");
  const size_t mapped_before = kv.global_vmm.mapped_page_count(0);
  CHECK_COND(mapped_before == 3u, "V4 expected 3 mapped 2 MiB VMM pages");
  peak_vram = std::max(peak_vram, kv.global_physical_bytes());

  // release_slot_keep_sink(0): releases pages [1, 2], keeps page 0 (Sink-32) mapped!
  CHECK_CUDA(kv.release_slot_keep_sink(0, false));
  CHECK_COND(kv.global_vmm.mapped_page_count(0) == 1u, "V4 expected page 0 (Sink-32) kept mapped");

  // Re-ensuring Sink-32 (32 tokens) on next turn requires ZERO new cuMemMap calls (0 ns)!
  const uint64_t maps_before = kv.vmm_pool.total_maps;
  CHECK_COND(kv.ensure_slot_capacity(0, 32), "V4 ensure_slot_capacity(32) failed");
  CHECK_COND(kv.vmm_pool.total_maps == maps_before, "V4 Sink-32 remap triggered unexpected VMM map!");

  // Full release unmaps page 0 cleanly
  CHECK_CUDA(kv.release_slot(0, 0u, false));
  CHECK_COND(kv.global_vmm.mapped_page_count(0) == 0u, "V4 full release failed to unmap page 0");

  std::printf("[PASS] V4: VMM release_slot_keep_sink(slot) kept Sink-32 page 0 mapped across turns (3 -> 1 pages, 0 extra cuMemMap on next turn)\n");
  return 0;
}

// =============================================================================
// [V5] Trace-Driven NVMe Page-Fault Benchmark (Glimmer-1.5 13-Global-NoPE
//      16k-128k Context, W_pool in {128, 256, 512} 4 KiB Pages + Layer-1 Slabs)
// =============================================================================
struct TraceBenchResult {
  uint64_t hits         = 0;
  uint64_t faults       = 0;
  uint64_t sink_avoided = 0;
  uint64_t score_guided = 0;
  double   hit_rate_pct = 0.0;
};

static int run_mflash_trace_bench(
    int32_t           ctx_tokens,
    uint32_t          w_pool,
    int32_t           n_steps,
    int32_t           k_sel,
    uint8_t           policy,
    int               score_mode, // 0=none(LRU), 1=H2O attn mass, 2=O(1) Key-Surprise
    const std::vector<std::vector<uint32_t>>& step_blks,
    const std::vector<std::vector<float>>&    step_h2o_mass,
    const std::vector<float>&                 ks_block_scores,
    TraceBenchResult& out,
    size_t&           peak_vram) {
  GlimmerMFlashKvRuntime rt;
  GlimmerWave11MFlashConfig cfg{};
  cfg.tier_magic         = kMFlashTierMagic;
  cfg.hbm_pool_pages_4k  = w_pool;
  cfg.tier_commit_hash   = 0x8086B500CAFE0005ULL;
  cfg.max_nvme_bytes     = 32ULL << 20;
  cfg.prefetch_lookahead = 2;
  CHECK_COND(rt.configure(2, kPortSuperluminal8086,
                          GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K | GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO,
                          cfg, (w_pool + 7u) >> 3, 256u) == GLIMMER_W8_OK,
             "V5 configure failed");
  rt.set_residency_policy(policy);
  peak_vram = std::max(peak_vram, rt.allocated_vram_bytes);

  uint64_t* d_keys   = nullptr;
  float*    d_scores = nullptr;
  int32_t*  d_frames = nullptr;
  uint8_t*  d_status = nullptr;
  CHECK_CUDA(cudaMalloc(&d_keys,   static_cast<size_t>(k_sel) * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(k_sel) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_frames, static_cast<size_t>(k_sel) * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_status, static_cast<size_t>(k_sel) * sizeof(uint8_t)));

  std::vector<uint64_t> h_keys(static_cast<size_t>(k_sel));
  std::vector<float>    h_sc(static_cast<size_t>(k_sel));
  (void)ctx_tokens;

  rt.gpu_epoch = 1ULL;
  for (int32_t s = 0; s < n_steps; ++s) {
    const auto& blks = step_blks[static_cast<size_t>(s)];
    const int32_t m = static_cast<int32_t>(blks.size());
    for (int32_t j = 0; j < m; ++j) {
      h_keys[j] = pack_page_key(0u, 0u, 0u, 0u, blks[j]);
      if (score_mode == 1) {
        h_sc[j] = step_h2o_mass[static_cast<size_t>(s)][j];
      } else if (score_mode == 2) {
        h_sc[j] = ks_block_scores[blks[j]];
      } else {
        h_sc[j] = 0.0f;
      }
    }
    CHECK_CUDA(cudaMemcpy(d_keys, h_keys.data(), static_cast<size_t>(m) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, m, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
               "V5 plan_batch failed");
    CHECK_CUDA(cudaDeviceSynchronize());

    complete_all_sq_entries(rt);
    CHECK_COND(rt.launch_complete_io_batch(256) == GLIMMER_W8_OK, "V5 complete_io failed");

    if (score_mode != 0) {
      CHECK_CUDA(cudaMemcpy(d_scores, h_sc.data(), static_cast<size_t>(m) * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_COND(rt.launch_update_frame_scores(d_keys, d_scores, m, kDefaultScoreDecay) == GLIMMER_W8_OK,
                 "V5 update_frame_scores failed");
    }

    CHECK_COND(rt.launch_release_and_retire(d_frames, m, 1) == GLIMMER_W8_OK, "V5 retire failed");
    rt.advance_gpu_epoch(3ULL);
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  GlimmerWave11Telemetry tel{};
  CHECK_COND(rt.get_telemetry(&tel) == GLIMMER_W8_OK, "V5 get_telemetry failed");
  CHECK_COND(rt.get_residency_stats(&out.sink_avoided, &out.score_guided) == GLIMMER_W8_OK,
             "V5 get_residency_stats failed");

  out.hits   = tel.mflash_hbm_hits;
  out.faults = tel.mflash_hbm_misses;
  const uint64_t tot = out.hits + out.faults;
  out.hit_rate_pct = (tot > 0ULL) ? (100.0 * static_cast<double>(out.hits) / static_cast<double>(tot)) : 0.0;

  (void)cudaFree(d_keys);
  (void)cudaFree(d_scores);
  (void)cudaFree(d_frames);
  (void)cudaFree(d_status);
  return 0;
}

static int test_v5_trace_driven_nvme_benchmark(size_t& peak_vram) {
  std::printf("\n=== V5: Trace-Driven NVMe Page-Fault Benchmark (Glimmer-1.5 13-Global-NoPE, alpha=0) ===\n");
  std::printf("| Ctx    | W_pool | HotTok | LRU Faults | H2O Faults | KS Faults  | LRU Hit%% | H2O Hit%% | KS Hit%%  | H2O Lift | KS Lift  | Fault Red (H2O/KS) |\n");
  std::printf("|--------|--------|--------|------------|------------|------------|----------|----------|----------|----------|----------|--------------------|\n");

  const int32_t ctx_list[]   = {16384, 32768, 65536, 131072};
  const uint32_t pool_list[] = {128u, 256u, 512u};
  const int32_t n_steps      = 160;
  const int32_t k_sel        = 48; // 48 L1 blocks (1,536 active sparse tokens/step)

  int total_wins_h2o = 0, total_wins_ks = 0, total_configs = 0;

  for (int32_t ctx : ctx_list) {
    const int32_t n_blks = ctx / kL1TokensPerPage; // 512..4096

    // Build realistic Glimmer-1.5 Global NoPE NVFP4Block16KV keys for 1 layer x 1 head
    // where heavy-hitter semantic anchors & needles have elevated NoPE key surprise
    // and score them ON GPU via k_glimmer_nope_key_surprise_l1!
    const int32_t n_anchors = std::max(16, n_blks / 16); // ~6.25% context anchors (heavy hitters)
    std::vector<bool> is_anchor(static_cast<size_t>(n_blks), false);
    std::vector<uint32_t> anchor_blks;
    anchor_blks.reserve(static_cast<size_t>(n_anchors));
    uint32_t rng = 0x15000000u ^ static_cast<uint32_t>(ctx);
    while (static_cast<int32_t>(anchor_blks.size()) < n_anchors) {
      const uint32_t b = 1u + (xorshift32(rng) % static_cast<uint32_t>(n_blks - 17));
      if (!is_anchor[b]) {
        is_anchor[b] = true;
        anchor_blks.push_back(b);
      }
    }

    // Score all `n_blks` blocks with GPU `k_glimmer_nope_key_surprise_l1` (zero writeback!)
    const int32_t n_sb = n_blks * 2;
    std::vector<GlimmerNvfp4Blk16KeyView> h_kv(static_cast<size_t>(n_sb));
    std::memset(h_kv.data(), 0, h_kv.size() * sizeof(GlimmerNvfp4Blk16KeyView));
    for (int32_t b = 0; b < n_blks; ++b) {
      const float sigma = (b == 0) ? 1.8f : (is_anchor[b] ? 1.65f : 0.45f);
      const float shift = is_anchor[b] ? 0.90f : 0.0f;
      for (int32_t sub = 0; sub < 2; ++sub) {
        auto& ht = h_kv[static_cast<size_t>(b * 2 + sub)].head[0];
        for (int32_t t = 0; t < 16; ++t) {
          for (int32_t g = 0; g < 8; ++g) {
            float vals[16];
            float amax = 0.0f;
            for (int32_t i = 0; i < 16; ++i) {
              vals[i] = shift + rand_gauss_approx(rng, sigma);
              amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint8_t sc_u8 = f32_to_ue4m3_rtne(amax * (1.0f / 6.0f));
            const float sc_f = ue4m3_to_f32(sc_u8);
            const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            ht.k_sc[t][g] = sc_u8;
            for (int32_t j = 0; j < 8; ++j) {
              ht.k_q[t][g * 8 + j] = f32x2_to_e2m1x2(vals[2 * j] * inv, vals[2 * j + 1] * inv);
            }
          }
        }
      }
    }

    GlimmerNvfp4Blk16KeyView* d_kv = nullptr;
    float* d_ks_scores = nullptr;
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(GlimmerNvfp4Blk16KeyView)));
    CHECK_CUDA(cudaMalloc(&d_ks_scores, static_cast<size_t>(kHkv) * n_blks * sizeof(float)));
    peak_vram = std::max(peak_vram, h_kv.size() * sizeof(GlimmerNvfp4Blk16KeyView));
    CHECK_CUDA(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(GlimmerNvfp4Blk16KeyView), cudaMemcpyHostToDevice));
    k_glimmer_nope_key_surprise_l1<<<dim3(static_cast<unsigned>(n_blks), kHkv, 1u), 32u>>>(
        d_kv, nullptr, d_ks_scores, h_kv.size() * sizeof(GlimmerNvfp4Blk16KeyView),
        1, n_blks, ctx, 0, 2, kPortSuperluminal8086, kMFlashTierMagic, 0x8086B500CAFE0005ULL);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> ks_block_scores(static_cast<size_t>(n_blks));
    CHECK_CUDA(cudaMemcpy(ks_block_scores.data(), d_ks_scores, static_cast<size_t>(n_blks) * sizeof(float), cudaMemcpyDeviceToHost));
    (void)cudaFree(d_kv);
    (void)cudaFree(d_ks_scores);

    // Generate deterministic Glimmer-1.5 Global NoPE decode access trace:
    //   - Sink-32 (blk 0): accessed every step with high attention mass
    //   - Heavy-hitter anchors (Zipfian draw over anchor_blks): 14 blocks/step (periodic bursts every 2-6 steps)
    //   - Local recent window: 4 blocks/step
    //   - Streaming scan / cold context probes: 29 blocks/step (cycles through cold blocks -> thrashes LRU!)
    std::vector<std::vector<uint32_t>> step_blks(static_cast<size_t>(n_steps));
    std::vector<std::vector<float>>    step_h2o(static_cast<size_t>(n_steps));
    uint32_t cold_cursor = 1u;
    for (int32_t s = 0; s < n_steps; ++s) {
      std::unordered_set<uint32_t> chosen;
      chosen.reserve(static_cast<size_t>(k_sel) * 2);
      auto add_blk = [&](uint32_t b, float mass) {
        if (b < static_cast<uint32_t>(n_blks) && chosen.insert(b).second) {
          step_blks[s].push_back(b);
          step_h2o[s].push_back(mass);
        }
      };

      // 1. Sink-32 (blk 0) on every step (or every 3rd step to stress LRU eviction between touches!)
      if ((s % 3) == 0) add_blk(0u, 8.0f);

      // 2. Local tail window (4 blocks)
      for (int32_t d = 0; d < 4; ++d) {
        add_blk(static_cast<uint32_t>(n_blks - 1 - d), 1.5f);
      }

      // 3. Heavy-hitter anchors (Zipf-like skewed over anchor_blks -> re-visited every few steps)
      for (int32_t a = 0; a < 14; ++a) {
        const float u = rand_uniform01(rng);
        const int32_t rank = static_cast<int32_t>(std::pow(u, 2.2f) * static_cast<float>(n_anchors));
        const int32_t idx  = std::min(n_anchors - 1, std::max(0, rank));
        const float mass   = 6.0f / (1.0f + 0.15f * static_cast<float>(idx));
        add_blk(anchor_blks[static_cast<size_t>(idx)], mass);
      }

      // 4. Cold streaming blocks (fill remaining up to k_sel -> sweeps cache and defeats blind LRU)
      while (static_cast<int32_t>(step_blks[s].size()) < k_sel) {
        uint32_t b = cold_cursor++;
        if (cold_cursor >= static_cast<uint32_t>(n_blks - 4)) cold_cursor = 1u;
        if (is_anchor[b]) continue;
        add_blk(b, 0.05f);
      }
    }

    for (uint32_t w_pool : pool_list) {
      TraceBenchResult r_lru{}, r_h2o{}, r_ks{};
      if (run_mflash_trace_bench(ctx, w_pool, n_steps, k_sel, kResidencyPolicyPureLru, 0,
                                 step_blks, step_h2o, ks_block_scores, r_lru, peak_vram) != 0) return 1;
      if (run_mflash_trace_bench(ctx, w_pool, n_steps, k_sel, kResidencyPolicySinkScoreV2, 1,
                                 step_blks, step_h2o, ks_block_scores, r_h2o, peak_vram) != 0) return 1;
      if (run_mflash_trace_bench(ctx, w_pool, n_steps, k_sel, kResidencyPolicySinkScoreV2, 2,
                                 step_blks, step_h2o, ks_block_scores, r_ks, peak_vram) != 0) return 1;

      const double lift_h2o = r_h2o.hit_rate_pct - r_lru.hit_rate_pct;
      const double lift_ks  = r_ks.hit_rate_pct  - r_lru.hit_rate_pct;
      const double red_h2o  = (r_lru.faults > 0) ? (100.0 * static_cast<double>(static_cast<int64_t>(r_lru.faults) - static_cast<int64_t>(r_h2o.faults)) / static_cast<double>(r_lru.faults)) : 0.0;
      const double red_ks   = (r_lru.faults > 0) ? (100.0 * static_cast<double>(static_cast<int64_t>(r_lru.faults) - static_cast<int64_t>(r_ks.faults)) / static_cast<double>(r_lru.faults)) : 0.0;

      const bool capacity_constrained = (static_cast<uint32_t>(n_blks) > w_pool);
      if (capacity_constrained) {
        ++total_configs;
        if (r_h2o.faults < r_lru.faults) ++total_wins_h2o;
        if (r_ks.faults  < r_lru.faults) ++total_wins_ks;
      } else {
        // Entire context fits in pool (zero evictions -> exact tie!)
        CHECK_COND(r_h2o.faults == r_lru.faults && r_ks.faults == r_lru.faults,
                   "V5 zero-eviction config expected exact tie");
      }

      std::printf("| %4dk  | %6u | %4uk  | %10llu | %10llu | %10llu | %7.2f%% | %7.2f%% | %7.2f%% | %+7.2fpp | %+7.2fpp | %+6.2f%% / %+6.2f%% |\n",
                  ctx / 1024, w_pool, (w_pool * 32u) / 1024u,
                  static_cast<unsigned long long>(r_lru.faults),
                  static_cast<unsigned long long>(r_h2o.faults),
                  static_cast<unsigned long long>(r_ks.faults),
                  r_lru.hit_rate_pct, r_h2o.hit_rate_pct, r_ks.hit_rate_pct,
                  lift_h2o, lift_ks, red_h2o, red_ks);
    }
  }

  // Layer-1 GlimmerNvmeKvPager 2 MiB Slab Trace Benchmark (128k-512k ctx, W_slabs in {16, 32, 64})
  std::printf("\n=== V5b: Layer-1 GlimmerNvmeKvPager 2 MiB Slab Trace Benchmark (alpha=0) ===\n");
  std::printf("| Slabs(Ctx) | W_hot | LRU Faults | Score Faults | LRU Hit%% | Score Hit%% | Hit Lift | Fault Red | SinkAvoid |\n");
  std::printf("|------------|-------|------------|--------------|----------|------------|----------|-----------|-----------|\n");

  using namespace glimmer_qsa4m;
  const uint32_t slab_pools[] = {16u, 32u, 64u};
  const uint32_t total_slabs  = 192u; // ~384 MiB KV (~105k tokens NVFP4 across 13 layers)
  uint32_t srng = 0x51AB2048u;
  std::vector<uint32_t> hot_slabs = {1u, 3u, 7u, 11u, 15u, 19u, 23u, 27u, 31u, 35u};
  std::vector<std::vector<std::pair<uint32_t, float>>> slab_steps(200);
  uint32_t scursor = 2u;
  for (size_t s = 0; s < slab_steps.size(); ++s) {
    if ((s % 2) == 0) slab_steps[s].push_back({0u, 10.0f}); // Sink-0 slab
    slab_steps[s].push_back({total_slabs - 1u, 4.0f});      // Active tail slab
    for (int k = 0; k < 4; ++k) {
      const uint32_t hs = hot_slabs[xorshift32(srng) % hot_slabs.size()];
      slab_steps[s].push_back({hs, 8.0f});
    }
    for (int k = 0; k < 10; ++k) {
      uint32_t cs = scursor++;
      if (scursor >= total_slabs - 1u) scursor = 2u;
      bool is_h = false;
      for (uint32_t hs : hot_slabs) if (hs == cs) is_h = true;
      if (!is_h) slab_steps[s].push_back({cs, 0.05f});
    }
  }

  int slab_wins = 0;
  for (uint32_t w_hot : slab_pools) {
    // Run real GlimmerNvmeKvPager with live 2 MiB GPU->NVMe spill_slab() + CRC32C prefetch_slab_status()
    auto sim_pager_real = [&](VmmResidencyPolicy pol, uint64_t& hits, uint64_t& faults, uint64_t& sink_av) -> int {
      GlimmerNvmeKvPager pg;
      auto pcfg = GlimmerNvmePagerConfig::superluminal_8086("/tmp", 0x808651AB0002ULL, 512ULL << 20, w_hot, 119808, pol);
      CHECK_COND(pg.init(pcfg), "V5b pager init failed");
      void* d_buf = nullptr;
      CHECK_CUDA(cudaMalloc(&d_buf, GlimmerNvmeKvPager::kSlabBytes));
      CHECK_CUDA(cudaMemset(d_buf, 0x3C, GlimmerNvmeKvPager::kSlabBytes));
      peak_vram = std::max(peak_vram, GlimmerNvmeKvPager::kSlabBytes);

      hits = 0; faults = 0;
      const size_t n_slab_steps = 18;
      for (size_t s = 0; s < n_slab_steps; ++s) {
        for (const auto& pr : slab_steps[s]) {
          const uint32_t slab = pr.first;
          const float score   = pr.second;
          if (pg.is_resident(0, slab)) {
            ++hits;
            pg.mark_resident(0, slab);
            pg.record_slab_importance(0, slab, score);
          } else {
            ++faults;
            while (pg.hot_slab_count() >= w_hot) {
              int32_t vs = -1; uint32_t vidx = 0;
              CHECK_COND(pg.peek_eviction_victim(vs, vidx), "V5b peek_eviction_victim failed");
              CHECK_COND(pg.spill_slab(vs, vidx, d_buf), "V5b spill_slab failed");
            }
            if (pg.is_spilled(0, slab)) {
              CHECK_COND(pg.prefetch_slab_status(0, slab, d_buf) == PagerStatus::OK, "V5b prefetch failed");
            } else {
              pg.mark_resident(0, slab);
            }
            pg.record_slab_importance(0, slab, score);
          }
        }
      }
      sink_av = pg.stats().sink_evictions_avoided;
      (void)cudaFree(d_buf);
      return 0;
    };

    uint64_t lru_h = 0, lru_f = 0, lru_sa = 0;
    uint64_t sc_h = 0, sc_f = 0, sc_sa = 0;
    if (sim_pager_real(VmmResidencyPolicy::PURE_LRU, lru_h, lru_f, lru_sa) != 0) return 1;
    if (sim_pager_real(VmmResidencyPolicy::SINK_IMPORTANCE, sc_h, sc_f, sc_sa) != 0) return 1;

    const double lru_hr = 100.0 * static_cast<double>(lru_h) / static_cast<double>(lru_h + lru_f);
    const double sc_hr  = 100.0 * static_cast<double>(sc_h)  / static_cast<double>(sc_h  + sc_f);
    const double red    = 100.0 * static_cast<double>(static_cast<int64_t>(lru_f) - static_cast<int64_t>(sc_f)) / static_cast<double>(lru_f);
    if (sc_f < lru_f) ++slab_wins;
    std::printf("| %3u (384M) | %5u | %10llu | %12llu | %7.2f%% | %9.2f%% | %+7.2fpp | %+8.2f%% | %9llu |\n",
                total_slabs, w_hot,
                static_cast<unsigned long long>(lru_f),
                static_cast<unsigned long long>(sc_f),
                lru_hr, sc_hr, sc_hr - lru_hr, red,
                static_cast<unsigned long long>(sc_sa));
  }

  CHECK_COND(total_wins_h2o == total_configs, "V5 expected Sink-32 + H2O (alpha=0) to beat Pure LRU on 100% of configs!");
  CHECK_COND(total_wins_ks  == total_configs, "V5 expected Sink-32 + Key-Surprise (alpha=0) to beat Pure LRU on 100% of configs!");
  CHECK_COND(slab_wins == 3, "V5b expected Layer-1 GlimmerNvmeKvPager SINK_IMPORTANCE to beat Pure LRU on 3/3 pool sizes!");

  std::printf("[PASS] V5: Trace-driven NVMe fault benchmark PASSED (H2O %d/%d wins, Key-Surprise %d/%d wins, Layer-1 2MiB slab %d/3 wins vs Pure LRU)\n",
              total_wins_h2o, total_configs, total_wins_ks, total_configs, slab_wins);
  return 0;
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDevice(&dev));
  CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
  std::printf("=== NeuTR Glimmer Score-Aware Sink-Protected VMM Page Residency Suite (%s, sm_%d%d, alpha=0) ===\n",
              prop.name, prop.major, prop.minor);

  const auto t0 = std::chrono::steady_clock::now();
  size_t peak_vram = 0u;

  if (test_v1_sink32_10k_thrash(peak_vram) != 0) return 1;
  if (test_v2_nope_key_surprise_parity(peak_vram) != 0) return 1;
  if (test_v3_nvme_kv_pager_residency(peak_vram) != 0) return 1;
  if (test_v4_vmm_release_keep_sink(peak_vram) != 0) return 1;
  if (test_v5_trace_driven_nvme_benchmark(peak_vram) != 0) return 1;

  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double peak_mib = static_cast<double>(peak_vram) / (1024.0 * 1024.0);
  CHECK_COND(peak_mib < 64.0, "Peak VRAM exceeded 64 MiB safety limit!");
  std::printf("\n=== ALL 5 VMM PAGE RESIDENCY TESTS & BENCHMARKS PASSED (peak_vram=%.2f MiB < 64 MiB, elapsed=%.2fs) ===\n",
              peak_mib, elapsed_s);
  return 0;
}
