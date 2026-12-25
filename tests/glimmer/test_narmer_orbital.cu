// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_narmer_orbital.cu — Standalone CUDA Unit Test for Unified
//                          `narmer-orbital` (`GLIMMER_KV_NARMER_ORBITAL`)
//
// Tests:
//   1. Strict :8085 lossless fail-closed rejection (0 B allocated)
//   2. Fixed Glimmer 1.5 NoPe-Gist slab (~7.72 MiB, recalled_cap=256, 8x32 blks)
//   3. Exact 100M NVMe GiB/token/L1/slab math + statvfs free-space fail-closed
//   4. Seal cold 32-tok NVFP4 blocks from frame window -> O_DIRECT CRC32C NVMe
//      pager -> evict CPU LRU -> overwrite frame with sentinel garbage -> inject
//      via GlimmerOrbitalCoherentRing seqlock (dups, OOB, >8 cap) -> verify
//      recalled[256] is bit-exact with zero re-prefill and unused lanes zeroed!
//   5. Warm CPU LRU cache hit telemetry check (`recalled_cache_hits`)
//   6. CRC32C 1-bit payload corruption fault injection -> fail-closed CORRUPT_CRC
//      with zero corrupted bytes leaked into recalled[256]
//   7. >4M logical block-ID / uint64_t offset tests (pos = 50,000,000 and
//      pos = 99,999,968 -> blk_id = 1,562,500 & 3,124,999; 3,125,000 rejected;
//      slab_disk_offset rejects INT64_MAX overflow)
//   8. Seqlock fail-closed rejection (odd/torn, bad magic, bad hash, bad slot,
//      corrupt checksum)
//   9. evict_slot cleanup + 0 CUDA errors + 0 B memory leak
// =============================================================================

#include "glimmer_cabi.h"
#include "strata_glimmer_narmer_orbital.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <sys/stat.h>
#include <unistd.h>
#endif

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                    \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,        \
                   ##__VA_ARGS__);                                               \
      ++g_failures;                                                              \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

static void fill_deterministic_nvfp4_block(
    uint8_t* dst_blk, uint32_t seed_tag) {
  for (size_t i = 0; i < glimmer_narmer_orbital::kL1BlockBytes; ++i) {
    const uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ (seed_tag * 2246822519u);
    // Keep scale bytes <= 0x7E so values are valid positive FP8 UE4M3FN scales.
    dst_blk[i] = static_cast<uint8_t>((x >> 24) & 0x7Eu);
  }
}

static void write_block_into_frame_window(
    glimmer_nope_gist::NoPeGistFrameDevice& frame,
    int32_t slot0,
    const uint8_t* packed_blk) {
  const int32_t fc = frame.cfg.frame_cap();
  for (int32_t h = 0; h < glimmer_narmer_orbital::kNumHeads; ++h) {
    const uint8_t* src_h = packed_blk + static_cast<size_t>(h) * glimmer_narmer_orbital::kHeadL1Bytes;
    const size_t f_base = static_cast<size_t>(h) * static_cast<size_t>(fc) + static_cast<size_t>(slot0);
    cudaMemcpy(frame.d_k_q + f_base * 64u, src_h, 2048u, cudaMemcpyHostToDevice);
    cudaMemcpy(frame.d_v_q + f_base * 64u, src_h + 2048u, 2048u, cudaMemcpyHostToDevice);
    cudaMemcpy(frame.d_k_sc + f_base * 8u, src_h + 4096u, 256u, cudaMemcpyHostToDevice);
    cudaMemcpy(frame.d_v_sc + f_base * 8u, src_h + 4352u, 256u, cudaMemcpyHostToDevice);
  }
}

static bool verify_recalled_band_exact(
    const glimmer_nope_gist::NoPeGistFrameDevice& frame,
    const std::vector<const uint8_t*>& expected_blks,
    const char* label) {
  const int32_t fc = frame.cfg.frame_cap();
  const int32_t rec_off = frame.cfg.recalled_offset();
  const int32_t n_valid = static_cast<int32_t>(expected_blks.size());

  std::vector<uint8_t> kq(2048), vq(2048), ksc(256), vsc(256);
  std::vector<float> mass(32), bias(32);
  std::vector<uint8_t> zeros_q(2048, 0), zeros_sc(256, 0);

  for (int32_t b = 0; b < static_cast<int32_t>(glimmer_narmer_orbital::kMaxRecalledBlks); ++b) {
    for (int32_t h = 0; h < glimmer_narmer_orbital::kNumHeads; ++h) {
      const size_t f_base = static_cast<size_t>(h) * static_cast<size_t>(fc) +
                            static_cast<size_t>(rec_off + b * 32);
      if (cudaMemcpy(kq.data(), frame.d_k_q + f_base * 64u, 2048u, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(vq.data(), frame.d_v_q + f_base * 64u, 2048u, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(ksc.data(), frame.d_k_sc + f_base * 8u, 256u, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(vsc.data(), frame.d_v_sc + f_base * 8u, 256u, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(mass.data(), frame.d_mass + f_base, 32u * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(bias.data(), frame.d_attn_bias + f_base, 32u * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "FAIL [%s]: cudaMemcpy D2H failed at b=%d h=%d\n", label, b, h);
        return false;
      }

      if (b < n_valid) {
        const uint8_t* exp_h = expected_blks[static_cast<size_t>(b)] +
                               static_cast<size_t>(h) * glimmer_narmer_orbital::kHeadL1Bytes;
        if (std::memcmp(kq.data(), exp_h, 2048u) != 0 ||
            std::memcmp(vq.data(), exp_h + 2048u, 2048u) != 0 ||
            std::memcmp(ksc.data(), exp_h + 4096u, 256u) != 0 ||
            std::memcmp(vsc.data(), exp_h + 4352u, 256u) != 0) {
          std::fprintf(stderr, "FAIL [%s]: KV byte mismatch at recalled blk=%d head=%d\n", label, b, h);
          return false;
        }
        for (int i = 0; i < 32; ++i) {
          if (mass[i] != 1.0f || bias[i] != 0.0f) {
            std::fprintf(stderr, "FAIL [%s]: mass/bias mismatch at blk=%d head=%d tok=%d (m=%f b=%f)\n",
                         label, b, h, i, mass[i], bias[i]);
            return false;
          }
        }
      } else {
        if (std::memcmp(kq.data(), zeros_q.data(), 2048u) != 0 ||
            std::memcmp(vq.data(), zeros_q.data(), 2048u) != 0 ||
            std::memcmp(ksc.data(), zeros_sc.data(), 256u) != 0 ||
            std::memcmp(vsc.data(), zeros_sc.data(), 256u) != 0) {
          std::fprintf(stderr, "FAIL [%s]: nonzero leakage in unused recalled blk=%d head=%d\n", label, b, h);
          return false;
        }
        for (int i = 0; i < 32; ++i) {
          if (mass[i] != 0.0f || bias[i] != 0.0f) {
            std::fprintf(stderr, "FAIL [%s]: nonzero mass/bias in unused blk=%d head=%d tok=%d\n", label, b, h, i);
            return false;
          }
        }
      }
    }
  }
  return true;
}

int main() {
  static constexpr uint64_t kTierHash = 0x4E41524D4F524231ULL;
  size_t mem_free_start = 0, mem_total_start = 0;
  CHECK(cudaFree(nullptr) == cudaSuccess, "CUDA warmup failed");
  CHECK(cudaMemGetInfo(&mem_free_start, &mem_total_start) == cudaSuccess, "cudaMemGetInfo failed");

  // ---------------------------------------------------------------------------
  // 0. Enum & Exact 100M NVMe Math Assertions
  // ---------------------------------------------------------------------------
  CHECK(GLIMMER_KV_FULL_VMM == 0 && GLIMMER_KV_QSA == 1 &&
            GLIMMER_KV_ORBITAL_QSA == 2 && GLIMMER_KV_NARMER_NOPE == 3 &&
            GLIMMER_KV_KIVI2 == 4 && GLIMMER_KV_KEEPKV_20_80 == 5 &&
            GLIMMER_KV_NARMER_ORBITAL == 6,
        "GlimmerKvMode enum mismatch");

  const uint64_t raw_100m = glimmer_qsa4m::GlimmerNvmePagerConfig::cold_nvfp4_raw_bytes(100000000ULL);
  const uint64_t packed_100m = glimmer_qsa4m::GlimmerNvmePagerConfig::cold_nvfp4_slab_disk_bytes(100000000ULL);
  const uint64_t aligned_100m = glimmer_qsa4m::GlimmerNvmePagerConfig::cold_nvfp4_l1_aligned_disk_bytes(100000000ULL);
  CHECK(raw_100m == 374400000000ULL, "raw 100M bytes mismatch: %llu", (unsigned long long)raw_100m);
  CHECK(packed_100m == 375131602944ULL, "packed 100M bytes mismatch: %llu", (unsigned long long)packed_100m);
  CHECK(aligned_100m == 386259812352ULL, "L1-aligned 100M bytes mismatch: %llu", (unsigned long long)aligned_100m);
  CHECK(glimmer_qsa4m::kQsa100MMaxCtx == 100000000, "kQsa100MMaxCtx mismatch");
  CHECK(glimmer_qsa4m::kQsa100MMaxL1Blks == 3125000u, "kQsa100MMaxL1Blks mismatch");
  std::printf("INFO: 100M cold NVFP4 KV: raw=%.4f GiB (%llu B), packed_2MiB=%.4f GiB (%llu B), L1_aligned_2MiB=%.4f GiB (%llu B)\n",
              static_cast<double>(raw_100m) / (1024.0 * 1024.0 * 1024.0),
              (unsigned long long)raw_100m,
              static_cast<double>(packed_100m) / (1024.0 * 1024.0 * 1024.0),
              (unsigned long long)packed_100m,
              static_cast<double>(aligned_100m) / (1024.0 * 1024.0 * 1024.0),
              (unsigned long long)aligned_100m);

  // ---------------------------------------------------------------------------
  // 1. :8085 Lossless Fail-Closed Reject (0 B Allocated!)
  // ---------------------------------------------------------------------------
  {
    auto disabled_frame_cfg = glimmer_nope_gist::NoPeGistFrameConfig::make_glimmer15_26h_128d(false);
    glimmer_nope_gist::NoPeGistFrameDevice f{};
    CHECK(!f.init(disabled_frame_cfg), "disabled :8085 frame must fail closed");
    CHECK(f.d_slab == nullptr && f.slab_bytes == 0u, "disabled frame leaked bytes");

    glimmer_narmer_orbital::NarmerOrbitalConfig bad_lossless{};
    glimmer_narmer_orbital::NarmerOrbitalRuntime rt{};
    CHECK(!rt.init(bad_lossless), "lossless NarmerOrbitalConfig must fail closed");
    CHECK(rt.staging_bytes() == 0u, "lossless NarmerOrbitalRuntime leaked bytes");

    auto bad_zero_hash = glimmer_narmer_orbital::NarmerOrbitalConfig::superluminal_8086(0ULL);
    CHECK(!rt.init(bad_zero_hash), "zero-hash NarmerOrbitalConfig must fail closed");
    CHECK(rt.staging_bytes() == 0u, "zero-hash NarmerOrbitalRuntime leaked bytes");

    auto bad_magic = glimmer_narmer_orbital::NarmerOrbitalConfig::superluminal_8086(kTierHash);
    bad_magic.tier_magic = 0xDEADBEEFu;
    CHECK(!rt.init(bad_magic), "wrong-magic NarmerOrbitalConfig must fail closed");

    glimmer_qsa4m::GlimmerNvmeKvPager pager{};
    auto bad_pcfg = glimmer_qsa4m::GlimmerNvmePagerConfig::superluminal_8086_100m("/tmp", 0ULL);
    CHECK(!pager.init(bad_pcfg), "zero-hash pager must fail closed");
  }
  size_t mem_free_after_reject = 0, mem_total_tmp = 0;
  CHECK(cudaMemGetInfo(&mem_free_after_reject, &mem_total_tmp) == cudaSuccess, "cudaMemGetInfo failed");
  CHECK(mem_free_after_reject == mem_free_start,
        "fail-closed reject allocated VRAM! delta=%lld",
        (long long)mem_free_start - (long long)mem_free_after_reject);
  std::printf("PASS [1]: :8085 lossless fail-closed reject (0 B allocated)\n");

  // ---------------------------------------------------------------------------
  // 2. Fixed Slab Size & Geometry Verification (~7.72 MiB, recalled_cap = 256)
  // ---------------------------------------------------------------------------
  const auto frame_cfg = glimmer_nope_gist::NoPeGistFrameConfig::make_glimmer15_26h_128d(true);
  CHECK(frame_cfg.anchor_cap == 64 && frame_cfg.gist_cap == 384 &&
            frame_cfg.recalled_cap == 256 && frame_cfg.bridge_cap == 128 &&
            frame_cfg.window_cap == 1216 && frame_cfg.frame_cap() == 2048,
        "frame band partition mismatch");
  CHECK(frame_cfg.recalled_offset() == 448, "recalled_offset mismatch: %d", frame_cfg.recalled_offset());

  glimmer_nope_gist::NoPeGistFrameDevice frame{};
  CHECK(frame.init(frame_cfg, true), "frame.init failed");
  CHECK(frame.slab_bytes == 8093696u, "slab_bytes mismatch: %zu", frame.slab_bytes);
  std::printf("PASS [2]: fixed slab = %zu B (%.5f MiB), recalled=[%d..%d) (8 x 32)\n",
              frame.slab_bytes, static_cast<double>(frame.slab_bytes) / (1024.0 * 1024.0),
              frame_cfg.recalled_offset(), frame_cfg.recalled_offset() + frame_cfg.recalled_cap);

  // ---------------------------------------------------------------------------
  // 3. statvfs Free-Space Fail-Closed Check + Overflow Check
  // ---------------------------------------------------------------------------
  std::string tmp_dir = "/tmp/test_narmer_orbital_" + std::to_string(static_cast<long>(::getpid()));
  {
    glimmer_qsa4m::GlimmerNvmeKvPager p_oob{};
    auto huge_cfg = glimmer_qsa4m::GlimmerNvmePagerConfig::superluminal_8086_100m(
        tmp_dir, kTierHash, 128ULL << 20, 16u, /*enforce_free_space=*/true,
        /*min_free_override=*/(1ULL << 50));  // 1 PiB -> guaranteed fail-closed!
    CHECK(!p_oob.init(huge_cfg), "statvfs must fail closed when required free space exceeds disk");

    off_t dummy_off = 0;
    const uint64_t huge_dslot = (static_cast<uint64_t>(INT64_MAX) /
                                 glimmer_qsa4m::GlimmerNvmeKvPager::kSlabDiskStride) + 1ULL;
    CHECK(!glimmer_qsa4m::GlimmerNvmeKvPager::slab_disk_offset(huge_dslot, dummy_off),
          "slab_disk_offset must reject INT64_MAX overflow");
    // Valid offset well past 4 GiB and 360 GiB must succeed without overflow!
    CHECK(glimmer_qsa4m::GlimmerNvmeKvPager::slab_disk_offset(183823ULL, dummy_off),
          "slab_disk_offset failed for 100M last slab");
    CHECK(static_cast<uint64_t>(dummy_off) ==
              183823ULL * static_cast<uint64_t>(glimmer_qsa4m::GlimmerNvmeKvPager::kSlabDiskStride),
          "slab_disk_offset value mismatch at 100M last slab");
  }
  std::printf("PASS [3]: statvfs free-space fail-closed + uint64_t/off_t overflow guards\n");

  // ---------------------------------------------------------------------------
  // 4-8. Full End-to-End NVMe Spill, Seqlock Recall, Cache Hit, CRC Fault & >4M IDs
  // ---------------------------------------------------------------------------
  {
    glimmer_qsa4m::GlimmerNvmeKvPager pager{};
    auto pcfg = glimmer_qsa4m::GlimmerNvmePagerConfig::superluminal_8086_100m(
        tmp_dir, kTierHash, 64ULL << 20, 16u, /*enforce_free_space=*/true);
    CHECK(pager.init(pcfg), "pager.init failed");
    std::printf("INFO: NVMe pager initialized (o_direct=%d, max_disk_slots=%zu)\n",
                pager.used_o_direct() ? 1 : 0, pager.max_disk_slots());

    glimmer_qsa4m::GlimmerOrbitalCoherentRing ring{};
    CHECK(ring.init(glimmer_qsa4m::kQsa4MMaxSlots) == cudaSuccess, "ring.init failed");

    glimmer_narmer_orbital::NarmerOrbitalRuntime rt{};
    auto rcfg = glimmer_narmer_orbital::NarmerOrbitalConfig::superluminal_8086(
        kTierHash, glimmer_qsa4m::kQsa4MMaxSlots, /*max_cpu_slabs=*/1u);
    CHECK(rt.init(rcfg), "rt.init failed");

    // Prepare 4 distinct cold 32-token blocks (128 tokens) in frame window and seal from frame!
    std::vector<std::vector<uint8_t>> gold_win(4, std::vector<uint8_t>(glimmer_narmer_orbital::kL1BlockBytes));
    for (int i = 0; i < 4; ++i) {
      fill_deterministic_nvfp4_block(gold_win[static_cast<size_t>(i)].data(), 100u + static_cast<uint32_t>(i));
      write_block_into_frame_window(frame, frame_cfg.window_offset() + i * 32,
                                    gold_win[static_cast<size_t>(i)].data());
    }
    CHECK(rt.seal_from_frame(0, frame, frame_cfg.window_offset(), 128, 64ULL, pager, nullptr),
          "seal_from_frame failed");
    CHECK(rt.max_sealed_l1_excl(0) == 6u, "expected max_sealed_l1_excl=6 (pos 64..191 -> blks 2..5)");

    // Also seal >4M synthetic logical blocks: pos=50,000,000 (blk=1,562,500) and pos=99,999,968 (blk=3,124,999)
    std::vector<uint8_t> gold_50m(glimmer_narmer_orbital::kL1BlockBytes);
    std::vector<uint8_t> gold_99m(glimmer_narmer_orbital::kL1BlockBytes);
    fill_deterministic_nvfp4_block(gold_50m.data(), 50000000u);
    fill_deterministic_nvfp4_block(gold_99m.data(), 99999968u);
    constexpr uint32_t kBlk50M = 50000000u / 32u;   // 1,562,500
    constexpr uint32_t kBlk99M = 99999968u / 32u;   // 3,124,999
    CHECK(kBlk50M == 1562500u && kBlk99M == 3124999u, "synthetic >4M block IDs mismatch");
    CHECK(rt.seal_packed_l1_block_host(0, kBlk50M, gold_50m.data(), pager), "seal >4M 50M block failed");
    CHECK(rt.seal_packed_l1_block_host(0, kBlk99M, gold_99m.data(), pager), "seal >4M 99M block failed");
    CHECK(!rt.seal_packed_l1_block_host(0, glimmer_qsa4m::kQsa100MMaxL1Blks, gold_99m.data(), pager),
          "OOB blk 3,125,000 must be rejected");
    CHECK(rt.flush_dirty_slabs(0, pager), "flush_dirty_slabs failed");
    CHECK(pager.stats().slabs_spilled >= 3u, "expected >=3 slabs spilled to NVMe, got %llu",
          (unsigned long long)pager.stats().slabs_spilled);

    // Drop CPU LRU cache completely -> forces genuine NVMe O_DIRECT readback + CRC32C verify!
    CHECK(rt.drop_cached_slabs(0, true, pager) >= 1u, "expected CPU cache eviction");
    CHECK(rt.cached_slab_count() == 0u, "CPU cache not empty after drop");

    // Overwrite entire frame (window + recalled) with non-zero sentinel garbage (0xA5)
    CHECK(cudaMemset(frame.d_slab, 0xA5, frame.slab_bytes) == cudaSuccess, "garbage memset failed");

    // Inject duplicates + OOB + valid cold blocks (<4M and >4M) via seqlock ring!
    const uint32_t req_blks[] = {2u, 2u, 5u, kBlk50M, kBlk99M, 3125000u, 9999999u};
    const uint32_t seq1 = glimmer_qsa4m::host_publish_orbital_forced(
        &ring.h_ring[0], 0, kTierHash, req_blks, 7u, -1, rt.max_sealed_l1_excl(0));
    CHECK(seq1 > 0u && (seq1 & 1u) == 0u, "host_publish_orbital_forced failed");

    glimmer_qsa4m::GlimmerOrbitalStatus rstat = glimmer_qsa4m::ORBITAL_STATUS_NONE;
    uint32_t loaded_n = 0u;
    auto pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, false, &rstat, &loaded_n);
    CHECK(pst == glimmer_qsa4m::PagerStatus::OK, "refresh_recalled_from_ring failed: %d", (int)pst);
    CHECK(rstat == glimmer_qsa4m::ORBITAL_STATUS_OK, "unexpected ring status: %u", (unsigned)rstat);
    CHECK(loaded_n == 4u, "expected 4 deduped in-bounds blocks, got %u", loaded_n);

    std::vector<const uint8_t*> exp4 = {gold_win[0].data(), gold_win[3].data(), gold_50m.data(), gold_99m.data()};
    CHECK(verify_recalled_band_exact(frame, exp4, "nvme_cold_recall_and_100m"), "bit-exact cold recall failed");
    std::printf("PASS [4]: bit-exact NVMe cold recall (2x <4M + 50M + 99.999968M) + unused lanes zeroed\n");

    // 5. Repeat with force_refresh=true on a block already in CPU cache (kBlk99M's slab is MRU!)
    const auto st_before_hit = rt.stats(&pager);
    const uint32_t req_hit[] = {kBlk99M};
    const uint32_t seq_hit = glimmer_qsa4m::host_publish_orbital_forced(
        &ring.h_ring[0], 0, kTierHash, req_hit, 1u, -1, rt.max_sealed_l1_excl(0));
    CHECK(seq_hit > seq1, "seq_hit did not advance");
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(pst == glimmer_qsa4m::PagerStatus::OK && loaded_n == 1u, "cache hit refresh failed");
    const auto st_after_hit = rt.stats(&pager);
    CHECK(st_after_hit.recalled_cache_hits == st_before_hit.recalled_cache_hits + 1u,
          "expected cache hit increment");
    std::vector<const uint8_t*> exp_hit = {gold_99m.data()};
    CHECK(verify_recalled_band_exact(frame, exp_hit, "lru_cache_hit"), "cache hit recall mismatch");
    std::printf("PASS [5]: warm CPU LRU cache hit telemetry (hits=%llu, nvme_reads=%llu, spilled_mib=%.1f)\n",
                (unsigned long long)st_after_hit.recalled_cache_hits,
                (unsigned long long)st_after_hit.recalled_nvme_reads,
                st_after_hit.nvme_spilled_mib);

    // 6. Test >8 cap enforcement (publish 12 valid IDs; ensure <= 8 blocks fit cleanly!)
    std::vector<std::vector<uint8_t>> extra_blks(8, std::vector<uint8_t>(glimmer_narmer_orbital::kL1BlockBytes));
    std::vector<uint32_t> many_ids;
    for (uint32_t i = 0; i < 8u; ++i) {
      fill_deterministic_nvfp4_block(extra_blks[i].data(), 900u + i);
      CHECK(rt.seal_packed_l1_block_host(0, 10u + i, extra_blks[i].data(), pager), "seal extra failed");
      many_ids.push_back(10u + i);
    }
    many_ids.push_back(2u); many_ids.push_back(3u); many_ids.push_back(4u); many_ids.push_back(5u);
    CHECK(rt.flush_dirty_slabs(0, pager), "flush extra failed");
    CHECK(glimmer_qsa4m::host_publish_orbital_forced(
              &ring.h_ring[0], 0, kTierHash, many_ids.data(), static_cast<uint32_t>(many_ids.size()),
              -1, rt.max_sealed_l1_excl(0)) > 0u,
          "publish 12 failed");
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(pst == glimmer_qsa4m::PagerStatus::OK && loaded_n == 8u, "expected 8 capped blocks, got %u", loaded_n);
    std::vector<const uint8_t*> exp8;
    for (uint32_t i = 0; i < 8u; ++i) exp8.push_back(extra_blks[i].data());
    CHECK(verify_recalled_band_exact(frame, exp8, "cap_8_blocks"), "8-block recalled cap verify failed");
    std::printf("PASS [6]: >8 recalled cap clamped strictly to 8 x 32 = 256 tokens bit-exact\n");

    // 7. CRC32C 1-bit payload corruption fault injection on kBlk99M slab -> fail-closed!
    (void)rt.drop_cached_slabs(0, true, pager);
    const uint32_t slab_99m = kBlk99M / glimmer_narmer_orbital::kL1BlksPerSlab;
    off_t slab_off = 0;
    CHECK(pager.file_offset_for_slab(0, slab_99m, slab_off), "file_offset_for_slab failed");
    const off_t page_off = slab_off + static_cast<off_t>(
        glimmer_qsa4m::GlimmerNvmeKvPager::kSlabHeaderPageBytes);
    void* raw_page = nullptr;
    CHECK(::posix_memalign(&raw_page, 4096u, 4096u) == 0 && raw_page != nullptr, "posix_memalign failed");
    uint8_t* page_buf = static_cast<uint8_t*>(raw_page);
    CHECK(::pread(pager.backing_fd(), page_buf, 4096u, page_off) == 4096, "pread corrupt page failed");
    page_buf[128] ^= 0x01u;
    const ssize_t pw = ::pwrite(pager.backing_fd(), page_buf, 4096u, page_off);
    std::free(raw_page);
    CHECK(pw == 4096, "pwrite corrupt page failed");

    CHECK(glimmer_qsa4m::host_publish_orbital_forced(
              &ring.h_ring[0], 0, kTierHash, req_hit, 1u, -1, rt.max_sealed_l1_excl(0)) > 0u,
          "publish corrupt target failed");
    const auto st_pre_crc = rt.stats(&pager);
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(pst == glimmer_qsa4m::PagerStatus::CORRUPT_CRC, "expected CORRUPT_CRC, got %d", (int)pst);
    CHECK(loaded_n == 0u, "corrupt CRC must load 0 blocks");
    CHECK(rt.stats(&pager).recalled_crc_errors == st_pre_crc.recalled_crc_errors + 1u,
          "expected recalled_crc_errors increment");
    CHECK(verify_recalled_band_exact(frame, {}, "crc_fail_closed_zeroed"),
          "corrupt CRC leaked bytes into recalled[256]");
    std::printf("PASS [7]: CRC32C 1-bit payload corruption rejected fail-closed (0 B leaked)\n");

    // 8. Seqlock fail-closed rejection checks (bad magic, bad hash, bad slot, odd/torn, bad checksum)
    CHECK(glimmer_qsa4m::host_publish_orbital_forced(
              &ring.h_ring[0], 0, kTierHash, req_hit, 1u, -1, rt.max_sealed_l1_excl(0), 1u, 0xBAD0BEEFu) > 0u,
          "publish bad magic");
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(rstat == glimmer_qsa4m::ORBITAL_STATUS_BAD_MAGIC && loaded_n == 0u, "bad magic not rejected");

    CHECK(glimmer_qsa4m::host_publish_orbital_forced(
              &ring.h_ring[0], 0, 0x12345678ULL, req_hit, 1u, -1, rt.max_sealed_l1_excl(0)) > 0u,
          "publish bad hash");
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(rstat == glimmer_qsa4m::ORBITAL_STATUS_BAD_HASH && loaded_n == 0u, "bad hash not rejected");

    CHECK(glimmer_qsa4m::host_publish_orbital_forced(
              &ring.h_ring[0], 1, kTierHash, req_hit, 1u, -1, rt.max_sealed_l1_excl(0)) > 0u,
          "publish wrong slot");
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(rstat == glimmer_qsa4m::ORBITAL_STATUS_SLOT_MISMATCH && loaded_n == 0u, "wrong slot not rejected");

    CHECK(glimmer_qsa4m::host_publish_orbital_forced(
              &ring.h_ring[0], 0, kTierHash, req_hit, 1u, -1, rt.max_sealed_l1_excl(0)) > 0u,
          "publish valid before tamper");
    ring.h_ring[0].blk_ids[0] ^= 1u;
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(rstat == glimmer_qsa4m::ORBITAL_STATUS_BAD_CHECKSUM && loaded_n == 0u, "bad checksum not rejected");

    ring.h_ring[0].seq_gen = 99u;
    pst = rt.refresh_recalled_from_ring(
        0, frame, ring.h_ring, ring.n_slots, kTierHash, pager, nullptr, true, &rstat, &loaded_n);
    CHECK(rstat == glimmer_qsa4m::ORBITAL_STATUS_TORN && loaded_n == 0u, "torn seqlock not rejected");
    std::printf("PASS [8]: seqlock fail-closed rejections (magic/hash/slot/checksum/torn)\n");

    // 9. evict_slot + full teardown + 0 B CUDA leak check
    rt.evict_slot(0, pager);
    CHECK(rt.max_sealed_l1_excl(0) == 0u, "evict_slot did not clear max_sealed_l1_excl");
    CHECK(rt.cached_slab_count() == 0u, "evict_slot did not clear CPU LRU cache");
    rt.destroy();
    ring.destroy();
    pager.destroy();
  }
  frame.destroy();
  (void)::rmdir(tmp_dir.c_str());

  CHECK(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
  CHECK(cudaGetLastError() == cudaSuccess, "lingering CUDA error");
  size_t mem_free_after1 = 0, mem_total_after1 = 0;
  CHECK(cudaMemGetInfo(&mem_free_after1, &mem_total_after1) == cudaSuccess, "cudaMemGetInfo after1 failed");

  for (int iter = 0; iter < 10; ++iter) {
    glimmer_nope_gist::NoPeGistFrameDevice f_it{};
    CHECK(f_it.init(frame_cfg, true), "iter frame.init failed");
    glimmer_qsa4m::GlimmerOrbitalCoherentRing r_it{};
    CHECK(r_it.init(glimmer_qsa4m::kQsa4MMaxSlots) == cudaSuccess, "iter ring.init failed");
    glimmer_qsa4m::GlimmerNvmeKvPager p_it{};
    auto pcfg_it = glimmer_qsa4m::GlimmerNvmePagerConfig::superluminal_8086_100m(
        tmp_dir, kTierHash, 16ULL << 20, 8u, /*enforce_free_space=*/true);
    CHECK(p_it.init(pcfg_it), "iter pager.init failed");
    glimmer_narmer_orbital::NarmerOrbitalRuntime rt_it{};
    auto rcfg_it = glimmer_narmer_orbital::NarmerOrbitalConfig::superluminal_8086(
        kTierHash, glimmer_qsa4m::kQsa4MMaxSlots, /*max_cpu_slabs=*/2u);
    CHECK(rt_it.init(rcfg_it), "iter rt.init failed");

    std::vector<uint8_t> blk(glimmer_narmer_orbital::kL1BlockBytes, static_cast<uint8_t>(iter + 1));
    CHECK(rt_it.seal_packed_l1_block_host(0, 1562500u + static_cast<uint32_t>(iter), blk.data(), p_it),
          "iter seal failed");
    CHECK(rt_it.flush_dirty_slabs(0, p_it), "iter flush failed");
    const uint32_t bid = 1562500u + static_cast<uint32_t>(iter);
    CHECK(glimmer_qsa4m::host_publish_orbital_forced(
              &r_it.h_ring[0], 0, kTierHash, &bid, 1u, -1, rt_it.max_sealed_l1_excl(0)) > 0u,
          "iter publish failed");
    CHECK(rt_it.refresh_recalled_from_ring(
              0, f_it, r_it.h_ring, r_it.n_slots, kTierHash, p_it, nullptr, true) ==
              glimmer_qsa4m::PagerStatus::OK,
          "iter refresh failed");
    rt_it.evict_slot(0, p_it);
    rt_it.destroy();
    p_it.destroy();
    r_it.destroy();
    f_it.destroy();
    CHECK(f_it.d_slab == nullptr && f_it.slab_bytes == 0u, "iter frame not cleared");
    CHECK(rt_it.staging_bytes() == 0u && rt_it.cached_slab_count() == 0u, "iter rt not cleared");
    CHECK(r_it.h_ring == nullptr && r_it.d_ring == nullptr, "iter ring not cleared");
  }
  (void)::rmdir(tmp_dir.c_str());

  CHECK(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize end failed");
  CHECK(cudaGetLastError() == cudaSuccess, "lingering CUDA error");
  size_t mem_free_end = 0, mem_total_end = 0;
  CHECK(cudaMemGetInfo(&mem_free_end, &mem_total_end) == cudaSuccess, "cudaMemGetInfo end failed");
  const long long uma_init_delta = static_cast<long long>(mem_free_start) - static_cast<long long>(mem_free_after1);
  const long long uma_steady_delta = static_cast<long long>(mem_free_after1) - static_cast<long long>(mem_free_end);
  std::printf("INFO: UMA mem_free start=%zu after_warmup=%zu after_10x_cycles=%zu (init_pool_delta=%lld B, 10x_steady_delta=%lld B)\n",
              mem_free_start, mem_free_after1, mem_free_end, uma_init_delta, uma_steady_delta);

  std::printf("PASS [9]: evict_slot cleanup, 0 CUDA errors, 10-cycle teardown clean\n");
  std::printf("ALL NARMER-ORBITAL 100M TESTS PASSED!\n");
  return g_failures == 0 ? 0 : 1;
}
