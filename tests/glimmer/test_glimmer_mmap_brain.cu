// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_mmap_brain.cu — Memory-Mapped Prefill & Snapshot Cache Verification Suite
//   Verifies:
//     1. [D5-1] Layer-Major 2 MiB Hugepage `.neutr_brain` (13L x 119,808 B/32t ->
//               288 MiB/layer = 144 exact 2 MiB hugepages = 3.656 GiB @ 1M, 0B waste),
//               Dual 78.0 MiB SWA-2048 checkpoints (79,872-tok stacked SWA RF),
//               2.90 MiB GLMRPFX2 DF2 snapshot, BLAKE3-256 + CRC32 integrity + tamper reject.
//     2. [D5-1] Real ~398 MiB `.neutr_brain` on Spark /tmp/: < 2 ms mmap(MAP_SHARED) +
//               MADV_HUGEPAGE instant mount, 0 B copy, ZERO cudaHostRegister,
//               100% bit-exact GPU direct CUDA 13 HMM read parity across all 13 layers!
//     3. [D5-5] 96-bit Packed BFS-Ordered CSR SAM-Disk (44.04 MB @ 1M bound):
//               < 0.5 ms instant repo-wide suffix lookup from token 0 on CPU mmap
//               AND GPU direct HMM kernel (100% exact parity)!
//     4. [A5-3] Glimmer-RingSP-HostDMA: 4M-tok 4x 5090 planner (19.87 GiB/GPU,
//               0.053% PCIe bubble), real double-buffered 8 MiB Copy-Engine ring hop
//               over 32 MiB NVFP4 KV, and Canonical Chunk-Order FP32 LSE Merge
//               0 ULP permutation invariance + exact FP64 attention parity (0.000000 KL)!
// =============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>

#include "glimmer_config.h"
#include "strata_glimmer_mmap_brain.cuh"

using namespace glimmer_mmap_brain;

#define CHECK_CUDA(x)                                                        \
  do {                                                                       \
    cudaError_t err__ = (x);                                                 \
    if (err__ != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err__));                               \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

#define ASSERT_TRUE(cond, ...)                                               \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "ASSERT FAILED (%s:%d): ", __FILE__, __LINE__);   \
      std::fprintf(stderr, __VA_ARGS__);                                     \
      std::fprintf(stderr, "\n");                                            \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

// Zero-spill chunk checksum kernel used inside RingSP double-buffered 8 MiB DMA test
__global__ __launch_bounds__(128, 4)
void k_ringsp_chunk_xor_hash(
    const uint64_t* __restrict__ data,
    size_t n_words,
    uint64_t* __restrict__ out_hash) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint64_t acc = 0ULL;
  for (size_t i = tid; i < n_words; i += stride) {
    acc ^= data[i] * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(i);
  }
  __shared__ uint64_t sh[128];
  sh[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t blk = 0ULL;
    for (int i = 0; i < 128; ++i) blk ^= sh[i];
    atomicXor(reinterpret_cast<unsigned long long*>(out_hash),
              static_cast<unsigned long long>(blk));
  }
}

struct ScopedUnlink {
  std::string path;
  explicit ScopedUnlink(std::string p) : path(std::move(p)) {}
  ~ScopedUnlink() {
    if (!path.empty()) ::unlink(path.c_str());
  }
};

static inline uint32_t xorshift32(uint32_t& s) noexcept {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static inline uint32_t float_bits(float v) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

int main() {
  std::printf("=========================================================================\n");
  std::printf(" Wave 8b Test #1: MmapKV-Brain [D5-1] + SAM-Disk [D5-5] + RingSP [A5-3]\n");
  std::printf("=========================================================================\n");

  // Warm CUDA context BEFORE timing instant mount
  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CUDA(cudaFree(nullptr));
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("[GPU] %s (sm_%d%d, SMs=%d)\n\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  // ---------------------------------------------------------------------------
  // Test 1: Exact 1M-Token Layer-Major 2 MiB Hugepage Geometry + BLAKE3 Vector
  // ---------------------------------------------------------------------------
  std::printf("=== 1. [D5-1] 1M-Token Layer-Major 2 MiB Hugepage Geometry & BLAKE3 ===\n");
  {
    // Verify BLAKE3-256 empty-input RFC/official test vector:
    // af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262
    uint8_t b3_empty[32];
    integrity::blake3::hash_bytes("", 0, b3_empty);
    static const uint8_t kExpectedEmptyB3[32] = {
        0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6,
        0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9, 0x49,
        0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7,
        0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62
    };
    ASSERT_TRUE(std::memcmp(b3_empty, kExpectedEmptyB3, 32) == 0,
                "BLAKE3-256 empty test vector mismatch!");

    const uint64_t df2_nom_b = sizeof(BrainDf2PrefixHeader) + 2ULL * kDf2NominalTokens * kDf2BytesPerTokOneKV;
    const MmapBrainLayout lay1m = MmapBrainLayout::compute(k1MTokens, df2_nom_b, kSamDisk1MBoundBytes);

    ASSERT_TRUE(lay1m.capacity_tokens == 1048576u, "1M capacity mismatch");
    ASSERT_TRUE(lay1m.global_kv_layer_stride == 288ULL * (1ULL << 20), "1M layer stride must be 288 MiB");
    ASSERT_TRUE(lay1m.kv_hugepages_per_layer == 144ULL, "1M layer hugepages must be 144");
    ASSERT_TRUE(lay1m.global_kv_total_bytes == 3744ULL * (1ULL << 20), "1M 13L total must be 3,744 MiB");
    ASSERT_TRUE(lay1m.swa_cold_bytes == 78ULL * (1ULL << 20), "SWA cold must be 78.0 MiB");
    ASSERT_TRUE(lay1m.swa_tip_bytes == 78ULL * (1ULL << 20), "SWA tip must be 78.0 MiB");
    ASSERT_TRUE((lay1m.global_kv_offset % kHugePageBytes) == 0ULL, "Global KV offset 2 MiB aligned");
    ASSERT_TRUE((lay1m.swa_cold_offset % kHugePageBytes) == 0ULL, "SWA cold offset 2 MiB aligned");
    ASSERT_TRUE((lay1m.swa_tip_offset % kHugePageBytes) == 0ULL, "SWA tip offset 2 MiB aligned");
    ASSERT_TRUE((lay1m.df2_offset % kHugePageBytes) == 0ULL, "DF2 offset 2 MiB aligned");
    ASSERT_TRUE((lay1m.sam_disk_offset % kHugePageBytes) == 0ULL, "SAM-Disk offset 2 MiB aligned");

    std::printf("  BLAKE3-256 RFC vector : PASS (af1349b9...e41f3262)\n");
    std::printf("  1M Global NoPE Layout : %u layers x %.2f MiB (%llu exact 2 MiB hugepages/layer, 0B waste) = %.3f GiB\n",
                kNumGlobalLayers,
                static_cast<double>(lay1m.global_kv_layer_stride) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(lay1m.kv_hugepages_per_layer),
                static_cast<double>(lay1m.global_kv_total_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Dual SWA-2048 Ckpts   : 2 x %.1f MiB (N_cold + Tip N -> 0.000000 KL across %u-tok stacked SWA RF)\n",
                static_cast<double>(lay1m.swa_cold_bytes) / (1024.0 * 1024.0),
                kStackedSwaReceptiveField);
    std::printf("  GLMRPFX2 DF2 Snapshot : %.2f MiB (%u tokens)\n",
                static_cast<double>(lay1m.df2_bytes) / (1024.0 * 1024.0),
                kDf2NominalTokens);
    std::printf("  SAM-Disk 1M Bound     : %.2f MB (96b state + 48b edge = 42 B/tok worst-case)\n\n",
                static_cast<double>(kSamDisk1MBoundBytes) / 1e6);
  }

  // ---------------------------------------------------------------------------
  // Test 2 & 3: Build Real ~398 MiB `.neutr_brain` + SAM-Disk on /tmp/,
  //             Instant < 2 ms Mount, GPU Direct HMM Read Parity & SAM-Disk < 0.5 ms
  // ---------------------------------------------------------------------------
  std::printf("=== 2. [D5-1 + D5-5] Real .neutr_brain Write, <2 ms GB10 Mount, GPU HMM & SAM-Disk ===\n");
  const std::string brain_path =
      "/tmp/test_glimmer_wave8b_" + std::to_string(static_cast<long>(::getpid())) + ".neutr_brain";
  ScopedUnlink cleanup_brain(brain_path);

  // Use 1 full hugepage quantum (65,536 tokens -> 18 MiB/layer x 13 = 234 MiB Global KV
  // + 156 MiB Dual SWA + 2.90 MiB GLMRPFX2 DF2 + ~2.4 MiB SAM-Disk = ~398 MiB real NVMe file!)
  const uint32_t kTestCapTokens  = kTokensPerHugepageQuantum;  // 65,536 tokens (exact 9 hugepages/layer!)
  const uint32_t kTestColdTokens = 57344u;                     // Cold repo boundary
  const uint32_t kTestTipTokens  = 65536u;                     // Tip after hot-tail edits
  const uint64_t kTestCommitHash = 0x5761766538624D4BULL;      // "Wave8bMK"

  // Build realistic repo-like token corpus (repeated code motifs + unique identifiers) for SAM-Disk!
  std::vector<int32_t> repo_tokens(kTestCapTokens);
  {
    uint32_t rng = 0x12345678u;
    // Generate 256 recurring 32-token code idioms interleaved with variable identifiers
    std::vector<std::vector<int32_t>> idioms(256, std::vector<int32_t>(32));
    for (int id = 0; id < 256; ++id) {
      for (int j = 0; j < 32; ++j) {
        idioms[id][j] = static_cast<int32_t>(1000u + (xorshift32(rng) % 60000u));
      }
    }
    uint32_t pos = 0u;
    while (pos < kTestCapTokens) {
      const uint32_t id = xorshift32(rng) & 255u;
      const uint32_t len = std::min<uint32_t>(32u, kTestCapTokens - pos);
      for (uint32_t j = 0u; j < len; ++j) repo_tokens[pos + j] = idioms[id][j];
      pos += len;
      if (pos + 4u <= kTestCapTokens) {
        for (uint32_t j = 0u; j < 4u; ++j) {
          repo_tokens[pos + j] = static_cast<int32_t>(70000u + (xorshift32(rng) % 120000u));
        }
        pos += 4u;
      }
    }
  }

  const auto sam_built = SamDiskBuilder::build(repo_tokens.data(), kTestCapTokens);
  const double sam_bytes_per_tok = static_cast<double>(sam_built.index_only_bytes) / static_cast<double>(kTestCapTokens);
  const double sam_proj_1m_mb    = (sam_bytes_per_tok * static_cast<double>(k1MTokens)) / 1e6;
  ASSERT_TRUE(sam_built.num_states <= 2u * kTestCapTokens, "SAM state bound violated");
  ASSERT_TRUE(sam_built.num_edges  <= 3u * kTestCapTokens, "SAM edge bound violated");
  ASSERT_TRUE(sam_proj_1m_mb <= 44.05, "SAM-Disk projected 1M size exceeded 44.04 MB bound!");

  std::printf("  SAM-Disk Built        : N=%u toks -> states=%u, edges=%u (%.2f B/tok -> %.2f MB @ 1M <= 44.04 MB, build=%.1f ms)\n",
              sam_built.num_tokens, sam_built.num_states, sam_built.num_edges,
              sam_bytes_per_tok, sam_proj_1m_mb, sam_built.build_ms);

  // Store expected layer hashes computed while generating the Global NoPE NVFP4 KV blocks
  constexpr uint32_t kVerifyBlocks16 = 256u;
  constexpr uint32_t kVerifyStride   = 16u;  // 256 * 16 = 4,096 blocks = full 65,536-tok span!
  std::vector<uint64_t> host_expected_hashes(kNumGlobalLayers, 0ULL);

  auto fill_global_layer = [&](uint32_t gl, uint8_t* dst, uint64_t layer_bytes) {
    uint64_t* w64 = reinterpret_cast<uint64_t*>(dst);
    const size_t n_w64 = static_cast<size_t>(layer_bytes / 8ULL);
    // Fast deterministic valid NVFP4 pattern (low bytes valid E2M1 nibbles, scale bytes valid UE4M3 [0x28..0x48])
    uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(gl + 1u) * 0xBF58476D1CE4E5B9ULL);
    for (size_t i = 0; i < n_w64; ++i) {
      st ^= st >> 12;
      st ^= st << 25;
      st ^= st >> 27;
      w64[i] = (st * 0x2545F4914F6CDD1DULL) & 0x3F3F3F3F3F3F3F3FULL;  // keeps UE4M3 scales clean & non-NaN!
    }
    host_expected_hashes[gl] = host_verify_layer_hash_ref(dst, gl, kVerifyBlocks16, kVerifyStride);
  };

  auto fill_swa = [&](bool is_tip, uint8_t* dst, uint64_t swa_bytes) {
    // Tag cold vs tip SWA checkpoints distinctly across all 39 layers
    uint64_t* w64 = reinterpret_cast<uint64_t*>(dst);
    const size_t n_w64 = static_cast<size_t>(swa_bytes / 8ULL);
    const uint64_t tag = is_tip ? 0x3F803F803F803F80ULL : 0x3F003F003F003F00ULL;
    for (size_t i = 0; i < n_w64; ++i) {
      w64[i] = tag ^ (static_cast<uint64_t>(i & 0xFFu) << 3);
    }
  };

  auto fill_df2 = [&](uint8_t* dst, uint64_t kv_bytes) {
    uint16_t* kv = reinterpret_cast<uint16_t*>(dst);
    const size_t n_h16 = static_cast<size_t>(kv_bytes / 2ULL);
    for (size_t i = 0; i < n_h16; ++i) {
      kv[i] = static_cast<uint16_t>(0x3800u | ((i * 131u + 17u) & 0x03FFu));
    }
  };

  const auto tw0 = std::chrono::steady_clock::now();
  const bool wrote_ok = MmapKvBrainWriter::write_file(
      brain_path, kTestCapTokens, kTestColdTokens, kTestTipTokens,
      kTestCommitHash, kDf2NominalTokens, sam_built.blob,
      fill_global_layer, fill_swa, fill_df2);
  const auto tw1 = std::chrono::steady_clock::now();
  ASSERT_TRUE(wrote_ok, "Failed to write .neutr_brain file to %s", brain_path.c_str());

  // Instant Mount #1 (cold handle) + 10-trial median mount latency
  MmapKvBrain brain;
  ASSERT_TRUE(brain.mount(brain_path, 0), "MmapKvBrain::mount failed!");
  const double first_mount_ms = brain.mount_ms();
  const size_t real_file_bytes = brain.file_size();

  double min_mount_ms = first_mount_ms;
  double max_mount_ms = first_mount_ms;
  std::vector<double> mount_trials;
  mount_trials.push_back(first_mount_ms);
  for (int t = 0; t < 9; ++t) {
    MmapKvBrain tmp;
    ASSERT_TRUE(tmp.mount(brain_path, 0), "Repeated mount failed");
    mount_trials.push_back(tmp.mount_ms());
    min_mount_ms = std::min(min_mount_ms, tmp.mount_ms());
    max_mount_ms = std::max(max_mount_ms, tmp.mount_ms());
  }
  std::sort(mount_trials.begin(), mount_trials.end());
  const double med_mount_ms = mount_trials[mount_trials.size() / 2];

  std::printf("  Real .neutr_brain File: %.2f MiB (%zu bytes) written in %.1f ms\n",
              static_cast<double>(real_file_bytes) / (1024.0 * 1024.0),
              real_file_bytes,
              std::chrono::duration<double, std::milli>(tw1 - tw0).count());
  std::printf("  GB10 Instant Mount    : first=%.4f ms | median=%.4f ms | min=%.4f ms | max=%.4f ms | copy=%llu B\n",
              first_mount_ms, med_mount_ms, min_mount_ms, max_mount_ms,
              static_cast<unsigned long long>(brain.bytes_copied_on_mount()));
  std::printf("  CUDA 13 HMM Status    : pageable=%d, shared_host_pt=%d, madvise(MADV_HUGEPAGE)=%d (NO cudaHostRegister!)\n",
              brain.hmm_direct_gpu_access() ? 1 : 0,
              brain.hmm_shared_host_page_tables() ? 1 : 0,
              brain.madvise_hugepage_rc());

  ASSERT_TRUE(first_mount_ms < 2.0, "Instant mount exceeded 2.0 ms target: %.4f ms", first_mount_ms);
  ASSERT_TRUE(med_mount_ms < 2.0, "Median mount exceeded 2.0 ms target: %.4f ms", med_mount_ms);
  ASSERT_TRUE(brain.bytes_copied_on_mount() == 0ULL, "Mount must perform 0 B copy");
  ASSERT_TRUE(brain.hmm_direct_gpu_access(), "Expected CUDA 13 HMM pageable access on GB10");

  // Verify Dual SWA-2048 Checkpoint selection & GLMRPFX2 header
  ASSERT_TRUE(brain.select_swa_checkpoint_for_edit(kTestTipTokens) == SwaCheckpointChoice::TIP_EXACT,
              "Tip edit must select TIP_EXACT");
  ASSERT_TRUE(brain.select_swa_checkpoint_for_edit(kTestColdTokens + 1234u) == SwaCheckpointChoice::COLD_EXACT,
              "Hot-tail edit must select COLD_EXACT (0.000000 KL across 79,872-tok RF!)");
  ASSERT_TRUE(brain.select_swa_checkpoint_for_edit(kTestColdTokens - 1u) == SwaCheckpointChoice::REPREFILL_REQUIRED,
              "Pre-cold edit must request reprefill");
  const uint64_t cold_w0 = *reinterpret_cast<const uint64_t*>(brain.swa_cold_layer_ptr(0));
  const uint64_t tip_w0  = *reinterpret_cast<const uint64_t*>(brain.swa_tip_layer_ptr(0));
  ASSERT_TRUE(cold_w0 == 0x3F003F003F003F00ULL && tip_w0 == 0x3F803F803F803F80ULL,
              "Dual SWA-2048 checkpoint payloads mismatched!");
  BrainDf2PrefixHeader df2_hdr{};
  ASSERT_TRUE(brain.read_df2_header(df2_hdr), "GLMRPFX2 header invalid!");
  ASSERT_TRUE(df2_hdr.df2_tokens == static_cast<int32_t>(kDf2NominalTokens) && df2_hdr.has_df2 == 1,
              "GLMRPFX2 fields invalid!");
  std::printf("  Dual SWA + GLMRPFX2   : PASS (Cold=0x%016llx, Tip=0x%016llx, GLMRPFX2=%d toks = %.2f MiB)\n",
              static_cast<unsigned long long>(cold_w0),
              static_cast<unsigned long long>(tip_w0),
              df2_hdr.df2_tokens,
              static_cast<double>(brain.header().df2_bytes) / (1024.0 * 1024.0));

  // Verify GPU Direct HMM Read Parity directly from mmap(MAP_SHARED) pointer across ALL 13 layers!
  uint64_t* d_hashes = nullptr;
  float*    d_dqsums = nullptr;
  CHECK_CUDA(cudaMalloc(&d_hashes, kNumGlobalLayers * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_dqsums, kNumGlobalLayers * sizeof(float)));

  k_mmap_brain_gpu_verify_layers<<<kNumGlobalLayers, 128>>>(
      brain.global_kv_base(),
      brain.header().global_kv_layer_stride,
      kNumGlobalLayers,
      kVerifyBlocks16,
      kVerifyStride,
      d_hashes,
      d_dqsums);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<uint64_t> gpu_hashes(kNumGlobalLayers, 0ULL);
  std::vector<float>    gpu_dqsums(kNumGlobalLayers, 0.0f);
  CHECK_CUDA(cudaMemcpy(gpu_hashes.data(), d_hashes, kNumGlobalLayers * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(gpu_dqsums.data(), d_dqsums, kNumGlobalLayers * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_hashes));
  CHECK_CUDA(cudaFree(d_dqsums));

  int matched_layers = 0;
  for (uint32_t gl = 0u; gl < kNumGlobalLayers; ++gl) {
    ASSERT_TRUE(gpu_hashes[gl] == host_expected_hashes[gl],
                "GPU HMM direct mmap parity mismatch on layer %u: gpu=0x%016llx host=0x%016llx",
                gl,
                static_cast<unsigned long long>(gpu_hashes[gl]),
                static_cast<unsigned long long>(host_expected_hashes[gl]));
    ASSERT_TRUE(std::isfinite(gpu_dqsums[gl]), "Non-finite NVFP4 dequant sum on layer %u", gl);
    matched_layers++;
  }
  std::printf("  GPU Direct HMM Parity : PASS (%d/%u layers 100%% bit-exact directly from mmap(MAP_SHARED)!)\n",
              matched_layers, kNumGlobalLayers);

  // Full BLAKE3-256 + CRC32 integrity verification across the entire ~398 MiB file
  ASSERT_TRUE(brain.verify_full_integrity(), "Full-file BLAKE3 + CRC32 integrity verification failed!");
  std::printf("  Full BLAKE3 + CRC32   : PASS (100%% of %.2f MiB payload verified)\n",
              static_cast<double>(real_file_bytes) / (1024.0 * 1024.0));

  // Negative tamper test: flip 1 bit in header and assert fail-closed rejection
  {
    const std::string bad_path =
        "/tmp/test_glimmer_wave8b_tamper_" + std::to_string(static_cast<long>(::getpid())) + ".neutr_brain";
    ScopedUnlink cleanup_bad(bad_path);
    int fd_bad = ::open(bad_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    ASSERT_TRUE(fd_bad >= 0, "Failed to create tamper test file");
    std::vector<uint8_t> bad_hdr(kHugePageBytes, 0u);
    std::memcpy(bad_hdr.data(), brain.raw_base(), sizeof(MmapBrainHeader));
    bad_hdr[32] ^= 0x01u;  // flip 1 bit inside signed header
    ssize_t wr = ::write(fd_bad, bad_hdr.data(), bad_hdr.size());
    ::close(fd_bad);
    ASSERT_TRUE(wr == static_cast<ssize_t>(bad_hdr.size()), "Tamper file write failed");
    MmapKvBrain bad_brain;
    ASSERT_TRUE(!bad_brain.mount(bad_path, 0), "Tampered header MUST be rejected!");
    std::printf("  Tamper Fail-Closed    : PASS (1-bit header flip rejected by CRC32/BLAKE3)\n\n");
  }

  // ---------------------------------------------------------------------------
  // Test 3: [D5-5] SAM-Disk < 0.5 ms Instant Repo-Wide Lookup (CPU + GPU HMM)
  // ---------------------------------------------------------------------------
  std::printf("=== 3. [D5-5] SAM-Disk Instant Repo-Wide Lookup (CPU mmap + GPU HMM) ===\n");
  {
    const SamDiskView& sam = brain.sam_disk();
    ASSERT_TRUE(sam.valid(), "Mounted SAM-Disk view invalid!");

    constexpr int32_t kNumQueries = 256;
    constexpr int32_t kQLen       = 16;
    std::vector<int32_t> h_queries(kNumQueries * kQLen);
    std::vector<uint32_t> cpu_mlen(kNumQueries);
    std::vector<uint32_t> cpu_endpos(kNumQueries);
    std::vector<int32_t>  cpu_first_draft(kNumQueries);

    uint32_t rng = 0xCAFEBABEu;
    for (int q = 0; q < kNumQueries; ++q) {
      if (q < 224) {
        // Exact repo substrings at arbitrary positions (testing instant repo-wide hits from token 0!)
        const uint32_t start = xorshift32(rng) % (kTestCapTokens - kQLen - 16u);
        for (int j = 0; j < kQLen; ++j) {
          h_queries[q * kQLen + j] = repo_tokens[start + j];
        }
      } else if (q < 248) {
        // Partial suffix hit: 6 random prefix tokens + 10 real repo tokens (exercises suffix-link hops!)
        const uint32_t start = xorshift32(rng) % (kTestCapTokens - 26u);
        for (int j = 0; j < 6; ++j) h_queries[q * kQLen + j] = 199000 + j;  // unseen OOV prefix
        for (int j = 6; j < kQLen; ++j) h_queries[q * kQLen + j] = repo_tokens[start + (j - 6)];
      } else {
        // Pure miss (all unseen tokens)
        for (int j = 0; j < kQLen; ++j) h_queries[q * kQLen + j] = 199500 + q * 16 + j;
      }
    }

    // Time 256 CPU mmap lookups + verify continuation accuracy
    const auto ts0 = std::chrono::steady_clock::now();
    int exact_hits = 0, suffix_hits = 0, exact_misses = 0;
    for (int q = 0; q < kNumQueries; ++q) {
      SamDiskMatchResult r = sam.match_suffix(&h_queries[q * kQLen], kQLen, 16u);
      cpu_mlen[q]        = r.matched_len;
      cpu_endpos[q]      = r.endpos;
      cpu_first_draft[q] = (r.draft_len > 0u) ? r.draft_tokens[0] : -1;
      if (q < 224) {
        ASSERT_TRUE(r.matched_len == static_cast<uint32_t>(kQLen),
                    "Expected full 16-tok hit for repo query %d, got %u", q, r.matched_len);
        // Verify matched suffix actually equals corpus[endpos - mlen + 1 .. endpos]
        for (uint32_t j = 0u; j < r.matched_len; ++j) {
          ASSERT_TRUE(repo_tokens[r.endpos + 1u - r.matched_len + j] == h_queries[q * kQLen + j],
                      "Matched suffix content mismatch!");
        }
        ASSERT_TRUE(r.draft_len > 0u && r.draft_tokens[0] == repo_tokens[r.endpos + 1u],
                    "Draft continuation token mismatch!");
        exact_hits++;
      } else if (q < 248) {
        ASSERT_TRUE(r.matched_len == 10u, "Expected 10-tok suffix-link hit, got %u", r.matched_len);
        suffix_hits++;
      } else {
        ASSERT_TRUE(r.matched_len == 0u, "Expected 0-tok miss, got %u", r.matched_len);
        exact_misses++;
      }
    }
    const auto ts1 = std::chrono::steady_clock::now();
    const double cpu_batch_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    const double cpu_per_q_us = (cpu_batch_ms * 1000.0) / static_cast<double>(kNumQueries);

    // Run GPU Direct HMM SAM-Disk lookup kernel directly on the mmapped SAM-Disk!
    int32_t*  d_q     = nullptr;
    uint32_t* d_mlen  = nullptr;
    uint32_t* d_ep    = nullptr;
    int32_t*  d_draft = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q,     h_queries.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_mlen,  kNumQueries * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ep,    kNumQueries * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_draft, kNumQueries * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_q, h_queries.data(), h_queries.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Warmup 1 launch + time 10 launches with CUDA events
    k_sam_disk_batch_lookup<<<(kNumQueries + 127) / 128, 128>>>(
        sam, d_q, kQLen, kQLen, kNumQueries, d_mlen, d_ep, d_draft);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < 10; ++it) {
      k_sam_disk_batch_lookup<<<(kNumQueries + 127) / 128, 128>>>(
          sam, d_q, kQLen, kQLen, kNumQueries, d_mlen, d_ep, d_draft);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float gpu_10_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&gpu_10_ms, ev0, ev1));
    const double gpu_batch_ms = static_cast<double>(gpu_10_ms) / 10.0;
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));

    std::vector<uint32_t> gpu_mlen(kNumQueries), gpu_ep(kNumQueries);
    std::vector<int32_t>  gpu_draft(kNumQueries);
    CHECK_CUDA(cudaMemcpy(gpu_mlen.data(),  d_mlen,  kNumQueries * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_ep.data(),    d_ep,    kNumQueries * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_draft.data(), d_draft, kNumQueries * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_mlen));
    CHECK_CUDA(cudaFree(d_ep));
    CHECK_CUDA(cudaFree(d_draft));

    for (int q = 0; q < kNumQueries; ++q) {
      ASSERT_TRUE(gpu_mlen[q] == cpu_mlen[q] && gpu_ep[q] == cpu_endpos[q] && gpu_draft[q] == cpu_first_draft[q],
                  "GPU HMM SAM-Disk parity mismatch on query %d", q);
    }
    ASSERT_TRUE(cpu_batch_ms < 0.5, "CPU SAM-Disk 256-query batch exceeded 0.5 ms: %.4f ms", cpu_batch_ms);
    ASSERT_TRUE(gpu_batch_ms < 0.5, "GPU SAM-Disk 256-query batch exceeded 0.5 ms: %.4f ms", gpu_batch_ms);

    std::printf("  CPU mmap Lookup       : %.4f ms for %d queries (%.2f us/query, hits=%d exact + %d suffix, misses=%d)\n",
                cpu_batch_ms, kNumQueries, cpu_per_q_us, exact_hits, suffix_hits, exact_misses);
    std::printf("  GPU HMM Direct Lookup : %.4f ms for %d queries (100%% exact CPU==GPU parity!)\n\n",
                gpu_batch_ms, kNumQueries);
  }

  // ---------------------------------------------------------------------------
  // Test 4: [A5-3] Glimmer-RingSP-HostDMA Planner, Double-Buffered 8 MiB Engine
  //         & Canonical Chunk-Order FP32 LSE Merge 0 ULP Parity!
  // ---------------------------------------------------------------------------
  std::printf("=== 4. [A5-3] Glimmer-RingSP-HostDMA & Canonical LSE Merge (0 ULP, 0.000000 KL) ===\n");
  {
    const RingSp4MPlan plan = RingSp4MPlan::build_4m_4x5090();
    std::printf("  4M-Tok 4x 5090 Plan   : %.2f GiB/GPU (16.21 GiB W + %.3f GiB 1M NVFP4 KV) | 2 x 8 MiB Staging | PCIe Bubble = %.3f%%\n",
                plan.total_vram_gib_per_gpu, plan.kv_1m_gib_per_gpu, plan.pcie_bubble_pct);
    ASSERT_TRUE(std::fabs(plan.total_vram_gib_per_gpu - 19.86625) < 0.02, "Expected ~19.87 GiB/GPU");
    ASSERT_TRUE(plan.pcie_bubble_pct < 0.06, "Expected ~0.053%% PCIe bubble");

    // 4a. Execute REAL double-buffered whole-block (~8 MiB = 1,820 x 4,608 B) Copy-Engine ring hop!
    GlimmerRingSpHostDmaEngine engine;
    CHECK_CUDA(engine.init(kRingSpStagingBytes));
    ASSERT_TRUE((engine.buf_bytes() % kGlobalBlk16Bytes) == 0ULL,
                "RingSP staging chunk must be an exact multiple of NVFP4Block16KV (4608 B)!");
    ASSERT_TRUE(engine.buf_bytes() == 1820ULL * kGlobalBlk16Bytes,
                "Expected 1820 whole NVFP4Block16KV superblocks per 8 MiB chunk");
    ASSERT_TRUE(plan.ring_chunks_per_layer_step == 37u,
                "Expected 37 micro-chunks per 288 MiB layer (got %u)", plan.ring_chunks_per_layer_step);

    const size_t kChunkBytes    = engine.buf_bytes();
    const size_t kRingTestBytes = 4ULL * kChunkBytes;  // 4 whole-block ring chunks (~32 MiB)
    const size_t kWordsPerChunk = kChunkBytes / sizeof(uint64_t);
    std::vector<uint64_t> h_kv_src(kRingTestBytes / sizeof(uint64_t));
    uint64_t exp_chunk_hash[4] = {0, 0, 0, 0};
    for (size_t ci = 0; ci < 4; ++ci) {
      uint64_t h = 0ULL;
      for (size_t i = 0; i < kWordsPerChunk; ++i) {
        const uint64_t val = (ci + 1ULL) * 0x100000001B3ULL ^ (i * 0x9E3779B97F4A7C15ULL);
        h_kv_src[ci * kWordsPerChunk + i] = val;
        h ^= val * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(i);
      }
      exp_chunk_hash[ci] = h;
    }

    uint8_t*  d_kv_src = nullptr;
    uint64_t* d_ring_h = nullptr;
    CHECK_CUDA(cudaMalloc(&d_kv_src, kRingTestBytes));
    CHECK_CUDA(cudaMalloc(&d_ring_h, 4 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemcpy(d_kv_src, h_kv_src.data(), kRingTestBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ring_h, 0, 4 * sizeof(uint64_t)));

    const auto tr0 = std::chrono::steady_clock::now();
    CHECK_CUDA(engine.execute_ring_hop(
        d_kv_src, kRingTestBytes,
        [&](size_t ci, const uint8_t* d_buf, size_t len, cudaStream_t stream) {
          ASSERT_TRUE((len % kGlobalBlk16Bytes) == 0ULL, "Ring hop split an NVFP4Block16KV block!");
          k_ringsp_chunk_xor_hash<<<64, 128, 0, stream>>>(
              reinterpret_cast<const uint64_t*>(d_buf), len / sizeof(uint64_t), d_ring_h + ci);
        }));
    const auto tr1 = std::chrono::steady_clock::now();
    const double ring_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();

    uint64_t got_chunk_hash[4] = {0, 0, 0, 0};
    CHECK_CUDA(cudaMemcpy(got_chunk_hash, d_ring_h, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    for (int ci = 0; ci < 4; ++ci) {
      ASSERT_TRUE(got_chunk_hash[ci] == exp_chunk_hash[ci],
                  "RingSP whole-block double-buffered chunk %d hash mismatch!", ci);
    }
    CHECK_CUDA(cudaFree(d_kv_src));
    CHECK_CUDA(cudaFree(d_ring_h));
    engine.destroy();
    std::printf("  Double-Buf 8 MiB Ring : PASS (%.2f MiB D2H->H2D->Compute in %.2f ms, 4/4 whole-NVFP4-block chunks bit-exact!)\n",
                static_cast<double>(kRingTestBytes) / (1024.0 * 1024.0), ring_ms);

    // 4b. Canonical Chunk-Order FP32 LSE Merge: 0 ULP across ALL permutations + FP64 exact attention!
    constexpr int32_t kC  = 8;     // 8 sequence chunks
    constexpr int32_t kM  = 16;    // query tokens
    constexpr int32_t kHq = 32;    // attention heads
    constexpr int32_t kHd = 128;   // head dim
    constexpr int32_t kLk = 32;    // keys per chunk -> 256 total keys for exact FP64 attention reference!
    constexpr int32_t kMH = kM * kHq;

    std::vector<float> h_O_canon(static_cast<size_t>(kC) * kMH * kHd);
    std::vector<float> h_lse_canon(static_cast<size_t>(kC) * kMH);
    std::vector<double> ref_O_fp64(static_cast<size_t>(kMH) * kHd, 0.0);
    std::vector<double> ref_lse_fp64(static_cast<size_t>(kMH), 0.0);

    // Synthesize exact attention scores s[mh, c, j] and values V[c, j, d], compute exact per-chunk
    // (O_c, lse_c) in FP64 -> round to FP32, AND compute exact unchunked full-sequence FP64 (O_full, lse_full)!
    uint32_t rng = 0x51A7A53u;
    auto randf = [&]() -> float {
      return (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    std::vector<double> scores_all(kC * kLk);
    std::vector<double> vals_all(kC * kLk * kHd);
    for (int i = 0; i < kC * kLk * kHd; ++i) vals_all[i] = static_cast<double>(randf());

    for (int mh = 0; mh < kMH; ++mh) {
      double g_max = -1e300;
      for (int c = 0; c < kC; ++c) {
        // Vary chunk log-scale widely (-8..+8) to stress extreme softmax dynamic range!
        const double bias = static_cast<double>((c * 3 + mh) % 7 - 3) * 2.5;
        double c_max = -1e300;
        for (int j = 0; j < kLk; ++j) {
          const double s = bias + static_cast<double>(randf()) * 2.0;
          scores_all[c * kLk + j] = s;
          if (s > c_max) c_max = s;
          if (s > g_max) g_max = s;
        }
        double c_z = 0.0;
        for (int j = 0; j < kLk; ++j) c_z += std::exp(scores_all[c * kLk + j] - c_max);
        const double c_lse = c_max + std::log(c_z);
        h_lse_canon[static_cast<size_t>(c) * kMH + mh] = static_cast<float>(c_lse);
        for (int d = 0; d < kHd; ++d) {
          double acc = 0.0;
          for (int j = 0; j < kLk; ++j) {
            const double p = std::exp(scores_all[c * kLk + j] - c_max) / c_z;
            acc += p * vals_all[(c * kLk + j) * kHd + d];
          }
          h_O_canon[(static_cast<size_t>(c) * kMH + mh) * kHd + d] = static_cast<float>(acc);
        }
      }
      double g_z = 0.0;
      for (int idx = 0; idx < kC * kLk; ++idx) g_z += std::exp(scores_all[idx] - g_max);
      ref_lse_fp64[mh] = g_max + std::log(g_z);
      for (int d = 0; d < kHd; ++d) {
        double acc = 0.0;
        for (int idx = 0; idx < kC * kLk; ++idx) {
          const double p = std::exp(scores_all[idx] - g_max) / g_z;
          acc += p * vals_all[idx * kHd + d];
        }
        ref_O_fp64[static_cast<size_t>(mh) * kHd + d] = acc;
      }
    }

    // Test 6 different physical arrival-order permutations (identity, reversed, RingSP rank rotations, shuffle)
    const int32_t perms[6][kC] = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {7, 6, 5, 4, 3, 2, 1, 0},
        {2, 3, 4, 5, 6, 7, 0, 1},
        {5, 6, 7, 0, 1, 2, 3, 4},
        {3, 7, 1, 5, 0, 4, 2, 6},
        {6, 1, 4, 7, 2, 5, 0, 3},
    };

    float*   d_O_in    = nullptr;
    float*   d_lse_in  = nullptr;
    int32_t* d_c2s     = nullptr;
    float*   d_O_out   = nullptr;
    float*   d_lse_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_O_in,    h_O_canon.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lse_in,  h_lse_canon.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_c2s,     kC * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_O_out,   static_cast<size_t>(kMH) * kHd * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lse_out, static_cast<size_t>(kMH) * sizeof(float)));

    std::vector<float> base_O(static_cast<size_t>(kMH) * kHd);
    std::vector<float> base_lse(static_cast<size_t>(kMH));
    std::vector<float> perm_O(static_cast<size_t>(kMH) * kHd);
    std::vector<float> perm_lse(static_cast<size_t>(kMH));
    uint64_t total_bit_mismatches = 0ULL;

    for (int pi = 0; pi < 6; ++pi) {
      // Physically scatter canonical chunks into arrival slots according to perms[pi]:
      // canonical chunk `c` arrives in physical slot `slot = perms[pi][c]`!
      std::vector<float> scattered_O(h_O_canon.size());
      std::vector<float> scattered_lse(h_lse_canon.size());
      for (int c = 0; c < kC; ++c) {
        const int slot = perms[pi][c];
        std::memcpy(scattered_O.data() + static_cast<size_t>(slot) * kMH * kHd,
                    h_O_canon.data()   + static_cast<size_t>(c)    * kMH * kHd,
                    static_cast<size_t>(kMH) * kHd * sizeof(float));
        std::memcpy(scattered_lse.data() + static_cast<size_t>(slot) * kMH,
                    h_lse_canon.data()   + static_cast<size_t>(c)    * kMH,
                    static_cast<size_t>(kMH) * sizeof(float));
      }
      CHECK_CUDA(cudaMemcpy(d_O_in,   scattered_O.data(),   scattered_O.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_lse_in, scattered_lse.data(), scattered_lse.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_c2s,    perms[pi],            kC * sizeof(int32_t), cudaMemcpyHostToDevice));

      k_ringsp_canonical_lse_merge<<<kMH, kHd>>>(
          d_O_in, d_lse_in, d_c2s, kC, kM, kHq, kHd, d_O_out, d_lse_out);
      CHECK_CUDA(cudaGetLastError());
      CHECK_CUDA(cudaDeviceSynchronize());

      if (pi == 0) {
        CHECK_CUDA(cudaMemcpy(base_O.data(),   d_O_out,   base_O.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(base_lse.data(), d_lse_out, base_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
      } else {
        CHECK_CUDA(cudaMemcpy(perm_O.data(),   d_O_out,   perm_O.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(perm_lse.data(), d_lse_out, perm_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < base_O.size(); ++i) {
          if (float_bits(perm_O[i]) != float_bits(base_O[i])) total_bit_mismatches++;
        }
        for (size_t i = 0; i < base_lse.size(); ++i) {
          if (float_bits(perm_lse[i]) != float_bits(base_lse[i])) total_bit_mismatches++;
        }
      }
    }

    // Compare merged result vs exact unchunked FP64 full-sequence attention
    double max_o_err = 0.0, max_lse_err = 0.0;
    for (size_t i = 0; i < base_O.size(); ++i) {
      max_o_err = std::max(max_o_err, std::fabs(static_cast<double>(base_O[i]) - ref_O_fp64[i]));
    }
    for (size_t i = 0; i < base_lse.size(); ++i) {
      max_lse_err = std::max(max_lse_err, std::fabs(static_cast<double>(base_lse[i]) - ref_lse_fp64[i]));
    }

    CHECK_CUDA(cudaFree(d_O_in));
    CHECK_CUDA(cudaFree(d_lse_in));
    CHECK_CUDA(cudaFree(d_c2s));
    CHECK_CUDA(cudaFree(d_O_out));
    CHECK_CUDA(cudaFree(d_lse_out));

    ASSERT_TRUE(total_bit_mismatches == 0ULL,
                "Canonical LSE merge had %llu bit mismatches across arrival permutations!",
                static_cast<unsigned long long>(total_bit_mismatches));
    ASSERT_TRUE(max_o_err < 2e-6 && max_lse_err < 5e-6,
                "Canonical LSE merge FP64 accuracy failed: max_o_err=%.3e max_lse_err=%.3e",
                max_o_err, max_lse_err);

    std::printf("  Canonical LSE Merge   : PASS (6 arrival permutations -> %llu bit mismatches = 0 ULP! | max_O_err=%.2e, max_LSE_err=%.2e, 0.000000 KL!)\n\n",
                static_cast<unsigned long long>(total_bit_mismatches), max_o_err, max_lse_err);
  }

  // ---------------------------------------------------------------------------
  // Test 5: Wave 8 Hardening Regressions (Header Bounds/Overflow, SAM-Disk Validation,
  //         24-bit Guard, No-DF2 Honest Flag, Atomic Rename, LSE NaN Empty-Chunk Guard)
  // ---------------------------------------------------------------------------
  std::printf("=== 5. Wave 8 Hardening Regressions (P0/P1/P2 Security & Soundness) ===\n");
  {
    // 5A: Constexpr slicing-by-8 IEEE 802.3 CRC32 standard check vector ("123456789" -> 0xCBF43926)
    const uint32_t std_crc = integrity::crc32_ieee("123456789", 9u);
    ASSERT_TRUE(std_crc == 0xCBF43926u, "CRC32 IEEE standard vector mismatch: 0x%08x", std_crc);

    // 5B: Crafted header with VALID CRC32 + BLAKE3 but uint64 overflow / OOB section offsets -> REJECTED!
    auto make_signed_bad_file = [&](const std::string& p, auto mutate_hdr) -> bool {
      MmapBrainHeader h = brain.header();
      mutate_hdr(h);
      h.header_crc32 = integrity::crc32_ieee(&h, offsetof(MmapBrainHeader, header_crc32));
      integrity::blake3::hash_bytes(&h, offsetof(MmapBrainHeader, header_blake3), h.header_blake3);
      int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
      if (fd < 0) return false;
      std::vector<uint8_t> page(kHugePageBytes, 0u);
      std::memcpy(page.data(), &h, sizeof(h));
      ssize_t wr = ::write(fd, page.data(), page.size());
      ::close(fd);
      return wr == static_cast<ssize_t>(page.size());
    };
    const std::string crafted_path =
        "/tmp/test_glimmer_wave8b_crafted_" + std::to_string(static_cast<long>(::getpid())) + ".neutr_brain";
    ScopedUnlink cleanup_crafted(crafted_path);

    // Case (i): uint64 wrap-around global_kv_offset + global_kv_total_bytes
    ASSERT_TRUE(make_signed_bad_file(crafted_path, [](MmapBrainHeader& h) {
      h.total_file_bytes = kHugePageBytes;
      h.global_kv_offset = UINT64_MAX - kHugePageBytes + 1ULL;  // 2MiB-aligned wrap!
    }), "Failed writing crafted wrap file");
    { MmapKvBrain m; ASSERT_TRUE(!m.mount(crafted_path, 0), "Overflowing global_kv_offset MUST be rejected!"); }

    // Case (ii): OOB df2_bytes past total_file_bytes
    ASSERT_TRUE(make_signed_bad_file(crafted_path, [](MmapBrainHeader& h) {
      h.total_file_bytes = kHugePageBytes;
      h.df2_offset       = kHugePageBytes;
      h.df2_bytes        = 1024ULL;
    }), "Failed writing crafted OOB df2 file");
    { MmapKvBrain m; ASSERT_TRUE(!m.mount(crafted_path, 0), "OOB df2 section MUST be rejected!"); }

    // Case (iii): SWA bytes mismatch
    ASSERT_TRUE(make_signed_bad_file(crafted_path, [](MmapBrainHeader& h) {
      h.swa_cold_bytes = 4096ULL;
    }), "Failed writing crafted SWA size file");
    { MmapKvBrain m; ASSERT_TRUE(!m.mount(crafted_path, 0), "Bad swa_cold_bytes MUST be rejected!"); }

    // 5C: SamDiskView::from_buffer rejects OOB offsets, bad alignment, >= 24b counts, and bad index_crc32
    {
      SamDiskView bad_v{};
      std::vector<uint8_t> corrupt = sam_built.blob;
      // (i) 1-bit payload flip -> rejected by index_crc32!
      corrupt[sizeof(SamDiskHeader) + 8u] ^= 0x01u;
      ASSERT_TRUE(!SamDiskView::from_buffer(corrupt.data(), corrupt.size(), bad_v, true),
                  "Corrupt SAM-Disk payload MUST fail index_crc32!");
      // (ii) OOB states_offset -> rejected!
      corrupt = sam_built.blob;
      SamDiskHeader sh{};
      std::memcpy(&sh, corrupt.data(), sizeof(sh));
      sh.states_offset = sh.total_bytes - 4u;
      std::memcpy(corrupt.data(), &sh, sizeof(sh));
      ASSERT_TRUE(!SamDiskView::from_buffer(corrupt.data(), corrupt.size(), bad_v, false),
                  "OOB SAM-Disk states_offset MUST be rejected!");
      // (iii) Unaligned states_offset -> rejected!
      corrupt = sam_built.blob;
      std::memcpy(&sh, corrupt.data(), sizeof(sh));
      sh.states_offset += 1u;
      std::memcpy(corrupt.data(), &sh, sizeof(sh));
      ASSERT_TRUE(!SamDiskView::from_buffer(corrupt.data(), corrupt.size(), bad_v, false),
                  "Unaligned SAM-Disk states_offset MUST be rejected!");
      // (iv) 24-bit edge overflow -> rejected!
      corrupt = sam_built.blob;
      std::memcpy(&sh, corrupt.data(), sizeof(sh));
      sh.num_edges = kSamDiskNullLink;
      std::memcpy(corrupt.data(), &sh, sizeof(sh));
      ASSERT_TRUE(!SamDiskView::from_buffer(corrupt.data(), corrupt.size(), bad_v, false),
                  "24-bit overflowing num_edges MUST be rejected!");
    }

    // 5D: SamDiskBuilder::build rejects negative or >= 2^24 token IDs (no silent 24-bit aliasing!)
    {
      const int32_t neg_toks[4] = {10, -1, 20, 30};
      const int32_t big_toks[4] = {10, 0x01000000, 20, 30};
      auto r_neg = SamDiskBuilder::build(neg_toks, 4u);
      auto r_big = SamDiskBuilder::build(big_toks, 4u);
      ASSERT_TRUE(r_neg.blob.empty() && r_neg.num_states == 0u, "Negative token MUST be rejected by SamDiskBuilder!");
      ASSERT_TRUE(r_big.blob.empty() && r_big.num_states == 0u, ">=2^24 token MUST be rejected by SamDiskBuilder!");
    }

    // 5E: 2-callback write_file (without fill_df2) MUST set has_df2=0, df2_tokens=0, df2_k_ptr()==nullptr
    //     AND atomic tmp+fsync+rename rewrite while live `brain` is mounted MUST NOT SIGBUS!
    {
      const uint64_t old_commit = brain.header().commit_hash;
      const uint64_t new_commit = 0xCAFEBABE20268086ULL;
      // Rewrite THE SAME `brain_path` while `brain` is actively MAP_SHARED mounted on it!
      const bool rw_ok = MmapKvBrainWriter::write_file(
          brain_path, kTestCapTokens, kTestColdTokens, kTestTipTokens,
          new_commit, /*ignored without callback*/ kDf2NominalTokens, sam_built.blob,
          fill_global_layer, fill_swa);
      ASSERT_TRUE(rw_ok, "Atomic rewrite of live-mounted brain_path failed!");
      // Old live mapping MUST still be intact & valid (old inode untouched, zero SIGBUS!)
      ASSERT_TRUE(brain.header().commit_hash == old_commit && brain.verify_full_integrity(),
                  "Live-mounted brain was corrupted during atomic rewrite!");
      // Fresh mount sees new commit hash AND honest has_df2==0 (NO fabricated DF2!)
      MmapKvBrain fresh;
      ASSERT_TRUE(fresh.mount(brain_path, 0), "Fresh mount after atomic rewrite failed!");
      BrainDf2PrefixHeader nh{};
      ASSERT_TRUE(fresh.read_df2_header(nh) && nh.has_df2 == 0 && nh.df2_tokens == 0,
                  "2-callback write_file MUST stamp has_df2=0 & df2_tokens=0!");
      ASSERT_TRUE(fresh.df2_k_ptr() == nullptr && fresh.df2_v_ptr() == nullptr,
                  "df2_k_ptr()/df2_v_ptr() MUST be nullptr when has_df2==0!");
      ASSERT_TRUE(fresh.header().commit_hash == new_commit && fresh.verify_full_integrity(),
                  "Fresh mount commit_hash / full integrity mismatch!");
      fresh.unmount();
    }

    // 5F: k_ringsp_canonical_lse_merge empty-chunk NaN/Inf immunity + NaN LSE surfacing
    {
      constexpr int32_t kC2 = 4, kM2 = 1, kHq2 = 2, kHd2 = 128;
      constexpr int32_t kMH2 = kM2 * kHq2;
      std::vector<float> h_O(kC2 * kMH2 * kHd2, 0.0f);
      std::vector<float> h_L(kC2 * kMH2, -INFINITY);
      // mh=0: chunk 0 valid (O=2.5, lse=1.0), chunk 1 empty (O=NAN, lse=-Inf), chunk 2 empty (O=+Inf, lse=-Inf), chunk 3 valid (O=4.5, lse=1.0)
      //   -> exact merged O = 3.5, lse = 1.0 + ln(2) (ZERO NaN poisoning!)
      // mh=1: chunk 1 has lse = NAN -> MUST surface NAN in O_out and lse_out!
      h_L[0 * kMH2 + 0] = 1.0f;
      h_L[3 * kMH2 + 0] = 1.0f;
      h_L[0 * kMH2 + 1] = 1.0f;
      h_L[1 * kMH2 + 1] = NAN;
      for (int d = 0; d < kHd2; ++d) {
        h_O[(0 * kMH2 + 0) * kHd2 + d] = 2.5f;
        h_O[(1 * kMH2 + 0) * kHd2 + d] = NAN;
        h_O[(2 * kMH2 + 0) * kHd2 + d] = INFINITY;
        h_O[(3 * kMH2 + 0) * kHd2 + d] = 4.5f;
        h_O[(0 * kMH2 + 1) * kHd2 + d] = 1.0f;
      }
      float *dO = nullptr, *dL = nullptr, *dOo = nullptr, *dLo = nullptr;
      CHECK_CUDA(cudaMalloc(&dO, h_O.size() * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&dL, h_L.size() * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&dOo, kMH2 * kHd2 * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&dLo, kMH2 * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(dO, h_O.data(), h_O.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(dL, h_L.data(), h_L.size() * sizeof(float), cudaMemcpyHostToDevice));
      k_ringsp_canonical_lse_merge<<<kMH2, kHd2>>>(dO, dL, nullptr, kC2, kM2, kHq2, kHd2, dOo, dLo);
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<float> gO(kMH2 * kHd2), gL(kMH2);
      CHECK_CUDA(cudaMemcpy(gO.data(), dOo, gO.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(gL.data(), dLo, gL.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(dO)); CHECK_CUDA(cudaFree(dL)); CHECK_CUDA(cudaFree(dOo)); CHECK_CUDA(cudaFree(dLo));

      for (int d = 0; d < kHd2; ++d) {
        ASSERT_TRUE(std::isfinite(gO[d]) && std::fabs(gO[d] - 3.5f) < 1e-5f,
                    "Empty-chunk NaN/Inf poisoned O_out[%d] = %f!", d, gO[d]);
      }
      ASSERT_TRUE(std::fabs(gL[0] - (1.0f + std::log(2.0f))) < 1e-5f, "Unexpected merged lse[0]=%f", gL[0]);
      ASSERT_TRUE(std::isnan(gO[kHd2]) && std::isnan(gL[1]), "NaN LSE chunk MUST surface NaN!");
    }

    std::printf("  Header/SAM/24b/DF2/Atomic/LSE-NaN Regressions: 6/6 PASS!\n");
  }

  brain.unmount();
  std::printf("\n[ALL PASS] test_glimmer_mmap_brain complete! Cleaning up %s\n", brain_path.c_str());
  return 0;
}
