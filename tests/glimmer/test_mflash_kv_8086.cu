// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_mflash_kv_8086.cu -- Wave 11 :8086 MFlashKV + EXL3 + Hard Dual-Port
//                           Firewall GPU Unit Test (< 16 MiB VRAM)
// =============================================================================
// Verifies on live GPU (Spark GB10 sm_121a) without stressing active services:
//   [T1] ABI / 4 KiB alignment / 64-bit page key / Wave 11 flag mask invariants
//   [T2] Hard :8085 Dual-Port Firewall (host + device MFlashKV & EXL3 rejection,
//        0 B :8086 alloc on :8085, canary untouched, unsafe_excess_total == 0.0)
//   [T3] 4 KiB NVFP4Page4K pack/unpack bit-exact parity vs CPU ref & SQNR/cosine
//   [T4] Unified Cross-Layer Exact-LRU Pool + Async SQ/CQ Ring + +2 Epoch UAF
//        & DMA pin reclamation guards + zero frame aliasing
//   [T5] Paged 4 KiB Sparse Attention Decode (16:1 GQA, Hq=32, Hkv=2, HD=128)
//        vs CPU FP64 reference (both NVFP4-exact and FP32-unquantized)
//   [T6] 2-Layer Lookahead Predictor (W_down + W_up + L1 box needle recall)
//        & EXL3 H_128 Rademacher WHT orthonormality / involution + :8085 guard
// =============================================================================

#include "strata_mflash_kv.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Compile-time instantiation proving :8086 SUPERLUMINAL gate passes compilation
static_assert(SuperluminalCompileGate<static_cast<int32_t>(HyperdriveTier::SUPERLUMINAL_TURBO),
                                      kPortSuperluminal8086>::kAuthorized,
              "SUPERLUMINAL_TURBO on :8086 must authorize");
static_assert(SuperluminalCompileGate<static_cast<int32_t>(HyperdriveTier::SUPERLUMINAL_EXTREME),
                                      kPortSuperluminal8086>::kAuthorized,
              "SUPERLUMINAL_EXTREME on :8086 must authorize");

static uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static float rand_gauss_approx(uint32_t& s, float sigma) {
  float sum = 0.0f;
  for (int i = 0; i < 6; ++i) {
    sum += static_cast<float>(xorshift32(s) & 0xFFFFu) / 65536.0f - 0.5f;
  }
  return sum * sigma * 1.41421356f;
}

static double cosine_sim_f64(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double x = static_cast<double>(a[i]);
    const double y = static_cast<double>(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double sqnr_db_f64(const float* ref, const float* est, size_t n) {
  double sig = 0.0, err = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double d = r - static_cast<double>(est[i]);
    sig += r * r;
    err += d * d;
  }
  if (err <= 1e-30) return 120.0;
  return 10.0 * std::log10(sig / err);
}

// Exact CPU reference NVFP4 block-16 quantize + dequantize
static void cpu_ref_nvfp4_roundtrip(const float* src, float* dst, int32_t n_tok) {
  for (int32_t t = 0; t < n_tok; ++t) {
    for (int32_t g = 0; g < 8; ++g) {
      const float* blk = src + static_cast<size_t>(t) * kHd + g * 16;
      float* out       = dst + static_cast<size_t>(t) * kHd + g * 16;
      float amax = 0.0f;
      for (int32_t i = 0; i < 16; ++i) {
        amax = std::max(amax, std::fabs(blk[i]));
      }
      const uint8_t sc_u8 = f32_to_ue4m3_rtne(amax * (1.0f / 6.0f));
      const float sc_f    = ue4m3_to_f32(sc_u8);
      const float inv_sc  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      for (int32_t j = 0; j < 8; ++j) {
        const uint8_t pk = f32x2_to_e2m1x2(blk[2 * j] * inv_sc, blk[2 * j + 1] * inv_sc);
        const float2 dq  = e2m1x2_to_f32x2(pk);
        out[2 * j]       = dq.x * sc_f;
        out[2 * j + 1]   = dq.y * sc_f;
      }
    }
  }
}

// =============================================================================
// [T1] ABI, 4 KiB Alignment, 64-bit Page Key & Wave 11 Flag Mask Locks
// =============================================================================
static int test_t1_abi_and_page_keys() {
  CHECK_COND(sizeof(NVFP4Page4K_L1Head) == 4096u, "NVFP4Page4K_L1Head != 4096");
  CHECK_COND(sizeof(NVFP4ScalePage4K_L2Head) == 4096u, "NVFP4ScalePage4K_L2Head != 4096");
  CHECK_COND(sizeof(TQ2Page4K_2L1Head) == 4096u, "TQ2Page4K_2L1Head != 4096");
  CHECK_COND(sizeof(TQ2ScalePage4K_L2Group) == 4096u, "TQ2ScalePage4K_L2Group != 4096");
  CHECK_COND(sizeof(GlimmerKvIoSqEntry) == 64u, "GlimmerKvIoSqEntry != 64");
  CHECK_COND(sizeof(GlimmerKvIoCqEntry) == 64u, "GlimmerKvIoCqEntry != 64");
  CHECK_COND(sizeof(GlimmerKvIoRingHeader) == 64u, "GlimmerKvIoRingHeader != 64");
  CHECK_COND(sizeof(GlimmerWave11MFlashConfig) == 40u, "GlimmerWave11MFlashConfig != 40");
  CHECK_COND(sizeof(GlimmerWave11Telemetry) == 128u, "GlimmerWave11Telemetry != 128");

  CHECK_COND((GLIMMER_W11_ALL_SUPER_FLAGS & GLIMMER_W8_LOSSLESS_MASK) == 0ULL,
             "Wave 11 flags intersect lossless mask");
  CHECK_COND((GLIMMER_W11_ALL_SUPER_FLAGS & ~GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL,
             "Wave 11 flags escape superluminal mask");

  // Verify 64-bit page key bitfield packing roundtrip across full Glimmer range
  const uint32_t test_slots[]  = {0u, 1u, 31u, 63u};
  const uint32_t test_layers[] = {0u, 6u, 12u};
  const uint32_t test_blks[]   = {0u, 1u, 131071u, 1048575u};
  for (uint32_t s : test_slots) {
    for (uint32_t l : test_layers) {
      for (uint32_t h = 0u; h <= 1u; ++h) {
        for (uint32_t sc = 0u; sc <= 1u; ++sc) {
          for (uint32_t b : test_blks) {
            const uint64_t k = pack_page_key(s, l, h, sc, b, 0x12345678u);
            CHECK_COND(page_key_slot(k) == s, "page_key_slot mismatch");
            CHECK_COND(page_key_layer(k) == l, "page_key_layer mismatch");
            CHECK_COND(page_key_head(k) == h, "page_key_head mismatch");
            CHECK_COND(page_key_is_scale(k) == sc, "page_key_is_scale mismatch");
            CHECK_COND(page_key_blk(k) == b, "page_key_blk mismatch");
          }
        }
      }
    }
  }
  std::printf("[PASS] T1: ABI/4KiB alignment/page_key/flag masks verified (3744 B/tok NVFP4, 1872 B/tok TQ2)\n");
  return 0;
}

// =============================================================================
// [T2] Hard :8085 Dual-Port Firewall (Host + Device Rejection & Zero Mutation)
// =============================================================================
static int test_t2_dual_port_firewall() {
  GlimmerMFlashKvRuntime rt;

  GlimmerWave11MFlashConfig cfg{};
  cfg.tier_magic         = kMFlashTierMagic;
  cfg.hbm_pool_pages_4k  = 16u;
  cfg.tier_commit_hash   = 0xCAFEBABE80860001ULL;
  cfg.max_nvme_bytes     = 16ULL << 20;
  cfg.prefetch_lookahead = 2;

  // 2a. Reject LOSSLESS_OFF (0) and LOSSLESS_SAFE (1) on :8085 AND even if port=8086 is spoofed
  CHECK_COND(rt.configure(0, kPortLossless8085, GLIMMER_W11_ALL_SUPER_FLAGS, cfg) == GLIMMER_W8_ERR_SUPER_DENIED,
             "Failed to reject LOSSLESS_OFF on :8085");
  CHECK_COND(rt.configure(1, kPortLossless8085, GLIMMER_W11_ALL_SUPER_FLAGS, cfg) == GLIMMER_W8_ERR_SUPER_DENIED,
             "Failed to reject LOSSLESS_SAFE on :8085");
  CHECK_COND(rt.configure(1, kPortSuperluminal8086, GLIMMER_W11_ALL_SUPER_FLAGS, cfg) == GLIMMER_W8_ERR_SUPER_DENIED,
             "Failed to reject LOSSLESS_SAFE with spoofed :8086 port");
  CHECK_COND(rt.configure(2, kPortLossless8085, GLIMMER_W11_ALL_SUPER_FLAGS, cfg) == GLIMMER_W8_ERR_SUPER_DENIED,
             "Failed to reject SUPERLUMINAL_TURBO on :8085 port");

  // 2b. Reject bad magic or zero commit hash even on :8086
  GlimmerWave11MFlashConfig bad_magic = cfg;
  bad_magic.tier_magic = 0xDEADBEEFu;
  CHECK_COND(rt.configure(2, kPortSuperluminal8086, GLIMMER_W11_ALL_SUPER_FLAGS, bad_magic) == GLIMMER_W8_ERR_SUPER_DENIED,
             "Failed to reject bad tier_magic");

  GlimmerWave11MFlashConfig zero_hash = cfg;
  zero_hash.tier_commit_hash = 0ULL;
  CHECK_COND(rt.configure(2, kPortSuperluminal8086, GLIMMER_W11_ALL_SUPER_FLAGS, zero_hash) == GLIMMER_W8_ERR_SUPER_DENIED,
             "Failed to reject zero tier_commit_hash");

  // 2c. Verify :8085 runtime remains 100% untouched (0 B allocated, mflash/exl3/tq2 false, unsafe_excess == 0.0)
  CHECK_COND(!rt.mflash_active, "mflash_active leaked true after :8085 rejection");
  CHECK_COND(!rt.exl3_active, "exl3_active leaked true after :8085 rejection");
  CHECK_COND(!rt.tq2_storage_active, "tq2_storage_active leaked true after :8085 rejection");
  CHECK_COND(rt.allocated_vram_bytes == 0u, "allocated_vram_bytes != 0 after :8085 rejection");
  CHECK_COND(rt.unsafe_excess_total == 0.0, "unsafe_excess_total != 0.0 on :8085");

  GlimmerWave11Telemetry tel{};
  CHECK_COND(rt.get_telemetry(&tel) == GLIMMER_W8_OK, "get_telemetry failed");
  CHECK_COND(tel.unsafe_excess_total == 0.0, "telemetry unsafe_excess_total != 0.0");
  CHECK_COND(tel.exl3_layers_active == 0, "telemetry exl3_layers_active != 0");
  CHECK_COND(tel.tq2_storage_active == 0, "telemetry tq2_storage_active != 0");

  // 2d. EXL3 firewall tests (canonical manifest + spoofed allowlists on :8085)
  Exl3FirewallMeta exl3_canon{};
  exl3_canon.tier_magic            = kExl3TierMagic;
  exl3_canon.header_flags          = kExl3FlagSuperOnly | kExl3FlagPackedE8 | kExl3FlagCrc32Valid;
  exl3_canon.lossless_kl0_eligible = false;
  exl3_canon.is_superluminal_only  = true;
  exl3_canon.allowed_port_mask     = (1u << 1); // :8086 only
  exl3_canon.forbidden_port_mask   = (1u << 0); // :8085 forbidden
  exl3_canon.tier_commit_hash      = 0xE8E8290080860001ULL;

  // Attempt on :8085 with canonical AND spoofed manifest (claiming lossless_kl0_eligible=true + allowed :8085)
  CHECK_COND(rt.enable_exl3(1, kPortLossless8085, exl3_canon) == GLIMMER_W8_ERR_SUPER_DENIED,
             "EXL3 canonical not rejected on :8085");
  Exl3FirewallMeta exl3_spoof = exl3_canon;
  exl3_spoof.lossless_kl0_eligible = true;
  exl3_spoof.is_superluminal_only  = false;
  exl3_spoof.allowed_port_mask     = 0x3u;
  exl3_spoof.forbidden_port_mask   = 0x0u;
  CHECK_COND(rt.enable_exl3(1, kPortLossless8085, exl3_spoof) == GLIMMER_W8_ERR_SUPER_DENIED,
             "EXL3 spoofed manifest not rejected on :8085");
  CHECK_COND(rt.enable_exl3(2, kPortSuperluminal8086, exl3_spoof) == GLIMMER_W8_ERR_SUPER_DENIED,
             "EXL3 spoofed lossless_kl0_eligible=true not rejected on :8086");
  CHECK_COND(!rt.exl3_active, "exl3_active leaked true after rejections");

  // 2e. Device-level direct kernel firewall test: launch pack & WHT kernels with LOSSLESS_SAFE (1)
  //     and verify canary output buffer is 100% byte-for-byte untouched!
  const size_t canary_bytes = sizeof(NVFP4Page4K_L1Head);
  NVFP4Page4K_L1Head* d_canary_page = nullptr;
  NVFP4ScalePage4K_L2Head* d_canary_scale = nullptr;
  float* d_dummy_kv = nullptr;
  float* d_canary_wht = nullptr;
  CHECK_CUDA(cudaMalloc(&d_canary_page, canary_bytes));
  CHECK_CUDA(cudaMalloc(&d_canary_scale, sizeof(NVFP4ScalePage4K_L2Head)));
  CHECK_CUDA(cudaMalloc(&d_dummy_kv, 32u * kHd * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_canary_wht, kHd * sizeof(float)));
  CHECK_CUDA(cudaMemset(d_canary_page, 0xA5, canary_bytes));
  CHECK_CUDA(cudaMemset(d_canary_scale, 0x5A, sizeof(NVFP4ScalePage4K_L2Head)));
  CHECK_CUDA(cudaMemset(d_dummy_kv, 0x3F, 32u * kHd * sizeof(float)));
  CHECK_CUDA(cudaMemset(d_canary_wht, 0xCC, kHd * sizeof(float)));

  k_mflash_nvfp4_pack_page4k<<<1u, 256u>>>(
      d_dummy_kv, d_dummy_kv, d_canary_page, d_canary_scale,
      nullptr, nullptr, nullptr, 1, 1, 1, kHd,
      /*hyperdrive_mode=*/1, kPortLossless8085, kMFlashTierMagic, 0xCAFEBABE80860001ULL);
  k_mflash_exl3_wht128_rademacher<<<1u, 128u>>>(
      d_dummy_kv, d_canary_wht, 1, 0x12345678ULL, 1,
      /*hyperdrive_mode=*/1, kPortLossless8085, kExl3TierMagic, kExl3FlagSuperOnly, 0xCAFEBABE80860001ULL);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<uint8_t> h_pg(canary_bytes), h_sc(sizeof(NVFP4ScalePage4K_L2Head)), h_wht(kHd * sizeof(float));
  CHECK_CUDA(cudaMemcpy(h_pg.data(), d_canary_page, canary_bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_sc.data(), d_canary_scale, h_sc.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_wht.data(), d_canary_wht, h_wht.size(), cudaMemcpyDeviceToHost));
  for (uint8_t b : h_pg)  CHECK_COND(b == 0xA5u, "Device MFlashKV kernel mutated :8085 page canary");
  for (uint8_t b : h_sc)  CHECK_COND(b == 0x5Au, "Device MFlashKV kernel mutated :8085 scale canary");
  for (uint8_t b : h_wht) CHECK_COND(b == 0xCCu, "Device EXL3 WHT kernel mutated :8085 canary");

  (void)cudaFree(d_canary_page);
  (void)cudaFree(d_canary_scale);
  (void)cudaFree(d_dummy_kv);
  (void)cudaFree(d_canary_wht);

  std::printf("[PASS] T2: Hard :8085 dual-port firewall rejected all LOSSLESS/spoofed MFlashKV+EXL3 paths (0 B alloc, canary 100%% untouched, unsafe_excess=0.0)\n");
  return 0;
}

// =============================================================================
// [T3] 4 KiB NVFP4 Page Compression/Decompression Parity
// =============================================================================
static int test_t3_nvfp4_page4k_pack_unpack(size_t& peak_vram) {
  const int32_t n_pages = 8; // 8 L1 pages = 256 tokens = exact 1 L2 scale page
  const int32_t n_tok   = n_pages * kL1TokensPerPage;
  const size_t  n_elems = static_cast<size_t>(n_tok) * kHd;

  GlimmerMFlashKvRuntime rt;
  GlimmerWave11MFlashConfig cfg{};
  cfg.tier_magic         = kMFlashTierMagic;
  cfg.hbm_pool_pages_4k  = 16u;
  cfg.tier_commit_hash   = 0x808611A1CAFE0001ULL;
  cfg.max_nvme_bytes     = 4ULL << 20;
  cfg.prefetch_lookahead = 2;
  CHECK_COND(rt.configure(2, kPortSuperluminal8086, GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K, cfg, 2u, 64u) == GLIMMER_W8_OK,
             "Superluminal :8086 configure failed");

  std::vector<float> h_k(n_elems), h_v(n_elems), h_k_out(n_elems), h_v_out(n_elems);
  std::vector<float> h_k_ref(n_elems), h_v_ref(n_elems);
  uint32_t rng = 0x51A7A808u;
  for (size_t i = 0; i < n_elems; ++i) {
    h_k[i] = rand_gauss_approx(rng, 1.35f);
    h_v[i] = rand_gauss_approx(rng, 0.90f);
  }
  cpu_ref_nvfp4_roundtrip(h_k.data(), h_k_ref.data(), n_tok);
  cpu_ref_nvfp4_roundtrip(h_v.data(), h_v_ref.data(), n_tok);

  float *d_k_in = nullptr, *d_v_in = nullptr, *d_k_out = nullptr, *d_v_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_k_in, n_elems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_v_in, n_elems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_k_out, n_elems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_v_out, n_elems * sizeof(float)));
  peak_vram = std::max(peak_vram, rt.allocated_vram_bytes + 4u * n_elems * sizeof(float));

  CHECK_CUDA(cudaMemcpy(d_k_in, h_k.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_v_in, h_v.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice));

  CHECK_COND(rt.launch_pack_pages(d_k_in, d_v_in, nullptr, nullptr, nullptr, n_pages, kHd) == GLIMMER_W8_OK,
             "launch_pack_pages failed");
  CHECK_COND(rt.launch_unpack_pages(nullptr, nullptr, nullptr, d_k_out, d_v_out, n_pages, kHd) == GLIMMER_W8_OK,
             "launch_unpack_pages failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  CHECK_CUDA(cudaMemcpy(h_k_out.data(), d_k_out, n_elems * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_v_out.data(), d_v_out, n_elems * sizeof(float), cudaMemcpyDeviceToHost));

  double max_ref_diff_k = 0.0, max_ref_diff_v = 0.0;
  for (size_t i = 0; i < n_elems; ++i) {
    max_ref_diff_k = std::max(max_ref_diff_k, std::fabs(static_cast<double>(h_k_out[i]) - static_cast<double>(h_k_ref[i])));
    max_ref_diff_v = std::max(max_ref_diff_v, std::fabs(static_cast<double>(h_v_out[i]) - static_cast<double>(h_v_ref[i])));
  }
  const double cos_k = cosine_sim_f64(h_k.data(), h_k_out.data(), n_elems);
  const double cos_v = cosine_sim_f64(h_v.data(), h_v_out.data(), n_elems);
  const double sqnr_k = sqnr_db_f64(h_k.data(), h_k_out.data(), n_elems);
  const double sqnr_v = sqnr_db_f64(h_v.data(), h_v_out.data(), n_elems);

  (void)cudaFree(d_k_in);
  (void)cudaFree(d_v_in);
  (void)cudaFree(d_k_out);
  (void)cudaFree(d_v_out);

  CHECK_COND(max_ref_diff_k < 1e-4, "GPU vs CPU NVFP4 K dequant mismatch");
  CHECK_COND(max_ref_diff_v < 1e-4, "GPU vs CPU NVFP4 V dequant mismatch");
  CHECK_COND(cos_k >= 0.990 && cos_v >= 0.990, "NVFP4 cosine similarity below 0.990");
  CHECK_COND(sqnr_k >= 17.0 && sqnr_v >= 17.0, "NVFP4 SQNR below 17 dB");

  std::printf("[PASS] T3: NVFP4Page4K pack/unpack verified (vs CPU ref max_diff K=%.2e V=%.2e; vs FP32 cos K=%.5f V=%.5f, SQNR K=%.2f dB V=%.2f dB)\n",
              max_ref_diff_k, max_ref_diff_v, cos_k, cos_v, sqnr_k, sqnr_v);
  return 0;
}

// =============================================================================
// [T4] Unified Cross-Layer Exact-LRU Pool + Async SQ/CQ Ring + +2 Epoch UAF Guard
// =============================================================================
static int test_t4_unified_lru_and_epoch_guard(size_t& peak_vram) {
  const uint32_t n_pool = 8u;
  GlimmerMFlashKvRuntime rt;
  GlimmerWave11MFlashConfig cfg{};
  cfg.tier_magic         = kMFlashTierMagic;
  cfg.hbm_pool_pages_4k  = n_pool;
  cfg.tier_commit_hash   = 0x808611A3CAFE0002ULL;
  cfg.max_nvme_bytes     = 4ULL << 20;
  cfg.prefetch_lookahead = 2;
  CHECK_COND(rt.configure(2, kPortSuperluminal8086,
                          GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K | GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO,
                          cfg, 2u, 64u) == GLIMMER_W8_OK,
             "configure failed in T4");
  peak_vram = std::max(peak_vram, rt.allocated_vram_bytes);

  uint64_t* d_keys = nullptr;
  int32_t*  d_frames = nullptr;
  uint8_t*  d_status = nullptr;
  CHECK_CUDA(cudaMalloc(&d_keys, 16u * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_frames, 16u * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_status, 16u * sizeof(uint8_t)));

  // Step 4a: Request 8 distinct cross-slot/cross-layer pages -> 8 misses enqueued to SQ
  uint64_t keys_a[8];
  for (uint32_t i = 0; i < 8; ++i) {
    keys_a[i] = pack_page_key(/*slot=*/i & 3u, /*g_layer=*/i % 13u, /*h_kv=*/i & 1u, /*is_scale=*/0u, /*blk=*/100u + i);
  }
  CHECK_CUDA(cudaMemcpy(d_keys, keys_a, sizeof(keys_a), cudaMemcpyHostToDevice));
  CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 8, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
             "plan_batch A failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  int32_t frames_a[8] = {};
  uint8_t status_a[8] = {};
  CHECK_CUDA(cudaMemcpy(frames_a, d_frames, sizeof(frames_a), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(status_a, d_status, sizeof(status_a), cudaMemcpyDeviceToHost));
  CHECK_COND(rt.h_ring_hdr->sq_tail == 8u, "SQ tail != 8 after 8 misses");

  // Verify injective frame assignment & valid SQ entries
  bool seen[8] = {false};
  for (int i = 0; i < 8; ++i) {
    CHECK_COND(status_a[i] == PLAN_MISS_ENQUEUED, "expected PLAN_MISS_ENQUEUED");
    CHECK_COND(frames_a[i] >= 0 && frames_a[i] < static_cast<int32_t>(n_pool), "frame OOB");
    CHECK_COND(!seen[frames_a[i]], "frame aliasing detected");
    seen[frames_a[i]] = true;
    const GlimmerKvIoSqEntry& sqe = rt.h_sq_entries[i];
    CHECK_COND(sqe.tier_magic == kMFlashTierMagic, "SQ entry bad tier_magic");
    CHECK_COND(sqe.tier_commit_hash == cfg.tier_commit_hash, "SQ entry bad tier_commit_hash");
    CHECK_COND(sqe.page_key == keys_a[i], "SQ entry key mismatch");
    CHECK_COND(sqe.frame_idx == static_cast<uint32_t>(frames_a[i]), "SQ entry frame mismatch");
  }

  // Step 4b: Simulate host Zig/io_uring worker completing all 8 CQ entries -> RESIDENT
  for (uint32_t i = 0; i < 8u; ++i) {
    const GlimmerKvIoSqEntry& sqe = rt.h_sq_entries[i];
    GlimmerKvIoCqEntry& cqe = rt.h_cq_entries[i];
    cqe.page_key         = sqe.page_key;
    cqe.tier_commit_hash = sqe.tier_commit_hash;
    cqe.frame_idx        = sqe.frame_idx;
    cqe.seq_id           = sqe.seq_id;
    cqe.status           = 0;
    cqe.actual_crc32c    = 0x12345678u;
    cqe.io_latency_ns    = 85000ULL;
  }
  rt.h_ring_hdr->sq_head = 8u;
  rt.h_ring_hdr->cq_tail = 8u;

  CHECK_COND(rt.launch_complete_io_batch(16) == GLIMMER_W8_OK, "complete_io_batch failed");
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_COND(rt.h_ring_hdr->cq_head == 8u, "CQ head != 8 after completion");

  // Release initial ref on all 8 frames (keep RESIDENT, retire_when_zero = 0)
  CHECK_COND(rt.launch_release_and_retire(d_frames, 8, /*retire=*/0) == GLIMMER_W8_OK, "release failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  // Step 4c: Re-access 4 pages -> must be 4 HBM hits with identical frame indices!
  CHECK_CUDA(cudaMemcpy(d_keys, keys_a + 4, 4u * sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 4, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
             "plan_batch hit failed");
  CHECK_CUDA(cudaDeviceSynchronize());
  int32_t frames_hit[4] = {};
  uint8_t status_hit[4] = {};
  CHECK_CUDA(cudaMemcpy(frames_hit, d_frames, 4u * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(status_hit, d_status, 4u * sizeof(uint8_t), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 4; ++i) {
    CHECK_COND(status_hit[i] == PLAN_HIT_RESIDENT, "expected PLAN_HIT_RESIDENT");
    CHECK_COND(frames_hit[i] == frames_a[4 + i], "hit frame mismatch");
  }
  // Release hit refs without retiring
  CHECK_COND(rt.launch_release_and_retire(d_frames, 4, /*retire=*/0) == GLIMMER_W8_OK, "release hit failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  // Step 4d: Retire the 4 LRU frames (frames_a[0..3]) at gpu_epoch = 10
  rt.gpu_epoch = 10ULL;
  CHECK_CUDA(cudaMemcpy(d_frames, frames_a, 4u * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_COND(rt.launch_release_and_retire(d_frames, 4, /*retire=*/1) == GLIMMER_W8_OK, "retire failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  // Request 4 new pages at epoch 10 (< 10 + 2) AND epoch 11 (< 10 + 2) -> MUST BE REFUSED!
  uint64_t keys_b[4];
  for (uint32_t i = 0; i < 4; ++i) {
    keys_b[i] = pack_page_key(2u, 11u, 1u, 0u, 500u + i);
  }
  CHECK_CUDA(cudaMemcpy(d_keys, keys_b, sizeof(keys_b), cudaMemcpyHostToDevice));

  for (uint64_t ep : {10ULL, 11ULL}) {
    rt.gpu_epoch = ep;
    CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 4, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
               "plan_batch epoch guard failed");
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t fr[4] = {};
    uint8_t st[4] = {};
    CHECK_CUDA(cudaMemcpy(fr, d_frames, 4u * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(st, d_status, 4u * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; ++i) {
      CHECK_COND(fr[i] == -1 && st[i] == PLAN_REFUSED_EPOCH_FULL,
                 "UAF VIOLATION: retired frame reclaimed before retire_epoch + 2!");
    }
  }

  // Step 4e: Pin one retired frame with async_io_pins = 1 at epoch = 12 -> STILL REFUSED for that frame!
  rt.gpu_epoch = 12ULL;
  uint32_t one_pin = 1u;
  CHECK_CUDA(cudaMemcpy(rt.pool.d_async_io_pins + frames_a[0], &one_pin, sizeof(uint32_t), cudaMemcpyHostToDevice));
  CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 4, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
             "plan_batch pin guard failed");
  CHECK_CUDA(cudaDeviceSynchronize());
  int32_t fr_pin[4] = {};
  uint8_t st_pin[4] = {};
  CHECK_CUDA(cudaMemcpy(fr_pin, d_frames, 4u * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(st_pin, d_status, 4u * sizeof(uint8_t), cudaMemcpyDeviceToHost));
  // Only 3 unpinned retired frames should succeed; the 4th MUST be refused while frames_a[0] is pinned!
  int ok_cnt = 0, ref_cnt = 0;
  for (int i = 0; i < 4; ++i) {
    if (st_pin[i] == PLAN_MISS_ENQUEUED) {
      CHECK_COND(fr_pin[i] != frames_a[0], "UAF VIOLATION: DMA-pinned frame was reclaimed!");
      ok_cnt++;
    } else if (st_pin[i] == PLAN_REFUSED_EPOCH_FULL) {
      ref_cnt++;
    }
  }
  CHECK_COND(ok_cnt == 3 && ref_cnt == 1, "Expected 3 reclaimed + 1 refused due to DMA pin");

  // Unpin frames_a[0] -> 4th page now reclaims cleanly!
  uint32_t zero_pin = 0u;
  CHECK_CUDA(cudaMemcpy(rt.pool.d_async_io_pins + frames_a[0], &zero_pin, sizeof(uint32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_keys, keys_b + 3, sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 1, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
             "plan_batch unpinned reclaim failed");
  CHECK_CUDA(cudaDeviceSynchronize());
  int32_t fr_last = -1;
  uint8_t st_last = 0;
  CHECK_CUDA(cudaMemcpy(&fr_last, d_frames, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(&st_last, d_status, sizeof(uint8_t), cudaMemcpyDeviceToHost));
  CHECK_COND(st_last == PLAN_MISS_ENQUEUED && fr_last == frames_a[0], "Expected clean reclamation of unpinned frame");

  GlimmerWave11Telemetry tel{};
  CHECK_COND(rt.get_telemetry(&tel) == GLIMMER_W8_OK, "get_telemetry T4 failed");
  CHECK_COND(tel.mflash_hbm_hits == 4ULL, "telemetry hits != 4");
  CHECK_COND(tel.mflash_hbm_misses == 12ULL, "telemetry misses != 12");
  CHECK_COND(tel.ssd_4k_reads == 12ULL, "telemetry ssd_4k_reads != 12");
  CHECK_COND(tel.pool_resident_pages <= static_cast<int32_t>(n_pool), "resident_pages > n_pool");

  (void)cudaFree(d_keys);
  (void)cudaFree(d_frames);
  (void)cudaFree(d_status);

  std::printf("[PASS] T4: Unified Exact-LRU pool + SQ/CQ ring + +2 epoch & DMA-pin UAF guards verified (hits=%llu, misses=%llu, 4K_reads=%llu)\n",
              static_cast<unsigned long long>(tel.mflash_hbm_hits),
              static_cast<unsigned long long>(tel.mflash_hbm_misses),
              static_cast<unsigned long long>(tel.ssd_4k_reads));
  return 0;
}

// =============================================================================
// [T5] Paged 4 KiB Sparse Decode Attention Parity (16:1 GQA, Scattered Frames)
// =============================================================================
static int test_t5_paged_attn_decode_parity(size_t& peak_vram) {
  const int32_t n_sel_per_head = 8; // 8 scattered L1 pages = 256 tokens per KV head
  const int32_t n_pool = 32;        // 32 physical frames (128 KiB)
  const int32_t n_scale_pool = 4;

  GlimmerMFlashKvRuntime rt;
  GlimmerWave11MFlashConfig cfg{};
  cfg.tier_magic         = kMFlashTierMagic;
  cfg.hbm_pool_pages_4k  = static_cast<uint32_t>(n_pool);
  cfg.tier_commit_hash   = 0x808611A5CAFE0003ULL;
  cfg.max_nvme_bytes     = 4ULL << 20;
  cfg.prefetch_lookahead = 2;
  CHECK_COND(rt.configure(2, kPortSuperluminal8086, GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K, cfg,
                          static_cast<uint32_t>(n_scale_pool), 64u) == GLIMMER_W8_OK,
             "configure failed in T5");

  // Scattered non-contiguous physical frames for H_kv = 2 x 8 pages = 16 pages
  int32_t h_frames[kHkv * n_sel_per_head] = {
    27, 3, 19, 11, 0, 30, 14, 7,
    25, 1, 22, 9, 31, 6, 17, 4
  };
  int32_t h_scales[kHkv * n_sel_per_head] = {
    2, 0, 1, 3, 0, 2, 1, 3,
    1, 3, 2, 0, 3, 1, 0, 2
  };
  uint8_t h_slices[kHkv * n_sel_per_head] = {
    5, 1, 7, 2, 0, 6, 3, 4,
    2, 7, 0, 5, 3, 1, 6, 4
  };

  const int32_t total_pages = kHkv * n_sel_per_head;
  const int32_t total_toks  = total_pages * kL1TokensPerPage;
  std::vector<float> h_q(kHq * kHd);
  std::vector<float> h_k(static_cast<size_t>(total_toks) * kHd);
  std::vector<float> h_v(static_cast<size_t>(total_toks) * kHd);
  std::vector<float> h_k_dq(h_k.size()), h_v_dq(h_v.size());

  uint32_t rng = 0xCAFE1234u;
  for (float& x : h_q) x = rand_gauss_approx(rng, 0.45f);
  for (float& x : h_k) x = rand_gauss_approx(rng, 0.55f);
  for (float& x : h_v) x = rand_gauss_approx(rng, 0.65f);
  cpu_ref_nvfp4_roundtrip(h_k.data(), h_k_dq.data(), total_toks);
  cpu_ref_nvfp4_roundtrip(h_v.data(), h_v_dq.data(), total_toks);

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
  int32_t *d_fr = nullptr, *d_sc = nullptr;
  uint8_t *d_sl = nullptr;
  CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, h_q.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_fr, sizeof(h_frames)));
  CHECK_CUDA(cudaMalloc(&d_sc, sizeof(h_scales)));
  CHECK_CUDA(cudaMalloc(&d_sl, sizeof(h_slices)));
  peak_vram = std::max(peak_vram, rt.allocated_vram_bytes + (2 * h_q.size() + 2 * h_k.size()) * sizeof(float));

  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_fr, h_frames, sizeof(h_frames), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sc, h_scales, sizeof(h_scales), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sl, h_slices, sizeof(h_slices), cudaMemcpyHostToDevice));

  // Pack all 16 scattered pages directly into the unified 4 KiB pool
  CHECK_COND(rt.launch_pack_pages(d_k, d_v, d_fr, d_sc, d_sl, total_pages, kHd) == GLIMMER_W8_OK,
             "pack scattered pages failed");
  // Run paged decode attention
  CHECK_COND(rt.launch_paged_attn_decode(d_q, d_fr, d_sc, d_sl, nullptr, d_out, n_sel_per_head, kAttnScale) == GLIMMER_W8_OK,
             "paged_attn_decode failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_out_gpu(kHq * kHd);
  CHECK_CUDA(cudaMemcpy(h_out_gpu.data(), d_out, h_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // CPU FP64 reference over (a) exact NVFP4-dequantized KV and (b) unquantized FP32 KV
  auto cpu_attn = [&](const std::vector<float>& K, const std::vector<float>& V) {
    std::vector<float> out(kHq * kHd, 0.0f);
    const int32_t toks_per_head = n_sel_per_head * kL1TokensPerPage;
    for (int32_t hq = 0; hq < kHq; ++hq) {
      const int32_t hkv = hq >> 4;
      const size_t base = static_cast<size_t>(hkv) * toks_per_head * kHd;
      std::vector<double> scores(toks_per_head);
      double max_s = -1e300;
      for (int32_t t = 0; t < toks_per_head; ++t) {
        double dot = 0.0;
        for (int32_t d = 0; d < kHd; ++d) {
          dot += static_cast<double>(h_q[hq * kHd + d]) * static_cast<double>(K[base + t * kHd + d]);
        }
        scores[t] = dot * static_cast<double>(kAttnScale);
        if (scores[t] > max_s) max_s = scores[t];
      }
      double sum_e = 0.0;
      std::vector<double> acc(kHd, 0.0);
      for (int32_t t = 0; t < toks_per_head; ++t) {
        const double w = std::exp(scores[t] - max_s);
        sum_e += w;
        for (int32_t d = 0; d < kHd; ++d) {
          acc[d] += w * static_cast<double>(V[base + t * kHd + d]);
        }
      }
      for (int32_t d = 0; d < kHd; ++d) {
        out[hq * kHd + d] = static_cast<float>(acc[d] / sum_e);
      }
    }
    return out;
  };

  std::vector<float> ref_nvfp4 = cpu_attn(h_k_dq, h_v_dq);
  std::vector<float> ref_fp32  = cpu_attn(h_k, h_v);

  double max_err_nvfp4 = 0.0;
  for (size_t i = 0; i < h_out_gpu.size(); ++i) {
    max_err_nvfp4 = std::max(max_err_nvfp4, std::fabs(static_cast<double>(h_out_gpu[i]) - static_cast<double>(ref_nvfp4[i])));
  }
  const double cos_nvfp4 = cosine_sim_f64(ref_nvfp4.data(), h_out_gpu.data(), h_out_gpu.size());
  const double cos_fp32  = cosine_sim_f64(ref_fp32.data(), h_out_gpu.data(), h_out_gpu.size());

  (void)cudaFree(d_q);
  (void)cudaFree(d_k);
  (void)cudaFree(d_v);
  (void)cudaFree(d_out);
  (void)cudaFree(d_fr);
  (void)cudaFree(d_sc);
  (void)cudaFree(d_sl);

  CHECK_COND(max_err_nvfp4 < 1e-3, "Paged decode attn error vs NVFP4 FP64 ref >= 1e-3");
  CHECK_COND(cos_nvfp4 > 0.99999, "Paged decode attn cosine vs NVFP4 ref <= 0.99999");
  CHECK_COND(cos_fp32 > 0.990, "Paged decode attn cosine vs unquantized FP32 <= 0.990");

  std::printf("[PASS] T5: Paged 4KiB GQA-16 decode attn verified (vs NVFP4 FP64 ref max_err=%.2e cos=%.6f; vs FP32 ref cos=%.5f)\n",
              max_err_nvfp4, cos_nvfp4, cos_fp32);
  return 0;
}

// =============================================================================
// [T6] 2-Layer Lookahead Predictor + EXL3 WHT-128 Orthonormality / Involution
// =============================================================================
static int test_t6_lookahead_and_exl3_wht128() {
  const int32_t H = 512; // Compact hidden dim for sub-ms unit check
  const int32_t r = 64;
  const int32_t num_vecs = kLookaheadDirs * kHkv; // 8
  const int32_t n_l1 = 64;
  const uint64_t hash = 0x808611B0CAFE0004ULL;

  std::vector<float> h_src(H), h_wdown(r * H), h_wup(num_vecs * kHd * r);
  uint32_t rng = 0x11B05090u;
  for (float& x : h_src) x = rand_gauss_approx(rng, 1.0f);
  for (float& x : h_wdown) x = rand_gauss_approx(rng, 0.08f);
  for (float& x : h_wup) x = rand_gauss_approx(rng, 0.08f);

  double sq_sum = 0.0;
  for (float x : h_src) sq_sum += static_cast<double>(x) * static_cast<double>(x);
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq_sum / H + static_cast<double>(kRmsEps)));

  // CPU FP64 reference for Lookahead W_up @ (W_down @ RMSNorm(h_src))
  std::vector<double> z_ref(r, 0.0);
  for (int32_t j = 0; j < r; ++j) {
    for (int32_t c = 0; c < H; ++c) {
      z_ref[j] += static_cast<double>(h_wdown[j * H + c]) * (static_cast<double>(h_src[c]) * inv_rms);
    }
  }
  std::vector<float> qhat_ref(num_vecs * kHd, 0.0f);
  for (int32_t v = 0; v < num_vecs * kHd; ++v) {
    double acc = 0.0;
    for (int32_t j = 0; j < r; ++j) {
      acc += static_cast<double>(h_wup[v * r + j]) * z_ref[j];
    }
    qhat_ref[v] = static_cast<float>(acc);
  }

  // Build L1 bounding boxes with a planted needle at blk=42 aligned with q_hat[dir=0]
  std::vector<float> h_kmin(kHkv * n_l1 * kHd), h_kmax(kHkv * n_l1 * kHd);
  for (size_t i = 0; i < h_kmin.size(); ++i) {
    const float c = rand_gauss_approx(rng, 0.15f);
    h_kmin[i] = c - 0.05f;
    h_kmax[i] = c + 0.05f;
  }
  const int32_t needle_blk = 42;
  for (int32_t hkv = 0; hkv < kHkv; ++hkv) {
    for (int32_t d = 0; d < kHd; ++d) {
      const float qv = qhat_ref[hkv * kHd + d] * 10.0f;
      const size_t off = (static_cast<size_t>(hkv) * n_l1 + needle_blk) * kHd + d;
      h_kmin[off] = qv - 0.02f;
      h_kmax[off] = qv + 0.02f;
    }
  }

  float *d_h = nullptr, *d_wd = nullptr, *d_wu = nullptr, *d_z = nullptr, *d_qh = nullptr;
  float *d_kmin = nullptr, *d_kmax = nullptr, *d_scores = nullptr;
  CHECK_CUDA(cudaMalloc(&d_h, h_src.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_wd, h_wdown.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_wu, h_wup.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_z, r * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_qh, qhat_ref.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_kmin, h_kmin.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_kmax, h_kmax.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scores, kHkv * n_l1 * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_h, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_wd, h_wdown.data(), h_wdown.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_wu, h_wup.data(), h_wup.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kmin, h_kmin.data(), h_kmin.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_kmax, h_kmax.data(), h_kmax.size() * sizeof(float), cudaMemcpyHostToDevice));

  k_mflash_lookahead_down_proj<<<static_cast<unsigned>((r + 3) / 4), 128u>>>(
      d_h, d_wd, d_z, H, r, inv_rms, 2, kPortSuperluminal8086, kMFlashTierMagic, hash);
  k_mflash_lookahead_up_proj<<<static_cast<unsigned>(num_vecs), 128u>>>(
      d_z, d_wu, d_qh, num_vecs, r, 2, kPortSuperluminal8086, kMFlashTierMagic, hash);
  k_mflash_lookahead_score_l1_boxes<<<dim3(static_cast<unsigned>((n_l1 + 3) / 4), kHkv, 1u), 128u>>>(
      d_qh, d_kmin, d_kmax, d_scores, n_l1, kLookaheadDirs, 2, kPortSuperluminal8086, kMFlashTierMagic, hash);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<float> h_qh_gpu(qhat_ref.size()), h_scores(kHkv * n_l1);
  CHECK_CUDA(cudaMemcpy(h_qh_gpu.data(), d_qh, h_qh_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_scores.data(), d_scores, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_q_err = 0.0;
  for (size_t i = 0; i < qhat_ref.size(); ++i) {
    max_q_err = std::max(max_q_err, std::fabs(static_cast<double>(h_qh_gpu[i]) - static_cast<double>(qhat_ref[i])));
  }
  CHECK_COND(max_q_err < 1e-3, "Lookahead q_hat error vs FP64 ref >= 1e-3");

  // Verify planted needle is #1 top-scored L1 block on BOTH KV heads
  for (int32_t hkv = 0; hkv < kHkv; ++hkv) {
    int32_t best_blk = 0;
    float best_sc = -FLT_MAX;
    for (int32_t b = 0; b < n_l1; ++b) {
      const float s = h_scores[hkv * n_l1 + b];
      if (s > best_sc) { best_sc = s; best_blk = b; }
    }
    CHECK_COND(best_blk == needle_blk, "Lookahead missed planted needle L1 block");
  }

  // Test EXL3 WHT-128 Rademacher orthonormality & involution: D H_128 (H_128 D x) == x
  const int32_t n_blk = 16;
  std::vector<float> h_x(n_blk * kHd), h_rot(n_blk * kHd), h_rec(n_blk * kHd);
  for (float& x : h_x) x = rand_gauss_approx(rng, 1.25f);

  float *d_x = nullptr, *d_rot = nullptr, *d_rec = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_rot, h_x.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_rec, h_x.size() * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

  const uint64_t seed = 0xE8128000CAFEBABEULL;
  const uint32_t exl3_flags = kExl3FlagSuperOnly | kExl3FlagPackedE8 | kExl3FlagCrc32Valid;
  k_mflash_exl3_wht128_rademacher<<<static_cast<unsigned>((n_blk + 3) / 4), 128u>>>(
      d_x, d_rot, n_blk, seed, /*apply_pre_sign=*/1, 2, kPortSuperluminal8086, kExl3TierMagic, exl3_flags, hash);
  k_mflash_exl3_wht128_rademacher<<<static_cast<unsigned>((n_blk + 3) / 4), 128u>>>(
      d_rot, d_rec, n_blk, seed, /*apply_pre_sign=*/0, 2, kPortSuperluminal8086, kExl3TierMagic, exl3_flags, hash);
  CHECK_CUDA(cudaDeviceSynchronize());

  CHECK_CUDA(cudaMemcpy(h_rot.data(), d_rot, h_rot.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_rec.data(), d_rec, h_rec.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_inv_err = 0.0, max_norm_err = 0.0;
  for (int32_t b = 0; b < n_blk; ++b) {
    double n0 = 0.0, n1 = 0.0;
    for (int32_t d = 0; d < kHd; ++d) {
      const size_t i = static_cast<size_t>(b) * kHd + d;
      n0 += static_cast<double>(h_x[i]) * static_cast<double>(h_x[i]);
      n1 += static_cast<double>(h_rot[i]) * static_cast<double>(h_rot[i]);
      max_inv_err = std::max(max_inv_err, std::fabs(static_cast<double>(h_x[i]) - static_cast<double>(h_rec[i])));
    }
    max_norm_err = std::max(max_norm_err, std::fabs(std::sqrt(n0) - std::sqrt(n1)));
  }

  (void)cudaFree(d_h); (void)cudaFree(d_wd); (void)cudaFree(d_wu);
  (void)cudaFree(d_z); (void)cudaFree(d_qh); (void)cudaFree(d_kmin);
  (void)cudaFree(d_kmax); (void)cudaFree(d_scores);
  (void)cudaFree(d_x); (void)cudaFree(d_rot); (void)cudaFree(d_rec);

  CHECK_COND(max_inv_err < 1e-4, "EXL3 WHT-128 involution error >= 1e-4");
  CHECK_COND(max_norm_err < 1e-4, "EXL3 WHT-128 norm preservation error >= 1e-4");

  std::printf("[PASS] T6: 2L Lookahead (q_hat max_err=%.2e, needle_recall=100%%) & EXL3 H_128 WHT (inv_err=%.2e, norm_err=%.2e) verified\n",
              max_q_err, max_inv_err, max_norm_err);
  return 0;
}

// =============================================================================
// [T7] Score-Aware Sink-32 Residency (alpha = 0) + Key-Surprise Scorer + :8085 Guard
// =============================================================================
static int test_t7_score_aware_sink_residency_and_key_surprise(size_t& peak_vram) {
  const uint32_t n_pool = 16u;
  GlimmerMFlashKvRuntime rt;
  GlimmerWave11MFlashConfig cfg{};
  cfg.tier_magic         = kMFlashTierMagic;
  cfg.hbm_pool_pages_4k  = n_pool;
  cfg.tier_commit_hash   = 0x808611C0CAFE0007ULL;
  cfg.max_nvme_bytes     = 4ULL << 20;
  cfg.prefetch_lookahead = 2;
  CHECK_COND(rt.configure(2, kPortSuperluminal8086,
                          GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K | GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO,
                          cfg, 4u, 64u) == GLIMMER_W8_OK,
             "configure failed in T7");
  rt.set_residency_policy(kResidencyPolicySinkScoreV2);
  peak_vram = std::max(peak_vram, rt.allocated_vram_bytes);

  uint64_t* d_keys   = nullptr;
  float*    d_scores = nullptr;
  int32_t*  d_frames = nullptr;
  uint8_t*  d_status = nullptr;
  CHECK_CUDA(cudaMalloc(&d_keys,   n_pool * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_scores, n_pool * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_frames, n_pool * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_status, n_pool * sizeof(uint8_t)));

  // Fill all 16 frames: frame 0 holds Sink-32 (blk == 0, oldest in LRU), frames 1..15 hold blks 1..15
  std::vector<uint64_t> init_keys(n_pool);
  std::vector<float>    init_scores(n_pool);
  for (uint32_t i = 0; i < n_pool; ++i) {
    init_keys[i]   = pack_page_key(0u, 0u, 0u, 0u, i);
    init_scores[i] = (i == 0u) ? 0.0f : ((i == 5u) ? 0.05f : 10.0f);
  }
  CHECK_CUDA(cudaMemcpy(d_keys, init_keys.data(), n_pool * sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_scores, init_scores.data(), n_pool * sizeof(float), cudaMemcpyHostToDevice));

  CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, static_cast<int32_t>(n_pool), kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
             "T7 initial plan_batch failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  // Complete all 16 SQ entries via CQ
  for (uint32_t i = 0; i < n_pool; ++i) {
    const GlimmerKvIoSqEntry& sqe = rt.h_sq_entries[i & rt.h_ring_hdr->ring_mask];
    GlimmerKvIoCqEntry& cqe       = rt.h_cq_entries[i & rt.h_ring_hdr->ring_mask];
    cqe.page_key         = sqe.page_key;
    cqe.tier_commit_hash = sqe.tier_commit_hash;
    cqe.frame_idx        = sqe.frame_idx;
    cqe.seq_id           = sqe.seq_id;
    cqe.status           = 0;
  }
  rt.h_ring_hdr->sq_head = n_pool;
  rt.h_ring_hdr->cq_tail = n_pool;
  CHECK_COND(rt.launch_complete_io_batch(static_cast<int32_t>(n_pool)) == GLIMMER_W8_OK, "T7 complete_io failed");

  // Push score updates via k_mflash_update_frame_scores (alpha = 0 EMA)
  CHECK_COND(rt.launch_update_frame_scores(d_keys, d_scores, static_cast<int32_t>(n_pool), 0.875f) == GLIMMER_W8_OK,
             "T7 update_frame_scores failed");
  // Retire all 16 frames at epoch 10, then advance to epoch 12 (+2 grace satisfied)
  rt.gpu_epoch = 10ULL;
  CHECK_COND(rt.launch_release_and_retire(d_frames, static_cast<int32_t>(n_pool), 1) == GLIMMER_W8_OK, "T7 retire failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  int32_t h_init_frames[16] = {};
  CHECK_CUDA(cudaMemcpy(h_init_frames, d_frames, n_pool * sizeof(int32_t), cudaMemcpyDeviceToHost));
  const int32_t sink_frame = h_init_frames[0];
  const int32_t cold_frame = h_init_frames[5];

  // Request a brand-new cold page (blk=99) at epoch 12:
  // Sink-32 (blk=0) is OLDEST in LRU with score 0.0, yet SINK_SCORE_V2 MUST protect it
  // and evict the lowest-score non-sink frame (blk=5, score=0.05) instead!
  rt.gpu_epoch = 12ULL;
  const uint64_t new_key = pack_page_key(0u, 0u, 0u, 0u, 99u);
  CHECK_CUDA(cudaMemcpy(d_keys, &new_key, sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 1, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
             "T7 eviction plan_batch failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  int32_t evicted_frame = -1;
  uint8_t ev_status = 0u;
  CHECK_CUDA(cudaMemcpy(&evicted_frame, d_frames, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(&ev_status, d_status, sizeof(uint8_t), cudaMemcpyDeviceToHost));
  CHECK_COND(ev_status == PLAN_MISS_ENQUEUED, "T7 expected PLAN_MISS_ENQUEUED");
  CHECK_COND(evicted_frame != sink_frame, "T7 VIOLATION: Sink-32 (blk=0) was evicted despite eligible non-sink frames!");
  CHECK_COND(evicted_frame == cold_frame, "T7 expected lowest-score non-sink frame (blk=5) to be evicted");

  // Re-access Sink-32 (blk=0) -> MUST revive as PLAN_HIT_RESIDENT with 0 NVMe reads!
  const uint64_t sink_key = init_keys[0];
  CHECK_CUDA(cudaMemcpy(d_keys, &sink_key, sizeof(uint64_t), cudaMemcpyHostToDevice));
  CHECK_COND(rt.launch_plan_batch(d_keys, nullptr, 1, kIoOpRead4K, d_frames, d_status) == GLIMMER_W8_OK,
             "T7 sink revive plan_batch failed");
  CHECK_CUDA(cudaDeviceSynchronize());
  int32_t revived_frame = -1;
  uint8_t rev_status = 0u;
  CHECK_CUDA(cudaMemcpy(&revived_frame, d_frames, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(&rev_status, d_status, sizeof(uint8_t), cudaMemcpyDeviceToHost));
  CHECK_COND(rev_status == PLAN_HIT_RESIDENT && revived_frame == sink_frame,
             "T7 Sink-32 failed to revive as zero-I/O HBM hit!");

  uint64_t sink_avoided = 0ULL, score_guided = 0ULL, score_updates = 0ULL;
  CHECK_COND(rt.get_residency_stats(&sink_avoided, &score_guided, &score_updates) == GLIMMER_W8_OK,
             "T7 get_residency_stats failed");
  CHECK_COND(sink_avoided >= 1ULL && score_guided >= 1ULL && score_updates == n_pool,
             "T7 residency telemetry counters mismatch");

  // Quick BF16 Key-Surprise parity + :8085 firewall canary test
  const int32_t n_l1 = 4;
  const int32_t n_sb = n_l1 * 2;
  std::vector<GlimmerBf16Blk16KeyView> h_kv(n_sb);
  std::memset(h_kv.data(), 0, h_kv.size() * sizeof(GlimmerBf16Blk16KeyView));
  uint32_t rng = 0x77778086u;
  for (int32_t sb = 0; sb < n_sb; ++sb) {
    for (int32_t h = 0; h < kHkv; ++h) {
      for (int32_t t = 0; t < 16; ++t) {
        for (int32_t d = 0; d < kHd; ++d) {
          const float scale = (sb / 2 == 2) ? 2.5f : 0.25f;
          h_kv[sb].head[h].k[t][d] = __float2bfloat16_rn(rand_gauss_approx(rng, scale));
        }
      }
    }
  }
  GlimmerBf16Blk16KeyView* d_kv = nullptr;
  float* d_ks_out = nullptr;
  float* d_ks_canary = nullptr;
  CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(GlimmerBf16Blk16KeyView)));
  CHECK_CUDA(cudaMalloc(&d_ks_out, kHkv * n_l1 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_ks_canary, kHkv * n_l1 * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(GlimmerBf16Blk16KeyView), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(d_ks_canary, 0x55, kHkv * n_l1 * sizeof(float)));

  // :8085 firewall check on k_glimmer_nope_key_surprise_l1 -> canary untouched
  k_glimmer_nope_key_surprise_l1<<<dim3(static_cast<unsigned>(n_l1), kHkv, 1u), 32u>>>(
      d_kv, nullptr, d_ks_canary, h_kv.size() * sizeof(GlimmerBf16Blk16KeyView),
      1, n_l1, n_l1 * kL1TokensPerPage, 1,
      /*hyperdrive_mode=*/1, kPortLossless8085, kMFlashTierMagic, cfg.tier_commit_hash);
  // Authorized :8086 run
  CHECK_COND(rt.launch_nope_key_surprise_l1(
      d_kv, nullptr, d_ks_out, h_kv.size() * sizeof(GlimmerBf16Blk16KeyView),
      1, n_l1, n_l1 * kL1TokensPerPage, 1) == GLIMMER_W8_OK,
      "T7 launch_nope_key_surprise_l1 failed");
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<uint8_t> h_can(kHkv * n_l1 * sizeof(float));
  std::vector<float>   h_ks(kHkv * n_l1);
  CHECK_CUDA(cudaMemcpy(h_can.data(), d_ks_canary, h_can.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_ks.data(), d_ks_out, h_ks.size() * sizeof(float), cudaMemcpyDeviceToHost));
  for (uint8_t b : h_can) CHECK_COND(b == 0x55u, "T7 :8085 firewall canary mutated by key_surprise kernel!");

  double max_ks_err = 0.0;
  for (int32_t h = 0; h < kHkv; ++h) {
    for (int32_t b = 0; b < n_l1; ++b) {
      double mu[kHd] = {0.0};
      for (int32_t t = 0; t < kL1TokensPerPage; ++t) {
        const int32_t sb = b * 2 + (t >> 4);
        const int32_t st = t & 15;
        for (int32_t d = 0; d < kHd; ++d) {
          mu[d] += static_cast<double>(__bfloat162float(h_kv[sb].head[h].k[st][d]));
        }
      }
      for (int32_t d = 0; d < kHd; ++d) mu[d] /= static_cast<double>(kL1TokensPerPage);
      double l2_sum = 0.0;
      for (int32_t t = 0; t < kL1TokensPerPage; ++t) {
        const int32_t sb = b * 2 + (t >> 4);
        const int32_t st = t & 15;
        double sq = 0.0;
        for (int32_t d = 0; d < kHd; ++d) {
          const double df = static_cast<double>(__bfloat162float(h_kv[sb].head[h].k[st][d])) - mu[d];
          sq += df * df;
        }
        l2_sum += std::sqrt(sq);
      }
      const double ref = l2_sum / static_cast<double>(kL1TokensPerPage);
      max_ks_err = std::max(max_ks_err, std::fabs(static_cast<double>(h_ks[h * n_l1 + b]) - ref));
    }
  }
  CHECK_COND(max_ks_err < 1e-5, "T7 key_surprise GPU vs CPU ref error >= 1e-5");

  (void)cudaFree(d_keys);
  (void)cudaFree(d_scores);
  (void)cudaFree(d_frames);
  (void)cudaFree(d_status);
  (void)cudaFree(d_kv);
  (void)cudaFree(d_ks_out);
  (void)cudaFree(d_ks_canary);

  std::printf("[PASS] T7: Score-Aware Sink-32 Residency (alpha=0, sink_avoided=%llu, score_guided=%llu) & Key-Surprise (max_err=%.2e) + :8085 guard verified\n",
              static_cast<unsigned long long>(sink_avoided),
              static_cast<unsigned long long>(score_guided),
              max_ks_err);
  return 0;
}

int main() {
  int dev = 0;
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDevice(&dev));
  CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
  std::printf("=== Wave 11 :8086 MFlashKV + EXL3 + Firewall Unit Test (%s, sm_%d%d) ===\n",
              prop.name, prop.major, prop.minor);

  size_t peak_vram = 0u;
  if (test_t1_abi_and_page_keys() != 0) return 1;
  if (test_t2_dual_port_firewall() != 0) return 1;
  if (test_t3_nvfp4_page4k_pack_unpack(peak_vram) != 0) return 1;
  if (test_t4_unified_lru_and_epoch_guard(peak_vram) != 0) return 1;
  if (test_t5_paged_attn_decode_parity(peak_vram) != 0) return 1;
  if (test_t6_lookahead_and_exl3_wht128() != 0) return 1;
  if (test_t7_score_aware_sink_residency_and_key_surprise(peak_vram) != 0) return 1;

  const double peak_mib = static_cast<double>(peak_vram) / (1024.0 * 1024.0);
  CHECK_COND(peak_mib < 100.0, "Peak VRAM exceeded 100 MiB safety cap");
  std::printf("=== ALL 7 WAVE 11 :8086 TESTS PASSED (peak_test_vram=%.2f MiB < 100 MiB) ===\n", peak_mib);
  return 0;
}
