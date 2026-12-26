// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_vision_cache.cpp — Host C++20 Unit Tests for Deterministic SHA-256
//                         Host-RAM Vision Embedding Cache (neutr_vision_cache.h)
// =============================================================================

#include "neutr_vision_cache.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define TEST_CHECK(cond)                                                          \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

namespace {

using namespace neutr_vision;

void test_sha256_known_vector() {
  // FIPS 180-4 test vector: SHA-256("abc") =
  // ba7816bf 8f01cfea 414140de 5dae2223 b00361a3 96177a9c b410ff61 f20015ad
  detail::Sha256Hasher h;
  h.update("abc", 3u);
  const Sha256Digest d = h.finish();
  static constexpr uint8_t kExpected[32] = {
      0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
      0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
      0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
      0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
  TEST_CHECK(std::memcmp(d.bytes.data(), kExpected, 32u) == 0);
}

void test_media_key_domain_separation() {
  const float p1[4] = {0.1f, 0.2f, 0.3f, 0.4f};
  const float p2[4] = {0.1f, 0.2f, 0.3f, 0.4001f};
  const auto k_img   = compute_media_key(0x11223344ULL, 1, 16, 16, false, p1, 4u);
  const auto k_vid   = compute_media_key(0x11223344ULL, 1, 16, 16, true,  p1, 4u);
  const auto k_fp    = compute_media_key(0x99887766ULL, 1, 16, 16, false, p1, 4u);
  const auto k_grid  = compute_media_key(0x11223344ULL, 1, 16, 14, false, p1, 4u);
  const auto k_pix   = compute_media_key(0x11223344ULL, 1, 16, 16, false, p2, 4u);
  const auto k_same  = compute_media_key(0x11223344ULL, 1, 16, 16, false, p1, 4u);

  TEST_CHECK(k_img == k_same);
  TEST_CHECK(!(k_img == k_vid));
  TEST_CHECK(!(k_img == k_fp));
  TEST_CHECK(!(k_img == k_grid));
  TEST_CHECK(!(k_img == k_pix));
}

void test_nan_inf_rejection() {
  HostVisionCache cache;
  TEST_CHECK(cache.configure_mb(4));

  const float p[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  const auto key = compute_media_key(0x1234ULL, 1, 2, 2, false, p, 4u);

  const uint16_t bf16_nan[4] = {0x3F80u, 0x7FC0u, 0x3F80u, 0x3F80u};
  const uint16_t bf16_inf[4] = {0x3F80u, 0x7F80u, 0x3F80u, 0x3F80u};
  const uint16_t bf16_ninf[4] = {0x3F80u, 0xFF80u, 0x3F80u, 0x3F80u};
  const uint16_t bf16_ok[4]  = {0x3F80u, 0xBF80u, 0x0000u, 0x8000u};

  TEST_CHECK(!cache.insert(key, 1, bf16_nan, 4u));
  TEST_CHECK(!cache.insert(key, 1, bf16_inf, 4u));
  TEST_CHECK(!cache.insert(key, 1, bf16_ninf, 4u));
  TEST_CHECK(cache.insert(key, 1, bf16_ok, 4u));

  std::vector<uint16_t> out;
  TEST_CHECK(cache.lookup(key, 1, out));
  TEST_CHECK(out.size() == 4u && std::memcmp(out.data(), bf16_ok, sizeof(bf16_ok)) == 0);
}

void test_lru_eviction_and_disable() {
  HostVisionCache cache;
  // Default disabled (0 MiB)
  TEST_CHECK(!cache.is_enabled());
  TEST_CHECK(!cache.configure_mb(-1));
  TEST_CHECK(!cache.configure_mb(HostVisionCache::kMaxConfigMb + 1));

  // Configure 1 MiB cap: each entry is 400 KiB (204,800 uint16_t), so max 2 entries fit.
  TEST_CHECK(cache.configure_mb(1));
  constexpr size_t kElems = 204800u;
  std::vector<uint16_t> e1(kElems, 0x3F80u);
  std::vector<uint16_t> e2(kElems, 0x4000u);
  std::vector<uint16_t> e3(kElems, 0x4040u);

  const float p1[1] = {1.0f};
  const float p2[1] = {2.0f};
  const float p3[1] = {3.0f};
  const auto k1 = compute_media_key(1ULL, 1, 2, 2, false, p1, 1u);
  const auto k2 = compute_media_key(1ULL, 1, 2, 2, false, p2, 1u);
  const auto k3 = compute_media_key(1ULL, 1, 2, 2, false, p3, 1u);

  TEST_CHECK(cache.insert(k1, 32, e1.data(), kElems));
  TEST_CHECK(cache.insert(k2, 32, e2.data(), kElems));

  // Touch k1 so k2 becomes the LRU victim.
  std::vector<uint16_t> out;
  TEST_CHECK(cache.lookup(k1, 32, out));
  TEST_CHECK(out[0] == 0x3F80u);

  // Inserting k3 must evict k2 and keep k1 + k3!
  TEST_CHECK(cache.insert(k3, 32, e3.data(), kElems));
  TEST_CHECK(!cache.lookup(k2, 32, out));
  TEST_CHECK(cache.lookup(k1, 32, out) && out[0] == 0x3F80u);
  TEST_CHECK(cache.lookup(k3, 32, out) && out[0] == 0x4040u);

  // Token-count mismatch must miss cleanly.
  TEST_CHECK(!cache.lookup(k1, 64, out));

  const VisionCacheSnapshot snap = cache.snapshot();
  TEST_CHECK(snap.enabled == 1);
  TEST_CHECK(snap.entries == 2);
  TEST_CHECK(snap.hits == 3ULL);
  TEST_CHECK(snap.misses == 2ULL);
  TEST_CHECK(snap.evictions == 1ULL);
  TEST_CHECK(snap.current_bytes == 2ULL * kElems * sizeof(uint16_t));

  // Disabling (0 MiB) frees all host entries immediately.
  TEST_CHECK(cache.configure_mb(0));
  const VisionCacheSnapshot snap0 = cache.snapshot();
  TEST_CHECK(snap0.enabled == 0);
  TEST_CHECK(snap0.entries == 0);
  TEST_CHECK(snap0.current_bytes == 0ULL);
}

}  // namespace

int main() {
  test_sha256_known_vector();
  test_media_key_domain_separation();
  test_nan_inf_rejection();
  test_lru_eviction_and_disable();
  std::printf("[PASS] test_vision_cache: all deterministic SHA-256 VisionCache tests passed\n");
  return 0;
}
