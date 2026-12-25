// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Host C++20 unit test for NEUTRPRV v1 (n_tags=5) & v2 (n_tags=6, prov=5)
// loader validation, CRC32 integrity, :8085 fail-closed gate, and index bounds.
// Optionally accepts a path to a Qwen3-8B (36x32x6) NEUTRPRV v2 binary as argv[1].

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include "strata_glimmer_prov_bias.cuh"

using namespace glimmer_prov;

#define CHECK_HOST(cond, msg)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static std::string make_tmp(const char* tag) {
  std::string tmpl = std::string("/tmp/neutr_prov_host_") + tag + "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const int fd = ::mkstemp(buf.data());
  if (fd >= 0) ::close(fd);
  return std::string(buf.data());
}

static void write_bytes(const std::string& p, const std::vector<uint8_t>& b) {
  FILE* fp = std::fopen(p.c_str(), "wb");
  std::fwrite(b.data(), 1, b.size(), fp);
  std::fclose(fp);
}

int main(int argc, char** argv) {
  // 1. Canonical enum & size checks
  CHECK_HOST(PROV_SYSTEM == 0 && PROV_VERIFIED_TOOL == 1 &&
                 PROV_UNTRUSTED_EXTERNAL == 2 && PROV_PRIOR_SELF == 3 &&
                 PROV_CURRENT_SELF == 4 && PROV_RECALLED_STALE_KV == 5,
             "canonical 6-tag enum IDs mismatch");
  CHECK_HOST(is_valid_prov_tag(5u, kNumProvTagsV2), "prov=5 must be valid for v2");
  CHECK_HOST(!is_valid_prov_tag(5u, kNumProvTagsV1), "prov=5 must be invalid for v1");
  CHECK_HOST(!is_valid_prov_tag(6u, kNumProvTagsV2), "prov=6 must be invalid for v2");

  ProvBiasLoadOptions opts{};
  opts.is_lossless_8085 = false;

  // 2. Synthetic Glimmer 52x32x5 (v1, 33,312 B) round-trip
  const std::string p_v1 = make_tmp("v1");
  std::vector<float> v1(52u * 32u * 5u, 0.0f);
  v1[(51u * 32u + 31u) * 5u + 4u] = -1.25f;
  CHECK_HOST(write_prov_bias_file(p_v1.c_str(), v1.data(), 52, 32, kNumProvTagsV1) == PROV_OK,
             "write v1 52x32x5");
  {
    ProvBiasLoadOptions opts_8085{};
    std::vector<float> out;
    bool az = false;
    CHECK_HOST(read_and_validate_prov_bias_file(p_v1.c_str(), 52, 32, opts_8085, &out, &az) ==
                   PROV_ERR_FORBIDDEN_8085,
               ":8085 must reject v1");
  }
  {
    std::vector<float> out;
    bool az = true;
    int32_t nt = 0;
    CHECK_HOST(read_and_validate_prov_bias_file(p_v1.c_str(), 52, 32, opts, &out, &az, &nt) == PROV_OK,
               "read v1 52x32x5");
    CHECK_HOST(nt == 5 && !az && out.size() == 52u * 32u * 5u && out.back() == -1.25f,
               "v1 round-trip mismatch");
  }
  // Host-side ProvBiasView bounds check: v1 ignores prov=5 cleanly
  {
    uint8_t tags[2] = {4u, 5u};
    ProvBiasView view{};
    view.d_bias = v1.data();
    view.d_kv_prov = tags;
    view.n_layers = 52;
    view.n_heads_q = 32;
    view.n_tags = 5;
    view.max_slots = 1;
    view.max_ctx = 2;
    view.enabled = 1;
    CHECK_HOST(view.apply_prov_bias<true>(51, 31, 0, false, 2.0f, 0) == 0.75f, "v1 prov=4 apply");
    CHECK_HOST(view.apply_prov_bias<true>(51, 31, 1, false, 2.0f, 0) == 2.0f, "v1 must ignore prov=5");
  }

  // 3. Synthetic Glimmer 52x32x6 (v2, 39,968 B) round-trip + prov=5 apply
  const std::string p_v2 = make_tmp("v2");
  std::vector<float> v2(52u * 32u * 6u, 0.0f);
  v2[(51u * 32u + 31u) * 6u + PROV_RECALLED_STALE_KV] = -2.5f;
  CHECK_HOST(write_prov_bias_file(p_v2.c_str(), v2.data(), 52, 32, kNumProvTagsV2) == PROV_OK,
             "write v2 52x32x6");
  {
    std::vector<float> out;
    bool az = true;
    int32_t nt = 0;
    CHECK_HOST(read_and_validate_prov_bias_file(p_v2.c_str(), 52, 32, opts, &out, &az, &nt) == PROV_OK,
               "read v2 52x32x6");
    CHECK_HOST(nt == 6 && !az && out.size() == 52u * 32u * 6u && out.back() == -2.5f,
               "v2 round-trip mismatch");
    uint8_t tags[2] = {5u, 6u};
    ProvBiasView view{};
    view.d_bias = out.data();
    view.d_kv_prov = tags;
    view.n_layers = 52;
    view.n_heads_q = 32;
    view.n_tags = 6;
    view.max_slots = 1;
    view.max_ctx = 2;
    view.enabled = 1;
    CHECK_HOST(view.apply_prov_bias<true>(51, 31, 0, false, 3.0f, 0) == 0.5f, "v2 prov=5 apply");
    CHECK_HOST(view.apply_prov_bias<true>(51, 31, 1, false, 3.0f, 0) == 3.0f, "v2 must ignore prov=6");
  }

  // 4. CRC32 corruption + version/n_tags cross-mismatch + NaN reject
  {
    FILE* fp = std::fopen(p_v2.c_str(), "rb");
    std::vector<uint8_t> raw(32u + 52u * 32u * 6u * 4u);
    CHECK_HOST(std::fread(raw.data(), 1, raw.size(), fp) == raw.size(), "read raw v2");
    std::fclose(fp);

    const std::string p_bad = make_tmp("bad");
    auto bad_crc = raw;
    bad_crc[40] ^= 0x01u;
    write_bytes(p_bad, bad_crc);
    std::vector<float> out;
    bool az = false;
    CHECK_HOST(read_and_validate_prov_bias_file(p_bad.c_str(), 52, 32, opts, &out, &az) ==
                   PROV_ERR_CRC_MISMATCH,
               "v2 CRC flip must fail");

    auto bad_vt = raw;
    write_u32_le(bad_vt.data() + 8, 1u);  // v1 claiming n_tags=6
    write_bytes(p_bad, bad_vt);
    CHECK_HOST(read_and_validate_prov_bias_file(p_bad.c_str(), 52, 32, opts, &out, &az) ==
                   PROV_ERR_SHAPE_MISMATCH,
               "v1 header with n_tags=6 must fail");

    auto bad_ver = raw;
    write_u32_le(bad_ver.data() + 8, 3u);
    write_bytes(p_bad, bad_ver);
    CHECK_HOST(read_and_validate_prov_bias_file(p_bad.c_str(), 52, 32, opts, &out, &az) ==
                   PROV_ERR_BAD_VERSION,
               "v3 must fail");

    auto bad_nan = raw;
    write_f32_le(bad_nan.data() + 32, std::numeric_limits<float>::quiet_NaN());
    write_u32_le(bad_nan.data() + 28, compute_crc32(bad_nan.data() + 32, bad_nan.size() - 32));
    write_bytes(p_bad, bad_nan);
    CHECK_HOST(read_and_validate_prov_bias_file(p_bad.c_str(), 52, 32, opts, &out, &az) ==
                   PROV_ERR_NON_FINITE,
               "NaN with valid CRC must fail");
    ::unlink(p_bad.c_str());
  }

  // 5. Optional real O3 Qwen3-8B (36x32x6 = 27,680 B) NEUTRPRV v2 artifact check
  if (argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0') {
    std::vector<float> qout;
    bool qaz = true;
    int32_t qnt = 0;
    CHECK_HOST(read_and_validate_prov_bias_file(argv[1], 36, 32, opts, &qout, &qaz, &qnt) == PROV_OK,
               "O3 Qwen3-8B 36x32x6 v2 load failed");
    CHECK_HOST(qnt == 6 && !qaz && qout.size() == 36u * 32u * 6u,
               "O3 Qwen3-8B v2 shape mismatch");
    // Must also reject when loaded expecting Glimmer 52x32 shape!
    CHECK_HOST(read_and_validate_prov_bias_file(argv[1], 52, 32, opts, &qout, &qaz, &qnt) ==
                   PROV_ERR_SHAPE_MISMATCH,
               "Qwen3-8B 36x32x6 must fail-closed on Glimmer 52x32");
    std::printf("[PASS] real O3 artifact verified: 36x32x6 NEUTRPRV v2 (27,680 B)\n");
  }

  ::unlink(p_v1.c_str());
  ::unlink(p_v2.c_str());
  std::printf("[ALL PASS] test_prov_bias_host (v1 n_tags=5 + v2 n_tags=6 + prov=5 bounds + CRC/NaN/:8085)\n");
  return 0;
}
