// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_prov_bias.cu — Standalone CUDA Unit Test for F6-v2 / O3 5- and 6-Tag
//   Frozen-Base Efference-Copy Provenance Bias (`strata_glimmer_prov_bias.cuh`)
//
// Verifies:
//   1. Disabled mode allocates strictly 0 B and produces exact 0.0 diff.
//   2. :8085 lossless fail-closed gate rejects non-empty STRATA_PROV_BIAS_PATH.
//   3. b == 0 exact parity across all 52 layers x 32 Q heads x 5 tags.
//   4. Nonzero b shift matches CPU FP32 reference across all 52 x 32 x 5,
//      including k_offset windowing and multi-slot isolation.
//   5. Turn-boundary current_self(4) -> prior_self(3) promotion + decode
//      auto-tag 4 invariance (both host-pos and graph-safe device-pos paths).
//   6. Masked padding leak == 0.0 (masked positions stay exact -inf / untouched).
//   7. Fail-closed loader rejects bad magic, version, flags, shape, truncation,
//      trailing bytes, CRC mismatch, NaN/+Inf/-Inf, and enforces/clamps range.
//   8. Zero CUDA leaks / errors.
// =============================================================================

#include <cuda_runtime.h>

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

#define CHECK_CUDA(expr)                                                      \
  do {                                                                        \
    const cudaError_t _e = (expr);                                            \
    if (_e != cudaSuccess) {                                                  \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,      \
                   cudaGetErrorString(_e));                                   \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                 \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

namespace {

std::string make_temp_file_path(const char* tag) {
  const char* tmpdir = std::getenv("TMPDIR");
  std::string tmpl = (tmpdir && tmpdir[0] != '\0') ? std::string(tmpdir) : std::string("/tmp");
  if (tmpl.back() != '/') tmpl.push_back('/');
  tmpl += "neutr_prov_";
  tmpl += tag;
  tmpl += "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const int fd = ::mkstemp(buf.data());
  CHECK_TRUE(fd >= 0, "mkstemp failed");
  ::close(fd);
  return std::string(buf.data());
}

void write_raw_bytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  CHECK_TRUE(fp != nullptr, "fopen write_raw_bytes failed");
  const size_t nw = std::fwrite(bytes.data(), 1, bytes.size(), fp);
  const int rc = std::fclose(fp);
  CHECK_TRUE(nw == bytes.size() && rc == 0, "fwrite write_raw_bytes failed");
}

std::vector<uint8_t> build_raw_file(
    const char magic[8],
    uint32_t version,
    uint32_t n_layers,
    uint32_t n_heads_q,
    uint32_t n_tags,
    uint32_t flags,
    const std::vector<float>& vals,
    bool corrupt_crc = false) {
  const size_t payload_bytes = vals.size() * 4u;
  std::vector<uint8_t> out(kProvHeaderBytes + payload_bytes, 0u);
  for (size_t i = 0; i < vals.size(); ++i) {
    write_f32_le(out.data() + kProvHeaderBytes + i * 4u, vals[i]);
  }
  uint32_t crc = compute_crc32(out.data() + kProvHeaderBytes, payload_bytes);
  if (corrupt_crc) crc ^= 0x12345678u;
  std::memcpy(out.data(), magic, 8);
  write_u32_le(out.data() + 8,  version);
  write_u32_le(out.data() + 12, n_layers);
  write_u32_le(out.data() + 16, n_heads_q);
  write_u32_le(out.data() + 20, n_tags);
  write_u32_le(out.data() + 24, flags);
  write_u32_le(out.data() + 28, crc);
  return out;
}

__global__ void k_probe_helper_disabled(
    const float* __restrict__ in_logits,
    float* __restrict__       out_logits,
    ProvBiasView              view,
    int32_t                   n) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  out_logits[i] = apply_prov_bias<false>(view, 0, i & 31, i & 63, false, in_logits[i], 0);
}

__global__ void k_probe_helper_enabled(
    ProvBiasView              view,
    const float* __restrict__ in_logits,
    const int32_t* __restrict__ layers,
    const int32_t* __restrict__ heads,
    const int32_t* __restrict__ pos,
    const uint8_t* __restrict__ masked,
    const int32_t* __restrict__ slots,
    float* __restrict__       out_logits,
    int32_t                   n) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  out_logits[i] = view.apply_prov_bias<true>(
      layers[i], heads[i], pos[i], masked[i] != 0u, in_logits[i], slots[i]);
}

float det_rand(uint32_t* s) {
  *s = (*s * 1664525u) + 1013904223u;
  return static_cast<float>(static_cast<int32_t>((*s >> 8) & 0xFFFFu) - 32768) / 16384.0f;
}

bool f32_exact_bits(float a, float b) {
  uint32_t ua = 0u, ub = 0u;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

void test_disabled_mode_and_8085_gate(const std::string& valid_path) {
  ProvBiasState st;
  CHECK_TRUE(!st.enabled, "default state must be disabled");
  CHECK_TRUE(st.d_bias == nullptr && st.d_kv_prov == nullptr, "default pointers must be null");
  CHECK_TRUE(st.allocated_bytes == 0u, "default allocated_bytes must be 0");

  ::unsetenv(kProvBiasEnvVar);
  CHECK_TRUE(st.init_from_env(52, 32, 2, 128, /*is_lossless_8085=*/true) == PROV_OK,
             "unset env on :8085 must succeed as disabled no-op");
  CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u, "unset env must allocate 0 B");

  CHECK_TRUE(::setenv(kProvBiasEnvVar, "", 1) == 0, "setenv empty failed");
  CHECK_TRUE(st.init_from_env(52, 32, 2, 128, /*is_lossless_8085=*/true) == PROV_OK,
             "empty env on :8085 must succeed as disabled no-op");
  CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u, "empty env must allocate 0 B");

  // Non-empty STRATA_PROV_BIAS_PATH MUST be hard-rejected on :8085 lossless mode.
  CHECK_TRUE(::setenv(kProvBiasEnvVar, valid_path.c_str(), 1) == 0, "setenv valid failed");
  CHECK_TRUE(validate_tier_env_gate(/*is_lossless_8085=*/true) == PROV_ERR_FORBIDDEN_8085,
             "validate_tier_env_gate(true) must reject non-empty env");
  CHECK_TRUE(validate_tier_env_gate(/*is_lossless_8085=*/false) == PROV_OK,
             "validate_tier_env_gate(false) must allow opt-in env");
  CHECK_TRUE(st.init_from_env(52, 32, 2, 128, /*is_lossless_8085=*/true) == PROV_ERR_FORBIDDEN_8085,
             "init_from_env on :8085 must reject non-empty path");
  CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u && st.d_bias == nullptr && st.d_kv_prov == nullptr,
             "rejected :8085 init must allocate 0 B");

  ProvBiasLoadOptions lossless_opts{};
  lossless_opts.is_lossless_8085 = true;
  CHECK_TRUE(st.init_from_file(valid_path.c_str(), 52, 32, 2, 128, lossless_opts) == PROV_ERR_FORBIDDEN_8085,
             "init_from_file default lossless_opts must reject");
  CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u, "rejected init_from_file must allocate 0 B");

  // Verify disabled template helper and apply_scores leave exact bits untouched (including -0.0f and -inf).
  const std::vector<float> h_in = {0.0f, -0.0f, 1.25f, -3.5f,
                                   -std::numeric_limits<float>::infinity(),
                                   std::numeric_limits<float>::infinity(),
                                   42.0f, -0.001f};
  float* d_in = nullptr;
  float* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, h_in.size() * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_out, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));

  CHECK_TRUE(st.apply_scores(d_out, 0, 0, 1, static_cast<int32_t>(h_in.size())) == PROV_OK,
             "disabled apply_scores must be no-op OK");
  std::vector<float> h_out(h_in.size(), 0.0f);
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_in.size() * sizeof(float), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < h_in.size(); ++i) {
    CHECK_TRUE(f32_exact_bits(h_out[i], h_in[i]), "disabled apply_scores modified logits");
  }

  k_probe_helper_disabled<<<1, 32>>>(d_in, d_out, st.view(), static_cast<int32_t>(h_in.size()));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_in.size() * sizeof(float), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < h_in.size(); ++i) {
    CHECK_TRUE(f32_exact_bits(h_out[i], h_in[i]), "apply_prov_bias<false> modified logits");
  }

  CHECK_CUDA(cudaFree(d_in));
  CHECK_CUDA(cudaFree(d_out));
  ::unsetenv(kProvBiasEnvVar);
  std::printf("[PASS] test_disabled_mode_and_8085_gate (0 B allocated, exact bit parity)\n");
}

void test_zero_bias_exact_parity() {
  constexpr int32_t kL = 52, kH = 32, kSlots = 2, kCtx = 128, kQ = 4, kK = 64;
  const std::string path = make_temp_file_path("zero");
  std::vector<float> zeros(static_cast<size_t>(kL) * kH * kNumProvTagsV1, 0.0f);
  CHECK_TRUE(write_prov_bias_file(path.c_str(), zeros.data(), kL, kH, kNumProvTagsV1) == PROV_OK,
             "write zero v1 bias file failed");

  ProvBiasState st;
  ProvBiasLoadOptions opts{};
  opts.is_lossless_8085 = false;
  CHECK_TRUE(st.init_from_file(path.c_str(), kL, kH, kSlots, kCtx, opts) == PROV_OK,
             "init zero v1 bias failed");
  CHECK_TRUE(st.enabled && st.all_zero_bias && st.n_tags == kNumProvTagsV1, "zero v1 bias flags mismatch");
  CHECK_TRUE(st.allocated_bytes == 33280u + static_cast<size_t>(kSlots) * kCtx,
             "unexpected allocated_bytes for Glimmer 30B v1 5-tag table");

  const ProvSpan spans[] = {
      {0, 12, PROV_SYSTEM, {}},
      {12, 13, PROV_VERIFIED_TOOL, {}},
      {25, 14, PROV_UNTRUSTED_EXTERNAL, {}},
      {39, 13, PROV_PRIOR_SELF, {}},
      {52, 12, PROV_CURRENT_SELF, {}},
  };
  CHECK_TRUE(st.tag_prefill_spans(0, spans, 5) == PROV_OK, "tag_prefill_spans zero test failed");

  uint32_t rng = 42u;
  const size_t n_scores = static_cast<size_t>(kH) * kQ * kK;
  std::vector<float> h_ref(n_scores), h_got(n_scores);
  for (size_t i = 0; i < n_scores; ++i) h_ref[i] = det_rand(&rng) * 3.0f;

  float* d_scores = nullptr;
  CHECK_CUDA(cudaMalloc(&d_scores, n_scores * sizeof(float)));

  double max_abs_diff = 0.0;
  for (int32_t l = 0; l < kL; ++l) {
    CHECK_CUDA(cudaMemcpy(d_scores, h_ref.data(), n_scores * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_TRUE(st.apply_scores(d_scores, l, 0, kQ, kK) == PROV_OK, "apply_scores zero failed");
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_scores, n_scores * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n_scores; ++i) {
      const double diff = std::fabs(static_cast<double>(h_got[i]) - static_cast<double>(h_ref[i]));
      if (diff > max_abs_diff) max_abs_diff = diff;
      CHECK_TRUE(diff == 0.0, "b==0 parity violated");
      CHECK_TRUE(f32_exact_bits(h_got[i], h_ref[i]), "b==0 bit identity violated");
    }
  }

  CHECK_CUDA(cudaFree(d_scores));
  st.destroy();
  CHECK_TRUE(st.allocated_bytes == 0u && st.d_bias == nullptr && st.d_kv_prov == nullptr,
             "destroy did not clear state");
  ::unlink(path.c_str());
  std::printf("[PASS] test_zero_bias_exact_parity (v1 52x32x5=33280 B, max|diff|=%.1f)\n", max_abs_diff);
}

void test_nonzero_v2_prov6_cpu_ref_and_bounds() {
  constexpr int32_t kL = 52, kH = 32, kSlots = 2, kCtx = 128, kQ = 2, kK = 96;
  const std::string path = make_temp_file_path("v2_prov6");
  uint32_t rng = 7777u;
  std::vector<float> h_bias(static_cast<size_t>(kL) * kH * kNumProvTagsV2);
  for (auto& v : h_bias) v = det_rand(&rng) * 1.5f;
  CHECK_TRUE(write_prov_bias_file(path.c_str(), h_bias.data(), kL, kH, kNumProvTagsV2) == PROV_OK,
             "write v2 6-tag bias failed");

  ProvBiasState st;
  ProvBiasLoadOptions opts{};
  opts.is_lossless_8085 = false;
  CHECK_TRUE(st.init_from_file(path.c_str(), kL, kH, kSlots, kCtx, opts) == PROV_OK,
             "init v2 6-tag bias failed");
  CHECK_TRUE(st.enabled && !st.all_zero_bias && st.n_tags == kNumProvTagsV2, "v2 metadata mismatch");
  CHECK_TRUE(st.allocated_bytes == 39936u + static_cast<size_t>(kSlots) * kCtx,
             "unexpected allocated_bytes for Glimmer 30B v2 6-tag table");

  const ProvSpan s0[] = {
      {0, 16, PROV_SYSTEM, {}},
      {16, 16, PROV_VERIFIED_TOOL, {}},
      {32, 16, PROV_UNTRUSTED_EXTERNAL, {}},
      {48, 16, PROV_PRIOR_SELF, {}},
      {64, 16, PROV_CURRENT_SELF, {}},
      {80, 16, PROV_RECALLED_STALE_KV, {}},
  };
  CHECK_TRUE(st.tag_prefill_spans(0, s0, 6) == PROV_OK, "v2 tag_prefill_spans with prov=5 failed");
  const ProvSpan bad_v2[] = {{0, 1, static_cast<uint8_t>(6), {}}};
  CHECK_TRUE(st.tag_prefill_spans(0, bad_v2, 1) == PROV_ERR_INVALID_ARG, "tag=6 must fail on v2");

  // Turn-boundary promote 4->3 must keep prov=5 (PROV_RECALLED_STALE_KV) intact.
  CHECK_TRUE(st.promote_current_self_to_prior_self(0, 96) == PROV_OK, "v2 promote failed");
  std::vector<uint8_t> got_tags(96);
  CHECK_CUDA(cudaMemcpy(got_tags.data(), st.d_kv_prov, 96, cudaMemcpyDeviceToHost));
  for (int32_t p = 64; p < 80; ++p) CHECK_TRUE(got_tags[p] == PROV_PRIOR_SELF, "v2 4->3 failed");
  for (int32_t p = 80; p < 96; ++p) CHECK_TRUE(got_tags[p] == PROV_RECALLED_STALE_KV, "v2 promote modified prov=5");

  const size_t n_scores = static_cast<size_t>(kH) * kQ * kK;
  std::vector<float> h_in(n_scores), h_got(n_scores);
  for (auto& v : h_in) v = det_rand(&rng) * 2.0f;
  float* d_scores = nullptr;
  CHECK_CUDA(cudaMalloc(&d_scores, n_scores * sizeof(float)));
  for (int32_t l = 0; l < kL; ++l) {
    CHECK_CUDA(cudaMemcpy(d_scores, h_in.data(), n_scores * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_TRUE(st.apply_scores(d_scores, l, 0, kQ, kK) == PROV_OK, "v2 apply_scores failed");
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_scores, n_scores * sizeof(float), cudaMemcpyDeviceToHost));
    for (int32_t h = 0; h < kH; ++h) {
      for (int32_t q = 0; q < kQ; ++q) {
        for (int32_t k = 0; k < kK; ++k) {
          const size_t idx = (static_cast<size_t>(h) * kQ + q) * kK + k;
          const uint8_t tag = got_tags[k];
          const float ref = h_in[idx] + h_bias[(static_cast<size_t>(l) * kH + h) * kNumProvTagsV2 + tag];
          CHECK_TRUE(h_got[idx] == ref, "v2 nonzero bias mismatch vs CPU ref");
        }
      }
    }
  }
  CHECK_CUDA(cudaFree(d_scores));
  st.destroy();
  ::unlink(path.c_str());
  std::printf("[PASS] test_nonzero_v2_prov6_cpu_ref_and_bounds (v2 52x32x6=39936 B, prov=5 exact)\n");
}

void test_nonzero_bias_cpu_ref_and_multislot() {
  constexpr int32_t kL = 52, kH = 32, kSlots = 3, kCtx = 256, kQ = 3, kK = 130, kOff = 17;
  const std::string path = make_temp_file_path("nonzero");
  uint32_t rng = 1337u;
  std::vector<float> h_bias(static_cast<size_t>(kL) * kH * kNumProvTags);
  for (auto& v : h_bias) v = det_rand(&rng) * 1.25f;
  CHECK_TRUE(write_prov_bias_file(path.c_str(), h_bias.data(), kL, kH) == PROV_OK,
             "write nonzero bias failed");

  CHECK_TRUE(::setenv(kProvBiasEnvVar, path.c_str(), 1) == 0, "setenv nonzero failed");
  ProvBiasState st;
  CHECK_TRUE(st.init_from_env(kL, kH, kSlots, kCtx, /*is_lossless_8085=*/false) == PROV_OK,
             "init_from_env opt-in nonzero failed");
  CHECK_TRUE(st.enabled && !st.all_zero_bias, "nonzero bias flags mismatch");

  // Populate slot 0 with all tag 2 (distractor), slot 1 with mixed spans.
  const ProvSpan s0[] = {{0, kCtx, PROV_UNTRUSTED_EXTERNAL, {}}};
  const ProvSpan s1[] = {
      {0, 40, PROV_SYSTEM, {}},
      {40, 25, PROV_VERIFIED_TOOL, {}},
      {65, 30, PROV_UNTRUSTED_EXTERNAL, {}},
      {95, 25, PROV_PRIOR_SELF, {}},
      {120, 40, PROV_CURRENT_SELF, {}},
  };
  CHECK_TRUE(st.tag_prefill_spans(0, s0, 1) == PROV_OK, "slot 0 tag failed");
  CHECK_TRUE(st.tag_prefill_spans(1, s1, 5) == PROV_OK, "slot 1 tag failed");

  std::vector<uint8_t> h_prov_s1(kCtx, PROV_SYSTEM);
  for (const auto& sp : s1) {
    for (int32_t p = sp.start; p < sp.start + sp.len; ++p) h_prov_s1[p] = sp.tag;
  }

  const size_t n_scores = static_cast<size_t>(kH) * kQ * kK;
  std::vector<float> h_in(n_scores), h_got(n_scores);
  for (auto& v : h_in) v = det_rand(&rng) * 4.0f;

  float* d_scores = nullptr;
  CHECK_CUDA(cudaMalloc(&d_scores, n_scores * sizeof(float)));

  double max_abs_diff = 0.0;
  for (int32_t l = 0; l < kL; ++l) {
    CHECK_CUDA(cudaMemcpy(d_scores, h_in.data(), n_scores * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_TRUE(st.apply_scores(d_scores, l, 1, kQ, kK, kOff) == PROV_OK, "apply_scores nonzero failed");
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_scores, n_scores * sizeof(float), cudaMemcpyDeviceToHost));
    for (int32_t h = 0; h < kH; ++h) {
      for (int32_t q = 0; q < kQ; ++q) {
        for (int32_t k = 0; k < kK; ++k) {
          const size_t idx = (static_cast<size_t>(h) * kQ + q) * kK + k;
          const uint8_t tag = h_prov_s1[kOff + k];
          const float ref = h_in[idx] + h_bias[(static_cast<size_t>(l) * kH + h) * kNumProvTags + tag];
          const double diff = std::fabs(static_cast<double>(h_got[idx]) - static_cast<double>(ref));
          if (diff > max_abs_diff) max_abs_diff = diff;
          CHECK_TRUE(diff == 0.0, "nonzero bias mismatch vs CPU FP32 reference");
        }
      }
    }
  }

  // Probe device helper apply_prov_bias<true> including bounds checks & corrupt tag immunity.
  const std::vector<int32_t> layers = {0, 51, 52, -1, 10, 10};
  const std::vector<int32_t> heads  = {0, 31, 0,  0,  32, 5};
  const std::vector<int32_t> pos    = {10, 70, 10, 10, 10, 200};
  const std::vector<uint8_t> msk    = {0, 0, 0, 0, 0, 1};
  const std::vector<int32_t> slots  = {1, 1, 1, 1, 1, 1};
  const std::vector<float>   in_l   = {1.5f, 2.0f, 3.0f, 4.0f, 5.0f, -std::numeric_limits<float>::infinity()};
  const int32_t n_probe = static_cast<int32_t>(layers.size());
  // Write a corrupt tag (7) at slot 2, pos 0 to verify helper ignores it safely.
  const uint8_t bad_tag = 7u;
  CHECK_CUDA(cudaMemcpy(st.d_kv_prov + static_cast<size_t>(2) * kCtx, &bad_tag, 1, cudaMemcpyHostToDevice));

  int32_t *d_l = nullptr, *d_h = nullptr, *d_p = nullptr, *d_sl = nullptr;
  uint8_t* d_m = nullptr;
  float *d_in_l = nullptr, *d_out_l = nullptr;
  CHECK_CUDA(cudaMalloc(&d_l, n_probe * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_h, n_probe * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_p, n_probe * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_sl, n_probe * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_m, n_probe));
  CHECK_CUDA(cudaMalloc(&d_in_l, n_probe * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out_l, n_probe * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_l, layers.data(), n_probe * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_h, heads.data(), n_probe * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_p, pos.data(), n_probe * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sl, slots.data(), n_probe * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_m, msk.data(), n_probe, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_in_l, in_l.data(), n_probe * sizeof(float), cudaMemcpyHostToDevice));

  k_probe_helper_enabled<<<1, 32>>>(st.view(), d_in_l, d_l, d_h, d_p, d_m, d_sl, d_out_l, n_probe);
  CHECK_CUDA(cudaGetLastError());
  std::vector<float> out_l(n_probe);
  CHECK_CUDA(cudaMemcpy(out_l.data(), d_out_l, n_probe * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_TRUE(out_l[0] == in_l[0] + h_bias[(0 * kH + 0) * kNumProvTags + h_prov_s1[10]], "probe[0]");
  CHECK_TRUE(out_l[1] == in_l[1] + h_bias[(51 * kH + 31) * kNumProvTags + h_prov_s1[70]], "probe[1]");
  CHECK_TRUE(f32_exact_bits(out_l[2], in_l[2]), "probe OOB layer");
  CHECK_TRUE(f32_exact_bits(out_l[3], in_l[3]), "probe neg layer");
  CHECK_TRUE(f32_exact_bits(out_l[4], in_l[4]), "probe OOB head");
  CHECK_TRUE(f32_exact_bits(out_l[5], in_l[5]), "probe masked -inf");

  // Check corrupt tag byte ignored on slot 2, pos 0.
  const int32_t c_l = 0, c_h = 0, c_p = 0, c_sl = 2;
  const uint8_t c_m = 0u;
  const float c_in = 7.25f;
  CHECK_CUDA(cudaMemcpy(d_l, &c_l, sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_h, &c_h, sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_p, &c_p, sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sl, &c_sl, sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_m, &c_m, 1, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_in_l, &c_in, sizeof(float), cudaMemcpyHostToDevice));
  k_probe_helper_enabled<<<1, 32>>>(st.view(), d_in_l, d_l, d_h, d_p, d_m, d_sl, d_out_l, 1);
  CHECK_CUDA(cudaGetLastError());
  float c_out = 0.0f;
  CHECK_CUDA(cudaMemcpy(&c_out, d_out_l, sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_TRUE(f32_exact_bits(c_out, c_in), "corrupt tag >= 5 must leave logit unmodified");

  CHECK_CUDA(cudaFree(d_l));
  CHECK_CUDA(cudaFree(d_h));
  CHECK_CUDA(cudaFree(d_p));
  CHECK_CUDA(cudaFree(d_sl));
  CHECK_CUDA(cudaFree(d_m));
  CHECK_CUDA(cudaFree(d_in_l));
  CHECK_CUDA(cudaFree(d_out_l));
  CHECK_CUDA(cudaFree(d_scores));
  st.destroy();
  ::unsetenv(kProvBiasEnvVar);
  ::unlink(path.c_str());
  std::printf("[PASS] test_nonzero_bias_cpu_ref_and_multislot (52x32x5, k_offset=%d, max|diff|=%.1f)\n",
              kOff, max_abs_diff);
}

void test_turn_promotion_and_decode_autotag() {
  constexpr int32_t kL = 52, kH = 32, kSlots = 2, kCtx = 64;
  const std::string path = make_temp_file_path("promo");
  std::vector<float> vals(static_cast<size_t>(kL) * kH * kNumProvTagsV1, 0.25f);
  CHECK_TRUE(write_prov_bias_file(path.c_str(), vals.data(), kL, kH, kNumProvTagsV1) == PROV_OK, "write promo v1 failed");

  ProvBiasState st;
  ProvBiasLoadOptions opts{};
  opts.is_lossless_8085 = false;
  CHECK_TRUE(st.init_from_file(path.c_str(), kL, kH, kSlots, kCtx, opts) == PROV_OK, "init promo failed");

  const ProvSpan s0[] = {
      {0, 10, PROV_SYSTEM, {}},
      {10, 10, PROV_VERIFIED_TOOL, {}},
      {20, 10, PROV_UNTRUSTED_EXTERNAL, {}},
      {30, 10, PROV_PRIOR_SELF, {}},
  };
  const ProvSpan s1[] = {{0, kCtx, PROV_VERIFIED_TOOL, {}}};
  CHECK_TRUE(st.tag_prefill_spans(0, s0, 4) == PROV_OK, "promo prefill slot 0 failed");
  CHECK_TRUE(st.tag_prefill_spans(1, s1, 1) == PROV_OK, "promo prefill slot 1 failed");

  // Reject invalid spans atomically without mutating slot 0.
  const ProvSpan bad_spans[] = {
      {0, 5, PROV_SYSTEM, {}},
      {60, 10, PROV_CURRENT_SELF, {}},  // overflows kCtx=64
  };
  CHECK_TRUE(st.tag_prefill_spans(0, bad_spans, 2) == PROV_ERR_INVALID_ARG, "overflow span must fail");
  const ProvSpan bad_tag[] = {{0, 1, static_cast<uint8_t>(5), {}}};
  CHECK_TRUE(st.tag_prefill_spans(0, bad_tag, 1) == PROV_ERR_INVALID_ARG, "tag=5 must fail");

  // Host-position decode auto-tag 5 tokens at [40..45)
  for (int32_t step = 0; step < 5; ++step) {
    CHECK_TRUE(st.tag_decode_step_as_current_self(0, 40 + step, 1) == PROV_OK, "host decode tag failed");
  }
  // Device-position (CUDA-graph-safe) decode auto-tag 3 tokens at [45..48)
  int32_t* d_pos0 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_pos0, sizeof(int32_t)));
  const int32_t pos0 = 45;
  CHECK_CUDA(cudaMemcpy(d_pos0, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_TRUE(st.tag_decode_step_as_current_self_dev(0, d_pos0, 3) == PROV_OK, "dev decode tag failed");

  std::vector<uint8_t> got(kCtx);
  CHECK_CUDA(cudaMemcpy(got.data(), st.d_kv_prov, kCtx, cudaMemcpyDeviceToHost));
  for (int32_t p = 0; p < 40; ++p) CHECK_TRUE(got[p] == static_cast<uint8_t>(p / 10), "prefix altered");
  for (int32_t p = 40; p < 48; ++p) CHECK_TRUE(got[p] == PROV_CURRENT_SELF, "decode must be current_self(4)");

  // Turn boundary: promote [0..48) -> 4 becomes 3; 0..3 unchanged.
  CHECK_TRUE(st.promote_current_self_to_prior_self(0, 48) == PROV_OK, "promote failed");
  CHECK_CUDA(cudaMemcpy(got.data(), st.d_kv_prov, kCtx, cudaMemcpyDeviceToHost));
  for (int32_t p = 0; p < 30; ++p) CHECK_TRUE(got[p] == static_cast<uint8_t>(p / 10), "tags 0..2 altered");
  for (int32_t p = 30; p < 48; ++p) CHECK_TRUE(got[p] == PROV_PRIOR_SELF, "promoted must be prior_self(3)");

  // New turn decode [48..52) -> 4, then partial promote up to 50 -> 48,49 become 3, 50,51 stay 4.
  CHECK_TRUE(st.tag_decode_step_as_current_self(0, 48, 4) == PROV_OK, "turn 2 decode tag failed");
  CHECK_TRUE(st.promote_current_self_to_prior_self(0, 50) == PROV_OK, "partial promote failed");
  CHECK_CUDA(cudaMemcpy(got.data(), st.d_kv_prov, kCtx, cudaMemcpyDeviceToHost));
  for (int32_t p = 30; p < 50; ++p) CHECK_TRUE(got[p] == PROV_PRIOR_SELF, "partial promo [30..50)");
  for (int32_t p = 50; p < 52; ++p) CHECK_TRUE(got[p] == PROV_CURRENT_SELF, "partial promo tail stays 4");

  // Reset slot 0 -> all 0; slot 1 stays 1.
  CHECK_TRUE(st.reset_slot(0) == PROV_OK, "reset_slot(0) failed");
  CHECK_CUDA(cudaMemcpy(got.data(), st.d_kv_prov, kCtx, cudaMemcpyDeviceToHost));
  for (int32_t p = 0; p < kCtx; ++p) CHECK_TRUE(got[p] == PROV_SYSTEM, "reset_slot must zero to PROV_SYSTEM");
  CHECK_CUDA(cudaMemcpy(got.data(), st.d_kv_prov + kCtx, kCtx, cudaMemcpyDeviceToHost));
  for (int32_t p = 0; p < kCtx; ++p) CHECK_TRUE(got[p] == PROV_VERIFIED_TOOL, "slot 1 leaked on slot 0 reset");

  CHECK_CUDA(cudaFree(d_pos0));
  st.destroy();
  ::unlink(path.c_str());
  std::printf("[PASS] test_turn_promotion_and_decode_autotag (4->3 invariant, tags 0..2 untouched)\n");
}

void test_masked_padding_zero_leak() {
  constexpr int32_t kL = 52, kH = 32, kSlots = 1, kCtx = 64, kQ = 4, kK = 32;
  const std::string path = make_temp_file_path("mask");
  std::vector<float> vals(static_cast<size_t>(kL) * kH * kNumProvTags, 0.0f);
  for (int32_t l = 0; l < kL; ++l) {
    for (int32_t h = 0; h < kH; ++h) {
      const size_t base = (static_cast<size_t>(l) * kH + h) * kNumProvTags;
      vals[base + PROV_SYSTEM]             = 0.5f;
      vals[base + PROV_VERIFIED_TOOL]      = 3.0f;
      vals[base + PROV_UNTRUSTED_EXTERNAL] = -10.0f;
      vals[base + PROV_PRIOR_SELF]         = -2.0f;
      vals[base + PROV_CURRENT_SELF]       = 10.0f;
    }
  }
  CHECK_TRUE(write_prov_bias_file(path.c_str(), vals.data(), kL, kH) == PROV_OK, "write mask bias failed");

  ProvBiasState st;
  ProvBiasLoadOptions opts{};
  opts.is_lossless_8085 = false;
  CHECK_TRUE(st.init_from_file(path.c_str(), kL, kH, kSlots, kCtx, opts) == PROV_OK, "init mask bias failed");

  const ProvSpan spans[] = {
      {0, 8, PROV_SYSTEM, {}},
      {8, 8, PROV_UNTRUSTED_EXTERNAL, {}},
      {16, 8, PROV_VERIFIED_TOOL, {}},
      {24, 8, PROV_CURRENT_SELF, {}},
  };
  CHECK_TRUE(st.tag_prefill_spans(0, spans, 4) == PROV_OK, "mask tag spans failed");

  // Pad columns [0..4) and [28..32); also causal mask with q_start_pos=20; also raw -inf at k=10.
  std::vector<uint8_t> h_pad(kK, 0u);
  for (int32_t k = 0; k < 4; ++k) h_pad[k] = 1u;
  for (int32_t k = 28; k < 32; ++k) h_pad[k] = 1u;

  const size_t n_scores = static_cast<size_t>(kH) * kQ * kK;
  std::vector<float> h_in(n_scores, 1.0f);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int32_t h = 0; h < kH; ++h) {
    for (int32_t q = 0; q < kQ; ++q) {
      h_in[(static_cast<size_t>(h) * kQ + q) * kK + 0] = neg_inf;
      h_in[(static_cast<size_t>(h) * kQ + q) * kK + 10] = neg_inf;
      h_in[(static_cast<size_t>(h) * kQ + q) * kK + 31] = neg_inf;
    }
  }

  float* d_scores = nullptr;
  uint8_t* d_pad = nullptr;
  CHECK_CUDA(cudaMalloc(&d_scores, n_scores * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_pad, kK));
  CHECK_CUDA(cudaMemcpy(d_scores, h_in.data(), n_scores * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_pad, h_pad.data(), kK, cudaMemcpyHostToDevice));

  CHECK_TRUE(st.apply_scores(d_scores, 7, 0, kQ, kK, 0, d_pad, /*q_start_pos=*/20, /*apply_causal=*/1) == PROV_OK,
             "apply_scores mask failed");
  std::vector<float> h_out(n_scores);
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_scores, n_scores * sizeof(float), cudaMemcpyDeviceToHost));

  for (int32_t h = 0; h < kH; ++h) {
    for (int32_t q = 0; q < kQ; ++q) {
      for (int32_t k = 0; k < kK; ++k) {
        const size_t idx = (static_cast<size_t>(h) * kQ + q) * kK + k;
        const bool is_pad = h_pad[k] != 0u;
        const bool is_causal_masked = k > 20 + q;
        const bool is_inf = std::isinf(h_in[idx]) && h_in[idx] < 0.0f;
        if (is_inf) {
          CHECK_TRUE(f32_exact_bits(h_out[idx], neg_inf), "-inf masked position leaked");
        } else if (is_pad || is_causal_masked) {
          CHECK_TRUE(f32_exact_bits(h_out[idx], h_in[idx]), "padded/causal position leaked");
        } else {
          const uint8_t tag = static_cast<uint8_t>(
              (k < 8) ? PROV_SYSTEM : (k < 16) ? PROV_UNTRUSTED_EXTERNAL : (k < 24) ? PROV_VERIFIED_TOOL : PROV_CURRENT_SELF);
          const float expected = h_in[idx] + vals[(static_cast<size_t>(7) * kH + h) * kNumProvTags + tag];
          CHECK_TRUE(h_out[idx] == expected, "unmasked position bias mismatch");
        }
      }
    }
  }

  CHECK_CUDA(cudaFree(d_scores));
  CHECK_CUDA(cudaFree(d_pad));
  st.destroy();
  ::unlink(path.c_str());
  std::printf("[PASS] test_masked_padding_zero_leak (pad/causal/-inf leak == 0.0)\n");
}

void test_fail_closed_loader_rejections() {
  constexpr int32_t kL = 52, kH = 32;
  const size_t n = static_cast<size_t>(kL) * kH * kNumProvTags;
  std::vector<float> good(n, 0.5f);
  ProvBiasState st;
  ProvBiasLoadOptions opts{};
  opts.is_lossless_8085 = false;

  const std::string p = make_temp_file_path("bad");

  // 1. Missing file
  CHECK_TRUE(st.init_from_file((p + ".does_not_exist").c_str(), kL, kH, 1, 16, opts) == PROV_ERR_IO,
             "missing file must fail IO");
  CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u, "missing file leaked");

  // 2. Bad magic
  write_raw_bytes(p, build_raw_file("BADMAGIC", kProvFormatVersion, kL, kH, kNumProvTags, 0u, good));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_BAD_MAGIC, "bad magic");
  CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u, "bad magic leaked");

  // 3. Bad version (0 and 3) + version/n_tags cross-mismatch (v1 with 6 tags, v2 with 5 tags)
  write_raw_bytes(p, build_raw_file(kProvMagic, 0u, kL, kH, kNumProvTagsV1, 0u, good));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_BAD_VERSION, "bad version 0");
  write_raw_bytes(p, build_raw_file(kProvMagic, 3u, kL, kH, kNumProvTagsV2, 0u, good));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_BAD_VERSION, "bad version 3");
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersionV1, kL, kH, kNumProvTagsV2, 0u, good));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SHAPE_MISMATCH, "v1 with n_tags=6");
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersionV2, kL, kH, kNumProvTagsV1, 0u,
                                    std::vector<float>(static_cast<size_t>(kL) * kH * kNumProvTagsV1, 0.0f)));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SHAPE_MISMATCH, "v2 with n_tags=5");

  // 4. Non-zero flags
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersionV2, kL, kH, kNumProvTagsV2, 1u, good));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_BAD_FLAGS, "bad flags");

  // 5. Wrong shape (layers, heads, tags)
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersion, 36, kH, kNumProvTags, 0u,
                                    std::vector<float>(36u * kH * kNumProvTags, 0.0f)));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SHAPE_MISMATCH, "wrong layers");
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersion, kL, 16, kNumProvTags, 0u,
                                    std::vector<float>(static_cast<size_t>(kL) * 16u * kNumProvTags, 0.0f)));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SHAPE_MISMATCH, "wrong heads");
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersion, kL, kH, 4, 0u,
                                    std::vector<float>(static_cast<size_t>(kL) * kH * 4u, 0.0f)));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SHAPE_MISMATCH, "wrong tags");

  // 6. Truncated header, truncated payload, trailing extra bytes
  auto raw = build_raw_file(kProvMagic, kProvFormatVersion, kL, kH, kNumProvTags, 0u, good);
  write_raw_bytes(p, std::vector<uint8_t>(raw.begin(), raw.begin() + 12));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SIZE_MISMATCH, "short header");
  write_raw_bytes(p, std::vector<uint8_t>(raw.begin(), raw.end() - 4));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SIZE_MISMATCH, "truncated payload");
  raw.push_back(0xAAu);
  write_raw_bytes(p, raw);
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_SIZE_MISMATCH, "trailing bytes");

  // 7. CRC mismatch
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersion, kL, kH, kNumProvTags, 0u, good, /*corrupt_crc=*/true));
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_CRC_MISMATCH, "crc mismatch");

  // 8. NaN, +Inf, -Inf (with valid CRC!)
  const float bad_vals[] = {
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  for (float bv : bad_vals) {
    auto v = good;
    v[1234] = bv;
    write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersion, kL, kH, kNumProvTags, 0u, v));
    CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, opts) == PROV_ERR_NON_FINITE, "non-finite must fail");
    CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u, "non-finite leaked");
  }

  // 9. Optional range enforce vs clamp
  auto big = good;
  big[0] = 5.0f;
  big[1] = -7.0f;
  write_raw_bytes(p, build_raw_file(kProvMagic, kProvFormatVersion, kL, kH, kNumProvTags, 0u, big));
  ProvBiasLoadOptions enforce_opts = opts;
  enforce_opts.max_abs_bias = 4.0f;
  enforce_opts.enforce_range = true;
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, enforce_opts) == PROV_ERR_OUT_OF_RANGE,
             "enforce_range must reject |v|>4.0");
  CHECK_TRUE(!st.enabled && st.allocated_bytes == 0u, "out-of-range leaked");

  ProvBiasLoadOptions clamp_opts = opts;
  clamp_opts.max_abs_bias = 4.0f;
  clamp_opts.clamp_range = true;
  CHECK_TRUE(st.init_from_file(p.c_str(), kL, kH, 1, 16, clamp_opts) == PROV_OK, "clamp_range load failed");
  float h_clamped[2]{};
  CHECK_CUDA(cudaMemcpy(h_clamped, st.d_bias, sizeof(h_clamped), cudaMemcpyDeviceToHost));
  CHECK_TRUE(h_clamped[0] == 4.0f && h_clamped[1] == -4.0f, "clamp_range values mismatch");
  st.destroy();

  ::unlink(p.c_str());
  std::printf("[PASS] test_fail_closed_loader_rejections (magic/ver/flags/shape/size/crc/NaN/Inf/range)\n");
}

}  // namespace

int main() {
  const std::string valid_path = make_temp_file_path("gate");
  std::vector<float> vals(static_cast<size_t>(kDefaultGlimmerLayers) * kDefaultGlimmerHeadsQ * kNumProvTags, 0.1f);
  CHECK_TRUE(write_prov_bias_file(valid_path.c_str(), vals.data(), kDefaultGlimmerLayers, kDefaultGlimmerHeadsQ) == PROV_OK,
             "setup valid file failed");

  test_disabled_mode_and_8085_gate(valid_path);
  test_zero_bias_exact_parity();
  test_nonzero_v2_prov6_cpu_ref_and_bounds();
  test_nonzero_bias_cpu_ref_and_multislot();
  test_turn_promotion_and_decode_autotag();
  test_masked_padding_zero_leak();
  test_fail_closed_loader_rejections();

  ::unlink(valid_path.c_str());
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaGetLastError());
  std::printf("[ALL PASS] test_prov_bias completed with 0 CUDA errors and 0 leaks.\n");
  return 0;
}
