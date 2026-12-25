// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Unit test for engines/qwen/strata_qwen38_cpu_moe.h
// Validates NVFP4 layout, E2M1/UE4M3 decoding, SwiGLU parity, M=1 and M=8 grouped
// multi-token execution, determinism across thread counts, accumulation semantics,
// and C API wrapper against an exact scalar reference (max_abs_err < 1e-4).

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <vector>

#include "../../engines/qwen/strata_qwen38_cpu_moe.h"

namespace {
std::atomic<bool> g_track_allocs{false};
std::atomic<size_t> g_alloc_count{0};
}  // namespace

void* operator new(size_t sz) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void* p) noexcept {
  std::free(p);
}

void operator delete(void* p, size_t) noexcept {
  std::free(p);
}

namespace {

// Independent bit-for-bit reference matching engines/common/ggml_quant_kernels.cuh
float ref_fp8_e4m3(uint8_t b) {
  const uint32_t s = (b >> 7) & 1u;
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return s ? -v : v;
}

float ref_e2m1(uint8_t nib) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

float ref_dot_nvfp4(const uint8_t* row, int32_t cols, const float* x) {
  const int32_t sc_off = cols >> 1;
  const int32_t s2_off = ((cols >> 1) + (cols >> 4) + 3) & ~3;
  float s2 = 0.0f;
  memcpy(&s2, row + s2_off, sizeof(float));
  const int32_t nb16 = cols >> 4;
  float acc = 0.0f;
  for (int32_t b = 0; b < nb16; ++b) {
    const float bs = ref_fp8_e4m3(row[sc_off + b]);
    const uint8_t* qb = row + (b << 3);
    const float* xv = x + (b << 4);
    float blk = 0.0f;
    for (int j = 0; j < 8; ++j) {
      blk = std::fma(ref_e2m1(qb[j] & 0x0Fu), xv[2 * j], blk);
      blk = std::fma(ref_e2m1(qb[j] >> 4), xv[2 * j + 1], blk);
    }
    acc = std::fma(blk, bs, acc);
  }
  return acc * s2;
}

size_t align256_local(size_t n) {
  return (n + size_t(255)) & ~size_t(255);
}

void ref_dispatch_batch_offsets(const uint8_t* const* expert_ptrs,
                                const float* x_f32,
                                const int32_t* tok_ids,
                                const float* router_weights,
                                int n_jobs, int M, int H, int I,
                                size_t up_off, size_t down_off,
                                size_t rb_gu, size_t rb_dn,
                                float* out_accum) {
  (void)M;
  std::vector<float> act(static_cast<size_t>(I));
  for (int j = 0; j < n_jobs; ++j) {
    const uint8_t* exp = expert_ptrs[j];
    const uint8_t* g_ptr = exp;
    const uint8_t* u_ptr = exp + up_off;
    const uint8_t* d_ptr = exp + down_off;
    const float* xm = x_f32 + static_cast<size_t>(tok_ids[j]) * H;
    for (int r = 0; r < I; ++r) {
      const float gv = ref_dot_nvfp4(g_ptr + static_cast<size_t>(r) * rb_gu, H, xm);
      const float uv = ref_dot_nvfp4(u_ptr + static_cast<size_t>(r) * rb_gu, H, xm);
      const float silu = gv * (1.0f / (1.0f + expf(-gv)));
      act[static_cast<size_t>(r)] = silu * uv;
    }
    const float rw = router_weights[j];
    float* ym = out_accum + static_cast<size_t>(tok_ids[j]) * H;
    for (int h = 0; h < H; ++h) {
      ym[h] += rw * ref_dot_nvfp4(d_ptr + static_cast<size_t>(h) * rb_dn, I, act.data());
    }
  }
}

void ref_dispatch_batch(const uint8_t* const* expert_ptrs,
                        const float* x_f32,
                        const int32_t* tok_ids,
                        const float* router_weights,
                        int n_jobs, int M, int H, int I,
                        size_t rb_gu, size_t rb_dn,
                        float* out_accum) {
  const size_t gate_bytes = strata::q38_cpu_moe::align256(static_cast<size_t>(I) * rb_gu);
  ref_dispatch_batch_offsets(expert_ptrs, x_f32, tok_ids, router_weights,
                             n_jobs, M, H, I, gate_bytes, gate_bytes * 2, rb_gu, rb_dn, out_accum);
}

void fill_random_nvfp4_matrix(uint8_t* base, int rows, int cols, size_t rb, std::mt19937& rng) {
  const int32_t sc_off = cols >> 1;
  const int32_t s2_off = ((cols >> 1) + (cols >> 4) + 3) & ~3;
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> sc_dist(0, 255);
  std::uniform_real_distribution<float> s2_dist(0.01f, 0.08f);
  for (int r = 0; r < rows; ++r) {
    uint8_t* row = base + static_cast<size_t>(r) * rb;
    memset(row, 0, rb);
    for (int i = 0; i < sc_off; ++i) {
      row[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    for (int b = 0; b < (cols >> 4); ++b) {
      // Avoid 0x7F/0xFF too often, though still include them in the test!
      uint8_t sc = static_cast<uint8_t>(sc_dist(rng));
      // Keep finite scale range moderate so FP32 error reflects mantissa, not 1e6 blowup.
      if ((sc & 0x78u) > 0x48u) sc = static_cast<uint8_t>((sc & 0x87u) | 0x40u);
      row[sc_off + b] = sc;
    }
    // Explicitly test NaN-encoded E4M3 -> 0.0f and subnormals!
    if (r == 0) {
      row[sc_off + 0] = 0x7Fu;
      row[sc_off + 1] = 0xFFu;
      row[sc_off + 2] = 0x01u;  // smallest positive subnormal
      row[sc_off + 3] = 0x87u;  // largest negative subnormal
    }
    const float s2 = s2_dist(rng);
    memcpy(row + s2_off, &s2, sizeof(float));
  }
}

void fill_random_expert(uint8_t* buf, int H, int I, size_t rb_gu, size_t rb_dn, std::mt19937& rng) {
  const size_t gate_bytes = align256_local(static_cast<size_t>(I) * rb_gu);
  const size_t down_off = gate_bytes * 2;
  fill_random_nvfp4_matrix(buf, I, H, rb_gu, rng);
  fill_random_nvfp4_matrix(buf + gate_bytes, I, H, rb_gu, rng);
  fill_random_nvfp4_matrix(buf + down_off, H, I, rb_dn, rng);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

float max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float denom = std::max(1.0f, std::fabs(b[i]));
    const float d = std::fabs(a[i] - b[i]) / denom;
    if (d > m) m = d;
  }
  return m;
}

}  // namespace

int main() {
  using namespace strata::q38_cpu_moe;

  printf("q38_cpu_moe test: isa=%s, default_threads=%d\n",
         active_simd_isa(), global_cpu_moe_pool().num_threads());

  // 1. Verify exact E4M3 LUT parity across all 256 values (including NaN->0 and subnormals).
  for (int i = 0; i < 256; ++i) {
    const uint8_t b = static_cast<uint8_t>(i);
    const float got = fp8_e4m3_to_fp32(b);
    const float ref = ref_fp8_e4m3(b);
    const float got_h = kE4M3Luts.half[b];
    if (memcmp(&got, &ref, sizeof(float)) != 0 || got_h != ref * 0.5f) {
      fprintf(stderr, "FAIL: E4M3 mismatch at b=0x%02x got=%g ref=%g half=%g\n",
              b, got, ref, got_h);
      return 1;
    }
  }
  // Verify E2M1 x2 int8 table matches exact 2x E2M1 float LUT.
  for (int i = 0; i < 16; ++i) {
    if (static_cast<float>(kE2M1x2I8[i]) * 0.5f != ref_e2m1(static_cast<uint8_t>(i))) {
      fprintf(stderr, "FAIL: E2M1x2 mismatch at nib=%d\n", i);
      return 1;
    }
  }
  printf("[PASS] E4M3 (256/256 bit-exact) + E2M1 (16/16 exact)\n");

  // 2. Verify exact Qwen3.8-Flash-Next geometry constants.
  constexpr int H = kQ38Hidden;   // 2560
  constexpr int I = kQ38Inter;    // 640
  constexpr size_t rb_gu = kQ38RbGu;  // 1456
  constexpr size_t rb_dn = kQ38RbDn;  // 368
  if (rb_gu != 1456 || rb_dn != 368 || kQ38ExpertStride != 2805760) {
    fprintf(stderr, "FAIL: geometry mismatch rb_gu=%zu rb_dn=%zu stride=%zu\n",
            rb_gu, rb_dn, kQ38ExpertStride);
    return 1;
  }
  printf("[PASS] geometry H=%d I=%d rb_gu=%zu rb_dn=%zu expert_bytes=%zu (%.3f MiB)\n",
         H, I, rb_gu, rb_dn, kQ38ExpertStride,
         static_cast<double>(kQ38ExpertStride) / (1024.0 * 1024.0));

  std::mt19937 rng(0x5138C90E);
  std::uniform_real_distribution<float> x_dist(-0.2f, 0.2f);
  std::uniform_real_distribution<float> w_dist(0.05f, 0.35f);
  std::uniform_real_distribution<float> init_dist(-0.1f, 0.1f);

  // Allocate 6 random Qwen3.8-sized experts (~16.06 MiB total).
  constexpr int kNumExperts = 6;
  std::vector<std::vector<uint8_t>> experts(kNumExperts);
  for (int e = 0; e < kNumExperts; ++e) {
    experts[e].resize(kQ38ExpertStride);
    fill_random_expert(experts[e].data(), H, I, rb_gu, rb_dn, rng);
  }

  // 3. Test M=1 (single token, 4 distinct experts, non-zero initial out_accum).
  {
    constexpr int M = 1;
    constexpr int n_jobs = 4;
    std::vector<float> x(M * H);
    for (float& v : x) v = x_dist(rng);
    const uint8_t* ptrs[n_jobs] = {
        experts[0].data(), experts[2].data(), experts[3].data(), experts[5].data(),
    };
    const int32_t tok_ids[n_jobs] = {0, 0, 0, 0};
    const float rweights[n_jobs] = {w_dist(rng), w_dist(rng), w_dist(rng), w_dist(rng)};

    std::vector<float> y_init(M * H);
    for (float& v : y_init) v = init_dist(rng);
    std::vector<float> y_ref = y_init;
    std::vector<float> y_capi = y_init;
    std::vector<float> y_1t = y_init;

    ref_dispatch_batch(ptrs, x.data(), tok_ids, rweights, n_jobs, M, H, I, rb_gu, rb_dn, y_ref.data());

    const auto t0 = std::chrono::steady_clock::now();
    const int rc = q38_cpu_moe_dispatch_batch(
        ptrs, x.data(), tok_ids, rweights, n_jobs, M, H, I, rb_gu, rb_dn, y_capi.data());
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CpuMoePool pool1(1);
    const int rc1 = pool1.dispatch_batch(
        ptrs, x.data(), tok_ids, rweights, n_jobs, M, H, I, rb_gu, rb_dn, y_1t.data());

    const float err = max_abs_diff(y_capi, y_ref);
    const float rel = max_rel_diff(y_capi, y_ref);
    const float det = max_abs_diff(y_capi, y_1t);
    printf("[M=1, n_jobs=%d] rc=%d max_abs=%.3e max_rel=%.3e det_1t=%.3e time=%.2f ms\n",
           n_jobs, rc, err, rel, det, ms);
    if (rc != 0 || rc1 != 0 || err >= 1e-4f || det != 0.0f) {
      fprintf(stderr, "FAIL: M=1 parity/determinism failed!\n");
      return 1;
    }
  }

  // 4. Test M=8 grouped verify wave (DFlash-2 K=7): 24 jobs reusing 6 experts (avg G=4, max G=8!).
  {
    constexpr int M = 8;
    std::vector<float> x(M * H);
    for (float& v : x) v = x_dist(rng);

    std::vector<const uint8_t*> ptrs;
    std::vector<int32_t> tok_ids;
    std::vector<float> rweights;
    // Expert 0 hit by all 8 tokens (G=8), plus mixed sharing across experts 1..5.
    for (int m = 0; m < M; ++m) {
      ptrs.push_back(experts[0].data());
      tok_ids.push_back(m);
      rweights.push_back(w_dist(rng));
    }
    for (int m = 0; m < M; ++m) {
      ptrs.push_back(experts[1 + (m % 3)].data());
      tok_ids.push_back(m);
      rweights.push_back(w_dist(rng));
    }
    for (int m = 0; m < M; ++m) {
      ptrs.push_back(experts[4 + (m & 1)].data());
      tok_ids.push_back(m);
      rweights.push_back(w_dist(rng));
    }
    const int n_jobs = static_cast<int>(ptrs.size());

    std::vector<float> y_init(M * H);
    for (float& v : y_init) v = init_dist(rng);
    std::vector<float> y_ref = y_init;
    std::vector<float> y_capi = y_init;
    std::vector<float> y_4t = y_init;

    ref_dispatch_batch(ptrs.data(), x.data(), tok_ids.data(), rweights.data(),
                       n_jobs, M, H, I, rb_gu, rb_dn, y_ref.data());

    const auto t0 = std::chrono::steady_clock::now();
    const int rc = q38_cpu_moe_dispatch_batch(
        ptrs.data(), x.data(), tok_ids.data(), rweights.data(),
        n_jobs, M, H, I, rb_gu, rb_dn, y_capi.data());
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CpuMoePool pool4(4);
    const int rc4 = pool4.dispatch_batch(
        ptrs.data(), x.data(), tok_ids.data(), rweights.data(),
        n_jobs, M, H, I, rb_gu, rb_dn, y_4t.data());

    const float err = max_abs_diff(y_capi, y_ref);
    const float rel = max_rel_diff(y_capi, y_ref);
    const float det = max_abs_diff(y_capi, y_4t);
    printf("[M=8, n_jobs=%d, unique_exp=%d] rc=%d max_abs=%.3e max_rel=%.3e det_4t=%.3e time=%.2f ms\n",
           n_jobs, kNumExperts, rc, err, rel, det, ms);
    if (rc != 0 || rc4 != 0 || err >= 2e-4f || det != 0.0f) {
      fprintf(stderr, "FAIL: M=8 parity/determinism failed!\n");
      return 1;
    }
  }

  // 5. Tail-block test (cols not multiple of 64: H=80, I=48 => nb16=5, nb16=3).
  {
    constexpr int Ht = 80, It = 48, M = 3, n_jobs = 5;
    const size_t rbt_gu = static_cast<size_t>(nvfp4_row_bytes(Ht));
    const size_t rbt_dn = static_cast<size_t>(nvfp4_row_bytes(It));
    const size_t stride_t = align256_local(It * rbt_gu) * 2 + align256_local(Ht * rbt_dn);
    std::vector<uint8_t> e0(stride_t), e1(stride_t);
    fill_random_expert(e0.data(), Ht, It, rbt_gu, rbt_dn, rng);
    fill_random_expert(e1.data(), Ht, It, rbt_gu, rbt_dn, rng);
    std::vector<float> x(M * Ht);
    for (float& v : x) v = x_dist(rng);
    const uint8_t* ptrs[n_jobs] = {e0.data(), e1.data(), e0.data(), e0.data(), e1.data()};
    const int32_t tok_ids[n_jobs] = {0, 1, 2, 1, 0};
    const float rweights[n_jobs] = {0.2f, 0.3f, 0.4f, 0.1f, 0.5f};
    std::vector<float> y_ref(M * Ht, 0.0f), y_got(M * Ht, 0.0f);
    ref_dispatch_batch(ptrs, x.data(), tok_ids, rweights, n_jobs, M, Ht, It, rbt_gu, rbt_dn, y_ref.data());
    const int rc = q38_cpu_moe_dispatch_batch(
        ptrs, x.data(), tok_ids, rweights, n_jobs, M, Ht, It, rbt_gu, rbt_dn, y_got.data());
    const float err = max_abs_diff(y_got, y_ref);
    printf("[Tail H=80 I=48, M=3, n_jobs=5] rc=%d max_abs=%.3e\n", rc, err);
    if (rc != 0 || err >= 1e-4f) {
      fprintf(stderr, "FAIL: tail-block test failed!\n");
      return 1;
    }
  }

  // 6. Test neutr_cpu_moe::CpuMoePool adapter: lazy init, custom/asymmetric/swapped up_off & down_off,
  //    overlap rejection, M=16 DFlash-2 verify (n_jobs=160 > 128 hash path, max G=16), determinism,
  //    and zero heap allocations in the hot loop.
  {
    neutr_cpu_moe::CpuMoePool lazy_pool;
    if (lazy_pool.initialized()) {
      fprintf(stderr, "FAIL: default-constructed neutr_cpu_moe::CpuMoePool should be lazy!\n");
      return 1;
    }

    // 6a. Asymmetric padded & swapped offsets: gate @ 0, down @ up_pad1, up @ down_pad2
    constexpr int Ht = 80, It = 48, M = 3, n_jobs = 5;
    const size_t rbt_gu = static_cast<size_t>(nvfp4_row_bytes(Ht));
    const size_t rbt_dn = static_cast<size_t>(nvfp4_row_bytes(It));
    const size_t gate_raw = static_cast<size_t>(It) * rbt_gu;
    const size_t dn_raw = static_cast<size_t>(Ht) * rbt_dn;
    const size_t custom_down_off = align256_local(gate_raw) + 512;
    const size_t custom_up_off = custom_down_off + align256_local(dn_raw) + 768;
    const size_t custom_stride = custom_up_off + align256_local(gate_raw);

    std::vector<uint8_t> e0(custom_stride, 0xA5), e1(custom_stride, 0x5A);
    fill_random_nvfp4_matrix(e0.data(), It, Ht, rbt_gu, rng);
    fill_random_nvfp4_matrix(e0.data() + custom_up_off, It, Ht, rbt_gu, rng);
    fill_random_nvfp4_matrix(e0.data() + custom_down_off, Ht, It, rbt_dn, rng);
    fill_random_nvfp4_matrix(e1.data(), It, Ht, rbt_gu, rng);
    fill_random_nvfp4_matrix(e1.data() + custom_up_off, It, Ht, rbt_gu, rng);
    fill_random_nvfp4_matrix(e1.data() + custom_down_off, Ht, It, rbt_dn, rng);

    std::vector<float> x(M * Ht);
    for (float& v : x) v = x_dist(rng);
    const uint8_t* ptrs[n_jobs] = {e0.data(), e1.data(), e0.data(), e0.data(), e1.data()};
    const int32_t tok_ids[n_jobs] = {0, 1, 2, 1, 0};
    const float rweights[n_jobs] = {0.2f, 0.3f, 0.4f, 0.1f, 0.5f};
    std::vector<neutr_cpu_moe::CpuMoeJob> jobs(n_jobs);
    for (int j = 0; j < n_jobs; ++j) {
      jobs[static_cast<size_t>(j)] = neutr_cpu_moe::CpuMoeJob{ptrs[j], j & 1, tok_ids[j], rweights[j]};
    }

    std::vector<float> y_ref(M * Ht, 0.0f), y_got(M * Ht, 0.0f), y_1t(M * Ht, 0.0f);
    ref_dispatch_batch_offsets(ptrs, x.data(), tok_ids, rweights, n_jobs, M, Ht, It,
                               custom_up_off, custom_down_off, rbt_gu, rbt_dn, y_ref.data());
    const int rc = lazy_pool.dispatch(jobs.data(), n_jobs, x.data(), M, Ht, It,
                                      custom_up_off, custom_down_off, rbt_gu, rbt_dn, y_got.data());
    if (!lazy_pool.initialized()) {
      fprintf(stderr, "FAIL: lazy_pool should be initialized after dispatch!\n");
      return 1;
    }
    neutr_cpu_moe::CpuMoePool adapter_1t(1);
    const int rc1 = adapter_1t.dispatch(jobs.data(), n_jobs, x.data(), M, Ht, It,
                                        custom_up_off, custom_down_off, rbt_gu, rbt_dn, y_1t.data());
    const int rc_overlap = adapter_1t.dispatch(jobs.data(), n_jobs, x.data(), M, Ht, It,
                                               gate_raw - 16, custom_down_off, rbt_gu, rbt_dn, y_1t.data());
    const float err = max_abs_diff(y_got, y_ref);
    const float det = max_abs_diff(y_got, y_1t);
    printf("[Adapter custom/swapped off] rc=%d rc1=%d rc_overlap=%d max_abs=%.3e det_1t=%.3e\n",
           rc, rc1, rc_overlap, err, det);
    if (rc != 0 || rc1 != 0 || rc_overlap != -8 || err >= 1e-4f || det != 0.0f) {
      fprintf(stderr, "FAIL: adapter custom/swapped offset test failed!\n");
      return 1;
    }

    // 6b. M=16 DFlash-2 wave with n_jobs=160 (>128 hash-table path) & zero-heap-alloc hot loop check.
    constexpr int M16 = 16;
    constexpr int K16 = 10;
    constexpr int n_jobs16 = M16 * K16;  // 160
    const size_t std_up_off = align256_local(static_cast<size_t>(It) * rbt_gu);
    const size_t std_dn_off = std_up_off * 2;
    std::vector<std::vector<uint8_t>> pool_exps(12);
    for (auto& ex : pool_exps) {
      ex.resize(std_dn_off + align256_local(static_cast<size_t>(Ht) * rbt_dn));
      fill_random_expert(ex.data(), Ht, It, rbt_gu, rbt_dn, rng);
    }
    std::vector<float> x16(M16 * Ht);
    for (float& v : x16) v = x_dist(rng);
    std::vector<const uint8_t*> p16(n_jobs16);
    std::vector<int32_t> t16(n_jobs16);
    std::vector<float> w16(n_jobs16);
    std::vector<neutr_cpu_moe::CpuMoeJob> j16(n_jobs16);
    for (int m = 0; m < M16; ++m) {
      for (int k = 0; k < K16; ++k) {
        const int idx = m * K16 + k;
        const int eid = (k == 0) ? 0 : ((m + k) % 12);  // expert 0 hit by ALL 16 tokens!
        p16[static_cast<size_t>(idx)] = pool_exps[static_cast<size_t>(eid)].data();
        t16[static_cast<size_t>(idx)] = m;
        w16[static_cast<size_t>(idx)] = w_dist(rng);
        j16[static_cast<size_t>(idx)] = neutr_cpu_moe::CpuMoeJob{
            p16[static_cast<size_t>(idx)], eid, m, w16[static_cast<size_t>(idx)]};
      }
    }
    std::vector<float> y16_ref(M16 * Ht, 0.0f), y16_mt(M16 * Ht, 0.0f), y16_1t(M16 * Ht, 0.0f);
    ref_dispatch_batch_offsets(p16.data(), x16.data(), t16.data(), w16.data(),
                               n_jobs16, M16, Ht, It, std_up_off, std_dn_off, rbt_gu, rbt_dn, y16_ref.data());
    neutr_cpu_moe::CpuMoePool adapter_4t(4);
    // Warmup call allocates persistent scratch once.
    const int rcw = adapter_4t.dispatch(j16.data(), n_jobs16, x16.data(), M16, Ht, It,
                                        std_up_off, std_dn_off, rbt_gu, rbt_dn, y16_mt.data());
    // Measured steady-state call must do ZERO heap allocations.
    std::fill(y16_mt.begin(), y16_mt.end(), 0.0f);
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int rcm = adapter_4t.dispatch(j16.data(), n_jobs16, x16.data(), M16, Ht, It,
                                        std_up_off, std_dn_off, rbt_gu, rbt_dn, y16_mt.data());
    g_track_allocs.store(false, std::memory_order_relaxed);
    const size_t hot_allocs = g_alloc_count.load(std::memory_order_relaxed);

    const int rc16_1t = adapter_1t.dispatch(j16.data(), n_jobs16, x16.data(), M16, Ht, It,
                                            std_up_off, std_dn_off, rbt_gu, rbt_dn, y16_1t.data());
    const float err16 = max_abs_diff(y16_mt, y16_ref);
    const float det16 = max_abs_diff(y16_mt, y16_1t);
    printf("[Adapter M=16 n_jobs=160 hash+zero-alloc] rc=%d/%d/%d max_abs=%.3e det_1t=%.3e hot_allocs=%zu\n",
           rcw, rcm, rc16_1t, err16, det16, hot_allocs);
    if (rcw != 0 || rcm != 0 || rc16_1t != 0 || err16 >= 1e-4f || det16 != 0.0f || hot_allocs != 0) {
      fprintf(stderr, "FAIL: adapter M=16 hash/zero-alloc test failed!\n");
      return 1;
    }

    // 6c. Verify BF16 overload also does zero steady-state allocations.
    std::vector<uint16_t> x_bf16(M16 * Ht, 0x3C00u);
    std::vector<float> y_bf16(M16 * Ht, 0.0f);
    CpuMoePool pool_bf16(2);
    const int rcb1 = pool_bf16.dispatch_batch_bf16(p16.data(), x_bf16.data(), t16.data(), w16.data(),
                                                   n_jobs16, M16, Ht, It, rbt_gu, rbt_dn, y_bf16.data());
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int rcb2 = pool_bf16.dispatch_batch_bf16(p16.data(), x_bf16.data(), t16.data(), w16.data(),
                                                   n_jobs16, M16, Ht, It, rbt_gu, rbt_dn, y_bf16.data());
    g_track_allocs.store(false, std::memory_order_relaxed);
    const size_t bf16_allocs = g_alloc_count.load(std::memory_order_relaxed);
    printf("[BF16 overload zero-alloc] rc=%d/%d hot_allocs=%zu\n", rcb1, rcb2, bf16_allocs);
    if (rcb1 != 0 || rcb2 != 0 || bf16_allocs != 0) {
      fprintf(stderr, "FAIL: BF16 zero-alloc test failed!\n");
      return 1;
    }
  }

  printf("ALL TESTS PASSED\n");
  return 0;
}
