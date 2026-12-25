// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Zero-dependency, self-contained, multi-threaded CPU NVFP4 MoE Expert Compute Engine
// for Qwen3.8-Flash-Next (177B, H=2560, I=640).
//
// Matches engines/common/ggml_quant_kernels.cuh (GGML_NVFP4 = 40) bit-for-bit:
//   - Row layout (cols % 16 == 0):
//       qs[cols/2]            @ offset 0                     (low nib = 2*j, high nib = 2*j+1)
//       sc_e4m3[cols/16]      @ offset cols/2                (FP8 E4M3, 0x7F/0xFF -> 0.0f)
//       pad to 4B
//       s2_f32                @ offset ((cols/2+cols/16+3)&~3)
//       pad row_bytes to 16B
//     Qwen3.8-Flash-Next:
//       H=2560 -> scale_off=1280, s2_off=1440, rb_gu=1456
//       I=640  -> scale_off=320,  s2_off=360,  rb_dn=368
//   - Packed expert layout (matches strata_qwen38_flash.cu ExpertCache / d_bypass_pool):
//       gate @ 0                                        (I * rb_gu, aligned to 256B = 931840 B)
//       up   @ align256(I * rb_gu)                      (I * rb_gu, aligned to 256B = 931840 B)
//       down @ align256(I * rb_gu) + align256(I * rb_gu)(H * rb_dn, aligned to 256B = 942080 B)
//       Total = 2,805,760 B (~2.676 MiB/expert)
//   - Activation: exact SiLU(gate) * up in FP32, matching eval_silu(is_neutr=0) / ref_silu.
//   - Multi-token grouping: jobs sharing expert_ptr are grouped so each expert is read ONCE
//     per verify wave (e.g., DFlash-2 K=7 / M=8).
//   - Determinism: per-job down output buffers are summed into out_accum[m * H] in ascending
//     job index order with single-thread ownership per (m, h) -> 0 races, bit-deterministic.
//   - SIMD paths: AVX-512 (F+BW), AVX2 (+FMA when available), portable scalar fallback (ARM64/macOS).

#ifndef STRATA_QWEN38_CPU_MOE_H_
#define STRATA_QWEN38_CPU_MOE_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define Q38_CPU_MOE_X86 1
#if !defined(__CUDA_ARCH__)
#include <immintrin.h>
#endif
#else
#define Q38_CPU_MOE_X86 0
#endif

// Runtime CPUID multi-versioning on x86 GCC/Clang when AVX-512 isn't guaranteed at compile time.
// Lets a single portable binary run AVX-512+FMA on EPYC Zen4/Zen5, AVX2+FMA on Zen1-3,
// and scalar on older CPUs / ARM64 without -march=native SIGILL risk.
#if Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__) && \
    (defined(__GNUC__) || defined(__clang__)) && \
    !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__FMA__))
#define Q38_CPU_MOE_RUNTIME_DISPATCH 1
#define Q38_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,fma")))
#define Q38_TARGET_AVX2 __attribute__((target("avx2,fma")))
#else
#define Q38_CPU_MOE_RUNTIME_DISPATCH 0
#define Q38_TARGET_AVX512
#define Q38_TARGET_AVX2
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <set>
#include <utility>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace strata {
namespace q38_cpu_moe {

// Exact layout helpers matching engines/common/ggml_quant_kernels.cuh
inline constexpr int32_t nvfp4_scale_off(int32_t cols) { return cols >> 1; }
inline constexpr int32_t nvfp4_s2_off(int32_t cols) {
  return ((cols >> 1) + (cols >> 4) + 3) & ~3;
}
inline constexpr int32_t nvfp4_row_bytes(int32_t cols) {
  return (nvfp4_s2_off(cols) + 4 + 15) & ~15;
}
inline constexpr size_t align256(size_t n) {
  return (n + size_t(255)) & ~size_t(255);
}

// Qwen3.8-Flash-Next default expert geometry constants
inline constexpr int32_t kQ38Hidden = 2560;
inline constexpr int32_t kQ38Inter = 640;
inline constexpr size_t kQ38RbGu = static_cast<size_t>(nvfp4_row_bytes(kQ38Hidden));  // 1456
inline constexpr size_t kQ38RbDn = static_cast<size_t>(nvfp4_row_bytes(kQ38Inter));   // 368
inline constexpr size_t kQ38GateBytes = align256(static_cast<size_t>(kQ38Inter) * kQ38RbGu);
inline constexpr size_t kQ38UpBytes = align256(static_cast<size_t>(kQ38Inter) * kQ38RbGu);
inline constexpr size_t kQ38DownBytes = align256(static_cast<size_t>(kQ38Hidden) * kQ38RbDn);
inline constexpr size_t kQ38ExpertStride = kQ38GateBytes + kQ38UpBytes + kQ38DownBytes;  // 2805760

static_assert(kQ38RbGu == 1456, "Qwen3.8 gate/up row_bytes must be 1456");
static_assert(kQ38RbDn == 368, "Qwen3.8 down row_bytes must be 368");
static_assert(kQ38GateBytes == 931840, "Qwen3.8 gate bytes must be 931840");
static_assert(kQ38DownBytes == 942080, "Qwen3.8 down bytes must be 942080");
static_assert(kQ38ExpertStride == 2805760, "Qwen3.8 expert stride must be 2805760");

inline constexpr float kPow2Table[17] = {
    1.0f / 1024.0f,  // -10 (used for E4M3 subnormal * 0.5)
    1.0f / 512.0f,   // -9  (E4M3 subnormal base)
    1.0f / 256.0f,   // -8
    1.0f / 128.0f,   // -7
    1.0f / 64.0f,    // -6
    1.0f / 32.0f,    // -5
    1.0f / 16.0f,    // -4
    1.0f / 8.0f,     // -3
    1.0f / 4.0f,     // -2
    1.0f / 2.0f,     // -1
    1.0f,            //  0
    2.0f,            //  1
    4.0f,            //  2
    8.0f,            //  3
    16.0f,           //  4
    32.0f,           //  5
    64.0f,           //  6
};

inline constexpr float fp8_e4m3_to_fp32_constexpr(uint8_t b) {
  const uint32_t s = (b >> 7) & 1u;
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  // Normal: (1 + m/8) * 2^(e-7) with e in [1..15] -> exp in [-6..8]
  // Subnormal: m * 2^-9
  float v = 0.0f;
  if (e == 0) {
    v = static_cast<float>(m) * kPow2Table[1];
  } else {
    const int exp = e - 7;
    const float mant = 1.0f + static_cast<float>(m) * 0.125f;
    if (exp <= 6) {
      v = mant * kPow2Table[exp + 10];
    } else {
      v = mant * (exp == 7 ? 128.0f : 256.0f);
    }
  }
  return s ? -v : v;
}

struct E4M3Luts {
  float full[256];
  float half[256];
  constexpr E4M3Luts() : full{}, half{} {
    for (int i = 0; i < 256; ++i) {
      const float v = fp8_e4m3_to_fp32_constexpr(static_cast<uint8_t>(i));
      full[i] = v;
      half[i] = v * 0.5f;  // exact for all 256 E4M3 values in FP32 (min subnormal 2^-10)
    }
  }
};

inline constexpr E4M3Luts kE4M3Luts{};

inline constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// 2x E2M1 fits exactly in int8_t: {-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12}
inline constexpr int8_t kE2M1x2I8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline float fp8_e4m3_to_fp32(uint8_t b) { return kE4M3Luts.full[b]; }
inline float e2m1_nibble_to_fp32(uint8_t nib) { return kE2M1Lut[nib & 0x0Fu]; }

inline float bf16_bits_to_fp32(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  memcpy(&f, &u, sizeof(float));
  return f;
}

inline float ref_silu_f32(float x) {
  // Matches engines/common/neutr_splines.cuh ref_silu(x) = x * (1 / (1 + expf(-x)))
  return x * (1.0f / (1.0f + expf(-x)));
}

inline void cpu_pause() {
#if Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__)
  _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

inline std::vector<int> discover_physical_cpus() {
  std::vector<int> cpus;
#if defined(__linux__)
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  std::set<std::pair<int, int>> seen_cores;
  for (unsigned c = 0; c < hw * 2u && cpus.size() < hw; ++c) {
    char p_pkg[128], p_core[128];
    snprintf(p_pkg, sizeof(p_pkg),
             "/sys/devices/system/cpu/cpu%u/topology/physical_package_id", c);
    snprintf(p_core, sizeof(p_core),
             "/sys/devices/system/cpu/cpu%u/topology/core_id", c);
    FILE* fp = fopen(p_pkg, "r");
    FILE* fc = fopen(p_core, "r");
    if (fp && fc) {
      int pkg = -1, core = -1;
      const int rp = fscanf(fp, "%d", &pkg);
      const int rc = fscanf(fc, "%d", &core);
      fclose(fp);
      fclose(fc);
      if (rp == 1 && rc == 1 && seen_cores.emplace(pkg, core).second) {
        cpus.push_back(static_cast<int>(c));
      }
    } else {
      if (fp) fclose(fp);
      if (fc) fclose(fc);
    }
  }
  if (cpus.empty()) {
    const int fallback = static_cast<int>(hw > 2u ? (hw / 2u) : hw);
    for (int i = 0; i < fallback; ++i) cpus.push_back(i);
  }
#elif defined(__APPLE__)
  int phys = 0;
  size_t sz = sizeof(phys);
  if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
    for (int i = 0; i < phys; ++i) cpus.push_back(i);
  } else {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const int fallback = static_cast<int>(hw > 2u ? (hw / 2u) : hw);
    for (int i = 0; i < fallback; ++i) cpus.push_back(i);
  }
#else
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int fallback = static_cast<int>(hw > 2u ? (hw / 2u) : hw);
  for (int i = 0; i < fallback; ++i) cpus.push_back(i);
#endif
  return cpus;
}

inline int resolve_num_threads(int requested) {
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  if (requested > 0) return std::min(hw, requested);
  if (const char* env = std::getenv("NEUTR_CPU_MOE_THREADS")) {
    const int parsed = std::atoi(env);
    if (parsed > 0) return std::min(hw, parsed);
  }
  const auto phys = discover_physical_cpus();
  return std::max(1, std::min(hw, static_cast<int>(phys.size())));
}

inline bool should_pin_threads() {
  if (const char* env = std::getenv("NEUTR_CPU_MOE_PIN")) {
    if (env[0] == '0' && env[1] == '\0') return false;
  }
  return true;
}

inline void pin_current_thread_to_cpu(int cpu_id) {
#if defined(__linux__)
  if (cpu_id < 0) return;
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  CPU_SET(cpu_id, &cpuset);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
  (void)cpu_id;
#endif
}

// =============================================================================
// Split-even/odd NVFP4 dot product kernels for a group of G tokens sharing 1 row
//   Each row weight byte qb[j] encodes element 2*j (low nibble) and 2*j+1 (high nibble).
//   Pre-splitting x into x_even[k/2] and x_odd[k/2] avoids all byte interleaving in SIMD!
// =============================================================================

inline float dot_nvfp4_row_scalar(const uint8_t* row, int32_t cols, const float* x) {
  const uint8_t* sc = row + nvfp4_scale_off(cols);
  float s2 = 0.0f;
  memcpy(&s2, row + nvfp4_s2_off(cols), sizeof(float));
  const int32_t nb16 = cols >> 4;
  float acc = 0.0f;
  for (int32_t b = 0; b < nb16; ++b) {
    const float bs = kE4M3Luts.full[sc[b]];
    const uint8_t* qb = row + (b << 3);
    const float* xv = x + (b << 4);
    float blk = 0.0f;
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = qb[j];
      blk = std::fma(kE2M1Lut[byte & 0x0Fu], xv[2 * j], blk);
      blk = std::fma(kE2M1Lut[byte >> 4], xv[2 * j + 1], blk);
    }
    acc = std::fma(blk, bs, acc);
  }
  return acc * s2;
}

inline void dot_nvfp4_row_group_scalar(
    const uint8_t* row, int32_t cols, int G,
    const float* const* x_even, const float* const* x_odd, float* out) {
  const uint8_t* sc = row + nvfp4_scale_off(cols);
  float s2 = 0.0f;
  memcpy(&s2, row + nvfp4_s2_off(cols), sizeof(float));
  const int32_t nb16 = cols >> 4;
  for (int g = 0; g < G; ++g) out[g] = 0.0f;
  for (int32_t b = 0; b < nb16; ++b) {
    const float bs = kE4M3Luts.full[sc[b]];
    const uint8_t* qb = row + (b << 3);
    float we[8], wo[8];
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = qb[j];
      we[j] = kE2M1Lut[byte & 0x0Fu] * bs;
      wo[j] = kE2M1Lut[byte >> 4] * bs;
    }
    const int32_t h_off = b << 3;
    for (int g = 0; g < G; ++g) {
      const float* xe = x_even[g] + h_off;
      const float* xo = x_odd[g] + h_off;
      float acc = out[g];
      for (int j = 0; j < 8; ++j) {
        acc = std::fma(we[j], xe[j], acc);
        acc = std::fma(wo[j], xo[j], acc);
      }
      out[g] = acc;
    }
  }
  for (int g = 0; g < G; ++g) out[g] *= s2;
}

#if Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__) && \
    ((defined(__AVX512F__) && defined(__AVX512BW__) && defined(__FMA__)) || Q38_CPU_MOE_RUNTIME_DISPATCH)
// Pure AVX-512F helper (avoids AVX-512DQ requirement of _mm512_insertf32x8).
Q38_TARGET_AVX512 inline __m512 q38_insert_f32x8(__m512 lo, __m256 hi) {
  return _mm512_castpd_ps(
      _mm512_insertf64x4(_mm512_castps_pd(lo), _mm256_castps_pd(hi), 1));
}

template <int GT>
Q38_TARGET_AVX512 inline void dot_nvfp4_row_group_avx512_tile(
    const uint8_t* row, int32_t cols, int G,
    const float* const* x_even, const float* const* x_odd, float* out) {
  const uint8_t* sc = row + (cols >> 1);
  float s2 = 0.0f;
  memcpy(&s2, row + (((cols >> 1) + (cols >> 4) + 3) & ~3), sizeof(float));
  const int32_t nb16 = cols >> 4;

  const __m128i lut128 = _mm_setr_epi8(
      0, 1, 2, 3, 4, 6, 8, 12,
      0, -1, -2, -3, -4, -6, -8, -12);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
  const __m128i mask0f_128 = _mm_set1_epi8(0x0F);

  __m512 acc[GT];
  for (int g = 0; g < GT; ++g) acc[g] = _mm512_setzero_ps();

  int32_t b = 0;
  // Main loop: 4 blocks (32 weight bytes = 64 weights = 32 even + 32 odd) per iteration.
  for (; b + 4 <= nb16; b += 4) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + (b << 3)));
    const __m256i lo_nib = _mm256_and_si256(raw, mask0f_256);
    const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f_256);
    const __m256i we_i8 = _mm256_shuffle_epi8(lut256, lo_nib);
    const __m256i wo_i8 = _mm256_shuffle_epi8(lut256, hi_nib);

    // Blocks (b, b+1): 16 even weights + 16 odd weights, scaled by (0.5 * E4M3).
    const __m512 sv01 = q38_insert_f32x8(
        _mm512_castps256_ps512(_mm256_set1_ps(kE4M3Luts.half[sc[b + 0]])),
        _mm256_set1_ps(kE4M3Luts.half[sc[b + 1]]));
    const __m512 we01 = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(we_i8))), sv01);
    const __m512 wo01 = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(wo_i8))), sv01);

    // Blocks (b+2, b+3): 16 even weights + 16 odd weights.
    const __m512 sv23 = q38_insert_f32x8(
        _mm512_castps256_ps512(_mm256_set1_ps(kE4M3Luts.half[sc[b + 2]])),
        _mm256_set1_ps(kE4M3Luts.half[sc[b + 3]]));
    const __m512 we23 = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(we_i8, 1))), sv23);
    const __m512 wo23 = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(wo_i8, 1))), sv23);

    const int32_t h_off = b << 3;
    for (int g = 0; g < GT; ++g) {
      if (g < G) {
        const float* xe = x_even[g] + h_off;
        const float* xo = x_odd[g] + h_off;
        __m512 a = acc[g];
        a = _mm512_fmadd_ps(we01, _mm512_loadu_ps(xe), a);
        a = _mm512_fmadd_ps(wo01, _mm512_loadu_ps(xo), a);
        a = _mm512_fmadd_ps(we23, _mm512_loadu_ps(xe + 16), a);
        a = _mm512_fmadd_ps(wo23, _mm512_loadu_ps(xo + 16), a);
        acc[g] = a;
      }
    }
  }

  // Tail loop: 1 block (8 weight bytes = 16 weights = 8 even + 8 odd) per iteration.
  if (b < nb16) {
    __m256 acc256[GT];
    for (int g = 0; g < GT; ++g) acc256[g] = _mm256_setzero_ps();
    for (; b < nb16; ++b) {
      const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + (b << 3)));
      const __m128i lo_nib = _mm_and_si128(raw8, mask0f_128);
      const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask0f_128);
      const __m128i we_i8 = _mm_shuffle_epi8(lut128, lo_nib);
      const __m128i wo_i8 = _mm_shuffle_epi8(lut128, hi_nib);
      const __m256 sv = _mm256_set1_ps(kE4M3Luts.half[sc[b]]);
      const __m256 we = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_i8)), sv);
      const __m256 wo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_i8)), sv);
      const int32_t h_off = b << 3;
      for (int g = 0; g < GT; ++g) {
        if (g < G) {
          __m256 a = acc256[g];
          a = _mm256_fmadd_ps(we, _mm256_loadu_ps(x_even[g] + h_off), a);
          a = _mm256_fmadd_ps(wo, _mm256_loadu_ps(x_odd[g] + h_off), a);
          acc256[g] = a;
        }
      }
    }
    for (int g = 0; g < GT; ++g) {
      if (g < G) {
        const __m512 t = q38_insert_f32x8(_mm512_castps256_ps512(acc256[g]), _mm256_setzero_ps());
        acc[g] = _mm512_add_ps(acc[g], t);
      }
    }
  }

  for (int g = 0; g < GT; ++g) {
    if (g < G) out[g] = _mm512_reduce_add_ps(acc[g]) * s2;
  }
}

Q38_TARGET_AVX512 inline void dot_nvfp4_row_group_avx512(
    const uint8_t* row, int32_t cols, int G,
    const float* const* x_even, const float* const* x_odd, float* out) {
  int g = 0;
  for (; g < G; ) {
    const int rem = G - g;
    if (rem >= 8) {
      dot_nvfp4_row_group_avx512_tile<8>(row, cols, 8, x_even + g, x_odd + g, out + g);
      g += 8;
    } else if (rem >= 4) {
      dot_nvfp4_row_group_avx512_tile<4>(row, cols, 4, x_even + g, x_odd + g, out + g);
      g += 4;
    } else if (rem >= 2) {
      dot_nvfp4_row_group_avx512_tile<2>(row, cols, 2, x_even + g, x_odd + g, out + g);
      g += 2;
    } else {
      dot_nvfp4_row_group_avx512_tile<1>(row, cols, 1, x_even + g, x_odd + g, out + g);
      g += 1;
    }
  }
}
#endif

#if Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__) && \
    (defined(__AVX2__) || Q38_CPU_MOE_RUNTIME_DISPATCH)
Q38_TARGET_AVX2 inline __m256 q38_m256_fmadd(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__) || Q38_CPU_MOE_RUNTIME_DISPATCH
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

Q38_TARGET_AVX2 inline float q38_hsum256(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

template <int GT>
Q38_TARGET_AVX2 inline void dot_nvfp4_row_group_avx2_tile(
    const uint8_t* row, int32_t cols, int G,
    const float* const* x_even, const float* const* x_odd, float* out) {
  const uint8_t* sc = row + (cols >> 1);
  float s2 = 0.0f;
  memcpy(&s2, row + (((cols >> 1) + (cols >> 4) + 3) & ~3), sizeof(float));
  const int32_t nb16 = cols >> 4;

  const __m128i lut128 = _mm_setr_epi8(
      0, 1, 2, 3, 4, 6, 8, 12,
      0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i mask0f = _mm_set1_epi8(0x0F);

  __m256 acc[GT];
  for (int g = 0; g < GT; ++g) acc[g] = _mm256_setzero_ps();

  int32_t b = 0;
  for (; b + 2 <= nb16; b += 2) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (b << 3)));
    const __m128i lo_nib = _mm_and_si128(raw, mask0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i we_i8 = _mm_shuffle_epi8(lut128, lo_nib);
    const __m128i wo_i8 = _mm_shuffle_epi8(lut128, hi_nib);

    const __m256 sv0 = _mm256_set1_ps(kE4M3Luts.half[sc[b + 0]]);
    const __m256 sv1 = _mm256_set1_ps(kE4M3Luts.half[sc[b + 1]]);
    const __m256 we0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_i8)), sv0);
    const __m256 wo0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_i8)), sv0);
    const __m256 we1 = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(we_i8, 8))), sv1);
    const __m256 wo1 = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wo_i8, 8))), sv1);

    const int32_t h_off = b << 3;
    for (int g = 0; g < GT; ++g) {
      if (g < G) {
        const float* xe = x_even[g] + h_off;
        const float* xo = x_odd[g] + h_off;
        __m256 a = acc[g];
        a = q38_m256_fmadd(we0, _mm256_loadu_ps(xe), a);
        a = q38_m256_fmadd(wo0, _mm256_loadu_ps(xo), a);
        a = q38_m256_fmadd(we1, _mm256_loadu_ps(xe + 8), a);
        a = q38_m256_fmadd(wo1, _mm256_loadu_ps(xo + 8), a);
        acc[g] = a;
      }
    }
  }

  for (; b < nb16; ++b) {
    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + (b << 3)));
    const __m128i lo_nib = _mm_and_si128(raw8, mask0f);
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask0f);
    const __m128i we_i8 = _mm_shuffle_epi8(lut128, lo_nib);
    const __m128i wo_i8 = _mm_shuffle_epi8(lut128, hi_nib);
    const __m256 sv = _mm256_set1_ps(kE4M3Luts.half[sc[b]]);
    const __m256 we = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_i8)), sv);
    const __m256 wo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_i8)), sv);
    const int32_t h_off = b << 3;
    for (int g = 0; g < GT; ++g) {
      if (g < G) {
        __m256 a = acc[g];
        a = q38_m256_fmadd(we, _mm256_loadu_ps(x_even[g] + h_off), a);
        a = q38_m256_fmadd(wo, _mm256_loadu_ps(x_odd[g] + h_off), a);
        acc[g] = a;
      }
    }
  }

  for (int g = 0; g < GT; ++g) {
    if (g < G) out[g] = q38_hsum256(acc[g]) * s2;
  }
}

Q38_TARGET_AVX2 inline void dot_nvfp4_row_group_avx2(
    const uint8_t* row, int32_t cols, int G,
    const float* const* x_even, const float* const* x_odd, float* out) {
  int g = 0;
  for (; g < G; ) {
    const int rem = G - g;
    if (rem >= 4) {
      dot_nvfp4_row_group_avx2_tile<4>(row, cols, 4, x_even + g, x_odd + g, out + g);
      g += 4;
    } else if (rem >= 2) {
      dot_nvfp4_row_group_avx2_tile<2>(row, cols, 2, x_even + g, x_odd + g, out + g);
      g += 2;
    } else {
      dot_nvfp4_row_group_avx2_tile<1>(row, cols, 1, x_even + g, x_odd + g, out + g);
      g += 1;
    }
  }
}
#endif

#if Q38_CPU_MOE_RUNTIME_DISPATCH
using RowGroupFn = void (*)(const uint8_t*, int32_t, int,
                            const float* const*, const float* const*, float*);

struct RowGroupDispatch {
  RowGroupFn fn;
  const char* name;
};

inline RowGroupDispatch detect_row_group_dispatch() {
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") &&
      __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("fma")) {
    return {&dot_nvfp4_row_group_avx512, "avx512"};
  }
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    return {&dot_nvfp4_row_group_avx2, "avx2"};
  }
  return {&dot_nvfp4_row_group_scalar, "scalar"};
}

inline const RowGroupDispatch& get_row_group_dispatch() {
  static const RowGroupDispatch kDispatch = detect_row_group_dispatch();
  return kDispatch;
}
#endif

inline void dot_nvfp4_row_group(
    const uint8_t* row, int32_t cols, int G,
    const float* const* x_even, const float* const* x_odd, float* out) {
#if Q38_CPU_MOE_RUNTIME_DISPATCH
  get_row_group_dispatch().fn(row, cols, G, x_even, x_odd, out);
#elif Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__) && \
    defined(__AVX512F__) && defined(__AVX512BW__) && defined(__FMA__)
  dot_nvfp4_row_group_avx512(row, cols, G, x_even, x_odd, out);
#elif Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__) && defined(__AVX2__)
  dot_nvfp4_row_group_avx2(row, cols, G, x_even, x_odd, out);
#else
  dot_nvfp4_row_group_scalar(row, cols, G, x_even, x_odd, out);
#endif
}

inline const char* active_simd_isa() {
#if Q38_CPU_MOE_RUNTIME_DISPATCH
  return get_row_group_dispatch().name;
#elif Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__) && \
    defined(__AVX512F__) && defined(__AVX512BW__) && defined(__FMA__)
  return "avx512";
#elif Q38_CPU_MOE_X86 && !defined(__CUDA_ARCH__) && defined(__AVX2__)
  return "avx2";
#else
  return "scalar";
#endif
}

struct ExpertJob {
  const uint8_t* expert_ptr = nullptr;
  int32_t expert_id = -1;
  int32_t tok_id = 0;
  float weight = 0.0f;
};

// =============================================================================
// CpuMoePool: persistent spin-wait thread pool (zero OpenMP fork/join overhead)
// =============================================================================
class CpuMoePool {
 public:
  explicit CpuMoePool(int requested_threads = 0)
      : n_threads_(resolve_num_threads(requested_threads)) {
    const auto phys_cpus = discover_physical_cpus();
    const bool do_pin = should_pin_threads() && n_threads_ > 1;
    if (do_pin && !phys_cpus.empty()) {
      pin_current_thread_to_cpu(phys_cpus[0]);
    }
    workers_.reserve(static_cast<size_t>(std::max(0, n_threads_ - 1)));
    for (int t = 1; t < n_threads_; ++t) {
      const int cpu_id = (do_pin && static_cast<size_t>(t) < phys_cpus.size())
                             ? phys_cpus[static_cast<size_t>(t)]
                             : -1;
      workers_.emplace_back([this, t, cpu_id]() { worker_loop(t, cpu_id); });
    }
  }

  ~CpuMoePool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_.store(true, std::memory_order_seq_cst);
      epoch_.fetch_add(1, std::memory_order_seq_cst);
      cv_.notify_all();
    }
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }

  CpuMoePool(const CpuMoePool&) = delete;
  CpuMoePool& operator=(const CpuMoePool&) = delete;

  int num_threads() const { return n_threads_; }

  // Dispatches a batch of MoE expert evaluations with default aligned [gate|up|down] layout.
  int dispatch_batch(const uint8_t* const* expert_ptrs,
                     const float* x_f32,
                     const int32_t* tok_ids,
                     const float* router_weights,
                     int n_jobs, int M, int H, int I,
                     size_t rb_gu, size_t rb_dn,
                     float* out_accum) {
    if (I <= 0 || rb_gu > static_cast<size_t>(-1) / static_cast<size_t>(I)) return -8;
    const size_t gate_bytes = align256(static_cast<size_t>(I) * rb_gu);
    const size_t up_off = gate_bytes;
    const size_t down_off = gate_bytes + gate_bytes;
    return dispatch_batch_offsets(expert_ptrs, x_f32, tok_ids, router_weights,
                                  n_jobs, M, H, I, up_off, down_off, rb_gu, rb_dn, out_accum);
  }

  // Explicit (up_off, down_off) variant: guarantees zero layout mismatch with caller-packed slabs.
  int dispatch_batch_offsets(const uint8_t* const* expert_ptrs,
                             const float* x_f32,
                             const int32_t* tok_ids,
                             const float* router_weights,
                             int n_jobs, int M, int H, int I,
                             size_t up_off, size_t down_off,
                             size_t rb_gu, size_t rb_dn,
                             float* out_accum) {
    if (n_jobs < 0 || M <= 0 || H <= 0 || I <= 0) return -1;
    if (n_jobs == 0) return 0;
    if (!expert_ptrs || !x_f32 || !tok_ids || !router_weights || !out_accum) return -2;
    const SoAJobView view{expert_ptrs, tok_ids, router_weights};
    return dispatch_impl(view, x_f32, n_jobs, M, H, I, up_off, down_off, rb_gu, rb_dn, out_accum);
  }

  // Direct ExpertJob[] overload with explicit (up_off, down_off) and zero input copy.
  int dispatch_jobs(const ExpertJob* jobs,
                    int32_t n_jobs,
                    const float* x_f32,
                    int32_t M, int32_t H, int32_t I,
                    size_t up_off, size_t down_off,
                    size_t rb_gu, size_t rb_dn,
                    float* out_accum) {
    if (n_jobs < 0 || M <= 0 || H <= 0 || I <= 0) return -1;
    if (n_jobs == 0) return 0;
    if (!jobs || !x_f32 || !out_accum) return -2;
    const AoSJobView view{jobs};
    return dispatch_impl(view, x_f32, static_cast<int>(n_jobs), static_cast<int>(M),
                         static_cast<int>(H), static_cast<int>(I),
                         up_off, down_off, rb_gu, rb_dn, out_accum);
  }

  // Convenience overload for BF16 input activations [M * H].
  int dispatch_batch_bf16(const uint8_t* const* expert_ptrs,
                          const uint16_t* x_bf16,
                          const int32_t* tok_ids,
                          const float* router_weights,
                          int n_jobs, int M, int H, int I,
                          size_t rb_gu, size_t rb_dn,
                          float* out_accum) {
    if (n_jobs < 0 || M <= 0 || H <= 0 || I <= 0) return -1;
    if (n_jobs == 0) return 0;
    if (!x_bf16) return -2;
    std::lock_guard<std::mutex> call_lk(call_mu_);
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
    if (x_tmp_f32_.size() < total) x_tmp_f32_.resize(total);
    for (size_t i = 0; i < total; ++i) x_tmp_f32_[i] = bf16_bits_to_fp32(x_bf16[i]);
    if (rb_gu > static_cast<size_t>(-1) / static_cast<size_t>(I)) return -8;
    const size_t gate_bytes = align256(static_cast<size_t>(I) * rb_gu);
    const SoAJobView view{expert_ptrs, tok_ids, router_weights};
    if (!expert_ptrs || !tok_ids || !router_weights || !out_accum) return -2;
    return dispatch_impl_locked(view, x_tmp_f32_.data(), n_jobs, M, H, I,
                                gate_bytes, gate_bytes + gate_bytes, rb_gu, rb_dn, out_accum);
  }

 private:
  struct SoAJobView {
    const uint8_t* const* expert_ptrs;
    const int32_t* tok_ids;
    const float* router_weights;
    const uint8_t* expert_ptr(int j) const { return expert_ptrs[j]; }
    int32_t tok_id(int j) const { return tok_ids[j]; }
    float weight(int j) const { return router_weights[j]; }
  };

  struct AoSJobView {
    const ExpertJob* jobs;
    const uint8_t* expert_ptr(int j) const { return jobs[j].expert_ptr; }
    int32_t tok_id(int j) const { return jobs[j].tok_id; }
    float weight(int j) const { return jobs[j].weight; }
  };

  struct GroupInfo {
    const uint8_t* ptr;
    int job_start;
    int job_count;
  };

  template <typename JobView>
  int dispatch_impl(const JobView& jobs,
                    const float* x_f32,
                    int n_jobs, int M, int H, int I,
                    size_t up_off, size_t down_off,
                    size_t rb_gu, size_t rb_dn,
                    float* out_accum) {
    std::lock_guard<std::mutex> call_lk(call_mu_);
    return dispatch_impl_locked(jobs, x_f32, n_jobs, M, H, I, up_off, down_off, rb_gu, rb_dn, out_accum);
  }

  template <typename JobView>
  int dispatch_impl_locked(const JobView& jobs,
                           const float* x_f32,
                           int n_jobs, int M, int H, int I,
                           size_t up_off, size_t down_off,
                           size_t rb_gu, size_t rb_dn,
                           float* out_accum) {
    if ((H & 15) != 0 || (I & 15) != 0) return -3;
    if (rb_gu < static_cast<size_t>(nvfp4_row_bytes(H))) return -4;
    if (rb_dn < static_cast<size_t>(nvfp4_row_bytes(I))) return -5;
    const size_t kSizeMax = static_cast<size_t>(-1);
    if (rb_gu > kSizeMax / static_cast<size_t>(I)) return -8;
    if (rb_dn > kSizeMax / static_cast<size_t>(H)) return -8;
    const size_t gu_raw = static_cast<size_t>(I) * rb_gu;
    const size_t dn_raw = static_cast<size_t>(H) * rb_dn;
    if (up_off > kSizeMax - gu_raw || down_off > kSizeMax - dn_raw) return -8;
    auto overlaps = [](size_t a0, size_t alen, size_t b0, size_t blen) -> bool {
      return (a0 < b0 + blen) && (b0 < a0 + alen);
    };
    if (overlaps(0, gu_raw, up_off, gu_raw) ||
        overlaps(0, gu_raw, down_off, dn_raw) ||
        overlaps(up_off, gu_raw, down_off, dn_raw)) {
      return -8;
    }

    for (int j = 0; j < n_jobs; ++j) {
      if (!jobs.expert_ptr(j)) return -6;
      const int32_t tid = jobs.tok_id(j);
      if (tid < 0 || tid >= M) return -7;
    }

    const int half_H = H >> 1;
    const int half_I = I >> 1;

    ensure_scratch(n_jobs, M, H, I);

    // 1. Pre-split x[m] into even/odd halves once per token (tiny: M=8, H=2560 => 80 KiB).
    for (int m = 0; m < M; ++m) {
      const float* src = x_f32 + static_cast<size_t>(m) * H;
      float* xe = x_even_.data() + static_cast<size_t>(m) * half_H;
      float* xo = x_odd_.data() + static_cast<size_t>(m) * half_H;
      for (int j = 0; j < half_H; ++j) {
        xe[j] = src[2 * j];
        xo[j] = src[2 * j + 1];
      }
    }

    // 2. Group jobs by expert_ptr using flat intrusive linked lists (zero heap allocs!).
    //    Preserves ascending job index order within each group.
    int n_groups = 0;
    if (n_jobs <= 128) {
      for (int j = 0; j < n_jobs; ++j) {
        const uint8_t* ep = jobs.expert_ptr(j);
        int found = -1;
        for (int gi = 0; gi < n_groups; ++gi) {
          if (groups_[static_cast<size_t>(gi)].ptr == ep) {
            found = gi;
            break;
          }
        }
        if (found < 0) {
          found = n_groups++;
          groups_[static_cast<size_t>(found)] = {ep, 0, 0};
          group_head_[static_cast<size_t>(found)] = j;
          group_tail_[static_cast<size_t>(found)] = j;
        } else {
          job_next_[static_cast<size_t>(group_tail_[static_cast<size_t>(found)])] = j;
          group_tail_[static_cast<size_t>(found)] = j;
        }
        job_next_[static_cast<size_t>(j)] = -1;
        groups_[static_cast<size_t>(found)].job_count += 1;
      }
    } else {
      size_t cap = 256;
      while (cap < static_cast<size_t>(n_jobs) * 2u) cap <<= 1;
      if (hash_keys_.size() < cap) {
        hash_keys_.resize(cap);
        hash_vals_.resize(cap);
      }
      const size_t mask = cap - 1;
      std::fill(hash_keys_.begin(), hash_keys_.begin() + static_cast<ptrdiff_t>(cap), nullptr);
      for (int j = 0; j < n_jobs; ++j) {
        const uint8_t* ep = jobs.expert_ptr(j);
        size_t slot = (reinterpret_cast<uintptr_t>(ep) * 11400714819323198485ULL) & mask;
        int found = -1;
        for (;;) {
          const uint8_t* k = hash_keys_[slot];
          if (k == ep) {
            found = hash_vals_[slot];
            break;
          }
          if (k == nullptr) {
            found = n_groups++;
            hash_keys_[slot] = ep;
            hash_vals_[slot] = found;
            groups_[static_cast<size_t>(found)] = {ep, 0, 0};
            group_head_[static_cast<size_t>(found)] = j;
            group_tail_[static_cast<size_t>(found)] = j;
            break;
          }
          slot = (slot + 1) & mask;
        }
        if (groups_[static_cast<size_t>(found)].job_count > 0) {
          job_next_[static_cast<size_t>(group_tail_[static_cast<size_t>(found)])] = j;
          group_tail_[static_cast<size_t>(found)] = j;
        }
        job_next_[static_cast<size_t>(j)] = -1;
        groups_[static_cast<size_t>(found)].job_count += 1;
      }
    }
    int cursor = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
      groups_[static_cast<size_t>(gi)].job_start = cursor;
      for (int32_t j = group_head_[static_cast<size_t>(gi)]; j >= 0; j = job_next_[static_cast<size_t>(j)]) {
        group_jobs_[static_cast<size_t>(cursor++)] = j;
      }
    }

    // Populate flat job_tok_ids_ / job_weights_ and per-token lists for deterministic reduction.
    std::fill(tok_job_counts_.begin(), tok_job_counts_.begin() + M, 0);
    for (int j = 0; j < n_jobs; ++j) {
      const int32_t m = jobs.tok_id(j);
      job_tok_ids_[static_cast<size_t>(j)] = m;
      job_weights_[static_cast<size_t>(j)] = jobs.weight(j);
      tok_job_counts_[static_cast<size_t>(m)] += 1;
    }
    tok_job_offsets_[0] = 0;
    for (int m = 0; m < M; ++m) {
      const int32_t next_off = tok_job_offsets_[static_cast<size_t>(m)] + tok_job_counts_[static_cast<size_t>(m)];
      tok_job_offsets_[static_cast<size_t>(m) + 1] = next_off;
      tok_job_cursor_[static_cast<size_t>(m)] = tok_job_offsets_[static_cast<size_t>(m)];
    }
    for (int j = 0; j < n_jobs; ++j) {
      const int m = job_tok_ids_[static_cast<size_t>(j)];
      tok_jobs_[static_cast<size_t>(tok_job_cursor_[static_cast<size_t>(m)]++)] = j;
    }

    constexpr int kGuChunk = 16;  // even so r>>1 aligns directly to act_even/act_odd
    constexpr int kDnChunk = 64;
    constexpr int kRedChunk = 128;

    const int gu_chunks_per_grp = (I + kGuChunk - 1) / kGuChunk;
    const int dn_chunks_per_grp = (H + kDnChunk - 1) / kDnChunk;
    const int red_chunks_per_tok = (H + kRedChunk - 1) / kRedChunk;

    // 3. Phase 1: Gate + Up + SwiGLU (grouped by expert, each row read ONCE across all G tokens).
    struct Phase1Ctx {
      const GroupInfo* groups;
      const int32_t* group_jobs;
      const int32_t* tok_ids;
      const float* x_even;
      const float* x_odd;
      float* act_even;
      float* act_odd;
      int H, I, half_H, half_I;
      size_t rb_gu, up_off;
      int chunks_per_grp;
    } p1{groups_.data(), group_jobs_.data(), job_tok_ids_.data(),
         x_even_.data(), x_odd_.data(), act_even_.data(), act_odd_.data(),
         H, I, half_H, half_I, rb_gu, up_off, gu_chunks_per_grp};

    parallel_for(n_groups * gu_chunks_per_grp, &p1, [](void* raw, int task_id) {
      const auto* c = static_cast<const Phase1Ctx*>(raw);
      const int gi = task_id / c->chunks_per_grp;
      const int ci = task_id % c->chunks_per_grp;
      const GroupInfo& g = c->groups[gi];
      const int r0 = ci * kGuChunk;
      const int r1 = std::min(c->I, r0 + kGuChunk);

      const uint8_t* gate_base = g.ptr;
      const uint8_t* up_base = g.ptr + c->up_off;

      // Stack-fast path for G <= 32 (covers DFlash-2 M=8..16 and prefill M=32 with 0 mallocs!).
      constexpr int kStackG = 32;
      const float* xe_stack[kStackG];
      const float* xo_stack[kStackG];
      float gv_stack[kStackG];
      float uv_stack[kStackG];
      std::vector<const float*> xe_vec, xo_vec;
      std::vector<float> gv_vec, uv_vec;
      const float** xe_ptrs = xe_stack;
      const float** xo_ptrs = xo_stack;
      float* gv = gv_stack;
      float* uv = uv_stack;
      if (g.job_count > kStackG) {
        xe_vec.resize(static_cast<size_t>(g.job_count));
        xo_vec.resize(static_cast<size_t>(g.job_count));
        gv_vec.resize(static_cast<size_t>(g.job_count));
        uv_vec.resize(static_cast<size_t>(g.job_count));
        xe_ptrs = xe_vec.data();
        xo_ptrs = xo_vec.data();
        gv = gv_vec.data();
        uv = uv_vec.data();
      }
      for (int s = 0; s < g.job_count; ++s) {
        const int m = c->tok_ids[c->group_jobs[g.job_start + s]];
        xe_ptrs[s] = c->x_even + static_cast<size_t>(m) * c->half_H;
        xo_ptrs[s] = c->x_odd + static_cast<size_t>(m) * c->half_H;
      }

      for (int r = r0; r < r1; ++r) {
        dot_nvfp4_row_group(gate_base + static_cast<size_t>(r) * c->rb_gu,
                            c->H, g.job_count, xe_ptrs, xo_ptrs, gv);
        dot_nvfp4_row_group(up_base + static_cast<size_t>(r) * c->rb_gu,
                            c->H, g.job_count, xe_ptrs, xo_ptrs, uv);
        const bool is_odd = (r & 1) != 0;
        const int hr = r >> 1;
        for (int s = 0; s < g.job_count; ++s) {
          const int32_t j = c->group_jobs[g.job_start + s];
          const float act = ref_silu_f32(gv[s]) * uv[s];
          float* dst = (is_odd ? c->act_odd : c->act_even) +
                       static_cast<size_t>(j) * c->half_I;
          dst[hr] = act;
        }
      }
    });

    // 4. Phase 2: Down projection (grouped by expert, scaled by router_weight into job_out[j * H]).
    struct Phase2Ctx {
      const GroupInfo* groups;
      const int32_t* group_jobs;
      const float* router_weights;
      const float* act_even;
      const float* act_odd;
      float* job_out;
      int H, I, half_I;
      size_t rb_dn, down_off;
      int chunks_per_grp;
    } p2{groups_.data(), group_jobs_.data(), job_weights_.data(),
         act_even_.data(), act_odd_.data(), job_out_.data(),
         H, I, half_I, rb_dn, down_off, dn_chunks_per_grp};

    parallel_for(n_groups * dn_chunks_per_grp, &p2, [](void* raw, int task_id) {
      const auto* c = static_cast<const Phase2Ctx*>(raw);
      const int gi = task_id / c->chunks_per_grp;
      const int ci = task_id % c->chunks_per_grp;
      const GroupInfo& g = c->groups[gi];
      const int r0 = ci * kDnChunk;
      const int r1 = std::min(c->H, r0 + kDnChunk);

      const uint8_t* down_base = g.ptr + c->down_off;

      constexpr int kStackG = 32;
      const float* ae_stack[kStackG];
      const float* ao_stack[kStackG];
      float dv_stack[kStackG];
      float rw_stack[kStackG];
      std::vector<const float*> ae_vec, ao_vec;
      std::vector<float> dv_vec, rw_vec;
      const float** ae_ptrs = ae_stack;
      const float** ao_ptrs = ao_stack;
      float* dv = dv_stack;
      float* rw = rw_stack;
      if (g.job_count > kStackG) {
        ae_vec.resize(static_cast<size_t>(g.job_count));
        ao_vec.resize(static_cast<size_t>(g.job_count));
        dv_vec.resize(static_cast<size_t>(g.job_count));
        rw_vec.resize(static_cast<size_t>(g.job_count));
        ae_ptrs = ae_vec.data();
        ao_ptrs = ao_vec.data();
        dv = dv_vec.data();
        rw = rw_vec.data();
      }
      for (int s = 0; s < g.job_count; ++s) {
        const int32_t j = c->group_jobs[g.job_start + s];
        ae_ptrs[s] = c->act_even + static_cast<size_t>(j) * c->half_I;
        ao_ptrs[s] = c->act_odd + static_cast<size_t>(j) * c->half_I;
        rw[s] = c->router_weights[j];
      }

      for (int r = r0; r < r1; ++r) {
        dot_nvfp4_row_group(down_base + static_cast<size_t>(r) * c->rb_dn,
                            c->I, g.job_count, ae_ptrs, ao_ptrs, dv);
        for (int s = 0; s < g.job_count; ++s) {
          const int32_t j = c->group_jobs[g.job_start + s];
          c->job_out[static_cast<size_t>(j) * c->H + r] = dv[s] * rw[s];
        }
      }
    });

    // 5. Phase 3: Deterministic per-token reduction in ascending job index order.
    struct Phase3Ctx {
      const int32_t* tok_job_offsets;
      const int32_t* tok_jobs;
      const float* job_out;
      float* out_accum;
      int H, chunks_per_tok;
    } p3{tok_job_offsets_.data(), tok_jobs_.data(), job_out_.data(),
         out_accum, H, red_chunks_per_tok};

    parallel_for(M * red_chunks_per_tok, &p3, [](void* raw, int task_id) {
      const auto* c = static_cast<const Phase3Ctx*>(raw);
      const int m = task_id / c->chunks_per_tok;
      const int ci = task_id % c->chunks_per_tok;
      const int begin = c->tok_job_offsets[m];
      const int end = c->tok_job_offsets[m + 1];
      if (begin == end) return;
      const int h0 = ci * kRedChunk;
      const int h1 = std::min(c->H, h0 + kRedChunk);
      float* dst = c->out_accum + static_cast<size_t>(m) * c->H;
      for (int h = h0; h < h1; ++h) {
        float acc = dst[h];
        for (int p = begin; p < end; ++p) {
          const int32_t j = c->tok_jobs[p];
          acc += c->job_out[static_cast<size_t>(j) * c->H + h];
        }
        dst[h] = acc;
      }
    });

    return 0;
  }

  using TaskFn = void (*)(void*, int);

  static constexpr int kSpinIters = 200000;

  void ensure_scratch(int n_jobs, int M, int H, int I) {
    const size_t nj = static_cast<size_t>(n_jobs);
    const size_t nm = static_cast<size_t>(M);
    const size_t need_x_half = nm * static_cast<size_t>(H >> 1);
    const size_t need_a_half = nj * static_cast<size_t>(I >> 1);
    const size_t need_jout = nj * static_cast<size_t>(H);
    if (x_even_.size() < need_x_half) x_even_.resize(need_x_half);
    if (x_odd_.size() < need_x_half) x_odd_.resize(need_x_half);
    if (act_even_.size() < need_a_half) act_even_.resize(need_a_half);
    if (act_odd_.size() < need_a_half) act_odd_.resize(need_a_half);
    if (job_out_.size() < need_jout) job_out_.resize(need_jout);
    if (groups_.size() < nj) groups_.resize(nj);
    if (group_head_.size() < nj) group_head_.resize(nj);
    if (group_tail_.size() < nj) group_tail_.resize(nj);
    if (job_next_.size() < nj) job_next_.resize(nj);
    if (group_jobs_.size() < nj) group_jobs_.resize(nj);
    if (job_tok_ids_.size() < nj) job_tok_ids_.resize(nj);
    if (job_weights_.size() < nj) job_weights_.resize(nj);
    if (tok_job_counts_.size() < nm) tok_job_counts_.resize(nm);
    if (tok_job_offsets_.size() < nm + 1) tok_job_offsets_.resize(nm + 1);
    if (tok_job_cursor_.size() < nm) tok_job_cursor_.resize(nm);
    if (tok_jobs_.size() < nj) tok_jobs_.resize(nj);
  }

  void run_tasks() {
    for (;;) {
      const int tid = next_task_.fetch_add(1, std::memory_order_relaxed);
      if (tid >= n_tasks_) break;
      task_fn_(task_ctx_, tid);
    }
  }

  void worker_loop(int /*worker_idx*/, int cpu_id) {
    if (cpu_id >= 0) pin_current_thread_to_cpu(cpu_id);
    uint64_t seen = 0;
    for (;;) {
      uint64_t cur = epoch_.load(std::memory_order_acquire);
      if (cur == seen) {
        for (int spin = 0; spin < kSpinIters; ++spin) {
          cur = epoch_.load(std::memory_order_acquire);
          if (cur != seen || stop_.load(std::memory_order_relaxed)) break;
          cpu_pause();
        }
        if (cur == seen && !stop_.load(std::memory_order_relaxed)) {
          std::unique_lock<std::mutex> lk(mu_);
          num_sleeping_.fetch_add(1, std::memory_order_seq_cst);
          cv_.wait(lk, [&]() {
            return epoch_.load(std::memory_order_seq_cst) != seen ||
                   stop_.load(std::memory_order_seq_cst);
          });
          num_sleeping_.fetch_sub(1, std::memory_order_seq_cst);
          cur = epoch_.load(std::memory_order_acquire);
        }
      }
      if (stop_.load(std::memory_order_acquire)) return;
      if (cur == seen) continue;
      seen = cur;
      run_tasks();
      workers_done_.fetch_add(1, std::memory_order_release);
    }
  }

  void parallel_for(int n_tasks, void* ctx, TaskFn fn) {
    if (n_tasks <= 0) return;
    if (n_threads_ <= 1 || n_tasks == 1) {
      for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
      return;
    }
    task_ctx_ = ctx;
    task_fn_ = fn;
    n_tasks_ = n_tasks;
    next_task_.store(0, std::memory_order_relaxed);
    workers_done_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (num_sleeping_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    run_tasks();
    while (workers_done_.load(std::memory_order_acquire) < n_threads_ - 1) {
      cpu_pause();
    }
  }

  int n_threads_;
  std::vector<std::thread> workers_;

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> epoch_{0};
  std::atomic<int> num_sleeping_{0};
  std::atomic<int> next_task_{0};
  std::atomic<int> workers_done_{0};

  void* task_ctx_ = nullptr;
  TaskFn task_fn_ = nullptr;
  int n_tasks_ = 0;

  // Persistent scratch buffers (zero steady-state mallocs across decode steps)
  std::vector<float> x_tmp_f32_;
  std::vector<float> x_even_;
  std::vector<float> x_odd_;
  std::vector<float> act_even_;
  std::vector<float> act_odd_;
  std::vector<float> job_out_;
  std::vector<GroupInfo> groups_;
  std::vector<int32_t> group_head_;
  std::vector<int32_t> group_tail_;
  std::vector<int32_t> job_next_;
  std::vector<int32_t> group_jobs_;
  std::vector<int32_t> job_tok_ids_;
  std::vector<float> job_weights_;
  std::vector<int32_t> tok_job_counts_;
  std::vector<int32_t> tok_job_offsets_;
  std::vector<int32_t> tok_job_cursor_;
  std::vector<int32_t> tok_jobs_;
  std::vector<const uint8_t*> hash_keys_;
  std::vector<int32_t> hash_vals_;
};

inline CpuMoePool& global_cpu_moe_pool() {
  static CpuMoePool pool(0);
  return pool;
}

}  // namespace q38_cpu_moe
}  // namespace strata

// Zero-overhead adapter expected by engines/qwen/strata_qwen38_flash.cu (exec_mode == 1).
// Lazy-initialized on first dispatch() or explicit init(), so full-VRAM (exec_mode == 0)
// and NEUTR_CPU_MOE=0 runs spawn zero worker threads and do not alter CPU affinity.
namespace neutr_cpu_moe {

using CpuMoeJob = ::strata::q38_cpu_moe::ExpertJob;

class CpuMoePool {
 public:
  CpuMoePool() = default;
  explicit CpuMoePool(int requested_threads) : requested_threads_(requested_threads) {
    if (requested_threads > 0) init(requested_threads);
  }
  CpuMoePool(const CpuMoePool&) = delete;
  CpuMoePool& operator=(const CpuMoePool&) = delete;

  void init(int requested_threads = 0) {
    std::lock_guard<std::mutex> lk(init_mu_);
    if (requested_threads > 0) requested_threads_ = requested_threads;
    if (!pool_) {
      pool_ = std::make_unique<::strata::q38_cpu_moe::CpuMoePool>(requested_threads_);
      pool_ptr_.store(pool_.get(), std::memory_order_release);
    }
  }

  bool initialized() const {
    return pool_ptr_.load(std::memory_order_acquire) != nullptr;
  }

  int num_threads() const {
    if (auto* p = pool_ptr_.load(std::memory_order_acquire)) return p->num_threads();
    return ::strata::q38_cpu_moe::resolve_num_threads(requested_threads_);
  }

  int dispatch(const CpuMoeJob* jobs, int32_t n_jobs,
               const float* x_f32, int32_t M, int32_t H, int32_t I,
               size_t up_off, size_t down_off,
               size_t rb_gu, size_t rb_dn,
               float* out_accum) {
    if (n_jobs == 0) return 0;
    auto* p = pool_ptr_.load(std::memory_order_acquire);
    if (!p) {
      init(requested_threads_);
      p = pool_ptr_.load(std::memory_order_acquire);
    }
    return p->dispatch_jobs(jobs, n_jobs, x_f32, M, H, I,
                            up_off, down_off, rb_gu, rb_dn, out_accum);
  }

 private:
  int requested_threads_ = 0;
  std::mutex init_mu_;
  std::unique_ptr<::strata::q38_cpu_moe::CpuMoePool> pool_;
  std::atomic<::strata::q38_cpu_moe::CpuMoePool*> pool_ptr_{nullptr};
};

}  // namespace neutr_cpu_moe

extern "C" inline int q38_cpu_moe_dispatch_batch(
    const uint8_t* const* expert_ptrs,
    const float* x_bf16_or_f32,
    const int32_t* tok_ids,
    const float* router_weights,
    int n_jobs, int M, int H, int I,
    size_t rb_gu, size_t rb_dn,
    float* out_accum) {
  return strata::q38_cpu_moe::global_cpu_moe_pool().dispatch_batch(
      expert_ptrs, x_bf16_or_f32, tok_ids, router_weights,
      n_jobs, M, H, I, rb_gu, rb_dn, out_accum);
}

extern "C" inline int q38_cpu_moe_dispatch_batch_bf16(
    const uint8_t* const* expert_ptrs,
    const uint16_t* x_bf16,
    const int32_t* tok_ids,
    const float* router_weights,
    int n_jobs, int M, int H, int I,
    size_t rb_gu, size_t rb_dn,
    float* out_accum) {
  return strata::q38_cpu_moe::global_cpu_moe_pool().dispatch_batch_bf16(
      expert_ptrs, x_bf16, tok_ids, router_weights,
      n_jobs, M, H, I, rb_gu, rb_dn, out_accum);
}

#endif  // __cplusplus

#endif  // STRATA_QWEN38_CPU_MOE_H_
