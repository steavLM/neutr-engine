// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Scale-Frontier Kernels for 176.94B Qwen3.8-Flash-Next (`strata_qwen38_flash.cu`):
//   1. Compact FP16 KV Store & FlashPrefill (halves KV RAM -> 32K/64K/128K single-seq & B=32 slots!)
//   2. Zero-Scratch O(1)-SMEM Split-K Online-Softmax FlashDecoding (eliminates scores_buf DRAM,
//      saturates all SMs at 32K-128K context, preserves 0.0 unsafe_excess & Q8_1 epilogue!)
//   3. Expert-Parallel (EP=2/4/8) Local-Range Filter Grouping & Weighted Reduce for Deterministic AllReduce.
// Included inside `namespace strata` from `strata_qwen38_flash.cu`.
#pragma once

#include "strata_gpu_compat.cuh"

#ifdef STRATA_GPU

static constexpr int32_t kStrataSplitK = 32;
static constexpr int32_t kQsaRawRing   = 8192;  // 24 MiB total ring across 12 layers (supports M=4096 prefill chunks!)

// Official YaRN RoPE scaling helper (identity when yarn_factor <= 1.0f; active above orig_max_pos!)
__device__ __forceinline__ float st_rope_inv_freq_yarn(
    int d, int rotary_dim, float rope_theta, float yarn_factor, float orig_max_pos = 262144.0f) {
  const float base_freq = powf(rope_theta, -static_cast<float>(2 * d) / static_cast<float>(rotary_dim));
  if (yarn_factor <= 1.0001f) return base_freq;
  const float two_pi = 6.28318530717958647692f;
  const float log_theta = logf(rope_theta);
  const float low  = floorf(static_cast<float>(rotary_dim) * logf(orig_max_pos / (32.0f * two_pi)) / (2.0f * log_theta));
  const float high = ceilf( static_cast<float>(rotary_dim) * logf(orig_max_pos / ( 1.0f * two_pi)) / (2.0f * log_theta));
  const float lo_c = fmaxf(low, 0.0f);
  const float hi_c = fminf(high, static_cast<float>((rotary_dim >> 1) - 1));
  const float span = fmaxf(hi_c - lo_c, 0.001f);
  const float ramp = fminf(fmaxf((static_cast<float>(d) - lo_c) / span, 0.0f), 1.0f);
  const float extrap = 1.0f - ramp;
  return base_freq * (extrap + (1.0f - extrap) / yarn_factor);
}

// NaN-preserving clamp to <= 0.0f (prevents IEEE fminf(NaN, 0.0f) == 0.0f from hiding NaN as exp(0)=1!).
__device__ __forceinline__ float st_clamp_le0_keep_nan(float d) {
  return (d > 0.0f) ? 0.0f : d;
}

// Constant-memory FP64 YaRN inv_freq cache (8 entries x 64 pairs = 4.25 KiB -> 1-cycle hit, 0 FP64 pow/log at >=64K..4M!).
struct RopeF64CacheEntry {
  int32_t valid;
  int32_t rotary_dim;
  float   rope_theta;
  float   yarn_factor;
  float   orig_max_pos;
  int32_t pad;
  double  inv_freq[64];
};
static constexpr int32_t kRopeF64CacheCap = 8;
// Opt-in multi-TU guard: define STRATA_ROPE_CACHE_EXTERN in secondary TUs and
// STRATA_ROPE_CACHE_DEFINE in exactly one TU (default preserves legacy single-TU definition).
#if defined(STRATA_ROPE_CACHE_EXTERN) && defined(STRATA_ROPE_CACHE_DEFINE)
#  error "Define at most one of STRATA_ROPE_CACHE_EXTERN or STRATA_ROPE_CACHE_DEFINE."
#elif defined(STRATA_ROPE_CACHE_EXTERN)
extern __constant__ RopeF64CacheEntry c_rope_f64_cache[kRopeF64CacheCap];
extern void strata_upload_rope_f64_cache(
    int32_t main_rot_dim, int32_t qsa_rot_dim, float rope_theta, float max_yarn_factor, float orig_max_pos);
#else
__constant__ RopeF64CacheEntry c_rope_f64_cache[kRopeF64CacheCap];

#if defined(STRATA_ROPE_CACHE_DEFINE)
void strata_upload_rope_f64_cache(
    int32_t main_rot_dim, int32_t qsa_rot_dim, float rope_theta, float max_yarn_factor, float orig_max_pos);
void strata_upload_rope_f64_cache(
#else
static inline void strata_upload_rope_f64_cache(
#endif
    int32_t main_rot_dim, int32_t qsa_rot_dim, float rope_theta, float max_yarn_factor, float orig_max_pos) {
  RopeF64CacheEntry entries[kRopeF64CacheCap]{};
  int n = 0;
  auto add_entry = [&](int32_t rdim, float yf) {
    if (rdim <= 0 || rdim > 128 || n >= kRopeF64CacheCap) return;
    for (int i = 0; i < n; ++i) {
      if (entries[i].rotary_dim == rdim && fabsf(entries[i].yarn_factor - yf) < 1e-5f) return;
    }
    RopeF64CacheEntry& e = entries[n++];
    e.valid = 1;
    e.rotary_dim = rdim;
    e.rope_theta = rope_theta;
    e.yarn_factor = yf;
    e.orig_max_pos = orig_max_pos;
    const int half = rdim >> 1;
    const double two_pi = 6.28318530717958647692;
    const double log_theta = log(static_cast<double>(rope_theta));
    const double low  = floor(static_cast<double>(rdim) * log(static_cast<double>(orig_max_pos) / (32.0 * two_pi)) / (2.0 * log_theta));
    const double high = ceil( static_cast<double>(rdim) * log(static_cast<double>(orig_max_pos) / ( 1.0 * two_pi)) / (2.0 * log_theta));
    const double lo_c = fmax(low, 0.0);
    const double hi_c = fmin(high, static_cast<double>(half - 1));
    const double span = fmax(hi_c - lo_c, 0.001);
    for (int d = 0; d < half; ++d) {
      const double base_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / static_cast<double>(rdim));
      if (yf <= 1.0001f) {
        e.inv_freq[d] = base_freq;
      } else {
        const double ramp = fmin(fmax((static_cast<double>(d) - lo_c) / span, 0.0), 1.0);
        const double extrap = 1.0 - ramp;
        e.inv_freq[d] = base_freq * (extrap + (1.0 - extrap) / static_cast<double>(yf));
      }
    }
  };
  const float tiers[4] = {1.0f, 2.0f, 4.0f, max_yarn_factor};
  for (int t = 0; t < 4; ++t) {
    if (tiers[t] >= 1.0f && tiers[t] <= max_yarn_factor + 1e-4f) {
      add_entry(main_rot_dim, tiers[t]);
      if (qsa_rot_dim > 0 && qsa_rot_dim != main_rot_dim) add_entry(qsa_rot_dim, tiers[t]);
    }
  }
  (void)cudaMemcpyToSymbol(c_rope_f64_cache, entries, sizeof(entries));
}
#endif

// High-precision FP64 YaRN frequency + phase reduction mod 2*pi for >=64K..4M+ contexts (zero FP32 phase jitter!)
__device__ __forceinline__ double st_rope_inv_freq_yarn_f64(
    int d, int rotary_dim, float rope_theta, float yarn_factor, float orig_max_pos = 262144.0f) {
  if (d >= 0 && d < 64) {
    #pragma unroll
    for (int i = 0; i < kRopeF64CacheCap; ++i) {
      const RopeF64CacheEntry& e = c_rope_f64_cache[i];
      if (e.valid && e.rotary_dim == rotary_dim &&
          fabsf(e.yarn_factor - yarn_factor) < 1e-5f &&
          e.rope_theta == rope_theta && e.orig_max_pos == orig_max_pos) {
        return e.inv_freq[d];
      }
    }
  }
  const double base_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / static_cast<double>(rotary_dim));
  if (yarn_factor <= 1.0001f) return base_freq;
  const double two_pi = 6.28318530717958647692;
  const double log_theta = log(static_cast<double>(rope_theta));
  const double low  = floor(static_cast<double>(rotary_dim) * log(static_cast<double>(orig_max_pos) / (32.0 * two_pi)) / (2.0 * log_theta));
  const double high = ceil( static_cast<double>(rotary_dim) * log(static_cast<double>(orig_max_pos) / ( 1.0 * two_pi)) / (2.0 * log_theta));
  const double lo_c = fmax(low, 0.0);
  const double hi_c = fmin(high, static_cast<double>((rotary_dim >> 1) - 1));
  const double span = fmax(hi_c - lo_c, 0.001);
  const double ramp = fmin(fmax((static_cast<double>(d) - lo_c) / span, 0.0), 1.0);
  const double extrap = 1.0 - ramp;
  return base_freq * (extrap + (1.0 - extrap) / static_cast<double>(yarn_factor));
}

__device__ __forceinline__ void st_rope_sincos_yarn(
    int32_t pos, int d, int rotary_dim, float rope_theta, float yarn_factor, float orig_max_pos,
    float& out_sin, float& out_cos) {
  if (pos >= 65536) {
    const double freq = st_rope_inv_freq_yarn_f64(d, rotary_dim, rope_theta, yarn_factor, orig_max_pos);
    const double ang = static_cast<double>(pos) * freq;
    const double inv_2pi = 0.15915494309189533577;
    const double two_pi  = 6.28318530717958647692;
    const float ang_f = static_cast<float>(ang - floor(ang * inv_2pi) * two_pi);
    __sincosf(ang_f, &out_sin, &out_cos);
  } else {
    const float freq = st_rope_inv_freq_yarn(d, rotary_dim, rope_theta, yarn_factor, orig_max_pos);
    __sincosf(static_cast<float>(pos) * freq, &out_sin, &out_cos);
  }
}

// Qwen4 / Qwen3.5 Interleaved 3D M-RoPE Seam (mrope_section = [11, 11, 10], rotary_dim = 64 -> half = 32):
//   - Axis mapping for interleaved [s0=11, s1=11, s2=10]:
//       d % 3 == 1 && d < s1*3 -> axis 1 (H)
//       d % 3 == 2 && d < s2*3 -> axis 2 (W)
//       else                   -> axis 0 (T)
//   - When `mrope_pos3 == nullptr`: collapses to scalar 1D `pos_1d` (100% bit-identical to text-only RoPE!).
__device__ __forceinline__ int32_t st_mrope_axis_pos(
    int d, int32_t pos_1d, const int32_t* mrope_pos3,
    int32_t s1 = 11, int32_t s2 = 10) {
  if (mrope_pos3 == nullptr) return pos_1d;
  const int r = d % 3;
  int axis = 0;
  if (r == 1 && d < s1 * 3) axis = 1;
  else if (r == 2 && d < s2 * 3) axis = 2;
  return __ldg(mrope_pos3 + axis);
}

__device__ __forceinline__ void st_mrope_sincos_yarn(
    int32_t pos_1d, const int32_t* mrope_pos3,
    int d, int rotary_dim, float rope_theta, float yarn_factor, float orig_max_pos,
    float& out_sin, float& out_cos,
    int32_t s1 = 11, int32_t s2 = 10) {
  const int32_t eff_pos = st_mrope_axis_pos(d, pos_1d, mrope_pos3, s1, s2);
  st_rope_sincos_yarn(eff_pos, d, rotary_dim, rope_theta, yarn_factor, orig_max_pos, out_sin, out_cos);
}

__device__ __forceinline__ float st_yarn_mscale(float yarn_factor) {
  if (yarn_factor <= 1.0001f) return 1.0f;
  return 0.1f * logf(yarn_factor) + 1.0f;
}

// Portable IEEE FP8 E4M3 (FN, max 448.0) encode/decode across sm_120a and sm_121a!
__device__ __forceinline__ uint8_t st_f32_to_fp8_e4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(0.0f), "f"(x));
  return static_cast<uint8_t>(out & 0xFFu);
#else
  const uint32_t bits = __float_as_uint(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const float ax = fabsf(x);
  if (!(ax > 0.0f)) return static_cast<uint8_t>(sign);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  const float clamped = fminf(ax, 448.0f);
  const uint32_t cb = __float_as_uint(clamped);
  int32_t exp = static_cast<int32_t>((cb >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = cb & 0x7FFFFFu;
  if (exp <= 0) {
    const int32_t q = __float2int_rn(clamped * 512.0f);
    if (q <= 0) return static_cast<uint8_t>(sign);
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(q));
  }
  uint32_t m3 = (mant + (1u << 19)) >> 20;
  if (m3 >= 8u) { m3 = 0u; exp += 1; }
  if (exp >= 15) {
    if (exp > 15 || m3 >= 7u) return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | m3);
#endif
}

__device__ __forceinline__ float st_fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2_bits = 0u;
  const uint16_t pair = static_cast<uint16_t>(b);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
  return __low2float(*reinterpret_cast<const __half2*>(&h2_bits));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __half2float(fp8_e4m3_to_half_sm80(b));
#else
  const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
  const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
  if (exp == 0u) {
    const float v = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  const uint32_t fbits = sign | ((exp + 120u) << 23) | (mant << 20);
  return __uint_as_float(fbits);
#endif
}

// 1-cycle hardware FP8 E4M3x2 -> FP16x2 scaled dequant on Ada/Blackwell (sm_89+);
// branchless zero-LUT mul.rn.f16x2 via fp8x2_e4m3_to_h2_sm80 on Ampere (sm_80..sm_88)!
__device__ __forceinline__ __half2 st_fp8x2_to_h2_scaled(uint16_t pair, __half2 sc2, float scv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2_bits = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
  __half2 h2;
  memcpy(&h2, &h2_bits, sizeof(h2));
  return __hmul2(h2, sc2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)scv;
  return __hmul2(fp8x2_e4m3_to_h2_sm80(pair), sc2);
#else
  (void)sc2;
  return __floats2half2_rn(
      st_fp8_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)) * scv,
      st_fp8_e4m3_to_f32(static_cast<uint8_t>(pair >> 8)) * scv);
#endif
}

__device__ __forceinline__ uint4 st_fp8x8_to_half8_scaled(uint2 u8, float sc) {
  const __half2 sc2 = __float2half2_rn(sc);
  const __half2 h0 = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(u8.x & 0xFFFFu), sc2, sc);
  const __half2 h1 = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(u8.x >> 16),      sc2, sc);
  const __half2 h2 = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(u8.y & 0xFFFFu), sc2, sc);
  const __half2 h3 = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(u8.y >> 16),      sc2, sc);
  uint4 out;
  memcpy(&out.x, &h0, sizeof(uint32_t));
  memcpy(&out.y, &h1, sizeof(uint32_t));
  memcpy(&out.z, &h2, sizeof(uint32_t));
  memcpy(&out.w, &h3, sizeof(uint32_t));
  return out;
}

template <typename KV_T>
__device__ __forceinline__ float st_kv_to_f32(KV_T v);

template <>
__device__ __forceinline__ float st_kv_to_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float st_kv_to_f32<__half>(__half v) { return __half2float(v); }

template <typename KV_T>
__device__ __forceinline__ KV_T st_f32_to_kv(float v);

template <>
__device__ __forceinline__ float st_f32_to_kv<float>(float v) { return v; }

template <>
__device__ __forceinline__ __half st_f32_to_kv<__half>(float v) { return __float2half_rn(v); }

// -----------------------------------------------------------------------------
// 1. FP16 KV Norm + IMRoPE + Store (Single-Seq & Batched-Seqs)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_batch_fp16(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    __half* __restrict__ kv_k_cache,
    __half* __restrict__ kv_v_cache,
    const int32_t* __restrict__ d_pos0,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t kv_only, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_alt_start = 0,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    const int32_t* __restrict__ d_rope_delta = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos0 = *d_pos0;
  const int32_t kv_pos = pos0 + m;
  const int32_t rope_delta = d_rope_delta ? *d_rope_delta : 0;
  const int32_t rope_pos = ((tree_alt_start > 0 && m >= tree_alt_start)
                                ? (pos0 + 1 + (m - tree_alt_start))
                                : kv_pos) + rope_delta;
  const int32_t* mp3 = d_mrope_pos ? (d_mrope_pos + static_cast<size_t>(m) * 3) : nullptr;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;

  const float* src = is_q
                         ? (q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd))
                         : (k_in + static_cast<size_t>(m) * (Hkv * hd) + h * hd);
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];

  const float v = (d < hd) ? src[d] : 0.0f;
  float sq = v * v;
  const int wid = d >> 5, lane = d & 31;
  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw[d];
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  if (d < hd) {
    if (is_q) {
      const float msc = st_yarn_mscale(eff_yarn);
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v * msc;
    } else {
      const size_t kv_off = (static_cast<size_t>(kv_pos) * Hkv + h) * hd + d;
      kv_k_cache[kv_off] = __float2half_rn(out_v);
      kv_v_cache[kv_off] = __float2half_rn(v_in[static_cast<size_t>(m) * (Hkv * hd) + h * hd + d]);
    }
  }
}

__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_batch_seqs_fp16(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    __half* __restrict__ kv_k_pool,
    __half* __restrict__ kv_v_pool,
    size_t kv_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_pos_b, const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, int32_t kv_only = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_b_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_b_rope_delta = nullptr,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) return;
  const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const float eff_yarn = d_b_yarn_ptr ? d_b_yarn_ptr[slot] : yarn_factor;
  const int d = threadIdx.x;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos = d_pos_b[bi] + s;
  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas = 0, tap = 0;  // [W8-B] multi-branch tree RoPE pos
  const bool is_alt_br = st_tree_slot_branch(tas_raw, s, &tas, &tap);
  const int32_t log_pos = is_alt_br ? (d_pos_b[bi] + (tap + 1) + (s - tas)) : pos;
  const int32_t rope_pos = log_pos + (d_b_rope_delta ? d_b_rope_delta[slot] : 0);

  const float* src = is_q
                         ? (q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd))
                         : (k_in + static_cast<size_t>(m) * (Hkv * hd) + h * hd);
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];

  const float v = (d < hd) ? src[d] : 0.0f;
  float sq = v * v;
  const int wid = d >> 5, lane = d & 31;
  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw[d];
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  if (d < hd) {
    if (is_q) {
      const float msc = st_yarn_mscale(eff_yarn);
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v * msc;
    } else {
      const size_t base = static_cast<size_t>(slot) * kv_seq_stride + layer_off;
      const size_t kv_off = base + (static_cast<size_t>(pos) * Hkv + h) * hd + d;
      kv_k_pool[kv_off] = __float2half_rn(out_v);
      kv_v_pool[kv_off] = __float2half_rn(v_in[static_cast<size_t>(m) * (Hkv * hd) + h * hd + d]);
    }
  }
}

__global__ __launch_bounds__(256)
void k_kv_copy_slots_fp16(__half* __restrict__ kv_k, __half* __restrict__ kv_v,
                          const int32_t* __restrict__ d_pos0, int32_t src_off, int32_t dst_off,
                          int32_t count, int32_t stride_elems) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= stride_elems) return;
  const int32_t pos0 = *d_pos0;
  for (int j = 0; j < count; ++j) {
    const size_t s = static_cast<size_t>(pos0 + src_off + j) * stride_elems + i;
    const size_t d = static_cast<size_t>(pos0 + dst_off + j) * stride_elems + i;
    kv_k[d] = kv_k[s];
    kv_v[d] = kv_v[s];
  }
}

// -----------------------------------------------------------------------------
// 2. Zero-Scratch O(1)-SMEM Split-K Online-Softmax FlashDecoding (float OR __half KV!)
//    Grid Stage 1: dim3(Hq, M, n_splits), 256 threads
//    Grid Merge:   dim3(Hq, M), 256 threads (only when n_splits > 1)
//    Supports BOTH single-seq (batch_seqs == false, optional tree_alt_start)
//    AND batched-seqs (batch_seqs == true, d_pos_b + d_slot_ids + S)!
// -----------------------------------------------------------------------------
template <typename KV_T, bool BATCH_SEQS, bool USE_QSA = false, bool QSA_BY_SLOT = false>
__global__ __launch_bounds__(256)
void k_attn_gqa_splitk_stage1(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const KV_T* __restrict__ kv_k_base,
    const KV_T* __restrict__ kv_v_base,
    size_t kv_seq_stride,
    size_t layer_off,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t n_splits,
    int32_t S, int32_t tree_alt_start,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ part_ml,   // [M, Hq, n_splits, 2]
    float* __restrict__ part_o,    // [M, Hq, n_splits, hd]
    float* __restrict__ ctx_out,   // used when n_splits == 1
    Q8_1Mat ctx_q,                 // used when n_splits == 1
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_qsa_sel_blks = nullptr,
    const int32_t* __restrict__ d_qsa_n_sel = nullptr,
    int32_t qsa_topk_blks = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const int32_t* __restrict__ d_qsa_tail0 = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  __shared__ float s_q[256];
  __shared__ float s_tile[32];
  __shared__ float s_meta[4];  // [0]=alpha, [1]=m_new, [2]=l_new, [3]=inv_den

  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int sp = blockIdx.z;
  const int kvh = qh / (Hq / Hkv);
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  int32_t pos0 = 0;
  int32_t eff_len = 0;
  int32_t qsa_slot = 0;
  bool is_alt = false;
  int32_t alt_gap = 0;
  int32_t alt_parent = 0;
  const KV_T* kv_k_cache = kv_k_base;
  const KV_T* kv_v_cache = kv_v_base;

  if constexpr (BATCH_SEQS) {
    const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
    if (bi < 0) {
      if (n_splits == 1) {
        if (tid < hd) {
          const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
          if (ctx_out) ctx_out[oi] = 0.0f;
          if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(0.0f);
        }
        if (ctx_q.q != nullptr && (tid & ~31) < hd) {
          const int blk_off = tid & ~31;
          const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
          const int nb32 = (Hq * hd) >> 5;
          quant32_warp(0.0f, lane, ctx_q.q + base + blk_off,
                       ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                       ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
        }
      }
      return;
    }
    const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    qsa_slot = slot;
    pos0 = d_pos_ptr[bi];
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask
    is_alt = st_tree_slot_branch(tas_raw, s, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (s - tas)) : (pos0 + s + 1);
    kv_k_cache = kv_k_base + static_cast<size_t>(slot) * kv_seq_stride + layer_off;
    kv_v_cache = kv_v_base + static_cast<size_t>(slot) * kv_seq_stride + layer_off;
  } else {
    pos0 = *d_pos_ptr;
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask
    is_alt = st_tree_slot_branch(tas_raw, m, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (m - tas)) : (pos0 + m + 1);
  }

  int32_t qsa_blk_toks = 0;
  int32_t qsa_tail0 = 0;
  int32_t work_len = eff_len;
  const int32_t* qsa_sel = nullptr;
  if constexpr (USE_QSA) {
    const int32_t qsa_row = (BATCH_SEQS && QSA_BY_SLOT) ? qsa_slot : m;
    int32_t qsa_n_sel = (qsa_row >= 0 && d_qsa_sel_blks != nullptr && d_qsa_n_sel != nullptr)
                            ? d_qsa_n_sel[qsa_row]
                            : -1;
    if (qsa_n_sel >= 0) {
      // For StairCut alt tokens, scored blocks are strictly <= pos0 + alt_parent (disjoint from main branch!).
      const int32_t qsa_blk_lim = is_alt ? (pos0 + alt_parent + 1) : eff_len;
      int32_t t0 = (qsa_blk_lim >> 2) << 2;
      if (d_qsa_tail0 != nullptr) {
        const int32_t t0_snap = d_qsa_tail0[qsa_row];
        if (t0_snap >= 0 && t0_snap <= qsa_blk_lim) t0 = t0_snap;
        else qsa_n_sel = -1;
      }
      if (qsa_n_sel >= 0) {
        qsa_blk_toks = (qsa_n_sel << 2);
        qsa_tail0 = t0;
        work_len = qsa_blk_toks + (eff_len - qsa_tail0);
        qsa_sel = d_qsa_sel_blks + static_cast<size_t>(qsa_row) * qsa_topk_blks;
      }
    }
  }
  auto map_lt = [&](int32_t lt) -> int32_t {
    if constexpr (USE_QSA) {
      if (qsa_sel != nullptr) {
        if (lt < qsa_blk_toks) return (qsa_sel[lt >> 2] << 2) + (lt & 3);
        const int32_t raw_lt = qsa_tail0 + (lt - qsa_blk_toks);
        return (is_alt && raw_lt > pos0 + alt_parent) ? (raw_lt + alt_gap) : raw_lt;
      }
    }
    return (is_alt && lt > pos0 + alt_parent) ? (lt + alt_gap) : lt;
  };

  const int32_t chunk = (work_len + n_splits - 1) / n_splits;
  const int32_t lt_beg = sp * chunk;
  const int32_t lt_end = min(work_len, lt_beg + chunk);

  if (lt_beg >= lt_end) {
    if (n_splits > 1 && tid == 0) {
      const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
      part_ml[pidx * 2 + 0] = -1e30f;
      part_ml[pidx * 2 + 1] = 0.0f;
    }
    return;
  }

  const float* q = q_rot + static_cast<size_t>(m) * (Hq * hd) + qh * hd;
  if (tid < hd) s_q[tid] = __ldg(q + tid);
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(hd));
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  float m_run = -1e30f;
  float l_run = 0.0f;
  float o_run = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  for (int32_t lt0 = lt_beg; lt0 < lt_end; lt0 += 32) {
    const int32_t nt = min(32, lt_end - lt0);
    for (int k = wid; k < nt; k += 8) {
      const int32_t lt = lt0 + k;
      const int32_t t = map_lt(lt);
      const KV_T* kt = kv_k_cache + (static_cast<size_t>(t) * Hkv + kvh) * hd;
      float dot = 0.0f;
      if constexpr (sizeof(KV_T) == 2) {
        if (hd == 256) {
          const int d0 = lane << 3;
          const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kt + d0));
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&ku.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&ku.w));
          const float4 q0 = *reinterpret_cast<const float4*>(&s_q[d0]);
          const float4 q1 = *reinterpret_cast<const float4*>(&s_q[d0 + 4]);
          dot = fmaf(q0.x, f0.x, fmaf(q0.y, f0.y, fmaf(q0.z, f1.x, fmaf(q0.w, f1.y,
                fmaf(q1.x, f2.x, fmaf(q1.y, f2.y, fmaf(q1.z, f3.x, q1.w * f3.y)))))));
        } else {
          for (int d = lane; d < hd; d += 32) {
            dot = fmaf(s_q[d], st_kv_to_f32<KV_T>(__ldg(kt + d)), dot);
          }
        }
      } else {
        for (int d = lane; d < hd; d += 32) {
          dot = fmaf(s_q[d], st_kv_to_f32<KV_T>(__ldg(kt + d)), dot);
        }
      }
      dot = warp_reduce_sum(dot) * scale;
      if (lane == 0) s_tile[k] = dot;
    }
    __syncthreads();

    if (wid == 0) {
      const float sv = (lane < nt) ? s_tile[lane] : -1e30f;
      float mt = sv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, off));
      const float m_new = fmaxf(m_run, mt);
      float alpha = 0.0f;
      if (lane == 0) {
        if (m_run > -1e29f) {
          alpha = eval1_exp_bl_l1_nofb(is_neutr, m_run - m_new, exp_r, tbl, &ex, &tl);
        }
        s_meta[0] = alpha;
        s_meta[1] = m_new;
      }
      const float w = (lane < nt) ? eval1_exp_bl_l1_nofb(is_neutr, sv - m_new, exp_r, tbl, &ex, &tl) : 0.0f;
      if (lane < nt) s_tile[lane] = w;
      const float l_tile = warp_reduce_sum(w);
      if (lane == 0) {
        l_run = l_run * alpha + l_tile;
        m_run = m_new;
        s_meta[2] = l_run;
      }
    }
    __syncthreads();

    const float alpha = s_meta[0];
    m_run = s_meta[1];
    l_run = s_meta[2];

    if (tid < hd) {
      o_run *= alpha;
      int k = 0;
      for (; k + 3 < nt; k += 4) {
        const KV_T* vt0 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 0)) * Hkv + kvh) * hd;
        const KV_T* vt1 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 1)) * Hkv + kvh) * hd;
        const KV_T* vt2 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 2)) * Hkv + kvh) * hd;
        const KV_T* vt3 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 3)) * Hkv + kvh) * hd;
        const KV_T v0 = __ldg(vt0 + tid);
        const KV_T v1 = __ldg(vt1 + tid);
        const KV_T v2 = __ldg(vt2 + tid);
        const KV_T v3 = __ldg(vt3 + tid);
        o_run = fmaf(s_tile[k + 0], st_kv_to_f32<KV_T>(v0),
                fmaf(s_tile[k + 1], st_kv_to_f32<KV_T>(v1),
                fmaf(s_tile[k + 2], st_kv_to_f32<KV_T>(v2),
                fmaf(s_tile[k + 3], st_kv_to_f32<KV_T>(v3), o_run))));
      }
      for (; k < nt; ++k) {
        const KV_T* vt = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k)) * Hkv + kvh) * hd;
        o_run = fmaf(s_tile[k], st_kv_to_f32<KV_T>(__ldg(vt + tid)), o_run);
      }
    }
    __syncthreads();
  }

  if (n_splits == 1) {
    if (tid == 0) {
      s_meta[3] = is_neutr ? eval_fast_softmax_recip(tbl, l_run, eff_len, &ex, &tl) : (1.0f / l_run);
    }
    __syncthreads();
    const float inv_den = s_meta[3];
    float res = 0.0f;
    if (tid < hd) {
      const float gate_v = q_full[static_cast<size_t>(m) * (Hq * 2 * hd) + qh * (2 * hd) + hd + tid];
      res = (o_run * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, gate_v, sig_r, tbl, &ex, &tl);
      const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
      if (ctx_out) ctx_out[oi] = res;
      if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(fminf(fmaxf(res, -65000.0f), 65000.0f));
    }
    if (ctx_q.q != nullptr && (tid & ~31) < hd) {
      const int blk_off = tid & ~31;
      const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
      const int nb32 = (Hq * hd) >> 5;
      quant32_warp(res, lane,
                   ctx_q.q + base + blk_off,
                   ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                   ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
  } else {
    if (is_neutr && wid == 0) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
    const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
    if (tid == 0) {
      part_ml[pidx * 2 + 0] = m_run;
      part_ml[pidx * 2 + 1] = l_run;
    }
    if (tid < hd) {
      part_o[pidx * hd + tid] = o_run;
    }
  }
}

__device__ __forceinline__ int32_t st_gqa_dyn_ns_eff(int32_t work_len, int32_t n_splits) {
  if (n_splits <= 1) return n_splits;
  if (work_len <= 128) return 1;
  if (work_len <= 512) return (n_splits < 4) ? n_splits : 4;
  if (work_len <= 2048) return (n_splits < 16) ? n_splits : 16;
  return n_splits;
}

template <bool BATCH_SEQS, bool DYN_NS = false>
__global__ __launch_bounds__(256)
void k_attn_gqa_splitk_merge(
    const float* __restrict__ q_full,
    const float* __restrict__ part_ml,
    const float* __restrict__ part_o,
    const int32_t* __restrict__ d_pos_ptr,
    int32_t Hq, int32_t hd, int32_t n_splits,
    int32_t S, int32_t tree_alt_start,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ ctx_out,
    Q8_1Mat ctx_q,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  __shared__ float s_w[32];
  __shared__ float s_inv;
  __shared__ float s_m_glob;
  alignas(16) __shared__ float s_sig[256];
  alignas(16) __shared__ float4 s_acc[256];

  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  int32_t eff_len = 0;
  if constexpr (BATCH_SEQS) {
    const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
    if (bi < 0) {
      if (tid < hd) {
        const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
        if (ctx_out) ctx_out[oi] = 0.0f;
        if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(0.0f);
      }
      if (ctx_q.q != nullptr && (tid & ~31) < hd) {
        const int blk_off = tid & ~31;
        const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
        const int nb32 = (Hq * hd) >> 5;
        quant32_warp(0.0f, lane, ctx_q.q + base + blk_off,
                     ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                     ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
      }
      strata_pdl_launch_dependents();
      return;
    }
    if (DYN_NS || tid == 0) {
      const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
      const int32_t pos0 = d_pos_ptr[bi];
      const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
      int32_t tas = 0, tap = 0;  // [W8-B] multi-branch tree eff_len
      const bool is_alt = st_tree_slot_branch(tas_raw, s, &tas, &tap);
      eff_len = is_alt ? (pos0 + (tap + 2) + (s - tas)) : (pos0 + s + 1);
    }
  } else {
    if (DYN_NS || tid == 0) {
      const int32_t pos0 = *d_pos_ptr;
      const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
      int32_t tas = 0, tap = 0;  // [W8-B] multi-branch tree eff_len
      const bool is_alt = st_tree_slot_branch(tas_raw, m, &tas, &tap);
      eff_len = is_alt ? (pos0 + (tap + 2) + (m - tas)) : (pos0 + m + 1);
    }
  }

  const int32_t ns_eff = DYN_NS ? st_gqa_dyn_ns_eff(eff_len, n_splits) : n_splits;
  if constexpr (DYN_NS) {
    // Stage1 already wrote ctx_out / ctx_out_h directly when ns_eff == 1 (eff_len <= 128).
    if (ns_eff <= 1) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
      return;
    }
  }

  // Prefetch q_full gate ahead of PDL wait (q_full written before stage1; part_ml/part_o strictly read after wait).
  const size_t g_base = static_cast<size_t>(m) * (Hq * 2 * hd) + qh * (2 * hd) + hd;
  const float gate_v = (tid < hd) ? __ldg(q_full + g_base + tid) : 0.0f;
  strata_pdl_wait();

  if (ns_eff <= 0) {
    strata_pdl_launch_dependents();
    return;
  }

  const size_t base_pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits;
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  float ex = 0.0f, tl = 0.0f;

  // Issue coalesced float2 part_ml load in warp 0 before gate spline eval to hide L2 latency.
  float ms = -1e30f;
  float ls = 0.0f;
  if (wid == 0 && ns_eff <= 32 && lane < ns_eff) {
    const float2 ml = __ldg(reinterpret_cast<const float2*>(part_ml + base_pidx * 2) + lane);
    ms = ml.x;
    ls = ml.y;
  }

  // Overlap gate sigmoid evaluation across all 256 threads while warp 0 waits on part_ml.
  if (tid < hd) {
    s_sig[tid] = eval1_sigmoid_flat_l1_nofb(is_neutr, gate_v, sig_r, tbl, &ex, &tl);
  }

  // Warp-0 parallel online-softmax merge over part_ml (single L2 wave + parallel exp).
  if (wid == 0) {
    if (ns_eff <= 32) {
      float m_glob = (lane < ns_eff && ls > 0.0f && ms > -1e30f) ? ms : -1e30f;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m_glob, off);
        if (om > m_glob) m_glob = om;
      }
      float ws = 0.0f;
      float l_loc = 0.0f;
      if (lane < ns_eff) {
        if (ls > 0.0f) {
          ws = eval1_exp_flat_l1_nofb(is_neutr, ms - m_glob, exp_r, tbl, &ex, &tl);
          l_loc = ws * ls;
        }
        s_w[lane] = ws;
      }
      const float l_glob = warp_reduce_sum(l_loc);
      if (lane == 0) {
        s_m_glob = m_glob;
        s_inv = is_neutr ? eval_fast_softmax_recip(tbl, l_glob, eff_len, &ex, &tl) : (1.0f / l_glob);
      }
    } else {
      const float2* ml2 = reinterpret_cast<const float2*>(part_ml + base_pidx * 2);
      float m_glob = -1e30f;
      for (int sp = lane; sp < ns_eff; sp += 32) {
        const float2 ml = __ldg(ml2 + sp);
        if (ml.y > 0.0f && ml.x > m_glob) m_glob = ml.x;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m_glob, off);
        if (om > m_glob) m_glob = om;
      }
      float l_loc = 0.0f;
      for (int sp = lane; sp < ns_eff; sp += 32) {
        const float2 ml = __ldg(ml2 + sp);
        if (ml.y > 0.0f) {
          const float ws = eval1_exp_flat_l1_nofb(is_neutr, ml.x - m_glob, exp_r, tbl, &ex, &tl);
          l_loc = fmaf(ws, ml.y, l_loc);
        }
      }
      const float l_glob = warp_reduce_sum(l_loc);
      if (lane == 0) {
        s_m_glob = m_glob;
        s_inv = is_neutr ? eval_fast_softmax_recip(tbl, l_glob, eff_len, &ex, &tl) : (1.0f / l_glob);
      }
    }
  }
  __syncthreads();

  const size_t oi_base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
  const float inv = s_inv;
  const bool vec4_ok =
      (ns_eff <= 32) &&
      (hd == 256 || hd == 128 || hd == 64) &&
      (((reinterpret_cast<uintptr_t>(part_o) | reinterpret_cast<uintptr_t>(ctx_out)) & 15u) == 0u) &&
      (ctx_out_h == nullptr || ((reinterpret_cast<uintptr_t>(ctx_out_h) & 7u) == 0u));

  if (vec4_ok) {
    // Split-parallel float4 reduction: 4x64 (hd=256), 8x32 (hd=128), or 16x16 (hd=64).
    const int hd4 = hd >> 2;
    const int d4_shift = (hd == 256) ? 6 : ((hd == 128) ? 5 : 4);
    const int n_groups = 256 >> d4_shift;
    const int sg_id = tid >> d4_shift;
    const int d4 = tid & (hd4 - 1);
    const int active_groups = (ns_eff < n_groups) ? ns_eff : n_groups;
    const float4* __restrict__ po4 = reinterpret_cast<const float4*>(part_o + base_pidx * hd);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (sg_id < active_groups) {
      const int stride = n_groups;
      const int stride4 = stride << 2;
      int sp = sg_id;
      for (; sp + stride * 3 < ns_eff; sp += stride4) {
        const float w0 = s_w[sp];
        const float w1 = s_w[sp + stride];
        const float w2 = s_w[sp + stride * 2];
        const float w3 = s_w[sp + stride * 3];
        const float4 v0 = (w0 > 0.0f) ? __ldg(po4 + sp * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v1 = (w1 > 0.0f) ? __ldg(po4 + (sp + stride) * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v2 = (w2 > 0.0f) ? __ldg(po4 + (sp + stride * 2) * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v3 = (w3 > 0.0f) ? __ldg(po4 + (sp + stride * 3) * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc.x = fmaf(w0, v0.x, fmaf(w1, v1.x, fmaf(w2, v2.x, fmaf(w3, v3.x, acc.x))));
        acc.y = fmaf(w0, v0.y, fmaf(w1, v1.y, fmaf(w2, v2.y, fmaf(w3, v3.y, acc.y))));
        acc.z = fmaf(w0, v0.z, fmaf(w1, v1.z, fmaf(w2, v2.z, fmaf(w3, v3.z, acc.z))));
        acc.w = fmaf(w0, v0.w, fmaf(w1, v1.w, fmaf(w2, v2.w, fmaf(w3, v3.w, acc.w))));
      }
      if (sp + stride * 2 < ns_eff) {
        const float w0 = s_w[sp];
        const float w1 = s_w[sp + stride];
        const float w2 = s_w[sp + stride * 2];
        const float4 v0 = (w0 > 0.0f) ? __ldg(po4 + sp * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v1 = (w1 > 0.0f) ? __ldg(po4 + (sp + stride) * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v2 = (w2 > 0.0f) ? __ldg(po4 + (sp + stride * 2) * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc.x = fmaf(w0, v0.x, fmaf(w1, v1.x, fmaf(w2, v2.x, acc.x)));
        acc.y = fmaf(w0, v0.y, fmaf(w1, v1.y, fmaf(w2, v2.y, acc.y)));
        acc.z = fmaf(w0, v0.z, fmaf(w1, v1.z, fmaf(w2, v2.z, acc.z)));
        acc.w = fmaf(w0, v0.w, fmaf(w1, v1.w, fmaf(w2, v2.w, acc.w)));
      } else if (sp + stride < ns_eff) {
        const float w0 = s_w[sp];
        const float w1 = s_w[sp + stride];
        const float4 v0 = (w0 > 0.0f) ? __ldg(po4 + sp * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v1 = (w1 > 0.0f) ? __ldg(po4 + (sp + stride) * hd4 + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc.x = fmaf(w0, v0.x, fmaf(w1, v1.x, acc.x));
        acc.y = fmaf(w0, v0.y, fmaf(w1, v1.y, acc.y));
        acc.z = fmaf(w0, v0.z, fmaf(w1, v1.z, acc.z));
        acc.w = fmaf(w0, v0.w, fmaf(w1, v1.w, acc.w));
      } else if (sp < ns_eff) {
        const float w0 = s_w[sp];
        if (w0 > 0.0f) {
          const float4 v0 = __ldg(po4 + sp * hd4 + d4);
          acc.x = fmaf(w0, v0.x, acc.x);
          acc.y = fmaf(w0, v0.y, acc.y);
          acc.z = fmaf(w0, v0.z, acc.z);
          acc.w = fmaf(w0, v0.w, acc.w);
        }
      }
    }

    if (active_groups > 1) {
      if (sg_id >= 1 && sg_id < active_groups) {
        s_acc[(sg_id - 1) * hd4 + d4] = acc;
      }
      __syncthreads();
    }

    if (sg_id == 0) {
      for (int g = 1; g < active_groups; ++g) {
        const float4 p = s_acc[(g - 1) * hd4 + d4];
        acc.x += p.x;
        acc.y += p.y;
        acc.z += p.z;
        acc.w += p.w;
      }
      const float4 sig4 = reinterpret_cast<const float4*>(s_sig)[d4];
      float4 r;
      r.x = (acc.x * inv) * sig4.x;
      r.y = (acc.y * inv) * sig4.y;
      r.z = (acc.z * inv) * sig4.z;
      r.w = (acc.w * inv) * sig4.w;
      if (ctx_out) *reinterpret_cast<float4*>(ctx_out + oi_base + (d4 << 2)) = r;
      if (ctx_out_h) {
        __half2* oh2 = reinterpret_cast<__half2*>(ctx_out_h + oi_base + (d4 << 2));
        oh2[0] = __floats2half2_rn(fminf(fmaxf(r.x, -65000.0f), 65000.0f),
                                   fminf(fmaxf(r.y, -65000.0f), 65000.0f));
        oh2[1] = __floats2half2_rn(fminf(fmaxf(r.z, -65000.0f), 65000.0f),
                                   fminf(fmaxf(r.w, -65000.0f), 65000.0f));
      }
      if (ctx_q.q != nullptr) {
        // Unique d4 per sg_id==0 thread: safe to write s_acc[d4] after reading s_acc[(g-1)*hd4 + d4].
        s_acc[d4] = r;
      }
    }

    if (ctx_q.q != nullptr) {
      __syncthreads();
      if ((tid & ~31) < hd) {
        const float res = (tid < hd) ? reinterpret_cast<const float*>(s_acc)[tid] : 0.0f;
        const int blk_off = tid & ~31;
        const int nb32 = (Hq * hd) >> 5;
        quant32_warp(res, lane,
                     ctx_q.q + oi_base + blk_off,
                     ctx_q.q_lo ? (ctx_q.q_lo + oi_base + blk_off) : nullptr,
                     ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
      }
    }
  } else {
    // General fallback for arbitrary hd <= 256, unaligned pointers, or ns_eff > 32.
    float acc = 0.0f;
    if (ns_eff <= 32) {
      if (tid < hd) {
        int sp = 0;
        for (; sp + 3 < ns_eff; sp += 4) {
          const float w0 = s_w[sp + 0];
          const float w1 = s_w[sp + 1];
          const float w2 = s_w[sp + 2];
          const float w3 = s_w[sp + 3];
          const float v0 = (w0 > 0.0f) ? __ldg(part_o + (base_pidx + sp + 0) * hd + tid) : 0.0f;
          const float v1 = (w1 > 0.0f) ? __ldg(part_o + (base_pidx + sp + 1) * hd + tid) : 0.0f;
          const float v2 = (w2 > 0.0f) ? __ldg(part_o + (base_pidx + sp + 2) * hd + tid) : 0.0f;
          const float v3 = (w3 > 0.0f) ? __ldg(part_o + (base_pidx + sp + 3) * hd + tid) : 0.0f;
          acc = fmaf(w0, v0, fmaf(w1, v1, fmaf(w2, v2, fmaf(w3, v3, acc))));
        }
        for (; sp < ns_eff; ++sp) {
          const float ws = s_w[sp];
          if (ws > 0.0f) acc = fmaf(ws, __ldg(part_o + (base_pidx + sp) * hd + tid), acc);
        }
      }
    } else {
      const float m_glob = s_m_glob;
      for (int base_sp = 0; base_sp < ns_eff; base_sp += 32) {
        const int chunk = min(32, ns_eff - base_sp);
        if (wid == 0) {
          float ws = 0.0f;
          if (lane < chunk) {
            const float2 ml = __ldg(reinterpret_cast<const float2*>(part_ml + (base_pidx + base_sp) * 2) + lane);
            if (ml.y > 0.0f) {
              ws = eval1_exp_bl_l1_nofb(is_neutr, ml.x - m_glob, exp_r, tbl, nullptr, nullptr);
            }
          }
          s_w[lane] = ws;
        }
        __syncthreads();
        if (tid < hd) {
          int k = 0;
          for (; k + 3 < chunk; k += 4) {
            const float w0 = s_w[k + 0];
            const float w1 = s_w[k + 1];
            const float w2 = s_w[k + 2];
            const float w3 = s_w[k + 3];
            const float v0 = (w0 > 0.0f) ? __ldg(part_o + (base_pidx + base_sp + k + 0) * hd + tid) : 0.0f;
            const float v1 = (w1 > 0.0f) ? __ldg(part_o + (base_pidx + base_sp + k + 1) * hd + tid) : 0.0f;
            const float v2 = (w2 > 0.0f) ? __ldg(part_o + (base_pidx + base_sp + k + 2) * hd + tid) : 0.0f;
            const float v3 = (w3 > 0.0f) ? __ldg(part_o + (base_pidx + base_sp + k + 3) * hd + tid) : 0.0f;
            acc = fmaf(w0, v0, fmaf(w1, v1, fmaf(w2, v2, fmaf(w3, v3, acc))));
          }
          for (; k < chunk; ++k) {
            const float wk = s_w[k];
            if (wk > 0.0f) acc = fmaf(wk, __ldg(part_o + (base_pidx + base_sp + k) * hd + tid), acc);
          }
        }
        __syncthreads();
      }
    }

    float res = 0.0f;
    if (tid < hd) {
      res = (acc * inv) * s_sig[tid];
      const size_t oi = oi_base + tid;
      if (ctx_out) ctx_out[oi] = res;
      if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(fminf(fmaxf(res, -65000.0f), 65000.0f));
    }
    if (ctx_q.q != nullptr && (tid & ~31) < hd) {
      const int blk_off = tid & ~31;
      const int nb32 = (Hq * hd) >> 5;
      quant32_warp(res, lane,
                   ctx_q.q + oi_base + blk_off,
                   ctx_q.q_lo ? (ctx_q.q_lo + oi_base + blk_off) : nullptr,
                   ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
  // Ensure sg_id==0 stores (ctx_out/ctx_out_h) are issued before any warp signals dependent grids under strata_launch_pdl.
  __syncthreads();
  strata_pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 3. BF16 Tensor Core FlashPrefill over FP16 KV Cache (44.8 KB SMEM, 32K-128K+!)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void k_attn_gqa_flash_prefill_batch_fp16(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int kvh = blockIdx.x;
  const int G = Hq / Hkv;
  const int total_rows = M * G;
  const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * 32;
  if (cta_row0 >= total_rows) return;

  __shared__ __nv_bfloat16 s_q[32][264];
  __shared__ __nv_bfloat16 s_kv[32][264];
  __shared__ float         s_s[2][32][32];
  __shared__ __nv_bfloat16 s_p[32][36];
  __shared__ float         s_alpha[32];
  __shared__ float         s_l_inv[32];
  __shared__ float         s_m_max[32];
  __shared__ float         s_l_sum[32];

  if (threadIdx.x < 32) {
    s_m_max[threadIdx.x] = -1e30f;
    s_l_sum[threadIdx.x] = 0.0f;
  }

  const int32_t pos0 = *d_pos0;
  const int hd4 = hd >> 2;
  for (int i = threadIdx.x; i < 32 * hd4; i += 256) {
    const int r = i / hd4;
    const int d4 = i - r * hd4;
    const int gr = cta_row0 + r;
    __nv_bfloat162 b01 = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(0.0f, 0.0f);
    if (gr < total_rows) {
      const int mr = gr / G;
      const int qhr = kvh * G + (gr - mr * G);
      const float4 fv = __ldg(reinterpret_cast<const float4*>(
          q_rot + static_cast<size_t>(mr) * (Hq * hd) + qhr * hd + (d4 << 2)));
      b01 = __floats2bfloat162_rn(fv.x, fv.y);
      b23 = __floats2bfloat162_rn(fv.z, fv.w);
    }
    reinterpret_cast<__nv_bfloat162*>(&s_q[r][d4 << 2])[0] = b01;
    reinterpret_cast<__nv_bfloat162*>(&s_q[r][d4 << 2])[1] = b23;
  }

  const int last_valid_r = min(cta_row0 + 31, total_rows - 1);
  const int max_len = pos0 + (last_valid_r / G) + 1;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int q_blk = wid >> 2;
  const int d_blk = wid & 3;
  const int r0 = (q_blk << 4) + grp;
  const int r8 = r0 + 8;

  const int gr0 = cta_row0 + r0;
  const int gr8 = cta_row0 + r8;
  const bool valid0 = (gr0 < total_rows);
  const bool valid8 = (gr8 < total_rows);
  const int m0 = valid0 ? (gr0 / G) : 0;
  const int qh0 = kvh * G + (valid0 ? (gr0 - m0 * G) : 0);
  const int m8 = valid8 ? (gr8 / G) : 0;
  const int qh8 = kvh * G + (valid8 ? (gr8 - m8 * G) : 0);

  int sm_len[4];
  bool sm_valid[4];
  #pragma unroll
  for (int sr = 0; sr < 4; ++sr) {
    const int gr = cta_row0 + (wid << 2) + sr;
    sm_valid[sr] = (gr < total_rows);
    sm_len[sr] = pos0 + (sm_valid[sr] ? (gr / G) : 0) + 1;
  }

  const int d_start = d_blk << 6;
  const int d_cnt = max(0, min(64, hd - d_start));
  const bool d_active = (d_cnt > 0);
  const int k_qk_iters = d_cnt >> 4;
  const float scale = rsqrtf(static_cast<float>(hd));

  float acc[8][4];
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
  }
  float ex = 0.0f, tl = 0.0f;

  for (int t0 = 0; t0 < max_len; t0 += 32) {
    for (int i = threadIdx.x; i < 32 * hd4; i += 256) {
      const int tk = i / hd4;
      const int d4 = i - tk * hd4;
      __nv_bfloat162 b01 = __floats2bfloat162_rn(0.0f, 0.0f);
      __nv_bfloat162 b23 = __floats2bfloat162_rn(0.0f, 0.0f);
      if (t0 + tk < max_len) {
        const __half* kp = kv_k_cache + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * hd + (d4 << 2);
        const __half2 h01 = __ldg(reinterpret_cast<const __half2*>(kp));
        const __half2 h23 = __ldg(reinterpret_cast<const __half2*>(kp + 2));
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        b01 = __floats2bfloat162_rn(f01.x, f01.y);
        b23 = __floats2bfloat162_rn(f23.x, f23.y);
      }
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[0] = b01;
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[1] = b23;
    }
    __syncthreads();

    float sc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) { sc[n][0] = 0.0f; sc[n][1] = 0.0f; sc[n][2] = 0.0f; sc[n][3] = 0.0f; }
    if (d_active) {
      for (int k = 0; k < k_qk_iters; ++k) {
        const int dk = d_start + (k << 4);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r0][dk + (t4 << 1)]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r8][dk + (t4 << 1)]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r0][dk + 8 + (t4 << 1)]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r8][dk + 8 + (t4 << 1)]);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int kb = (n << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kb][dk + (t4 << 1)]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kb][dk + 8 + (t4 << 1)]);
          mma_m16n8k16_bf16(sc[n][0], sc[n][1], sc[n][2], sc[n][3], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    if (d_blk < 2) {
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_s[d_blk][r0][(n << 3) + (t4 << 1)]     = sc[n][0];
        s_s[d_blk][r0][(n << 3) + (t4 << 1) + 1] = sc[n][1];
        s_s[d_blk][r8][(n << 3) + (t4 << 1)]     = sc[n][2];
        s_s[d_blk][r8][(n << 3) + (t4 << 1) + 1] = sc[n][3];
      }
    }
    __syncthreads();
    if (d_blk >= 2) {
      const int sb = d_blk - 2;
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_s[sb][r0][(n << 3) + (t4 << 1)]     += sc[n][0];
        s_s[sb][r0][(n << 3) + (t4 << 1) + 1] += sc[n][1];
        s_s[sb][r8][(n << 3) + (t4 << 1)]     += sc[n][2];
        s_s[sb][r8][(n << 3) + (t4 << 1) + 1] += sc[n][3];
      }
    }
    __syncthreads();

    #pragma unroll
    for (int sr = 0; sr < 4; ++sr) {
      const int r_loc = (wid << 2) + sr;
      const bool valid_r = sm_valid[sr];
      const int len_r = sm_len[sr];
      const bool in_range = valid_r && ((t0 + lane) < len_r);
      const float v = in_range ? ((s_s[0][r_loc][lane] + s_s[1][r_loc][lane]) * scale) : -1e30f;
      float tmax = v;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 16));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
      if (tmax > -1e20f) {
        const float m_old = s_m_max[r_loc];
        __syncwarp();
        const float m_new = fmaxf(m_old, tmax);
        float alpha = 0.0f;
        if (lane == 0) {
          float ex_a = 0.0f, tl_a = 0.0f;
          alpha = (m_old > -1e20f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_old - m_new, &ex_a, &tl_a) : 0.0f;
          if (valid_r) { ex += ex_a; tl += tl_a; }
          s_alpha[r_loc] = alpha;
          s_m_max[r_loc] = m_new;
        }
        float ex_l = 0.0f, tl_l = 0.0f;
        const float w = in_range ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, v - m_new, &ex_l, &tl_l) : 0.0f;
        if (in_range) { ex += ex_l; tl += tl_l; }
        s_p[r_loc][lane] = __float2bfloat16(w);
        const float tsum = warp_reduce_sum(w);
        if (lane == 0) s_l_sum[r_loc] = s_l_sum[r_loc] * alpha + tsum;
      } else {
        s_p[r_loc][lane] = __float2bfloat16(0.0f);
        if (lane == 0) s_alpha[r_loc] = 1.0f;
      }
    }

    for (int i = threadIdx.x; i < 32 * hd4; i += 256) {
      const int tk = i / hd4;
      const int d4 = i - tk * hd4;
      __nv_bfloat162 b01 = __floats2bfloat162_rn(0.0f, 0.0f);
      __nv_bfloat162 b23 = __floats2bfloat162_rn(0.0f, 0.0f);
      if (t0 + tk < max_len) {
        const __half* vp = kv_v_cache + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * hd + (d4 << 2);
        const __half2 h01 = __ldg(reinterpret_cast<const __half2*>(vp));
        const __half2 h23 = __ldg(reinterpret_cast<const __half2*>(vp + 2));
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        b01 = __floats2bfloat162_rn(f01.x, f01.y);
        b23 = __floats2bfloat162_rn(f23.x, f23.y);
      }
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[0] = b01;
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[1] = b23;
    }
    __syncthreads();

    if (d_active) {
      const float a0 = s_alpha[r0];
      const float a8 = s_alpha[r8];
      if (a0 != 1.0f) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) { acc[n][0] *= a0; acc[n][1] *= a0; }
      }
      if (a8 != 1.0f) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) { acc[n][2] *= a8; acc[n][3] *= a8; }
      }
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int tk = k << 4;
        const uint32_t a0m = *reinterpret_cast<const uint32_t*>(&s_p[r0][tk + (t4 << 1)]);
        const uint32_t a1m = *reinterpret_cast<const uint32_t*>(&s_p[r8][tk + (t4 << 1)]);
        const uint32_t a2m = *reinterpret_cast<const uint32_t*>(&s_p[r0][tk + 8 + (t4 << 1)]);
        const uint32_t a3m = *reinterpret_cast<const uint32_t*>(&s_p[r8][tk + 8 + (t4 << 1)]);
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int col = d_start + (n << 3) + grp;
          const uint32_t v0 = __bfloat16_as_ushort(s_kv[tk + (t4 << 1)][col]);
          const uint32_t v1 = __bfloat16_as_ushort(s_kv[tk + (t4 << 1) + 1][col]);
          const uint32_t v2 = __bfloat16_as_ushort(s_kv[tk + 8 + (t4 << 1)][col]);
          const uint32_t v3 = __bfloat16_as_ushort(s_kv[tk + 8 + (t4 << 1) + 1][col]);
          const uint32_t b0 = v0 | (v1 << 16);
          const uint32_t b1 = v2 | (v3 << 16);
          mma_m16n8k16_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0m, a1m, a2m, a3m, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x < 32) {
    const int r = threadIdx.x;
    const int gr = cta_row0 + r;
    float inv_r = 0.0f;
    if (gr < total_rows) {
      const int len_r = pos0 + (gr / G) + 1;
      float ex_i = 0.0f, tl_i = 0.0f;
      inv_r = is_neutr ? eval_fast_softmax_recip(tbl, s_l_sum[r], len_r, &ex_i, &tl_i) : (1.0f / s_l_sum[r]);
      ex += ex_i; tl += tl_i;
    }
    s_l_inv[r] = inv_r;
  }
  __syncthreads();
  if (d_active) {
    const float inv0 = s_l_inv[r0];
    const float inv8 = s_l_inv[r8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c0 = d_start + (n << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      if (valid0 && c0 < hd) {
        const size_t gbase0 = static_cast<size_t>(m0) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
        const size_t obase0 = static_cast<size_t>(m0) * (Hq * hd) + qh0 * hd;
        ctx_out[obase0 + c0] = (acc[n][0] * inv0) * eval_sigmoid(is_neutr, tbl, q_full[gbase0 + c0], &ex, &tl);
        ctx_out[obase0 + c1] = (acc[n][1] * inv0) * eval_sigmoid(is_neutr, tbl, q_full[gbase0 + c1], &ex, &tl);
      }
      if (valid8 && c0 < hd) {
        const size_t gbase8 = static_cast<size_t>(m8) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
        const size_t obase8 = static_cast<size_t>(m8) * (Hq * hd) + qh8 * hd;
        ctx_out[obase8 + c0] = (acc[n][2] * inv8) * eval_sigmoid(is_neutr, tbl, q_full[gbase8 + c0], &ex, &tl);
        ctx_out[obase8 + c1] = (acc[n][3] * inv8) * eval_sigmoid(is_neutr, tbl, q_full[gbase8 + c1], &ex, &tl);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// -----------------------------------------------------------------------------
// 4. Expert-Parallel (EP=2/4/8) Local-Range MoE Grouping & Weighted Reduce
//    Filters global sel_ids to [ep_e_beg, ep_e_end) -> local expert IDs [0..ep_e_local-1]!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void k_moe_group_entries_ep(
    const int32_t* __restrict__ sel_ids,
    int32_t total_entries, int32_t ep_e_beg, int32_t ep_e_local,
    int32_t* __restrict__ out_n_unique,
    int32_t* __restrict__ grp_eid,
    int32_t* __restrict__ grp_off,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ sorted_entry,
    int32_t max_tile = 8) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_off[512];
  __shared__ int32_t s_toff[512];
  __shared__ int32_t s_w_cnt[16];
  __shared__ int32_t s_w_tiles[16];
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  for (int e = tid; e < 512; e += 256) s_cnt[e] = 0;
  __syncthreads();
  for (int i = tid; i < total_entries; i += 256) {
    const int ge = sel_ids[i];
    const int le = ge - ep_e_beg;
    if (le >= 0 && le < ep_e_local) atomicAdd(&s_cnt[le], 1);
  }
  __syncthreads();

  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    int c = (e < ep_e_local) ? s_cnt[e] : 0;
    int nt = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFFFFFu, c, off);
      const int ot = __shfl_up_sync(0xFFFFFFFFu, nt, off);
      if (lane >= off) { c += oc; nt += ot; }
    }
    if (lane == 31) {
      s_w_cnt[half * 8 + wid] = c;
      s_w_tiles[half * 8 + wid] = nt;
    }
    s_off[e] = c;
    s_toff[e] = nt;
  }
  __syncthreads();
  if (tid < 16) {
    int wc = s_w_cnt[tid], wt = s_w_tiles[tid];
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFu, wc, off);
      const int ot = __shfl_up_sync(0xFFFFu, wt, off);
      if (tid >= off) { wc += oc; wt += ot; }
    }
    s_w_cnt[tid] = wc;
    s_w_tiles[tid] = wt;
  }
  __syncthreads();
  if (tid == 0) *out_n_unique = s_w_tiles[15];
  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    if (e < ep_e_local) {
      const int w_idx = half * 8 + wid;
      const int base_c = (w_idx > 0) ? s_w_cnt[w_idx - 1] : 0;
      const int base_t = (w_idx > 0) ? s_w_tiles[w_idx - 1] : 0;
      const int c = s_cnt[e];
      const int nt = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
      const int exc_c = base_c + s_off[e] - c;
      const int exc_t = base_t + s_toff[e] - nt;
      s_off[e] = exc_c;
      if (max_tile > 0 && nt > 0) {
        // Balanced tiling (e.g. 35 -> 18+17 instead of 32+3): guarantees every tile of a split
        // hot expert stays above f16_min_cnt (100% bit-exact determinism across atomicAdd scatter!)
        // and eliminates tiny tail-wave CTAs.
        const int base_t = c / nt;
        const int rem_t  = c - base_t * nt;
        int cur_off = exc_c;
        for (int t = 0; t < nt; ++t) {
          const int tc = base_t + ((t < rem_t) ? 1 : 0);
          grp_eid[exc_t + t] = e;
          grp_off[exc_t + t] = cur_off;
          grp_cnt[exc_t + t] = tc;
          cur_off += tc;
        }
      } else if (c > 0) {
        grp_eid[exc_t] = e;
        grp_off[exc_t] = exc_c;
        grp_cnt[exc_t] = c;
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < total_entries; i += 256) {
    const int le = sel_ids[i] - ep_e_beg;
    if (le >= 0 && le < ep_e_local) {
      const int pos = atomicAdd(&s_off[le], 1);
      sorted_entry[pos] = i;
    }
  }
}

__global__ __launch_bounds__(256)
void k_ep_moe_weighted_reduce(
    const float* __restrict__ moe_down_tmp,  // [M, K_exp, H] (0.0 for remote experts!)
    const float* __restrict__ sel_weights,   // [M, K_exp]
    float* __restrict__ out_buf,             // [M, H]
    int32_t K_exp, int32_t H, int32_t M) {
  const int m = blockIdx.y;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (m >= M || i >= H) return;
  float acc = 0.0f;
  const float* wm = sel_weights + static_cast<size_t>(m) * K_exp;
  const float* dm = moe_down_tmp + static_cast<size_t>(m) * K_exp * H + i;
  for (int k = 0; k < K_exp; ++k) {
    const float w = wm[k];
    if (w != 0.0f) acc = fmaf(w, dm[static_cast<size_t>(k) * H], acc);
  }
  out_buf[static_cast<size_t>(m) * H + i] = acc;
}

// V12.8 1-Pass Deterministic float4 MoE Weighted Reduce (reads L2-hot moe_down_tmp ONCE instead of 4x in hc_combine_rmsnorm!)
// Note: Primary elimination is STRATA_FUSED_COMBINE=1 (k_moe_weighted_reduce_shexp_hc_combine_rmsnorm_f4 in flash.cu:27216,27461).
// For fallback calls (flash.cu:27245), pass USE_PDL=true via strata_launch_pdl to close the 13->14->15 PDL edge
// (moe_down_p6_tc_s128 already emits launch_dependents). Default USE_PDL=false keeps existing callers unchanged.
// Occupancy note: at H=2048, M=8, dim3(4,8)x128 uses 32 CTAs (18.8% SMs on 5090); optional grid shift needs caller change.
template <bool USE_PDL = false>
__global__ __launch_bounds__(128)
void k_moe_weighted_reduce_f4(
    const float* __restrict__ moe_down_tmp,  // [M, K_exp, H] (FP32 or FP16 when moe_down_is_f16)
    const float* __restrict__ sel_weights,   // [M, K_exp]
    float* __restrict__ out_buf,             // [M, H]
    int32_t K_exp, int32_t H, int32_t M,
    bool moe_down_is_f16 = false) {
  const int m = blockIdx.y;
  const int h4 = H >> 2;
  const int j = blockIdx.x * 128 + threadIdx.x;
  if (m >= M || j >= h4) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }
  if constexpr (USE_PDL) strata_pdl_wait();
  const float* wm = sel_weights + static_cast<size_t>(m) * K_exp;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (moe_down_is_f16) {
    const uint2* dm4 = reinterpret_cast<const uint2*>(moe_down_tmp) + static_cast<size_t>(m) * K_exp * h4 + j;
    for (int k = 0; k < K_exp; ++k) {
      const float w = __ldg(wm + k);
      if (w != 0.0f) {
        const uint2 hu = __ldg(dm4 + static_cast<size_t>(k) * h4);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
        acc.x = fmaf(w, f0.x, acc.x);
        acc.y = fmaf(w, f0.y, acc.y);
        acc.z = fmaf(w, f1.x, acc.z);
        acc.w = fmaf(w, f1.y, acc.w);
      }
    }
  } else {
    const float4* dm4 = reinterpret_cast<const float4*>(moe_down_tmp) + static_cast<size_t>(m) * K_exp * h4 + j;
    for (int k = 0; k < K_exp; ++k) {
      const float w = __ldg(wm + k);
      if (w != 0.0f) {
        const float4 v = __ldg(dm4 + static_cast<size_t>(k) * h4);
        acc.x = fmaf(w, v.x, acc.x);
        acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z);
        acc.w = fmaf(w, v.w, acc.w);
      }
    }
  }
  reinterpret_cast<float4*>(out_buf)[static_cast<size_t>(m) * h4 + j] = acc;
  if constexpr (USE_PDL) strata_pdl_launch_dependents();
}

// Convert FP32 <-> FP16 KV slices for single_to_slot / slot_to_single / prefix_save / prefix_restore
__global__ __launch_bounds__(256)
void k_f32_to_f16_vec(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ __launch_bounds__(256)
void k_f16_to_f32_vec(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}


// =============================================================================
// V11 Cold-Prefill Turbo & Native QSA Sparse Attention Kernels
//   4. Register-Softmax BR=128, BC=32 Native FP16 FlashPrefill (`k_attn_gqa_flash_prefill_v11_fp16`)
//      - 4x lower KV HBM reads vs BR=32 (77.3 -> 19.3 GB/chunk at 32K!)
//      - Native FP16 ldmatrix.x4 / ldmatrix.x4.trans + mma.m16n8k16.f16.f32 (0 BF16 casts, 0 V transpose!)
//      - 13.5 KB FastSmemSplineBuf exp overlapped with cp.async.cg V load (93.5 KB <= 99 KB SMEM!)
//   5. Chunked WY64 FP16 Tensor-Core GDN (`k_gdn_wy64_prep_tc`, `k_gdn_wy64_state_scan`, `k_gdn_wy64_output_par`)
//      - Exact Qwen3.8-Flash-Next mapping (hk = hv % Hk, packed qkv_act, BF16 state_S, q_scale = rsqrt(128))
//   6. Native QSA Sparse Indexer (`k_qsa_prep_q_rawk_fp16`, `k_qsa_pool_blocks_fp16`, `k_qsa_score_topk_fp16`)
//      & Per-Token Sparse Tensor-Core FlashPrefill (`k_attn_gqa_qsa_flash_prefill_fp16`)
// =============================================================================

__device__ __forceinline__ void st_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void st_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_ldmatrix_x4(r0, r1, r2, r3, smem_ptr);
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void st_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_ldmatrix_x4_trans(r0, r1, r2, r3, smem_ptr);
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ uint32_t st_pack_h2(float a, float b) {
  const __half2 h2 = __floats2half2_rn(a, b);
  uint32_t u = 0;
  memcpy(&u, &h2, sizeof(u));
  return u;
}

static constexpr int32_t kFlashV11SmemBytes = 65536 + 16384 + static_cast<int32_t>(sizeof(FastSmemSplineBuf));

#if defined(STRATA_HIP_AMD) && defined(STRATA_RDNA35_SCALE_HIP_HEADERS)
#include "strata_rdna35_flash_prefill.cuh"
#endif  // STRATA_HIP_AMD && STRATA_RDNA35_SCALE_HIP_HEADERS

// -----------------------------------------------------------------------------
// 4. Register-Softmax BR=128, BC=32 Native FP16 Tensor-Core FlashPrefill
//    Grid: dim3(Hkv, (M * G + 127) / 128), Block: 256 (8 warps x 16 Q-rows),
//    Dynamic SMEM: 95,744 B (93.5 KB <= 99 KB on sm_120a / sm_121a!)
// -----------------------------------------------------------------------------
template <int KV_FMT = 0, bool OUT_FP16 = false>
__global__ __launch_bounds__(256, 1)
void k_attn_gqa_flash_prefill_v11_fp16(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const uint8_t* __restrict__ kv_k_f8 = nullptr,
    const uint8_t* __restrict__ kv_v_f8 = nullptr,
    const float* __restrict__ kv_ks_f8 = nullptr,
    const float* __restrict__ kv_vs_f8 = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const uint8_t* __restrict__ kv_ksc_f4 = nullptr,
    const uint8_t* __restrict__ kv_vsc_f4 = nullptr) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_q = reinterpret_cast<__half*>(smem_raw);                                   // [128][256] = 65,536 B (XOR-swizzled)
  __half* s_kv = reinterpret_cast<__half*>(smem_raw + 65536);                          // [32][256]  = 16,384 B (XOR-swizzled)
  FastSmemSplineBuf* s_exp = reinterpret_cast<FastSmemSplineBuf*>(smem_raw + 81920);   // 13,824 B

  const int kvh = blockIdx.x;
  const int G = Hq / Hkv;
  const int total_rows = M * G;
  // Reverse tile launch so longest causal tiles start first (eliminates tail-wave bubbles!)
  const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * 128;
  if (cta_row0 >= total_rows) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int w_row0 = wid << 4;
  const int r0 = w_row0 + grp;
  const int r8 = r0 + 8;

  FastSmemSplineRegs exp_r{};
  if (is_neutr) {
    exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
    load_fast_smem_spline(exp_r, s_exp, tbl, tid, 256);
  }

  const int32_t pos0 = *d_pos0;
  const int hd8 = hd >> 3;  // number of 8-half (16B) chunks per row (32 for hd=256)
  // Load 128 Q-rows -> XOR-swizzled FP16 SMEM (16B chunks: c_phys = c ^ (r & 7))
  for (int idx = tid; idx < 128 * hd8; idx += 256) {
    const int r = idx / hd8;
    const int c = idx - r * hd8;
    const int gr = cta_row0 + r;
    const int c_phys = c ^ (r & 7);
    __half2* dst = reinterpret_cast<__half2*>(s_q + (r << 8) + (c_phys << 3));
    if (gr < total_rows) {
      const int mr = gr / G;
      const int qhr = kvh * G + (gr - mr * G);
      const float* qp = q_rot + static_cast<size_t>(mr) * (Hq * hd) + qhr * hd + (c << 3);
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst[0] = __floats2half2_rn(f0.x, f0.y);
      dst[1] = __floats2half2_rn(f0.z, f0.w);
      dst[2] = __floats2half2_rn(f1.x, f1.y);
      dst[3] = __floats2half2_rn(f1.z, f1.w);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const int gr0 = cta_row0 + r0;
  const int gr8 = cta_row0 + r8;
  const bool valid0 = (gr0 < total_rows);
  const bool valid8 = (gr8 < total_rows);
  const int m0 = valid0 ? (gr0 / G) : 0;
  const int qh0 = kvh * G + (valid0 ? (gr0 - m0 * G) : 0);
  const int m8 = valid8 ? (gr8 / G) : 0;
  const int qh8 = kvh * G + (valid8 ? (gr8 - m8 * G) : 0);
  const int len0 = valid0 ? (pos0 + m0 + 1) : 0;
  const int len8 = valid8 ? (pos0 + m8 + 1) : 0;

  const int last_valid_r = min(cta_row0 + 127, total_rows - 1);
  const int max_len = pos0 + (last_valid_r / G) + 1;
  const float scale = rsqrtf(static_cast<float>(hd));

  float o_acc[32][4];
  #pragma unroll
  for (int dn = 0; dn < 32; ++dn) {
    o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
  }
  float m_i0 = -1e30f, m_i8 = -1e30f;
  float l_i0 = 0.0f, l_i8 = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  // Precompute lane-invariant ldmatrix offsets
  const int q_ld_r = w_row0 + (lane & 15);
  const int q_ld_c_off = lane >> 4;
  const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off = (lane >> 3) & 1;
  const int v_ld_tk_off = lane & 15;
  const int v_ld_c_off = lane >> 4;

  auto issue_kv_tile = [&](const __half* kv_cache, const uint8_t* kv_f8, const float* kv_sc, const uint8_t* kv_sc_f4, int t0) {
    if constexpr (KV_FMT == 2) {
      const int hd_half = hd >> 1;
      const int hd_blk  = hd >> 4;
      for (int idx = tid; idx < 32 * hd8; idx += 256) {
        const int tk = idx / hd8;
        const int c = idx - tk * hd8;
        const int c_phys = c ^ (tk & 7);
        __half2* d2 = reinterpret_cast<__half2*>(s_kv + (tk << 8) + (c_phys << 3));
        if (t0 + tk < max_len) {
          const size_t tk_h = static_cast<size_t>(t0 + tk) * Hkv + kvh;
          const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(kv_f8 + tk_h * hd_half + (c << 2)));
          const uint8_t bsc = __ldg(kv_sc_f4 + tk_h * hd_blk + (c >> 1));
          const float sc_tot = fp8_e4m3_to_fp32(bsc) * __ldg(kv_sc + tk_h);
          const __half2 sc2 = __float2half2_rn(sc_tot);
          d2[0] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw & 0xFFu)),         sc2);
          d2[1] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 8) & 0xFFu)),  sc2);
          d2[2] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 16) & 0xFFu)), sc2);
          d2[3] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw >> 24)),           sc2);
        } else {
          *reinterpret_cast<uint4*>(d2) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else if constexpr (KV_FMT == 1) {
      for (int idx = tid; idx < 32 * hd8; idx += 256) {
        const int tk = idx / hd8;
        const int c = idx - tk * hd8;
        const int c_phys = c ^ (tk & 7);
        __half2* d2 = reinterpret_cast<__half2*>(s_kv + (tk << 8) + (c_phys << 3));
        if (t0 + tk < max_len) {
          const size_t tk_h = static_cast<size_t>(t0 + tk) * Hkv + kvh;
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kv_f8 + tk_h * hd + (c << 3)));
          const float scv = __ldg(kv_sc + tk_h);
          const __half2 sc2 = __float2half2_rn(scv);
          d2[0] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x & 0xFFFFu), sc2, scv);
          d2[1] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x >> 16),     sc2, scv);
          d2[2] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y & 0xFFFFu), sc2, scv);
          d2[3] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y >> 16),     sc2, scv);
        } else {
          *reinterpret_cast<uint4*>(d2) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      for (int idx = tid; idx < 32 * hd8; idx += 256) {
        const int tk = idx / hd8;
        const int c = idx - tk * hd8;
        const int c_phys = c ^ (tk & 7);
        void* dst = s_kv + (tk << 8) + (c_phys << 3);
        if (t0 + tk < max_len) {
          const __half* src = kv_cache + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * hd + (c << 3);
          cp_async_cg_16(dst, src);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cp_async_commit();
    }
  };

  for (int t0 = 0; t0 < max_len; t0 += 32) {
    // 1. Copy K[t0..t0+31] directly from FP16/FP8/NVFP4 KV cache into XOR-swizzled s_kv
    issue_kv_tile(kv_k_cache, kv_k_f8, kv_ks_f8, kv_ksc_f4, t0);
    if constexpr (KV_FMT == 0) cp_async_wait<0>();
    __syncthreads();

    // 2. S[16x32] = Q[16xhd] @ K[32xhd]^T via native FP16 ldmatrix.x4 + mma.m16n8k16
    float s[4][4] = {{0.0f}};
    for (int c0 = 0; c0 < hd8; c0 += 2) {
      uint32_t qa0, qa1, qa2, qa3;
      st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                     s_q + (q_ld_r << 8) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3));
      {
        uint32_t kb00, kb01, kb10, kb11;
        const int kr = k_ld_r_off;
        st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                       s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
        st_mma_m16n8k16_f16_f32(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
        st_mma_m16n8k16_f16_f32(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
      }
      {
        uint32_t kb20, kb21, kb30, kb31;
        const int kr = 16 + k_ld_r_off;
        st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                       s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
        st_mma_m16n8k16_f16_f32(s[2][0], s[2][1], s[2][2], s[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
        st_mma_m16n8k16_f16_f32(s[3][0], s[3][1], s[3][2], s[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
      }
    }

    // 3. Issue async V[t0..t0+31] load IMMEDIATELY so it overlaps with register Online Softmax!
    __syncthreads();
    issue_kv_tile(kv_v_cache, kv_v_f8, kv_vs_f8, kv_vsc_f4, t0);

    // 4. Register-resident Online Softmax + FastSmemSplineBuf exp (0 s_s/s_p SMEM, 0 softmax barriers!)
    const bool full_row0 = (t0 + 31 < len0);
    const bool full_row8 = (t0 + 31 < len8);
    float m_t0 = -1e30f;
    float m_t8 = -1e30f;
    if (full_row0 && full_row8) {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        s[tn][0] *= scale; s[tn][1] *= scale; s[tn][2] *= scale; s[tn][3] *= scale;
        m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
        m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = t0 + (tn << 3) + (t4 << 1);
        const int col1 = col0 + 1;
        s[tn][0] = (col0 < len0) ? (s[tn][0] * scale) : -1e30f;
        s[tn][1] = (col1 < len0) ? (s[tn][1] * scale) : -1e30f;
        s[tn][2] = (col0 < len8) ? (s[tn][2] * scale) : -1e30f;
        s[tn][3] = (col1 < len8) ? (s[tn][3] * scale) : -1e30f;
        m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
        m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
      }
    }
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

    float p[4][4];
    float l_tile0 = 0.0f;
    float m_new0 = m_i0;
    if (m_t0 > -1e29f) {
      if (m_t0 > m_i0) {
        m_new0 = m_t0;
        float alpha0 = 0.0f;
        if (m_i0 > -1e29f) {
          alpha0 = eval_fast_exp_smem(is_neutr, m_i0 - m_new0, exp_r, s_exp, tbl,
                                      (t4 == 0) ? &ex : nullptr, (t4 == 0) ? &tl : nullptr);
        }
        l_i0 *= alpha0;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
          if (dn < hd8) {
            o_acc[dn][0] *= alpha0;
            o_acc[dn][1] *= alpha0;
          }
        }
      }
      if (full_row0) {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const float w0 = eval_fast_exp_smem(is_neutr, s[tn][0] - m_new0, exp_r, s_exp, tbl, &ex, &tl);
          const float w1 = eval_fast_exp_smem(is_neutr, s[tn][1] - m_new0, exp_r, s_exp, tbl, &ex, &tl);
          p[tn][0] = w0;
          p[tn][1] = w1;
          l_tile0 += w0 + w1;
        }
      } else {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col0 = t0 + (tn << 3) + (t4 << 1);
          const int col1 = col0 + 1;
          const float w0 = (col0 < len0) ? eval_fast_exp_smem(is_neutr, s[tn][0] - m_new0, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          const float w1 = (col1 < len0) ? eval_fast_exp_smem(is_neutr, s[tn][1] - m_new0, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          p[tn][0] = w0;
          p[tn][1] = w1;
          l_tile0 += w0 + w1;
        }
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { p[tn][0] = 0.0f; p[tn][1] = 0.0f; }
    }
    l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
    l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
    if (m_t0 > -1e29f) { l_i0 += l_tile0; m_i0 = m_new0; }

    float l_tile8 = 0.0f;
    float m_new8 = m_i8;
    if (m_t8 > -1e29f) {
      if (m_t8 > m_i8) {
        m_new8 = m_t8;
        float alpha8 = 0.0f;
        if (m_i8 > -1e29f) {
          alpha8 = eval_fast_exp_smem(is_neutr, m_i8 - m_new8, exp_r, s_exp, tbl,
                                      (t4 == 0) ? &ex : nullptr, (t4 == 0) ? &tl : nullptr);
        }
        l_i8 *= alpha8;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
          if (dn < hd8) {
            o_acc[dn][2] *= alpha8;
            o_acc[dn][3] *= alpha8;
          }
        }
      }
      if (full_row8) {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const float w2 = eval_fast_exp_smem(is_neutr, s[tn][2] - m_new8, exp_r, s_exp, tbl, &ex, &tl);
          const float w3 = eval_fast_exp_smem(is_neutr, s[tn][3] - m_new8, exp_r, s_exp, tbl, &ex, &tl);
          p[tn][2] = w2;
          p[tn][3] = w3;
          l_tile8 += w2 + w3;
        }
      } else {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col0 = t0 + (tn << 3) + (t4 << 1);
          const int col1 = col0 + 1;
          const float w2 = (col0 < len8) ? eval_fast_exp_smem(is_neutr, s[tn][2] - m_new8, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          const float w3 = (col1 < len8) ? eval_fast_exp_smem(is_neutr, s[tn][3] - m_new8, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          p[tn][2] = w2;
          p[tn][3] = w3;
          l_tile8 += w2 + w3;
        }
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { p[tn][2] = 0.0f; p[tn][3] = 0.0f; }
    }
    l_tile8 += __shfl_xor_sync(0xFFFFFFFFu, l_tile8, 1);
    l_tile8 += __shfl_xor_sync(0xFFFFFFFFu, l_tile8, 2);
    if (m_t8 > -1e29f) { l_i8 += l_tile8; m_i8 = m_new8; }

    // Pack P[16x32] directly into mma.m16n8k16 A-operand registers!
    const uint32_t pa00 = st_pack_h2(p[0][0], p[0][1]);
    const uint32_t pa01 = st_pack_h2(p[0][2], p[0][3]);
    const uint32_t pa02 = st_pack_h2(p[1][0], p[1][1]);
    const uint32_t pa03 = st_pack_h2(p[1][2], p[1][3]);
    const uint32_t pa10 = st_pack_h2(p[2][0], p[2][1]);
    const uint32_t pa11 = st_pack_h2(p[2][2], p[2][3]);
    const uint32_t pa12 = st_pack_h2(p[3][0], p[3][1]);
    const uint32_t pa13 = st_pack_h2(p[3][2], p[3][3]);

    // 5. Wait for V tile and accumulate O += P @ V via ldmatrix.x4.trans + mma.m16n8k16
    if constexpr (KV_FMT == 0) cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int dn = 0; dn < 32; dn += 2) {
      if (dn < hd8) {
        const int cd = dn + v_ld_c_off;
        {
          uint32_t vb00, vb01, vb10, vb11;
          const int tk = v_ld_tk_off;
          st_ldmatrix_x4_trans(vb00, vb01, vb10, vb11,
                               s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
          st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                  pa00, pa01, pa02, pa03, vb00, vb01);
          st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                  pa00, pa01, pa02, pa03, vb10, vb11);
        }
        {
          uint32_t vb20, vb21, vb30, vb31;
          const int tk = 16 + v_ld_tk_off;
          st_ldmatrix_x4_trans(vb20, vb21, vb30, vb31,
                               s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
          st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                  pa10, pa11, pa12, pa13, vb20, vb21);
          st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                  pa10, pa11, pa12, pa13, vb30, vb31);
        }
      }
    }
    __syncthreads();
  }

  // 6. Epilogue: inv_l * output_sigmoid_gate -> ctx_out
  float inv_l0 = 0.0f, inv_l8 = 0.0f;
  if (t4 == 0) {
    if (valid0) inv_l0 = is_neutr ? eval_fast_softmax_recip(tbl, l_i0, len0, &ex, &tl) : (1.0f / l_i0);
    if (valid8) inv_l8 = is_neutr ? eval_fast_softmax_recip(tbl, l_i8, len8, &ex, &tl) : (1.0f / l_i8);
  }
  inv_l0 = __shfl_sync(0xFFFFFFFFu, inv_l0, grp << 2);
  inv_l8 = __shfl_sync(0xFFFFFFFFu, inv_l8, grp << 2);

  if (valid0) {
    const float* g0_base = q_full + static_cast<size_t>(m0) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
    const size_t o0_off = static_cast<size_t>(m0) * (Hq * hd) + qh0 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; ++dn) {
      if (dn < hd8) {
        const int d0 = (dn << 3) + (t4 << 1);
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(g0_base + d0));
        const float s0 = eval_sigmoid(is_neutr, tbl, g0.x, &ex, &tl);
        const float s1 = eval_sigmoid(is_neutr, tbl, g0.y, &ex, &tl);
        const float v0 = (o_acc[dn][0] * inv_l0) * s0;
        const float v1 = (o_acc[dn][1] * inv_l0) * s1;
        if constexpr (OUT_FP16) {
          *reinterpret_cast<__half2*>(ctx_out_h + o0_off + d0) =
              __floats2half2_rn(fminf(fmaxf(v0, -65000.0f), 65000.0f), fminf(fmaxf(v1, -65000.0f), 65000.0f));
        } else {
          *reinterpret_cast<float2*>(ctx_out + o0_off + d0) = make_float2(v0, v1);
        }
      }
    }
  }
  if (valid8) {
    const float* g8_base = q_full + static_cast<size_t>(m8) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
    const size_t o8_off = static_cast<size_t>(m8) * (Hq * hd) + qh8 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; ++dn) {
      if (dn < hd8) {
        const int d0 = (dn << 3) + (t4 << 1);
        const float2 g8 = __ldg(reinterpret_cast<const float2*>(g8_base + d0));
        const float s0 = eval_sigmoid(is_neutr, tbl, g8.x, &ex, &tl);
        const float s1 = eval_sigmoid(is_neutr, tbl, g8.y, &ex, &tl);
        const float v0 = (o_acc[dn][2] * inv_l8) * s0;
        const float v1 = (o_acc[dn][3] * inv_l8) * s1;
        if constexpr (OUT_FP16) {
          *reinterpret_cast<__half2*>(ctx_out_h + o8_off + d0) =
              __floats2half2_rn(fminf(fmaxf(v0, -65000.0f), 65000.0f), fminf(fmaxf(v1, -65000.0f), 65000.0f));
        } else {
          *reinterpret_cast<float2*>(ctx_out + o8_off + d0) = make_float2(v0, v1);
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// -----------------------------------------------------------------------------
// 4b. Wave V13.4 Native FP8 (E4M3) Tensor Core FlashPrefill (hd == 256, sm_89+/sm_121a)
//     - BR=128, BC=32, 2-stage s_k/s_vt overlap, V^T-on-load via 6-op __byte_perm + ldmatrix.x4
//     - Native mma.m16n8k32.e4m3 (2x FP16 Tensor Core peak), 0 KV dequant, SMEM s_sig output gate!
//     - Clamped st_clamp_le0_keep_nan(s - m_new) -> unsafe_excess == 0.0 guaranteed; cos=1.000000 vs FP16!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void st_mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Wave V13.5: 2x Tensor Core rate F16-accum E4M3 MMA for P@V (P scaled to <=4.0 -> max|sum|=57344 < 65504 -> 0 overflow, 0 spills!)
__device__ __forceinline__ void st_mma_m16n8k32_e4m3_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint16_t st_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
  return out;
#else
  (void)a; (void)b;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t st_fp4x4_to_e4m3x4(uint16_t packed4, float sc_e4m3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const float2 f0 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>(packed4 & 0xFFu)));
  const float2 f1 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>(packed4 >> 8)));
  return static_cast<uint32_t>(st_f32x2_to_e4m3x2(f0.x * sc_e4m3, f0.y * sc_e4m3)) |
        (static_cast<uint32_t>(st_f32x2_to_e4m3x2(f1.x * sc_e4m3, f1.y * sc_e4m3)) << 16);
#else
  (void)packed4; (void)sc_e4m3;
  return 0u;
#endif
}

static constexpr int32_t kFp8FlashV3SmemBytes =
    32768 + 16384 + static_cast<int32_t>(sizeof(FastSmemSplineBuf)) + 1024;  // 64,000 B

template <bool OUT_FP16 = false, bool NVFP4_KV = false>
__global__ __launch_bounds__(256, 1)
void k_attn_gqa_flash_prefill_fp8_tc(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_f8,
    const uint8_t* __restrict__ kv_v_f8,
    const float* __restrict__ kv_ks_f8,
    const float* __restrict__ kv_vs_f8,
    float* __restrict__ ctx_out,
    __half* __restrict__ ctx_out_h,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __nv_bfloat16* __restrict__ q_full_bf = nullptr,
    const uint8_t* __restrict__ kv_ksc_f4 = nullptr,
    const uint8_t* __restrict__ kv_vsc_f4 = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint8_t* s_q   = smem_raw;                                                   // [128][256] = 32,768 B
  uint8_t* s_k   = smem_raw + 32768;                                           // [32][256]  =  8,192 B
  uint8_t* s_vt  = smem_raw + 40960;                                           // [256][32]  =  8,192 B
  FastOrBlSmemSplineBuf* s_exp = reinterpret_cast<FastOrBlSmemSplineBuf*>(smem_raw + 49152); // 13,824 B
  float* s_qsc   = reinterpret_cast<float*>(smem_raw + 49152 + sizeof(FastOrBlSmemSplineBuf)); // [128]
  float* s_ksc   = s_qsc + 128;                                                // [32]
  float* s_vsc   = s_ksc + 32;                                                 // [32]

  const int kvh = blockIdx.x;
  const int G = Hq / Hkv;
  const int total_rows = M * G;
  const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * 128;
  if (cta_row0 >= total_rows) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31, grp = lane >> 2, t4 = lane & 3;
  const int w_row0 = wid << 4;
  const int r0 = w_row0 + grp, r8 = r0 + 8;

  FastSmemSplineRegs exp_r{};
  if (is_neutr) {
    exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
    load_fast_or_bl_smem_spline(exp_r, s_exp, tbl, tid, 256);
  }
  const int32_t pos0 = *d_pos0;

  // Quantize 128 Q-rows -> FP8 E4M3 SMEM (8 warps x 16 rows)
  for (int rw = 0; rw < 16; ++rw) {
    const int r = w_row0 + rw;
    const int gr = cta_row0 + r;
    float qv[8];
    float amax = 0.0f;
    if (gr < total_rows) {
      const int mr = gr / G;
      const int qhr = kvh * G + (gr - mr * G);
      const float* qp = q_rot + static_cast<size_t>(mr) * (Hq * hd) + qhr * hd + lane * 8;
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      qv[0]=f0.x; qv[1]=f0.y; qv[2]=f0.z; qv[3]=f0.w;
      qv[4]=f1.x; qv[5]=f1.y; qv[6]=f1.z; qv[7]=f1.w;
      #pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float qsc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_qsc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) s_qsc[r] = qsc;
    const uint32_t p0 = static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[0]*inv_qsc, qv[1]*inv_qsc)) |
                       (static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[2]*inv_qsc, qv[3]*inv_qsc)) << 16);
    const uint32_t p1 = static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[4]*inv_qsc, qv[5]*inv_qsc)) |
                       (static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[6]*inv_qsc, qv[7]*inv_qsc)) << 16);
    const int c16 = (lane >> 1) ^ (r & 7);
    reinterpret_cast<uint2*>(s_q + (r << 8) + (c16 << 4))[lane & 1] = make_uint2(p0, p1);
  }

  const int gr0 = cta_row0 + r0, gr8 = cta_row0 + r8;
  const bool valid0 = (gr0 < total_rows), valid8 = (gr8 < total_rows);
  const int m0 = valid0 ? (gr0 / G) : 0, qh0 = kvh * G + (valid0 ? (gr0 - m0 * G) : 0);
  const int m8 = valid8 ? (gr8 / G) : 0, qh8 = kvh * G + (valid8 ? (gr8 - m8 * G) : 0);
  const int len0 = valid0 ? (pos0 + m0 + 1) : 0;
  const int len8 = valid8 ? (pos0 + m8 + 1) : 0;
  const int last_valid_r = min(cta_row0 + 127, total_rows - 1);
  const int max_len = pos0 + (last_valid_r / G) + 1;

  auto issue_k = [&](int t0) {
    if (tid < 32) {
      const float sc_raw = (t0 + tid < max_len) ? __ldg(kv_ks_f8 + static_cast<size_t>(t0 + tid) * Hkv + kvh) : 0.0f;
      s_ksc[tid] = NVFP4_KV ? (sc_raw * 6.0f) : sc_raw;
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int tk = idx >> 4;
      const int c16 = idx & 15;
      void* dst = s_k + (tk << 8) + ((c16 ^ (tk & 7)) << 4);
      if (t0 + tk < max_len) {
        if constexpr (NVFP4_KV) {
          const size_t tk_h = static_cast<size_t>(t0 + tk) * Hkv + kvh;
          const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(kv_k_f8 + tk_h * 128 + (c16 << 3)));
          const float sc = fp8_e4m3_to_fp32(__ldg(kv_ksc_f4 + tk_h * 16 + c16)) * (1.0f / 6.0f);
          *reinterpret_cast<uint4*>(dst) = make_uint4(
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.x & 0xFFFFu), sc),
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.x >> 16), sc),
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.y & 0xFFFFu), sc),
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.y >> 16), sc));
        } else {
          cp_async_cg_16(dst, kv_k_f8 + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * 256 + (c16 << 4));
        }
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if constexpr (!NVFP4_KV) cp_async_commit();
  };

  if (max_len > 0) issue_k(0);
  __syncthreads();
  const float scale0 = rsqrtf(static_cast<float>(hd)) * s_qsc[r0];
  const float scale8 = rsqrtf(static_cast<float>(hd)) * s_qsc[r8];

  float o_acc[32][4];
  #pragma unroll
  for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0]=0; o_acc[dn][1]=0; o_acc[dn][2]=0; o_acc[dn][3]=0; }
  float m_i0 = -1e30f, m_i8 = -1e30f, l_i0 = 0.0f, l_i8 = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  const int q_ld_r = w_row0 + (lane & 15);
  const int q_ld_c = lane >> 4;
  const int k_ld_r = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c = (lane >> 3) & 1;
  const int vt_ld_d_off = ((lane >> 4) << 3) + (lane & 7);
  const int vt_ld_c16   = (lane >> 3) & 1;

  const int tk_q = tid >> 5;
  const int tk0  = tk_q << 2;
  const int dq_l = tid & 31;
  const int c16_tk = tk_q >> 2;
  const int w4_in  = tk_q & 3;

  for (int t0 = 0; t0 < max_len; t0 += 32) {
    if constexpr (!NVFP4_KV) cp_async_wait<0>();
    __syncthreads();

    float s[4][4] = {{0.0f}};
    #pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
      const int c0 = k32 << 1;
      uint32_t qa0, qa1, qa2, qa3;
      st_ldmatrix_x4(qa0, qa1, qa2, qa3, s_q + (q_ld_r << 8) + (((c0 + q_ld_c) ^ (q_ld_r & 7)) << 4));
      #pragma unroll
      for (int bg = 0; bg < 2; ++bg) {
        const int kr = bg * 16 + k_ld_r;
        uint32_t kb0, kb1, kb2, kb3;
        st_ldmatrix_x4(kb0, kb1, kb2, kb3, s_k + (kr << 8) + (((c0 + k_ld_c) ^ (kr & 7)) << 4));
        st_mma_m16n8k32_e4m3_f32(s[bg*2+0][0], s[bg*2+0][1], s[bg*2+0][2], s[bg*2+0][3], qa0, qa1, qa2, qa3, kb0, kb1);
        st_mma_m16n8k32_e4m3_f32(s[bg*2+1][0], s[bg*2+1][1], s[bg*2+1][2], s[bg*2+1][3], qa0, qa1, qa2, qa3, kb2, kb3);
      }
    }

    if (tid < 32) {
      const float sc_raw = (t0 + tid < max_len) ? __ldg(kv_vs_f8 + static_cast<size_t>(t0 + tid) * Hkv + kvh) : 0.0f;
      s_vsc[tid] = NVFP4_KV ? (sc_raw * 6.0f) : sc_raw;
    }
    {
      constexpr size_t kVRowB = NVFP4_KV ? 128u : 256u;
      const uint8_t* vbase0 = (t0 + tk0 + 0 < max_len) ? (kv_v_f8 + (static_cast<size_t>(t0 + tk0 + 0) * Hkv + kvh) * kVRowB) : nullptr;
      const uint8_t* vbase1 = (t0 + tk0 + 1 < max_len) ? (kv_v_f8 + (static_cast<size_t>(t0 + tk0 + 1) * Hkv + kvh) * kVRowB) : nullptr;
      const uint8_t* vbase2 = (t0 + tk0 + 2 < max_len) ? (kv_v_f8 + (static_cast<size_t>(t0 + tk0 + 2) * Hkv + kvh) * kVRowB) : nullptr;
      const uint8_t* vbase3 = (t0 + tk0 + 3 < max_len) ? (kv_v_f8 + (static_cast<size_t>(t0 + tk0 + 3) * Hkv + kvh) * kVRowB) : nullptr;
      const uint8_t* vbsc0 = (NVFP4_KV && vbase0) ? (kv_vsc_f4 + (static_cast<size_t>(t0 + tk0 + 0) * Hkv + kvh) * 16) : nullptr;
      const uint8_t* vbsc1 = (NVFP4_KV && vbase1) ? (kv_vsc_f4 + (static_cast<size_t>(t0 + tk0 + 1) * Hkv + kvh) * 16) : nullptr;
      const uint8_t* vbsc2 = (NVFP4_KV && vbase2) ? (kv_vsc_f4 + (static_cast<size_t>(t0 + tk0 + 2) * Hkv + kvh) * 16) : nullptr;
      const uint8_t* vbsc3 = (NVFP4_KV && vbase3) ? (kv_vsc_f4 + (static_cast<size_t>(t0 + tk0 + 3) * Hkv + kvh) * 16) : nullptr;
      #pragma unroll
      for (int dp = 0; dp < 2; ++dp) {
        const int dq = (dp << 5) + dq_l;
        const int d0 = dq << 2;
        uint32_t r0v, r1v, r2v, r3v;
        if constexpr (NVFP4_KV) {
          const int b16 = dq >> 2;
          r0v = vbase0 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase0) + dq), fp8_e4m3_to_fp32(__ldg(vbsc0 + b16)) * (1.0f / 6.0f)) : 0u;
          r1v = vbase1 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase1) + dq), fp8_e4m3_to_fp32(__ldg(vbsc1 + b16)) * (1.0f / 6.0f)) : 0u;
          r2v = vbase2 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase2) + dq), fp8_e4m3_to_fp32(__ldg(vbsc2 + b16)) * (1.0f / 6.0f)) : 0u;
          r3v = vbase3 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase3) + dq), fp8_e4m3_to_fp32(__ldg(vbsc3 + b16)) * (1.0f / 6.0f)) : 0u;
        } else {
          r0v = vbase0 ? __ldg(reinterpret_cast<const uint32_t*>(vbase0) + dq) : 0u;
          r1v = vbase1 ? __ldg(reinterpret_cast<const uint32_t*>(vbase1) + dq) : 0u;
          r2v = vbase2 ? __ldg(reinterpret_cast<const uint32_t*>(vbase2) + dq) : 0u;
          r3v = vbase3 ? __ldg(reinterpret_cast<const uint32_t*>(vbase3) + dq) : 0u;
        }
        const uint32_t t01_lo = __byte_perm(r0v, r1v, 0x5140u);
        const uint32_t t23_lo = __byte_perm(r2v, r3v, 0x5140u);
        const uint32_t t01_hi = __byte_perm(r0v, r1v, 0x7362u);
        const uint32_t t23_hi = __byte_perm(r2v, r3v, 0x7362u);
        const uint32_t c0 = __byte_perm(t01_lo, t23_lo, 0x5410u);
        const uint32_t c1 = __byte_perm(t01_lo, t23_lo, 0x7632u);
        const uint32_t c2 = __byte_perm(t01_hi, t23_hi, 0x5410u);
        const uint32_t c3 = __byte_perm(t01_hi, t23_hi, 0x7632u);
        const int c16_p = c16_tk ^ (dq & 1);
        const int off_base = (d0 << 5) + (c16_p << 4) + (w4_in << 2);
        *reinterpret_cast<uint32_t*>(s_vt + off_base + 0 * 32) = c0;
        *reinterpret_cast<uint32_t*>(s_vt + off_base + 1 * 32) = c1;
        *reinterpret_cast<uint32_t*>(s_vt + off_base + 2 * 32) = c2;
        *reinterpret_cast<uint32_t*>(s_vt + off_base + 3 * 32) = c3;
      }
    }

    const bool full0 = (t0 + 31 < len0), full8 = (t0 + 31 < len8);
    float m_t0 = -1e30f, m_t8 = -1e30f;
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col = (tn << 3) + (t4 << 1);
      const int col0 = t0 + col;
      const float ks0 = s_ksc[col], ks1 = s_ksc[col + 1];
      s[tn][0] = (full0 || col0 < len0)     ? (s[tn][0] * (scale0 * ks0)) : -1e30f;
      s[tn][1] = (full0 || col0 + 1 < len0) ? (s[tn][1] * (scale0 * ks1)) : -1e30f;
      s[tn][2] = (full8 || col0 < len8)     ? (s[tn][2] * (scale8 * ks0)) : -1e30f;
      s[tn][3] = (full8 || col0 + 1 < len8) ? (s[tn][3] * (scale8 * ks1)) : -1e30f;
      m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
      m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
    }
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

    float l_t0 = 0.0f, m_new0 = m_i0;
    if (m_t0 > -1e29f) {
      if (m_t0 > m_i0) {
        m_new0 = m_t0;
        const float a0 = (m_i0 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i0 - m_new0), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
        l_i0 *= a0;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0] *= a0; o_acc[dn][1] *= a0; }
      }
      float v0[8];
      bool ok0[8];
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = t0 + (tn << 3) + (t4 << 1);
        ok0[2*tn+0] = (full0 || col0 < len0);
        ok0[2*tn+1] = (full0 || col0 + 1 < len0);
        v0[2*tn+0] = ok0[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][0] - m_new0) : 0.0f;
        v0[2*tn+1] = ok0[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][1] - m_new0) : 0.0f;
      }
      eval8_exp_bl_smem(is_neutr, v0, exp_r, s_exp, tbl, &ex, &tl);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const float w0 = ok0[2*tn+0] ? v0[2*tn+0] : 0.0f;
        const float w1 = ok0[2*tn+1] ? v0[2*tn+1] : 0.0f;
        s[tn][0] = w0; s[tn][1] = w1; l_t0 += w0 + w1;
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { s[tn][0]=0; s[tn][1]=0; }
    }
    l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 1);
    l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 2);
    if (m_t0 > -1e29f) { l_i0 += l_t0; m_i0 = m_new0; }

    float l_t8 = 0.0f, m_new8 = m_i8;
    if (m_t8 > -1e29f) {
      if (m_t8 > m_i8) {
        m_new8 = m_t8;
        const float a8 = (m_i8 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i8 - m_new8), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
        l_i8 *= a8;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) { o_acc[dn][2] *= a8; o_acc[dn][3] *= a8; }
      }
      float v8[8];
      bool ok8[8];
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = t0 + (tn << 3) + (t4 << 1);
        ok8[2*tn+0] = (full8 || col0 < len8);
        ok8[2*tn+1] = (full8 || col0 + 1 < len8);
        v8[2*tn+0] = ok8[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][2] - m_new8) : 0.0f;
        v8[2*tn+1] = ok8[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][3] - m_new8) : 0.0f;
      }
      eval8_exp_bl_smem(is_neutr, v8, exp_r, s_exp, tbl, &ex, &tl);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const float w0 = ok8[2*tn+0] ? v8[2*tn+0] : 0.0f;
        const float w1 = ok8[2*tn+1] ? v8[2*tn+1] : 0.0f;
        s[tn][2] = w0; s[tn][3] = w1; l_t8 += w0 + w1;
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { s[tn][2]=0; s[tn][3]=0; }
    }
    l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 1);
    l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 2);
    if (m_t8 > -1e29f) { l_i8 += l_t8; m_i8 = m_new8; }

    __syncthreads();
    if (t0 + 32 < max_len) issue_k(t0 + 32);

    float pm0 = 0.0f, pm8 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = (i << 3) + (t4 << 1);
      const float vs0 = s_vsc[col], vs1 = s_vsc[col + 1];
      s[i][0] *= vs0; s[i][1] *= vs1;
      s[i][2] *= vs0; s[i][3] *= vs1;
      pm0 = fmaxf(pm0, fmaxf(s[i][0], s[i][1]));
      pm8 = fmaxf(pm8, fmaxf(s[i][2], s[i][3]));
    }
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
    pm8 = fmaxf(pm8, __shfl_xor_sync(0xFFFFFFFFu, pm8, 1));
    pm8 = fmaxf(pm8, __shfl_xor_sync(0xFFFFFFFFu, pm8, 2));
    const float psc0 = (pm0 > 1e-30f) ? (pm0 * 0.25f) : 0.0f;
    const float psc8 = (pm8 > 1e-30f) ? (pm8 * 0.25f) : 0.0f;
    const float i0 = (pm0 > 1e-30f) ? (4.0f / pm0) : 0.0f;
    const float i8 = (pm8 > 1e-30f) ? (4.0f / pm8) : 0.0f;
    const uint32_t q0_0 = st_f32x2_to_e4m3x2(s[0][0]*i0, s[0][1]*i0);
    const uint32_t q0_1 = st_f32x2_to_e4m3x2(s[1][0]*i0, s[1][1]*i0);
    const uint32_t q0_2 = st_f32x2_to_e4m3x2(s[2][0]*i0, s[2][1]*i0);
    const uint32_t q0_3 = st_f32x2_to_e4m3x2(s[3][0]*i0, s[3][1]*i0);
    const uint32_t q8_0 = st_f32x2_to_e4m3x2(s[0][2]*i8, s[0][3]*i8);
    const uint32_t q8_1 = st_f32x2_to_e4m3x2(s[1][2]*i8, s[1][3]*i8);
    const uint32_t q8_2 = st_f32x2_to_e4m3x2(s[2][2]*i8, s[2][3]*i8);
    const uint32_t q8_3 = st_f32x2_to_e4m3x2(s[3][2]*i8, s[3][3]*i8);
    const int base_l = (lane & ~3);
    const int src_lo = base_l + ((t4 & 1) << 1), src_hi = src_lo + 1;
    auto gather4 = [&](uint32_t x0, uint32_t x1) -> uint32_t {
      const uint32_t a_lo = __shfl_sync(0xFFFFFFFFu, x0, src_lo);
      const uint32_t a_hi = __shfl_sync(0xFFFFFFFFu, x0, src_hi);
      const uint32_t b_lo = __shfl_sync(0xFFFFFFFFu, x1, src_lo);
      const uint32_t b_hi = __shfl_sync(0xFFFFFFFFu, x1, src_hi);
      return (t4 < 2) ? (a_lo | (a_hi << 16)) : (b_lo | (b_hi << 16));
    };
    const uint32_t pa0 = gather4(q0_0, q0_1), pa1 = gather4(q8_0, q8_1);
    const uint32_t pa2 = gather4(q0_2, q0_3), pa3 = gather4(q8_2, q8_3);

    #pragma unroll
    for (int d16 = 0; d16 < 16; ++d16) {
      const int dr = (d16 << 4) + vt_ld_d_off;
      const int c16_p = vt_ld_c16 ^ ((dr >> 2) & 1);
      uint32_t vb0, vb1, vb2, vb3;
      st_ldmatrix_x4(vb0, vb1, vb2, vb3, s_vt + (dr << 5) + (c16_p << 4));
      uint32_t h0_0 = 0u, h0_1 = 0u, h1_0 = 0u, h1_1 = 0u;
      st_mma_m16n8k32_e4m3_f16(h0_0, h0_1, pa0, pa1, pa2, pa3, vb0, vb1);
      st_mma_m16n8k32_e4m3_f16(h1_0, h1_1, pa0, pa1, pa2, pa3, vb2, vb3);
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h0_0));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0_1));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h1_0));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h1_1));
      const int dn0 = d16 << 1;
      o_acc[dn0][0]   = fmaf(f00.x, psc0, o_acc[dn0][0]);
      o_acc[dn0][1]   = fmaf(f00.y, psc0, o_acc[dn0][1]);
      o_acc[dn0][2]   = fmaf(f01.x, psc8, o_acc[dn0][2]);
      o_acc[dn0][3]   = fmaf(f01.y, psc8, o_acc[dn0][3]);
      o_acc[dn0+1][0] = fmaf(f10.x, psc0, o_acc[dn0+1][0]);
      o_acc[dn0+1][1] = fmaf(f10.y, psc0, o_acc[dn0+1][1]);
      o_acc[dn0+1][2] = fmaf(f11.x, psc8, o_acc[dn0+1][2]);
      o_acc[dn0+1][3] = fmaf(f11.y, psc8, o_acc[dn0+1][3]);
    }
  }

  // Reuse s_exp buffer for TBL_SIGMOID -> 0 global eval_sigmoid loads in output gate!
  FastSmemSplineRegs sig_r{};
  if (is_neutr) {
    __syncthreads();
    sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    load_fast_or_bl_smem_spline(sig_r, s_exp, tbl, tid, 256);
    __syncthreads();
  }

  float inv0 = 0.0f, inv8 = 0.0f;
  if (t4 == 0) {
    if (valid0 && l_i0 > 0.0f) inv0 = is_neutr ? eval_fast_softmax_recip(tbl, l_i0, len0, &ex, &tl) : (1.0f / l_i0);
    if (valid8 && l_i8 > 0.0f) inv8 = is_neutr ? eval_fast_softmax_recip(tbl, l_i8, len8, &ex, &tl) : (1.0f / l_i8);
  }
  inv0 = __shfl_sync(0xFFFFFFFFu, inv0, grp << 2);
  inv8 = __shfl_sync(0xFFFFFFFFu, inv8, grp << 2);

  if (valid0) {
    const size_t g0_off = static_cast<size_t>(m0) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
    const size_t o0_off = static_cast<size_t>(m0) * (Hq * hd) + qh0 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; dn += 2) {
      const int ca = (dn << 3) + (t4 << 1);
      const int cb = ((dn + 1) << 3) + (t4 << 1);
      const float2 ga = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g0_off + ca)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g0_off + ca));
      const float2 gb = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g0_off + cb)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g0_off + cb));
      float gv[4] = {ga.x, ga.y, gb.x, gb.y};
      eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, s_exp, tbl, &ex, &tl);
      const float va0 = (o_acc[dn][0] * inv0) * gv[0], va1 = (o_acc[dn][1] * inv0) * gv[1];
      const float vb0 = (o_acc[dn + 1][0] * inv0) * gv[2], vb1 = (o_acc[dn + 1][1] * inv0) * gv[3];
      if constexpr (OUT_FP16) {
        *reinterpret_cast<__half2*>(ctx_out_h + o0_off + ca) =
            __floats2half2_rn(fminf(fmaxf(va0, -65000.0f), 65000.0f), fminf(fmaxf(va1, -65000.0f), 65000.0f));
        *reinterpret_cast<__half2*>(ctx_out_h + o0_off + cb) =
            __floats2half2_rn(fminf(fmaxf(vb0, -65000.0f), 65000.0f), fminf(fmaxf(vb1, -65000.0f), 65000.0f));
      } else {
        *reinterpret_cast<float2*>(ctx_out + o0_off + ca) = make_float2(va0, va1);
        *reinterpret_cast<float2*>(ctx_out + o0_off + cb) = make_float2(vb0, vb1);
      }
    }
  }
  if (valid8) {
    const size_t g8_off = static_cast<size_t>(m8) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
    const size_t o8_off = static_cast<size_t>(m8) * (Hq * hd) + qh8 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; dn += 2) {
      const int ca = (dn << 3) + (t4 << 1);
      const int cb = ((dn + 1) << 3) + (t4 << 1);
      const float2 ga = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g8_off + ca)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g8_off + ca));
      const float2 gb = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g8_off + cb)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g8_off + cb));
      float gv[4] = {ga.x, ga.y, gb.x, gb.y};
      eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, s_exp, tbl, &ex, &tl);
      const float va0 = (o_acc[dn][2] * inv8) * gv[0], va1 = (o_acc[dn][3] * inv8) * gv[1];
      const float vb0 = (o_acc[dn + 1][2] * inv8) * gv[2], vb1 = (o_acc[dn + 1][3] * inv8) * gv[3];
      if constexpr (OUT_FP16) {
        *reinterpret_cast<__half2*>(ctx_out_h + o8_off + ca) =
            __floats2half2_rn(fminf(fmaxf(va0, -65000.0f), 65000.0f), fminf(fmaxf(va1, -65000.0f), 65000.0f));
        *reinterpret_cast<__half2*>(ctx_out_h + o8_off + cb) =
            __floats2half2_rn(fminf(fmaxf(vb0, -65000.0f), 65000.0f), fminf(fmaxf(vb1, -65000.0f), 65000.0f));
      } else {
        *reinterpret_cast<float2*>(ctx_out + o8_off + ca) = make_float2(va0, va1);
        *reinterpret_cast<float2*>(ctx_out + o8_off + cb) = make_float2(vb0, vb1);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
#else
  (void)q_rot; (void)q_full; (void)q_full_bf; (void)kv_k_f8; (void)kv_v_f8; (void)kv_ks_f8; (void)kv_vs_f8;
  (void)ctx_out; (void)ctx_out_h; (void)d_pos0; (void)M; (void)Hq; (void)Hkv; (void)hd;
  (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

// -----------------------------------------------------------------------------
// 5. V11 Chunked WY64 FP16 Tensor-Core GDN (dk == 128, dv == 128, M >= 64)
//    Exact Qwen3.8-Flash-Next mapping:
//      - hk = hv % Hk, packed qkv_act [M, conv_dim]
//      - NeuTR spline beta = sigmoid(beta_raw), decay = exp(softplus(alpha_raw + dt) * a)
//      - Exact BF16 state_S [Hv, 128, 128] updated in FP32, output scaled by rsqrt(128)
// -----------------------------------------------------------------------------
static constexpr int32_t kStWy64 = 64;
static constexpr int32_t kStWy64ScanSmem = 78336;

__global__ __launch_bounds__(256)
void k_gdn_wy64_prep_tc(
    const float* __restrict__ qkv_act,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ wy_W_f16,
    __half* __restrict__ wy_U_f16,
    __half* __restrict__ wy_QK_f16,
    float* __restrict__ wy_ginit,
    float* __restrict__ wy_gtail) {
  union SmemBufA {
    float f[kStWy64][kStWy64 + 1];
    __half bf[kStWy64][68];
  };
  union SmemBufT {
    float f[kStWy64][kStWy64 + 1];
    __half bf[kStWy64][68];
  };
  __shared__ __align__(16) SmemBufA uA;
  __shared__ __align__(16) SmemBufT uT;
  __shared__ __align__(16) __half s_K[kStWy64][40];
  __shared__ __align__(16) __half s_Q[kStWy64][40];
  __shared__ float s_g[kStWy64];
  __shared__ float s_b[kStWy64];
  __shared__ float s_gi[kStWy64];

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int32_t ci = static_cast<int32_t>(blockIdx.y);
  const int32_t t0 = ci * kStWy64;
  const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
  if (hv >= Hv || L <= 0) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5, lane = tid & 31;
  const int wm = warp_id >> 1;
  const int wn = warp_id & 1;
  const int gid = lane >> 2;
  const int tig = lane & 3;
  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;

  const int64_t hk = hv % Hk;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
  if (tid < kStWy64) {
    if (tid < L) {
      const size_t idx_m = static_cast<size_t>(t0 + tid) * Hv + hv;
      s_b[tid] = eval_sigmoid(is_neutr, tbl, beta_raw[idx_m], &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, alpha_raw[idx_m] + dt_hv, &ex_g, &tl_g);
      s_g[tid] = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
    } else {
      s_g[tid] = 1.0f;
      s_b[tid] = 0.0f;
    }
  }
  if (is_neutr && warp_id < 2) {
    warp_record_telemetry(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    warp_record_telemetry(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
  }
  __syncthreads();

  if (tid < kStWy64) {
    const int t = tid;
    if (t < L) {
      float p = 1.0f;
      uT.f[t][t] = 1.0f;
      for (int s = t - 1; s >= 0; --s) {
        p *= s_g[s + 1];
        uT.f[t][s] = p;
      }
      for (int s = t + 1; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
      s_gi[t] = p * s_g[0];
    } else {
      for (int s = 0; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
      s_gi[t] = 0.0f;
    }
  }
  __syncthreads();

  if (tid < L) {
    const int64_t goff = (hv * n_chunks + ci) * kStWy64 + tid;
    wy_ginit[goff] = s_gi[tid];
    wy_gtail[goff] = uT.f[L - 1][tid];
  }

  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int64_t v_off_base = (2 * Hk + hv) * 128;

  // Phase 1: Q@K^T and K@K^T via FP16 MMA
  float qk[4][4] = {{0}};
  float kk[4][4] = {{0}};
  const __half2 z_h2 = __floats2half2_rn(0.0f, 0.0f);
  for (int d0 = 0; d0 < 128; d0 += 32) {
    for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
      const int t = idx >> 3;
      const int d4 = idx & 7;
      if (t < L) {
        const float* row = qkv_act + static_cast<size_t>(t0 + t) * conv_dim;
        const float4 qv = *reinterpret_cast<const float4*>(row + q_off_base + d0 + (d4 << 2));
        const float4 kv = *reinterpret_cast<const float4*>(row + k_off_base + d0 + (d4 << 2));
        reinterpret_cast<__half2*>(&s_Q[t][d4 << 2])[0] = __floats2half2_rn(qv.x, qv.y);
        reinterpret_cast<__half2*>(&s_Q[t][d4 << 2])[1] = __floats2half2_rn(qv.z, qv.w);
        reinterpret_cast<__half2*>(&s_K[t][d4 << 2])[0] = __floats2half2_rn(kv.x, kv.y);
        reinterpret_cast<__half2*>(&s_K[t][d4 << 2])[1] = __floats2half2_rn(kv.z, kv.w);
      } else {
        reinterpret_cast<__half2*>(&s_Q[t][d4 << 2])[0] = z_h2;
        reinterpret_cast<__half2*>(&s_Q[t][d4 << 2])[1] = z_h2;
        reinterpret_cast<__half2*>(&s_K[t][d4 << 2])[0] = z_h2;
        reinterpret_cast<__half2*>(&s_K[t][d4 << 2])[1] = z_h2;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 32; k += 16) {
      const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&s_Q[r0][k + 2 * tig]);
      const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&s_Q[r1][k + 2 * tig]);
      const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&s_Q[r0][k + 8 + 2 * tig]);
      const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&s_Q[r1][k + 8 + 2 * tig]);
      const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&s_K[r0][k + 2 * tig]);
      const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&s_K[r1][k + 2 * tig]);
      const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&s_K[r0][k + 8 + 2 * tig]);
      const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&s_K[r1][k + 8 + 2 * tig]);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = wn * 32 + tn * 8 + gid;
        const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&s_K[col][k + 2 * tig]);
        const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&s_K[col][k + 8 + 2 * tig]);
        st_mma_m16n8k16_f16_f32(qk[tn][0], qk[tn][1], qk[tn][2], qk[tn][3], qa0, qa1, qa2, qa3, kb0, kb1);
        st_mma_m16n8k16_f16_f32(kk[tn][0], kk[tn][1], kk[tn][2], kk[tn][3], ka0, ka1, ka2, ka3, kb0, kb1);
      }
    }
    __syncthreads();
  }

  __half* qk_dst = wy_QK_f16 + (hv * n_chunks + ci) * (kStWy64 * kStWy64);
  auto store_qka = [&](int r, int c, float qkv, float kkv) {
    const float gm = uT.f[r][c];
    const float qout = (r < L && c <= r) ? (gm * qkv) : 0.0f;
    const float aout = (r < L && c < r) ? (s_b[r] * gm * kkv) : 0.0f;
    qk_dst[r * kStWy64 + c] = __float2half_rn(qout);
    uA.f[r][c] = aout;
  };
  #pragma unroll
  for (int tn = 0; tn < 4; ++tn) {
    const int c0 = wn * 32 + tn * 8 + 2 * tig;
    store_qka(r0, c0,     qk[tn][0], kk[tn][0]);
    store_qka(r0, c0 + 1, qk[tn][1], kk[tn][1]);
    store_qka(r1, c0,     qk[tn][2], kk[tn][2]);
    store_qka(r1, c0 + 1, qk[tn][3], kk[tn][3]);
  }
  __syncthreads();

  // Phase 2: Exact FP32 64x64 unit lower-triangular inverse via 4-warp 16x16 hierarchical blocks
  for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
    const int r = idx >> 6, c = idx & 63;
    uT.f[r][c] = (r == c && r < L) ? 1.0f : 0.0f;
  }
  __syncthreads();

  if (warp_id < 4) {
    const int blk = warp_id * 16;
    const int j = lane;
    const int L_blk = min(16, max(0, L - blk));
    for (int i = 1; i < L_blk; ++i) {
      if (j < i) {
        float acc = 0.0f;
        for (int r = j; r < i; ++r) acc = fmaf(uA.f[blk + i][blk + r], uT.f[blk + r][blk + j], acc);
        uT.f[blk + i][blk + j] = -acc;
      }
      __syncwarp();
    }
  }
  __syncthreads();

  if (warp_id < 2) {
    const int b0 = warp_id * 32;
    const int L1 = min(16, max(0, L - (b0 + 16)));
    for (int idx = lane; idx < 256; idx += 32) {
      const int i = idx >> 4, j = idx & 15;
      float acc = 0.0f;
      if (i < L1) {
        for (int r = j; r < 16; ++r) acc = fmaf(uA.f[b0 + 16 + i][b0 + r], uT.f[b0 + r][b0 + j], acc);
      }
      uA.f[b0 + i][b0 + 16 + j] = acc;
    }
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {
      const int i = idx >> 4, j = idx & 15;
      if (i < L1) {
        float acc = 0.0f;
        for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[b0 + 16 + i][b0 + 16 + r], uA.f[b0 + r][b0 + 16 + j], acc);
        uT.f[b0 + 16 + i][b0 + j] = -acc;
      }
    }
  }
  __syncthreads();

  if (L > 32) {
    const int L1 = L - 32;
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int i = idx >> 5, j = idx & 31;
      float acc = 0.0f;
      if (i < L1) {
        for (int r = j; r < 32; ++r) acc = fmaf(uA.f[32 + i][r], uT.f[r][j], acc);
      }
      uA.f[i][32 + j] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int i = idx >> 5, j = idx & 31;
      if (i < L1) {
        float acc = 0.0f;
        for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[32 + i][32 + r], uA.f[r][32 + j], acc);
        uT.f[32 + i][j] = -acc;
      }
    }
    __syncthreads();
  }

  // Phase 3: W = T @ (b * g_init * K) and U = T @ (b * V) via FP16 MMA
  for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
    const int r = idx >> 6, c = idx & 63;
    uA.bf[r][c] = __float2half_rn(uT.f[r][c]);
  }
  __syncthreads();

  auto emit_mat = [&](bool is_u) {
    __half* dst = is_u ? wy_U_f16 : wy_W_f16;
    const int64_t col_base = is_u ? v_off_base : k_off_base;
    for (int d0 = 0; d0 < 128; d0 += 64) {
      for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
        const int s = idx >> 4;
        const int d4 = idx & 15;
        if (s < L) {
          const float sc = is_u ? s_b[s] : (s_b[s] * s_gi[s]);
          const float4 fv = *reinterpret_cast<const float4*>(
              qkv_act + static_cast<size_t>(t0 + s) * conv_dim + col_base + d0 + (d4 << 2));
          uT.bf[(d4 << 2) + 0][s] = __float2half_rn(sc * fv.x);
          uT.bf[(d4 << 2) + 1][s] = __float2half_rn(sc * fv.y);
          uT.bf[(d4 << 2) + 2][s] = __float2half_rn(sc * fv.z);
          uT.bf[(d4 << 2) + 3][s] = __float2half_rn(sc * fv.w);
        } else {
          const __half zh = __float2half_rn(0.0f);
          uT.bf[(d4 << 2) + 0][s] = zh;
          uT.bf[(d4 << 2) + 1][s] = zh;
          uT.bf[(d4 << 2) + 2][s] = zh;
          uT.bf[(d4 << 2) + 3][s] = zh;
        }
      }
      __syncthreads();
      float acc[4][4] = {{0}};
      #pragma unroll
      for (int k = 0; k < kStWy64; k += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&uA.bf[r0][k + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&uA.bf[r1][k + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&uA.bf[r0][k + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&uA.bf[r1][k + 8 + 2 * tig]);
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col = wn * 32 + tn * 8 + gid;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&uT.bf[col][k + 2 * tig]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&uT.bf[col][k + 8 + 2 * tig]);
          st_mma_m16n8k16_f16_f32(acc[tn][0], acc[tn][1], acc[tn][2], acc[tn][3], a0, a1, a2, a3, b0, b1);
        }
      }
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int c0 = wn * 32 + tn * 8 + 2 * tig;
        if (r0 < L) *reinterpret_cast<__half2*>(dst + (hv * M + t0 + r0) * 128 + d0 + c0) = __floats2half2_rn(acc[tn][0], acc[tn][1]);
        if (r1 < L) *reinterpret_cast<__half2*>(dst + (hv * M + t0 + r1) * 128 + d0 + c0) = __floats2half2_rn(acc[tn][2], acc[tn][3]);
      }
      __syncthreads();
    }
  };
  emit_mat(false);
  emit_mat(true);
}

__global__ __launch_bounds__(256, 1)
void k_gdn_wy64_state_scan(
    const float* __restrict__ qkv_act,
    const __half* __restrict__ wy_W_f16,
    __half* __restrict__ wy_U_to_Del_f16,
    const float* __restrict__ wy_ginit,
    const float* __restrict__ wy_gtail,
    __nv_bfloat16* __restrict__ state_S,
    __half* __restrict__ wy_S_hist_f16,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  float (*s_S)[65]       = reinterpret_cast<float (*)[65]>(smem_raw);                    // 33,280 B
  __half (*s_S_hT)[136]  = reinterpret_cast<__half (*)[136]>(smem_raw + 33280);          // 17,408 B
  __half (*s_A)[136]     = reinterpret_cast<__half (*)[136]>(smem_raw + 33280 + 17408);  // 17,408 B
  __half (*s_Del_T)[72]  = reinterpret_cast<__half (*)[72]>(smem_raw + 33280 + 34816);   //  9,216 B
  float* s_gi            = reinterpret_cast<float*>(smem_raw + 33280 + 34816 + 9216);    //    256 B
  float* s_gt            = s_gi + kStWy64;                                               //    256 B

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 64;
  if (hv >= Hv || j0 >= 128) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5, lane = tid & 31;
  const int wm = warp_id >> 1;
  const int wn = warp_id & 1;
  const int gid = lane >> 2;
  const int tig = lane & 3;
  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;

  const int64_t hk = hv % Hk;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  __nv_bfloat16* S_h = state_S + hv * 128 * 128;

  // Load BF16 state_S -> FP32 s_S + FP16 transposed s_S_hT
  for (int idx = tid; idx < 128 * 16; idx += 256) {
    const int d = idx >> 4;
    const int c4 = (idx & 15) << 2;
    const __nv_bfloat16* sp = S_h + d * 128 + j0 + c4;
    const float2 f0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sp)));
    const float2 f1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sp + 2)));
    s_S[d][c4 + 0] = f0.x; s_S[d][c4 + 1] = f0.y; s_S[d][c4 + 2] = f1.x; s_S[d][c4 + 3] = f1.y;
    s_S_hT[c4 + 0][d] = __float2half_rn(f0.x);
    s_S_hT[c4 + 1][d] = __float2half_rn(f0.y);
    s_S_hT[c4 + 2][d] = __float2half_rn(f1.x);
    s_S_hT[c4 + 3][d] = __float2half_rn(f1.y);
  }
  __syncthreads();

  const __half zero_h = __float2half_rn(0.0f);

  for (int32_t ci = 0; ci < n_chunks; ++ci) {
    const int32_t t0 = ci * kStWy64;
    const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
    const int64_t goff = (hv * n_chunks + ci) * kStWy64;
    if (tid < kStWy64) {
      s_gi[tid] = (tid < L) ? wy_ginit[goff + tid] : 0.0f;
      s_gt[tid] = (tid < L) ? wy_gtail[goff + tid] : 0.0f;
    }

    __half* sh_dst = wy_S_hist_f16 + ((hv * n_chunks + ci) * 128 + j0) * 128;
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      const int c = idx >> 4, d8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(sh_dst + c * 128 + d8) = *reinterpret_cast<const uint4*>(&s_S_hT[c][d8]);
    }

    // 1. Delta = U - W @ S
    for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
      const int t = idx >> 4, d8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(&s_A[t][d8]) = (t < L)
          ? *reinterpret_cast<const uint4*>(wy_W_f16 + (hv * M + t0 + t) * 128 + d8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float acc[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 2 * tig]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 2 * tig]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 8 + 2 * tig]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 8 + 2 * tig]);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = wn * 32 + tn * 8 + gid;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S_hT[col][k + 2 * tig]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S_hT[col][k + 8 + 2 * tig]);
        st_mma_m16n8k16_f16_f32(acc[tn][0], acc[tn][1], acc[tn][2], acc[tn][3], a0, a1, a2, a3, b0, b1);
      }
    }
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int c0 = wn * 32 + tn * 8 + 2 * tig;
      if (r0 < L) {
        __half2* up = reinterpret_cast<__half2*>(wy_U_to_Del_f16 + (hv * M + t0 + r0) * 128 + j0 + c0);
        const float2 u0 = __half22float2(*up);
        const float d0 = u0.x - acc[tn][0], d1 = u0.y - acc[tn][1];
        *up = __floats2half2_rn(d0, d1);
        s_Del_T[c0][r0] = __float2half_rn(d0);
        s_Del_T[c0 + 1][r0] = __float2half_rn(d1);
      } else {
        s_Del_T[c0][r0] = zero_h; s_Del_T[c0 + 1][r0] = zero_h;
      }
      if (r1 < L) {
        __half2* up = reinterpret_cast<__half2*>(wy_U_to_Del_f16 + (hv * M + t0 + r1) * 128 + j0 + c0);
        const float2 u1 = __half22float2(*up);
        const float d2 = u1.x - acc[tn][2], d3 = u1.y - acc[tn][3];
        *up = __floats2half2_rn(d2, d3);
        s_Del_T[c0][r1] = __float2half_rn(d2);
        s_Del_T[c0 + 1][r1] = __float2half_rn(d3);
      } else {
        s_Del_T[c0][r1] = zero_h; s_Del_T[c0 + 1][r1] = zero_h;
      }
    }
    __syncthreads();

    // 2. S_new = g_end * S + (g_tail * K)^T @ Delta
    const float g_end = s_gi[L - 1];
    for (int d_base = 0; d_base < 128; d_base += 64) {
      for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
        const int s = idx >> 4, d4 = (idx & 15) << 2;
        if (s < L) {
          const float gt = s_gt[s];
          const float4 kv = *reinterpret_cast<const float4*>(
              qkv_act + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d4);
          s_A[d4 + 0][s] = __float2half_rn(gt * kv.x);
          s_A[d4 + 1][s] = __float2half_rn(gt * kv.y);
          s_A[d4 + 2][s] = __float2half_rn(gt * kv.z);
          s_A[d4 + 3][s] = __float2half_rn(gt * kv.w);
        } else {
          s_A[d4 + 0][s] = zero_h; s_A[d4 + 1][s] = zero_h; s_A[d4 + 2][s] = zero_h; s_A[d4 + 3][s] = zero_h;
        }
      }
      __syncthreads();
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int c0 = wn * 32 + tn * 8 + 2 * tig;
        acc[tn][0] = s_S[d_base + r0][c0]     * g_end;
        acc[tn][1] = s_S[d_base + r0][c0 + 1] * g_end;
        acc[tn][2] = s_S[d_base + r1][c0]     * g_end;
        acc[tn][3] = s_S[d_base + r1][c0 + 1] * g_end;
      }
      #pragma unroll
      for (int k = 0; k < kStWy64; k += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 8 + 2 * tig]);
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col = wn * 32 + tn * 8 + gid;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Del_T[col][k + 2 * tig]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Del_T[col][k + 8 + 2 * tig]);
          st_mma_m16n8k16_f16_f32(acc[tn][0], acc[tn][1], acc[tn][2], acc[tn][3], a0, a1, a2, a3, b0, b1);
        }
      }
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int c0 = wn * 32 + tn * 8 + 2 * tig;
        s_S[d_base + r0][c0]     = acc[tn][0];
        s_S[d_base + r0][c0 + 1] = acc[tn][1];
        s_S[d_base + r1][c0]     = acc[tn][2];
        s_S[d_base + r1][c0 + 1] = acc[tn][3];
        s_S_hT[c0][d_base + r0]     = __float2half_rn(acc[tn][0]);
        s_S_hT[c0 + 1][d_base + r0] = __float2half_rn(acc[tn][1]);
        s_S_hT[c0][d_base + r1]     = __float2half_rn(acc[tn][2]);
        s_S_hT[c0 + 1][d_base + r1] = __float2half_rn(acc[tn][3]);
      }
      __syncthreads();
    }
  }

  // Write updated BF16 state_S back
  for (int idx = tid; idx < 128 * 16; idx += 256) {
    const int d = idx >> 4;
    const int c4 = (idx & 15) << 2;
    __nv_bfloat16* dp = S_h + d * 128 + j0 + c4;
    *reinterpret_cast<__nv_bfloat162*>(dp)     = __floats2bfloat162_rn(s_S[d][c4 + 0], s_S[d][c4 + 1]);
    *reinterpret_cast<__nv_bfloat162*>(dp + 2) = __floats2bfloat162_rn(s_S[d][c4 + 2], s_S[d][c4 + 3]);
  }
}

__global__ __launch_bounds__(256, 2)
void k_gdn_wy64_output_par(
    const float* __restrict__ qkv_act,
    const __half* __restrict__ wy_Del_f16,
    const __half* __restrict__ wy_QK_f16,
    const float* __restrict__ wy_ginit,
    const __half* __restrict__ wy_S_hist_f16,
    float* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  __shared__ __align__(16) __half s_S_hT[64][136];
  __shared__ __align__(16) __half s_A[64][136];
  __shared__ __align__(16) __half s_Del_T[64][72];
  __shared__ float s_gi[kStWy64];

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int32_t ci = static_cast<int32_t>(blockIdx.y);
  const int64_t j0 = static_cast<int64_t>(blockIdx.z) * 64;
  const int32_t t0 = ci * kStWy64;
  const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
  if (hv >= Hv || L <= 0) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5, lane = tid & 31;
  const int wm = warp_id >> 1;
  const int wn = warp_id & 1;
  const int gid = lane >> 2;
  const int tig = lane & 3;
  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;

  const int64_t hk = hv % Hk;
  const int64_t q_off_base = hk * 128;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  const __half zero_h = __float2half_rn(0.0f);
  const float q_scale = rsqrtf(128.0f);

  if (tid < kStWy64) {
    s_gi[tid] = (tid < L) ? wy_ginit[(hv * n_chunks + ci) * kStWy64 + tid] : 0.0f;
  }
  const __half* sh_src = wy_S_hist_f16 + ((hv * n_chunks + ci) * 128 + j0) * 128;
  for (int idx = tid; idx < 64 * 16; idx += 256) {
    const int c = idx >> 4, d8 = (idx & 15) << 3;
    *reinterpret_cast<uint4*>(&s_S_hT[c][d8]) = *reinterpret_cast<const uint4*>(sh_src + c * 128 + d8);
  }
  for (int idx = tid; idx < kStWy64 * 32; idx += 256) {
    const int t = idx >> 5, d4 = (idx & 31) << 2;
    if (t < L) {
      const float gi = s_gi[t];
      const float4 qv = *reinterpret_cast<const float4*>(
          qkv_act + static_cast<size_t>(t0 + t) * conv_dim + q_off_base + d4);
      s_A[t][d4 + 0] = __float2half_rn(gi * qv.x);
      s_A[t][d4 + 1] = __float2half_rn(gi * qv.y);
      s_A[t][d4 + 2] = __float2half_rn(gi * qv.z);
      s_A[t][d4 + 3] = __float2half_rn(gi * qv.w);
    } else {
      s_A[t][d4 + 0] = zero_h; s_A[t][d4 + 1] = zero_h; s_A[t][d4 + 2] = zero_h; s_A[t][d4 + 3] = zero_h;
    }
  }
  for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
    const int t = idx >> 4, c4 = (idx & 15) << 2;
    if (t < L) {
      const __half* dp = wy_Del_f16 + (hv * M + t0 + t) * 128 + j0 + c4;
      s_Del_T[c4 + 0][t] = dp[0]; s_Del_T[c4 + 1][t] = dp[1];
      s_Del_T[c4 + 2][t] = dp[2]; s_Del_T[c4 + 3][t] = dp[3];
    } else {
      s_Del_T[c4 + 0][t] = zero_h; s_Del_T[c4 + 1][t] = zero_h;
      s_Del_T[c4 + 2][t] = zero_h; s_Del_T[c4 + 3][t] = zero_h;
    }
  }
  __syncthreads();

  float acc[4][4] = {{0}};
  #pragma unroll
  for (int k = 0; k < 128; k += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 2 * tig]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 2 * tig]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 8 + 2 * tig]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 8 + 2 * tig]);
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col = wn * 32 + tn * 8 + gid;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S_hT[col][k + 2 * tig]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S_hT[col][k + 8 + 2 * tig]);
      st_mma_m16n8k16_f16_f32(acc[tn][0], acc[tn][1], acc[tn][2], acc[tn][3], a0, a1, a2, a3, b0, b1);
    }
  }
  __syncthreads();

  const __half* qk_src = wy_QK_f16 + (hv * n_chunks + ci) * (kStWy64 * kStWy64);
  for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
    const int r = idx >> 3, c8 = (idx & 7) << 3;
    *reinterpret_cast<uint4*>(&s_A[r][c8]) = *reinterpret_cast<const uint4*>(qk_src + r * kStWy64 + c8);
  }
  __syncthreads();

  #pragma unroll
  for (int k = 0; k < kStWy64; k += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 2 * tig]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 2 * tig]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[r0][k + 8 + 2 * tig]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[r1][k + 8 + 2 * tig]);
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col = wn * 32 + tn * 8 + gid;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Del_T[col][k + 2 * tig]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Del_T[col][k + 8 + 2 * tig]);
      st_mma_m16n8k16_f16_f32(acc[tn][0], acc[tn][1], acc[tn][2], acc[tn][3], a0, a1, a2, a3, b0, b1);
    }
  }

  #pragma unroll
  for (int tn = 0; tn < 4; ++tn) {
    const int c0 = wn * 32 + tn * 8 + 2 * tig;
    if (r0 < L) {
      *reinterpret_cast<float2*>(gdn_raw_out + static_cast<size_t>(t0 + r0) * (Hv * 128) + hv * 128 + j0 + c0) =
          make_float2(acc[tn][0] * q_scale, acc[tn][1] * q_scale);
    }
    if (r1 < L) {
      *reinterpret_cast<float2*>(gdn_raw_out + static_cast<size_t>(t0 + r1) * (Hv * 128) + hv * 128 + j0 + c0) =
          make_float2(acc[tn][2] * q_scale, acc[tn][3] * q_scale);
    }
  }
}

#if defined(STRATA_HIP_AMD) && defined(STRATA_RDNA35_SCALE_HIP_HEADERS)
#include "strata_rdna35_gdn_wy.cuh"
#endif  // STRATA_HIP_AMD && STRATA_RDNA35_SCALE_HIP_HEADERS

// -----------------------------------------------------------------------------
// 6. Native QSA (Qwen Sparse Attention) Indexer & Sparse FlashPrefill Kernels
//    Exact Qwen4ExpTextQSAIndexer semantics:
//      - index_nh = 4, index_nkv = 1, index_hd = 128, compress = 4, budget = 2048 (topk = 512 blocks)
//      - q = RoPE(RMSNorm(qk[:, :512]), pos)
//      - raw_k = qk[:, 512:640] cached unnormed/unroped
//      - block_k[b] = RoPE(RMSNorm(fp16(mean(raw_k[4b..4b+3]))), 4b)
//      - score[b] = sum_{h=0..3} relu(dot(q[h], block_k[b]))
//      - keep top-512 complete blocks (sorted ascending) + incomplete tail block [4*n_complete..pos]
// -----------------------------------------------------------------------------

// Phase 1: Q RMSNorm + partial RoPE -> d_qsa_qrot[M, 4, 128] FP16, and store raw_k -> d_qsa_raw_k[pos, 128] FP16
// Grid: dim3(5, M), Block: 128 (blocks 0..3 = Q heads, block 4 = raw_k copy)
__global__ __launch_bounds__(128)
void k_qsa_prep_q_rawk_fp16(
    const float* __restrict__ qsa_qk,     // [M, 640]
    const float* __restrict__ q_norm_w,   // [128] (already +1.0)
    __half* __restrict__ qsa_qrot,        // [M, 4, 128]
    __half* __restrict__ qsa_raw_k,       // [max_ctx, 128]
    const int32_t* __restrict__ d_pos0,
    int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    const int32_t* __restrict__ d_rope_delta = nullptr) {
  const int h = blockIdx.x;  // 0..3 = Q, 4 = raw_k
  const int m = blockIdx.y;
  const int d = threadIdx.x; // 0..127
  const int32_t pos = *d_pos0 + m;
  const int32_t rope_pos = pos + (d_rope_delta ? *d_rope_delta : 0);
  const int32_t* mp3 = d_mrope_pos ? (d_mrope_pos + static_cast<size_t>(m) * 3) : nullptr;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;

  if (h == 4) {
    qsa_raw_k[static_cast<size_t>(pos & (kQsaRawRing - 1)) * 128 + d] =
        __float2half_rn(qsa_qk[static_cast<size_t>(m) * 640 + 512 + d]);
    return;
  }

  __shared__ float s_vec[128];
  __shared__ float smem[4];
  __shared__ float s_inv;

  const float v = qsa_qk[static_cast<size_t>(m) * 640 + h * 128 + d];
  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_inv = eval_rsqrt(is_neutr, tbl, tot * (1.0f / 128.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  s_vec[d] = v * s_inv * q_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  qsa_qrot[(static_cast<size_t>(m) * 4 + h) * 128 + d] = __float2half_rn(out_v);
}

// Phase 2: Pool newly completed 4-token blocks -> k_layernorm + partial RoPE at block start (4*b)
// Grid: dim3((M + 3) / 4 + 1, 1), Block: 128
__global__ __launch_bounds__(128)
void k_qsa_pool_blocks_fp16(
    const __half* __restrict__ qsa_raw_k,  // [max_ctx, 128]
    const float* __restrict__ k_norm_w,    // [128] (already +1.0)
    __half* __restrict__ qsa_blk_k,        // [max_ctx/4, 128]
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    const int32_t* __restrict__ d_rope_delta = nullptr) {
  const int32_t pos0 = *d_pos0;
  const int32_t b_first = pos0 >> 2;
  const int32_t b_end = (pos0 + M) >> 2;  // exclusive: block b finishes at 4*b + 3 < pos0 + M
  const int32_t b = b_first + static_cast<int32_t>(blockIdx.x);
  if (b >= b_end) return;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;

  const int d = threadIdx.x;
  const int32_t p_start = b << 2;
  const int32_t rope_p_start = p_start + (d_rope_delta ? *d_rope_delta : 0);
  const int32_t m_local = p_start - pos0;
  const int32_t* mp3 = (d_mrope_pos != nullptr && m_local >= 0 && m_local < M)
                           ? (d_mrope_pos + static_cast<size_t>(m_local) * 3)
                           : nullptr;
  const int32_t rm = kQsaRawRing - 1;
  const float m_raw = 0.25f * (
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 0) & rm) * 128 + d]) +
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 1) & rm) * 128 + d]) +
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 2) & rm) * 128 + d]) +
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 3) & rm) * 128 + d]));
  const float v = __half2float(__float2half_rn(m_raw));

  __shared__ float s_vec[128];
  __shared__ float smem[4];
  __shared__ float s_inv;

  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_inv = eval_rsqrt(is_neutr, tbl, tot * (1.0f / 128.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  s_vec[d] = v * s_inv * k_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_mrope_sincos_yarn(rope_p_start, mp3, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_mrope_sincos_yarn(rope_p_start, mp3, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  qsa_blk_k[static_cast<size_t>(b) * 128 + d] = __float2half_rn(out_v);
}

// Phase 3: Score all complete blocks & select exact Top-K (K=512) blocks sorted ascending!
// Exact 2-pass monotonic non-negative IEEE-754 histogram Top-K + 512-elem bitonic sort in SMEM!
// Grid: dim3(M, 1), Block: 256 (1 CTA per query token)
static constexpr int32_t kQsaTopkBlks = 512;

__global__ __launch_bounds__(256)
void k_qsa_score_topk_fp16(
    const __half* __restrict__ qsa_qrot,   // [M, 4, 128]
    const __half* __restrict__ qsa_blk_k,  // [max_blks, 128]
    uint32_t* __restrict__ qsa_scores_u,   // [M, max_blks] scratch (IEEE-754 uint bits of score >= 0)
    int32_t* __restrict__ qsa_sel_blks,    // [M, kQsaTopkBlks]
    int32_t* __restrict__ qsa_n_sel,       // [M] (-1 => dense causal, else kQsaTopkBlks)
    const int32_t* __restrict__ d_pos0,
    int32_t max_blks) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int32_t pos = *d_pos0 + m;
  const int32_t n_blks = (pos + 1) >> 2;
  if (n_blks <= kQsaTopkBlks) {
    if (tid == 0) qsa_n_sel[m] = -1;
    return;
  }

  __shared__ __half2 s_q[4][64];     // 1,024 B
  __shared__ uint32_t s_hist[2048];  // 8,192 B (11-bit monotonic IEEE-754 float histogram!)
  __shared__ int32_t s_sel[kQsaTopkBlks];  // 2,048 B
  __shared__ uint32_t s_meta[8];     // [0]=bin0, [1]=need0, [2]=bin1, [3]=need1, [4]=out_cnt, [5]=eq_cnt

  // Load 4 Q heads into SMEM (4 * 64 = 256 half2 -> 1 per thread!)
  {
    const int h = tid >> 6;
    const int d2 = tid & 63;
    s_q[h][d2] = *reinterpret_cast<const __half2*>(qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
  }
  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  if (tid < 8) s_meta[tid] = 0u;
  __syncthreads();

  uint32_t* sc_row = qsa_scores_u + static_cast<size_t>(m) * max_blks;

  // Score blocks: 1 warp scores 1 block at a time (32 lanes x 2 half2 = 64 half2 = 128 dims!)
  // Wait: 8 warps x 1 block = 8 blocks per loop iter, 100% coalesced 64-bit loads!
  const int lane2 = lane << 1;
  const __half2 q0_a = s_q[0][lane2], q0_b = s_q[0][lane2 + 1];
  const __half2 q1_a = s_q[1][lane2], q1_b = s_q[1][lane2 + 1];
  const __half2 q2_a = s_q[2][lane2], q2_b = s_q[2][lane2 + 1];
  const __half2 q3_a = s_q[3][lane2], q3_b = s_q[3][lane2 + 1];

  for (int b = wid; b < n_blks; b += 8) {
    const __half2* kp = reinterpret_cast<const __half2*>(qsa_blk_k + static_cast<size_t>(b) * 128 + (lane2 << 1));
    const __half2 ka = __ldg(kp);
    const __half2 kb = __ldg(kp + 1);
    const __half2 p0 = __hfma2(q0_b, kb, __hmul2(q0_a, ka));
    const __half2 p1 = __hfma2(q1_b, kb, __hmul2(q1_a, ka));
    const __half2 p2 = __hfma2(q2_b, kb, __hmul2(q2_a, ka));
    const __half2 p3 = __hfma2(q3_b, kb, __hmul2(q3_a, ka));
    const float2 f0 = __half22float2(p0);
    const float2 f1 = __half22float2(p1);
    const float2 f2 = __half22float2(p2);
    const float2 f3 = __half22float2(p3);
    float d0 = warp_reduce_sum(f0.x + f0.y);
    float d1 = warp_reduce_sum(f1.x + f1.y);
    float d2 = warp_reduce_sum(f2.x + f2.y);
    float d3 = warp_reduce_sum(f3.x + f3.y);
    if (lane == 0) {
      const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      const uint32_t u = __float_as_uint(sc) & 0x7FFFFFFFu;  // sc >= 0 -> strictly monotonic!
      sc_row[b] = u;
      atomicAdd(&s_hist[u >> 20], 1u);
    }
  }
  __syncthreads();

  // Pass 1 threshold: find coarse bin0 (bits 30..20) containing the 512th largest score
  if (tid == 0) {
    uint32_t cum = 0;
    uint32_t b0 = 0;
    for (int i = 2047; i >= 0; --i) {
      const uint32_t c = s_hist[i];
      if (cum + c >= static_cast<uint32_t>(kQsaTopkBlks)) {
        b0 = static_cast<uint32_t>(i);
        break;
      }
      cum += c;
    }
    s_meta[0] = b0;
    s_meta[1] = static_cast<uint32_t>(kQsaTopkBlks) - cum;
  }
  __syncthreads();
  const uint32_t bin0 = s_meta[0];
  const uint32_t need0 = s_meta[1];

  // Reset s_hist for Pass 2 (fine bits 19..9 inside bin0!)
  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  __syncthreads();

  for (int b = tid; b < n_blks; b += 256) {
    const uint32_t u = sc_row[b];
    if ((u >> 20) == bin0) {
      atomicAdd(&s_hist[(u >> 9) & 2047u], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t cum = 0;
    uint32_t b1 = 0;
    for (int i = 2047; i >= 0; --i) {
      const uint32_t c = s_hist[i];
      if (cum + c >= need0) {
        b1 = static_cast<uint32_t>(i);
        break;
      }
      cum += c;
    }
    s_meta[2] = b1;
    s_meta[3] = need0 - cum;
  }
  __syncthreads();

  const uint32_t hi_thresh = (bin0 << 11) | s_meta[2];  // bits 30..9
  const uint32_t need_eq = s_meta[3];

  // Gather exact kQsaTopkBlks indices: all blocks with (u >> 9) > hi_thresh, plus exact need_eq ties!
  for (int b = tid; b < n_blks; b += 256) {
    const uint32_t hi = sc_row[b] >> 9;
    if (hi > hi_thresh) {
      const uint32_t pos_out = atomicAdd(&s_meta[4], 1u);
      if (pos_out < static_cast<uint32_t>(kQsaTopkBlks)) s_sel[pos_out] = b;
    } else if (hi == hi_thresh) {
      const uint32_t eq_idx = atomicAdd(&s_meta[5], 1u);
      if (eq_idx < need_eq) {
        const uint32_t pos_out = atomicAdd(&s_meta[4], 1u);
        if (pos_out < static_cast<uint32_t>(kQsaTopkBlks)) s_sel[pos_out] = b;
      }
    }
  }
  __syncthreads();

  // Sort s_sel[0..511] ascending via 512-element bitonic sort (256 threads = 1 compare/thread per step!)
  for (int k = 2; k <= kQsaTopkBlks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      // Map thread tid (0..255) to the tid-th pair (i, ixj) with (i & j) == 0
      const int mask = j - 1;
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int ixj = i | j;
      const int32_t a = s_sel[i];
      const int32_t b = s_sel[ixj];
      const bool asc = ((i & k) == 0);
      if (asc ? (a > b) : (a < b)) {
        s_sel[i] = b;
        s_sel[ixj] = a;
      }
      __syncthreads();
    }
  }

  int32_t* dst = qsa_sel_blks + static_cast<size_t>(m) * kQsaTopkBlks;
  dst[tid] = s_sel[tid];
  dst[tid + 256] = s_sel[tid + 256];
  if (tid == 0) qsa_n_sel[m] = kQsaTopkBlks;
}


// Phase 4: Exact Per-Token QSA Sparse Native FP16 Tensor-Core FlashPrefill!
// Grid: dim3(Hkv, M), Block: 128 (4 warps split D=256 into 4x64; 1 token = G=12 Q-heads <= 16!)
// Dynamic SMEM: ~50 KB (2 CTAs/SM!), CONSTANT O(1) work (<= 65 KV tiles) at 32K / 64K / 128K!
static constexpr int32_t kQsaFlashSmemBytes = 8192 + 16384 + 8192 + 1024 + 2048 + static_cast<int32_t>(sizeof(FastSmemSplineBuf)) + 512;

__global__ __launch_bounds__(128, 2)
void k_attn_gqa_qsa_flash_prefill_fp16(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int32_t* __restrict__ qsa_sel_blks,  // [M, kQsaTopkBlks]
    const int32_t* __restrict__ qsa_n_sel,     // [M]
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_q = reinterpret_cast<__half*>(smem_raw);                                   // [16][256]     =  8,192 B
  __half* s_kv = reinterpret_cast<__half*>(smem_raw + 8192);                           // [32][256]     = 16,384 B
  float* s_spart = reinterpret_cast<float*>(smem_raw + 24576);                         // [4][16][32]   =  8,192 B
  __half* s_p = reinterpret_cast<__half*>(smem_raw + 32768);                           // [16][32]      =  1,024 B
  int32_t* s_sel = reinterpret_cast<int32_t*>(smem_raw + 33792);                       // [512]         =  2,048 B
  FastSmemSplineBuf* s_exp = reinterpret_cast<FastSmemSplineBuf*>(smem_raw + 35840);   // 13,824 B
  float* s_meta = reinterpret_cast<float*>(smem_raw + 35840 + sizeof(FastSmemSplineBuf));  // m_i[16], l_i[16], alpha[16], inv_l[16] = 256 B
  float* s_m = s_meta;
  float* s_l = s_meta + 16;
  float* s_alpha = s_meta + 32;
  float* s_inv_l = s_meta + 48;

  const int kvh = blockIdx.x;
  const int m = blockIdx.y;
  const int G = Hq / Hkv;
  if (m >= M || G > 16) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3 (each warp owns 64 D-dims = 8 chunks of 8 half!)
  const int lane = tid & 31;
  const int grp = lane >> 2;  // 0..7
  const int t4 = lane & 3;
  const int r0 = grp;
  const int r8 = grp + 8;

  FastSmemSplineRegs exp_r{};
  if (is_neutr) {
    exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
    load_fast_smem_spline(exp_r, s_exp, tbl, tid, 128);
  }
  if (tid < 16) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
  }

  const int32_t pos0 = *d_pos0;
  const int32_t eff_len = pos0 + m + 1;
  const int32_t n_sel = qsa_n_sel[m];
  const int32_t blk_toks = (n_sel >= 0) ? (n_sel << 2) : 0;
  const int32_t tail0 = (eff_len >> 2) << 2;
  const int32_t work_len = (n_sel >= 0) ? (blk_toks + (eff_len - tail0)) : eff_len;

  if (n_sel > 0) {
    const int32_t* sel_src = qsa_sel_blks + static_cast<size_t>(m) * kQsaTopkBlks;
    for (int i = tid; i < n_sel; i += 128) s_sel[i] = sel_src[i];
  }

  const int hd8 = hd >> 3;
  // Load G Q-heads into XOR-swizzled s_q[16][256]
  for (int idx = tid; idx < 16 * hd8; idx += 128) {
    const int r = idx / hd8;
    const int c = idx - r * hd8;
    const int c_phys = c ^ (r & 7);
    __half2* dst = reinterpret_cast<__half2*>(s_q + (r << 8) + (c_phys << 3));
    if (r < G) {
      const int qh = kvh * G + r;
      const float* qp = q_rot + static_cast<size_t>(m) * (Hq * hd) + qh * hd + (c << 3);
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst[0] = __floats2half2_rn(f0.x, f0.y);
      dst[1] = __floats2half2_rn(f0.z, f0.w);
      dst[2] = __floats2half2_rn(f1.x, f1.y);
      dst[3] = __floats2half2_rn(f1.z, f1.w);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  auto map_lt = [&](int32_t lt) -> int32_t {
    if (n_sel >= 0) {
      if (lt < blk_toks) return (s_sel[lt >> 2] << 2) + (lt & 3);
      return tail0 + (lt - blk_toks);
    }
    return lt;
  };

  auto issue_sparse_kv = [&](const __half* kv_cache, int lt0) {
    for (int idx = tid; idx < 32 * hd8; idx += 128) {
      const int tk = idx / hd8;
      const int c = idx - tk * hd8;
      const int c_phys = c ^ (tk & 7);
      void* dst = s_kv + (tk << 8) + (c_phys << 3);
      const int32_t lt = lt0 + tk;
      if (lt < work_len) {
        const int32_t t_kv = map_lt(lt);
        const __half* src = kv_cache + (static_cast<size_t>(t_kv) * Hkv + kvh) * hd + (c << 3);
        cp_async_cg_16(dst, src);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  const int c_beg = wid << 3;  // 0, 8, 16, 24 (each warp covers 64 D-dims = 8 chunks!)
  const int c_end = min(c_beg + 8, hd8);
  const float scale = rsqrtf(static_cast<float>(hd));

  float o_acc[8][4] = {{0.0f}};
  float ex = 0.0f, tl = 0.0f;

  const int q_ld_r = lane & 15;
  const int q_ld_c_off = lane >> 4;
  const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off = (lane >> 3) & 1;
  const int v_ld_tk_off = lane & 15;
  const int v_ld_c_off = lane >> 4;

  for (int lt0 = 0; lt0 < work_len; lt0 += 32) {
    const int nt = min(32, work_len - lt0);
    issue_sparse_kv(kv_k_cache, lt0);
    cp_async_wait<0>();
    __syncthreads();

    // 1. Each warp computes partial S[16x32] over its 64 D-dims
    float s[4][4] = {{0.0f}};
    for (int c0 = c_beg; c0 < c_end; c0 += 2) {
      uint32_t qa0, qa1, qa2, qa3;
      st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                     s_q + (q_ld_r << 8) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3));
      {
        uint32_t kb00, kb01, kb10, kb11;
        const int kr = k_ld_r_off;
        st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                       s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
        st_mma_m16n8k16_f16_f32(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
        st_mma_m16n8k16_f16_f32(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
      }
      {
        uint32_t kb20, kb21, kb30, kb31;
        const int kr = 16 + k_ld_r_off;
        st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                       s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
        st_mma_m16n8k16_f16_f32(s[2][0], s[2][1], s[2][2], s[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
        st_mma_m16n8k16_f16_f32(s[3][0], s[3][1], s[3][2], s[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
      }
    }
    float* sp_w = s_spart + wid * 512;
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col = (tn << 3) + (t4 << 1);
      sp_w[r0 * 32 + col]     = s[tn][0];
      sp_w[r0 * 32 + col + 1] = s[tn][1];
      sp_w[r8 * 32 + col]     = s[tn][2];
      sp_w[r8 * 32 + col + 1] = s[tn][3];
    }
    __syncthreads();

    // 2. Issue async sparse V load IMMEDIATELY to overlap with softmax!
    issue_sparse_kv(kv_v_cache, lt0);

    // 3. Online softmax: 4 warps x 4 rows/warp = 16 rows (32 lanes = 32 KV cols!)
    #pragma unroll
    for (int sr = 0; sr < 4; ++sr) {
      const int r = (wid << 2) + sr;
      if (r < G) {
        const float raw = (lane < nt)
            ? ((s_spart[0 * 512 + r * 32 + lane] + s_spart[1 * 512 + r * 32 + lane] +
                s_spart[2 * 512 + r * 32 + lane] + s_spart[3 * 512 + r * 32 + lane]) * scale)
            : -1e30f;
        float mt = raw;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, off));
        const float m_old = s_m[r];
        const float m_new = fmaxf(m_old, mt);
        float alpha = 0.0f;
        if (lane == 0) {
          if (m_old > -1e29f) alpha = eval_fast_exp_smem(is_neutr, m_old - m_new, exp_r, s_exp, tbl, &ex, &tl);
          s_alpha[r] = alpha;
          s_m[r] = m_new;
        }
        const float w = (lane < nt) ? eval_fast_exp_smem(is_neutr, raw - m_new, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
        s_p[r * 32 + lane] = __float2half_rn(w);
        const float lt_sum = warp_reduce_sum(w);
        if (lane == 0) s_l[r] = s_l[r] * alpha + lt_sum;
      } else {
        s_p[r * 32 + lane] = __float2half_rn(0.0f);
        if (lane == 0) s_alpha[r] = 1.0f;
      }
    }

    cp_async_wait<0>();
    __syncthreads();

    // 4. Rescale O & accumulate O += P @ V over this warp's 64 D-dims
    const float a0 = s_alpha[r0];
    const float a8 = s_alpha[r8];
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      o_acc[dn][0] *= a0; o_acc[dn][1] *= a0;
      o_acc[dn][2] *= a8; o_acc[dn][3] *= a8;
    }

    const uint32_t pa00 = *reinterpret_cast<const uint32_t*>(&s_p[r0 * 32 + (t4 << 1)]);
    const uint32_t pa01 = *reinterpret_cast<const uint32_t*>(&s_p[r8 * 32 + (t4 << 1)]);
    const uint32_t pa02 = *reinterpret_cast<const uint32_t*>(&s_p[r0 * 32 + 8 + (t4 << 1)]);
    const uint32_t pa03 = *reinterpret_cast<const uint32_t*>(&s_p[r8 * 32 + 8 + (t4 << 1)]);
    const uint32_t pa10 = *reinterpret_cast<const uint32_t*>(&s_p[r0 * 32 + 16 + (t4 << 1)]);
    const uint32_t pa11 = *reinterpret_cast<const uint32_t*>(&s_p[r8 * 32 + 16 + (t4 << 1)]);
    const uint32_t pa12 = *reinterpret_cast<const uint32_t*>(&s_p[r0 * 32 + 24 + (t4 << 1)]);
    const uint32_t pa13 = *reinterpret_cast<const uint32_t*>(&s_p[r8 * 32 + 24 + (t4 << 1)]);

    #pragma unroll
    for (int dn = 0; dn < 8; dn += 2) {
      const int c_base = c_beg + dn;
      if (c_base < c_end) {
        const int cd = c_base + v_ld_c_off;
        {
          uint32_t vb00, vb01, vb10, vb11;
          const int tk = v_ld_tk_off;
          st_ldmatrix_x4_trans(vb00, vb01, vb10, vb11,
                               s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
          st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                  pa00, pa01, pa02, pa03, vb00, vb01);
          st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                  pa00, pa01, pa02, pa03, vb10, vb11);
        }
        {
          uint32_t vb20, vb21, vb30, vb31;
          const int tk = 16 + v_ld_tk_off;
          st_ldmatrix_x4_trans(vb20, vb21, vb30, vb31,
                               s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
          st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                  pa10, pa11, pa12, pa13, vb20, vb21);
          st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                  pa10, pa11, pa12, pa13, vb30, vb31);
        }
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: inv_l * sigmoid(gate) -> ctx_out
  if (tid < G) {
    s_inv_l[tid] = is_neutr ? eval_fast_softmax_recip(tbl, s_l[tid], eff_len, &ex, &tl) : (1.0f / s_l[tid]);
  }
  __syncthreads();

  if (r0 < G) {
    const float inv_l0 = s_inv_l[r0];
    const int qh0 = kvh * G + r0;
    const float* g0_base = q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
    float* o0_base = ctx_out + static_cast<size_t>(m) * (Hq * hd) + qh0 * hd;
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      if (c_beg + dn < c_end) {
        const int d0 = ((c_beg + dn) << 3) + (t4 << 1);
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(g0_base + d0));
        *reinterpret_cast<float2*>(o0_base + d0) = make_float2(
            (o_acc[dn][0] * inv_l0) * eval_sigmoid(is_neutr, tbl, g0.x, &ex, &tl),
            (o_acc[dn][1] * inv_l0) * eval_sigmoid(is_neutr, tbl, g0.y, &ex, &tl));
      }
    }
  }
  if (r8 < G) {
    const float inv_l8 = s_inv_l[r8];
    const int qh8 = kvh * G + r8;
    const float* g8_base = q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
    float* o8_base = ctx_out + static_cast<size_t>(m) * (Hq * hd) + qh8 * hd;
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      if (c_beg + dn < c_end) {
        const int d0 = ((c_beg + dn) << 3) + (t4 << 1);
        const float2 g8 = __ldg(reinterpret_cast<const float2*>(g8_base + d0));
        *reinterpret_cast<float2*>(o8_base + d0) = make_float2(
            (o_acc[dn][2] * inv_l8) * eval_sigmoid(is_neutr, tbl, g8.x, &ex, &tl),
            (o_acc[dn][3] * inv_l8) * eval_sigmoid(is_neutr, tbl, g8.y, &ex, &tl));
      }
    }
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}


// =============================================================================
// V11.1 High-Speed QSA Kernels:
//   - k_qsa_score_decode_splitk_fp16: 32-CTA Split-K decode scorer -> 32 SMs at 241 GB/s (0.40ms @ 128K!)
//   - k_qsa_score_prefill_tc_fp16: 16-tok-per-CTA FP16 Tensor-Core scorer (16x less blk_k DRAM, uint16_t scores!)
//   - k_qsa_topk_from_u16_fp16: Exact 15-bit FP16 2-pass histogram Top-512 + ascending bitonic sort!
//   - k_attn_gqa_qsa_union4_flash_prefill_fp16: 4-Token-Union Exact-Mask Tensor-Core FlashPrefill (3.3x less KV DRAM!)
// =============================================================================

// 1. 32-CTA Split-K Decode QSA Scorer (M <= 8): Grid dim3(32, M), Block 256
__global__ __launch_bounds__(256)
void k_qsa_score_decode_splitk_fp16(
    const __half* __restrict__ qsa_qrot,    // [M, 4, 128]
    const __half* __restrict__ qsa_blk_k,   // [max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,  // [M, max_blks]
    const int32_t* __restrict__ d_pos0,
    int32_t max_blks) {
  const int sp = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int32_t pos = *d_pos0 + m;
  const int32_t n_blks = (pos + 1) >> 2;
  if (n_blks <= kQsaTopkBlks) return;

  const int32_t n_sp = static_cast<int32_t>(gridDim.x);
  const int32_t chunk = (n_blks + n_sp - 1) / n_sp;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks, b_beg + chunk);
  if (b_beg >= b_end) return;

  __shared__ __half2 s_q[4][64];
  {
    const int h = tid >> 6;
    const int d2 = tid & 63;
    s_q[h][d2] = *reinterpret_cast<const __half2*>(qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
  }
  __syncthreads();

  const int lane2 = lane << 1;
  const __half2 q0_a = s_q[0][lane2], q0_b = s_q[0][lane2 + 1];
  const __half2 q1_a = s_q[1][lane2], q1_b = s_q[1][lane2 + 1];
  const __half2 q2_a = s_q[2][lane2], q2_b = s_q[2][lane2 + 1];
  const __half2 q3_a = s_q[3][lane2], q3_b = s_q[3][lane2 + 1];
  uint16_t* sc_row = qsa_scores_u16 + static_cast<size_t>(m) * max_blks;

  for (int b = b_beg + wid; b < b_end; b += 8) {
    const __half2* kp = reinterpret_cast<const __half2*>(qsa_blk_k + static_cast<size_t>(b) * 128 + (lane2 << 1));
    const __half2 ka = __ldg(kp);
    const __half2 kb = __ldg(kp + 1);
    const float2 f0 = __half22float2(__hfma2(q0_b, kb, __hmul2(q0_a, ka)));
    const float2 f1 = __half22float2(__hfma2(q1_b, kb, __hmul2(q1_a, ka)));
    const float2 f2 = __half22float2(__hfma2(q2_b, kb, __hmul2(q2_a, ka)));
    const float2 f3 = __half22float2(__hfma2(q3_b, kb, __hmul2(q3_a, ka)));
    const float d0 = warp_reduce_sum(f0.x + f0.y);
    const float d1 = warp_reduce_sum(f1.x + f1.y);
    const float d2 = warp_reduce_sum(f2.x + f2.y);
    const float d3 = warp_reduce_sum(f3.x + f3.y);
    if (lane == 0) {
      const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      sc_row[b] = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
    }
  }
}

// 1b. [Track D Item #1 + NEW-P1-1] Opt-in Single-Seq IR-Band Partial-RoPE + Mean-Centered Unit-Sphere QSA Scorer
// Strictly behind STRATA_QSA_IR_BAND=1 (default OFF -> k_qsa_score_decode_splitk_fp16 100% untouched!).
// Zero extra SMEM/VRAM, zero .local spills; lane-0 __shfl_sync broadcasts for mu_b & inv_cn.
// Grid: dim3(32, M), Block: 256
__global__ __launch_bounds__(256)
void k_qsa_score_decode_ir_band_fp16(
    const __half* __restrict__ qsa_qrot,    // [M, 4, 128]
    const __half* __restrict__ qsa_blk_k,   // [max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,  // [M, max_blks]
    const int32_t* __restrict__ d_pos0,
    int32_t max_blks,
    strata::coherence::IrSubspaceMask ir_mask,
    float centroid_weight) {
  const int sp = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int32_t pos = *d_pos0 + m;
  const int32_t n_blks = (pos + 1) >> 2;
  if (n_blks <= kQsaTopkBlks) return;

  const int32_t n_sp = static_cast<int32_t>(gridDim.x);
  const int32_t chunk = (n_blks + n_sp - 1) / n_sp;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks, b_beg + chunk);
  if (b_beg >= b_end) return;

  __shared__ __half2 s_q[4][64];
  {
    const int h = tid >> 6;
    const int d2 = tid & 63;
    s_q[h][d2] = *reinterpret_cast<const __half2*>(qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
  }
  __syncthreads();

  const int lane2 = lane << 1;
  const int d_base = lane << 2;
  const uint32_t m_bits =
      (ir_mask.contains(d_base + 0) ? 1u : 0u) |
      (ir_mask.contains(d_base + 1) ? 2u : 0u) |
      (ir_mask.contains(d_base + 2) ? 4u : 0u) |
      (ir_mask.contains(d_base + 3) ? 8u : 0u);
  const float inv_n_ir = (ir_mask.n_ir > 0) ? (1.0f / static_cast<float>(ir_mask.n_ir)) : 0.0f;

  const __half2 q0_a = s_q[0][lane2], q0_b = s_q[0][lane2 + 1];
  const __half2 q1_a = s_q[1][lane2], q1_b = s_q[1][lane2 + 1];
  const __half2 q2_a = s_q[2][lane2], q2_b = s_q[2][lane2 + 1];
  const __half2 q3_a = s_q[3][lane2], q3_b = s_q[3][lane2 + 1];
  uint16_t* sc_row = qsa_scores_u16 + static_cast<size_t>(m) * max_blks;

  for (int b = b_beg + wid; b < b_end; b += 8) {
    const __half2* kp = reinterpret_cast<const __half2*>(qsa_blk_k + static_cast<size_t>(b) * 128 + (lane2 << 1));
    const __half2 ka = __ldg(kp);
    const __half2 kb = __ldg(kp + 1);
    const float2 kfa = __half22float2(ka);
    const float2 kfb = __half22float2(kb);

    const float2 f0 = __half22float2(__hfma2(q0_b, kb, __hmul2(q0_a, ka)));
    const float2 f1 = __half22float2(__hfma2(q1_b, kb, __hmul2(q1_a, ka)));
    const float2 f2 = __half22float2(__hfma2(q2_b, kb, __hmul2(q2_a, ka)));
    const float2 f3 = __half22float2(__hfma2(q3_b, kb, __hmul2(q3_a, ka)));
    const float d0 = warp_reduce_sum(f0.x + f0.y);
    const float d1 = warp_reduce_sum(f1.x + f1.y);
    const float d2 = warp_reduce_sum(f2.x + f2.y);
    const float d3 = warp_reduce_sum(f3.x + f3.y);

    // [NEW-P0-2] Broadcast lane-0 reduced mu_b & inv_cn to all 32 logical warp lanes
    const float m0 = (m_bits & 1u) ? 1.0f : 0.0f;
    const float m1 = (m_bits & 2u) ? 1.0f : 0.0f;
    const float m2 = (m_bits & 4u) ? 1.0f : 0.0f;
    const float m3 = (m_bits & 8u) ? 1.0f : 0.0f;
    float mu_b = warp_reduce_sum(kfa.x * m0 + kfa.y * m1 + kfb.x * m2 + kfb.y * m3) * inv_n_ir;
    mu_b = __shfl_sync(0xFFFFFFFFu, mu_b, 0);
    const float c0 = (kfa.x - mu_b) * m0;
    const float c1 = (kfa.y - mu_b) * m1;
    const float c2 = (kfb.x - mu_b) * m2;
    const float c3 = (kfb.y - mu_b) * m3;
    const float cn2 = warp_reduce_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
    float inv_cn = (lane == 0) ? rsqrtf(fmaxf(cn2, 1.0e-12f)) : 0.0f;
    inv_cn = __shfl_sync(0xFFFFFFFFu, inv_cn, 0);
    const float u0 = c0 * inv_cn, u1 = c1 * inv_cn, u2 = c2 * inv_cn, u3 = c3 * inv_cn;
    // Convert q*_a/q*_b on the fly to avoid holding 16 duplicate FP32 regs live across loop (STACK:0!)
    auto ir_head_dot = [&](__half2 qa_h, __half2 qb_h) -> float {
      const float2 qa = __half22float2(qa_h);
      const float2 qb = __half22float2(qb_h);
      return warp_reduce_sum(qa.x * u0 + qa.y * u1 + qb.x * u2 + qb.y * u3);
    };
    const float ir0 = ir_head_dot(q0_a, q0_b);
    const float ir1 = ir_head_dot(q1_a, q1_b);
    const float ir2 = ir_head_dot(q2_a, q2_b);
    const float ir3 = ir_head_dot(q3_a, q3_b);

    if (lane == 0) {
      const float sc_base = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      const float sc_ir   = fmaxf(ir0, 0.0f) + fmaxf(ir1, 0.0f) + fmaxf(ir2, 0.0f) + fmaxf(ir3, 0.0f);
      const float sc = sc_base + centroid_weight * sc_ir;
      sc_row[b] = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
    }
  }
}

// 2. 16-Token-per-CTA FP16 Tensor-Core Prefill QSA Scorer: Grid dim3((M + 15) / 16, 4), Block 128 (4 warps = 4 Q-heads!)
__global__ __launch_bounds__(128, 3)
void k_qsa_score_prefill_tc_fp16(
    const __half* __restrict__ qsa_qrot,    // [M, 4, 128]
    const __half* __restrict__ qsa_blk_k,   // [max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,  // [M, max_blks]
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t max_blks, int32_t m_off = 0) {
  const int m_loc = static_cast<int>(blockIdx.x) * 16;
  const int sp = static_cast<int>(blockIdx.y);
  const int n_sp = static_cast<int>(gridDim.y);
  if (m_loc >= M) return;
  const int m_base = m_off + m_loc;

  const int32_t pos0 = *d_pos0;
  const int m_cnt = min(16, M - m_loc);
  const int32_t n_blks_max = (pos0 + m_base + m_cnt) >> 2;
  if (n_blks_max <= kQsaTopkBlks) return;

  const int32_t chunk = (((n_blks_max + n_sp - 1) / n_sp) + 31) & ~31;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks_max, b_beg + chunk);
  if (b_beg >= b_end) return;

  __shared__ __align__(16) __half s_q[4][16 * 128];   // 16,384 B (XOR-swizzled: c_phys = c ^ (r & 7))
  __shared__ __align__(16) __half s_k[32 * 128];      //  8,192 B (XOR-swizzled: c_phys = c ^ (tk & 7))
  __shared__ float s_sc[4][16][32];                   //  8,192 B

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3 = Q head h!
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = grp, r8 = grp + 8;

  // Load 4 x [16, 128] Q heads into XOR-swizzled s_q ONCE per CTA!
  for (int idx = tid; idx < 4 * 16 * 16; idx += 128) {
    const int h = idx >> 8;
    const int rem = idx & 255;
    const int r = rem >> 4;
    const int c = rem & 15;
    const int c_phys = c ^ (r & 7);
    void* dst = &s_q[h][(r << 7) + (c_phys << 3)];
    if (r < m_cnt) {
      const __half* src = qsa_qrot + (static_cast<size_t>(m_base + r) * 4 + h) * 128 + (c << 3);
      cp_async_cg_16(dst, src);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int q_ld_r = lane & 15;
  const int q_ld_c_off = lane >> 4;
  const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off = (lane >> 3) & 1;

  for (int32_t b0 = b_beg; b0 < b_end; b0 += 32) {
    // Load 32 x 128 FP16 blocks into XOR-swizzled s_k via cp.async.cg (512 16B chunks -> 4/thr)
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int tk = idx >> 4;
      const int c = idx & 15;
      const int c_phys = c ^ (tk & 7);
      void* dst = &s_k[(tk << 7) + (c_phys << 3)];
      if (b0 + tk < b_end) {
        cp_async_cg_16(dst, qsa_blk_k + static_cast<size_t>(b0 + tk) * 128 + (c << 3));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc[4][4] = {{0.0f}};
    #pragma unroll
    for (int c0 = 0; c0 < 16; c0 += 2) {
      uint32_t qa0, qa1, qa2, qa3;
      st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                     &s_q[wid][(q_ld_r << 7) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3)]);
      {
        uint32_t kb00, kb01, kb10, kb11;
        const int kr = k_ld_r_off;
        st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                       &s_k[(kr << 7) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3)]);
        st_mma_m16n8k16_f16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
        st_mma_m16n8k16_f16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
      }
      {
        uint32_t kb20, kb21, kb30, kb31;
        const int kr = 16 + k_ld_r_off;
        st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                       &s_k[(kr << 7) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3)]);
        st_mma_m16n8k16_f16_f32(acc[2][0], acc[2][1], acc[2][2], acc[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
        st_mma_m16n8k16_f16_f32(acc[3][0], acc[3][1], acc[3][2], acc[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
      }
    }
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col = (tn << 3) + (t4 << 1);
      s_sc[wid][r0][col]     = fmaxf(acc[tn][0], 0.0f);
      s_sc[wid][r0][col + 1] = fmaxf(acc[tn][1], 0.0f);
      s_sc[wid][r8][col]     = fmaxf(acc[tn][2], 0.0f);
      s_sc[wid][r8][col + 1] = fmaxf(acc[tn][3], 0.0f);
    }
    __syncthreads();

    // Reduce 4 heads & write uint16_t FP16 scores (512 items / 128 thr = 4 writes/thr, 100% coalesced!)
    for (int idx = tid; idx < 16 * 32; idx += 128) {
      const int tm = idx >> 5;
      const int tb = idx & 31;
      if (tm < m_cnt) {
        const int32_t b = b0 + tb;
        const int32_t m_blks = (pos0 + m_base + tm + 1) >> 2;
        if (b < m_blks) {
          const float sc = s_sc[0][tm][tb] + s_sc[1][tm][tb] + s_sc[2][tm][tb] + s_sc[3][tm][tb];
          qsa_scores_u16[static_cast<size_t>(m_loc + tm) * max_blks + b] =
              __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
        }
      }
    }
    __syncthreads();
  }
}

// 2b. V12.1 64-Token-per-CTA Double-Buffered FP16 Tensor-Core Prefill QSA Scorer:
//     4.0x LESS blk_k DRAM traffic than 16-tok/CTA (100.000% bit-exact scores)!
//     Grid: dim3((M + 63) / 64, n_sp), Block: 256 (8 warps = 2 query-groups x 4 Q-heads!)
//     Dynamic SMEM: s_q[4][4][16*128] (65,536 B) + s_k[2][32*128] (16,384 B) + s_sc[2][4][16][32] (16,384 B) = 98,304 B (96 KiB <= 99 KiB!)
static constexpr int32_t kQsaScore64SmemBytes = 65536 + 16384 + 16384;

template <bool POOL_GRP10 = false>
__global__ __launch_bounds__(256, 1)
void k_qsa_score_prefill_tc_fp16_q64(
    const __half* __restrict__ qsa_qrot,    // [M_total, 4, 128]
    const __half* __restrict__ qsa_blk_k,   // [max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,  // [M or ceil(M/10), score_stride]
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t score_stride, int32_t m_off = 0, int32_t query_stride = 1) {
  constexpr int BM = POOL_GRP10 ? 60 : 64;
  const int m_loc = static_cast<int>(blockIdx.x) * BM;
  const int g_loc0 = static_cast<int>(blockIdx.x) * 6;
  const int sp = static_cast<int>(blockIdx.y);
  const int n_sp = static_cast<int>(gridDim.y);
  if (m_loc >= M) return;
  const int m_base = m_off + m_loc;

  const int32_t pos0 = *d_pos0;
  const int m_cnt = min(BM, M - m_loc);
  const int32_t n_blks_max = POOL_GRP10
      ? ((pos0 + (m_base + ((m_cnt - 1) / 10) * 10) * query_stride) >> 2)
      : ((pos0 + (m_base + m_cnt) * query_stride) >> 2);
  if (n_blks_max <= kQsaTopkBlks) return;

  const int32_t chunk = (((n_blks_max + n_sp - 1) / n_sp) + 31) & ~31;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks_max, b_beg + chunk);
  if (b_beg >= b_end) return;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_q  = reinterpret_cast<__half*>(smem_raw);                  // [4][4][16 * 128]  = 65,536 B
  __half* s_k  = reinterpret_cast<__half*>(smem_raw + 65536);          // [2][32 * 128]     = 16,384 B
  float*  s_sc = reinterpret_cast<float*>(smem_raw + 65536 + 16384);   // [2][4][16][32]    = 16,384 B
  __shared__ uint16_t s_g3_part[POOL_GRP10 ? 32 : 1];                  // 64 B partial max for Group 3 (tm 30..31)

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7
  const int wg   = wid >> 2;   // 0..1 (2 concurrent 16-query groups)
  const int h    = wid & 3;    // 0..3 (4 Q-heads)
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int r0   = grp, r8 = grp + 8;

  // Load 64 x 4 x 128 FP16 Q-heads into XOR-swizzled s_q ONCE per CTA (4096 16B chunks -> 16/thr)
  for (int idx = tid; idx < 64 * 4 * 16; idx += 256) {
    const int q_idx = idx >> 6;          // 0..63
    const int rem   = idx & 63;
    const int qh    = rem >> 4;          // 0..3
    const int c     = rem & 15;          // 0..15 (16B chunk)
    const int qgrp  = q_idx >> 4;        // 0..3
    const int r     = q_idx & 15;        // 0..15
    const int c_phys = c ^ (r & 7);
    void* dst = s_q + (((qgrp << 2) + qh) << 11) + (r << 7) + (c_phys << 3);
    if (q_idx < m_cnt) {
      const __half* src = qsa_qrot + (static_cast<size_t>(m_base + q_idx) * 4 + qh) * 128 + (c << 3);
      cp_async_cg_16(dst, src);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // Preload first K tile b_beg into s_k[0] (512 16B chunks -> 2/thr)
  for (int idx = tid; idx < 32 * 16; idx += 256) {
    const int tk = idx >> 4;
    const int c  = idx & 15;
    const int c_phys = c ^ (tk & 7);
    void* dst = s_k + (tk << 7) + (c_phys << 3);
    if (b_beg + tk < b_end) {
      cp_async_cg_16(dst, qsa_blk_k + static_cast<size_t>(b_beg + tk) * 128 + (c << 3));
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int q_ld_r = lane & 15;
  const int q_ld_c_off = lane >> 4;
  const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off = (lane >> 3) & 1;

  for (int32_t b0 = b_beg, stage = 0; b0 < b_end; b0 += 32, stage ^= 1) {
    const bool has_next = (b0 + 32 < b_end);
    if (has_next) {
      __half* sk_nxt = s_k + ((stage ^ 1) << 12);
      for (int idx = tid; idx < 32 * 16; idx += 256) {
        const int tk = idx >> 4;
        const int c  = idx & 15;
        const int c_phys = c ^ (tk & 7);
        void* dst = sk_nxt + (tk << 7) + (c_phys << 3);
        if (b0 + 32 + tk < b_end) {
          cp_async_cg_16(dst, qsa_blk_k + static_cast<size_t>(b0 + 32 + tk) * 128 + (c << 3));
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cp_async_commit();
    }

    const __half* sk_cur = s_k + (stage << 12);
    float* sc_w = s_sc + (((wg << 2) + h) << 9);

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      if ((pass << 5) >= m_cnt) break;
      const int qgrp = (pass << 1) + wg;
      const __half* sq_w = s_q + (((qgrp << 2) + h) << 11);

      float acc[4][4] = {{0.0f}};
      #pragma unroll
      for (int c0 = 0; c0 < 16; c0 += 2) {
        uint32_t qa0, qa1, qa2, qa3;
        st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                       sq_w + (q_ld_r << 7) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3));
        {
          uint32_t kb00, kb01, kb10, kb11;
          const int kr = k_ld_r_off;
          st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                         sk_cur + (kr << 7) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
          st_mma_m16n8k16_f16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
        }
        {
          uint32_t kb20, kb21, kb30, kb31;
          const int kr = 16 + k_ld_r_off;
          st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                         sk_cur + (kr << 7) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(acc[2][0], acc[2][1], acc[2][2], acc[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
          st_mma_m16n8k16_f16_f32(acc[3][0], acc[3][1], acc[3][2], acc[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
        }
      }
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = (tn << 3) + (t4 << 1);
        sc_w[(r0 << 5) + col]     = fmaxf(acc[tn][0], 0.0f);
        sc_w[(r0 << 5) + col + 1] = fmaxf(acc[tn][1], 0.0f);
        sc_w[(r8 << 5) + col]     = fmaxf(acc[tn][2], 0.0f);
        sc_w[(r8 << 5) + col + 1] = fmaxf(acc[tn][3], 0.0f);
      }
      __syncthreads();

      // Reduce 4 heads & write uint16_t FP16 scores (Wave 3D: 100% bit-exact fused Group-10 max-pool = 10x less DRAM!)
      if constexpr (POOL_GRP10) {
        if (pass == 0) {
          if (tid < 128) {
            const int g   = tid >> 5;   // 0..3 (groups 0..2 full, group 3 rows 30..31)
            const int tb  = tid & 31;   // 0..31
            const int tm0 = g * 10;
            if (tm0 < m_cnt) {
              const int32_t b = b0 + tb;
              const int32_t g_blks = (pos0 + (m_base + tm0) * query_stride) >> 2;
              if (b < g_blks) {
                const int tm_end = (g < 3) ? min(tm0 + 10, m_cnt) : min(32, m_cnt);
                uint16_t mx = 0u;
                for (int tm = tm0; tm < tm_end; ++tm) {
                  const int r_wg  = tm >> 4;
                  const int r_loc = tm & 15;
                  const float* sc0 = s_sc + ((r_wg << 2) << 9) + (r_loc << 5) + tb;
                  const float sc = sc0[0] + sc0[512] + sc0[1024] + sc0[1536];
                  const uint16_t u = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
                  if (u > mx) mx = u;
                }
                if (g < 3 || m_cnt <= 32) {
                  qsa_scores_u16[static_cast<size_t>(g_loc0 + g) * score_stride + b] = mx;
                } else {
                  s_g3_part[tb] = mx;
                }
              }
            }
          }
        } else {
          if (tid < 96) {
            const int g   = 3 + (tid >> 5);  // 3..5 (group 3 rows 32..39, groups 4..5 full)
            const int tb  = tid & 31;
            const int tm0 = g * 10;
            if (tm0 < m_cnt) {
              const int32_t b = b0 + tb;
              const int32_t g_blks = (pos0 + (m_base + tm0) * query_stride) >> 2;
              if (b < g_blks) {
                uint16_t mx = (g == 3) ? s_g3_part[tb] : 0u;
                const int tm_beg = (g == 3) ? 32 : tm0;
                const int tm_end = min(tm0 + 10, m_cnt);
                for (int tm = tm_beg; tm < tm_end; ++tm) {
                  const int tm_p  = tm - 32;
                  const int r_wg  = tm_p >> 4;
                  const int r_loc = tm_p & 15;
                  const float* sc0 = s_sc + ((r_wg << 2) << 9) + (r_loc << 5) + tb;
                  const float sc = sc0[0] + sc0[512] + sc0[1024] + sc0[1536];
                  const uint16_t u = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
                  if (u > mx) mx = u;
                }
                qsa_scores_u16[static_cast<size_t>(g_loc0 + g) * score_stride + b] = mx;
              }
            }
          }
        }
      } else {
        for (int idx = tid; idx < 32 * 32; idx += 256) {
          const int tm_p = idx >> 5;
          const int tb   = idx & 31;
          const int tm   = (pass << 5) + tm_p;
          if (tm < m_cnt) {
            const int32_t b = b0 + tb;
            const int32_t m_blks = (pos0 + (m_base + tm + 1) * query_stride) >> 2;
            if (b < m_blks) {
              const int r_wg  = tm_p >> 4;
              const int r_loc = tm_p & 15;
              const float* sc0 = s_sc + ((r_wg << 2) << 9) + (r_loc << 5) + tb;
              const float sc = sc0[0] + sc0[512] + sc0[1024] + sc0[1536];
              qsa_scores_u16[static_cast<size_t>(m_loc + tm) * score_stride + b] =
                  __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
            }
          }
        }
      }
      if (pass == 0 && 32 < m_cnt) __syncthreads();
    }

    if (has_next) cp_async_wait<0>();
    __syncthreads();
  }
}

// 3. V12.2 2-Pass Exact 15-bit uint16_t Top-512 Selection + Ascending Bitonic Sort:
//    CUDA (99 KiB opt-in SMEM): 14-bit s_hist[16384] (64 KiB) + 2 sub-buckets = 71,744 B.
//    AMD HIP (64 KiB LDS cap):  13-bit s_hist[8192]  (32 KiB) + 4 sub-buckets = 43,072 B (42.1 KiB <= 64 KiB!).
//    Both are 100% exact 15-bit Top-512 in 2 passes with zero u==0 atomic contention!
#ifdef STRATA_HIP_AMD
static constexpr int32_t kQsaHistShift      = 2;
static constexpr int32_t kQsaHistBins       = 8192;
static constexpr int32_t kQsaHistSub        = 4;
#else
static constexpr int32_t kQsaHistShift      = 1;
static constexpr int32_t kQsaHistBins       = 16384;
static constexpr int32_t kQsaHistSub        = 2;
#endif
static constexpr int32_t kQsaHistBytes      = kQsaHistBins * 4;
static constexpr int32_t kQsaHistBinsPerThr = kQsaHistBins / 256;
static constexpr int32_t kQsaTopkSmemBytes  = kQsaHistBytes + 2048 + kQsaHistSub * 2048 + 64;

__global__ __launch_bounds__(256, 1)
void k_qsa_topk_from_u16_fp16(
    const uint16_t* __restrict__ qsa_scores_u16,  // [M, max_blks]
    int32_t* __restrict__ qsa_sel_blks,           // [M, kQsaTopkBlks]
    int32_t* __restrict__ qsa_n_sel,              // [M] (-1 => dense causal, else k_eff <= 512)
    const int32_t* __restrict__ d_pos0,
    int32_t max_blks, int32_t m_off = 0,
    int32_t pr_enabled = 0,
    float   pr_tau     = 1.0f,
    float   pr_gamma   = 1.5f,
    int32_t pr_k_min   = 32) {
  const int m_loc = blockIdx.x;
  const int m = m_off + m_loc;
  const int tid = threadIdx.x;

  const int32_t pos = *d_pos0 + m;
  const int32_t n_blks = (pos + 1) >> 2;
  if (n_blks <= kQsaTopkBlks) {
    if (tid == 0) qsa_n_sel[m] = -1;
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw);
  int32_t*  s_sel  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes);
  int32_t*  s_sub  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes + 2048);  // [kQsaHistSub][512]
  uint32_t* s_meta = reinterpret_cast<uint32_t*>(smem_raw + kQsaHistBytes + 2048 + kQsaHistSub * 2048);

  // Vectorized uint4 zero of s_hist
  uint4* h4 = reinterpret_cast<uint4*>(s_hist);
  for (int i = tid; i < (kQsaHistBins >> 2); i += 256) h4[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 16) s_meta[tid] = 0u;
  __syncthreads();

  const uint16_t* sc_row = qsa_scores_u16 + static_cast<size_t>(m_loc) * max_blks;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
  const int n_vec = aligned16 ? (n_blks >> 3) : 0;
  const int tail_b0 = n_vec << 3;
  const uint4* sc_v = reinterpret_cast<const uint4*>(sc_row);

  // Pass 1: histogram, skipping u==0 (zero-ReLU) to eliminate s_hist[0] atomic contention!
  auto h14_add = [&](uint32_t u) {
    if (u != 0u) atomicAdd(&s_hist[u >> kQsaHistShift], 1u);
  };
  for (int vi = tid; vi < n_vec; vi += 256) {
    const uint4 v = __ldg(sc_v + vi);
    h14_add(v.x & 0xFFFFu); h14_add(v.x >> 16);
    h14_add(v.y & 0xFFFFu); h14_add(v.y >> 16);
    h14_add(v.z & 0xFFFFu); h14_add(v.z >> 16);
    h14_add(v.w & 0xFFFFu); h14_add(v.w >> 16);
  }
  for (int b = tail_b0 + tid; b < n_blks; b += 256) {
    h14_add(__ldg(sc_row + b));
  }
  __syncthreads();

  // Parallel downward prefix sum over kQsaHistBins (256 threads x kQsaHistBinsPerThr bins)
  {
    const int base = tid * kQsaHistBinsPerThr;
    uint32_t s = 0u;
    #pragma unroll 8
    for (int k = 0; k < kQsaHistBinsPerThr; ++k) {
      if (base + k > 0) s += s_hist[base + k];
    }
    s_sub[tid] = static_cast<int32_t>(s);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t cum = 0u;
    int grp_hit = -1;
    for (int g = 255; g >= 0; --g) {
      const uint32_t gc = static_cast<uint32_t>(s_sub[g]);
      if (cum + gc >= static_cast<uint32_t>(kQsaTopkBlks)) { grp_hit = g; break; }
      cum += gc;
    }
    uint32_t b0 = 0u;
    if (grp_hit >= 0) {
      const int hi = grp_hit * kQsaHistBinsPerThr + kQsaHistBinsPerThr - 1;
      const int lo = max(1, grp_hit * kQsaHistBinsPerThr);
      for (int i = hi; i >= lo; --i) {
        const uint32_t c = s_hist[i];
        if (cum + c >= static_cast<uint32_t>(kQsaTopkBlks)) { b0 = static_cast<uint32_t>(i); break; }
        cum += c;
      }
    }
    s_meta[0] = b0;
    s_meta[1] = static_cast<uint32_t>(kQsaTopkBlks) - cum;  // need0 in [1..512]
  }
  __syncthreads();

  // Pass 2 (100% DETERMINISTIC ZERO-ATOMIC ORDERED SCAN):
  //   Processes blocks in exact ascending index order using warp prefix sums so ties inside
  //   [u_lo..u_hi] (including u==0) deterministically pick the lowest block indices (preserving block 0 sink!).
  const uint32_t bin0  = s_meta[0];
  const uint32_t need0 = s_meta[1];
  const uint32_t u_lo  = (bin0 << kQsaHistShift);
  const uint32_t u_hi  = u_lo | static_cast<uint32_t>(kQsaHistSub - 1);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  constexpr int kCats = 1 + kQsaHistSub;
  uint32_t* s_wc = s_hist;  // s_hist is dead after Pass 1; double-buffered [2][kCats][8] = <=320 B
  uint32_t run_cnt[kCats];
  #pragma unroll
  for (int c = 0; c < kCats; ++c) run_cnt[c] = 0u;
  int wc_buf = 0;

  auto flush_chunk = [&](const uint32_t u_arr[8], int32_t b_base, int n_valid) {
    uint32_t cnt[kCats];
    #pragma unroll
    for (int c = 0; c < kCats; ++c) cnt[c] = 0u;
    for (int k = 0; k < n_valid; ++k) {
      const uint32_t u = u_arr[k];
      if (u > u_hi) {
        ++cnt[0];
      } else if (u >= u_lo) {
        ++cnt[1 + (u_hi - u)];
      }
    }
    uint32_t* wc_cur = s_wc + wc_buf * (kCats * 8);
    wc_buf ^= 1;
    uint32_t excl[kCats];
    #pragma unroll
    for (int c = 0; c < kCats; ++c) {
      uint32_t v = cnt[c];
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += up;
      }
      excl[c] = v - cnt[c];
      if (lane == 31) wc_cur[c * 8 + wid] = v;
    }
    __syncthreads();
    uint32_t pos[kCats];
    #pragma unroll
    for (int c = 0; c < kCats; ++c) {
      uint32_t w_off = 0u, tot = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t wc = wc_cur[c * 8 + w];
        if (w < wid) w_off += wc;
        tot += wc;
      }
      pos[c] = run_cnt[c] + w_off + excl[c];
      run_cnt[c] += tot;
    }
    for (int k = 0; k < n_valid; ++k) {
      const uint32_t u = u_arr[k];
      if (u > u_hi) {
        const uint32_t po = pos[0]++;
        if (po < static_cast<uint32_t>(kQsaTopkBlks)) s_sel[po] = b_base + k;
      } else if (u >= u_lo) {
        const uint32_t sub = u_hi - u;
        const uint32_t po = pos[1 + sub]++;
        if (po < need0) s_sub[sub * kQsaTopkBlks + po] = b_base + k;
      }
    }
  };

  for (int vi_base = 0; vi_base < n_vec; vi_base += 256) {
    const int vi = vi_base + tid;
    uint32_t u_arr[8];
    int n_valid = 0;
    if (vi < n_vec) {
      const uint4 v = __ldg(sc_v + vi);
      u_arr[0] = v.x & 0xFFFFu; u_arr[1] = v.x >> 16;
      u_arr[2] = v.y & 0xFFFFu; u_arr[3] = v.y >> 16;
      u_arr[4] = v.z & 0xFFFFu; u_arr[5] = v.z >> 16;
      u_arr[6] = v.w & 0xFFFFu; u_arr[7] = v.w >> 16;
      n_valid = 8;
    }
    flush_chunk(u_arr, vi << 3, n_valid);
  }
  for (int b_base = tail_b0; b_base < n_blks; b_base += 256) {
    const int b = b_base + tid;
    uint32_t u_arr[8];
    int n_valid = 0;
    if (b < n_blks) {
      u_arr[0] = __ldg(sc_row + b);
      n_valid = 1;
    }
    flush_chunk(u_arr, b, n_valid);
  }
  __syncthreads();

  uint32_t dst_off = run_cnt[0];
  uint32_t rem_need = need0;
  #pragma unroll
  for (int sub = 0; sub < kQsaHistSub; ++sub) {
    const uint32_t take = min(run_cnt[1 + sub], rem_need);
    for (uint32_t i = static_cast<uint32_t>(tid); i < take; i += 256u) {
      if (dst_off + i < static_cast<uint32_t>(kQsaTopkBlks)) {
        s_sel[dst_off + i] = s_sub[sub * kQsaTopkBlks + i];
      }
    }
    dst_off += take;
    rem_need -= take;
  }
  __syncthreads();

  int32_t k_eff = kQsaTopkBlks;
  if (pr_enabled != 0) {
    // [Track D Item #2 + NEW-P1-1] Reuse dead s_hist/s_wc SMEM (3,136 B <= kQsaHistBytes -> 0 extra SMEM, 0 B spills):
    float*    s_pr_scores  = reinterpret_cast<float*>(s_hist);
    uint16_t* s_pr_u16     = reinterpret_cast<uint16_t*>(s_pr_scores + kQsaTopkBlks);
    float*    s_pr_scratch = reinterpret_cast<float*>(s_pr_scores + kQsaTopkBlks + 256);
    auto u16_to_f32_pr = [](uint16_t u) -> float {
      __half h;
      memcpy(&h, &u, sizeof(h));
      return __half2float(h);
    };
    const int32_t b0_id = s_sel[tid];
    const int32_t b1_id = s_sel[tid + 256];
    const uint16_t u0 = (b0_id >= 0 && b0_id < n_blks) ? __ldg(sc_row + b0_id) : 0u;
    const uint16_t u1 = (b1_id >= 0 && b1_id < n_blks) ? __ldg(sc_row + b1_id) : 0u;
    s_pr_u16[tid]          = u0;
    s_pr_u16[tid + 256]    = u1;
    s_pr_scores[tid]       = u16_to_f32_pr(u0);
    s_pr_scores[tid + 256] = u16_to_f32_pr(u1);
    __syncthreads();

    k_eff = strata::coherence::device_detail::block_pr_adaptive_topk_256(
        s_pr_scores, kQsaTopkBlks, kQsaTopkBlks, pr_tau, pr_gamma, pr_k_min, tid, s_pr_scratch);
    __syncthreads();

    if (k_eff < kQsaTopkBlks) {
      // Bitonic sort (s_pr_u16, s_sel) in DESCENDING score order (tie-break smaller block ID)
      // so s_sel[0..k_eff-1] retains the EXACT top k_eff highest-scoring blocks!
      for (int k = 2; k <= kQsaTopkBlks; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          const int mask = j - 1;
          const int i = ((tid & ~mask) << 1) | (tid & mask);
          const int ixj = i | j;
          const bool asc = ((i & k) == 0);
          const uint16_t ua = s_pr_u16[i];
          const uint16_t ub = s_pr_u16[ixj];
          const int32_t  ba = s_sel[i];
          const int32_t  bb = s_sel[ixj];
          const bool a_after_b = (ua < ub) || (ua == ub && ba > bb);
          if (a_after_b == asc) {
            s_pr_u16[i] = ub; s_pr_u16[ixj] = ua;
            s_sel[i]    = bb; s_sel[ixj]    = ba;
          }
          __syncthreads();
        }
      }
      if (tid >= k_eff)       s_sel[tid]       = 0x7FFFFFFF;
      if (tid + 256 >= k_eff) s_sel[tid + 256] = 0x7FFFFFFF;
      __syncthreads();
    }
  }

  // Ascending 512-element bitonic sort in SMEM
  for (int k = 2; k <= kQsaTopkBlks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int mask = j - 1;
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int ixj = i | j;
      const int32_t a = s_sel[i];
      const int32_t b = s_sel[ixj];
      if (((i & k) == 0) ? (a > b) : (a < b)) { s_sel[i] = b; s_sel[ixj] = a; }
      __syncthreads();
    }
  }

  int32_t* dst = qsa_sel_blks + static_cast<size_t>(m) * kQsaTopkBlks;
  dst[tid]       = (tid < k_eff) ? s_sel[tid] : -1;
  dst[tid + 256] = (tid + 256 < k_eff) ? s_sel[tid + 256] : -1;
  if (tid == 0) qsa_n_sel[m] = k_eff;
}

// 3b. Wave V13.4-B Group-Shared Max-Pooled 15-bit uint16_t Top-512 Selection + Ascending Bitonic Sort!
//     Max-pools QSA block scores across G_TOK consecutive queries (10x fewer CTAs, ZERO union bloat in FlashPrefill!).
//     Decode (M < 16) continues using exact per-token k_qsa_topk_from_u16_fp16.
template <int G_TOK = 10, bool PREPOOLED = false>
__global__ __launch_bounds__(256, 1)
void k_qsa_topk_grp_from_u16_fp16(
    const uint16_t* __restrict__ qsa_scores_u16,  // [M_cur, max_blks]
    int32_t* __restrict__ qsa_grp_blks,           // [n_groups, kQsaTopkBlks]
    int32_t* __restrict__ qsa_grp_n_sel,          // [n_groups] (-1 => dense causal up to pos_first>>2, else 512)
    const int32_t* __restrict__ d_pos0,
    int32_t M_cur, int32_t max_blks, int32_t m_off = 0, int32_t query_stride = 1) {
  const int g_loc = blockIdx.x;
  const int m_loc0 = g_loc * G_TOK;
  if (m_loc0 >= M_cur) return;
  const int ntok = min(G_TOK, M_cur - m_loc0);
  const int g_global = (m_off + m_loc0) / G_TOK;
  const int tid = threadIdx.x;

  const int32_t pos_first = *d_pos0 + (m_off + m_loc0) * query_stride;
  const int32_t n_blks = pos_first >> 2;  // every block < n_blks is strictly causally visible to all ntok queries!
  if (n_blks <= kQsaTopkBlks) {
    if (tid == 0) qsa_grp_n_sel[g_global] = -1;
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw);
  int32_t*  s_sel  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes);
  int32_t*  s_sub  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes + 2048);
  uint32_t* s_meta = reinterpret_cast<uint32_t*>(smem_raw + kQsaHistBytes + 2048 + kQsaHistSub * 2048);

  uint4* h4 = reinterpret_cast<uint4*>(s_hist);
  for (int i = tid; i < (kQsaHistBins >> 2); i += 256) h4[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 16) s_meta[tid] = 0u;
  __syncthreads();

  auto vmax_u16x2 = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint32_t lo = max(a & 0xFFFFu, b & 0xFFFFu);
    const uint32_t hi = max(a >> 16,     b >> 16);
    return lo | (hi << 16);
  };
  auto h14_add = [&](uint32_t u) {
    if (u != 0u) atomicAdd(&s_hist[u >> kQsaHistShift], 1u);
  };

  const int n_vec = n_blks >> 3;
  const int tail_b0 = n_vec << 3;
  const bool row_aligned = ((max_blks & 7) == 0) &&
                           ((reinterpret_cast<uintptr_t>(qsa_scores_u16) & 15u) == 0u);
  if (row_aligned) {
    for (int vi = tid; vi < n_vec; vi += 256) {
      uint4 mx;
      if constexpr (PREPOOLED) {
        mx = __ldg(reinterpret_cast<const uint4*>(qsa_scores_u16 + static_cast<size_t>(g_loc) * max_blks) + vi);
      } else {
        mx = make_uint4(0u, 0u, 0u, 0u);
        for (int t = 0; t < ntok; ++t) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(qsa_scores_u16 + static_cast<size_t>(m_loc0 + t) * max_blks) + vi);
          mx.x = vmax_u16x2(mx.x, v.x);
          mx.y = vmax_u16x2(mx.y, v.y);
          mx.z = vmax_u16x2(mx.z, v.z);
          mx.w = vmax_u16x2(mx.w, v.w);
        }
      }
      h14_add(mx.x & 0xFFFFu); h14_add(mx.x >> 16);
      h14_add(mx.y & 0xFFFFu); h14_add(mx.y >> 16);
      h14_add(mx.z & 0xFFFFu); h14_add(mx.z >> 16);
      h14_add(mx.w & 0xFFFFu); h14_add(mx.w >> 16);
    }
    for (int b = tail_b0 + tid; b < n_blks; b += 256) {
      uint32_t mx = 0u;
      if constexpr (PREPOOLED) {
        mx = static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(g_loc) * max_blks + b));
      } else {
        for (int t = 0; t < ntok; ++t) {
          mx = max(mx, static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(m_loc0 + t) * max_blks + b)));
        }
      }
      h14_add(mx);
    }
  } else {
    for (int b = tid; b < n_blks; b += 256) {
      uint32_t mx = 0u;
      if constexpr (PREPOOLED) {
        mx = static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(g_loc) * max_blks + b));
      } else {
        for (int t = 0; t < ntok; ++t) {
          mx = max(mx, static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(m_loc0 + t) * max_blks + b)));
        }
      }
      h14_add(mx);
    }
  }
  __syncthreads();

  {
    const int base = tid * kQsaHistBinsPerThr;
    uint32_t s = 0u;
    #pragma unroll 8
    for (int k = 0; k < kQsaHistBinsPerThr; ++k) {
      if (base + k > 0) s += s_hist[base + k];
    }
    s_sub[tid] = static_cast<int32_t>(s);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t cum = 0u;
    int grp_hit = -1;
    for (int g = 255; g >= 0; --g) {
      const uint32_t gc = static_cast<uint32_t>(s_sub[g]);
      if (cum + gc >= static_cast<uint32_t>(kQsaTopkBlks)) { grp_hit = g; break; }
      cum += gc;
    }
    uint32_t b0 = 0u;
    if (grp_hit >= 0) {
      const int hi = grp_hit * kQsaHistBinsPerThr + kQsaHistBinsPerThr - 1;
      const int lo = max(1, grp_hit * kQsaHistBinsPerThr);
      for (int i = hi; i >= lo; --i) {
        const uint32_t c = s_hist[i];
        if (cum + c >= static_cast<uint32_t>(kQsaTopkBlks)) { b0 = static_cast<uint32_t>(i); break; }
        cum += c;
      }
    }
    s_meta[0] = b0;
    s_meta[1] = static_cast<uint32_t>(kQsaTopkBlks) - cum;
  }
  __syncthreads();

  // Pass 2 (100% DETERMINISTIC ZERO-ATOMIC ORDERED SCAN):
  //   Processes blocks in exact ascending index order using warp prefix sums so ties inside
  //   [u_lo..u_hi] (including u==0) deterministically pick the lowest block indices (preserving block 0 sink!).
  const uint32_t bin0  = s_meta[0];
  const uint32_t need0 = s_meta[1];
  const uint32_t u_lo  = (bin0 << kQsaHistShift);
  const uint32_t u_hi  = u_lo | static_cast<uint32_t>(kQsaHistSub - 1);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  constexpr int kCats = 1 + kQsaHistSub;
  uint32_t* s_wc = s_hist;  // s_hist is dead after Pass 1; double-buffered [2][kCats][8] = <=320 B
  uint32_t run_cnt[kCats];
  #pragma unroll
  for (int c = 0; c < kCats; ++c) run_cnt[c] = 0u;
  int wc_buf = 0;

  auto flush_chunk = [&](const uint32_t u_arr[8], int32_t b_base, int n_valid) {
    uint32_t cnt[kCats];
    #pragma unroll
    for (int c = 0; c < kCats; ++c) cnt[c] = 0u;
    for (int k = 0; k < n_valid; ++k) {
      const uint32_t u = u_arr[k];
      if (u > u_hi) {
        ++cnt[0];
      } else if (u >= u_lo) {
        ++cnt[1 + (u_hi - u)];
      }
    }
    uint32_t* wc_cur = s_wc + wc_buf * (kCats * 8);
    wc_buf ^= 1;
    uint32_t excl[kCats];
    #pragma unroll
    for (int c = 0; c < kCats; ++c) {
      uint32_t v = cnt[c];
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += up;
      }
      excl[c] = v - cnt[c];
      if (lane == 31) wc_cur[c * 8 + wid] = v;
    }
    __syncthreads();
    uint32_t pos[kCats];
    #pragma unroll
    for (int c = 0; c < kCats; ++c) {
      uint32_t w_off = 0u, tot = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t wc = wc_cur[c * 8 + w];
        if (w < wid) w_off += wc;
        tot += wc;
      }
      pos[c] = run_cnt[c] + w_off + excl[c];
      run_cnt[c] += tot;
    }
    for (int k = 0; k < n_valid; ++k) {
      const uint32_t u = u_arr[k];
      if (u > u_hi) {
        const uint32_t po = pos[0]++;
        if (po < static_cast<uint32_t>(kQsaTopkBlks)) s_sel[po] = b_base + k;
      } else if (u >= u_lo) {
        const uint32_t sub = u_hi - u;
        const uint32_t po = pos[1 + sub]++;
        if (po < need0) s_sub[sub * kQsaTopkBlks + po] = b_base + k;
      }
    }
  };

  if (row_aligned) {
    for (int vi_base = 0; vi_base < n_vec; vi_base += 256) {
      const int vi = vi_base + tid;
      uint32_t u_arr[8];
      int n_valid = 0;
      if (vi < n_vec) {
        uint4 mx;
        if constexpr (PREPOOLED) {
          mx = __ldg(reinterpret_cast<const uint4*>(qsa_scores_u16 + static_cast<size_t>(g_loc) * max_blks) + vi);
        } else {
          mx = make_uint4(0u, 0u, 0u, 0u);
          for (int t = 0; t < ntok; ++t) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(qsa_scores_u16 + static_cast<size_t>(m_loc0 + t) * max_blks) + vi);
            mx.x = vmax_u16x2(mx.x, v.x);
            mx.y = vmax_u16x2(mx.y, v.y);
            mx.z = vmax_u16x2(mx.z, v.z);
            mx.w = vmax_u16x2(mx.w, v.w);
          }
        }
        u_arr[0] = mx.x & 0xFFFFu; u_arr[1] = mx.x >> 16;
        u_arr[2] = mx.y & 0xFFFFu; u_arr[3] = mx.y >> 16;
        u_arr[4] = mx.z & 0xFFFFu; u_arr[5] = mx.z >> 16;
        u_arr[6] = mx.w & 0xFFFFu; u_arr[7] = mx.w >> 16;
        n_valid = 8;
      }
      flush_chunk(u_arr, vi << 3, n_valid);
    }
    for (int b_base = tail_b0; b_base < n_blks; b_base += 256) {
      const int b = b_base + tid;
      uint32_t u_arr[8];
      int n_valid = 0;
      if (b < n_blks) {
        uint32_t mx = 0u;
        if constexpr (PREPOOLED) {
          mx = static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(g_loc) * max_blks + b));
        } else {
          for (int t = 0; t < ntok; ++t) {
            mx = max(mx, static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(m_loc0 + t) * max_blks + b)));
          }
        }
        u_arr[0] = mx;
        n_valid = 1;
      }
      flush_chunk(u_arr, b, n_valid);
    }
  } else {
    for (int b_base = 0; b_base < n_blks; b_base += 256) {
      const int b = b_base + tid;
      uint32_t u_arr[8];
      int n_valid = 0;
      if (b < n_blks) {
        uint32_t mx = 0u;
        if constexpr (PREPOOLED) {
          mx = static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(g_loc) * max_blks + b));
        } else {
          for (int t = 0; t < ntok; ++t) {
            mx = max(mx, static_cast<uint32_t>(__ldg(qsa_scores_u16 + static_cast<size_t>(m_loc0 + t) * max_blks + b)));
          }
        }
        u_arr[0] = mx;
        n_valid = 1;
      }
      flush_chunk(u_arr, b, n_valid);
    }
  }
  __syncthreads();

  uint32_t dst_off = run_cnt[0];
  uint32_t rem_need = need0;
  #pragma unroll
  for (int sub = 0; sub < kQsaHistSub; ++sub) {
    const uint32_t take = min(run_cnt[1 + sub], rem_need);
    for (uint32_t i = static_cast<uint32_t>(tid); i < take; i += 256u) {
      if (dst_off + i < static_cast<uint32_t>(kQsaTopkBlks)) {
        s_sel[dst_off + i] = s_sub[sub * kQsaTopkBlks + i];
      }
    }
    dst_off += take;
    rem_need -= take;
  }
  __syncthreads();

  for (int k = 2; k <= kQsaTopkBlks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int mask = j - 1;
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int ixj = i | j;
      const int32_t a = s_sel[i];
      const int32_t b = s_sel[ixj];
      if (((i & k) == 0) ? (a > b) : (a < b)) { s_sel[i] = b; s_sel[ixj] = a; }
      __syncthreads();
    }
  }

  int32_t* dst = qsa_grp_blks + static_cast<size_t>(g_global) * kQsaTopkBlks;
  dst[tid] = s_sel[tid];
  dst[tid + 256] = s_sel[tid + 256];
  if (tid == 0) qsa_grp_n_sel[g_global] = kQsaTopkBlks;
}

// 4. 4-Token-Union Exact-Mask Tensor-Core QSA FlashPrefill (3.3x less KV DRAM than 1-tok/CTA!)
//    Grid: dim3(Hkv, (M + 3) / 4), Block: 256 (8 warps = 4 tokens x 2 D-halves of 128!)
//    Dynamic SMEM: 90,624 B (88.5 KB <= 99 KB on sm_120a / sm_121a!)
static constexpr int32_t kQsaUnion4SmemBytes = 32768 + 16384 + 16384 + 8192 + 2048 + 4096 + static_cast<int32_t>(sizeof(FastSmemSplineBuf)) + 1024;

template <bool KV_FP8 = false>
__global__ __launch_bounds__(256, 1)
void k_attn_gqa_qsa_union4_flash_prefill_fp16(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int32_t* __restrict__ qsa_sel_blks,  // [M, kQsaTopkBlks]
    const int32_t* __restrict__ qsa_n_sel,     // [M]
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const uint8_t* __restrict__ kv_k_f8 = nullptr,
    const uint8_t* __restrict__ kv_v_f8 = nullptr,
    const float* __restrict__ kv_ks_f8 = nullptr,
    const float* __restrict__ kv_vs_f8 = nullptr) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half*   s_q          = reinterpret_cast<__half*>(smem_raw);                                   // [4][16][256] = 32,768 B
  __half*   s_kv         = reinterpret_cast<__half*>(smem_raw + 32768);                           // [32][256]    = 16,384 B (also scratch s_in[4][512] in Phase 0!)
  float*    s_spart      = reinterpret_cast<float*>(smem_raw + 49152);                            // [8][16][32]  = 16,384 B
  int32_t*  s_ublk       = reinterpret_cast<int32_t*>(smem_raw + 65536);                          // [2048]       =  8,192 B (supports up to 8B tokens!)
  uint8_t*  s_umask      = reinterpret_cast<uint8_t*>(smem_raw + 73728);                          // [2048]       =  2,048 B
  __half*   s_p          = reinterpret_cast<__half*>(smem_raw + 75776);                           // [4][16][32]  =  4,096 B
  FastSmemSplineBuf* s_exp = reinterpret_cast<FastSmemSplineBuf*>(smem_raw + 79872);              // 13,824 B
  float*    s_meta       = reinterpret_cast<float*>(smem_raw + 79872 + sizeof(FastSmemSplineBuf));// 1,024 B
  float*    s_m          = s_meta;          // [64] (4 x 16)
  float*    s_l          = s_meta + 64;     // [64]
  float*    s_alpha      = s_meta + 128;    // [64]
  float*    s_inv_l      = s_meta + 192;    // [64]
  int32_t*  s_ctrl       = reinterpret_cast<int32_t*>(s_meta + 240); // [16]

  const int kvh = blockIdx.x;
  const int m_base = static_cast<int>(blockIdx.y) * 4;
  const int G = Hq / Hkv;
  if (m_base >= M || G > 16) return;
  const int ntok = min(4, M - m_base);

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..7
  const int ti_w = wid >> 1;  // 0..3 (token owned by this warp!)
  const int dh_w = wid & 1;   // 0..1 (D-half: 0=0..127, 1=128..255!)
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = grp, r8 = grp + 8;

  FastSmemSplineRegs exp_r{};
  if (is_neutr) {
    exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
    load_fast_smem_spline(exp_r, s_exp, tbl, tid, 256);
  }
  if (tid < 64) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
  }

  const int32_t pos0 = *d_pos0;
  // Phase 0: Load 4 sorted 512-block lists into s_in (reusing s_kv!) and 4-way merge -> (s_ublk, s_umask)!
  int32_t* s_in = reinterpret_cast<int32_t*>(s_kv);  // [4][512] = 8,192 B <= 16,384 B
  if (tid < 4) {
    if (tid < ntok) {
      const int32_t ns = qsa_n_sel[m_base + tid];
      s_ctrl[tid] = (ns >= 0) ? ns : ((pos0 + m_base + tid + 1) >> 2);
      s_ctrl[4 + tid] = ns;
    } else {
      s_ctrl[tid] = 0;
      s_ctrl[4 + tid] = 0;
    }
  }
  __syncthreads();

  for (int t = 0; t < ntok; ++t) {
    const int32_t len_t = s_ctrl[t];
    const int32_t ns = s_ctrl[4 + t];
    const int32_t* src = qsa_sel_blks + static_cast<size_t>(m_base + t) * kQsaTopkBlks;
    for (int i = tid; i < len_t; i += 256) {
      s_in[t * 512 + i] = (ns >= 0) ? src[i] : i;
    }
  }
  // Load 4 tokens' Q heads into XOR-swizzled s_q[4][16][256] simultaneously!
  const int hd8 = hd >> 3;
  for (int idx = tid; idx < 4 * 16 * hd8; idx += 256) {
    const int t = idx / (16 * hd8);
    const int rem = idx - t * (16 * hd8);
    const int r = rem / hd8;
    const int c = rem - r * hd8;
    const int c_phys = c ^ (r & 7);
    __half2* dst = reinterpret_cast<__half2*>(s_q + ((t * 16 + r) << 8) + (c_phys << 3));
    if (t < ntok && r < G) {
      const int qh = kvh * G + r;
      const float* qp = q_rot + static_cast<size_t>(m_base + t) * (Hq * hd) + qh * hd + (c << 3);
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst[0] = __floats2half2_rn(f0.x, f0.y);
      dst[1] = __floats2half2_rn(f0.z, f0.w);
      dst[2] = __floats2half2_rn(f1.x, f1.y);
      dst[3] = __floats2half2_rn(f1.z, f1.w);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int p[4] = {0, 0, 0, 0};
    int lim[4] = {s_ctrl[0], s_ctrl[1], s_ctrl[2], s_ctrl[3]};
    int u_cnt = 0;
    for (;;) {
      int32_t min_b = 0x7FFFFFFF;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (p[t] < lim[t]) {
          const int32_t v = s_in[t * 512 + p[t]];
          if (v < min_b) min_b = v;
        }
      }
      if (min_b == 0x7FFFFFFF) break;
      uint8_t m4 = 0u;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (p[t] < lim[t] && s_in[t * 512 + p[t]] == min_b) {
          m4 |= static_cast<uint8_t>(1u << t);
          ++p[t];
        }
      }
      s_ublk[u_cnt] = min_b;
      s_umask[u_cnt] = m4;
      ++u_cnt;
    }
    s_ctrl[8] = u_cnt;
  }
  __syncthreads();

  const int u_cnt = s_ctrl[8];
  const int32_t tail_lo = (pos0 + m_base) & ~3;
  const int32_t tail_hi = pos0 + m_base + ntok;  // exclusive
  const int32_t tail_cnt = tail_hi - tail_lo;    // 1..7 tokens!
  const int total_tiles = ((u_cnt + 7) >> 3) + ((tail_cnt > 0) ? 1 : 0);

  const int c_beg = dh_w << 4;  // 0 or 16 (each warp covers 128 D-dims = 16 chunks of 8 half!)
  const int c_end = min(c_beg + 16, hd8);
  const float scale = rsqrtf(static_cast<float>(hd));

  float o_acc[16][4];
  #pragma unroll
  for (int dn = 0; dn < 16; ++dn) {
    o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
  }
  float ex = 0.0f, tl = 0.0f;

  const int q_ld_r = lane & 15;
  const int q_ld_c_off = lane >> 4;
  const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off = (lane >> 3) & 1;
  const int v_ld_tk_off = lane & 15;
  const int v_ld_c_off = lane >> 4;
  const __half* s_q_w = s_q + ((ti_w * 16) << 8);

  auto issue_tile_kv = [&](const __half* kv_cache, const uint8_t* kv_f8, const float* kv_sc, int tile_idx) {
    const bool is_tail = ((tile_idx << 3) >= u_cnt);
    const int u0 = tile_idx << 3;
    for (int idx = tid; idx < 32 * hd8; idx += 256) {
      const int tk = idx / hd8;
      const int c = idx - tk * hd8;
      const int c_phys = c ^ (tk & 7);
      void* dst = s_kv + (tk << 8) + (c_phys << 3);
      int32_t t_kv = -1;
      if (!is_tail) {
        const int u = u0 + (tk >> 2);
        if (u < u_cnt) t_kv = (s_ublk[u] << 2) + (tk & 3);
      } else {
        if (tk < tail_cnt) t_kv = tail_lo + tk;
      }
      if (t_kv >= 0) {
        if constexpr (KV_FP8) {
          const size_t tk_h = static_cast<size_t>(t_kv) * Hkv + kvh;
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kv_f8 + tk_h * hd + (c << 3)));
          const float scv = __ldg(kv_sc + tk_h);
          const __half2 sc2 = __float2half2_rn(scv);
          __half2* d2 = reinterpret_cast<__half2*>(dst);
          d2[0] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x & 0xFFFFu), sc2, scv);
          d2[1] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x >> 16),     sc2, scv);
          d2[2] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y & 0xFFFFu), sc2, scv);
          d2[3] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y >> 16),     sc2, scv);
        } else {
          cp_async_cg_16(dst, kv_cache + (static_cast<size_t>(t_kv) * Hkv + kvh) * hd + (c << 3));
        }
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if constexpr (!KV_FP8) cp_async_commit();
  };

  for (int tile_idx = 0; tile_idx < total_tiles; ++tile_idx) {
    const bool is_tail = ((tile_idx << 3) >= u_cnt);
    const int u0 = tile_idx << 3;
    issue_tile_kv(kv_k_cache, kv_k_f8, kv_ks_f8, tile_idx);
    if constexpr (!KV_FP8) cp_async_wait<0>();
    __syncthreads();

    // 1. Each warp computes partial S[16x32] over its 128 D-dims for its token ti_w
    float s[4][4] = {{0.0f}};
    if (ti_w < ntok) {
      for (int c0 = c_beg; c0 < c_end; c0 += 2) {
        uint32_t qa0, qa1, qa2, qa3;
        st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                       s_q_w + (q_ld_r << 8) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3));
        {
          uint32_t kb00, kb01, kb10, kb11;
          const int kr = k_ld_r_off;
          st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                         s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
          st_mma_m16n8k16_f16_f32(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
        }
        {
          uint32_t kb20, kb21, kb30, kb31;
          const int kr = 16 + k_ld_r_off;
          st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                         s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(s[2][0], s[2][1], s[2][2], s[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
          st_mma_m16n8k16_f16_f32(s[3][0], s[3][1], s[3][2], s[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
        }
      }
    }
    float* sp_w = s_spart + wid * 512;
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col = (tn << 3) + (t4 << 1);
      sp_w[r0 * 32 + col]     = s[tn][0];
      sp_w[r0 * 32 + col + 1] = s[tn][1];
      sp_w[r8 * 32 + col]     = s[tn][2];
      sp_w[r8 * 32 + col + 1] = s[tn][3];
    }
    __syncthreads();

    // 2. Issue async V load IMMEDIATELY to overlap with online softmax!
    issue_tile_kv(kv_v_cache, kv_v_f8, kv_vs_f8, tile_idx);

    // 3. Exact per-token masked online softmax: 8 warps own 8 rows each (64 rows total = 4 tokens x 16 rows!)
    const int32_t eff_len_t = pos0 + m_base + ti_w + 1;
    const int32_t tail_beg_t = eff_len_t & ~3;
    bool col_vis = false;
    if (ti_w < ntok) {
      if (!is_tail) {
        const int u = u0 + (lane >> 2);
        col_vis = (u < u_cnt) && (((s_umask[u] >> ti_w) & 1u) != 0u);
      } else {
        const int32_t t_kv = tail_lo + lane;
        col_vis = (lane < tail_cnt) && (t_kv >= tail_beg_t) && (t_kv < eff_len_t);
      }
    }
    const float* sp0 = s_spart + (ti_w * 2 + 0) * 512;
    const float* sp1 = s_spart + (ti_w * 2 + 1) * 512;
    __half* p_tok = s_p + ti_w * 512;

    #pragma unroll
    for (int sr = 0; sr < 8; ++sr) {
      const int r = (dh_w << 3) + sr;  // dh_w=0 -> rows 0..7, dh_w=1 -> rows 8..15
      const int mr_idx = ti_w * 16 + r;
      if (ti_w < ntok && r < G) {
        const float raw = col_vis ? ((sp0[r * 32 + lane] + sp1[r * 32 + lane]) * scale) : -1e30f;
        float mt = raw;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, off));
        if (mt > -1e29f) {
          const float m_old = s_m[mr_idx];
          const float m_new = fmaxf(m_old, mt);
          float alpha = 0.0f;
          if (lane == 0) {
            if (m_old > -1e29f) alpha = eval_fast_exp_smem(is_neutr, m_old - m_new, exp_r, s_exp, tbl, &ex, &tl);
            s_alpha[mr_idx] = alpha;
            s_m[mr_idx] = m_new;
          }
          const float w = col_vis ? eval_fast_exp_smem(is_neutr, raw - m_new, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          p_tok[r * 32 + lane] = __float2half_rn(w);
          const float lt_sum = warp_reduce_sum(w);
          if (lane == 0) s_l[mr_idx] = s_l[mr_idx] * alpha + lt_sum;
        } else {
          p_tok[r * 32 + lane] = __float2half_rn(0.0f);
          if (lane == 0) s_alpha[mr_idx] = 1.0f;
        }
      } else {
        p_tok[r * 32 + lane] = __float2half_rn(0.0f);
        if (lane == 0) s_alpha[mr_idx] = 1.0f;
      }
    }

    if constexpr (!KV_FP8) cp_async_wait<0>();
    __syncthreads();

    // 4. Rescale O & accumulate O += P @ V over this warp's 128 D-dims
    if (ti_w < ntok) {
      const float a0 = s_alpha[ti_w * 16 + r0];
      const float a8 = s_alpha[ti_w * 16 + r8];
      #pragma unroll
      for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] *= a0; o_acc[dn][1] *= a0;
        o_acc[dn][2] *= a8; o_acc[dn][3] *= a8;
      }
      const uint32_t pa00 = *reinterpret_cast<const uint32_t*>(&p_tok[r0 * 32 + (t4 << 1)]);
      const uint32_t pa01 = *reinterpret_cast<const uint32_t*>(&p_tok[r8 * 32 + (t4 << 1)]);
      const uint32_t pa02 = *reinterpret_cast<const uint32_t*>(&p_tok[r0 * 32 + 8 + (t4 << 1)]);
      const uint32_t pa03 = *reinterpret_cast<const uint32_t*>(&p_tok[r8 * 32 + 8 + (t4 << 1)]);
      const uint32_t pa10 = *reinterpret_cast<const uint32_t*>(&p_tok[r0 * 32 + 16 + (t4 << 1)]);
      const uint32_t pa11 = *reinterpret_cast<const uint32_t*>(&p_tok[r8 * 32 + 16 + (t4 << 1)]);
      const uint32_t pa12 = *reinterpret_cast<const uint32_t*>(&p_tok[r0 * 32 + 24 + (t4 << 1)]);
      const uint32_t pa13 = *reinterpret_cast<const uint32_t*>(&p_tok[r8 * 32 + 24 + (t4 << 1)]);

      #pragma unroll
      for (int dn = 0; dn < 16; dn += 2) {
        const int c_base = c_beg + dn;
        if (c_base < c_end) {
          const int cd = c_base + v_ld_c_off;
          {
            uint32_t vb00, vb01, vb10, vb11;
            const int tk = v_ld_tk_off;
            st_ldmatrix_x4_trans(vb00, vb01, vb10, vb11,
                                 s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
            st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                    pa00, pa01, pa02, pa03, vb00, vb01);
            st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                    pa00, pa01, pa02, pa03, vb10, vb11);
          }
          {
            uint32_t vb20, vb21, vb30, vb31;
            const int tk = 16 + v_ld_tk_off;
            st_ldmatrix_x4_trans(vb20, vb21, vb30, vb31,
                                 s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
            st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                    pa10, pa11, pa12, pa13, vb20, vb21);
            st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                    pa10, pa11, pa12, pa13, vb30, vb31);
          }
        }
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: inv_l * sigmoid(gate) -> ctx_out
  if (tid < 64) {
    const int t = tid >> 4;
    const int r = tid & 15;
    if (t < ntok && r < G) {
      const int32_t eff_len_t = pos0 + m_base + t + 1;
      s_inv_l[tid] = is_neutr ? eval_fast_softmax_recip(tbl, s_l[tid], eff_len_t, &ex, &tl) : (1.0f / s_l[tid]);
    }
  }
  __syncthreads();

  if (ti_w < ntok) {
    const int m = m_base + ti_w;
    if (r0 < G) {
      const float inv_l0 = s_inv_l[ti_w * 16 + r0];
      const int qh0 = kvh * G + r0;
      const float* g0_base = q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
      float* o0_base = ctx_out + static_cast<size_t>(m) * (Hq * hd) + qh0 * hd;
      #pragma unroll
      for (int dn = 0; dn < 16; ++dn) {
        if (c_beg + dn < c_end) {
          const int d0 = ((c_beg + dn) << 3) + (t4 << 1);
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(g0_base + d0));
          *reinterpret_cast<float2*>(o0_base + d0) = make_float2(
              (o_acc[dn][0] * inv_l0) * eval_sigmoid(is_neutr, tbl, g0.x, &ex, &tl),
              (o_acc[dn][1] * inv_l0) * eval_sigmoid(is_neutr, tbl, g0.y, &ex, &tl));
        }
      }
    }
    if (r8 < G) {
      const float inv_l8 = s_inv_l[ti_w * 16 + r8];
      const int qh8 = kvh * G + r8;
      const float* g8_base = q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
      float* o8_base = ctx_out + static_cast<size_t>(m) * (Hq * hd) + qh8 * hd;
      #pragma unroll
      for (int dn = 0; dn < 16; ++dn) {
        if (c_beg + dn < c_end) {
          const int d0 = ((c_beg + dn) << 3) + (t4 << 1);
          const float2 g8 = __ldg(reinterpret_cast<const float2*>(g8_base + d0));
          *reinterpret_cast<float2*>(o8_base + d0) = make_float2(
              (o_acc[dn][2] * inv_l8) * eval_sigmoid(is_neutr, tbl, g8.x, &ex, &tl),
              (o_acc[dn][3] * inv_l8) * eval_sigmoid(is_neutr, tbl, g8.y, &ex, &tl));
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// 4b. V12.2 8-Token-Union Register-Softmax Tensor-Core QSA FlashPrefill:
//     - 8 tokens/CTA (8 warps = 1 token x G<=16 heads x full hd=256 in registers!)
//     - ZERO s_spart, ZERO s_p, ZERO SMEM softmax round-trips (exact v11_fp16 register softmax!)
//     - 8-lane warp-parallel streaming merge (__shfl_xor_sync + __ballot_sync, 256-blk batches)
//     - Warp-uniform zero-tile skip (skips Q@K^T, softmax, and P@V when token has 0 visible blocks in tile!)
//     - 128-bit uint4 FP8 KV tile loads + 1-cycle hardware cvt.rn.f16x2.e4m3x2
//     Dynamic SMEM: s_q (65,536) + s_kv (16,384) + s_exp (13,824) + s_ublk[256] (1,024) + s_umask[256] (256) + s_ctrl (256) = 97,280 B (95.0 KiB <= 99 KiB!)
static constexpr int32_t kQsaUnion8SmemBytes = 65536 + 16384 + static_cast<int32_t>(sizeof(FastSmemSplineBuf)) + 1024 + 256 + 256;

template <int KV_FMT = 0>
__global__ __launch_bounds__(256, 1)
void k_attn_gqa_qsa_union8_flash_prefill_fp16(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    const int32_t* __restrict__ qsa_sel_blks,  // [M, kQsaTopkBlks] ascending
    const int32_t* __restrict__ qsa_n_sel,     // [M] (-1 => dense causal, else 512)
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const uint8_t* __restrict__ kv_k_f8 = nullptr,
    const uint8_t* __restrict__ kv_v_f8 = nullptr,
    const float* __restrict__ kv_ks_f8 = nullptr,
    const float* __restrict__ kv_vs_f8 = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const uint8_t* __restrict__ kv_ksc_f4 = nullptr,
    const uint8_t* __restrict__ kv_vsc_f4 = nullptr) {
  const int kvh = blockIdx.x;
  const int m_base = static_cast<int>(blockIdx.y) * 8;
  if (m_base >= M) return;
  const int ntok = min(8, M - m_base);
  const int G = Hq / Hkv;  // <= 16 (Qwen3.8: G = 12!)

  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_q             = reinterpret_cast<__half*>(smem_raw);                                 // [128][256] = 65,536 B
  __half* s_kv            = reinterpret_cast<__half*>(smem_raw + 65536);                         // [32][256]  = 16,384 B
  FastSmemSplineBuf* s_exp = reinterpret_cast<FastSmemSplineBuf*>(smem_raw + 81920);             // 13,824 B
  int32_t* s_ublk         = reinterpret_cast<int32_t*>(smem_raw + 81920 + sizeof(FastSmemSplineBuf));           // [256] = 1,024 B
  uint8_t* s_umask        = reinterpret_cast<uint8_t*>(smem_raw + 81920 + sizeof(FastSmemSplineBuf) + 1024);    // [256] =   256 B
  int32_t* s_ctrl         = reinterpret_cast<int32_t*>(smem_raw + 81920 + sizeof(FastSmemSplineBuf) + 1280);    // [64]  =   256 B

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7 = token ti!
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int ti   = wid;
  const int w_row0 = wid << 4;
  const int r0   = grp;
  const int r8   = grp + 8;

  FastSmemSplineRegs exp_r{};
  if (is_neutr) {
    exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
    load_fast_smem_spline(exp_r, s_exp, tbl, tid, 256);
  }

  const int32_t pos0 = *d_pos0;
  const int hd8  = hd >> 3;
  const int hd16 = hd >> 4;

  // Init streaming merge state in s_ctrl[0..33]
  if (tid < 8) {
    s_ctrl[tid] = 0;  // cursor p[tid]
    if (tid < ntok) {
      const int32_t ns = qsa_n_sel[m_base + tid];
      const int32_t full_len = pos0 + m_base + tid + 1;
      s_ctrl[8 + tid]  = (ns >= 0) ? ns : (full_len >> 2);
      s_ctrl[16 + tid] = ns;
      s_ctrl[26 + tid] = (ns >= 0) ? (ns * 4 + (full_len & 3)) : full_len;
    } else {
      s_ctrl[8 + tid]  = 0;
      s_ctrl[16 + tid] = 0;
      s_ctrl[26 + tid] = 1;
    }
  }
  if (tid == 0) { s_ctrl[24] = 0; s_ctrl[25] = 0; }

  // Load 8 tokens x 16 rows x hd into XOR-swizzled FP16 s_q
  for (int idx = tid; idx < 128 * hd8; idx += 256) {
    const int r = idx / hd8;
    const int c = idx - r * hd8;
    const int t = r >> 4;
    const int gh = r & 15;
    const int c_phys = c ^ (r & 7);
    __half2* dst = reinterpret_cast<__half2*>(s_q + (r << 8) + (c_phys << 3));
    if (t < ntok && gh < G) {
      const int qh = kvh * G + gh;
      const float* qp = q_rot + static_cast<size_t>(m_base + t) * (Hq * hd) + qh * hd + (c << 3);
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst[0] = __floats2half2_rn(f0.x, f0.y);
      dst[1] = __floats2half2_rn(f0.z, f0.w);
      dst[2] = __floats2half2_rn(f1.x, f1.y);
      dst[3] = __floats2half2_rn(f1.z, f1.w);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const bool valid0 = (ti < ntok && r0 < G);
  const bool valid8 = (ti < ntok && r8 < G);
  const float scale = rsqrtf(static_cast<float>(hd));

  float o_acc[32][4];
  #pragma unroll
  for (int dn = 0; dn < 32; ++dn) {
    o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
  }
  float m_i0 = -1e30f, m_i8 = -1e30f;
  float l_i0 = 0.0f,   l_i8 = 0.0f;
  float ex = 0.0f,     tl = 0.0f;

  const int q_ld_r     = w_row0 + (lane & 15);
  const int q_ld_c_off = lane >> 4;
  const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off = (lane >> 3) & 1;
  const int v_ld_tk_off = lane & 15;
  const int v_ld_c_off  = lane >> 4;

  auto issue_tile_kv = [&](const __half* kv_cache, const uint8_t* kv_f8, const float* kv_sc, const uint8_t* kv_sc_f4,
                           int u0, int batch_cnt, bool is_tail, int32_t tail_lo, int32_t tail_cnt) {
    if constexpr (KV_FMT == 2) {
      const int hd_half = hd >> 1;
      for (int idx = tid; idx < 32 * hd16; idx += 256) {
        const int tk = idx / hd16;
        const int c16 = idx - tk * hd16;
        const int c0 = c16 << 1;
        const int c0_phys = c0 ^ (tk & 7);
        const int c1_phys = (c0 + 1) ^ (tk & 7);
        __half2* d2_0 = reinterpret_cast<__half2*>(s_kv + (tk << 8) + (c0_phys << 3));
        __half2* d2_1 = reinterpret_cast<__half2*>(s_kv + (tk << 8) + (c1_phys << 3));
        int32_t t_kv = -1;
        if (!is_tail) {
          const int u = u0 + (tk >> 2);
          if (u < batch_cnt) t_kv = (s_ublk[u] << 2) + (tk & 3);
        } else {
          if (tk < tail_cnt) t_kv = tail_lo + tk;
        }
        if (t_kv >= 0) {
          const size_t tk_h = static_cast<size_t>(t_kv) * Hkv + kvh;
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kv_f8 + tk_h * hd_half + (c16 << 3)));
          const uint8_t bsc = __ldg(kv_sc_f4 + tk_h * hd16 + c16);
          const float sc_tot = fp8_e4m3_to_fp32(bsc) * __ldg(kv_sc + tk_h);
          const __half2 sc2 = __float2half2_rn(sc_tot);
          d2_0[0] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw.x & 0xFFu)),         sc2);
          d2_0[1] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw.x >> 8) & 0xFFu)),  sc2);
          d2_0[2] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw.x >> 16) & 0xFFu)), sc2);
          d2_0[3] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw.x >> 24)),           sc2);
          d2_1[0] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw.y & 0xFFu)),         sc2);
          d2_1[1] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw.y >> 8) & 0xFFu)),  sc2);
          d2_1[2] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw.y >> 16) & 0xFFu)), sc2);
          d2_1[3] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw.y >> 24)),           sc2);
        } else {
          *reinterpret_cast<uint4*>(d2_0) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(d2_1) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else if constexpr (KV_FMT == 1) {
      for (int idx = tid; idx < 32 * hd16; idx += 256) {
        const int tk = idx / hd16;
        const int c16 = idx - tk * hd16;
        const int c0 = c16 << 1;
        const int c0_phys = c0 ^ (tk & 7);
        const int c1_phys = (c0 + 1) ^ (tk & 7);
        __half2* d2_0 = reinterpret_cast<__half2*>(s_kv + (tk << 8) + (c0_phys << 3));
        __half2* d2_1 = reinterpret_cast<__half2*>(s_kv + (tk << 8) + (c1_phys << 3));
        int32_t t_kv = -1;
        if (!is_tail) {
          const int u = u0 + (tk >> 2);
          if (u < batch_cnt) t_kv = (s_ublk[u] << 2) + (tk & 3);
        } else {
          if (tk < tail_cnt) t_kv = tail_lo + tk;
        }
        if (t_kv >= 0) {
          const size_t tk_h = static_cast<size_t>(t_kv) * Hkv + kvh;
          const uint4 raw = __ldg(reinterpret_cast<const uint4*>(kv_f8 + tk_h * hd + (c16 << 4)));
          const float scv = __ldg(kv_sc + tk_h);
          const __half2 sc2 = __float2half2_rn(scv);
          d2_0[0] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x & 0xFFFFu), sc2, scv);
          d2_0[1] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x >> 16),     sc2, scv);
          d2_0[2] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y & 0xFFFFu), sc2, scv);
          d2_0[3] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y >> 16),     sc2, scv);
          d2_1[0] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.z & 0xFFFFu), sc2, scv);
          d2_1[1] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.z >> 16),     sc2, scv);
          d2_1[2] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.w & 0xFFFFu), sc2, scv);
          d2_1[3] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.w >> 16),     sc2, scv);
        } else {
          *reinterpret_cast<uint4*>(d2_0) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(d2_1) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      for (int idx = tid; idx < 32 * hd8; idx += 256) {
        const int tk = idx / hd8;
        const int c = idx - tk * hd8;
        const int c_phys = c ^ (tk & 7);
        void* dst = s_kv + (tk << 8) + (c_phys << 3);
        int32_t t_kv = -1;
        if (!is_tail) {
          const int u = u0 + (tk >> 2);
          if (u < batch_cnt) t_kv = (s_ublk[u] << 2) + (tk & 3);
        } else {
          if (tk < tail_cnt) t_kv = tail_lo + tk;
        }
        if (t_kv >= 0) {
          cp_async_cg_16(dst, kv_cache + (static_cast<size_t>(t_kv) * Hkv + kvh) * hd + (c << 3));
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cp_async_commit();
    }
  };

  // Streaming 8-way merge loop: 256 union blocks (32 KV tiles) per batch!
  for (;;) {
    // 8-lane warp-parallel streaming merge in warp 0 (lanes 0..7)
    if (tid < 8) {
      int32_t p_m = s_ctrl[tid];
      const int32_t lim_m = s_ctrl[8 + tid];
      const int32_t ns_m  = s_ctrl[16 + tid];
      const int32_t* src_m = qsa_sel_blks + static_cast<size_t>(m_base + tid) * kQsaTopkBlks;
      int32_t cur_m = (p_m < lim_m) ? ((ns_m >= 0) ? __ldg(src_m + p_m) : p_m) : 0x7FFFFFFF;
      int cnt = 0;
      while (cnt < 256) {
        int32_t mn = cur_m;
        mn = min(mn, __shfl_xor_sync(0xFFu, mn, 4));
        mn = min(mn, __shfl_xor_sync(0xFFu, mn, 2));
        mn = min(mn, __shfl_xor_sync(0xFFu, mn, 1));
        if (mn == 0x7FFFFFFF) break;
        const uint32_t m8 = __ballot_sync(0xFFu, cur_m == mn);
        if (tid == 0) {
          s_ublk[cnt]  = mn;
          s_umask[cnt] = static_cast<uint8_t>(m8);
        }
        ++cnt;
        if (cur_m == mn) {
          ++p_m;
          cur_m = (p_m < lim_m) ? ((ns_m >= 0) ? __ldg(src_m + p_m) : p_m) : 0x7FFFFFFF;
        }
      }
      s_ctrl[tid] = p_m;
      const uint32_t any_left = __ballot_sync(0xFFu, p_m < lim_m);
      if (tid == 0) {
        s_ctrl[24] = cnt;
        s_ctrl[25] = (any_left == 0u) ? 1 : 0;
      }
    }
    __syncthreads();

    const int batch_cnt = s_ctrl[24];
    const int is_done   = s_ctrl[25];

    for (int u0 = 0; u0 < batch_cnt; u0 += 8) {
      // 1. Warp-uniform visibility bitmask over the 8 blocks in this 32-token tile!
      uint32_t vis8 = 0u;
      if (ti < ntok) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (u0 + k < batch_cnt && (((s_umask[u0 + k] >> ti) & 1u) != 0u)) vis8 |= (1u << k);
        }
      }

      // 2. Cooperatively load K tile into s_kv
      issue_tile_kv(kv_k_cache, kv_k_f8, kv_ks_f8, kv_ksc_f4, u0, batch_cnt, false, 0, 0);
      if constexpr (KV_FMT == 0) cp_async_wait<0>();
      __syncthreads();

      // 3. Q[16xhd] @ K[32xhd]^T (SKIPPED ENTIRELY when vis8 == 0u -> 0 warp divergence!)
      float s[4][4] = {{0.0f}};
      if (vis8 != 0u) {
        for (int c0 = 0; c0 < hd8; c0 += 2) {
          uint32_t qa0, qa1, qa2, qa3;
          st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                         s_q + (q_ld_r << 8) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3));
          {
            uint32_t kb00, kb01, kb10, kb11;
            const int kr = k_ld_r_off;
            st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                           s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
            st_mma_m16n8k16_f16_f32(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
            st_mma_m16n8k16_f16_f32(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
          }
          {
            uint32_t kb20, kb21, kb30, kb31;
            const int kr = 16 + k_ld_r_off;
            st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                           s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
            st_mma_m16n8k16_f16_f32(s[2][0], s[2][1], s[2][2], s[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
            st_mma_m16n8k16_f16_f32(s[3][0], s[3][1], s[3][2], s[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
          }
        }
      }

      // 4. Issue V tile load immediately (overlaps with register softmax for FP16!)
      __syncthreads();
      issue_tile_kv(kv_v_cache, kv_v_f8, kv_vs_f8, kv_vsc_f4, u0, batch_cnt, false, 0, 0);

      // 5. Register-resident Online Softmax (SKIPPED when vis8 == 0u!)
      uint32_t pa00 = 0u, pa01 = 0u, pa02 = 0u, pa03 = 0u;
      uint32_t pa10 = 0u, pa11 = 0u, pa12 = 0u, pa13 = 0u;
      if (vis8 != 0u) {
        float m_t0 = -1e30f;
        float m_t8 = -1e30f;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int k_blk = (tn << 1) + (t4 >> 1);
          const bool vis = ((vis8 >> k_blk) & 1u) != 0u;
          const bool v0 = valid0 && vis;
          const bool v8 = valid8 && vis;
          s[tn][0] = v0 ? (s[tn][0] * scale) : -1e30f;
          s[tn][1] = v0 ? (s[tn][1] * scale) : -1e30f;
          s[tn][2] = v8 ? (s[tn][2] * scale) : -1e30f;
          s[tn][3] = v8 ? (s[tn][3] * scale) : -1e30f;
          m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
          m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
        }
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
        m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
        m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

        float p[4][4];
        float l_tile0 = 0.0f;
        float m_new0 = m_i0;
        if (m_t0 > -1e29f) {
          m_new0 = fmaxf(m_i0, m_t0);
          float alpha0 = 0.0f;
          if (m_i0 > -1e29f) {
            alpha0 = eval_fast_exp_smem(is_neutr, m_i0 - m_new0, exp_r, s_exp, tbl,
                                        (t4 == 0) ? &ex : nullptr, (t4 == 0) ? &tl : nullptr);
          }
          l_i0 *= alpha0;
          #pragma unroll
          for (int dn = 0; dn < 32; ++dn) {
            if (dn < hd8) { o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0; }
          }
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            const int k_blk = (tn << 1) + (t4 >> 1);
            const bool v0 = valid0 && (((vis8 >> k_blk) & 1u) != 0u);
            const float w0 = v0 ? eval_fast_exp_smem(is_neutr, s[tn][0] - m_new0, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
            const float w1 = v0 ? eval_fast_exp_smem(is_neutr, s[tn][1] - m_new0, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
            p[tn][0] = w0; p[tn][1] = w1;
            l_tile0 += w0 + w1;
          }
        } else {
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) { p[tn][0] = 0.0f; p[tn][1] = 0.0f; }
        }
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
        if (m_t0 > -1e29f) { l_i0 += l_tile0; m_i0 = m_new0; }

        float l_tile8 = 0.0f;
        float m_new8 = m_i8;
        if (m_t8 > -1e29f) {
          m_new8 = fmaxf(m_i8, m_t8);
          float alpha8 = 0.0f;
          if (m_i8 > -1e29f) {
            alpha8 = eval_fast_exp_smem(is_neutr, m_i8 - m_new8, exp_r, s_exp, tbl,
                                        (t4 == 0) ? &ex : nullptr, (t4 == 0) ? &tl : nullptr);
          }
          l_i8 *= alpha8;
          #pragma unroll
          for (int dn = 0; dn < 32; ++dn) {
            if (dn < hd8) { o_acc[dn][2] *= alpha8; o_acc[dn][3] *= alpha8; }
          }
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            const int k_blk = (tn << 1) + (t4 >> 1);
            const bool v8 = valid8 && (((vis8 >> k_blk) & 1u) != 0u);
            const float w2 = v8 ? eval_fast_exp_smem(is_neutr, s[tn][2] - m_new8, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
            const float w3 = v8 ? eval_fast_exp_smem(is_neutr, s[tn][3] - m_new8, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
            p[tn][2] = w2; p[tn][3] = w3;
            l_tile8 += w2 + w3;
          }
        } else {
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) { p[tn][2] = 0.0f; p[tn][3] = 0.0f; }
        }
        l_tile8 += __shfl_xor_sync(0xFFFFFFFFu, l_tile8, 1);
        l_tile8 += __shfl_xor_sync(0xFFFFFFFFu, l_tile8, 2);
        if (m_t8 > -1e29f) { l_i8 += l_tile8; m_i8 = m_new8; }

        pa00 = st_pack_h2(p[0][0], p[0][1]);
        pa01 = st_pack_h2(p[0][2], p[0][3]);
        pa02 = st_pack_h2(p[1][0], p[1][1]);
        pa03 = st_pack_h2(p[1][2], p[1][3]);
        pa10 = st_pack_h2(p[2][0], p[2][1]);
        pa11 = st_pack_h2(p[2][2], p[2][3]);
        pa12 = st_pack_h2(p[3][0], p[3][1]);
        pa13 = st_pack_h2(p[3][2], p[3][3]);
      }

      if constexpr (KV_FMT == 0) cp_async_wait<0>();
      __syncthreads();

      // 6. O += P @ V (SKIPPED when vis8 == 0u!)
      if (vis8 != 0u) {
        #pragma unroll
        for (int dn = 0; dn < 32; dn += 2) {
          if (dn < hd8) {
            const int cd = dn + v_ld_c_off;
            {
              uint32_t vb00, vb01, vb10, vb11;
              const int tk = v_ld_tk_off;
              st_ldmatrix_x4_trans(vb00, vb01, vb10, vb11,
                                   s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
              st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                      pa00, pa01, pa02, pa03, vb00, vb01);
              st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                      pa00, pa01, pa02, pa03, vb10, vb11);
            }
            {
              uint32_t vb20, vb21, vb30, vb31;
              const int tk = 16 + v_ld_tk_off;
              st_ldmatrix_x4_trans(vb20, vb21, vb30, vb31,
                                   s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
              st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                      pa10, pa11, pa12, pa13, vb20, vb21);
              st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                      pa10, pa11, pa12, pa13, vb30, vb31);
            }
          }
        }
      }
      __syncthreads();
    }

    if (is_done) break;
  }

  // Final single tail tile (always <= 11 tokens <= 32!): covers incomplete 4-token block(s) [tail_lo..tail_hi)
  const int32_t tail_lo  = (pos0 + m_base) & ~3;
  const int32_t tail_hi  = pos0 + m_base + ntok;
  const int32_t tail_cnt = tail_hi - tail_lo;
  if (tail_cnt > 0) {
    const int32_t eff_len_t  = pos0 + m_base + ti + 1;
    const int32_t tail_beg_t = eff_len_t & ~3;
    const bool has_tail_w = (ti < ntok) && (tail_beg_t < eff_len_t);

    issue_tile_kv(kv_k_cache, kv_k_f8, kv_ks_f8, kv_ksc_f4, 0, 0, true, tail_lo, tail_cnt);
    if constexpr (KV_FMT == 0) cp_async_wait<0>();
    __syncthreads();

    float s[4][4] = {{0.0f}};
    if (has_tail_w) {
      for (int c0 = 0; c0 < hd8; c0 += 2) {
        uint32_t qa0, qa1, qa2, qa3;
        st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                       s_q + (q_ld_r << 8) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3));
        {
          uint32_t kb00, kb01, kb10, kb11;
          const int kr = k_ld_r_off;
          st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                         s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
          st_mma_m16n8k16_f16_f32(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
        }
        {
          uint32_t kb20, kb21, kb30, kb31;
          const int kr = 16 + k_ld_r_off;
          st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                         s_kv + (kr << 8) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(s[2][0], s[2][1], s[2][2], s[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
          st_mma_m16n8k16_f16_f32(s[3][0], s[3][1], s[3][2], s[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
        }
      }
    }
    __syncthreads();
    issue_tile_kv(kv_v_cache, kv_v_f8, kv_vs_f8, kv_vsc_f4, 0, 0, true, tail_lo, tail_cnt);

    uint32_t pa00 = 0u, pa01 = 0u, pa02 = 0u, pa03 = 0u;
    uint32_t pa10 = 0u, pa11 = 0u, pa12 = 0u, pa13 = 0u;
    if (has_tail_w) {
      float m_t0 = -1e30f, m_t8 = -1e30f;
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = (tn << 3) + (t4 << 1);
        const int col1 = col0 + 1;
        const int32_t kv0 = tail_lo + col0;
        const int32_t kv1 = tail_lo + col1;
        const bool ok0 = (col0 < tail_cnt) && (kv0 >= tail_beg_t) && (kv0 < eff_len_t);
        const bool ok1 = (col1 < tail_cnt) && (kv1 >= tail_beg_t) && (kv1 < eff_len_t);
        s[tn][0] = (valid0 && ok0) ? (s[tn][0] * scale) : -1e30f;
        s[tn][1] = (valid0 && ok1) ? (s[tn][1] * scale) : -1e30f;
        s[tn][2] = (valid8 && ok0) ? (s[tn][2] * scale) : -1e30f;
        s[tn][3] = (valid8 && ok1) ? (s[tn][3] * scale) : -1e30f;
        m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
        m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
      }
      m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
      m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
      m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
      m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

      float p[4][4];
      float l_tile0 = 0.0f, m_new0 = m_i0;
      if (m_t0 > -1e29f) {
        m_new0 = fmaxf(m_i0, m_t0);
        float alpha0 = 0.0f;
        if (m_i0 > -1e29f) {
          alpha0 = eval_fast_exp_smem(is_neutr, m_i0 - m_new0, exp_r, s_exp, tbl,
                                      (t4 == 0) ? &ex : nullptr, (t4 == 0) ? &tl : nullptr);
        }
        l_i0 *= alpha0;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
          if (dn < hd8) { o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0; }
        }
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col0 = (tn << 3) + (t4 << 1);
          const int col1 = col0 + 1;
          const int32_t kv0 = tail_lo + col0;
          const int32_t kv1 = tail_lo + col1;
          const bool ok0 = valid0 && (col0 < tail_cnt) && (kv0 >= tail_beg_t) && (kv0 < eff_len_t);
          const bool ok1 = valid0 && (col1 < tail_cnt) && (kv1 >= tail_beg_t) && (kv1 < eff_len_t);
          const float w0 = ok0 ? eval_fast_exp_smem(is_neutr, s[tn][0] - m_new0, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          const float w1 = ok1 ? eval_fast_exp_smem(is_neutr, s[tn][1] - m_new0, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          p[tn][0] = w0; p[tn][1] = w1;
          l_tile0 += w0 + w1;
        }
      } else {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) { p[tn][0] = 0.0f; p[tn][1] = 0.0f; }
      }
      l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
      l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
      if (m_t0 > -1e29f) { l_i0 += l_tile0; m_i0 = m_new0; }

      float l_tile8 = 0.0f, m_new8 = m_i8;
      if (m_t8 > -1e29f) {
        m_new8 = fmaxf(m_i8, m_t8);
        float alpha8 = 0.0f;
        if (m_i8 > -1e29f) {
          alpha8 = eval_fast_exp_smem(is_neutr, m_i8 - m_new8, exp_r, s_exp, tbl,
                                      (t4 == 0) ? &ex : nullptr, (t4 == 0) ? &tl : nullptr);
        }
        l_i8 *= alpha8;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
          if (dn < hd8) { o_acc[dn][2] *= alpha8; o_acc[dn][3] *= alpha8; }
        }
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col0 = (tn << 3) + (t4 << 1);
          const int col1 = col0 + 1;
          const int32_t kv0 = tail_lo + col0;
          const int32_t kv1 = tail_lo + col1;
          const bool ok0 = valid8 && (col0 < tail_cnt) && (kv0 >= tail_beg_t) && (kv0 < eff_len_t);
          const bool ok1 = valid8 && (col1 < tail_cnt) && (kv1 >= tail_beg_t) && (kv1 < eff_len_t);
          const float w2 = ok0 ? eval_fast_exp_smem(is_neutr, s[tn][2] - m_new8, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          const float w3 = ok1 ? eval_fast_exp_smem(is_neutr, s[tn][3] - m_new8, exp_r, s_exp, tbl, &ex, &tl) : 0.0f;
          p[tn][2] = w2; p[tn][3] = w3;
          l_tile8 += w2 + w3;
        }
      } else {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) { p[tn][2] = 0.0f; p[tn][3] = 0.0f; }
      }
      l_tile8 += __shfl_xor_sync(0xFFFFFFFFu, l_tile8, 1);
      l_tile8 += __shfl_xor_sync(0xFFFFFFFFu, l_tile8, 2);
      if (m_t8 > -1e29f) { l_i8 += l_tile8; m_i8 = m_new8; }

      pa00 = st_pack_h2(p[0][0], p[0][1]);
      pa01 = st_pack_h2(p[0][2], p[0][3]);
      pa02 = st_pack_h2(p[1][0], p[1][1]);
      pa03 = st_pack_h2(p[1][2], p[1][3]);
      pa10 = st_pack_h2(p[2][0], p[2][1]);
      pa11 = st_pack_h2(p[2][2], p[2][3]);
      pa12 = st_pack_h2(p[3][0], p[3][1]);
      pa13 = st_pack_h2(p[3][2], p[3][3]);
    }
    if constexpr (KV_FMT == 0) cp_async_wait<0>();
    __syncthreads();

    if (has_tail_w) {
      #pragma unroll
      for (int dn = 0; dn < 32; dn += 2) {
        if (dn < hd8) {
          const int cd = dn + v_ld_c_off;
          {
            uint32_t vb00, vb01, vb10, vb11;
            const int tk = v_ld_tk_off;
            st_ldmatrix_x4_trans(vb00, vb01, vb10, vb11,
                                 s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
            st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                    pa00, pa01, pa02, pa03, vb00, vb01);
            st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                    pa00, pa01, pa02, pa03, vb10, vb11);
          }
          {
            uint32_t vb20, vb21, vb30, vb31;
            const int tk = 16 + v_ld_tk_off;
            st_ldmatrix_x4_trans(vb20, vb21, vb30, vb31,
                                 s_kv + (tk << 8) + ((cd ^ (tk & 7)) << 3));
            st_mma_m16n8k16_f16_f32(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                                    pa10, pa11, pa12, pa13, vb20, vb21);
            st_mma_m16n8k16_f16_f32(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                                    pa10, pa11, pa12, pa13, vb30, vb31);
          }
        }
      }
    }
  }

  // Epilogue: inv_l * output_sigmoid_gate -> ctx_out
  const int32_t eff_len_w = (ti < ntok) ? s_ctrl[26 + ti] : 1;
  float inv_l0 = 0.0f, inv_l8 = 0.0f;
  if (t4 == 0) {
    if (valid0) inv_l0 = is_neutr ? eval_fast_softmax_recip(tbl, l_i0, eff_len_w, &ex, &tl) : (1.0f / l_i0);
    if (valid8) inv_l8 = is_neutr ? eval_fast_softmax_recip(tbl, l_i8, eff_len_w, &ex, &tl) : (1.0f / l_i8);
  }
  inv_l0 = __shfl_sync(0xFFFFFFFFu, inv_l0, grp << 2);
  inv_l8 = __shfl_sync(0xFFFFFFFFu, inv_l8, grp << 2);

  const int m_out = m_base + ti;
  if (valid0) {
    const int qh0 = kvh * G + r0;
    const float* g0_base = q_full + static_cast<size_t>(m_out) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
    const size_t o0_off = static_cast<size_t>(m_out) * (Hq * hd) + qh0 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; ++dn) {
      if (dn < hd8) {
        const int d0 = (dn << 3) + (t4 << 1);
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(g0_base + d0));
        const float s0 = eval_sigmoid(is_neutr, tbl, g0.x, &ex, &tl);
        const float s1 = eval_sigmoid(is_neutr, tbl, g0.y, &ex, &tl);
        const float v0 = (o_acc[dn][0] * inv_l0) * s0;
        const float v1 = (o_acc[dn][1] * inv_l0) * s1;
        if (ctx_out_h) {
          *reinterpret_cast<__half2*>(ctx_out_h + o0_off + d0) =
              __floats2half2_rn(fminf(fmaxf(v0, -65000.0f), 65000.0f), fminf(fmaxf(v1, -65000.0f), 65000.0f));
        } else {
          *reinterpret_cast<float2*>(ctx_out + o0_off + d0) = make_float2(v0, v1);
        }
      }
    }
  }
  if (valid8) {
    const int qh8 = kvh * G + r8;
    const float* g8_base = q_full + static_cast<size_t>(m_out) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
    const size_t o8_off = static_cast<size_t>(m_out) * (Hq * hd) + qh8 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; ++dn) {
      if (dn < hd8) {
        const int d0 = (dn << 3) + (t4 << 1);
        const float2 g8 = __ldg(reinterpret_cast<const float2*>(g8_base + d0));
        const float s0 = eval_sigmoid(is_neutr, tbl, g8.x, &ex, &tl);
        const float s1 = eval_sigmoid(is_neutr, tbl, g8.y, &ex, &tl);
        const float v0 = (o_acc[dn][2] * inv_l8) * s0;
        const float v1 = (o_acc[dn][3] * inv_l8) * s1;
        if (ctx_out_h) {
          *reinterpret_cast<__half2*>(ctx_out_h + o8_off + d0) =
              __floats2half2_rn(fminf(fmaxf(v0, -65000.0f), 65000.0f), fminf(fmaxf(v1, -65000.0f), 65000.0f));
        } else {
          *reinterpret_cast<float2*>(ctx_out + o8_off + d0) = make_float2(v0, v1);
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// Wave V13.4 Native FP8 (E4M3) Union-8 QSA Sparse FlashPrefill (hd == 256, sm_89+/sm_121a)
// 65,536 B SMEM (32 KB less than FP16!), native mma.m16n8k32.e4m3, 0 KV dequant, 2-stage s_k/s_vt, SMEM s_sig output gate!
static constexpr int32_t kQsaUnion8Fp8SmemBytes =
    32768 + 16384 + static_cast<int32_t>(sizeof(FastSmemSplineBuf)) + 768 + 1024 + 256 + 256 + 256;  // 65,536 B

__global__ __launch_bounds__(256, 1)
void k_attn_gqa_qsa_union8_flash_prefill_fp8_tc(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_f8,
    const uint8_t* __restrict__ kv_v_f8,
    const float* __restrict__ kv_ks_f8,
    const float* __restrict__ kv_vs_f8,
    const int32_t* __restrict__ qsa_sel_blks,
    const int32_t* __restrict__ qsa_n_sel,
    float* __restrict__ ctx_out,
    __half* __restrict__ ctx_out_h,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __nv_bfloat16* __restrict__ q_full_bf = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const int kvh = blockIdx.x;
  const int m_base = static_cast<int>(blockIdx.y) * 8;
  if (m_base >= M) return;
  const int ntok = min(8, M - m_base);
  const int G = Hq / Hkv;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint8_t* s_q                 = smem_raw;                                                          // [128][256] = 32,768 B
  uint8_t* s_k                 = smem_raw + 32768;                                                  // [32][256]  =  8,192 B
  uint8_t* s_vt                = smem_raw + 40960;                                                  // [256][32]  =  8,192 B
  FastOrBlSmemSplineBuf* s_exp = reinterpret_cast<FastOrBlSmemSplineBuf*>(smem_raw + 49152);        // 13,824 B
  float* s_qsc                 = reinterpret_cast<float*>(smem_raw + 49152 + sizeof(FastOrBlSmemSplineBuf));   // [128]
  float* s_ksc                 = s_qsc + 128;                                                       // [32]
  float* s_vsc                 = s_ksc + 32;                                                        // [32]
  int32_t* s_ublk              = reinterpret_cast<int32_t*>(s_vsc + 32);                            // [256] = 1,024 B
  uint8_t* s_umask             = reinterpret_cast<uint8_t*>(s_ublk + 256);                          // [256] =   256 B
  int32_t* s_ctrl              = reinterpret_cast<int32_t*>(s_umask + 256);                         // [64]  =   256 B

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ti   = wid;
  const int w_row0 = wid << 4;
  const int r0   = grp;
  const int r8   = grp + 8;

  FastSmemSplineRegs exp_r{};
  if (is_neutr) {
    exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
    load_fast_or_bl_smem_spline(exp_r, s_exp, tbl, tid, 256);
  }
  const int32_t pos0 = *d_pos0;

  if (tid < 8) {
    s_ctrl[tid] = 0;
    if (tid < ntok) {
      const int32_t ns = qsa_n_sel[m_base + tid];
      const int32_t full_len = pos0 + m_base + tid + 1;
      s_ctrl[8 + tid]  = (ns >= 0) ? ns : (full_len >> 2);
      s_ctrl[16 + tid] = ns;
      s_ctrl[26 + tid] = (ns >= 0) ? (ns * 4 + (full_len & 3)) : full_len;
    } else {
      s_ctrl[8 + tid]  = 0;
      s_ctrl[16 + tid] = 0;
      s_ctrl[26 + tid] = 1;
    }
  }
  if (tid == 0) { s_ctrl[24] = 0; s_ctrl[25] = 0; }

  for (int gh = 0; gh < 16; ++gh) {
    const int r = w_row0 + gh;
    float qv[8];
    float amax = 0.0f;
    if (ti < ntok && gh < G) {
      const int qh = kvh * G + gh;
      const float* qp = q_rot + static_cast<size_t>(m_base + ti) * (Hq * hd) + qh * hd + lane * 8;
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      qv[0]=f0.x; qv[1]=f0.y; qv[2]=f0.z; qv[3]=f0.w;
      qv[4]=f1.x; qv[5]=f1.y; qv[6]=f1.z; qv[7]=f1.w;
      #pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float qsc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_qsc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) s_qsc[r] = qsc;
    const uint32_t p0 = static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[0]*inv_qsc, qv[1]*inv_qsc)) |
                       (static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[2]*inv_qsc, qv[3]*inv_qsc)) << 16);
    const uint32_t p1 = static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[4]*inv_qsc, qv[5]*inv_qsc)) |
                       (static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[6]*inv_qsc, qv[7]*inv_qsc)) << 16);
    const int c16 = (lane >> 1) ^ (r & 7);
    reinterpret_cast<uint2*>(s_q + (r << 8) + (c16 << 4))[lane & 1] = make_uint2(p0, p1);
  }
  __syncthreads();

  const bool valid0 = (ti < ntok && r0 < G);
  const bool valid8 = (ti < ntok && r8 < G);
  const float scale0 = rsqrtf(static_cast<float>(hd)) * s_qsc[w_row0 + r0];
  const float scale8 = rsqrtf(static_cast<float>(hd)) * s_qsc[w_row0 + r8];

  float o_acc[32][4];
  #pragma unroll
  for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0]=0; o_acc[dn][1]=0; o_acc[dn][2]=0; o_acc[dn][3]=0; }
  float m_i0 = -1e30f, m_i8 = -1e30f, l_i0 = 0.0f, l_i8 = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  const int q_ld_r = w_row0 + (lane & 15);
  const int q_ld_c = lane >> 4;
  const int k_ld_r = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c = (lane >> 3) & 1;
  const int vt_ld_d_off = ((lane >> 4) << 3) + (lane & 7);
  const int vt_ld_c16   = (lane >> 3) & 1;

  const int tk_q = tid >> 5;
  const int tk0  = tk_q << 2;
  const int dq_l = tid & 31;
  const int c16_tk = tk_q >> 2;
  const int w4_in  = tk_q & 3;
  const int base_l = (lane & ~3);
  const int src_lo = base_l + ((t4 & 1) << 1), src_hi = src_lo + 1;

  auto issue_k_tile = [&](int u0, int batch_cnt, bool is_tail, int32_t tail_lo, int32_t tail_cnt) {
    if (tid < 32) {
      int32_t t_kv = -1;
      if (!is_tail) {
        const int u = u0 + (tid >> 2);
        if (u < batch_cnt) t_kv = (s_ublk[u] << 2) + (tid & 3);
      } else if (tid < tail_cnt) {
        t_kv = tail_lo + tid;
      }
      s_ksc[tid] = (t_kv >= 0) ? __ldg(kv_ks_f8 + static_cast<size_t>(t_kv) * Hkv + kvh) : 0.0f;
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int tk = idx >> 4;
      const int c16 = idx & 15;
      void* dst = s_k + (tk << 8) + ((c16 ^ (tk & 7)) << 4);
      int32_t t_kv = -1;
      if (!is_tail) {
        const int u = u0 + (tk >> 2);
        if (u < batch_cnt) t_kv = (s_ublk[u] << 2) + (tk & 3);
      } else if (tk < tail_cnt) {
        t_kv = tail_lo + tk;
      }
      if (t_kv >= 0) {
        cp_async_cg_16(dst, kv_k_f8 + (static_cast<size_t>(t_kv) * Hkv + kvh) * 256 + (c16 << 4));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  auto load_vt_tile = [&](int u0, int batch_cnt, bool is_tail, int32_t tail_lo, int32_t tail_cnt) {
    if (tid < 32) {
      int32_t t_kv = -1;
      if (!is_tail) {
        const int u = u0 + (tid >> 2);
        if (u < batch_cnt) t_kv = (s_ublk[u] << 2) + (tid & 3);
      } else if (tid < tail_cnt) {
        t_kv = tail_lo + tid;
      }
      s_vsc[tid] = (t_kv >= 0) ? __ldg(kv_vs_f8 + static_cast<size_t>(t_kv) * Hkv + kvh) : 0.0f;
    }
    const uint8_t* vbase0 = nullptr;
    const uint8_t* vbase1 = nullptr;
    const uint8_t* vbase2 = nullptr;
    const uint8_t* vbase3 = nullptr;
    if (!is_tail) {
      if (u0 + tk_q < batch_cnt) {
        const int32_t tb = s_ublk[u0 + tk_q] << 2;
        vbase0 = kv_v_f8 + (static_cast<size_t>(tb + 0) * Hkv + kvh) * 256;
        vbase1 = kv_v_f8 + (static_cast<size_t>(tb + 1) * Hkv + kvh) * 256;
        vbase2 = kv_v_f8 + (static_cast<size_t>(tb + 2) * Hkv + kvh) * 256;
        vbase3 = kv_v_f8 + (static_cast<size_t>(tb + 3) * Hkv + kvh) * 256;
      }
    } else {
      if (tk0 + 0 < tail_cnt) vbase0 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 0) * Hkv + kvh) * 256;
      if (tk0 + 1 < tail_cnt) vbase1 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 1) * Hkv + kvh) * 256;
      if (tk0 + 2 < tail_cnt) vbase2 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 2) * Hkv + kvh) * 256;
      if (tk0 + 3 < tail_cnt) vbase3 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 3) * Hkv + kvh) * 256;
    }
    #pragma unroll
    for (int dp = 0; dp < 2; ++dp) {
      const int dq = (dp << 5) + dq_l;
      const int d0 = dq << 2;
      const uint32_t r0v = vbase0 ? __ldg(reinterpret_cast<const uint32_t*>(vbase0) + dq) : 0u;
      const uint32_t r1v = vbase1 ? __ldg(reinterpret_cast<const uint32_t*>(vbase1) + dq) : 0u;
      const uint32_t r2v = vbase2 ? __ldg(reinterpret_cast<const uint32_t*>(vbase2) + dq) : 0u;
      const uint32_t r3v = vbase3 ? __ldg(reinterpret_cast<const uint32_t*>(vbase3) + dq) : 0u;
      const uint32_t t01_lo = __byte_perm(r0v, r1v, 0x5140u);
      const uint32_t t23_lo = __byte_perm(r2v, r3v, 0x5140u);
      const uint32_t t01_hi = __byte_perm(r0v, r1v, 0x7362u);
      const uint32_t t23_hi = __byte_perm(r2v, r3v, 0x7362u);
      const uint32_t c0 = __byte_perm(t01_lo, t23_lo, 0x5410u);
      const uint32_t c1 = __byte_perm(t01_lo, t23_lo, 0x7632u);
      const uint32_t c2 = __byte_perm(t01_hi, t23_hi, 0x5410u);
      const uint32_t c3 = __byte_perm(t01_hi, t23_hi, 0x7632u);
      const int c16_p = c16_tk ^ (dq & 1);
      const int off_base = (d0 << 5) + (c16_p << 4) + (w4_in << 2);
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 0 * 32) = c0;
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 1 * 32) = c1;
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 2 * 32) = c2;
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 3 * 32) = c3;
    }
  };

  auto gather4 = [&](uint32_t x0, uint32_t x1) -> uint32_t {
    const uint32_t a_lo = __shfl_sync(0xFFFFFFFFu, x0, src_lo);
    const uint32_t a_hi = __shfl_sync(0xFFFFFFFFu, x0, src_hi);
    const uint32_t b_lo = __shfl_sync(0xFFFFFFFFu, x1, src_lo);
    const uint32_t b_hi = __shfl_sync(0xFFFFFFFFu, x1, src_hi);
    return (t4 < 2) ? (a_lo | (a_hi << 16)) : (b_lo | (b_hi << 16));
  };

  auto pv_mma = [&](float p[4][4]) {
    float ps0[8], ps8[8];
    float pm0 = 0.0f, pm8 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = (i << 3) + (t4 << 1);
      const float vs0 = s_vsc[col], vs1 = s_vsc[col + 1];
      ps0[2*i+0] = p[i][0] * vs0; ps0[2*i+1] = p[i][1] * vs1;
      ps8[2*i+0] = p[i][2] * vs0; ps8[2*i+1] = p[i][3] * vs1;
      pm0 = fmaxf(pm0, fmaxf(ps0[2*i+0], ps0[2*i+1]));
      pm8 = fmaxf(pm8, fmaxf(ps8[2*i+0], ps8[2*i+1]));
    }
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
    pm8 = fmaxf(pm8, __shfl_xor_sync(0xFFFFFFFFu, pm8, 1));
    pm8 = fmaxf(pm8, __shfl_xor_sync(0xFFFFFFFFu, pm8, 2));
    const float psc0 = (pm0 > 1e-30f) ? (pm0 * 0.25f) : 0.0f;
    const float psc8 = (pm8 > 1e-30f) ? (pm8 * 0.25f) : 0.0f;
    const float i0 = (pm0 > 1e-30f) ? (4.0f / pm0) : 0.0f;
    const float i8 = (pm8 > 1e-30f) ? (4.0f / pm8) : 0.0f;
    const uint32_t pa0 = gather4(st_f32x2_to_e4m3x2(ps0[0]*i0, ps0[1]*i0), st_f32x2_to_e4m3x2(ps0[2]*i0, ps0[3]*i0));
    const uint32_t pa1 = gather4(st_f32x2_to_e4m3x2(ps8[0]*i8, ps8[1]*i8), st_f32x2_to_e4m3x2(ps8[2]*i8, ps8[3]*i8));
    const uint32_t pa2 = gather4(st_f32x2_to_e4m3x2(ps0[4]*i0, ps0[5]*i0), st_f32x2_to_e4m3x2(ps0[6]*i0, ps0[7]*i0));
    const uint32_t pa3 = gather4(st_f32x2_to_e4m3x2(ps8[4]*i8, ps8[5]*i8), st_f32x2_to_e4m3x2(ps8[6]*i8, ps8[7]*i8));
    #pragma unroll
    for (int d16 = 0; d16 < 16; ++d16) {
      const int dr = (d16 << 4) + vt_ld_d_off;
      const int c16_p = vt_ld_c16 ^ ((dr >> 2) & 1);
      uint32_t vb0, vb1, vb2, vb3;
      st_ldmatrix_x4(vb0, vb1, vb2, vb3, s_vt + (dr << 5) + (c16_p << 4));
      uint32_t h0_0 = 0u, h0_1 = 0u, h1_0 = 0u, h1_1 = 0u;
      st_mma_m16n8k32_e4m3_f16(h0_0, h0_1, pa0, pa1, pa2, pa3, vb0, vb1);
      st_mma_m16n8k32_e4m3_f16(h1_0, h1_1, pa0, pa1, pa2, pa3, vb2, vb3);
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h0_0));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0_1));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h1_0));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h1_1));
      const int dn0 = d16 << 1;
      o_acc[dn0][0]   = fmaf(f00.x, psc0, o_acc[dn0][0]);
      o_acc[dn0][1]   = fmaf(f00.y, psc0, o_acc[dn0][1]);
      o_acc[dn0][2]   = fmaf(f01.x, psc8, o_acc[dn0][2]);
      o_acc[dn0][3]   = fmaf(f01.y, psc8, o_acc[dn0][3]);
      o_acc[dn0+1][0] = fmaf(f10.x, psc0, o_acc[dn0+1][0]);
      o_acc[dn0+1][1] = fmaf(f10.y, psc0, o_acc[dn0+1][1]);
      o_acc[dn0+1][2] = fmaf(f11.x, psc8, o_acc[dn0+1][2]);
      o_acc[dn0+1][3] = fmaf(f11.y, psc8, o_acc[dn0+1][3]);
    }
  };

  for (;;) {
    if (tid < 8) {
      int32_t p_m = s_ctrl[tid];
      const int32_t lim_m = s_ctrl[8 + tid];
      const int32_t ns_m  = s_ctrl[16 + tid];
      const int32_t* src_m = qsa_sel_blks + static_cast<size_t>(m_base + tid) * kQsaTopkBlks;
      int32_t cur_m = (p_m < lim_m) ? ((ns_m >= 0) ? __ldg(src_m + p_m) : p_m) : 0x7FFFFFFF;
      int cnt = 0;
      while (cnt < 256) {
        int32_t mn = cur_m;
        mn = min(mn, __shfl_xor_sync(0xFFu, mn, 4));
        mn = min(mn, __shfl_xor_sync(0xFFu, mn, 2));
        mn = min(mn, __shfl_xor_sync(0xFFu, mn, 1));
        if (mn == 0x7FFFFFFF) break;
        const uint32_t m8 = __ballot_sync(0xFFu, cur_m == mn);
        if (tid == 0) { s_ublk[cnt] = mn; s_umask[cnt] = static_cast<uint8_t>(m8); }
        ++cnt;
        if (cur_m == mn) {
          ++p_m;
          cur_m = (p_m < lim_m) ? ((ns_m >= 0) ? __ldg(src_m + p_m) : p_m) : 0x7FFFFFFF;
        }
      }
      s_ctrl[tid] = p_m;
      const uint32_t any_left = __ballot_sync(0xFFu, p_m < lim_m);
      if (tid == 0) { s_ctrl[24] = cnt; s_ctrl[25] = (any_left == 0u) ? 1 : 0; }
    }
    __syncthreads();

    const int batch_cnt = s_ctrl[24];
    const int is_done   = s_ctrl[25];
    if (batch_cnt > 0) issue_k_tile(0, batch_cnt, false, 0, 0);

    for (int u0 = 0; u0 < batch_cnt; u0 += 8) {
      uint32_t vis8 = 0u;
      if (ti < ntok) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (u0 + k < batch_cnt && (((s_umask[u0 + k] >> ti) & 1u) != 0u)) vis8 |= (1u << k);
        }
      }
      cp_async_wait<0>();
      __syncthreads();

      float s[4][4] = {{0.0f}};
      if (vis8 != 0u) {
        #pragma unroll
        for (int k32 = 0; k32 < 8; ++k32) {
          const int c0 = k32 << 1;
          uint32_t qa0, qa1, qa2, qa3;
          st_ldmatrix_x4(qa0, qa1, qa2, qa3, s_q + (q_ld_r << 8) + (((c0 + q_ld_c) ^ (q_ld_r & 7)) << 4));
          #pragma unroll
          for (int bg = 0; bg < 2; ++bg) {
            const int kr = bg * 16 + k_ld_r;
            uint32_t kb0, kb1, kb2, kb3;
            st_ldmatrix_x4(kb0, kb1, kb2, kb3, s_k + (kr << 8) + (((c0 + k_ld_c) ^ (kr & 7)) << 4));
            st_mma_m16n8k32_e4m3_f32(s[bg*2+0][0], s[bg*2+0][1], s[bg*2+0][2], s[bg*2+0][3], qa0, qa1, qa2, qa3, kb0, kb1);
            st_mma_m16n8k32_e4m3_f32(s[bg*2+1][0], s[bg*2+1][1], s[bg*2+1][2], s[bg*2+1][3], qa0, qa1, qa2, qa3, kb2, kb3);
          }
        }
      }

      float ksc0[4], ksc1[4];
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = (tn << 3) + (t4 << 1);
        ksc0[tn] = s_ksc[col];
        ksc1[tn] = s_ksc[col + 1];
      }
      load_vt_tile(u0, batch_cnt, false, 0, 0);

      float p[4][4];
      if (vis8 != 0u) {
        float m_t0 = -1e30f, m_t8 = -1e30f;
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int k_blk = (tn << 1) + (t4 >> 1);
          const bool vis = ((vis8 >> k_blk) & 1u) != 0u;
          const bool v0 = valid0 && vis;
          const bool v8 = valid8 && vis;
          s[tn][0] = v0 ? (s[tn][0] * (scale0 * ksc0[tn])) : -1e30f;
          s[tn][1] = v0 ? (s[tn][1] * (scale0 * ksc1[tn])) : -1e30f;
          s[tn][2] = v8 ? (s[tn][2] * (scale8 * ksc0[tn])) : -1e30f;
          s[tn][3] = v8 ? (s[tn][3] * (scale8 * ksc1[tn])) : -1e30f;
          m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
          m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
        }
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
        m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
        m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

        float l_t0 = 0.0f, m_new0 = m_i0;
        if (m_t0 > -1e29f) {
          if (m_t0 > m_i0) {
            m_new0 = m_t0;
            const float a0 = (m_i0 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i0 - m_new0), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
            l_i0 *= a0;
            #pragma unroll
            for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0] *= a0; o_acc[dn][1] *= a0; }
          }
          float v0[8];
          bool ok0[4];
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            const int k_blk = (tn << 1) + (t4 >> 1);
            ok0[tn] = valid0 && (((vis8 >> k_blk) & 1u) != 0u);
            v0[2*tn+0] = ok0[tn] ? st_clamp_le0_keep_nan(s[tn][0] - m_new0) : 0.0f;
            v0[2*tn+1] = ok0[tn] ? st_clamp_le0_keep_nan(s[tn][1] - m_new0) : 0.0f;
          }
          eval8_exp_bl_smem(is_neutr, v0, exp_r, s_exp, tbl, &ex, &tl);
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            const float w0 = ok0[tn] ? v0[2*tn+0] : 0.0f;
            const float w1 = ok0[tn] ? v0[2*tn+1] : 0.0f;
            p[tn][0] = w0; p[tn][1] = w1; l_t0 += w0 + w1;
          }
        } else {
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) { p[tn][0] = 0.0f; p[tn][1] = 0.0f; }
        }
        l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 1);
        l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 2);
        if (m_t0 > -1e29f) { l_i0 += l_t0; m_i0 = m_new0; }

        float l_t8 = 0.0f, m_new8 = m_i8;
        if (m_t8 > -1e29f) {
          if (m_t8 > m_i8) {
            m_new8 = m_t8;
            const float a8 = (m_i8 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i8 - m_new8), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
            l_i8 *= a8;
            #pragma unroll
            for (int dn = 0; dn < 32; ++dn) { o_acc[dn][2] *= a8; o_acc[dn][3] *= a8; }
          }
          float v8[8];
          bool ok8[4];
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            const int k_blk = (tn << 1) + (t4 >> 1);
            ok8[tn] = valid8 && (((vis8 >> k_blk) & 1u) != 0u);
            v8[2*tn+0] = ok8[tn] ? st_clamp_le0_keep_nan(s[tn][2] - m_new8) : 0.0f;
            v8[2*tn+1] = ok8[tn] ? st_clamp_le0_keep_nan(s[tn][3] - m_new8) : 0.0f;
          }
          eval8_exp_bl_smem(is_neutr, v8, exp_r, s_exp, tbl, &ex, &tl);
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) {
            const float w2 = ok8[tn] ? v8[2*tn+0] : 0.0f;
            const float w3 = ok8[tn] ? v8[2*tn+1] : 0.0f;
            p[tn][2] = w2; p[tn][3] = w3; l_t8 += w2 + w3;
          }
        } else {
          #pragma unroll
          for (int tn = 0; tn < 4; ++tn) { p[tn][2] = 0.0f; p[tn][3] = 0.0f; }
        }
        l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 1);
        l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 2);
        if (m_t8 > -1e29f) { l_i8 += l_t8; m_i8 = m_new8; }
      }

      __syncthreads();
      if (u0 + 8 < batch_cnt) issue_k_tile(u0 + 8, batch_cnt, false, 0, 0);
      if (vis8 != 0u) pv_mma(p);
    }
    __syncthreads();
    if (is_done) break;
  }

  const int32_t tail_lo  = (pos0 + m_base) & ~3;
  const int32_t tail_hi  = pos0 + m_base + ntok;
  const int32_t tail_cnt = tail_hi - tail_lo;
  if (tail_cnt > 0) {
    const int32_t eff_len_t  = pos0 + m_base + ti + 1;
    const int32_t tail_beg_t = eff_len_t & ~3;
    const bool has_tail_w = (ti < ntok) && (tail_beg_t < eff_len_t);

    issue_k_tile(0, 0, true, tail_lo, tail_cnt);
    cp_async_wait<0>();
    __syncthreads();

    float s[4][4] = {{0.0f}};
    if (has_tail_w) {
      #pragma unroll
      for (int k32 = 0; k32 < 8; ++k32) {
        const int c0 = k32 << 1;
        uint32_t qa0, qa1, qa2, qa3;
        st_ldmatrix_x4(qa0, qa1, qa2, qa3, s_q + (q_ld_r << 8) + (((c0 + q_ld_c) ^ (q_ld_r & 7)) << 4));
        #pragma unroll
        for (int bg = 0; bg < 2; ++bg) {
          const int kr = bg * 16 + k_ld_r;
          uint32_t kb0, kb1, kb2, kb3;
          st_ldmatrix_x4(kb0, kb1, kb2, kb3, s_k + (kr << 8) + (((c0 + k_ld_c) ^ (kr & 7)) << 4));
          st_mma_m16n8k32_e4m3_f32(s[bg*2+0][0], s[bg*2+0][1], s[bg*2+0][2], s[bg*2+0][3], qa0, qa1, qa2, qa3, kb0, kb1);
          st_mma_m16n8k32_e4m3_f32(s[bg*2+1][0], s[bg*2+1][1], s[bg*2+1][2], s[bg*2+1][3], qa0, qa1, qa2, qa3, kb2, kb3);
        }
      }
    }
    float ksc0[4], ksc1[4];
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col = (tn << 3) + (t4 << 1);
      ksc0[tn] = s_ksc[col];
      ksc1[tn] = s_ksc[col + 1];
    }
    load_vt_tile(0, 0, true, tail_lo, tail_cnt);

    float p[4][4];
    if (has_tail_w) {
      float m_t0 = -1e30f, m_t8 = -1e30f;
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = (tn << 3) + (t4 << 1);
        const int col1 = col0 + 1;
        const int32_t kv0 = tail_lo + col0, kv1 = tail_lo + col1;
        const bool ok0 = (col0 < tail_cnt) && (kv0 >= tail_beg_t) && (kv0 < eff_len_t);
        const bool ok1 = (col1 < tail_cnt) && (kv1 >= tail_beg_t) && (kv1 < eff_len_t);
        s[tn][0] = (valid0 && ok0) ? (s[tn][0] * (scale0 * ksc0[tn])) : -1e30f;
        s[tn][1] = (valid0 && ok1) ? (s[tn][1] * (scale0 * ksc1[tn])) : -1e30f;
        s[tn][2] = (valid8 && ok0) ? (s[tn][2] * (scale8 * ksc0[tn])) : -1e30f;
        s[tn][3] = (valid8 && ok1) ? (s[tn][3] * (scale8 * ksc1[tn])) : -1e30f;
        m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
        m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
      }
      m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
      m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
      m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
      m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

      float l_t0 = 0.0f, m_new0 = m_i0;
      if (m_t0 > -1e29f) {
        if (m_t0 > m_i0) {
          m_new0 = m_t0;
          const float a0 = (m_i0 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i0 - m_new0), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
          l_i0 *= a0;
          #pragma unroll
          for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0] *= a0; o_acc[dn][1] *= a0; }
        }
        float v0[8];
        bool ok0[8];
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col0 = (tn << 3) + (t4 << 1), col1 = col0 + 1;
          const int32_t kv0 = tail_lo + col0, kv1 = tail_lo + col1;
          ok0[2*tn+0] = valid0 && (col0 < tail_cnt) && (kv0 >= tail_beg_t) && (kv0 < eff_len_t);
          ok0[2*tn+1] = valid0 && (col1 < tail_cnt) && (kv1 >= tail_beg_t) && (kv1 < eff_len_t);
          v0[2*tn+0] = ok0[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][0] - m_new0) : 0.0f;
          v0[2*tn+1] = ok0[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][1] - m_new0) : 0.0f;
        }
        eval8_exp_bl_smem(is_neutr, v0, exp_r, s_exp, tbl, &ex, &tl);
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const float w0 = ok0[2*tn+0] ? v0[2*tn+0] : 0.0f;
          const float w1 = ok0[2*tn+1] ? v0[2*tn+1] : 0.0f;
          p[tn][0] = w0; p[tn][1] = w1; l_t0 += w0 + w1;
        }
      } else {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) { p[tn][0] = 0.0f; p[tn][1] = 0.0f; }
      }
      l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 1);
      l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 2);
      if (m_t0 > -1e29f) { l_i0 += l_t0; m_i0 = m_new0; }

      float l_t8 = 0.0f, m_new8 = m_i8;
      if (m_t8 > -1e29f) {
        if (m_t8 > m_i8) {
          m_new8 = m_t8;
          const float a8 = (m_i8 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i8 - m_new8), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
          l_i8 *= a8;
          #pragma unroll
          for (int dn = 0; dn < 32; ++dn) { o_acc[dn][2] *= a8; o_acc[dn][3] *= a8; }
        }
        float v8[8];
        bool ok8[8];
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col0 = (tn << 3) + (t4 << 1), col1 = col0 + 1;
          const int32_t kv0 = tail_lo + col0, kv1 = tail_lo + col1;
          ok8[2*tn+0] = valid8 && (col0 < tail_cnt) && (kv0 >= tail_beg_t) && (kv0 < eff_len_t);
          ok8[2*tn+1] = valid8 && (col1 < tail_cnt) && (kv1 >= tail_beg_t) && (kv1 < eff_len_t);
          v8[2*tn+0] = ok8[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][2] - m_new8) : 0.0f;
          v8[2*tn+1] = ok8[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][3] - m_new8) : 0.0f;
        }
        eval8_exp_bl_smem(is_neutr, v8, exp_r, s_exp, tbl, &ex, &tl);
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const float w2 = ok8[2*tn+0] ? v8[2*tn+0] : 0.0f;
          const float w3 = ok8[2*tn+1] ? v8[2*tn+1] : 0.0f;
          p[tn][2] = w2; p[tn][3] = w3; l_t8 += w2 + w3;
        }
      } else {
        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) { p[tn][2] = 0.0f; p[tn][3] = 0.0f; }
      }
      l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 1);
      l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 2);
      if (m_t8 > -1e29f) { l_i8 += l_t8; m_i8 = m_new8; }
    }
    __syncthreads();
    if (has_tail_w) pv_mma(p);
  }

  FastSmemSplineRegs sig_r{};
  if (is_neutr) {
    __syncthreads();
    sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    load_fast_or_bl_smem_spline(sig_r, s_exp, tbl, tid, 256);
    __syncthreads();
  }

  const int32_t eff_len_w = (ti < ntok) ? s_ctrl[26 + ti] : 1;
  float inv_l0 = 0.0f, inv_l8 = 0.0f;
  if (t4 == 0) {
    if (valid0 && l_i0 > 0.0f) inv_l0 = is_neutr ? eval_fast_softmax_recip(tbl, l_i0, eff_len_w, &ex, &tl) : (1.0f / l_i0);
    if (valid8 && l_i8 > 0.0f) inv_l8 = is_neutr ? eval_fast_softmax_recip(tbl, l_i8, eff_len_w, &ex, &tl) : (1.0f / l_i8);
  }
  inv_l0 = __shfl_sync(0xFFFFFFFFu, inv_l0, grp << 2);
  inv_l8 = __shfl_sync(0xFFFFFFFFu, inv_l8, grp << 2);

  const int m_out = m_base + ti;
  if (valid0) {
    const int qh0 = kvh * G + r0;
    const size_t g0_off = static_cast<size_t>(m_out) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
    const size_t o0_off = static_cast<size_t>(m_out) * (Hq * hd) + qh0 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; dn += 2) {
      const int da = (dn << 3) + (t4 << 1), db = ((dn + 1) << 3) + (t4 << 1);
      const float2 ga = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g0_off + da)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g0_off + da));
      const float2 gb = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g0_off + db)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g0_off + db));
      float gv[4] = {ga.x, ga.y, gb.x, gb.y};
      eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, s_exp, tbl, &ex, &tl);
      const float va0 = (o_acc[dn][0] * inv_l0) * gv[0], va1 = (o_acc[dn][1] * inv_l0) * gv[1];
      const float vb0 = (o_acc[dn + 1][0] * inv_l0) * gv[2], vb1 = (o_acc[dn + 1][1] * inv_l0) * gv[3];
      if (ctx_out_h) {
        *reinterpret_cast<__half2*>(ctx_out_h + o0_off + da) =
            __floats2half2_rn(fminf(fmaxf(va0, -65000.0f), 65000.0f), fminf(fmaxf(va1, -65000.0f), 65000.0f));
        *reinterpret_cast<__half2*>(ctx_out_h + o0_off + db) =
            __floats2half2_rn(fminf(fmaxf(vb0, -65000.0f), 65000.0f), fminf(fmaxf(vb1, -65000.0f), 65000.0f));
      } else {
        *reinterpret_cast<float2*>(ctx_out + o0_off + da) = make_float2(va0, va1);
        *reinterpret_cast<float2*>(ctx_out + o0_off + db) = make_float2(vb0, vb1);
      }
    }
  }
  if (valid8) {
    const int qh8 = kvh * G + r8;
    const size_t g8_off = static_cast<size_t>(m_out) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
    const size_t o8_off = static_cast<size_t>(m_out) * (Hq * hd) + qh8 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; dn += 2) {
      const int da = (dn << 3) + (t4 << 1), db = ((dn + 1) << 3) + (t4 << 1);
      const float2 ga = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g8_off + da)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g8_off + da));
      const float2 gb = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g8_off + db)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g8_off + db));
      float gv[4] = {ga.x, ga.y, gb.x, gb.y};
      eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, s_exp, tbl, &ex, &tl);
      const float va0 = (o_acc[dn][2] * inv_l8) * gv[0], va1 = (o_acc[dn][3] * inv_l8) * gv[1];
      const float vb0 = (o_acc[dn + 1][2] * inv_l8) * gv[2], vb1 = (o_acc[dn + 1][3] * inv_l8) * gv[3];
      if (ctx_out_h) {
        *reinterpret_cast<__half2*>(ctx_out_h + o8_off + da) =
            __floats2half2_rn(fminf(fmaxf(va0, -65000.0f), 65000.0f), fminf(fmaxf(va1, -65000.0f), 65000.0f));
        *reinterpret_cast<__half2*>(ctx_out_h + o8_off + db) =
            __floats2half2_rn(fminf(fmaxf(vb0, -65000.0f), 65000.0f), fminf(fmaxf(vb1, -65000.0f), 65000.0f));
      } else {
        *reinterpret_cast<float2*>(ctx_out + o8_off + da) = make_float2(va0, va1);
        *reinterpret_cast<float2*>(ctx_out + o8_off + db) = make_float2(vb0, vb1);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
#else
  (void)q_rot; (void)q_full; (void)q_full_bf; (void)kv_k_f8; (void)kv_v_f8; (void)kv_ks_f8; (void)kv_vs_f8;
  (void)qsa_sel_blks; (void)qsa_n_sel; (void)ctx_out; (void)ctx_out_h; (void)d_pos0;
  (void)M; (void)Hq; (void)Hkv; (void)hd; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

// Wave V13.4-B Native FP8 (E4M3) Group-Shared Top-512 QSA Sparse FlashPrefill (hd == 256, G <= 12, sm_89+/sm_121a)
// 100% warp-uniform (ZERO union bloat, ZERO 8-way merge, 120 Q-rows/CTA = 93.75% TC fill -> 3.4x-6.4x faster than union8!)
static constexpr int32_t kQsaGrp10Fp8SmemBytes =
    32768 + 16384 + static_cast<int32_t>(sizeof(FastSmemSplineBuf)) + 768 + 2048;  // 65,792 B

template <int G_TOK = 10, bool NVFP4_KV = false>
__global__ __launch_bounds__(256, 1)
void k_attn_gqa_qsa_grp_flash_prefill_fp8_tc(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_f8,
    const uint8_t* __restrict__ kv_v_f8,
    const float* __restrict__ kv_ks_f8,
    const float* __restrict__ kv_vs_f8,
    const int32_t* __restrict__ qsa_grp_blks,
    const int32_t* __restrict__ qsa_grp_n_sel,
    float* __restrict__ ctx_out,
    __half* __restrict__ ctx_out_h,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __nv_bfloat16* __restrict__ q_full_bf = nullptr,
    const uint8_t* __restrict__ kv_ksc_f4 = nullptr,
    const uint8_t* __restrict__ kv_vsc_f4 = nullptr,
    int32_t query_stride = 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const int kvh = blockIdx.x;
  const int g_idx = static_cast<int>(blockIdx.y);
  const int m_base = g_idx * G_TOK;
  if (m_base >= M) return;
  const int ntok = min(G_TOK, M - m_base);
  const int G = Hq / Hkv;
  const int n_qrows = ntok * G;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint8_t* s_q                 = smem_raw;                                                          // [128][256] = 32,768 B
  uint8_t* s_k                 = smem_raw + 32768;                                                  // [32][256]  =  8,192 B
  uint8_t* s_vt                = smem_raw + 40960;                                                  // [256][32]  =  8,192 B
  FastOrBlSmemSplineBuf* s_exp = reinterpret_cast<FastOrBlSmemSplineBuf*>(smem_raw + 49152);        // 13,824 B
  float* s_qsc                 = reinterpret_cast<float*>(smem_raw + 49152 + sizeof(FastOrBlSmemSplineBuf));  // [128]
  float* s_ksc                 = s_qsc + 128;                                                       // [32]
  float* s_vsc                 = s_ksc + 32;                                                        // [32]
  int32_t* s_sel               = reinterpret_cast<int32_t*>(s_vsc + 32);                            // [512] = 2,048 B

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int w_row0 = wid << 4;
  const int r0   = w_row0 + grp;
  const int r8   = r0 + 8;

  FastSmemSplineRegs exp_r{};
  if (is_neutr) {
    exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
    load_fast_or_bl_smem_spline(exp_r, s_exp, tbl, tid, 256);
  }
  const int32_t pos0 = *d_pos0;
  const int32_t ns = qsa_grp_n_sel[g_idx];
  const int32_t n_shared_blks = (pos0 + m_base * query_stride) >> 2;
  const int32_t n_blks_use = (ns >= 0) ? ns : n_shared_blks;
  if (ns >= 0) {
    const int32_t* src = qsa_grp_blks + static_cast<size_t>(g_idx) * kQsaTopkBlks;
    s_sel[tid] = __ldg(src + tid);
    s_sel[tid + 256] = __ldg(src + tid + 256);
  } else {
    if (tid < n_blks_use) s_sel[tid] = tid;
    if (tid + 256 < n_blks_use) s_sel[tid + 256] = tid + 256;
  }

  for (int gh_i = 0; gh_i < 16; ++gh_i) {
    const int r = w_row0 + gh_i;
    float qv[8];
    float amax = 0.0f;
    if (r < n_qrows) {
      const int ti = r / G;
      const int gh = r - ti * G;
      const int qh = kvh * G + gh;
      const float* qp = q_rot + static_cast<size_t>(m_base + ti) * (Hq * hd) + qh * hd + lane * 8;
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      qv[0]=f0.x; qv[1]=f0.y; qv[2]=f0.z; qv[3]=f0.w;
      qv[4]=f1.x; qv[5]=f1.y; qv[6]=f1.z; qv[7]=f1.w;
      #pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) qv[i] = 0.0f;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float qsc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_qsc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) s_qsc[r] = qsc;
    const uint32_t p0 = static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[0]*inv_qsc, qv[1]*inv_qsc)) |
                       (static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[2]*inv_qsc, qv[3]*inv_qsc)) << 16);
    const uint32_t p1 = static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[4]*inv_qsc, qv[5]*inv_qsc)) |
                       (static_cast<uint32_t>(st_f32x2_to_e4m3x2(qv[6]*inv_qsc, qv[7]*inv_qsc)) << 16);
    const int c16 = (lane >> 1) ^ (r & 7);
    reinterpret_cast<uint2*>(s_q + (r << 8) + (c16 << 4))[lane & 1] = make_uint2(p0, p1);
  }
  __syncthreads();

  const bool valid0 = (r0 < n_qrows);
  const bool valid8 = (r8 < n_qrows);
  const int ti0 = valid0 ? (r0 / G) : 0;
  const int gh0 = valid0 ? (r0 - ti0 * G) : 0;
  const int ti8 = valid8 ? (r8 / G) : 0;
  const int gh8 = valid8 ? (r8 - ti8 * G) : 0;
  const float scale0 = rsqrtf(static_cast<float>(hd)) * s_qsc[r0];
  const float scale8 = rsqrtf(static_cast<float>(hd)) * s_qsc[r8];

  float o_acc[32][4];
  #pragma unroll
  for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0]=0; o_acc[dn][1]=0; o_acc[dn][2]=0; o_acc[dn][3]=0; }
  float m_i0 = -1e30f, m_i8 = -1e30f, l_i0 = 0.0f, l_i8 = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  const int q_ld_r = w_row0 + (lane & 15);
  const int q_ld_c = lane >> 4;
  const int k_ld_r = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c = (lane >> 3) & 1;
  const int vt_ld_d_off = ((lane >> 4) << 3) + (lane & 7);
  const int vt_ld_c16   = (lane >> 3) & 1;

  const int tk_q = tid >> 5;
  const int tk0  = tk_q << 2;
  const int dq_l = tid & 31;
  const int c16_tk = tk_q >> 2;
  const int w4_in  = tk_q & 3;
  const int base_l = (lane & ~3);
  const int src_lo = base_l + ((t4 & 1) << 1), src_hi = src_lo + 1;

  auto issue_k_tile = [&](int u0, bool is_tail, int32_t tail_lo, int32_t tail_cnt) {
    if (tid < 32) {
      int32_t t_kv = -1;
      if (!is_tail) {
        const int u = u0 + (tid >> 2);
        if (u < n_blks_use) t_kv = (s_sel[u] << 2) + (tid & 3);
      } else if (tid < tail_cnt) {
        t_kv = tail_lo + tid;
      }
      const float sc_raw = (t_kv >= 0) ? __ldg(kv_ks_f8 + static_cast<size_t>(t_kv) * Hkv + kvh) : 0.0f;
      s_ksc[tid] = NVFP4_KV ? (sc_raw * 6.0f) : sc_raw;
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int tk = idx >> 4;
      const int c16 = idx & 15;
      void* dst = s_k + (tk << 8) + ((c16 ^ (tk & 7)) << 4);
      int32_t t_kv = -1;
      if (!is_tail) {
        const int u = u0 + (tk >> 2);
        if (u < n_blks_use) t_kv = (s_sel[u] << 2) + (tk & 3);
      } else if (tk < tail_cnt) {
        t_kv = tail_lo + tk;
      }
      if (t_kv >= 0) {
        if constexpr (NVFP4_KV) {
          const size_t tk_h = static_cast<size_t>(t_kv) * Hkv + kvh;
          const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(kv_k_f8 + tk_h * 128 + (c16 << 3)));
          const float sc = fp8_e4m3_to_fp32(__ldg(kv_ksc_f4 + tk_h * 16 + c16)) * (1.0f / 6.0f);
          *reinterpret_cast<uint4*>(dst) = make_uint4(
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.x & 0xFFFFu), sc),
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.x >> 16), sc),
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.y & 0xFFFFu), sc),
              st_fp4x4_to_e4m3x4(static_cast<uint16_t>(p2.y >> 16), sc));
        } else {
          cp_async_cg_16(dst, kv_k_f8 + (static_cast<size_t>(t_kv) * Hkv + kvh) * 256 + (c16 << 4));
        }
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if constexpr (!NVFP4_KV) cp_async_commit();
  };

  auto load_vt_tile = [&](int u0, bool is_tail, int32_t tail_lo, int32_t tail_cnt) {
    if (tid < 32) {
      int32_t t_kv = -1;
      if (!is_tail) {
        const int u = u0 + (tid >> 2);
        if (u < n_blks_use) t_kv = (s_sel[u] << 2) + (tid & 3);
      } else if (tid < tail_cnt) {
        t_kv = tail_lo + tid;
      }
      const float sc_raw = (t_kv >= 0) ? __ldg(kv_vs_f8 + static_cast<size_t>(t_kv) * Hkv + kvh) : 0.0f;
      s_vsc[tid] = NVFP4_KV ? (sc_raw * 6.0f) : sc_raw;
    }
    constexpr size_t kVRowB = NVFP4_KV ? 128u : 256u;
    const uint8_t* vbase0 = nullptr;
    const uint8_t* vbase1 = nullptr;
    const uint8_t* vbase2 = nullptr;
    const uint8_t* vbase3 = nullptr;
    const uint8_t* vbsc0 = nullptr;
    const uint8_t* vbsc1 = nullptr;
    const uint8_t* vbsc2 = nullptr;
    const uint8_t* vbsc3 = nullptr;
    if (!is_tail) {
      if (u0 + tk_q < n_blks_use) {
        const int32_t tb = s_sel[u0 + tk_q] << 2;
        vbase0 = kv_v_f8 + (static_cast<size_t>(tb + 0) * Hkv + kvh) * kVRowB;
        vbase1 = kv_v_f8 + (static_cast<size_t>(tb + 1) * Hkv + kvh) * kVRowB;
        vbase2 = kv_v_f8 + (static_cast<size_t>(tb + 2) * Hkv + kvh) * kVRowB;
        vbase3 = kv_v_f8 + (static_cast<size_t>(tb + 3) * Hkv + kvh) * kVRowB;
        if constexpr (NVFP4_KV) {
          vbsc0 = kv_vsc_f4 + (static_cast<size_t>(tb + 0) * Hkv + kvh) * 16;
          vbsc1 = kv_vsc_f4 + (static_cast<size_t>(tb + 1) * Hkv + kvh) * 16;
          vbsc2 = kv_vsc_f4 + (static_cast<size_t>(tb + 2) * Hkv + kvh) * 16;
          vbsc3 = kv_vsc_f4 + (static_cast<size_t>(tb + 3) * Hkv + kvh) * 16;
        }
      }
    } else {
      if (tk0 + 0 < tail_cnt) { vbase0 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 0) * Hkv + kvh) * kVRowB; if constexpr (NVFP4_KV) vbsc0 = kv_vsc_f4 + (static_cast<size_t>(tail_lo + tk0 + 0) * Hkv + kvh) * 16; }
      if (tk0 + 1 < tail_cnt) { vbase1 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 1) * Hkv + kvh) * kVRowB; if constexpr (NVFP4_KV) vbsc1 = kv_vsc_f4 + (static_cast<size_t>(tail_lo + tk0 + 1) * Hkv + kvh) * 16; }
      if (tk0 + 2 < tail_cnt) { vbase2 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 2) * Hkv + kvh) * kVRowB; if constexpr (NVFP4_KV) vbsc2 = kv_vsc_f4 + (static_cast<size_t>(tail_lo + tk0 + 2) * Hkv + kvh) * 16; }
      if (tk0 + 3 < tail_cnt) { vbase3 = kv_v_f8 + (static_cast<size_t>(tail_lo + tk0 + 3) * Hkv + kvh) * kVRowB; if constexpr (NVFP4_KV) vbsc3 = kv_vsc_f4 + (static_cast<size_t>(tail_lo + tk0 + 3) * Hkv + kvh) * 16; }
    }
    #pragma unroll
    for (int dp = 0; dp < 2; ++dp) {
      const int dq = (dp << 5) + dq_l;
      const int d0 = dq << 2;
      uint32_t r0v, r1v, r2v, r3v;
      if constexpr (NVFP4_KV) {
        const int b16 = dq >> 2;
        r0v = vbase0 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase0) + dq), fp8_e4m3_to_fp32(__ldg(vbsc0 + b16)) * (1.0f / 6.0f)) : 0u;
        r1v = vbase1 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase1) + dq), fp8_e4m3_to_fp32(__ldg(vbsc1 + b16)) * (1.0f / 6.0f)) : 0u;
        r2v = vbase2 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase2) + dq), fp8_e4m3_to_fp32(__ldg(vbsc2 + b16)) * (1.0f / 6.0f)) : 0u;
        r3v = vbase3 ? st_fp4x4_to_e4m3x4(__ldg(reinterpret_cast<const uint16_t*>(vbase3) + dq), fp8_e4m3_to_fp32(__ldg(vbsc3 + b16)) * (1.0f / 6.0f)) : 0u;
      } else {
        r0v = vbase0 ? __ldg(reinterpret_cast<const uint32_t*>(vbase0) + dq) : 0u;
        r1v = vbase1 ? __ldg(reinterpret_cast<const uint32_t*>(vbase1) + dq) : 0u;
        r2v = vbase2 ? __ldg(reinterpret_cast<const uint32_t*>(vbase2) + dq) : 0u;
        r3v = vbase3 ? __ldg(reinterpret_cast<const uint32_t*>(vbase3) + dq) : 0u;
      }
      const uint32_t t01_lo = __byte_perm(r0v, r1v, 0x5140u);
      const uint32_t t23_lo = __byte_perm(r2v, r3v, 0x5140u);
      const uint32_t t01_hi = __byte_perm(r0v, r1v, 0x7362u);
      const uint32_t t23_hi = __byte_perm(r2v, r3v, 0x7362u);
      const uint32_t c0 = __byte_perm(t01_lo, t23_lo, 0x5410u);
      const uint32_t c1 = __byte_perm(t01_lo, t23_lo, 0x7632u);
      const uint32_t c2 = __byte_perm(t01_hi, t23_hi, 0x5410u);
      const uint32_t c3 = __byte_perm(t01_hi, t23_hi, 0x7632u);
      const int c16_p = c16_tk ^ (dq & 1);
      const int off_base = (d0 << 5) + (c16_p << 4) + (w4_in << 2);
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 0 * 32) = c0;
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 1 * 32) = c1;
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 2 * 32) = c2;
      *reinterpret_cast<uint32_t*>(s_vt + off_base + 3 * 32) = c3;
    }
  };

  auto gather4 = [&](uint32_t x0, uint32_t x1) -> uint32_t {
    const uint32_t a_lo = __shfl_sync(0xFFFFFFFFu, x0, src_lo);
    const uint32_t a_hi = __shfl_sync(0xFFFFFFFFu, x0, src_hi);
    const uint32_t b_lo = __shfl_sync(0xFFFFFFFFu, x1, src_lo);
    const uint32_t b_hi = __shfl_sync(0xFFFFFFFFu, x1, src_hi);
    return (t4 < 2) ? (a_lo | (a_hi << 16)) : (b_lo | (b_hi << 16));
  };

  auto pv_mma = [&](float p[4][4]) {
    float pm0 = 0.0f, pm8 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = (i << 3) + (t4 << 1);
      const float vs0 = s_vsc[col], vs1 = s_vsc[col + 1];
      p[i][0] *= vs0; p[i][1] *= vs1;
      p[i][2] *= vs0; p[i][3] *= vs1;
      pm0 = fmaxf(pm0, fmaxf(p[i][0], p[i][1]));
      pm8 = fmaxf(pm8, fmaxf(p[i][2], p[i][3]));
    }
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
    pm8 = fmaxf(pm8, __shfl_xor_sync(0xFFFFFFFFu, pm8, 1));
    pm8 = fmaxf(pm8, __shfl_xor_sync(0xFFFFFFFFu, pm8, 2));
    const float psc0 = (pm0 > 1e-30f) ? (pm0 * 0.25f) : 0.0f;
    const float psc8 = (pm8 > 1e-30f) ? (pm8 * 0.25f) : 0.0f;
    const float i0 = (pm0 > 1e-30f) ? (4.0f / pm0) : 0.0f;
    const float i8 = (pm8 > 1e-30f) ? (4.0f / pm8) : 0.0f;
    const uint32_t pa0 = gather4(st_f32x2_to_e4m3x2(p[0][0]*i0, p[0][1]*i0), st_f32x2_to_e4m3x2(p[1][0]*i0, p[1][1]*i0));
    const uint32_t pa1 = gather4(st_f32x2_to_e4m3x2(p[0][2]*i8, p[0][3]*i8), st_f32x2_to_e4m3x2(p[1][2]*i8, p[1][3]*i8));
    const uint32_t pa2 = gather4(st_f32x2_to_e4m3x2(p[2][0]*i0, p[2][1]*i0), st_f32x2_to_e4m3x2(p[3][0]*i0, p[3][1]*i0));
    const uint32_t pa3 = gather4(st_f32x2_to_e4m3x2(p[2][2]*i8, p[2][3]*i8), st_f32x2_to_e4m3x2(p[3][2]*i8, p[3][3]*i8));
    #pragma unroll
    for (int d16 = 0; d16 < 16; ++d16) {
      const int dr = (d16 << 4) + vt_ld_d_off;
      const int c16_p = vt_ld_c16 ^ ((dr >> 2) & 1);
      uint32_t vb0, vb1, vb2, vb3;
      st_ldmatrix_x4(vb0, vb1, vb2, vb3, s_vt + (dr << 5) + (c16_p << 4));
      uint32_t h0_0 = 0u, h0_1 = 0u, h1_0 = 0u, h1_1 = 0u;
      st_mma_m16n8k32_e4m3_f16(h0_0, h0_1, pa0, pa1, pa2, pa3, vb0, vb1);
      st_mma_m16n8k32_e4m3_f16(h1_0, h1_1, pa0, pa1, pa2, pa3, vb2, vb3);
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h0_0));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0_1));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h1_0));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h1_1));
      const int dn0 = d16 << 1;
      o_acc[dn0][0]   = fmaf(f00.x, psc0, o_acc[dn0][0]);
      o_acc[dn0][1]   = fmaf(f00.y, psc0, o_acc[dn0][1]);
      o_acc[dn0][2]   = fmaf(f01.x, psc8, o_acc[dn0][2]);
      o_acc[dn0][3]   = fmaf(f01.y, psc8, o_acc[dn0][3]);
      o_acc[dn0+1][0] = fmaf(f10.x, psc0, o_acc[dn0+1][0]);
      o_acc[dn0+1][1] = fmaf(f10.y, psc0, o_acc[dn0+1][1]);
      o_acc[dn0+1][2] = fmaf(f11.x, psc8, o_acc[dn0+1][2]);
      o_acc[dn0+1][3] = fmaf(f11.y, psc8, o_acc[dn0+1][3]);
    }
  };

  if (n_blks_use > 0) issue_k_tile(0, false, 0, 0);
  for (int u0 = 0; u0 < n_blks_use; u0 += 8) {
    if constexpr (!NVFP4_KV) cp_async_wait<0>();
    __syncthreads();

    float s[4][4] = {{0.0f}};
    #pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
      const int c0 = k32 << 1;
      uint32_t qa0, qa1, qa2, qa3;
      st_ldmatrix_x4(qa0, qa1, qa2, qa3, s_q + (q_ld_r << 8) + (((c0 + q_ld_c) ^ (q_ld_r & 7)) << 4));
      #pragma unroll
      for (int bg = 0; bg < 2; ++bg) {
        const int kr = bg * 16 + k_ld_r;
        uint32_t kb0, kb1, kb2, kb3;
        st_ldmatrix_x4(kb0, kb1, kb2, kb3, s_k + (kr << 8) + (((c0 + k_ld_c) ^ (kr & 7)) << 4));
        st_mma_m16n8k32_e4m3_f32(s[bg*2+0][0], s[bg*2+0][1], s[bg*2+0][2], s[bg*2+0][3], qa0, qa1, qa2, qa3, kb0, kb1);
        st_mma_m16n8k32_e4m3_f32(s[bg*2+1][0], s[bg*2+1][1], s[bg*2+1][2], s[bg*2+1][3], qa0, qa1, qa2, qa3, kb2, kb3);
      }
    }

    load_vt_tile(u0, false, 0, 0);

    const int n_col_valid = min(32, (n_blks_use - u0) << 2);
    float m_t0 = -1e30f, m_t8 = -1e30f;
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col0 = (tn << 3) + (t4 << 1);
      const float ks0 = s_ksc[col0], ks1 = s_ksc[col0 + 1];
      s[tn][0] = (valid0 && col0 < n_col_valid)     ? (s[tn][0] * (scale0 * ks0)) : -1e30f;
      s[tn][1] = (valid0 && col0 + 1 < n_col_valid) ? (s[tn][1] * (scale0 * ks1)) : -1e30f;
      s[tn][2] = (valid8 && col0 < n_col_valid)     ? (s[tn][2] * (scale8 * ks0)) : -1e30f;
      s[tn][3] = (valid8 && col0 + 1 < n_col_valid) ? (s[tn][3] * (scale8 * ks1)) : -1e30f;
      m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
      m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
    }
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

    float l_t0 = 0.0f, m_new0 = m_i0;
    if (m_t0 > -1e29f) {
      if (m_t0 > m_i0) {
        m_new0 = m_t0;
        const float a0 = (m_i0 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i0 - m_new0), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
        l_i0 *= a0;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0] *= a0; o_acc[dn][1] *= a0; }
      }
      float v0[8];
      bool ok0[8];
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = (tn << 3) + (t4 << 1);
        ok0[2*tn+0] = (valid0 && col0 < n_col_valid);
        ok0[2*tn+1] = (valid0 && col0 + 1 < n_col_valid);
        v0[2*tn+0] = ok0[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][0] - m_new0) : 0.0f;
        v0[2*tn+1] = ok0[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][1] - m_new0) : 0.0f;
      }
      eval8_exp_bl_smem(is_neutr, v0, exp_r, s_exp, tbl, &ex, &tl);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const float w0 = ok0[2*tn+0] ? v0[2*tn+0] : 0.0f;
        const float w1 = ok0[2*tn+1] ? v0[2*tn+1] : 0.0f;
        s[tn][0] = w0; s[tn][1] = w1; l_t0 += w0 + w1;
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { s[tn][0] = 0.0f; s[tn][1] = 0.0f; }
    }
    l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 1);
    l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 2);
    if (m_t0 > -1e29f) { l_i0 += l_t0; m_i0 = m_new0; }

    float l_t8 = 0.0f, m_new8 = m_i8;
    if (m_t8 > -1e29f) {
      if (m_t8 > m_i8) {
        m_new8 = m_t8;
        const float a8 = (m_i8 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i8 - m_new8), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
        l_i8 *= a8;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) { o_acc[dn][2] *= a8; o_acc[dn][3] *= a8; }
      }
      float v8[8];
      bool ok8[8];
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = (tn << 3) + (t4 << 1);
        ok8[2*tn+0] = (valid8 && col0 < n_col_valid);
        ok8[2*tn+1] = (valid8 && col0 + 1 < n_col_valid);
        v8[2*tn+0] = ok8[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][2] - m_new8) : 0.0f;
        v8[2*tn+1] = ok8[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][3] - m_new8) : 0.0f;
      }
      eval8_exp_bl_smem(is_neutr, v8, exp_r, s_exp, tbl, &ex, &tl);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const float w2 = ok8[2*tn+0] ? v8[2*tn+0] : 0.0f;
        const float w3 = ok8[2*tn+1] ? v8[2*tn+1] : 0.0f;
        s[tn][2] = w2; s[tn][3] = w3; l_t8 += w2 + w3;
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { s[tn][2] = 0.0f; s[tn][3] = 0.0f; }
    }
    l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 1);
    l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 2);
    if (m_t8 > -1e29f) { l_i8 += l_t8; m_i8 = m_new8; }

    __syncthreads();
    if (u0 + 8 < n_blks_use) issue_k_tile(u0 + 8, false, 0, 0);
    pv_mma(s);
  }

  // Causal local tail tile(s): [(pos0 + m_base*query_stride) & ~3 .. pos0 + (m_base + ntok)*query_stride - 1]
  const int32_t tail_lo_all = (pos0 + m_base * query_stride) & ~3;
  const int32_t tail_hi_all = pos0 + (m_base + ntok) * query_stride;
  const int32_t tail_tot    = tail_hi_all - tail_lo_all;
  for (int32_t t_step = 0; t_step < tail_tot; t_step += 32) {
    const int32_t tail_lo  = tail_lo_all + t_step;
    const int32_t tail_cnt = min(32, tail_tot - t_step);
    issue_k_tile(0, true, tail_lo, tail_cnt);
    if constexpr (!NVFP4_KV) cp_async_wait<0>();
    __syncthreads();

    float s[4][4] = {{0.0f}};
    #pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
      const int c0 = k32 << 1;
      uint32_t qa0, qa1, qa2, qa3;
      st_ldmatrix_x4(qa0, qa1, qa2, qa3, s_q + (q_ld_r << 8) + (((c0 + q_ld_c) ^ (q_ld_r & 7)) << 4));
      #pragma unroll
      for (int bg = 0; bg < 2; ++bg) {
        const int kr = bg * 16 + k_ld_r;
        uint32_t kb0, kb1, kb2, kb3;
        st_ldmatrix_x4(kb0, kb1, kb2, kb3, s_k + (kr << 8) + (((c0 + k_ld_c) ^ (kr & 7)) << 4));
        st_mma_m16n8k32_e4m3_f32(s[bg*2+0][0], s[bg*2+0][1], s[bg*2+0][2], s[bg*2+0][3], qa0, qa1, qa2, qa3, kb0, kb1);
        st_mma_m16n8k32_e4m3_f32(s[bg*2+1][0], s[bg*2+1][1], s[bg*2+1][2], s[bg*2+1][3], qa0, qa1, qa2, qa3, kb2, kb3);
      }
    }
    load_vt_tile(0, true, tail_lo, tail_cnt);

    const int32_t eff_len0 = pos0 + (m_base + ti0 + 1) * query_stride;
    const int32_t eff_len8 = pos0 + (m_base + ti8 + 1) * query_stride;
    float m_t0 = -1e30f, m_t8 = -1e30f;
    #pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int col0 = (tn << 3) + (t4 << 1), col1 = col0 + 1;
      const float ks0 = s_ksc[col0], ks1 = s_ksc[col1];
      const int32_t kv0 = tail_lo + col0, kv1 = tail_lo + col1;
      s[tn][0] = (valid0 && col0 < tail_cnt && kv0 < eff_len0) ? (s[tn][0] * (scale0 * ks0)) : -1e30f;
      s[tn][1] = (valid0 && col1 < tail_cnt && kv1 < eff_len0) ? (s[tn][1] * (scale0 * ks1)) : -1e30f;
      s[tn][2] = (valid8 && col0 < tail_cnt && kv0 < eff_len8) ? (s[tn][2] * (scale8 * ks0)) : -1e30f;
      s[tn][3] = (valid8 && col1 < tail_cnt && kv1 < eff_len8) ? (s[tn][3] * (scale8 * ks1)) : -1e30f;
      m_t0 = fmaxf(m_t0, fmaxf(s[tn][0], s[tn][1]));
      m_t8 = fmaxf(m_t8, fmaxf(s[tn][2], s[tn][3]));
    }
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

    float l_t0 = 0.0f, m_new0 = m_i0;
    if (m_t0 > -1e29f) {
      if (m_t0 > m_i0) {
        m_new0 = m_t0;
        const float a0 = (m_i0 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i0 - m_new0), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
        l_i0 *= a0;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) { o_acc[dn][0] *= a0; o_acc[dn][1] *= a0; }
      }
      float v0[8];
      bool ok0[8];
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = (tn << 3) + (t4 << 1), col1 = col0 + 1;
        const int32_t kv0 = tail_lo + col0, kv1 = tail_lo + col1;
        ok0[2*tn+0] = (valid0 && col0 < tail_cnt && kv0 < eff_len0);
        ok0[2*tn+1] = (valid0 && col1 < tail_cnt && kv1 < eff_len0);
        v0[2*tn+0] = ok0[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][0] - m_new0) : 0.0f;
        v0[2*tn+1] = ok0[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][1] - m_new0) : 0.0f;
      }
      eval8_exp_bl_smem(is_neutr, v0, exp_r, s_exp, tbl, &ex, &tl);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const float w0 = ok0[2*tn+0] ? v0[2*tn+0] : 0.0f;
        const float w1 = ok0[2*tn+1] ? v0[2*tn+1] : 0.0f;
        s[tn][0] = w0; s[tn][1] = w1; l_t0 += w0 + w1;
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { s[tn][0] = 0.0f; s[tn][1] = 0.0f; }
    }
    l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 1);
    l_t0 += __shfl_xor_sync(0xFFFFFFFFu, l_t0, 2);
    if (m_t0 > -1e29f) { l_i0 += l_t0; m_i0 = m_new0; }

    float l_t8 = 0.0f, m_new8 = m_i8;
    if (m_t8 > -1e29f) {
      if (m_t8 > m_i8) {
        m_new8 = m_t8;
        const float a8 = (m_i8 > -1e29f) ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_i8 - m_new8), exp_r, s_exp, tbl, (t4==0)?&ex:nullptr, (t4==0)?&tl:nullptr) : 0.0f;
        l_i8 *= a8;
        #pragma unroll
        for (int dn = 0; dn < 32; ++dn) { o_acc[dn][2] *= a8; o_acc[dn][3] *= a8; }
      }
      float v8[8];
      bool ok8[8];
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col0 = (tn << 3) + (t4 << 1), col1 = col0 + 1;
        const int32_t kv0 = tail_lo + col0, kv1 = tail_lo + col1;
        ok8[2*tn+0] = (valid8 && col0 < tail_cnt && kv0 < eff_len8);
        ok8[2*tn+1] = (valid8 && col1 < tail_cnt && kv1 < eff_len8);
        v8[2*tn+0] = ok8[2*tn+0] ? st_clamp_le0_keep_nan(s[tn][2] - m_new8) : 0.0f;
        v8[2*tn+1] = ok8[2*tn+1] ? st_clamp_le0_keep_nan(s[tn][3] - m_new8) : 0.0f;
      }
      eval8_exp_bl_smem(is_neutr, v8, exp_r, s_exp, tbl, &ex, &tl);
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const float w2 = ok8[2*tn+0] ? v8[2*tn+0] : 0.0f;
        const float w3 = ok8[2*tn+1] ? v8[2*tn+1] : 0.0f;
        s[tn][2] = w2; s[tn][3] = w3; l_t8 += w2 + w3;
      }
    } else {
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) { s[tn][2] = 0.0f; s[tn][3] = 0.0f; }
    }
    l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 1);
    l_t8 += __shfl_xor_sync(0xFFFFFFFFu, l_t8, 2);
    if (m_t8 > -1e29f) { l_i8 += l_t8; m_i8 = m_new8; }

    __syncthreads();
    pv_mma(s);
    if (t_step + 32 < tail_tot) __syncthreads();
  }

  FastSmemSplineRegs sig_r{};
  if (is_neutr) {
    __syncthreads();
    sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    load_fast_or_bl_smem_spline(sig_r, s_exp, tbl, tid, 256);
    __syncthreads();
  }

  const int32_t eff_len_w0 = (ns >= 0) ? (ns * 4 + (pos0 + (m_base + ti0 + 1) * query_stride - tail_lo_all)) : (pos0 + (m_base + ti0 + 1) * query_stride);
  const int32_t eff_len_w8 = (ns >= 0) ? (ns * 4 + (pos0 + (m_base + ti8 + 1) * query_stride - tail_lo_all)) : (pos0 + (m_base + ti8 + 1) * query_stride);
  float inv_l0 = 0.0f, inv_l8 = 0.0f;
  if (t4 == 0) {
    if (valid0 && l_i0 > 0.0f) inv_l0 = is_neutr ? eval_fast_softmax_recip(tbl, l_i0, eff_len_w0, &ex, &tl) : (1.0f / l_i0);
    if (valid8 && l_i8 > 0.0f) inv_l8 = is_neutr ? eval_fast_softmax_recip(tbl, l_i8, eff_len_w8, &ex, &tl) : (1.0f / l_i8);
  }
  inv_l0 = __shfl_sync(0xFFFFFFFFu, inv_l0, grp << 2);
  inv_l8 = __shfl_sync(0xFFFFFFFFu, inv_l8, grp << 2);

  if (valid0) {
    const int m_out = m_base + ti0;
    const int qh0 = kvh * G + gh0;
    const size_t g0_off = static_cast<size_t>(m_out) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
    const size_t o0_off = static_cast<size_t>(m_out) * (Hq * hd) + qh0 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; dn += 2) {
      const int da = (dn << 3) + (t4 << 1), db = ((dn + 1) << 3) + (t4 << 1);
      const float2 ga = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g0_off + da)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g0_off + da));
      const float2 gb = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g0_off + db)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g0_off + db));
      float gv[4] = {ga.x, ga.y, gb.x, gb.y};
      eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, s_exp, tbl, &ex, &tl);
      const float va0 = (o_acc[dn][0] * inv_l0) * gv[0], va1 = (o_acc[dn][1] * inv_l0) * gv[1];
      const float vb0 = (o_acc[dn + 1][0] * inv_l0) * gv[2], vb1 = (o_acc[dn + 1][1] * inv_l0) * gv[3];
      if (ctx_out_h) {
        *reinterpret_cast<__half2*>(ctx_out_h + o0_off + da) =
            __floats2half2_rn(fminf(fmaxf(va0, -65000.0f), 65000.0f), fminf(fmaxf(va1, -65000.0f), 65000.0f));
        *reinterpret_cast<__half2*>(ctx_out_h + o0_off + db) =
            __floats2half2_rn(fminf(fmaxf(vb0, -65000.0f), 65000.0f), fminf(fmaxf(vb1, -65000.0f), 65000.0f));
      } else {
        *reinterpret_cast<float2*>(ctx_out + o0_off + da) = make_float2(va0, va1);
        *reinterpret_cast<float2*>(ctx_out + o0_off + db) = make_float2(vb0, vb1);
      }
    }
  }
  if (valid8) {
    const int m_out = m_base + ti8;
    const int qh8 = kvh * G + gh8;
    const size_t g8_off = static_cast<size_t>(m_out) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
    const size_t o8_off = static_cast<size_t>(m_out) * (Hq * hd) + qh8 * hd;
    #pragma unroll
    for (int dn = 0; dn < 32; dn += 2) {
      const int da = (dn << 3) + (t4 << 1), db = ((dn + 1) << 3) + (t4 << 1);
      const float2 ga = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g8_off + da)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g8_off + da));
      const float2 gb = q_full_bf
          ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_full_bf + g8_off + db)))
          : __ldg(reinterpret_cast<const float2*>(q_full + g8_off + db));
      float gv[4] = {ga.x, ga.y, gb.x, gb.y};
      eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, s_exp, tbl, &ex, &tl);
      const float va0 = (o_acc[dn][2] * inv_l8) * gv[0], va1 = (o_acc[dn][3] * inv_l8) * gv[1];
      const float vb0 = (o_acc[dn + 1][2] * inv_l8) * gv[2], vb1 = (o_acc[dn + 1][3] * inv_l8) * gv[3];
      if (ctx_out_h) {
        *reinterpret_cast<__half2*>(ctx_out_h + o8_off + da) =
            __floats2half2_rn(fminf(fmaxf(va0, -65000.0f), 65000.0f), fminf(fmaxf(va1, -65000.0f), 65000.0f));
        *reinterpret_cast<__half2*>(ctx_out_h + o8_off + db) =
            __floats2half2_rn(fminf(fmaxf(vb0, -65000.0f), 65000.0f), fminf(fmaxf(vb1, -65000.0f), 65000.0f));
      } else {
        *reinterpret_cast<float2*>(ctx_out + o8_off + da) = make_float2(va0, va1);
        *reinterpret_cast<float2*>(ctx_out + o8_off + db) = make_float2(vb0, vb1);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
#else
  (void)q_rot; (void)q_full; (void)q_full_bf; (void)kv_k_f8; (void)kv_v_f8; (void)kv_ks_f8; (void)kv_vs_f8;
  (void)qsa_grp_blks; (void)qsa_grp_n_sel; (void)ctx_out; (void)ctx_out_h; (void)d_pos0;
  (void)M; (void)Hq; (void)Hkv; (void)hd; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

// =============================================================================
// V12 Native Per-Head-Scaled FP8 (E4M3) KV Cache Kernels (1.97x smaller than FP16!)
//   - 1M context (1,048,576 tokens) in 12.19 GiB total across all 12 full-attn layers!
//   - Zero extra per-element multiply in decode (K scale outside dot, V scale folded into s_tile!)
// =============================================================================

__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_fp8(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    uint8_t* __restrict__ kv_k_f8,
    uint8_t* __restrict__ kv_v_f8,
    float* __restrict__ kv_ks_f8,
    float* __restrict__ kv_vs_f8,
    const int32_t* __restrict__ d_pos0,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t kv_only, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_alt_start = 0, float yarn_factor = 1.0f,
    const __nv_bfloat16* __restrict__ q_full_bf = nullptr,
    const __nv_bfloat16* __restrict__ k_in_bf = nullptr,
    const __nv_bfloat16* __restrict__ v_in_bf = nullptr,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    const int32_t* __restrict__ d_rope_delta = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos0 = *d_pos0;
  const int32_t kv_pos = pos0 + m;
  const int32_t rope_delta = d_rope_delta ? *d_rope_delta : 0;
  const int32_t rope_pos = ((tree_alt_start > 0 && m >= tree_alt_start)
                                ? (pos0 + 1 + (m - tree_alt_start))
                                : kv_pos) + rope_delta;
  const int32_t* mp3 = d_mrope_pos ? (d_mrope_pos + static_cast<size_t>(m) * 3) : nullptr;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;

  const size_t q_off = static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd);
  const size_t k_off = static_cast<size_t>(m) * (Hkv * hd) + h * hd;
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];
  __shared__ float smem_v[8];

  const float v = (d < hd)
      ? (is_q ? (q_full_bf ? __bfloat162float(q_full_bf[q_off + d]) : q_full[q_off + d])
              : (k_in_bf   ? __bfloat162float(k_in_bf[k_off + d])   : k_in[k_off + d]))
      : 0.0f;
  float sq = warp_reduce_sum(v * v);
  const int wid = d >> 5, lane = d & 31;
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw[d];
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }

  if (is_q) {
    if (d < hd) {
      const float msc = st_yarn_mscale(eff_yarn);
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v * msc;
    }
    return;
  }

  const float vv = (d < hd)
      ? (v_in_bf ? __bfloat162float(v_in_bf[k_off + d]) : v_in[k_off + d])
      : 0.0f;
  float ak = fabsf(out_v);
  float av = fabsf(vv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
  }
  if (lane == 0) { smem[wid] = ak; smem_v[wid] = av; }
  __syncthreads();
  if (d == 0) {
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mk = fmaxf(mk, smem[w]); mv = fmaxf(mv, smem_v[w]); }
    const float ks = fmaxf(mk * (1.0f / 448.0f), 1e-12f);
    const float vs = fmaxf(mv * (1.0f / 448.0f), 1e-12f);
    smem[0] = 1.0f / ks;
    smem_v[0] = 1.0f / vs;
    const size_t sc_off = static_cast<size_t>(kv_pos) * Hkv + h;
    kv_ks_f8[sc_off] = ks;
    kv_vs_f8[sc_off] = vs;
  }
  __syncthreads();
  if (d < hd) {
    const size_t kv_off = (static_cast<size_t>(kv_pos) * Hkv + h) * hd + d;
    kv_k_f8[kv_off] = st_f32_to_fp8_e4m3(out_v * smem[0]);
    kv_v_f8[kv_off] = st_f32_to_fp8_e4m3(vv * smem_v[0]);
  }
}

__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_batch_seqs_fp8(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    uint8_t* __restrict__ kv_k_pool,
    uint8_t* __restrict__ kv_v_pool,
    float* __restrict__ kv_ks_pool,
    float* __restrict__ kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_pos_b, const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, int32_t kv_only = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    float yarn_factor = 1.0f,
    const __nv_bfloat16* __restrict__ q_full_bf = nullptr,
    const __nv_bfloat16* __restrict__ k_in_bf = nullptr,
    const __nv_bfloat16* __restrict__ v_in_bf = nullptr,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_b_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_b_rope_delta = nullptr,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) return;
  const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const float eff_yarn = d_b_yarn_ptr ? d_b_yarn_ptr[slot] : yarn_factor;
  const int d = threadIdx.x;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos = d_pos_b[bi] + s;
  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas = 0, tap = 0;  // [W8-B] multi-branch tree RoPE pos
  const bool is_alt_br = st_tree_slot_branch(tas_raw, s, &tas, &tap);
  const int32_t log_pos = is_alt_br ? (d_pos_b[bi] + (tap + 1) + (s - tas)) : pos;
  const int32_t rope_pos = log_pos + (d_b_rope_delta ? d_b_rope_delta[slot] : 0);

  const size_t q_off = static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd);
  const size_t k_off = static_cast<size_t>(m) * (Hkv * hd) + h * hd;
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];
  __shared__ float smem_v[8];

  const float v = (d < hd)
      ? (is_q ? (q_full_bf ? __bfloat162float(q_full_bf[q_off + d]) : q_full[q_off + d])
              : (k_in_bf   ? __bfloat162float(k_in_bf[k_off + d])   : k_in[k_off + d]))
      : 0.0f;
  float sq = warp_reduce_sum(v * v);
  const int wid = d >> 5, lane = d & 31;
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw[d];
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }

  if (is_q) {
    if (d < hd) {
      const float msc = st_yarn_mscale(eff_yarn);
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v * msc;
    }
    return;
  }

  const float vv = (d < hd)
      ? (v_in_bf ? __bfloat162float(v_in_bf[k_off + d]) : v_in[k_off + d])
      : 0.0f;
  float ak = fabsf(out_v);
  float av = fabsf(vv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
  }
  if (lane == 0) { smem[wid] = ak; smem_v[wid] = av; }
  __syncthreads();
  if (d == 0) {
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mk = fmaxf(mk, smem[w]); mv = fmaxf(mv, smem_v[w]); }
    const float ks = fmaxf(mk * (1.0f / 448.0f), 1e-12f);
    const float vs = fmaxf(mv * (1.0f / 448.0f), 1e-12f);
    smem[0] = 1.0f / ks;
    smem_v[0] = 1.0f / vs;
    const size_t sc_off = static_cast<size_t>(slot) * kv_sc_seq_stride + sc_layer_off + static_cast<size_t>(pos) * Hkv + h;
    kv_ks_pool[sc_off] = ks;
    kv_vs_pool[sc_off] = vs;
  }
  __syncthreads();
  if (d < hd) {
    const size_t kv_off = static_cast<size_t>(slot) * kv_seq_stride + layer_off + (static_cast<size_t>(pos) * Hkv + h) * hd + d;
    kv_k_pool[kv_off] = st_f32_to_fp8_e4m3(out_v * smem[0]);
    kv_v_pool[kv_off] = st_f32_to_fp8_e4m3(vv * smem_v[0]);
  }
}

__global__ __launch_bounds__(256)
void k_kv_copy_slots_fp8(uint8_t* __restrict__ kv_k, uint8_t* __restrict__ kv_v,
                         float* __restrict__ kv_ks, float* __restrict__ kv_vs,
                         const int32_t* __restrict__ d_pos0, int32_t src_off, int32_t dst_off,
                         int32_t count, int32_t stride_elems, int32_t Hkv) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int32_t pos0 = *d_pos0;
  if (i < stride_elems) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * stride_elems + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * stride_elems + i;
      kv_k[d] = kv_k[s];
      kv_v[d] = kv_v[s];
    }
  }
  if (i < Hkv) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * Hkv + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * Hkv + i;
      kv_ks[d] = kv_ks[s];
      kv_vs[d] = kv_vs[s];
    }
  }
}

template <bool BATCH_SEQS, bool USE_QSA = false, bool QSA_BY_SLOT = false>
__global__ __launch_bounds__(256, 2)
void k_attn_gqa_splitk_stage1_fp8(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_base,
    const uint8_t* __restrict__ kv_v_base,
    const float* __restrict__ kv_ks_base,
    const float* __restrict__ kv_vs_base,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t n_splits,
    int32_t S, int32_t tree_alt_start,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ part_ml,
    float* __restrict__ part_o,
    float* __restrict__ ctx_out,
    Q8_1Mat ctx_q,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_qsa_sel_blks = nullptr,
    const int32_t* __restrict__ d_qsa_n_sel = nullptr,
    int32_t qsa_topk_blks = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const int32_t* __restrict__ d_qsa_tail0 = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  __shared__ float s_q[256];
  __shared__ float s_tile[32];
  __shared__ float s_meta[4];

  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int sp = blockIdx.z;
  const int kvh = qh / (Hq / Hkv);
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  int32_t pos0 = 0;
  int32_t eff_len = 0;
  int32_t qsa_slot = 0;
  bool is_alt = false;
  int32_t alt_gap = 0;
  int32_t alt_parent = 0;
  const uint8_t* kv_k_cache = kv_k_base;
  const uint8_t* kv_v_cache = kv_v_base;
  const float* kv_ks = kv_ks_base;
  const float* kv_vs = kv_vs_base;

  if constexpr (BATCH_SEQS) {
    const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
    if (bi < 0) {
      if (n_splits == 1) {
        if (tid < hd) {
          const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
          if (ctx_out) ctx_out[oi] = 0.0f;
          if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(0.0f);
        }
        if (ctx_q.q != nullptr && (tid & ~31) < hd) {
          const int blk_off = tid & ~31;
          const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
          const int nb32 = (Hq * hd) >> 5;
          quant32_warp(0.0f, lane, ctx_q.q + base + blk_off,
                       ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                       ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
        }
      }
      return;
    }
    const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    qsa_slot = slot;
    pos0 = d_pos_ptr[bi];
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (FP8)
    is_alt = st_tree_slot_branch(tas_raw, s, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (s - tas)) : (pos0 + s + 1);
    kv_k_cache = kv_k_base + static_cast<size_t>(slot) * kv_seq_stride + layer_off;
    kv_v_cache = kv_v_base + static_cast<size_t>(slot) * kv_seq_stride + layer_off;
    kv_ks = kv_ks_base + static_cast<size_t>(slot) * kv_sc_seq_stride + sc_layer_off;
    kv_vs = kv_vs_base + static_cast<size_t>(slot) * kv_sc_seq_stride + sc_layer_off;
  } else {
    pos0 = *d_pos_ptr;
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (FP8)
    is_alt = st_tree_slot_branch(tas_raw, m, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (m - tas)) : (pos0 + m + 1);
  }

  int32_t qsa_blk_toks = 0;
  int32_t qsa_tail0 = 0;
  int32_t work_len = eff_len;
  const int32_t* qsa_sel = nullptr;
  if constexpr (USE_QSA) {
    const int32_t qsa_row = (BATCH_SEQS && QSA_BY_SLOT) ? qsa_slot : m;
    int32_t qsa_n_sel = (qsa_row >= 0 && d_qsa_sel_blks != nullptr && d_qsa_n_sel != nullptr)
                            ? d_qsa_n_sel[qsa_row]
                            : -1;
    if (qsa_n_sel >= 0) {
      // For StairCut alt tokens, scored blocks are strictly <= pos0 + alt_parent (disjoint from main branch!).
      const int32_t qsa_blk_lim = is_alt ? (pos0 + alt_parent + 1) : eff_len;
      int32_t t0 = (qsa_blk_lim >> 2) << 2;
      if (d_qsa_tail0 != nullptr) {
        const int32_t t0_snap = d_qsa_tail0[qsa_row];
        if (t0_snap >= 0 && t0_snap <= qsa_blk_lim) t0 = t0_snap;
        else qsa_n_sel = -1;
      }
      if (qsa_n_sel >= 0) {
        qsa_blk_toks = (qsa_n_sel << 2);
        qsa_tail0 = t0;
        work_len = qsa_blk_toks + (eff_len - qsa_tail0);
        qsa_sel = d_qsa_sel_blks + static_cast<size_t>(qsa_row) * qsa_topk_blks;
      }
    }
  }
  auto map_lt = [&](int32_t lt) -> int32_t {
    if constexpr (USE_QSA) {
      if (qsa_sel != nullptr) {
        if (lt < qsa_blk_toks) return (qsa_sel[lt >> 2] << 2) + (lt & 3);
        const int32_t raw_lt = qsa_tail0 + (lt - qsa_blk_toks);
        return (is_alt && raw_lt > pos0 + alt_parent) ? (raw_lt + alt_gap) : raw_lt;
      }
    }
    return (is_alt && lt > pos0 + alt_parent) ? (lt + alt_gap) : lt;
  };

  const int32_t chunk = (work_len + n_splits - 1) / n_splits;
  const int32_t lt_beg = sp * chunk;
  const int32_t lt_end = min(work_len, lt_beg + chunk);

  if (lt_beg >= lt_end) {
    if (n_splits > 1 && tid == 0) {
      const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
      part_ml[pidx * 2 + 0] = -1e30f;
      part_ml[pidx * 2 + 1] = 0.0f;
    }
    return;
  }

  const float* q = q_rot + static_cast<size_t>(m) * (Hq * hd) + qh * hd;
  if (tid < hd) s_q[tid] = __ldg(q + tid);
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(hd));
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  float m_run = -1e30f;
  float l_run = 0.0f;
  float o_run = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  for (int32_t lt0 = lt_beg; lt0 < lt_end; lt0 += 32) {
    const int32_t nt = min(32, lt_end - lt0);
    for (int k = wid; k < nt; k += 8) {
      const int32_t lt = lt0 + k;
      const int32_t t = map_lt(lt);
      const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
      const uint8_t* kt = kv_k_cache + tk_h * hd;
      float dot = 0.0f;
      if (hd == 256) {
        const int d0 = lane << 3;
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kt + d0));
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[d0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[d0 + 4]);
        dot = fmaf(q0.x, st_fp8_e4m3_to_f32(static_cast<uint8_t>(ku.x & 0xFFu)),
              fmaf(q0.y, st_fp8_e4m3_to_f32(static_cast<uint8_t>((ku.x >> 8) & 0xFFu)),
              fmaf(q0.z, st_fp8_e4m3_to_f32(static_cast<uint8_t>((ku.x >> 16) & 0xFFu)),
              fmaf(q0.w, st_fp8_e4m3_to_f32(static_cast<uint8_t>(ku.x >> 24)),
              fmaf(q1.x, st_fp8_e4m3_to_f32(static_cast<uint8_t>(ku.y & 0xFFu)),
              fmaf(q1.y, st_fp8_e4m3_to_f32(static_cast<uint8_t>((ku.y >> 8) & 0xFFu)),
              fmaf(q1.z, st_fp8_e4m3_to_f32(static_cast<uint8_t>((ku.y >> 16) & 0xFFu)),
                   q1.w * st_fp8_e4m3_to_f32(static_cast<uint8_t>(ku.y >> 24)))))))));
      } else {
        for (int d = lane; d < hd; d += 32) {
          dot = fmaf(s_q[d], st_fp8_e4m3_to_f32(__ldg(kt + d)), dot);
        }
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_tile[k] = dot * __ldg(kv_ks + tk_h) * scale;
    }
    __syncthreads();

    if (wid == 0) {
      float val = (lane < nt) ? s_tile[lane] : -1e30f;
      float m_tile = val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
      const float m_new = fmaxf(m_run, m_tile);
      float alpha = 0.0f;
      if (lane == 0 && m_run > -1e29f) {
        alpha = eval1_exp_bl_l1_nofb(is_neutr, m_run - m_new, exp_r, tbl, &ex, &tl);
      }
      alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
      float w = 0.0f;
      if (lane < nt) {
        w = eval1_exp_bl_l1_nofb(is_neutr, val - m_new, exp_r, tbl, &ex, &tl);
        const int32_t t = map_lt(lt0 + lane);
        s_tile[lane] = w * __ldg(kv_vs + static_cast<size_t>(t) * Hkv + kvh);
      }
      const float l_tile = warp_reduce_sum(w);
      if (lane == 0) {
        s_meta[0] = alpha;
        s_meta[1] = m_new;
        s_meta[2] = l_run * alpha + l_tile;
      }
    }
    __syncthreads();
    const float alpha = s_meta[0];
    m_run = s_meta[1];
    l_run = s_meta[2];

    if (tid < hd) {
      o_run *= alpha;
      int k = 0;
      for (; k + 3 < nt; k += 4) {
        const uint8_t* vt0 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 0)) * Hkv + kvh) * hd;
        const uint8_t* vt1 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 1)) * Hkv + kvh) * hd;
        const uint8_t* vt2 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 2)) * Hkv + kvh) * hd;
        const uint8_t* vt3 = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k + 3)) * Hkv + kvh) * hd;
        const uint8_t v0 = __ldg(vt0 + tid);
        const uint8_t v1 = __ldg(vt1 + tid);
        const uint8_t v2 = __ldg(vt2 + tid);
        const uint8_t v3 = __ldg(vt3 + tid);
        o_run = fmaf(s_tile[k + 0], st_fp8_e4m3_to_f32(v0),
                fmaf(s_tile[k + 1], st_fp8_e4m3_to_f32(v1),
                fmaf(s_tile[k + 2], st_fp8_e4m3_to_f32(v2),
                fmaf(s_tile[k + 3], st_fp8_e4m3_to_f32(v3), o_run))));
      }
      for (; k < nt; ++k) {
        const uint8_t* vt = kv_v_cache + (static_cast<size_t>(map_lt(lt0 + k)) * Hkv + kvh) * hd;
        o_run = fmaf(s_tile[k], st_fp8_e4m3_to_f32(__ldg(vt + tid)), o_run);
      }
    }
    __syncthreads();
  }

  if (n_splits == 1) {
    if (tid == 0) {
      s_meta[3] = is_neutr ? eval_fast_softmax_recip(tbl, l_run, eff_len, &ex, &tl) : (1.0f / l_run);
    }
    __syncthreads();
    const float inv_den = s_meta[3];
    float res = 0.0f;
    if (tid < hd) {
      const float g_raw = q_full[static_cast<size_t>(m) * (Hq * 2 * hd) + qh * (2 * hd) + hd + tid];
      const float gate = eval1_sigmoid_bl_l1_nofb(is_neutr, g_raw, sig_r, tbl, &ex, &tl);
      res = (o_run * inv_den) * gate;
      const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
      if (ctx_out) ctx_out[oi] = res;
      if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(fminf(fmaxf(res, -65000.0f), 65000.0f));
    }
    if (ctx_q.q != nullptr && tid < hd) {
      const int nb32 = (Hq * hd) >> 5;
      const int blk_off = tid & ~31;
      const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
      quant32_warp(res, lane,
                   ctx_q.q + base + blk_off,
                   ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                   ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
  } else {
    if (is_neutr && wid == 0) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
    const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
    if (tid == 0) {
      part_ml[pidx * 2 + 0] = m_run;
      part_ml[pidx * 2 + 1] = l_run;
    }
    if (tid < hd) {
      part_o[pidx * hd + tid] = o_run;
    }
  }
}

// =============================================================================
// Native NVFP4 KV Cache Kernels (kv_mode = 3: E2M1 x per-16 E4M3 x per-head FP32 s2)
//   * 41% smaller than FP8 KV (7,152 B/tok vs 12,080 B/tok on Qwen4-35B -> ~12M pool on Spark!)
//   * Blackwell HW cvt.e2m1x2 <-> f16x2/f32 with exact 2-level NVFP4 scaling (0 NaN/saturation!)
// =============================================================================

__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_nvfp4(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    uint8_t* __restrict__ kv_k_f4,
    uint8_t* __restrict__ kv_v_f4,
    uint8_t* __restrict__ kv_ksc_f4,
    uint8_t* __restrict__ kv_vsc_f4,
    float* __restrict__ kv_ks_f4,
    float* __restrict__ kv_vs_f4,
    const int32_t* __restrict__ d_pos0,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t kv_only, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_alt_start = 0, float yarn_factor = 1.0f,
    const __nv_bfloat16* __restrict__ q_full_bf = nullptr,
    const __nv_bfloat16* __restrict__ k_in_bf = nullptr,
    const __nv_bfloat16* __restrict__ v_in_bf = nullptr,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    const int32_t* __restrict__ d_rope_delta = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos0 = *d_pos0;
  const int32_t kv_pos = pos0 + m;
  const int32_t rope_delta = d_rope_delta ? *d_rope_delta : 0;
  const int32_t rope_pos = ((tree_alt_start > 0 && m >= tree_alt_start)
                                ? (pos0 + 1 + (m - tree_alt_start))
                                : kv_pos) + rope_delta;
  const int32_t* mp3 = d_mrope_pos ? (d_mrope_pos + static_cast<size_t>(m) * 3) : nullptr;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;

  const size_t q_off = static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd);
  const size_t k_off = static_cast<size_t>(m) * (Hkv * hd) + h * hd;
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];
  __shared__ float smem_v[8];

  const float v = (d < hd)
      ? (is_q ? (q_full_bf ? __bfloat162float(q_full_bf[q_off + d]) : q_full[q_off + d])
              : (k_in_bf   ? __bfloat162float(k_in_bf[k_off + d])   : k_in[k_off + d]))
      : 0.0f;
  float sq = warp_reduce_sum(v * v);
  const int wid = d >> 5, lane = d & 31;
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw[d];
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_mrope_sincos_yarn(rope_pos, mp3, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }

  if (is_q) {
    if (d < hd) {
      const float msc = st_yarn_mscale(eff_yarn);
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v * msc;
    }
    return;
  }

  const float vv = (d < hd)
      ? (v_in_bf ? __bfloat162float(v_in_bf[k_off + d]) : v_in[k_off + d])
      : 0.0f;
  float ak = fabsf(out_v);
  float av = fabsf(vv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
  }
  if (lane == 0) { smem[wid] = ak; smem_v[wid] = av; }
  __syncthreads();
  if (d == 0) {
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mk = fmaxf(mk, smem[w]); mv = fmaxf(mv, smem_v[w]); }
    const float ks = fmaxf(mk * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float vs = fmaxf(mv * (1.0f / (6.0f * 448.0f)), 1e-12f);
    smem[0] = 1.0f / ks;
    smem[1] = ks;
    smem_v[0] = 1.0f / vs;
    smem_v[1] = vs;
    const size_t sc_off = static_cast<size_t>(kv_pos) * Hkv + h;
    kv_ks_f4[sc_off] = ks;
    kv_vs_f4[sc_off] = vs;
  }
  __syncthreads();

  // Per-16-element half-warp NVFP4 quantization (0 extra barriers!)
  float gk = fabsf(out_v);
  float gv = fabsf(vv);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    gk = fmaxf(gk, __shfl_xor_sync(0xFFFFFFFFu, gk, off));
    gv = fmaxf(gv, __shfl_xor_sync(0xFFFFFFFFu, gv, off));
  }
  const uint8_t ksc_b = float_to_fp8_e4m3_dev(gk * (1.0f / 6.0f) * smem[0]);
  const uint8_t vsc_b = float_to_fp8_e4m3_dev(gv * (1.0f / 6.0f) * smem_v[0]);
  const float k_sc_real = fp8_e4m3_to_fp32(ksc_b) * smem[1];
  const float v_sc_real = fp8_e4m3_to_fp32(vsc_b) * smem_v[1];
  const float kn = (k_sc_real > 0.0f) ? (out_v / k_sc_real) : 0.0f;
  const float vn = (v_sc_real > 0.0f) ? (vv / v_sc_real) : 0.0f;
  const float kn_hi = __shfl_xor_sync(0xFFFFFFFFu, kn, 1);
  const float vn_hi = __shfl_xor_sync(0xFFFFFFFFu, vn, 1);
  if (d < hd) {
    const size_t tk_h = static_cast<size_t>(kv_pos) * Hkv + h;
    if ((d & 1) == 0) {
      const size_t kv_off = tk_h * static_cast<size_t>(hd >> 1) + (d >> 1);
      kv_k_f4[kv_off] = float2_to_fp4x2_dev(kn, kn_hi);
      kv_v_f4[kv_off] = float2_to_fp4x2_dev(vn, vn_hi);
    }
    if ((d & 15) == 0) {
      const size_t bsc_off = tk_h * static_cast<size_t>(hd >> 4) + (d >> 4);
      kv_ksc_f4[bsc_off] = ksc_b;
      kv_vsc_f4[bsc_off] = vsc_b;
    }
  }
}

// [V15-W6] 1-warp zero-barrier float4 fast path for hd == 256, rotary_dim in {64, 128}.
// Preserves exact 0-ULP FP32 reduction tree of the 8-warp scalar warp_reduce_sum + sequential smem[0..7],
// eliminates all 5 __syncthreads(), and packs KV stores to uint32_t and scale stores to uint4/uint32_t.
// Default USE_PDL=false keeps all existing <<<>>> callers 100% backward-compatible.
template <bool USE_PDL = false>
__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_batch_seqs_nvfp4(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    uint8_t* __restrict__ kv_k_pool,
    uint8_t* __restrict__ kv_v_pool,
    uint8_t* __restrict__ kv_ksc_pool,
    uint8_t* __restrict__ kv_vsc_pool,
    float* __restrict__ kv_ks_pool,
    float* __restrict__ kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_pos_b, const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, int32_t kv_only = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    float yarn_factor = 1.0f,
    const __nv_bfloat16* __restrict__ q_full_bf = nullptr,
    const __nv_bfloat16* __restrict__ k_in_bf = nullptr,
    const __nv_bfloat16* __restrict__ v_in_bf = nullptr,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_b_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_b_rope_delta = nullptr,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }
  const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }
  const float eff_yarn = d_b_yarn_ptr ? d_b_yarn_ptr[slot] : yarn_factor;
  const int d = threadIdx.x;
  const int wid = d >> 5, lane = d & 31;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos = d_pos_b[bi] + s;
  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas = 0, tap = 0;  // [W8-B] multi-branch tree RoPE pos
  const bool is_alt_br = st_tree_slot_branch(tas_raw, s, &tas, &tap);
  const int32_t log_pos = is_alt_br ? (d_pos_b[bi] + (tap + 1) + (s - tas)) : pos;
  const int32_t rope_pos = log_pos + (d_b_rope_delta ? d_b_rope_delta[slot] : 0);

  const size_t q_off = static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd);
  const size_t k_off = static_cast<size_t>(m) * (Hkv * hd) + h * hd;
  const float* nw = is_q ? q_norm_w : k_norm_w;

  const size_t tk_h = static_cast<size_t>(pos) * Hkv + h;
  const size_t kv_base = static_cast<size_t>(slot) * kv_seq_stride + layer_off + tk_h * static_cast<size_t>(hd >> 1);
  const size_t bsc_base = static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off + tk_h * static_cast<size_t>(hd >> 4);
  const size_t qrot_base = static_cast<size_t>(m) * (Hq * hd) + h * hd;

  const bool fast_geom = (hd == 256) && (rotary_dim == 64 || rotary_dim == 128);
  const bool fast_ptr_ok = false && fast_geom && (is_q  // V15.1: live nsys showed 1-warp f4 9.40 us vs 8-warp 4.35 us (+0.051 ms/r!)
      ? ((q_full_bf ? ((reinterpret_cast<uintptr_t>(q_full_bf + q_off) & 7u) == 0u)
                    : ((reinterpret_cast<uintptr_t>(q_full + q_off) & 15u) == 0u)) &&
         ((reinterpret_cast<uintptr_t>(nw) & 15u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(q_rot_out + qrot_base) & 15u) == 0u))
      : ((k_in_bf ? ((reinterpret_cast<uintptr_t>(k_in_bf + k_off) & 7u) == 0u)
                  : ((reinterpret_cast<uintptr_t>(k_in + k_off) & 15u) == 0u)) &&
         (v_in_bf ? ((reinterpret_cast<uintptr_t>(v_in_bf + k_off) & 7u) == 0u)
                  : ((reinterpret_cast<uintptr_t>(v_in + k_off) & 15u) == 0u)) &&
         ((reinterpret_cast<uintptr_t>(nw) & 15u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(kv_k_pool + kv_base) & 3u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(kv_v_pool + kv_base) & 3u) == 0u)));

  if (fast_ptr_ok) {
    if (wid != 0) return;
    const int d_lo = lane << 2;
    const int d_hi = 128 + d_lo;
    const int half_r4 = rotary_dim >> 3;  // 8 for rotary_dim==64, 16 for rotary_dim==128

    // Prefetch immutable norm weights and compute RoPE trig ahead of strata_pdl_wait().
    const float4 nwl = __ldg(reinterpret_cast<const float4*>(nw + d_lo));
    const float4 nwh = __ldg(reinterpret_cast<const float4*>(nw + d_hi));
    float sn0 = 0.0f, cs0 = 1.0f, sn1 = 0.0f, cs1 = 1.0f;
    float sn2 = 0.0f, cs2 = 1.0f, sn3 = 0.0f, cs3 = 1.0f;
    if (lane < half_r4) {
      st_rope_sincos_yarn(rope_pos, d_lo + 0, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn0, cs0);
      st_rope_sincos_yarn(rope_pos, d_lo + 1, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn1, cs1);
      st_rope_sincos_yarn(rope_pos, d_lo + 2, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn2, cs2);
      st_rope_sincos_yarn(rope_pos, d_lo + 3, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn3, cs3);
    }
    const int src_l = lane & (half_r4 - 1);
    sn0 = __shfl_sync(0xFFFFFFFFu, sn0, src_l); cs0 = __shfl_sync(0xFFFFFFFFu, cs0, src_l);
    sn1 = __shfl_sync(0xFFFFFFFFu, sn1, src_l); cs1 = __shfl_sync(0xFFFFFFFFu, cs1, src_l);
    sn2 = __shfl_sync(0xFFFFFFFFu, sn2, src_l); cs2 = __shfl_sync(0xFFFFFFFFu, cs2, src_l);
    sn3 = __shfl_sync(0xFFFFFFFFu, sn3, src_l); cs3 = __shfl_sync(0xFFFFFFFFu, cs3, src_l);
    const float msc = is_q ? st_yarn_mscale(eff_yarn) : 1.0f;

    if constexpr (USE_PDL) strata_pdl_wait();

    auto ld_bf16x4_to_f4 = [](const __nv_bfloat16* p) -> float4 {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
      const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&u);
      return make_float4(__bfloat162float(bp[0]), __bfloat162float(bp[1]),
                         __bfloat162float(bp[2]), __bfloat162float(bp[3]));
    };

    const float4 vl = is_q
        ? (q_full_bf ? ld_bf16x4_to_f4(q_full_bf + q_off + d_lo) : __ldg(reinterpret_cast<const float4*>(q_full + q_off + d_lo)))
        : (k_in_bf   ? ld_bf16x4_to_f4(k_in_bf   + k_off + d_lo) : __ldg(reinterpret_cast<const float4*>(k_in   + k_off + d_lo)));
    const float4 vh = is_q
        ? (q_full_bf ? ld_bf16x4_to_f4(q_full_bf + q_off + d_hi) : __ldg(reinterpret_cast<const float4*>(q_full + q_off + d_hi)))
        : (k_in_bf   ? ld_bf16x4_to_f4(k_in_bf   + k_off + d_hi) : __ldg(reinterpret_cast<const float4*>(k_in   + k_off + d_hi)));

    // Overlap V loads with RMSNorm + RoPE on K/V blocks.
    float4 vvl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vvh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!is_q) {
      vvl = v_in_bf ? ld_bf16x4_to_f4(v_in_bf + k_off + d_lo) : __ldg(reinterpret_cast<const float4*>(v_in + k_off + d_lo));
      vvh = v_in_bf ? ld_bf16x4_to_f4(v_in_bf + k_off + d_hi) : __ldg(reinterpret_cast<const float4*>(v_in + k_off + d_hi));
    }

    // Exact 0-ULP FP32 reduction tree matching 8-warp scalar warp_reduce_sum (down 16,8,4,2,1) + smem[0]+...+smem[7].
    float lo_x = vl.x * vl.x, lo_y = vl.y * vl.y, lo_z = vl.z * vl.z, lo_w = vl.w * vl.w;
    float hi_x = vh.x * vh.x, hi_y = vh.y * vh.y, hi_z = vh.z * vh.z, hi_w = vh.w * vh.w;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      lo_x += __shfl_down_sync(0xFFFFFFFFu, lo_x, off);
      lo_y += __shfl_down_sync(0xFFFFFFFFu, lo_y, off);
      lo_z += __shfl_down_sync(0xFFFFFFFFu, lo_z, off);
      lo_w += __shfl_down_sync(0xFFFFFFFFu, lo_w, off);
      hi_x += __shfl_down_sync(0xFFFFFFFFu, hi_x, off);
      hi_y += __shfl_down_sync(0xFFFFFFFFu, hi_y, off);
      hi_z += __shfl_down_sync(0xFFFFFFFFu, hi_z, off);
      hi_w += __shfl_down_sync(0xFFFFFFFFu, hi_w, off);
    }
    const float lo_sw = (lo_x + lo_z) + (lo_y + lo_w);
    const float hi_sw = (hi_x + hi_z) + (hi_y + hi_w);
    const float s0 = __shfl_sync(0xFFFFFFFFu, lo_sw, 0);
    const float s1 = __shfl_sync(0xFFFFFFFFu, lo_sw, 8);
    const float s2 = __shfl_sync(0xFFFFFFFFu, lo_sw, 16);
    const float s3 = __shfl_sync(0xFFFFFFFFu, lo_sw, 24);
    const float s4 = __shfl_sync(0xFFFFFFFFu, hi_sw, 0);
    const float s5 = __shfl_sync(0xFFFFFFFFu, hi_sw, 8);
    const float s6 = __shfl_sync(0xFFFFFFFFu, hi_sw, 16);
    const float s7 = __shfl_sync(0xFFFFFFFFu, hi_sw, 24);
    float s_inv_reg = 0.0f;
    if (lane == 0) {
      const float tot = ((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7;
      float ex = 0.0f, tl = 0.0f;
      s_inv_reg = eval_rsqrt(is_neutr, tbl, tot * (1.0f / 256.0f) + eps, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
      }
    }
    s_inv_reg = __shfl_sync(0xFFFFFFFFu, s_inv_reg, 0);

    const float4 sl = make_float4((vl.x * s_inv_reg) * nwl.x, (vl.y * s_inv_reg) * nwl.y,
                                  (vl.z * s_inv_reg) * nwl.z, (vl.w * s_inv_reg) * nwl.w);
    const float4 sh = make_float4((vh.x * s_inv_reg) * nwh.x, (vh.y * s_inv_reg) * nwh.y,
                                  (vh.z * s_inv_reg) * nwh.z, (vh.w * s_inv_reg) * nwh.w);

    const float pl_x = __shfl_xor_sync(0xFFFFFFFFu, sl.x, half_r4);
    const float pl_y = __shfl_xor_sync(0xFFFFFFFFu, sl.y, half_r4);
    const float pl_z = __shfl_xor_sync(0xFFFFFFFFu, sl.z, half_r4);
    const float pl_w = __shfl_xor_sync(0xFFFFFFFFu, sl.w, half_r4);
    float4 ol = sl;
    if (lane < half_r4) {
      ol.x = sl.x * cs0 - pl_x * sn0;
      ol.y = sl.y * cs1 - pl_y * sn1;
      ol.z = sl.z * cs2 - pl_z * sn2;
      ol.w = sl.w * cs3 - pl_w * sn3;
    } else if (lane < (half_r4 << 1)) {
      ol.x = pl_x * sn0 + sl.x * cs0;
      ol.y = pl_y * sn1 + sl.y * cs1;
      ol.z = pl_z * sn2 + sl.z * cs2;
      ol.w = pl_w * sn3 + sl.w * cs3;
    }

    if (is_q) {
      const float4 ql = make_float4(ol.x * msc, ol.y * msc, ol.z * msc, ol.w * msc);
      const float4 qh = make_float4(sh.x * msc, sh.y * msc, sh.z * msc, sh.w * msc);
      *reinterpret_cast<float4*>(q_rot_out + qrot_base + d_lo) = ql;
      *reinterpret_cast<float4*>(q_rot_out + qrot_base + d_hi) = qh;
      if constexpr (USE_PDL) strata_pdl_launch_dependents();
      return;
    }

    // Per-head absmax over 256 elements (0 SMEM, 0 __syncthreads).
    float ak = fmaxf(fmaxf(fmaxf(fabsf(ol.x), fabsf(ol.y)), fmaxf(fabsf(ol.z), fabsf(ol.w))),
                     fmaxf(fmaxf(fabsf(sh.x), fabsf(sh.y)), fmaxf(fabsf(sh.z), fabsf(sh.w))));
    float av = fmaxf(fmaxf(fmaxf(fabsf(vvl.x), fabsf(vvl.y)), fmaxf(fabsf(vvl.z), fabsf(vvl.w))),
                     fmaxf(fmaxf(fabsf(vvh.x), fabsf(vvh.y)), fmaxf(fabsf(vvh.z), fabsf(vvh.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
      av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
    }
    const float ks = fmaxf(ak * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float vs = fmaxf(av * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float inv_ks = 1.0f / ks;
    const float inv_vs = 1.0f / vs;
    if (lane == 0) {
      const size_t sc_off = static_cast<size_t>(slot) * kv_sc_seq_stride + sc_layer_off + tk_h;
      kv_ks_pool[sc_off] = ks;
      kv_vs_pool[sc_off] = vs;
    }

    // Per-16-element NVFP4 block max (4 consecutive lanes = 16 floats).
    float gk_lo = fmaxf(fmaxf(fabsf(ol.x), fabsf(ol.y)), fmaxf(fabsf(ol.z), fabsf(ol.w)));
    float gk_hi = fmaxf(fmaxf(fabsf(sh.x), fabsf(sh.y)), fmaxf(fabsf(sh.z), fabsf(sh.w)));
    float gv_lo = fmaxf(fmaxf(fabsf(vvl.x), fabsf(vvl.y)), fmaxf(fabsf(vvl.z), fabsf(vvl.w)));
    float gv_hi = fmaxf(fmaxf(fabsf(vvh.x), fabsf(vvh.y)), fmaxf(fabsf(vvh.z), fabsf(vvh.w)));
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
      gk_lo = fmaxf(gk_lo, __shfl_xor_sync(0xFFFFFFFFu, gk_lo, off));
      gk_hi = fmaxf(gk_hi, __shfl_xor_sync(0xFFFFFFFFu, gk_hi, off));
      gv_lo = fmaxf(gv_lo, __shfl_xor_sync(0xFFFFFFFFu, gv_lo, off));
      gv_hi = fmaxf(gv_hi, __shfl_xor_sync(0xFFFFFFFFu, gv_hi, off));
    }

    const uint8_t ksc_lo_b = float_to_fp8_e4m3_dev(gk_lo * (1.0f / 6.0f) * inv_ks);
    const uint8_t ksc_hi_b = float_to_fp8_e4m3_dev(gk_hi * (1.0f / 6.0f) * inv_ks);
    const uint8_t vsc_lo_b = float_to_fp8_e4m3_dev(gv_lo * (1.0f / 6.0f) * inv_vs);
    const uint8_t vsc_hi_b = float_to_fp8_e4m3_dev(gv_hi * (1.0f / 6.0f) * inv_vs);

    const float k_sc_lo = fp8_e4m3_to_fp32(ksc_lo_b) * ks;
    const float k_sc_hi = fp8_e4m3_to_fp32(ksc_hi_b) * ks;
    const float v_sc_lo = fp8_e4m3_to_fp32(vsc_lo_b) * vs;
    const float v_sc_hi = fp8_e4m3_to_fp32(vsc_hi_b) * vs;

    auto pack_fp4x4 = [](float4 x, float sc) -> uint32_t {
      const float n0 = (sc > 0.0f) ? (x.x / sc) : 0.0f;
      const float n1 = (sc > 0.0f) ? (x.y / sc) : 0.0f;
      const float n2 = (sc > 0.0f) ? (x.z / sc) : 0.0f;
      const float n3 = (sc > 0.0f) ? (x.w / sc) : 0.0f;
      return static_cast<uint32_t>(float2_to_fp4x2_dev(n0, n1)) |
             (static_cast<uint32_t>(float2_to_fp4x2_dev(n2, n3)) << 8);
    };

    const uint32_t pk_kl = pack_fp4x4(ol, k_sc_lo);
    const uint32_t pk_kh = pack_fp4x4(sh, k_sc_hi);
    const uint32_t pk_vl = pack_fp4x4(vvl, v_sc_lo);
    const uint32_t pk_vh = pack_fp4x4(vvh, v_sc_hi);

    // Coalesced uint32_t KV stores (16 active lanes x 4B = 64B for lo, 64B for hi).
    const uint32_t pk_kl_n = __shfl_down_sync(0xFFFFFFFFu, pk_kl, 1);
    const uint32_t pk_kh_n = __shfl_down_sync(0xFFFFFFFFu, pk_kh, 1);
    const uint32_t pk_vl_n = __shfl_down_sync(0xFFFFFFFFu, pk_vl, 1);
    const uint32_t pk_vh_n = __shfl_down_sync(0xFFFFFFFFu, pk_vh, 1);
    if ((lane & 1) == 0) {
      const int w_idx = lane >> 1;
      uint32_t* kk32 = reinterpret_cast<uint32_t*>(kv_k_pool + kv_base);
      uint32_t* kv32 = reinterpret_cast<uint32_t*>(kv_v_pool + kv_base);
      kk32[w_idx]      = pk_kl | (pk_kl_n << 16);
      kk32[16 + w_idx] = pk_kh | (pk_kh_n << 16);
      kv32[w_idx]      = pk_vl | (pk_vl_n << 16);
      kv32[16 + w_idx] = pk_vh | (pk_vh_n << 16);
    }

    // Coalesced block-scale stores: single uint4 (16B) when 16B-aligned, uint32_t when 4B-aligned, else byte.
    uint8_t* kksc = kv_ksc_pool + bsc_base;
    uint8_t* kvsc = kv_vsc_pool + bsc_base;
    const uintptr_t sc_align = reinterpret_cast<uintptr_t>(kksc) | reinterpret_cast<uintptr_t>(kvsc);
    if ((sc_align & 3u) == 0u) {
      uint32_t sk_lo = ksc_lo_b, sk_hi = ksc_hi_b, sv_lo = vsc_lo_b, sv_hi = vsc_hi_b;
      sk_lo |= (__shfl_down_sync(0xFFFFFFFFu, sk_lo, 4) << 8);
      sk_hi |= (__shfl_down_sync(0xFFFFFFFFu, sk_hi, 4) << 8);
      sv_lo |= (__shfl_down_sync(0xFFFFFFFFu, sv_lo, 4) << 8);
      sv_hi |= (__shfl_down_sync(0xFFFFFFFFu, sv_hi, 4) << 8);
      sk_lo |= (__shfl_down_sync(0xFFFFFFFFu, sk_lo, 8) << 16);
      sk_hi |= (__shfl_down_sync(0xFFFFFFFFu, sk_hi, 8) << 16);
      sv_lo |= (__shfl_down_sync(0xFFFFFFFFu, sv_lo, 8) << 16);
      sv_hi |= (__shfl_down_sync(0xFFFFFFFFu, sv_hi, 8) << 16);
      if ((sc_align & 15u) == 0u) {
        const uint32_t sk_lo1 = __shfl_down_sync(0xFFFFFFFFu, sk_lo, 16);
        const uint32_t sk_hi1 = __shfl_down_sync(0xFFFFFFFFu, sk_hi, 16);
        const uint32_t sv_lo1 = __shfl_down_sync(0xFFFFFFFFu, sv_lo, 16);
        const uint32_t sv_hi1 = __shfl_down_sync(0xFFFFFFFFu, sv_hi, 16);
        if (lane == 0) {
          *reinterpret_cast<uint4*>(kksc) = make_uint4(sk_lo, sk_lo1, sk_hi, sk_hi1);
          *reinterpret_cast<uint4*>(kvsc) = make_uint4(sv_lo, sv_lo1, sv_hi, sv_hi1);
        }
      } else if (lane == 0 || lane == 16) {
        const int idx = lane >> 4;
        reinterpret_cast<uint32_t*>(kksc)[idx]     = sk_lo;
        reinterpret_cast<uint32_t*>(kksc)[2 + idx] = sk_hi;
        reinterpret_cast<uint32_t*>(kvsc)[idx]     = sv_lo;
        reinterpret_cast<uint32_t*>(kvsc)[2 + idx] = sv_hi;
      }
    } else if ((lane & 3) == 0) {
      const int blk_lo = lane >> 2;
      kksc[blk_lo]     = ksc_lo_b;
      kksc[8 + blk_lo] = ksc_hi_b;
      kvsc[blk_lo]     = vsc_lo_b;
      kvsc[8 + blk_lo] = vsc_hi_b;
    }
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  // 8-warp path (also general fallback for arbitrary hd <= 256, rotary_dim, or unaligned pointers).
  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];
  __shared__ float smem_v[8];

  // Prefetch immutable norm weight & compute RoPE trig ahead of PDL wait.
  const float nw_d = (d < hd) ? __ldg(nw + d) : 0.0f;
  const int half_rot = rotary_dim >> 1;
  float sn_r = 0.0f, cs_r = 1.0f;
  if (d < rotary_dim) {
    const int rot_i = (d < half_rot) ? d : (d - half_rot);
    st_rope_sincos_yarn(rope_pos, rot_i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn_r, cs_r);
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  const float v = (d < hd)
      ? (is_q ? (q_full_bf ? __bfloat162float(__ldg(q_full_bf + q_off + d)) : __ldg(q_full + q_off + d))
              : (k_in_bf   ? __bfloat162float(__ldg(k_in_bf   + k_off + d)) : __ldg(k_in   + k_off + d)))
      : 0.0f;
  // [v16] Prefetch v_in BEFORE RMSNorm + RoPE on KV CTAs to completely hide L2/DRAM latency.
  const float vv = (!is_q && d < hd)
      ? (v_in_bf ? __bfloat162float(__ldg(v_in_bf + k_off + d)) : __ldg(v_in + k_off + d))
      : 0.0f;
  float sq = warp_reduce_sum(v * v);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw_d;
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  if (d < half_rot) {
    out_v = s_vec[d] * cs_r - s_vec[d + half_rot] * sn_r;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    out_v = s_vec[i] * sn_r + s_vec[d] * cs_r;
  }

  if (is_q) {
    if (d < hd) {
      const float msc = st_yarn_mscale(eff_yarn);
      q_rot_out[qrot_base + d] = out_v * msc;
    }
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  float ak = fabsf(out_v);
  float av = fabsf(vv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
  }
  if (lane == 0) { smem[wid] = ak; smem_v[wid] = av; }
  __syncthreads();
  if (d == 0) {
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mk = fmaxf(mk, smem[w]); mv = fmaxf(mv, smem_v[w]); }
    const float ks = fmaxf(mk * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float vs = fmaxf(mv * (1.0f / (6.0f * 448.0f)), 1e-12f);
    smem[0] = 1.0f / ks;
    smem[1] = ks;
    smem_v[0] = 1.0f / vs;
    smem_v[1] = vs;
    const size_t sc_off = static_cast<size_t>(slot) * kv_sc_seq_stride + sc_layer_off + tk_h;
    kv_ks_pool[sc_off] = ks;
    kv_vs_pool[sc_off] = vs;
  }
  __syncthreads();

  float gk = fabsf(out_v);
  float gv = fabsf(vv);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    gk = fmaxf(gk, __shfl_xor_sync(0xFFFFFFFFu, gk, off));
    gv = fmaxf(gv, __shfl_xor_sync(0xFFFFFFFFu, gv, off));
  }
  const uint8_t ksc_b = float_to_fp8_e4m3_dev(gk * (1.0f / 6.0f) * smem[0]);
  const uint8_t vsc_b = float_to_fp8_e4m3_dev(gv * (1.0f / 6.0f) * smem_v[0]);
  const float k_sc_real = fp8_e4m3_to_fp32(ksc_b) * smem[1];
  const float v_sc_real = fp8_e4m3_to_fp32(vsc_b) * smem_v[1];
  const float kn = (k_sc_real > 0.0f) ? (out_v / k_sc_real) : 0.0f;
  const float vn = (v_sc_real > 0.0f) ? (vv / v_sc_real) : 0.0f;
  const float kn_hi = __shfl_xor_sync(0xFFFFFFFFu, kn, 1);
  const float vn_hi = __shfl_xor_sync(0xFFFFFFFFu, vn, 1);

  // [v16] Coalesced uint4/uint32_t NVFP4 KV & block-scale stores (replaces 1-byte STG.E.U8).
  const uint32_t kb = ((d & 1) == 0 && d < hd) ? static_cast<uint32_t>(float2_to_fp4x2_dev(kn, kn_hi)) : 0u;
  const uint32_t vb = ((d & 1) == 0 && d < hd) ? static_cast<uint32_t>(float2_to_fp4x2_dev(vn, vn_hi)) : 0u;
  const uint32_t kb1 = __shfl_down_sync(0xFFFFFFFFu, kb, 2);
  const uint32_t kb2 = __shfl_down_sync(0xFFFFFFFFu, kb, 4);
  const uint32_t kb3 = __shfl_down_sync(0xFFFFFFFFu, kb, 6);
  const uint32_t vb1 = __shfl_down_sync(0xFFFFFFFFu, vb, 2);
  const uint32_t vb2 = __shfl_down_sync(0xFFFFFFFFu, vb, 4);
  const uint32_t vb3 = __shfl_down_sync(0xFFFFFFFFu, vb, 6);
  const uint32_t kw = kb | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
  const uint32_t vw = vb | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
  const uintptr_t kv_align =
      reinterpret_cast<uintptr_t>(kv_k_pool + kv_base) | reinterpret_cast<uintptr_t>(kv_v_pool + kv_base);
  if ((kv_align & 15u) == 0u && (hd & 31) == 0) {
    const uint32_t kw1 = __shfl_sync(0xFFFFFFFFu, kw, 8);
    const uint32_t kw2 = __shfl_sync(0xFFFFFFFFu, kw, 16);
    const uint32_t kw3 = __shfl_sync(0xFFFFFFFFu, kw, 24);
    const uint32_t vw1 = __shfl_sync(0xFFFFFFFFu, vw, 8);
    const uint32_t vw2 = __shfl_sync(0xFFFFFFFFu, vw, 16);
    const uint32_t vw3 = __shfl_sync(0xFFFFFFFFu, vw, 24);
    if (lane == 0 && d < hd) {
      *reinterpret_cast<uint4*>(kv_k_pool + kv_base + (d >> 1)) = make_uint4(kw, kw1, kw2, kw3);
      *reinterpret_cast<uint4*>(kv_v_pool + kv_base + (d >> 1)) = make_uint4(vw, vw1, vw2, vw3);
    }
  } else if ((kv_align & 3u) == 0u && (hd & 7) == 0) {
    if ((d & 7) == 0 && d < hd) {
      *reinterpret_cast<uint32_t*>(kv_k_pool + kv_base + (d >> 1)) = kw;
      *reinterpret_cast<uint32_t*>(kv_v_pool + kv_base + (d >> 1)) = vw;
    }
  } else if (d < hd && (d & 1) == 0) {
    kv_k_pool[kv_base + (d >> 1)] = static_cast<uint8_t>(kb);
    kv_v_pool[kv_base + (d >> 1)] = static_cast<uint8_t>(vb);
  }

  const uintptr_t bsc_align =
      reinterpret_cast<uintptr_t>(kv_ksc_pool + bsc_base) | reinterpret_cast<uintptr_t>(kv_vsc_pool + bsc_base);
  if (hd == 256 && (bsc_align & 3u) == 0u) {
    const uint32_t ksc_hi = __shfl_down_sync(0xFFFFFFFFu, static_cast<uint32_t>(ksc_b), 16);
    const uint32_t vsc_hi = __shfl_down_sync(0xFFFFFFFFu, static_cast<uint32_t>(vsc_b), 16);
    uint16_t* s_ksc = reinterpret_cast<uint16_t*>(s_vec);
    uint16_t* s_vsc = s_ksc + 8;
    if (lane == 0) {
      s_ksc[wid] = static_cast<uint16_t>(static_cast<uint32_t>(ksc_b) | (ksc_hi << 8));
      s_vsc[wid] = static_cast<uint16_t>(static_cast<uint32_t>(vsc_b) | (vsc_hi << 8));
    }
    __syncthreads();
    if (d < 4) {
      reinterpret_cast<uint32_t*>(kv_ksc_pool + bsc_base)[d] = reinterpret_cast<const uint32_t*>(s_ksc)[d];
      reinterpret_cast<uint32_t*>(kv_vsc_pool + bsc_base)[d] = reinterpret_cast<const uint32_t*>(s_vsc)[d];
    }
  } else if (d < hd && (d & 15) == 0) {
    kv_ksc_pool[bsc_base + (d >> 4)] = ksc_b;
    kv_vsc_pool[bsc_base + (d >> 4)] = vsc_b;
  }
  if constexpr (USE_PDL) strata_pdl_launch_dependents();
}

__global__ __launch_bounds__(256)
void k_kv_copy_slots_nvfp4(uint8_t* __restrict__ kv_k, uint8_t* __restrict__ kv_v,
                           uint8_t* __restrict__ kv_ksc, uint8_t* __restrict__ kv_vsc,
                           float* __restrict__ kv_ks, float* __restrict__ kv_vs,
                           const int32_t* __restrict__ d_pos0, int32_t src_off, int32_t dst_off,
                           int32_t count, int32_t stride_bytes, int32_t bsc_stride, int32_t Hkv) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int32_t pos0 = *d_pos0;
  if (i < stride_bytes) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * stride_bytes + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * stride_bytes + i;
      kv_k[d] = kv_k[s];
      kv_v[d] = kv_v[s];
    }
  }
  if (i < bsc_stride) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * bsc_stride + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * bsc_stride + i;
      kv_ksc[d] = kv_ksc[s];
      kv_vsc[d] = kv_vsc[s];
    }
  }
  if (i < Hkv) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * Hkv + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * Hkv + i;
      kv_ks[d] = kv_ks[s];
      kv_vs[d] = kv_vs[s];
    }
  }
}

// Phase 4: Device-driven NVFP4 KV (+ QSA raw-K ring) compaction for on-device StairCut alt-branch wins!
// Early-exits in 1 cycle when *d_alt_start <= 0 || *d_alt_cnt <= 0.
__global__ __launch_bounds__(256)
void k_kv_copy_slots_nvfp4_dev(
    uint8_t* __restrict__ kv_k_pool, uint8_t* __restrict__ kv_v_pool,
    uint8_t* __restrict__ kv_ksc_pool, uint8_t* __restrict__ kv_vsc_pool,
    float* __restrict__ kv_ks_pool, float* __restrict__ kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_alt_start,
    const int32_t* __restrict__ d_alt_cnt,
    int32_t stride_bytes, int32_t bsc_stride, int32_t Hkv,
    __half* __restrict__ b_qsa_raw_k = nullptr,
    int32_t qsa_n_full = 0, int32_t qsa_fi = 0) {
  const int32_t src_raw = d_alt_start ? *d_alt_start : 0;
  const int32_t src_off = src_raw & 0xFFFF;
  const int32_t dst_off = ((src_raw >> 16) & 0xFF) + 1;
  const int32_t count   = d_alt_cnt   ? *d_alt_cnt   : 0;
  if (src_off <= 0 || count <= 0) return;
  const int32_t slot = d_slot_ids ? d_slot_ids[0] : 0;
  if (slot < 0) return;
  const int32_t pos0 = d_pos0[0];
  const int i = blockIdx.x * 256 + threadIdx.x;
  const size_t kvo  = static_cast<size_t>(slot) * kv_seq_stride + layer_off;
  const size_t bsco = static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
  const size_t sco  = static_cast<size_t>(slot) * kv_sc_seq_stride + sc_layer_off;
  uint8_t* kk   = kv_k_pool   + kvo;
  uint8_t* kv   = kv_v_pool   + kvo;
  uint8_t* kksc = kv_ksc_pool + bsco;
  uint8_t* kvsc = kv_vsc_pool + bsco;
  float*   kks  = kv_ks_pool  + sco;
  float*   kvs  = kv_vs_pool  + sco;
  if (i < stride_bytes) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * stride_bytes + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * stride_bytes + i;
      kk[d] = kk[s];
      kv[d] = kv[s];
    }
  }
  if (i < bsc_stride) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * bsc_stride + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * bsc_stride + i;
      kksc[d] = kksc[s];
      kvsc[d] = kvsc[s];
    }
  }
  if (i < Hkv) {
    for (int j = 0; j < count; ++j) {
      const size_t s = static_cast<size_t>(pos0 + src_off + j) * Hkv + i;
      const size_t d = static_cast<size_t>(pos0 + dst_off + j) * Hkv + i;
      kks[d] = kks[s];
      kvs[d] = kvs[s];
    }
  }
  if (b_qsa_raw_k != nullptr && qsa_n_full > 0 && i < 128) {
    constexpr int32_t kRing = 16;
    const size_t sl_off = (static_cast<size_t>(slot) * qsa_n_full + qsa_fi) * kRing;
    for (int j = 0; j < count; ++j) {
      b_qsa_raw_k[(sl_off + static_cast<size_t>((pos0 + dst_off + j) & (kRing - 1))) * 128 + i] =
          b_qsa_raw_k[(sl_off + static_cast<size_t>((pos0 + src_off + j) & (kRing - 1))) * 128 + i];
    }
  }
}

template <bool BATCH_SEQS, bool USE_QSA = false, bool QSA_BY_SLOT = false>
__global__ __launch_bounds__(256)
void k_attn_gqa_splitk_stage1_nvfp4(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_base,
    const uint8_t* __restrict__ kv_v_base,
    const uint8_t* __restrict__ kv_ksc_base,
    const uint8_t* __restrict__ kv_vsc_base,
    const float* __restrict__ kv_ks_base,
    const float* __restrict__ kv_vs_base,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t n_splits,
    int32_t S, int32_t tree_alt_start,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ part_ml,
    float* __restrict__ part_o,
    float* __restrict__ ctx_out,
    Q8_1Mat ctx_q,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_qsa_sel_blks = nullptr,
    const int32_t* __restrict__ d_qsa_n_sel = nullptr,
    int32_t qsa_topk_blks = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const int32_t* __restrict__ d_qsa_tail0 = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  __shared__ float s_q[256];
  __shared__ float s_tile[32];
  __shared__ float s_meta[4];

  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int sp = blockIdx.z;
  const int kvh = qh / (Hq / Hkv);
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const int hd_half = hd >> 1;
  const int hd_blk  = hd >> 4;

  int32_t pos0 = 0;
  int32_t eff_len = 0;
  int32_t qsa_slot = 0;
  bool is_alt = false;
  int32_t alt_gap = 0;
  int32_t alt_parent = 0;
  const uint8_t* kv_k_cache = kv_k_base;
  const uint8_t* kv_v_cache = kv_v_base;
  const uint8_t* kv_ksc = kv_ksc_base;
  const uint8_t* kv_vsc = kv_vsc_base;
  const float* kv_ks = kv_ks_base;
  const float* kv_vs = kv_vs_base;

  if constexpr (BATCH_SEQS) {
    const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
    if (bi < 0) {
      if (n_splits == 1) {
        if (tid < hd) {
          const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
          if (ctx_out) ctx_out[oi] = 0.0f;
          if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(0.0f);
        }
        if (ctx_q.q != nullptr && (tid & ~31) < hd) {
          const int blk_off = tid & ~31;
          const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
          const int nb32 = (Hq * hd) >> 5;
          quant32_warp(0.0f, lane, ctx_q.q + base + blk_off,
                       ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                       ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
        }
      }
      return;
    }
    const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    qsa_slot = slot;
    pos0 = d_pos_ptr[bi];
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (NVFP4)
    is_alt = st_tree_slot_branch(tas_raw, s, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (s - tas)) : (pos0 + s + 1);
    kv_k_cache = kv_k_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_v_cache = kv_v_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_ksc     = kv_ksc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_vsc     = kv_vsc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_ks      = kv_ks_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
    kv_vs      = kv_vs_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
  } else {
    pos0 = *d_pos_ptr;
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (NVFP4)
    is_alt = st_tree_slot_branch(tas_raw, m, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (m - tas)) : (pos0 + m + 1);
  }

  int32_t qsa_blk_toks = 0;
  int32_t qsa_tail0 = 0;
  int32_t work_len = eff_len;
  const int32_t* qsa_sel = nullptr;
  if constexpr (USE_QSA) {
    const int32_t qsa_row = (BATCH_SEQS && QSA_BY_SLOT) ? qsa_slot : m;
    int32_t qsa_n_sel = (qsa_row >= 0 && d_qsa_sel_blks != nullptr && d_qsa_n_sel != nullptr)
                            ? d_qsa_n_sel[qsa_row]
                            : -1;
    if (qsa_n_sel >= 0) {
      // For StairCut alt tokens, scored blocks are strictly <= pos0 + alt_parent (disjoint from main branch!).
      const int32_t qsa_blk_lim = is_alt ? (pos0 + alt_parent + 1) : eff_len;
      int32_t t0 = (qsa_blk_lim >> 2) << 2;
      if (d_qsa_tail0 != nullptr) {
        const int32_t t0_snap = d_qsa_tail0[qsa_row];
        if (t0_snap >= 0 && t0_snap <= qsa_blk_lim) t0 = t0_snap;
        else qsa_n_sel = -1;
      }
      if (qsa_n_sel >= 0) {
        qsa_blk_toks = (qsa_n_sel << 2);
        qsa_tail0 = t0;
        work_len = qsa_blk_toks + (eff_len - qsa_tail0);
        qsa_sel = d_qsa_sel_blks + static_cast<size_t>(qsa_row) * qsa_topk_blks;
      }
    }
  }
  auto map_lt = [&](int32_t lt) -> int32_t {
    if constexpr (USE_QSA) {
      if (qsa_sel != nullptr) {
        if (lt < qsa_blk_toks) return (qsa_sel[lt >> 2] << 2) + (lt & 3);
        const int32_t raw_lt = qsa_tail0 + (lt - qsa_blk_toks);
        return (is_alt && raw_lt > pos0 + alt_parent) ? (raw_lt + alt_gap) : raw_lt;
      }
    }
    return (is_alt && lt > pos0 + alt_parent) ? (lt + alt_gap) : lt;
  };

  const int32_t chunk = (work_len + n_splits - 1) / n_splits;
  const int32_t lt_beg = sp * chunk;
  const int32_t lt_end = min(work_len, lt_beg + chunk);

  if (lt_beg >= lt_end) {
    if (n_splits > 1 && tid == 0) {
      const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
      part_ml[pidx * 2 + 0] = -1e30f;
      part_ml[pidx * 2 + 1] = 0.0f;
    }
    return;
  }

  const float* q = q_rot + static_cast<size_t>(m) * (Hq * hd) + qh * hd;
  if (tid < hd) s_q[tid] = __ldg(q + tid);
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(hd));
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  float m_run = -1e30f;
  float l_run = 0.0f;
  float o_run = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  const int byte_off = tid >> 1;
  const int is_hi    = tid & 1;
  const int blk_off  = tid >> 4;

  for (int32_t lt0 = lt_beg; lt0 < lt_end; lt0 += 32) {
    const int32_t nt = min(32, lt_end - lt0);
    for (int k = wid; k < nt; k += 8) {
      const int32_t lt = lt0 + k;
      const int32_t t = map_lt(lt);
      const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
      const uint8_t* kt   = kv_k_cache + tk_h * hd_half;
      const uint8_t* ksct = kv_ksc     + tk_h * hd_blk;
      float dot = 0.0f;
      if (hd == 256) {
        const int d0 = lane << 3;
        const uint32_t ku = __ldg(reinterpret_cast<const uint32_t*>(kt + (lane << 2)));
        const float bsc = fp8_e4m3_to_fp32(__ldg(ksct + (lane >> 1)));
        const float2 k01 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku & 0xFFu));
        const float2 k23 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku >> 8) & 0xFFu));
        const float2 k45 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku >> 16) & 0xFFu));
        const float2 k67 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku >> 24));
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[d0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[d0 + 4]);
        dot = bsc * fmaf(q0.x, k01.x,
                    fmaf(q0.y, k01.y,
                    fmaf(q0.z, k23.x,
                    fmaf(q0.w, k23.y,
                    fmaf(q1.x, k45.x,
                    fmaf(q1.y, k45.y,
                    fmaf(q1.z, k67.x, q1.w * k67.y)))))));
      } else {
        for (int d = lane * 2; d < hd; d += 64) {
          const float2 kf = fp4x2_to_f2_dev(__ldg(kt + (d >> 1)));
          const float bsc = fp8_e4m3_to_fp32(__ldg(ksct + (d >> 4)));
          dot = fmaf(s_q[d], kf.x * bsc, fmaf(s_q[d + 1], kf.y * bsc, dot));
        }
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_tile[k] = dot * __ldg(kv_ks + tk_h) * scale;
    }
    __syncthreads();

    if (wid == 0) {
      float val = (lane < nt) ? s_tile[lane] : -1e30f;
      float m_tile = val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
      const float m_new = fmaxf(m_run, m_tile);
      float alpha = 0.0f;
      if (lane == 0 && m_run > -1e29f) {
        alpha = eval1_exp_bl_l1_nofb(is_neutr, m_run - m_new, exp_r, tbl, &ex, &tl);
      }
      alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
      float w = 0.0f;
      if (lane < nt) {
        w = eval1_exp_bl_l1_nofb(is_neutr, val - m_new, exp_r, tbl, &ex, &tl);
        const int32_t t = map_lt(lt0 + lane);
        s_tile[lane] = w * __ldg(kv_vs + static_cast<size_t>(t) * Hkv + kvh);
      }
      const float l_tile = warp_reduce_sum(w);
      if (lane == 0) {
        s_meta[0] = alpha;
        s_meta[1] = m_new;
        s_meta[2] = l_run * alpha + l_tile;
      }
    }
    __syncthreads();
    const float alpha = s_meta[0];
    m_run = s_meta[1];
    l_run = s_meta[2];

    if (tid < hd) {
      o_run *= alpha;
      int k = 0;
      for (; k + 3 < nt; k += 4) {
        const size_t h0 = static_cast<size_t>(map_lt(lt0 + k + 0)) * Hkv + kvh;
        const size_t h1 = static_cast<size_t>(map_lt(lt0 + k + 1)) * Hkv + kvh;
        const size_t h2 = static_cast<size_t>(map_lt(lt0 + k + 2)) * Hkv + kvh;
        const size_t h3 = static_cast<size_t>(map_lt(lt0 + k + 3)) * Hkv + kvh;
        const float2 f0 = fp4x2_to_f2_dev(__ldg(kv_v_cache + h0 * hd_half + byte_off));
        const float2 f1 = fp4x2_to_f2_dev(__ldg(kv_v_cache + h1 * hd_half + byte_off));
        const float2 f2 = fp4x2_to_f2_dev(__ldg(kv_v_cache + h2 * hd_half + byte_off));
        const float2 f3 = fp4x2_to_f2_dev(__ldg(kv_v_cache + h3 * hd_half + byte_off));
        const float s0 = fp8_e4m3_to_fp32(__ldg(kv_vsc + h0 * hd_blk + blk_off));
        const float s1 = fp8_e4m3_to_fp32(__ldg(kv_vsc + h1 * hd_blk + blk_off));
        const float s2 = fp8_e4m3_to_fp32(__ldg(kv_vsc + h2 * hd_blk + blk_off));
        const float s3 = fp8_e4m3_to_fp32(__ldg(kv_vsc + h3 * hd_blk + blk_off));
        o_run = fmaf(s_tile[k + 0] * s0, is_hi ? f0.y : f0.x,
                fmaf(s_tile[k + 1] * s1, is_hi ? f1.y : f1.x,
                fmaf(s_tile[k + 2] * s2, is_hi ? f2.y : f2.x,
                fmaf(s_tile[k + 3] * s3, is_hi ? f3.y : f3.x, o_run))));
      }
      for (; k < nt; ++k) {
        const size_t hk = static_cast<size_t>(map_lt(lt0 + k)) * Hkv + kvh;
        const float2 fk = fp4x2_to_f2_dev(__ldg(kv_v_cache + hk * hd_half + byte_off));
        const float sk = fp8_e4m3_to_fp32(__ldg(kv_vsc + hk * hd_blk + blk_off));
        o_run = fmaf(s_tile[k] * sk, is_hi ? fk.y : fk.x, o_run);
      }
    }
    __syncthreads();
  }

  if (n_splits == 1) {
    if (tid == 0) {
      s_meta[3] = is_neutr ? eval_fast_softmax_recip(tbl, l_run, eff_len, &ex, &tl) : (1.0f / l_run);
    }
    __syncthreads();
    const float inv_den = s_meta[3];
    float res = 0.0f;
    if (tid < hd) {
      const float g_raw = q_full[static_cast<size_t>(m) * (Hq * 2 * hd) + qh * (2 * hd) + hd + tid];
      const float gate = eval1_sigmoid_bl_l1_nofb(is_neutr, g_raw, sig_r, tbl, &ex, &tl);
      res = (o_run * inv_den) * gate;
      const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
      if (ctx_out) ctx_out[oi] = res;
      if (ctx_out_h) ctx_out_h[oi] = __float2half_rn(fminf(fmaxf(res, -65000.0f), 65000.0f));
    }
    if (ctx_q.q != nullptr && tid < hd) {
      const int nb32 = (Hq * hd) >> 5;
      const int blk_off_q = tid & ~31;
      const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
      quant32_warp(res, lane,
                   ctx_q.q + base + blk_off_q,
                   ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off_q) : nullptr,
                   ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off_q) >> 5));
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
  } else {
    if (is_neutr && wid == 0) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
    const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
    if (tid == 0) {
      part_ml[pidx * 2 + 0] = m_run;
      part_ml[pidx * 2 + 1] = l_run;
    }
    if (tid < hd) {
      part_o[pidx * hd + tid] = o_run;
    }
  }
}

// =============================================================================
// [Wave 15 / Lane W15-E] GQA-8 SMEM-Tiled NVFP4 Split-K Attention (hd == 256, Hq == Hkv * 8)
//   * Eliminates 8x redundant KV DRAM loads & dequant across G=8 Q-heads per KV head:
//     grid = dim3(Hkv, M, n_splits), block = 256 (8 warps = 8 Q-heads per KV head).
//   * Each warp wid (0..7) owns Q-head qh = kvh * 8 + wid; each lane (0..31) owns
//     8 consecutive dims d0 = lane*8 .. lane*8+7 held in registers (q0, q1, o0, o1).
//   * Cooperatively stages 16-token KV tiles into ~6.6 KiB bank-conflict-free SMEM
//     (plain __ldg, zero LDGSTS), pre-unpacking FP8 block scales once per KV head.
//   * All 8 warps execute QK dots, warp-parallel FlashAttention-2 tile online softmax,
//     and full 8-nibble/word V accumulation simultaneously with 0 register spills.
//   * 100% ABI-compatible with k_attn_gqa_splitk_stage1_nvfp4 & k_attn_gqa_splitk_merge.
//   * Precondition: hd == 256, Hq == Hkv * 8, and (n_splits > 1 || ctx_q.q == nullptr).
// =============================================================================
template <bool BATCH_SEQS, bool USE_QSA = false, bool QSA_BY_SLOT = false, bool USE_PDL = false, bool DYN_NS = false>
__global__ __launch_bounds__(256)
void k_attn_gqa8_splitk_stage1_nvfp4(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_base,
    const uint8_t* __restrict__ kv_v_base,
    const uint8_t* __restrict__ kv_ksc_base,
    const uint8_t* __restrict__ kv_vsc_base,
    const float* __restrict__ kv_ks_base,
    const float* __restrict__ kv_vs_base,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t n_splits,
    int32_t S, int32_t tree_alt_start,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ part_ml,
    float* __restrict__ part_o,
    float* __restrict__ ctx_out,
    Q8_1Mat ctx_q,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_qsa_sel_blks = nullptr,
    const int32_t* __restrict__ d_qsa_n_sel = nullptr,
    int32_t qsa_topk_blks = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const int32_t* __restrict__ d_qsa_tail0 = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  (void)hd;
  (void)ctx_q;
  __shared__ uint32_t s_k[16][32];
  __shared__ uint32_t s_v[16][32];
  __shared__ float    s_ksc[16][16];
  __shared__ float    s_vsc[16][16];
  __shared__ float    s_ks[16];
  __shared__ float    s_vs[16];
  __shared__ float    s_sc[8][16];

  const int kvh  = blockIdx.x;
  const int m    = blockIdx.y;
  const int sp   = blockIdx.z;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int qh   = (kvh << 3) + wid;
  const int d0   = lane << 3;

  int32_t pos0 = 0;
  int32_t eff_len = 0;
  int32_t qsa_slot = 0;
  bool is_alt = false;
  int32_t alt_gap = 0;
  int32_t alt_parent = 0;
  const uint8_t* kv_k_cache = kv_k_base;
  const uint8_t* kv_v_cache = kv_v_base;
  const uint8_t* kv_ksc = kv_ksc_base;
  const uint8_t* kv_vsc = kv_vsc_base;
  const float* kv_ks = kv_ks_base;
  const float* kv_vs = kv_vs_base;

  if constexpr (BATCH_SEQS) {
    const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
    if (bi < 0) {
      if (n_splits == 1) {
        const size_t oi = static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                          static_cast<size_t>(qh) * 256u + static_cast<size_t>(d0);
        if (ctx_out != nullptr) {
          const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(ctx_out + oi)     = z4;
          *reinterpret_cast<float4*>(ctx_out + oi + 4) = z4;
        }
        if (ctx_out_h != nullptr) {
          const __half2 h0 = __floats2half2_rn(0.0f, 0.0f);
          __half2* oh = reinterpret_cast<__half2*>(ctx_out_h + oi);
          oh[0] = h0; oh[1] = h0; oh[2] = h0; oh[3] = h0;
        }
      } else if (lane == 0) {
        const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
        part_ml[pidx * 2 + 0] = -1e30f;
        part_ml[pidx * 2 + 1] = 0.0f;
      }
      if constexpr (USE_PDL) strata_pdl_launch_dependents();
      return;
    }
    const int s    = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    qsa_slot = slot;
    pos0 = d_pos_ptr[bi];
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (NVFP4)
    is_alt = st_tree_slot_branch(tas_raw, s, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (s - tas)) : (pos0 + s + 1);
    kv_k_cache = kv_k_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_v_cache = kv_v_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_ksc     = kv_ksc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_vsc     = kv_vsc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_ks      = kv_ks_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
    kv_vs      = kv_vs_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
  } else {
    pos0 = *d_pos_ptr;
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (NVFP4)
    is_alt = st_tree_slot_branch(tas_raw, m, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (m - tas)) : (pos0 + m + 1);
  }

  // [v16] Dynamic in-kernel split count when !USE_QSA (1/4/ns); inactive splits exit immediately before PDL wait.
  const int32_t ns_eff = (DYN_NS && !USE_QSA) ? st_gqa_dyn_ns_eff(eff_len, n_splits) : n_splits;
  if constexpr (DYN_NS && !USE_QSA) {
    if (sp >= ns_eff) {
      if constexpr (USE_PDL) strata_pdl_launch_dependents();
      return;
    }
  }

  // Wait before reading any QSA/Q/KV outputs produced by upstream qk_norm_rope_store / QSA kernels.
  if constexpr (USE_PDL) strata_pdl_wait();

  int32_t qsa_blk_toks = 0;
  int32_t qsa_tail0 = 0;
  int32_t work_len = eff_len;
  const int32_t* qsa_sel = nullptr;
  if constexpr (USE_QSA) {
    const int32_t qsa_row = (BATCH_SEQS && QSA_BY_SLOT) ? qsa_slot : m;
    int32_t qsa_n_sel = (qsa_row >= 0 && d_qsa_sel_blks != nullptr && d_qsa_n_sel != nullptr)
                            ? d_qsa_n_sel[qsa_row]
                            : -1;
    if (qsa_n_sel >= 0) {
      const int32_t qsa_blk_lim = is_alt ? (pos0 + alt_parent + 1) : eff_len;
      int32_t t0 = (qsa_blk_lim >> 2) << 2;
      if (d_qsa_tail0 != nullptr) {
        const int32_t t0_snap = d_qsa_tail0[qsa_row];
        if (t0_snap >= 0 && t0_snap <= qsa_blk_lim) t0 = t0_snap;
        else qsa_n_sel = -1;
      }
      if (qsa_n_sel >= 0) {
        qsa_blk_toks = (qsa_n_sel << 2);
        qsa_tail0 = t0;
        work_len = qsa_blk_toks + (eff_len - qsa_tail0);
        qsa_sel = d_qsa_sel_blks + static_cast<size_t>(qsa_row) * qsa_topk_blks;
      }
    }
  }
  auto map_lt = [&](int32_t lt) -> int32_t {
    if constexpr (USE_QSA) {
      if (qsa_sel != nullptr) {
        if (lt < qsa_blk_toks) return (qsa_sel[lt >> 2] << 2) + (lt & 3);
        const int32_t raw_lt = qsa_tail0 + (lt - qsa_blk_toks);
        return (is_alt && raw_lt > pos0 + alt_parent) ? (raw_lt + alt_gap) : raw_lt;
      }
    }
    return (is_alt && lt > pos0 + alt_parent) ? (lt + alt_gap) : lt;
  };

  const int32_t chunk = (work_len + ns_eff - 1) / ns_eff;
  const int32_t lt_beg = sp * chunk;
  const int32_t lt_end = min(work_len, lt_beg + chunk);

  if (lt_beg >= lt_end) {
    if (ns_eff == 1) {
      const size_t oi = static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                        static_cast<size_t>(qh) * 256u + static_cast<size_t>(d0);
      if (ctx_out != nullptr) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(ctx_out + oi)     = z4;
        *reinterpret_cast<float4*>(ctx_out + oi + 4) = z4;
      }
      if (ctx_out_h != nullptr) {
        const __half2 h0 = __floats2half2_rn(0.0f, 0.0f);
        __half2* oh = reinterpret_cast<__half2*>(ctx_out_h + oi);
        oh[0] = h0; oh[1] = h0; oh[2] = h0; oh[3] = h0;
      }
    } else if (lane == 0) {
      const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
      part_ml[pidx * 2 + 0] = -1e30f;
      part_ml[pidx * 2 + 1] = 0.0f;
    }
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  const float* q_ptr = q_rot + static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                       static_cast<size_t>(qh) * 256u;
  const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr + d0));
  const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr + d0 + 4));

  const float scale = 0.0625f;  // exact rsqrtf(256.0f)
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);

  float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float m_run = -1e30f;
  float l_run = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  for (int32_t lt0 = lt_beg; lt0 < lt_end; lt0 += 16) {
    const int32_t nt = min(16, lt_end - lt0);
    // Cooperative 16-token KV tile load (all 8 warps load 1..2 tokens each)
    for (int t = wid; t < nt; t += 8) {
      const int32_t tk = map_lt(lt0 + t);
      const size_t tk_h = static_cast<size_t>(tk) * Hkv + kvh;
      s_k[t][lane] = __ldg(reinterpret_cast<const uint32_t*>(kv_k_cache + tk_h * 128u) + lane);
      s_v[t][lane] = __ldg(reinterpret_cast<const uint32_t*>(kv_v_cache + tk_h * 128u) + lane);
      if (lane < 16) {
        s_ksc[t][lane] = fp8_e4m3_to_fp32(__ldg(kv_ksc + tk_h * 16u + lane));
        s_vsc[t][lane] = fp8_e4m3_to_fp32(__ldg(kv_vsc + tk_h * 16u + lane));
      }
      if (lane == 0) {
        s_ks[t] = __ldg(kv_ks + tk_h) * scale;
        s_vs[t] = __ldg(kv_vs + tk_h);
      }
    }
    __syncthreads();

    // Pass 1: All 8 warps compute QK scores simultaneously (2-way overlapped LDS)
    int t = 0;
    for (; t + 1 < nt; t += 2) {
      const uint32_t ku0 = s_k[t + 0][lane];
      const uint32_t ku1 = s_k[t + 1][lane];
      const float bsc0 = s_ksc[t + 0][lane >> 1];
      const float bsc1 = s_ksc[t + 1][lane >> 1];
      const float2 k0_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku0 & 0xFFu));
      const float2 k0_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku0 >> 8) & 0xFFu));
      const float2 k0_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku0 >> 16) & 0xFFu));
      const float2 k0_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku0 >> 24));
      float dot0 = bsc0 * fmaf(q0.x, k0_01.x,
                          fmaf(q0.y, k0_01.y,
                          fmaf(q0.z, k0_23.x,
                          fmaf(q0.w, k0_23.y,
                          fmaf(q1.x, k0_45.x,
                          fmaf(q1.y, k0_45.y,
                          fmaf(q1.z, k0_67.x, q1.w * k0_67.y)))))));
      const float2 k1_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku1 & 0xFFu));
      const float2 k1_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku1 >> 8) & 0xFFu));
      const float2 k1_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku1 >> 16) & 0xFFu));
      const float2 k1_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku1 >> 24));
      float dot1 = bsc1 * fmaf(q0.x, k1_01.x,
                          fmaf(q0.y, k1_01.y,
                          fmaf(q0.z, k1_23.x,
                          fmaf(q0.w, k1_23.y,
                          fmaf(q1.x, k1_45.x,
                          fmaf(q1.y, k1_45.y,
                          fmaf(q1.z, k1_67.x, q1.w * k1_67.y)))))));
      dot0 = warp_reduce_sum(dot0);
      dot1 = warp_reduce_sum(dot1);
      if (lane == 0) {
        s_sc[wid][t + 0] = dot0 * s_ks[t + 0];
        s_sc[wid][t + 1] = dot1 * s_ks[t + 1];
      }
    }
    if (t < nt) {
      const uint32_t ku = s_k[t][lane];
      const float bsc = s_ksc[t][lane >> 1];
      const float2 k01 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku & 0xFFu));
      const float2 k23 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku >> 8) & 0xFFu));
      const float2 k45 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku >> 16) & 0xFFu));
      const float2 k67 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku >> 24));
      float dot = bsc * fmaf(q0.x, k01.x,
                        fmaf(q0.y, k01.y,
                        fmaf(q0.z, k23.x,
                        fmaf(q0.w, k23.y,
                        fmaf(q1.x, k45.x,
                        fmaf(q1.y, k45.y,
                        fmaf(q1.z, k67.x, q1.w * k67.y)))))));
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_sc[wid][t] = dot * s_ks[t];
    }
    __syncwarp();

    // Warp-parallel tile online softmax (each warp owns s_sc[wid][0..15], zero __syncthreads!)
    {
      const float val = (lane < nt) ? s_sc[wid][lane] : -1e30f;
      float m_tile = val;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
      }
      m_tile = __shfl_sync(0xFFFFFFFFu, m_tile, 0);
      const float m_new = fmaxf(m_run, m_tile);
      float alpha = 0.0f;
      if (lane == 0 && m_run > -1e29f) {
        alpha = eval1_exp_flat_l1_nofb(is_neutr, m_run - m_new, exp_r, tbl, &ex, &tl);
      }
      alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
      float w = 0.0f;
      if (lane < nt) {
        w = eval1_exp_flat_l1_nofb(is_neutr, val - m_new, exp_r, tbl, &ex, &tl);
        s_sc[wid][lane] = w * s_vs[lane];
      }
      const float l_tile = warp_reduce_sum(w);
      m_run = m_new;
      l_run = l_run * alpha + l_tile;
      o0.x *= alpha; o0.y *= alpha; o0.z *= alpha; o0.w *= alpha;
      o1.x *= alpha; o1.y *= alpha; o1.z *= alpha; o1.w *= alpha;
    }
    __syncwarp();

    // Pass 2: Full 8-nibble/word V accumulation across all 8 warps simultaneously
    int tv = 0;
    for (; tv + 1 < nt; tv += 2) {
      const uint32_t vu0 = s_v[tv + 0][lane];
      const uint32_t vu1 = s_v[tv + 1][lane];
      const float ws0 = s_sc[wid][tv + 0] * s_vsc[tv + 0][lane >> 1];
      const float ws1 = s_sc[wid][tv + 1] * s_vsc[tv + 1][lane >> 1];
      const float2 v0_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu0 & 0xFFu));
      const float2 v0_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu0 >> 8) & 0xFFu));
      const float2 v0_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu0 >> 16) & 0xFFu));
      const float2 v0_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu0 >> 24));
      o0.x = fmaf(ws0, v0_01.x, o0.x);
      o0.y = fmaf(ws0, v0_01.y, o0.y);
      o0.z = fmaf(ws0, v0_23.x, o0.z);
      o0.w = fmaf(ws0, v0_23.y, o0.w);
      o1.x = fmaf(ws0, v0_45.x, o1.x);
      o1.y = fmaf(ws0, v0_45.y, o1.y);
      o1.z = fmaf(ws0, v0_67.x, o1.z);
      o1.w = fmaf(ws0, v0_67.y, o1.w);
      const float2 v1_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu1 & 0xFFu));
      const float2 v1_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu1 >> 8) & 0xFFu));
      const float2 v1_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu1 >> 16) & 0xFFu));
      const float2 v1_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu1 >> 24));
      o0.x = fmaf(ws1, v1_01.x, o0.x);
      o0.y = fmaf(ws1, v1_01.y, o0.y);
      o0.z = fmaf(ws1, v1_23.x, o0.z);
      o0.w = fmaf(ws1, v1_23.y, o0.w);
      o1.x = fmaf(ws1, v1_45.x, o1.x);
      o1.y = fmaf(ws1, v1_45.y, o1.y);
      o1.z = fmaf(ws1, v1_67.x, o1.z);
      o1.w = fmaf(ws1, v1_67.y, o1.w);
    }
    if (tv < nt) {
      const uint32_t vu = s_v[tv][lane];
      const float ws = s_sc[wid][tv] * s_vsc[tv][lane >> 1];
      const float2 v01 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu & 0xFFu));
      const float2 v23 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu >> 8) & 0xFFu));
      const float2 v45 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu >> 16) & 0xFFu));
      const float2 v67 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu >> 24));
      o0.x = fmaf(ws, v01.x, o0.x);
      o0.y = fmaf(ws, v01.y, o0.y);
      o0.z = fmaf(ws, v23.x, o0.z);
      o0.w = fmaf(ws, v23.y, o0.w);
      o1.x = fmaf(ws, v45.x, o1.x);
      o1.y = fmaf(ws, v45.y, o1.y);
      o1.z = fmaf(ws, v67.x, o1.z);
      o1.w = fmaf(ws, v67.y, o1.w);
    }
    __syncthreads();
  }

  if (ns_eff == 1) {
    float inv_den = 0.0f;
    if (lane == 0) {
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, l_run, eff_len, &ex, &tl) : (1.0f / l_run);
    }
    inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    const float* g_ptr = q_full + static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 512u) +
                         static_cast<size_t>(qh) * 512u + 256u + static_cast<size_t>(d0);
    float4 r0, r1;
    {
      const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
      float gv0[4] = {g0.x, g0.y, g0.z, g0.w};
      eval4_sigmoid_flat_l1_nofb(is_neutr, gv0, sig_r, tbl, &ex, &tl);
      r0.x = (o0.x * inv_den) * gv0[0];
      r0.y = (o0.y * inv_den) * gv0[1];
      r0.z = (o0.z * inv_den) * gv0[2];
      r0.w = (o0.w * inv_den) * gv0[3];
    }
    {
      const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
      float gv1[4] = {g1.x, g1.y, g1.z, g1.w};
      eval4_sigmoid_flat_l1_nofb(is_neutr, gv1, sig_r, tbl, &ex, &tl);
      r1.x = (o1.x * inv_den) * gv1[0];
      r1.y = (o1.y * inv_den) * gv1[1];
      r1.z = (o1.z * inv_den) * gv1[2];
      r1.w = (o1.w * inv_den) * gv1[3];
    }
    const size_t oi_base = static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                           static_cast<size_t>(qh) * 256u + static_cast<size_t>(d0);
    if (ctx_out != nullptr) {
      *reinterpret_cast<float4*>(ctx_out + oi_base)     = r0;
      *reinterpret_cast<float4*>(ctx_out + oi_base + 4) = r1;
    }
    if (ctx_out_h != nullptr) {
      auto clamp_h = [](float v) -> float { return fminf(fmaxf(v, -65000.0f), 65000.0f); };
      __half2* oh = reinterpret_cast<__half2*>(ctx_out_h + oi_base);
      oh[0] = __floats2half2_rn(clamp_h(r0.x), clamp_h(r0.y));
      oh[1] = __floats2half2_rn(clamp_h(r0.z), clamp_h(r0.w));
      oh[2] = __floats2half2_rn(clamp_h(r1.x), clamp_h(r1.y));
      oh[3] = __floats2half2_rn(clamp_h(r1.z), clamp_h(r1.w));
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
  } else {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
    const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
    if (lane == 0) {
      part_ml[pidx * 2 + 0] = m_run;
      part_ml[pidx * 2 + 1] = l_run;
    }
    *reinterpret_cast<float4*>(part_o + pidx * 256u + d0)     = o0;
    *reinterpret_cast<float4*>(part_o + pidx * 256u + d0 + 4) = o1;
  }
}

#if !defined(STRATA_HIP_AMD)
// [V17.3] Fast bit-exact NVFP4 u32 -> 4x __half2 unpack:
// - sm_80..sm_88 (Ampere/3090): 14-op zero-LUT zero-HMUL2 PRMT register table (exact for all 16 E2M1 nibbles).
// - sm_89 (Ada/4090) & sm_120a/sm_121a (Blackwell): delegates to dequant_nvfp4_u32_to_h2x4_for_scale.
__device__ __forceinline__ void st_dequant_nvfp4_u32_to_h2x4_for_scale(
    uint32_t q, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  // Exact FP16 high bytes for E2M1 magnitudes 0..7: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} (all low bytes == 0x00).
  constexpr uint32_t kT0 = 0x3E3C3800u;
  constexpr uint32_t kT1 = 0x46444240u;
  uint32_t hb0 = __byte_perm(kT0, kT1, q & 0x7777u);
  uint32_t hb1 = __byte_perm(kT0, kT1, (q >> 16) & 0x7777u);
  const uint32_t se = (q << 4) & 0x80808080u;
  const uint32_t so = q & 0x80808080u;
  hb0 |= __byte_perm(se, so, 0x5140u);
  hb1 |= __byte_perm(se, so, 0x7362u);
  const uint32_t u0 = __byte_perm(hb0, 0u, 0x1404u);
  const uint32_t u1 = __byte_perm(hb0, 0u, 0x3424u);
  const uint32_t u2 = __byte_perm(hb1, 0u, 0x1404u);
  const uint32_t u3 = __byte_perm(hb1, 0u, 0x3424u);
  h0 = *reinterpret_cast<const __half2*>(&u0);
  h1 = *reinterpret_cast<const __half2*>(&u1);
  h2 = *reinterpret_cast<const __half2*>(&u2);
  h3 = *reinterpret_cast<const __half2*>(&u3);
#else
  dequant_nvfp4_u32_to_h2x4_for_scale(q, h0, h1, h2, h3);
#endif
}

// =============================================================================
// [V17.1/V17.3] M-Shared (BM=4, G=8 -> 32 Q-rows/CTA) Tensor-Core NVFP4 Split-K Attention
//   * Handles M = 1..16 (eliminating the M < 4 scalar fallback wall!), skips inactive
//     warp-row MMAs when M <= 2, software-pipelines both K and V global loads behind
//     Q-load / QK^T / PV MMAs (zero exposed DRAM latency), packs FP8 block-scale decode
//     in pairs via b32_fp8x2_scale_to_h2_pair, uses 128-bit STS.128 SMEM stores,
//     PRMT NVFP4->FP16 on sm_86, and 1-round eval1_exp_flat_l1_nofb (0.000000 KL).
//   * Grid: dim3(Hkv, (M + 3) >> 2, n_splits), Block: 256 (8 warps = 2 warp-rows x 4 warp-cols).
//   * Static SMEM: 39,956 B (39.02 KiB <= 44 KiB -> 2 CTAs/SM, 0 dynamic SMEM).
//   * Registers: 32 FP32 O-acc regs/thread (o_acc[8][4]) -> ~72-84 regs/thread, 0 B spills.
//   * Bit-exact FP16 NVFP4 dequant (fp4 * fp8_e4m3 has <=6 sig bits in [-10,10] exp),
//     per-row Q absmax normalization + per-row pw_max = max_t(w * vs) P normalization
//     -> 100% immune to FP16 overflow/underflow for any q_rot / kv_ks / kv_vs scale.
//   * 100% ABI-compatible with k_attn_gqa_splitk_merge<BATCH_SEQS, DYN_NS> (including
//     multi-branch st_tree_slot_branch causal mask, ragged d_tok_bi/d_tok_s, and DYN_NS
//     threshold straddling via ns_work = min_active(ns_eff_m)).
//   * Precondition: hd == 256, Hq == Hkv * 8, !USE_QSA, single-sequence tile (all active
//     tokens in [m_base..m_base+3] share the same slot and pos0).
// =============================================================================
struct StGqa8M4TokMeta {
  int32_t m_glob;
  int32_t bi;
  int32_t s;
  int32_t tas;      // -1 when !is_alt, else branch start (>= 1)
  int32_t tap;      // parent offset on main stem (>= 0)
  int32_t eff_len;
  int32_t ns_eff;
  int32_t valid;    // 1 if m_glob < M && bi >= 0, else 0
};

__device__ __forceinline__ bool st_gqa8_m4_kv_visible(
    int32_t tk, int32_t tk_end, int32_t pos0,
    int32_t s_tok, int32_t tas_tok, int32_t tap_tok) {
  if (tk >= tk_end) return false;
  if (tas_tok < 0) return tk <= pos0 + s_tok;
  return (tk <= pos0 + tap_tok) || (tk >= pos0 + tas_tok && tk <= pos0 + s_tok);
}

template <bool BATCH_SEQS, bool USE_PDL = false, bool DYN_NS = false>
__global__ __launch_bounds__(256, 2)
void k_attn_gqa8_mshared_tc_splitk_nvfp4(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_base,
    const uint8_t* __restrict__ kv_v_base,
    const uint8_t* __restrict__ kv_ksc_base,
    const uint8_t* __restrict__ kv_vsc_base,
    const float* __restrict__ kv_ks_base,
    const float* __restrict__ kv_vs_base,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_slot_ids,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd, int32_t n_splits,
    int32_t S, int32_t tree_alt_start,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ part_ml,
    float* __restrict__ part_o,
    float* __restrict__ ctx_out,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)hd;
  alignas(16) __shared__ __half s_q[32][256];      // 16,384 B (XOR-swizzled 16B chunks: c ^ (r & 7))
  alignas(16) __shared__ __half s_kv[32][256];     // 16,384 B (reused for K then V; same XOR swizzle)
  alignas(16) __shared__ float  s_scores[32][32];  //  4,096 B (float2 XOR-swizzled: (col>>1) ^ ((r&3)<<2))
  alignas(16) __shared__ __half s_p[32][32];       //  2,048 B (16B-chunk XOR-swizzled: c ^ ((r>>1)&3))
  alignas(16) __shared__ float  s_qsc[32];         //    128 B (per-row q_amax * 0.0625f)
  alignas(16) __shared__ float  s_ks[32];          //    128 B
  alignas(16) __shared__ float  s_vs[32];          //    128 B
  alignas(16) __shared__ float  s_m[32];           //    128 B
  alignas(16) __shared__ float  s_l[32];           //    128 B
  alignas(16) __shared__ float  s_alpha[32];       //    128 B
  alignas(16) __shared__ float  s_pwmax[32];       //    128 B
  alignas(16) __shared__ StGqa8M4TokMeta s_tok[4]; //    128 B
  alignas(16) __shared__ int32_t s_hdr[5];         //     20 B (pos0, slot, ns_work, ns_eff_max, max_phys_len)

  const int kvh    = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) << 2;
  const int sp     = static_cast<int>(blockIdx.z);
  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;

  if (tid == 0) {
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t pos0_v = 0;
    int32_t slot_v = 0;
    int32_t ns_work_v = n_splits;
    int32_t ns_max_v = 0;
    int32_t max_phys_v = 0;
    bool found_any = false;
    if constexpr (!BATCH_SEQS) {
      pos0_v = *d_pos_ptr;
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int32_t mg = m_base + mi;
      StGqa8M4TokMeta tm{};
      tm.m_glob = mg;
      tm.bi = -1;
      tm.tas = -1;
      tm.valid = 0;
      if (mg < M) {
        int32_t bi = 0;
        int32_t s_i = mg;
        if constexpr (BATCH_SEQS) {
          bi = d_tok_bi ? d_tok_bi[mg] : ((S > 1) ? (mg / S) : mg);
          s_i = d_tok_s ? d_tok_s[mg] : ((S > 1) ? (mg - bi * S) : 0);
        }
        tm.bi = bi;
        tm.s = s_i;
        if (bi >= 0) {
          if constexpr (BATCH_SEQS) {
            if (!found_any) {
              pos0_v = d_pos_ptr[bi];
              slot_v = d_slot_ids ? d_slot_ids[bi] : bi;
            }
          }
          int32_t tas = 0, tap = 0;
          const bool is_alt = st_tree_slot_branch(tas_raw, s_i, &tas, &tap);
          const int32_t eff_len = is_alt ? (pos0_v + (tap + 2) + (s_i - tas)) : (pos0_v + s_i + 1);
          const int32_t ns_e = DYN_NS ? st_gqa_dyn_ns_eff(eff_len, n_splits) : n_splits;
          tm.tas = is_alt ? tas : -1;
          tm.tap = tap;
          tm.eff_len = eff_len;
          tm.ns_eff = ns_e;
          tm.valid = 1;
          if (!found_any || ns_e < ns_work_v) ns_work_v = ns_e;
          if (ns_e > ns_max_v) ns_max_v = ns_e;
          const int32_t phys_len = pos0_v + s_i + 1;
          if (phys_len > max_phys_v) max_phys_v = phys_len;
          found_any = true;
        }
      }
      s_tok[mi] = tm;
    }
    s_hdr[0] = pos0_v;
    s_hdr[1] = slot_v;
    s_hdr[2] = found_any ? ns_work_v : 0;
    s_hdr[3] = ns_max_v;
    s_hdr[4] = max_phys_v;
  }
  __syncthreads();

  const int32_t pos0         = s_hdr[0];
  const int32_t slot         = s_hdr[1];
  const int32_t ns_work      = s_hdr[2];
  const int32_t ns_eff_max   = s_hdr[3];
  const int32_t max_phys_len = s_hdr[4];

  // Dynamic in-kernel split count: inactive splits exit immediately before PDL wait.
  if constexpr (DYN_NS) {
    if (ns_work > 0 && sp >= ns_eff_max) {
      if constexpr (USE_PDL) strata_pdl_launch_dependents();
      return;
    }
  }

  const int32_t chunk  = (ns_work > 0) ? ((max_phys_len + ns_work - 1) / ns_work) : 0;
  const int32_t tk_beg = (ns_work > 0 && sp < ns_work) ? (sp * chunk) : max_phys_len;
  const int32_t tk_end = min(max_phys_len, tk_beg + chunk);

  // Empty split, all-padding tile, or DYN_NS boundary straddle split (ns_work <= sp < ns_eff_max).
  if (ns_work == 0 || sp >= ns_work || tk_beg >= tk_end) {
    for (int mi = 0; mi < 4; ++mi) {
      const int32_t mg = s_tok[mi].m_glob;
      if (mg >= M) continue;
      const bool is_pad = (s_tok[mi].valid == 0);
      const int32_t ns_e = is_pad ? n_splits : s_tok[mi].ns_eff;
      if (ns_e == 1) {
        if (sp == 0) {
          for (int gh = 0; gh < 8; ++gh) {
            const int qh = (kvh << 3) + gh;
            const size_t oi = static_cast<size_t>(mg) * (static_cast<size_t>(Hq) * 256u) +
                              static_cast<size_t>(qh) * 256u + static_cast<size_t>(tid);
            if (ctx_out != nullptr) ctx_out[oi] = 0.0f;
            if (ctx_out_h != nullptr) ctx_out_h[oi] = __float2half_rn(0.0f);
          }
        }
      } else if (sp < ns_e) {
        for (int gh = 0; gh < 8; ++gh) {
          const int qh = (kvh << 3) + gh;
          const size_t pidx = (static_cast<size_t>(mg) * Hq + qh) * n_splits + sp;
          if (tid == 0) {
            part_ml[pidx * 2 + 0] = -1e30f;
            part_ml[pidx * 2 + 1] = 0.0f;
          }
          part_o[pidx * 256u + tid] = 0.0f;
        }
      }
    }
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  const uint8_t* kv_k_cache = kv_k_base;
  const uint8_t* kv_v_cache = kv_v_base;
  const uint8_t* kv_ksc     = kv_ksc_base;
  const uint8_t* kv_vsc     = kv_vsc_base;
  const float*   kv_ks      = kv_ks_base;
  const float*   kv_vs      = kv_vs_base;
  if constexpr (BATCH_SEQS) {
    kv_k_cache = kv_k_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_v_cache = kv_v_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_ksc     = kv_ksc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_vsc     = kv_vsc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_ks      = kv_ks_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
    kv_vs      = kv_vs_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
  }

  // Wait before reading q_rot / KV outputs produced by upstream qk_norm_rope_store kernel.
  if constexpr (USE_PDL) strata_pdl_wait();

  // [V17.3] Prefetch Tile 0 K raw/bsc/ks/vs BEFORE Q-load so DRAM latency overlaps Q-load + absmax + sync!
  uint32_t k_raw[4];
  uint8_t  k_bsc[4];
  float    ks_cur = 0.0f;
  float    vs_cur = 0.0f;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t tk = tk_beg + wid + (it << 3);
    if (tk < tk_end) {
      const size_t tk_h = static_cast<size_t>(tk) * Hkv + kvh;
      k_raw[it] = __ldg(reinterpret_cast<const uint32_t*>(kv_k_cache + tk_h * 128u) + lane);
      k_bsc[it] = __ldg(kv_ksc + tk_h * 16u + (lane >> 1));
    } else {
      k_raw[it] = 0u;
      k_bsc[it] = 0u;
    }
  }
  if (wid == 0) {
    const int32_t tk = tk_beg + lane;
    if (tk < tk_end) {
      const size_t tk_h = static_cast<size_t>(tk) * Hkv + kvh;
      ks_cur = __ldg(kv_ks + tk_h);
      vs_cur = __ldg(kv_vs + tk_h);
    }
  }

  // Load 32 Q-rows (4 tokens x 8 GQA heads) -> per-row absmax normalized FP16 XOR-swizzled s_q[32][256].
  // Each warp wid (0..7) loads 4 rows belonging to token mi = wid >> 1.
  {
    const int mi_q = wid >> 1;
    const int gh_base = (wid & 1) << 2;
    const int32_t mg_q = s_tok[mi_q].m_glob;
    const bool valid_q = (s_tok[mi_q].valid != 0);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = (wid << 2) + j;
      uint4* dst4 = reinterpret_cast<uint4*>(&s_q[r][(lane ^ (r & 7)) << 3]);
      if (valid_q) {
        const int qh = (kvh << 3) + gh_base + j;
        const float* qp = q_rot + static_cast<size_t>(mg_q) * (static_cast<size_t>(Hq) * 256u) +
                          static_cast<size_t>(qh) * 256u + (lane << 3);
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
            fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float inv_qsc = 0.0f;
        if (lane == 0) {
          const float qsc = (amax > 1e-12f) ? amax : 1.0f;
          inv_qsc = (amax > 1e-12f) ? (1.0f / amax) : 0.0f;
          s_qsc[r] = qsc * 0.0625f;  // pre-multiplies exact rsqrtf(256.0f) = 0.0625f
        }
        inv_qsc = __shfl_sync(0xFFFFFFFFu, inv_qsc, 0);
        const __half2 qh0 = __floats2half2_rn(f0.x * inv_qsc, f0.y * inv_qsc);
        const __half2 qh1 = __floats2half2_rn(f0.z * inv_qsc, f0.w * inv_qsc);
        const __half2 qh2 = __floats2half2_rn(f1.x * inv_qsc, f1.y * inv_qsc);
        const __half2 qh3 = __floats2half2_rn(f1.z * inv_qsc, f1.w * inv_qsc);
        *dst4 = make_uint4(
            *reinterpret_cast<const uint32_t*>(&qh0),
            *reinterpret_cast<const uint32_t*>(&qh1),
            *reinterpret_cast<const uint32_t*>(&qh2),
            *reinterpret_cast<const uint32_t*>(&qh3));
      } else {
        if (lane == 0) s_qsc[r] = 0.0f;
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  if (tid < 32) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
  }
  __syncthreads();

  // Warp-tile coordinates: 2 warp-rows (wr: 16 Q-rows each) x 4 warp-cols (wc: 8 K-cols in QK^T, 64 D-cols in PV)
  const int wr     = wid >> 2;          // 0 or 1
  const int wc     = wid & 3;           // 0..3
  const int grp    = lane >> 2;         // 0..7 (GQA head offset gh)
  const int t4     = lane & 3;          // 0..3
  const int w_row0 = wr << 4;           // 0 or 16
  const int w_col0 = wc << 3;           // 0, 8, 16, 24
  const int r0     = w_row0 + grp;      // 0..7 or 16..23 (token mi0)
  const int r8     = r0 + 8;            // 8..15 or 24..31 (token mi8)
  const int mi0    = wr << 1;           // 0 or 2
  const int mi8    = mi0 + 1;           // 1 or 3

  const bool tm0_valid      = (s_tok[mi0].valid != 0);
  const bool tm8_valid      = (s_tok[mi8].valid != 0);
  const bool has_active_wr  = tm0_valid || tm8_valid;
  const float qsc0 = s_qsc[r0];
  const float qsc8 = s_qsc[r8];

  // Precomputed lane-invariant ldmatrix offsets
  const int q_ld_r      = w_row0 + (lane & 15);
  const int q_ld_c_off  = lane >> 4;
  const int k_ld_r      = w_col0 + (lane & 7);
  const int k_ld_c_off  = lane >> 3;
  const int p_ld_r      = q_ld_r;
  const int p_ld_c_off  = q_ld_c_off;
  const int v_ld_tk_off = lane & 15;
  const int v_ld_c_off  = lane >> 4;
  const int c2_swiz     = ((w_col0 + (t4 << 1)) >> 1) ^ ((r0 & 3) << 2);

  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  float ex = 0.0f, tl = 0.0f;

  // 32 FP32 output accumulator registers per thread (16 Q-rows x 64 D-cols per warp)
  float o_acc[8][4];
  #pragma unroll
  for (int dn = 0; dn < 8; ++dn) {
    o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
  }

  for (int32_t tk0 = tk_beg; tk0 < tk_end; tk0 += 32) {
    // -------------------------------------------------------------------------
    // Step 1: Dequant already-prefetched 32-token NVFP4 K -> s_kv (128-bit STS.128)
    // -------------------------------------------------------------------------
    {
      if (wid == 0) {
        s_ks[lane] = ks_cur;
        s_vs[lane] = vs_cur;
      }
      __half2 khs[4];
      b32_fp8x2_scale_to_h2_pair(
          static_cast<uint16_t>(k_bsc[0]) | (static_cast<uint16_t>(k_bsc[1]) << 8),
          khs[0], khs[1]);
      b32_fp8x2_scale_to_h2_pair(
          static_cast<uint16_t>(k_bsc[2]) | (static_cast<uint16_t>(k_bsc[3]) << 8),
          khs[2], khs[3]);
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int tk_loc = wid + (it << 3);
        uint4* d4 = reinterpret_cast<uint4*>(&s_kv[tk_loc][(lane ^ (tk_loc & 7)) << 3]);
        if (tk0 + tk_loc < tk_end) {
          __half2 h0, h1, h2, h3;
          st_dequant_nvfp4_u32_to_h2x4_for_scale(k_raw[it], h0, h1, h2, h3);
          h0 = __hmul2(h0, khs[it]);
          h1 = __hmul2(h1, khs[it]);
          h2 = __hmul2(h2, khs[it]);
          h3 = __hmul2(h3, khs[it]);
          *d4 = make_uint4(
              *reinterpret_cast<const uint32_t*>(&h0),
              *reinterpret_cast<const uint32_t*>(&h1),
              *reinterpret_cast<const uint32_t*>(&h2),
              *reinterpret_cast<const uint32_t*>(&h3));
        } else {
          *d4 = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Step 2: Hoist V global loads BEFORE QK^T MMAs (overlaps V DRAM with QK^T + Softmax!)
    // -------------------------------------------------------------------------
    uint32_t v_raw[4];
    uint8_t  v_bsc[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int tk_loc = wid + (it << 3);
      const int32_t tk = tk0 + tk_loc;
      if (tk < tk_end) {
        const size_t tk_h = static_cast<size_t>(tk) * Hkv + kvh;
        v_raw[it] = __ldg(reinterpret_cast<const uint32_t*>(kv_v_cache + tk_h * 128u) + lane);
        v_bsc[it] = __ldg(kv_vsc + tk_h * 16u + (lane >> 1));
      } else {
        v_raw[it] = 0u;
        v_bsc[it] = 0u;
      }
    }

    if (has_active_wr) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      #pragma unroll
      for (int c0 = 0; c0 < 32; c0 += 4) {
        uint32_t kb0, kb1, kb2, kb3;
        st_ldmatrix_x4(kb0, kb1, kb2, kb3,
                       &s_kv[k_ld_r][((c0 + k_ld_c_off) ^ (k_ld_r & 7)) << 3]);
        {
          uint32_t qa0, qa1, qa2, qa3;
          st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                         &s_q[q_ld_r][((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3]);
          st_mma_m16n8k16_f16_f32(s0, s1, s2, s3, qa0, qa1, qa2, qa3, kb0, kb1);
        }
        {
          uint32_t qa0, qa1, qa2, qa3;
          st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                         &s_q[q_ld_r][((c0 + 2 + q_ld_c_off) ^ (q_ld_r & 7)) << 3]);
          st_mma_m16n8k16_f16_f32(s0, s1, s2, s3, qa0, qa1, qa2, qa3, kb2, kb3);
        }
      }
      const int col0 = w_col0 + (t4 << 1);
      const int col1 = col0 + 1;
      const float ks0 = s_ks[col0];
      const float ks1 = s_ks[col1];
      const bool all_pre_pos0 = (tk0 + 31 < tk_end) && (tk0 + 31 <= pos0);

      float sc00 = -1e30f, sc01 = -1e30f, sc80 = -1e30f, sc81 = -1e30f;
      if (all_pre_pos0) {
        if (tm0_valid) {
          sc00 = (s0 * qsc0) * ks0;
          sc01 = (s1 * qsc0) * ks1;
        }
        if (tm8_valid) {
          sc80 = (s2 * qsc8) * ks0;
          sc81 = (s3 * qsc8) * ks1;
        }
      } else {
        const int32_t tk_c0 = tk0 + col0;
        const int32_t tk_c1 = tk0 + col1;
        if (tm0_valid) {
          const int32_t tm0_s   = s_tok[mi0].s;
          const int32_t tm0_tas = s_tok[mi0].tas;
          const int32_t tm0_tap = s_tok[mi0].tap;
          if (st_gqa8_m4_kv_visible(tk_c0, tk_end, pos0, tm0_s, tm0_tas, tm0_tap)) sc00 = (s0 * qsc0) * ks0;
          if (st_gqa8_m4_kv_visible(tk_c1, tk_end, pos0, tm0_s, tm0_tas, tm0_tap)) sc01 = (s1 * qsc0) * ks1;
        }
        if (tm8_valid) {
          const int32_t tm8_s   = s_tok[mi8].s;
          const int32_t tm8_tas = s_tok[mi8].tas;
          const int32_t tm8_tap = s_tok[mi8].tap;
          if (st_gqa8_m4_kv_visible(tk_c0, tk_end, pos0, tm8_s, tm8_tas, tm8_tap)) sc80 = (s2 * qsc8) * ks0;
          if (st_gqa8_m4_kv_visible(tk_c1, tk_end, pos0, tm8_s, tm8_tas, tm8_tap)) sc81 = (s3 * qsc8) * ks1;
        }
      }
      reinterpret_cast<float2*>(s_scores[r0])[c2_swiz] = make_float2(sc00, sc01);
      reinterpret_cast<float2*>(s_scores[r8])[c2_swiz] = make_float2(sc80, sc81);
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Step 3: 4-row/warp Online Softmax (1-round flat_l1 exp) + V dequant (STS.128)
    // -------------------------------------------------------------------------
    {
      const int sm_r0 = wid << 2;
      const bool sm_valid = (s_tok[wid >> 1].valid != 0);
      const float vs_lane = s_vs[lane];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = sm_r0 + j;
        const int p_col = (((lane >> 3) ^ ((r >> 1) & 3)) << 3) | (lane & 7);
        if (!sm_valid) {
          s_p[r][p_col] = __float2half_rn(0.0f);
          if (lane == 0) {
            s_alpha[r] = 1.0f;
            s_pwmax[r] = 0.0f;
          }
          continue;
        }
        const int sc_col = (((lane >> 1) ^ ((r & 3) << 2)) << 1) | (lane & 1);
        const float val = s_scores[r][sc_col];
        float m_tile = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
        }
        if (m_tile <= -1e29f) {
          s_p[r][p_col] = __float2half_rn(0.0f);
          if (lane == 0) {
            s_alpha[r] = 1.0f;
            s_pwmax[r] = 0.0f;
          }
          continue;
        }
        const float m_old = s_m[r];
        const float m_new = fmaxf(m_old, m_tile);
        float alpha = 1.0f;
        if (m_old > -1e29f) {
          if (m_new > m_old) {
            if (lane == 0) {
              alpha = eval1_exp_flat_l1_nofb(is_neutr, st_clamp_le0_keep_nan(m_old - m_new), exp_r, tbl, &ex, &tl);
            }
            alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
          }
        } else {
          alpha = 0.0f;
        }
        float w = 0.0f;
        if (val > -1e29f) {
          w = eval1_exp_flat_l1_nofb(is_neutr, st_clamp_le0_keep_nan(val - m_new), exp_r, tbl, &ex, &tl);
        }
        const float l_tile = warp_reduce_sum(w);
        if (lane == 0) {
          s_m[r] = m_new;
          s_l[r] = s_l[r] * alpha + l_tile;
          s_alpha[r] = alpha;
        }
        const float pv_w = w * vs_lane;
        float pw_max = pv_w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          pw_max = fmaxf(pw_max, __shfl_xor_sync(0xFFFFFFFFu, pw_max, off));
        }
        float inv_pw = 0.0f;
        if (lane == 0) {
          inv_pw = (pw_max > 1e-35f) ? (1.0f / pw_max) : 0.0f;
          s_pwmax[r] = (pw_max > 1e-35f) ? pw_max : 0.0f;
        }
        inv_pw = __shfl_sync(0xFFFFFFFFu, inv_pw, 0);
        s_p[r][p_col] = __float2half_rn(pv_w * inv_pw);
      }
    }

    {
      __half2 vhs[4];
      b32_fp8x2_scale_to_h2_pair(
          static_cast<uint16_t>(v_bsc[0]) | (static_cast<uint16_t>(v_bsc[1]) << 8),
          vhs[0], vhs[1]);
      b32_fp8x2_scale_to_h2_pair(
          static_cast<uint16_t>(v_bsc[2]) | (static_cast<uint16_t>(v_bsc[3]) << 8),
          vhs[2], vhs[3]);
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int tk_loc = wid + (it << 3);
        uint4* d4 = reinterpret_cast<uint4*>(&s_kv[tk_loc][(lane ^ (tk_loc & 7)) << 3]);
        if (tk0 + tk_loc < tk_end) {
          __half2 h0, h1, h2, h3;
          st_dequant_nvfp4_u32_to_h2x4_for_scale(v_raw[it], h0, h1, h2, h3);
          h0 = __hmul2(h0, vhs[it]);
          h1 = __hmul2(h1, vhs[it]);
          h2 = __hmul2(h2, vhs[it]);
          h3 = __hmul2(h3, vhs[it]);
          *d4 = make_uint4(
              *reinterpret_cast<const uint32_t*>(&h0),
              *reinterpret_cast<const uint32_t*>(&h1),
              *reinterpret_cast<const uint32_t*>(&h2),
              *reinterpret_cast<const uint32_t*>(&h3));
        } else {
          *d4 = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Step 4: Prefetch NEXT tile K BEFORE PV MMAs (overlaps Next K DRAM with 32 PV MMAs!)
    // -------------------------------------------------------------------------
    const int32_t tk_next = tk0 + 32;
    if (tk_next < tk_end) {
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int32_t tk = tk_next + wid + (it << 3);
        if (tk < tk_end) {
          const size_t tk_h = static_cast<size_t>(tk) * Hkv + kvh;
          k_raw[it] = __ldg(reinterpret_cast<const uint32_t*>(kv_k_cache + tk_h * 128u) + lane);
          k_bsc[it] = __ldg(kv_ksc + tk_h * 16u + (lane >> 1));
        } else {
          k_raw[it] = 0u;
          k_bsc[it] = 0u;
        }
      }
      if (wid == 0) {
        const int32_t tk = tk_next + lane;
        if (tk < tk_end) {
          const size_t tk_h = static_cast<size_t>(tk) * Hkv + kvh;
          ks_cur = __ldg(kv_ks + tk_h);
          vs_cur = __ldg(kv_vs + tk_h);
        } else {
          ks_cur = 0.0f;
          vs_cur = 0.0f;
        }
      }
    }

    if (has_active_wr) {
      const float alpha0  = s_alpha[r0];
      const float alpha8  = s_alpha[r8];
      const float pw_max0 = s_pwmax[r0];
      const float pw_max8 = s_pwmax[r8];

      uint32_t pa00, pa01, pa02, pa03;
      st_ldmatrix_x4(pa00, pa01, pa02, pa03,
                     &s_p[p_ld_r][((0 + p_ld_c_off) ^ ((p_ld_r >> 1) & 3)) << 3]);
      uint32_t pa10 = 0u, pa11 = 0u, pa12 = 0u, pa13 = 0u;
      const bool has_hi16 = (tk0 + 16 < tk_end);
      if (has_hi16) {
        st_ldmatrix_x4(pa10, pa11, pa12, pa13,
                       &s_p[p_ld_r][((2 + p_ld_c_off) ^ ((p_ld_r >> 1) & 3)) << 3]);
      }

      #pragma unroll
      for (int dn_loc = 0; dn_loc < 8; dn_loc += 2) {
        const int cd = (wc << 3) + dn_loc + v_ld_c_off;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        {
          uint32_t vb00, vb01, vb10, vb11;
          const int tk = v_ld_tk_off;
          st_ldmatrix_x4_trans(vb00, vb01, vb10, vb11,
                               &s_kv[tk][(cd ^ (tk & 7)) << 3]);
          st_mma_m16n8k16_f16_f32(d0_0, d0_1, d0_2, d0_3, pa00, pa01, pa02, pa03, vb00, vb01);
          st_mma_m16n8k16_f16_f32(d1_0, d1_1, d1_2, d1_3, pa00, pa01, pa02, pa03, vb10, vb11);
        }
        if (has_hi16) {
          uint32_t vb20, vb21, vb30, vb31;
          const int tk = 16 + v_ld_tk_off;
          st_ldmatrix_x4_trans(vb20, vb21, vb30, vb31,
                               &s_kv[tk][(cd ^ (tk & 7)) << 3]);
          st_mma_m16n8k16_f16_f32(d0_0, d0_1, d0_2, d0_3, pa10, pa11, pa12, pa13, vb20, vb21);
          st_mma_m16n8k16_f16_f32(d1_0, d1_1, d1_2, d1_3, pa10, pa11, pa12, pa13, vb30, vb31);
        }
        o_acc[dn_loc][0]     = fmaf(pw_max0, d0_0, o_acc[dn_loc][0]     * alpha0);
        o_acc[dn_loc][1]     = fmaf(pw_max0, d0_1, o_acc[dn_loc][1]     * alpha0);
        o_acc[dn_loc][2]     = fmaf(pw_max8, d0_2, o_acc[dn_loc][2]     * alpha8);
        o_acc[dn_loc][3]     = fmaf(pw_max8, d0_3, o_acc[dn_loc][3]     * alpha8);
        o_acc[dn_loc + 1][0] = fmaf(pw_max0, d1_0, o_acc[dn_loc + 1][0] * alpha0);
        o_acc[dn_loc + 1][1] = fmaf(pw_max0, d1_1, o_acc[dn_loc + 1][1] * alpha0);
        o_acc[dn_loc + 1][2] = fmaf(pw_max8, d1_2, o_acc[dn_loc + 1][2] * alpha8);
        o_acc[dn_loc + 1][3] = fmaf(pw_max8, d1_3, o_acc[dn_loc + 1][3] * alpha8);
      }
    }
    if (tk_next < tk_end) __syncthreads();
  }

  // ---------------------------------------------------------------------------
  // Epilogue: write part_ml/part_o (or direct ctx_out/ctx_out_h when ns_eff == 1)
  // ---------------------------------------------------------------------------
  if constexpr (USE_PDL) {
    if (ns_work > 1) strata_pdl_launch_dependents();
  }
  FastSmemSplineRegs sig_r{};
  if (ns_work == 1) {
    sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  }

  #pragma unroll
  for (int row_half = 0; row_half < 2; ++row_half) {
    const int r = (row_half == 0) ? r0 : r8;
    const StGqa8M4TokMeta& tm = s_tok[(row_half == 0) ? mi0 : mi8];
    if (tm.m_glob >= M) continue;
    const int qh = (kvh << 3) + grp;
    if (!tm.valid) {
      if (n_splits == 1) {
        const size_t oi_base = static_cast<size_t>(tm.m_glob) * (static_cast<size_t>(Hq) * 256u) +
                               static_cast<size_t>(qh) * 256u;
        #pragma unroll
        for (int dn_loc = 0; dn_loc < 8; ++dn_loc) {
          const int d0 = (wc << 6) + (dn_loc << 3) + (t4 << 1);
          if (ctx_out != nullptr) *reinterpret_cast<float2*>(ctx_out + oi_base + d0) = make_float2(0.0f, 0.0f);
          if (ctx_out_h != nullptr) *reinterpret_cast<__half2*>(ctx_out_h + oi_base + d0) = __floats2half2_rn(0.0f, 0.0f);
        }
      } else {
        const size_t pidx = (static_cast<size_t>(tm.m_glob) * Hq + qh) * n_splits + sp;
        if (wc == 0 && t4 == 0) {
          part_ml[pidx * 2 + 0] = -1e30f;
          part_ml[pidx * 2 + 1] = 0.0f;
        }
        #pragma unroll
        for (int dn_loc = 0; dn_loc < 8; ++dn_loc) {
          const int d0 = (wc << 6) + (dn_loc << 3) + (t4 << 1);
          *reinterpret_cast<float2*>(part_o + pidx * 256u + d0) = make_float2(0.0f, 0.0f);
        }
      }
      continue;
    }

    const float m_fin = s_m[r];
    const float l_fin = s_l[r];
    if (tm.ns_eff == 1) {
      float inv_den = 0.0f;
      if (t4 == 0 && l_fin > 0.0f) {
        if (is_neutr) {
          float ex_r = 0.0f, tl_r = 0.0f;
          inv_den = eval_fast_softmax_recip(tbl, l_fin, tm.eff_len, &ex_r, &tl_r);
          if (wc == 0) { ex += ex_r; tl += tl_r; }
        } else {
          inv_den = 1.0f / l_fin;
        }
      }
      inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, grp << 2);
      const float* g_base = q_full + static_cast<size_t>(tm.m_glob) * (static_cast<size_t>(Hq) * 512u) +
                            static_cast<size_t>(qh) * 512u + 256u;
      const size_t oi_base = static_cast<size_t>(tm.m_glob) * (static_cast<size_t>(Hq) * 256u) +
                             static_cast<size_t>(qh) * 256u;
      #pragma unroll
      for (int dn_loc = 0; dn_loc < 8; ++dn_loc) {
        const int d0 = (wc << 6) + (dn_loc << 3) + (t4 << 1);
        const float2 g2 = __ldg(reinterpret_cast<const float2*>(g_base + d0));
        const float sig0 = eval1_sigmoid_flat_l1_nofb(is_neutr, g2.x, sig_r, tbl, &ex, &tl);
        const float sig1 = eval1_sigmoid_flat_l1_nofb(is_neutr, g2.y, sig_r, tbl, &ex, &tl);
        const float acc0 = (row_half == 0) ? o_acc[dn_loc][0] : o_acc[dn_loc][2];
        const float acc1 = (row_half == 0) ? o_acc[dn_loc][1] : o_acc[dn_loc][3];
        const float v0 = (acc0 * inv_den) * sig0;
        const float v1 = (acc1 * inv_den) * sig1;
        if (ctx_out != nullptr) {
          *reinterpret_cast<float2*>(ctx_out + oi_base + d0) = make_float2(v0, v1);
        }
        if (ctx_out_h != nullptr) {
          *reinterpret_cast<__half2*>(ctx_out_h + oi_base + d0) = __floats2half2_rn(
              fminf(fmaxf(v0, -65000.0f), 65000.0f),
              fminf(fmaxf(v1, -65000.0f), 65000.0f));
        }
      }
    } else {
      const size_t pidx = (static_cast<size_t>(tm.m_glob) * Hq + qh) * n_splits + sp;
      if (wc == 0 && t4 == 0) {
        part_ml[pidx * 2 + 0] = (l_fin > 0.0f) ? m_fin : -1e30f;
        part_ml[pidx * 2 + 1] = l_fin;
      }
      #pragma unroll
      for (int dn_loc = 0; dn_loc < 8; ++dn_loc) {
        const int d0 = (wc << 6) + (dn_loc << 3) + (t4 << 1);
        const float acc0 = (row_half == 0) ? o_acc[dn_loc][0] : o_acc[dn_loc][2];
        const float acc1 = (row_half == 0) ? o_acc[dn_loc][1] : o_acc[dn_loc][3];
        const float2 ov = (l_fin > 0.0f) ? make_float2(acc0, acc1) : make_float2(0.0f, 0.0f);
        *reinterpret_cast<float2*>(part_o + pidx * 256u + d0) = ov;
      }
    }
  }

  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
  if constexpr (USE_PDL) {
    if (ns_work == 1) strata_pdl_launch_dependents();
  }
#else
  (void)q_rot; (void)q_full; (void)kv_k_base; (void)kv_v_base;
  (void)kv_ksc_base; (void)kv_vsc_base; (void)kv_ks_base; (void)kv_vs_base;
  (void)kv_seq_stride; (void)layer_off; (void)kv_bsc_seq_stride; (void)bsc_layer_off;
  (void)kv_sc_seq_stride; (void)sc_layer_off; (void)d_pos_ptr; (void)d_slot_ids;
  (void)M; (void)Hq; (void)Hkv; (void)hd; (void)n_splits; (void)S; (void)tree_alt_start;
  (void)is_neutr; (void)tbl; (void)part_ml; (void)part_o; (void)ctx_out;
  (void)d_ex; (void)d_tl; (void)d_tok_bi; (void)d_tok_s; (void)ctx_out_h; (void)d_tree_alt_start;
#endif
}

// [V17.2] Request 100% SMEM carveout (100 KiB on sm_86/89/120a) once before CUDA Graph capture
// so k_attn_gqa8_mshared_tc_splitk_nvfp4 (39.98 KiB static SMEM) achieves 2 CTAs/SM residency.
template <bool BATCH_SEQS, bool USE_PDL, bool DYN_NS>
static inline void strata_gqa8_mshared_tc_set_carveout(cudaStream_t stream) {
  static bool s_done = false;
  if (s_done) return;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (stream != nullptr &&
      cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return;
  }
  (void)cudaFuncSetAttribute(
      k_attn_gqa8_mshared_tc_splitk_nvfp4<BATCH_SEQS, USE_PDL, DYN_NS>,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaGetLastError();
  s_done = true;
}
#endif  // !defined(STRATA_HIP_AMD)

// =============================================================================
// [V15-W6] 1-Pass Fused GQA-8 Double-Buffered NVFP4 Split-K + Final-Split Merge
//   * Fuses k_attn_gqa8_splitk_stage1_nvfp4 + k_attn_gqa_splitk_merge into 1 launch
//     (-10 launches/r on Qwen4-35B-A3B Full-Attn) with 0.000000 KL & deterministic split
//     reduction order (exact 4-group float4 tree matching k_attn_gqa_splitk_merge<true>).
//   * Double-buffers 16-token KV tiles in ~12.9 KiB static SMEM with 12-reg software
//     prefetch overlapping HBM/L2 loads of tile N+1 behind QK/softmax/PV of tile N
//     (cuts 2 __syncthreads()/tile -> 1 __syncthreads()/tile).
//   * CUDA-Graph-replay-safe: lock-free atom.global.acq_rel.gpu.add.u32 arrival counter
//     per (kvh, m); winning CTA resets counter to 0 via atomicExch after __threadfence()
//     and reads part_ml/part_o via L2-coherent ld.global.cg (NEVER .nc/__ldg!).
//   * Gated by STRATA_GQA_FUSE_MERGE (default OFF until live sm_120a A/B).
//   * Precondition: hd == 256, Hq == Hkv * 8, ctx_q.q == nullptr, n_splits >= 1,
//     and (d_gqa_cnt != nullptr || (cnt_slot >= 0 && Hkv * M <= kStrataGqaFuseMaxCnt)).
// =============================================================================
static inline bool strata_gqa_fuse_merge_enabled() {
  static const bool v = []() {
    const char* ev = getenv("STRATA_GQA_FUSE_MERGE");
    return (ev && ev[0] && atoi(ev) != 0);  // V15.1: live nsys showed 24.98 us vs 15.00 us (+10 us/L!)
  }();
  return v;
}

static constexpr int32_t kStrataGqaFuseSlots  = 4;
static constexpr int32_t kStrataGqaFuseMaxCnt = 512;  // covers Hkv * M <= 512 (e.g. Hkv<=32, M<=16)
#ifndef STRATA_HIP_AMD
alignas(16) static __device__ uint32_t g_strata_gqa_fuse_cnt[kStrataGqaFuseSlots][kStrataGqaFuseMaxCnt];

static inline int32_t strata_gqa_fuse_stream_slot(cudaStream_t stream) {
  const uintptr_t tag = reinterpret_cast<uintptr_t>(stream) + 1u;
  if (tag == 0u) return -1;
  static std::atomic<uintptr_t> s_tags[kStrataGqaFuseSlots]{};
  for (int32_t i = 0; i < kStrataGqaFuseSlots; ++i) {
    uintptr_t cur = s_tags[i].load(std::memory_order_acquire);
    if (cur == tag) return i;
    if (cur == 0u && s_tags[i].compare_exchange_strong(cur, tag, std::memory_order_acq_rel)) return i;
    if (cur == tag) return i;
  }
  return -1;
}
#else
static inline int32_t strata_gqa_fuse_stream_slot(cudaStream_t) { return -1; }
#endif

__device__ __forceinline__ uint32_t st_gqa_acq_rel_inc_u32(uint32_t* p) {
  uint32_t old;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
#else
  __threadfence();
  old = atomicAdd(p, 1u);
#endif
  return old;
}

__device__ __forceinline__ float2 st_ldcg_f2(const float2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float2 r;
  asm("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p));
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ float4 st_ldcg_f4(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float4 r;
  asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
#else
  return *p;
#endif
}

template <bool BATCH_SEQS, bool USE_QSA = false, bool QSA_BY_SLOT = false, bool USE_PDL = false>
__global__ __launch_bounds__(256)
void k_attn_gqa8_splitk_stage1_merge_nvfp4(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint8_t* __restrict__ kv_k_base,
    const uint8_t* __restrict__ kv_v_base,
    const uint8_t* __restrict__ kv_ksc_base,
    const uint8_t* __restrict__ kv_vsc_base,
    const float* __restrict__ kv_ks_base,
    const float* __restrict__ kv_vs_base,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t n_splits,
    int32_t S, int32_t tree_alt_start,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ part_ml,
    float* __restrict__ part_o,
    float* __restrict__ ctx_out,
    Q8_1Mat ctx_q,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_qsa_sel_blks = nullptr,
    const int32_t* __restrict__ d_qsa_n_sel = nullptr,
    int32_t qsa_topk_blks = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    __half* __restrict__ ctx_out_h = nullptr,
    const int32_t* __restrict__ d_qsa_tail0 = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr,
    uint32_t* __restrict__ d_gqa_cnt = nullptr,
    int32_t cnt_slot = 0) {
  (void)hd;
  (void)ctx_q;
  __shared__ uint32_t s_k[2][16][32];
  __shared__ uint32_t s_v[2][16][32];
  __shared__ float    s_ksc[2][16][16];
  __shared__ float    s_vsc[2][16][16];
  __shared__ float    s_ks[2][16];
  __shared__ float    s_vs[2][16];
  __shared__ float    s_sc[8][16];
  __shared__ int      s_last;

  const int kvh  = blockIdx.x;
  const int m    = blockIdx.y;
  const int sp   = blockIdx.z;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int qh   = (kvh << 3) + wid;
  const int d0   = lane << 3;

  int32_t pos0 = 0;
  int32_t eff_len = 0;
  int32_t qsa_slot = 0;
  bool is_alt = false;
  int32_t alt_gap = 0;
  int32_t alt_parent = 0;
  const uint8_t* kv_k_cache = kv_k_base;
  const uint8_t* kv_v_cache = kv_v_base;
  const uint8_t* kv_ksc = kv_ksc_base;
  const uint8_t* kv_vsc = kv_vsc_base;
  const float* kv_ks = kv_ks_base;
  const float* kv_vs = kv_vs_base;

  if constexpr (BATCH_SEQS) {
    const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
    if (bi < 0) {
      if (n_splits == 1 || sp == 0) {
        const size_t oi = static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                          static_cast<size_t>(qh) * 256u + static_cast<size_t>(d0);
        if (ctx_out != nullptr) {
          const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(ctx_out + oi)     = z4;
          *reinterpret_cast<float4*>(ctx_out + oi + 4) = z4;
        }
        if (ctx_out_h != nullptr) {
          const __half2 h0 = __floats2half2_rn(0.0f, 0.0f);
          __half2* oh = reinterpret_cast<__half2*>(ctx_out_h + oi);
          oh[0] = h0; oh[1] = h0; oh[2] = h0; oh[3] = h0;
        }
      }
      if constexpr (USE_PDL) strata_pdl_launch_dependents();
      return;
    }
    const int s    = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    qsa_slot = slot;
    pos0 = d_pos_ptr[bi];
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (NVFP4)
    is_alt = st_tree_slot_branch(tas_raw, s, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (s - tas)) : (pos0 + s + 1);
    kv_k_cache = kv_k_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_v_cache = kv_v_base   + static_cast<size_t>(slot) * kv_seq_stride     + layer_off;
    kv_ksc     = kv_ksc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_vsc     = kv_vsc_base + static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off;
    kv_ks      = kv_ks_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
    kv_vs      = kv_vs_base  + static_cast<size_t>(slot) * kv_sc_seq_stride  + sc_layer_off;
  } else {
    pos0 = *d_pos_ptr;
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas = 0;  // [W8-B] multi-branch tree causal mask (NVFP4)
    is_alt = st_tree_slot_branch(tas_raw, m, &tas, &alt_parent);
    alt_gap = is_alt ? (tas - (alt_parent + 1)) : 0;
    eff_len = is_alt ? (pos0 + (alt_parent + 2) + (m - tas)) : (pos0 + m + 1);
  }

  // Wait before reading any QSA/Q/KV outputs produced by upstream kernels.
  if constexpr (USE_PDL) strata_pdl_wait();

  int32_t qsa_blk_toks = 0;
  int32_t qsa_tail0 = 0;
  int32_t work_len = eff_len;
  const int32_t* qsa_sel = nullptr;
  if constexpr (USE_QSA) {
    const int32_t qsa_row = (BATCH_SEQS && QSA_BY_SLOT) ? qsa_slot : m;
    int32_t qsa_n_sel = (qsa_row >= 0 && d_qsa_sel_blks != nullptr && d_qsa_n_sel != nullptr)
                            ? d_qsa_n_sel[qsa_row]
                            : -1;
    if (qsa_n_sel >= 0) {
      const int32_t qsa_blk_lim = is_alt ? (pos0 + alt_parent + 1) : eff_len;
      int32_t t0 = (qsa_blk_lim >> 2) << 2;
      if (d_qsa_tail0 != nullptr) {
        const int32_t t0_snap = d_qsa_tail0[qsa_row];
        if (t0_snap >= 0 && t0_snap <= qsa_blk_lim) t0 = t0_snap;
        else qsa_n_sel = -1;
      }
      if (qsa_n_sel >= 0) {
        qsa_blk_toks = (qsa_n_sel << 2);
        qsa_tail0 = t0;
        work_len = qsa_blk_toks + (eff_len - qsa_tail0);
        qsa_sel = d_qsa_sel_blks + static_cast<size_t>(qsa_row) * qsa_topk_blks;
      }
    }
  }
  auto map_lt = [&](int32_t lt) -> int32_t {
    if constexpr (USE_QSA) {
      if (qsa_sel != nullptr) {
        if (lt < qsa_blk_toks) return (qsa_sel[lt >> 2] << 2) + (lt & 3);
        const int32_t raw_lt = qsa_tail0 + (lt - qsa_blk_toks);
        return (is_alt && raw_lt > pos0 + alt_parent) ? (raw_lt + alt_gap) : raw_lt;
      }
    }
    return (is_alt && lt > pos0 + alt_parent) ? (lt + alt_gap) : lt;
  };

  if (n_splits <= 0) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  const int32_t chunk = (work_len + n_splits - 1) / n_splits;
  const int32_t lt_beg = sp * chunk;
  const int32_t lt_end = min(work_len, lt_beg + chunk);

  const float scale = 0.0625f;  // exact rsqrtf(256.0f)
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  float ex = 0.0f, tl = 0.0f;

  if (lt_beg >= lt_end) {
    if (n_splits == 1) {
      const size_t oi = static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                        static_cast<size_t>(qh) * 256u + static_cast<size_t>(d0);
      if (ctx_out != nullptr) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(ctx_out + oi)     = z4;
        *reinterpret_cast<float4*>(ctx_out + oi + 4) = z4;
      }
      if (ctx_out_h != nullptr) {
        const __half2 h0 = __floats2half2_rn(0.0f, 0.0f);
        __half2* oh = reinterpret_cast<__half2*>(ctx_out_h + oi);
        oh[0] = h0; oh[1] = h0; oh[2] = h0; oh[3] = h0;
      }
      if constexpr (USE_PDL) strata_pdl_launch_dependents();
      return;
    }
    if (lane == 0) {
      const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
      part_ml[pidx * 2 + 0] = -1e30f;
      part_ml[pidx * 2 + 1] = 0.0f;
    }
    // Fall through to arrival counter so empty splits never strand the winning CTA.
  } else {
    const float* q_ptr = q_rot + static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                         static_cast<size_t>(qh) * 256u;
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr + d0));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr + d0 + 4));

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_run = -1e30f;
    float l_run = 0.0f;

    // Prologue: load tile 0 into buf = 0.
    int cur = 0;
    int32_t lt0 = lt_beg;
    int32_t nt = min(16, lt_end - lt0);
    for (int t = wid; t < nt; t += 8) {
      const int32_t tk = map_lt(lt0 + t);
      const size_t tk_h = static_cast<size_t>(tk) * Hkv + kvh;
      s_k[0][t][lane] = __ldg(reinterpret_cast<const uint32_t*>(kv_k_cache + tk_h * 128u) + lane);
      s_v[0][t][lane] = __ldg(reinterpret_cast<const uint32_t*>(kv_v_cache + tk_h * 128u) + lane);
      if (lane < 16) {
        s_ksc[0][t][lane] = fp8_e4m3_to_fp32(__ldg(kv_ksc + tk_h * 16u + lane));
        s_vsc[0][t][lane] = fp8_e4m3_to_fp32(__ldg(kv_vsc + tk_h * 16u + lane));
      }
      if (lane == 0) {
        s_ks[0][t] = __ldg(kv_ks + tk_h) * scale;
        s_vs[0][t] = __ldg(kv_vs + tk_h);
      }
    }
    __syncthreads();

    for (; lt0 < lt_end; lt0 += 16) {
      const int32_t nxt_lt0 = lt0 + 16;
      const bool has_nxt = (nxt_lt0 < lt_end);
      const int32_t nxt_nt = has_nxt ? min(16, lt_end - nxt_lt0) : 0;
      const int nxt = cur ^ 1;

      // Software-prefetch tile N+1 into registers while computing QK/softmax/PV on buf=cur.
      const bool t0_v = has_nxt && (wid < nxt_nt);
      const bool t1_v = has_nxt && (wid + 8 < nxt_nt);
      uint32_t pk0 = 0u, pv0 = 0u, pk1 = 0u, pv1 = 0u;
      uint8_t pksc0 = 0u, pvsc0 = 0u, pksc1 = 0u, pvsc1 = 0u;
      float pks0 = 0.0f, pvs0 = 0.0f, pks1 = 0.0f, pvs1 = 0.0f;
      if (t0_v) {
        const size_t tk_h0 = static_cast<size_t>(map_lt(nxt_lt0 + wid)) * Hkv + kvh;
        pk0 = __ldg(reinterpret_cast<const uint32_t*>(kv_k_cache + tk_h0 * 128u) + lane);
        pv0 = __ldg(reinterpret_cast<const uint32_t*>(kv_v_cache + tk_h0 * 128u) + lane);
        if (lane < 16) {
          pksc0 = __ldg(kv_ksc + tk_h0 * 16u + lane);
          pvsc0 = __ldg(kv_vsc + tk_h0 * 16u + lane);
        }
        if (lane == 0) {
          pks0 = __ldg(kv_ks + tk_h0);
          pvs0 = __ldg(kv_vs + tk_h0);
        }
      }
      if (t1_v) {
        const size_t tk_h1 = static_cast<size_t>(map_lt(nxt_lt0 + wid + 8)) * Hkv + kvh;
        pk1 = __ldg(reinterpret_cast<const uint32_t*>(kv_k_cache + tk_h1 * 128u) + lane);
        pv1 = __ldg(reinterpret_cast<const uint32_t*>(kv_v_cache + tk_h1 * 128u) + lane);
        if (lane < 16) {
          pksc1 = __ldg(kv_ksc + tk_h1 * 16u + lane);
          pvsc1 = __ldg(kv_vsc + tk_h1 * 16u + lane);
        }
        if (lane == 0) {
          pks1 = __ldg(kv_ks + tk_h1);
          pvs1 = __ldg(kv_vs + tk_h1);
        }
      }

      // Pass 1: All 8 warps compute QK scores from buf=cur (2-way overlapped LDS).
      int t = 0;
      for (; t + 1 < nt; t += 2) {
        const uint32_t ku0 = s_k[cur][t + 0][lane];
        const uint32_t ku1 = s_k[cur][t + 1][lane];
        const float bsc0 = s_ksc[cur][t + 0][lane >> 1];
        const float bsc1 = s_ksc[cur][t + 1][lane >> 1];
        const float2 k0_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku0 & 0xFFu));
        const float2 k0_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku0 >> 8) & 0xFFu));
        const float2 k0_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku0 >> 16) & 0xFFu));
        const float2 k0_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku0 >> 24));
        float dot0 = bsc0 * fmaf(q0.x, k0_01.x,
                            fmaf(q0.y, k0_01.y,
                            fmaf(q0.z, k0_23.x,
                            fmaf(q0.w, k0_23.y,
                            fmaf(q1.x, k0_45.x,
                            fmaf(q1.y, k0_45.y,
                            fmaf(q1.z, k0_67.x, q1.w * k0_67.y)))))));
        const float2 k1_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku1 & 0xFFu));
        const float2 k1_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku1 >> 8) & 0xFFu));
        const float2 k1_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku1 >> 16) & 0xFFu));
        const float2 k1_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku1 >> 24));
        float dot1 = bsc1 * fmaf(q0.x, k1_01.x,
                            fmaf(q0.y, k1_01.y,
                            fmaf(q0.z, k1_23.x,
                            fmaf(q0.w, k1_23.y,
                            fmaf(q1.x, k1_45.x,
                            fmaf(q1.y, k1_45.y,
                            fmaf(q1.z, k1_67.x, q1.w * k1_67.y)))))));
        dot0 = warp_reduce_sum(dot0);
        dot1 = warp_reduce_sum(dot1);
        if (lane == 0) {
          s_sc[wid][t + 0] = dot0 * s_ks[cur][t + 0];
          s_sc[wid][t + 1] = dot1 * s_ks[cur][t + 1];
        }
      }
      if (t < nt) {
        const uint32_t ku = s_k[cur][t][lane];
        const float bsc = s_ksc[cur][t][lane >> 1];
        const float2 k01 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku & 0xFFu));
        const float2 k23 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku >> 8) & 0xFFu));
        const float2 k45 = fp4x2_to_f2_dev(static_cast<uint8_t>((ku >> 16) & 0xFFu));
        const float2 k67 = fp4x2_to_f2_dev(static_cast<uint8_t>(ku >> 24));
        float dot = bsc * fmaf(q0.x, k01.x,
                          fmaf(q0.y, k01.y,
                          fmaf(q0.z, k23.x,
                          fmaf(q0.w, k23.y,
                          fmaf(q1.x, k45.x,
                          fmaf(q1.y, k45.y,
                          fmaf(q1.z, k67.x, q1.w * k67.y)))))));
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[wid][t] = dot * s_ks[cur][t];
      }
      __syncwarp();

      // Warp-parallel tile online softmax (each warp owns s_sc[wid][0..15], zero __syncthreads).
      {
        const float val = (lane < nt) ? s_sc[wid][lane] : -1e30f;
        float m_tile = val;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
        }
        m_tile = __shfl_sync(0xFFFFFFFFu, m_tile, 0);
        const float m_new = fmaxf(m_run, m_tile);
        float alpha = 0.0f;
        if (lane == 0 && m_run > -1e29f) {
          alpha = eval1_exp_bl_l1_nofb(is_neutr, m_run - m_new, exp_r, tbl, &ex, &tl);
        }
        alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
        float w = 0.0f;
        if (lane < nt) {
          w = eval1_exp_bl_l1_nofb(is_neutr, val - m_new, exp_r, tbl, &ex, &tl);
          s_sc[wid][lane] = w * s_vs[cur][lane];
        }
        const float l_tile = warp_reduce_sum(w);
        m_run = m_new;
        l_run = l_run * alpha + l_tile;
        o0.x *= alpha; o0.y *= alpha; o0.z *= alpha; o0.w *= alpha;
        o1.x *= alpha; o1.y *= alpha; o1.z *= alpha; o1.w *= alpha;
      }
      __syncwarp();

      // Pass 2: Full 8-nibble/word V accumulation from buf=cur.
      int tv = 0;
      for (; tv + 1 < nt; tv += 2) {
        const uint32_t vu0 = s_v[cur][tv + 0][lane];
        const uint32_t vu1 = s_v[cur][tv + 1][lane];
        const float ws0 = s_sc[wid][tv + 0] * s_vsc[cur][tv + 0][lane >> 1];
        const float ws1 = s_sc[wid][tv + 1] * s_vsc[cur][tv + 1][lane >> 1];
        const float2 v0_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu0 & 0xFFu));
        const float2 v0_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu0 >> 8) & 0xFFu));
        const float2 v0_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu0 >> 16) & 0xFFu));
        const float2 v0_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu0 >> 24));
        o0.x = fmaf(ws0, v0_01.x, o0.x);
        o0.y = fmaf(ws0, v0_01.y, o0.y);
        o0.z = fmaf(ws0, v0_23.x, o0.z);
        o0.w = fmaf(ws0, v0_23.y, o0.w);
        o1.x = fmaf(ws0, v0_45.x, o1.x);
        o1.y = fmaf(ws0, v0_45.y, o1.y);
        o1.z = fmaf(ws0, v0_67.x, o1.z);
        o1.w = fmaf(ws0, v0_67.y, o1.w);
        const float2 v1_01 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu1 & 0xFFu));
        const float2 v1_23 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu1 >> 8) & 0xFFu));
        const float2 v1_45 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu1 >> 16) & 0xFFu));
        const float2 v1_67 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu1 >> 24));
        o0.x = fmaf(ws1, v1_01.x, o0.x);
        o0.y = fmaf(ws1, v1_01.y, o0.y);
        o0.z = fmaf(ws1, v1_23.x, o0.z);
        o0.w = fmaf(ws1, v1_23.y, o0.w);
        o1.x = fmaf(ws1, v1_45.x, o1.x);
        o1.y = fmaf(ws1, v1_45.y, o1.y);
        o1.z = fmaf(ws1, v1_67.x, o1.z);
        o1.w = fmaf(ws1, v1_67.y, o1.w);
      }
      if (tv < nt) {
        const uint32_t vu = s_v[cur][tv][lane];
        const float ws = s_sc[wid][tv] * s_vsc[cur][tv][lane >> 1];
        const float2 v01 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu & 0xFFu));
        const float2 v23 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu >> 8) & 0xFFu));
        const float2 v45 = fp4x2_to_f2_dev(static_cast<uint8_t>((vu >> 16) & 0xFFu));
        const float2 v67 = fp4x2_to_f2_dev(static_cast<uint8_t>(vu >> 24));
        o0.x = fmaf(ws, v01.x, o0.x);
        o0.y = fmaf(ws, v01.y, o0.y);
        o0.z = fmaf(ws, v23.x, o0.z);
        o0.w = fmaf(ws, v23.y, o0.w);
        o1.x = fmaf(ws, v45.x, o1.x);
        o1.y = fmaf(ws, v45.y, o1.y);
        o1.z = fmaf(ws, v67.x, o1.z);
        o1.w = fmaf(ws, v67.y, o1.w);
      }

      if (has_nxt) {
        // Commit prefetched tile N+1 into buf=nxt, then single barrier syncs both nxt RAW and cur WAR.
        if (t0_v) {
          s_k[nxt][wid][lane] = pk0;
          s_v[nxt][wid][lane] = pv0;
          if (lane < 16) {
            s_ksc[nxt][wid][lane] = fp8_e4m3_to_fp32(pksc0);
            s_vsc[nxt][wid][lane] = fp8_e4m3_to_fp32(pvsc0);
          }
          if (lane == 0) {
            s_ks[nxt][wid] = pks0 * scale;
            s_vs[nxt][wid] = pvs0;
          }
        }
        if (t1_v) {
          s_k[nxt][wid + 8][lane] = pk1;
          s_v[nxt][wid + 8][lane] = pv1;
          if (lane < 16) {
            s_ksc[nxt][wid + 8][lane] = fp8_e4m3_to_fp32(pksc1);
            s_vsc[nxt][wid + 8][lane] = fp8_e4m3_to_fp32(pvsc1);
          }
          if (lane == 0) {
            s_ks[nxt][wid + 8] = pks1 * scale;
            s_vs[nxt][wid + 8] = pvs1;
          }
        }
        __syncthreads();
        cur = nxt;
        nt = nxt_nt;
      }
    }

    if (n_splits == 1) {
      float inv_den = 0.0f;
      if (lane == 0) {
        inv_den = is_neutr ? eval_fast_softmax_recip(tbl, l_run, eff_len, &ex, &tl) : (1.0f / l_run);
      }
      inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);
      const float* g_ptr = q_full + static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 512u) +
                           static_cast<size_t>(qh) * 512u + 256u + static_cast<size_t>(d0);
      const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
      const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
      float4 r0, r1;
      r0.x = (o0.x * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.x, sig_r, tbl, &ex, &tl);
      r0.y = (o0.y * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.y, sig_r, tbl, &ex, &tl);
      r0.z = (o0.z * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.z, sig_r, tbl, &ex, &tl);
      r0.w = (o0.w * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.w, sig_r, tbl, &ex, &tl);
      r1.x = (o1.x * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.x, sig_r, tbl, &ex, &tl);
      r1.y = (o1.y * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.y, sig_r, tbl, &ex, &tl);
      r1.z = (o1.z * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.z, sig_r, tbl, &ex, &tl);
      r1.w = (o1.w * inv_den) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.w, sig_r, tbl, &ex, &tl);
      const size_t oi_base = static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                             static_cast<size_t>(qh) * 256u + static_cast<size_t>(d0);
      if (ctx_out != nullptr) {
        *reinterpret_cast<float4*>(ctx_out + oi_base)     = r0;
        *reinterpret_cast<float4*>(ctx_out + oi_base + 4) = r1;
      }
      if (ctx_out_h != nullptr) {
        auto clamp_h = [](float v) -> float { return fminf(fmaxf(v, -65000.0f), 65000.0f); };
        __half2* oh = reinterpret_cast<__half2*>(ctx_out_h + oi_base);
        oh[0] = __floats2half2_rn(clamp_h(r0.x), clamp_h(r0.y));
        oh[1] = __floats2half2_rn(clamp_h(r0.z), clamp_h(r0.w));
        oh[2] = __floats2half2_rn(clamp_h(r1.x), clamp_h(r1.y));
        oh[3] = __floats2half2_rn(clamp_h(r1.z), clamp_h(r1.w));
      }
      if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
      if constexpr (USE_PDL) strata_pdl_launch_dependents();
      return;
    }

    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
    const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
    if (lane == 0) {
      part_ml[pidx * 2 + 0] = m_run;
      part_ml[pidx * 2 + 1] = l_run;
    }
    *reinterpret_cast<float4*>(part_o + pidx * 256u + d0)     = o0;
    *reinterpret_cast<float4*>(part_o + pidx * 256u + d0 + 4) = o1;
  }

  // Resolve per-(kvh, m) arrival counter (caller buffer preferred, else self-resetting BSS slot).
  uint32_t* cnt_ptr = nullptr;
  if (d_gqa_cnt != nullptr) {
    cnt_ptr = d_gqa_cnt + static_cast<size_t>(m) * Hkv + kvh;
  }
#ifndef STRATA_HIP_AMD
  else if (cnt_slot >= 0 && cnt_slot < kStrataGqaFuseSlots &&
           (static_cast<size_t>(m) * Hkv + kvh) < static_cast<size_t>(kStrataGqaFuseMaxCnt)) {
    cnt_ptr = &g_strata_gqa_fuse_cnt[cnt_slot][static_cast<size_t>(m) * Hkv + kvh];
  }
#endif
  if (cnt_ptr == nullptr) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  // Wait for all 8 warps to write part_ml/part_o, then release/acquire increment counter.
  // Winning CTA resets counter to 0 after __threadfence() for 100% CUDA-Graph-replay safety.
  __syncthreads();
  if (tid == 0) {
    const uint32_t old = st_gqa_acq_rel_inc_u32(cnt_ptr);
    const int last = (old == static_cast<uint32_t>(n_splits - 1)) ? 1 : 0;
    if (last) {
      __threadfence();
      atomicExch(cnt_ptr, 0u);
    }
    s_last = last;
  }
  __syncthreads();

  if (!s_last) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  // Winning CTA: 1 warp per Q-head (wid=0..7 -> qh=kvh*8+wid) merges all splits in parallel.
  // Reuses dead s_k[0][0..8] SMEM (4096 B) for s_w[8][32] + s_m_glob[8].
  float (*s_w)[32] = reinterpret_cast<float (*)[32]>(&s_k[0][0][0]);
  float* s_m_glob = reinterpret_cast<float*>(&s_k[0][8][0]);
  ex = 0.0f;
  tl = 0.0f;

  // Prefetch immutable q_full gate while reading hot L2 part_ml via ld.global.cg (never .nc/__ldg!).
  const float* g_ptr = q_full + static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 512u) +
                       static_cast<size_t>(qh) * 512u + 256u + static_cast<size_t>(d0);
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
  const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));

  const size_t base_pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits;
  const float2* ml2 = reinterpret_cast<const float2*>(part_ml + base_pidx * 2);
  float inv = 0.0f;

  if (n_splits <= 32) {
    float ms = -1e30f;
    float ls = 0.0f;
    if (lane < n_splits) {
      const float2 ml = st_ldcg_f2(ml2 + lane);
      ms = ml.x;
      ls = ml.y;
    }
    float m_glob = (lane < n_splits && ls > 0.0f && ms > -1e30f) ? ms : -1e30f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xFFFFFFFFu, m_glob, off);
      if (om > m_glob) m_glob = om;
    }
    float ws = 0.0f;
    float l_loc = 0.0f;
    if (lane < n_splits) {
      if (ls > 0.0f) {
        ws = eval1_exp_bl_l1_nofb(is_neutr, ms - m_glob, exp_r, tbl, &ex, &tl);
        l_loc = ws * ls;
      }
      s_w[wid][lane] = ws;
    }
    const float l_glob = warp_reduce_sum(l_loc);
    if (lane == 0) {
      inv = is_neutr ? eval_fast_softmax_recip(tbl, l_glob, eff_len, &ex, &tl) : (1.0f / l_glob);
    }
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
    __syncwarp();
  } else {
    float m_glob = -1e30f;
    for (int sp_i = lane; sp_i < n_splits; sp_i += 32) {
      const float2 ml = st_ldcg_f2(ml2 + sp_i);
      if (ml.y > 0.0f && ml.x > m_glob) m_glob = ml.x;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xFFFFFFFFu, m_glob, off);
      if (om > m_glob) m_glob = om;
    }
    float l_loc = 0.0f;
    for (int sp_i = lane; sp_i < n_splits; sp_i += 32) {
      const float2 ml = st_ldcg_f2(ml2 + sp_i);
      if (ml.y > 0.0f) {
        const float ws = eval1_exp_bl_l1_nofb(is_neutr, ml.x - m_glob, exp_r, tbl, &ex, &tl);
        l_loc = fmaf(ws, ml.y, l_loc);
      }
    }
    const float l_glob = warp_reduce_sum(l_loc);
    if (lane == 0) {
      s_m_glob[wid] = m_glob;
      inv = is_neutr ? eval_fast_softmax_recip(tbl, l_glob, eff_len, &ex, &tl) : (1.0f / l_glob);
    }
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
  }

  // Deterministic 0-ULP split reduction matching k_attn_gqa_splitk_merge<true> (4-group float4 tree).
  const float4* po4 = reinterpret_cast<const float4*>(part_o + base_pidx * 256u);
  const int d4_lo = d0 >> 2;
  const int d4_hi = d4_lo + 1;
  float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if (n_splits <= 32) {
    const int active_groups = (n_splits < 4) ? n_splits : 4;
    for (int g = 0; g < active_groups; ++g) {
      float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int sp_i = g;
      for (; sp_i + 12 < n_splits; sp_i += 16) {
        const float w0 = s_w[wid][sp_i + 0];
        const float w1 = s_w[wid][sp_i + 4];
        const float w2 = s_w[wid][sp_i + 8];
        const float w3 = s_w[wid][sp_i + 12];
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v0l = (w0 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 0)  * 64 + d4_lo) : z4;
        const float4 v1l = (w1 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 4)  * 64 + d4_lo) : z4;
        const float4 v2l = (w2 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 8)  * 64 + d4_lo) : z4;
        const float4 v3l = (w3 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 12) * 64 + d4_lo) : z4;
        const float4 v0h = (w0 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 0)  * 64 + d4_hi) : z4;
        const float4 v1h = (w1 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 4)  * 64 + d4_hi) : z4;
        const float4 v2h = (w2 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 8)  * 64 + d4_hi) : z4;
        const float4 v3h = (w3 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 12) * 64 + d4_hi) : z4;
        a0.x = fmaf(w0, v0l.x, fmaf(w1, v1l.x, fmaf(w2, v2l.x, fmaf(w3, v3l.x, a0.x))));
        a0.y = fmaf(w0, v0l.y, fmaf(w1, v1l.y, fmaf(w2, v2l.y, fmaf(w3, v3l.y, a0.y))));
        a0.z = fmaf(w0, v0l.z, fmaf(w1, v1l.z, fmaf(w2, v2l.z, fmaf(w3, v3l.z, a0.z))));
        a0.w = fmaf(w0, v0l.w, fmaf(w1, v1l.w, fmaf(w2, v2l.w, fmaf(w3, v3l.w, a0.w))));
        a1.x = fmaf(w0, v0h.x, fmaf(w1, v1h.x, fmaf(w2, v2h.x, fmaf(w3, v3h.x, a1.x))));
        a1.y = fmaf(w0, v0h.y, fmaf(w1, v1h.y, fmaf(w2, v2h.y, fmaf(w3, v3h.y, a1.y))));
        a1.z = fmaf(w0, v0h.z, fmaf(w1, v1h.z, fmaf(w2, v2h.z, fmaf(w3, v3h.z, a1.z))));
        a1.w = fmaf(w0, v0h.w, fmaf(w1, v1h.w, fmaf(w2, v2h.w, fmaf(w3, v3h.w, a1.w))));
      }
      if (sp_i + 8 < n_splits) {
        const float w0 = s_w[wid][sp_i + 0];
        const float w1 = s_w[wid][sp_i + 4];
        const float w2 = s_w[wid][sp_i + 8];
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v0l = (w0 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 0) * 64 + d4_lo) : z4;
        const float4 v1l = (w1 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 4) * 64 + d4_lo) : z4;
        const float4 v2l = (w2 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 8) * 64 + d4_lo) : z4;
        const float4 v0h = (w0 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 0) * 64 + d4_hi) : z4;
        const float4 v1h = (w1 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 4) * 64 + d4_hi) : z4;
        const float4 v2h = (w2 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 8) * 64 + d4_hi) : z4;
        a0.x = fmaf(w0, v0l.x, fmaf(w1, v1l.x, fmaf(w2, v2l.x, a0.x)));
        a0.y = fmaf(w0, v0l.y, fmaf(w1, v1l.y, fmaf(w2, v2l.y, a0.y)));
        a0.z = fmaf(w0, v0l.z, fmaf(w1, v1l.z, fmaf(w2, v2l.z, a0.z)));
        a0.w = fmaf(w0, v0l.w, fmaf(w1, v1l.w, fmaf(w2, v2l.w, a0.w)));
        a1.x = fmaf(w0, v0h.x, fmaf(w1, v1h.x, fmaf(w2, v2h.x, a1.x)));
        a1.y = fmaf(w0, v0h.y, fmaf(w1, v1h.y, fmaf(w2, v2h.y, a1.y)));
        a1.z = fmaf(w0, v0h.z, fmaf(w1, v1h.z, fmaf(w2, v2h.z, a1.z)));
        a1.w = fmaf(w0, v0h.w, fmaf(w1, v1h.w, fmaf(w2, v2h.w, a1.w)));
      } else if (sp_i + 4 < n_splits) {
        const float w0 = s_w[wid][sp_i + 0];
        const float w1 = s_w[wid][sp_i + 4];
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v0l = (w0 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 0) * 64 + d4_lo) : z4;
        const float4 v1l = (w1 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 4) * 64 + d4_lo) : z4;
        const float4 v0h = (w0 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 0) * 64 + d4_hi) : z4;
        const float4 v1h = (w1 > 0.0f) ? st_ldcg_f4(po4 + (sp_i + 4) * 64 + d4_hi) : z4;
        a0.x = fmaf(w0, v0l.x, fmaf(w1, v1l.x, a0.x));
        a0.y = fmaf(w0, v0l.y, fmaf(w1, v1l.y, a0.y));
        a0.z = fmaf(w0, v0l.z, fmaf(w1, v1l.z, a0.z));
        a0.w = fmaf(w0, v0l.w, fmaf(w1, v1l.w, a0.w));
        a1.x = fmaf(w0, v0h.x, fmaf(w1, v1h.x, a1.x));
        a1.y = fmaf(w0, v0h.y, fmaf(w1, v1h.y, a1.y));
        a1.z = fmaf(w0, v0h.z, fmaf(w1, v1h.z, a1.z));
        a1.w = fmaf(w0, v0h.w, fmaf(w1, v1h.w, a1.w));
      } else if (sp_i < n_splits) {
        const float w0 = s_w[wid][sp_i];
        if (w0 > 0.0f) {
          const float4 v0l = st_ldcg_f4(po4 + sp_i * 64 + d4_lo);
          const float4 v0h = st_ldcg_f4(po4 + sp_i * 64 + d4_hi);
          a0.x = fmaf(w0, v0l.x, a0.x);
          a0.y = fmaf(w0, v0l.y, a0.y);
          a0.z = fmaf(w0, v0l.z, a0.z);
          a0.w = fmaf(w0, v0l.w, a0.w);
          a1.x = fmaf(w0, v0h.x, a1.x);
          a1.y = fmaf(w0, v0h.y, a1.y);
          a1.z = fmaf(w0, v0h.z, a1.z);
          a1.w = fmaf(w0, v0h.w, a1.w);
        }
      }
      if (g == 0) {
        acc0 = a0;
        acc1 = a1;
      } else {
        acc0.x += a0.x; acc0.y += a0.y; acc0.z += a0.z; acc0.w += a0.w;
        acc1.x += a1.x; acc1.y += a1.y; acc1.z += a1.z; acc1.w += a1.w;
      }
    }
  } else {
    const float m_glob = s_m_glob[wid];
    for (int base_sp = 0; base_sp < n_splits; base_sp += 32) {
      const int chunk_sp = min(32, n_splits - base_sp);
      float ws = 0.0f;
      if (lane < chunk_sp) {
        const float2 ml = st_ldcg_f2(ml2 + base_sp + lane);
        if (ml.y > 0.0f) {
          ws = eval1_exp_bl_l1_nofb(is_neutr, ml.x - m_glob, exp_r, tbl, nullptr, nullptr);
        }
      }
      s_w[wid][lane] = ws;
      __syncwarp();
      int k = 0;
      for (; k + 3 < chunk_sp; k += 4) {
        const float w0 = s_w[wid][k + 0];
        const float w1 = s_w[wid][k + 1];
        const float w2 = s_w[wid][k + 2];
        const float w3 = s_w[wid][k + 3];
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v0l = (w0 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 0) * 64 + d4_lo) : z4;
        const float4 v1l = (w1 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 1) * 64 + d4_lo) : z4;
        const float4 v2l = (w2 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 2) * 64 + d4_lo) : z4;
        const float4 v3l = (w3 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 3) * 64 + d4_lo) : z4;
        const float4 v0h = (w0 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 0) * 64 + d4_hi) : z4;
        const float4 v1h = (w1 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 1) * 64 + d4_hi) : z4;
        const float4 v2h = (w2 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 2) * 64 + d4_hi) : z4;
        const float4 v3h = (w3 > 0.0f) ? st_ldcg_f4(po4 + (base_sp + k + 3) * 64 + d4_hi) : z4;
        acc0.x = fmaf(w0, v0l.x, fmaf(w1, v1l.x, fmaf(w2, v2l.x, fmaf(w3, v3l.x, acc0.x))));
        acc0.y = fmaf(w0, v0l.y, fmaf(w1, v1l.y, fmaf(w2, v2l.y, fmaf(w3, v3l.y, acc0.y))));
        acc0.z = fmaf(w0, v0l.z, fmaf(w1, v1l.z, fmaf(w2, v2l.z, fmaf(w3, v3l.z, acc0.z))));
        acc0.w = fmaf(w0, v0l.w, fmaf(w1, v1l.w, fmaf(w2, v2l.w, fmaf(w3, v3l.w, acc0.w))));
        acc1.x = fmaf(w0, v0h.x, fmaf(w1, v1h.x, fmaf(w2, v2h.x, fmaf(w3, v3h.x, acc1.x))));
        acc1.y = fmaf(w0, v0h.y, fmaf(w1, v1h.y, fmaf(w2, v2h.y, fmaf(w3, v3h.y, acc1.y))));
        acc1.z = fmaf(w0, v0h.z, fmaf(w1, v1h.z, fmaf(w2, v2h.z, fmaf(w3, v3h.z, acc1.z))));
        acc1.w = fmaf(w0, v0h.w, fmaf(w1, v1h.w, fmaf(w2, v2h.w, fmaf(w3, v3h.w, acc1.w))));
      }
      for (; k < chunk_sp; ++k) {
        const float wk = s_w[wid][k];
        if (wk > 0.0f) {
          const float4 vkl = st_ldcg_f4(po4 + (base_sp + k) * 64 + d4_lo);
          const float4 vkh = st_ldcg_f4(po4 + (base_sp + k) * 64 + d4_hi);
          acc0.x = fmaf(wk, vkl.x, acc0.x);
          acc0.y = fmaf(wk, vkl.y, acc0.y);
          acc0.z = fmaf(wk, vkl.z, acc0.z);
          acc0.w = fmaf(wk, vkl.w, acc0.w);
          acc1.x = fmaf(wk, vkh.x, acc1.x);
          acc1.y = fmaf(wk, vkh.y, acc1.y);
          acc1.z = fmaf(wk, vkh.z, acc1.z);
          acc1.w = fmaf(wk, vkh.w, acc1.w);
        }
      }
      __syncwarp();
    }
  }

  float4 r0, r1;
  r0.x = (acc0.x * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.x, sig_r, tbl, &ex, &tl);
  r0.y = (acc0.y * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.y, sig_r, tbl, &ex, &tl);
  r0.z = (acc0.z * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.z, sig_r, tbl, &ex, &tl);
  r0.w = (acc0.w * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g0.w, sig_r, tbl, &ex, &tl);
  r1.x = (acc1.x * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.x, sig_r, tbl, &ex, &tl);
  r1.y = (acc1.y * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.y, sig_r, tbl, &ex, &tl);
  r1.z = (acc1.z * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.z, sig_r, tbl, &ex, &tl);
  r1.w = (acc1.w * inv) * eval1_sigmoid_bl_l1_nofb(is_neutr, g1.w, sig_r, tbl, &ex, &tl);

  const size_t oi_base = static_cast<size_t>(m) * (static_cast<size_t>(Hq) * 256u) +
                         static_cast<size_t>(qh) * 256u + static_cast<size_t>(d0);
  if (ctx_out != nullptr) {
    *reinterpret_cast<float4*>(ctx_out + oi_base)     = r0;
    *reinterpret_cast<float4*>(ctx_out + oi_base + 4) = r1;
  }
  if (ctx_out_h != nullptr) {
    auto clamp_h = [](float v) -> float { return fminf(fmaxf(v, -65000.0f), 65000.0f); };
    __half2* oh = reinterpret_cast<__half2*>(ctx_out_h + oi_base);
    oh[0] = __floats2half2_rn(clamp_h(r0.x), clamp_h(r0.y));
    oh[1] = __floats2half2_rn(clamp_h(r0.z), clamp_h(r0.w));
    oh[2] = __floats2half2_rn(clamp_h(r1.x), clamp_h(r1.y));
    oh[3] = __floats2half2_rn(clamp_h(r1.z), clamp_h(r1.w));
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
  if constexpr (USE_PDL) {
    __syncthreads();
    strata_pdl_launch_dependents();
  }
}

// =============================================================================
// Wave V13.3: DFly2 MTP QSA Index Share + Batched Multi-Slot QSA Kernels
//   * Single-stream & Batched MTP reuse Layer-47 top-512 selected blocks with
//     exact `qsa_tail0` snapshot so K-step MTP drafting is constant O(2048) up
//     to 1M context (100% lossless target output, 0 extra indexer GEMMs).
//   * Batched multi-slot QSA keeps B=1..6 concurrent agents at O(2048) KV reads
//     on all 12 full-attention layers + MTP using VMM-paged `d_b_qsa_blk_k`.
// =============================================================================

static constexpr int32_t kBatchQsaRawRing = 16;  // 16-tok per-(slot,layer) ring -> rollback-safe for any S<=12!

// Copy 4-token trailing window between per-slot 16-tok ring and single-seq 8192-tok ring (for batched prefill)
__global__ __launch_bounds__(128)
void k_qsa_copy_slot_raw_to_ring(
    const __half* __restrict__ slot_raw_16,
    __half* __restrict__ ring_raw,
    const int32_t* __restrict__ d_pos_b) {
  const int t = blockIdx.x;  // 0..3
  const int d = threadIdx.x; // 0..127
  const int32_t base = (*d_pos_b) & ~3;
  const int32_t p = base + t;
  ring_raw[static_cast<size_t>(p & (kQsaRawRing - 1)) * 128 + d] =
      slot_raw_16[static_cast<size_t>(p & (kBatchQsaRawRing - 1)) * 128 + d];
}

__global__ __launch_bounds__(128)
void k_qsa_copy_ring_to_slot_raw(
    const __half* __restrict__ ring_raw,
    __half* __restrict__ slot_raw_16,
    const int32_t* __restrict__ d_pos_b,
    int32_t len_b) {
  const int t = blockIdx.x;  // 0..3
  const int d = threadIdx.x; // 0..127
  const int32_t base = ((*d_pos_b) + len_b) & ~3;
  const int32_t p = base + t;
  slot_raw_16[static_cast<size_t>(p & (kBatchQsaRawRing - 1)) * 128 + d] =
      ring_raw[static_cast<size_t>(p & (kQsaRawRing - 1)) * 128 + d];
}

// Batched Phase 1: Q RMSNorm + partial YaRN RoPE -> d_qsa_qrot[M, 4, 128], raw_k -> d_b_qsa_raw_k[slot, fi, pos&15, 128]
// Grid: dim3(5, M), Block: 128
__global__ __launch_bounds__(128)
void k_qsa_prep_q_rawk_batch_seqs_fp16(
    const float* __restrict__ qsa_qk,     // [M, 640]
    const float* __restrict__ q_norm_w,   // [128]
    __half* __restrict__ qsa_qrot,        // [M, 4, 128]
    __half* __restrict__ b_qsa_raw_k,     // [cap, n_full, 16, 128]
    int32_t n_full, int32_t fi,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ d_tok_s,
    int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_b_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_b_rope_delta = nullptr,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) return;
  const int s = d_tok_s ? d_tok_s[m] : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const float eff_yarn = d_b_yarn_ptr ? d_b_yarn_ptr[slot] : yarn_factor;
  const int32_t pos0 = d_pos_b[bi];
  const int32_t pos_phys = pos0 + s;
  int32_t pos_q = pos_phys;
  if (d_tree_alt_start != nullptr && bi == 0) {
    int32_t tas = 0, alt_parent = 0;  // [W8-B] multi-branch QSA prep
    if (st_tree_slot_branch(*d_tree_alt_start, s, &tas, &alt_parent)) {
      pos_q = pos0 + (alt_parent + 1) + (s - tas);
    }
  }
  const int32_t rope_pos = pos_q + (d_b_rope_delta ? d_b_rope_delta[slot] : 0);

  if (h == 4) {
    const size_t sl_off = (static_cast<size_t>(slot) * n_full + fi) * kBatchQsaRawRing;
    b_qsa_raw_k[(sl_off + static_cast<size_t>(pos_phys & (kBatchQsaRawRing - 1))) * 128 + d] =
        __float2half_rn(qsa_qk[static_cast<size_t>(m) * 640 + 512 + d]);
    return;
  }

  __shared__ float s_vec[128];
  __shared__ float smem[4];
  __shared__ float s_inv;

  const float v = qsa_qk[static_cast<size_t>(m) * 640 + h * 128 + d];
  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_inv = eval_rsqrt(is_neutr, tbl, tot * (1.0f / 128.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  s_vec[d] = v * s_inv * q_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  qsa_qrot[(static_cast<size_t>(m) * 4 + h) * 128 + d] = __float2half_rn(out_v);
}

// Batched Phase 2: Pool newly completed 4-token blocks per slot -> d_b_qsa_blk_k[slot, fi, b, 128]
// Grid: dim3(max_blks_per_slot, B), Block: 128
__global__ __launch_bounds__(128)
void k_qsa_pool_blocks_batch_seqs_fp16(
    const __half* __restrict__ b_qsa_raw_k,  // [cap, n_full, 16, 128]
    const float* __restrict__ k_norm_w,      // [128]
    __half* __restrict__ b_qsa_blk_k,        // [cap, n_full, max_blks, 128]
    int32_t n_full, int32_t fi, int32_t max_blks,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_off,
    int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_b_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_b_rope_delta = nullptr,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  int32_t as_parent = 0;
  if (d_alt_start != nullptr) {
    const int32_t as_raw = *d_alt_start;
    if ((as_raw & 0xFFFF) <= 0 || d_alt_cnt == nullptr || *d_alt_cnt <= 0) return;
    as_parent = (as_raw >> 16) & 0xFF;
  }
  const int bi = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const float eff_yarn = d_b_yarn_ptr ? d_b_yarn_ptr[slot] : yarn_factor;
  const int32_t pos0 = d_pos_b[bi];
  const int32_t sb = (d_alt_start != nullptr) ? (as_parent + 1 + *d_alt_cnt) : (d_tok_off ? (d_tok_off[bi + 1] - d_tok_off[bi]) : S);
  const int32_t b_first = pos0 >> 2;
  const int32_t b_end = (pos0 + sb) >> 2;
  const int32_t b = b_first + static_cast<int32_t>(blockIdx.x);
  if (b >= b_end || b >= max_blks) return;

  const int d = threadIdx.x;
  const int32_t p_start = b << 2;
  const int32_t rope_p_start = p_start + (d_b_rope_delta ? d_b_rope_delta[slot] : 0);
  const int32_t rm = kBatchQsaRawRing - 1;
  const __half* raw_sl = b_qsa_raw_k + (static_cast<size_t>(slot) * n_full + fi) * kBatchQsaRawRing * 128;
  const float m_raw = 0.25f * (
      __half2float(raw_sl[static_cast<size_t>((p_start + 0) & rm) * 128 + d]) +
      __half2float(raw_sl[static_cast<size_t>((p_start + 1) & rm) * 128 + d]) +
      __half2float(raw_sl[static_cast<size_t>((p_start + 2) & rm) * 128 + d]) +
      __half2float(raw_sl[static_cast<size_t>((p_start + 3) & rm) * 128 + d]));
  const float v = __half2float(__float2half_rn(m_raw));

  __shared__ float s_vec[128];
  __shared__ float smem[4];
  __shared__ float s_inv;

  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_inv = eval_rsqrt(is_neutr, tbl, tot * (1.0f / 128.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  s_vec[d] = v * s_inv * k_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(rope_p_start, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(rope_p_start, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  __half* blk_sl = b_qsa_blk_k + (static_cast<size_t>(slot) * n_full + fi) * max_blks * 128;
  blk_sl[static_cast<size_t>(b) * 128 + d] = __float2half_rn(out_v);
}

// Batched Phase 3a: Split-K Decode QSA Scorer across B independent slots
// Grid: dim3(n_sp, M), Block: 256
__global__ __launch_bounds__(256)
void k_qsa_score_decode_splitk_batch_seqs_fp16(
    const __half* __restrict__ qsa_qrot,     // [M, 4, 128]
    const __half* __restrict__ b_qsa_blk_k,  // [cap, n_full, max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,   // [M, max_blks]
    int32_t n_full, int32_t fi, int32_t max_blks,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ d_tok_s,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int sp = blockIdx.x;
  const int m = blockIdx.y;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) return;
  const int s = d_tok_s ? d_tok_s[m] : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const int32_t pos0 = d_pos_b[bi];
  int32_t blk_lim_pos = pos0 + s;
  if (d_tree_alt_start != nullptr && bi == 0) {
    int32_t tas = 0, alt_parent = 0;  // [W8-B] multi-branch QSA block limit
    if (st_tree_slot_branch(*d_tree_alt_start, s, &tas, &alt_parent)) blk_lim_pos = pos0 + alt_parent;
  }
  const int32_t n_blks = (blk_lim_pos + 1) >> 2;
  if (n_blks <= kQsaTopkBlks) return;

  const int32_t n_sp = static_cast<int32_t>(gridDim.x);
  const int32_t chunk = (n_blks + n_sp - 1) / n_sp;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks, b_beg + chunk);
  if (b_beg >= b_end) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ __half2 s_q[4][64];
  {
    const int h = tid >> 6;
    const int d2 = tid & 63;
    s_q[h][d2] = *reinterpret_cast<const __half2*>(qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
  }
  __syncthreads();

  const int lane2 = lane << 1;
  const __half2 q0_a = s_q[0][lane2], q0_b = s_q[0][lane2 + 1];
  const __half2 q1_a = s_q[1][lane2], q1_b = s_q[1][lane2 + 1];
  const __half2 q2_a = s_q[2][lane2], q2_b = s_q[2][lane2 + 1];
  const __half2 q3_a = s_q[3][lane2], q3_b = s_q[3][lane2 + 1];
  const __half* blk_sl = b_qsa_blk_k + (static_cast<size_t>(slot) * n_full + fi) * max_blks * 128;
  uint16_t* sc_row = qsa_scores_u16 + static_cast<size_t>(m) * max_blks;

  for (int b = b_beg + wid; b < b_end; b += 8) {
    const __half2* kp = reinterpret_cast<const __half2*>(blk_sl + static_cast<size_t>(b) * 128 + (lane2 << 1));
    const __half2 ka = __ldg(kp);
    const __half2 kb = __ldg(kp + 1);
    const float2 f0 = __half22float2(__hfma2(q0_b, kb, __hmul2(q0_a, ka)));
    const float2 f1 = __half22float2(__hfma2(q1_b, kb, __hmul2(q1_a, ka)));
    const float2 f2 = __half22float2(__hfma2(q2_b, kb, __hmul2(q2_a, ka)));
    const float2 f3 = __half22float2(__hfma2(q3_b, kb, __hmul2(q3_a, ka)));
    const float d0 = warp_reduce_sum(f0.x + f0.y);
    const float d1 = warp_reduce_sum(f1.x + f1.y);
    const float d2 = warp_reduce_sum(f2.x + f2.y);
    const float d3 = warp_reduce_sum(f3.x + f3.y);
    if (lane == 0) {
      const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      sc_row[b] = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
    }
  }
}

// Wave 2C: Multi-Token Same-Slot QSA Scorer (up to 8x QSA blk_k DRAM cut, 100% bit-exact!)
// Streams b_qsa_blk_k[slot, fi, b] ONCE per slot for up to 8 tokens at a time (loops in 8-tok tiles
// for sb > 8, e.g. Online SAM, so it is 100% CUDA-Graph-safe for uniform & ragged batches alike).
// Grid: dim3(n_sp, B_seqs), Block: 256 (8 warps, 0 SMEM bank conflicts!)
__global__ __launch_bounds__(256)
void k_qsa_score_decode_multitok_batch_seqs_fp16(
    const __half* __restrict__ qsa_qrot,     // [M, 4, 128]
    const __half* __restrict__ b_qsa_blk_k,  // [cap, n_full, max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,   // [M, max_blks]
    int32_t n_full, int32_t fi, int32_t max_blks,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_off,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int sp = blockIdx.x;
  const int bi = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (sb <= 0) return;

  const int32_t pos0 = d_pos_b[bi];
  const int32_t tas_raw = (d_tree_alt_start != nullptr && bi == 0) ? *d_tree_alt_start : 0;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int lane2 = lane << 1;

  // Split even/odd half2 pairs across [32] lane banks -> 8 KiB SMEM, 0 bank conflicts!
  __shared__ __half2 s_qa[8][4][32];
  __shared__ __half2 s_qb[8][4][32];

  const __half* blk_sl = b_qsa_blk_k + (static_cast<size_t>(slot) * n_full + fi) * max_blks * 128;
  const int32_t n_sp = static_cast<int32_t>(gridDim.x);

  for (int s0 = 0; s0 < sb; s0 += 8) {
    const int n_chunk = min(8, sb - s0);
    int32_t n_blks_u[8];
    int32_t max_n_blks = 0;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u < n_chunk) {
        const int s = s0 + u;
        int32_t tas_u = 0, ap_u = 0;  // [W8-B] multi-branch QSA multitok limit
        const int32_t blk_lim_pos = st_tree_slot_branch(tas_raw, s, &tas_u, &ap_u) ? (pos0 + ap_u) : (pos0 + s);
        const int32_t nb = (blk_lim_pos + 1) >> 2;
        n_blks_u[u] = nb;
        if (nb > max_n_blks) max_n_blks = nb;
      } else {
        n_blks_u[u] = 0;
      }
    }
    if (max_n_blks <= kQsaTopkBlks) continue;

    const int32_t chunk = (max_n_blks + n_sp - 1) / n_sp;
    const int32_t b_beg = sp * chunk;
    const int32_t b_end = min(max_n_blks, b_beg + chunk);
    if (b_beg >= b_end) continue;

    const int h = tid >> 6;
    const int d2 = tid & 63;
    const int d_lane = d2 >> 1;
    const bool is_b = (d2 & 1) != 0;
    for (int u = 0; u < n_chunk; ++u) {
      const int m = m0 + s0 + u;
      const __half2 qv = *reinterpret_cast<const __half2*>(
          qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
      if (!is_b) s_qa[u][h][d_lane] = qv;
      else       s_qb[u][h][d_lane] = qv;
    }
    __syncthreads();

    for (int b = b_beg + wid; b < b_end; b += 8) {
      // Single coalesced 64-bit load per lane (256B = two 128B sectors per warp), reused across all n_chunk tokens!
      const uint2 kab = __ldg(reinterpret_cast<const uint2*>(
          blk_sl + static_cast<size_t>(b) * 128 + (lane2 << 1)));
      const __half2 ka = *reinterpret_cast<const __half2*>(&kab.x);
      const __half2 kb = *reinterpret_cast<const __half2*>(&kab.y);
      for (int u = 0; u < n_chunk; ++u) {
        if (n_blks_u[u] <= kQsaTopkBlks || b >= n_blks_u[u]) continue;
        const float2 f0 = __half22float2(__hfma2(s_qb[u][0][lane], kb, __hmul2(s_qa[u][0][lane], ka)));
        const float2 f1 = __half22float2(__hfma2(s_qb[u][1][lane], kb, __hmul2(s_qa[u][1][lane], ka)));
        const float2 f2 = __half22float2(__hfma2(s_qb[u][2][lane], kb, __hmul2(s_qa[u][2][lane], ka)));
        const float2 f3 = __half22float2(__hfma2(s_qb[u][3][lane], kb, __hmul2(s_qa[u][3][lane], ka)));
        const float d0 = warp_reduce_sum(f0.x + f0.y);
        const float d1 = warp_reduce_sum(f1.x + f1.y);
        const float d2s = warp_reduce_sum(f2.x + f2.y);
        const float d3 = warp_reduce_sum(f3.x + f3.y);
        if (lane == 0) {
          const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2s, 0.0f) + fmaxf(d3, 0.0f);
          qsa_scores_u16[static_cast<size_t>(m0 + s0 + u) * max_blks + b] =
              __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
        }
      }
    }
    if (s0 + 8 < sb) __syncthreads();
  }
}

// [Track D Item #1] Opt-in IR-Band Partial-RoPE + Mean-Centered Unit-Sphere QSA Scorer
// Strictly behind STRATA_QSA_IR_BAND=1 (default OFF -> baseline splitk/multitok kernels 100% untouched!).
// Zero extra VRAM, zero extra SMEM, zero .local register spills (flat scalar warp reductions).
// Grid: dim3(n_sp, M), Block: 256
__global__ __launch_bounds__(256)
void k_qsa_score_decode_ir_band_batch_seqs_fp16(
    const __half* __restrict__ qsa_qrot,     // [M, 4, 128]
    const __half* __restrict__ b_qsa_blk_k,  // [cap, n_full, max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,   // [M, max_blks]
    int32_t n_full, int32_t fi, int32_t max_blks,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ d_tok_s,
    strata::coherence::IrSubspaceMask ir_mask,
    float centroid_weight,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int sp = blockIdx.x;
  const int m = blockIdx.y;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) return;
  const int s = d_tok_s ? d_tok_s[m] : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const int32_t pos0 = d_pos_b[bi];
  int32_t blk_lim_pos = pos0 + s;
  if (d_tree_alt_start != nullptr && bi == 0) {
    int32_t tas = 0, alt_parent = 0;
    if (st_tree_slot_branch(*d_tree_alt_start, s, &tas, &alt_parent)) blk_lim_pos = pos0 + alt_parent;
  }
  const int32_t n_blks = (blk_lim_pos + 1) >> 2;
  if (n_blks <= kQsaTopkBlks) return;

  const int32_t n_sp = static_cast<int32_t>(gridDim.x);
  const int32_t chunk = (n_blks + n_sp - 1) / n_sp;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks, b_beg + chunk);
  if (b_beg >= b_end) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ __half2 s_q[4][64];
  {
    const int h = tid >> 6;
    const int d2 = tid & 63;
    s_q[h][d2] = *reinterpret_cast<const __half2*>(qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
  }
  __syncthreads();

  const int lane2 = lane << 1;
  const int d_base = lane << 2;
  const float m0 = ir_mask.contains(d_base + 0) ? 1.0f : 0.0f;
  const float m1 = ir_mask.contains(d_base + 1) ? 1.0f : 0.0f;
  const float m2 = ir_mask.contains(d_base + 2) ? 1.0f : 0.0f;
  const float m3 = ir_mask.contains(d_base + 3) ? 1.0f : 0.0f;
  const float inv_n_ir = (ir_mask.n_ir > 0) ? (1.0f / static_cast<float>(ir_mask.n_ir)) : 0.0f;

  const __half2 q0_a = s_q[0][lane2], q0_b = s_q[0][lane2 + 1];
  const __half2 q1_a = s_q[1][lane2], q1_b = s_q[1][lane2 + 1];
  const __half2 q2_a = s_q[2][lane2], q2_b = s_q[2][lane2 + 1];
  const __half2 q3_a = s_q[3][lane2], q3_b = s_q[3][lane2 + 1];
  const float2 q0fa = __half22float2(q0_a), q0fb = __half22float2(q0_b);
  const float2 q1fa = __half22float2(q1_a), q1fb = __half22float2(q1_b);
  const float2 q2fa = __half22float2(q2_a), q2fb = __half22float2(q2_b);
  const float2 q3fa = __half22float2(q3_a), q3fb = __half22float2(q3_b);

  const __half* blk_sl = b_qsa_blk_k + (static_cast<size_t>(slot) * n_full + fi) * max_blks * 128;
  uint16_t* sc_row = qsa_scores_u16 + static_cast<size_t>(m) * max_blks;

  for (int b = b_beg + wid; b < b_end; b += 8) {
    const __half2* kp = reinterpret_cast<const __half2*>(blk_sl + static_cast<size_t>(b) * 128 + (lane2 << 1));
    const __half2 ka = __ldg(kp);
    const __half2 kb = __ldg(kp + 1);
    const float2 kfa = __half22float2(ka);
    const float2 kfb = __half22float2(kb);

    // Baseline full dot across 4 QSA heads
    const float2 f0 = __half22float2(__hfma2(q0_b, kb, __hmul2(q0_a, ka)));
    const float2 f1 = __half22float2(__hfma2(q1_b, kb, __hmul2(q1_a, ka)));
    const float2 f2 = __half22float2(__hfma2(q2_b, kb, __hmul2(q2_a, ka)));
    const float2 f3 = __half22float2(__hfma2(q3_b, kb, __hmul2(q3_a, ka)));
    const float d0 = warp_reduce_sum(f0.x + f0.y);
    const float d1 = warp_reduce_sum(f1.x + f1.y);
    const float d2 = warp_reduce_sum(f2.x + f2.y);
    const float d3 = warp_reduce_sum(f3.x + f3.y);

    // Mean-centered unit-sphere IR-band centroid contribution on M_IR (0 extra SMEM / 0 spills)
    // [NEW-P0-2] Broadcast lane-0 reduced mu_b & inv_cn to all 32 logical warp lanes
    float mu_b = warp_reduce_sum(kfa.x * m0 + kfa.y * m1 + kfb.x * m2 + kfb.y * m3) * inv_n_ir;
    mu_b = __shfl_sync(0xFFFFFFFFu, mu_b, 0);
    const float c0 = (kfa.x - mu_b) * m0;
    const float c1 = (kfa.y - mu_b) * m1;
    const float c2 = (kfb.x - mu_b) * m2;
    const float c3 = (kfb.y - mu_b) * m3;
    const float cn2 = warp_reduce_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
    float inv_cn = (lane == 0) ? rsqrtf(fmaxf(cn2, 1.0e-12f)) : 0.0f;
    inv_cn = __shfl_sync(0xFFFFFFFFu, inv_cn, 0);
    const float u0 = c0 * inv_cn, u1 = c1 * inv_cn, u2 = c2 * inv_cn, u3 = c3 * inv_cn;
    const float ir0 = warp_reduce_sum(q0fa.x * u0 + q0fa.y * u1 + q0fb.x * u2 + q0fb.y * u3);
    const float ir1 = warp_reduce_sum(q1fa.x * u0 + q1fa.y * u1 + q1fb.x * u2 + q1fb.y * u3);
    const float ir2 = warp_reduce_sum(q2fa.x * u0 + q2fa.y * u1 + q2fb.x * u2 + q2fb.y * u3);
    const float ir3 = warp_reduce_sum(q3fa.x * u0 + q3fa.y * u1 + q3fb.x * u2 + q3fb.y * u3);

    if (lane == 0) {
      const float sc_base = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      const float sc_ir   = fmaxf(ir0, 0.0f) + fmaxf(ir1, 0.0f) + fmaxf(ir2, 0.0f) + fmaxf(ir3, 0.0f);
      const float sc = sc_base + centroid_weight * sc_ir;
      sc_row[b] = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
    }
  }
}

// Batched Phase 3b: Exact 15-bit uint16_t Top-512 Selection + Ascending Bitonic Sort per token m
// Optional [Track D Item #2] Participation-Ratio Adaptive Top-K (pr_enabled != 0, default 0 = 0-bit diff!)
// Grid: dim3(M, 1), Block: 256, Dynamic SMEM: kQsaTopkSmemBytes (71,744 B)
__global__ __launch_bounds__(256, 1)
void k_qsa_topk_from_u16_batch_seqs_fp16(
    const uint16_t* __restrict__ qsa_scores_u16,  // [M, max_blks]
    int32_t* __restrict__ qsa_sel_blks,           // [M, kQsaTopkBlks]
    int32_t* __restrict__ qsa_n_sel,              // [M] (-1 => dense causal, else k_eff <= 512)
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ d_tok_s,
    int32_t max_blks,
    const int32_t* __restrict__ d_tree_alt_start = nullptr,
    const uint8_t* __restrict__ ph_exact_mask = nullptr,
    uint32_t* __restrict__ ph_unexact_hits = nullptr,
    int32_t ph_lazy_slots = 0,
    int32_t ph_mask_stride = 0,
    int32_t pr_enabled = 0,
    float   pr_tau     = 1.0f,
    float   pr_gamma   = 1.5f,
    int32_t pr_k_min   = 32) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) {
    if (tid == 0) qsa_n_sel[m] = -1;
    return;
  }
  const int s = d_tok_s ? d_tok_s[m] : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) {
    if (tid == 0) qsa_n_sel[m] = -1;
    return;
  }
  const int32_t pos0 = d_pos_b[bi];
  int32_t blk_lim_pos = pos0 + s;
  if (d_tree_alt_start != nullptr && bi == 0) {
    int32_t tas = 0, alt_parent = 0;  // [W8-B] multi-branch QSA block limit
    if (st_tree_slot_branch(*d_tree_alt_start, s, &tas, &alt_parent)) blk_lim_pos = pos0 + alt_parent;
  }
  const int32_t n_blks = (blk_lim_pos + 1) >> 2;
  if (n_blks <= kQsaTopkBlks) {
    if (tid == 0) qsa_n_sel[m] = -1;
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw);
  int32_t*  s_sel  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes);
  int32_t*  s_sub  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes + 2048);
  uint32_t* s_meta = reinterpret_cast<uint32_t*>(smem_raw + kQsaHistBytes + 2048 + kQsaHistSub * 2048);

  uint4* h4 = reinterpret_cast<uint4*>(s_hist);
  for (int i = tid; i < (kQsaHistBins >> 2); i += 256) h4[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 16) s_meta[tid] = 0u;
  __syncthreads();

  const uint16_t* sc_row = qsa_scores_u16 + static_cast<size_t>(m) * max_blks;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
  const int n_vec = aligned16 ? (n_blks >> 3) : 0;
  const int tail_b0 = n_vec << 3;
  const uint4* sc_v = reinterpret_cast<const uint4*>(sc_row);

  auto h14_add = [&](uint32_t u) {
    if (u != 0u) atomicAdd(&s_hist[u >> kQsaHistShift], 1u);
  };
  for (int vi = tid; vi < n_vec; vi += 256) {
    const uint4 v = __ldg(sc_v + vi);
    h14_add(v.x & 0xFFFFu); h14_add(v.x >> 16);
    h14_add(v.y & 0xFFFFu); h14_add(v.y >> 16);
    h14_add(v.z & 0xFFFFu); h14_add(v.z >> 16);
    h14_add(v.w & 0xFFFFu); h14_add(v.w >> 16);
  }
  for (int b = tail_b0 + tid; b < n_blks; b += 256) h14_add(__ldg(sc_row + b));
  __syncthreads();

  {
    const int base = tid * kQsaHistBinsPerThr;
    uint32_t s = 0u;
    #pragma unroll 8
    for (int k = 0; k < kQsaHistBinsPerThr; ++k) {
      if (base + k > 0) s += s_hist[base + k];
    }
    s_sub[tid] = static_cast<int32_t>(s);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t cum = 0u;
    int grp_hit = -1;
    for (int g = 255; g >= 0; --g) {
      const uint32_t gc = static_cast<uint32_t>(s_sub[g]);
      if (cum + gc >= static_cast<uint32_t>(kQsaTopkBlks)) { grp_hit = g; break; }
      cum += gc;
    }
    uint32_t b0 = 0u;
    if (grp_hit >= 0) {
      const int hi = grp_hit * kQsaHistBinsPerThr + kQsaHistBinsPerThr - 1;
      const int lo = max(1, grp_hit * kQsaHistBinsPerThr);
      for (int i = hi; i >= lo; --i) {
        const uint32_t c = s_hist[i];
        if (cum + c >= static_cast<uint32_t>(kQsaTopkBlks)) { b0 = static_cast<uint32_t>(i); break; }
        cum += c;
      }
    }
    s_meta[0] = b0;
    s_meta[1] = static_cast<uint32_t>(kQsaTopkBlks) - cum;
  }
  __syncthreads();

  const uint32_t bin0  = s_meta[0];
  const uint32_t need0 = s_meta[1];
  const uint32_t u_lo  = (bin0 << kQsaHistShift);
  const uint32_t u_hi  = u_lo | static_cast<uint32_t>(kQsaHistSub - 1);
  auto pick2 = [&](uint32_t u, int32_t b_idx) {
    if (u > u_hi) {
      const uint32_t po = atomicAdd(&s_meta[4], 1u);
      if (po < static_cast<uint32_t>(kQsaTopkBlks)) s_sel[po] = b_idx;
    } else if (u >= u_lo) {
      const uint32_t sub = u_hi - u;
      const uint32_t po = atomicAdd(&s_meta[5 + sub], 1u);
      if (po < need0) s_sub[sub * kQsaTopkBlks + po] = b_idx;
    }
  };
  for (int vi = tid; vi < n_vec; vi += 256) {
    const uint4 v = __ldg(sc_v + vi);
    const int32_t b0 = vi << 3;
    pick2(v.x & 0xFFFFu, b0 + 0); pick2(v.x >> 16, b0 + 1);
    pick2(v.y & 0xFFFFu, b0 + 2); pick2(v.y >> 16, b0 + 3);
    pick2(v.z & 0xFFFFu, b0 + 4); pick2(v.z >> 16, b0 + 5);
    pick2(v.w & 0xFFFFu, b0 + 6); pick2(v.w >> 16, b0 + 7);
  }
  for (int b = tail_b0 + tid; b < n_blks; b += 256) pick2(__ldg(sc_row + b), b);
  __syncthreads();

  uint32_t dst_off = s_meta[4];
  uint32_t rem_need = need0;
  #pragma unroll
  for (int sub = 0; sub < kQsaHistSub; ++sub) {
    const uint32_t take = min(s_meta[5 + sub], rem_need);
    for (uint32_t i = static_cast<uint32_t>(tid); i < take; i += 256u) {
      if (dst_off + i < static_cast<uint32_t>(kQsaTopkBlks)) {
        s_sel[dst_off + i] = s_sub[sub * kQsaTopkBlks + i];
      }
    }
    dst_off += take;
    rem_need -= take;
  }
  __syncthreads();

  int32_t k_eff = kQsaTopkBlks;
  if (pr_enabled != 0) {
    // [Track D Item #2] Reuse dead s_hist SMEM (3,136 B <= kQsaHistBytes -> 0 extra SMEM, 0 B spills):
    float*    s_pr_scores  = reinterpret_cast<float*>(s_hist);
    uint16_t* s_pr_u16     = reinterpret_cast<uint16_t*>(s_pr_scores + kQsaTopkBlks);
    float*    s_pr_scratch = reinterpret_cast<float*>(s_pr_scores + kQsaTopkBlks + 256);
    auto u16_to_f32_pr = [](uint16_t u) -> float {
      __half h;
      memcpy(&h, &u, sizeof(h));
      return __half2float(h);
    };
    const int32_t b0_id = s_sel[tid];
    const int32_t b1_id = s_sel[tid + 256];
    const uint16_t u0 = (b0_id >= 0 && b0_id < n_blks) ? __ldg(sc_row + b0_id) : 0u;
    const uint16_t u1 = (b1_id >= 0 && b1_id < n_blks) ? __ldg(sc_row + b1_id) : 0u;
    s_pr_u16[tid]          = u0;
    s_pr_u16[tid + 256]    = u1;
    s_pr_scores[tid]       = u16_to_f32_pr(u0);
    s_pr_scores[tid + 256] = u16_to_f32_pr(u1);
    __syncthreads();

    k_eff = strata::coherence::device_detail::block_pr_adaptive_topk_256(
        s_pr_scores, kQsaTopkBlks, kQsaTopkBlks, pr_tau, pr_gamma, pr_k_min, tid, s_pr_scratch);
    __syncthreads();

    if (k_eff < kQsaTopkBlks) {
      // Bitonic sort (s_pr_u16, s_sel) in DESCENDING score order (tie-break smaller block ID)
      // so s_sel[0..k_eff-1] retains the EXACT top k_eff highest-scoring blocks!
      for (int k = 2; k <= kQsaTopkBlks; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          const int mask = j - 1;
          const int i = ((tid & ~mask) << 1) | (tid & mask);
          const int ixj = i | j;
          const bool asc = ((i & k) == 0);
          const uint16_t ua = s_pr_u16[i];
          const uint16_t ub = s_pr_u16[ixj];
          const int32_t  ba = s_sel[i];
          const int32_t  bb = s_sel[ixj];
          const bool a_after_b = (ua < ub) || (ua == ub && ba > bb);
          if (a_after_b == asc) {
            s_pr_u16[i] = ub; s_pr_u16[ixj] = ua;
            s_sel[i]    = bb; s_sel[ixj]    = ba;
          }
          __syncthreads();
        }
      }
      if (tid >= k_eff)       s_sel[tid]       = 0x7FFFFFFF;
      if (tid + 256 >= k_eff) s_sel[tid + 256] = 0x7FFFFFFF;
      __syncthreads();
    }
  }

  for (int k = 2; k <= kQsaTopkBlks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int mask = j - 1;
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int ixj = i | j;
      const bool asc = ((i & k) == 0);
      const int32_t a = s_sel[i];
      const int32_t b = s_sel[ixj];
      if ((a > b) == asc) { s_sel[i] = b; s_sel[ixj] = a; }
      __syncthreads();
    }
  }

  int32_t* dst = qsa_sel_blks + static_cast<size_t>(m) * kQsaTopkBlks;
  const int32_t b0_sel = s_sel[tid];
  const int32_t b1_sel = s_sel[tid + 256];
  dst[tid]       = (tid < k_eff) ? b0_sel : -1;
  dst[tid + 256] = (tid + 256 < k_eff) ? b1_sel : -1;
  if (ph_exact_mask != nullptr && ph_unexact_hits != nullptr &&
      slot < ph_lazy_slots && ph_mask_stride > 0) {
    const size_t base_m = static_cast<size_t>(slot) * static_cast<size_t>(ph_mask_stride);
    if (tid < k_eff && b0_sel >= 0 && b0_sel < ph_mask_stride && __ldg(ph_exact_mask + base_m + b0_sel) == 0u) {
      atomicAdd(ph_unexact_hits + base_m + b0_sel, 1u);
    }
    if (tid + 256 < k_eff && b1_sel >= 0 && b1_sel < ph_mask_stride && __ldg(ph_exact_mask + base_m + b1_sel) == 0u) {
      atomicAdd(ph_unexact_hits + base_m + b1_sel, 1u);
    }
  }
  if (tid == 0) qsa_n_sel[m] = k_eff;
}


// Single-stream DFly2 MTP QSA Index Share snapshot (row_idx < 0 invalidates -> dense fallback)
// Wave V14: Target-Guided Long-Context Draft Attention (Layer-43 guide, gated at ctx > min_ctx=65536,
// keeping local_win=14336 recent contiguous tokens + up to 2048 distant QSA tokens with zero overlap!).
// Grid: 1, Block: 256
__global__ __launch_bounds__(256)
void k_mtp_qsa_snapshot_single(
    const int32_t* __restrict__ qsa_sel_blks,  // [M, kQsaTopkBlks] (may be nullptr if row_idx < 0)
    const int32_t* __restrict__ qsa_n_sel,     // [M]
    const int32_t* __restrict__ d_pos0,        // base pos of target batch
    int32_t row_idx,
    int32_t* __restrict__ out_sel_blks,        // [kQsaTopkBlks]
    int32_t* __restrict__ out_n_sel,           // [1]
    int32_t* __restrict__ out_tail0,           // [1]
    int32_t grp_stride = 1,
    int32_t min_ctx = 65536,
    int32_t local_win = 14336) {
  __shared__ int32_t s_blks[kQsaTopkBlks];
  const int tid = threadIdx.x;
  if (row_idx < 0 || !qsa_sel_blks || !qsa_n_sel || !d_pos0) {
    if (tid == 0) { out_n_sel[0] = -1; out_tail0[0] = -1; }
    return;
  }
  const int32_t src_row = (grp_stride > 1) ? (row_idx / grp_stride) : row_idx;
  const int32_t n = qsa_n_sel[src_row];
  const int32_t tail_pos = (grp_stride > 1) ? ((*d_pos0) + src_row * grp_stride) : ((*d_pos0) + row_idx + 1);
  if (n < 0 || tail_pos <= min_ctx) {
    if (tid == 0) { out_n_sel[0] = -1; out_tail0[0] = -1; }
    return;
  }
  const int32_t tail0_pos = (local_win > 0) ? max(0, ((tail_pos - local_win) >> 2) << 2) : ((tail_pos >> 2) << 2);
  const int32_t tail0_blk = tail0_pos >> 2;
  const int32_t* src = qsa_sel_blks + static_cast<size_t>(src_row) * kQsaTopkBlks;
  const int32_t b0 = (tid < n) ? src[tid] : -1;
  const int32_t b1 = (tid + 256 < n) ? src[tid + 256] : -1;
  s_blks[tid]       = (b0 >= 0 && b0 < tail0_blk) ? b0 : -1;
  s_blks[tid + 256] = (b1 >= 0 && b1 < tail0_blk) ? b1 : -1;
  __syncthreads();
  if (tid == 0) {
    int32_t cnt = 0;
    const int32_t lim = (n < kQsaTopkBlks) ? n : kQsaTopkBlks;
    for (int32_t i = 0; i < lim; ++i) {
      const int32_t bk = s_blks[i];
      if (bk >= 0) out_sel_blks[cnt++] = bk;
    }
    out_n_sel[0] = cnt;
    out_tail0[0] = tail0_pos;
  }
}

// Batched DFly2 MTP QSA Index Share scatter: saves each slot's accepted guide-layer QSA top-512 distant snapshot!
// Grid: dim3(1, B), Block: 256
__global__ __launch_bounds__(256)
void k_scatter_slot_qsa_last_batch(
    const int32_t* __restrict__ qsa_sel_blks,   // [M, kQsaTopkBlks] (nullptr => invalidate all B slots!)
    const int32_t* __restrict__ qsa_n_sel,      // [M]
    const int32_t* __restrict__ d_slot_ids,     // [B]
    const int32_t* __restrict__ d_pos_b,        // [B]
    const int32_t* __restrict__ d_m_acc,        // [B] (nullptr => m_acc = 1, S = 1)
    int32_t S, int32_t B,
    const int32_t* __restrict__ d_tok_off,      // [B+1] (nullptr => uniform S)
    int32_t* __restrict__ b_mtp_qsa_sel_blks,   // [cap, kQsaTopkBlks]
    int32_t* __restrict__ b_mtp_qsa_n_sel,      // [cap]
    int32_t* __restrict__ b_mtp_qsa_tail0,      // [cap]
    int32_t grp_stride = 1,
    int32_t min_ctx = 65536,
    int32_t local_win = 14336) {
  __shared__ int32_t s_blks[kQsaTopkBlks];
  const int bi = blockIdx.y;
  if (bi >= B) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const int tid = threadIdx.x;
  if (!qsa_sel_blks || !qsa_n_sel || !d_pos_b) {
    if (tid == 0) { b_mtp_qsa_n_sel[slot] = -1; b_mtp_qsa_tail0[slot] = -1; }
    return;
  }
  const int32_t m_acc = d_m_acc ? max(1, d_m_acc[bi]) : 1;
  const int32_t m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int32_t rel = (grp_stride > 1) ? ((m_acc - 1) / grp_stride) : (m_acc - 1);
  const int32_t row = m0 + rel;
  const int32_t n = qsa_n_sel[row];
  const int32_t tail_pos = (grp_stride > 1) ? (d_pos_b[bi] + rel * grp_stride) : (d_pos_b[bi] + m_acc);
  if (n < 0 || tail_pos <= min_ctx) {
    if (tid == 0) { b_mtp_qsa_n_sel[slot] = -1; b_mtp_qsa_tail0[slot] = -1; }
    return;
  }
  const int32_t tail0_pos = (local_win > 0) ? max(0, ((tail_pos - local_win) >> 2) << 2) : ((tail_pos >> 2) << 2);
  const int32_t tail0_blk = tail0_pos >> 2;
  const int32_t* src = qsa_sel_blks + static_cast<size_t>(row) * kQsaTopkBlks;
  const int32_t b0 = (tid < n) ? src[tid] : -1;
  const int32_t b1 = (tid + 256 < n) ? src[tid + 256] : -1;
  s_blks[tid]       = (b0 >= 0 && b0 < tail0_blk) ? b0 : -1;
  s_blks[tid + 256] = (b1 >= 0 && b1 < tail0_blk) ? b1 : -1;
  __syncthreads();
  if (tid == 0) {
    int32_t* dst = b_mtp_qsa_sel_blks + static_cast<size_t>(slot) * kQsaTopkBlks;
    int32_t cnt = 0;
    const int32_t lim = (n < kQsaTopkBlks) ? n : kQsaTopkBlks;
    for (int32_t i = 0; i < lim; ++i) {
      const int32_t bk = s_blks[i];
      if (bk >= 0) dst[cnt++] = bk;
    }
    b_mtp_qsa_n_sel[slot] = cnt;
    b_mtp_qsa_tail0[slot] = tail0_pos;
  }
}

// =============================================================================
// [LANE-D] Section 2B: 2-Level Bit-Exact De-RoPE Hierarchical QSA Index (blk_k_L2)
//                      + Optional FP8 E4M3 blk_k (STRATA_QSA_FP8_BLKK=1)
// =============================================================================
// Mathematical Guarantee (100.000% Bit-Exact Top-512 sel_blks, 0.0 KL):
//   * Superblock size SB = 8 blocks (32 tokens), compact 144 B/superblock:
//       - 128 B FP8 E4M3 high-freq de-rotated center mu_q[d] = e4m3(mu_f8[d]) * mu_sc
//       -  16 B FP16 ceil-rounded metadata: mu_sc, R_all, R_sub[0..3], K_max, flags
//     Footprint: 4.5 MiB/layer @ 1M ctx, 18.0 MiB/layer @ 4M ctx (fits inside GB10 24 MB L2!).
//   * Orthogonal HF-RoPE de-rotation O_j = R_base(-4*j) on pairs i in [0..min(16, rot/2)):
//       O_j^T O_j = I identically (regardless of YaRN factor, rope_delta, or 3D M-RoPE),
//       so q_h . k_b == (O_j q_h) . (O_j k_b) while eliminating intra-superblock RoPE spin!
//   * Joint-15-Subset ReLU + 4-Subspace Ball Upper Bound:
//       sum_h relu(x_h) = max_{H in 2^{0..3}} sum_{h in H} x_h
//         <= max_{j=0..7} max_{H} [ sum_{h in H} ((O_j q_h).mu_q + delta_h)
//                                   + min(||Q_H||_2 * R_all, sum_g ||Q_{H,S_g}||_2 * R_sub[g]) ]
//     where delta_h = (1/512)*||q_h||_2*K_max + 2e-4 bounds FP16 __hfma2 rounding slack.
//   * Exact Seed Threshold (Stage A2): top-128 center superblocks -> 1,024 distinct blocks
//     scored with exact FP16 dot -> exact 512th score theta_512 <= T_true_512.
//   * Strict Pruning Condition: prune superblock sb ONLY when theta_512 >= 4 AND
//     U_u16(m, sb) < theta_512 (strictly less!) AND sb is complete & valid (flags == 0xA55A)
//     for ALL verify tokens m in sequence bi.
//   * Unpruned superblocks run the EXACT same FP16 __hfma2 scorer as
//     k_qsa_score_decode_multitok_batch_seqs_fp16 (8 warps = 8 blocks of each kept SB!).
//   * 100% CUDA-Graph-safe: dynamic ctx >= 32768 (n_blks >= 8192) gate runs on-device.
// =============================================================================

static constexpr int32_t  kQsaL2SbSize       = 8;      // 8 blocks = 32 tokens per superblock
static constexpr int32_t  kQsaL2SbShift      = 3;      // sb = b >> 3
static constexpr int32_t  kQsaL2SbBytes      = 144;    // 128 B mu_f8 + 16 B meta (9 x 16B)
static constexpr int32_t  kQsaHierMinBlks    = 98304;  // ctx >= 393216 tokens (384K = GB10 24 MiB L2 crossover)
static constexpr int32_t  kQsaHierSeedSbs    = 128;    // Top-128 center SBs -> 1024 blocks -> exact 512th
static constexpr uint16_t kQsaL2ValidMagic   = 0xA55Au;

struct alignas(16) QsaL2Sb {
  uint8_t  mu_f8[128];  // 128 B: FP8 E4M3 quantized HF-de-rotated superblock mean
  uint16_t mu_sc_h;     //   2 B: __half scale for mu_f8
  uint16_t r_all_h;     //   2 B: __half ceil-rounded global L2 radius max_j ||k_dr[j] - mu_q||_2
  uint16_t r_sub0_h;    //   2 B: __half ceil-rounded subspace 0 radius (HF RoPE pairs)
  uint16_t r_sub1_h;    //   2 B: __half ceil-rounded subspace 1 radius (LF RoPE / mid)
  uint16_t r_sub2_h;    //   2 B: __half ceil-rounded subspace 2 radius (NoPE [64..95])
  uint16_t r_sub3_h;    //   2 B: __half ceil-rounded subspace 3 radius (NoPE [96..127])
  uint16_t k_max_h;     //   2 B: __half ceil-rounded max_j ||k[j]||_2 (FP16 __hfma2 rounding bound)
  uint16_t flags;       //   2 B: kQsaL2ValidMagic (0xA55A) iff all 8 blocks valid; else 0 (never prune!)
};
static_assert(sizeof(QsaL2Sb) == 144, "QsaL2Sb must be 144 bytes");

// Optional FP8 E4M3 blk_k storage (STRATA_QSA_FP8_BLKK=1): 8 blocks + 8 FP16 scales = 1,040 B (1.97x smaller than FP16!)
struct alignas(16) QsaFp8BlkGroup {
  uint8_t  k_f8[8][128];  // 1,024 B: 8 blocks x 128 FP8 E4M3 dims (each block 128B aligned)
  uint16_t sc_h[8];       //    16 B: 8 per-block __half scales (amax / 448.0f)
};
static_assert(sizeof(QsaFp8BlkGroup) == 1040, "QsaFp8BlkGroup must be 1040 bytes");

inline size_t st_qsa_l2_layer_bytes(size_t max_blks, size_t gran) {
  const size_t n_sbs = ((max_blks + 7u) >> 3) > 1u ? ((max_blks + 7u) >> 3) : 1u;
  const size_t raw = n_sbs * sizeof(QsaL2Sb);
  return (gran > 0u) ? (((raw + gran - 1u) / gran) * gran) : raw;
}

inline size_t st_qsa_fp8_layer_bytes(size_t max_blks, size_t gran) {
  const size_t n_sbs = ((max_blks + 7u) >> 3) > 1u ? ((max_blks + 7u) >> 3) : 1u;
  const size_t raw = n_sbs * sizeof(QsaFp8BlkGroup);
  return (gran > 0u) ? (((raw + gran - 1u) / gran) * gran) : raw;
}

__device__ __forceinline__ bool st_qsa_is_finite_f32(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float st_qsa_u16_to_f32(uint16_t u) {
  __half h;
  memcpy(&h, &u, sizeof(h));
  return __half2float(h);
}

// Exact upward-rounded non-negative FP16 bit pattern: guarantees decoded FP16 >= x!
__device__ __forceinline__ uint16_t st_f32_to_f16_bits_ceil_pos(float x) {
  if (!(x > 0.0f)) return 0u;
  if (!st_qsa_is_finite_f32(x) || x >= 65504.0f) return 0x7BFFu;
  uint16_t h = __half_as_ushort(__float2half_rn(x)) & 0x7FFFu;
  if (st_qsa_u16_to_f32(h) < x && h < 0x7BFFu) h += 1u;
  return h;
}

// 4-subspace partition preserving rotational invariance of all HF RoPE pairs (i, i + half_rot) in Subspace 0
__device__ __forceinline__ int st_qsa_l2_sub_idx(int d, int half_rot) {
  const int hf = (half_rot < 16) ? half_rot : 16;
  if (d < hf || (d >= half_rot && d < half_rot + hf)) return 0;
  if (d < 64) return 1;
  return (d < 96) ? 2 : 3;
}

// Canonical fixed orthogonal intra-superblock de-rotation angle (-4*j*base_freq[i])
__device__ __forceinline__ void st_qsa_l2_hf_sincos(
    int j, int i, int rotary_dim, float rope_theta, float& out_sn, float& out_cs) {
  if (j == 0 || rotary_dim <= 0) {
    out_sn = 0.0f;
    out_cs = 1.0f;
    return;
  }
  const double freq = pow(static_cast<double>(rope_theta),
                          -static_cast<double>(2 * i) / static_cast<double>(rotary_dim));
  const float ang = -4.0f * static_cast<float>(j) * static_cast<float>(freq);
  __sincosf(ang, &out_sn, &out_cs);
}

// Exact 15-subset joint-head max: max_{H in 2^{0..3}} (sum_{h in H} dm_h + pen[H])
__device__ __forceinline__ float st_qsa_joint15_max(
    float dm0, float dm1, float dm2, float dm3, const float pen[16]) {
  const float s01   = dm0 + dm1;
  const float s02   = dm0 + dm2;
  const float s03   = dm0 + dm3;
  const float s12   = dm1 + dm2;
  const float s13   = dm1 + dm3;
  const float s23   = dm2 + dm3;
  const float s012  = s01 + dm2;
  const float s013  = s01 + dm3;
  const float s023  = s02 + dm3;
  const float s123  = s12 + dm3;
  const float s0123 = s01 + s23;
  float u = 0.0f;
  u = fmaxf(u, dm0   + pen[1]);
  u = fmaxf(u, dm1   + pen[2]);
  u = fmaxf(u, s01   + pen[3]);
  u = fmaxf(u, dm2   + pen[4]);
  u = fmaxf(u, s02   + pen[5]);
  u = fmaxf(u, s12   + pen[6]);
  u = fmaxf(u, s012  + pen[7]);
  u = fmaxf(u, dm3   + pen[8]);
  u = fmaxf(u, s03   + pen[9]);
  u = fmaxf(u, s13   + pen[10]);
  u = fmaxf(u, s013  + pen[11]);
  u = fmaxf(u, s23   + pen[12]);
  u = fmaxf(u, s023  + pen[13]);
  u = fmaxf(u, s123  + pen[14]);
  u = fmaxf(u, s0123 + pen[15]);
  return u;
}

// Coalesced loader for 4 dims of block b (at offset lane*4) from FP16 blk_k or FP8 QsaFp8BlkGroup
template <bool FP8_BLKK>
__device__ __forceinline__ void st_qsa_load_blk_k_h2pair(
    const void* __restrict__ blk_sl_v, int32_t b, int lane, __half2& ka, __half2& kb) {
  if constexpr (!FP8_BLKK) {
    const __half* blk_sl = reinterpret_cast<const __half*>(blk_sl_v);
    const uint2 kab = __ldg(reinterpret_cast<const uint2*>(
        blk_sl + static_cast<size_t>(b) * 128 + (lane << 2)));
    memcpy(&ka, &kab.x, sizeof(ka));
    memcpy(&kb, &kab.y, sizeof(kb));
  } else {
    const QsaFp8BlkGroup* grp = reinterpret_cast<const QsaFp8BlkGroup*>(blk_sl_v) + (b >> 3);
    const int bj = b & 7;
    const float scv = st_qsa_u16_to_f32(__ldg(&grp->sc_h[bj]));
    const __half2 sc2 = __float2half2_rn(scv);
    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(&grp->k_f8[bj][lane << 2]));
    ka = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw4 & 0xFFFFu), sc2, scv);
    kb = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw4 >> 16),     sc2, scv);
  }
}

// Build ONE QsaL2Sb superblock (Block = 128, 1 thread per dim d = 0..127)
template <bool FP8_BLKK>
__device__ __forceinline__ void st_qsa_build_one_l2_sb(
    const void* __restrict__ blk_sl_v,
    QsaL2Sb* __restrict__ l2_dst,
    int32_t sb, int32_t b_end,
    int32_t rotary_dim, float rope_theta) {
  const int d = threadIdx.x;  // 0..127
  const int wid = d >> 5;     // 0..3
  const int lane = d & 31;

  if (((sb + 1) << 3) > b_end) {
    if (d == 0) l2_dst->flags = 0u;
    return;
  }

  __shared__ float s_k[8][128];   // 4,096 B
  __shared__ float s_red[4][6];   // 96 B: [wid][0=all, 1..4=sub0..3, 5=k2/amax]
  __shared__ uint32_t s_ok;
  __shared__ float s_mu_sc;

  if (d == 0) s_ok = 1u;
  __syncthreads();

  const int32_t b0 = sb << 3;
  uint32_t local_ok = 1u;
  if constexpr (!FP8_BLKK) {
    const __half* blk_sl = reinterpret_cast<const __half*>(blk_sl_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = __half2float(__ldg(blk_sl + static_cast<size_t>(b0 + j) * 128 + d));
      if (!st_qsa_is_finite_f32(v)) local_ok = 0u;
      s_k[j][d] = v;
    }
  } else {
    const QsaFp8BlkGroup* grp = reinterpret_cast<const QsaFp8BlkGroup*>(blk_sl_v) + sb;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float scv = st_qsa_u16_to_f32(__ldg(&grp->sc_h[j]));
      const float v = __half2float(__float2half_rn(st_fp8_e4m3_to_f32(__ldg(&grp->k_f8[j][d])) * scv));
      if (!st_qsa_is_finite_f32(v)) local_ok = 0u;
      s_k[j][d] = v;
    }
  }
  if (!local_ok) atomicAnd(&s_ok, 0u);
  __syncthreads();

  const int half_rot = rotary_dim >> 1;
  const int hf = (half_rot < 16) ? half_rot : 16;
  const bool is_hf_lo = (d < hf);
  const bool is_hf_hi = (d >= half_rot && d < half_rot + hf);
  const int pair_i = is_hf_lo ? d : (is_hf_hi ? (d - half_rot) : 0);

  float k_dr[8];
  float mu_sum = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = s_k[j][d];
    if (j > 0 && (is_hf_lo || is_hf_hi)) {
      float sn, cs;
      st_qsa_l2_hf_sincos(j, pair_i, rotary_dim, rope_theta, sn, cs);
      const float a = s_k[j][pair_i];
      const float b = s_k[j][pair_i + half_rot];
      v = is_hf_lo ? (a * cs - b * sn) : (a * sn + b * cs);
    }
    k_dr[j] = v;
    mu_sum += v;
  }
  const float mu_d = mu_sum * 0.125f;

  // Block-wide amax(|mu_d|) -> mu_sc
  float am = fabsf(mu_d);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
  if (lane == 0) s_red[wid][0] = am;
  __syncthreads();
  uint16_t mu_sc_h = 0u;
  if (d == 0) {
    const float amax_mu = fmaxf(fmaxf(s_red[0][0], s_red[1][0]), fmaxf(s_red[2][0], s_red[3][0]));
    mu_sc_h = st_f32_to_f16_bits_ceil_pos(fmaxf(amax_mu * (1.0f / 448.0f), 1.0f / 64.0f));
    s_mu_sc = st_qsa_u16_to_f32(mu_sc_h);
    l2_dst->mu_sc_h = mu_sc_h;
  }
  __syncthreads();

  const float mu_sc = s_mu_sc;
  const float inv_mu_sc = (mu_sc > 0.0f) ? (1.0f / mu_sc) : 0.0f;
  const uint8_t q8 = st_f32_to_fp8_e4m3(mu_d * inv_mu_sc);
  l2_dst->mu_f8[d] = q8;
  const float mu_q = st_fp8_e4m3_to_f32(q8) * mu_sc;

  const int sub_g = st_qsa_l2_sub_idx(d, half_rot);
  float r_all = 0.0f, r_s0 = 0.0f, r_s1 = 0.0f, r_s2 = 0.0f, r_s3 = 0.0f, k_max = 0.0f;

  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float df = k_dr[j] - mu_q;
    const float s2 = df * df;
    const float kv = s_k[j][d];
    const float w_all = warp_reduce_sum(s2);
    const float w_s0  = warp_reduce_sum((sub_g == 0) ? s2 : 0.0f);
    const float w_s1  = warp_reduce_sum((sub_g == 1) ? s2 : 0.0f);
    const float w_s2  = warp_reduce_sum((sub_g == 2) ? s2 : 0.0f);
    const float w_s3  = warp_reduce_sum((sub_g == 3) ? s2 : 0.0f);
    const float w_k2  = warp_reduce_sum(kv * kv);
    if (lane == 0) {
      s_red[wid][0] = w_all;
      s_red[wid][1] = w_s0;
      s_red[wid][2] = w_s1;
      s_red[wid][3] = w_s2;
      s_red[wid][4] = w_s3;
      s_red[wid][5] = w_k2;
    }
    __syncthreads();
    if (d == 0) {
      r_all = fmaxf(r_all, sqrtf(s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0]));
      r_s0  = fmaxf(r_s0,  sqrtf(s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1]));
      r_s1  = fmaxf(r_s1,  sqrtf(s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2]));
      r_s2  = fmaxf(r_s2,  sqrtf(s_red[0][3] + s_red[1][3] + s_red[2][3] + s_red[3][3]));
      r_s3  = fmaxf(r_s3,  sqrtf(s_red[0][4] + s_red[1][4] + s_red[2][4] + s_red[3][4]));
      k_max = fmaxf(k_max, sqrtf(s_red[0][5] + s_red[1][5] + s_red[2][5] + s_red[3][5]));
    }
    __syncthreads();
  }

  if (d == 0) {
    const bool valid =
        (s_ok != 0u) &&
        st_qsa_is_finite_f32(r_all) && (r_all < 64000.0f) &&
        st_qsa_is_finite_f32(k_max) && (k_max < 64000.0f);
    if (valid) {
      l2_dst->r_all_h  = st_f32_to_f16_bits_ceil_pos(r_all * 1.0005f + 1e-5f);
      l2_dst->r_sub0_h = st_f32_to_f16_bits_ceil_pos(r_s0  * 1.0005f + 1e-5f);
      l2_dst->r_sub1_h = st_f32_to_f16_bits_ceil_pos(r_s1  * 1.0005f + 1e-5f);
      l2_dst->r_sub2_h = st_f32_to_f16_bits_ceil_pos(r_s2  * 1.0005f + 1e-5f);
      l2_dst->r_sub3_h = st_f32_to_f16_bits_ceil_pos(r_s3  * 1.0005f + 1e-5f);
      l2_dst->k_max_h  = st_f32_to_f16_bits_ceil_pos(k_max);
      l2_dst->flags    = kQsaL2ValidMagic;
    } else {
      l2_dst->flags    = 0u;
    }
  }
}

// 1. Range L2 Builder (prefill, restore, PHOTON):
//    * When d_pos0 != nullptr: builds superblocks covering [(*d_pos0)>>2 .. ((*d_pos0)+M)>>2].
//    * When d_pos0 == nullptr: builds superblocks covering [b_start_host .. b_end_host).
//    Grid: dim3(n_sbs_grid, 1), Block: 128
template <bool FP8_BLKK = false>
__global__ __launch_bounds__(128)
void k_qsa_build_l2_range(
    const void* __restrict__ blk_sl_v,
    uint8_t* __restrict__ l2_sl_bytes,
    const int32_t* __restrict__ d_pos0,
    int32_t M_or_b_end, int32_t max_blks,
    int32_t rotary_dim, float rope_theta,
    int32_t b_start_host = 0) {
  const int32_t max_sbs = (max_blks + 7) >> 3;
  int32_t b_first = b_start_host;
  int32_t b_end   = M_or_b_end;
  if (d_pos0 != nullptr) {
    const int32_t pos0 = *d_pos0;
    b_first = pos0 >> 2;
    b_end   = (pos0 + M_or_b_end) >> 2;
  }
  if (b_end > max_blks) b_end = max_blks;
  const int32_t sb_first  = b_first >> 3;
  const int32_t n_sbs_end = (b_end + 7) >> 3;  // stays strictly within VMM-mapped [0..n_sbs_end); invalidates partial tail!
  const int32_t sb = sb_first + static_cast<int32_t>(blockIdx.x);
  if (sb >= n_sbs_end || sb >= max_sbs) return;
  QsaL2Sb* l2_arr = reinterpret_cast<QsaL2Sb*>(l2_sl_bytes);
  st_qsa_build_one_l2_sb<FP8_BLKK>(blk_sl_v, l2_arr + sb, sb, b_end, rotary_dim, rope_theta);
}

// 2. Batched Decode L2 Updater (incremental per-slot superblock rebuild, rollback-safe!)
//    Grid: dim3(3, B_seqs), Block: 128
template <bool FP8_BLKK = false>
__global__ __launch_bounds__(128)
void k_qsa_update_l2_batch_seqs(
    const void* __restrict__ b_qsa_blk_v,
    uint8_t* __restrict__ b_qsa_l2_bytes,
    int32_t n_full, int32_t fi, int32_t max_blks,
    size_t l2_layer_bytes, size_t fp8_layer_bytes,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_off,
    int32_t rotary_dim, float rope_theta,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  int32_t as_parent = 0;
  if (d_alt_start != nullptr) {
    const int32_t as_raw = *d_alt_start;
    if ((as_raw & 0xFFFF) <= 0 || d_alt_cnt == nullptr || *d_alt_cnt <= 0) return;
    as_parent = (as_raw >> 16) & 0xFF;
  }
  const int bi = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const int32_t pos0 = d_pos_b[bi];
  const int32_t sb_toks = (d_alt_start != nullptr)
      ? (as_parent + 1 + *d_alt_cnt)
      : (d_tok_off ? (d_tok_off[bi + 1] - d_tok_off[bi]) : S);
  const int32_t b_first = pos0 >> 2;
  int32_t b_end = (pos0 + sb_toks) >> 2;
  if (b_end > max_blks) b_end = max_blks;
  const int32_t max_sbs = (max_blks + 7) >> 3;
  const int32_t sb_first  = b_first >> 3;
  const int32_t n_sbs_end = (b_end + 7) >> 3;  // stays strictly within VMM-mapped [0..n_sbs_end); invalidates partial tail!
  const int32_t sb = sb_first + static_cast<int32_t>(blockIdx.x);
  if (sb >= n_sbs_end || sb >= max_sbs) return;

  const size_t sl_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_full) + static_cast<size_t>(fi);
  const void* blk_sl_v = nullptr;
  if constexpr (!FP8_BLKK) {
    blk_sl_v = reinterpret_cast<const __half*>(b_qsa_blk_v) + sl_idx * static_cast<size_t>(max_blks) * 128;
  } else {
    blk_sl_v = reinterpret_cast<const uint8_t*>(b_qsa_blk_v) + sl_idx * fp8_layer_bytes;
  }
  QsaL2Sb* l2_arr = reinterpret_cast<QsaL2Sb*>(b_qsa_l2_bytes + sl_idx * l2_layer_bytes);
  st_qsa_build_one_l2_sb<FP8_BLKK>(blk_sl_v, l2_arr + sb, sb, b_end, rotary_dim, rope_theta);
}

// 3. Stage A1: L2-Resident Coarse Exact Upper-Bound & Center Score Scan
//    Writes ub_u16[m, sb] -> qsa_scores_u16[m * max_blks + sb]
//           center_u16[m, sb] -> qsa_scores_u16[m * max_blks + max_sbs + sb]
//    and zeroes keep_mask[bi, 0..n_words-1] in parallel (0 extra memset launch!).
//    Grid: dim3(n_sp, B_seqs), Block: 256 (15.5 KiB static SMEM, 0 dynamic SMEM!)
__global__ __launch_bounds__(256)
void k_qsa_hier_stage_a_scan(
    const __half* __restrict__ qsa_qrot,         // [M, 4, 128]
    const uint8_t* __restrict__ b_qsa_l2_bytes,  // [cap, n_full, l2_layer_bytes]
    uint16_t* __restrict__ qsa_scores_u16,       // [M, max_blks] scratch (ub + center)
    uint32_t* __restrict__ keep_mask,            // [B_cap, mask_stride_u32]
    int32_t mask_stride_u32,
    int32_t n_full, int32_t fi, int32_t max_blks, size_t l2_layer_bytes,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_off,
    int32_t rotary_dim, float rope_theta,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int sp = blockIdx.x;
  const int bi = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;

  const int32_t pos0 = d_pos_b[bi];
  if (min(max_blks, (pos0 + 1) >> 2) < kQsaHierMinBlks) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb_toks = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (sb_toks <= 0) return;

  const int32_t tas_raw = (d_tree_alt_start != nullptr && bi == 0) ? *d_tree_alt_start : 0;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int32_t n_sp = static_cast<int32_t>(gridDim.x);
  const int32_t max_sbs = (max_blks + 7) >> 3;

  // Compute max_n_blks across ALL tokens of sequence bi -> zero keep_mask[bi, ...] cleanly!
  int32_t max_n_blks_seq = 0;
  for (int s = 0; s < sb_toks; ++s) {
    int32_t tas_s = 0, ap_s = 0;  // [W8-B] multi-branch QSA hier stage A
    const int32_t blk_lim_pos = st_tree_slot_branch(tas_raw, s, &tas_s, &ap_s) ? (pos0 + ap_s) : (pos0 + s);
    const int32_t nb = (blk_lim_pos + 1) >> 2;
    if (nb > max_n_blks_seq) max_n_blks_seq = nb;
  }
  if (max_n_blks_seq > max_blks) max_n_blks_seq = max_blks;
  const int32_t max_n_sbs_seq = (max_n_blks_seq + 7) >> 3;
  const int32_t n_words_seq = (max_n_sbs_seq + 31) >> 5;
  {
    const int32_t w_chunk = (n_words_seq + n_sp - 1) / n_sp;
    const int32_t w_beg = sp * w_chunk;
    const int32_t w_end = min(n_words_seq, w_beg + w_chunk);
    uint32_t* km_bi = keep_mask + static_cast<size_t>(bi) * mask_stride_u32;
    for (int32_t w = w_beg + tid; w < w_end; w += 256) km_bi[w] = 0u;
  }

  __shared__ __half s_q[8][4][128];     // 8,192 B
  __shared__ float  s_mu[8][128];       // 4,096 B
  __shared__ float  s_cosm1[7][16];     //   448 B
  __shared__ float  s_sin[7][16];       //   448 B
  __shared__ float  s_qn[8][4];         //   128 B
  __shared__ float  s_qHn[8][16];       //   512 B
  __shared__ float  s_qHsn[8][16][4];   // 2,048 B

  const int half_rot = rotary_dim >> 1;
  const int hf = (half_rot < 16) ? half_rot : 16;

  // Precompute cos(phi)-1 and sin(phi) for j=1..7, i=0..15 ONCE per CTA
  if (tid < 112) {
    const int j = (tid >> 4) + 1;  // 1..7
    const int i = tid & 15;        // 0..15
    float sn = 0.0f, cs = 1.0f;
    if (i < hf) st_qsa_l2_hf_sincos(j, i, rotary_dim, rope_theta, sn, cs);
    s_cosm1[j - 1][i] = cs - 1.0f;
    s_sin[j - 1][i]   = sn;
  }

  const size_t sl_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_full) + static_cast<size_t>(fi);
  const QsaL2Sb* l2_arr = reinterpret_cast<const QsaL2Sb*>(b_qsa_l2_bytes + sl_idx * l2_layer_bytes);

  const int lane4 = lane << 2;
  const int sub_d0 = st_qsa_l2_sub_idx(lane4 + 0, half_rot);
  const int sub_d1 = st_qsa_l2_sub_idx(lane4 + 1, half_rot);
  const int sub_d2 = st_qsa_l2_sub_idx(lane4 + 2, half_rot);
  const int sub_d3 = st_qsa_l2_sub_idx(lane4 + 3, half_rot);
  const int hf_i = lane & 15;
  const bool in_hf = (hf_i < hf);
  const int half_id = lane >> 4;  // 0 or 1

  for (int s0 = 0; s0 < sb_toks; s0 += 8) {
    const int n_chunk = min(8, sb_toks - s0);
    int32_t n_blks_u[8];
    int32_t n_sbs_u[8];
    int32_t max_n_sbs = 0;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u < n_chunk) {
        const int s = s0 + u;
        int32_t tas_u = 0, ap_u = 0;  // [W8-B] multi-branch QSA hier limit
        const int32_t blk_lim_pos = st_tree_slot_branch(tas_raw, s, &tas_u, &ap_u) ? (pos0 + ap_u) : (pos0 + s);
        const int32_t nb = min(max_blks, (blk_lim_pos + 1) >> 2);
        n_blks_u[u] = nb;
        n_sbs_u[u] = (nb + 7) >> 3;
        if (n_sbs_u[u] > max_n_sbs) max_n_sbs = n_sbs_u[u];
      } else {
        n_blks_u[u] = 0;
        n_sbs_u[u] = 0;
      }
    }

    const int32_t sb_chunk = (max_n_sbs + n_sp - 1) / n_sp;
    const int32_t sb_beg = sp * sb_chunk;
    const int32_t sb_end = min(max_n_sbs, sb_beg + sb_chunk);
    if (sb_beg >= sb_end) continue;

    // Load n_chunk x 4 x 128 FP16 queries into s_q (256 threads x 1 half2 = 512 halfs/token)
    {
      const int h  = tid >> 6;
      const int d2 = tid & 63;
      for (int u = 0; u < n_chunk; ++u) {
        const int m = m0 + s0 + u;
        const __half2 qv = *reinterpret_cast<const __half2*>(
            qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
        *reinterpret_cast<__half2*>(&s_q[u][h][d2 << 1]) = qv;
      }
    }
    __syncthreads();

    // Precompute ||Q_H||_2 and ||Q_{H,S_g}||_2 for all n_chunk x 15 non-empty head subsets
    for (int idx = wid; idx < n_chunk * 15; idx += 8) {
      const int u = idx / 15;
      const int mask = (idx - u * 15) + 1;  // 1..15
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        if (mask & (1 << h)) {
          const __half2 qa = *reinterpret_cast<const __half2*>(&s_q[u][h][lane4]);
          const __half2 qb = *reinterpret_cast<const __half2*>(&s_q[u][h][lane4 + 2]);
          const float2 fa = __half22float2(qa);
          const float2 fb = __half22float2(qb);
          v0 += fa.x; v1 += fa.y; v2 += fb.x; v3 += fb.y;
        }
      }
      const float e0 = v0 * v0, e1 = v1 * v1, e2 = v2 * v2, e3 = v3 * v3;
      const float tot = warp_reduce_sum(e0 + e1 + e2 + e3);
      const float g0  = warp_reduce_sum(((sub_d0 == 0) ? e0 : 0.0f) + ((sub_d1 == 0) ? e1 : 0.0f) +
                                        ((sub_d2 == 0) ? e2 : 0.0f) + ((sub_d3 == 0) ? e3 : 0.0f));
      const float g1  = warp_reduce_sum(((sub_d0 == 1) ? e0 : 0.0f) + ((sub_d1 == 1) ? e1 : 0.0f) +
                                        ((sub_d2 == 1) ? e2 : 0.0f) + ((sub_d3 == 1) ? e3 : 0.0f));
      const float g2  = warp_reduce_sum(((sub_d0 == 2) ? e0 : 0.0f) + ((sub_d1 == 2) ? e1 : 0.0f) +
                                        ((sub_d2 == 2) ? e2 : 0.0f) + ((sub_d3 == 2) ? e3 : 0.0f));
      const float g3  = warp_reduce_sum(((sub_d0 == 3) ? e0 : 0.0f) + ((sub_d1 == 3) ? e1 : 0.0f) +
                                        ((sub_d2 == 3) ? e2 : 0.0f) + ((sub_d3 == 3) ? e3 : 0.0f));
      if (lane == 0) {
        const float n_all = sqrtf(tot);
        s_qHn[u][mask] = n_all;
        s_qHsn[u][mask][0] = sqrtf(g0);
        s_qHsn[u][mask][1] = sqrtf(g1);
        s_qHsn[u][mask][2] = sqrtf(g2);
        s_qHsn[u][mask][3] = sqrtf(g3);
        if (mask == 1) s_qn[u][0] = n_all;
        else if (mask == 2) s_qn[u][1] = n_all;
        else if (mask == 4) s_qn[u][2] = n_all;
        else if (mask == 8) s_qn[u][3] = n_all;
      }
    }
    __syncthreads();

    // Main L2 superblock scan: 8 warps stream 144 B/SB from L2 cache!
    for (int32_t sbi = sb_beg + wid; sbi < sb_end; sbi += 8) {
      const QsaL2Sb* sp_ptr = l2_arr + sbi;
      // Load 16B metadata tail via lane 0 and broadcast
      uint4 meta4 = make_uint4(0u, 0u, 0u, 0u);
      if (lane == 0) meta4 = __ldg(reinterpret_cast<const uint4*>(&sp_ptr->mu_sc_h));
      meta4.x = __shfl_sync(0xFFFFFFFFu, meta4.x, 0);
      meta4.y = __shfl_sync(0xFFFFFFFFu, meta4.y, 0);
      meta4.z = __shfl_sync(0xFFFFFFFFu, meta4.z, 0);
      meta4.w = __shfl_sync(0xFFFFFFFFu, meta4.w, 0);

      const uint16_t flags = static_cast<uint16_t>(meta4.w >> 16);
      if (flags != kQsaL2ValidMagic) {
        if (lane == 0) {
          for (int u = 0; u < n_chunk; ++u) {
            if (sbi < n_sbs_u[u]) {
              const size_t row_off = static_cast<size_t>(m0 + s0 + u) * max_blks;
              qsa_scores_u16[row_off + sbi] = 0x7BFFu;
              qsa_scores_u16[row_off + max_sbs + sbi] = 0u;
            }
          }
        }
        continue;
      }

      const float mu_sc = st_qsa_u16_to_f32(static_cast<uint16_t>(meta4.x & 0xFFFFu));
      const float r_all = st_qsa_u16_to_f32(static_cast<uint16_t>(meta4.x >> 16));
      const float r_s0  = st_qsa_u16_to_f32(static_cast<uint16_t>(meta4.y & 0xFFFFu));
      const float r_s1  = st_qsa_u16_to_f32(static_cast<uint16_t>(meta4.y >> 16));
      const float r_s2  = st_qsa_u16_to_f32(static_cast<uint16_t>(meta4.z & 0xFFFFu));
      const float r_s3  = st_qsa_u16_to_f32(static_cast<uint16_t>(meta4.z >> 16));
      const float k_max = st_qsa_u16_to_f32(static_cast<uint16_t>(meta4.w & 0xFFFFu));

      // Single 128B coalesced load of mu_f8[0..127] across 32 lanes (4 bytes/lane);
      // dequant E4M3 -> FP32 first, then multiply by FP32 mu_sc so mu_q is bit-identical to builder!
      const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(&sp_ptr->mu_f8[lane4]));
      const __half2 one2 = __float2half2_rn(1.0f);
      const float2 ma0 = __half22float2(st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw4 & 0xFFFFu), one2, 1.0f));
      const float2 mb0 = __half22float2(st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw4 >> 16),     one2, 1.0f));
      const float2 ma = make_float2(ma0.x * mu_sc, ma0.y * mu_sc);
      const float2 mb = make_float2(mb0.x * mu_sc, mb0.y * mu_sc);
      s_mu[wid][lane4 + 0] = ma.x;
      s_mu[wid][lane4 + 1] = ma.y;
      s_mu[wid][lane4 + 2] = mb.x;
      s_mu[wid][lane4 + 3] = mb.y;
      __syncwarp();

      const float mu_hfa = in_hf ? s_mu[wid][hf_i] : 0.0f;
      const float mu_hfb = in_hf ? s_mu[wid][hf_i + half_rot] : 0.0f;

      for (int u = 0; u < n_chunk; ++u) {
        if (sbi >= n_sbs_u[u]) continue;
        const size_t row_off = static_cast<size_t>(m0 + s0 + u) * max_blks;
        if (((sbi + 1) << 3) > n_blks_u[u]) {
          if (lane == 0) {
            qsa_scores_u16[row_off + sbi] = 0x7BFFu;
            qsa_scores_u16[row_off + max_sbs + sbi] = 0u;
          }
          continue;
        }

        // 1. Full 128-dim dot product fd[0..3] = q[u][h] . mu_q (exact j=0 dot!)
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        {
          const float2 q0a = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][0][lane4]));
          const float2 q0b = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][0][lane4 + 2]));
          d0 = warp_reduce_sum(fmaf(q0a.x, ma.x, fmaf(q0a.y, ma.y, fmaf(q0b.x, mb.x, q0b.y * mb.y))));
          const float2 q1a = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][1][lane4]));
          const float2 q1b = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][1][lane4 + 2]));
          d1 = warp_reduce_sum(fmaf(q1a.x, ma.x, fmaf(q1a.y, ma.y, fmaf(q1b.x, mb.x, q1b.y * mb.y))));
          const float2 q2a = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][2][lane4]));
          const float2 q2b = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][2][lane4 + 2]));
          d2 = warp_reduce_sum(fmaf(q2a.x, ma.x, fmaf(q2a.y, ma.y, fmaf(q2b.x, mb.x, q2b.y * mb.y))));
          const float2 q3a = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][3][lane4]));
          const float2 q3b = __half22float2(*reinterpret_cast<const __half2*>(&s_q[u][3][lane4 + 2]));
          d3 = warp_reduce_sum(fmaf(q3a.x, ma.x, fmaf(q3a.y, ma.y, fmaf(q3b.x, mb.x, q3b.y * mb.y))));
        }
        // Broadcast fd[0..3] from lane 0 to ALL lanes (warp_reduce_sum uses shfl_down -> only lane 0 has sum!)
        const float fd0 = __shfl_sync(0xFFFFFFFFu, d0, 0);
        const float fd1 = __shfl_sync(0xFFFFFFFFu, d1, 0);
        const float fd2 = __shfl_sync(0xFFFFFFFFu, d2, 0);
        const float fd3 = __shfl_sync(0xFFFFFFFFu, d3, 0);

        // 2. HF RoPE pair invariants A_h, B_h (reused across all j=1..7 in both half-warps!)
        float A0 = 0.0f, B0 = 0.0f, A1 = 0.0f, B1 = 0.0f;
        float A2 = 0.0f, B2 = 0.0f, A3 = 0.0f, B3 = 0.0f;
        if (in_hf) {
          float qa, qb;
          qa = __half2float(s_q[u][0][hf_i]); qb = __half2float(s_q[u][0][hf_i + half_rot]);
          A0 = qa * mu_hfa + qb * mu_hfb; B0 = qa * mu_hfb - qb * mu_hfa;
          qa = __half2float(s_q[u][1][hf_i]); qb = __half2float(s_q[u][1][hf_i + half_rot]);
          A1 = qa * mu_hfa + qb * mu_hfb; B1 = qa * mu_hfb - qb * mu_hfa;
          qa = __half2float(s_q[u][2][hf_i]); qb = __half2float(s_q[u][2][hf_i + half_rot]);
          A2 = qa * mu_hfa + qb * mu_hfb; B2 = qa * mu_hfb - qb * mu_hfa;
          qa = __half2float(s_q[u][3][hf_i]); qb = __half2float(s_q[u][3][hf_i + half_rot]);
          A3 = qa * mu_hfa + qb * mu_hfb; B3 = qa * mu_hfb - qb * mu_hfa;
        }

        // 3. Precompute 15-subset ball+rounding penalties ONCE on lane 0 & lane 16
        float pen[16];
        bool overflow_guard = false;
        if (lane == 0 || lane == 16) {
          const float qn0 = s_qn[u][0], qn1 = s_qn[u][1], qn2 = s_qn[u][2], qn3 = s_qn[u][3];
          const float max_qk = fmaxf(fmaxf(qn0, qn1), fmaxf(qn2, qn3)) * k_max;
          overflow_guard = (!st_qsa_is_finite_f32(max_qk) || max_qk >= 32000.0f);
          const float dl0 = (1.0f / 512.0f) * qn0 * k_max + 2e-4f;
          const float dl1 = (1.0f / 512.0f) * qn1 * k_max + 2e-4f;
          const float dl2 = (1.0f / 512.0f) * qn2 * k_max + 2e-4f;
          const float dl3 = (1.0f / 512.0f) * qn3 * k_max + 2e-4f;
          #pragma unroll
          for (int mask = 1; mask < 16; ++mask) {
            const float dls = ((mask & 1) ? dl0 : 0.0f) + ((mask & 2) ? dl1 : 0.0f) +
                              ((mask & 4) ? dl2 : 0.0f) + ((mask & 8) ? dl3 : 0.0f);
            const float e_all = s_qHn[u][mask] * r_all;
            const float e_sub = fmaf(s_qHsn[u][mask][0], r_s0,
                                fmaf(s_qHsn[u][mask][1], r_s1,
                                fmaf(s_qHsn[u][mask][2], r_s2, s_qHsn[u][mask][3] * r_s3)));
            pen[mask] = dls + fminf(e_all, e_sub);
          }
        }

        // 4. Evaluate j=0 (lane 0) and j=1..7 (2 half-warps x 4 iterations!)
        float u_best = (lane == 0) ? st_qsa_joint15_max(fd0, fd1, fd2, fd3, pen) : 0.0f;

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int j = (half_id == 0) ? (1 + it) : (5 + it);
          const bool active_j = (j < 8);
          const float cm1 = active_j ? s_cosm1[j - 1][hf_i] : 0.0f;
          const float sn  = active_j ? s_sin[j - 1][hf_i]   : 0.0f;
          float dj0 = fmaf(A0, cm1, B0 * sn);
          float dj1 = fmaf(A1, cm1, B1 * sn);
          float dj2 = fmaf(A2, cm1, B2 * sn);
          float dj3 = fmaf(A3, cm1, B3 * sn);
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            dj0 += __shfl_xor_sync(0xFFFFFFFFu, dj0, off);
            dj1 += __shfl_xor_sync(0xFFFFFFFFu, dj1, off);
            dj2 += __shfl_xor_sync(0xFFFFFFFFu, dj2, off);
            dj3 += __shfl_xor_sync(0xFFFFFFFFu, dj3, off);
          }
          if ((lane == 0 || lane == 16) && active_j) {
            const float uj = st_qsa_joint15_max(fd0 + dj0, fd1 + dj1, fd2 + dj2, fd3 + dj3, pen);
            u_best = fmaxf(u_best, uj);
          }
        }

        const float u_hi = __shfl_xor_sync(0xFFFFFFFFu, u_best, 16);
        if (lane == 0) {
          float ub_f = overflow_guard ? 65504.0f : fmaxf(u_best, u_hi);
          if (!st_qsa_is_finite_f32(ub_f)) ub_f = 65504.0f;
          const float ctr_f = fmaxf(fd0, 0.0f) + fmaxf(fd1, 0.0f) + fmaxf(fd2, 0.0f) + fmaxf(fd3, 0.0f);
          qsa_scores_u16[row_off + sbi] =
              __half_as_ushort(__float2half_rn(fminf(ub_f, 65504.0f))) & 0x7FFFu;
          qsa_scores_u16[row_off + max_sbs + sbi] =
              __half_as_ushort(__float2half_rn(fminf(st_qsa_is_finite_f32(ctr_f) ? ctr_f : 0.0f, 65504.0f))) & 0x7FFFu;
        }
      }
    }
    if (s0 + 8 < sb_toks) __syncthreads();
  }
}

// 4. Stage A2: Top-128 Seed Exact Threshold theta_512[m] + Per-Sequence Keep-Mask Bitmap
//    1 CTA per query token m: picks top-128 complete SBs by center_u16 -> scores all 1,024 blocks
//    with exact FP16/FP8 dot -> finds exact 512th score theta_512 -> ORs unpruned SBs into keep_mask[bi].
//    Grid: dim3(M, 1), Block: 256 (~13 KiB static SMEM, 0 dynamic SMEM!)
template <bool FP8_BLKK = false>
__global__ __launch_bounds__(256)
void k_qsa_hier_stage_a_seed_mask(
    const __half* __restrict__ qsa_qrot,         // [M, 4, 128]
    const void* __restrict__ b_qsa_blk_v,        // FP16 [cap, n_full, max_blks, 128] or FP8 groups
    const uint16_t* __restrict__ qsa_scores_u16, // [M, max_blks] (ub at [0..n_sbs), center at [max_sbs..])
    uint32_t* __restrict__ keep_mask,            // [B_cap, mask_stride_u32]
    int32_t mask_stride_u32,
    int32_t n_full, int32_t fi, int32_t max_blks, size_t fp8_layer_bytes,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ d_tok_s,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int m = blockIdx.x;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) return;
  const int s = d_tok_s ? d_tok_s[m] : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;

  const int32_t pos0 = d_pos_b[bi];
  if (min(max_blks, (pos0 + 1) >> 2) < kQsaHierMinBlks) return;

  int32_t blk_lim_pos = pos0 + s;
  if (d_tree_alt_start != nullptr && bi == 0) {
    int32_t tas = 0, alt_parent = 0;  // [W8-B] multi-branch QSA block limit
    if (st_tree_slot_branch(*d_tree_alt_start, s, &tas, &alt_parent)) blk_lim_pos = pos0 + alt_parent;
  }
  const int32_t n_blks = min(max_blks, (blk_lim_pos + 1) >> 2);
  if (n_blks <= kQsaTopkBlks) return;

  const int32_t n_sbs      = (n_blks + 7) >> 3;
  const int32_t n_full_sbs = n_blks >> 3;  // >= 1024 >= kQsaHierSeedSbs
  const int32_t max_sbs    = (max_blks + 7) >> 3;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  __shared__ uint32_t s_hist[2048];                  // 8,192 B
  __shared__ __half2  s_q[4][64];                    // 1,024 B
  __shared__ int32_t  s_seed_sb[kQsaHierSeedSbs];    //   512 B
  __shared__ uint16_t s_seed_sc[kQsaHierSeedSbs * 8];// 2,048 B
  __shared__ uint32_t s_grp[256];                    // 1,024 B
  __shared__ uint32_t s_sub16[16];                   //    64 B
  __shared__ uint32_t s_meta[8];                     //    32 B

  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  if (tid < 8) s_meta[tid] = 0u;
  if (tid < 16) s_sub16[tid] = 0u;
  {
    const int h = tid >> 6;
    const int d2 = tid & 63;
    s_q[h][d2] = *reinterpret_cast<const __half2*>(
        qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
  }
  __syncthreads();

  const uint16_t* ub_row     = qsa_scores_u16 + static_cast<size_t>(m) * max_blks;
  const uint16_t* center_row = ub_row + max_sbs;

  // Step 1: 11-bit histogram of center_row[0..n_full_sbs-1] to pick Top-128 seed superblocks
  for (int32_t sb = tid; sb < n_full_sbs; sb += 256) {
    const uint32_t b = min(static_cast<uint32_t>(__ldg(center_row + sb)) >> 4, 2047u);
    atomicAdd(&s_hist[b], 1u);
  }
  __syncthreads();

  {
    const int base = tid << 3;
    uint32_t sum = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += s_hist[base + k];
    s_grp[tid] = sum;
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t cum = 0u;
    int g_hit = 0;
    for (int g = 255; g >= 0; --g) {
      if (cum + s_grp[g] >= static_cast<uint32_t>(kQsaHierSeedSbs)) { g_hit = g; break; }
      cum += s_grp[g];
    }
    uint32_t b0 = 0u;
    for (int i = (g_hit << 3) + 7; i >= (g_hit << 3); --i) {
      if (cum + s_hist[i] >= static_cast<uint32_t>(kQsaHierSeedSbs)) { b0 = static_cast<uint32_t>(i); break; }
      cum += s_hist[i];
    }
    s_meta[0] = b0;
    s_meta[1] = static_cast<uint32_t>(kQsaHierSeedSbs) - cum;
  }
  __syncthreads();

  const uint32_t c_bin0  = s_meta[0];
  const uint32_t c_need0 = s_meta[1];
  for (int32_t sb = tid; sb < n_full_sbs; sb += 256) {
    const uint32_t b = min(static_cast<uint32_t>(__ldg(center_row + sb)) >> 4, 2047u);
    if (b > c_bin0) {
      const uint32_t po = atomicAdd(&s_meta[2], 1u);
      if (po < static_cast<uint32_t>(kQsaHierSeedSbs)) s_seed_sb[po] = sb;
    } else if (b == c_bin0) {
      const uint32_t eq = atomicAdd(&s_meta[3], 1u);
      if (eq < c_need0) {
        const uint32_t po = atomicAdd(&s_meta[2], 1u);
        if (po < static_cast<uint32_t>(kQsaHierSeedSbs)) s_seed_sb[po] = sb;
      }
    }
  }
  __syncthreads();

  const uint32_t n_seeds = min(s_meta[2], static_cast<uint32_t>(kQsaHierSeedSbs));
  const int32_t n_seed_blks = static_cast<int32_t>(n_seeds) << 3;

  // Step 2: Score all 1,024 seed blocks with EXACT FP16/FP8 dot product!
  const size_t sl_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_full) + static_cast<size_t>(fi);
  const void* blk_sl_v = nullptr;
  if constexpr (!FP8_BLKK) {
    blk_sl_v = reinterpret_cast<const __half*>(b_qsa_blk_v) + sl_idx * static_cast<size_t>(max_blks) * 128;
  } else {
    blk_sl_v = reinterpret_cast<const uint8_t*>(b_qsa_blk_v) + sl_idx * fp8_layer_bytes;
  }

  const int lane2 = lane << 1;
  const __half2 q0_a = s_q[0][lane2], q0_b = s_q[0][lane2 + 1];
  const __half2 q1_a = s_q[1][lane2], q1_b = s_q[1][lane2 + 1];
  const __half2 q2_a = s_q[2][lane2], q2_b = s_q[2][lane2 + 1];
  const __half2 q3_a = s_q[3][lane2], q3_b = s_q[3][lane2 + 1];

  for (int idx = wid; idx < n_seed_blks; idx += 8) {
    const int32_t b = (s_seed_sb[idx >> 3] << 3) + (idx & 7);
    __half2 ka, kb;
    st_qsa_load_blk_k_h2pair<FP8_BLKK>(blk_sl_v, b, lane, ka, kb);
    const float2 f0 = __half22float2(__hfma2(q0_b, kb, __hmul2(q0_a, ka)));
    const float2 f1 = __half22float2(__hfma2(q1_b, kb, __hmul2(q1_a, ka)));
    const float2 f2 = __half22float2(__hfma2(q2_b, kb, __hmul2(q2_a, ka)));
    const float2 f3 = __half22float2(__hfma2(q3_b, kb, __hmul2(q3_a, ka)));
    const float d0 = warp_reduce_sum(f0.x + f0.y);
    const float d1 = warp_reduce_sum(f1.x + f1.y);
    const float d2 = warp_reduce_sum(f2.x + f2.y);
    const float d3 = warp_reduce_sum(f3.x + f3.y);
    if (lane == 0) {
      const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
      s_seed_sc[idx] = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
    }
  }
  for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
  __syncthreads();

  // Step 3: Exact 512th largest score among the 1,024 distinct seed blocks -> theta_512
  uint16_t theta_512 = 0u;
  if (n_seed_blks >= kQsaTopkBlks) {
    for (int i = tid; i < n_seed_blks; i += 256) {
      const uint32_t b = min(static_cast<uint32_t>(s_seed_sc[i]) >> 4, 2047u);
      atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();
    {
      const int base = tid << 3;
      uint32_t sum = 0u;
      #pragma unroll
      for (int k = 0; k < 8; ++k) sum += s_hist[base + k];
      s_grp[tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      int g_hit = 0;
      for (int g = 255; g >= 0; --g) {
        if (cum + s_grp[g] >= static_cast<uint32_t>(kQsaTopkBlks)) { g_hit = g; break; }
        cum += s_grp[g];
      }
      uint32_t b0 = 0u;
      for (int i = (g_hit << 3) + 7; i >= (g_hit << 3); --i) {
        if (cum + s_hist[i] >= static_cast<uint32_t>(kQsaTopkBlks)) { b0 = static_cast<uint32_t>(i); break; }
        cum += s_hist[i];
      }
      s_meta[4] = b0;
      s_meta[5] = static_cast<uint32_t>(kQsaTopkBlks) - cum;
    }
    __syncthreads();
    const uint32_t t_bin0  = s_meta[4];
    const uint32_t t_need0 = s_meta[5];
    for (int i = tid; i < n_seed_blks; i += 256) {
      const uint32_t u = static_cast<uint32_t>(s_seed_sc[i]);
      if ((u >> 4) == t_bin0) atomicAdd(&s_sub16[u & 15u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      uint32_t sub0 = 0u;
      for (int i = 15; i >= 0; --i) {
        if (cum + s_sub16[i] >= t_need0) { sub0 = static_cast<uint32_t>(i); break; }
        cum += s_sub16[i];
      }
      s_meta[6] = (t_bin0 << 4) | sub0;
    }
    __syncthreads();
    theta_512 = static_cast<uint16_t>(s_meta[6]);
  }

  // Step 4: Mark all unpruned superblocks into keep_mask[bi, ...] (1 atomicOr per 32 SBs!)
  uint32_t* km_bi = keep_mask + static_cast<size_t>(bi) * mask_stride_u32;
  const int32_t n_words_m = (n_sbs + 31) >> 5;
  for (int32_t w = wid; w < n_words_m; w += 8) {
    const int32_t sb = (w << 5) + lane;
    bool keep = false;
    if (sb < n_sbs) {
      const uint16_t ub = __ldg(ub_row + sb);
      const bool pruned = (theta_512 >= 4u) && (ub < theta_512) && (((sb + 1) << 3) <= n_blks);
      keep = !pruned;
    }
    const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, keep);
    if (lane == 0 && wmask != 0u) atomicOr(&km_bi[w], wmask);
  }
}

// 5. Stage B: Pruned Exact Fine Multi-Token Decode Scorer
//    * When ctx < 32768 (n_blks < 8192) or keep_mask == nullptr: exact full-scan passthrough.
//    * When ctx >= 32768: writes 0 via vectorized uint4 for pruned SBs (ZERO blk_k DRAM read!),
//      and scores kept SBs in lockstep (8 warps = 8 blocks of each kept SB) with 100% bit-exact FP16 math!
//    Grid: dim3(n_sp, B_seqs), Block: 256
template <bool FP8_BLKK = false>
__global__ __launch_bounds__(256)
void k_qsa_hier_stage_b_fine(
    const __half* __restrict__ qsa_qrot,         // [M, 4, 128]
    const void* __restrict__ b_qsa_blk_v,        // FP16 [cap, n_full, max_blks, 128] or FP8 groups
    uint16_t* __restrict__ qsa_scores_u16,       // [M, max_blks]
    const uint32_t* __restrict__ keep_mask,      // [B_cap, mask_stride_u32] (may be nullptr -> full scan)
    int32_t mask_stride_u32,
    int32_t n_full, int32_t fi, int32_t max_blks, size_t fp8_layer_bytes,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_off,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int sp = blockIdx.x;
  const int bi = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb_toks = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (sb_toks <= 0) return;

  const int32_t pos0 = d_pos_b[bi];
  const int32_t tas_raw = (d_tree_alt_start != nullptr && bi == 0) ? *d_tree_alt_start : 0;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  __shared__ __half2 s_qa[8][4][32];
  __shared__ __half2 s_qb[8][4][32];
  __shared__ int32_t s_n_blks_u[8];
  __shared__ int32_t s_max_n_blks;

  const size_t sl_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_full) + static_cast<size_t>(fi);
  const void* blk_sl_v = nullptr;
  if constexpr (!FP8_BLKK) {
    blk_sl_v = reinterpret_cast<const __half*>(b_qsa_blk_v) + sl_idx * static_cast<size_t>(max_blks) * 128;
  } else {
    blk_sl_v = reinterpret_cast<const uint8_t*>(b_qsa_blk_v) + sl_idx * fp8_layer_bytes;
  }
  const int32_t n_sp = static_cast<int32_t>(gridDim.x);
  const bool use_hier = (keep_mask != nullptr) && (min(max_blks, (pos0 + 1) >> 2) >= kQsaHierMinBlks);
  const uint32_t* km_bi = use_hier ? (keep_mask + static_cast<size_t>(bi) * mask_stride_u32) : nullptr;

  for (int s0 = 0; s0 < sb_toks; s0 += 8) {
    const int n_chunk = min(8, sb_toks - s0);
    if (tid < 8) {
      if (tid < n_chunk) {
        const int s = s0 + tid;
        int32_t tas_u = 0, ap_u = 0;  // [W8-B] multi-branch QSA hier stage B
        const int32_t blk_lim_pos = st_tree_slot_branch(tas_raw, s, &tas_u, &ap_u) ? (pos0 + ap_u) : (pos0 + s);
        s_n_blks_u[tid] = min(max_blks, (blk_lim_pos + 1) >> 2);
      } else {
        s_n_blks_u[tid] = 0;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int32_t mx = 0;
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (s_n_blks_u[u] > mx) mx = s_n_blks_u[u];
      }
      s_max_n_blks = mx;
    }
    // Load queries into bank-conflict-free s_qa / s_qb (overlaps s_max_n_blks store before single sync!)
    {
      const int h = tid >> 6;
      const int d2 = tid & 63;
      const int d_lane = d2 >> 1;
      const bool is_b = (d2 & 1) != 0;
      for (int u = 0; u < n_chunk; ++u) {
        const int m = m0 + s0 + u;
        const __half2 qv = *reinterpret_cast<const __half2*>(
            qsa_qrot + (static_cast<size_t>(m) * 4 + h) * 128 + (d2 << 1));
        if (!is_b) s_qa[u][h][d_lane] = qv;
        else       s_qb[u][h][d_lane] = qv;
      }
    }
    __syncthreads();
    const int32_t max_n_blks = s_max_n_blks;
    if (max_n_blks <= kQsaTopkBlks) {
      __syncthreads();
      continue;
    }

    if (!use_hier) {
      // Exact full-scan passthrough (ctx < 32768 or STRATA_NO_QSA_HIER=1)
      const int32_t chunk = (max_n_blks + n_sp - 1) / n_sp;
      const int32_t b_beg = sp * chunk;
      const int32_t b_end = min(max_n_blks, b_beg + chunk);
      for (int32_t b = b_beg + wid; b < b_end; b += 8) {
        __half2 ka, kb;
        st_qsa_load_blk_k_h2pair<FP8_BLKK>(blk_sl_v, b, lane, ka, kb);
        for (int u = 0; u < n_chunk; ++u) {
          if (s_n_blks_u[u] <= kQsaTopkBlks || b >= s_n_blks_u[u]) continue;
          const float2 f0 = __half22float2(__hfma2(s_qb[u][0][lane], kb, __hmul2(s_qa[u][0][lane], ka)));
          const float2 f1 = __half22float2(__hfma2(s_qb[u][1][lane], kb, __hmul2(s_qa[u][1][lane], ka)));
          const float2 f2 = __half22float2(__hfma2(s_qb[u][2][lane], kb, __hmul2(s_qa[u][2][lane], ka)));
          const float2 f3 = __half22float2(__hfma2(s_qb[u][3][lane], kb, __hmul2(s_qa[u][3][lane], ka)));
          const float d0  = warp_reduce_sum(f0.x + f0.y);
          const float d1  = warp_reduce_sum(f1.x + f1.y);
          const float d2s = warp_reduce_sum(f2.x + f2.y);
          const float d3  = warp_reduce_sum(f3.x + f3.y);
          if (lane == 0) {
            const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2s, 0.0f) + fmaxf(d3, 0.0f);
            qsa_scores_u16[static_cast<size_t>(m0 + s0 + u) * max_blks + b] =
                __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
          }
        }
      }
    } else {
      // Pruned exact fine scan: process 32 superblocks (256 blocks) per outer step!
      const int32_t max_n_sbs = (max_n_blks + 7) >> 3;
      const int32_t sb_chunk = (max_n_sbs + n_sp - 1) / n_sp;
      const int32_t sb_beg = sp * sb_chunk;
      const int32_t sb_end = min(max_n_sbs, sb_beg + sb_chunk);

      for (int32_t sbi0 = sb_beg; sbi0 < sb_end; sbi0 += 32) {
        const int32_t sbi_l = sbi0 + lane;
        const bool kept_l = (sbi_l < sb_end) && (((__ldg(&km_bi[sbi_l >> 5]) >> (sbi_l & 31)) & 1u) != 0u);
        uint32_t km = __ballot_sync(0xFFFFFFFFu, kept_l);

        // 1. Vectorized 0-store for ALL pruned superblocks (tid = (u << 5) | bit -> 1 uint4/thread!)
        if (wid < n_chunk && sbi_l < sb_end && !kept_l) {
          const int32_t b0 = sbi_l << 3;
          const int32_t nb_u = s_n_blks_u[wid];
          if (nb_u > kQsaTopkBlks && b0 < nb_u) {
            uint16_t* dst = qsa_scores_u16 + static_cast<size_t>(m0 + s0 + wid) * max_blks + b0;
            if (b0 + 8 <= nb_u && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
              *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            } else {
              const int32_t lim = min(8, nb_u - b0);
              for (int k = 0; k < lim; ++k) dst[k] = 0u;
            }
          }
        }

        // 2. Lockstep exact scoring of ALL kept superblocks (8 warps = 8 blocks of each kept SB!)
        while (km != 0u) {
          const int bit = __ffs(static_cast<int>(km)) - 1;
          km &= (km - 1u);
          const int32_t b = ((sbi0 + bit) << 3) + wid;
          if (b < max_n_blks) {
            __half2 ka, kb;
            st_qsa_load_blk_k_h2pair<FP8_BLKK>(blk_sl_v, b, lane, ka, kb);
            for (int u = 0; u < n_chunk; ++u) {
              if (s_n_blks_u[u] <= kQsaTopkBlks || b >= s_n_blks_u[u]) continue;
              const float2 f0 = __half22float2(__hfma2(s_qb[u][0][lane], kb, __hmul2(s_qa[u][0][lane], ka)));
              const float2 f1 = __half22float2(__hfma2(s_qb[u][1][lane], kb, __hmul2(s_qa[u][1][lane], ka)));
              const float2 f2 = __half22float2(__hfma2(s_qb[u][2][lane], kb, __hmul2(s_qa[u][2][lane], ka)));
              const float2 f3 = __half22float2(__hfma2(s_qb[u][3][lane], kb, __hmul2(s_qa[u][3][lane], ka)));
              const float d0  = warp_reduce_sum(f0.x + f0.y);
              const float d1  = warp_reduce_sum(f1.x + f1.y);
              const float d2s = warp_reduce_sum(f2.x + f2.y);
              const float d3  = warp_reduce_sum(f3.x + f3.y);
              if (lane == 0) {
                const float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2s, 0.0f) + fmaxf(d3, 0.0f);
                qsa_scores_u16[static_cast<size_t>(m0 + s0 + u) * max_blks + b] =
                    __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
              }
            }
          }
        }
      }
    }
    if (s0 + 8 < sb_toks) __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Optional FP8 E4M3 blk_k Kernels (STRATA_QSA_FP8_BLKK=1, strictly opt-in!)
// -----------------------------------------------------------------------------

// Quantize 128-dim block vector in registers -> QsaFp8BlkGroup[b>>3] slot (b&7)
__device__ __forceinline__ void st_qsa_store_blk_fp8(
    QsaFp8BlkGroup* __restrict__ grp_arr, int32_t b, float out_v) {
  const int d = threadIdx.x;  // 0..127
  const int wid = d >> 5;
  const int lane = d & 31;
  __shared__ float s_am[4];
  __shared__ float s_inv;

  // Match FP16 quantization rounding first for clean norm scale
  const float fv = __half2float(__float2half_rn(out_v));
  float am = fabsf(fv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
  if (lane == 0) s_am[wid] = am;
  __syncthreads();
  if (d == 0) {
    const float amax = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
    const uint16_t sc_h = st_f32_to_f16_bits_ceil_pos(fmaxf(amax * (1.0f / 448.0f), 1.0f / 64.0f));
    const float sc = st_qsa_u16_to_f32(sc_h);
    s_inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    grp_arr[b >> 3].sc_h[b & 7] = sc_h;
  }
  __syncthreads();
  grp_arr[b >> 3].k_f8[b & 7][d] = st_f32_to_fp8_e4m3(fv * s_inv);
}

// Prefill Phase 2 (FP8 blk_k): Pool newly completed 4-token blocks -> QsaFp8BlkGroup
__global__ __launch_bounds__(128)
void k_qsa_pool_blocks_fp8(
    const __half* __restrict__ qsa_raw_k,
    const float* __restrict__ k_norm_w,
    uint8_t* __restrict__ blk_f8_sl_bytes,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    const int32_t* __restrict__ d_rope_delta = nullptr) {
  const int32_t pos0 = *d_pos0;
  const int32_t b_first = pos0 >> 2;
  const int32_t b_end = (pos0 + M) >> 2;
  const int32_t b = b_first + static_cast<int32_t>(blockIdx.x);
  if (b >= b_end) return;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;

  const int d = threadIdx.x;
  const int32_t p_start = b << 2;
  const int32_t rope_p_start = p_start + (d_rope_delta ? *d_rope_delta : 0);
  const int32_t m_local = p_start - pos0;
  const int32_t* mp3 = (d_mrope_pos != nullptr && m_local >= 0 && m_local < M)
                           ? (d_mrope_pos + static_cast<size_t>(m_local) * 3)
                           : nullptr;
  const int32_t rm = kQsaRawRing - 1;
  const float m_raw = 0.25f * (
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 0) & rm) * 128 + d]) +
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 1) & rm) * 128 + d]) +
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 2) & rm) * 128 + d]) +
      __half2float(qsa_raw_k[static_cast<size_t>((p_start + 3) & rm) * 128 + d]));
  const float v = __half2float(__float2half_rn(m_raw));

  __shared__ float s_vec[128];
  __shared__ float smem[4];
  __shared__ float s_inv;
  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_inv = eval_rsqrt(is_neutr, tbl, tot * (1.0f / 128.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  s_vec[d] = v * s_inv * k_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_mrope_sincos_yarn(rope_p_start, mp3, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_mrope_sincos_yarn(rope_p_start, mp3, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  st_qsa_store_blk_fp8(reinterpret_cast<QsaFp8BlkGroup*>(blk_f8_sl_bytes), b, out_v);
}

// Batched Decode Phase 2 (FP8 blk_k): Pool newly completed 4-token blocks -> QsaFp8BlkGroup
__global__ __launch_bounds__(128)
void k_qsa_pool_blocks_batch_seqs_fp8(
    const __half* __restrict__ b_qsa_raw_k,
    const float* __restrict__ k_norm_w,
    uint8_t* __restrict__ b_qsa_blk_f8_bytes,
    int32_t n_full, int32_t fi, int32_t max_blks, size_t fp8_layer_bytes,
    const int32_t* __restrict__ d_pos_b,
    const int32_t* __restrict__ d_slot_ids,
    int32_t S,
    const int32_t* __restrict__ d_tok_off,
    int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float yarn_factor = 1.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_b_yarn_ptr = nullptr,
    const int32_t* __restrict__ d_b_rope_delta = nullptr,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  int32_t as_parent = 0;
  if (d_alt_start != nullptr) {
    const int32_t as_raw = *d_alt_start;
    if ((as_raw & 0xFFFF) <= 0 || d_alt_cnt == nullptr || *d_alt_cnt <= 0) return;
    as_parent = (as_raw >> 16) & 0xFF;
  }
  const int bi = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const float eff_yarn = d_b_yarn_ptr ? d_b_yarn_ptr[slot] : yarn_factor;
  const int32_t pos0 = d_pos_b[bi];
  const int32_t sb = (d_alt_start != nullptr) ? (as_parent + 1 + *d_alt_cnt)
                                              : (d_tok_off ? (d_tok_off[bi + 1] - d_tok_off[bi]) : S);
  const int32_t b_first = pos0 >> 2;
  const int32_t b_end = (pos0 + sb) >> 2;
  const int32_t b = b_first + static_cast<int32_t>(blockIdx.x);
  if (b >= b_end || b >= max_blks) return;

  const int d = threadIdx.x;
  const int32_t p_start = b << 2;
  const int32_t rope_p_start = p_start + (d_b_rope_delta ? d_b_rope_delta[slot] : 0);
  const int32_t rm = kBatchQsaRawRing - 1;
  const __half* raw_sl = b_qsa_raw_k + (static_cast<size_t>(slot) * n_full + fi) * kBatchQsaRawRing * 128;
  const float m_raw = 0.25f * (
      __half2float(raw_sl[static_cast<size_t>((p_start + 0) & rm) * 128 + d]) +
      __half2float(raw_sl[static_cast<size_t>((p_start + 1) & rm) * 128 + d]) +
      __half2float(raw_sl[static_cast<size_t>((p_start + 2) & rm) * 128 + d]) +
      __half2float(raw_sl[static_cast<size_t>((p_start + 3) & rm) * 128 + d]));
  const float v = __half2float(__float2half_rn(m_raw));

  __shared__ float s_vec[128];
  __shared__ float smem[4];
  __shared__ float s_inv;
  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    s_inv = eval_rsqrt(is_neutr, tbl, tot * (1.0f / 128.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  s_vec[d] = v * s_inv * k_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(rope_p_start, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(rope_p_start, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  const size_t sl_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_full) + static_cast<size_t>(fi);
  st_qsa_store_blk_fp8(reinterpret_cast<QsaFp8BlkGroup*>(b_qsa_blk_f8_bytes + sl_idx * fp8_layer_bytes), b, out_v);
}

// Fast FP16 <-> FP8 blk_k converters (1 CTA of 128 threads per block, for single<->slot copy & snapshot)
__global__ __launch_bounds__(128)
void k_qsa_fp16_to_fp8_blkk(
    const __half* __restrict__ src_fp16,
    uint8_t* __restrict__ dst_fp8_bytes,
    int32_t n_blks) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= n_blks) return;
  const int d = threadIdx.x;
  const float v = __half2float(__ldg(src_fp16 + static_cast<size_t>(b) * 128 + d));
  st_qsa_store_blk_fp8(reinterpret_cast<QsaFp8BlkGroup*>(dst_fp8_bytes), b, v);
}

__global__ __launch_bounds__(128)
void k_qsa_fp8_to_fp16_blkk(
    const uint8_t* __restrict__ src_fp8_bytes,
    __half* __restrict__ dst_fp16,
    int32_t n_blks,
    int32_t b_offset = 0) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= n_blks) return;
  const int32_t b = b_offset + i;
  const int d = threadIdx.x;
  const QsaFp8BlkGroup* grp = reinterpret_cast<const QsaFp8BlkGroup*>(src_fp8_bytes) + (b >> 3);
  const float scv = st_qsa_u16_to_f32(__ldg(&grp->sc_h[b & 7]));
  const float v = st_fp8_e4m3_to_f32(__ldg(&grp->k_f8[b & 7][d])) * scv;
  dst_fp16[static_cast<size_t>(i) * 128 + d] = __float2half_rn(v);
}

#ifndef STRATA_HIP_AMD
// 64-Token-per-CTA FP16 Tensor-Core Prefill QSA Scorer reading FP8 QsaFp8BlkGroup (STRATA_QSA_FP8_BLKK=1)
// Uses exact same kQsaScore64SmemBytes (96 KiB) & m16n8k16 MMA core as k_qsa_score_prefill_tc_fp16_q64!
template <bool POOL_GRP10 = false>
__global__ __launch_bounds__(256, 1)
void k_qsa_score_prefill_tc_fp8_q64(
    const __half* __restrict__ qsa_qrot,
    const uint8_t* __restrict__ blk_f8_sl_bytes,
    uint16_t* __restrict__ qsa_scores_u16,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t score_stride, int32_t m_off = 0, int32_t query_stride = 1) {
  constexpr int BM = POOL_GRP10 ? 60 : 64;
  const int m_loc = static_cast<int>(blockIdx.x) * BM;
  const int g_loc0 = static_cast<int>(blockIdx.x) * 6;
  const int sp = static_cast<int>(blockIdx.y);
  const int n_sp = static_cast<int>(gridDim.y);
  if (m_loc >= M) return;
  const int m_base = m_off + m_loc;

  const int32_t pos0 = *d_pos0;
  const int m_cnt = min(BM, M - m_loc);
  const int32_t n_blks_max = POOL_GRP10
      ? ((pos0 + (m_base + ((m_cnt - 1) / 10) * 10) * query_stride) >> 2)
      : ((pos0 + (m_base + m_cnt) * query_stride) >> 2);
  if (n_blks_max <= kQsaTopkBlks) return;

  const int32_t chunk = (((n_blks_max + n_sp - 1) / n_sp) + 31) & ~31;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks_max, b_beg + chunk);
  if (b_beg >= b_end) return;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_q  = reinterpret_cast<__half*>(smem_raw);
  __half* s_k  = reinterpret_cast<__half*>(smem_raw + 65536);
  float*  s_sc = reinterpret_cast<float*>(smem_raw + 65536 + 16384);
  __shared__ uint16_t s_g3_part[POOL_GRP10 ? 32 : 1];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int wg   = wid >> 2;
  const int h    = wid & 3;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int r0   = grp, r8 = grp + 8;

  for (int idx = tid; idx < 64 * 4 * 16; idx += 256) {
    const int q_idx = idx >> 6;
    const int rem   = idx & 63;
    const int qh    = rem >> 4;
    const int c     = rem & 15;
    const int qgrp  = q_idx >> 4;
    const int r     = q_idx & 15;
    const int c_phys = c ^ (r & 7);
    void* dst = s_q + (((qgrp << 2) + qh) << 11) + (r << 7) + (c_phys << 3);
    if (q_idx < m_cnt) {
      const __half* src = qsa_qrot + (static_cast<size_t>(m_base + q_idx) * 4 + qh) * 128 + (c << 3);
      cp_async_cg_16(dst, src);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const QsaFp8BlkGroup* grp_arr = reinterpret_cast<const QsaFp8BlkGroup*>(blk_f8_sl_bytes);
  const int q_ld_r = lane & 15;
  const int q_ld_c_off = lane >> 4;
  const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off = (lane >> 3) & 1;

  for (int32_t b0 = b_beg; b0 < b_end; b0 += 32) {
    // Load & dequant 32 blocks (4 QsaFp8BlkGroups) into XOR-swizzled s_k[0]
    for (int idx = tid; idx < 32 * 16; idx += 256) {
      const int tk = idx >> 4;
      const int c  = idx & 15;
      const int c_phys = c ^ (tk & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_k + (tk << 7) + (c_phys << 3));
      const int32_t bk = b0 + tk;
      if (bk < b_end) {
        const QsaFp8BlkGroup* gptr = grp_arr + (bk >> 3);
        const int bj = bk & 7;
        const float scv = st_qsa_u16_to_f32(__ldg(&gptr->sc_h[bj]));
        const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(&gptr->k_f8[bj][c << 3]));
        *dst = st_fp8x8_to_half8_scaled(raw8, scv);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float* sc_w = s_sc + (((wg << 2) + h) << 9);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      if ((pass << 5) >= m_cnt) break;
      const int qgrp = (pass << 1) + wg;
      const __half* sq_w = s_q + (((qgrp << 2) + h) << 11);

      float acc[4][4] = {{0.0f}};
      #pragma unroll
      for (int c0 = 0; c0 < 16; c0 += 2) {
        uint32_t qa0, qa1, qa2, qa3;
        st_ldmatrix_x4(qa0, qa1, qa2, qa3,
                       sq_w + (q_ld_r << 7) + (((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3));
        {
          uint32_t kb00, kb01, kb10, kb11;
          const int kr = k_ld_r_off;
          st_ldmatrix_x4(kb00, kb01, kb10, kb11,
                         s_k + (kr << 7) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
          st_mma_m16n8k16_f16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
        }
        {
          uint32_t kb20, kb21, kb30, kb31;
          const int kr = 16 + k_ld_r_off;
          st_ldmatrix_x4(kb20, kb21, kb30, kb31,
                         s_k + (kr << 7) + (((c0 + k_ld_c_off) ^ (kr & 7)) << 3));
          st_mma_m16n8k16_f16_f32(acc[2][0], acc[2][1], acc[2][2], acc[2][3], qa0, qa1, qa2, qa3, kb20, kb21);
          st_mma_m16n8k16_f16_f32(acc[3][0], acc[3][1], acc[3][2], acc[3][3], qa0, qa1, qa2, qa3, kb30, kb31);
        }
      }
      #pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = (tn << 3) + (t4 << 1);
        sc_w[(r0 << 5) + col]     = fmaxf(acc[tn][0], 0.0f);
        sc_w[(r0 << 5) + col + 1] = fmaxf(acc[tn][1], 0.0f);
        sc_w[(r8 << 5) + col]     = fmaxf(acc[tn][2], 0.0f);
        sc_w[(r8 << 5) + col + 1] = fmaxf(acc[tn][3], 0.0f);
      }
      __syncthreads();

      if constexpr (POOL_GRP10) {
        if (pass == 0) {
          if (tid < 128) {
            const int g = tid >> 5;
            const int tb = tid & 31;
            const int tm0 = g * 10;
            if (tm0 < m_cnt) {
              const int32_t b = b0 + tb;
              const int32_t g_blks = (pos0 + (m_base + tm0) * query_stride) >> 2;
              if (b < g_blks) {
                const int tm_end = (g < 3) ? min(tm0 + 10, m_cnt) : min(32, m_cnt);
                uint16_t mx = 0u;
                for (int tm = tm0; tm < tm_end; ++tm) {
                  const int r_wg = tm >> 4, r_loc = tm & 15;
                  const float* sc0 = s_sc + ((r_wg << 2) << 9) + (r_loc << 5) + tb;
                  const float sc = sc0[0] + sc0[512] + sc0[1024] + sc0[1536];
                  const uint16_t u = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
                  if (u > mx) mx = u;
                }
                if (g < 3 || m_cnt <= 32) {
                  qsa_scores_u16[static_cast<size_t>(g_loc0 + g) * score_stride + b] = mx;
                } else {
                  s_g3_part[tb] = mx;
                }
              }
            }
          }
        } else {
          if (tid < 96) {
            const int g = 3 + (tid >> 5);
            const int tb = tid & 31;
            const int tm0 = g * 10;
            if (tm0 < m_cnt) {
              const int32_t b = b0 + tb;
              const int32_t g_blks = (pos0 + (m_base + tm0) * query_stride) >> 2;
              if (b < g_blks) {
                uint16_t mx = (g == 3) ? s_g3_part[tb] : 0u;
                const int tm_beg = (g == 3) ? 32 : tm0;
                const int tm_end = min(tm0 + 10, m_cnt);
                for (int tm = tm_beg; tm < tm_end; ++tm) {
                  const int tm_p = tm - 32;
                  const int r_wg = tm_p >> 4, r_loc = tm_p & 15;
                  const float* sc0 = s_sc + ((r_wg << 2) << 9) + (r_loc << 5) + tb;
                  const float sc = sc0[0] + sc0[512] + sc0[1024] + sc0[1536];
                  const uint16_t u = __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
                  if (u > mx) mx = u;
                }
                qsa_scores_u16[static_cast<size_t>(g_loc0 + g) * score_stride + b] = mx;
              }
            }
          }
        }
      } else {
        for (int idx = tid; idx < 32 * 32; idx += 256) {
          const int tm_p = idx >> 5, tb = idx & 31, tm = (pass << 5) + tm_p;
          if (tm < m_cnt) {
            const int32_t b = b0 + tb;
            const int32_t m_blks = (pos0 + (m_base + tm + 1) * query_stride) >> 2;
            if (b < m_blks) {
              const int r_wg = tm_p >> 4, r_loc = tm_p & 15;
              const float* sc0 = s_sc + ((r_wg << 2) << 9) + (r_loc << 5) + tb;
              const float sc = sc0[0] + sc0[512] + sc0[1024] + sc0[1536];
              qsa_scores_u16[static_cast<size_t>(m_loc + tm) * score_stride + b] =
                  __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
            }
          }
        }
      }
      if (pass == 0 && 32 < m_cnt) __syncthreads();
    }
    __syncthreads();
  }
}
#endif  // !STRATA_HIP_AMD

#endif  // __CUDACC__
