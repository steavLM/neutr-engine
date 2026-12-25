// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_mixed_batch.cu — Standalone Verification, Parity & Benchmark
// Suite for glimmer/strata_glimmer_mixed_batch.cuh (Meta Muse Glimmer 1.5)
//
// Build on DGX Spark (sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121a --use_fast_math \
//     -lcuda -Xptxas -v -I.. test_glimmer_mixed_batch.cu -o /tmp/test_glimmer_mixed_batch
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata_glimmer_mixed_batch.cuh"

using namespace glimmer_attn;
using namespace glimmer_mixed;

#define CUDA_CHECK(expr)                                                          \
  do {                                                                            \
    cudaError_t _err = (expr);                                                    \
    if (_err != cudaSuccess) {                                                    \
      std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(_err));                                     \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                     \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

// =============================================================================
// Deterministic PRNG & Exact Host BF16 / FP8 / FP4 / RoPE Reference Helpers
// =============================================================================

static inline float det_rand_f32(uint64_t seed, int64_t idx, float scale = 1.0f) {
  uint64_t x = seed ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= (x >> 31);
  double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((2.0 * u - 1.0) * scale);
}

static inline __nv_bfloat16 host_f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    uint16_t nan_b = 0x7FC0u;
    __nv_bfloat16 r;
    std::memcpy(&r, &nan_b, sizeof(r));
    return r;
  }
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounded = u + 0x7FFFu + lsb;
  uint16_t b = static_cast<uint16_t>(rounded >> 16);
  __nv_bfloat16 r;
  std::memcpy(&r, &b, sizeof(r));
  return r;
}

static inline float host_bf16_to_f32(__nv_bfloat16 b) {
  uint16_t u16;
  std::memcpy(&u16, &b, sizeof(u16));
  uint32_t u32 = static_cast<uint32_t>(u16) << 16;
  float f;
  std::memcpy(&f, &u32, sizeof(f));
  return f;
}

static inline float host_ue4m3_to_f32(uint8_t b) {
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return (b & 0x80u) ? -v : v;
}

static inline float host_e2m1_nib_to_f32(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
     -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f};
  return kLut[nib & 0x0Fu];
}

static inline void host_rope_cos_sin(int32_t pos, int32_t pair_idx, float theta, float& c, float& s) {
  constexpr double kTwoPi    = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  const double inv_freq = std::exp(-std::log(static_cast<double>(theta)) *
                                   (static_cast<double>(2 * pair_idx) / static_cast<double>(kHd)));
  double ang = static_cast<double>(pos) * inv_freq;
  ang -= kTwoPi * std::rint(ang * kInvTwoPi);
  c = static_cast<float>(std::cos(ang));
  s = static_cast<float>(std::sin(ang));
}

struct ErrStats {
  double max_abs = 0.0;
  double rms     = 0.0;
  double cos_sim = 1.0;
};

static ErrStats compare_bf16_vs_f32(
    const __nv_bfloat16* got, const float* ref, size_t n) {
  double max_e = 0.0, sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double a = static_cast<double>(host_bf16_to_f32(got[i]));
    double b = static_cast<double>(ref[i]);
    double d = std::fabs(a - b);
    if (d > max_e) max_e = d;
    sum_sq += d * d;
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  ErrStats s{};
  s.max_abs = max_e;
  s.rms = (n > 0) ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
  s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  return s;
}

static ErrStats compare_bf16_vs_bf16(
    const __nv_bfloat16* a_ptr, const __nv_bfloat16* b_ptr, size_t n) {
  double max_e = 0.0, sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double a = static_cast<double>(host_bf16_to_f32(a_ptr[i]));
    double b = static_cast<double>(host_bf16_to_f32(b_ptr[i]));
    double d = std::fabs(a - b);
    if (d > max_e) max_e = d;
    sum_sq += d * d;
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  ErrStats s{};
  s.max_abs = max_e;
  s.rms = (n > 0) ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
  s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  return s;
}

// Fill packed QKVGate [M, 8704] deterministically on host
static void fill_qkvg(std::vector<__nv_bfloat16>& buf, int32_t M, uint64_t seed) {
  buf.resize(static_cast<size_t>(M) * kQkvGateDim);
  for (int64_t i = 0; i < static_cast<int64_t>(buf.size()); ++i) {
    buf[i] = host_f32_to_bf16(det_rand_f32(seed, i, 0.85f));
  }
}

// Host QK-Norm + optional NeoX RoPE for a single token's Q[32,128], K[2,128], V[2,128], Gate[32,128]
static void host_qknorm_rope_token(
    const __nv_bfloat16* qkvg_row,
    bool is_global,
    int32_t rope_pos,
    float* q_out,     // [32 * 128]
    float* k_out,     // [2 * 128]
    float* v_out,     // [2 * 128]
    float* gate_out)  // [32 * 128]
{
  const __nv_bfloat16* q_in = qkvg_row;
  const __nv_bfloat16* k_in = qkvg_row + kQDim;
  const __nv_bfloat16* v_in = qkvg_row + kQDim + kKvDim;
  const __nv_bfloat16* g_in = qkvg_row + kQDim + 2 * kKvDim;

  for (int32_t h = 0; h < kHq; ++h) {
    double sq = 0.0;
    float x[kHd];
    for (int32_t d = 0; d < kHd; ++d) {
      x[d] = host_bf16_to_f32(q_in[h * kHd + d]);
      sq += static_cast<double>(x[d]) * static_cast<double>(x[d]);
      gate_out[h * kHd + d] = host_bf16_to_f32(g_in[h * kHd + d]);
    }
    float inv = 1.0f / std::sqrt(static_cast<float>(sq / kHd) + kRmsEps);
    if (!is_global) {
      for (int32_t p = 0; p < 64; ++p) {
        float c, s;
        host_rope_cos_sin(rope_pos, p, kRopeTheta, c, s);
        float q0 = x[p] * inv;
        float q1 = x[p + 64] * inv;
        q_out[h * kHd + p]      = host_bf16_to_f32(host_f32_to_bf16(q0 * c - q1 * s));
        q_out[h * kHd + p + 64] = host_bf16_to_f32(host_f32_to_bf16(q1 * c + q0 * s));
      }
    } else {
      for (int32_t d = 0; d < kHd; ++d) {
        q_out[h * kHd + d] = host_bf16_to_f32(host_f32_to_bf16(x[d] * inv));
      }
    }
  }

  for (int32_t hk = 0; hk < kHkv; ++hk) {
    double sq = 0.0;
    float x[kHd];
    for (int32_t d = 0; d < kHd; ++d) {
      x[d] = host_bf16_to_f32(k_in[hk * kHd + d]);
      sq += static_cast<double>(x[d]) * static_cast<double>(x[d]);
      v_out[hk * kHd + d] = host_bf16_to_f32(v_in[hk * kHd + d]);
    }
    float inv = 1.0f / std::sqrt(static_cast<float>(sq / kHd) + kRmsEps);
    if (!is_global) {
      for (int32_t p = 0; p < 64; ++p) {
        float c, s;
        host_rope_cos_sin(rope_pos, p, kRopeTheta, c, s);
        float k0 = x[p] * inv;
        float k1 = x[p + 64] * inv;
        k_out[hk * kHd + p]      = host_bf16_to_f32(host_f32_to_bf16(k0 * c - k1 * s));
        k_out[hk * kHd + p + 64] = host_bf16_to_f32(host_f32_to_bf16(k1 * c + k0 * s));
      }
    } else {
      for (int32_t d = 0; d < kHd; ++d) {
        k_out[hk * kHd + d] = host_bf16_to_f32(host_f32_to_bf16(x[d] * inv));
      }
    }
  }
}

// Extract dequantized K[pos, h_kv, 128] & V[pos, h_kv, 128] from a host copy of KV cache
static void extract_swa_kv_host(
    const std::vector<BF16Block16KV>& ring, int32_t pos, int32_t h_kv,
    float* k_out, float* v_out) {
  const int32_t blk = (pos >> 4) & kSwaBlockMask;
  const int32_t tr  = pos & 15;
  const auto& ht = ring[blk].head[h_kv];
  for (int32_t d = 0; d < kHd; ++d) {
    k_out[d] = host_bf16_to_f32(ht.k[tr][d]);
    v_out[d] = host_bf16_to_f32(ht.v[tr][d]);
  }
}

static void extract_global_nvfp4_kv_host(
    const std::vector<NVFP4Block16KV>& blks, int32_t pos, int32_t h_kv,
    float* k_out, float* v_out) {
  const int32_t blk = pos >> 4;
  const int32_t tr  = pos & 15;
  const auto& ht = blks[blk].head[h_kv];
  for (int32_t b = 0; b < 8; ++b) {
    const float ksc = host_ue4m3_to_f32(ht.k_sc[tr][b]);
    const float vsc = host_ue4m3_to_f32(ht.v_sc[tr][b]);
    for (int32_t j = 0; j < 8; ++j) {
      const uint8_t kb = ht.k_q[tr][b * 8 + j];
      const uint8_t vb = ht.v_q[tr][b * 8 + j];
      k_out[b * 16 + j * 2 + 0] = host_e2m1_nib_to_f32(kb & 0xFu) * ksc;
      k_out[b * 16 + j * 2 + 1] = host_e2m1_nib_to_f32((kb >> 4) & 0xFu) * ksc;
      v_out[b * 16 + j * 2 + 0] = host_e2m1_nib_to_f32(vb & 0xFu) * vsc;
      v_out[b * 16 + j * 2 + 1] = host_e2m1_nib_to_f32((vb >> 4) & 0xFu) * vsc;
    }
  }
}

static void extract_global_bf16_kv_host(
    const std::vector<BF16Block16KV>& blks, int32_t pos, int32_t h_kv,
    float* k_out, float* v_out) {
  const int32_t blk = pos >> 4;
  const int32_t tr  = pos & 15;
  const auto& ht = blks[blk].head[h_kv];
  for (int32_t d = 0; d < kHd; ++d) {
    k_out[d] = host_bf16_to_f32(ht.k[tr][d]);
    v_out[d] = host_bf16_to_f32(ht.v[tr][d]);
  }
}

// Exact FP32 CPU reference attention + sigmoid(gate) for 1 sequence (linear or custom Tree-16/32/64!)
static void cpu_ref_attention_seq_u64(
    const std::vector<__nv_bfloat16>& seq_qkvg,
    int32_t seq_pos0,
    int32_t q_len,
    bool is_global,
    bool is_nvfp4,
    bool has_tree_mask,
    const uint64_t* tree_mask,
    const int8_t* tree_depth,
    const std::vector<BF16Block16KV>* swa_prefix_ring,   // BEFORE this step
    const std::vector<NVFP4Block16KV>* glob_nvfp4_after, // AFTER kvstore (prefix + new)
    const std::vector<BF16Block16KV>* glob_bf16_after,   // AFTER kvstore (prefix + new)
    std::vector<float>& out_f32) {
  out_f32.assign(static_cast<size_t>(q_len) * kQDim, 0.0f);

  // Precompute Q, K, V, Gate for all q_len tokens in this sequence
  std::vector<float> q_all(static_cast<size_t>(q_len) * kQDim);
  std::vector<float> k_new(static_cast<size_t>(q_len) * kKvDim);
  std::vector<float> v_new(static_cast<size_t>(q_len) * kKvDim);
  std::vector<float> g_all(static_cast<size_t>(q_len) * kQDim);
  std::vector<int32_t> rope_pos(q_len);

  for (int32_t i = 0; i < q_len; ++i) {
    rope_pos[i] = seq_pos0 + ((has_tree_mask && tree_depth) ? static_cast<int32_t>(tree_depth[i]) : i);
    host_qknorm_rope_token(
        seq_qkvg.data() + static_cast<size_t>(i) * kQkvGateDim,
        is_global, rope_pos[i],
        q_all.data() + static_cast<size_t>(i) * kQDim,
        k_new.data() + static_cast<size_t>(i) * kKvDim,
        v_new.data() + static_cast<size_t>(i) * kKvDim,
        g_all.data() + static_cast<size_t>(i) * kQDim);
  }

  // Materialize full KV table [k_min .. seq_pos0 + q_len - 1] for both KV heads
  const int32_t k_end_all = seq_pos0 + q_len;
  int32_t k_min_all = 0;
  if (!is_global) {
    int32_t min_rp = rope_pos[0];
    for (int32_t i = 1; i < q_len; ++i) min_rp = std::min(min_rp, rope_pos[i]);
    k_min_all = std::max(0, min_rp - (kSwaWindow - 1));
  }
  const int32_t n_k = k_end_all - k_min_all;
  std::vector<float> K_tab(static_cast<size_t>(kHkv) * n_k * kHd);
  std::vector<float> V_tab(static_cast<size_t>(kHkv) * n_k * kHd);

  for (int32_t h_kv = 0; h_kv < kHkv; ++h_kv) {
    for (int32_t kp = k_min_all; kp < k_end_all; ++kp) {
      float* kd = K_tab.data() + (static_cast<size_t>(h_kv) * n_k + (kp - k_min_all)) * kHd;
      float* vd = V_tab.data() + (static_cast<size_t>(h_kv) * n_k + (kp - k_min_all)) * kHd;
      if (!is_global) {
        if (kp < seq_pos0) {
          extract_swa_kv_host(*swa_prefix_ring, kp, h_kv, kd, vd);
        } else {
          const int32_t j = kp - seq_pos0;
          std::memcpy(kd, k_new.data() + (static_cast<size_t>(j) * kHkv + h_kv) * kHd, kHd * sizeof(float));
          std::memcpy(vd, v_new.data() + (static_cast<size_t>(j) * kHkv + h_kv) * kHd, kHd * sizeof(float));
        }
      } else if (is_nvfp4) {
        extract_global_nvfp4_kv_host(*glob_nvfp4_after, kp, h_kv, kd, vd);
      } else {
        extract_global_bf16_kv_host(*glob_bf16_after, kp, h_kv, kd, vd);
      }
    }
  }

  std::vector<float> scores(n_k);
  for (int32_t i = 0; i < q_len; ++i) {
    const int32_t k_lo = is_global ? 0 : std::max(0, rope_pos[i] - (kSwaWindow - 1));
    const int32_t k_hi = has_tree_mask ? (seq_pos0 + q_len) : (seq_pos0 + i + 1);
    const uint64_t tmask = has_tree_mask ? tree_mask[i] : ~0ULL;

    for (int32_t h = 0; h < kHq; ++h) {
      const int32_t h_kv = h / kGqaRatio;
      const float* qv = q_all.data() + (static_cast<size_t>(i) * kHq + h) * kHd;
      const float* gv = g_all.data() + (static_cast<size_t>(i) * kHq + h) * kHd;
      float* ov = out_f32.data() + (static_cast<size_t>(i) * kHq + h) * kHd;

      float max_s = -1.0e30f;
      for (int32_t kp = k_lo; kp < k_hi; ++kp) {
        if (has_tree_mask && kp >= seq_pos0) {
          const int32_t j = kp - seq_pos0;
          if (j >= kMaxTreeLen || (((tmask >> j) & 1ULL) == 0ULL)) {
            scores[kp - k_min_all] = -1.0e30f;
            continue;
          }
        }
        const float* kvp = K_tab.data() + (static_cast<size_t>(h_kv) * n_k + (kp - k_min_all)) * kHd;
        float dot = 0.0f;
        for (int32_t d = 0; d < kHd; ++d) dot += qv[d] * kvp[d];
        const float sc = dot * kAttnScale;
        scores[kp - k_min_all] = sc;
        if (sc > max_s) max_s = sc;
      }

      double sum_e = 0.0;
      double acc[kHd] = {};
      for (int32_t kp = k_lo; kp < k_hi; ++kp) {
        if (has_tree_mask && kp >= seq_pos0) {
          const int32_t j = kp - seq_pos0;
          if (j >= kMaxTreeLen || (((tmask >> j) & 1ULL) == 0ULL)) continue;
        }
        const double w = std::exp(static_cast<double>(scores[kp - k_min_all] - max_s));
        sum_e += w;
        const float* vvp = V_tab.data() + (static_cast<size_t>(h_kv) * n_k + (kp - k_min_all)) * kHd;
        for (int32_t d = 0; d < kHd; ++d) acc[d] += w * static_cast<double>(vvp[d]);
      }

      const double inv_l = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
      for (int32_t d = 0; d < kHd; ++d) {
        const float sig = 1.0f / (1.0f + std::exp(-gv[d]));
        ov[d] = static_cast<float>(acc[d] * inv_l) * sig;
      }
    }
  }
}

static void cpu_ref_attention_seq(
    const std::vector<__nv_bfloat16>& seq_qkvg,
    int32_t seq_pos0,
    int32_t q_len,
    bool is_global,
    bool is_nvfp4,
    bool has_tree_mask,
    const uint16_t* tree_mask,
    const int8_t* tree_depth,
    const std::vector<BF16Block16KV>* swa_prefix_ring,
    const std::vector<NVFP4Block16KV>* glob_nvfp4_after,
    const std::vector<BF16Block16KV>* glob_bf16_after,
    std::vector<float>& out_f32) {
  uint64_t wide[kMaxTreeLen] = {};
  if (has_tree_mask && tree_mask != nullptr) {
    for (int32_t i = 0; i < std::min<int32_t>(q_len, 16); ++i) wide[i] = tree_mask[i];
  }
  cpu_ref_attention_seq_u64(
      seq_qkvg, seq_pos0, q_len, is_global, is_nvfp4, has_tree_mask,
      (has_tree_mask && tree_mask != nullptr) ? wide : nullptr, tree_depth,
      swa_prefix_ring, glob_nvfp4_after, glob_bf16_after, out_f32);
}

// Build a deterministic branching speculation tree of N nodes (N in 16..64) with
// realistic deep spine + multi-branch forks exercising all bits [0..N-1] of uint64_t!
static void build_test_tree_u64(int32_t N, uint64_t* mask, int8_t* depth, int32_t* parent) {
  for (int32_t i = 0; i < N; ++i) {
    if (i == 0) {
      parent[i] = -1;
      depth[i]  = 0;
      mask[i]   = 1ULL;
    } else {
      // Mix of deep chains and multi-way branches across all 64 bit positions
      int32_t p = 0;
      if (i <= 10) {
        p = i - 1;  // deep spine 0->1->...->10 (depth 10!)
      } else if (i % 5 == 0) {
        p = (i - 5);  // chain off deeper nodes -> reaches bit 60+ with depth > 12
      } else if (i % 3 == 0) {
        p = (i / 3);  // mid-tree fan-out
      } else {
        p = (i - 1) / 2;  // binary tree branches
      }
      parent[i] = p;
      depth[i]  = static_cast<int8_t>(depth[p] + 1);
      mask[i]   = mask[p] | (1ULL << i);
    }
  }
}

// Helper: populate `prefix_len` tokens into `kv` slot `slot_id` on layer `layer_id`
static void populate_prefix_kv(
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    int32_t prefix_len,
    uint64_t seed,
    __nv_bfloat16* d_tmp_qkvg,
    __nv_bfloat16* d_tmp_q,
    int32_t chunk_cap) {
  std::vector<__nv_bfloat16> h_qkvg;
  for (int32_t pos = 0; pos < prefix_len; pos += chunk_cap) {
    const int32_t chunk = std::min<int32_t>(chunk_cap, prefix_len - pos);
    fill_qkvg(h_qkvg, chunk, seed ^ (static_cast<uint64_t>(pos) * 0x100000001B3ULL));
    CUDA_CHECK(cudaMemcpy(
        d_tmp_qkvg, h_qkvg.data(), h_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    // Direct ring/global write for prefix building (no attention needed during prefix seeding!)
    // For SWA chunks > 2048, each chunk_cap <= 256 <= 2048 so direct write has zero race!
    launch_fused_qknorm_rope_kvstore_packed(
        d_tmp_qkvg, d_tmp_q, kv, layer_id, slot_id, nullptr, pos, chunk, nullptr);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

// Build a realistic 16-node branching ZE/MZE/OKC speculation tree:
//   0 (root, depth 0)
//   ├── 1 (d1) -> 2 (d2) -> 3 (d3) -> 10 (d4)
//   │                    -> 7 (d3)
//   │          -> 6 (d2) -> 11 (d3)
//   ├── 4 (d1) -> 5 (d2) -> 9 (d3) -> 13 (d4) -> 15 (d5)
//   │          -> 8 (d2) -> 12 (d3)
//   └── 14 (d1)
static void build_test_okc_tree16(uint16_t mask[16], int8_t depth[16], int32_t parent[16]) {
  static constexpr int32_t kPar[16] = {
      -1, 0, 1, 2, 0, 4, 1, 2, 4, 5, 3, 6, 8, 9, 0, 13};
  for (int32_t i = 0; i < 16; ++i) {
    parent[i] = kPar[i];
    if (kPar[i] < 0) {
      depth[i] = 0;
      mask[i]  = 0x0001u;
    } else {
      depth[i] = static_cast<int8_t>(depth[kPar[i]] + 1);
      mask[i]  = static_cast<uint16_t>(mask[kPar[i]] | static_cast<uint16_t>(1u << i));
    }
  }
}

// Build the canonical 4-slot mixed batch plan from specification
static GlimmerMixedBatchPlan make_canonical_mixed_plan(
    const uint16_t tree_mask[16], const int8_t tree_depth[16], int32_t force_n_splits = 0) {
  GlimmerMixedBatchPlan plan{};
  plan.num_seqs       = 4;
  plan.force_n_splits = force_n_splits;
  // Slot 0: 256-tok chunked prefill at pos0=1024 (capture last 16 tokens for DFlash-2 taps)
  plan.seqs[0] = make_prefill_seq(/*slot=*/0, /*pos0=*/1024, /*q_len=*/256,
                                  /*tap_start=*/240, /*tap_count=*/16, /*commit_swa=*/true);
  // Slot 1: M=16 DFlash-2 linear verify at pos0=2500 (SWA wraparound!)
  plan.seqs[1] = make_verify_linear_seq(/*slot=*/1, /*pos0=*/2500, /*q_len=*/16,
                                        /*commit_swa=*/true, /*capture_tap=*/true);
  // Slot 2: M=16 ZE/OKC tree verify at pos0=2500 (SWA wraparound + custom tree_mask + tree_depth!)
  plan.seqs[2] = make_verify_tree_seq(/*slot=*/2, /*pos0=*/2500, /*q_len=*/16,
                                      tree_mask, tree_depth,
                                      /*commit_swa=*/false, /*capture_tap=*/true);
  // Slot 3: M=1 raw decode at pos0=4096 (double SWA wraparound!)
  plan.seqs[3] = make_decode_seq(/*slot=*/3, /*pos0=*/4096, /*capture_tap=*/true);
  return plan;
}

static float measure_ms(cudaEvent_t ev0, cudaEvent_t ev1) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
  return ms;
}

int main() {
  std::printf("===========================================================================\n");
  std::printf("  Meta Muse Glimmer 1.5 — Mixed Prefill + DFlash-2 Verify Batching Suite\n");
  std::printf("===========================================================================\n");

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount);

  uint16_t okc_mask[16];
  int8_t   okc_depth[16];
  int32_t  okc_parent[16];
  build_test_okc_tree16(okc_mask, okc_depth, okc_parent);

  // -------------------------------------------------------------------------
  // Allocate compact test pools (strictly < 512 MiB total VRAM!)
  // -------------------------------------------------------------------------
  size_t tracked_vram = 0;

  GlimmerKVConfig kv_cfg{};
  kv_cfg.max_slots         = 8;
  kv_cfg.max_global_ctx    = 4608;
  kv_cfg.global_mode       = GlobalKVMode::NVFP4_UNIT;
  kv_cfg.use_vmm           = false;
  kv_cfg.num_swa_layers    = 1;
  kv_cfg.num_global_layers = 1;

  GlimmerHybridKVCache kv_mixed, kv_ref, kv_bf16;
  CHECK_TRUE(kv_mixed.init(kv_cfg), "kv_mixed.init failed");
  CHECK_TRUE(kv_ref.init(kv_cfg), "kv_ref.init failed");
  tracked_vram += kv_mixed.swa_physical_bytes() + kv_mixed.global_physical_bytes();
  tracked_vram += kv_ref.swa_physical_bytes() + kv_ref.global_physical_bytes();

  GlimmerKVConfig kv_bf16_cfg = kv_cfg;
  kv_bf16_cfg.max_slots      = 4;
  kv_bf16_cfg.global_mode    = GlobalKVMode::BF16_DEBUG;
  kv_bf16_cfg.num_swa_layers = 0;
  CHECK_TRUE(kv_bf16.init(kv_bf16_cfg), "kv_bf16.init failed");
  tracked_vram += kv_bf16.global_physical_bytes();

  GlimmerRaggedBatchDesc desc;
  CHECK_TRUE(desc.init(/*cap_tokens=*/2048, /*cap_tiles=*/2048,
                       /*cap_split_tokens=*/512, /*cap_split_part_slots=*/2048,
                       /*cap_splits_per_seq=*/16),
             "desc.init failed");
  tracked_vram += desc.slab_bytes;

  GlimmerMixedAttnWorkspace mixed_ws;
  CHECK_TRUE(mixed_ws.init(/*cap_tokens=*/2048, /*cap_split_part_slots=*/2048),
             "mixed_ws.init failed");
  tracked_vram += mixed_ws.total_bytes;

  GlimmerAttnWorkspace ref_ws;
  CHECK_TRUE(ref_ws.init(/*m_splitk=*/16, /*m_stage=*/512), "ref_ws.init failed");
  tracked_vram += static_cast<size_t>(16) * kHq * kMaxSplits * (2 + kHd) * sizeof(float)
                + static_cast<size_t>(512) * sizeof(BF16TokenKV)
                + static_cast<size_t>(512) * kQDim * sizeof(__nv_bfloat16);

  constexpr int32_t kMaxBenchM = 768;
  __nv_bfloat16 *d_qkvg = nullptr, *d_q_mixed = nullptr, *d_out_mixed = nullptr;
  __nv_bfloat16 *d_q_ref = nullptr, *d_out_ref = nullptr, *d_h_in = nullptr;
  __nv_bfloat16 *d_taps_bf16 = nullptr;
  float         *d_taps_f32  = nullptr;

  const size_t sz_qkvg = static_cast<size_t>(kMaxBenchM) * kQkvGateDim * sizeof(__nv_bfloat16);
  const size_t sz_q    = static_cast<size_t>(kMaxBenchM) * kQDim * sizeof(__nv_bfloat16);
  const size_t sz_h    = static_cast<size_t>(kMaxBenchM) * kHidden * sizeof(__nv_bfloat16);
  const size_t sz_tbf  = static_cast<size_t>(128) * kNumDflashTaps * kHidden * sizeof(__nv_bfloat16);
  const size_t sz_tf32 = static_cast<size_t>(128) * kNumDflashTaps * kHidden * sizeof(float);

  CUDA_CHECK(cudaMalloc(&d_qkvg, sz_qkvg));
  CUDA_CHECK(cudaMalloc(&d_q_mixed, sz_q));
  CUDA_CHECK(cudaMalloc(&d_out_mixed, sz_q));
  CUDA_CHECK(cudaMalloc(&d_q_ref, sz_q));
  CUDA_CHECK(cudaMalloc(&d_out_ref, sz_q));
  CUDA_CHECK(cudaMalloc(&d_h_in, sz_h));
  CUDA_CHECK(cudaMalloc(&d_taps_bf16, sz_tbf));
  CUDA_CHECK(cudaMalloc(&d_taps_f32, sz_tf32));
  tracked_vram += sz_qkvg + 4 * sz_q + sz_h + sz_tbf + sz_tf32;

  const double vram_mib = static_cast<double>(tracked_vram) / (1024.0 * 1024.0);
  std::printf("Tracked standalone test VRAM: %.2f MiB (limit < 512.0 MiB)\n", vram_mib);
  CHECK_TRUE(vram_mib < 512.0, "Standalone test VRAM exceeded 512 MiB!");

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // =========================================================================
  // TEST 1: GlimmerRaggedBatchDesc Correctness & Build Latency (< 3 us!)
  // =========================================================================
  std::printf("\n[TEST 1] GlimmerRaggedBatchDesc Metadata Build & Latency\n");
  GlimmerMixedBatchPlan plan = make_canonical_mixed_plan(okc_mask, okc_depth, 0);
  build_mixed_batch_desc(desc, plan);
  CUDA_CHECK(cudaDeviceSynchronize());

  const int32_t M_total = 256 + 16 + 16 + 1;
  int32_t h_M = 0, h_n_taps = 0, h_n_com = 0, h_swa_t = 0, h_glb_t = 0;
  CUDA_CHECK(cudaMemcpy(&h_M, desc.d_M_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_n_taps, desc.d_num_tap_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_n_com, desc.d_num_swa_commit, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_swa_t, desc.swa_sched.d_num_tiles, sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_glb_t, desc.global_sched.d_num_tiles, sizeof(int32_t), cudaMemcpyDeviceToHost));

  CHECK_TRUE(h_M == M_total, "M_total mismatch");
  CHECK_TRUE(h_n_taps == 49, "num_tap_tokens mismatch (expected 16+16+16+1=49)");
  CHECK_TRUE(h_n_com == 272, "num_swa_commit mismatch (expected 256+16+0+0=272)");
  CHECK_TRUE(h_swa_t == desc.host_swa_tiles, "host/device swa_tiles mismatch");
  CHECK_TRUE(h_glb_t == desc.host_global_tiles, "host/device global_tiles mismatch");

  std::vector<int32_t> h_tok_seq(M_total), h_tok_slot(M_total), h_tok_pos(M_total);
  std::vector<int32_t> h_tok_loc(M_total), h_tok_rope(M_total);
  CUDA_CHECK(cudaMemcpy(h_tok_seq.data(),  desc.d_tok_seq,       M_total * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_tok_slot.data(), desc.d_tok_slot,      M_total * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_tok_pos.data(),  desc.d_tok_pos,       M_total * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_tok_loc.data(),  desc.d_tok_local_idx, M_total * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_tok_rope.data(), desc.d_tok_rope_pos,  M_total * 4, cudaMemcpyDeviceToHost));

  int32_t off = 0;
  for (int32_t s = 0; s < 4; ++s) {
    for (int32_t l = 0; l < plan.seqs[s].q_len; ++l) {
      const int32_t tok = off + l;
      CHECK_TRUE(h_tok_seq[tok] == s, "d_tok_seq mismatch");
      CHECK_TRUE(h_tok_slot[tok] == plan.seqs[s].slot_id, "d_tok_slot mismatch");
      CHECK_TRUE(h_tok_loc[tok] == l, "d_tok_local_idx mismatch");
      CHECK_TRUE(h_tok_pos[tok] == plan.seqs[s].seq_pos0 + l, "d_tok_pos mismatch");
      const int32_t exp_rope = (s == 2) ? (plan.seqs[s].seq_pos0 + okc_depth[l])
                                        : (plan.seqs[s].seq_pos0 + l);
      CHECK_TRUE(h_tok_rope[tok] == exp_rope, "d_tok_rope_pos mismatch");
    }
    off += plan.seqs[s].q_len;
  }

  // Benchmark pure GPU build_desc kernel latency inside CUDA Graph (eliminates host launch gap)
  {
    cudaStream_t bstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&bstream));
    cudaGraph_t bg = nullptr;
    cudaGraphExec_t bge = nullptr;
    constexpr int kGraphNodes = 200;
    constexpr int kGraphRuns  = 25;
    CUDA_CHECK(cudaStreamBeginCapture(bstream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < kGraphNodes; ++i) launch_build_mixed_batch_desc(desc, bstream);
    CUDA_CHECK(cudaStreamEndCapture(bstream, &bg));
    CUDA_CHECK(cudaGraphInstantiate(&bge, bg, nullptr, nullptr, 0));
    for (int i = 0; i < 10; ++i) CUDA_CHECK(cudaGraphLaunch(bge, bstream));
    CUDA_CHECK(cudaStreamSynchronize(bstream));
    CUDA_CHECK(cudaEventRecord(ev0, bstream));
    for (int i = 0; i < kGraphRuns; ++i) CUDA_CHECK(cudaGraphLaunch(bge, bstream));
    CUDA_CHECK(cudaEventRecord(ev1, bstream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    const float build_graph_us = (measure_ms(ev0, ev1) * 1000.0f) / (kGraphNodes * kGraphRuns);

    // Also measure stream-queued latency
    constexpr int kBuildIters = 500;
    for (int i = 0; i < 50; ++i) launch_build_mixed_batch_desc(desc, bstream);
    CUDA_CHECK(cudaStreamSynchronize(bstream));
    CUDA_CHECK(cudaEventRecord(ev0, bstream));
    for (int i = 0; i < kBuildIters; ++i) launch_build_mixed_batch_desc(desc, bstream);
    CUDA_CHECK(cudaEventRecord(ev1, bstream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    const float build_stream_us = (measure_ms(ev0, ev1) * 1000.0f) / kBuildIters;

    CUDA_CHECK(cudaGraphExecDestroy(bge));
    CUDA_CHECK(cudaGraphDestroy(bg));
    CUDA_CHECK(cudaStreamDestroy(bstream));

    std::printf("  M_total=%d, swa_tiles=%d (split_toks=%d), global_tiles=%d (split_toks=%d)\n",
                h_M, h_swa_t, desc.host_swa_split_toks, h_glb_t, desc.host_global_split_toks);
    std::printf("  k_build_mixed_batch_desc GPU latency: graph=%.2f us | stream=%.2f us (target < 3.0 us)\n",
                build_graph_us, build_stream_us);
  }

  // =========================================================================
  // Prepare deterministic QKVGate inputs for our 4-slot mixed batch
  // =========================================================================
  std::vector<__nv_bfloat16> h_qkvg_mixed(static_cast<size_t>(M_total) * kQkvGateDim);
  std::vector<__nv_bfloat16> h_qkvg_seq[4];
  for (int32_t s = 0; s < 4; ++s) {
    fill_qkvg(h_qkvg_seq[s], plan.seqs[s].q_len, 0xCAFE0000ULL + static_cast<uint64_t>(s) * 1337ULL);
    std::memcpy(
        h_qkvg_mixed.data() + static_cast<size_t>(desc.host_seq_q_offset[s]) * kQkvGateDim,
        h_qkvg_seq[s].data(),
        h_qkvg_seq[s].size() * sizeof(__nv_bfloat16));
  }

  // =========================================================================
  // TEST 2: Exact Mixed Batch Parity on il=0 (SWA-2048 BF16, Wraparound + Tree!)
  // =========================================================================
  std::printf("\n[TEST 2] Mixed Batch Parity — il=0 (SWA-2048 BF16)\n");
  {
    const int32_t il = 0;
    const int32_t prefix_lens[4] = {1024, 2500, 2500, 4096};

    // Populate identical prefixes into kv_ref (slots 0..3) and clone into kv_mixed (slots 0..3)
    for (int32_t s = 0; s < 4; ++s) {
      populate_prefix_kv(kv_ref, il, s, prefix_lens[s], 0x11110000ULL + s * 97ULL,
                         d_qkvg, d_q_ref, 256);
    }
    // Also copy Slot 2's prefix to kv_ref Slot 4 for independent linear branch verification!
    CUDA_CHECK(cudaMemcpy(kv_ref.swa_layer_ptr(4, il), kv_ref.swa_layer_ptr(2, il),
                          kv_ref.swa_layer_bytes, cudaMemcpyDeviceToDevice));
    // Copy exact prefixes into kv_mixed slots 0..3
    for (int32_t s = 0; s < 4; ++s) {
      CUDA_CHECK(cudaMemcpy(kv_mixed.swa_layer_ptr(s, il), kv_ref.swa_layer_ptr(s, il),
                            kv_ref.swa_layer_bytes, cudaMemcpyDeviceToDevice));
    }

    // Snapshot pre-step SWA rings to host for exact CPU FP32 reference & ring-integrity check
    std::vector<BF16Block16KV> h_swa_pre[4];
    for (int32_t s = 0; s < 4; ++s) {
      h_swa_pre[s].resize(kSwaBlocks);
      CUDA_CHECK(cudaMemcpy(h_swa_pre[s].data(), kv_ref.swa_layer_ptr(s, il),
                            kv_ref.swa_layer_bytes, cudaMemcpyDeviceToHost));
    }

    // Run unified mixed-batch pass on kv_mixed!
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_mixed.data(),
                          h_qkvg_mixed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    build_mixed_batch_desc(desc, plan);
    launch_mixed_qknorm_rope_kvstore_packed(
        d_qkvg, d_q_mixed, kv_mixed, il, desc, mixed_ws.d_swa_stage);
    launch_mixed_attention_gated(
        d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
        kv_mixed, mixed_ws, il, desc, /*commit_swa_after=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out_mixed(static_cast<size_t>(M_total) * kQDim);
    CUDA_CHECK(cudaMemcpy(h_out_mixed.data(), d_out_mixed,
                          h_out_mixed.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Run independent glimmer_attn on Slots 0, 1, 3 + linear branch of Slot 2
    std::vector<__nv_bfloat16> h_out_ref[4];
    for (int32_t s : {0, 1, 3}) {
      const int32_t ql = plan.seqs[s].q_len;
      const int32_t p0 = plan.seqs[s].seq_pos0;
      CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_seq[s].data(),
                            h_qkvg_seq[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      launch_fused_qknorm_rope_kvstore_packed(
          d_qkvg, d_q_ref, kv_ref, il, s, nullptr, p0, ql, ref_ws.d_swa_stage);
      launch_glimmer_attention_gated(
          d_q_ref, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
          kv_ref, ref_ws, il, s, nullptr, p0, ql, ref_ws.d_swa_stage, /*commit_swa_after=*/true);
      CUDA_CHECK(cudaDeviceSynchronize());
      h_out_ref[s].resize(static_cast<size_t>(ql) * kQDim);
      CUDA_CHECK(cudaMemcpy(h_out_ref[s].data(), d_out_ref,
                            h_out_ref[s].size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    }

    // Linear branch cross-check for Slot 2 tree: branch 0 -> 4 -> 5 -> 9 -> 13 -> 15 (depths 0..5!)
    const int32_t branch_nodes[6] = {0, 4, 5, 9, 13, 15};
    std::vector<__nv_bfloat16> h_qkvg_branch(6 * kQkvGateDim);
    for (int i = 0; i < 6; ++i) {
      std::memcpy(h_qkvg_branch.data() + i * kQkvGateDim,
                  h_qkvg_seq[2].data() + branch_nodes[i] * kQkvGateDim,
                  kQkvGateDim * sizeof(__nv_bfloat16));
    }
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_branch.data(),
                          h_qkvg_branch.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    launch_fused_qknorm_rope_kvstore_packed(
        d_qkvg, d_q_ref, kv_ref, il, /*slot=*/4, nullptr, 2500, 6, ref_ws.d_swa_stage);
    launch_glimmer_attention_gated(
        d_q_ref, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
        kv_ref, ref_ws, il, /*slot=*/4, nullptr, 2500, 6, ref_ws.d_swa_stage, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_branch_ref(6 * kQDim);
    CUDA_CHECK(cudaMemcpy(h_branch_ref.data(), d_out_ref,
                          h_branch_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Verify EVERY SINGLE TOKEN of EVERY SLOT against CPU FP32 + glimmer_attn!
    for (int32_t s = 0; s < 4; ++s) {
      const int32_t ql = plan.seqs[s].q_len;
      const int32_t qo = desc.host_seq_q_offset[s];
      const __nv_bfloat16* got_seq = h_out_mixed.data() + static_cast<size_t>(qo) * kQDim;

      std::vector<float> cpu_ref;
      cpu_ref_attention_seq(
          h_qkvg_seq[s], plan.seqs[s].seq_pos0, ql, /*is_global=*/false, /*is_nvfp4=*/false,
          (s == 2), (s == 2 ? okc_mask : nullptr), (s == 2 ? okc_depth : nullptr),
          &h_swa_pre[s], nullptr, nullptr, cpu_ref);

      ErrStats e_cpu = compare_bf16_vs_f32(got_seq, cpu_ref.data(), static_cast<size_t>(ql) * kQDim);
      // Also check worst single-token error & cosine
      double worst_tok_err = 0.0, worst_tok_cos = 1.0;
      for (int32_t t = 0; t < ql; ++t) {
        ErrStats et = compare_bf16_vs_f32(got_seq + t * kQDim, cpu_ref.data() + t * kQDim, kQDim);
        worst_tok_err = std::max(worst_tok_err, et.max_abs);
        worst_tok_cos = std::min(worst_tok_cos, et.cos_sim);
      }

      if (s != 2) {
        ErrStats e_gpu = compare_bf16_vs_bf16(got_seq, h_out_ref[s].data(), static_cast<size_t>(ql) * kQDim);
        std::printf("  Slot %d (q_len=%3d, pos0=%4d): vs_CPU max=%.2e cos=%.7f (worst_tok cos=%.7f) | vs_glimmer_attn max=%.2e cos=%.7f [PASS]\n",
                    s, ql, plan.seqs[s].seq_pos0, e_cpu.max_abs, e_cpu.cos_sim, worst_tok_cos,
                    e_gpu.max_abs, e_gpu.cos_sim);
        CHECK_TRUE(e_gpu.max_abs < 2e-3 && e_gpu.cos_sim > 0.9999, "SWA mixed vs glimmer_attn parity failed");
      } else {
        double br_max = 0.0, br_min_cos = 1.0;
        for (int i = 0; i < 6; ++i) {
          ErrStats eb = compare_bf16_vs_bf16(
              got_seq + branch_nodes[i] * kQDim, h_branch_ref.data() + i * kQDim, kQDim);
          br_max = std::max(br_max, eb.max_abs);
          br_min_cos = std::min(br_min_cos, eb.cos_sim);
        }
        std::printf("  Slot %d (TREE-16,   pos0=%4d): vs_CPU max=%.2e cos=%.7f (worst_tok cos=%.7f) | branch6 vs_glimmer_attn max=%.2e cos=%.7f [PASS]\n",
                    s, plan.seqs[s].seq_pos0, e_cpu.max_abs, e_cpu.cos_sim, worst_tok_cos,
                    br_max, br_min_cos);
        CHECK_TRUE(br_max < 2e-3 && br_min_cos > 0.9999, "SWA tree branch vs glimmer_attn parity failed");
      }
      CHECK_TRUE(worst_tok_err < 2e-3 && worst_tok_cos > 0.9999, "SWA mixed vs CPU parity failed");
    }

    // Verify SWA ring commit integrity: Slots 0, 1, 3 MUST match kv_ref bit-for-bit; Slot 2 MUST match pre-step!
    std::vector<BF16Block16KV> h_ring_m(kSwaBlocks), h_ring_r(kSwaBlocks);
    for (int32_t s : {0, 1, 3}) {
      CUDA_CHECK(cudaMemcpy(h_ring_m.data(), kv_mixed.swa_layer_ptr(s, il), kv_mixed.swa_layer_bytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_ring_r.data(), kv_ref.swa_layer_ptr(s, il),   kv_ref.swa_layer_bytes,   cudaMemcpyDeviceToHost));
      CHECK_TRUE(std::memcmp(h_ring_m.data(), h_ring_r.data(), kv_mixed.swa_layer_bytes) == 0,
                 "Committed SWA ring mismatch vs glimmer_attn!");
    }
    CUDA_CHECK(cudaMemcpy(h_ring_m.data(), kv_mixed.swa_layer_ptr(2, il), kv_mixed.swa_layer_bytes, cudaMemcpyDeviceToHost));
    CHECK_TRUE(std::memcmp(h_ring_m.data(), h_swa_pre[2].data(), kv_mixed.swa_layer_bytes) == 0,
               "Slot 2 (NoSwaCommit) SWA ring was unexpectedly modified!");
    std::printf("  SWA ring integrity: Slots 0,1,3 bit-exact committed; Slot 2 (NoSwaCommit) untouched [PASS]\n");
  }

  // =========================================================================
  // TEST 3: Exact Mixed Batch Parity on il=3 (Global NoPE NVFP4-Unit & BF16-Debug)
  // =========================================================================
  std::printf("\n[TEST 3] Mixed Batch Parity — il=3 (Global NoPE NVFP4-Unit)\n");
  {
    const int32_t il = 3;
    const int32_t prefix_lens[4] = {1024, 2500, 2500, 4096};

    for (int32_t s = 0; s < 4; ++s) {
      populate_prefix_kv(kv_ref, il, s, prefix_lens[s], 0x22220000ULL + s * 131ULL,
                         d_qkvg, d_q_ref, 256);
    }
    CUDA_CHECK(cudaMemcpy(kv_ref.global_nvfp4_ptr(4, il), kv_ref.global_nvfp4_ptr(2, il),
                          kv_ref.global_layer_bytes, cudaMemcpyDeviceToDevice));
    for (int32_t s = 0; s < 4; ++s) {
      CUDA_CHECK(cudaMemcpy(kv_mixed.global_nvfp4_ptr(s, il), kv_ref.global_nvfp4_ptr(s, il),
                            kv_ref.global_layer_bytes, cudaMemcpyDeviceToDevice));
    }

    // Unified mixed-batch pass on il=3 (NVFP4-Unit Global NoPE)
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_mixed.data(),
                          h_qkvg_mixed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    build_mixed_batch_desc(desc, plan);
    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, il, desc, nullptr);
    launch_mixed_attention_gated(
        d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
        kv_mixed, mixed_ws, il, desc, /*commit_swa_after=*/false);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out_mixed(static_cast<size_t>(M_total) * kQDim);
    CUDA_CHECK(cudaMemcpy(h_out_mixed.data(), d_out_mixed,
                          h_out_mixed.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Copy post-kvstore NVFP4 Global KV to host for exact FP32 CPU reference
    const size_t n_gblks = kv_mixed.global_layer_bytes / sizeof(NVFP4Block16KV);
    std::vector<NVFP4Block16KV> h_glob_nv[4];
    for (int32_t s = 0; s < 4; ++s) {
      h_glob_nv[s].resize(n_gblks);
      CUDA_CHECK(cudaMemcpy(h_glob_nv[s].data(), kv_mixed.global_nvfp4_ptr(s, il),
                            kv_mixed.global_layer_bytes, cudaMemcpyDeviceToHost));
    }

    // Independent glimmer_attn reference for Slots 0, 1, 3 + linear branch of Slot 2
    std::vector<__nv_bfloat16> h_out_ref[4];
    for (int32_t s : {0, 1, 3}) {
      const int32_t ql = plan.seqs[s].q_len;
      const int32_t p0 = plan.seqs[s].seq_pos0;
      CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_seq[s].data(),
                            h_qkvg_seq[s].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q_ref, kv_ref, il, s, nullptr, p0, ql, nullptr);
      launch_glimmer_attention_gated(
          d_q_ref, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
          kv_ref, ref_ws, il, s, nullptr, p0, ql, nullptr, false);
      CUDA_CHECK(cudaDeviceSynchronize());
      h_out_ref[s].resize(static_cast<size_t>(ql) * kQDim);
      CUDA_CHECK(cudaMemcpy(h_out_ref[s].data(), d_out_ref,
                            h_out_ref[s].size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

      // Verify NVFP4 KV store is 100% BIT-EXACT vs glimmer_attn!
      std::vector<NVFP4Block16KV> h_glob_ref(n_gblks);
      CUDA_CHECK(cudaMemcpy(h_glob_ref.data(), kv_ref.global_nvfp4_ptr(s, il),
                            kv_ref.global_layer_bytes, cudaMemcpyDeviceToHost));
      CHECK_TRUE(std::memcmp(h_glob_nv[s].data(), h_glob_ref.data(), kv_mixed.global_layer_bytes) == 0,
                 "Global NVFP4 KV store not bit-exact vs glimmer_attn!");
    }

    // Slot 2 linear branch 0->4->5->9->13->15 via standalone glimmer_attn
    const int32_t branch_nodes[6] = {0, 4, 5, 9, 13, 15};
    std::vector<__nv_bfloat16> h_qkvg_branch(6 * kQkvGateDim);
    for (int i = 0; i < 6; ++i) {
      std::memcpy(h_qkvg_branch.data() + i * kQkvGateDim,
                  h_qkvg_seq[2].data() + branch_nodes[i] * kQkvGateDim,
                  kQkvGateDim * sizeof(__nv_bfloat16));
    }
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_branch.data(),
                          h_qkvg_branch.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q_ref, kv_ref, il, /*slot=*/4, nullptr, 2500, 6, nullptr);
    launch_glimmer_attention_gated(
        d_q_ref, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
        kv_ref, ref_ws, il, /*slot=*/4, nullptr, 2500, 6, nullptr, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_branch_ref(6 * kQDim);
    CUDA_CHECK(cudaMemcpy(h_branch_ref.data(), d_out_ref,
                          h_branch_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    for (int32_t s = 0; s < 4; ++s) {
      const int32_t ql = plan.seqs[s].q_len;
      const int32_t qo = desc.host_seq_q_offset[s];
      const __nv_bfloat16* got_seq = h_out_mixed.data() + static_cast<size_t>(qo) * kQDim;

      std::vector<float> cpu_ref;
      cpu_ref_attention_seq(
          h_qkvg_seq[s], plan.seqs[s].seq_pos0, ql, /*is_global=*/true, /*is_nvfp4=*/true,
          (s == 2), (s == 2 ? okc_mask : nullptr), (s == 2 ? okc_depth : nullptr),
          nullptr, &h_glob_nv[s], nullptr, cpu_ref);

      ErrStats e_cpu = compare_bf16_vs_f32(got_seq, cpu_ref.data(), static_cast<size_t>(ql) * kQDim);
      double worst_tok_err = 0.0, worst_tok_cos = 1.0;
      for (int32_t t = 0; t < ql; ++t) {
        ErrStats et = compare_bf16_vs_f32(got_seq + t * kQDim, cpu_ref.data() + t * kQDim, kQDim);
        worst_tok_err = std::max(worst_tok_err, et.max_abs);
        worst_tok_cos = std::min(worst_tok_cos, et.cos_sim);
      }

      if (s != 2) {
        ErrStats e_gpu = compare_bf16_vs_bf16(got_seq, h_out_ref[s].data(), static_cast<size_t>(ql) * kQDim);
        std::printf("  Slot %d (q_len=%3d, pos0=%4d): vs_CPU max=%.2e cos=%.7f (worst_tok cos=%.7f) | vs_glimmer_attn max=%.2e cos=%.7f [PASS]\n",
                    s, ql, plan.seqs[s].seq_pos0, e_cpu.max_abs, e_cpu.cos_sim, worst_tok_cos,
                    e_gpu.max_abs, e_gpu.cos_sim);
        CHECK_TRUE(e_gpu.max_abs < 2e-3 && e_gpu.cos_sim > 0.9999, "Global NVFP4 mixed vs glimmer_attn parity failed");
      } else {
        double br_max = 0.0, br_min_cos = 1.0;
        for (int i = 0; i < 6; ++i) {
          ErrStats eb = compare_bf16_vs_bf16(
              got_seq + branch_nodes[i] * kQDim, h_branch_ref.data() + i * kQDim, kQDim);
          br_max = std::max(br_max, eb.max_abs);
          br_min_cos = std::min(br_min_cos, eb.cos_sim);
        }
        std::printf("  Slot %d (TREE-16,   pos0=%4d): vs_CPU max=%.2e cos=%.7f (worst_tok cos=%.7f) | branch6 vs_glimmer_attn max=%.2e cos=%.7f [PASS]\n",
                    s, plan.seqs[s].seq_pos0, e_cpu.max_abs, e_cpu.cos_sim, worst_tok_cos,
                    br_max, br_min_cos);
        CHECK_TRUE(br_max < 2e-3 && br_min_cos > 0.9999, "Global NVFP4 tree branch vs glimmer_attn parity failed");
      }
      CHECK_TRUE(worst_tok_err < 2e-3 && worst_tok_cos > 0.9999, "Global NVFP4 mixed vs CPU parity failed");
    }

    // Also verify GlobalKVMode::BF16_DEBUG parity on il=3
    for (int32_t s = 0; s < 4; ++s) {
      populate_prefix_kv(kv_bf16, il, s, prefix_lens[s], 0x33330000ULL + s * 73ULL,
                         d_qkvg, d_q_ref, 256);
    }
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_mixed.data(),
                          h_qkvg_mixed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_bf16, il, desc, nullptr);
    launch_mixed_attention_gated(
        d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
        kv_bf16, mixed_ws, il, desc, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out_mixed.data(), d_out_mixed,
                          h_out_mixed.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    const size_t n_bf_blks = kv_bf16.global_layer_bytes / sizeof(BF16Block16KV);
    double bf16_max_err = 0.0, bf16_min_cos = 1.0;
    for (int32_t s = 0; s < 4; ++s) {
      std::vector<BF16Block16KV> h_gbf(n_bf_blks);
      CUDA_CHECK(cudaMemcpy(h_gbf.data(), kv_bf16.global_bf16_ptr(s, il),
                            kv_bf16.global_layer_bytes, cudaMemcpyDeviceToHost));
      std::vector<float> cpu_ref;
      cpu_ref_attention_seq(
          h_qkvg_seq[s], plan.seqs[s].seq_pos0, plan.seqs[s].q_len, true, false,
          (s == 2), (s == 2 ? okc_mask : nullptr), (s == 2 ? okc_depth : nullptr),
          nullptr, nullptr, &h_gbf, cpu_ref);
      const __nv_bfloat16* got_seq =
          h_out_mixed.data() + static_cast<size_t>(desc.host_seq_q_offset[s]) * kQDim;
      ErrStats e = compare_bf16_vs_f32(got_seq, cpu_ref.data(), static_cast<size_t>(plan.seqs[s].q_len) * kQDim);
      bf16_max_err = std::max(bf16_max_err, e.max_abs);
      bf16_min_cos = std::min(bf16_min_cos, e.cos_sim);
    }
    std::printf("  Global BF16-debug (il=3, all 4 slots): max=%.2e cos=%.7f [PASS]\n",
                bf16_max_err, bf16_min_cos);
    CHECK_TRUE(bf16_max_err < 2e-3 && bf16_min_cos > 0.9999, "Global BF16-debug parity failed");
  }

  // =========================================================================
  // TEST 4: Ragged DFlash-2 Tap Gather ([1, 13, 25, 37, 49], BF16 & FP32)
  // =========================================================================
  std::printf("\n[TEST 4] Ragged DFlash-2 Tap Gather ([1, 13, 25, 37, 49])\n");
  {
    CUDA_CHECK(cudaMemset(d_taps_bf16, 0, sz_tbf));
    CUDA_CHECK(cudaMemset(d_taps_f32,  0, sz_tf32));

    std::vector<__nv_bfloat16> h_layer_in[5];
    const int32_t tap_layers[5] = {1, 13, 25, 37, 49};
    for (int32_t il = 0; il < kNumLayers; ++il) {
      const int32_t ts = dflash_tap_slot(il);
      if (ts >= 0) {
        h_layer_in[ts].resize(static_cast<size_t>(M_total) * kHidden);
        for (size_t i = 0; i < h_layer_in[ts].size(); ++i) {
          h_layer_in[ts][i] = host_f32_to_bf16(det_rand_f32(0x7A900000ULL + ts * 997ULL, i, 2.0f));
        }
        CUDA_CHECK(cudaMemcpy(d_h_in, h_layer_in[ts].data(),
                              h_layer_in[ts].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      }
      // Call on every layer 0..51; non-tap layers MUST cleanly no-op!
      launch_mixed_capture_taps(d_h_in, d_taps_bf16, il, desc);
      launch_mixed_capture_taps(d_h_in, d_taps_f32,  il, desc);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const int32_t n_taps = desc.host_tap_total;  // 49
    std::vector<__nv_bfloat16> h_got_bf16(static_cast<size_t>(n_taps) * kNumDflashTaps * kHidden);
    std::vector<float>         h_got_f32(static_cast<size_t>(n_taps) * kNumDflashTaps * kHidden);
    CUDA_CHECK(cudaMemcpy(h_got_bf16.data(), d_taps_bf16, h_got_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got_f32.data(),  d_taps_f32,  h_got_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int32_t r = 0;
    for (int32_t s = 0; s < 4; ++s) {
      const int32_t ts_start = plan.seqs[s].tap_start;
      const int32_t tc = desc.host_seq_tap_count[s];
      CHECK_TRUE(desc.host_seq_tap_offset[s] == r, "tap_offset mismatch");
      for (int32_t j = 0; j < tc; ++j) {
        const int32_t src_tok = desc.host_seq_q_offset[s] + ts_start + j;
        for (int32_t tap = 0; tap < 5; ++tap) {
          const __nv_bfloat16* exp_row = h_layer_in[tap].data() + static_cast<size_t>(src_tok) * kHidden;
          const __nv_bfloat16* got_b   = h_got_bf16.data() + (static_cast<size_t>(r) * 5 + tap) * kHidden;
          const float*         got_f   = h_got_f32.data()  + (static_cast<size_t>(r) * 5 + tap) * kHidden;
          CHECK_TRUE(std::memcmp(exp_row, got_b, kHidden * sizeof(__nv_bfloat16)) == 0,
                     "BF16 tap gather mismatch!");
          for (int32_t c = 0; c < kHidden; ++c) {
            CHECK_TRUE(got_f[c] == host_bf16_to_f32(exp_row[c]), "FP32 tap gather mismatch!");
          }
        }
        ++r;
      }
    }
    std::printf("  Verified %d tap rows x 5 layers (%d,%d,%d,%d,%d) x %d hidden (BF16 & FP32 bit-exact!) [PASS]\n",
                n_taps, tap_layers[0], tap_layers[1], tap_layers[2], tap_layers[3], tap_layers[4], kHidden);
  }

  // =========================================================================
  // TEST 5: 100% CUDA Graph Capture & Dynamic Replay Safety
  // =========================================================================
  std::printf("\n[TEST 5] CUDA Graph Capture & Dynamic Replay Safety\n");
  {
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&cap_stream));

    // Re-seed clean prefixes on il=0 and il=3
    const int32_t prefix_lens[4] = {1024, 2500, 2500, 4096};
    for (int32_t s = 0; s < 4; ++s) {
      populate_prefix_kv(kv_mixed, 0, s, prefix_lens[s], 0x44440000ULL + s * 41ULL, d_qkvg, d_q_ref, 256);
      populate_prefix_kv(kv_mixed, 3, s, prefix_lens[s], 0x55550000ULL + s * 59ULL, d_qkvg, d_q_ref, 256);
    }
    // Keep clean copies for comparing eager vs graph replay
    for (int32_t s = 0; s < 4; ++s) {
      CUDA_CHECK(cudaMemcpy(kv_ref.swa_layer_ptr(s, 0), kv_mixed.swa_layer_ptr(s, 0),
                            kv_mixed.swa_layer_bytes, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(kv_ref.global_nvfp4_ptr(s, 3), kv_mixed.global_nvfp4_ptr(s, 3),
                            kv_mixed.global_layer_bytes, cudaMemcpyDeviceToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg_mixed.data(),
                          h_qkvg_mixed.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Eager reference on kv_ref (both il=0 and il=3)
    build_mixed_batch_desc(desc, plan);
    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_ref, kv_ref, 0, desc, mixed_ws.d_swa_stage);
    launch_mixed_attention_gated(d_q_ref, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
                                 kv_ref, mixed_ws, 0, desc, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_eager_swa(static_cast<size_t>(M_total) * kQDim);
    CUDA_CHECK(cudaMemcpy(h_eager_swa.data(), d_out_ref, h_eager_swa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_ref, kv_ref, 3, desc, nullptr);
    launch_mixed_attention_gated(d_q_ref, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
                                 kv_ref, mixed_ws, 3, desc, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_eager_glb(static_cast<size_t>(M_total) * kQDim);
    CUDA_CHECK(cudaMemcpy(h_eager_glb.data(), d_out_ref, h_eager_glb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Capture full pipeline (build_desc + il=0 + il=3 + capture_taps) with graph_safe=true!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    launch_build_mixed_batch_desc(desc, cap_stream);
    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, 0, desc, mixed_ws.d_swa_stage, true, cap_stream);
    launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                 kv_mixed, mixed_ws, 0, desc, false, kAttnScale, true, cap_stream);
    launch_mixed_capture_taps(d_h_in, d_taps_bf16, 1, desc, kHidden, true, cap_stream);
    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, 3, desc, nullptr, true, cap_stream);
    launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
                                 kv_mixed, mixed_ws, 3, desc, false, kAttnScale, true, cap_stream);
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Upload plan to desc.d_plan and launch graph!
    CUDA_CHECK(cudaMemcpyAsync(desc.d_plan, &plan, sizeof(plan), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    std::vector<__nv_bfloat16> h_graph_swa(static_cast<size_t>(M_total) * kQDim);
    std::vector<__nv_bfloat16> h_graph_glb(static_cast<size_t>(M_total) * kQDim);
    CUDA_CHECK(cudaMemcpy(h_graph_swa.data(), d_out_mixed, h_graph_swa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_graph_glb.data(), d_out_ref,   h_graph_glb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    ErrStats gs = compare_bf16_vs_bf16(h_graph_swa.data(), h_eager_swa.data(), h_graph_swa.size());
    ErrStats gg = compare_bf16_vs_bf16(h_graph_glb.data(), h_eager_glb.data(), h_graph_glb.size());
    std::printf("  Graph replay vs Eager: SWA max=%.2e cos=%.7f | Global NVFP4 max=%.2e cos=%.7f [PASS]\n",
                gs.max_abs, gs.cos_sim, gg.max_abs, gg.cos_sim);
    CHECK_TRUE(gs.max_abs == 0.0 && gg.max_abs == 0.0, "CUDA Graph replay differed from eager!");

    // Dynamic mutation replay: switch to a different batch shape (2 slots only: 32-tok + 1-tok) WITHOUT re-capturing!
    GlimmerMixedBatchPlan plan2{};
    plan2.num_seqs = 2;
    plan2.seqs[0] = make_verify_linear_seq(1, 2500, 16, false, true);
    plan2.seqs[1] = make_decode_seq(3, 4096, true);
    CUDA_CHECK(cudaMemcpyAsync(desc.d_plan, &plan2, sizeof(plan2), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    int32_t m_dyn = 0;
    CUDA_CHECK(cudaMemcpy(&m_dyn, desc.d_M_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(m_dyn == 17, "Dynamic CUDA Graph replay M_total mismatch!");
    std::printf("  Dynamic shape mutation replay (289 -> 17 tokens, 0 re-capture): M_total=%d [PASS]\n", m_dyn);

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));
  }

  // =========================================================================
  // TEST 6: Latency Benchmark — Unified Mixed Batch vs Sequential Launches
  // =========================================================================
  std::printf("\n[TEST 6] Latency Benchmark — Unified Mixed Batch vs Separate Sequential Launches\n");
  constexpr int kWarmup = 30;
  constexpr int kBench  = 200;

  auto bench_scenario = [&](const char* label, const GlimmerMixedBatchPlan& bp, int32_t il) {
    // Ensure prefixes exist for all active slots
    for (int32_t s = 0; s < bp.num_seqs; ++s) {
      if (bp.seqs[s].slot_id >= 4) {
        populate_prefix_kv(kv_mixed, il, bp.seqs[s].slot_id, bp.seqs[s].seq_pos0,
                           0x99990000ULL + s * 17ULL, d_qkvg, d_q_ref, 256);
        if (!is_global_layer(il)) {
          CUDA_CHECK(cudaMemcpy(kv_ref.swa_layer_ptr(bp.seqs[s].slot_id, il),
                                kv_mixed.swa_layer_ptr(bp.seqs[s].slot_id, il),
                                kv_mixed.swa_layer_bytes, cudaMemcpyDeviceToDevice));
        } else {
          CUDA_CHECK(cudaMemcpy(kv_ref.global_nvfp4_ptr(bp.seqs[s].slot_id, il),
                                kv_mixed.global_nvfp4_ptr(bp.seqs[s].slot_id, il),
                                kv_mixed.global_layer_bytes, cudaMemcpyDeviceToDevice));
        }
      }
    }

    // 1. Unified Mixed Batch (auto split-K)
    build_mixed_batch_desc(desc, bp);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < kWarmup; ++i) {
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, il, desc, mixed_ws.d_swa_stage);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                   kv_mixed, mixed_ws, il, desc, /*commit_swa_after=*/!is_global_layer(il));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kBench; ++i) {
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, il, desc, mixed_ws.d_swa_stage);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                   kv_mixed, mixed_ws, il, desc, /*commit_swa_after=*/!is_global_layer(il));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    const float mixed_us = (measure_ms(ev0, ev1) * 1000.0f) / kBench;

    // 2. Unified Mixed Batch (force_n_splits=1 single-pass direct-write!)
    GlimmerMixedBatchPlan bp1 = bp;
    bp1.force_n_splits = 1;
    build_mixed_batch_desc(desc, bp1);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < kWarmup; ++i) {
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, il, desc, mixed_ws.d_swa_stage);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                   kv_mixed, mixed_ws, il, desc, /*commit_swa_after=*/!is_global_layer(il));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kBench; ++i) {
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, il, desc, mixed_ws.d_swa_stage);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                   kv_mixed, mixed_ws, il, desc, /*commit_swa_after=*/!is_global_layer(il));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    const float mixed1_us = (measure_ms(ev0, ev1) * 1000.0f) / kBench;

    // 3. Separate sequential glimmer_attn launches (1 per slot)
    for (int i = 0; i < kWarmup; ++i) {
      int32_t qoff = 0;
      for (int32_t s = 0; s < bp.num_seqs; ++s) {
        const int32_t ql = bp.seqs[s].q_len;
        const int32_t p0 = bp.seqs[s].seq_pos0;
        const __nv_bfloat16* qs = d_qkvg + static_cast<size_t>(qoff) * kQkvGateDim;
        __nv_bfloat16* qo_buf = d_q_ref + static_cast<size_t>(qoff) * kQDim;
        __nv_bfloat16* oo_buf = d_out_ref + static_cast<size_t>(qoff) * kQDim;
        launch_fused_qknorm_rope_kvstore_packed(
            qs, qo_buf, kv_ref, il, bp.seqs[s].slot_id, nullptr, p0, ql,
            !is_global_layer(il) ? ref_ws.d_swa_stage : nullptr);
        launch_glimmer_attention_gated(
            qo_buf, qs + kQDim + 2 * kKvDim, kQkvGateDim, oo_buf,
            kv_ref, ref_ws, il, bp.seqs[s].slot_id, nullptr, p0, ql,
            !is_global_layer(il) ? ref_ws.d_swa_stage : nullptr, !is_global_layer(il));
        qoff += ql;
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kBench; ++i) {
      int32_t qoff = 0;
      for (int32_t s = 0; s < bp.num_seqs; ++s) {
        const int32_t ql = bp.seqs[s].q_len;
        const int32_t p0 = bp.seqs[s].seq_pos0;
        const __nv_bfloat16* qs = d_qkvg + static_cast<size_t>(qoff) * kQkvGateDim;
        __nv_bfloat16* qo_buf = d_q_ref + static_cast<size_t>(qoff) * kQDim;
        __nv_bfloat16* oo_buf = d_out_ref + static_cast<size_t>(qoff) * kQDim;
        launch_fused_qknorm_rope_kvstore_packed(
            qs, qo_buf, kv_ref, il, bp.seqs[s].slot_id, nullptr, p0, ql,
            !is_global_layer(il) ? ref_ws.d_swa_stage : nullptr);
        launch_glimmer_attention_gated(
            qo_buf, qs + kQDim + 2 * kKvDim, kQkvGateDim, oo_buf,
            kv_ref, ref_ws, il, bp.seqs[s].slot_id, nullptr, p0, ql,
            !is_global_layer(il) ? ref_ws.d_swa_stage : nullptr, !is_global_layer(il));
        qoff += ql;
      }
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    const float seq_us = (measure_ms(ev0, ev1) * 1000.0f) / kBench;

    std::printf("  %-36s (il=%d %s): mixed_auto=%6.1f us | mixed_1pass=%6.1f us | seq=%6.1f us | speedup=%.2fx\n",
                label, il, is_global_layer(il) ? "Global-NVFP4" : "SWA-BF16   ",
                mixed_us, mixed1_us, seq_us, seq_us / std::min(mixed_us, mixed1_us));
  };

  bench_scenario("4-slot (256p + 16v + 16t + 1d)", plan, 0);
  bench_scenario("4-slot (256p + 16v + 16t + 1d)", plan, 3);

  // Heavy 8-slot mixed batch: 1x 512-tok prefill + 7x 16-tok verify = 624 tokens!
  GlimmerMixedBatchPlan heavy{};
  heavy.num_seqs = 8;
  heavy.seqs[0] = make_prefill_seq(0, 1024, 512, 496, 16, true);
  for (int32_t s = 1; s < 8; ++s) {
    heavy.seqs[s] = (s % 2 == 1)
                        ? make_verify_linear_seq(s, 2500, 16, true, true)
                        : make_verify_tree_seq(s, 2500, 16, okc_mask, okc_depth, false, true);
  }
  bench_scenario("8-slot (512p + 7x16v/t = 624 tok)", heavy, 0);
  bench_scenario("8-slot (512p + 7x16v/t = 624 tok)", heavy, 3);

  // =========================================================================
  // TEST 7: Blackwell Native Tree-32 & Tree-64 (uint64_t Masks) + Direct
  //         `swa_stage_override` Zero-Copy + 0.00e+00 CUDA Graph Drift!
  // =========================================================================
  std::printf("\n[TEST 7] Blackwell Native Tree-32 & Tree-64 (uint64_t Masks) + Zero-Copy SWA Stage + Graph Drift\n");
  {
    BF16TokenKV* d_direct_swa_stage = nullptr;
    CUDA_CHECK(cudaMalloc(&d_direct_swa_stage, static_cast<size_t>(64) * sizeof(BF16TokenKV)));
    uint64_t* d_tmask64 = nullptr;
    int32_t*  d_tdep32  = nullptr;
    int32_t*  d_pos0_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmask64, 64 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_tdep32,  64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos0_dev, sizeof(int32_t)));

    // Poison mixed_ws.d_swa_stage to PROVE direct swa_stage_override NEVER reads/writes ws.d_swa_stage!
    std::vector<uint8_t> h_poison(64 * sizeof(BF16TokenKV), 0xA5u);
    std::vector<uint8_t> h_check_poison(64 * sizeof(BF16TokenKV), 0u);
    CUDA_CHECK(cudaMemcpy(mixed_ws.d_swa_stage, h_poison.data(), h_poison.size(), cudaMemcpyHostToDevice));

    cudaStream_t tstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&tstream));

    for (int32_t tree_n : {32, 64}) {
      uint64_t tmask[64] = {};
      int8_t   tdep[64]  = {};
      int32_t  tpar[64]  = {};
      build_test_tree_u64(tree_n, tmask, tdep, tpar);

      // Extract a deep root-to-leaf branch ending at the highest-index node (tree_n - 1)
      // to explicitly verify upper 32-bit mask bits (bit 31 / bit 63) vs standalone glimmer_attn!
      std::vector<int32_t> branch_rev;
      for (int32_t cur = tree_n - 1; cur >= 0; cur = tpar[cur]) branch_rev.push_back(cur);
      std::reverse(branch_rev.begin(), branch_rev.end());
      const int32_t br_len = static_cast<int32_t>(branch_rev.size());

      std::vector<__nv_bfloat16> h_tree_qkvg;
      fill_qkvg(h_tree_qkvg, tree_n, 0x77EE0000ULL + static_cast<uint64_t>(tree_n) * 313ULL);

      const int32_t pos0 = 2500;  // SWA wraparound!
      const int32_t slot = 2;
      const int32_t br_slot = 4;

      // Re-seed clean identical prefixes for SWA (il=0) and Global NVFP4 (il=3) using d_qkvg
      for (int32_t il : {0, 3}) {
        populate_prefix_kv(kv_ref, il, slot, pos0, 0x88000000ULL + il * 1009ULL + tree_n,
                           d_qkvg, d_q_ref, 256);
        if (il == 0) {
          CUDA_CHECK(cudaMemcpy(kv_ref.swa_layer_ptr(br_slot, il), kv_ref.swa_layer_ptr(slot, il),
                                kv_ref.swa_layer_bytes, cudaMemcpyDeviceToDevice));
          CUDA_CHECK(cudaMemcpy(kv_mixed.swa_layer_ptr(slot, il), kv_ref.swa_layer_ptr(slot, il),
                                kv_ref.swa_layer_bytes, cudaMemcpyDeviceToDevice));
        } else {
          CUDA_CHECK(cudaMemcpy(kv_ref.global_nvfp4_ptr(br_slot, il), kv_ref.global_nvfp4_ptr(slot, il),
                                kv_ref.global_layer_bytes, cudaMemcpyDeviceToDevice));
          CUDA_CHECK(cudaMemcpy(kv_mixed.global_nvfp4_ptr(slot, il), kv_ref.global_nvfp4_ptr(slot, il),
                                kv_ref.global_layer_bytes, cudaMemcpyDeviceToDevice));
        }
      }

      std::vector<BF16Block16KV> h_swa_pre_tree(kSwaBlocks);
      CUDA_CHECK(cudaMemcpy(h_swa_pre_tree.data(), kv_mixed.swa_layer_ptr(slot, 0),
                            kv_mixed.swa_layer_bytes, cudaMemcpyDeviceToHost));

      // Upload tree QKVGate + device tree plan inputs
      CUDA_CHECK(cudaMemcpy(d_qkvg, h_tree_qkvg.data(),
                            h_tree_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      int32_t h_tdep32[64] = {};
      for (int32_t i = 0; i < tree_n; ++i) h_tdep32[i] = static_cast<int32_t>(tdep[i]);
      CUDA_CHECK(cudaMemcpy(d_tmask64, tmask, static_cast<size_t>(tree_n) * sizeof(uint64_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_tdep32,  h_tdep32, static_cast<size_t>(tree_n) * sizeof(int32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_pos0_dev, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice));

      // (a) Eager Tree-N with direct `swa_stage_override` on il=0 (SWA) and il=3 (Global NVFP4)
      GlimmerMixedBatchPlan tplan{};
      tplan.num_seqs       = 1;
      tplan.force_n_splits = 0;
      tplan.seqs[0] = make_verify_tree_seq(slot, pos0, tree_n, tmask, tdep,
                                           /*commit_swa=*/false, /*capture_tap=*/true);
      build_mixed_batch_desc(desc, tplan);

      // Re-poison mixed_ws.d_swa_stage right before SWA run
      CUDA_CHECK(cudaMemcpy(mixed_ws.d_swa_stage, h_poison.data(), h_poison.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_direct_swa_stage, 0, static_cast<size_t>(tree_n) * sizeof(BF16TokenKV)));

      launch_mixed_qknorm_rope_kvstore_packed(
          d_qkvg, d_q_mixed, kv_mixed, 0, desc, d_direct_swa_stage, /*graph_safe=*/false);
      launch_mixed_attention_gated(
          d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
          kv_mixed, mixed_ws, 0, desc, /*commit_swa_after=*/false,
          kAttnScale, /*graph_safe=*/false, nullptr, /*swa_stage_override=*/d_direct_swa_stage);
      CUDA_CHECK(cudaDeviceSynchronize());

      // Verify mixed_ws.d_swa_stage is 100% UNTOUCHED (proves zero-copy direct staging!)
      CUDA_CHECK(cudaMemcpy(h_check_poison.data(), mixed_ws.d_swa_stage, h_poison.size(), cudaMemcpyDeviceToHost));
      CHECK_TRUE(std::memcmp(h_check_poison.data(), h_poison.data(), h_poison.size()) == 0,
                 "ws.d_swa_stage was touched despite swa_stage_override!");
      // Verify SWA ring was NOT modified (NoSwaCommit)
      std::vector<BF16Block16KV> h_swa_post_tree(kSwaBlocks);
      CUDA_CHECK(cudaMemcpy(h_swa_post_tree.data(), kv_mixed.swa_layer_ptr(slot, 0),
                            kv_mixed.swa_layer_bytes, cudaMemcpyDeviceToHost));
      CHECK_TRUE(std::memcmp(h_swa_post_tree.data(), h_swa_pre_tree.data(), kv_mixed.swa_layer_bytes) == 0,
                 "Tree-N NoSwaCommit modified SWA ring!");

      std::vector<__nv_bfloat16> h_eager_swa(static_cast<size_t>(tree_n) * kQDim);
      std::vector<uint8_t> h_stage_eager(static_cast<size_t>(tree_n) * sizeof(BF16TokenKV));
      CUDA_CHECK(cudaMemcpy(h_eager_swa.data(), d_out_mixed, h_eager_swa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_stage_eager.data(), d_direct_swa_stage, h_stage_eager.size(), cudaMemcpyDeviceToHost));

      // Global NVFP4 il=3 eager
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, 3, desc, nullptr, false);
      launch_mixed_attention_gated(
          d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
          kv_mixed, mixed_ws, 3, desc, false, kAttnScale, false, nullptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> h_eager_glb(static_cast<size_t>(tree_n) * kQDim);
      CUDA_CHECK(cudaMemcpy(h_eager_glb.data(), d_out_mixed, h_eager_glb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

      const size_t n_gblks = kv_mixed.global_layer_bytes / sizeof(NVFP4Block16KV);
      std::vector<NVFP4Block16KV> h_glob_nv(n_gblks);
      CUDA_CHECK(cudaMemcpy(h_glob_nv.data(), kv_mixed.global_nvfp4_ptr(slot, 3),
                            kv_mixed.global_layer_bytes, cudaMemcpyDeviceToHost));

      // Dense CPU FP32 reference for ALL tree_n nodes (SWA + Global NVFP4)
      std::vector<float> cpu_swa, cpu_glb;
      cpu_ref_attention_seq_u64(h_tree_qkvg, pos0, tree_n, false, false, true, tmask, tdep,
                                &h_swa_pre_tree, nullptr, nullptr, cpu_swa);
      cpu_ref_attention_seq_u64(h_tree_qkvg, pos0, tree_n, true, true, true, tmask, tdep,
                                nullptr, &h_glob_nv, nullptr, cpu_glb);

      ErrStats e_swa = compare_bf16_vs_f32(h_eager_swa.data(), cpu_swa.data(), static_cast<size_t>(tree_n) * kQDim);
      ErrStats e_glb = compare_bf16_vs_f32(h_eager_glb.data(), cpu_glb.data(), static_cast<size_t>(tree_n) * kQDim);
      CHECK_TRUE(e_swa.max_abs < 2e-3 && e_swa.cos_sim > 0.9999, "Tree-N SWA vs CPU parity failed!");
      CHECK_TRUE(e_glb.max_abs < 2e-3 && e_glb.cos_sim > 0.9999, "Tree-N Global NVFP4 vs CPU parity failed!");

      // Cross-check deepest root-to-leaf branch (including node tree_n - 1!) vs standalone glimmer_attn
      std::vector<__nv_bfloat16> h_br_qkvg(static_cast<size_t>(br_len) * kQkvGateDim);
      for (int32_t i = 0; i < br_len; ++i) {
        std::memcpy(h_br_qkvg.data() + static_cast<size_t>(i) * kQkvGateDim,
                    h_tree_qkvg.data() + static_cast<size_t>(branch_rev[i]) * kQkvGateDim,
                    kQkvGateDim * sizeof(__nv_bfloat16));
      }
      CUDA_CHECK(cudaMemcpy(d_qkvg, h_br_qkvg.data(), h_br_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q_ref, kv_ref, 0, br_slot, nullptr, pos0, br_len, ref_ws.d_swa_stage);
      launch_glimmer_attention_gated(d_q_ref, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
                                     kv_ref, ref_ws, 0, br_slot, nullptr, pos0, br_len, ref_ws.d_swa_stage, false);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> h_br_swa(static_cast<size_t>(br_len) * kQDim);
      CUDA_CHECK(cudaMemcpy(h_br_swa.data(), d_out_ref, h_br_swa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      double br_max_err = 0.0, br_min_cos = 1.0;
      for (int32_t i = 0; i < br_len; ++i) {
        ErrStats eb = compare_bf16_vs_bf16(
            h_eager_swa.data() + static_cast<size_t>(branch_rev[i]) * kQDim,
            h_br_swa.data() + static_cast<size_t>(i) * kQDim, kQDim);
        br_max_err = std::max(br_max_err, eb.max_abs);
        br_min_cos = std::min(br_min_cos, eb.cos_sim);
      }
      CHECK_TRUE(br_max_err < 2e-3 && br_min_cos > 0.9999, "Tree-N branch vs glimmer_attn failed!");

      // (b) CUDA Graph capture with PDL `launch_fill_single_tree_plan` + direct `swa_stage_override` -> 0.00e+00 drift!
      CUDA_CHECK(cudaMemcpy(d_qkvg, h_tree_qkvg.data(), h_tree_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_direct_swa_stage, 0, static_cast<size_t>(tree_n) * sizeof(BF16TokenKV)));
      CUDA_CHECK(cudaMemset(d_out_mixed, 0, static_cast<size_t>(tree_n) * kQDim * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMemset(d_out_ref,   0, static_cast<size_t>(tree_n) * kQDim * sizeof(__nv_bfloat16)));

      cudaGraph_t tg = nullptr;
      cudaGraphExec_t tge = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(tstream, cudaStreamCaptureModeGlobal));
      launch_fill_single_tree_plan(desc, slot, d_pos0_dev, pos0, tree_n, d_tmask64, d_tdep32, nullptr,
                                   /*commit_swa=*/false, /*auto_depth=*/false, /*force_splits=*/0, tstream);
      launch_build_mixed_batch_desc(desc, tstream);
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, 0, desc, d_direct_swa_stage, true, tstream);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                   kv_mixed, mixed_ws, 0, desc, false, kAttnScale, true, tstream, d_direct_swa_stage);
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_mixed, 3, desc, nullptr, true, tstream);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
                                   kv_mixed, mixed_ws, 3, desc, false, kAttnScale, true, tstream, nullptr);
      CUDA_CHECK(cudaStreamEndCapture(tstream, &tg));
      CUDA_CHECK(cudaGraphInstantiate(&tge, tg, nullptr, nullptr, 0));

      CUDA_CHECK(cudaGraphLaunch(tge, tstream));
      CUDA_CHECK(cudaStreamSynchronize(tstream));

      std::vector<__nv_bfloat16> h_g_swa(static_cast<size_t>(tree_n) * kQDim);
      std::vector<__nv_bfloat16> h_g_glb(static_cast<size_t>(tree_n) * kQDim);
      std::vector<uint8_t> h_stage_graph(static_cast<size_t>(tree_n) * sizeof(BF16TokenKV));
      CUDA_CHECK(cudaMemcpy(h_g_swa.data(), d_out_mixed, h_g_swa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_g_glb.data(), d_out_ref,   h_g_glb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_stage_graph.data(), d_direct_swa_stage, h_stage_graph.size(), cudaMemcpyDeviceToHost));

      ErrStats d_swa = compare_bf16_vs_bf16(h_g_swa.data(), h_eager_swa.data(), h_g_swa.size());
      ErrStats d_glb = compare_bf16_vs_bf16(h_g_glb.data(), h_eager_glb.data(), h_g_glb.size());
      CHECK_TRUE(d_swa.max_abs == 0.0 && d_glb.max_abs == 0.0, "Tree-N CUDA Graph drift != 0.0!");
      CHECK_TRUE(std::memcmp(h_stage_graph.data(), h_stage_eager.data(), h_stage_eager.size()) == 0,
                 "Tree-N direct swa_stage_override graph vs eager mismatch!");

      std::printf("  Tree-%d (pos0=%d, branch_len=%d->node%d): SWA vs_CPU=%.2e(cos=%.7f) | GlbNVFP4 vs_CPU=%.2e(cos=%.7f) | br_err=%.2e | Graph_drift=(%.2e, %.2e) [PASS]\n",
                  tree_n, pos0, br_len, tree_n - 1, e_swa.max_abs, e_swa.cos_sim,
                  e_glb.max_abs, e_glb.cos_sim, br_max_err, d_swa.max_abs, d_glb.max_abs);

      CUDA_CHECK(cudaGraphExecDestroy(tge));
      CUDA_CHECK(cudaGraphDestroy(tg));
    }

    CUDA_CHECK(cudaStreamDestroy(tstream));
    CUDA_CHECK(cudaFree(d_direct_swa_stage));
    CUDA_CHECK(cudaFree(d_tmask64));
    CUDA_CHECK(cudaFree(d_tdep32));
    CUDA_CHECK(cudaFree(d_pos0_dev));
  }

  // =========================================================================
  // TEST 8: Packed Ragged Multi-Slot Verify: B=8 (M_tot=128), B=16 (M_tot=256),
  //         B=32 (M_tot=512) & B=8 Tree-64 (M_tot=512) + 0.00e+00 Graph Drift!
  // =========================================================================
  std::printf("\n[TEST 8] Packed Ragged Multi-Slot Verify (B=8/16/32, M_tot=128/256/512) + 0.0 Graph Drift\n");
  {
    GlimmerKVConfig rcfg{};
    rcfg.max_slots         = 32;
    rcfg.max_global_ctx    = 512;
    rcfg.global_mode       = GlobalKVMode::NVFP4_UNIT;
    rcfg.use_vmm           = false;
    rcfg.num_swa_layers    = 1;
    rcfg.num_global_layers = 1;
    GlimmerHybridKVCache kv_rag;
    CHECK_TRUE(kv_rag.init(rcfg), "kv_rag.init(32 slots) failed");

    BF16TokenKV* d_rag_swa_stage = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rag_swa_stage, static_cast<size_t>(512) * sizeof(BF16TokenKV)));

    // Seed all 32 slots with distinct prefixes (64..288 tokens) on both il=0 and il=3
    int32_t rag_pos0[32];
    std::vector<std::vector<BF16Block16KV>> h_rag_swa_pre(32);
    for (int32_t s = 0; s < 32; ++s) {
      rag_pos0[s] = 64 + ((s * 23) % 224);  // 64..287 -> pos0 + 64 <= 351 < 512!
      populate_prefix_kv(kv_rag, 0, s, rag_pos0[s], 0x5A000000ULL + s * 43ULL, d_qkvg, d_q_ref, 256);
      populate_prefix_kv(kv_rag, 3, s, rag_pos0[s], 0x6B000000ULL + s * 61ULL, d_qkvg, d_q_ref, 256);
      h_rag_swa_pre[s].resize(kSwaBlocks);
      CUDA_CHECK(cudaMemcpy(h_rag_swa_pre[s].data(), kv_rag.swa_layer_ptr(s, 0),
                            kv_rag.swa_layer_bytes, cudaMemcpyDeviceToHost));
    }

    uint64_t tmask16[16] = {}, tmask32[32] = {}, tmask64[64] = {};
    int8_t   tdep16[16]  = {}, tdep32[32]  = {}, tdep64[64]  = {};
    int32_t  tpar16[16]  = {}, tpar32[32]  = {}, tpar64[64]  = {};
    build_test_tree_u64(16, tmask16, tdep16, tpar16);
    build_test_tree_u64(32, tmask32, tdep32, tpar32);
    build_test_tree_u64(64, tmask64, tdep64, tpar64);

    // Capture ONE reusable CUDA Graph for ALL ragged batch shapes (B=8 -> B=16 -> B=32 -> 8xTree-64)!
    cudaStream_t rstream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&rstream));
    cudaGraph_t rg = nullptr;
    cudaGraphExec_t rge = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(rstream, cudaStreamCaptureModeGlobal));
    launch_build_mixed_batch_desc(desc, rstream);
    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_rag, 0, desc, d_rag_swa_stage, true, rstream);
    launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                 kv_rag, mixed_ws, 0, desc, /*commit_swa_after=*/false,
                                 kAttnScale, /*graph_safe=*/true, rstream, d_rag_swa_stage);
    launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_rag, 3, desc, nullptr, true, rstream);
    launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
                                 kv_rag, mixed_ws, 3, desc, /*commit_swa_after=*/false,
                                 kAttnScale, /*graph_safe=*/true, rstream, nullptr);
    CUDA_CHECK(cudaStreamEndCapture(rstream, &rg));
    CUDA_CHECK(cudaGraphInstantiate(&rge, rg, nullptr, nullptr, 0));

    auto run_ragged_case = [&](const char* label, const GlimmerMixedBatchPlan& rplan, int32_t expected_M) {
      std::vector<__nv_bfloat16> h_pack_qkvg(static_cast<size_t>(expected_M) * kQkvGateDim);
      std::vector<std::vector<__nv_bfloat16>> h_seq_qkvg(rplan.num_seqs);
      int32_t qoff = 0;
      for (int32_t s = 0; s < rplan.num_seqs; ++s) {
        fill_qkvg(h_seq_qkvg[s], rplan.seqs[s].q_len,
                  0xD0000000ULL + static_cast<uint64_t>(expected_M) * 997ULL + s * 137ULL);
        std::memcpy(h_pack_qkvg.data() + static_cast<size_t>(qoff) * kQkvGateDim,
                    h_seq_qkvg[s].data(), h_seq_qkvg[s].size() * sizeof(__nv_bfloat16));
        qoff += rplan.seqs[s].q_len;
      }
      CHECK_TRUE(qoff == expected_M, "ragged expected_M mismatch");
      CUDA_CHECK(cudaMemcpy(d_qkvg, h_pack_qkvg.data(), h_pack_qkvg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

      // Eager pass (il=0 with direct swa_stage_override + il=3 Global NVFP4)
      build_mixed_batch_desc(desc, rplan);
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_rag, 0, desc, d_rag_swa_stage, false);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_mixed,
                                   kv_rag, mixed_ws, 0, desc, false, kAttnScale, false, nullptr, d_rag_swa_stage);
      launch_mixed_qknorm_rope_kvstore_packed(d_qkvg, d_q_mixed, kv_rag, 3, desc, nullptr, false);
      launch_mixed_attention_gated(d_q_mixed, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim, d_out_ref,
                                   kv_rag, mixed_ws, 3, desc, false, kAttnScale, false, nullptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<__nv_bfloat16> h_e_swa(static_cast<size_t>(expected_M) * kQDim);
      std::vector<__nv_bfloat16> h_e_glb(static_cast<size_t>(expected_M) * kQDim);
      CUDA_CHECK(cudaMemcpy(h_e_swa.data(), d_out_mixed, h_e_swa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_e_glb.data(), d_out_ref,   h_e_glb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

      // CUDA Graph replay pass (SAME captured graph, ZERO recapture!)
      CUDA_CHECK(cudaMemset(d_out_mixed, 0, h_e_swa.size() * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMemset(d_out_ref,   0, h_e_glb.size() * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMemcpyAsync(desc.d_plan, &rplan, sizeof(rplan), cudaMemcpyHostToDevice, rstream));
      CUDA_CHECK(cudaGraphLaunch(rge, rstream));
      CUDA_CHECK(cudaStreamSynchronize(rstream));

      std::vector<__nv_bfloat16> h_g_swa(static_cast<size_t>(expected_M) * kQDim);
      std::vector<__nv_bfloat16> h_g_glb(static_cast<size_t>(expected_M) * kQDim);
      CUDA_CHECK(cudaMemcpy(h_g_swa.data(), d_out_mixed, h_g_swa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_g_glb.data(), d_out_ref,   h_g_glb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

      ErrStats drift_swa = compare_bf16_vs_bf16(h_g_swa.data(), h_e_swa.data(), h_g_swa.size());
      ErrStats drift_glb = compare_bf16_vs_bf16(h_g_glb.data(), h_e_glb.data(), h_g_glb.size());
      CHECK_TRUE(drift_swa.max_abs == 0.0 && drift_glb.max_abs == 0.0,
                 "Ragged multi-slot CUDA Graph drift != 0.0!");

      // Verify dense FP32 CPU attention parity across EVERY slot & EVERY token!
      const size_t n_gblks = kv_rag.global_layer_bytes / sizeof(NVFP4Block16KV);
      std::vector<NVFP4Block16KV> h_gnv(n_gblks);
      double worst_swa_err = 0.0, worst_swa_rms = 0.0, worst_swa_cos = 1.0;
      double worst_glb_err = 0.0, worst_glb_rms = 0.0, worst_glb_cos = 1.0;
      int32_t cur_off = 0;
      for (int32_t s = 0; s < rplan.num_seqs; ++s) {
        const auto& seq = rplan.seqs[s];
        const bool is_tm = (seq.flags & kSeqFlagHasTreeMask) != 0;
        CUDA_CHECK(cudaMemcpy(h_gnv.data(), kv_rag.global_nvfp4_ptr(seq.slot_id, 3),
                              kv_rag.global_layer_bytes, cudaMemcpyDeviceToHost));
        std::vector<float> ref_swa, ref_glb;
        cpu_ref_attention_seq_u64(
            h_seq_qkvg[s], seq.seq_pos0, seq.q_len, false, false, is_tm,
            is_tm ? seq.tree_mask : nullptr, is_tm ? seq.tree_depth : nullptr,
            &h_rag_swa_pre[seq.slot_id], nullptr, nullptr, ref_swa);
        cpu_ref_attention_seq_u64(
            h_seq_qkvg[s], seq.seq_pos0, seq.q_len, true, true, is_tm,
            is_tm ? seq.tree_mask : nullptr, is_tm ? seq.tree_depth : nullptr,
            nullptr, &h_gnv, nullptr, ref_glb);
        ErrStats es = compare_bf16_vs_f32(
            h_e_swa.data() + static_cast<size_t>(cur_off) * kQDim,
            ref_swa.data(), static_cast<size_t>(seq.q_len) * kQDim);
        ErrStats eg = compare_bf16_vs_f32(
            h_e_glb.data() + static_cast<size_t>(cur_off) * kQDim,
            ref_glb.data(), static_cast<size_t>(seq.q_len) * kQDim);
        worst_swa_err = std::max(worst_swa_err, es.max_abs);
        worst_swa_rms = std::max(worst_swa_rms, es.rms);
        worst_swa_cos = std::min(worst_swa_cos, es.cos_sim);
        worst_glb_err = std::max(worst_glb_err, eg.max_abs);
        worst_glb_rms = std::max(worst_glb_rms, eg.rms);
        worst_glb_cos = std::min(worst_glb_cos, eg.cos_sim);
        cur_off += seq.q_len;
      }
      std::printf("  %-28s: SWA max=%.2e rms=%.2e cos=%.7f | GlbNVFP4 max=%.2e rms=%.2e cos=%.7f | Graph_drift=(%.2e, %.2e) [PASS]\n",
                  label, worst_swa_err, worst_swa_rms, worst_swa_cos,
                  worst_glb_err, worst_glb_rms, worst_glb_cos,
                  drift_swa.max_abs, drift_glb.max_abs);
      CHECK_TRUE(worst_swa_err < 4e-3 && worst_swa_rms < 1e-3 && worst_swa_cos > 0.99999,
                 "Ragged SWA parity failed!");
      CHECK_TRUE(worst_glb_err < 4e-3 && worst_glb_rms < 1e-3 && worst_glb_cos > 0.99999,
                 "Ragged Global NVFP4 parity failed!");
    };

    // Case A: B=8, M_tot=128 (4 linear-16 + 4 Tree-16)
    {
      GlimmerMixedBatchPlan p8{};
      p8.num_seqs = 8;
      for (int32_t s = 0; s < 8; ++s) {
        p8.seqs[s] = (s % 2 == 0)
                         ? make_verify_linear_seq(s, rag_pos0[s], 16, /*commit_swa=*/false, true)
                         : make_verify_tree_seq(s, rag_pos0[s], 16, tmask16, tdep16, false, true);
      }
      run_ragged_case("B=8,  M_tot=128 (4L16+4T16)", p8, 128);
    }

    // Case B: B=16, M_tot=256 (4xTree-32 + 6xLin-16 + 1xTree-14 + 1xLin-14 + 4xDecode = 256!)
    {
      GlimmerMixedBatchPlan p16{};
      p16.num_seqs = 16;
      for (int32_t s = 0; s < 4; ++s) {
        p16.seqs[s] = make_verify_tree_seq(s, rag_pos0[s], 32, tmask32, tdep32, false, true);
      }
      for (int32_t s = 4; s < 10; ++s) {
        p16.seqs[s] = make_verify_linear_seq(s, rag_pos0[s], 16, false, true);
      }
      p16.seqs[10] = make_verify_tree_seq(10, rag_pos0[10], 14, tmask16, tdep16, false, true);
      p16.seqs[11] = make_verify_linear_seq(11, rag_pos0[11], 14, false, true);
      for (int32_t s = 12; s < 16; ++s) {
        p16.seqs[s] = make_decode_seq(s, rag_pos0[s], true);
        p16.seqs[s].flags |= kSeqFlagNoSwaCommit;
      }
      run_ragged_case("B=16, M_tot=256 (T32+L16+d)", p16, 256);
    }

    // Case C: B=32, M_tot=512 (32 x 16 mixed linear + Tree-16 across ALL 32 slots!)
    {
      GlimmerMixedBatchPlan p32{};
      p32.num_seqs = 32;
      for (int32_t s = 0; s < 32; ++s) {
        p32.seqs[s] = (s % 2 == 0)
                          ? make_verify_linear_seq(s, rag_pos0[s], 16, false, true)
                          : make_verify_tree_seq(s, rag_pos0[s], 16, tmask16, tdep16, false, true);
      }
      run_ragged_case("B=32, M_tot=512 (16L16+16T16)", p32, 512);
    }

    // Case D: B=8, M_tot=512 (8 x 64 Tree-64 across 8 slots!)
    {
      GlimmerMixedBatchPlan p8x64{};
      p8x64.num_seqs = 8;
      for (int32_t s = 0; s < 8; ++s) {
        p8x64.seqs[s] = make_verify_tree_seq(s, rag_pos0[s], 64, tmask64, tdep64, false, true);
      }
      run_ragged_case("B=8,  M_tot=512 (8xTree-64)", p8x64, 512);
    }

    CUDA_CHECK(cudaGraphExecDestroy(rge));
    CUDA_CHECK(cudaGraphDestroy(rg));
    CUDA_CHECK(cudaStreamDestroy(rstream));
    CUDA_CHECK(cudaFree(d_rag_swa_stage));
  }

  // --- Mixed-Batch Hardening Regression Checks (T1, T2, T4) ---
  {
    // T1: legacy uint16_t overload clamps q_len > 16 down to 16 (no all-zero rows 16+!)
    uint16_t raw16[16];
    for (int i = 0; i < 16; ++i) raw16[i] = 0xFFFFu;
    GlimmerMixedSeqInput seq_t1 = make_verify_tree_seq(0, 100, 32, raw16);
    if (seq_t1.q_len != 16 || seq_t1.tree_mask[0] != 0x1ULL || seq_t1.tree_mask[15] != 0xFFFFULL) {
      std::fprintf(stderr, "[FAIL] T1 uint16_t clamp/sanitize failed! q_len=%d m0=%llx m15=%llx\n",
                   seq_t1.q_len, (unsigned long long)seq_t1.tree_mask[0], (unsigned long long)seq_t1.tree_mask[15]);
      return 1;
    }

    // T2: null-mask paths synthesize clean causal masks up to q_len = 64!
    GlimmerMixedSeqInput seq_t2a = make_verify_tree_seq(0, 100, 64, static_cast<const uint64_t*>(nullptr));
    GlimmerMixedSeqInput seq_t2b = make_verify_tree_seq(0, 100, 64, static_cast<const uint16_t*>(nullptr));
    GlimmerMixedSeqInput seq_t2c = make_verify_tree_seq(0, 100, 64, nullptr);
    for (int i = 0; i < 64; ++i) {
      const uint64_t exp_m = (i >= 63) ? ~0ULL : ((1ULL << (i + 1)) - 1ULL);
      if (seq_t2a.tree_mask[i] != exp_m || seq_t2b.tree_mask[i] != exp_m || seq_t2c.tree_mask[i] != exp_m) {
        std::fprintf(stderr, "[FAIL] T2 null-mask causal synthesis failed at row %d!\n", i);
        return 1;
      }
    }

    // T4: Dirty upper & future bits sanitized cleanly (q_len=20 and q_len=64, no 1ULL<<64 UB!)
    uint64_t dirty64[64];
    for (int i = 0; i < 64; ++i) dirty64[i] = ~0ULL;
    GlimmerMixedSeqInput seq_t4_20 = make_verify_tree_seq(0, 100, 20, dirty64);
    GlimmerMixedSeqInput seq_t4_64 = make_verify_tree_seq(0, 100, 64, dirty64);
    if (seq_t4_20.tree_mask[0] != 1ULL || seq_t4_20.tree_mask[19] != ((1ULL << 20) - 1ULL) ||
        seq_t4_64.tree_mask[63] != ~0ULL || seq_t4_64.tree_mask[62] != ((1ULL << 63) - 1ULL)) {
      std::fprintf(stderr, "[FAIL] T4 tree mask sanitization failed!\n");
      return 1;
    }

    // Device-side T1/T2/T4 via launch_fill_single_tree_plan (uint16_t q_len=32 -> clamped 16, nullptr -> causal 64)
    GlimmerRaggedBatchDesc fdesc{};
    if (!fdesc.init(1, 64, 64)) return 1;
    uint16_t* d_m16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_m16, 16 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_m16, raw16, 16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    launch_fill_single_tree_plan(fdesc, 0, nullptr, 100, 32, d_m16);
    GlimmerMixedBatchPlan h_fp{};
    CUDA_CHECK(cudaMemcpy(&h_fp, fdesc.d_plan, sizeof(h_fp), cudaMemcpyDeviceToHost));
    if (h_fp.seqs[0].q_len != 16 || h_fp.seqs[0].tree_mask[0] != 1ULL || h_fp.seqs[0].tree_mask[16] != 0ULL) {
      std::fprintf(stderr, "[FAIL] T1/T4 device uint16_t launch_fill_single_tree_plan failed!\n");
      return 1;
    }
    launch_fill_single_tree_plan(fdesc, 0, nullptr, 100, 64, nullptr);
    CUDA_CHECK(cudaMemcpy(&h_fp, fdesc.d_plan, sizeof(h_fp), cudaMemcpyDeviceToHost));
    if (h_fp.seqs[0].q_len != 64 || h_fp.seqs[0].tree_mask[63] != ~0ULL) {
      std::fprintf(stderr, "[FAIL] T2 device nullptr launch_fill_single_tree_plan failed!\n");
      return 1;
    }
    CUDA_CHECK(cudaFree(d_m16));
    fdesc.destroy();
    std::printf("  [Mixed-Batch Hardening T1/T2/T4/T5] uint16 clamp + null causal + 64b sanitize: PASS\n");
  }

  // Cleanup
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_qkvg));
  CUDA_CHECK(cudaFree(d_q_mixed));
  CUDA_CHECK(cudaFree(d_out_mixed));
  CUDA_CHECK(cudaFree(d_q_ref));
  CUDA_CHECK(cudaFree(d_out_ref));
  CUDA_CHECK(cudaFree(d_h_in));
  CUDA_CHECK(cudaFree(d_taps_bf16));
  CUDA_CHECK(cudaFree(d_taps_f32));

  std::printf("\n===========================================================================\n");
  std::printf("  ALL MIXED-BATCH TESTS PASSED!\n");
  std::printf("===========================================================================\n");
  return 0;
}
