// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_loop_sidecar.cuh — Generic NTLP v1 Looped-Transformer Sidecar Runtime
//
// Loads standalone `NTLP` v1 sidecar packs (`<dir>/loop_pack.bin` + `<dir>/manifest.json`)
// for dynamic per-request multi-pass latent reasoning (`T = 1, 2, 3, ...`).
//
// Architecture contract (v3 & v4 Wide-Open-Channel compatible):
//   - Prelude layers [0, core_start): frozen stock pass 0. Save `anchor = d_res_hc`.
//   - Core layers [core_start, core_end):
//       Pass 0: frozen stock weights, Pass-0 KV/QSA/GDN state. Save `s_prev = d_res_hc`.
//       Extra passes p = 1..T-1:
//         1. HCWorkspaceEntry(anchor, s_prev; p, T) -> d_res_hc
//         2. Isolated per-pass KV/QSA/GDN state for pass `p`
//         3. Before each layer il in mixer_layers: HCCrossPassMixer(d_res_hc, s_prev; il, p, T)
//         4. Per-projection low-rank BF16 LoRA deltas (y += B_eff @ (A @ x)) on
//            ssm_{qkv,gate,beta,alpha,out}, attn_{q,k,v,o}, ffn_gate_inp,
//            ffn_{gate,up,down}_shexp (supports heterogeneous ranks e.g. r=16 & router r=8).
//         5. Save `s_prev = d_res_hc` at end of pass p.
//   - Coda layers [coda_start, n_layers):
//       Uses Pass-0 KV/QSA/GDN state; Coda LoRAs active on [coda_start, coda_start + coda_lora_layers)
//       whenever T >= 2; remaining tail layers 100% frozen.
//
// Fast path guarantees:
//   - When T == 1 (or no pack loaded): zero kernel launches, zero extra VMM KV pages.
//   - M <= 8 (decode / spec-verify): custom coalesced BF16 GEMV kernels (zero cuBLAS overhead,
//     100% CUDA Graph capturable, FP32 intermediate precision).
//   - M > 8 (prefill): Blackwell BF16 Tensor Core cuBLAS GemmEx (CUBLAS_COMPUTE_32F).
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <array>
#include <memory>
#include <unordered_map>
#include <utility>
#include <algorithm>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

#include "strata_gpu_compat.cuh"
#include "strata_weitzman_halt_eps.h"

#ifdef STRATA_CUDA_ONLY
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#endif

namespace strata {

static constexpr uint32_t kLoopFormatVersion     = 1u;
static constexpr uint32_t kLoopFlagGdnPermuted   = 1u << 0;
static constexpr uint32_t kLoopFlagNormDirect    = 1u << 1;
static constexpr uint32_t kLoopFlagHasDflash     = 1u << 2;
static constexpr uint32_t kLoopFlagHasT2         = 1u << 3;
static constexpr uint32_t kLoopFlagHasT3         = 1u << 4;
static constexpr uint32_t kLoopFlagRowMajorGemm  = 1u << 5;
static constexpr uint32_t kLoopFlagV4DeltaRms    = 1u << 6;

static constexpr int32_t kMaxLoopExtraPasses     = kMaxLoopT - 1;  // 7 (logical extra passes / graph slots 0..6)
static constexpr int32_t kMaxLoopHorizons        = kMaxLoopT - 1;  // 7 (logical horizons h = T - 2: 0->T2 .. 6->T8)
static constexpr int32_t kLoopSmallMMax          = 32;  // Unifies FP32-mid LoRA precision across all verify M=1..32!
static constexpr int32_t kLoopInitScratchM       = 64;  // Initial decode/verify scratch cap (covers B<=64 without realloc!)
static constexpr int32_t kLoopS2ScratchM         = 128; // Isolated Lane-2 scratch cap for copy_stream overlap_shexp

enum LoopProj : int32_t {
  LP_SSM_QKV = 0,
  LP_SSM_GATE = 1,
  LP_SSM_BETA = 2,
  LP_SSM_ALPHA = 3,
  LP_SSM_OUT = 4,
  LP_ATTN_Q = 5,
  LP_ATTN_K = 6,
  LP_ATTN_V = 7,
  LP_ATTN_O = 8,
  LP_FFN_GATE_INP = 9,
  LP_FFN_GATE_SHEXP = 10,
  LP_FFN_UP_SHEXP = 11,
  LP_FFN_DOWN_SHEXP = 12,
  LP_COUNT = 13,
};

enum LoopGroupKind : int32_t {
  LG_GDN_IN     = 0,  // Shared d_mixed: LP_SSM_QKV, LP_SSM_GATE, LP_SSM_BETA, LP_SSM_ALPHA
  LG_ATTN_IN    = 1,  // Shared d_mixed: LP_ATTN_Q, LP_ATTN_K, LP_ATTN_V
  LG_FFN_IN     = 2,  // Shared d_mixed: LP_FFN_GATE_SHEXP, LP_FFN_UP_SHEXP, LP_FFN_GATE_INP
  LG_SHEXP_PAIR = 3,  // Zero-copy prefix of LG_FFN_IN: LP_FFN_GATE_SHEXP, LP_FFN_UP_SHEXP
  LG_GDN_QKVZ   = 4,  // Zero-copy prefix of LG_GDN_IN: LP_SSM_QKV, LP_SSM_GATE (when beta/alpha merged!)
  LG_COUNT      = 5,
};

enum LoopTinySlot : int32_t {
  LT_SSM_BETA     = 0,
  LT_SSM_ALPHA    = 1,
  LT_FFN_GATE_INP = 2,
  LT_COUNT        = 3,
};

inline int32_t loop_tiny_slot_of(LoopProj p) {
  if (p == LP_SSM_BETA)     return LT_SSM_BETA;
  if (p == LP_SSM_ALPHA)    return LT_SSM_ALPHA;
  if (p == LP_FFN_GATE_INP) return LT_FFN_GATE_INP;
  return -1;
}

inline int32_t loop_proj_from_name(const std::string& name) {
  if (name == "ssm_qkv")         return LP_SSM_QKV;
  if (name == "ssm_gate")        return LP_SSM_GATE;
  if (name == "ssm_beta")        return LP_SSM_BETA;
  if (name == "ssm_alpha")       return LP_SSM_ALPHA;
  if (name == "ssm_out")         return LP_SSM_OUT;
  if (name == "attn_q")          return LP_ATTN_Q;
  if (name == "attn_k")          return LP_ATTN_K;
  if (name == "attn_v")          return LP_ATTN_V;
  if (name == "attn_o")          return LP_ATTN_O;
  if (name == "ffn_gate_inp")    return LP_FFN_GATE_INP;
  if (name == "ffn_gate_shexp")  return LP_FFN_GATE_SHEXP;
  if (name == "ffn_up_shexp")    return LP_FFN_UP_SHEXP;
  if (name == "ffn_down_shexp")  return LP_FFN_DOWN_SHEXP;
  return -1;
}

#pragma pack(push, 1)
struct NeutrLoopHeader {
  char     magic[4];         // "NTLP"
  uint32_t version;          // 1
  uint32_t flags;
  uint32_t core_start;
  uint32_t core_end;
  uint32_t coda_start;
  uint32_t coda_lora_layers;
  uint32_t hc_count;
  uint32_t hidden_size;
  uint32_t entry_rank;
  uint32_t mixer_rank;
  uint32_t lora_rank;
  uint32_t dflash_rank;
  uint32_t tensor_count;
  uint32_t align_bytes;
  uint32_t n_layers;
};
#pragma pack(pop)
static_assert(sizeof(NeutrLoopHeader) == 64, "NeutrLoopHeader must be 64 bytes");

struct LoopLoraPair {
  const __nv_bfloat16* a = nullptr;      // [rank, in_dim] row-major BF16
  const __nv_bfloat16* b_eff = nullptr;  // [out_dim, rank] row-major BF16 (includes alpha/r + pass/rem deltas)
  int32_t in_dim = 0;
  int32_t out_dim = 0;
  int32_t rank = 0;

  inline bool active() const { return a != nullptr && b_eff != nullptr && rank > 0 && in_dim > 0 && out_dim > 0; }
};

struct LoopStackedGroup {
  const __nv_bfloat16* a_stack = nullptr; // [total_rank, in_dim] row-major contiguous BF16
  int32_t total_rank = 0;
  int32_t in_dim = 0;
  int32_t n_projs = 0;
  LoopProj projs[4]{};
  int32_t rank_off[4]{};
  int32_t ranks[4]{};

  inline bool active() const { return a_stack != nullptr && total_rank > 0 && in_dim > 0 && n_projs > 0; }
  inline int32_t find_proj(LoopProj p) const {
    for (int32_t i = 0; i < n_projs; ++i) {
      if (projs[i] == p) return i;
    }
    return -1;
  }
};

struct LoopLayerLoras {
  LoopLoraPair projs[LP_COUNT]{};
  LoopStackedGroup groups[LG_COUNT]{};
  RawMatrixDesc merged_tiny[LT_COUNT]{};
  bool has_merged_tiny[LT_COUNT]{};
  bool any_active = false;
  bool any_shexp = false;

  inline bool has(LoopProj p) const { return projs[p].active(); }
  inline const LoopLoraPair& get(LoopProj p) const { return projs[p]; }
  inline const LoopStackedGroup& group(LoopGroupKind g) const { return groups[g]; }
  inline const RawMatrixDesc* get_merged(LoopProj p) const {
    const int32_t s = loop_tiny_slot_of(p);
    if (s < 0 || !has_merged_tiny[s]) return nullptr;
    return &merged_tiny[s];
  }
};

// -----------------------------------------------------------------------------
// Minimal Self-Contained JSON Parser for manifest.json (no external deps)
// -----------------------------------------------------------------------------
namespace loop_json {

struct Value {
  enum Kind { JNull, JBool, JNum, JStr, JArr, JObj };
  Kind kind = JNull;
  bool bval = false;
  double nval = 0.0;
  int64_t ival = 0;
  std::string sval;
  std::vector<Value> aval;
  std::unordered_map<std::string, std::unique_ptr<Value>> oval;

  Value() = default;
  Value(const Value&) = delete;
  Value& operator=(const Value&) = delete;
  Value(Value&&) = default;
  Value& operator=(Value&&) = default;

  const Value* get(const std::string& k) const {
    if (kind != JObj) return nullptr;
    auto it = oval.find(k);
    return (it == oval.end()) ? nullptr : it->second.get();
  }
  int64_t as_i64(int64_t def = 0) const { return (kind == JNum) ? ival : def; }
  double as_f64(double def = 0.0) const { return (kind == JNum) ? nval : def; }
  bool as_bool(bool def = false) const { return (kind == JBool) ? bval : def; }
  std::string as_str(const std::string& def = "") const { return (kind == JStr) ? sval : def; }
};

struct Parser {
  const char* p = nullptr;
  const char* end = nullptr;

  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
  }

  bool parse_str(std::string& out) {
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        char e = *p++;
        switch (e) {
          case '"':  out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/':  out.push_back('/'); break;
          case 'b':  out.push_back('\b'); break;
          case 'f':  out.push_back('\f'); break;
          case 'n':  out.push_back('\n'); break;
          case 'r':  out.push_back('\r'); break;
          case 't':  out.push_back('\t'); break;
          case 'u':
            if (end - p < 4) return false;
            p += 4;
            out.push_back('?');
            break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_val(Value& v) {
    skip_ws();
    if (p >= end) return false;
    char c = *p;
    if (c == '{') {
      v.kind = Value::JObj;
      ++p;
      skip_ws();
      if (p < end && *p == '}') { ++p; return true; }
      while (p < end) {
        skip_ws();
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (p >= end || *p != ':') return false;
        ++p;
        Value child;
        if (!parse_val(child)) return false;
        v.oval.emplace(std::move(key), std::make_unique<Value>(std::move(child)));
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == '}') { ++p; return true; }
        return false;
      }
      return false;
    }
    if (c == '[') {
      v.kind = Value::JArr;
      ++p;
      skip_ws();
      if (p < end && *p == ']') { ++p; return true; }
      while (p < end) {
        Value elem;
        if (!parse_val(elem)) return false;
        v.aval.push_back(std::move(elem));
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == ']') { ++p; return true; }
        return false;
      }
      return false;
    }
    if (c == '"') {
      v.kind = Value::JStr;
      return parse_str(v.sval);
    }
    if (c == 't' && end - p >= 4 && memcmp(p, "true", 4) == 0) {
      v.kind = Value::JBool; v.bval = true; p += 4; return true;
    }
    if (c == 'f' && end - p >= 5 && memcmp(p, "false", 5) == 0) {
      v.kind = Value::JBool; v.bval = false; p += 5; return true;
    }
    if (c == 'n' && end - p >= 4 && memcmp(p, "null", 4) == 0) {
      v.kind = Value::JNull; p += 4; return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const char* s0 = p;
      char* e_num = nullptr;
      double dv = strtod(s0, &e_num);
      if (e_num == s0) return false;
      v.kind = Value::JNum;
      v.nval = dv;
      v.ival = static_cast<int64_t>(llround(dv));
      // Exact int64 parse when no decimal/exponent
      bool is_int = true;
      for (const char* q = s0; q < e_num; ++q) {
        if (*q == '.' || *q == 'e' || *q == 'E') { is_int = false; break; }
      }
      if (is_int) {
        v.ival = strtoll(s0, nullptr, 10);
      }
      p = e_num;
      return true;
    }
    return false;
  }
};

inline bool parse(const std::string& text, Value& out) {
  Parser ps{text.data(), text.data() + text.size()};
  if (!ps.parse_val(out)) return false;
  ps.skip_ws();
  return ps.p == ps.end;
}

}  // namespace loop_json

#ifdef STRATA_GPU

// -----------------------------------------------------------------------------
// CUDA Kernels for WorkspaceEntry, CrossPassMixer, and Low-Rank BF16 LoRA
// -----------------------------------------------------------------------------

__device__ __forceinline__ float loop_block_reduce_sum_256(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  __shared__ float sm[8];
  const int lane = threadIdx.x & 31;
  const int wid  = threadIdx.x >> 5;
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float tot = 0.0f;
  if (wid == 0) {
    tot = (lane < 8) ? sm[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    }
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  const float out = sm[0];
  __syncthreads();  // Prevent WAR race on back-to-back calls reusing static sm[]
  return out;
}

__device__ __forceinline__ void loop_block_reduce_sum2_256(
    float v0, float v1, float& out0, float& out1) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
  }
  __shared__ float sm0[8];
  __shared__ float sm1[8];
  const int lane = threadIdx.x & 31;
  const int wid  = threadIdx.x >> 5;
  if (lane == 0) { sm0[wid] = v0; sm1[wid] = v1; }
  __syncthreads();
  if (wid == 0) {
    float t0 = (lane < 8) ? sm0[lane] : 0.0f;
    float t1 = (lane < 8) ? sm1[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      t0 += __shfl_xor_sync(0xFFFFFFFFu, t0, off);
      t1 += __shfl_xor_sync(0xFFFFFFFFu, t1, off);
    }
    if (lane == 0) { sm0[0] = t0; sm1[0] = t1; }
  }
  __syncthreads();
  out0 = sm0[0];
  out1 = sm1[0];
  __syncthreads();
}

__device__ __forceinline__ float loop_block_reduce_sum_128(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  __shared__ float sm[4];
  const int lane = threadIdx.x & 31;
  const int wid  = threadIdx.x >> 5;
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < 4) ? sm[lane] : 0.0f;
    t += __shfl_xor_sync(0xFFFFFFFFu, t, 2);
    t += __shfl_xor_sync(0xFFFFFFFFu, t, 1);
    if (lane == 0) sm[0] = t;
  }
  __syncthreads();
  const float out = sm[0];
  __syncthreads();  // Prevent WAR race on back-to-back calls reusing static sm[]
  return out;
}

// Copy [M, hc_dim] residual (from F32 or BF16) into FP32 destination (d_anchor or d_s_prev).
__global__ __launch_bounds__(256)
void k_loop_copy_res_to_f32(
    const float* __restrict__ res_f32,
    const __nv_bfloat16* __restrict__ res_bf16,
    float* __restrict__ dst_f32,
    int64_t n_elems) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n_elems) return;
  dst_f32[idx] = (res_bf16 != nullptr) ? __bfloat162float(__ldg(res_bf16 + idx)) : __ldg(res_f32 + idx);
}

// WorkspaceEntry Stage 1: per-stream RMSNorm(s_prev, norm_s) + RMSNorm(anchor, norm_a) -> s_hat + cat([ns, na])
// Grid: (hc, M), Block: 256.
// Writes `cat_f32` if non-null (M <= 8 exact FP32 path), else `cat_bf16` (M > 8 cuBLAS Tensor Core path).
__global__ __launch_bounds__(256)
void k_loop_entry_norm_cat(
    const float* __restrict__ anchor,
    const float* __restrict__ s_prev,
    const float* __restrict__ norm_a,
    const float* __restrict__ norm_s,
    float* __restrict__ s_hat_out,
    float* __restrict__ cat_f32,
    __nv_bfloat16* __restrict__ cat_bf16,
    int32_t H, int32_t hc, float eps,
    int32_t norm_direct_mult,
    int32_t s_hat_mul_ref_rms) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int hc_dim = hc * H;
  const size_t base = static_cast<size_t>(m) * hc_dim + static_cast<size_t>(s) * H;
  const size_t w_off = static_cast<size_t>(s) * H;

  float ss_a = 0.0f;
  float ss_s = 0.0f;
  for (int c = threadIdx.x; c < H; c += 256) {
    const float va = __ldg(anchor + base + c);
    const float vs = __ldg(s_prev + base + c);
    ss_a += va * va;
    ss_s += vs * vs;
  }
  const float inv_H = 1.0f / static_cast<float>(H);
  float sum_a2 = 0.0f, sum_s2 = 0.0f;
  loop_block_reduce_sum2_256(ss_a, ss_s, sum_a2, sum_s2);
  const float mean_a2 = sum_a2 * inv_H;
  const float mean_s2 = sum_s2 * inv_H;
  const float rms_a = sqrtf(mean_a2 + eps);
  const float inv_rms_a = rsqrtf(mean_a2 + eps);
  const float inv_rms_s = rsqrtf(mean_s2 + eps);

  // Pass 2: compute ns, na and rms(ns) for exact rms_match(ns, anchor)
  float ss_ns = 0.0f;
  if (!s_hat_mul_ref_rms) {
    for (int c = threadIdx.x; c < H; c += 256) {
      const float vs = __ldg(s_prev + base + c);
      const float ws = __ldg(norm_s + w_off + c);
      const float ns = vs * inv_rms_s * (norm_direct_mult ? ws : (1.0f + ws));
      ss_ns += ns * ns;
    }
  }
  const float s_hat_scale = s_hat_mul_ref_rms
      ? rms_a
      : (rms_a * rsqrtf(loop_block_reduce_sum_256(ss_ns) * inv_H + eps));

  const size_t cat_base_ns = static_cast<size_t>(m) * (2 * hc_dim) + static_cast<size_t>(s) * H;
  const size_t cat_base_na = cat_base_ns + hc_dim;
  for (int c = threadIdx.x; c < H; c += 256) {
    const float va = __ldg(anchor + base + c);
    const float vs = __ldg(s_prev + base + c);
    const float wa = __ldg(norm_a + w_off + c);
    const float ws = __ldg(norm_s + w_off + c);
    const float na = va * inv_rms_a * (norm_direct_mult ? wa : (1.0f + wa));
    const float ns = vs * inv_rms_s * (norm_direct_mult ? ws : (1.0f + ws));
    s_hat_out[base + c] = ns * s_hat_scale;
    if (cat_f32 != nullptr) {
      cat_f32[cat_base_ns + c] = ns;
      cat_f32[cat_base_na + c] = na;
    } else {
      cat_bf16[cat_base_ns + c] = __float2bfloat16_rn(ns);
      cat_bf16[cat_base_na + c] = __float2bfloat16_rn(na);
    }
  }
}

// WorkspaceEntry Stage 3: optional per-stream delta_rms_match + residual blend -> res_f32
// out = anchor + gs_tanh * (s_hat - anchor) + gm_eff * delta_scaled
// Grid: (hc, M), Block: 256.
__global__ __launch_bounds__(256)
void k_loop_entry_combine(
    const float* __restrict__ anchor,
    const float* __restrict__ s_hat,
    const float* __restrict__ delta,
    const float* __restrict__ gs_tanh,
    const float* __restrict__ gm_eff,
    float* __restrict__ res_out,
    int32_t H, int32_t hc, float eps,
    int32_t delta_rms_match,
    float loom_gamma = 1.0f) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int hc_dim = hc * H;
  const size_t base = static_cast<size_t>(m) * hc_dim + static_cast<size_t>(s) * H;
  const size_t w_off = static_cast<size_t>(s) * H;

  float d_scale = 1.0f;
  if (delta_rms_match) {
    float ss_a = 0.0f;
    float ss_d = 0.0f;
    for (int c = threadIdx.x; c < H; c += 256) {
      const float va = __ldg(anchor + base + c);
      const float vd = __ldg(delta + base + c);
      ss_a += va * va;
      ss_d += vd * vd;
    }
    const float inv_H = 1.0f / static_cast<float>(H);
    float sum_a2 = 0.0f, sum_d2 = 0.0f;
    loop_block_reduce_sum2_256(ss_a, ss_d, sum_a2, sum_d2);
    const float rms_a = sqrtf(sum_a2 * inv_H + eps);
    const float inv_rms_d = rsqrtf(sum_d2 * inv_H + eps);
    d_scale = rms_a * inv_rms_d;
  }

  for (int c = threadIdx.x; c < H; c += 256) {
    const float af = __ldg(anchor + base + c);
    const float sh = __ldg(s_hat + base + c);
    const float dl = __ldg(delta + base + c) * d_scale;
    const float gs = __ldg(gs_tanh + w_off + c);
    const float gm = __ldg(gm_eff + w_off + c);
    const float eff_gm = (loom_gamma == 1.0f) ? gm : (gm * loom_gamma);
    res_out[base + c] = af + gs * (sh - af) + eff_gm * dl;
  }
}

// CrossPassMixer Stage 1: per-stream RMSNorm(s_prev, norm) -> u_f32 or u_bf16
// Grid: (hc, M), Block: 256.
__global__ __launch_bounds__(256)
void k_loop_mixer_norm(
    const float* __restrict__ s_prev,
    const float* __restrict__ norm_w,
    float* __restrict__ u_f32,
    __nv_bfloat16* __restrict__ u_bf16,
    int32_t H, int32_t hc, float eps,
    int32_t norm_direct_mult) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int hc_dim = hc * H;
  const size_t base = static_cast<size_t>(m) * hc_dim + static_cast<size_t>(s) * H;
  const size_t w_off = static_cast<size_t>(s) * H;

  float ss = 0.0f;
  for (int c = threadIdx.x; c < H; c += 256) {
    const float v = __ldg(s_prev + base + c);
    ss += v * v;
  }
  const float inv_rms = rsqrtf(loop_block_reduce_sum_256(ss) / static_cast<float>(H) + eps);
  for (int c = threadIdx.x; c < H; c += 256) {
    const float v = __ldg(s_prev + base + c);
    const float w = __ldg(norm_w + w_off + c);
    const float u = v * inv_rms * (norm_direct_mult ? w : (1.0f + w));
    if (u_f32 != nullptr) u_f32[base + c] = u;
    else                  u_bf16[base + c] = __float2bfloat16_rn(u);
  }
}

// CrossPassMixer Stage 3: optional per-stream delta_rms_match + residual update -> res_f32
// out = one_plus_dkappa * x + gamma_eff * delta_scaled
// Grid: (hc, M), Block: 256.
__global__ __launch_bounds__(256)
void k_loop_mixer_combine(
    const float* res_in_f32,
    const __nv_bfloat16* __restrict__ res_in_bf16,
    const float* __restrict__ delta,
    const float* __restrict__ one_plus_dkappa,
    const float* __restrict__ gamma_eff,
    float* res_out_f32,
    int32_t H, int32_t hc, float eps,
    int32_t delta_rms_match,
    float loom_gamma = 1.0f) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int hc_dim = hc * H;
  const size_t base = static_cast<size_t>(m) * hc_dim + static_cast<size_t>(s) * H;
  const size_t w_off = static_cast<size_t>(s) * H;

  float d_scale = 1.0f;
  if (delta_rms_match) {
    float ss_x = 0.0f;
    float ss_d = 0.0f;
    for (int c = threadIdx.x; c < H; c += 256) {
      const float vx = (res_in_bf16 != nullptr)
          ? __bfloat162float(__ldg(res_in_bf16 + base + c))
          : res_in_f32[base + c];
      const float vd = __ldg(delta + base + c);
      ss_x += vx * vx;
      ss_d += vd * vd;
    }
    const float inv_H = 1.0f / static_cast<float>(H);
    float sum_x2 = 0.0f, sum_d2 = 0.0f;
    loop_block_reduce_sum2_256(ss_x, ss_d, sum_x2, sum_d2);
    const float rms_x = sqrtf(sum_x2 * inv_H + eps);
    const float inv_rms_d = rsqrtf(sum_d2 * inv_H + eps);
    d_scale = rms_x * inv_rms_d;
  }

  for (int c = threadIdx.x; c < H; c += 256) {
    const float vx = (res_in_bf16 != nullptr)
        ? __bfloat162float(__ldg(res_in_bf16 + base + c))
        : res_in_f32[base + c];
    const float vd = __ldg(delta + base + c) * d_scale;
    const float ok = __ldg(one_plus_dkappa + w_off + c);
    const float ge = __ldg(gamma_eff + w_off + c);
    if (loom_gamma == 1.0f) {
      res_out_f32[base + c] = ok * vx + ge * vd;
    } else {
      const float eff_ok = 1.0f + (ok - 1.0f) * loom_gamma;
      const float eff_ge = ge * loom_gamma;
      res_out_f32[base + c] = eff_ok * vx + eff_ge * vd;
    }
  }
}

// Inference-time LoopCD-Hidden (per-stream RMS-matched hidden contrastive amplification at Core exit):
//   ext = mf + omega * (mf - rf)
//   out = ext * (sqrt(mean(mf^2) + eps) / sqrt(mean(ext^2) + eps))
// Reads omega from persistent GPU scalar/slot array so CUDA graphs require ZERO recapture!
// When omega == 0.0f, returns immediately (100% bit-exact no-op).
__global__ __launch_bounds__(256)
void k_loop_cd_hidden_per_stream(
    float* res_f32,
    __nv_bfloat16* res_bf16,
    const float* __restrict__ ref_f32,
    const float* __restrict__ d_single_omega,
    const float* __restrict__ d_b_omega,
    const int32_t* __restrict__ d_b_slot_ids,
    const int32_t* __restrict__ d_b_tok_bi,
    int32_t seqs_S,
    int32_t H, int32_t hc, float eps) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  float omega = 0.0f;
  if (d_b_omega != nullptr && d_b_slot_ids != nullptr) {
    const int bi = (d_b_tok_bi != nullptr) ? __ldg(d_b_tok_bi + m) : ((seqs_S > 0) ? (m / seqs_S) : m);
    const int sid = __ldg(d_b_slot_ids + bi);
    omega = (sid >= 0) ? __ldg(d_b_omega + sid) : 0.0f;
  } else if (d_single_omega != nullptr) {
    omega = __ldg(d_single_omega);
  }
  if (omega == 0.0f) return;

  const int hc_dim = hc * H;
  const size_t base = static_cast<size_t>(m) * hc_dim + static_cast<size_t>(s) * H;
  float ss_m = 0.0f;
  float ss_e = 0.0f;
  for (int c = threadIdx.x; c < H; c += 256) {
    const float mf = (res_bf16 != nullptr) ? __bfloat162float(res_bf16[base + c]) : res_f32[base + c];
    const float rf = __ldg(ref_f32 + base + c);
    const float ex = mf + omega * (mf - rf);
    ss_m += mf * mf;
    ss_e += ex * ex;
  }
  float sum_m2 = 0.0f, sum_e2 = 0.0f;
  loop_block_reduce_sum2_256(ss_m, ss_e, sum_m2, sum_e2);
  const float inv_H = 1.0f / static_cast<float>(H);
  const float scale = sqrtf(sum_m2 * inv_H + eps) * rsqrtf(sum_e2 * inv_H + eps);
  for (int c = threadIdx.x; c < H; c += 256) {
    const float mf = (res_bf16 != nullptr) ? __bfloat162float(res_bf16[base + c]) : res_f32[base + c];
    const float rf = __ldg(ref_f32 + base + c);
    const float out = (mf + omega * (mf - rf)) * scale;
    if (res_bf16 != nullptr) {
      res_bf16[base + c] = __float2bfloat16(out);
    } else {
      res_f32[base + c] = out;
    }
  }
}

// =============================================================================
// Wave-D Idea #2A: Per-Stream Aitken Delta^2 / Anderson Fixed-Point Extrapolation
// Uses all three T=3 iterates (s0, s1, s2) in 1 us:
//   - Converging stream (cos(d1, d2) > 0.15, ||d2|| < ||d1||): extrapolates s2 + alpha * d2 toward s_inf
//   - Oscillating stream (cos(d1, d2) < -0.15): damps overshoot s2 - alpha_damp * d2 toward midpoint
//   - Exact per-stream RMS norm matching guarantees zero norm drift into Coda L28..39!
// Grid: (hc_count, M), Block: 256.
// =============================================================================
__global__ __launch_bounds__(256)
void k_loop_aitken_extrap_per_stream(
    float* res_f32,
    __nv_bfloat16* res_bf16,
    const float* __restrict__ s0_f32,
    const float* __restrict__ s1_f32,
    int32_t H, int32_t hc, float eps, float alpha_max) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int hc_dim = hc * H;
  const size_t base = static_cast<size_t>(m) * hc_dim + static_cast<size_t>(s) * H;

  float n1 = 0.0f, n2 = 0.0f, dot12 = 0.0f, dot2d = 0.0f, nd2 = 0.0f, sm2 = 0.0f;
  for (int c = threadIdx.x; c < H; c += 256) {
    const float v0 = __ldg(s0_f32 + base + c);
    const float v1 = __ldg(s1_f32 + base + c);
    const float v2 = (res_bf16 != nullptr) ? __bfloat162float(res_bf16[base + c]) : res_f32[base + c];
    const float d1 = v1 - v0;
    const float d2 = v2 - v1;
    const float dd = d1 - d2;
    n1    += d1 * d1;
    n2    += d2 * d2;
    dot12 += d1 * d2;
    dot2d += d2 * dd;
    nd2   += dd * dd;
    sm2   += v2 * v2;
  }
  float g_n1 = 0.0f, g_n2 = 0.0f, g_dot12 = 0.0f, g_dot2d = 0.0f, g_nd2 = 0.0f, g_sm2 = 0.0f;
  loop_block_reduce_sum2_256(n1, n2, g_n1, g_n2);
  loop_block_reduce_sum2_256(dot12, dot2d, g_dot12, g_dot2d);
  loop_block_reduce_sum2_256(nd2, sm2, g_nd2, g_sm2);

  __shared__ float s_alpha;
  if (threadIdx.x == 0) {
    float alpha = 0.0f;
    const float denom_cos = sqrtf(g_n1 * g_n2 + 1e-12f);
    const float cos12 = g_dot12 / denom_cos;
    if (cos12 > 0.15f && g_n2 < g_n1 && g_dot2d > 0.0f && g_nd2 > 1e-10f) {
      alpha = fminf(alpha_max, fmaxf(0.0f, g_dot2d / (g_nd2 + 1e-8f)));
    } else if (cos12 < -0.15f && g_dot2d < 0.0f && g_nd2 > 1e-10f) {
      // Exact oscillating Aitken fixed-point damping: d2 = -rho * d1 => (d2 . dd) / ||dd||^2 = -rho / (1 + rho).
      alpha = fmaxf(-0.35f, fminf(0.0f, g_dot2d / (g_nd2 + 1e-8f)));
    }
    s_alpha = alpha;
  }
  __syncthreads();
  const float alpha = s_alpha;
  if (alpha == 0.0f) return;

  float se2 = 0.0f;
  for (int c = threadIdx.x; c < H; c += 256) {
    const float v1 = __ldg(s1_f32 + base + c);
    const float v2 = (res_bf16 != nullptr) ? __bfloat162float(res_bf16[base + c]) : res_f32[base + c];
    const float ex = v2 + alpha * (v2 - v1);
    se2 += ex * ex;
  }
  float g_se2 = 0.0f, g_dummy = 0.0f;
  loop_block_reduce_sum2_256(se2, 0.0f, g_se2, g_dummy);
  const float inv_H = 1.0f / static_cast<float>(H);
  const float scale = sqrtf(g_sm2 * inv_H + eps) * rsqrtf(g_se2 * inv_H + eps);
  for (int c = threadIdx.x; c < H; c += 256) {
    const float v1 = __ldg(s1_f32 + base + c);
    const float v2 = (res_bf16 != nullptr) ? __bfloat162float(res_bf16[base + c]) : res_f32[base + c];
    const float out = (v2 + alpha * (v2 - v1)) * scale;
    if (res_bf16 != nullptr) {
      res_bf16[base + c] = __float2bfloat16(out);
    } else {
      res_f32[base + c] = out;
    }
  }
}

// Wave-D Idea #2B: Per-token relative residual velocity delta_1[m] = ||s_1[m] - s_0[m]||_2 / (||s_0[m]||_2 + 1e-6)
// Grid: (M), Block: 256.
__global__ __launch_bounds__(256)
void k_loop_residual_velocity(
    const float* __restrict__ s1_f32,
    const float* __restrict__ s0_f32,
    int32_t hc_dim,
    float* __restrict__ out_vel) {
  const int m = blockIdx.x;
  const size_t base = static_cast<size_t>(m) * hc_dim;
  float sd = 0.0f, s0 = 0.0f;
  for (int i = threadIdx.x; i < hc_dim; i += 256) {
    const float v0 = __ldg(s0_f32 + base + i);
    const float v1 = __ldg(s1_f32 + base + i);
    const float d = v1 - v0;
    sd += d * d;
    s0 += v0 * v0;
  }
  float g_sd = 0.0f, g_s0 = 0.0f;
  loop_block_reduce_sum2_256(sd, s0, g_sd, g_s0);
  if (threadIdx.x == 0) {
    out_vel[m] = sqrtf(g_sd) / (sqrtf(g_s0) + 1e-6f);
  }
}

// Per-token relative residual velocity against previous pass `s_prev` supporting FP32 or BF16 residual.
// Grid: (M), Block: 256.
__global__ __launch_bounds__(256)
void k_loop_residual_velocity_res(
    const float* __restrict__ cur_f32,
    const __nv_bfloat16* __restrict__ cur_bf16,
    const float* __restrict__ prev_f32,
    int32_t hc_dim,
    float* __restrict__ out_vel) {
  const int m = blockIdx.x;
  const size_t base = static_cast<size_t>(m) * hc_dim;
  float sd = 0.0f, s0 = 0.0f;
  for (int i = threadIdx.x; i < hc_dim; i += 256) {
    const float v0 = __ldg(prev_f32 + base + i);
    const float v1 = (cur_bf16 != nullptr) ? __bfloat162float(cur_bf16[base + i]) : cur_f32[base + i];
    const float d = v1 - v0;
    sd += d * d;
    s0 += v0 * v0;
  }
  float g_sd = 0.0f, g_s0 = 0.0f;
  loop_block_reduce_sum2_256(sd, s0, g_sd, g_s0);
  if (threadIdx.x == 0) {
    out_vel[m] = sqrtf(g_sd) / (sqrtf(g_s0) + 1e-6f);
  }
}

// Fast small-M Stage-1 BF16 GEMV: mid[m, r] = dot(A[r, :], x[m, :])
// XKind: 0 = float, 1 = __half, 2 = __nv_bfloat16
// Grid: (rank, M), Block: 128.
template <int XKind>
__global__ __launch_bounds__(128)
void k_loop_bf16_gemv_a(
    const __nv_bfloat16* __restrict__ A,
    const void* __restrict__ x_ptr,
    float* __restrict__ mid_f32,
    int32_t rank, int32_t K) {
  const int r = blockIdx.x;
  const int m = blockIdx.y;
  const uint16_t* a_row = reinterpret_cast<const uint16_t*>(A + static_cast<size_t>(r) * K);
  float acc = 0.0f;

  if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(a_row) & 15u) == 0) {
    const int k8_end = K >> 3;
    const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
    if constexpr (XKind == 0) {
      const float4* x4 = reinterpret_cast<const float4*>(
          static_cast<const float*>(x_ptr) + static_cast<size_t>(m) * K);
      for (int i = threadIdx.x; i < k8_end; i += 128) {
        const uint4 av = __ldg(a4 + i);
        const float4 xv0 = __ldg(x4 + (i << 1));
        const float4 xv1 = __ldg(x4 + (i << 1) + 1);
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&av.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&av.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&av.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&av.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xv0.x, acc);
        acc = fmaf(f0.y, xv0.y, acc);
        acc = fmaf(f1.x, xv0.z, acc);
        acc = fmaf(f1.y, xv0.w, acc);
        acc = fmaf(f2.x, xv1.x, acc);
        acc = fmaf(f2.y, xv1.y, acc);
        acc = fmaf(f3.x, xv1.z, acc);
        acc = fmaf(f3.y, xv1.w, acc);
      }
    } else if constexpr (XKind == 1) {
      const uint4* x4 = reinterpret_cast<const uint4*>(
          static_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * K);
      for (int i = threadIdx.x; i < k8_end; i += 128) {
        const uint4 av = __ldg(a4 + i);
        const uint4 xv = __ldg(x4 + i);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.w));
        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        acc = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, acc));
        acc = fmaf(a1.x, x1.x, fmaf(a1.y, x1.y, acc));
        acc = fmaf(a2.x, x2.x, fmaf(a2.y, x2.y, acc));
        acc = fmaf(a3.x, x3.x, fmaf(a3.y, x3.y, acc));
      }
    } else {
      const uint4* x4 = reinterpret_cast<const uint4*>(
          static_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(m) * K);
      for (int i = threadIdx.x; i < k8_end; i += 128) {
        const uint4 av = __ldg(a4 + i);
        const uint4 xv = __ldg(x4 + i);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.w));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, acc));
        acc = fmaf(a1.x, x1.x, fmaf(a1.y, x1.y, acc));
        acc = fmaf(a2.x, x2.x, fmaf(a2.y, x2.y, acc));
        acc = fmaf(a3.x, x3.x, fmaf(a3.y, x3.y, acc));
      }
    }
  } else {
    for (int k = threadIdx.x; k < K; k += 128) {
      const float av = __bfloat162float(__ldg(A + static_cast<size_t>(r) * K + k));
      float xv = 0.0f;
      if constexpr (XKind == 0)      xv = __ldg(static_cast<const float*>(x_ptr) + static_cast<size_t>(m) * K + k);
      else if constexpr (XKind == 1) xv = __half2float(__ldg(static_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * K + k));
      else                           xv = __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(m) * K + k));
      acc = fmaf(av, xv, acc);
    }
  }

  const float tot = loop_block_reduce_sum_128(acc);
  if (threadIdx.x == 0) {
    mid_f32[static_cast<size_t>(m) * rank + r] = tot;
  }
}

// Fast coalesced small-M Stage-2 BF16 GEMV: y[m, n] (+)= dot(B[n, :], mid[m, rank_off : rank_off + rank])
// Supports strided `mid_ld` (>= rank) for stacked shared-input Stage-1 groups!
// Groups `TPR` consecutive lanes per output row so consecutive threads read contiguous 64-bit/128-bit
// BF16 chunks from row-major B[N, rank] with 100% coalesced cache-line utilization!
// YKind: 0 = float, 1 = __half, 2 = __nv_bfloat16
template <int YKind, bool Accum, int TPR>
__global__ __launch_bounds__(256)
void k_loop_bf16_gemv_b_coalesced(
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ mid_f32,
    void* __restrict__ y_ptr,
    int32_t N, int32_t rank,
    int32_t mid_ld, int32_t rank_off,
    float alpha_scale = 1.0f) {
  __shared__ float s_mid[256];
  const int m = blockIdx.y;
  for (int i = threadIdx.x; i < rank; i += 256) {
    s_mid[i] = __ldg(mid_f32 + static_cast<size_t>(m) * mid_ld + rank_off + i);
  }
  __syncthreads();

  constexpr int ROWS_PER_CTA = 256 / TPR;
  const int local_row = threadIdx.x / TPR;
  const int sub_lane  = threadIdx.x & (TPR - 1);
  const int n = blockIdx.x * ROWS_PER_CTA + local_row;

  float acc = 0.0f;
  if (n < N) {
    const __nv_bfloat16* b_row = B + static_cast<size_t>(n) * rank;
    // Each lane handles 4 BF16 elements (uint2 = 8 bytes) per stride of TPR * 4!
    const int k4_end = rank >> 2;
    const uint2* b2 = reinterpret_cast<const uint2*>(b_row);
    for (int i = sub_lane; i < k4_end; i += TPR) {
      const uint2 bv = __ldg(b2 + i);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
      const int k0 = i << 2;
      acc = fmaf(f0.x, s_mid[k0 + 0], acc);
      acc = fmaf(f0.y, s_mid[k0 + 1], acc);
      acc = fmaf(f1.x, s_mid[k0 + 2], acc);
      acc = fmaf(f1.y, s_mid[k0 + 3], acc);
    }
  }
  #pragma unroll
  for (int off = TPR >> 1; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  if (n < N && sub_lane == 0) {
    if (alpha_scale != 1.0f) acc *= alpha_scale;
    const size_t y_idx = static_cast<size_t>(m) * N + n;
    if constexpr (YKind == 0) {
      float* yp = static_cast<float*>(y_ptr);
      yp[y_idx] = Accum ? (yp[y_idx] + acc) : acc;
    } else if constexpr (YKind == 1) {
      __half* yp = static_cast<__half*>(y_ptr);
      yp[y_idx] = Accum ? __float2half_rn(__half2float(yp[y_idx]) + acc) : __float2half_rn(acc);
    } else {
      __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(y_ptr);
      yp[y_idx] = Accum ? __float2bfloat16_rn(__bfloat162float(yp[y_idx]) + acc) : __float2bfloat16_rn(acc);
    }
  }
}

// Generic fallback for arbitrary rank (e.g. non-multiple of 4 or rank > 256)
template <int YKind, bool Accum>
__global__ __launch_bounds__(256)
void k_loop_bf16_gemv_b_generic(
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ mid_f32,
    void* __restrict__ y_ptr,
    int32_t N, int32_t rank,
    int32_t mid_ld, int32_t rank_off,
    float alpha_scale = 1.0f) {
  const int n = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (n >= N) return;
  const __nv_bfloat16* b_row = B + static_cast<size_t>(n) * rank;
  const float* mp = mid_f32 + static_cast<size_t>(m) * mid_ld + rank_off;
  float acc = 0.0f;
  for (int k = 0; k < rank; ++k) {
    acc = fmaf(__bfloat162float(__ldg(b_row + k)), __ldg(mp + k), acc);
  }
  if (alpha_scale != 1.0f) acc *= alpha_scale;
  const size_t y_idx = static_cast<size_t>(m) * N + n;
  if constexpr (YKind == 0) {
    float* yp = static_cast<float*>(y_ptr);
    yp[y_idx] = Accum ? (yp[y_idx] + acc) : acc;
  } else if constexpr (YKind == 1) {
    __half* yp = static_cast<__half*>(y_ptr);
    yp[y_idx] = Accum ? __float2half_rn(__half2float(yp[y_idx]) + acc) : __float2half_rn(acc);
  } else {
    __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(y_ptr);
    yp[y_idx] = Accum ? __float2bfloat16_rn(__bfloat162float(yp[y_idx]) + acc) : __float2bfloat16_rn(acc);
  }
}

template <int XKind>
__global__ __launch_bounds__(256)
void k_loop_cast_to_bf16(const void* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n) return;
  if constexpr (XKind == 0) {
    dst[idx] = __float2bfloat16_rn(__ldg(static_cast<const float*>(src) + idx));
  } else if constexpr (XKind == 1) {
    dst[idx] = __float2bfloat16_rn(__half2float(__ldg(static_cast<const __half*>(src) + idx)));
  }
}

template <int XKind>
__global__ __launch_bounds__(256)
void k_loop_cast_to_bf16_vec4(const void* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n4) return;
  uint2 out;
  if constexpr (XKind == 0) {
    const float4 v = __ldg(static_cast<const float4*>(src) + idx);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
  } else if constexpr (XKind == 1) {
    const uint2 hu = __ldg(static_cast<const uint2*>(src) + idx);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
  }
  reinterpret_cast<uint2*>(dst)[idx] = out;
}

template <int XKind>
inline void launch_loop_cast_to_bf16(const void* src, __nv_bfloat16* dst, int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  const uintptr_t src_align = (XKind == 0) ? 15u : 7u;
  if ((n & 3LL) == 0 && (reinterpret_cast<uintptr_t>(src) & src_align) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
    const int64_t n4 = n >> 2;
    k_loop_cast_to_bf16_vec4<XKind><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, stream>>>(src, dst, n4);
  } else {
    k_loop_cast_to_bf16<XKind><<<static_cast<uint32_t>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  }
}

template <bool Accum>
__global__ __launch_bounds__(256)
void k_loop_f32_to_f16_op(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n) return;
  const float v = __ldg(src + idx);
  dst[idx] = Accum ? __float2half_rn(__half2float(dst[idx]) + v) : __float2half_rn(v);
}

template <bool Accum>
__global__ __launch_bounds__(256)
void k_loop_f32_to_f16_op_vec4(const float* __restrict__ src, __half* __restrict__ dst, int64_t n4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n4) return;
  const float4 s = __ldg(reinterpret_cast<const float4*>(src) + idx);
  uint2* d2 = reinterpret_cast<uint2*>(dst);
  __half2 h0, h1;
  if constexpr (Accum) {
    const uint2 cur = d2[idx];
    const float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&cur.x));
    const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&cur.y));
    h0 = __floats2half2_rn(c0.x + s.x, c0.y + s.y);
    h1 = __floats2half2_rn(c1.x + s.z, c1.y + s.w);
  } else {
    h0 = __floats2half2_rn(s.x, s.y);
    h1 = __floats2half2_rn(s.z, s.w);
  }
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  d2[idx] = out;
}

template <bool Accum>
inline void launch_loop_f32_to_f16_op(const float* src, __half* dst, int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  if ((n & 3LL) == 0 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
    const int64_t n4 = n >> 2;
    k_loop_f32_to_f16_op_vec4<Accum><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, stream>>>(src, dst, n4);
  } else {
    k_loop_f32_to_f16_op<Accum><<<static_cast<uint32_t>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  }
}

// Exact FP32 merge for tiny dense projections (ssm_beta, ssm_alpha, ffn_gate_inp):
// dst_f32[n, k] = fp32(W_base[n, k]) + sum_{r=0..rank-1} fp32(B_eff[n, r]) * fp32(A[r, k])
// Keeps full 24-bit FP32 precision so small LoRA deltas (~6e-5 vs ~2e-2 base) suffer zero BF16/FP16 cancellation!
// BaseKind: 0 = F32, 1 = F16, 2 = BF16, 3 = P5-BF16 [LANE-B]
// Grid: (ceil(K / 256), N), Block: 256
template <int BaseKind>
__global__ __launch_bounds__(256)
void k_loop_merge_tiny_f32(
    const uint8_t* __restrict__ w_base, int32_t base_rb,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B_eff,
    float* __restrict__ dst_f32,
    int32_t N, int32_t K, int32_t rank,
    int32_t base_rows = 0, uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  const int n = static_cast<int>(blockIdx.y);
  const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (n >= N) return;
  __shared__ float s_b[256];
  for (int r = threadIdx.x; r < rank && r < 256; r += 256) {
    s_b[r] = __bfloat162float(__ldg(B_eff + static_cast<size_t>(n) * rank + r));
  }
  __syncthreads();
  if (k >= K) return;
  const uint8_t* row_p = w_base + static_cast<size_t>(n) * base_rb;
  float wv = 0.0f;
  if constexpr (BaseKind == 0) {
    wv = __ldg(reinterpret_cast<const float*>(row_p) + k);
  } else if constexpr (BaseKind == 1) {
    wv = __half2float(__ldg(reinterpret_cast<const __half*>(row_p) + k));
  } else if constexpr (BaseKind == 3) {
    wv = bf16_p5_get_f32_elem(w_base, (base_rows > 0) ? base_rows : N, K, n, k, p5_per_row, p5_base_exp);
  } else {
    wv = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(row_p) + k));
  }
  float delta = 0.0f;
  if (rank <= 256) {
    for (int r = 0; r < rank; ++r) {
      delta = fmaf(s_b[r], __bfloat162float(__ldg(A + static_cast<size_t>(r) * K + k)), delta);
    }
  } else {
    for (int r = 0; r < rank; ++r) {
      delta = fmaf(__bfloat162float(__ldg(B_eff + static_cast<size_t>(n) * rank + r)),
                   __bfloat162float(__ldg(A + static_cast<size_t>(r) * K + k)), delta);
    }
  }
  dst_f32[static_cast<size_t>(n) * K + k] = wv + delta;
}

// Register-resident exact FP32 Single/Dual GEMV for merged tiny projections (M <= 32, K <= 3072 fast path).
// Reads each row of W_merged_f32 ONCE into registers across all M tokens!
// XKind: 0 = F32, 1 = FP16, 2 = BF16. Set w1 = nullptr for single projection (e.g. ffn_gate_inp).
// Grid: N0 + (w1 ? N1 : 0), Block: 128.
template <int XKind>
__global__ __launch_bounds__(128, 4)
void k_loop_merged_f32_dual_gemv(
    const float* __restrict__ w0, int32_t N0, float* __restrict__ y0,
    const float* __restrict__ w1, int32_t N1, float* __restrict__ y1,
    const void* __restrict__ x_ptr, int32_t M, int32_t K) {
  const int bx = static_cast<int>(blockIdx.x);
  const bool is1 = (bx >= N0);
  const int r = is1 ? (bx - N0) : bx;
  if (is1 ? (!w1 || r >= N1) : (r >= N0)) return;
  const float* w_row = (is1 ? w1 : w0) + static_cast<size_t>(r) * K;
  float* y_out = is1 ? y1 : y0;
  const int32_t y_stride = is1 ? N1 : N0;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_w4[4][4];

  const uintptr_t x_align = (XKind == 0) ? 15u : 7u;
  if ((K & 3) == 0 && K <= 3072 &&
      (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x_ptr) & x_align) == 0) {
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    float4 wf[6];
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
      const int j = (p << 7) + tid;
      wf[p] = (j < k4) ? __ldg(w4 + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int m0 = 0; m0 < M; m0 += 4) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (int p = 0; p < 6; ++p) {
        const int j = (p << 7) + tid;
        if (j < k4) {
          #pragma unroll
          for (int dm = 0; dm < 4; ++dm) {
            if (m0 + dm < M) {
              float4 xv;
              if constexpr (XKind == 0) {
                xv = __ldg(reinterpret_cast<const float4*>(
                    static_cast<const float*>(x_ptr) + static_cast<size_t>(m0 + dm) * K) + j);
              } else if constexpr (XKind == 1) {
                const uint2 hu = __ldg(reinterpret_cast<const uint2*>(
                    static_cast<const __half*>(x_ptr) + static_cast<size_t>(m0 + dm) * K) + j);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
                xv = make_float4(f0.x, f0.y, f1.x, f1.y);
              } else {
                const uint2 bu = __ldg(reinterpret_cast<const uint2*>(
                    static_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(m0 + dm) * K) + j);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
                xv = make_float4(f0.x, f0.y, f1.x, f1.y);
              }
              acc[dm] = fmaf(wf[p].x, xv.x, fmaf(wf[p].y, xv.y, fmaf(wf[p].z, xv.z, fmaf(wf[p].w, xv.w, acc[dm]))));
            }
          }
        }
      }
      #pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        float v = acc[dm];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_w4[dm][wid] = v;
      }
      __syncthreads();
      if (tid < 4 && m0 + tid < M) {
        y_out[static_cast<size_t>(m0 + tid) * y_stride + r] =
            s_w4[tid][0] + s_w4[tid][1] + s_w4[tid][2] + s_w4[tid][3];
      }
      if (m0 + 4 < M) __syncthreads();
    }
  } else {
    for (int m = 0; m < M; ++m) {
      float acc = 0.0f;
      for (int k = tid; k < K; k += 128) {
        const float wv = __ldg(w_row + k);
        float xv = 0.0f;
        if constexpr (XKind == 0)      xv = __ldg(static_cast<const float*>(x_ptr) + static_cast<size_t>(m) * K + k);
        else if constexpr (XKind == 1) xv = __half2float(__ldg(static_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * K + k));
        else                           xv = __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(m) * K + k));
        acc = fmaf(wv, xv, acc);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
      if (lane == 0) s_w4[0][wid] = acc;
      __syncthreads();
      if (tid == 0) {
        y_out[static_cast<size_t>(m) * y_stride + r] =
            s_w4[0][0] + s_w4[0][1] + s_w4[0][2] + s_w4[0][3];
      }
      if (m + 1 < M) __syncthreads();
    }
  }
}

// Bank-conflict-free 64x64x32 SMEM-tiled exact FP32 Single/Dual GEMM for prefill merged tiny projections (M > 32).
// Reads x_ptr ONCE for BOTH w0 (ssm_beta) and w1 (ssm_alpha) with zero BF16->FP32 cast and zero rounding loss!
// Grid: (ceil((N0 + N1) / 64), ceil(M / 64)), Block: 128 (8x16 thread tile -> 8x4 outputs/thread).
template <int XKind>
__global__ __launch_bounds__(128, 4)
void k_loop_merged_f32_dual_gemm(
    const float* __restrict__ w0, int32_t N0, float* __restrict__ y0,
    const float* __restrict__ w1, int32_t N1, float* __restrict__ y1,
    const void* __restrict__ x_ptr, int32_t M, int32_t K) {
  const int n_base = static_cast<int>(blockIdx.x) * 64;
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int N_tot  = N0 + (w1 ? N1 : 0);
  const int tid = static_cast<int>(threadIdx.x);
  const int ty  = tid >> 4;   // 0..7
  const int tx  = tid & 15;   // 0..15
  const int lm  = tid >> 3;   // 0..15
  const int lk  = (tid & 7) << 2;  // 0, 4, ..., 28

  __shared__ float s_X[32][65];
  __shared__ float s_W[32][65];

  float acc[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }

  const uintptr_t x_align = (XKind == 0) ? 15u : 7u;
  const bool x_vec4 = ((K & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_ptr) & x_align) == 0);
  const bool w_vec4 = ((K & 3) == 0) && ((reinterpret_cast<uintptr_t>(w0) & 15u) == 0) &&
                      (!w1 || (reinterpret_cast<uintptr_t>(w1) & 15u) == 0);

  for (int k_base = 0; k_base < K; k_base += 32) {
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int m_loc = mi * 16 + lm;
      const int m_glb = m_base + m_loc;
      if (m_glb < M && x_vec4 && k_base + lk + 4 <= K) {
        float4 xv;
        if constexpr (XKind == 0) {
          xv = __ldg(reinterpret_cast<const float4*>(
              static_cast<const float*>(x_ptr) + static_cast<size_t>(m_glb) * K + k_base + lk));
        } else if constexpr (XKind == 1) {
          const uint2 hu = __ldg(reinterpret_cast<const uint2*>(
              static_cast<const __half*>(x_ptr) + static_cast<size_t>(m_glb) * K + k_base + lk));
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          xv = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          const uint2 bu = __ldg(reinterpret_cast<const uint2*>(
              static_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(m_glb) * K + k_base + lk));
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
          xv = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        s_X[lk + 0][m_loc] = xv.x;
        s_X[lk + 1][m_loc] = xv.y;
        s_X[lk + 2][m_loc] = xv.z;
        s_X[lk + 3][m_loc] = xv.w;
      } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int k_glb = k_base + lk + c;
          float v = 0.0f;
          if (m_glb < M && k_glb < K) {
            if constexpr (XKind == 0)      v = __ldg(static_cast<const float*>(x_ptr) + static_cast<size_t>(m_glb) * K + k_glb);
            else if constexpr (XKind == 1) v = __half2float(__ldg(static_cast<const __half*>(x_ptr) + static_cast<size_t>(m_glb) * K + k_glb));
            else                           v = __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(m_glb) * K + k_glb));
          }
          s_X[lk + c][m_loc] = v;
        }
      }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int n_loc = ni * 16 + lm;
      const int n_glb = n_base + n_loc;
      const float* wr = (n_glb < N0)
          ? (w0 + static_cast<size_t>(n_glb) * K)
          : ((w1 != nullptr && n_glb < N_tot) ? (w1 + static_cast<size_t>(n_glb - N0) * K) : nullptr);
      if (wr != nullptr && w_vec4 && k_base + lk + 4 <= K) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(wr + k_base + lk));
        s_W[lk + 0][n_loc] = wv.x;
        s_W[lk + 1][n_loc] = wv.y;
        s_W[lk + 2][n_loc] = wv.z;
        s_W[lk + 3][n_loc] = wv.w;
      } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int k_glb = k_base + lk + c;
          s_W[lk + c][n_loc] = (wr != nullptr && k_glb < K) ? __ldg(wr + k_glb) : 0.0f;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      float xv[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) xv[i] = s_X[k][i * 8 + ty];
      float wv[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) wv[j] = s_W[k][j * 16 + tx];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int m_glb = m_base + i * 8 + ty;
    if (m_glb < M) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int n_glb = n_base + j * 16 + tx;
        if (n_glb < N0) {
          y0[static_cast<size_t>(m_glb) * N0 + n_glb] = acc[i][j];
        } else if (w1 != nullptr && n_glb < N_tot) {
          y1[static_cast<size_t>(m_glb) * N1 + (n_glb - N0)] = acc[i][j];
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// LoopPackRuntime: Loaded NTLP v1 Pack + Scratch Buffers + Dispatch Helpers
// -----------------------------------------------------------------------------
struct LoopPackRuntime {
  bool loaded = false;
  NeutrLoopHeader hdr{};
  std::string dir_path;
  std::string model_family;

  int32_t n_layers = 0;
  int32_t core_start = 0;
  int32_t core_end = 0;
  int32_t coda_start = 0;
  int32_t coda_lora_layers = 0;
  int32_t hc_count = 4;
  int32_t hidden_size = 0;
  int32_t hc_dim = 0;
  int32_t entry_rank = 0;
  int32_t mixer_rank = 0;
  int32_t max_rank = 128;
  int32_t trained_max_passes = 1; // Highest horizon physically present in manifest.json (e.g. 3)
  int32_t max_passes = 1;         // Effective max T supported (kMaxLoopT=8 via PLT weight-tying!)
  int32_t default_passes = 1;     // Default T for requests that don't specify loop_passes
  float   halt_eps = 0.0f;        // [Wave 16-C] FPRM/TaH2 adaptive velocity early-exit threshold (STRATA_LOOP_HALT_EPS)
  bool    use_per_pass_halt_eps = false;             // [Weitzman] default-ON in load() via kDefaultWeitzmanHaltEps (opt-out NEUTR_WEITZMAN_HALT_EPS=0)
  float   halt_eps_by_pass[kWeitzmanMaxT]{};         // host copy indexed by 0-based pass_idx [1..6] -> T=2..7 (idx 0 = Pass-1, always 0)
  float*  d_halt_eps_by_pass = nullptr;              // [8] device table (0 extra traffic for T <= 3 / Pass-1)
  float*  h_tok_vel_pinned = nullptr;                // [256] pinned host staging for adaptive velocity early-exit
  float   active_lora_scale = 1.0f;                  // [Wave 16-C] LOOM contractive damping gamma_p = sqrt(2/p) for p >= 3 (1.0f for p <= 2)
  bool norm_direct_mult = true;
  bool delta_rms_match = false;
  bool s_hat_mul_ref_rms = false;
  bool loop_cd_ref_prev = false;

  // Single contiguous GPU weight arena holding entire loop_pack.bin
  uint8_t* d_arena = nullptr;
  size_t arena_bytes = 0;

  // Contiguous GPU arena holding stacked shared-input BF16 A matrices (core shared + coda)
  uint8_t* d_stacked_a_arena = nullptr;
  size_t stacked_a_bytes = 0;

  // Contiguous GPU arena holding precomputed exact FP32 merged tiny weights (ssm_beta, ssm_alpha, ffn_gate_inp)
  uint8_t* d_merged_tiny_arena = nullptr;
  size_t merged_tiny_bytes = 0;

  // Shared WorkspaceEntry
  const float*         entry_norm_a = nullptr;
  const float*         entry_norm_s = nullptr;
  const __nv_bfloat16* entry_a = nullptr;      // [entry_rank, 2 * hc_dim]
  const __nv_bfloat16* entry_b = nullptr;      // [hc_dim, entry_rank]

  // Shared CrossPassMixers indexed by layer id [0..n_layers-1]
  struct MixerShared {
    bool active = false;
    const float*         norm = nullptr;
    const __nv_bfloat16* mix_a = nullptr;      // [mixer_rank, hc_dim]
    const __nv_bfloat16* mix_b = nullptr;      // [hc_dim, mixer_rank]
    int32_t rank = 0;
  };
  std::vector<MixerShared> mixers;

  // Coda LoRAs indexed by layer id [0..n_layers-1] (active whenever T >= 2)
  std::vector<LoopLayerLoras> coda_loras;

  // Per-horizon (h = T - 2: 0->T2, 1->T3, 2->T4) and per-extra-pass (ep = p - 1: 0->p1, 1->p2, 2->p3)
  struct PassParams {
    bool valid = false;
    const float* entry_gs_tanh = nullptr;
    const float* entry_gm_eff = nullptr;
    std::vector<const float*> mixer_gamma_eff;        // [n_layers]
    std::vector<const float*> mixer_one_plus_dkappa;  // [n_layers]
    std::vector<LoopLayerLoras> core_loras;           // [n_layers]
  };
  struct HorizonParams {
    bool valid = false;
    int32_t num_passes = 0;
    PassParams extra_pass[kMaxLoopExtraPasses]{};
  };
  HorizonParams horizons[kMaxLoopHorizons]{};

  // Lazy Lane-1 GPU scratch buffers: starts at kLoopInitScratchM (64 -> ~12 MiB, covers all decode/verify!),
  // grows lazily via ensure_scratch_cap(M, stream) only when T >= 2 prefill needs M > scratch_cap_m.
  // Note: d_delta and d_cat_bf16 have strictly disjoint lifetimes and share d_work_buf (-256 MiB at 8K!).
  int32_t scratch_cap_m = 0;
  int32_t max_scratch_limit_m = kLoopInitScratchM;
  int32_t max_lora_out_dim = 0;
  void*          d_work_buf = nullptr;   // shared backing for d_delta & d_cat_bf16
  float*         d_anchor   = nullptr;   // [cap_m, hc_dim]
  float*         d_s_prev   = nullptr;   // [cap_m, hc_dim]
  float*         d_s_first  = nullptr;   // [cap_m, hc_dim] (Pass-0 exit for T>=3 LoopCD-Hidden ref="first")
  float*         d_tok_vel  = nullptr;   // [256] per-token Core p=1 residual velocity ||s1-s0||/||s0|| (Wave-D Idea #2B)
  float*         d_s_hat    = nullptr;   // [cap_m, hc_dim]
  float*         d_delta    = nullptr;   // [cap_m, max(hc_dim, max_lora_out_dim)] (aliases d_work_buf)
  float*         d_cat_f32  = nullptr;   // [kLoopSmallMMax, 2 * hc_dim] (exact FP32 decode path)
  __nv_bfloat16* d_cat_bf16 = nullptr;   // [cap_m, 2 * hc_dim] (aliases d_work_buf)
  float*         d_mid_f32  = nullptr;   // [cap_m, max_rank]
  __nv_bfloat16* d_mid_bf16 = nullptr;   // [cap_m, max_rank]
  size_t scratch_bytes = 0;

  // Isolated Lane-2 GPU scratch + dedicated cuBLAS handle bound to copy_stream for overlap_shexp!
  int32_t s2_scratch_cap_m = 0;
  int32_t s2_max_in_dim = 0;
  int32_t s2_max_out_dim = 0;
  float*         d_mid_f32_s2  = nullptr; // [s2_cap_m, max_rank]
  __nv_bfloat16* d_mid_bf16_s2 = nullptr; // [s2_cap_m, max_rank]
  __nv_bfloat16* d_cat_bf16_s2 = nullptr; // [s2_cap_m, s2_max_in_dim]
  float*         d_delta_s2    = nullptr; // [s2_cap_m, s2_max_out_dim]
  size_t s2_scratch_bytes = 0;
  cublasHandle_t cublas_s2 = nullptr;
  cudaStream_t   s2_stream = nullptr;
  void*          d_cublas_ws_s2 = nullptr;
  size_t         cublas_ws_s2_bytes = 0;

  void destroy_s2_cublas() {
    if (cublas_s2)      { cublasDestroy(cublas_s2); cublas_s2 = nullptr; }
    if (d_cublas_ws_s2) { cudaFree(d_cublas_ws_s2); d_cublas_ws_s2 = nullptr; }
    cublas_ws_s2_bytes = 0;
    s2_stream = nullptr;
  }

  bool init_s2_stream(cudaStream_t copy_st) {
    destroy_s2_cublas();
    s2_stream = copy_st;
    if (!copy_st) return false;
    if (cublasCreate(&cublas_s2) != CUBLAS_STATUS_SUCCESS) {
      cublas_s2 = nullptr;
      return false;
    }
    if (cublasSetStream(cublas_s2, copy_st) != CUBLAS_STATUS_SUCCESS) {
      destroy_s2_cublas();
      return false;
    }
    (void)cublasSetMathMode(cublas_s2, CUBLAS_TENSOR_OP_MATH);
    const size_t ws_b = 8ULL << 20;
    if (cudaMalloc(&d_cublas_ws_s2, ws_b) == cudaSuccess) {
      cublas_ws_s2_bytes = ws_b;
      (void)cublasSetWorkspace(cublas_s2, d_cublas_ws_s2, ws_b);
    }
    // Pre-warm cublas_s2 on copy_st BEFORE any CUDA Graph capture so cuBLAS never performs
    // lazy handle/plan/workspace initialization inside an active stream capture.
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(copy_st, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
      constexpr int32_t kW = 16;
      void* d_warm = nullptr;
      const size_t a_bytes = static_cast<size_t>(kW) * kW * sizeof(__nv_bfloat16);
      const size_t b_bytes = static_cast<size_t>(kW) * kW * sizeof(__nv_bfloat16);
      const size_t c_bf16_bytes = static_cast<size_t>(kW) * kW * sizeof(__nv_bfloat16);
      const size_t c_f32_bytes = static_cast<size_t>(kW) * kW * sizeof(float);
      const size_t tot_bytes = a_bytes + b_bytes + c_bf16_bytes + c_f32_bytes;
      if (cudaMalloc(&d_warm, tot_bytes) == cudaSuccess) {
        (void)cudaMemsetAsync(d_warm, 0, tot_bytes, copy_st);
        auto* p_a = reinterpret_cast<__nv_bfloat16*>(d_warm);
        auto* p_b = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(d_warm) + a_bytes);
        auto* p_c_bf16 = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(d_warm) + a_bytes + b_bytes);
        auto* p_c_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(d_warm) + a_bytes + b_bytes + c_bf16_bytes);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st_bf16 = cublasGemmEx(
            cublas_s2, CUBLAS_OP_T, CUBLAS_OP_N,
            kW, kW, kW, &alpha,
            p_a, CUDA_R_16BF, kW,
            p_b, CUDA_R_16BF, kW, &beta,
            p_c_bf16, CUDA_R_16BF, kW,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const cublasStatus_t st_f32 = cublasGemmEx(
            cublas_s2, CUBLAS_OP_T, CUBLAS_OP_N,
            kW, kW, kW, &alpha,
            p_a, CUDA_R_16BF, kW,
            p_b, CUDA_R_16BF, kW, &beta,
            p_c_f32, CUDA_R_32F, kW,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        (void)cudaStreamSynchronize(copy_st);
        (void)cudaFree(d_warm);
        if (st_bf16 != CUBLAS_STATUS_SUCCESS || st_f32 != CUBLAS_STATUS_SUCCESS) {
          fprintf(stderr,
                  "[STRATA-LOOP] WARNING: cublas_s2 warmup failed (bf16=%d, f32=%d); disabling s2 cuBLAS\n",
                  static_cast<int>(st_bf16), static_cast<int>(st_f32));
          destroy_s2_cublas();
          return false;
        }
      }
    }
    return true;
  }

  void cleanup() {
    destroy_s2_cublas();
    if (d_arena)             { cudaFree(d_arena);             d_arena = nullptr; }
    if (d_stacked_a_arena)   { cudaFree(d_stacked_a_arena);   d_stacked_a_arena = nullptr; }
    if (d_merged_tiny_arena) { cudaFree(d_merged_tiny_arena); d_merged_tiny_arena = nullptr; }
    if (d_anchor)            { cudaFree(d_anchor);            d_anchor = nullptr; }
    if (d_s_prev)            { cudaFree(d_s_prev);            d_s_prev = nullptr; }
    if (d_s_first)           { cudaFree(d_s_first);           d_s_first = nullptr; }
    if (d_tok_vel)           { cudaFree(d_tok_vel);           d_tok_vel = nullptr; }
    if (d_halt_eps_by_pass)  { cudaFree(d_halt_eps_by_pass);  d_halt_eps_by_pass = nullptr; }
    if (h_tok_vel_pinned)    { cudaFreeHost(h_tok_vel_pinned); h_tok_vel_pinned = nullptr; }
    if (d_s_hat)             { cudaFree(d_s_hat);             d_s_hat = nullptr; }
    if (d_work_buf)          { cudaFree(d_work_buf);          d_work_buf = nullptr; }
    d_delta = nullptr;
    d_cat_bf16 = nullptr;
    if (d_cat_f32)           { cudaFree(d_cat_f32);           d_cat_f32 = nullptr; }
    if (d_mid_f32)           { cudaFree(d_mid_f32);           d_mid_f32 = nullptr; }
    if (d_mid_bf16)          { cudaFree(d_mid_bf16);          d_mid_bf16 = nullptr; }
    if (d_mid_f32_s2)        { cudaFree(d_mid_f32_s2);        d_mid_f32_s2 = nullptr; }
    if (d_mid_bf16_s2)       { cudaFree(d_mid_bf16_s2);       d_mid_bf16_s2 = nullptr; }
    if (d_cat_bf16_s2)       { cudaFree(d_cat_bf16_s2);       d_cat_bf16_s2 = nullptr; }
    if (d_delta_s2)          { cudaFree(d_delta_s2);          d_delta_s2 = nullptr; }
    arena_bytes = 0;
    stacked_a_bytes = 0;
    merged_tiny_bytes = 0;
    scratch_bytes = 0;
    s2_scratch_bytes = 0;
    scratch_cap_m = 0;
    s2_scratch_cap_m = 0;
    max_scratch_limit_m = kLoopInitScratchM;
    s2_max_in_dim = 0;
    s2_max_out_dim = 0;
    loaded = false;
    trained_max_passes = 1;
    max_passes = 1;
    default_passes = 1;
    halt_eps = 0.0f;
    use_per_pass_halt_eps = false;
    for (int32_t p = 0; p < kWeitzmanMaxT; ++p) halt_eps_by_pass[p] = 0.0f;
    active_lora_scale = 1.0f;
    mixers.clear();
    coda_loras.clear();
    for (int h = 0; h < kMaxLoopHorizons; ++h) {
      horizons[h].valid = false;
      horizons[h].num_passes = 0;
      for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        horizons[h].extra_pass[ep] = PassParams{};
      }
    }
  }

  ~LoopPackRuntime() { cleanup(); }

  inline bool has_mixer(int32_t il) const {
    return il >= 0 && il < static_cast<int32_t>(mixers.size()) && mixers[static_cast<size_t>(il)].active;
  }

  // [Wave 16-C] PLT Zero-VRAM Weight-Tying + LOOM Contractive Pass Scaling (T = 1..8)
  static inline float loom_pass_gamma(int32_t pass_idx) {
    // gamma_p = sqrt(2 / p) for p >= 2 (exact 1.0f at p = 0, 1, 2 -> 100% bit-identical for T <= 3!)
    // p=3: 0.8165, p=4: 0.7071, p=5: 0.6325, p=6: 0.5774, p=7: 0.5345 -> guarantees rho(J_loop) < 1
    return (pass_idx > 2) ? std::sqrt(2.0f / static_cast<float>(pass_idx)) : 1.0f;
  }

  inline int32_t num_state_slots() const {
    if (!loaded || trained_max_passes < 2) return 0;
    return std::min<int32_t>(trained_max_passes - 1, kMaxLoopStateSlots);
  }

  inline int32_t resolve_horizon_idx(int32_t T) const {
    const int32_t eff_t = std::min<int32_t>(T, trained_max_passes);
    return eff_t - 2;
  }

  inline int32_t resolve_weight_ep(int32_t pass_idx) const {
    const int32_t max_ep = std::min<int32_t>(
        kMaxTrainedPasses - 1, std::max<int32_t>(0, trained_max_passes - 2));
    return std::min<int32_t>(pass_idx - 1, max_ep);
  }

  inline int32_t resolve_state_ep(int32_t pass_idx) const {
    const int32_t max_ep = std::max<int32_t>(0, num_state_slots() - 1);
    return std::min<int32_t>(pass_idx - 1, max_ep);
  }

  inline void set_active_pass_scale(int32_t pass_idx) {
    active_lora_scale = (pass_idx > 2) ? loom_pass_gamma(pass_idx) : 1.0f;
  }

  inline bool supports_passes(int32_t T) const {
    if (T <= 1) return true;
    if (!loaded || T > kMaxLoopT) return false;
    const int32_t h = resolve_horizon_idx(T);
    return (h >= 0 && h < kMaxLoopHorizons && horizons[h].valid);
  }

  inline int32_t clamp_passes(int32_t T) const {
    if (!loaded || T <= 1) return 1;
    if (T > max_passes) T = max_passes;
    while (T > 1 && !supports_passes(T)) --T;
    return std::max<int32_t>(1, T);
  }

  inline float effective_halt_eps_for_pass(int32_t pass_idx) const {
    if (use_per_pass_halt_eps && pass_idx >= 1 && pass_idx < kWeitzmanMaxT) {
      return halt_eps_by_pass[pass_idx];
    }
    return halt_eps;
  }

  inline bool has_positive_per_pass_halt_eps(int32_t T) const {
    const int32_t p_hi = std::min<int32_t>(T - 2, kWeitzmanMaxT - 1);
    for (int32_t p = 1; p <= p_hi; ++p) {
      if (halt_eps_by_pass[p] > 0.0f && std::isfinite(halt_eps_by_pass[p])) return true;
    }
    return false;
  }

  inline bool set_per_pass_halt_eps(bool enabled, const float* eps_8) {
    halt_eps_by_pass[0] = 0.0f;  // Strict Pass-1 invariance
    for (int32_t p = 1; p < kWeitzmanMaxT; ++p) {
      const float v = (eps_8 != nullptr) ? eps_8[p] : 0.0f;
      halt_eps_by_pass[p] = (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
    }
    use_per_pass_halt_eps = enabled;
    if (d_halt_eps_by_pass != nullptr) {
      if (cudaMemcpy(d_halt_eps_by_pass, halt_eps_by_pass,
                     static_cast<size_t>(kWeitzmanMaxT) * sizeof(float),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
      }
    }
    return true;
  }

  inline bool adaptive_halt_active(int32_t T) const {
    if (!loaded || T <= 3) return false;
    if (use_per_pass_halt_eps) return has_positive_per_pass_halt_eps(T);
    return halt_eps > 0.0f;
  }

  inline const LoopLayerLoras* get_layer_loras(int32_t T, int32_t pass_idx, int32_t il) const {
    if (!loaded || T <= 1 || il < 0 || il >= n_layers) return nullptr;
    if (pass_idx >= 1) {
      const int32_t h  = resolve_horizon_idx(T);
      const int32_t ep = resolve_weight_ep(pass_idx);
      if (h < 0 || h >= kMaxLoopHorizons || !horizons[h].valid) return nullptr;
      if (ep < 0 || ep >= kMaxLoopExtraPasses || !horizons[h].extra_pass[ep].valid) return nullptr;
      const auto& ll = horizons[h].extra_pass[ep].core_loras[static_cast<size_t>(il)];
      return ll.any_active ? &ll : nullptr;
    }
    if (il >= coda_start && il < coda_start + coda_lora_layers) {
      const auto& ll = coda_loras[static_cast<size_t>(il)];
      return ll.any_active ? &ll : nullptr;
    }
    return nullptr;
  }

  inline const RawMatrixDesc* get_merged_tiny(const LoopLayerLoras* ll, LoopProj proj) const {
    // When active_lora_scale != 1.0f (LOOM damped p>=3), bypass unscaled W_base+B@A merged weights
    // so ssm_beta/ssm_alpha/ffn_gate_inp automatically apply gamma_p-scaled LoRA deltas!
    return (ll && active_lora_scale == 1.0f) ? ll->get_merged(proj) : nullptr;
  }

  inline const RawMatrixDesc* get_merged_tiny(int32_t T, int32_t pass_idx, int32_t il, LoopProj proj) const {
    return get_merged_tiny(get_layer_loras(T, pass_idx, il), proj);
  }

  inline bool has_merged_tiny_pair(const LoopLayerLoras* ll, LoopProj p0, LoopProj p1) const {
    return ll != nullptr && active_lora_scale == 1.0f &&
           ll->get_merged(p0) != nullptr && ll->get_merged(p1) != nullptr;
  }

  // Lazily grow Lane-1 prefill scratch buffers ONLY when T >= 2 needs M > scratch_cap_m.
  // NEVER call inside an active CUDA Graph capture! Returns false on error/capture violation.
  // Sets *out_reallocated = true iff GPU pointers changed (caller should invalidate cached loop/prefill graphs).
  bool ensure_scratch_cap(int32_t need_m, cudaStream_t stream, bool* out_reallocated = nullptr) {
    if (out_reallocated) *out_reallocated = false;
    if (!loaded || need_m <= scratch_cap_m) return true;
    if (stream != nullptr) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        fprintf(stderr, "[STRATA-LOOP] ERROR: ensure_scratch_cap(%d) called inside CUDA Graph capture!\n", need_m);
        return false;
      }
      cudaStreamSynchronize(stream);
    }
    if (s2_stream != nullptr && s2_stream != stream) {
      cudaStreamSynchronize(s2_stream);
    }

    int32_t new_cap = (need_m <= 256) ? 256 : ((need_m + 511) & ~511);
    if (max_scratch_limit_m > 0 && need_m <= max_scratch_limit_m && new_cap > max_scratch_limit_m) {
      new_cap = max_scratch_limit_m;
    }
    if (new_cap < need_m) new_cap = need_m;

    const size_t b_hc_f32   = static_cast<size_t>(new_cap) * static_cast<size_t>(hc_dim) * sizeof(float);
    const size_t b_del_f32  = static_cast<size_t>(new_cap) * static_cast<size_t>(max_lora_out_dim) * sizeof(float);
    const size_t b_cat_bf16 = static_cast<size_t>(new_cap) * static_cast<size_t>(2 * hc_dim) * sizeof(__nv_bfloat16);
    const size_t b_work     = std::max(b_del_f32, b_cat_bf16);
    const size_t b_mid_f32  = static_cast<size_t>(new_cap) * static_cast<size_t>(max_rank) * sizeof(float);
    const size_t b_mid_bf16 = static_cast<size_t>(new_cap) * static_cast<size_t>(max_rank) * sizeof(__nv_bfloat16);

    float*         n_anchor   = nullptr;
    float*         n_s_prev   = nullptr;
    float*         n_s_first  = nullptr;
    float*         n_s_hat    = nullptr;
    void*          n_work     = nullptr;
    float*         n_mid_f32  = nullptr;
    __nv_bfloat16* n_mid_bf16 = nullptr;
    if (cudaMalloc(&n_anchor, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&n_s_prev, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&n_s_first, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&n_s_hat, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&n_work, b_work) != cudaSuccess ||
        cudaMalloc(&n_mid_f32, b_mid_f32) != cudaSuccess ||
        cudaMalloc(&n_mid_bf16, b_mid_bf16) != cudaSuccess) {
      if (n_anchor)   cudaFree(n_anchor);
      if (n_s_prev)   cudaFree(n_s_prev);
      if (n_s_first)  cudaFree(n_s_first);
      if (n_s_hat)    cudaFree(n_s_hat);
      if (n_work)     cudaFree(n_work);
      if (n_mid_f32)  cudaFree(n_mid_f32);
      if (n_mid_bf16) cudaFree(n_mid_bf16);
      fprintf(stderr, "[STRATA-LOOP] ERROR: ensure_scratch_cap(%d -> %d) OOM\n", scratch_cap_m, new_cap);
      return false;
    }
    if (d_anchor)   cudaFree(d_anchor);
    if (d_s_prev)   cudaFree(d_s_prev);
    if (d_s_first)  cudaFree(d_s_first);
    if (d_s_hat)    cudaFree(d_s_hat);
    if (d_work_buf) cudaFree(d_work_buf);
    if (d_mid_f32)  cudaFree(d_mid_f32);
    if (d_mid_bf16) cudaFree(d_mid_bf16);

    const int32_t old_cap = scratch_cap_m;
    d_anchor   = n_anchor;
    d_s_prev   = n_s_prev;
    d_s_first  = n_s_first;
    d_s_hat    = n_s_hat;
    d_work_buf = n_work;
    d_delta    = static_cast<float*>(d_work_buf);
    d_cat_bf16 = static_cast<__nv_bfloat16*>(d_work_buf);
    d_mid_f32  = n_mid_f32;
    d_mid_bf16 = n_mid_bf16;
    scratch_cap_m = new_cap;
    const size_t b_cat_f32 = static_cast<size_t>(kLoopSmallMMax) * static_cast<size_t>(2 * hc_dim) * sizeof(float);
    scratch_bytes = b_hc_f32 * 4 + b_work + b_cat_f32 + b_mid_f32 + b_mid_bf16;
    if (out_reallocated) *out_reallocated = true;
    fprintf(stderr, "[STRATA-LOOP] Grew lazy prefill scratch cap_m %d -> %d (%.1f MiB)\n",
            old_cap, new_cap, scratch_bytes / (1024.0 * 1024.0));
    return true;
  }

  // Precompute exact FP32 merged weights W_merged = W_base + B_eff @ A once at load time
  // for tiny dense projections (ssm_beta, ssm_alpha, ffn_gate_inp) when W_base is F32/F16/BF16.
  // Eliminates 100% of LoRA kernel launches & scratch reads for those projections!
  bool build_merged_tiny_weights(
      const std::vector<const RawMatrixDesc*>& base_ssm_beta,
      const std::vector<const RawMatrixDesc*>& base_ssm_alpha,
      const std::vector<const RawMatrixDesc*>& base_ffn_gate_inp,
      cudaStream_t stream) {
    if (!loaded) return false;
    if (d_merged_tiny_arena) {
      cudaFree(d_merged_tiny_arena);
      d_merged_tiny_arena = nullptr;
      merged_tiny_bytes = 0;
    }
    auto clear_ll = [](LoopLayerLoras& ll) {
      for (int s = 0; s < LT_COUNT; ++s) {
        ll.merged_tiny[s] = RawMatrixDesc{};
        ll.has_merged_tiny[s] = false;
      }
    };
    for (auto& ll : coda_loras) clear_ll(ll);
    for (int h = 0; h < kMaxLoopHorizons; ++h) {
      if (!horizons[h].valid) continue;
      for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        if (!horizons[h].extra_pass[ep].valid) continue;
        for (auto& ll : horizons[h].extra_pass[ep].core_loras) clear_ll(ll);
      }
    }

    static const bool merge_tiny_en = []() {
      const char* ev = getenv("STRATA_LOOP_MERGE_TINY");
      return !(ev && ev[0] == '0');
    }();
    if (!merge_tiny_en) return true;

    struct MergeJob {
      LoopLayerLoras* ll = nullptr;
      int32_t slot = 0;
      LoopProj proj = LP_SSM_BETA;
      const RawMatrixDesc* base = nullptr;
      size_t byte_off = 0;
    };
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    const LoopProj tiny_projs[LT_COUNT] = {LP_SSM_BETA, LP_SSM_ALPHA, LP_FFN_GATE_INP};
    auto get_base = [&](int32_t slot, int32_t il) -> const RawMatrixDesc* {
      const auto& vec = (slot == LT_SSM_BETA) ? base_ssm_beta
                      : ((slot == LT_SSM_ALPHA) ? base_ssm_alpha : base_ffn_gate_inp);
      if (il < 0 || static_cast<size_t>(il) >= vec.size()) return nullptr;
      return vec[static_cast<size_t>(il)];
    };

    std::vector<MergeJob> jobs;
    size_t total_bytes = 0;
    auto collect_ll = [&](LoopLayerLoras& ll, int32_t il) {
      if (!ll.any_active) return;
      for (int32_t s = 0; s < LT_COUNT; ++s) {
        const LoopProj p = tiny_projs[s];
        const auto& lp = ll.projs[p];
        if (!lp.active() || lp.out_dim > 512) continue;
        const RawMatrixDesc* base = get_base(s, il);
        if (!base || !base->ptr) continue;
        if (base->qtype != GGML_F32 && base->qtype != GGML_F16 && base->qtype != GGML_BF16) continue;
        if (base->rows != lp.out_dim || base->cols != lp.in_dim) continue;
        const size_t nb = static_cast<size_t>(lp.out_dim) * static_cast<size_t>(lp.in_dim) * sizeof(float);
        jobs.push_back(MergeJob{&ll, s, p, base, total_bytes});
        total_bytes = align256(total_bytes + nb);
      }
    };
    for (int32_t il = coda_start; il < coda_start + coda_lora_layers && il < n_layers; ++il) {
      collect_ll(coda_loras[static_cast<size_t>(il)], il);
    }
    for (int h = 0; h < kMaxLoopHorizons; ++h) {
      if (!horizons[h].valid) continue;
      for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        if (!horizons[h].extra_pass[ep].valid) continue;
        auto& cl = horizons[h].extra_pass[ep].core_loras;
        for (int32_t il = core_start; il < core_end && il < n_layers; ++il) {
          collect_ll(cl[static_cast<size_t>(il)], il);
        }
      }
    }
    if (jobs.empty() || total_bytes == 0) return true;

    if (cudaMalloc(&d_merged_tiny_arena, total_bytes) != cudaSuccess) {
      fprintf(stderr, "[STRATA-LOOP] WARN: cudaMalloc(%.1f MiB) failed for merged tiny weights; falling back to LoRA\n",
              total_bytes / (1024.0 * 1024.0));
      d_merged_tiny_arena = nullptr;
      return false;
    }
    merged_tiny_bytes = total_bytes;

    for (const auto& j : jobs) {
      const auto& lp = j.ll->projs[j.proj];
      float* dst = reinterpret_cast<float*>(d_merged_tiny_arena + j.byte_off);
      const dim3 grid(static_cast<uint32_t>((lp.in_dim + 255) / 256), static_cast<uint32_t>(lp.out_dim));
      if (j.base->qtype == GGML_F32) {
        k_loop_merge_tiny_f32<0><<<grid, 256, 0, stream>>>(
            j.base->ptr, j.base->row_bytes, lp.a, lp.b_eff, dst, lp.out_dim, lp.in_dim, lp.rank);
      } else if (j.base->qtype == GGML_F16) {
        k_loop_merge_tiny_f32<1><<<grid, 256, 0, stream>>>(
            j.base->ptr, j.base->row_bytes, lp.a, lp.b_eff, dst, lp.out_dim, lp.in_dim, lp.rank);
      } else if (j.base->qtype == GGML_BF16 && j.base->p5_bf16_active != 0u) {
        k_loop_merge_tiny_f32<3><<<grid, 256, 0, stream>>>(
            j.base->ptr, j.base->row_bytes, lp.a, lp.b_eff, dst, lp.out_dim, lp.in_dim, lp.rank,
            j.base->rows, j.base->p5_bf16_per_row, j.base->p5_bf16_base_exp);
      } else {
        k_loop_merge_tiny_f32<2><<<grid, 256, 0, stream>>>(
            j.base->ptr, j.base->row_bytes, lp.a, lp.b_eff, dst, lp.out_dim, lp.in_dim, lp.rank);
      }
      RawMatrixDesc md{};
      md.qtype = GGML_F32;
      md.rows = lp.out_dim;
      md.cols = lp.in_dim;
      md.row_bytes = lp.in_dim * static_cast<int32_t>(sizeof(float));
      md.ptr = reinterpret_cast<const uint8_t*>(dst);
      j.ll->merged_tiny[j.slot] = md;
      j.ll->has_merged_tiny[j.slot] = true;
    }
    if (stream != nullptr) cudaStreamSynchronize(stream);
    else cudaDeviceSynchronize();
    fprintf(stderr, "[STRATA-LOOP] Precomputed %zu merged FP32 tiny projections (%.1f MiB)\n",
            jobs.size(), merged_tiny_bytes / (1024.0 * 1024.0));
    return true;
  }

  // Execute exact FP32 merged tiny projection (single, e.g. ffn_gate_inp)
  template <int XKind>
  inline void run_merged_tiny(
      const RawMatrixDesc* w_merged,
      const void* x_ptr, float* y_ptr, int32_t M, cudaStream_t stream) const {
    if (!w_merged || !w_merged->ptr || !x_ptr || !y_ptr || M <= 0) return;
    const float* w0 = reinterpret_cast<const float*>(w_merged->ptr);
    if (M <= kLoopSmallMMax) {
      k_loop_merged_f32_dual_gemv<XKind><<<static_cast<uint32_t>(w_merged->rows), 128, 0, stream>>>(
          w0, w_merged->rows, y_ptr, nullptr, 0, nullptr, x_ptr, M, w_merged->cols);
    } else {
      const dim3 grid(static_cast<uint32_t>((w_merged->rows + 63) / 64), static_cast<uint32_t>((M + 63) / 64));
      k_loop_merged_f32_dual_gemm<XKind><<<grid, 128, 0, stream>>>(
          w0, w_merged->rows, y_ptr, nullptr, 0, nullptr, x_ptr, M, w_merged->cols);
    }
  }

  // Execute fused exact FP32 merged tiny projection pair (e.g. ssm_beta + ssm_alpha in 1 launch!)
  template <int XKind>
  inline void run_merged_tiny_dual(
      const LoopLayerLoras* ll, LoopProj p0, LoopProj p1,
      const void* x_ptr, float* y0, float* y1, int32_t M, cudaStream_t stream) const {
    if (!ll || !x_ptr || !y0 || !y1 || M <= 0) return;
    const RawMatrixDesc* m0 = ll->get_merged(p0);
    const RawMatrixDesc* m1 = ll->get_merged(p1);
    if (!m0 || !m1 || m0->cols != m1->cols) return;
    const float* w0 = reinterpret_cast<const float*>(m0->ptr);
    const float* w1 = reinterpret_cast<const float*>(m1->ptr);
    const int32_t N_tot = m0->rows + m1->rows;
    if (M <= kLoopSmallMMax) {
      k_loop_merged_f32_dual_gemv<XKind><<<static_cast<uint32_t>(N_tot), 128, 0, stream>>>(
          w0, m0->rows, y0, w1, m1->rows, y1, x_ptr, M, m0->cols);
    } else {
      const dim3 grid(static_cast<uint32_t>((N_tot + 63) / 64), static_cast<uint32_t>((M + 63) / 64));
      k_loop_merged_f32_dual_gemm<XKind><<<grid, 128, 0, stream>>>(
          w0, m0->rows, y0, w1, m1->rows, y1, x_ptr, M, m0->cols);
    }
  }

  // Load pack from directory containing `loop_pack.bin` + `manifest.json`.
  bool load_from_dir(const char* dir, int32_t model_n_layers, int32_t model_hc_count,
                     int32_t model_hidden, int32_t scratch_max_m) {
    cleanup();
    if (!dir || !dir[0]) return false;
    dir_path = dir;
    while (!dir_path.empty() && dir_path.back() == '/') dir_path.pop_back();
    const std::string bin_path = dir_path + "/loop_pack.bin";
    const std::string man_path = dir_path + "/manifest.json";

    // 1. Read loop_pack.bin header + full bytes
    std::ifstream bf(bin_path, std::ios::binary | std::ios::ate);
    if (!bf.is_open()) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: cannot open %s\n", bin_path.c_str());
      return false;
    }
    const std::streamsize bin_sz = bf.tellg();
    if (bin_sz < static_cast<std::streamsize>(sizeof(NeutrLoopHeader))) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: %s too small (%lld bytes)\n", bin_path.c_str(), static_cast<long long>(bin_sz));
      return false;
    }
    bf.seekg(0, std::ios::beg);
    std::vector<uint8_t> h_bin(static_cast<size_t>(bin_sz));
    if (!bf.read(reinterpret_cast<char*>(h_bin.data()), bin_sz)) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: failed reading %s\n", bin_path.c_str());
      return false;
    }
    bf.close();
#ifdef __linux__
    {
      int lfd = ::open(bin_path.c_str(), O_RDONLY);
      if (lfd >= 0) { (void)posix_fadvise(lfd, 0, 0, POSIX_FADV_DONTNEED); ::close(lfd); }
    }
#endif
    memcpy(&hdr, h_bin.data(), sizeof(NeutrLoopHeader));
    if (memcmp(hdr.magic, "NTLP", 4) != 0 || hdr.version != kLoopFormatVersion) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: bad NTLP header magic/version (v=%u)\n", hdr.version);
      return false;
    }
    if (static_cast<int32_t>(hdr.n_layers) != model_n_layers ||
        static_cast<int32_t>(hdr.hc_count) != model_hc_count ||
        static_cast<int32_t>(hdr.hidden_size) != model_hidden) {
      fprintf(stderr,
              "[STRATA-LOOP] ERROR: pack arch (layers=%u, hc=%u, H=%u) mismatches model (layers=%d, hc=%d, H=%d)\n",
              hdr.n_layers, hdr.hc_count, hdr.hidden_size, model_n_layers, model_hc_count, model_hidden);
      return false;
    }
    if ((hdr.flags & kLoopFlagGdnPermuted) == 0 || (hdr.flags & kLoopFlagRowMajorGemm) == 0) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: unsupported pack layout flags=0x%x (require GdnPermuted & RowMajorGemm)\n",
              hdr.flags);
      return false;
    }
    if (hdr.align_bytes < 8 || (hdr.align_bytes & (hdr.align_bytes - 1)) != 0 || hdr.tensor_count == 0) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: invalid pack header align_bytes=%u tensor_count=%u\n",
              hdr.align_bytes, hdr.tensor_count);
      return false;
    }
    if (hdr.core_start >= hdr.core_end || hdr.core_end > hdr.n_layers ||
        hdr.coda_start < hdr.core_end || hdr.coda_start + hdr.coda_lora_layers > hdr.n_layers) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: invalid core=[%u,%u) / coda=[%u,+%u) range for n_layers=%u\n",
              hdr.core_start, hdr.core_end, hdr.coda_start, hdr.coda_lora_layers, hdr.n_layers);
      return false;
    }

    // 2. Parse manifest.json
    std::ifstream mf(man_path);
    if (!mf.is_open()) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: cannot open %s\n", man_path.c_str());
      return false;
    }
    std::stringstream ss;
    ss << mf.rdbuf();
    loop_json::Value root;
    if (!loop_json::parse(ss.str(), root) || root.kind != loop_json::Value::JObj) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: failed to parse %s\n", man_path.c_str());
      return false;
    }

    n_layers         = static_cast<int32_t>(hdr.n_layers);
    core_start       = static_cast<int32_t>(hdr.core_start);
    core_end         = static_cast<int32_t>(hdr.core_end);
    coda_start       = static_cast<int32_t>(hdr.coda_start);
    coda_lora_layers = static_cast<int32_t>(hdr.coda_lora_layers);
    hc_count         = static_cast<int32_t>(hdr.hc_count);
    hidden_size      = static_cast<int32_t>(hdr.hidden_size);
    hc_dim           = hc_count * hidden_size;
    entry_rank       = static_cast<int32_t>(hdr.entry_rank);
    mixer_rank       = static_cast<int32_t>(hdr.mixer_rank);
    norm_direct_mult = (hdr.flags & kLoopFlagNormDirect) != 0;
    delta_rms_match  = (hdr.flags & kLoopFlagV4DeltaRms) != 0;
    s_hat_mul_ref_rms = false;
    loop_cd_ref_prev = false;

    if (const auto* mf_v = root.get("model_family")) model_family = mf_v->as_str();
    if (const auto* arch = root.get("architecture")) {
      if (const auto* dm = arch->get("delta_rms_match")) delta_rms_match = dm->as_bool(delta_rms_match);
      if (const auto* shm = arch->get("s_hat_mode")) {
        s_hat_mul_ref_rms = (shm->as_str("rms_match") == "mul_ref_rms");
      }
      if (const auto* cdr = arch->get("loop_cd_ref")) {
        loop_cd_ref_prev = (cdr->as_str("first") == "prev");
      }
    }

    // 3. Upload entire binary arena to GPU in ONE contiguous allocation
    if (cudaMalloc(&d_arena, h_bin.size()) != cudaSuccess) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: cudaMalloc(%.2f MiB) failed for loop_pack.bin\n",
              h_bin.size() / (1024.0 * 1024.0));
      cleanup();
      return false;
    }
    if (cudaMemcpy(d_arena, h_bin.data(), h_bin.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: cudaMemcpy H2D failed for loop_pack.bin\n");
      cleanup();
      return false;
    }
    arena_bytes = h_bin.size();

    auto resolve_tensor = [&](const loop_json::Value* tv, int32_t expect_qtype,
                              int32_t* out_rows = nullptr, int32_t* out_cols = nullptr) -> const void* {
      if (!tv || tv->kind != loop_json::Value::JObj) return nullptr;
      const auto* off_v = tv->get("file_offset");
      const auto* nb_v  = tv->get("nbytes");
      const auto* qt_v  = tv->get("qtype");
      const auto* r_v   = tv->get("rows");
      const auto* c_v   = tv->get("cols");
      if (!off_v || !nb_v || !qt_v || !r_v || !c_v) return nullptr;
      const int64_t off = off_v->as_i64(-1);
      const int64_t nb  = nb_v->as_i64(-1);
      const int32_t qt  = static_cast<int32_t>(qt_v->as_i64(-1));
      const int64_t rows = r_v->as_i64(-1);
      const int64_t cols = c_v->as_i64(-1);
      const int64_t elem_sz = (qt == 0) ? 4LL : ((qt == 30) ? 2LL : 0LL);
      if (qt != expect_qtype || elem_sz == 0 || rows <= 0 || cols <= 0 ||
          off < static_cast<int64_t>(sizeof(NeutrLoopHeader)) || (off & 7LL) != 0 || nb <= 0 ||
          nb != rows * cols * elem_sz ||
          static_cast<uint64_t>(off) > arena_bytes ||
          static_cast<uint64_t>(nb) > arena_bytes - static_cast<uint64_t>(off)) {
        return nullptr;
      }
      if (out_rows) *out_rows = static_cast<int32_t>(rows);
      if (out_cols) *out_cols = static_cast<int32_t>(cols);
      return d_arena + static_cast<size_t>(off);
    };
    auto resolve_hc_vec = [&](const loop_json::Value* tv) -> const float* {
      int32_t r = 0, c = 0;
      const auto* p = static_cast<const float*>(resolve_tensor(tv, 0, &r, &c));
      if (!p || static_cast<int64_t>(r) * static_cast<int64_t>(c) != static_cast<int64_t>(hc_dim)) return nullptr;
      return p;
    };

    const auto* shared = root.get("shared");
    const auto* h_obj  = root.get("horizons");
    if (!shared || shared->kind != loop_json::Value::JObj ||
        !h_obj || h_obj->kind != loop_json::Value::JObj) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: manifest missing shared or horizons object\n");
      cleanup();
      return false;
    }

    // 4. Bind shared WorkspaceEntry
    const auto* we = shared->get("workspace_entry");
    if (!we) { fprintf(stderr, "[STRATA-LOOP] ERROR: missing shared.workspace_entry\n"); cleanup(); return false; }
    int32_t ea_r = 0, ea_c = 0, eb_r = 0, eb_c = 0;
    entry_norm_a = resolve_hc_vec(we->get("norm_a"));
    entry_norm_s = resolve_hc_vec(we->get("norm_s"));
    entry_a = static_cast<const __nv_bfloat16*>(resolve_tensor(we->get("entry_a"), 30, &ea_r, &ea_c));
    entry_b = static_cast<const __nv_bfloat16*>(resolve_tensor(we->get("entry_b"), 30, &eb_r, &eb_c));
    if (!entry_norm_a || !entry_norm_s || !entry_a || !entry_b ||
        ea_c != 2 * hc_dim || eb_r != hc_dim || ea_r != eb_c) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: invalid shared.workspace_entry tensors\n");
      cleanup();
      return false;
    }
    entry_rank = ea_r;
    max_rank = std::max<int32_t>(128, entry_rank);
    max_lora_out_dim = hc_dim;
    s2_max_in_dim = hidden_size;
    s2_max_out_dim = hidden_size;

    // 5. Bind shared CrossPassMixers
    mixers.assign(static_cast<size_t>(n_layers), MixerShared{});
    if (const auto* mix_obj = shared->get("mixers"); mix_obj && mix_obj->kind == loop_json::Value::JObj) {
      for (const auto& kv : mix_obj->oval) {
        const int32_t lid = atoi(kv.first.c_str());
        if (lid < 0 || lid >= n_layers || !kv.second) continue;
        int32_t ma_r = 0, ma_c = 0, mb_r = 0, mb_c = 0;
        MixerShared ms{};
        ms.norm  = resolve_hc_vec(kv.second->get("norm"));
        ms.mix_a = static_cast<const __nv_bfloat16*>(resolve_tensor(kv.second->get("mix_a"), 30, &ma_r, &ma_c));
        ms.mix_b = static_cast<const __nv_bfloat16*>(resolve_tensor(kv.second->get("mix_b"), 30, &mb_r, &mb_c));
        if (!ms.norm || !ms.mix_a || !ms.mix_b || ma_c != hc_dim || mb_r != hc_dim || ma_r != mb_c) {
          fprintf(stderr, "[STRATA-LOOP] ERROR: invalid mixer L%d tensors\n", lid);
          cleanup();
          return false;
        }
        ms.rank = ma_r;
        ms.active = true;
        max_rank = std::max<int32_t>(max_rank, ma_r);
        mixers[static_cast<size_t>(lid)] = ms;
      }
    }

    // 6. Bind shared Core LoRA-A map [layer][proj] -> (ptr, rank, in_dim)
    struct SharedA { const __nv_bfloat16* ptr = nullptr; int32_t rank = 0; int32_t in_dim = 0; };
    std::vector<std::array<SharedA, LP_COUNT>> core_a(static_cast<size_t>(n_layers));
    if (const auto* ca_obj = shared->get("core_lora_a"); ca_obj && ca_obj->kind == loop_json::Value::JObj) {
      for (const auto& lkv : ca_obj->oval) {
        const int32_t lid = atoi(lkv.first.c_str());
        if (lid < 0 || lid >= n_layers || !lkv.second || lkv.second->kind != loop_json::Value::JObj) continue;
        for (const auto& pkv : lkv.second->oval) {
          const int32_t pid = loop_proj_from_name(pkv.first);
          if (pid < 0 || !pkv.second) continue;
          int32_t r = 0, c = 0;
          const auto* ap = static_cast<const __nv_bfloat16*>(resolve_tensor(pkv.second.get(), 30, &r, &c));
          if (!ap) {
            fprintf(stderr, "[STRATA-LOOP] ERROR: invalid core_lora_a L%d.%s\n", lid, pkv.first.c_str());
            cleanup();
            return false;
          }
          core_a[static_cast<size_t>(lid)][static_cast<size_t>(pid)] = SharedA{ap, r, c};
          max_rank = std::max<int32_t>(max_rank, r);
          if (pid == LP_FFN_GATE_SHEXP || pid == LP_FFN_UP_SHEXP || pid == LP_FFN_DOWN_SHEXP) {
            s2_max_in_dim = std::max<int32_t>(s2_max_in_dim, c);
          }
        }
      }
    }

    // 7. Bind shared Coda LoRAs
    coda_loras.assign(static_cast<size_t>(n_layers), LoopLayerLoras{});
    if (const auto* cl_obj = shared->get("coda_loras"); cl_obj && cl_obj->kind == loop_json::Value::JObj) {
      for (const auto& lkv : cl_obj->oval) {
        const int32_t lid = atoi(lkv.first.c_str());
        if (lid < 0 || lid >= n_layers || !lkv.second || lkv.second->kind != loop_json::Value::JObj) continue;
        auto& ll = coda_loras[static_cast<size_t>(lid)];
        for (const auto& pkv : lkv.second->oval) {
          const int32_t pid = loop_proj_from_name(pkv.first);
          if (pid < 0 || !pkv.second) continue;
          int32_t ar = 0, ac = 0, br = 0, bc = 0;
          const auto* ap = static_cast<const __nv_bfloat16*>(resolve_tensor(pkv.second->get("lora_a"), 30, &ar, &ac));
          const auto* bp = static_cast<const __nv_bfloat16*>(resolve_tensor(pkv.second->get("lora_b_eff"), 30, &br, &bc));
          if (!ap || !bp || ar != bc) {
            fprintf(stderr, "[STRATA-LOOP] ERROR: invalid coda_loras L%d.%s\n", lid, pkv.first.c_str());
            cleanup();
            return false;
          }
          ll.projs[pid] = LoopLoraPair{ap, bp, ac, br, ar};
          ll.any_active = true;
          if (pid == LP_FFN_GATE_SHEXP || pid == LP_FFN_UP_SHEXP || pid == LP_FFN_DOWN_SHEXP) {
            ll.any_shexp = true;
            s2_max_in_dim  = std::max<int32_t>(s2_max_in_dim, ac);
            s2_max_out_dim = std::max<int32_t>(s2_max_out_dim, br);
          }
          max_rank = std::max<int32_t>(max_rank, ar);
          max_lora_out_dim = std::max<int32_t>(max_lora_out_dim, br);
        }
      }
    }

    // 8. Bind per-horizon T=2, T=3, ... pass tables
    max_passes = 1;
    for (int32_t T = 2; T <= kMaxLoopT; ++T) {
      const std::string hkey = "T" + std::to_string(T);
      const auto* hv = h_obj->get(hkey);
      if (!hv || hv->kind != loop_json::Value::JObj) continue;
      auto& hp = horizons[T - 2];
      bool all_p_ok = true;
      for (int32_t p = 1; p < T; ++p) {
        const auto* pv = hv->get(std::to_string(p));
        if (!pv || pv->kind != loop_json::Value::JObj) { all_p_ok = false; break; }
        auto& pp = hp.extra_pass[p - 1];
        pp.mixer_gamma_eff.assign(static_cast<size_t>(n_layers), nullptr);
        pp.mixer_one_plus_dkappa.assign(static_cast<size_t>(n_layers), nullptr);
        pp.core_loras.assign(static_cast<size_t>(n_layers), LoopLayerLoras{});

        const auto* pwe = pv->get("workspace_entry");
        if (!pwe) { all_p_ok = false; break; }
        pp.entry_gs_tanh = resolve_hc_vec(pwe->get("gs_tanh"));
        pp.entry_gm_eff  = resolve_hc_vec(pwe->get("gm_eff"));
        if (!pp.entry_gs_tanh || !pp.entry_gm_eff) { all_p_ok = false; break; }

        if (const auto* pmix = pv->get("mixers"); pmix && pmix->kind == loop_json::Value::JObj) {
          for (const auto& mkv : pmix->oval) {
            const int32_t lid = atoi(mkv.first.c_str());
            if (lid < 0 || lid >= n_layers || !mkv.second) continue;
            pp.mixer_gamma_eff[static_cast<size_t>(lid)] =
                resolve_hc_vec(mkv.second->get("gamma_eff"));
            pp.mixer_one_plus_dkappa[static_cast<size_t>(lid)] =
                resolve_hc_vec(mkv.second->get("one_plus_dkappa"));
          }
        }
        // Verify every active mixer layer has its per-pass gates
        for (int32_t lid = core_start; lid < core_end; ++lid) {
          if (mixers[static_cast<size_t>(lid)].active &&
              (!pp.mixer_gamma_eff[static_cast<size_t>(lid)] || !pp.mixer_one_plus_dkappa[static_cast<size_t>(lid)])) {
            all_p_ok = false;
            break;
          }
        }
        if (!all_p_ok) break;

        if (const auto* pb = pv->get("core_lora_b_eff"); pb && pb->kind == loop_json::Value::JObj) {
          for (const auto& lkv : pb->oval) {
            const int32_t lid = atoi(lkv.first.c_str());
            if (lid < 0 || lid >= n_layers || !lkv.second || lkv.second->kind != loop_json::Value::JObj) continue;
            auto& ll = pp.core_loras[static_cast<size_t>(lid)];
            for (const auto& pkv : lkv.second->oval) {
              const int32_t pid = loop_proj_from_name(pkv.first);
              if (pid < 0 || !pkv.second) continue;
              const auto& sa = core_a[static_cast<size_t>(lid)][static_cast<size_t>(pid)];
              int32_t br = 0, bc = 0;
              const auto* bp = static_cast<const __nv_bfloat16*>(resolve_tensor(pkv.second.get(), 30, &br, &bc));
              if (!bp || !sa.ptr || sa.rank != bc) {
                fprintf(stderr, "[STRATA-LOOP] ERROR: invalid %s.p%d core_lora_b_eff L%d.%s\n",
                        hkey.c_str(), p, lid, pkv.first.c_str());
                all_p_ok = false;
                break;
              }
              ll.projs[pid] = LoopLoraPair{sa.ptr, bp, sa.in_dim, br, sa.rank};
              ll.any_active = true;
              if (pid == LP_FFN_GATE_SHEXP || pid == LP_FFN_UP_SHEXP || pid == LP_FFN_DOWN_SHEXP) {
                ll.any_shexp = true;
                s2_max_in_dim  = std::max<int32_t>(s2_max_in_dim, sa.in_dim);
                s2_max_out_dim = std::max<int32_t>(s2_max_out_dim, br);
              }
              max_lora_out_dim = std::max<int32_t>(max_lora_out_dim, br);
            }
            if (!all_p_ok) break;
          }
        }
        if (!all_p_ok) break;
        pp.valid = true;
      }
      if (!all_p_ok) {
        fprintf(stderr, "[STRATA-LOOP] ERROR: horizon %s failed fail-closed validation\n", hkey.c_str());
        cleanup();
        return false;
      }
      hp.valid = true;
      hp.num_passes = T;
      max_passes = std::max<int32_t>(max_passes, T);
    }

    trained_max_passes = max_passes;
    if (trained_max_passes < 2) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: pack contains no valid horizon >= T2\n");
      cleanup();
      return false;
    }
    // [Wave 16-C] PLT zero-VRAM weight-tied unrolling extends T=1..kMaxLoopT (8) on trained T2/T3 packs!
    max_passes = kMaxLoopT;

    // 8b. Build stacked contiguous GPU BF16 A_stack buffers for the 3 shared-input projection groups:
    //     Group 0 (LG_GDN_IN):  [LP_SSM_QKV, LP_SSM_GATE, LP_SSM_BETA, LP_SSM_ALPHA] (prefix -> LG_GDN_QKVZ!)
    //     Group 1 (LG_ATTN_IN): [LP_ATTN_Q, LP_ATTN_K, LP_ATTN_V]
    //     Group 2 (LG_FFN_IN):  [LP_FFN_GATE_SHEXP, LP_FFN_UP_SHEXP, LP_FFN_GATE_INP] (prefix -> LG_SHEXP_PAIR!)
    //     Assembled on host from h_bin and uploaded in ONE contiguous cudaMemcpy (<0.5 ms)!
    {
      auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
      struct BaseLayout { int32_t count; LoopProj projs[4]; };
      const BaseLayout kLayouts[3] = {
        {4, {LP_SSM_QKV, LP_SSM_GATE, LP_SSM_BETA, LP_SSM_ALPHA}},
        {3, {LP_ATTN_Q, LP_ATTN_K, LP_ATTN_V, LP_COUNT}},
        {3, {LP_FFN_GATE_SHEXP, LP_FFN_UP_SHEXP, LP_FFN_GATE_INP, LP_COUNT}},
      };
      struct StackPlan {
        bool is_core = false;
        int32_t lid = 0;
        int32_t gk = 0;
        size_t byte_off = 0;
        LoopStackedGroup grp{};
        const __nv_bfloat16* src_ptrs[4]{};
      };
      std::vector<StackPlan> plans;
      size_t total_stack_bytes = 0;
      auto plan_group = [&](bool is_core, int32_t lid, int32_t gk, auto get_a) {
        const auto& lay = kLayouts[gk];
        StackPlan sp{};
        sp.is_core = is_core;
        sp.lid = lid;
        sp.gk = gk;
        int32_t cur_r = 0;
        int32_t grp_k = 0;
        for (int32_t i = 0; i < lay.count; ++i) {
          const LoopProj p = lay.projs[i];
          const __nv_bfloat16* ap = nullptr;
          int32_t r = 0, k = 0;
          get_a(p, ap, r, k);
          if (!ap || r <= 0 || k <= 0) continue;
          if (grp_k == 0) grp_k = k;
          if (k != grp_k) continue;  // only stack matrices with identical input dim
          const int32_t idx = sp.grp.n_projs++;
          sp.grp.projs[idx] = p;
          sp.grp.rank_off[idx] = cur_r;
          sp.grp.ranks[idx] = r;
          sp.src_ptrs[idx] = ap;
          cur_r += ((r & 7) == 0) ? r : ((r + 7) & ~7);  // keep 16B BF16 alignment for every slice!
        }
        if (sp.grp.n_projs > 0) {
          sp.grp.total_rank = cur_r;
          sp.grp.in_dim = grp_k;
          sp.byte_off = total_stack_bytes;
          const size_t nb = static_cast<size_t>(cur_r) * static_cast<size_t>(grp_k) * sizeof(__nv_bfloat16);
          total_stack_bytes = align256(total_stack_bytes + nb);
          max_rank = std::max<int32_t>(max_rank, cur_r);
          plans.push_back(sp);
        }
      };

      for (int32_t lid = core_start; lid < core_end && lid < n_layers; ++lid) {
        for (int32_t gk = 0; gk < 3; ++gk) {
          plan_group(true, lid, gk, [&](LoopProj p, const __nv_bfloat16*& ap, int32_t& r, int32_t& k) {
            const auto& sa = core_a[static_cast<size_t>(lid)][static_cast<size_t>(p)];
            ap = sa.ptr; r = sa.rank; k = sa.in_dim;
          });
        }
      }
      for (int32_t lid = coda_start; lid < coda_start + coda_lora_layers && lid < n_layers; ++lid) {
        for (int32_t gk = 0; gk < 3; ++gk) {
          plan_group(false, lid, gk, [&](LoopProj p, const __nv_bfloat16*& ap, int32_t& r, int32_t& k) {
            const auto& lp = coda_loras[static_cast<size_t>(lid)].projs[p];
            if (lp.active()) { ap = lp.a; r = lp.rank; k = lp.in_dim; }
          });
        }
      }

      if (total_stack_bytes > 0) {
        if (cudaMalloc(&d_stacked_a_arena, total_stack_bytes) != cudaSuccess) {
          fprintf(stderr, "[STRATA-LOOP] ERROR: cudaMalloc(%.2f MiB) failed for stacked A arena\n",
                  total_stack_bytes / (1024.0 * 1024.0));
          cleanup();
          return false;
        }
        std::vector<uint8_t> h_stacked(total_stack_bytes, 0u);
        for (auto& sp : plans) {
          sp.grp.a_stack = reinterpret_cast<const __nv_bfloat16*>(d_stacked_a_arena + sp.byte_off);
          uint8_t* dst_base = h_stacked.data() + sp.byte_off;
          const size_t row_b = static_cast<size_t>(sp.grp.in_dim) * sizeof(__nv_bfloat16);
          for (int32_t i = 0; i < sp.grp.n_projs; ++i) {
            const size_t src_off = static_cast<size_t>(reinterpret_cast<const uint8_t*>(sp.src_ptrs[i]) - d_arena);
            const size_t copy_b  = static_cast<size_t>(sp.grp.ranks[i]) * row_b;
            const size_t dst_off = static_cast<size_t>(sp.grp.rank_off[i]) * row_b;
            memcpy(dst_base + dst_off, h_bin.data() + src_off, copy_b);
          }
        }
        if (cudaMemcpy(d_stacked_a_arena, h_stacked.data(), total_stack_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
          fprintf(stderr, "[STRATA-LOOP] ERROR: cudaMemcpy H2D failed for stacked A arena\n");
          cleanup();
          return false;
        }
        stacked_a_bytes = total_stack_bytes;

        auto bind_filtered_groups = [](LoopLayerLoras& ll, int32_t gk, const LoopStackedGroup& full) {
          LoopStackedGroup g{};
          g.a_stack = full.a_stack;
          g.in_dim = full.in_dim;
          int32_t max_end = 0;
          for (int32_t i = 0; i < full.n_projs; ++i) {
            if (!ll.has(full.projs[i])) continue;
            const int32_t idx = g.n_projs++;
            g.projs[idx] = full.projs[i];
            g.rank_off[idx] = full.rank_off[i];
            g.ranks[idx] = full.ranks[i];
            const int32_t r_end = full.rank_off[i] + (((full.ranks[i] & 7) == 0) ? full.ranks[i] : ((full.ranks[i] + 7) & ~7));
            if (r_end > max_end) max_end = r_end;
          }
          if (g.n_projs > 0) {
            g.total_rank = max_end;
            ll.groups[gk] = g;
          }
          // Zero-copy prefix groups: LG_GDN_QKVZ from LG_GDN_IN, LG_SHEXP_PAIR from LG_FFN_IN!
          if (gk == LG_GDN_IN) {
            LoopStackedGroup sub{};
            sub.a_stack = full.a_stack;
            sub.in_dim = full.in_dim;
            int32_t sub_end = 0;
            for (int32_t i = 0; i < full.n_projs; ++i) {
              const LoopProj p = full.projs[i];
              if ((p != LP_SSM_QKV && p != LP_SSM_GATE) || !ll.has(p)) continue;
              const int32_t idx = sub.n_projs++;
              sub.projs[idx] = p;
              sub.rank_off[idx] = full.rank_off[i];
              sub.ranks[idx] = full.ranks[i];
              const int32_t r_end = full.rank_off[i] + (((full.ranks[i] & 7) == 0) ? full.ranks[i] : ((full.ranks[i] + 7) & ~7));
              if (r_end > sub_end) sub_end = r_end;
            }
            if (sub.n_projs > 0) {
              sub.total_rank = sub_end;
              ll.groups[LG_GDN_QKVZ] = sub;
            }
          } else if (gk == LG_FFN_IN) {
            LoopStackedGroup sub{};
            sub.a_stack = full.a_stack;
            sub.in_dim = full.in_dim;
            int32_t sub_end = 0;
            for (int32_t i = 0; i < full.n_projs; ++i) {
              const LoopProj p = full.projs[i];
              if ((p != LP_FFN_GATE_SHEXP && p != LP_FFN_UP_SHEXP) || !ll.has(p)) continue;
              const int32_t idx = sub.n_projs++;
              sub.projs[idx] = p;
              sub.rank_off[idx] = full.rank_off[i];
              sub.ranks[idx] = full.ranks[i];
              const int32_t r_end = full.rank_off[i] + (((full.ranks[i] & 7) == 0) ? full.ranks[i] : ((full.ranks[i] + 7) & ~7));
              if (r_end > sub_end) sub_end = r_end;
            }
            if (sub.n_projs > 0) {
              sub.total_rank = sub_end;
              ll.groups[LG_SHEXP_PAIR] = sub;
            }
          }
        };

        for (const auto& sp : plans) {
          if (!sp.is_core) {
            bind_filtered_groups(coda_loras[static_cast<size_t>(sp.lid)], sp.gk, sp.grp);
          } else {
            for (int h = 0; h < kMaxLoopHorizons; ++h) {
              if (!horizons[h].valid) continue;
              for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
                if (!horizons[h].extra_pass[ep].valid) continue;
                bind_filtered_groups(horizons[h].extra_pass[ep].core_loras[static_cast<size_t>(sp.lid)], sp.gk, sp.grp);
              }
            }
          }
        }
      }
    }

    // 9. Lazy scratch allocation: allocate ONLY tiny decode/verify cap (cap_m = 64 -> ~12 MiB) +
    //    isolated Lane-2 copy_stream scratch (s2_cap_m = 128 -> ~1.6 MiB). Prefill grows lazily!
    max_scratch_limit_m = std::max<int32_t>(kLoopInitScratchM, scratch_max_m);
    scratch_cap_m = kLoopInitScratchM;
    s2_scratch_cap_m = kLoopS2ScratchM;
    const size_t b_hc_f32   = static_cast<size_t>(scratch_cap_m) * static_cast<size_t>(hc_dim) * sizeof(float);
    const size_t b_del_f32  = static_cast<size_t>(scratch_cap_m) * static_cast<size_t>(max_lora_out_dim) * sizeof(float);
    const size_t b_cat_f32  = static_cast<size_t>(kLoopSmallMMax) * static_cast<size_t>(2 * hc_dim) * sizeof(float);
    const size_t b_cat_bf16 = static_cast<size_t>(scratch_cap_m) * static_cast<size_t>(2 * hc_dim) * sizeof(__nv_bfloat16);
    const size_t b_work     = std::max(b_del_f32, b_cat_bf16);
    const size_t b_mid_f32  = static_cast<size_t>(scratch_cap_m) * static_cast<size_t>(max_rank) * sizeof(float);
    const size_t b_mid_bf16 = static_cast<size_t>(scratch_cap_m) * static_cast<size_t>(max_rank) * sizeof(__nv_bfloat16);

    const size_t b_s2_mid_f32  = static_cast<size_t>(s2_scratch_cap_m) * static_cast<size_t>(max_rank) * sizeof(float);
    const size_t b_s2_mid_bf16 = static_cast<size_t>(s2_scratch_cap_m) * static_cast<size_t>(max_rank) * sizeof(__nv_bfloat16);
    const size_t b_s2_cat_bf16 = static_cast<size_t>(s2_scratch_cap_m) * static_cast<size_t>(s2_max_in_dim) * sizeof(__nv_bfloat16);
    const size_t b_s2_del_f32  = static_cast<size_t>(s2_scratch_cap_m) * static_cast<size_t>(s2_max_out_dim) * sizeof(float);

    if (cudaMalloc(&d_anchor, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&d_s_prev, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&d_s_first, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&d_s_hat, b_hc_f32) != cudaSuccess ||
        cudaMalloc(&d_work_buf, b_work) != cudaSuccess ||
        cudaMalloc(&d_cat_f32, b_cat_f32) != cudaSuccess ||
        cudaMalloc(&d_mid_f32, b_mid_f32) != cudaSuccess ||
        cudaMalloc(&d_mid_bf16, b_mid_bf16) != cudaSuccess ||
        cudaMalloc(&d_mid_f32_s2, b_s2_mid_f32) != cudaSuccess ||
        cudaMalloc(&d_mid_bf16_s2, b_s2_mid_bf16) != cudaSuccess ||
        cudaMalloc(&d_cat_bf16_s2, b_s2_cat_bf16) != cudaSuccess ||
        cudaMalloc(&d_delta_s2, b_s2_del_f32) != cudaSuccess ||
        cudaMalloc(&d_tok_vel, 256 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_halt_eps_by_pass, static_cast<size_t>(kWeitzmanMaxT) * sizeof(float)) != cudaSuccess) {
      fprintf(stderr, "[STRATA-LOOP] ERROR: failed to allocate initial scratch buffers (cap_m=%d)\n", scratch_cap_m);
      cleanup();
      return false;
    }
    (void)cudaMallocHost(&h_tok_vel_pinned, 256 * sizeof(float));
    d_delta = static_cast<float*>(d_work_buf);
    d_cat_bf16 = static_cast<__nv_bfloat16*>(d_work_buf);
    scratch_bytes = b_hc_f32 * 4 + b_work + b_cat_f32 + b_mid_f32 + b_mid_bf16;
    s2_scratch_bytes = b_s2_mid_f32 + b_s2_mid_bf16 + b_s2_cat_bf16 + b_s2_del_f32;
    const char* ev_scalar_halt = getenv("STRATA_LOOP_HALT_EPS");
    halt_eps = [](const char* ev) -> float {
      if (!ev || !ev[0]) return 0.0f;
      char* endp = nullptr;
      const float v = strtof(ev, &endp);
      return (endp != ev && std::isfinite(v) && v > 0.0f) ? v : 0.0f;
    }(ev_scalar_halt);
    // [Weitzman Pandora's Box] Default-ON certified schedule (WZ-Hyb0.5-ExpDP, min_T=3, Pass-1 invariant).
    // Precedence:
    //   1. NEUTR_WEITZMAN_HALT_EPS=0|false|off|no -> OFF (falls back to STRATA_LOOP_HALT_EPS scalar / 0.0)
    //   2. NEUTR_WEITZMAN_HALT_EPS_VEC set        -> ON with custom parsed schedule (idx 0 = 0.0f)
    //   3. NEUTR_WEITZMAN_HALT_EPS unset & STRATA_LOOP_HALT_EPS set -> OFF (honors explicit scalar)
    //   4. Default startup or NEUTR_WEITZMAN_HALT_EPS=1 without _VEC -> ON with kDefaultWeitzmanHaltEps
    {
      float init_tbl[kWeitzmanMaxT]{};
      const char* ev_vec = getenv("NEUTR_WEITZMAN_HALT_EPS_VEC");
      const bool enable_wz = resolve_weitzman_halt_eps_env(
          getenv("NEUTR_WEITZMAN_HALT_EPS"),
          ev_vec,
          ev_scalar_halt,
          init_tbl);
      (void)set_per_pass_halt_eps(enable_wz, init_tbl);
      if (enable_wz) {
        fprintf(stderr,
                "[STRATA-LOOP] Weitzman per-pass halt_eps ACTIVE (%s): "
                "[0, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f, 0] (set NEUTR_WEITZMAN_HALT_EPS=0 to disable)\n",
                (ev_vec && ev_vec[0]) ? "custom_vec" : "default WZ-Hyb0.5-ExpDP min_T=3",
                init_tbl[1], init_tbl[2], init_tbl[3], init_tbl[4], init_tbl[5], init_tbl[6]);
      }
    }
    active_lora_scale = 1.0f;
    loaded = true;

    int32_t n_mix = 0;
    for (const auto& mx : mixers) if (mx.active) ++n_mix;
    fprintf(stderr,
            "[STRATA-LOOP] Loaded NTLP v%u pack (%s): %.2f MiB weights + %.2f MiB stacked-A + %.1f MiB lazy scratch "
            "(init_cap_m=%d, max_m=%d, s2=%.1f MiB) | core=[%d..%d) coda=[%d..%d) mixers=%d entry_r=%d "
            "trained_T=%d max_T=%d state_slots=%d halt_eps=%.4f delta_rms=%d s_hat=%s\n",
            hdr.version, model_family.c_str(),
            arena_bytes / (1024.0 * 1024.0), stacked_a_bytes / (1024.0 * 1024.0),
            scratch_bytes / (1024.0 * 1024.0), scratch_cap_m, max_scratch_limit_m,
            s2_scratch_bytes / (1024.0 * 1024.0),
            core_start, core_end, coda_start, coda_start + coda_lora_layers,
            n_mix, entry_rank, trained_max_passes, max_passes, num_state_slots(), halt_eps,
            delta_rms_match ? 1 : 0,
            s_hat_mul_ref_rms ? "mul_ref_rms" : "rms_match");
    return true;
  }

  // Helper: Stage-2 small-M BF16 GEMV dispatch reading mid_f32[m, rank_off : rank_off + rank] with stride mid_ld
  template <int YKind, bool Accum>
  static inline void dispatch_gemv_b_strided(
      const __nv_bfloat16* B, const float* mid_f32, void* y_ptr,
      int32_t M, int32_t N, int32_t rank, int32_t mid_ld, int32_t rank_off,
      cudaStream_t stream, float alpha_scale = 1.0f) {
    const bool aligned_b = ((rank & 3) == 0) && (rank <= 256) && ((reinterpret_cast<uintptr_t>(B) & 7u) == 0);
    if (aligned_b && rank >= 64) {
      constexpr int TPR = 16;
      constexpr int RPC = 256 / TPR;
      k_loop_bf16_gemv_b_coalesced<YKind, Accum, TPR><<<dim3((N + RPC - 1) / RPC, M), 256, 0, stream>>>(
          B, mid_f32, y_ptr, N, rank, mid_ld, rank_off, alpha_scale);
    } else if (aligned_b && rank >= 16) {
      constexpr int TPR = 4;
      constexpr int RPC = 256 / TPR;
      k_loop_bf16_gemv_b_coalesced<YKind, Accum, TPR><<<dim3((N + RPC - 1) / RPC, M), 256, 0, stream>>>(
          B, mid_f32, y_ptr, N, rank, mid_ld, rank_off, alpha_scale);
    } else if (aligned_b && rank >= 8) {
      constexpr int TPR = 2;
      constexpr int RPC = 256 / TPR;
      k_loop_bf16_gemv_b_coalesced<YKind, Accum, TPR><<<dim3((N + RPC - 1) / RPC, M), 256, 0, stream>>>(
          B, mid_f32, y_ptr, N, rank, mid_ld, rank_off, alpha_scale);
    } else {
      k_loop_bf16_gemv_b_generic<YKind, Accum><<<dim3((N + 255) / 256, M), 256, 0, stream>>>(
          B, mid_f32, y_ptr, N, rank, mid_ld, rank_off, alpha_scale);
    }
  }

  // Helper: Stage-2 wide-M cuBLAS GemmEx reading strided mid_bf16[M, rank_off : rank_off + rank] (ldb = mid_ld)
  template <int YKind, bool Accum>
  static inline void dispatch_cublas_b_strided(
      const __nv_bfloat16* B, const __nv_bfloat16* mid_bf16, float* delta_buf, void* y_ptr,
      int32_t M, int32_t N, int32_t rank, int32_t mid_ld, int32_t rank_off,
      cublasHandle_t cublas, cudaStream_t stream, float alpha_scale = 1.0f) {
    const float alpha = alpha_scale;
    const float beta0 = 0.0f;
    const float beta_y = Accum ? 1.0f : 0.0f;
    const __nv_bfloat16* mid_slice = mid_bf16 + rank_off;
    if constexpr (YKind == 0) {
      const cublasStatus_t st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          N, M, rank,
          &alpha,
          B, CUDA_R_16BF, rank,
          mid_slice, CUDA_R_16BF, mid_ld,
          &beta_y,
          static_cast<float*>(y_ptr), CUDA_R_32F, N,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[STRATA-LOOP] WARNING: dispatch_cublas_b_strided(f32) failed (status=%d, M=%d, N=%d, r=%d)\n",
                static_cast<int>(st), M, N, rank);
      }
    } else if constexpr (YKind == 2) {
      const cublasStatus_t st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          N, M, rank,
          &alpha,
          B, CUDA_R_16BF, rank,
          mid_slice, CUDA_R_16BF, mid_ld,
          &beta_y,
          static_cast<__nv_bfloat16*>(y_ptr), CUDA_R_16BF, N,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[STRATA-LOOP] WARNING: dispatch_cublas_b_strided(bf16) failed (status=%d, M=%d, N=%d, r=%d)\n",
                static_cast<int>(st), M, N, rank);
      }
    } else {
      // cuBLAS does not support A=BF16, B=BF16, C=FP16 directly; compute F32 into delta_buf then add/store FP16
      const cublasStatus_t st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          N, M, rank,
          &alpha,
          B, CUDA_R_16BF, rank,
          mid_slice, CUDA_R_16BF, mid_ld,
          &beta0,
          delta_buf, CUDA_R_32F, N,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[STRATA-LOOP] WARNING: dispatch_cublas_b_strided(f16) failed (status=%d, M=%d, N=%d, r=%d)\n",
                static_cast<int>(st), M, N, rank);
      } else {
        launch_loop_f32_to_f16_op<Accum>(delta_buf, static_cast<__half*>(y_ptr), static_cast<int64_t>(M) * N, stream);
      }
    }
  }

  // Batched Stage 1 for a stacked shared-input group: computes mid[M, total_rank] = x[M, K] @ A_stack^T
  // Reads x ONCE (and casts x -> BF16 ONCE when M > kLoopSmallMMax and XKind != 2) across 2..4 projections!
  template <int XKind>
  inline void apply_lora_group_stage1(
      const LoopStackedGroup& group,
      const void* x_ptr, int32_t M,
      cublasHandle_t cublas, cudaStream_t stream,
      void* d_mid_override = nullptr,
      bool use_s2_lane = false) const {
    if (!group.active() || !x_ptr || M <= 0) return;
    cublasHandle_t eff_cublas = use_s2_lane ? cublas_s2 : cublas;
    if (M <= kLoopSmallMMax || eff_cublas == nullptr) {
      float* mid_f32_buf = d_mid_override ? static_cast<float*>(d_mid_override)
                                          : (use_s2_lane ? d_mid_f32_s2 : d_mid_f32);
      k_loop_bf16_gemv_a<XKind><<<dim3(group.total_rank, M), 128, 0, stream>>>(
          group.a_stack, x_ptr, mid_f32_buf, group.total_rank, group.in_dim);
      return;
    }
    const __nv_bfloat16* x_bf16 = nullptr;
    if constexpr (XKind == 2) {
      x_bf16 = static_cast<const __nv_bfloat16*>(x_ptr);
    } else {
      __nv_bfloat16* cat_buf = use_s2_lane ? d_cat_bf16_s2 : d_cat_bf16;
      launch_loop_cast_to_bf16<XKind>(x_ptr, cat_buf, static_cast<int64_t>(M) * group.in_dim, stream);
      x_bf16 = cat_buf;
    }
    __nv_bfloat16* mid_bf16_buf = d_mid_override ? static_cast<__nv_bfloat16*>(d_mid_override)
                                                 : (use_s2_lane ? d_mid_bf16_s2 : d_mid_bf16);
    const float alpha = 1.0f, beta0 = 0.0f;
    // Note: Do NOT call cublasSetStream — main cublas is bound to engine->stream, cublas_s2 to copy_stream!
    const cublasStatus_t st = cublasGemmEx(
        eff_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        group.total_rank, M, group.in_dim,
        &alpha,
        group.a_stack, CUDA_R_16BF, group.in_dim,
        x_bf16, CUDA_R_16BF, group.in_dim,
        &beta0,
        mid_bf16_buf, CUDA_R_16BF, group.total_rank,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "[STRATA-LOOP] WARNING: apply_lora_group_stage1 cublasGemmEx failed (status=%d, use_s2=%d, M=%d, R=%d, K=%d)\n",
              static_cast<int>(st), use_s2_lane ? 1 : 0, M, group.total_rank, group.in_dim);
    }
  }

  // Batched Stage 2 for projection `idx_in_group` reading strided slice from Stage-1 mid buffer!
  template <int YKind, bool Accum = true>
  inline void apply_lora_group_stage2(
      const LoopLayerLoras* ll, const LoopStackedGroup& group, int32_t idx_in_group,
      void* y_ptr, int32_t M,
      cublasHandle_t cublas, cudaStream_t stream,
      const void* d_mid_override = nullptr,
      bool use_s2_lane = false) const {
    if (!ll || !group.active() || idx_in_group < 0 || idx_in_group >= group.n_projs || !y_ptr || M <= 0) return;
    const auto& lp = ll->projs[group.projs[idx_in_group]];
    if (!lp.active()) return;
    const int32_t r_off = group.rank_off[idx_in_group];
    const int32_t r_len = group.ranks[idx_in_group];
    cublasHandle_t eff_cublas = use_s2_lane ? cublas_s2 : cublas;
    const float sc = active_lora_scale;
    if (M <= kLoopSmallMMax || eff_cublas == nullptr) {
      const float* mid_f32_buf = d_mid_override ? static_cast<const float*>(d_mid_override)
                                                : (use_s2_lane ? d_mid_f32_s2 : d_mid_f32);
      dispatch_gemv_b_strided<YKind, Accum>(
          lp.b_eff, mid_f32_buf, y_ptr, M, lp.out_dim, r_len, group.total_rank, r_off, stream, sc);
    } else {
      const __nv_bfloat16* mid_bf16_buf = d_mid_override ? static_cast<const __nv_bfloat16*>(d_mid_override)
                                                         : (use_s2_lane ? d_mid_bf16_s2 : d_mid_bf16);
      float* delta_buf = use_s2_lane ? d_delta_s2 : d_delta;
      dispatch_cublas_b_strided<YKind, Accum>(
          lp.b_eff, mid_bf16_buf, delta_buf, y_ptr, M, lp.out_dim, r_len, group.total_rank, r_off, eff_cublas, stream, sc);
    }
  }

  template <int YKind, bool Accum = true>
  inline void apply_lora_group_stage2_proj(
      const LoopLayerLoras* ll, const LoopStackedGroup& group, LoopProj proj,
      void* y_ptr, int32_t M,
      cublasHandle_t cublas, cudaStream_t stream,
      const void* d_mid_override = nullptr,
      bool use_s2_lane = false) const {
    const int32_t idx = group.find_proj(proj);
    if (idx >= 0) {
      apply_lora_group_stage2<YKind, Accum>(ll, group, idx, y_ptr, M, cublas, stream, d_mid_override, use_s2_lane);
    }
  }

  // Convenience batched helper for (LP_FFN_GATE_SHEXP, LP_FFN_UP_SHEXP) sharing d_mixed.
  // When use_s2_lane == true (overlap_shexp on copy_stream), uses isolated _s2 scratch & cublas_s2 (0 races!).
  template <int XKind, int YKind = 0>
  inline void apply_lora_pair_shexp(
      const LoopLayerLoras* ll,
      const void* x_ptr, void* y_gate, void* y_up, int32_t M,
      cublasHandle_t cublas, cudaStream_t stream,
      bool use_s2_lane = false) const {
    if (!ll || !x_ptr || M <= 0) return;
    const auto& grp = ll->groups[LG_SHEXP_PAIR];
    if (grp.active()) {
      apply_lora_group_stage1<XKind>(grp, x_ptr, M, cublas, stream, nullptr, use_s2_lane);
      apply_lora_group_stage2_proj<YKind, true>(ll, grp, LP_FFN_GATE_SHEXP, y_gate, M, cublas, stream, nullptr, use_s2_lane);
      apply_lora_group_stage2_proj<YKind, true>(ll, grp, LP_FFN_UP_SHEXP,   y_up,   M, cublas, stream, nullptr, use_s2_lane);
    } else {
      apply_lora<XKind, YKind>(ll, LP_FFN_GATE_SHEXP, x_ptr, y_gate, M, cublas, stream, use_s2_lane);
      apply_lora<XKind, YKind>(ll, LP_FFN_UP_SHEXP,   x_ptr, y_up,   M, cublas, stream, use_s2_lane);
    }
  }

  // Generic low-rank BF16 dispatch: y (+)= B[N, rank] @ (A[rank, K] @ x[M, K])
  // XKind: 0 = F32, 1 = FP16, 2 = BF16
  // YKind: 0 = F32, 1 = FP16, 2 = BF16
  template <int XKind, int YKind, bool Accum>
  inline void run_lowrank_bf16(
      const __nv_bfloat16* A, const __nv_bfloat16* B,
      const void* x_ptr, void* y_ptr,
      int32_t M, int32_t K, int32_t N, int32_t rank,
      cublasHandle_t cublas, cudaStream_t stream,
      bool use_s2_lane = false,
      float alpha_scale = 1.0f) const {
    if (M <= 0 || K <= 0 || N <= 0 || rank <= 0 || !A || !B || !x_ptr || !y_ptr) return;

    cublasHandle_t eff_cublas = use_s2_lane ? cublas_s2 : cublas;
    if (M <= kLoopSmallMMax || eff_cublas == nullptr) {
      float* mid_f32_buf = use_s2_lane ? d_mid_f32_s2 : d_mid_f32;
      k_loop_bf16_gemv_a<XKind><<<dim3(rank, M), 128, 0, stream>>>(A, x_ptr, mid_f32_buf, rank, K);
      dispatch_gemv_b_strided<YKind, Accum>(B, mid_f32_buf, y_ptr, M, N, rank, rank, 0, stream, alpha_scale);
      return;
    }

    // Wide-M prefill path: Blackwell BF16 Tensor Cores via cublasGemmEx (FP32 accum)
    const __nv_bfloat16* x_bf16 = nullptr;
    if constexpr (XKind == 2) {
      x_bf16 = static_cast<const __nv_bfloat16*>(x_ptr);
    } else {
      __nv_bfloat16* cat_buf = use_s2_lane ? d_cat_bf16_s2 : d_cat_bf16;
      launch_loop_cast_to_bf16<XKind>(x_ptr, cat_buf, static_cast<int64_t>(M) * K, stream);
      x_bf16 = cat_buf;
    }

    // Note: Do NOT call cublasSetStream(cublas, stream) here — main cublas is already bound to
    // engine->stream with its 32 MiB user workspace, and cublas_s2 is bound to copy_stream!
    const float alpha = 1.0f;
    const float beta0 = 0.0f;
    __nv_bfloat16* mid_bf16_buf = use_s2_lane ? d_mid_bf16_s2 : d_mid_bf16;
    float*         delta_buf    = use_s2_lane ? d_delta_s2    : d_delta;

    // Stage 1: mid_bf16[M, rank] = x_bf16[M, K] @ A[rank, K]^T
    const cublasStatus_t st1 = cublasGemmEx(
        eff_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rank, M, K,
        &alpha,
        A, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta0,
        mid_bf16_buf, CUDA_R_16BF, rank,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st1 != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "[STRATA-LOOP] WARNING: run_lowrank_bf16 stage1 cublasGemmEx failed (status=%d, use_s2=%d, M=%d, K=%d, r=%d)\n",
              static_cast<int>(st1), use_s2_lane ? 1 : 0, M, K, rank);
      return;
    }

    // Stage 2: y[M, N] (+)= alpha_scale * (mid_bf16[M, rank] @ B[N, rank]^T)
    dispatch_cublas_b_strided<YKind, Accum>(
        B, mid_bf16_buf, delta_buf, y_ptr, M, N, rank, rank, 0, eff_cublas, stream, alpha_scale);
  }

  template <int XKind, int YKind>
  inline void apply_lora(
      const LoopLayerLoras* ll, LoopProj proj,
      const void* x_ptr, void* y_ptr, int32_t M,
      cublasHandle_t cublas, cudaStream_t stream,
      bool use_s2_lane = false) const {
    if (!ll) return;
    const auto& lp = ll->projs[proj];
    if (!lp.active()) return;
    run_lowrank_bf16<XKind, YKind, true>(
        lp.a, lp.b_eff, x_ptr, y_ptr, M, lp.in_dim, lp.out_dim, lp.rank, cublas, stream, use_s2_lane, active_lora_scale);
  }

  inline void save_anchor(const float* res_f32, const __nv_bfloat16* res_bf16, int32_t M, cudaStream_t stream) const {
    const int64_t n = static_cast<int64_t>(M) * hc_dim;
    k_loop_copy_res_to_f32<<<static_cast<uint32_t>((n + 255) / 256), 256, 0, stream>>>(
        res_f32, res_bf16, d_anchor, n);
  }

  inline void save_s_prev(const float* res_f32, const __nv_bfloat16* res_bf16, int32_t M, cudaStream_t stream) const {
    const int64_t n = static_cast<int64_t>(M) * hc_dim;
    k_loop_copy_res_to_f32<<<static_cast<uint32_t>((n + 255) / 256), 256, 0, stream>>>(
        res_f32, res_bf16, d_s_prev, n);
  }

  inline void save_s_first(const float* res_f32, const __nv_bfloat16* res_bf16, int32_t M, cudaStream_t stream) const {
    const int64_t n = static_cast<int64_t>(M) * hc_dim;
    k_loop_copy_res_to_f32<<<static_cast<uint32_t>((n + 255) / 256), 256, 0, stream>>>(
        res_f32, res_bf16, d_s_first, n);
  }

  inline void apply_loop_cd(
      float* res_f32, __nv_bfloat16* res_bf16, int32_t M, int32_t eff_T, float eps,
      const float* d_single_omega, const float* d_b_omega,
      const int32_t* d_b_slot_ids, const int32_t* d_b_tok_bi, int32_t seqs_S,
      cudaStream_t stream) const {
    if (eff_T < 2) return;
    const float* ref_buf = (loop_cd_ref_prev || eff_T == 2) ? d_s_prev : d_s_first;
    if (!ref_buf) return;
    k_loop_cd_hidden_per_stream<<<dim3(hc_count, M), 256, 0, stream>>>(
        res_f32, res_bf16, ref_buf,
        d_single_omega, d_b_omega, d_b_slot_ids, d_b_tok_bi, seqs_S,
        hidden_size, hc_count, eps);
    static const bool aitken_en = []() {
      const char* ev = getenv("STRATA_LOOP_AITKEN");
      return (ev && atoi(ev) != 0);
    }();
    static const float aitken_max = []() {
      const char* ev = getenv("STRATA_LOOP_AITKEN_MAX");
      return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.45f;
    }();
    if (aitken_en && eff_T >= 3 && d_s_first != nullptr && d_s_prev != nullptr) {
      k_loop_aitken_extrap_per_stream<<<dim3(hc_count, M), 256, 0, stream>>>(
          res_f32, res_bf16, d_s_first, d_s_prev, hidden_size, hc_count, eps, aitken_max);
    }
  }

  inline void compute_residual_vel(int32_t M, cudaStream_t stream) const {
    if (!d_tok_vel || !d_s_prev || !d_s_first || M <= 0 || M > 256) return;
    k_loop_residual_velocity<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_prev, d_s_first, hc_dim, d_tok_vel);
  }

  // Opt-in adaptive velocity early-exit check against `d_s_prev` (Pass-1 strictly invariant).
  // Returns true iff ALL M tokens have converged (delta_p < eff_eps). Never syncs inside graph capture!
  inline bool eval_pass_velocity_halt(
      const float* res_f32, const __nv_bfloat16* res_bf16,
      int32_t M, cudaStream_t stream, float* out_max_vel = nullptr,
      int32_t pass_idx = -1) const {
    const float eff_eps = (use_per_pass_halt_eps && pass_idx >= 1 && pass_idx < kWeitzmanMaxT)
        ? halt_eps_by_pass[pass_idx]
        : halt_eps;
    if (!(eff_eps > 0.0f) || !std::isfinite(eff_eps) || M <= 0 || !d_s_prev || !d_tok_vel) return false;
    if (stream != nullptr) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return false;
      }
    }
    float stack_buf[256];
    float* h_vel = (h_tok_vel_pinned != nullptr) ? h_tok_vel_pinned : stack_buf;
    float max_vel = 0.0f;
    for (int32_t off = 0; off < M; off += 256) {
      const int32_t chunk = std::min<int32_t>(256, M - off);
      const float* c_f32 = res_f32 ? (res_f32 + static_cast<size_t>(off) * hc_dim) : nullptr;
      const __nv_bfloat16* c_bf16 = res_bf16 ? (res_bf16 + static_cast<size_t>(off) * hc_dim) : nullptr;
      const float* p_f32 = d_s_prev + static_cast<size_t>(off) * hc_dim;
      k_loop_residual_velocity_res<<<static_cast<unsigned>(chunk), 256, 0, stream>>>(
          c_f32, c_bf16, p_f32, hc_dim, d_tok_vel);
      if (cudaMemcpyAsync(h_vel, d_tok_vel, static_cast<size_t>(chunk) * sizeof(float),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
      for (int32_t i = 0; i < chunk; ++i) {
        const float v = h_vel[i];
        if (!std::isfinite(v)) return false;
        if (v > max_vel) max_vel = v;
      }
      if (!(max_vel < eff_eps)) {
        if (out_max_vel) *out_max_vel = max_vel;
        return false;
      }
    }
    if (out_max_vel) *out_max_vel = max_vel;
    return (max_vel < eff_eps);
  }

  inline void run_workspace_entry(
      int32_t T, int32_t pass_idx, int32_t M, float eps,
      float* d_res_hc, cublasHandle_t cublas, cudaStream_t stream) const {
    const int32_t h  = resolve_horizon_idx(T);
    const int32_t ep = resolve_weight_ep(pass_idx);
    const auto& pp = horizons[h].extra_pass[ep];
    const float lg = loom_pass_gamma(pass_idx);
    const bool small_m = (M <= kLoopSmallMMax || cublas == nullptr);
    k_loop_entry_norm_cat<<<dim3(hc_count, M), 256, 0, stream>>>(
        d_anchor, d_s_prev, entry_norm_a, entry_norm_s, d_s_hat,
        small_m ? d_cat_f32 : nullptr,
        small_m ? nullptr : d_cat_bf16,
        hidden_size, hc_count, eps,
        norm_direct_mult ? 1 : 0, s_hat_mul_ref_rms ? 1 : 0);
    if (small_m) {
      run_lowrank_bf16<0, 0, false>(
          entry_a, entry_b, d_cat_f32, d_delta, M, 2 * hc_dim, hc_dim, entry_rank, cublas, stream);
    } else {
      run_lowrank_bf16<2, 0, false>(
          entry_a, entry_b, d_cat_bf16, d_delta, M, 2 * hc_dim, hc_dim, entry_rank, cublas, stream);
    }
    k_loop_entry_combine<<<dim3(hc_count, M), 256, 0, stream>>>(
        d_anchor, d_s_hat, d_delta, pp.entry_gs_tanh, pp.entry_gm_eff,
        d_res_hc, hidden_size, hc_count, eps, delta_rms_match ? 1 : 0, lg);
  }

  inline void run_cross_pass_mixer(
      int32_t T, int32_t pass_idx, int32_t il, int32_t M, float eps,
      float* d_res_hc, const __nv_bfloat16* d_res_hc_bf16,
      cublasHandle_t cublas, cudaStream_t stream) const {
    const auto& ms = mixers[static_cast<size_t>(il)];
    const int32_t h  = resolve_horizon_idx(T);
    const int32_t ep = resolve_weight_ep(pass_idx);
    const auto& pp = horizons[h].extra_pass[ep];
    const float lg = loom_pass_gamma(pass_idx);
    const bool small_m = (M <= kLoopSmallMMax || cublas == nullptr);
    k_loop_mixer_norm<<<dim3(hc_count, M), 256, 0, stream>>>(
        d_s_prev, ms.norm,
        small_m ? d_cat_f32 : nullptr,
        small_m ? nullptr : d_cat_bf16,
        hidden_size, hc_count, eps, norm_direct_mult ? 1 : 0);
    if (small_m) {
      run_lowrank_bf16<0, 0, false>(
          ms.mix_a, ms.mix_b, d_cat_f32, d_delta, M, hc_dim, hc_dim, ms.rank, cublas, stream);
    } else {
      run_lowrank_bf16<2, 0, false>(
          ms.mix_a, ms.mix_b, d_cat_bf16, d_delta, M, hc_dim, hc_dim, ms.rank, cublas, stream);
    }
    k_loop_mixer_combine<<<dim3(hc_count, M), 256, 0, stream>>>(
        d_res_hc, d_res_hc_bf16, d_delta,
        pp.mixer_one_plus_dkappa[static_cast<size_t>(il)],
        pp.mixer_gamma_eff[static_cast<size_t>(il)],
        d_res_hc, hidden_size, hc_count, eps, delta_rms_match ? 1 : 0, lg);
  }
};

#endif  // STRATA_GPU

}  // namespace strata
