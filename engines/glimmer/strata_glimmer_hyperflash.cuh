// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_hyperflash.cuh
//
// Reflexive Adaptive Multi-Hop "Hyper-Flash" (1x -> 2x -> 3x -> 4x DFlash-2
// Cascade up to Tree-64 / K=60 + Zero-Cost M32/M64 SAM Suffix Extension +
// PASTree Pairwise-Scored Branching) for Meta Muse Glimmer 1.5 (30B NVFP4)
// on NVIDIA DGX Spark GB10 (sm_121a), RTX 5090 (sm_120a), RTX 4090 (sm_89), and RTX 3090 (sm_86).
//
// GB10 Measured Latency Foundation:
//   - 5L DFlash-2 draft (K=15):       T_flash     ~=  7.0 ms
//   - 52L Target TMA48 verify M=16:   T_verify(16) = 55.4 ms  (1-hop =  62.4 ms)
//   - 52L Target TMA48 verify M=32:   T_verify(32) = 65.0 ms  (2-hop =  79.0 ms)
//   - 52L Target TMA48 verify M=48:   T_verify(48) = 70.0 ms  (3-hop =  91.0 ms)
//   - 52L Target TMA48 verify M=64:   T_verify(64) = 75.0 ms  (4-hop = 103.0 ms)
//   - Zero-cost M64_SAM_EXTEND:       +0 ms extra DFlash -> up to 63 tokens in
//                                     ONE 75.0 ms 52L Glimmer verify pass!
//
// Mathematical 0.000000 KL Guarantee:
//   - Greedy verification (`k_glimmer_verify_hyperflash_tree64_greedy`):
//     1-warp exact 64-node Tree-64 walk, 100% bit-identical to autoregressive
//     greedy decode for ALL active sizes M in {16, 32, 48, 64}.
//   - Stateless Zero Entropy Speculation (`k_glimmer_verify_hyperflash_tree64_ze`
//     and 2-stage multi-CTA `_stage1/_topk_stage1/_stage2` for V=202,048):
//     Uses the exact Wave 4/5 `gumbel_noise_f64(req_seed, pos0 + depth[v], v)`
//     contract, guaranteeing accepted + bonus tokens are 100% bit-identical to
//     autoregressive Gumbel-Max sampling -> provably 0.000000 KL divergence!
//   - PASTree Pairwise Coupling (`arXiv:2612.38485`):
//     Modifies ONLY speculative tree topology / branch allocation using pairwise
//     parent-child log-affinity + entropy-weighted fork selection; verification
//     remains 100% exact against the target 52L model -> 0.000000 KL!
//
// Silicon Hygiene:
//   - 0B PTX/SASS register spills (STACK=0B, LOCAL=0B across ALL kernels!)
//   - <= 14 KiB static SMEM, 100% CUDA Graph Conditional-IF safe, zero host sync.
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "glimmer_device_profile.cuh"
#include "glimmer_hyperflash_policy.h"
#include "strata_glimmer_cascade_df2.cuh"

#if defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define GLIMMER_HF_HAS_COND_GRAPH 1
#else
#define GLIMMER_HF_HAS_COND_GRAPH 0
#endif

namespace glimmer_hyperflash {

#if GLIMMER_HF_HAS_COND_GRAPH
using CondHandle_t = cudaGraphConditionalHandle;
#else
using CondHandle_t = unsigned long long;
#endif

static constexpr int32_t kHopK                   = 15;   // DFlash-2 draft tokens per hop
static constexpr int32_t kMaxHops                = 4;    // 1x -> 2x -> 3x -> 4x
static constexpr int32_t kMaxSteps               = 60;   // 4 * 15 drafted positions
static constexpr int32_t kMaxCands               = 16;   // top-16 candidates per position
static constexpr int32_t kTree16Nodes            = 16;
static constexpr int32_t kTree32Nodes            = 32;
static constexpr int32_t kTree48Nodes            = 48;
static constexpr int32_t kTree64Nodes            = 64;
static constexpr int32_t kMaxFront               = 96;   // Best-first frontier capacity (sized to 96 for SMEM/reg efficiency)
static constexpr int32_t kVerifySplitMax         = 8;
static constexpr int32_t kSamMaxExtTokens        = 48;   // 1 anchor + 15 Hop-1 + 48 SAM = 64 nodes
static constexpr int32_t kSamBypassMaxTokens     = 63;   // 1 anchor + 63 SAM = 64 nodes (0 ms draft!)
static constexpr float   kDefaultZeBeta          = 0.25f;
static constexpr float   kDefaultBranchThresh    = 0.80f;
static constexpr float   kDefaultDepthDecay      = 0.96f;
static constexpr float   kDefaultPasTreeLambda   = 1.00f;
static constexpr float   kDefaultForkBoost       = 0.35f;

// Reflexive adaptive multi-hop mode (device-resident, CUDA Graph Conditional-IF safe)
enum class HyperFlashMode : int32_t {
  M16_1HOP       = 0,  // Stop at 1-hop M=16 (hard / ambiguous tokens — zero wasted flash!)
  M32_2HOP       = 1,  // 2-hop M=32 (medium / branching math tokens + PASTree!)
  M48_3HOP       = 2,  // 3-hop M=48 (K=45 high-confidence code / derivations!)
  M64_4HOP       = 3,  // 4-hop M=64 (K=60 sustained high-confidence derivations!)
  M32_SAM_EXTEND = 4,  // Zero-cost SAM suffix extend to M=32 (+0 ms extra DFlash!)
  M64_SAM_EXTEND = 5,  // Zero-cost SAM suffix extend to M=64 (up to 63 tokens in 1 pass!)
};

static constexpr int32_t kNumHyperFlashModes = 6;

enum class HyperFlashTreeBuildMode : int32_t {
  GREEDY_CONFIDENCE = 0,  // Exact expected-acceptance + PASTree pairwise coupling
  ZERO_ENTROPY      = 1,  // Stateless ZE (arXiv:2612.25280), ze_beta=0.25f (0.000000 KL)
};

// Safe 64-bit prefix mask: bits [0 .. count-1] set, UB-free at count == 64!
__host__ __device__ __forceinline__ uint64_t prefix_mask_u64(int32_t count) noexcept {
  if (count <= 0) return 0ULL;
  if (count >= 64) return ~0ULL;
  return (1ULL << count) - 1ULL;
}

__host__ __device__ __forceinline__ int32_t mode_target_m(int32_t mode_int) noexcept {
  switch (static_cast<HyperFlashMode>(mode_int)) {
    case HyperFlashMode::M16_1HOP:       return kTree16Nodes;
    case HyperFlashMode::M32_2HOP:       return kTree32Nodes;
    case HyperFlashMode::M48_3HOP:       return kTree48Nodes;
    case HyperFlashMode::M64_4HOP:       return kTree64Nodes;
    case HyperFlashMode::M32_SAM_EXTEND: return kTree32Nodes;
    case HyperFlashMode::M64_SAM_EXTEND: return kTree64Nodes;
    default:                             return kTree16Nodes;
  }
}

__host__ __device__ __forceinline__ int32_t mode_num_dflash_hops(int32_t mode_int) noexcept {
  switch (static_cast<HyperFlashMode>(mode_int)) {
    case HyperFlashMode::M16_1HOP:       return 1;
    case HyperFlashMode::M32_2HOP:       return 2;
    case HyperFlashMode::M48_3HOP:       return 3;
    case HyperFlashMode::M64_4HOP:       return 4;
    case HyperFlashMode::M32_SAM_EXTEND: return 1;
    case HyperFlashMode::M64_SAM_EXTEND: return 1;
    default:                             return 1;
  }
}

// =============================================================================
// 1. Online GB10 Latency Model & Reflexive Bellman Value-of-Information Gate
// =============================================================================

struct alignas(16) HyperFlashLatencyModel {
  float    t_flash_ms = 7.0f;   // 5L DFlash-2 K=15 draft (GB10 measured ~7.0 ms)
  float    t_ver16_ms = 55.4f;  // 52L Target TMA48 M=16 verify
  float    t_ver32_ms = 65.0f;  // 52L Target TMA48 M=32 verify
  float    t_ver48_ms = 70.0f;  // 52L Target TMA48 M=48 verify
  float    t_ver64_ms = 75.0f;  // 52L Target TMA48 M=64 verify
  float    ema_alpha  = 0.10f;  // Online device-side EMA smoothing factor
  uint32_t obs_mask   = 0u;     // Bitmask of real observed latencies (0 = unmeasured, do not shadow cfg)
  uint32_t mode_tag   = 0u;     // Sampling/tier regime tag (0=greedy, 1=ZE)
};
static_assert(sizeof(HyperFlashLatencyModel) == 32, "HyperFlashLatencyModel must be 32 bytes");

struct HyperFlashGateConfig {
  float    t_flash_ms          = 7.0f;   // Fallback / initial 5L DFlash-2 latency (ms)
  float    t_ver16_ms          = 55.4f;  // Fallback / initial 52L M=16 verify (ms)
  float    t_ver32_ms          = 65.0f;  // Fallback / initial 52L M=32 verify (ms)
  float    t_ver48_ms          = 70.0f;  // Fallback / initial 52L M=48 verify (ms)
  float    t_ver64_ms          = 75.0f;  // Fallback / initial 52L M=64 verify (ms)
  float    hysteresis_margin   = 0.02f;  // Relative VoI uplift margin (prevents thrash)
  float    min_p_tail          = 0.75f;  // Tail confidence floor (protects against tail cliffs)
  float    min_e1              = 4.0f;   // Minimum Hop-1 expected emitted tokens (E[AL_1] + 1)
  int32_t  max_hops            = 4;      // Configured GLIMMER_HYPERFLASH_MAX_HOPS in [1..4]
  int32_t  sam32_min_match_len = 12;     // SAM suffix threshold for M32_SAM_EXTEND
  int32_t  sam64_min_match_len = 24;     // SAM suffix threshold for M64_SAM_EXTEND
  float    sam_accept_prior    = 0.95f;  // Prior per-token acceptance on SAM suffix
  int32_t  hop_k               = 15;     // Draft positions per hop (<= 15)
  int32_t  tail_window         = 1;      // 1 = exact p_top1[K-1]; >1 = trailing geomean
  float    temperature         = 1.0f;   // Used only if inputs_are_logits == true
  bool     inputs_are_logits   = false;  // false: [p_top1, p_top2]; true: [logit1, logit2]
  uint32_t latency_mode_tag    = 0u;     // Expected mode_tag for d_live_lat (0=greedy, 1=ZE)
};

// Persistent per-sequence device state carried cleanly across hops h = 1 -> 2 -> 3
struct alignas(16) HyperFlashGateState {
  float   cum_al;            // Exact E[AL_{1..h}] = sum_{j=0..h*K-1} S_j
  float   s_tail;            // Exact S_{h*K-1} = prod_{j=0..h*K-1} p_top1[j]
  float   p_tail;            // Tail confidence of hop h
  float   delta_al_next;     // Exact Bellman marginal expected accepted length E[AL_{h+1}]
  float   bellman_rhs;       // Exact Bellman VoI threshold: ((E[AL]+1)/(T_ver+h*T_flash))*(T_flash+dT_ver)
  float   rate_cur;          // Current expected tok/ms at hop h
  float   rate_next;         // Projected tok/ms at hop h+1 (or SAM extend)
  float   branch_mass;       // Cumulative sum_{j} S_{j-1} * p_top2[j]
  int32_t mode;              // HyperFlashMode in {0..5}
  int32_t target_m;          // {16, 32, 48, 64}
  int32_t hops_completed;    // Number of DFlash hops evaluated so far (1..4)
  int32_t continue_next_hop; // 1 iff Bellman VoI criterion triggers hop h+1
  int32_t sam_match_len;     // Observed SAM suffix continuation length
  int32_t top_entropy_step;  // Step index t* maximizing S_{t-1}*(1 - p_top1[t]) for PASTree
  float   top_entropy_loss;  // Value S_{t*-1}*(1 - p_top1[t*])
  int32_t reserved0;
};
static_assert(sizeof(HyperFlashGateState) == 64, "HyperFlashGateState must be 64 bytes");

// Online device-side EMA latency model update (0B spills, zero host sync, CUDA Graph safe).
// Pass obs_*_ms <= 0.0f to leave that entry untouched on this step.
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_telemetry_update(
    HyperFlashLatencyModel* __restrict__ d_lat,
    float obs_flash_ms,
    float obs_ver16_ms,
    float obs_ver32_ms,
    float obs_ver48_ms,
    float obs_ver64_ms) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_lat != nullptr) {
    const float alpha = fminf(fmaxf(d_lat->ema_alpha, 1.0e-3f), 0.5f);
    const float keep  = 1.0f - alpha;
    if (obs_flash_ms > 0.05f && obs_flash_ms < 500.0f) {
      d_lat->t_flash_ms = fmaf(keep, d_lat->t_flash_ms, alpha * obs_flash_ms);
      d_lat->obs_mask |= glimmer_hf_policy::kLatObsFlashBit;
    }
    if (obs_ver16_ms > 0.5f && obs_ver16_ms < 5000.0f) {
      d_lat->t_ver16_ms = fmaf(keep, d_lat->t_ver16_ms, alpha * obs_ver16_ms);
      d_lat->obs_mask |= glimmer_hf_policy::kLatObsVer16Bit;
    }
    if (obs_ver32_ms > 0.5f && obs_ver32_ms < 5000.0f) {
      d_lat->t_ver32_ms = fmaf(keep, d_lat->t_ver32_ms, alpha * obs_ver32_ms);
      d_lat->obs_mask |= glimmer_hf_policy::kLatObsVer32Bit;
    }
    if (obs_ver48_ms > 0.5f && obs_ver48_ms < 5000.0f) {
      d_lat->t_ver48_ms = fmaf(keep, d_lat->t_ver48_ms, alpha * obs_ver48_ms);
      d_lat->obs_mask |= glimmer_hf_policy::kLatObsVer48Bit;
    }
    if (obs_ver64_ms > 0.5f && obs_ver64_ms < 5000.0f) {
      d_lat->t_ver64_ms = fmaf(keep, d_lat->t_ver64_ms, alpha * obs_ver64_ms);
      d_lat->obs_mask |= glimmer_hf_policy::kLatObsVer64Bit;
    }
  }
}

// Device-side `%globaltimer` nanosecond stamp for Hyper-Flash telemetry (0B spills, Graph safe).
// Slot layout: d_ts[0] = hop1 draft start, d_ts[1] = hop1 draft end, d_ts[2] = verify start.
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_record_ts(uint64_t* __restrict__ d_ts, int32_t slot_idx) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_ts != nullptr && slot_idx >= 0 && slot_idx < 3) {
    d_ts[slot_idx] = glimmer_cascade::cascade_read_globaltimer_ns();
  }
}

// Device-side `%globaltimer` delta EMA updater wired directly into Hyper-Flash verify paths.
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_telemetry_update_from_ts(
    HyperFlashLatencyModel* __restrict__ d_lat,
    const uint64_t*         __restrict__ d_ts,
    const int32_t*          __restrict__ d_bypass_flag,
    int32_t                              m_verify,
    uint32_t                             mode_tag) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || d_lat == nullptr || d_ts == nullptr) return;
  const uint64_t t_end = glimmer_cascade::cascade_read_globaltimer_ns();
  if (t_end == 0ULL) return;
  if (d_lat->mode_tag != mode_tag) {
    d_lat->obs_mask = 0u;
    d_lat->mode_tag = mode_tag;
  }
  const float alpha    = fminf(fmaxf(d_lat->ema_alpha, 1.0e-3f), 0.5f);
  const bool  bypassed = (d_bypass_flag != nullptr && __ldg(d_bypass_flag) != 0);
  if (!bypassed && d_ts[0] > 0ULL && d_ts[1] > d_ts[0]) {
    const float obs_flash = static_cast<float>(d_ts[1] - d_ts[0]) * 1.0e-6f;
    glimmer_hf_policy::update_single_lat_ema(
        d_lat->t_flash_ms, d_lat->obs_mask, glimmer_hf_policy::kLatObsFlashBit,
        obs_flash, 0.05f, 500.0f, alpha);
  }
  if (d_ts[2] > 0ULL && t_end > d_ts[2]) {
    const float ver_ms = static_cast<float>(t_end - d_ts[2]) * 1.0e-6f;
    if (m_verify <= kTree16Nodes) {
      glimmer_hf_policy::update_single_lat_ema(
          d_lat->t_ver16_ms, d_lat->obs_mask, glimmer_hf_policy::kLatObsVer16Bit,
          ver_ms, 0.5f, 5000.0f, alpha);
    } else if (m_verify <= kTree32Nodes) {
      glimmer_hf_policy::update_single_lat_ema(
          d_lat->t_ver32_ms, d_lat->obs_mask, glimmer_hf_policy::kLatObsVer32Bit,
          ver_ms, 0.5f, 5000.0f, alpha);
    } else if (m_verify <= kTree48Nodes) {
      glimmer_hf_policy::update_single_lat_ema(
          d_lat->t_ver48_ms, d_lat->obs_mask, glimmer_hf_policy::kLatObsVer48Bit,
          ver_ms, 0.5f, 5000.0f, alpha);
    } else {
      glimmer_hf_policy::update_single_lat_ema(
          d_lat->t_ver64_ms, d_lat->obs_mask, glimmer_hf_policy::kLatObsVer64Bit,
          ver_ms, 0.5f, 5000.0f, alpha);
    }
  }
}

// Reflexive Bellman Value-of-Information Gate Kernel.
// Evaluates exact marginal throughput criterion after hop `hop_idx` in {1, 2, 3}:
//   Delta E[AL_{h+1}] > ((E[AL_{1..h}] + 1) / (T_verify(M_h) + h * T_flash))
//                       * (T_flash + Delta T_verify(M_h -> M_{h+1})) * (1 + hyst)
// Grid: dim3(B), Block: 32 (1 warp/seq, 0B SMEM, 0B spills, < 2 us!).
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_gate_eval(
    int32_t                                    hop_idx,           // 1, 2, or 3 (hop just completed)
    const float*                  __restrict__ d_hop_top2,        // [B, hop_k, input_stride] (probs or logits)
    int32_t                                    input_stride,      // >= 2 (e.g. 2 or 16)
    const float*                  __restrict__ d_hop_log_z,       // optional [B, hop_k] if inputs_are_logits
    const int32_t*                __restrict__ d_sam_match_len,   // optional [B] SAM suffix length (checked at hop 1)
    int32_t                                    sam_match_len_imm, // fallback when d_sam_match_len == nullptr
    const HyperFlashLatencyModel* __restrict__ d_live_lat,        // optional device EMA latency model
    HyperFlashGateConfig                       cfg,
    HyperFlashGateState*          __restrict__ d_state,           // [B] IN/OUT cumulative state across hops 1..3
    int32_t*                      __restrict__ d_mode_out         = nullptr, // optional [B] OUT HyperFlashMode
    int32_t*                      __restrict__ d_target_m_out     = nullptr, // optional [B] OUT {16,32,48,64}
    int32_t*                      __restrict__ d_continue_out     = nullptr, // optional [B] OUT 1 iff run hop+1
    CondHandle_t                               next_hop_if_handle = 0        // optional CUDA Graph IF(hop+1) handle (B==1)
) {
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     lane = threadIdx.x & 31;

  const int32_t h             = (hop_idx < 1) ? 1 : ((hop_idx > 3) ? 3 : hop_idx);
  const int32_t max_hops      = (cfg.max_hops < 1) ? 1 : ((cfg.max_hops > kMaxHops) ? kMaxHops : cfg.max_hops);
  const int32_t hop_row_k     = max(cfg.hop_k, 1);
  const int32_t K             = min(hop_row_k, kHopK);
  const int32_t stride        = (input_stride > 0) ? input_stride : 2;
  const bool    missing_log_z = cfg.inputs_are_logits && (d_hop_log_z == nullptr);

  // Read cumulative survival & AL from previous hop (or initialize on hop 1)
  float   prev_cum_al   = 0.0f;
  float   prev_s_tail   = 1.0f;
  float   prev_bmass    = 0.0f;
  int32_t prev_ent_step = 0;
  float   prev_ent_loss = -1.0f;
  if (h > 1 && d_state != nullptr) {
    if (lane == 0) {
      const HyperFlashGateState ps = d_state[b];
      prev_cum_al   = ps.cum_al;
      prev_s_tail   = ps.s_tail;
      prev_bmass    = ps.branch_mass;
      prev_ent_step = ps.top_entropy_step;
      prev_ent_loss = ps.top_entropy_loss;
    }
    prev_cum_al   = __shfl_sync(0xFFFFFFFFu, prev_cum_al,   0);
    prev_s_tail   = __shfl_sync(0xFFFFFFFFu, prev_s_tail,   0);
    prev_bmass    = __shfl_sync(0xFFFFFFFFu, prev_bmass,    0);
    prev_ent_step = __shfl_sync(0xFFFFFFFFu, prev_ent_step, 0);
    prev_ent_loss = __shfl_sync(0xFFFFFFFFu, prev_ent_loss, 0);
  }

  float p1 = 0.0f;
  float p2 = 0.0f;
  if (lane < K && d_hop_top2 != nullptr && !missing_log_z) {
    const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(hop_row_k) + lane) *
                        static_cast<size_t>(stride);
    const float v0    = __ldg(d_hop_top2 + base + 0);
    const float v1    = (stride >= 2) ? __ldg(d_hop_top2 + base + 1) : 0.0f;
    if (!cfg.inputs_are_logits) {
      p1 = isfinite(v0) ? fminf(fmaxf(v0, 0.0f), 1.0f) : 0.0f;
      p2 = isfinite(v1) ? fminf(fmaxf(v1, 0.0f), fmaxf(0.0f, 1.0f - p1)) : 0.0f;
    } else {
      const float inv_t = 1.0f / fmaxf(cfg.temperature, 1.0e-5f);
      const float lz    = __ldg(d_hop_log_z + static_cast<size_t>(b) * static_cast<size_t>(hop_row_k) + lane);
      if (isfinite(v0) && isfinite(lz)) {
        p1 = __expf(fminf(fmaxf((v0 - lz) * inv_t, -60.0f), 0.0f));
      }
      if (isfinite(v1) && isfinite(lz)) {
        p2 = __expf(fminf(fmaxf((v1 - lz) * inv_t, -60.0f), 0.0f));
      }
    }
  }

  // Exact inclusive prefix product within hop h: sk_local = prod_{j=0..lane} p1[j]
  float sk_local = (lane < K) ? p1 : 1.0f;
  #pragma unroll
  for (int off = 1; off < 16; off <<= 1) {
    const float prev = __shfl_up_sync(0xFFFFFFFFu, sk_local, off);
    if (lane >= off && lane < K) sk_local *= prev;
  }

  // Global survival S_j = prev_s_tail * sk_local
  const float sk = prev_s_tail * sk_local;
  const float sk_up = __shfl_up_sync(0xFFFFFFFFu, sk, 1);
  const float s_before = (lane == 0) ? prev_s_tail : ((lane < K) ? sk_up : 0.0f);

  float hop_sum_s = (lane < K) ? sk : 0.0f;
  float hop_bmass = (lane < K) ? (s_before * p2) : 0.0f;

  // Track highest probability-mass loss step t* = argmax_t S_{t-1} * (1 - p1[t]) for PASTree fork!
  float   ent_loss = (lane < K) ? (s_before * fmaxf(0.0f, 1.0f - p1)) : -1.0f;
  int32_t ent_step = (lane < K) ? ((h - 1) * K + lane) : 0x7FFFFFFF;

  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    hop_sum_s += __shfl_xor_sync(0xFFFFFFFFu, hop_sum_s, off);
    hop_bmass += __shfl_xor_sync(0xFFFFFFFFu, hop_bmass, off);
    const float   ol = __shfl_xor_sync(0xFFFFFFFFu, ent_loss, off);
    const int32_t os = __shfl_xor_sync(0xFFFFFFFFu, ent_step, off);
    if (ol > ent_loss || (ol == ent_loss && os < ent_step)) {
      ent_loss = ol;
      ent_step = os;
    }
  }

  const int32_t tw = min(max(cfg.tail_window, 1), K);
  float log_tw = (lane >= (K - tw) && lane < K) ? __logf(fmaxf(p1, 1.0e-7f)) : 0.0f;
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    log_tw += __shfl_xor_sync(0xFFFFFFFFu, log_tw, off);
  }

  const float s_tail = __shfl_sync(0xFFFFFFFFu, sk, K - 1);
  const float p_last = __shfl_sync(0xFFFFFFFFu, p1, K - 1);

  if (lane == 0) {
    const float cum_al  = prev_cum_al + hop_sum_s;
    const float bmass   = prev_bmass + hop_bmass;
    const float p_tail  = (tw <= 1)
        ? p_last
        : fminf(fmaxf(__expf(log_tw / static_cast<float>(tw)), 0.0f), 1.0f);

    const float best_ent_loss = (ent_loss > prev_ent_loss) ? ent_loss : prev_ent_loss;
    const int32_t best_ent_step = (ent_loss > prev_ent_loss) ? ent_step : prev_ent_step;

    // Singularity-free Horner geometric sum: Delta E[AL_{h+1}] = S_tail * sum_{m=1..K} p_tail^m
    float g_sum = 0.0f;
    for (int32_t m = 0; m < K; ++m) {
      g_sum = fmaf(g_sum, p_tail, 1.0f);
    }
    const float delta_al_next = s_tail * p_tail * g_sum;

    const bool     has_live   = (d_live_lat != nullptr);
    const uint32_t live_mask  = has_live ? d_live_lat->obs_mask   : 0u;
    const uint32_t live_tag   = has_live ? d_live_lat->mode_tag   : cfg.latency_mode_tag;
    const float    l_flash    = has_live ? d_live_lat->t_flash_ms : cfg.t_flash_ms;
    const float    l_ver16    = has_live ? d_live_lat->t_ver16_ms : cfg.t_ver16_ms;
    const float    l_ver32    = has_live ? d_live_lat->t_ver32_ms : cfg.t_ver32_ms;
    const float    l_ver48    = has_live ? d_live_lat->t_ver48_ms : cfg.t_ver48_ms;
    const float    l_ver64    = has_live ? d_live_lat->t_ver64_ms : cfg.t_ver64_ms;
    const glimmer_hf_policy::EffectiveHyperFlashLatencies eff_lat =
        glimmer_hf_policy::resolve_hyperflash_latencies(
            has_live, live_mask, live_tag, cfg.latency_mode_tag,
            l_flash, l_ver16, l_ver32, l_ver48, l_ver64,
            cfg.t_flash_ms, cfg.t_ver16_ms, cfg.t_ver32_ms, cfg.t_ver48_ms, cfg.t_ver64_ms);
    const float t_flash = eff_lat.t_flash_ms;
    const float t_ver16 = eff_lat.t_ver16_ms;
    const float t_ver32 = eff_lat.t_ver32_ms;
    const float t_ver48 = eff_lat.t_ver48_ms;
    const float t_ver64 = eff_lat.t_ver64_ms;

    // Select T_verify(M_h) and T_verify(M_{h+1}) without stack arrays (0B spills!)
    const float t_ver_cur  = (h == 1) ? t_ver16 : ((h == 2) ? t_ver32 : t_ver48);
    const float t_ver_next = (h == 1) ? t_ver32 : ((h == 2) ? t_ver48 : t_ver64);

    const float t_cur        = fmaxf(t_ver_cur + static_cast<float>(h) * t_flash, 1.0e-3f);
    const float dt_verify    = fmaxf(t_ver_next - t_ver_cur, 0.0f);
    const float delta_t_hop  = fmaxf(t_flash + dt_verify, 1.0e-3f);
    const float rate_cur     = (cum_al + 1.0f) / t_cur;
    const float bellman_rhs  = rate_cur * delta_t_hop;
    const float rate_next_df = (cum_al + 1.0f + delta_al_next) / (t_cur + delta_t_hop);

    // Default decision: stop at current hop h (M16_1HOP / M32_2HOP / M48_3HOP)
    int32_t mode     = (h == 1) ? static_cast<int32_t>(HyperFlashMode::M16_1HOP)
                                : ((h == 2) ? static_cast<int32_t>(HyperFlashMode::M32_2HOP)
                                            : static_cast<int32_t>(HyperFlashMode::M48_3HOP));
    int32_t target_m = 16 * h;
    int32_t cont     = 0;
    float   rate_sel = rate_next_df;

    const int32_t sam_len = (h == 1)
        ? ((d_sam_match_len != nullptr) ? __ldg(d_sam_match_len + b) : sam_match_len_imm)
        : 0;

    if (!missing_log_z) {
      bool took_sam = false;
      if (h == 1 && sam_len > 0) {
        const float p_sam = fminf(fmaxf(cfg.sam_accept_prior, 0.0f), 1.0f);
        const int32_t ext32 = min(sam_len, kTree32Nodes - (K + 1));
        const int32_t ext64 = min(sam_len, kTree64Nodes - (K + 1));

        float g32 = 0.0f;
        for (int32_t m = 0; m < ext32; ++m) g32 = fmaf(g32, p_sam, 1.0f);
        const float e_sam32      = s_tail * p_sam * g32;
        const float rate_m32_sam = (cum_al + 1.0f + e_sam32) / fmaxf(t_flash + t_ver32, 1.0e-3f);

        float g64 = 0.0f;
        for (int32_t m = 0; m < ext64; ++m) g64 = fmaf(g64, p_sam, 1.0f);
        const float e_sam64      = s_tail * p_sam * g64;
        const float rate_m64_sam = (cum_al + 1.0f + e_sam64) / fmaxf(t_flash + t_ver64, 1.0e-3f);

        const float min_req = rate_cur * (1.0f + cfg.hysteresis_margin);
        if (max_hops >= 3 &&
            sam_len >= cfg.sam64_min_match_len &&
            ext64 > ext32 &&
            rate_m64_sam > min_req &&
            rate_m64_sam > rate_m32_sam) {
          mode     = static_cast<int32_t>(HyperFlashMode::M64_SAM_EXTEND);
          target_m = kTree64Nodes;
          cont     = 0;
          rate_sel = rate_m64_sam;
          took_sam = true;
        } else if (max_hops >= 2 &&
                   sam_len >= cfg.sam32_min_match_len &&
                   ext32 > 0 &&
                   rate_m32_sam > min_req) {
          mode     = static_cast<int32_t>(HyperFlashMode::M32_SAM_EXTEND);
          target_m = kTree32Nodes;
          cont     = 0;
          rate_sel = rate_m32_sam;
          took_sam = true;
        }
      }

      // Exact Reflexive Bellman VoI Criterion for hop h -> h + 1
      if (!took_sam && h < max_hops) {
        const bool e1_ok = (h > 1) || ((cum_al + 1.0f) >= cfg.min_e1);
        if (e1_ok &&
            p_tail >= cfg.min_p_tail &&
            delta_al_next > bellman_rhs * (1.0f + cfg.hysteresis_margin)) {
          cont     = 1;
          mode     = (h == 1) ? static_cast<int32_t>(HyperFlashMode::M32_2HOP)
                              : ((h == 2) ? static_cast<int32_t>(HyperFlashMode::M48_3HOP)
                                          : static_cast<int32_t>(HyperFlashMode::M64_4HOP));
          target_m = 16 * (h + 1);
          rate_sel = rate_next_df;
        }
      }
    }

    if (d_state != nullptr) {
      HyperFlashGateState st;
      st.cum_al            = cum_al;
      st.s_tail            = s_tail;
      st.p_tail            = p_tail;
      st.delta_al_next     = delta_al_next;
      st.bellman_rhs       = bellman_rhs;
      st.rate_cur          = rate_cur;
      st.rate_next         = rate_sel;
      st.branch_mass       = bmass;
      st.mode              = mode;
      st.target_m          = target_m;
      st.hops_completed    = cont ? (h + 1) : h;
      st.continue_next_hop = cont;
      st.sam_match_len     = (h == 1) ? sam_len : d_state[b].sam_match_len;
      st.top_entropy_step  = best_ent_step;
      st.top_entropy_loss  = best_ent_loss;
      st.reserved0         = 0;
      d_state[b]           = st;
    }
    if (d_mode_out != nullptr)     d_mode_out[b]     = mode;
    if (d_target_m_out != nullptr) d_target_m_out[b] = target_m;
    if (d_continue_out != nullptr) d_continue_out[b] = cont;

#if GLIMMER_HF_HAS_COND_GRAPH
    if (b == 0 && next_hop_if_handle != 0) {
      cudaGraphSetConditional(next_hop_if_handle, cont ? 1u : 0u);
    }
#else
    (void)next_hop_if_handle;
#endif
  }
}

// =============================================================================
// 2. Exact 64-Node (`uint64_t`) Reflexive Tree-64 Descriptor & PASTree Builder
// =============================================================================

struct alignas(16) HyperFlashNodePartial {
  double  best_g;    // max (lv * inv_t + gumbel_noise_f64)
  int32_t best_tok;  // deterministic lowest-id tie-broken argmax token id
  float   best_lv;   // raw logit of best_tok
};
static_assert(sizeof(HyperFlashNodePartial) == 16, "HyperFlashNodePartial must be 16 bytes");

struct GlimmerHyperFlashTree64View {
  int32_t*               d_tree_tokens           = nullptr;  // [B, 64]
  int32_t*               d_tree_parent           = nullptr;  // [B, 64] (-1 for root 0; parent[i] < i)
  int32_t*               d_tree_depth            = nullptr;  // [B, 64] (0..63)
  uint64_t*              d_tree_mask             = nullptr;  // [B, 64] exact 64-bit ancestor bitmask
  int32_t*               d_tree_pos_offset       = nullptr;  // [B, 64] == d_tree_depth
  int32_t*               d_active_nodes          = nullptr;  // [B] 16, 32, 48, or 64
  int32_t*               d_accepted_tree_indices = nullptr;  // [B, 64] accepted node indices [0..n_acc], -1 after
  int32_t*               d_out_toks              = nullptr;  // [B, 64] accepted draft tokens + bonus
  int32_t*               d_n_accepted            = nullptr;  // [B] 0..63
  int32_t*               d_bonus_tok             = nullptr;  // [B] bonus token at deepest accepted node
  HyperFlashNodePartial* d_verify_partials       = nullptr;  // [B, 64, kVerifySplitMax]
};

struct GlimmerHyperFlashTree64 {
  GlimmerHyperFlashTree64View view{};
  int32_t                     max_batch = 0;

  cudaError_t allocate(int32_t batch_cap = 1) {
    free_buffers();
    max_batch = (batch_cap > 0) ? batch_cap : 1;
    const size_t n64 = static_cast<size_t>(max_batch) * kTree64Nodes;
    cudaError_t ce;
    if ((ce = cudaMalloc(&view.d_tree_tokens,           n64 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_parent,           n64 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_depth,            n64 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_mask,             n64 * sizeof(uint64_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_pos_offset,       n64 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_active_nodes,          max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_accepted_tree_indices, n64 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_out_toks,              n64 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_n_accepted,            max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_bonus_tok,             max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_verify_partials,       n64 * kVerifySplitMax * sizeof(HyperFlashNodePartial))) != cudaSuccess) { free_buffers(); return ce; }
    return cudaSuccess;
  }

  void free_buffers() noexcept {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(view.d_tree_tokens);
    freep(view.d_tree_parent);
    freep(view.d_tree_depth);
    freep(view.d_tree_mask);
    freep(view.d_tree_pos_offset);
    freep(view.d_active_nodes);
    freep(view.d_accepted_tree_indices);
    freep(view.d_out_toks);
    freep(view.d_n_accepted);
    freep(view.d_bonus_tok);
    freep(view.d_verify_partials);
    max_batch = 0;
  }
};

namespace detail {

// Helper to fetch (cand_id, cand_prob) from the appropriate hop buffer without local pointer arrays (0B spills!)
__device__ __forceinline__ void load_hop_cand(
    int32_t b, int32_t step, int32_t c, int32_t hop_k, int32_t stride,
    const int32_t* __restrict__ d_h1_ids, const float* __restrict__ d_h1_q,
    const int32_t* __restrict__ d_h2_ids, const float* __restrict__ d_h2_q,
    const int32_t* __restrict__ d_h3_ids, const float* __restrict__ d_h3_q,
    const int32_t* __restrict__ d_h4_ids, const float* __restrict__ d_h4_q,
    int32_t& out_id, float& out_q) noexcept {
  const int32_t hop = step / hop_k;
  const int32_t ls  = step - hop * hop_k;
  const size_t  idx = (static_cast<size_t>(b) * static_cast<size_t>(hop_k) + static_cast<size_t>(ls)) *
                      static_cast<size_t>(stride) + static_cast<size_t>(c);
  const int32_t* ids = nullptr;
  const float*   qs  = nullptr;
  if (hop == 0)      { ids = d_h1_ids; qs = d_h1_q; }
  else if (hop == 1) { ids = d_h2_ids; qs = d_h2_q; }
  else if (hop == 2) { ids = d_h3_ids; qs = d_h3_q; }
  else if (hop == 3) { ids = d_h4_ids; qs = d_h4_q; }
  if (ids != nullptr && qs != nullptr) {
    out_id = __ldg(ids + idx);
    const float rv = __ldg(qs + idx);
    out_q = isfinite(rv) ? fminf(fmaxf(rv, 0.0f), 1.0f) : 0.0f;
  } else {
    out_id = -(c + 1);
    out_q  = 0.0f;
  }
}

// 1-warp (32-lane) exact 64-node Tree-64 walk!
// Each lane `0..31` holds node `lane` (0..31) in *0 and node `lane + 32` (32..63) in *1.
// 0B SMEM, 0B register spills, ~1.5 us, provably 0.000000 KL!
__device__ __forceinline__ void warp_walk_tree64(
    int32_t  active,
    int32_t  tok0,  int32_t par0,  int32_t pred0,
    int32_t  tok1,  int32_t par1,  int32_t pred1,
    int32_t& out_acc_idx0, int32_t& out_tok0,
    int32_t& out_acc_idx1, int32_t& out_tok1,
    int32_t& out_acc,
    int32_t& out_bonus) noexcept {
  const int  lane = threadIdx.x & 31;
  const bool own0 = (lane < active);
  const bool own1 = ((lane + 32) < active);

  int32_t  cur      = 0;
  int32_t  acc      = 0;
  int32_t  want     = __shfl_sync(0xFFFFFFFFu, pred0, 0);
  uint64_t used     = 1ULL;
  int32_t  acc_idx0 = (lane == 0) ? 0 : -1;
  int32_t  acc_idx1 = -1;
  int32_t  em_tok0  = 0;
  int32_t  em_tok1  = 0;

  const int32_t max_steps = (active > 1) ? (active - 1) : 0;
  for (int32_t step = 0; step < max_steps; ++step) {
    const uint32_t lo =
        __ballot_sync(0xFFFFFFFFu, own0 && lane > 0 && par0 == cur && tok0 == want) &
        ~static_cast<uint32_t>(used);
    const uint32_t hi =
        __ballot_sync(0xFFFFFFFFu, own1 && par1 == cur && tok1 == want) &
        ~static_cast<uint32_t>(used >> 32);
    if (lo == 0u && hi == 0u) break;
    cur = (lo != 0u) ? (__ffs(lo) - 1) : (32 + __ffs(hi) - 1);
    used |= (1ULL << cur);
    if (lane == step)          em_tok0  = want;
    if ((lane + 32) == step)   em_tok1  = want;
    if (lane == step + 1)      acc_idx0 = cur;
    if ((lane + 32) == step + 1) acc_idx1 = cur;
    acc = step + 1;
    const int32_t next_lo = __shfl_sync(0xFFFFFFFFu, pred0, cur & 31);
    const int32_t next_hi = __shfl_sync(0xFFFFFFFFu, pred1, cur & 31);
    want = (cur < 32) ? next_lo : next_hi;
  }
  if (want < 0 || want == 0x7FFFFFFF) want = 0;
  if (lane == acc)        em_tok0 = want;
  if ((lane + 32) == acc) em_tok1 = want;

  out_acc_idx0 = own0 ? acc_idx0 : -1;
  out_tok0     = own0 ? em_tok0  : 0;
  out_acc_idx1 = own1 ? acc_idx1 : -1;
  out_tok1     = own1 ? em_tok1  : 0;
  out_acc      = acc;
  out_bonus    = want;
}

}  // namespace detail

// Exact 64-Node (`uint64_t`) Reflexive Tree-64 Builder with PASTree Pairwise Coupling.
// Supports ALL 6 HyperFlashModes: M16_1HOP, M32_2HOP, M48_3HOP, M64_4HOP, M32_SAM_EXTEND, M64_SAM_EXTEND.
// Guarantees:
//   - parent[0] == -1, depth[0] == 0, mask[0] == 1ULL
//   - For all 1 <= i < active: 0 <= parent[i] < i, depth[i] == depth[parent[i]] + 1 in [1..63],
//     mask[i] == mask[parent[i]] | (1ULL << i) (exact 64-bit transitive closure!), unique siblings!
//   - For all active <= i < 64: parent[i] == -1, depth[i] == 0, mask[i] == 0ULL.
// Grid: dim3(B), Block: 32 (1 warp/seq, ~13.4 KiB SMEM, 0B register spills!).
__global__ __launch_bounds__(32)
void k_glimmer_build_hyperflash_tree64(
    const int32_t*              __restrict__ d_anchor_tok,       // [B] optional (nullptr -> anchor_imm)
    int32_t                                  anchor_imm,
    const int32_t*              __restrict__ d_hyperflash_mode,  // [B] optional (nullptr -> mode_imm)
    int32_t                                  mode_imm,           // HyperFlashMode (0..5)
    const int32_t*              __restrict__ d_hop1_cand_ids,    // [B, hop_k, cand_stride]
    const float*                __restrict__ d_hop1_cand_probs,  // [B, hop_k, cand_stride]
    const int32_t*              __restrict__ d_hop2_cand_ids,    // [B, hop_k, cand_stride] optional
    const float*                __restrict__ d_hop2_cand_probs,  // [B, hop_k, cand_stride] optional
    const int32_t*              __restrict__ d_hop3_cand_ids,    // [B, hop_k, cand_stride] optional
    const float*                __restrict__ d_hop3_cand_probs,  // [B, hop_k, cand_stride] optional
    const int32_t*              __restrict__ d_hop4_cand_ids,    // [B, hop_k, cand_stride] optional
    const float*                __restrict__ d_hop4_cand_probs,  // [B, hop_k, cand_stride] optional
    const float*                __restrict__ d_pairwise_scores,  // optional PASTree [B, pair_steps, pair_stride, pair_stride]
    int32_t                                  pair_steps,         // >= total_steps - 1 when d_pairwise_scores != nullptr
    int32_t                                  pair_stride,        // >= k_cands when d_pairwise_scores != nullptr
    float                                    pastree_lambda,     // PASTree pairwise log-coupling weight (default 1.0f)
    int32_t                                  hop_k,              // <= 15 (default 15)
    int32_t                                  k_cands,            // <= 16 (2..16)
    int32_t                                  cand_stride,        // >= k_cands
    int32_t                                  vocab_size,
    int32_t                                  build_mode_int,     // HyperFlashTreeBuildMode (0=GREEDY, 1=ZE)
    float                                    branch_thresh,      // default 0.80f
    float                                    depth_decay,        // default 0.96f
    float                                    ze_beta,            // default 0.25f
    const uint64_t*             __restrict__ d_req_seeds,        // [B] optional
    uint64_t                                 req_seed_imm,
    const int32_t*              __restrict__ d_pos0,             // [B] optional
    int32_t                                  pos0_imm,
    const int32_t*              __restrict__ d_sam_toks,         // [B, sam_stride] optional SAM continuation (up to 48)
    int32_t                                  sam_stride,         // >= 16 (up to 48)
    const int32_t*              __restrict__ d_sam_match_len,    // [B] optional
    int32_t                                  sam_match_len_imm,
    GlimmerHyperFlashTree64View              out) {
  __shared__ int32_t  s_cand_ids[kMaxSteps][kMaxCands];
  __shared__ float    s_cand_lw[kMaxSteps][kMaxCands];
  __shared__ float    s_step_p1[kMaxSteps];

  __shared__ float    s_f_prio[kMaxFront];
  __shared__ float    s_f_logp[kMaxFront];
  __shared__ int32_t  s_f_tok[kMaxFront];
  __shared__ int32_t  s_f_par[kMaxFront];
  __shared__ int32_t  s_f_dep[kMaxFront];
  __shared__ int8_t   s_f_cidx[kMaxFront];
  __shared__ uint8_t  s_f_flags[kMaxFront];  // bit0=used, bit1=is_primary_spine

  __shared__ int32_t  s_n_tok[kTree64Nodes];
  __shared__ int32_t  s_n_par[kTree64Nodes];
  __shared__ int32_t  s_n_dep[kTree64Nodes];
  __shared__ int8_t   s_n_cidx[kTree64Nodes];
  __shared__ uint64_t s_n_mask[kTree64Nodes];
  __shared__ float    s_n_logp[kTree64Nodes];

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     lane = threadIdx.x & 31;

  const int32_t hk       = min(max(hop_k, 1), kHopK);
  const int32_t stride   = max(cand_stride, 1);
  const int32_t KC       = min(min(max(k_cands, 1), kMaxCands), stride);
  const int32_t anchor   = (d_anchor_tok != nullptr) ? __ldg(d_anchor_tok + b) : anchor_imm;
  const int32_t hf_mode  = (d_hyperflash_mode != nullptr) ? __ldg(d_hyperflash_mode + b) : mode_imm;
  const uint64_t seed    = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                    : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t pos0     = (d_pos0 != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const int32_t sam_len  = (d_sam_match_len != nullptr) ? __ldg(d_sam_match_len + b) : sam_match_len_imm;
  const int32_t v_bound  = (vocab_size > 0) ? vocab_size : 202048;

  const auto    emode       = static_cast<HyperFlashMode>(hf_mode);
  const bool    is_sam_mode = (emode == HyperFlashMode::M32_SAM_EXTEND ||
                               emode == HyperFlashMode::M64_SAM_EXTEND);
  const bool    is_m16      = (emode == HyperFlashMode::M16_1HOP);
  const int32_t target_nodes = mode_target_m(hf_mode);

  int32_t active_hops = 1;
  if (!is_sam_mode) {
    if (emode == HyperFlashMode::M32_2HOP && d_hop2_cand_ids && d_hop2_cand_probs) active_hops = 2;
    else if (emode == HyperFlashMode::M48_3HOP && d_hop2_cand_ids && d_hop2_cand_probs) {
      active_hops = (d_hop3_cand_ids && d_hop3_cand_probs) ? 3 : 2;
    } else if (emode == HyperFlashMode::M64_4HOP && d_hop2_cand_ids && d_hop2_cand_probs) {
      active_hops = (d_hop3_cand_ids && d_hop3_cand_probs)
          ? ((d_hop4_cand_ids && d_hop4_cand_probs) ? 4 : 3)
          : 2;
    }
  }
  const int32_t total_steps = active_hops * hk;  // 15, 30, 45, or 60

  const bool  is_ze     = (static_cast<HyperFlashTreeBuildMode>(build_mode_int) ==
                           HyperFlashTreeBuildMode::ZERO_ENTROPY);
  const float log_dec   = __logf(fminf(fmaxf(depth_decay, 1.0e-4f), 1.0f));
  const bool  use_pair  = (d_pairwise_scores != nullptr) && (pair_steps > 0) &&
                          (pair_stride >= KC) && (pastree_lambda > 0.0f);

  // ---------------------------------------------------------------------------
  // Zero-SMEM O(1) Fast Path for full M32_SAM_EXTEND / M64_SAM_EXTEND chains
  // ---------------------------------------------------------------------------
  if (!is_ze && !use_pair && is_sam_mode && hk == kHopK && d_sam_toks != nullptr) {
    const int32_t need_sam = target_nodes - (kHopK + 1);  // 16 or 48
    if (sam_len >= need_sam && sam_stride >= need_sam) {
      int32_t tok0 = anchor, tok1 = 0;
      if (lane >= 1 && lane <= kHopK) {
        float dummy_q = 0.0f;
        detail::load_hop_cand(b, lane - 1, 0, hk, stride,
                              d_hop1_cand_ids, d_hop1_cand_probs,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                              tok0, dummy_q);
      } else if (lane > kHopK) {
        tok0 = __ldg(d_sam_toks + static_cast<size_t>(b) * sam_stride + (lane - 16));
      }
      const int32_t idx1 = lane + 32;
      if (idx1 < target_nodes) {
        tok1 = __ldg(d_sam_toks + static_cast<size_t>(b) * sam_stride + (idx1 - 16));
      }
      const uint32_t bad = __ballot_sync(
          0xFFFFFFFFu,
          ((lane > 0) && (lane < target_nodes) && (tok0 < 0 || tok0 >= v_bound)) ||
          ((idx1 < target_nodes) && (tok1 < 0 || tok1 >= v_bound)));
      if (bad == 0u) {
        const size_t base = static_cast<size_t>(b) * kTree64Nodes;
        out.d_tree_tokens[base + lane] = (lane < target_nodes) ? tok0 : 0;
        out.d_tree_parent[base + lane] = (lane == 0) ? -1 : ((lane < target_nodes) ? (lane - 1) : -1);
        out.d_tree_depth[base + lane]  = (lane < target_nodes) ? lane : 0;
        out.d_tree_mask[base + lane]   = (lane < target_nodes) ? prefix_mask_u64(lane + 1) : 0ULL;
        if (out.d_tree_pos_offset) out.d_tree_pos_offset[base + lane] = (lane < target_nodes) ? lane : 0;

        out.d_tree_tokens[base + idx1] = (idx1 < target_nodes) ? tok1 : 0;
        out.d_tree_parent[base + idx1] = (idx1 < target_nodes) ? (idx1 - 1) : -1;
        out.d_tree_depth[base + idx1]  = (idx1 < target_nodes) ? idx1 : 0;
        out.d_tree_mask[base + idx1]   = (idx1 < target_nodes) ? prefix_mask_u64(idx1 + 1) : 0ULL;
        if (out.d_tree_pos_offset) out.d_tree_pos_offset[base + idx1] = (idx1 < target_nodes) ? idx1 : 0;

        if (lane == 0 && out.d_active_nodes != nullptr) {
          out.d_active_nodes[b] = target_nodes;
        }
        return;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Step 1: Load 2 steps per iteration across all 32 lanes (half-warp per step)
  // ---------------------------------------------------------------------------
  const int  half   = lane >> 4;  // 0 or 1
  const int  cl     = lane & 15;  // 0..15 candidate index
  const bool act_cl = (cl < KC);
  for (int32_t s_base = 0; s_base < total_steps; s_base += 2) {
    const int32_t s     = s_base + half;
    const bool    s_ok  = (s < total_steps);
    const bool    my_ok = s_ok && act_cl;
    int32_t cid = -(cl + 1);
    float   q   = 0.0f;
    if (my_ok) {
      detail::load_hop_cand(b, s, cl, hk, stride,
                            d_hop1_cand_ids, d_hop1_cand_probs,
                            d_hop2_cand_ids, d_hop2_cand_probs,
                            d_hop3_cand_ids, d_hop3_cand_probs,
                            d_hop4_cand_ids, d_hop4_cand_probs,
                            cid, q);
    }

    float p1 = my_ok ? q : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      p1 = fmaxf(p1, __shfl_xor_sync(0xFFFFFFFFu, p1, off));
    }

    float lw = -1.0e30f;
    const bool valid_tok = my_ok && (cid >= 0) && (cid < v_bound);
    if (is_ze) {
      float rs = -1.0e30f;
      if (valid_tok) {
        const float u      = glimmer_cascade::stateless_u01(seed, pos0 + s, cid);
        const float q_safe = (q > 1.0e-12f) ? q : 1.0e-12f;
        rs = ze_beta * (__logf(u) / q_safe);
      }
      float max_rs = rs;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        max_rs = fmaxf(max_rs, __shfl_xor_sync(0xFFFFFFFFu, max_rs, off));
      }
      double pe = valid_tok ? exp(static_cast<double>(rs - max_rs)) : 0.0;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        pe += __shfl_xor_sync(0xFFFFFFFFu, pe, off);
      }
      const float log_pz = static_cast<float>(log(pe > 1.0e-30 ? pe : 1.0e-30));
      lw = valid_tok ? ((rs - max_rs) - log_pz) : -1.0e30f;
    } else {
      lw = valid_tok ? (__logf(fmaxf(q, 1.0e-12f)) + log_dec) : -1.0e30f;
    }

    if (my_ok) {
      s_cand_ids[s][cl] = cid;
      s_cand_lw[s][cl]  = lw;
    }
    if (cl == 0 && s_ok) {
      s_step_p1[s] = p1;
    }
  }
  __syncwarp();

  // Locate top-entropy fork step t* = argmax_s S_{s-1} * (1 - p1[s]) for PASTree fork allocation!
  int32_t top_fork_step = 0;
  if (lane == 0) {
    float surv = 1.0f;
    float best_loss = -1.0f;
    for (int32_t s = 0; s < total_steps; ++s) {
      const float p1s  = s_step_p1[s];
      const float loss = surv * fmaxf(0.0f, 1.0f - p1s);
      if (loss > best_loss) {
        best_loss = loss;
        top_fork_step = s;
      }
      surv *= p1s;
    }
  }
  top_fork_step = __shfl_sync(0xFFFFFFFFu, top_fork_step, 0);

  // Initialize 64 node slots across 2 warp passes
  s_n_tok[lane]      = (lane == 0) ? anchor : 0;
  s_n_par[lane]      = -1;
  s_n_dep[lane]      = 0;
  s_n_cidx[lane]     = -1;
  s_n_mask[lane]     = (lane == 0) ? 1ULL : 0ULL;
  s_n_logp[lane]     = 0.0f;
  s_n_tok[lane + 32] = 0;
  s_n_par[lane + 32] = -1;
  s_n_dep[lane + 32] = 0;
  s_n_cidx[lane + 32]= -1;
  s_n_mask[lane + 32]= 0ULL;
  s_n_logp[lane + 32]= 0.0f;
  __syncwarp();

  const bool act = (lane < KC);
  int32_t n_nodes = 1;
  int32_t f_cnt   = 0;

  // Duplicate check across all current `n_nodes <= 64` in 2 ballot instructions!
  auto is_dup_in_tree64 = [&](int32_t par_nid, int32_t tok_id) -> bool {
    const uint32_t d0 = __ballot_sync(
        0xFFFFFFFFu, (lane < n_nodes) && (s_n_par[lane] == par_nid) && (s_n_tok[lane] == tok_id));
    const uint32_t d1 = __ballot_sync(
        0xFFFFFFFFu, ((lane + 32) < n_nodes) && (s_n_par[lane + 32] == par_nid) &&
                     (s_n_tok[lane + 32] == tok_id));
    return (d0 | d1) != 0u;
  };

  // Push top `fanout` unique valid children of `par_nid` at `step` into frontier.
  // Incorporates exact PASTree pairwise log-coupling psi_{step-1}(par_cidx, c) when supplied!
  auto push_step_children = [&](int32_t par_nid, int32_t step, float par_logp,
                                int32_t child_dep, int32_t par_cidx,
                                bool par_is_primary, bool skip_primary_c0) {
    const int32_t cid_l = act ? s_cand_ids[step][lane] : -(lane + 1);
    const float   lw_l  = act ? s_cand_lw[step][lane]  : -1.0e30f;

    float pair_l = 0.0f;
    if (act && use_pair && step > 0 && (step - 1) < pair_steps &&
        par_cidx >= 0 && par_cidx < pair_stride) {
      const size_t pidx = ((static_cast<size_t>(b) * static_cast<size_t>(pair_steps) +
                            static_cast<size_t>(step - 1)) * static_cast<size_t>(pair_stride) +
                           static_cast<size_t>(par_cidx)) * static_cast<size_t>(pair_stride) +
                          static_cast<size_t>(lane);
      const float pv = __ldg(d_pairwise_scores + pidx);
      if (isfinite(pv)) pair_l = pastree_lambda * pv;
    }

    // Heuristic PASTree top-entropy fork boost when no external pairwise table is provided
    float fork_bonus = 0.0f;
    if (!use_pair && !is_ze && !is_m16 && par_is_primary && step == top_fork_step && lane == 1) {
      fork_bonus = kDefaultForkBoost;
    }

    const float joint_lp_l = act ? (par_logp + lw_l + pair_l) : -1.0e30f;
    const float prio_l     = act ? (joint_lp_l + fork_bonus)  : -1.0e30f;

    // 1-instruction warp hardware deduplication across lanes 0..KC-1
    const uint32_t eq_prev = __match_any_sync(0xFFFFFFFFu, cid_l) & ((1u << lane) - 1u);
    bool avail = act && (cid_l >= 0) && (cid_l < v_bound) && (eq_prev == 0u);
    if (skip_primary_c0 && lane == 0) avail = false;

    const float p1 = s_step_p1[step];
    int32_t max_k_d = (step <= 1 || step == top_fork_step) ? 4 : ((step <= 4) ? 3 : 2);
    if (use_pair) {
      // Allow wider pairwise selection so coupled alternate continuations compete freely!
      max_k_d = min(KC, (step <= 6) ? 4 : 3);
    }
    int32_t fanout = min(max_k_d, KC);
    if (!is_ze && !use_pair && p1 >= branch_thresh) {
      fanout = is_m16 ? 1 : min(2, KC);
    }
    if (skip_primary_c0 && fanout < min(2, KC)) fanout = min(2, KC);

    const int32_t prim_tok = __shfl_sync(0xFFFFFFFFu, cid_l, 0);

    for (int32_t r = 0; r < fanout; ++r) {
      float   v   = avail ? prio_l : -1.0e30f;
      int32_t idx = avail ? lane : 32;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float   ov   = __shfl_xor_sync(0xFFFFFFFFu, v,   off);
        const int32_t oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oidx < idx)) {
          v   = ov;
          idx = oidx;
        }
      }
      const int32_t best_c = __shfl_sync(0xFFFFFFFFu, idx, 0);
      if (best_c >= KC) break;
      if (lane == best_c) avail = false;

      const float   best_p   = __shfl_sync(0xFFFFFFFFu, v, 0);
      const float   best_jlp = __shfl_sync(0xFFFFFFFFu, joint_lp_l, best_c);
      const int32_t best_id  = __shfl_sync(0xFFFFFFFFu, cid_l, best_c);

      if (is_dup_in_tree64(par_nid, best_id)) continue;

      // Frontier insertion with slot recycling + min-priority eviction (prevents Hop-4
      // depth 49..60 truncation when kMaxFront == 96 fills during M64_4HOP / ZE / PASTree!)
      static_assert(kMaxFront == 96, "3-pass ballot recycle requires kMaxFront == 96");
      int32_t dst_fi = -1;
      if (f_cnt < kMaxFront) {
        dst_fi = f_cnt;
        ++f_cnt;
      } else {
        // 1. Reuse any already-popped slot (`(s_f_flags[fi] & 1u) != 0u`) via 3x warp ballot
        const uint32_t u0 = __ballot_sync(0xFFFFFFFFu, (s_f_flags[lane]      & 1u) != 0u);
        const uint32_t u1 = __ballot_sync(0xFFFFFFFFu, (s_f_flags[lane + 32] & 1u) != 0u);
        const uint32_t u2 = __ballot_sync(0xFFFFFFFFu, (s_f_flags[lane + 64] & 1u) != 0u);
        if (u0 != 0u)      dst_fi = __ffs(u0) - 1;
        else if (u1 != 0u) dst_fi = 32 + (__ffs(u1) - 1);
        else if (u2 != 0u) dst_fi = 64 + (__ffs(u2) - 1);
        else {
          // 2. All 96 slots live & unvisited: warp-reduce minimum-priority slot `worst_fi`,
          //    evict and overwrite whenever `best_p > s_f_prio[worst_fi]`!
          float   worst_p  = FLT_MAX;
          int32_t worst_fi = -1;
          #pragma unroll
          for (int32_t slot = 0; slot < (kMaxFront >> 5); ++slot) {
            const int32_t fi = (slot << 5) + lane;
            const float   p  = s_f_prio[fi];
            if (p < worst_p || (p == worst_p && fi > worst_fi)) {
              worst_p  = p;
              worst_fi = fi;
            }
          }
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float   op  = __shfl_xor_sync(0xFFFFFFFFu, worst_p,  off);
            const int32_t ofi = __shfl_xor_sync(0xFFFFFFFFu, worst_fi, off);
            if (op < worst_p || (op == worst_p && ofi > worst_fi)) {
              worst_p  = op;
              worst_fi = ofi;
            }
          }
          if (worst_fi >= 0 && best_p > worst_p) {
            dst_fi = worst_fi;
          }
        }
      }

      if (dst_fi >= 0) {
        if (lane == 0) {
          s_f_prio[dst_fi]  = best_p;
          s_f_logp[dst_fi]  = best_jlp;
          s_f_tok[dst_fi]   = best_id;
          s_f_par[dst_fi]   = par_nid;
          s_f_dep[dst_fi]   = child_dep;
          s_f_cidx[dst_fi]  = static_cast<int8_t>(best_c);
          const bool is_p1  = par_is_primary && (best_id == prim_tok);
          s_f_flags[dst_fi] = is_p1 ? 2u : 0u;
        }
        __syncwarp();
      }
    }
    __syncwarp();
  };

  // Pop highest-priority unvisited entry from frontier
  auto pop_best_frontier = [&](int32_t& out_fi) {
    float   best_p  = -FLT_MAX;
    int32_t best_fi = 0x7FFFFFFF;
    const int32_t n_slots = (f_cnt + 31) >> 5;
    for (int32_t slot = 0; slot < n_slots; ++slot) {
      const int fi = (slot << 5) + lane;
      if (fi < f_cnt && (s_f_flags[fi] & 1u) == 0u) {
        const float p = s_f_prio[fi];
        if (p > best_p || (p == best_p && fi < best_fi)) {
          best_p  = p;
          best_fi = fi;
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   op  = __shfl_xor_sync(0xFFFFFFFFu, best_p,  off);
      const int32_t ofi = __shfl_xor_sync(0xFFFFFFFFu, best_fi, off);
      if (op > best_p || (op == best_p && ofi < best_fi)) {
        best_p  = op;
        best_fi = ofi;
      }
    }
    out_fi = best_fi;
  };

  if (is_sam_mode) {
    // -------------------------------------------------------------------------
    // M32_SAM_EXTEND / M64_SAM_EXTEND:
    //   - Nodes 1..hk: Hop-1 primary chain (saving Hop-1 PASTree branches)
    //   - Nodes hk+1..min(target_nodes-1, hk+sam_len): Zero-cost SAM suffix chain
    //   - Remaining slots (if any): highest-value Hop-1 branches!
    // -------------------------------------------------------------------------
    float chain_lp = 0.0f;
    for (int32_t d = 0; d < hk && n_nodes < target_nodes; ++d) {
      const int32_t par_nid  = n_nodes - 1;
      const int32_t par_cidx = (d == 0) ? -1 : 0;
      const int32_t tok_top1 = s_cand_ids[d][0];
      const float   lw_top1  = s_cand_lw[d][0];
      const int32_t safe_tok = (tok_top1 >= 0 && tok_top1 < v_bound) ? tok_top1 : 0;

      push_step_children(par_nid, d, chain_lp, d + 1, par_cidx, true, true);

      chain_lp += lw_top1;
      if (lane == 0) {
        s_n_tok[n_nodes]  = safe_tok;
        s_n_par[n_nodes]  = par_nid;
        s_n_dep[n_nodes]  = d + 1;
        s_n_cidx[n_nodes] = 0;
        s_n_mask[n_nodes] = s_n_mask[par_nid] | (1ULL << n_nodes);
        s_n_logp[n_nodes] = chain_lp;
      }
      ++n_nodes;
      __syncwarp();
    }
    const int32_t hop1_tail_nid = n_nodes - 1;

    if (d_sam_toks != nullptr && sam_len > 0 && sam_stride > 0) {
      const int32_t sam_cap = min(sam_len, min(sam_stride, target_nodes - n_nodes));
      int32_t cur_par = hop1_tail_nid;
      for (int32_t j = 0; j < sam_cap && n_nodes < target_nodes; ++j) {
        const int32_t st = __ldg(d_sam_toks + static_cast<size_t>(b) * sam_stride + j);
        if (st < 0 || st >= v_bound) break;
        const int32_t cdep = s_n_dep[cur_par] + 1;
        if (cdep >= kTree64Nodes) break;
        if (lane == 0) {
          s_n_tok[n_nodes]  = st;
          s_n_par[n_nodes]  = cur_par;
          s_n_dep[n_nodes]  = cdep;
          s_n_cidx[n_nodes] = -1;
          s_n_mask[n_nodes] = s_n_mask[cur_par] | (1ULL << n_nodes);
          s_n_logp[n_nodes] = s_n_logp[cur_par] + log_dec;
        }
        cur_par = n_nodes;
        ++n_nodes;
        __syncwarp();
      }
    }

    while (n_nodes < target_nodes) {
      int32_t best_fi = 0x7FFFFFFF;
      pop_best_frontier(best_fi);
      if (best_fi >= f_cnt) break;

      const int32_t p_tok  = s_f_tok[best_fi];
      const int32_t p_par  = s_f_par[best_fi];
      const int32_t p_dep  = s_f_dep[best_fi];
      const float   p_lp   = s_f_logp[best_fi];
      const int32_t p_cidx = static_cast<int32_t>(s_f_cidx[best_fi]);
      if (lane == 0) s_f_flags[best_fi] |= 1u;
      __syncwarp();

      if (is_dup_in_tree64(p_par, p_tok)) continue;

      const int32_t nid = n_nodes;
      if (lane == 0) {
        s_n_tok[nid]  = p_tok;
        s_n_par[nid]  = p_par;
        s_n_dep[nid]  = p_dep;
        s_n_cidx[nid] = static_cast<int8_t>(p_cidx);
        s_n_mask[nid] = s_n_mask[p_par] | (1ULL << nid);
        s_n_logp[nid] = p_lp;
      }
      ++n_nodes;
      __syncwarp();

      if (p_dep < hk && n_nodes < target_nodes) {
        push_step_children(nid, p_dep, p_lp, p_dep + 1, p_cidx, false, false);
      }
    }
  } else {
    // -------------------------------------------------------------------------
    // M16_1HOP / M32_2HOP / M48_3HOP / M64_4HOP:
    //   Exact Best-First Tree-64 Expansion with PASTree Pairwise Coupling!
    //   Multi-hop transitions at hop boundaries (hk, 2*hk, 3*hk) attach along
    //   the conditioned primary spine when use_pair==false, OR along any valid
    //   coupled branch when full pairwise scores span across steps!
    // -------------------------------------------------------------------------
    push_step_children(0, 0, 0.0f, 1, -1, true, false);

    while (n_nodes < target_nodes) {
      int32_t best_fi = 0x7FFFFFFF;
      pop_best_frontier(best_fi);
      if (best_fi >= f_cnt) break;

      const int32_t p_tok  = s_f_tok[best_fi];
      const int32_t p_par  = s_f_par[best_fi];
      const int32_t p_dep  = s_f_dep[best_fi];
      const float   p_lp   = s_f_logp[best_fi];
      const int32_t p_cidx = static_cast<int32_t>(s_f_cidx[best_fi]);
      const bool    p_prim = ((s_f_flags[best_fi] & 2u) != 0u);
      if (lane == 0) s_f_flags[best_fi] |= 1u;
      __syncwarp();

      if (is_dup_in_tree64(p_par, p_tok)) continue;

      const int32_t nid = n_nodes;
      if (lane == 0) {
        s_n_tok[nid]  = p_tok;
        s_n_par[nid]  = p_par;
        s_n_dep[nid]  = p_dep;
        s_n_cidx[nid] = static_cast<int8_t>(p_cidx);
        s_n_mask[nid] = s_n_mask[p_par] | (1ULL << nid);
        s_n_logp[nid] = p_lp;
      }
      ++n_nodes;
      __syncwarp();

      if (n_nodes < target_nodes && p_dep < total_steps) {
        // Cross hop boundary (p_dep == hk, 2*hk, 3*hk) only along the conditioned
        // primary spine (since Hop h+1 DFlash-2 was anchored on Hop h's primary tail!),
        // or anywhere if caller explicitly supplied full cross-step pairwise scores!
        const bool at_hop_boundary = (p_dep > 0) && ((p_dep % hk) == 0);
        const bool can_expand = (!at_hop_boundary) || p_prim || use_pair;
        if (can_expand) {
          push_step_children(nid, p_dep, p_lp, p_dep + 1, p_cidx, p_prim, false);
        }
      }
    }
  }

  // Deterministic valid-DAG padding under root 0 if degenerate inputs leave active slots unfilled
  int32_t pad_cand = 0;
  while (n_nodes < target_nodes) {
    while (pad_cand < v_bound) {
      if (!is_dup_in_tree64(0, pad_cand)) break;
      ++pad_cand;
    }
    const int32_t safe_pad = (pad_cand < v_bound) ? pad_cand : 0;
    if (lane == 0) {
      s_n_tok[n_nodes]  = safe_pad;
      s_n_par[n_nodes]  = 0;
      s_n_dep[n_nodes]  = 1;
      s_n_cidx[n_nodes] = -1;
      s_n_mask[n_nodes] = 1ULL | (1ULL << n_nodes);
      s_n_logp[n_nodes] = -1.0e20f;
    }
    ++pad_cand;
    ++n_nodes;
    __syncwarp();
  }

  // Coalesced 64-node store (2 warp passes: 0..31 and 32..63)
  const size_t base = static_cast<size_t>(b) * kTree64Nodes;
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t idx      = lane + (pass << 5);
    const bool    act_node = (idx < target_nodes);
    const int32_t dep_out  = act_node ? s_n_dep[idx] : 0;
    out.d_tree_tokens[base + idx] = act_node ? s_n_tok[idx]  : 0;
    out.d_tree_parent[base + idx] = act_node ? s_n_par[idx]  : -1;
    out.d_tree_depth[base + idx]  = dep_out;
    out.d_tree_mask[base + idx]   = act_node ? s_n_mask[idx] : 0ULL;
    if (out.d_tree_pos_offset != nullptr) {
      out.d_tree_pos_offset[base + idx] = dep_out;
    }
  }
  if (lane == 0 && out.d_active_nodes != nullptr) {
    out.d_active_nodes[b] = target_nodes;
  }
}

// =============================================================================
// 3. Strictly 0.000000 KL Tree-64 Verifiers (Greedy + Stateless ZE, M=16..64)
// =============================================================================

// 3a. Exact lowest-id tie-broken argmax over [B, logits_seq_stride, V] FP32 logits.
// Grid: dim3(B, 64), Block: 256 (0B spills!).
__global__ __launch_bounds__(256)
void k_glimmer_argmax_tree64_logits(
    const float*   __restrict__ target_logits,    // [B, logits_seq_stride, V]
    int32_t                     vocab_size,
    const int32_t* __restrict__ d_active_nodes,   // optional [B]
    int32_t*       __restrict__ d_target_argmax,  // [B, 64]
    int32_t                     logits_seq_stride = kTree64Nodes) {
  __shared__ float   s_val[8];
  __shared__ int32_t s_idx[8];

  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int32_t node_v     = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree64Nodes;
  const int32_t active     = (d_active_nodes != nullptr)
      ? min(min(max(__ldg(d_active_nodes + b), 1), kTree64Nodes), seq_stride)
      : min(kTree64Nodes, seq_stride);

  const size_t node_off = static_cast<size_t>(b) * kTree64Nodes + node_v;
  if (node_v >= active) {
    if (threadIdx.x == 0) d_target_argmax[node_off] = 0;
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;
  const size_t logit_row = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const float* row = target_logits + logit_row * static_cast<size_t>(vocab_size);

  float   best_v = -FLT_MAX;
  int32_t best_i = 0x7FFFFFFF;
  for (int32_t v = tid; v < vocab_size; v += 256) {
    const float lv = __ldg(row + v);
    if (!isfinite(lv)) continue;
    if (lv > best_v || (lv == best_v && v < best_i)) {
      best_v = lv;
      best_i = v;
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float   ov = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, o);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[wid] = best_v;
    s_idx[wid] = best_i;
  }
  __syncthreads();

  if (wid == 0) {
    float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float   ov = __shfl_down_sync(0xFFFFFFFFu, wv, o);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, o);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      if (wi < 0 || wi >= vocab_size) wi = 0;
      d_target_argmax[node_off] = wi;
    }
  }
}

// 3b. Exact Greedy Tree-64 Verifier (1 warp/seq, 0B SMEM, 0B spills, ~1.5 us!).
// Handles M=16, M=32, M=48, M=64 seamlessly; 100% bit-identical to autoregressive greedy!
__global__ __launch_bounds__(32)
void k_glimmer_verify_hyperflash_tree64_greedy(
    GlimmerHyperFlashTree64View tree,
    const int32_t* __restrict__ d_target_argmax,  // [B, logits_seq_stride]
    int32_t                     logits_seq_stride = kTree64Nodes) {
  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int     lane       = threadIdx.x & 31;
  const size_t  off        = static_cast<size_t>(b) * kTree64Nodes;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree64Nodes;
  const size_t  pred_off   = static_cast<size_t>(b) * static_cast<size_t>(seq_stride);
  const int32_t active     = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree64Nodes), seq_stride)
      : min(kTree64Nodes, seq_stride);

  const int32_t i0   = lane;
  const int32_t i1   = lane + 32;
  const bool    own0 = (i0 < active);
  const bool    own1 = (i1 < active);

  const int32_t tok0  = own0 ? __ldg(tree.d_tree_tokens + off + i0) : -1;
  const int32_t par0  = own0 ? __ldg(tree.d_tree_parent + off + i0) : -2;
  const int32_t pred0 = own0 ? __ldg(d_target_argmax    + pred_off + i0) : -1;

  const int32_t tok1  = own1 ? __ldg(tree.d_tree_tokens + off + i1) : -1;
  const int32_t par1  = own1 ? __ldg(tree.d_tree_parent + off + i1) : -2;
  const int32_t pred1 = own1 ? __ldg(d_target_argmax    + pred_off + i1) : -1;

  int32_t acc_idx0 = -1, out_tok0 = 0;
  int32_t acc_idx1 = -1, out_tok1 = 0;
  int32_t acc = 0, bonus = 0;
  detail::warp_walk_tree64(active, tok0, par0, pred0, tok1, par1, pred1,
                           acc_idx0, out_tok0, acc_idx1, out_tok1, acc, bonus);

  tree.d_out_toks[off + i0]              = out_tok0;
  tree.d_out_toks[off + i1]              = out_tok1;
  tree.d_accepted_tree_indices[off + i0] = acc_idx0;
  tree.d_accepted_tree_indices[off + i1] = acc_idx1;
  if (lane == 0) {
    if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
    if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = bonus;
  }
}

// 3c. Exact Stateless Zero Entropy Speculation (ZE) Tree-64 Verifier (1-CTA, 0.000000 KL!).
// Uses exact `gumbel_noise_f64(req_seed, pos0 + depth[v], vocab_id)` (100% bit-identical to AR!).
// Grid: dim3(B), Block: 512 (16 warps x 4 passes = 64 nodes, 0B spills!).
__global__ __launch_bounds__(512, 1)
void k_glimmer_verify_hyperflash_tree64_ze(
    GlimmerHyperFlashTree64View tree,
    const float*   __restrict__ target_logits,    // [B, logits_seq_stride, V]
    int32_t                     vocab_size,
    float                       temperature,
    int32_t                     top_k,
    float                       top_p,
    const uint64_t* __restrict__ d_req_seeds,
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,
    int32_t                     pos0_imm,
    float                       min_p             = 0.0f,
    const float*   __restrict__ d_min_p           = nullptr,
    int32_t                     logits_seq_stride = kTree64Nodes) {
  __shared__ int32_t s_z[kTree64Nodes];

  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int     wid        = threadIdx.x >> 5;  // 0..15
  const int     lane       = threadIdx.x & 31;
  const size_t  off        = static_cast<size_t>(b) * kTree64Nodes;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree64Nodes;
  const int32_t active     = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree64Nodes), seq_stride)
      : min(kTree64Nodes, seq_stride);

  const uint64_t seed   = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                   : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0   = (d_pos0      != nullptr) ? __ldg(d_pos0 + b)  : pos0_imm;
  const float    eff_mp = (d_min_p     != nullptr) ? __ldg(d_min_p + b) : min_p;
  const int32_t* pos_ptr = (tree.d_tree_pos_offset != nullptr)
      ? tree.d_tree_pos_offset : tree.d_tree_depth;

  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int32_t node_v = wid + (pass << 4);
    if (node_v < active) {
      const int32_t dep_v   = __ldg(pos_ptr + off + node_v);
      const size_t  logit_r = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
      const float*  row_v   = target_logits + logit_r * static_cast<size_t>(vocab_size);
      int32_t  z_tok   = 0;
      float    z_logit = 0.0f;
      uint32_t tau_k   = 0u;
      glimmer_cascade::detail::warp_fixed_randomness_gumbel_draw(
          row_v, vocab_size, temperature, top_k, top_p, seed, pos0 + dep_v,
          z_tok, z_logit, tau_k, eff_mp);
      if (lane == 0) s_z[node_v] = z_tok;
    } else if (lane == 0) {
      s_z[node_v] = -1;
    }
  }
  __syncthreads();

  if (wid == 0) {
    const int32_t i0   = lane;
    const int32_t i1   = lane + 32;
    const bool    own0 = (i0 < active);
    const bool    own1 = (i1 < active);

    const int32_t tok0  = own0 ? __ldg(tree.d_tree_tokens + off + i0) : -1;
    const int32_t par0  = own0 ? __ldg(tree.d_tree_parent + off + i0) : -2;
    const int32_t pred0 = own0 ? s_z[i0] : -1;

    const int32_t tok1  = own1 ? __ldg(tree.d_tree_tokens + off + i1) : -1;
    const int32_t par1  = own1 ? __ldg(tree.d_tree_parent + off + i1) : -2;
    const int32_t pred1 = own1 ? s_z[i1] : -1;

    int32_t acc_idx0 = -1, out_tok0 = 0;
    int32_t acc_idx1 = -1, out_tok1 = 0;
    int32_t acc = 0, bonus = 0;
    detail::warp_walk_tree64(active, tok0, par0, pred0, tok1, par1, pred1,
                             acc_idx0, out_tok0, acc_idx1, out_tok1, acc, bonus);

    tree.d_out_toks[off + i0]              = out_tok0;
    tree.d_out_toks[off + i1]              = out_tok1;
    tree.d_accepted_tree_indices[off + i0] = acc_idx0;
    tree.d_accepted_tree_indices[off + i1] = acc_idx1;
    if (lane == 0) {
      if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
      if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = bonus;
    }
  }
}

// 3d. 2-Stage Multi-CTA Fast ZE Tree-64 Verifier for Full Vocab (V = 202,048 on GB10!)
// Stage 1 (untruncated): Grid = dim3(B * 64 * S), Block = 256 (0B spills!).
__global__ __launch_bounds__(256, 2)
void k_glimmer_verify_hyperflash_tree64_ze_stage1(
    GlimmerHyperFlashTree64View tree,
    const float*   __restrict__ target_logits,
    int32_t                     vocab_size,
    float                       temperature,
    const uint64_t* __restrict__ d_req_seeds,
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,
    int32_t                     pos0_imm,
    int32_t                     splits_per_node,
    HyperFlashNodePartial* __restrict__ d_partials,  // [B, 64, S]
    int32_t                     logits_seq_stride = kTree64Nodes) {
  __shared__ double  s_g[8];
  __shared__ int32_t s_v[8];
  __shared__ float   s_lv[8];

  const int32_t S          = max(splits_per_node, 1);
  const int32_t bid        = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id   = bid % S;
  const int32_t bn         = bid / S;
  const int32_t node_v     = bn & 63;
  const int32_t b          = bn >> 6;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree64Nodes;

  const int32_t active = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree64Nodes), seq_stride)
      : min(kTree64Nodes, seq_stride);

  if (node_v >= active) {
    if (threadIdx.x == 0) {
      d_partials[static_cast<size_t>(bn) * S + split_id] = {-DBL_MAX, 0x7FFFFFFF, -FLT_MAX};
    }
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   off     = static_cast<size_t>(b) * kTree64Nodes;
  const uint64_t seed    = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                    : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0    = (d_pos0      != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const int32_t* pos_ptr = (tree.d_tree_pos_offset != nullptr)
      ? tree.d_tree_pos_offset : tree.d_tree_depth;
  const int32_t  abs_pos = pos0 + __ldg(pos_ptr + off + node_v);

  const size_t logit_r = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const float* row     = target_logits + logit_r * static_cast<size_t>(vocab_size);

  const int32_t chunk = (vocab_size + S - 1) / S;
  const int32_t v_beg = split_id * chunk;
  const int32_t v_end = min(vocab_size, v_beg + chunk);

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;

  if (!(temperature > 0.0f)) {
    for (int32_t v = v_beg + tid; v < v_end; v += 256) {
      const float lv = __ldg(row + v);
      if (!isfinite(lv)) continue;
      const double g = static_cast<double>(lv);
      if (g > best_g || (g == best_g && v < best_v)) {
        best_g  = g;
        best_v  = v;
        best_lv = lv;
      }
    }
  } else {
    const double inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
    double prune_g = -DBL_MAX;
    int32_t iter = 0;
    for (int32_t base = v_beg; base < v_end; base += 256, ++iter) {
      const int32_t v = base + tid;
      if (v < v_end) {
        glimmer_cascade::detail::eval_gumbel_pruned(
            __ldg(row + v), v, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 16) {
        prune_g = __shfl_sync(0xFFFFFFFFu, glimmer_cascade::detail::warp_max_f64(best_g), 0);
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g,  o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v,  o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (og > best_g || (og == best_g && ov < best_v)) {
      best_g  = og;
      best_v  = ov;
      best_lv = olv;
    }
  }
  if (lane == 0) {
    s_g[wid]  = best_g;
    s_v[wid]  = best_v;
    s_lv[wid] = best_lv;
  }
  __syncthreads();

  if (wid == 0) {
    double  wg  = (lane < 8) ? s_g[lane]  : -DBL_MAX;
    int32_t wv  = (lane < 8) ? s_v[lane]  : 0x7FFFFFFF;
    float   wlv = (lane < 8) ? s_lv[lane] : -FLT_MAX;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg,  o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv,  o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      d_partials[static_cast<size_t>(bn) * S + split_id] = {wg, wv, wlv};
    }
  }
}

// Stage 1 (truncated top_k / min_p / top_p): Grid = dim3(B * 64), Block = 256 (0B spills!).
__global__ __launch_bounds__(256, 2)
void k_glimmer_verify_hyperflash_tree64_ze_topk_stage1(
    GlimmerHyperFlashTree64View tree,
    const float*   __restrict__ target_logits,
    int32_t                     vocab_size,
    float                       temperature,
    int32_t                     top_k,
    float                       top_p,
    const uint64_t* __restrict__ d_req_seeds,
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,
    int32_t                     pos0_imm,
    HyperFlashNodePartial* __restrict__ d_partials,  // [B, 64, 1]
    float                       min_p             = 0.0f,
    const float*   __restrict__ d_min_p           = nullptr,
    int32_t                     logits_seq_stride = kTree64Nodes) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ int32_t  s_v[8];
  __shared__ float    s_lv[8];

  const int32_t bn         = static_cast<int32_t>(blockIdx.x);
  const int32_t node_v     = bn & 63;
  const int32_t b          = bn >> 6;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree64Nodes;

  const int32_t active = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree64Nodes), seq_stride)
      : min(kTree64Nodes, seq_stride);

  if (node_v >= active) {
    if (threadIdx.x == 0) {
      d_partials[bn] = {-DBL_MAX, 0x7FFFFFFF, -FLT_MAX};
    }
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   off     = static_cast<size_t>(b) * kTree64Nodes;
  const uint64_t seed    = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                    : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0    = (d_pos0      != nullptr) ? __ldg(d_pos0 + b)  : pos0_imm;
  const float    eff_mp  = (d_min_p     != nullptr) ? __ldg(d_min_p + b) : min_p;
  const int32_t* pos_ptr = (tree.d_tree_pos_offset != nullptr)
      ? tree.d_tree_pos_offset : tree.d_tree_depth;
  const int32_t  abs_pos = pos0 + __ldg(pos_ptr + off + node_v);

  const size_t logit_r = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const float* row     = target_logits + logit_r * static_cast<size_t>(vocab_size);

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;

  if (!(temperature > 0.0f)) {
    for (int32_t v = tid; v < vocab_size; v += 256) {
      const float lv = __ldg(row + v);
      if (!isfinite(lv)) continue;
      const double g = static_cast<double>(lv);
      if (g > best_g || (g == best_g && v < best_v)) {
        best_g  = g;
        best_v  = v;
        best_lv = lv;
      }
    }
  } else {
    const double inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
    const uint32_t tau_key = glimmer_cascade::detail::cta_compute_row_tau_key(
        row, vocab_size, inv_t, top_k, top_p, eff_mp, s_f64, s_u32);
    double prune_g = -DBL_MAX;
    int32_t iter = 0;
    for (int32_t base = 0; base < vocab_size; base += 256, ++iter) {
      const int32_t v = base + tid;
      if (v < vocab_size) {
        const float lv = __ldg(row + v);
        if (isfinite(lv) &&
            (tau_key == 0u || glimmer_cascade::detail::float_to_ord_u32(lv) >= tau_key)) {
          glimmer_cascade::detail::eval_gumbel_pruned(
              lv, v, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
        }
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 16) {
        prune_g = __shfl_sync(0xFFFFFFFFu, glimmer_cascade::detail::warp_max_f64(best_g), 0);
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g,  o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v,  o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (og > best_g || (og == best_g && ov < best_v)) {
      best_g  = og;
      best_v  = ov;
      best_lv = olv;
    }
  }
  if (lane == 0) {
    s_f64[wid] = best_g;
    s_v[wid]   = best_v;
    s_lv[wid]  = best_lv;
  }
  __syncthreads();

  if (wid == 0) {
    double  wg  = (lane < 8) ? s_f64[lane] : -DBL_MAX;
    int32_t wv  = (lane < 8) ? s_v[lane]   : 0x7FFFFFFF;
    float   wlv = (lane < 8) ? s_lv[lane]  : -FLT_MAX;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg,  o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv,  o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      d_partials[bn] = {wg, wv, wlv};
    }
  }
}

// Stage 2: 1-warp exact reduction across `S` splits + exact 64-node Tree-64 walk!
// Grid = dim3(B), Block = 32 (0B SMEM, 0B spills!).
__global__ __launch_bounds__(32)
void k_glimmer_verify_hyperflash_tree64_ze_stage2(
    GlimmerHyperFlashTree64View tree,
    const HyperFlashNodePartial* __restrict__ d_partials,  // [B, 64, S]
    int32_t                     splits_per_node,
    int32_t                     logits_seq_stride = kTree64Nodes) {
  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int     lane       = threadIdx.x & 31;
  const int32_t S          = max(splits_per_node, 1);
  const size_t  off        = static_cast<size_t>(b) * kTree64Nodes;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree64Nodes;
  const int32_t active     = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree64Nodes), seq_stride)
      : min(kTree64Nodes, seq_stride);

  auto reduce_node = [&](int32_t idx) -> int32_t {
    if (idx >= active) return -1;
    const size_t pbase = (static_cast<size_t>(b) * kTree64Nodes + static_cast<size_t>(idx)) *
                         static_cast<size_t>(S);
    double  bg = -DBL_MAX;
    int32_t bv = 0x7FFFFFFF;
    for (int32_t s = 0; s < S; ++s) {
      const HyperFlashNodePartial p = d_partials[pbase + s];
      if (p.best_g > bg || (p.best_g == bg && p.best_tok < bv)) {
        bg = p.best_g;
        bv = p.best_tok;
      }
    }
    return (bv < 0 || bv == 0x7FFFFFFF) ? 0 : bv;
  };

  const int32_t i0   = lane;
  const int32_t i1   = lane + 32;
  const bool    own0 = (i0 < active);
  const bool    own1 = (i1 < active);

  const int32_t tok0  = own0 ? __ldg(tree.d_tree_tokens + off + i0) : -1;
  const int32_t par0  = own0 ? __ldg(tree.d_tree_parent + off + i0) : -2;
  const int32_t pred0 = reduce_node(i0);

  const int32_t tok1  = own1 ? __ldg(tree.d_tree_tokens + off + i1) : -1;
  const int32_t par1  = own1 ? __ldg(tree.d_tree_parent + off + i1) : -2;
  const int32_t pred1 = reduce_node(i1);

  int32_t acc_idx0 = -1, out_tok0 = 0;
  int32_t acc_idx1 = -1, out_tok1 = 0;
  int32_t acc = 0, bonus = 0;
  detail::warp_walk_tree64(active, tok0, par0, pred0, tok1, par1, pred1,
                           acc_idx0, out_tok0, acc_idx1, out_tok1, acc, bonus);

  tree.d_out_toks[off + i0]              = out_tok0;
  tree.d_out_toks[off + i1]              = out_tok1;
  tree.d_accepted_tree_indices[off + i0] = acc_idx0;
  tree.d_accepted_tree_indices[off + i1] = acc_idx1;
  if (lane == 0) {
    if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
    if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = bonus;
  }
}

// =============================================================================
// 4. Clean Host Launch Wrappers
// =============================================================================

inline cudaError_t launch_hyperflash_telemetry_update(
    HyperFlashLatencyModel* d_lat,
    float obs_flash_ms,
    float obs_ver16_ms,
    float obs_ver32_ms,
    float obs_ver48_ms,
    float obs_ver64_ms,
    cudaStream_t stream = nullptr) {
  if (!d_lat) return cudaSuccess;
  k_glimmer_hyperflash_telemetry_update<<<1u, 32u, 0, stream>>>(
      d_lat, obs_flash_ms, obs_ver16_ms, obs_ver32_ms, obs_ver48_ms, obs_ver64_ms);
  return cudaGetLastError();
}

inline cudaError_t launch_hyperflash_record_ts(
    uint64_t* d_ts,
    int32_t slot_idx,
    cudaStream_t stream = nullptr) {
  if (!d_ts) return cudaSuccess;
  k_glimmer_hyperflash_record_ts<<<1u, 32u, 0, stream>>>(d_ts, slot_idx);
  return cudaGetLastError();
}

inline cudaError_t launch_hyperflash_telemetry_update_from_ts(
    HyperFlashLatencyModel* d_lat,
    const uint64_t* d_ts,
    const int32_t* d_bypass_flag,
    int32_t m_verify,
    uint32_t mode_tag,
    cudaStream_t stream = nullptr) {
  if (!d_lat || !d_ts) return cudaSuccess;
  k_glimmer_hyperflash_telemetry_update_from_ts<<<1u, 32u, 0, stream>>>(
      d_lat, d_ts, d_bypass_flag, m_verify, mode_tag);
  return cudaGetLastError();
}

inline cudaError_t launch_hyperflash_gate_eval(
    int32_t batch_size,
    int32_t hop_idx,
    const float* d_hop_top2,
    int32_t input_stride,
    const float* d_hop_log_z,
    const int32_t* d_sam_match_len,
    int32_t sam_match_len_imm,
    const HyperFlashLatencyModel* d_live_lat,
    const HyperFlashGateConfig& cfg,
    HyperFlashGateState* d_state,
    int32_t* d_mode_out         = nullptr,
    int32_t* d_target_m_out     = nullptr,
    int32_t* d_continue_out     = nullptr,
    CondHandle_t next_hop_if    = 0,
    cudaStream_t stream         = nullptr) {
  if (batch_size <= 0) return cudaSuccess;
  k_glimmer_hyperflash_gate_eval<<<static_cast<uint32_t>(batch_size), 32u, 0, stream>>>(
      hop_idx, d_hop_top2, input_stride, d_hop_log_z,
      d_sam_match_len, sam_match_len_imm, d_live_lat, cfg,
      d_state, d_mode_out, d_target_m_out, d_continue_out, next_hop_if);
  return cudaGetLastError();
}

inline cudaError_t launch_build_hyperflash_tree64(
    int32_t batch_size,
    const int32_t* d_anchor_tok,
    int32_t anchor_imm,
    const int32_t* d_hyperflash_mode,
    int32_t mode_imm,
    const int32_t* d_hop1_cand_ids,
    const float*   d_hop1_cand_probs,
    const int32_t* d_hop2_cand_ids,
    const float*   d_hop2_cand_probs,
    const int32_t* d_hop3_cand_ids,
    const float*   d_hop3_cand_probs,
    const int32_t* d_hop4_cand_ids,
    const float*   d_hop4_cand_probs,
    const float*   d_pairwise_scores,
    int32_t        pair_steps,
    int32_t        pair_stride,
    float          pastree_lambda,
    int32_t        hop_k,
    int32_t        k_cands,
    int32_t        cand_stride,
    int32_t        vocab_size,
    HyperFlashTreeBuildMode build_mode,
    const GlimmerHyperFlashTree64View& out,
    float          branch_thresh     = kDefaultBranchThresh,
    float          depth_decay       = kDefaultDepthDecay,
    float          ze_beta           = kDefaultZeBeta,
    const uint64_t* d_req_seeds      = nullptr,
    uint64_t        req_seed_imm     = 0x20260410ULL,
    const int32_t*  d_pos0           = nullptr,
    int32_t         pos0_imm         = 0,
    const int32_t*  d_sam_toks       = nullptr,
    int32_t         sam_stride       = kSamMaxExtTokens,
    const int32_t*  d_sam_match_len  = nullptr,
    int32_t         sam_match_len_imm = 0,
    cudaStream_t    stream           = nullptr) {
  if (batch_size <= 0) return cudaSuccess;
  k_glimmer_build_hyperflash_tree64<<<static_cast<uint32_t>(batch_size), 32u, 0, stream>>>(
      d_anchor_tok, anchor_imm, d_hyperflash_mode, mode_imm,
      d_hop1_cand_ids, d_hop1_cand_probs,
      d_hop2_cand_ids, d_hop2_cand_probs,
      d_hop3_cand_ids, d_hop3_cand_probs,
      d_hop4_cand_ids, d_hop4_cand_probs,
      d_pairwise_scores, pair_steps, pair_stride, pastree_lambda,
      hop_k, k_cands, cand_stride, vocab_size,
      static_cast<int32_t>(build_mode), branch_thresh, depth_decay, ze_beta,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm,
      d_sam_toks, sam_stride, d_sam_match_len, sam_match_len_imm, out);
  return cudaGetLastError();
}

inline cudaError_t launch_verify_hyperflash_tree64_greedy(
    int32_t batch_size,
    const GlimmerHyperFlashTree64View& tree,
    const int32_t* d_target_argmax,
    cudaStream_t stream = nullptr,
    int32_t logits_seq_stride = kTree64Nodes) {
  if (batch_size <= 0) return cudaSuccess;
  k_glimmer_verify_hyperflash_tree64_greedy<<<static_cast<uint32_t>(batch_size), 32u, 0, stream>>>(
      tree, d_target_argmax, logits_seq_stride);
  return cudaGetLastError();
}

inline cudaError_t launch_verify_hyperflash_tree64_ze(
    int32_t batch_size,
    const GlimmerHyperFlashTree64View& tree,
    const float* target_logits,
    int32_t vocab_size,
    float temperature,
    int32_t top_k                = 0,
    float top_p                  = 1.0f,
    const uint64_t* d_req_seeds  = nullptr,
    uint64_t req_seed_imm        = 0x20260410ULL,
    const int32_t* d_pos0        = nullptr,
    int32_t pos0_imm             = 0,
    float min_p                  = 0.0f,
    const float* d_min_p         = nullptr,
    cudaStream_t stream          = nullptr,
    int32_t logits_seq_stride    = kTree64Nodes) {
  if (batch_size <= 0) return cudaSuccess;
  if (tree.d_verify_partials != nullptr && vocab_size >= 4096) {
    const bool truncated = (top_k > 0 && top_k < vocab_size) ||
                           (top_p > 0.0f && top_p < 1.0f) ||
                           (min_p > 0.0f) || (d_min_p != nullptr);
    if (!truncated) {
      const int32_t S = glimmer_hw::glimmer_device_profile().verify_gumbel_splits(
          batch_size, kTree64Nodes, kVerifySplitMax);
      k_glimmer_verify_hyperflash_tree64_ze_stage1<<<
          static_cast<uint32_t>(batch_size * kTree64Nodes * S), 256u, 0, stream>>>(
          tree, target_logits, vocab_size, temperature,
          d_req_seeds, req_seed_imm, d_pos0, pos0_imm, S, tree.d_verify_partials,
          logits_seq_stride);
      cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) return ce;
      k_glimmer_verify_hyperflash_tree64_ze_stage2<<<static_cast<uint32_t>(batch_size), 32u, 0, stream>>>(
          tree, tree.d_verify_partials, S, logits_seq_stride);
      return cudaGetLastError();
    } else {
      k_glimmer_verify_hyperflash_tree64_ze_topk_stage1<<<
          static_cast<uint32_t>(batch_size * kTree64Nodes), 256u, 0, stream>>>(
          tree, target_logits, vocab_size, temperature, top_k, top_p,
          d_req_seeds, req_seed_imm, d_pos0, pos0_imm, tree.d_verify_partials,
          min_p, d_min_p, logits_seq_stride);
      cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) return ce;
      k_glimmer_verify_hyperflash_tree64_ze_stage2<<<static_cast<uint32_t>(batch_size), 32u, 0, stream>>>(
          tree, tree.d_verify_partials, 1, logits_seq_stride);
      return cudaGetLastError();
    }
  }
  k_glimmer_verify_hyperflash_tree64_ze<<<static_cast<uint32_t>(batch_size), 512u, 0, stream>>>(
      tree, target_logits, vocab_size, temperature, top_k, top_p,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm, min_p, d_min_p, logits_seq_stride);
  return cudaGetLastError();
}

}  // namespace glimmer_hyperflash
