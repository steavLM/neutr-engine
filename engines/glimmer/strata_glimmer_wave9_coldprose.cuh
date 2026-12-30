// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_wave9_coldprose.cuh
//
// Wave 9 Cold-Prose Accelerator & OmniTrie-64 Phase-2 Integration Header for
// Meta Muse Glimmer 1.5 (30B NVFP4 + 5L DFlash-2 K=15 Assistant) on Blackwell
// sm_121a (DGX Spark GB10) & sm_120a (RTX 5090).
//
// Strictly 0.000000 KL Invariant:
//   Target model weights, target KV cache semantics, and exact greedy/ZE
//   verification are NEVER compromised. Every optimization improves draft tree
//   coverage, raw-logit probability calibration, online drafter adaptation, and
//   64-node tree KV compaction.
//
// Key Wave 9 Architectural Fixes Baked Directly In:
//   1. INVERT Wave 8 [F5-3] COMPLETELY: NEVER shrink DFlash-2 below trained
//      `block_size = 16` (`draft_k = 15`), and NEVER fall back to linear Chain-7
//      on cold prose (`effort=none`) or `/v1/completions`! On weight-BW-bound
//      Blackwell GPUs, M=8 saves 0.0 ms vs M=16 while destroying -25% tau.
//   2. Dual-Regime Calibrated Softmax Temperatures (Track 10 + Real-30B Sweep):
//      - Tree-16 (`k_build_dflash_tree16_from_trellis`): retains Track 10's
//        `tree_logit_temp = 3.2f` to eliminate the `p1 >= 0.80 -> fanout=1` cliff.
//      - OmniTrie-64 (cliff-free best-first cumulative probability mass):
//        empirically peaks at `tree64_calib_temp = 1.50f`, `wide_tree_temp = 1.50f`,
//        `deep_tree_temp = 1.25f`, cleanly separating cold prose (`p1 ~ 0.54..0.60`)
//        from effort=low (`p1 ~ 0.90`) without over-flattening depth-2+ mass!
//   3. Entropy-Inverted Hardware-Adaptive `OmniTrie-64` (`SPEC_GREEDY_TREE64`):
//      - Cold Prose (`effort=none` OR `acc_ema < 2.5` OR `root_p1 < 0.70`):
//        WIDEN to Wide `OmniTrie-64` (`M=32` on GB10 ridge / `M=64` on 1x RTX 5090,
//        `d1=1..12`, `d2=6`, `d3=3`, `max_depth=15`, `viterbi=0.0f`) + `[B6-2]`
//        zero-FLOP shifted-suffix recovery + conservative `[B5-1]` on sessions >= 128 tok!
//      - Moderate (`2.5 <= acc_ema < 5.0`): Balanced Hybrid `OmniTrie-64` M=32 (GB10) / M=48 (5090).
//      - High Acceptance (`acc_ema >= 5.0` & `root_p1 >= 0.85`): Deep-Spine
//        `OmniTrie-64` (`max_depth=15`) or `CascadeDF2 Tree-32`!
//   4. Full M=64 13-Layer Global NoPE KV Compactor (`k_glimmer_compact_global_tree64`)
//      supporting both `NVFP4Block16KV` (18 KiB SMEM) and `BF16Block16KV` (0B SMEM
//      zero-copy ascending compaction), 0B spills on sm_121a & sm_120a!
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "glimmer_config.h"
#include "glimmer_hyperflash_policy.h"
#include "glimmer_cabi.h"
#include "glimmer_wave8_cabi.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_tree64_spec.cuh"
#include "strata_glimmer_df2_online_head.cuh"
#include "strata_glimmer_spec_devloop.cuh"

namespace glimmer_wave9 {

static constexpr int32_t kMaxSlots        = glimmer::kSpecMaxBatch;           // 64
static constexpr int32_t kFullDraftK      = glimmer::kSpecMaxDraftK;          // 15 (NEVER shrink!)
static constexpr int32_t kTree64Nodes     = glimmer_tree64::kTree64MaxNodes;  // 64
static constexpr int32_t kNumGlobalLayers = glimmer_attn::kNumGlobalLayers;   // 13

// =============================================================================
// 1. Wave9ColdProseConfig & Adaptive Controller (Inverts Wave 8 [F5-3]!)
// =============================================================================

struct Wave9ColdProseConfig {
  // Hardware-adaptive verify budgets M in [16..64] tuned to each GPU's measured ridge:
  //   - GB10 (sm_121a, 48 SMs, 273 GB/s): M=32 is only +4.2ms vs M=16 (79.3 vs 75.1ms)
  //   - 1x RTX 5090 (sm_120a, 170 SMs, 1.79 TB/s): live silicon proved M=48 costs 21.6ms/rd (+49% vs
  //     M=16 at 14.5ms/rd!). Keep M=16 on warm/balanced/deep rounds; use M=32 ONLY when truly cold (p1 < 0.65)!
  //   - 4x RTX 5090 TP=4 (sm_120a): wide=64, balanced=48, deep=48
  int32_t wide_m_gb10             = 32;
  int32_t wide_m_5090_1x          = 32;     // 1x RTX 5090 truly cold (p1 < 0.65) ONLY!
  int32_t wide_m_5090_tp2         = 32;     // 2x RTX 5090 TP=2 PCIe PINNED_ZC optimal roofline
  int32_t wide_m_5090_tp4_pcie    = 32;     // 4x RTX 5090 TP=4 PCIe SHARP_L3 optimal roofline (M=32 -> 3.36+ SpecAvg, ~3.8ms AR!)
  int32_t wide_m_5090_tp4         = 64;     // 4x RTX 5090 TP=4 P2P/NVLink
  int32_t balanced_m_gb10         = 32;
  int32_t balanced_m_5090         = 16;     // 1x RTX 5090 warm/balanced -> 14.5 ms/rd!
  int32_t balanced_m_5090_tp2     = 32;     // 2x RTX 5090 TP=2: recovers full prose_low SpecAvg (2.47 -> 3.36+)!
  int32_t balanced_m_5090_tp4_pcie = 32;    // 4x RTX 5090 TP=4 PCIe: recovers full prose_low SpecAvg!
  int32_t balanced_m_5090_tp4     = 48;
  int32_t deep_m_budget           = 48;     // Generic high-ridge deep-spine OmniTrie-64 (TP4 P2P)
  int32_t deep_m_5090_1x          = 16;     // 1x RTX 5090 warm/deep -> 14.5 ms/rd (fixes 21.6 ms/rd regression!)
  int32_t deep_m_5090_tp2         = 16;     // 2x RTX 5090 TP=2 deep-spine
  int32_t deep_m_5090_tp4_pcie    = 32;     // 4x RTX 5090 TP=4 PCIe deep-spine
  float   rtx5090_cold_p1_thresh  = 0.65f;  // 1x RTX 5090 uses M=32 ONLY when truly cold (p1 < 0.65)

  // Entropy / acceptance regime thresholds
  float   low_acc_ema_thresh      = 2.5f;   // acc_ema < 2.5 -> WIDEN to Wide OmniTrie-64!
  float   high_acc_ema_thresh     = 5.0f;   // acc_ema >= 5.0 -> Deep-Spine / CascadeDF2!
  float   wide_root_p1_thresh     = 0.70f;  // Calibrated root_p1 < 0.70 -> Wide (cold_none ~0.54, tech_none ~0.60)
  float   deep_root_p1_thresh     = 0.85f;  // Calibrated root_p1 >= 0.85 -> Deep-Spine (effort=low ~0.90)
  float   acc_ema_alpha           = 0.20f;

  // Dual-regime empirically calibrated temperatures (Tree-16 cliff vs OmniTrie-64 cliff-free mass)
  float   tree_logit_temp         = 3.2f;   // Track 10 Tree-16 `p1>=0.80` cliff calibration
  float   tree64_calib_temp       = 1.50f;  // OmniTrie-64 root_p1 & balanced calibration (real 30B optimum!)
  float   wide_tree_temp          = 1.50f;  // OmniTrie-64 cold-prose temperature (real 30B optimum!)
  float   deep_tree_temp          = 1.25f;  // OmniTrie-64 deep-spine temperature (real 30B optimum!)

  // Empirically optimal Wide Cold Prose tree shape (real 30B sweep: d1m=1, md=15 beat d1m=6, md=8 by +15%!)
  int32_t wide_max_depth          = 15;
  int32_t wide_d1_min_fanout      = 1;
  int32_t wide_d1_max_fanout      = 12;
  int32_t wide_d2_max_fanout      = 6;
  int32_t wide_d3_max_fanout      = 3;

  // Online adaptation & CascadeDF2 routing
  bool    enable_b51_on_coldprose = true;
  int32_t b51_min_gen_tokens      = 128;    // Avoid short-burst (<128 tok) cold-start jitter; enable on long sessions
  float   b51_lr_b                = 0.08f;  // Conservative session-adaptation LR
  float   b51_lr_bias             = 0.06f;
  float   b51_lr_a                = 0.01f;
  bool    enable_b62_shifted      = true;
  bool    prefer_cascade_on_high  = true;   // Use CascadeDF2 Tree-32 when acc_ema >= 5.0 & long gen
  bool    unlock_effort_none      = true;   // NEUTR_UNLOCK_EFFORT_NONE (default 1): warm effort=none escapes cold via EMA/p1
  float   cascade_min_e1_override     = -1.0f; // NEUTR_CASCADE_MIN_E1 (>=0 overrides arch default)
  float   cascade_min_p_tail_override = -1.0f; // NEUTR_CASCADE_MIN_P_TAIL (>=0 overrides arch default)
  int32_t tp_world_size           = 1;
  bool    tp_nvlink_p2p           = false;  // True on P2P/NVLink mesh; false on PCIe
  int32_t tp_omnitrie_m_override  = 0;      // Optional env NEUTR_TP_OMNITRIE_MAX_M override (16..64)
};

struct Wave9ColdProseDecision {
  glimmer::GlimmerSpecMode                  mode               = glimmer::SPEC_GREEDY_TREE64;
  int32_t                                   draft_k            = kFullDraftK;  // ALWAYS 15!
  int32_t                                   tree64_m_budget    = 64;
  glimmer_tree64::OmniTrie64TopologyProfile topology           = glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE;
  float                                     tree_logit_temp    = 3.2f;
  float                                     tree64_calib_temp  = 1.50f;
  float                                     tree64_wide_temp   = 1.50f;
  float                                     tree64_deep_temp   = 1.25f;
  float                                     viterbi_gamma      = 0.0f;
  int32_t                                   wide_max_depth     = 15;
  int32_t                                   d1_min_fanout      = 1;
  int32_t                                   d1_max_fanout      = 12;
  int32_t                                   d2_max_fanout      = 6;
  int32_t                                   d3_max_fanout      = 3;
  bool                                      enable_cascade_df2 = false;
  bool                                      enable_b51         = true;
  bool                                      enable_b62         = true;
};

struct Wave9SlotTelemetry {
  int32_t effort_level = GLIMMER_EFFORT_LOW;
  float   acc_ema      = 3.0f;
  float   last_root_p1 = 0.75f;
  int32_t rounds_seen  = 0;
  int8_t  b51_latched  = -1;  // Wave 10.6 Trap #3: -1=unlatched, 0/1=latched per-request B5-1 eligibility
};

struct Wave9ColdProseController {
  Wave9ColdProseConfig cfg{};
  Wave9SlotTelemetry   slots[kMaxSlots]{};
  int32_t              detected_sms     = 48;
  int32_t              detected_sm_arch = 121;

  void init(
      const Wave9ColdProseConfig& c = Wave9ColdProseConfig{},
      int32_t sm_override           = 0,
      int32_t sm_arch_override      = 0) noexcept {
    cfg = c;
    const auto& prof = glimmer_hw::glimmer_device_profile();
    detected_sms = (sm_override > 0) ? sm_override : prof.num_sms;
    if (sm_arch_override > 0) {
      detected_sm_arch = sm_arch_override;
    } else if (sm_override > 0 && sm_override != prof.num_sms) {
      if (sm_override > 64) detected_sm_arch = 120;
      else                  detected_sm_arch = 121;
    } else {
      detected_sm_arch = prof.sm_arch_tag;
    }
    if (cfg.tp_world_size > 1 && cfg.tp_omnitrie_m_override == 0) {
      if (const char* ev = std::getenv("NEUTR_TP_OMNITRIE_MAX_M")) {
        const int v = std::atoi(ev);
        if (v >= 16 && v <= kTree64Nodes) cfg.tp_omnitrie_m_override = v;
      }
    }
    // Calibrated 1x RTX 5090 high-acc threshold: sits cleanly above Prose (~2.5) and typical Code (~3.5)
    // while immediately unlocking CascadeDF2 M=32 on Agentic tool calls & structured Math!
    if (is_rtx5090_1x()) {
      cfg.high_acc_ema_thresh = 4.8f;
    }
    if (const char* ev = std::getenv("NEUTR_CASCADE_EMA_THRESH")) {
      const float v = std::strtof(ev, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 20.0f) cfg.high_acc_ema_thresh = v;
    }
    if (const char* ev = std::getenv("NEUTR_CASCADE_P1_THRESH")) {
      const float v = std::strtof(ev, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) cfg.deep_root_p1_thresh = v;
    }
    if (const char* ev = std::getenv("NEUTR_UNLOCK_EFFORT_NONE")) {
      cfg.unlock_effort_none =
          !(std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0);
    }
    if (const char* ev = std::getenv("NEUTR_CASCADE_MIN_E1")) {
      const float v = std::strtof(ev, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 32.0f) cfg.cascade_min_e1_override = v;
    }
    if (const char* ev = std::getenv("NEUTR_CASCADE_MIN_P_TAIL")) {
      const float v = std::strtof(ev, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) cfg.cascade_min_p_tail_override = v;
    }
    if (const char* ev = std::getenv("NEUTR_5090_COLD_P1_THRESH")) {
      const float v = std::strtof(ev, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) cfg.rtx5090_cold_p1_thresh = v;
    }
    for (int32_t s = 0; s < kMaxSlots; ++s) {
      reset_slot(s, GLIMMER_EFFORT_LOW);
    }
  }

  bool is_rtx5090_1x() const noexcept {
    return (detected_sm_arch == 120) && (cfg.tp_world_size <= 1);
  }

  void reset_slot(int32_t sid, int32_t effort_level = GLIMMER_EFFORT_LOW) noexcept {
    if (sid < 0 || sid >= kMaxSlots) return;
    slots[sid].effort_level = effort_level;
    // Cold-start prior: effort=none immediately primes wide-shallow cold-prose regime!
    slots[sid].acc_ema      = (effort_level == GLIMMER_EFFORT_NONE) ? 1.5f : 3.2f;
    slots[sid].last_root_p1 = (effort_level == GLIMMER_EFFORT_NONE) ? 0.55f : 0.78f;
    slots[sid].rounds_seen  = 0;
    slots[sid].b51_latched  = -1;
  }

  void set_slot_effort(int32_t sid, int32_t effort_level) noexcept {
    if (sid < 0 || sid >= kMaxSlots) return;
    slots[sid].effort_level = effort_level;
    if (slots[sid].rounds_seen == 0) {
      slots[sid].acc_ema      = (effort_level == GLIMMER_EFFORT_NONE) ? 1.5f : 3.2f;
      slots[sid].last_root_p1 = (effort_level == GLIMMER_EFFORT_NONE) ? 0.55f : 0.78f;
    }
  }

  void observe_round(
      int32_t sid,
      int32_t n_accepted,
      float   calibrated_root_p1 = -1.0f,
      int8_t  b51_budget_ok      = -1,
      int32_t rds_obs            = 1,
      int32_t sam_bypass_rounds  = 0) noexcept {
    if (sid < 0 || sid >= kMaxSlots) return;
    auto& st = slots[sid];
    const float obs = static_cast<float>(std::max<int32_t>(0, n_accepted));
    const int32_t eff_rds = std::max<int32_t>(1, rds_obs);
    if (calibrated_root_p1 >= 0.0f && calibrated_root_p1 <= 1.0f) {
      st.last_root_p1 = calibrated_root_p1;
    }
    if (st.rounds_seen == 0) {
      st.acc_ema = obs;
    } else {
      const float a_base = std::min(std::max(cfg.acc_ema_alpha, 0.05f), 0.50f);
      // Burst-normalized EMA: multi-round WHILE bursts advance acc_ema at the same per-round rate as rounds=1.
      const float a = (eff_rds > 1)
          ? (1.0f - std::pow(1.0f - a_base, static_cast<float>(eff_rds)))
          : a_base;
      st.acc_ema = (1.0f - a) * st.acc_ema + a * obs;
    }
    // SAM bypass rounds skip DFlash-2 so d_root_p1 remains sentinel (< 0); lift confidence to 0.99f
    // so M64_SAM_EXTEND and Hyper-Flash unlock immediately rather than stalling in cold-prose mode.
    glimmer_hf_policy::update_wave9_sam_bypass_confidence(
        st.acc_ema, st.last_root_p1, obs, calibrated_root_p1,
        cfg.high_acc_ema_thresh, cfg.wide_root_p1_thresh, sam_bypass_rounds);
    // High-acceptance structured streak (JSON/tool-call/math/code): promote immediately to
    // high_acc_ema_thresh when a burst averages >= 6 accepted drafts/round on a confident root
    // (or >= 7 on any non-cold root) so short structured responses unlock CascadeDF2 M=32 on burst 2.
    if (((obs >= 7.0f && st.last_root_p1 >= cfg.wide_root_p1_thresh) ||
         (obs >= 6.0f && st.last_root_p1 >= 0.80f)) &&
        st.acc_ema < cfg.high_acc_ema_thresh) {
      st.acc_ema = cfg.high_acc_ema_thresh;
    }
    if (st.b51_latched < 0 && b51_budget_ok >= 0) {
      st.b51_latched = b51_budget_ok;
    }
    st.rounds_seen += eff_rds;
  }

  // HARD INVARIANT: NEVER shrink DFlash-2 below trained block_size = 16 (draft_k = 15)!
  // Replaces Wave 8 [F5-3] `resolve_adaptive_k_star()` completely.
  int32_t resolve_draft_k(int32_t /*sid*/, int32_t req_k) const noexcept {
    (void)req_k;
    return kFullDraftK;
  }

  int32_t hardware_wide_m() const noexcept {
    if (detected_sm_arch == 86) {
      // RTX 3090 (sm_86, 82 SMs, 6 MiB L2): cap strictly at OmniTrie-32 (never OmniTrie-64!).
      return 32;
    }
    if (cfg.tp_world_size > 1 && cfg.tp_omnitrie_m_override >= 16) {
      return std::max<int32_t>(16, std::min<int32_t>(cfg.tp_omnitrie_m_override, kTree64Nodes));
    }
    int32_t m = cfg.wide_m_gb10;
    if (detected_sm_arch == 120 || detected_sms > 64) {
      if (cfg.tp_world_size >= 4) {
        m = cfg.tp_nvlink_p2p ? cfg.wide_m_5090_tp4 : cfg.wide_m_5090_tp4_pcie;
      } else if (cfg.tp_world_size == 2) {
        m = cfg.wide_m_5090_tp2;
      } else {
        m = cfg.wide_m_5090_1x;
      }
    }
    return std::max<int32_t>(16, std::min<int32_t>(m, kTree64Nodes));
  }

  int32_t hardware_balanced_m() const noexcept {
    if (detected_sm_arch == 86) {
      // RTX 3090 (sm_86, 82 SMs): avoid detected_sms > 64 matching 5090's M=16 balanced cap!
      return 32;
    }
    if (cfg.tp_world_size > 1 && cfg.tp_omnitrie_m_override >= 16) {
      return std::max<int32_t>(16, std::min<int32_t>(cfg.tp_omnitrie_m_override, kTree64Nodes));
    }
    int32_t m = cfg.balanced_m_gb10;
    if (detected_sm_arch == 120 || detected_sms > 64) {
      if (cfg.tp_world_size >= 4) {
        m = cfg.tp_nvlink_p2p ? cfg.balanced_m_5090_tp4 : cfg.balanced_m_5090_tp4_pcie;
      } else if (cfg.tp_world_size == 2) {
        m = cfg.balanced_m_5090_tp2;
      } else {
        m = cfg.balanced_m_5090;
      }
    }
    return std::max<int32_t>(16, std::min<int32_t>(m, kTree64Nodes));
  }

  int32_t hardware_deep_m() const noexcept {
    if (detected_sm_arch == 86) {
      // RTX 3090 (sm_86, 82 SMs): cap strictly at OmniTrie-32 (never 16 or 64!).
      return 32;
    }
    if (cfg.tp_world_size > 1 && cfg.tp_omnitrie_m_override >= 16) {
      return std::max<int32_t>(16, std::min<int32_t>(cfg.tp_omnitrie_m_override, kTree64Nodes));
    }
    int32_t m = cfg.balanced_m_gb10;
    if (detected_sm_arch == 120 || detected_sms > 64) {
      if (cfg.tp_world_size >= 4) {
        m = cfg.tp_nvlink_p2p ? cfg.deep_m_budget : cfg.deep_m_5090_tp4_pcie;
      } else if (cfg.tp_world_size == 2) {
        m = cfg.deep_m_5090_tp2;
      } else {
        m = cfg.deep_m_5090_1x;
      }
    }
    return std::max<int32_t>(16, std::min<int32_t>(m, kTree64Nodes));
  }

  Wave9ColdProseDecision decide(
      int32_t sid,
      float   temperature,
      int32_t hyperdrive_mode,
      int32_t max_new_tokens      = 256,
      bool    kv_allows_cascade   = true,
      int32_t hyperflash_max_hops = 2,
      bool    shared_sam_seeded   = false) const noexcept {
    Wave9ColdProseDecision d{};
    d.draft_k           = kFullDraftK;  // ALWAYS 15!
    d.tree_logit_temp   = cfg.tree_logit_temp;
    d.tree64_calib_temp = cfg.tree64_calib_temp;
    d.tree64_wide_temp  = cfg.wide_tree_temp;
    d.tree64_deep_temp  = cfg.deep_tree_temp;
    d.wide_max_depth    = cfg.wide_max_depth;
    d.d1_min_fanout     = cfg.wide_d1_min_fanout;
    d.d1_max_fanout     = cfg.wide_d1_max_fanout;
    d.d2_max_fanout     = cfg.wide_d2_max_fanout;
    d.d3_max_fanout     = cfg.wide_d3_max_fanout;
    d.enable_b62        = cfg.enable_b62_shifted;

    const Wave9SlotTelemetry st = (sid >= 0 && sid < kMaxSlots) ? slots[sid] : Wave9SlotTelemetry{};
    const bool b51_len_ok = (st.b51_latched >= 0)
        ? (st.b51_latched != 0)
        : (max_new_tokens >= cfg.b51_min_gen_tokens);
    const bool allow_b51 = cfg.enable_b51_on_coldprose && b51_len_ok;

    // Sampled modes (T > kSpecGreedyTempEps): preserve lossless ZE (:8085) / MZE (:8086) / Rejection (OFF) at K=15!
    // On :8085 SAFE (SPEC_SAMPLED_ZE), unlock CascadeDF2 & multi-hop Hyper-Flash (exact Exponential-Race / ZE, 0.000000 KL)!
    if (temperature > glimmer::kSpecGreedyTempEps) {
      if (hyperdrive_mode == GLIMMER_HYPERDRIVE_OFF) {
        d.mode = glimmer::SPEC_SAMPLED_REJECTION;
      } else if (hyperdrive_mode >= GLIMMER_HYPERDRIVE_TURBO) {
        d.mode = glimmer::SPEC_HYPERDRIVE_MZE;
      } else {
        d.mode = glimmer::SPEC_SAMPLED_ZE;
      }
      d.enable_b51    = false;
      d.viterbi_gamma = 0.0f;
      const char* m32_ev = std::getenv("NEUTR_CASCADE_M32");
      const bool disable_cascade_1x_highsm =
          (m32_ev != nullptr &&
           (std::strcmp(m32_ev, "0") == 0 || std::strcmp(m32_ev, "off") == 0 ||
            std::strcmp(m32_ev, "false") == 0));
      const bool skip_cascade_1x_highsm =
          (detected_sms > 64 && cfg.tp_world_size <= 1 && disable_cascade_1x_highsm);
      const bool is_ze_mode = (d.mode == glimmer::SPEC_SAMPLED_ZE);
      d.enable_cascade_df2 = glimmer_hf_policy::should_unlock_ze_hyperflash(
          is_ze_mode, kv_allows_cascade, max_new_tokens, skip_cascade_1x_highsm);
      if (d.enable_cascade_df2) {
        d.tree64_m_budget = glimmer_hf_policy::hyperflash_target_m_for_hops(hyperflash_max_hops);
      }
      return d;
    }

    // Greedy baseline OFF stays linear chain at FULL K=15 (never K*=7!)
    if (hyperdrive_mode == GLIMMER_HYPERDRIVE_OFF) {
      d.mode = glimmer::SPEC_GREEDY_CHAIN;
      d.enable_b51 = false;
      d.enable_cascade_df2 = false;
      return d;
    }

    // Greedy SAFE (:8085 lossless) & TURBO/EXTREME (:8086):
    // Regime 1: Cold Prose / Low Acceptance -> WIDEN to Wide-Shallow OmniTrie-64!
    // On 1x RTX 5090, never let a single-token last_root_p1 boundary blip demote an already
    // high-acc burst (CascadeDF2's per-round GPU cost-model gate validates e1 & p_tail directly).
    const bool high_acc_ema_hit = (st.acc_ema >= cfg.high_acc_ema_thresh);
    const bool effort_none_locked =
        (!cfg.unlock_effort_none && (st.effort_level == GLIMMER_EFFORT_NONE));
    const bool p1_cold_trigger =
        (st.last_root_p1 < cfg.wide_root_p1_thresh) && !(is_rtx5090_1x() && high_acc_ema_hit);
    const bool is_cold_or_low =
        effort_none_locked || (st.acc_ema < cfg.low_acc_ema_thresh) || p1_cold_trigger;

    // Regime 2: High Acceptance (Math / Code / Agentic / to=self) -> Deep-Spine or CascadeDF2!
    const bool is_high_acc =
        (!is_cold_or_low) &&
        high_acc_ema_hit &&
        (is_rtx5090_1x() || st.last_root_p1 >= cfg.deep_root_p1_thresh);

    const char* m32_ev = std::getenv("NEUTR_CASCADE_M32");
    const bool disable_cascade_1x_highsm =
        (m32_ev != nullptr &&
         (std::strcmp(m32_ev, "0") == 0 || std::strcmp(m32_ev, "off") == 0 ||
          std::strcmp(m32_ev, "false") == 0));
    const bool skip_cascade_1x_highsm =
        (detected_sms > 64 && cfg.tp_world_size <= 1 && disable_cascade_1x_highsm);

    // Burst-1 / shared-SAM-seeded Hyper-Flash unlock: do NOT lock out Hyper-Flash behind
    // cold-prose SPEC_GREEDY_TREE64 when GLIMMER_HYPERFLASH_MAX_HOPS >= 3 or shared SAM has
    // seeded draft hints (the device-side Bellman VoI gate safely stops at M=16 on hard tokens).
    if (glimmer_hf_policy::should_unlock_greedy_hyperflash(
            kv_allows_cascade, max_new_tokens, hyperflash_max_hops, st.rounds_seen,
            effort_none_locked, is_cold_or_low, is_high_acc, cfg.prefer_cascade_on_high,
            skip_cascade_1x_highsm, shared_sam_seeded)) {
      d.mode               = glimmer::SPEC_GREEDY_TREE16;
      d.tree64_m_budget    = glimmer_hf_policy::hyperflash_target_m_for_hops(hyperflash_max_hops);
      d.topology           = glimmer_tree64::TOPOLOGY_DEEP_SPINE_CODE_MATH;
      d.viterbi_gamma      = 0.35f;
      d.enable_b51         = false;
      d.enable_cascade_df2 = true;
      return d;
    }

    if (is_cold_or_low) {
      d.mode               = glimmer::SPEC_GREEDY_TREE64;
      // On 1x RTX 5090 (sm_120a, 1.79 TB/s), use M=32 ONLY when truly cold (p1 < 0.65),
      // keeping M=16 (14.5 ms/rd) on warmer rounds.
      if (is_rtx5090_1x() && st.last_root_p1 >= cfg.rtx5090_cold_p1_thresh) {
        d.tree64_m_budget  = hardware_balanced_m();
      } else {
        d.tree64_m_budget  = hardware_wide_m();
      }
      d.topology           = glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE;
      d.viterbi_gamma      = 0.0f;  // Zero chain bias on high-entropy cold prose!
      d.enable_b51         = allow_b51;
      d.enable_cascade_df2 = false;
    } else if (is_high_acc) {
      d.mode               = glimmer::SPEC_GREEDY_TREE64;
      d.tree64_m_budget    = hardware_deep_m();
      d.topology           = glimmer_tree64::TOPOLOGY_DEEP_SPINE_CODE_MATH;
      d.viterbi_gamma      = 0.35f;
      d.enable_b51         = false;
      d.enable_cascade_df2 = false;
    } else {
      // Regime 3: Moderate Acceptance (2.5 <= acc_ema < 5.0) -> Auto/Balanced OmniTrie-64!
      // Restrict B5-1 online head strictly to Regime 1 cold prose (`is_cold_or_low`) to avoid
      // overhead and recapture churn on balanced/agentic bursts.
      d.mode               = glimmer::SPEC_GREEDY_TREE64;
      d.tree64_m_budget    = hardware_balanced_m();
      d.topology           = glimmer_tree64::TOPOLOGY_AUTO;
      d.viterbi_gamma      = 0.15f;
      d.enable_b51         = false;
      d.enable_cascade_df2 = false;
    }
    return d;
  }

  // Drop-in helper for Phase 2 wiring in `strata_glimmer_flash.cu::make_spec_round_cfg`!
  Wave9ColdProseDecision apply_to_round_cfg(
      int32_t                         sid,
      glimmer::GlimmerSpecRoundConfig& rcfg,
      int32_t                         hyperdrive_mode,
      bool                            has_b51_head      = false,
      bool                            kv_allows_cascade = true,
      bool                            shared_sam_seeded = false) const noexcept {
    const Wave9ColdProseDecision d = decide(
        sid, rcfg.temperature, hyperdrive_mode, rcfg.max_new_tokens,
        kv_allows_cascade, rcfg.hyperflash_max_hops, shared_sam_seeded);
    rcfg.mode                      = d.mode;
    // A3C2-P1-1: only force K=15 when OmniTrie-64 or CascadeDF2 is selected; preserve caller draft_k otherwise!
    if (d.mode == glimmer::SPEC_GREEDY_TREE64 || d.enable_cascade_df2 || rcfg.draft_k <= 0) {
      rcfg.draft_k                 = d.draft_k;
    }
    rcfg.tree_logit_temp           = d.tree_logit_temp;
    if (d.enable_cascade_df2) {
      rcfg.viterbi_gamma           = d.viterbi_gamma;
    }
    rcfg.tree64_m_budget           = d.tree64_m_budget;
    rcfg.tree64_topology           = static_cast<int32_t>(d.topology);
    rcfg.tree64_calib_temp         = d.tree64_calib_temp;
    rcfg.tree64_wide_temp          = d.tree64_wide_temp;
    rcfg.tree64_deep_temp          = d.tree64_deep_temp;
    rcfg.tree64_wide_p1_thresh     = cfg.wide_root_p1_thresh;
    rcfg.tree64_deep_p1_thresh     = cfg.deep_root_p1_thresh;
    rcfg.tree64_wide_max_depth     = d.wide_max_depth;
    rcfg.tree64_d1_min_fanout      = d.d1_min_fanout;
    rcfg.tree64_d1_max_fanout      = d.d1_max_fanout;
    rcfg.tree64_d2_max_fanout      = d.d2_max_fanout;
    rcfg.tree64_d3_max_fanout      = d.d3_max_fanout;
    rcfg.enable_b51_online_head    = has_b51_head && d.enable_b51;
    rcfg.b51_cfg.lr_b              = cfg.b51_lr_b;
    rcfg.b51_cfg.lr_bias           = cfg.b51_lr_bias;
    rcfg.b51_cfg.lr_a              = cfg.b51_lr_a;
    rcfg.enable_b62_shifted_suffix = d.enable_b62;
    rcfg.enable_cascade_df2        = d.enable_cascade_df2;

    // Hardware-calibrated CascadeDF2 latencies when CascadeDF2 is selected
    if (d.enable_cascade_df2) {
      if (detected_sm_arch == 103) {
        rcfg.cascade_cfg.t_ver16_ms        = 6.5f;
        rcfg.cascade_cfg.t_ver32_ms        = 7.2f;
        rcfg.cascade_cfg.min_p_tail        = 0.78f;
        rcfg.cascade_cfg.min_e1            = 6.2f;
        rcfg.cascade_cfg.hysteresis_margin = 0.03f;
      } else if (detected_sm_arch == 100) {
        rcfg.cascade_cfg.t_ver16_ms        = 2.6f;
        rcfg.cascade_cfg.t_ver32_ms        = 2.9f;
        rcfg.cascade_cfg.min_p_tail        = 0.74f;
        rcfg.cascade_cfg.min_e1            = 5.8f;
        rcfg.cascade_cfg.hysteresis_margin = 0.02f;
      } else if (detected_sm_arch == 90) {
        rcfg.cascade_cfg.t_ver16_ms        = 4.2f;
        rcfg.cascade_cfg.t_ver32_ms        = 4.8f;
        rcfg.cascade_cfg.min_p_tail        = 0.76f;
        rcfg.cascade_cfg.min_e1            = 6.0f;
        rcfg.cascade_cfg.hysteresis_margin = 0.025f;
      } else if (detected_sm_arch == 89) {
        rcfg.cascade_cfg.t_ver16_ms        = 22.0f;
        rcfg.cascade_cfg.t_ver32_ms        = 30.0f;
        rcfg.cascade_cfg.min_p_tail        = 0.80f;
        rcfg.cascade_cfg.min_e1            = 6.8f;
        rcfg.cascade_cfg.hysteresis_margin = 0.08f;
      } else if (detected_sm_arch == 86) {
        rcfg.cascade_cfg.t_ver16_ms        = 32.0f;
        rcfg.cascade_cfg.t_ver32_ms        = 43.0f;
        rcfg.cascade_cfg.min_p_tail        = 0.80f;
        rcfg.cascade_cfg.min_e1            = 6.8f;
        rcfg.cascade_cfg.hysteresis_margin = 0.08f;
      } else if (detected_sms > 64) {
        rcfg.cascade_cfg.t_draft_ms        = 2.2f;
        rcfg.cascade_cfg.t_ver16_ms        = 11.5f;
        rcfg.cascade_cfg.t_ver32_ms        = 14.5f;
        rcfg.cascade_cfg.min_p_tail        = 0.50f;
        rcfg.cascade_cfg.min_e1            = 5.5f;
        rcfg.cascade_cfg.hysteresis_margin = 0.01f;
      } else {
        rcfg.cascade_cfg.t_ver16_ms        = 58.0f;
        rcfg.cascade_cfg.t_ver32_ms        = 78.0f;
        rcfg.cascade_cfg.min_p_tail        = 0.82f;
        rcfg.cascade_cfg.min_e1            = 7.0f;
        rcfg.cascade_cfg.hysteresis_margin = 0.08f;
      }
      {
        const glimmer::CascadeRuntimePolicy cas_pol = glimmer::resolve_cascade_runtime_policy();
        if (cas_pol.t_draft_ms_override > 0.0f) rcfg.cascade_cfg.t_draft_ms = cas_pol.t_draft_ms_override;
        if (cas_pol.t_ver16_ms_override > 0.0f) rcfg.cascade_cfg.t_ver16_ms = cas_pol.t_ver16_ms_override;
        if (cas_pol.t_ver32_ms_override > 0.0f) rcfg.cascade_cfg.t_ver32_ms = cas_pol.t_ver32_ms_override;
      }
      if (cfg.cascade_min_e1_override >= 0.0f) {
        rcfg.cascade_cfg.min_e1 = cfg.cascade_min_e1_override;
      }
      if (cfg.cascade_min_p_tail_override >= 0.0f) {
        rcfg.cascade_cfg.min_p_tail = cfg.cascade_min_p_tail_override;
      }
    }

    rcfg.enforce_tier_policy();
    return d;
  }
};

// =============================================================================
// 2. Wave9OnlineDrafterBundle — RAII Owner for B5-1 + D6-3 + Tree64 Verify WS
// =============================================================================

struct Wave9OnlineDrafterBundle {
  glimmer_df2_online::B51OnlineHead       b51_head{};
  glimmer_df2_online::D63FastWeightMemory d63_mem{};
  glimmer_tree64::Tree64VerifyWorkspace   tree64_attn_ws{};
  glimmer_tree64::ZeMarginCalibratorState* d_ze_calib = nullptr;
  uint64_t                                b51_gen     = 0ULL;
  bool                                    ready       = false;

  bool init(
      int32_t      max_tree_nodes = kTree64Nodes,
      int32_t      max_splits     = 32,
      uint64_t     b51_seed       = 0x5B51BEEF2026ULL,
      cudaStream_t stream         = nullptr) {
    destroy();
    if (!b51_head.init(/*keep_a_fp32_master=*/true, b51_seed, stream)) { destroy(); return false; }
    if (!d63_mem.init(stream)) { destroy(); return false; }
    if (!tree64_attn_ws.init(max_tree_nodes, max_splits)) { destroy(); return false; }
    if (cudaMalloc(&d_ze_calib, sizeof(glimmer_tree64::ZeMarginCalibratorState)) != cudaSuccess) {
      destroy();
      return false;
    }
    const glimmer_tree64::ZeMarginCalibratorState init_ze{};
    if (cudaMemcpyAsync(d_ze_calib, &init_ze, sizeof(init_ze),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      destroy();
      return false;
    }
    ++b51_gen;
    ready = true;
    return true;
  }

  bool reset_session(uint64_t b51_seed = 0x5B51BEEF2026ULL, cudaStream_t stream = nullptr) {
    if (!ready) return false;
    glimmer_df2_online::k_glimmer_b51_init_state<<<64, 256, 0, stream>>>(b51_head.view, b51_seed);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!d63_mem.reset(stream)) return false;
    const glimmer_tree64::ZeMarginCalibratorState init_ze{};
    return (cudaMemcpyAsync(d_ze_calib, &init_ze, sizeof(init_ze),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess);
  }

  void attach_to_spec_state(
      glimmer::GlimmerSpecDevLoopState& state,
      const float* d_df2_hidden_f32_override = nullptr) const noexcept {
    if (!ready) return;
    state.attach_b51_head(&b51_head.view, d_df2_hidden_f32_override, b51_gen);
  }

  void destroy() noexcept {
    if (d_ze_calib) { cudaFree(d_ze_calib); d_ze_calib = nullptr; }
    tree64_attn_ws.destroy();
    d63_mem.destroy();
    b51_head.destroy();
    ++b51_gen;
    ready = false;
  }

  ~Wave9OnlineDrafterBundle() { destroy(); }
  Wave9OnlineDrafterBundle() = default;
  Wave9OnlineDrafterBundle(const Wave9OnlineDrafterBundle&) = delete;
  Wave9OnlineDrafterBundle& operator=(const Wave9OnlineDrafterBundle&) = delete;
};

// =============================================================================
// 3. Full M=64 13-Layer Global NoPE KV Compactor (NVFP4 + BF16, 0B Spills!)
//    Drop-in Phase-2 upgrade replacing `k_glimmer_compact_global_tree32` in
//    `strata_glimmer_flash.cu::GlimmerBaseInjectCallback`!
// =============================================================================

template <bool GLOBAL_IS_NVFP4>
__global__ __launch_bounds__(256)
void k_glimmer_compact_global_tree64(
    uint8_t*       __restrict__ global_slot_base,
    size_t                      global_layer_bytes,
    const int32_t* __restrict__ d_prev_pos0,
    const int32_t* __restrict__ d_n_commit,
    const int32_t* __restrict__ d_tree_indices) {
  const int32_t g_idx  = static_cast<int32_t>(blockIdx.x);
  const int32_t tid    = static_cast<int32_t>(threadIdx.x);
  glimmer_attn::pdl_wait_prior();
  const int32_t n_comm = *d_n_commit;
  if (n_comm <= 1 || n_comm > kTree64Nodes || d_tree_indices == nullptr) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }
  // True zero-copy 1-instruction early exit whenever accepted indices are identity [0..n_comm-1]
  // (100% of linear ForcedSplice rounds & primary-chain tree accepts -> 0 DRAM reads/writes!)
  const bool any_move = (tid < n_comm) && (d_tree_indices[tid] != tid);
  if (!__syncthreads_or(any_move)) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }
  const int32_t pos0   = *d_prev_pos0;
  uint8_t* layer_ptr   = global_slot_base + static_cast<size_t>(g_idx) * global_layer_bytes;

  if constexpr (GLOBAL_IS_NVFP4) {
    // 64 tokens x 2 heads x (64B q + 8B sc) x 2 (K,V) = 18,432 B SMEM (18 KiB <= 48 KiB!)
    // Handles arbitrary permutations & cross-16-token-block boundaries with 0B spills!
    __shared__ uint8_t s_kq[kTree64Nodes][2][64];
    __shared__ uint8_t s_ks[kTree64Nodes][2][8];
    __shared__ uint8_t s_vq[kTree64Nodes][2][64];
    __shared__ uint8_t s_vs[kTree64Nodes][2][8];

    auto* g_blk = reinterpret_cast<glimmer_attn::NVFP4Block16KV*>(layer_ptr);
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t src_t = d_tree_indices[t];
      const int32_t spos  = pos0 + src_t;
      const auto&   blk   = g_blk[spos >> 4];
      const int32_t tr    = spos & 15;
      if (tid < 128) {
        const int32_t h = tid >> 6;
        const int32_t b = tid & 63;
        s_kq[t][h][b] = blk.head[h].k_q[tr][b];
        s_vq[t][h][b] = blk.head[h].v_q[tr][b];
      } else if (tid < 144) {
        const int32_t i = tid - 128;
        const int32_t h = i >> 3;
        const int32_t b = i & 7;
        s_ks[t][h][b] = blk.head[h].k_sc[tr][b];
        s_vs[t][h][b] = blk.head[h].v_sc[tr][b];
      }
    }
    __syncthreads();
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t dpos = pos0 + t;
      auto&         blk  = g_blk[dpos >> 4];
      const int32_t tr   = dpos & 15;
      if (tid < 128) {
        const int32_t h = tid >> 6;
        const int32_t b = tid & 63;
        blk.head[h].k_q[tr][b] = s_kq[t][h][b];
        blk.head[h].v_q[tr][b] = s_vq[t][h][b];
      } else if (tid < 144) {
        const int32_t i = tid - 128;
        const int32_t h = i >> 3;
        const int32_t b = i & 7;
        blk.head[h].k_sc[tr][b] = s_ks[t][h][b];
        blk.head[h].v_sc[tr][b] = s_vs[t][h][b];
      }
    }
  } else {
    // BF16_DEBUG: For every valid OmniTrie-64 / Tree-16 / Tree-32 DAG (parent[i] < i),
    // accepted_tree_indices[t] is strictly ascending => src_t >= t ALWAYS!
    // Sequential in-place copy in ascending t order is 100% RAW-hazard-free, skips all
    // primary-chain slots where src_t == t (TRUE ZERO-COPY!), and uses 0B SMEM!
    auto* g_blk = reinterpret_cast<glimmer_attn::BF16Block16KV*>(layer_ptr);
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t src_t = d_tree_indices[t];
      if (src_t == t) continue;  // TRUE ZERO-COPY!
      const int32_t spos  = pos0 + src_t;
      const int32_t dpos  = pos0 + t;
      const auto&   sblk  = g_blk[spos >> 4];
      auto&         dblk  = g_blk[dpos >> 4];
      const int32_t str   = spos & 15;
      const int32_t dtr   = dpos & 15;
      if (tid < 64) {
        const int32_t is_v = tid >> 5;
        const int32_t h    = (tid >> 4) & 1;
        const int32_t c    = tid & 15;
        const uint4* src = reinterpret_cast<const uint4*>(is_v ? sblk.head[h].v[str] : sblk.head[h].k[str]);
        uint4*       dst = reinterpret_cast<uint4*>(is_v ? dblk.head[h].v[dtr] : dblk.head[h].k[dtr]);
        dst[c] = src[c];
      }
      __syncthreads();
    }
  }
  glimmer_attn::pdl_launch_dependents();
}

static inline cudaError_t enqueue_wave9_global_tree64_compact(
    uint8_t*                   global_slot_base,
    size_t                     global_layer_bytes,
    glimmer_attn::GlobalKVMode global_mode,
    const int32_t*             d_prev_pos0,
    const int32_t*             d_n_commit,
    const int32_t*             d_tree_indices,
    int32_t                    num_global_layers = kNumGlobalLayers,
    cudaStream_t               stream            = nullptr) {
  if (global_slot_base == nullptr || d_tree_indices == nullptr || num_global_layers <= 0) {
    return cudaSuccess;
  }
  if (global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT) {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_compact_global_tree64<true>,
        dim3(static_cast<uint32_t>(num_global_layers)), dim3(256u), 0, stream,
        global_slot_base, global_layer_bytes, d_prev_pos0, d_n_commit, d_tree_indices);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_compact_global_tree64<false>,
        dim3(static_cast<uint32_t>(num_global_layers)), dim3(256u), 0, stream,
        global_slot_base, global_layer_bytes, d_prev_pos0, d_n_commit, d_tree_indices);
  }
  return cudaGetLastError();
}

// =============================================================================
// 4. Blackwell Cold-Prose Goodput Roofline Calculator (GB10 & 1x RTX 5090)
// =============================================================================

struct Wave9ColdProseRoofline {
  // Empirical 1x RTX 5090 latencies from Wave 8 certified receipts (stage2_1x5090_wave8.json):
  //   M=1 AR: 10.85 ms, M=8 (K*=7): 14.76 ms (round), M=16 (Tree-16): 14.55 ms (round).
  //   Verify M=16..64 is weight-BW-bound (~11.5..13.5 ms); DFlash-2 K=15 is ~2.2 ms (current)
  //   or ~1.15 ms (with Wave 9 W4A4-TMA + BF12 208-CTA + W2-64K/R32).
  static inline double estimate_round_ms_5090(
      int32_t M_verify,
      bool    with_wave9_df2_fastpath = false,
      bool    with_streamk_verify     = false) noexcept {
    const double t_df2 = with_wave9_df2_fastpath ? 1.15 : 2.25;
    // Blackwell 5090 verify scaling from certified M=16 (12.30 ms) to M=64 (~13.80 ms)
    const double m_over = (M_verify > 16) ? static_cast<double>(M_verify - 16) : 0.0;
    const double t_ver_base = with_streamk_verify ? 11.40 : 12.30;
    const double t_ver = t_ver_base + m_over * 0.032;  // ~+0.51 ms @ M=32, +1.02 ms @ M=48, +1.54 ms @ M=64
    return t_df2 + t_ver;
  }

  static inline double estimate_tok_s(double mean_tau, double round_ms) noexcept {
    return (round_ms > 0.0) ? (mean_tau / (round_ms * 1.0e-3)) : 0.0;
  }
};

}  // namespace glimmer_wave9
