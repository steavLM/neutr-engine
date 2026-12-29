/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * qwen_config.h — Typed Runtime Toggle Registry for Qwen 3.8 / Qwen 4 Engine
 *
 * Host C++17 clean header consolidating the core runtime environment toggles
 * into a parsed-once `QwenEngineConfig` struct with safety classification,
 * documented defaults, and deterministic single-line JSON serialization for
 * self-describing benchmark receipts.
 *
 * Notes on defaults verified against commit dc1956c:
 *   - Seven toggles listed in the registry (`STRATA_FUSED_COMBINE`,
 *     `STRATA_NO_GDN_CONV_L2_FUSE`, `STRATA_ROUTER_FUSE_BATCH`,
 *     `STRATA_ROUTER_BLK`, `STRATA_HC_DOWN_1PASS`, `STRATA_SHEXP_KS4`,
 *     `STRATA_V7_DENSE_KS4`) have no active `getenv()` call site in
 *     `engines/qwen/` at dc1956c (`STRATA_HC_DOWN_1PASS` and `STRATA_SHEXP_KS4`
 *     are referenced in AGENTS.md). They are included here with conservative
 *     defaults so upcoming splits share one canonical config contract.
 * ============================================================================ */

#ifndef STRATA_QWEN_CONFIG_H
#define STRATA_QWEN_CONFIG_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "../common/strata_env.h"

enum class QwenConfigSafety : uint8_t {
  LOSSLESS = 0,
  PERF_TUNING = 1,
  DEBUG = 2,
  EXPERIMENTAL = 3,
};

inline const char* qwen_config_safety_name(QwenConfigSafety s) {
  switch (s) {
    case QwenConfigSafety::LOSSLESS:     return "lossless";
    case QwenConfigSafety::PERF_TUNING:  return "perf-tuning";
    case QwenConfigSafety::DEBUG:        return "debug";
    case QwenConfigSafety::EXPERIMENTAL: return "experimental";
  }
  return "unknown";
}

struct QwenConfigFieldMeta {
  const char*      env_name;
  const char*      field_name;
  const char*      default_repr;
  QwenConfigSafety safety;
  bool             active_in_qwen_dc1956c;
};

struct QwenEngineConfig {
  /* DFlash-2 & Draft LM Head
   * STRATA_DF2_FULL_VOCAB: default 0 (false). Force full-vocab LM head on
   *   DFlash-2 draft instead of W2/shortlist head.
   *   Safety: LOSSLESS. Seen in strata_qwen38_flash.cu, strata_spec_devloop.cuh,
   *   strata_loop_self_spec.cuh. */
  bool df2_full_vocab = false;

  /* STRATA_DF2_P6: default 0 (false). Opt-in Planar-P6 (4.375 bpw) for DFlash-2
   *   NVFP4 linear matrices; global uniform_s2 hurts outlier rows on draft
   *   acceptance. Also disabled when STRATA_NO_DF2_P6=1.
   *   Safety: EXPERIMENTAL. Seen in strata_dflash2.cuh:6978. */
  bool df2_p6 = false;

  /* STRATA_OVERLAP_DRAFT: default 0 (false). Enable overlapped DFlash-2 draft
   *   projection stream (also gated off by STRATA_NO_OVERLAP_DRAFT=1 or
   *   STRATA_NO_DF2_OVERLAP=1).
   *   Safety: PERF_TUNING. Seen in strata_dflash2.cuh:228. */
  bool overlap_draft = false;

  /* STRATA_NO_DF2_OVERLAP: default 0 (false). Kill-switch disabling overlapped
   *   DFlash-2 tap pre-projection and draft stream overlap.
   *   Safety: PERF_TUNING. Seen in strata_dflash2.cuh:226,
   *   strata_qwen38_flash.cu:15539. */
  bool no_df2_overlap = false;

  /* MoE Batching, Combine & Shared Expert Kernels
   * STRATA_B32_TC_MIN_CNT: default 3 (clamped to [1, 32]). Minimum per-expert
   *   token count before dispatching the B=32 tensor-core MoE path.
   *   Safety: PERF_TUNING. Seen in strata_batch32_moe_tc.cuh:267-272. */
  int32_t b32_tc_min_cnt = 3;

  /* STRATA_FUSED_COMBINE: default 0 (false). Opt-in fused MoE combine kernel
   *   toggle (reserved; no getenv() call site in engines/qwen/ at dc1956c).
   *   Safety: PERF_TUNING. */
  bool fused_combine = false;

  /* STRATA_NO_GDN_CONV_L2_FUSE: default 0 (false). Kill-switch disabling fused
   *   GDN conv1d + L2 norm kernel (reserved; no getenv() call site at dc1956c).
   *   Safety: PERF_TUNING. */
  bool no_gdn_conv_l2_fuse = false;

  /* STRATA_ROUTER_FUSE_BATCH: default 0 (false). Opt-in fused batched MoE
   *   router kernel (reserved; no getenv() call site at dc1956c).
   *   Safety: PERF_TUNING. */
  bool router_fuse_batch = false;

  /* STRATA_ROUTER_BLK: default 0 (auto). Override MoE router block/tile size
   *   (reserved; no getenv() call site at dc1956c).
   *   Safety: PERF_TUNING. */
  int32_t router_blk = 0;

  /* STRATA_HC_DOWN_1PASS: default 0 (false). Single-pass HC down projection
   *   toggle (cited in AGENTS.md; no getenv() call site at dc1956c).
   *   Safety: PERF_TUNING. */
  bool hc_down_1pass = false;

  /* STRATA_SHEXP_KS4: default 0 (false). Shared-expert split-K=4 kernel toggle
   *   (cited in AGENTS.md; no getenv() call site at dc1956c).
   *   Safety: PERF_TUNING. */
  bool shexp_ks4 = false;

  /* STRATA_SHEXP_LATE_JOIN: default 1 (true). Delay joining isolated shared
   *   expert stream until after routed MoE completion.
   *   Safety: PERF_TUNING. Seen in strata_qwen38_flash.cu:8636,37478. */
  bool shexp_late_join = true;

  /* Dense & Attention Split-K Kernels
   * STRATA_V7_DENSE_KS4: default 0 (false). Dense V7 split-K=4 kernel toggle
   *   (reserved; no getenv() call site at dc1956c).
   *   Safety: PERF_TUNING. */
  bool v7_dense_ks4 = false;

  /* STRATA_GQA8_SPLITK: default 0 (auto by M). Explicit split-K override for
   *   GQA-8 NVFP4 attention; non-positive values select auto schedule.
   *   Safety: PERF_TUNING. Seen in strata_qwen38_flash.cu:7800-7812. */
  int32_t gqa8_splitk = 0;

  /* STRATA_PREFILL_CHUNK: default 0 (auto). Explicit prefill chunk override
   *   for runtime chunking (accepted in [16, kMaxPrefillChunk]; device scratch
   *   arena keeps a 512-row floor). Values < 16 leave default unset.
   *   Safety: PERF_TUNING. Seen in qwen_loader.cu. */
  int32_t prefill_chunk = 0;

  /* Speculative DevLoop Policy
   * STRATA_VER_SWITCH_PMIN: default 0.58f (clamped to [0.0f, 0.85f]). Minimum
   *   confidence threshold for adaptive verification-width switching.
   *   Safety: PERF_TUNING. Seen in strata_spec_devloop.cuh:5703-5709. */
  float ver_switch_pmin = 0.58f;
  bool  ver_switch_pmin_explicit = false;

  /* STRATA_ADAPTIVE_DEVLOOP_K: default 2 (clamped to [0, 2]). Adaptive verify
   *   width mode inside persistent CUDA-graph SpecDevLoop (2 = 4/5-way switch).
   *   Safety: PERF_TUNING. Seen in strata_spec_devloop.cuh:5698-5700. */
  int32_t adaptive_devloop_k = 2;

  /* Fused LM Head
   * NEUTR_QWEN_FUSED_LM_M1: default 1 (true). Enable fused NVFP4 LM head path
   *   for M=1..3 decode steps unless explicitly set to 0.
   *   Safety: PERF_TUNING. Seen in strata_qwen38_flash.cu:24127,26346. */
  bool fused_lm_m1 = true;

  /* STRATA_NO_FUSED_LM: default -1 (unset/auto: disabled on sm_8x unless
   *   STRATA_FORCE_FUSED_LM=1, enabled elsewhere). Explicit 0 enables fused LM
   *   head; explicit non-zero disables fused LM head / SLMC.
   *   Safety: LOSSLESS. Seen in engines/common/ggml_quant_kernels.cuh:1114. */
  int32_t no_fused_lm = -1;

  /* Diagnostics & Profiling (zero behavioral impact)
   * STRATA_DECODE_PROFILE: default 0. Decode kernel profiling mode selector.
   *   Safety: DEBUG. Seen in strata_qwen38_flash.cu:8632,37475. */
  int32_t decode_profile = 0;

  /* STRATA_DEVLOOP_TIMING: default 0 (false). Opt-in on-device %globaltimer
   *   phase breakdown inside SpecDevLoop.
   *   Safety: DEBUG. Seen in strata_spec_devloop.cuh:926. */
  bool devloop_timing = false;

  /* STRATA_TREE_STATS: default 0 (false). Log SpecDevLoop tree/batch stats to
   *   stderr at completion.
   *   Safety: DEBUG. Seen in strata_spec_devloop.cuh:6013,6210. */
  bool tree_stats = false;

  /* Lossless KV + GDN Codec
   * NEUTR_KV_CODEC: default "off" (0=off, 1=cpu, 2=gpu). Bit-exact lossless
   *   NTLK compression for prefix checkpoint export/import and snapshots.
   *   Safety: LOSSLESS. */
  int32_t kv_codec_mode = 0;

  /* NEUTR_KV_CODEC_GREEN_CTX: default 0 (false). Allocate a disjoint CUDA 13
   *   Green Context SM partition for GPU KV codec work when NEUTR_KV_CODEC=gpu.
   *   Safety: LOSSLESS. */
  bool kv_codec_green_ctx = false;

  /* NEUTR_KV_CODEC_SMS: default 8 (clamped to [1, 256]). SM count assigned to
   *   the GPU KV codec partition when Green Context partitioning is enabled.
   *   Safety: LOSSLESS. */
  int32_t kv_codec_sms = 8;

  /* Async Mid-Graph Grammar Mailbox
   * NEUTR_GRAMMAR_TIMEOUT_MS: default 500 (clamped to [10, 30000]). GPU wait
   *   watchdog budget in milliseconds before fail-closed abort.
   *   Safety: LOSSLESS. */
  int32_t grammar_timeout_ms = 500;

  /* NEUTR_GRAMMAR_MAX_COMPACT_ROWS: default 128 (clamped to [16, 512]). Maximum
   *   deduplicated bitmask rows per MappedHost staging frame.
   *   Safety: LOSSLESS. */
  int32_t grammar_max_compact_rows = 128;

  /* Hyper-MoE, Hyper-Loop, and Hyper-LMHead (all opt-in, default OFF)
   * STRATA_HYPERMOE_TREE_CTRL: default 0 (false). Mode A lossless Coupon-Collector
   *   Bellman tree-width controller (M* in {4, 8, 16, 24, 32}). Safety: LOSSLESS. */
  bool hypermoe_tree_ctrl = false;

  /* STRATA_HYPERMOE_DRAM_BW_GBPS: default 240.0f. Sustained DRAM bandwidth (GB/s)
   *   used by the Hyper-MoE Mode A Bellman cost model. Safety: PERF_TUNING. */
  float hypermoe_dram_bw_gbps = 240.0f;

  /* STRATA_HYPERMOE_MASS_EPS: default 0.0f (disabled). Mode B depth-aware router-mass
   *   pruning epsilon on the 24 audited safe middle GDN layers. Safety: EXPERIMENTAL. */
  float hypermoe_mass_eps = 0.0f;

  /* STRATA_HYPERMOE_DEPTH_GAMMA: default 0.12f. Mode B speculative depth slope.
   *   Safety: EXPERIMENTAL. */
  float hypermoe_depth_gamma = 0.12f;

  /* STRATA_HYPERMOE_MIN_K: default 2 (clamped [2, 8]). Mode B minimum kept experts
   *   per token on eligible middle GDN layers. Safety: EXPERIMENTAL. */
  int32_t hypermoe_min_k = 2;

  /* STRATA_HYPERLOOP: default 0 (false). Master toggle for reflexive Bellman loop
   *   depth, U-Loop suffix spans, and LatentLoop early-visit MoE thinning.
   *   Safety: EXPERIMENTAL. */
  bool hyperloop = false;

  /* STRATA_HYPERLOOP_MAX_T: default 4 (clamped [1, 8]). Maximum reflexive loop
   *   depth when STRATA_HYPERLOOP=1. Safety: EXPERIMENTAL. */
  int32_t hyperloop_max_t = 4;

  /* STRATA_HYPERLOOP_COST_LAMBDA: default 0.15f. Bellman marginal loop-step cost.
   *   Safety: EXPERIMENTAL. */
  float hyperloop_cost_lambda = 0.15f;

  /* STRATA_HYPERLOOP_ULOOP: default 1 (true when STRATA_HYPERLOOP=1). Enable U-Loop
   *   non-uniform suffix spans with anchored re-entry. Safety: EXPERIMENTAL. */
  bool hyperloop_uloop = true;

  /* STRATA_HYPERLOOP_EARLY_TOPK: default 4 (clamped [2, 8]). LatentLoop early-visit
   *   MoE expert count on non-final passes (final pass always K=8). Safety: EXPERIMENTAL. */
  int32_t hyperloop_early_topk = 4;

  /* STRATA_HYPERLMHEAD_SHORTLIST: default 0 (false). Qwen4 Tier B Ancestral Tree-Walk
   *   32K + 1K DynCtx shortlist with row-compacted complement fallback. Safety: EXPERIMENTAL. */
  bool hyperlmhead_shortlist = false;

  /* STRATA_HYPERLMHEAD_MARGIN: default 0.50f. Ancestral-path top1-top2 margin threshold.
   *   Safety: EXPERIMENTAL. */
  float hyperlmhead_margin = 0.50f;

  /* STRATA_HYPERLMHEAD_PTOP1: default 0.15f. Ancestral-path LSE top-1 prob threshold.
   *   Safety: EXPERIMENTAL. */
  float hyperlmhead_ptop1 = 0.15f;

  /* STRATA_HYPERLMHEAD_MAX_FB_ROWS: default 2 (clamped [1, 16]). Maximum compacted
   *   uncertain accepted-path rows before full 248K fallback. Safety: EXPERIMENTAL. */
  int32_t hyperlmhead_max_fb_rows = 2;
};

inline constexpr size_t kQwenConfigFieldCount = 41;

inline constexpr QwenConfigFieldMeta kQwenConfigFields[kQwenConfigFieldCount] = {
  { "STRATA_DF2_FULL_VOCAB",          "df2_full_vocab",           "0",     QwenConfigSafety::LOSSLESS,     true  },
  { "STRATA_DF2_P6",                  "df2_p6",                   "0",     QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_B32_TC_MIN_CNT",          "b32_tc_min_cnt",           "3",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_OVERLAP_DRAFT",           "overlap_draft",            "0",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_NO_DF2_OVERLAP",          "no_df2_overlap",           "0",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_FUSED_COMBINE",           "fused_combine",            "0",     QwenConfigSafety::PERF_TUNING,  false },
  { "STRATA_NO_GDN_CONV_L2_FUSE",     "no_gdn_conv_l2_fuse",      "0",     QwenConfigSafety::PERF_TUNING,  false },
  { "STRATA_ROUTER_FUSE_BATCH",       "router_fuse_batch",        "0",     QwenConfigSafety::PERF_TUNING,  false },
  { "STRATA_ROUTER_BLK",              "router_blk",               "0",     QwenConfigSafety::PERF_TUNING,  false },
  { "STRATA_HC_DOWN_1PASS",           "hc_down_1pass",            "0",     QwenConfigSafety::PERF_TUNING,  false },
  { "STRATA_SHEXP_KS4",               "shexp_ks4",                "0",     QwenConfigSafety::PERF_TUNING,  false },
  { "STRATA_SHEXP_LATE_JOIN",         "shexp_late_join",          "1",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_V7_DENSE_KS4",            "v7_dense_ks4",             "0",     QwenConfigSafety::PERF_TUNING,  false },
  { "STRATA_GQA8_SPLITK",             "gqa8_splitk",              "0",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_PREFILL_CHUNK",           "prefill_chunk",            "0",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_VER_SWITCH_PMIN",         "ver_switch_pmin",          "0.58",  QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_ADAPTIVE_DEVLOOP_K",      "adaptive_devloop_k",       "2",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_DECODE_PROFILE",          "decode_profile",           "0",     QwenConfigSafety::DEBUG,        true  },
  { "STRATA_DEVLOOP_TIMING",          "devloop_timing",           "0",     QwenConfigSafety::DEBUG,        true  },
  { "STRATA_TREE_STATS",              "tree_stats",               "0",     QwenConfigSafety::DEBUG,        true  },
  { "NEUTR_QWEN_FUSED_LM_M1",         "fused_lm_m1",              "1",     QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_NO_FUSED_LM",             "no_fused_lm",              "-1",    QwenConfigSafety::LOSSLESS,     true  },
  { "NEUTR_KV_CODEC",                 "kv_codec_mode",            "off",   QwenConfigSafety::LOSSLESS,     true  },
  { "NEUTR_KV_CODEC_GREEN_CTX",       "kv_codec_green_ctx",       "0",     QwenConfigSafety::LOSSLESS,     true  },
  { "NEUTR_KV_CODEC_SMS",             "kv_codec_sms",             "8",     QwenConfigSafety::LOSSLESS,     true  },
  { "NEUTR_GRAMMAR_TIMEOUT_MS",       "grammar_timeout_ms",       "500",   QwenConfigSafety::LOSSLESS,     true  },
  { "NEUTR_GRAMMAR_MAX_COMPACT_ROWS", "grammar_max_compact_rows", "128",   QwenConfigSafety::LOSSLESS,     true  },
  { "STRATA_HYPERMOE_TREE_CTRL",      "hypermoe_tree_ctrl",       "0",     QwenConfigSafety::LOSSLESS,     true  },
  { "STRATA_HYPERMOE_DRAM_BW_GBPS",   "hypermoe_dram_bw_gbps",    "240.0", QwenConfigSafety::PERF_TUNING,  true  },
  { "STRATA_HYPERMOE_MASS_EPS",       "hypermoe_mass_eps",        "0.0",   QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERMOE_DEPTH_GAMMA",    "hypermoe_depth_gamma",     "0.12",  QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERMOE_MIN_K",          "hypermoe_min_k",           "2",     QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLOOP",               "hyperloop",                "0",     QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLOOP_MAX_T",         "hyperloop_max_t",          "4",     QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLOOP_COST_LAMBDA",   "hyperloop_cost_lambda",    "0.15",  QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLOOP_ULOOP",         "hyperloop_uloop",          "1",     QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLOOP_EARLY_TOPK",    "hyperloop_early_topk",     "4",     QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLMHEAD_SHORTLIST",   "hyperlmhead_shortlist",    "0",     QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLMHEAD_MARGIN",      "hyperlmhead_margin",       "0.50",  QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLMHEAD_PTOP1",       "hyperlmhead_ptop1",        "0.15",  QwenConfigSafety::EXPERIMENTAL, true  },
  { "STRATA_HYPERLMHEAD_MAX_FB_ROWS", "hyperlmhead_max_fb_rows",  "2",     QwenConfigSafety::EXPERIMENTAL, true  },
};

inline QwenEngineConfig qwen_config_default() {
  return QwenEngineConfig{};
}

inline QwenEngineConfig qwen_config_load_from_env() {
  QwenEngineConfig cfg = qwen_config_default();

  cfg.df2_full_vocab      = strata_env_bool("STRATA_DF2_FULL_VOCAB", cfg.df2_full_vocab);
  cfg.df2_p6              = strata_env_bool("STRATA_DF2_P6", cfg.df2_p6);
  cfg.overlap_draft       = strata_env_bool("STRATA_OVERLAP_DRAFT", cfg.overlap_draft);
  cfg.no_df2_overlap      = strata_env_bool("STRATA_NO_DF2_OVERLAP", cfg.no_df2_overlap);

  {
    const int32_t raw_min_cnt = strata_env_int("STRATA_B32_TC_MIN_CNT", cfg.b32_tc_min_cnt, INT32_MIN, INT32_MAX);
    if (raw_min_cnt >= 1 && raw_min_cnt <= 32) {
      cfg.b32_tc_min_cnt = raw_min_cnt;
    }
  }

  cfg.fused_combine       = strata_env_bool("STRATA_FUSED_COMBINE", cfg.fused_combine);
  cfg.no_gdn_conv_l2_fuse = strata_env_bool("STRATA_NO_GDN_CONV_L2_FUSE", cfg.no_gdn_conv_l2_fuse);
  cfg.router_fuse_batch   = strata_env_bool("STRATA_ROUTER_FUSE_BATCH", cfg.router_fuse_batch);
  cfg.router_blk          = strata_env_int("STRATA_ROUTER_BLK", cfg.router_blk, 0, INT32_MAX);
  cfg.hc_down_1pass       = strata_env_bool("STRATA_HC_DOWN_1PASS", cfg.hc_down_1pass);
  cfg.shexp_ks4           = strata_env_bool("STRATA_SHEXP_KS4", cfg.shexp_ks4);
  cfg.shexp_late_join     = strata_env_bool("STRATA_SHEXP_LATE_JOIN", cfg.shexp_late_join);
  cfg.v7_dense_ks4        = strata_env_bool("STRATA_V7_DENSE_KS4", cfg.v7_dense_ks4);
  cfg.gqa8_splitk         = strata_env_int("STRATA_GQA8_SPLITK", cfg.gqa8_splitk, 0, INT32_MAX);

  {
    const int32_t raw_pc = strata_env_int("STRATA_PREFILL_CHUNK", 0, INT32_MIN, INT32_MAX);
    if (raw_pc >= 16) {
      cfg.prefill_chunk = raw_pc;
    }
  }

  {
    constexpr float kMaxF = std::numeric_limits<float>::max();
    if (strata_env_str("STRATA_VER_SWITCH_PMIN", nullptr) != nullptr) {
      const float v0 = strata_env_float("STRATA_VER_SWITCH_PMIN", 0.0f, -kMaxF, kMaxF);
      const float v1 = strata_env_float("STRATA_VER_SWITCH_PMIN", 1.0f, -kMaxF, kMaxF);
      if (v0 == v1) {
        cfg.ver_switch_pmin_explicit = true;
        cfg.ver_switch_pmin = std::max<float>(0.0f, std::min<float>(0.85f, v0));
      } else {
        cfg.ver_switch_pmin_explicit = false;
      }
    } else {
      cfg.ver_switch_pmin_explicit = false;
    }
  }

  cfg.adaptive_devloop_k  = strata_env_int("STRATA_ADAPTIVE_DEVLOOP_K", cfg.adaptive_devloop_k, 0, 2);
  cfg.decode_profile      = strata_env_int("STRATA_DECODE_PROFILE", cfg.decode_profile, INT32_MIN, INT32_MAX);
  cfg.devloop_timing      = strata_env_bool("STRATA_DEVLOOP_TIMING", cfg.devloop_timing);
  cfg.tree_stats          = strata_env_bool("STRATA_TREE_STATS", cfg.tree_stats);
  cfg.fused_lm_m1         = strata_env_bool("NEUTR_QWEN_FUSED_LM_M1", cfg.fused_lm_m1);

  {
    const int32_t v0 = strata_env_bool("STRATA_NO_FUSED_LM", false) ? 1 : 0;
    const int32_t v1 = strata_env_bool("STRATA_NO_FUSED_LM", true) ? 1 : 0;
    cfg.no_fused_lm = (v0 == v1) ? v0 : -1;
  }

  {
    const char* mode_raw = strata_env_str("NEUTR_KV_CODEC", "off");
    const char* mode_span = nullptr;
    size_t mode_len = 0u;
    if (strata_env_trim_span_(mode_raw, &mode_span, &mode_len)) {
      if (strata_env_ieq_span_(mode_span, mode_len, "gpu") ||
          strata_env_ieq_span_(mode_span, mode_len, "2")) {
        cfg.kv_codec_mode = 2;
      } else if (strata_env_ieq_span_(mode_span, mode_len, "cpu") ||
                 strata_env_ieq_span_(mode_span, mode_len, "1")) {
        cfg.kv_codec_mode = 1;
      } else {
        cfg.kv_codec_mode = 0;
      }
    }
  }
  cfg.kv_codec_green_ctx       = strata_env_bool("NEUTR_KV_CODEC_GREEN_CTX", cfg.kv_codec_green_ctx);
  cfg.kv_codec_sms             = strata_env_int("NEUTR_KV_CODEC_SMS", cfg.kv_codec_sms, 1, 256);
  cfg.grammar_timeout_ms       = strata_env_int("NEUTR_GRAMMAR_TIMEOUT_MS", cfg.grammar_timeout_ms, 10, 30000);
  cfg.grammar_max_compact_rows = strata_env_int("NEUTR_GRAMMAR_MAX_COMPACT_ROWS", cfg.grammar_max_compact_rows, 16, 512);

  cfg.hypermoe_tree_ctrl       = strata_env_bool("STRATA_HYPERMOE_TREE_CTRL", cfg.hypermoe_tree_ctrl);
  cfg.hypermoe_dram_bw_gbps    = strata_env_float("STRATA_HYPERMOE_DRAM_BW_GBPS", cfg.hypermoe_dram_bw_gbps, 40.0f, 4000.0f);
  cfg.hypermoe_mass_eps        = strata_env_float("STRATA_HYPERMOE_MASS_EPS", cfg.hypermoe_mass_eps, 0.0f, 0.40f);
  cfg.hypermoe_depth_gamma     = strata_env_float("STRATA_HYPERMOE_DEPTH_GAMMA", cfg.hypermoe_depth_gamma, 0.0f, 0.50f);
  cfg.hypermoe_min_k           = strata_env_int("STRATA_HYPERMOE_MIN_K", cfg.hypermoe_min_k, 2, 8);
  cfg.hyperloop                = strata_env_bool("STRATA_HYPERLOOP", cfg.hyperloop);
  cfg.hyperloop_max_t          = strata_env_int("STRATA_HYPERLOOP_MAX_T", cfg.hyperloop_max_t, 1, 8);
  cfg.hyperloop_cost_lambda    = strata_env_float("STRATA_HYPERLOOP_COST_LAMBDA", cfg.hyperloop_cost_lambda, 0.0f, 10.0f);
  cfg.hyperloop_uloop          = strata_env_bool("STRATA_HYPERLOOP_ULOOP", cfg.hyperloop_uloop);
  cfg.hyperloop_early_topk     = strata_env_int("STRATA_HYPERLOOP_EARLY_TOPK", cfg.hyperloop_early_topk, 2, 8);
  cfg.hyperlmhead_shortlist    = strata_env_bool("STRATA_HYPERLMHEAD_SHORTLIST", cfg.hyperlmhead_shortlist);
  cfg.hyperlmhead_margin       = strata_env_float("STRATA_HYPERLMHEAD_MARGIN", cfg.hyperlmhead_margin, 0.0f, 10.0f);
  cfg.hyperlmhead_ptop1        = strata_env_float("STRATA_HYPERLMHEAD_PTOP1", cfg.hyperlmhead_ptop1, 0.0f, 1.0f);
  cfg.hyperlmhead_max_fb_rows  = strata_env_int("STRATA_HYPERLMHEAD_MAX_FB_ROWS", cfg.hyperlmhead_max_fb_rows, 1, 16);

  return cfg;
}

inline int qwen_config_to_json(const QwenEngineConfig& cfg, char* buf, size_t cap) {
  const char* kv_codec_str = (cfg.kv_codec_mode == 2) ? "gpu" :
                             (cfg.kv_codec_mode == 1) ? "cpu" : "off";
  return std::snprintf(
      buf,
      cap,
      "{"
      "\"STRATA_DF2_FULL_VOCAB\":%s,"
      "\"STRATA_DF2_P6\":%s,"
      "\"STRATA_B32_TC_MIN_CNT\":%d,"
      "\"STRATA_OVERLAP_DRAFT\":%s,"
      "\"STRATA_NO_DF2_OVERLAP\":%s,"
      "\"STRATA_FUSED_COMBINE\":%s,"
      "\"STRATA_NO_GDN_CONV_L2_FUSE\":%s,"
      "\"STRATA_ROUTER_FUSE_BATCH\":%s,"
      "\"STRATA_ROUTER_BLK\":%d,"
      "\"STRATA_HC_DOWN_1PASS\":%s,"
      "\"STRATA_SHEXP_KS4\":%s,"
      "\"STRATA_SHEXP_LATE_JOIN\":%s,"
      "\"STRATA_V7_DENSE_KS4\":%s,"
      "\"STRATA_GQA8_SPLITK\":%d,"
      "\"STRATA_PREFILL_CHUNK\":%d,"
      "\"STRATA_VER_SWITCH_PMIN\":%.4f,"
      "\"STRATA_VER_SWITCH_PMIN_EXPLICIT\":%s,"
      "\"STRATA_ADAPTIVE_DEVLOOP_K\":%d,"
      "\"STRATA_DECODE_PROFILE\":%d,"
      "\"STRATA_DEVLOOP_TIMING\":%s,"
      "\"STRATA_TREE_STATS\":%s,"
      "\"NEUTR_QWEN_FUSED_LM_M1\":%s,"
      "\"STRATA_NO_FUSED_LM\":%d,"
      "\"NEUTR_KV_CODEC\":\"%s\","
      "\"NEUTR_KV_CODEC_GREEN_CTX\":%s,"
      "\"NEUTR_KV_CODEC_SMS\":%d,"
      "\"NEUTR_GRAMMAR_TIMEOUT_MS\":%d,"
      "\"NEUTR_GRAMMAR_MAX_COMPACT_ROWS\":%d,"
      "\"STRATA_HYPERMOE_TREE_CTRL\":%s,"
      "\"STRATA_HYPERMOE_DRAM_BW_GBPS\":%.2f,"
      "\"STRATA_HYPERMOE_MASS_EPS\":%.4f,"
      "\"STRATA_HYPERMOE_DEPTH_GAMMA\":%.4f,"
      "\"STRATA_HYPERMOE_MIN_K\":%d,"
      "\"STRATA_HYPERLOOP\":%s,"
      "\"STRATA_HYPERLOOP_MAX_T\":%d,"
      "\"STRATA_HYPERLOOP_COST_LAMBDA\":%.4f,"
      "\"STRATA_HYPERLOOP_ULOOP\":%s,"
      "\"STRATA_HYPERLOOP_EARLY_TOPK\":%d,"
      "\"STRATA_HYPERLMHEAD_SHORTLIST\":%s,"
      "\"STRATA_HYPERLMHEAD_MARGIN\":%.4f,"
      "\"STRATA_HYPERLMHEAD_PTOP1\":%.4f,"
      "\"STRATA_HYPERLMHEAD_MAX_FB_ROWS\":%d"
      "}",
      cfg.df2_full_vocab ? "true" : "false",
      cfg.df2_p6 ? "true" : "false",
      static_cast<int>(cfg.b32_tc_min_cnt),
      cfg.overlap_draft ? "true" : "false",
      cfg.no_df2_overlap ? "true" : "false",
      cfg.fused_combine ? "true" : "false",
      cfg.no_gdn_conv_l2_fuse ? "true" : "false",
      cfg.router_fuse_batch ? "true" : "false",
      static_cast<int>(cfg.router_blk),
      cfg.hc_down_1pass ? "true" : "false",
      cfg.shexp_ks4 ? "true" : "false",
      cfg.shexp_late_join ? "true" : "false",
      cfg.v7_dense_ks4 ? "true" : "false",
      static_cast<int>(cfg.gqa8_splitk),
      static_cast<int>(cfg.prefill_chunk),
      static_cast<double>(cfg.ver_switch_pmin),
      cfg.ver_switch_pmin_explicit ? "true" : "false",
      static_cast<int>(cfg.adaptive_devloop_k),
      static_cast<int>(cfg.decode_profile),
      cfg.devloop_timing ? "true" : "false",
      cfg.tree_stats ? "true" : "false",
      cfg.fused_lm_m1 ? "true" : "false",
      static_cast<int>(cfg.no_fused_lm),
      kv_codec_str,
      cfg.kv_codec_green_ctx ? "true" : "false",
      static_cast<int>(cfg.kv_codec_sms),
      static_cast<int>(cfg.grammar_timeout_ms),
      static_cast<int>(cfg.grammar_max_compact_rows),
      cfg.hypermoe_tree_ctrl ? "true" : "false",
      static_cast<double>(cfg.hypermoe_dram_bw_gbps),
      static_cast<double>(cfg.hypermoe_mass_eps),
      static_cast<double>(cfg.hypermoe_depth_gamma),
      static_cast<int>(cfg.hypermoe_min_k),
      cfg.hyperloop ? "true" : "false",
      static_cast<int>(cfg.hyperloop_max_t),
      static_cast<double>(cfg.hyperloop_cost_lambda),
      cfg.hyperloop_uloop ? "true" : "false",
      static_cast<int>(cfg.hyperloop_early_topk),
      cfg.hyperlmhead_shortlist ? "true" : "false",
      static_cast<double>(cfg.hyperlmhead_margin),
      static_cast<double>(cfg.hyperlmhead_ptop1),
      static_cast<int>(cfg.hyperlmhead_max_fb_rows));
}

inline std::string qwen_config_to_json(const QwenEngineConfig& cfg) {
  const int needed = qwen_config_to_json(cfg, nullptr, 0);
  if (needed <= 0) return "{}";
  std::string out(static_cast<size_t>(needed) + 1u, '\0');
  qwen_config_to_json(cfg, out.data(), out.size());
  out.resize(static_cast<size_t>(needed));
  return out;
}

#endif /* STRATA_QWEN_CONFIG_H */
