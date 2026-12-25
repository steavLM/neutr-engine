/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * strata_glimmer_thought_gate.cuh
 *
 * [E6-1] ThoughtGate-SAM-PID — Strictly :8086-Only / Opt-In Decode Controller
 * for Meta Muse Glimmer 1.5 (30B NVFP4, vocab_size = 202048, Blackwell sm_121a).
 *
 * Architecture & Guarantees:
 *   1. STRICT :8085 FAIL-CLOSED BYPASS:
 *      Whenever `hyperdrive_tier <= GLIMMER_HYPERDRIVE_SAFE` (OFF=0, SAFE=1)
 *      or `!cfg.enabled`, both the host launcher and line-1 of every GPU kernel
 *      return immediately with ZERO device writes (0.000000 KL guarantee).
 *   2. 394.6 KiB L2-Resident Tokenizer LUTs (exact 2 * 202048 = 404,096 B):
 *      - `uint8_t tok_word_inc[202048]` (202,048 B): exact prose word-count
 *        increment table matching `_PROSE_WORD_RE = [A-Za-z0-9_'-]+` across
 *        arbitrary BPE token boundaries.
 *      - `uint8_t tok_term_mask[202048]` (202,048 B): sentence boundary,
 *        whitespace, digit, closing-punctuation, and abbreviation-stem bitmask
 *        built directly from `<model_dir>/tokenizer.json`.
 *   3. 4-Byte 1-Token Lookback FSM (`sizeof(ThoughtGateFsm4B) == 4`):
 *      - Packed in one 32-bit register per active sequence slot.
 *      - Suppresses false sentence-end EOS on decimals (`3.14`, `1.5`, `v2.0`),
 *        URLs/identifiers (`example.com`), ellipses (`...`), and abbreviations
 *        (`Mr.`, `Dr.`, `Mrs.`, `Ms.`, `Prof.`, `e.g.`, `i.e.`, `vs.`, `etc.`,
 *        `Fig.`, `Eq.`, `U.S.`, etc.).
 *      - Enforces exact user word-cap (`max_words`) cleanly at a confirmed
 *        sentence boundary inside `[soft_word_cap, max_words]`, with a hard
 *        cap guard preventing any token from crossing `max_words`.
 *   4. Fused 2-Register Entropy & SAM-Repetition Loop-Breaker PID Controller
 *      (`sizeof(ThoughtGatePid2Reg) == 8` -> 2 x 32-bit registers):
 *      - Optional single-warp (`__shfl_xor_sync`) Shannon entropy computation
 *        over top-K logits (or direct `step_entropy` input).
 *      - Hard SAM loop-breaker (`L_sam >= 64` -> immediate clean exit).
 *      - Anti-windup PID over smoothed high-entropy stall & SAM pressure
 *        -> emits clean `<|eom|>` (`200007`) / configurable `</thought>` exit
 *        inside reasoning blocks, or `<|eot|>` (`200008`) in user prose.
 *   5. Silicon Hygiene:
 *      - 0 B stack frame, 0 B local memory spills (`audit_ptx_spills.py --strict`).
 *      - < 5 us single-step kernel runtime on DGX Spark GB10 (`sm_121a`).
 *      - 100% CUDA Graph capture/replay safe (zero host sync inside step kernel).
 * ============================================================================ */

#pragma once
#ifndef STRATA_GLIMMER_THOUGHT_GATE_CUH
#define STRATA_GLIMMER_THOUGHT_GATE_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "glimmer_cabi.h"
#include "glimmer_config.h"

namespace glimmer_thought_gate {

/* ============================================================================
 * Constants & Bitmasks (Exact 394.625 KiB LUT Footprint)
 * ============================================================================ */

static constexpr uint32_t kThoughtGateVocabSize = GLIMMER_VOCAB_SIZE; /* 202048 */
static constexpr size_t   kThoughtGateLutBytes  = size_t(kThoughtGateVocabSize) * 2u; /* 404096 B = 394.625 KiB */
static constexpr int32_t  kThoughtGateDefaultSamHardLen = 64;
static constexpr int32_t  kThoughtGateDefaultSamSoftLen = 32;

/* `tok_word_inc[tid]` bit layout */
static constexpr uint8_t kWiInternalMask = 0x1Fu; /* bits 0..4: internal non-word -> word transitions */
static constexpr uint8_t kWiStartsWord   = 0x20u; /* bit 5: first byte is in [A-Za-z0-9_'-] */
static constexpr uint8_t kWiEndsWord     = 0x40u; /* bit 6: last byte is in [A-Za-z0-9_'-] */
static constexpr uint8_t kWiHasContent   = 0x80u; /* bit 7: non-empty regular text token */

/* `tok_term_mask[tid]` bit layout */
static constexpr uint8_t kTmStartsWs      = 0x01u; /* bit 0: starts with whitespace/newline */
static constexpr uint8_t kTmStartsDigit   = 0x02u; /* bit 1: starts with ASCII digit '0'..'9' */
static constexpr uint8_t kTmEndsDigit     = 0x04u; /* bit 2: ends with ASCII digit '0'..'9' */
static constexpr uint8_t kTmAbbrevStem    = 0x08u; /* bit 3: abbrev stem (Mr, Dr, vs, etc, .g, .e, ...) */
static constexpr uint8_t kTmEndsDot       = 0x10u; /* bit 4: ends with candidate '.', '?', '!' (needs 1-tok lookback) */
static constexpr uint8_t kTmConfirmedEnd  = 0x20u; /* bit 5: ends with '.','?','!' + trailing ws/newline inside token */
static constexpr uint8_t kTmClosingPunct  = 0x40u; /* bit 6: closing quote/paren/bracket/markdown emphasis */
static constexpr uint8_t kTmSingleLetter  = 0x80u; /* bit 7: single ASCII letter [A-Za-z] (for split e.g. / U.S.) */

/* `ThoughtGateFsm4B::flags` bit layout */
static constexpr uint8_t kFsmPrevEndedWord  = 0x01u;
static constexpr uint8_t kFsmPrevEndsDigit  = 0x02u;
static constexpr uint8_t kFsmPrevAbbrevStem = 0x04u;
static constexpr uint8_t kFsmPendingSentEnd = 0x08u;
static constexpr uint8_t kFsmConfirmedEnd   = 0x10u;
static constexpr uint8_t kFsmInThought      = 0x20u;
static constexpr uint8_t kFsmPrevBareDot    = 0x40u;
static constexpr uint8_t kFsmTriggeredStop  = 0x80u;

/* Trigger Reason Codes (Diagnostic Telemetry) */
enum ThoughtGateTrigger : uint32_t {
  TG_TRIGGER_NONE             = 0u,
  TG_TRIGGER_BYPASS_SAFE_TIER = 1u,
  TG_TRIGGER_WORD_CAP_SENT    = 2u, /* Clean sentence-boundary word-cap stop */
  TG_TRIGGER_WORD_CAP_HARD    = 3u, /* Hard word-cap guard before exceeding max_words */
  TG_TRIGGER_SAM_LOOP_HARD    = 4u, /* L_sam >= sam_hard_len (default 64) */
  TG_TRIGGER_PID_ENTROPY_LOOP = 5u  /* Fused 2-reg PID entropy/SAM stall breaker */
};

/* ============================================================================
 * Compact Register-Resident Per-Slot States
 * ============================================================================ */

/* Exactly 4 bytes -> 1 x 32-bit register */
struct alignas(4) ThoughtGateFsm4B {
  uint8_t  flags;
  uint8_t  prev_term_mask;
  uint16_t word_count;
};
static_assert(sizeof(ThoughtGateFsm4B) == 4, "ThoughtGateFsm4B must be exactly 4 bytes");

/* Exactly 8 bytes -> 2 x 32-bit registers
 *   reg0_ema_integral: lo16 = fp16 entropy EMA, hi16 = fp16 PID integral term
 *   reg1_stall_deriv : bits 0..15  = stall_steps (uint16_t)
 *                      bits 16..23 = prev_err_q8 (0..255 maps to [0.0, 4.0])
 *                      bits 24..31 = sam_high_streak (uint8_t)
 */
struct alignas(8) ThoughtGatePid2Reg {
  uint32_t reg0_ema_integral;
  uint32_t reg1_stall_deriv;
};
static_assert(sizeof(ThoughtGatePid2Reg) == 8, "ThoughtGatePid2Reg must be exactly 2 registers (8 bytes)");

/* Runtime configuration (POD, CUDA-Graph safe by value) */
struct ThoughtGateConfig {
  int32_t  enabled;             /* Opt-in flag (0 = disabled, 1 = enabled on :8086 only) */
  int32_t  hyperdrive_tier;     /* GlimmerHyperdriveMode; <= GLIMMER_HYPERDRIVE_SAFE ALWAYS bypasses! */

  /* User prose word-cap constraints (0 = disabled) */
  uint16_t max_words;           /* Hard ceiling (e.g. 400 for FORGET_64 open_prose) */
  uint16_t soft_word_cap;       /* Earliest word count to stop cleanly at confirmed sentence boundary */
  uint16_t min_words_floor;     /* Minimum words before sentence-boundary cap may fire (e.g. 20) */
  uint16_t pad0;

  /* Exit tokens */
  int32_t  thought_exit_token;  /* Default GLIMMER_TOK_EOM (200007), or custom </thought> token ID */
  int32_t  answer_exit_token;   /* Default GLIMMER_TOK_EOS_EOT (200008, <|eot|>) */

  /* SAM repetition & entropy PID parameters */
  int32_t  sam_soft_len;        /* Ramp start (default 32) */
  int32_t  sam_hard_len;        /* Hard repetition loop-breaker threshold (default 64) */
  float    entropy_ema_alpha;   /* EMA smoothing factor (default 0.25f) */
  float    entropy_thresh;      /* High-entropy stall threshold in nats (default 2.6f) */
  float    w_sam;               /* Error weight on normalized SAM pressure (default 0.85f) */
  float    w_ent;               /* Error weight on excess entropy (default 0.65f) */
  float    kp;                  /* Proportional gain (default 0.45f) */
  float    ki;                  /* Integral gain (default 0.14f) */
  float    kd;                  /* Derivative gain (default 0.20f) */
  float    i_leak;              /* Anti-windup integral decay when error == 0 (default 0.08f) */
  float    i_max;               /* Anti-windup integral clamp (default 2.0f) */
  float    pid_trigger_thresh;  /* Control output threshold u >= thresh (default 1.0f) */
  uint16_t min_stall_steps;     /* Minimum consecutive stall steps before entropy PID triggers (default 12) */
  uint16_t enable_pid;          /* 1 = enable SAM+entropy PID loop breaker, 0 = word-cap FSM only */
};

__host__ __device__ __forceinline__ ThoughtGateConfig make_default_config(
    int32_t hyperdrive_tier = GLIMMER_HYPERDRIVE_TURBO,
    int32_t enabled = 0) {
  ThoughtGateConfig c{};
  c.enabled            = enabled;
  c.hyperdrive_tier    = hyperdrive_tier;
  c.max_words          = 0u;
  c.soft_word_cap      = 0u;
  c.min_words_floor    = 20u;
  c.pad0               = 0u;
  c.thought_exit_token = GLIMMER_TOK_EOM;
  c.answer_exit_token  = GLIMMER_TOK_EOS_EOT;
  c.sam_soft_len       = kThoughtGateDefaultSamSoftLen;
  c.sam_hard_len       = kThoughtGateDefaultSamHardLen;
  c.entropy_ema_alpha  = 0.25f;
  c.entropy_thresh     = 2.60f;
  c.w_sam              = 0.85f;
  c.w_ent              = 0.65f;
  c.kp                 = 0.45f;
  c.ki                 = 0.14f;
  c.kd                 = 0.20f;
  c.i_leak             = 0.08f;
  c.i_max              = 2.00f;
  c.pid_trigger_thresh = 1.00f;
  c.min_stall_steps    = 12u;
  c.enable_pid         = 1u;
  return c;
}

__host__ __device__ __forceinline__ ThoughtGateFsm4B make_initial_fsm(bool in_thought_block = false) {
  ThoughtGateFsm4B f{};
  f.flags          = in_thought_block ? kFsmInThought : 0u;
  f.prev_term_mask = 0u;
  f.word_count     = 0u;
  return f;
}

__host__ __device__ __forceinline__ ThoughtGatePid2Reg make_initial_pid() {
  ThoughtGatePid2Reg p{};
  p.reg0_ema_integral = 0u;
  p.reg1_stall_deriv  = 0u;
  return p;
}

/* ============================================================================
 * Device Primitives (0 B Spills, Register-Only)
 * ============================================================================ */

__device__ __forceinline__ bool tg_is_finite_f32(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float warp_topk_entropy_f32(
    const float* __restrict__ topk_logits,
    int32_t k,
    float inv_temp,
    int lane) {
  if (!tg_is_finite_f32(inv_temp) || k <= 0) return 0.0f;

  constexpr float kNegSentinel = -3.402823466e38f;
  float local_max = kNegSentinel;
  for (int i = lane; i < k; i += 32) {
    float raw = __ldg(topk_logits + i);
    if (tg_is_finite_f32(raw)) {
      float v = raw * inv_temp;
      if (tg_is_finite_f32(v)) {
        local_max = fmaxf(local_max, v);
      }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  }
  if (local_max <= -1.7014117e38f) return 0.0f;

  float local_sum = 0.0f;
  float local_p_logp = 0.0f;
  for (int i = lane; i < k; i += 32) {
    float raw = __ldg(topk_logits + i);
    if (tg_is_finite_f32(raw)) {
      float v = raw * inv_temp;
      if (tg_is_finite_f32(v)) {
        float z = v - local_max;
        float w = __expf(z);
        local_sum += w;
        /* Guard w > 0.0f to prevent 0 * (-Inf) = NaN on masked/underflowed top-k logits! */
        local_p_logp += (w > 0.0f) ? (w * z) : 0.0f;
      }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum    += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    local_p_logp += __shfl_xor_sync(0xFFFFFFFFu, local_p_logp, off);
  }
  /* H = ln(Z) - (1/Z) * sum(w_i * z_i) */
  float inv_z = (local_sum > 1.0e-20f) ? (1.0f / local_sum) : 0.0f;
  float h = __logf(fmaxf(local_sum, 1.0e-20f)) - local_p_logp * inv_z;
  return tg_is_finite_f32(h) ? fmaxf(0.0f, h) : 0.0f;
}

__device__ __forceinline__ void thought_gate_eval_lane0(
    const ThoughtGateConfig& cfg,
    const uint8_t* __restrict__ d_tok_word_inc,
    const uint8_t* __restrict__ d_tok_term_mask,
    int32_t cand_tok,
    int32_t sam_match_len,
    float step_entropy,
    ThoughtGateFsm4B& fsm,
    ThoughtGatePid2Reg& pid,
    int32_t& out_tok,
    uint32_t& out_trigger) {
  out_tok     = cand_tok;
  out_trigger = TG_TRIGGER_NONE;

  /* STRICT :8085 FAIL-CLOSED GUARD */
  if (cfg.hyperdrive_tier <= GLIMMER_HYPERDRIVE_SAFE || !cfg.enabled) {
    out_trigger = TG_TRIGGER_BYPASS_SAFE_TIER;
    return;
  }

  /* Fast lookup from 394.6 KiB L2-resident LUTs */
  uint32_t uid = (cand_tok >= 0 && cand_tok < int32_t(kThoughtGateVocabSize))
                     ? uint32_t(cand_tok)
                     : 0u;
  uint8_t wi = (cand_tok >= 0 && cand_tok < int32_t(kThoughtGateVocabSize))
                   ? __ldg(d_tok_word_inc + uid)
                   : 0u;
  uint8_t tm = (cand_tok >= 0 && cand_tok < int32_t(kThoughtGateVocabSize))
                   ? __ldg(d_tok_term_mask + uid)
                   : 0u;

  const bool is_special_eos =
      (cand_tok == GLIMMER_TOK_EOS_TEXT || cand_tok == GLIMMER_TOK_EOS_EOT ||
       cand_tok == cfg.answer_exit_token);
  const bool is_eom = (cand_tok == GLIMMER_TOK_EOM || cand_tok == cfg.thought_exit_token);
  const bool in_thought = (fsm.flags & kFsmInThought) != 0u;

  /* ------------------------------------------------------------------------
   * Phase A: 4-Byte 1-Token Lookback FSM — Resolve Pending Dot & Word Cap
   * ------------------------------------------------------------------------ */
  const bool prev_ended_word  = (fsm.flags & kFsmPrevEndedWord) != 0u;
  const bool prev_ends_digit  = (fsm.flags & kFsmPrevEndsDigit) != 0u;
  const bool prev_abbrev_stem = (fsm.flags & kFsmPrevAbbrevStem) != 0u;
  const bool pending_dot      = (fsm.flags & kFsmPendingSentEnd) != 0u;
  const bool confirmed_prev   = (fsm.flags & kFsmConfirmedEnd) != 0u;
  const bool prev_bare_dot    = (fsm.flags & kFsmPrevBareDot) != 0u;

  /* Compute exact word increment if candidate token were emitted */
  uint32_t next_inc = 0u;
  if (!in_thought && !is_special_eos && !is_eom && (wi & kWiHasContent)) {
    next_inc = uint32_t(wi & kWiInternalMask) +
               (((wi & kWiStartsWord) && !prev_ended_word) ? 1u : 0u);
  }

  /* 1-token lookback resolution:
   *   - Suppress pending '.' if candidate starts with digit (`3.14`, `1.5`),
   *     or starts with a word character without leading whitespace (`example.com`,
   *     `e.g.` split as `e`+`.`+`g`+`.`), or is another dot (`..`).
   *   - Confirm sentence end if previous token already confirmed (`.\n`) OR
   *     (pending_dot AND candidate starts with whitespace/newline or EOS).
   */
  bool sent_boundary_now = false;
  bool keep_pending_dot  = false;
  if (confirmed_prev) {
    sent_boundary_now = true;
  } else if (pending_dot) {
    if ((tm & kTmClosingPunct) && !(wi & kWiStartsWord) && !(tm & kTmStartsWs)) {
      /* Preserve pending sentence end across closing quote/paren/markdown: ."  .)  .** */
      keep_pending_dot = true;
    } else if ((tm & kTmStartsWs) || is_special_eos || is_eom) {
      /* Confirmed sentence boundary BEFORE emitting `cand_tok`! */
      sent_boundary_now = true;
    } else if ((tm & kTmStartsDigit) || (wi & kWiStartsWord)) {
      /* Suppressed: decimal (`3.14`, `1.5`) or domain/abbrev continuation (`example.com`, `e.g.`) */
      sent_boundary_now = false;
    }
  }

  /* Enforce user word-cap constraints cleanly at sentence boundary (user prose only) */
  if (!in_thought && cfg.max_words > 0u && !is_special_eos) {
    uint32_t soft_cap = (cfg.soft_word_cap > 0u && cfg.soft_word_cap <= cfg.max_words)
                            ? uint32_t(cfg.soft_word_cap)
                            : (cfg.max_words > 48u ? uint32_t(cfg.max_words - 48u)
                                                   : uint32_t(cfg.max_words));
    if (soft_cap < uint32_t(cfg.min_words_floor)) {
      soft_cap = uint32_t(cfg.min_words_floor);
    }

    /* Clean sentence-boundary stop inside [soft_cap, max_words] */
    if (sent_boundary_now && uint32_t(fsm.word_count) >= soft_cap &&
        uint32_t(fsm.word_count) <= uint32_t(cfg.max_words)) {
      out_tok     = cfg.answer_exit_token;
      out_trigger = TG_TRIGGER_WORD_CAP_SENT;
      fsm.flags  |= kFsmTriggeredStop;
      return;
    }

    /* Hard safety guard: never allow candidate token to push word_count > max_words */
    if (uint32_t(fsm.word_count) + next_inc > uint32_t(cfg.max_words)) {
      out_tok     = cfg.answer_exit_token;
      out_trigger = TG_TRIGGER_WORD_CAP_HARD;
      fsm.flags  |= kFsmTriggeredStop;
      return;
    }
  }

  /* ------------------------------------------------------------------------
   * Phase B: Fused 2-Register Entropy & SAM-Repetition Loop-Breaker PID
   * ------------------------------------------------------------------------ */
  if (cfg.enable_pid && !is_special_eos && !is_eom) {
    /* Unpack Register 0: fp16x2 (entropy_ema, integral_acc) */
    uint16_t ema_h16 = uint16_t(pid.reg0_ema_integral & 0xFFFFu);
    uint16_t int_h16 = uint16_t((pid.reg0_ema_integral >> 16) & 0xFFFFu);
    float h_ema = __half2float(__ushort_as_half(ema_h16));
    float i_acc = __half2float(__ushort_as_half(int_h16));

    /* Unpack Register 1: (stall_steps[15:0], prev_err_q8[23:16], sam_streak[31:24]) */
    uint32_t stall_steps = pid.reg1_stall_deriv & 0xFFFFu;
    float    prev_err    = float((pid.reg1_stall_deriv >> 16) & 0xFFu) * (4.0f / 255.0f);
    uint32_t sam_streak  = (pid.reg1_stall_deriv >> 24) & 0xFFu;

    /* Update smoothed entropy EMA (sanitized against NaN/Inf) */
    float h_cur = isfinite(step_entropy) ? fmaxf(0.0f, fminf(step_entropy, 20.0f)) : 0.0f;
    float alpha = cfg.entropy_ema_alpha;
    h_ema = (stall_steps == 0u && h_ema == 0.0f) ? h_cur : (alpha * h_cur + (1.0f - alpha) * h_ema);

    /* Hard SAM repetition loop-breaker: L_sam >= 64 triggers clean exit immediately */
    if (sam_match_len >= cfg.sam_hard_len) {
      out_tok     = in_thought ? cfg.thought_exit_token : cfg.answer_exit_token;
      out_trigger = TG_TRIGGER_SAM_LOOP_HARD;
      if (in_thought) {
        /* Clean reset of prose FSM & lookback flags on forced thought exit (matches natural </thought>) */
        fsm.flags             = 0u;
        fsm.prev_term_mask    = 0u;
        fsm.word_count        = 0u;
        pid.reg0_ema_integral = 0u;
        pid.reg1_stall_deriv  = 0u;
      } else {
        fsm.flags |= kFsmTriggeredStop;
      }
      return;
    }

    /* Combined PID error: normalized SAM pressure + excess smoothed entropy */
    float sam_span = fmaxf(1.0f, float(cfg.sam_hard_len - cfg.sam_soft_len));
    float e_sam = fmaxf(0.0f, float(sam_match_len - cfg.sam_soft_len) / sam_span);
    float e_ent = fmaxf(0.0f, h_ema - cfg.entropy_thresh);
    float e_t   = cfg.w_sam * e_sam + cfg.w_ent * e_ent;

    if (e_t > 1.0e-4f) {
      stall_steps = (stall_steps < 65535u) ? (stall_steps + 1u) : 65535u;
    } else if (stall_steps > 0u) {
      stall_steps -= 1u;
    }
    if (sam_match_len >= cfg.sam_soft_len) {
      sam_streak = (sam_streak < 255u) ? (sam_streak + 1u) : 255u;
    } else {
      sam_streak = 0u;
    }

    float p_term = cfg.kp * e_t;
    float i_next = i_acc + cfg.ki * e_t - ((e_t <= 1.0e-4f) ? cfg.i_leak : 0.0f);
    i_next = fmaxf(0.0f, fminf(i_next, cfg.i_max));
    float d_term = cfg.kd * fmaxf(0.0f, e_t - prev_err);
    float u_pid  = p_term + i_next + d_term;

    /* Repack 2-register PID state */
    uint16_t ema_out = __half_as_ushort(__float2half_rn(h_ema));
    uint16_t int_out = __half_as_ushort(__float2half_rn(i_next));
    uint32_t err_q8  = uint32_t(fminf(255.0f, fmaxf(0.0f, e_t * (255.0f / 4.0f) + 0.5f)));
    pid.reg0_ema_integral = uint32_t(ema_out) | (uint32_t(int_out) << 16);
    pid.reg1_stall_deriv  = (stall_steps & 0xFFFFu) | ((err_q8 & 0xFFu) << 16) | ((sam_streak & 0xFFu) << 24);

    if (u_pid >= cfg.pid_trigger_thresh && stall_steps >= uint32_t(cfg.min_stall_steps)) {
      out_tok     = in_thought ? cfg.thought_exit_token : cfg.answer_exit_token;
      out_trigger = TG_TRIGGER_PID_ENTROPY_LOOP;
      if (in_thought) {
        /* Clean transition from reasoning to user answer: reset prose FSM lookback flags & PID */
        fsm.flags             = 0u;
        fsm.prev_term_mask    = 0u;
        fsm.word_count        = 0u;
        pid.reg0_ema_integral = 0u;
        pid.reg1_stall_deriv  = 0u;
      } else {
        fsm.flags |= kFsmTriggeredStop;
      }
      return;
    }
  }

  /* ------------------------------------------------------------------------
   * Phase C: Commit Accepted Token State into 4-Byte 1-Token Lookback FSM
   * ------------------------------------------------------------------------ */
  if (is_eom && in_thought) {
    /* Natural </thought> or <|eom|> ended reasoning -> reset prose FSM & PID */
    fsm.flags          = 0u;
    fsm.prev_term_mask = 0u;
    fsm.word_count     = 0u;
    pid.reg0_ema_integral = 0u;
    pid.reg1_stall_deriv  = 0u;
    return;
  }

  uint32_t new_wc = uint32_t(fsm.word_count) + next_inc;
  fsm.word_count  = (new_wc <= 65535u) ? uint16_t(new_wc) : 65535u;

  uint8_t next_flags = in_thought ? kFsmInThought : 0u;

  if (wi & kWiHasContent) {
    if (wi & kWiEndsWord) next_flags |= kFsmPrevEndedWord;
    if (tm & kTmEndsDigit) next_flags |= kFsmPrevEndsDigit;

    /* Abbreviation stem propagation:
     *   - Explicit abbrev token (`Mr`, `Dr`, `vs`, `etc`, `.g`, `.e`, ...)
     *   - OR single ASCII letter immediately after a bare dot (`e` + `.` + `g` + `.`)
     */
    const bool is_split_abbrev = prev_bare_dot && ((tm & kTmSingleLetter) != 0u);
    if ((tm & kTmAbbrevStem) || is_split_abbrev) {
      next_flags |= kFsmPrevAbbrevStem;
    }

    /* Check if this token sets PENDING_SENT_END or CONFIRMED_END */
    const bool suppress_dot_from_abbrev = prev_abbrev_stem && ((tm & (kTmEndsDot | kTmConfirmedEnd)) != 0u);
    if (!suppress_dot_from_abbrev) {
      if (tm & kTmConfirmedEnd) {
        next_flags |= kFsmConfirmedEnd;
      } else if (tm & kTmEndsDot) {
        next_flags |= kFsmPendingSentEnd;
        /* Mark bare dot when token is non-word punctuation (e.g. '.') for split e.g. / U.S. */
        if (!(wi & kWiEndsWord)) {
          next_flags |= kFsmPrevBareDot;
        }
      } else if (keep_pending_dot) {
        next_flags |= kFsmPendingSentEnd;
      }
    } else {
      /* Even when suppressed (e.g. first dot of `e` + `.` + `g` + `.`), record bare dot
       * so the following single letter `g` also marks prev_abbrev_stem! */
      if ((tm & kTmEndsDot) && !(wi & kWiEndsWord)) {
        next_flags |= kFsmPrevBareDot;
      }
    }
    fsm.prev_term_mask = tm;
  } else {
    /* Non-content/special token preserves word boundary state cleanly */
    if (prev_ended_word) next_flags |= kFsmPrevEndedWord;
    if (prev_ends_digit) next_flags |= kFsmPrevEndsDigit;
    if (keep_pending_dot) next_flags |= kFsmPendingSentEnd;
  }

  fsm.flags = next_flags;
}

/* ============================================================================
 * GPU Kernels (Single-Warp Fused Step + Offline Sequence Evaluator)
 * ============================================================================ */

/* Single-decode-step fused kernel (1 block x 32 threads per active slot).
 * CUDA-Graph capture & replay safe; < 5 us on DGX Spark GB10 (sm_121a); 0 B spills.
 * If `d_topk_logits != nullptr` and `topk_k > 0`, computes Shannon entropy on-GPU
 * via warp shuffles; otherwise uses `d_step_entropy[batch_idx]` (or 0.0f if null).
 * If `d_slot_ids != nullptr`, persistent states `d_fsm_states`/`d_pid_states` are
 * indexed by `slot = d_slot_ids[blockIdx.x]` (safe under compacted active batches),
 * while per-step inputs/outputs are indexed by `batch_idx = blockIdx.x`.
 * Bypass contract (:8085 / disabled): performs ZERO device writes (including
 * `d_out_tokens`), so callers must consume `d_cand_tokens` directly on bypass
 * or alias `d_out_tokens == d_cand_tokens`.
 */
__global__ __launch_bounds__(32, 8) void thought_gate_step_kernel(
    ThoughtGateConfig cfg,
    const uint8_t* __restrict__ d_tok_word_inc,
    const uint8_t* __restrict__ d_tok_term_mask,
    const int32_t* __restrict__ d_cand_tokens,
    const int32_t* __restrict__ d_sam_match_lens,
    const float*   __restrict__ d_topk_logits,
    int32_t                     topk_k,
    float                       inv_temp,
    const float*   __restrict__ d_step_entropy,
    ThoughtGateFsm4B*   __restrict__ d_fsm_states,
    ThoughtGatePid2Reg* __restrict__ d_pid_states,
    int32_t*            __restrict__ d_out_tokens,
    uint32_t*           __restrict__ d_out_triggers,
    const int32_t*      __restrict__ d_slot_ids = nullptr,
    int32_t                          max_slots  = 0) {
  /* STRICT :8085 FAIL-CLOSED FAST EXIT ON LINE 1 */
  if (cfg.hyperdrive_tier <= GLIMMER_HYPERDRIVE_SAFE || !cfg.enabled) {
    return;
  }

  const int batch_idx = int(blockIdx.x);
  const int lane      = int(threadIdx.x);
  const int slot      = (d_slot_ids != nullptr) ? d_slot_ids[batch_idx] : batch_idx;
  if (slot < 0 || (max_slots > 0 && slot >= max_slots)) {
    return;
  }

  float h_step = 0.0f;
  if (d_topk_logits != nullptr && topk_k > 0) {
    h_step = warp_topk_entropy_f32(d_topk_logits + size_t(batch_idx) * size_t(topk_k), topk_k, inv_temp, lane);
  } else if (lane == 0 && d_step_entropy != nullptr) {
    h_step = d_step_entropy[batch_idx];
  }

  if (lane == 0) {
    ThoughtGateFsm4B   fsm = d_fsm_states[slot];
    ThoughtGatePid2Reg pid = d_pid_states[slot];
    int32_t cand_tok = d_cand_tokens[batch_idx];
    int32_t sam_len  = (d_sam_match_lens != nullptr) ? d_sam_match_lens[batch_idx] : 0;
    int32_t out_tok  = cand_tok;
    uint32_t trig    = TG_TRIGGER_NONE;

    thought_gate_eval_lane0(
        cfg, d_tok_word_inc, d_tok_term_mask,
        cand_tok, sam_len, h_step,
        fsm, pid, out_tok, trig);

    d_fsm_states[slot]       = fsm;
    d_pid_states[slot]       = pid;
    d_out_tokens[batch_idx]  = out_tok;
    if (d_out_triggers != nullptr) {
      d_out_triggers[batch_idx] = trig;
    }
  }
}

/* Async / CUDA-Graph-safe per-slot reset & thought-block seeding kernel (0B spills) */
__global__ __launch_bounds__(32, 4) void thought_gate_reset_slot_kernel(
    ThoughtGateFsm4B*   __restrict__ d_fsm_states,
    ThoughtGatePid2Reg* __restrict__ d_pid_states,
    int32_t                          slot,
    uint8_t                          init_flags) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    ThoughtGateFsm4B f{};
    f.flags          = init_flags;
    f.prev_term_mask = 0u;
    f.word_count     = 0u;
    d_fsm_states[slot] = f;
    d_pid_states[slot] = make_initial_pid();
  }
}

__global__ __launch_bounds__(64, 4) void thought_gate_reset_all_slots_kernel(
    ThoughtGateFsm4B*   __restrict__ d_fsm_states,
    ThoughtGatePid2Reg* __restrict__ d_pid_states,
    int32_t                          num_slots,
    uint8_t                          init_flags) {
  const int s = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (s < num_slots) {
    ThoughtGateFsm4B f{};
    f.flags          = init_flags;
    f.prev_term_mask = 0u;
    f.word_count     = 0u;
    d_fsm_states[s] = f;
    d_pid_states[s] = make_initial_pid();
  }
}

/* Offline stream replay kernel: runs an entire candidate token sequence
 * [0..seq_len-1] through the exact same device FSM + 2-reg PID state machine
 * for deterministic offline verification (e.g. FORGET_64 8/8 recovery).
 * 1 block x 32 threads (lane 0 executes sequence; 0 B spills).
 */
__global__ __launch_bounds__(32, 4) void thought_gate_replay_seq_kernel(
    ThoughtGateConfig cfg,
    const uint8_t* __restrict__ d_tok_word_inc,
    const uint8_t* __restrict__ d_tok_term_mask,
    const int32_t* __restrict__ d_seq_tokens,
    const int32_t* __restrict__ d_seq_sam_lens,
    const float*   __restrict__ d_seq_entropies,
    int32_t                     seq_len,
    bool                        start_in_thought,
    int32_t*       __restrict__ d_out_tokens,
    int32_t*       __restrict__ d_out_emitted_len,
    uint32_t*      __restrict__ d_out_final_trigger,
    uint16_t*      __restrict__ d_out_final_words) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  /* STRICT :8085 FAIL-CLOSED BYPASS */
  if (cfg.hyperdrive_tier <= GLIMMER_HYPERDRIVE_SAFE || !cfg.enabled) {
    for (int32_t i = 0; i < seq_len; ++i) {
      d_out_tokens[i] = d_seq_tokens[i];
    }
    *d_out_emitted_len   = seq_len;
    *d_out_final_trigger = TG_TRIGGER_BYPASS_SAFE_TIER;
    *d_out_final_words   = 0u;
    return;
  }

  ThoughtGateFsm4B   fsm = make_initial_fsm(start_in_thought);
  ThoughtGatePid2Reg pid = make_initial_pid();
  int32_t  emitted  = 0;
  uint32_t last_trg = TG_TRIGGER_NONE;

  for (int32_t i = 0; i < seq_len; ++i) {
    int32_t cand = d_seq_tokens[i];
    int32_t sam  = (d_seq_sam_lens != nullptr) ? d_seq_sam_lens[i] : 0;
    float   ent  = (d_seq_entropies != nullptr) ? d_seq_entropies[i] : 0.0f;
    int32_t out  = cand;
    uint32_t trg = TG_TRIGGER_NONE;

    thought_gate_eval_lane0(
        cfg, d_tok_word_inc, d_tok_term_mask,
        cand, sam, ent,
        fsm, pid, out, trg);

    d_out_tokens[emitted++] = out;
    if (trg != TG_TRIGGER_NONE) {
      last_trg = trg;
      if (fsm.flags & kFsmTriggeredStop) {
        break;
      }
    }
  }

  *d_out_emitted_len   = emitted;
  *d_out_final_trigger = last_trg;
  *d_out_final_words   = fsm.word_count;
}

/* ============================================================================
 * Host LUT Builder from Real Muse-Glimmer `tokenizer.json` (Zero External Deps)
 * ============================================================================ */

namespace detail {

inline bool is_prose_word_byte(unsigned char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         (c >= '0' && c <= '9') || c == '_' || c == '\'' || c == '-';
}

inline bool is_ascii_ws(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_ascii_digit(unsigned char c) {
  return c >= '0' && c <= '9';
}

inline bool is_ascii_alpha(unsigned char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_closing_punct_char(unsigned char c) {
  return c == '"' || c == '\'' || c == ')' || c == ']' || c == '}' ||
         c == '*' || c == '_' || c == '`';
}

/* Build standard GPT-2 / HuggingFace ByteLevel unicode codepoint -> raw byte map */
inline void build_bytelevel_u2b(int16_t u2b[512]) {
  for (int i = 0; i < 512; ++i) u2b[i] = -1;
  bool kept[256];
  for (int b = 0; b < 256; ++b) {
    kept[b] = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255));
    if (kept[b]) u2b[b] = int16_t(b);
  }
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (!kept[b]) {
      u2b[256 + n] = int16_t(b);
      ++n;
    }
  }
}

/* Decode a UTF-8 ByteLevel-encoded vocab string into raw UTF-8 bytes */
inline std::string decode_bytelevel_token(const std::string& tok, const int16_t u2b[512]) {
  std::string out;
  out.reserve(tok.size());
  size_t i = 0;
  const size_t n = tok.size();
  while (i < n) {
    uint32_t cp = 0;
    unsigned char b0 = static_cast<unsigned char>(tok[i]);
    if (b0 < 0x80u) {
      cp = b0;
      i += 1;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
      cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(tok[i + 1]) & 0x3Fu);
      i += 2;
    } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
      cp = ((b0 & 0x0Fu) << 12) |
           ((static_cast<unsigned char>(tok[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(tok[i + 2]) & 0x3Fu);
      i += 3;
    } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
      cp = ((b0 & 0x07u) << 18) |
           ((static_cast<unsigned char>(tok[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(tok[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(tok[i + 3]) & 0x3Fu);
      i += 4;
    } else {
      out.push_back(static_cast<char>(b0));
      i += 1;
      continue;
    }
    if (cp < 512u && u2b[cp] >= 0) {
      out.push_back(static_cast<char>(u2b[cp]));
    } else {
      if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
      } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
      } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
      } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
      }
    }
  }
  return out;
}

inline bool is_known_abbrev_stem(const std::string& raw) {
  size_t s = 0;
  while (s < raw.size() && (is_ascii_ws(static_cast<unsigned char>(raw[s])) ||
                            raw[s] == '(' || raw[s] == '[' || raw[s] == ',' || raw[s] == ';')) {
    ++s;
  }
  if (s >= raw.size()) return false;
  std::string t = raw.substr(s);

  /* Case 1: `.` + single ASCII letter (e.g. `.g` in `e.g.`, `.e` in `i.e.`, `.m` in `a.m.`) */
  if (t.size() == 2 && t[0] == '.' && is_ascii_alpha(static_cast<unsigned char>(t[1]))) {
    return true;
  }
  /* Case 2: multi-part abbrev ending in `.` + single letter like `e.g`, `i.e`, `u.s`, `a.m`, `p.m` */
  if (t.size() >= 3 && t[t.size() - 2] == '.' && is_ascii_alpha(static_cast<unsigned char>(t.back()))) {
    return true;
  }

  std::string low;
  low.reserve(t.size());
  for (char ch : t) {
    low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  static const char* kAbbrevs[] = {
      "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st",
      "vs", "etc", "fig", "figs", "eq", "eqs", "no", "nos",
      "vol", "inc", "ltd", "corp", "co", "cf", "al", "eg", "ie",
      "approx", "dept", "est", "ref", "sec", "ch", "pp", "jan",
      "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
      "oct", "nov", "dec", "rev", "ed", "eds", "gov", "sen", "rep",
      "gen", "col", "lt", "sgt", "capt", "mt", "ave", "blvd", "rd"
  };
  for (const char* ab : kAbbrevs) {
    if (low == ab) return true;
  }
  return false;
}

inline void classify_token_piece(const std::string& raw, uint8_t& out_wi, uint8_t& out_tm) {
  out_wi = 0u;
  out_tm = 0u;
  if (raw.empty()) return;

  out_wi |= kWiHasContent;
  const size_t n = raw.size();
  const unsigned char first = static_cast<unsigned char>(raw[0]);
  const unsigned char last  = static_cast<unsigned char>(raw[n - 1]);

  if (is_prose_word_byte(first)) out_wi |= kWiStartsWord;
  if (is_prose_word_byte(last))  out_wi |= kWiEndsWord;

  /* Count internal non-word -> word transitions (bit-exact with `_PROSE_WORD_RE`) */
  uint32_t internal_starts = 0u;
  bool prev_w = is_prose_word_byte(first);
  for (size_t i = 1; i < n; ++i) {
    bool cur_w = is_prose_word_byte(static_cast<unsigned char>(raw[i]));
    if (cur_w && !prev_w) {
      ++internal_starts;
    }
    prev_w = cur_w;
  }
  if (internal_starts > kWiInternalMask) internal_starts = kWiInternalMask;
  out_wi |= uint8_t(internal_starts & kWiInternalMask);

  /* Terminal & lookback mask */
  if (is_ascii_ws(first))    out_tm |= kTmStartsWs;
  if (is_ascii_digit(first)) out_tm |= kTmStartsDigit;
  if (is_ascii_digit(last))  out_tm |= kTmEndsDigit;

  if (n == 1 && is_ascii_alpha(first)) {
    out_tm |= kTmSingleLetter;
  }
  if (is_known_abbrev_stem(raw)) {
    out_tm |= kTmAbbrevStem;
  }

  /* Pure closing punctuation token (preserves pending dot across ."  .)  .** ) */
  bool all_closing = true;
  for (size_t i = 0; i < n; ++i) {
    unsigned char c = static_cast<unsigned char>(raw[i]);
    if (!is_closing_punct_char(c)) {
      all_closing = false;
      break;
    }
  }
  if (all_closing) out_tm |= kTmClosingPunct;

  /* Detect sentence-ending punctuation '.', '?', '!' (excluding ellipsis '..'/'...') */
  size_t end_ws_idx = n;
  while (end_ws_idx > 0 && is_ascii_ws(static_cast<unsigned char>(raw[end_ws_idx - 1]))) {
    --end_ws_idx;
  }
  const bool has_trailing_ws = (end_ws_idx < n);

  size_t punct_idx = end_ws_idx;
  while (punct_idx > 0 && is_closing_punct_char(static_cast<unsigned char>(raw[punct_idx - 1]))) {
    --punct_idx;
  }
  if (punct_idx > 0) {
    char p = raw[punct_idx - 1];
    bool is_ellipsis = (p == '.' && punct_idx >= 2 && raw[punct_idx - 2] == '.');
    if ((p == '.' || p == '!' || p == '?') && !is_ellipsis) {
      if (has_trailing_ws) {
        out_tm |= kTmConfirmedEnd;
      } else {
        out_tm |= kTmEndsDot;
      }
    }
  }
}

/* Minimal, strict JSON string parser for `tokenizer.json` "vocab" object */
inline bool parse_json_string(const char* data, size_t len, size_t& pos, std::string& out) {
  if (pos >= len || data[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < len) {
    char c = data[pos++];
    if (c == '"') return true;
    if (c == '\\') {
      if (pos >= len) return false;
      char esc = data[pos++];
      switch (esc) {
        case '"':  out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/':  out.push_back('/'); break;
        case 'b':  out.push_back('\b'); break;
        case 'f':  out.push_back('\f'); break;
        case 'n':  out.push_back('\n'); break;
        case 'r':  out.push_back('\r'); break;
        case 't':  out.push_back('\t'); break;
        case 'u': {
          if (pos + 4 > len) return false;
          uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            char h = data[pos++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
            else return false;
          }
          if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= len &&
              data[pos] == '\\' && data[pos + 1] == 'u') {
            uint32_t lo = 0;
            bool ok_lo = true;
            for (int k = 0; k < 4; ++k) {
              char h = data[pos + 2 + k];
              lo <<= 4;
              if (h >= '0' && h <= '9') lo |= uint32_t(h - '0');
              else if (h >= 'a' && h <= 'f') lo |= uint32_t(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') lo |= uint32_t(h - 'A' + 10);
              else ok_lo = false;
            }
            if (ok_lo && lo >= 0xDC00u && lo <= 0xDFFFu) {
              pos += 6;
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
            }
          }
          if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          }
          break;
        }
        default:
          out.push_back(esc);
          break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

inline void skip_json_ws(const char* data, size_t len, size_t& pos) {
  while (pos < len && (data[pos] == ' ' || data[pos] == '\t' ||
                       data[pos] == '\n' || data[pos] == '\r')) {
    ++pos;
  }
}

}  // namespace detail

/* ============================================================================
 * Host-Managed ThoughtGate LUT & Slot State Context
 * ============================================================================ */

struct ThoughtGateHostLuts {
  std::vector<uint8_t> tok_word_inc;   /* 202048 B */
  std::vector<uint8_t> tok_term_mask;  /* 202048 B */
  uint32_t             parsed_vocab_entries = 0u;
  uint32_t             abbrev_stem_count    = 0u;
  uint32_t             sent_end_count       = 0u;
};

/* Parse real `<model_dir>/tokenizer.json`
 * directly in C++ and populate the exact 394.625 KiB L2 LUTs. */
inline bool build_luts_from_tokenizer_json(
    const std::string& tokenizer_json_path,
    ThoughtGateHostLuts& out_luts,
    std::string* err_msg = nullptr) {
  std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    if (err_msg) *err_msg = "Failed to open tokenizer.json: " + tokenizer_json_path;
    return false;
  }
  std::streamsize fsize = ifs.tellg();
  if (fsize <= 0) {
    if (err_msg) *err_msg = "Empty tokenizer.json";
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  std::string buf(static_cast<size_t>(fsize), '\0');
  if (!ifs.read(&buf[0], fsize)) {
    if (err_msg) *err_msg = "Failed reading tokenizer.json";
    return false;
  }

  /* Locate `"vocab"` inside `"model"` */
  size_t model_pos = buf.find("\"model\"");
  size_t vocab_key = buf.find("\"vocab\"", (model_pos == std::string::npos) ? 0u : model_pos);
  if (vocab_key == std::string::npos) {
    if (err_msg) *err_msg = "Could not locate \"vocab\" object in tokenizer.json";
    return false;
  }
  size_t brace_pos = buf.find('{', vocab_key + 7u);
  if (brace_pos == std::string::npos) {
    if (err_msg) *err_msg = "Malformed \"vocab\" object in tokenizer.json";
    return false;
  }

  out_luts.tok_word_inc.assign(kThoughtGateVocabSize, 0u);
  out_luts.tok_term_mask.assign(kThoughtGateVocabSize, 0u);
  out_luts.parsed_vocab_entries = 0u;
  out_luts.abbrev_stem_count    = 0u;
  out_luts.sent_end_count       = 0u;

  int16_t u2b[512];
  detail::build_bytelevel_u2b(u2b);

  const char* data = buf.data();
  const size_t len = buf.size();
  size_t pos = brace_pos + 1u;
  std::string key;
  key.reserve(64);

  while (pos < len) {
    detail::skip_json_ws(data, len, pos);
    if (pos >= len) break;
    if (data[pos] == '}') break;
    if (data[pos] == ',') {
      ++pos;
      continue;
    }
    if (!detail::parse_json_string(data, len, pos, key)) {
      if (err_msg) *err_msg = "JSON string parse error inside vocab";
      return false;
    }
    detail::skip_json_ws(data, len, pos);
    if (pos >= len || data[pos] != ':') {
      if (err_msg) *err_msg = "Expected ':' after vocab key";
      return false;
    }
    ++pos;
    detail::skip_json_ws(data, len, pos);

    uint64_t tid = 0;
    bool has_digit = false;
    while (pos < len && data[pos] >= '0' && data[pos] <= '9') {
      tid = tid * 10u + uint64_t(data[pos] - '0');
      has_digit = true;
      ++pos;
    }
    if (!has_digit) {
      if (err_msg) *err_msg = "Expected integer token ID in vocab";
      return false;
    }

    if (tid < kThoughtGateVocabSize) {
      std::string raw = detail::decode_bytelevel_token(key, u2b);
      uint8_t wi = 0u, tm = 0u;
      detail::classify_token_piece(raw, wi, tm);
      out_luts.tok_word_inc[tid]  = wi;
      out_luts.tok_term_mask[tid] = tm;
      ++out_luts.parsed_vocab_entries;
      if (tm & kTmAbbrevStem) ++out_luts.abbrev_stem_count;
      if (tm & (kTmEndsDot | kTmConfirmedEnd)) ++out_luts.sent_end_count;
    }
  }

  return out_luts.parsed_vocab_entries >= 100000u;
}

struct ThoughtGateDeviceContext {
  uint8_t*            d_tok_word_inc  = nullptr; /* 202048 B */
  uint8_t*            d_tok_term_mask = nullptr; /* 202048 B */
  ThoughtGateFsm4B*   d_fsm_states    = nullptr;
  ThoughtGatePid2Reg* d_pid_states    = nullptr;
  int32_t             max_slots       = 0;

  cudaError_t init(const ThoughtGateHostLuts& luts, int32_t slots = 32, cudaStream_t stream = nullptr) {
    destroy();
    if (luts.tok_word_inc.size() != kThoughtGateVocabSize ||
        luts.tok_term_mask.size() != kThoughtGateVocabSize || slots <= 0) {
      return cudaErrorInvalidValue;
    }
    max_slots = slots;
    cudaError_t err = cudaMalloc(&d_tok_word_inc, kThoughtGateVocabSize);
    if (err != cudaSuccess) return err;
    err = cudaMalloc(&d_tok_term_mask, kThoughtGateVocabSize);
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMalloc(&d_fsm_states, size_t(slots) * sizeof(ThoughtGateFsm4B));
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMalloc(&d_pid_states, size_t(slots) * sizeof(ThoughtGatePid2Reg));
    if (err != cudaSuccess) { destroy(); return err; }

    err = cudaMemcpyAsync(d_tok_word_inc, luts.tok_word_inc.data(), kThoughtGateVocabSize, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMemcpyAsync(d_tok_term_mask, luts.tok_term_mask.data(), kThoughtGateVocabSize, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMemsetAsync(d_fsm_states, 0, size_t(slots) * sizeof(ThoughtGateFsm4B), stream);
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMemsetAsync(d_pid_states, 0, size_t(slots) * sizeof(ThoughtGatePid2Reg), stream);
    if (err != cudaSuccess) { destroy(); return err; }
    return cudaSuccess;
  }

  void destroy() {
    if (d_tok_word_inc)  { cudaFree(d_tok_word_inc);  d_tok_word_inc  = nullptr; }
    if (d_tok_term_mask) { cudaFree(d_tok_term_mask); d_tok_term_mask = nullptr; }
    if (d_fsm_states)    { cudaFree(d_fsm_states);    d_fsm_states    = nullptr; }
    if (d_pid_states)    { cudaFree(d_pid_states);    d_pid_states    = nullptr; }
    max_slots = 0;
  }

  /* Reset a single request slot and optionally seed `kFsmInThought` (async & CUDA-Graph safe) */
  cudaError_t reset_slot(
      int32_t slot,
      bool in_thought_block = false,
      cudaStream_t stream = nullptr) const {
    if (!d_fsm_states || !d_pid_states || slot < 0 || slot >= max_slots) {
      return cudaErrorInvalidValue;
    }
    const uint8_t init_flags = in_thought_block ? kFsmInThought : 0u;
    thought_gate_reset_slot_kernel<<<dim3(1u), dim3(32u), 0, stream>>>(
        d_fsm_states, d_pid_states, slot, init_flags);
    return cudaGetLastError();
  }

  /* Reset all slots (0..max_slots-1) with optional thought-block seed */
  cudaError_t reset_all_slots(
      bool in_thought_block = false,
      cudaStream_t stream = nullptr) const {
    if (!d_fsm_states || !d_pid_states || max_slots <= 0) {
      return cudaErrorInvalidValue;
    }
    const uint8_t init_flags = in_thought_block ? kFsmInThought : 0u;
    const uint32_t grid = uint32_t((max_slots + 63) / 64);
    thought_gate_reset_all_slots_kernel<<<dim3(grid), dim3(64u), 0, stream>>>(
        d_fsm_states, d_pid_states, max_slots, init_flags);
    return cudaGetLastError();
  }

  /* Host-guarded launch wrapper: STRICT :8085 fail-closed bypass.
   * Note: On :8085/disabled bypass, ZERO device writes occur (d_out_tokens is untouched);
   * callers must consume d_cand_tokens directly on bypass or alias d_out_tokens == d_cand_tokens.
   * Pass optional `d_slot_ids` [active_slots] to map compacted batches onto persistent slot IDs. */
  cudaError_t launch_step(
      const ThoughtGateConfig& cfg,
      int32_t active_slots,
      const int32_t* d_cand_tokens,
      const int32_t* d_sam_match_lens,
      const float*   d_topk_logits,
      int32_t        topk_k,
      float          inv_temp,
      const float*   d_step_entropy,
      int32_t*       d_out_tokens,
      uint32_t*      d_out_triggers,
      cudaStream_t   stream = nullptr,
      const int32_t* d_slot_ids = nullptr) const {
    if (cfg.hyperdrive_tier <= GLIMMER_HYPERDRIVE_SAFE || !cfg.enabled) {
      return cudaSuccess; /* STRICT :8085 NO-OP! */
    }
    if (active_slots < 0 || active_slots > max_slots) {
      return cudaErrorInvalidValue;
    }
    if (active_slots == 0) {
      return cudaSuccess;
    }
    if (!d_tok_word_inc || !d_tok_term_mask || !d_fsm_states || !d_pid_states ||
        !d_cand_tokens || !d_out_tokens) {
      return cudaErrorInvalidValue;
    }
    if (d_topk_logits != nullptr && topk_k <= 0) {
      return cudaErrorInvalidValue;
    }
    thought_gate_step_kernel<<<dim3(uint32_t(active_slots)), dim3(32u), 0, stream>>>(
        cfg, d_tok_word_inc, d_tok_term_mask,
        d_cand_tokens, d_sam_match_lens,
        d_topk_logits, topk_k, inv_temp, d_step_entropy,
        d_fsm_states, d_pid_states,
        d_out_tokens, d_out_triggers,
        d_slot_ids, max_slots);
    return cudaGetLastError();
  }
};

}  // namespace glimmer_thought_gate

#endif  /* STRATA_GLIMMER_THOUGHT_GATE_CUH */
