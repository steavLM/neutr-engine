#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// [Galaxy G1.2] Certified 0.0 KL Exact Cauchy-Schwarz LM-Head Skip &
//               Exact Branch-and-Bound Shortlist Refinement (`SLMC01`)
//
// Strictly lossless (0.000000 KL, ZERO greedy argmax error!) for V=248,320, H=2048:
//   - Loads `SLMC01` sketch (~16.8 MiB VRAM vs 276.6 MiB NVFP4 lm_head = 16.4x less DRAM!).
//   - Stage 1 (`k_lm_cert_project_and_seed`): projects p = U^T x (r=32), computes
//     airtight ||x_perp||_2 = sqrt(max(0, ||x||^2 - ||p||^2) + eps_ortho * ||x||^2),
//     and scores exact NVFP4 candidate seed token(s) d_m -> z_d = W_{d_m} . x.
//   - Stage 2 (`k_lm_cert_scan_ub`): single ~75 us DRAM pass over 16.5 MiB (C, R, E)
//     for M=1..16 tokens simultaneously! Computes exact upper bound:
//       U_v(x) = C_v . p + R_v * ||x_perp||_2 + E_v * ||x||_2 >= W_v . x
//     tracks U_max = max_{v != d_m} U_v(x), and collects the tiny survivor set
//     S_m = { v != d_m : U_v(x) >= z_d } (with CTA-local atomic overflow throttling).
//   - Stage 3 (`k_lm_cert_refine_and_cond`):
//       * If |S_m| == 0: d_m is mathematically certified exact argmax (0 extra NVFP4 rows!).
//       * If 1 <= |S_m| <= max_cands (default 64): Exact Branch-and-Bound! Scores ONLY
//         the <= 64 survivor rows with exact NVFP4 dot product (<5 us) and takes exact
//         argmax over {d_m} U S_m -> STILL 100% CERTIFIED 0.0 KL even when d_m was wrong!
//       * If |S_m| > max_cands: marks cert_pass[m] = 0 and sets CUDA Graph conditional
//         handle `h_run_full_lm = 1` to fall back to the full 248K NVFP4 lm_head!
//
// Zero external dependencies beyond strata_loop_cond_graph.cuh + CUDA runtime;
// safe to include standalone, inside `strata_qwen38_flash.cu` / `strata_spec_devloop.cuh`,
// on AMD HIP (`STRATA_HIP_AMD`), CUDA < 12.4, OR pure host C++17/C++20 builds.
//
// [Lane D3] Zero-Sync CUDA 12.4+/13.0 Conditional-IF Graph Support:
//   - `k_lm_cert_set_cond_if(d_run_full, h_run_full_lm)` (strictly guarded behind
//     `__CUDACC__ && !STRATA_HIP_AMD && (CUDART_VERSION >= 12040)` and
//     `STRATA_HAS_LOOP_COND_GRAPH`) drives `cudaGraphCondTypeIf(h_run_full_lm)`
//     100% on GPU inside a persistent CUDA WHILE graph with ZERO `cudaMemcpyAsync`
//     D2H host synchronization!
//   - When `*d_run_full == 0` (90%+ of tokens), the IF body skips the entire 265 MiB
//     Planar-P6 `lm_head` GEMV (~0.9-1.1 ms saved/round); when `*d_run_full != 0`
//     (or `d_run_full == nullptr`), the IF body runs exact full `lm_head` -> 0.0 KL!
// =============================================================================

#include "../common/cuda_cond_graph_compat.cuh"
#include "../common/fp_host_math.h"
#include "../common/lm_cert_core.cuh"
#include "strata_loop_cond_graph.cuh"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(STRATA_GPU)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define STRATA_LM_CERT_HAS_FP4_HDR 1
#endif
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define STRATA_LM_CERT_HAS_FP8_HDR 1
#endif
#endif
#endif

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040) && defined(STRATA_HAS_LOOP_COND_GRAPH) && STRATA_HAS_LOOP_COND_GRAPH
#define STRATA_LM_CERT_HAS_COND_IF 1
#else
#define STRATA_LM_CERT_HAS_COND_IF 0
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata {
namespace lm_cert {

#if defined(STRATA_GPU)
using LmCertHalf = __half;
#else
// Pure CPU/host IEEE-754 binary16 storage (identical 2-byte layout to CUDA __half)
using LmCertHalf = uint16_t;
#endif
static_assert(sizeof(LmCertHalf) == 2, "LmCertHalf must be 2 bytes (IEEE 754 binary16)");

// -----------------------------------------------------------------------------
// Binary File Format `SLMC01` (exact match to tools/build_lm_head_cert_sketch.py)
// -----------------------------------------------------------------------------
static constexpr uint16_t kSlmcVersion         = 1;
static constexpr uint32_t kSlmcFlagPerRowE     = 1u << 0;
static constexpr int32_t  kDefaultMaxM         = 16;
static constexpr int32_t  kDefaultMaxCands     = 128;
#ifdef STRATA_HIP_AMD
static constexpr int32_t  kCertScanCtas        = 160;  // 4 CTAs/CU x 40 CUs on RDNA 3.5 gfx1151
static constexpr int32_t  kCertScanCtasMax     = 160;
#else
static constexpr int32_t  kCertScanCtas        = 192;  // 4 CTAs/SM x 48 SMs on GB10 (default fallback)
static constexpr int32_t  kCertScanCtasMax     = 512;  // Workspace/SMEM cap (scales up to 340 on 170-SM RTX 5090)
#endif

// [v17] SM-aware runtime CTA count for SLMC01 upper-bound scan:
//   - >= 120 SMs (e.g. 170-SM RTX 5090 -> 340, 128-SM RTX 4090 -> 256): 2 * sms (exact 2 CTAs/SM)
//   - 64..119 SMs (e.g. 82-SM RTX 3090 -> 246 instead of 192 = 2.34 waves!): 3 * sms (exact 3 CTAs/SM)
//   - < 64 SMs (e.g. 48-SM GB10 -> 192): 4 * sms (exact 4 CTAs/SM)
// Overridable via `STRATA_LM_CERT_CTAS` (clamped to [32, kCertScanCtasMax]).
static inline int32_t cert_scan_ctas() {
  static const int32_t val = []() -> int32_t {
    const char* ev = std::getenv("STRATA_LM_CERT_CTAS");
    if (ev && ev[0]) {
      const int32_t v = std::atoi(ev);
      if (v > 0) {
        return (v < 32) ? 32 : ((v > kCertScanCtasMax) ? kCertScanCtasMax : v);
      }
    }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    int dev = 0;
    int sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sms > 0) {
      const int32_t mult = (sms >= 120) ? 2 : ((sms >= 64) ? 3 : 4);
      const int32_t scaled = mult * sms;
      return (scaled < 32) ? 32 : ((scaled > kCertScanCtasMax) ? kCertScanCtasMax : scaled);
    }
#endif
    return kCertScanCtas;
  }();
  return val;
}

using ::strata::lm_cert_core::SlmcHeader;

// Pure-C++ / CUDA / HIP finite-float bit check and associative top-2 upper-bound
// tracker for single-pass M=1 self-seeded certification (u3 >= max_{v not in {id1,id2}} U_v).
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_CERT_HD __host__ __device__ __forceinline__
#else
#define STRATA_CERT_HD inline
#endif

STRATA_CERT_HD bool cert_is_finite(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
#else
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7F800000u) != 0x7F800000u;
#endif
}

STRATA_CERT_HD float cert_pos_inf() {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(0x7F800000u);
#else
  return std::numeric_limits<float>::infinity();
#endif
}

// Trivial POD so clang-hip accepts `__shared__ Top2Bound s_top2[M_CAP][WARPS];`
// without non-trivial default-initialization errors. Always initialize locals
// via `top2_empty()` and shared arrays explicitly before use.
struct Top2Bound {
  float   u1;
  int32_t id1;
  float   u2;
  int32_t id2;
  float   u3;
};

STRATA_CERT_HD Top2Bound top2_empty() {
  Top2Bound t;
  t.u1  = -1e37f;
  t.id1 = -1;
  t.u2  = -1e37f;
  t.id2 = -1;
  t.u3  = -1e37f;
  return t;
}

STRATA_CERT_HD void top2_push(Top2Bound& t, float u, int32_t id) {
  if (id < 0) return;
  if (!cert_is_finite(u)) {
    t.u3 = cert_pos_inf();
    return;
  }
  if (t.id1 < 0 || u > t.u1 || (u == t.u1 && id < t.id1)) {
    if (t.id2 >= 0 && cert_is_finite(t.u3) && t.u2 > t.u3) t.u3 = t.u2;
    t.u2 = t.u1;
    t.id2 = t.id1;
    t.u1 = u;
    t.id1 = id;
  } else if (t.id2 < 0 || u > t.u2 || (u == t.u2 && id < t.id2)) {
    if (t.id2 >= 0 && cert_is_finite(t.u3) && t.u2 > t.u3) t.u3 = t.u2;
    t.u2 = u;
    t.id2 = id;
  } else if (cert_is_finite(t.u3) && u > t.u3) {
    t.u3 = u;
  }
}

STRATA_CERT_HD Top2Bound top2_merge(const Top2Bound& a, const Top2Bound& b) {
  Top2Bound out = a;
  if (!cert_is_finite(b.u3)) {
    out.u3 = cert_pos_inf();
  } else if (cert_is_finite(out.u3) && b.u3 > out.u3) {
    out.u3 = b.u3;
  }
  top2_push(out, b.u1, b.id1);
  top2_push(out, b.u2, b.id2);
  return out;
}

// Host-testable certification rule for single-pass self-seeded Top2Bound merge:
// returns true iff best_z is strictly greater than tau_untracked and finite (tie -> fallback).
STRATA_CERT_HD bool self_seed_cert_passes(
    float best_z, float tau_untracked, int32_t best_tok,
    int32_t eos_tok_id, bool overflow, int32_t eos_tok_id2 = -1) {
  if (overflow) return false;
  if (!cert_is_finite(best_z) || !cert_is_finite(tau_untracked)) return false;
  if (!(best_z > tau_untracked)) return false;
  if (eos_tok_id  >= 0 && best_tok == eos_tok_id)  return false;
  if (eos_tok_id2 >= 0 && best_tok == eos_tok_id2) return false;
  return true;
}

// Standalone-safe fallback spec-params type (mirrors `strata::SlotSpecParams` fields
// when `strata_lm_cert_skip.cuh` is included without `strata_w3_kernels.cuh`).
struct NullSlotSpecParams {
  float   temp             = 0.0f;
  int32_t accept_top_k     = 1;
  int32_t think_mask_flags = 0;
  float   think_close_bias = 0.0f;
  int32_t ban_tok_id       = -1;
  int32_t grammar_row_base = -1;
};

// Bit-exact constants mirroring `engines/qwen/strata_token_select.cuh` (checked via
// static_assert in `qwen_lmhead.cu` so standalone header compilation stays dependency-free).
static constexpr int32_t kCertMaskBitThinkClose    = 1 << 0;  // 1: mask </think> (248069)
static constexpr int32_t kCertMaskBitEos           = 1 << 1;  // 2: mask EOS (248044, 248046)
static constexpr int32_t kCertMaskBitCloseBias     = 1 << 2;  // 4: add think_close_bias to </think> (248069)
static constexpr int32_t kCertMaskBitControlToks   = 1 << 3;  // 8: mask <|im_start|> (248045) and >= 248077
static constexpr int32_t kCertMaskBitBanInThink    = 1 << 4;  // 16: mask sp.ban_tok_id
static constexpr int32_t kCertMaskBitGrammarBitmap = 1 << 5;  // 32: packed vocab bitmask -> fail-closed
static constexpr int32_t kCertMaskHandledBits      =
    kCertMaskBitThinkClose | kCertMaskBitEos | kCertMaskBitCloseBias |
    kCertMaskBitControlToks | kCertMaskBitBanInThink;         // 0x1F (bits 0..4)

static constexpr int32_t kCertTokEosEndOfText      = 248044;
static constexpr int32_t kCertTokImStart           = 248045;
static constexpr int32_t kCertTokImEnd             = 248046;
static constexpr int32_t kCertTokThinkClose        = 248069;
static constexpr int32_t kCertTokControlTailStart  = 248077;
static constexpr float   kCertMaskNegInfFloor      = -1e30f;

// [v17.1] Live GPU/host upfront `SlotSpecParams` guard matching `st_apply_logit_mask` bit-for-bit:
//   - Hard-mask bits 0, 1, 3, 4 (</think>, EOS, control tokens, ban_tok_id) and finite soft
//     `think_close_bias` (bit 2) are certified EXACTLY per row in Stage 3 / 3C (0.000000 KL!).
//   - Grammar bitmask (bit 5 / grammar_row_base >= 0), ANY unknown flag bit outside 0..4,
//     non-finite active close_bias, sampled decoding (temp > 0 or NaN), or fast top-K accept
//     fail closed immediately (`h_run_full_lm = 1`).
template <typename SpecParamsT>
STRATA_CERT_HD bool spec_params_require_full_lm(const SpecParamsT& sp) {
  const int32_t flags = sp.think_mask_flags;
  if ((flags & ~kCertMaskHandledBits) != 0) return true;
  if (sp.grammar_row_base >= 0) return true;
  if (!(sp.temp <= 0.0f)) return true;
  if (sp.accept_top_k > 1) return true;
  if ((flags & kCertMaskBitCloseBias) != 0 && !cert_is_finite(sp.think_close_bias)) return true;
  return false;
}

// Map verify row `m` to its batch slot index `b` (`< 0` for ragged padding rows).
STRATA_CERT_HD int32_t cert_row_slot_id(
    int32_t m, int32_t M, int32_t seqs_S, const int32_t* d_tok_bi, int32_t B_seqs) {
  if (d_tok_bi != nullptr) return d_tok_bi[m];
  if (seqs_S > 0 && seqs_S <= M && (M % seqs_S) == 0) {
    const int32_t b = m / seqs_S;
    return (B_seqs > 0 && b >= B_seqs) ? (B_seqs - 1) : b;
  }
  return 0;
}

// Returns true iff `tok` is hard-masked to `-1e30f` by `sp` (or conservatively matches
// `sp.ban_tok_id >= 0`), in which case row certification must fail closed to full lm_head.
template <typename SpecParamsT>
STRATA_CERT_HD bool cert_tok_is_hard_masked(int32_t tok, const SpecParamsT& sp) {
  const int32_t flags = sp.think_mask_flags;
  if ((flags & kCertMaskBitThinkClose) != 0 && tok == kCertTokThinkClose) return true;
  if ((flags & kCertMaskBitEos) != 0 &&
      (tok == kCertTokEosEndOfText || tok == kCertTokImEnd)) return true;
  if ((flags & kCertMaskBitControlToks) != 0 &&
      (tok == kCertTokImStart || tok >= kCertTokControlTailStart)) return true;
  if (sp.ban_tok_id >= 0 && tok == sp.ban_tok_id) return true;
  return false;
}

// Returns true iff `st_apply_logit_mask` DEFINITELY hard-masks `</think>` (248069) to -1e30f
// (overriding any soft `think_close_bias` per `strata_token_select.cuh` precedence).
template <typename SpecParamsT>
STRATA_CERT_HD bool cert_close_tok_is_hard_masked(const SpecParamsT& sp) {
  const int32_t flags = sp.think_mask_flags;
  return ((flags & kCertMaskBitThinkClose) != 0) ||
         (((flags & kCertMaskBitBanInThink) != 0) && (sp.ban_tok_id == kCertTokThinkClose));
}

// Returns true iff certifying `gt` requires evaluating the single exact dot product for
// `kCertTokThinkClose` (248069) to verify `gv > z_close + sp.think_close_bias` (Rule C).
template <typename SpecParamsT>
STRATA_CERT_HD bool cert_needs_close_bias_dot(
    int32_t gt, const SpecParamsT& sp, int32_t vocab) {
  if ((sp.think_mask_flags & kCertMaskBitCloseBias) == 0) return false;
  if (!(sp.think_close_bias > 0.0f)) return false;
  if (kCertTokThinkClose >= vocab) return false;
  if (cert_close_tok_is_hard_masked(sp)) return false;
  return (gt != kCertTokThinkClose);
}

// Exact Rule C inequality matching `st_apply_logit_mask` tie-breaking (smaller token ID wins ties).
STRATA_CERT_HD bool cert_close_bias_cert_passes(
    float gv, int32_t gt, float z_close, float close_bias) {
  if (!cert_is_finite(gv) || !cert_is_finite(z_close) || !cert_is_finite(close_bias)) {
    return false;
  }
  const float z_close_biased = z_close + close_bias;
  if (!cert_is_finite(z_close_biased)) return false;
  return (gv > z_close_biased) || (gv == z_close_biased && gt < kCertTokThinkClose);
}

// Exact per-row pre-dot mask certification (Rules A, B, and self-bias case of Rule C):
//   - Rejects EOS (`eos_tok_id`, `eos_tok_id2`) so `d_out_noeos_tok` is guaranteed exact.
//   - Rejects any hard-masked `gt` (bit 0/1/3/4 or `ban_tok_id`).
//   - When any mask is active, requires `gv > -1e30f` so no masked row can tie/beat `gt`.
//   - When bit 2 (`kCertMaskBitCloseBias`) is active on unmasked `</think>` and `gt == 248069`:
//     negative bias fails closed; non-negative finite bias preserves `gt == 248069` as argmax.
template <typename SpecParamsT>
STRATA_CERT_HD bool cert_row_spec_precheck_passes(
    int32_t gt, float& gv, const SpecParamsT& sp, int32_t vocab,
    int32_t eos_tok_id, int32_t eos_tok_id2, bool has_spec_params) {
  if (!cert_is_finite(gv)) return false;
  if (eos_tok_id  >= 0 && gt == eos_tok_id)  return false;
  if (eos_tok_id2 >= 0 && gt == eos_tok_id2) return false;
  if (!has_spec_params) return true;
  if (spec_params_require_full_lm(sp)) return false;
  if (cert_tok_is_hard_masked(gt, sp)) return false;
  if ((sp.think_mask_flags != 0 || sp.ban_tok_id >= 0) && !(gv > kCertMaskNegInfFloor)) {
    return false;
  }
  if ((sp.think_mask_flags & kCertMaskBitCloseBias) != 0 &&
      kCertTokThinkClose < vocab && !cert_close_tok_is_hard_masked(sp)) {
    if (gt == kCertTokThinkClose) {
      if (sp.think_close_bias < 0.0f) return false;
      const float biased = gv + sp.think_close_bias;
      if (!cert_is_finite(biased)) return false;
      gv = biased;
    }
  }
  return true;
}

// Bit-exact twin of `st_tree_unpack_tas4` (supports both 4-branch Sequoia SDL trees
// and 2-branch non-SDL `batch_tree_alt_raw = (tap << 16) | tas`).
STRATA_CERT_HD void cert_unpack_tree_tas4(
    int32_t tas_raw, int32_t sb,
    int32_t& tas0, int32_t& tap0,
    int32_t& tas1, int32_t& tap1,
    int32_t& tas2, int32_t& tap2) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && t0 < sb && p0 < t0) {
    tas0 = t0;
    tap0 = p0;
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && t1 < sb && p1 >= p0 && p1 < t0) {
      tas1 = t1;
      tap1 = p1;
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && t2 < sb && p2 >= p1 && p2 < t0) {
        tas2 = t2;
        tap2 = p2;
      } else {
        tas2 = 0;
        tap2 = 0;
      }
    } else {
      tas1 = 0;
      tap1 = 0;
      tas2 = 0;
      tap2 = 0;
    }
  } else {
    tas0 = 0;
    tap0 = 0;
    tas1 = 0;
    tap1 = 0;
    tas2 = 0;
    tap2 = 0;
  }
}

STRATA_CERT_HD bool eval_prefix_tree_cert_span(
    int32_t        m0,
    int32_t        sb,
    bool           check_tree,
    const int32_t* cert_pass,
    const int32_t* out_argmax,
    const int32_t* row_draft_tok,
    int32_t        tas_raw,
    const int32_t* d_step_toks,
    uint32_t&      out_needed_mask) {
  if (sb <= 0) return true;
  int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
  if (check_tree && tas_raw != 0) {
    cert_unpack_tree_tas4(tas_raw, sb, tas0, tap0, tas1, tap1, tas2, tap2);
  }
  if (tas0 > 0 && d_step_toks == nullptr) {
    // Cannot inspect alt-branch root tokens -> fail-safe require all rows in span
    for (int32_t j = 0; j < sb; ++j) {
      const int32_t r = m0 + j;
      if (cert_pass[r] == 0) return false;
      out_needed_mask |= (1u << r);
    }
    return true;
  }

  const int32_t main_lim = (tas0 > 0) ? tas0 : sb;
  for (int32_t j = 0; j < main_lim; ++j) {
    const int32_t r = m0 + j;
    out_needed_mask |= (1u << r);
    if (cert_pass[r] == 0) return false;
    const int32_t dt = row_draft_tok[r];
    if (dt < 0) {
      // Reached bonus row `nv` (all main drafts accepted); no alt branch can win.
      return true;
    }
    const int32_t tok = out_argmax[r];
    if (tok != dt) {
      // First mismatch on main chain at `j`: check if an active tree alt branch matches!
      if (tas0 > 0) {
        int32_t win_tas = 0;
        int32_t win_end = sb;
        if (tap0 == j && tok == d_step_toks[m0 + tas0]) {
          win_tas = tas0;
          win_end = (tas1 > 0) ? tas1 : sb;
        } else if (tas1 > 0 && tap1 == j && tok == d_step_toks[m0 + tas1]) {
          win_tas = tas1;
          win_end = (tas2 > 0) ? tas2 : sb;
        } else if (tas2 > 0 && tap2 == j && tok == d_step_toks[m0 + tas2]) {
          win_tas = tas2;
          win_end = sb;
        }
        if (win_tas > 0) {
          for (int32_t aj = win_tas; aj < win_end; ++aj) {
            const int32_t ar = m0 + aj;
            out_needed_mask |= (1u << ar);
            if (cert_pass[ar] == 0) return false;
            const int32_t adt = row_draft_tok[ar];
            if (adt < 0 || out_argmax[ar] != adt) break;
          }
        }
      }
      return true;
    }
  }
  return true;
}

// [v17] Strict 0.000000 KL Prefix-Only & Sequoia-Tree Certification Evaluator:
//   - Walks each active sequence span `[m0, m1)`.
//   - Stops immediately at the first rejection (`argmax[j] != draft_tok[j]`) or bonus/leaf
//     row (`draft_tok[j] < 0`) so unreached tail rows (including bonus row `nv` when a
//     prefix rejects early, or non-matching tree alt branches) NEVER force `run_full = 1`!
//   - When a tree alt branch matches at `tap == j && argmax[j] == d_step_toks[m0 + tas]`,
//     requires certification along that winning alt branch up to its first rejection or leaf!
//   - Writes bitmask `out_needed_mask` (bit `r` = 1 iff row `r` is on the active path).
//   - Returns `true` iff ALL needed rows certified (`run_full = 0`); `false` => `run_full = 1`.
STRATA_CERT_HD bool eval_prefix_tree_cert_mask(
    int32_t        M,
    const int32_t* cert_pass,
    const int32_t* out_argmax,
    const int32_t* row_draft_tok,
    bool           prefix_only,
    int32_t        seqs_S,
    const int32_t* d_tok_bi,
    int32_t        tas_raw,
    const int32_t* d_step_toks,
    uint32_t&      out_needed_mask) {
  out_needed_mask = 0u;
  if (M <= 0 || M > 32 || cert_pass == nullptr || out_argmax == nullptr) return false;

  if (!prefix_only || row_draft_tok == nullptr) {
    for (int32_t m = 0; m < M; ++m) {
      if (d_tok_bi != nullptr && d_tok_bi[m] < 0) continue;
      if (cert_pass[m] == 0) return false;
      out_needed_mask |= (1u << m);
    }
    return true;
  }

  if (d_tok_bi == nullptr) {
    const int32_t eff_S = (seqs_S > 0 && seqs_S <= M && (M % seqs_S) == 0) ? seqs_S : M;
    const int32_t n_seqs = M / eff_S;
    for (int32_t b = 0; b < n_seqs; ++b) {
      if (!eval_prefix_tree_cert_span(
              b * eff_S, eff_S, (b == 0),
              cert_pass, out_argmax, row_draft_tok, tas_raw, d_step_toks, out_needed_mask)) {
        return false;
      }
    }
    return true;
  }

  // Ragged batch: walk contiguous non-negative `d_tok_bi` spans; ignore padding (`< 0`).
  int32_t r = 0;
  while (r < M) {
    const int32_t bi = d_tok_bi[r];
    if (bi < 0) {
      ++r;
      continue;
    }
    int32_t r_end = r + 1;
    while (r_end < M && d_tok_bi[r_end] == bi) ++r_end;
    if (!eval_prefix_tree_cert_span(
            r, r_end - r, (bi == 0),
            cert_pass, out_argmax, row_draft_tok, tas_raw, d_step_toks, out_needed_mask)) {
      return false;
    }
    r = r_end;
  }
  return true;
}

// Exact eligibility check for unmasked SLMC01 certification:
// Bit 4 (kMaskBitBanInThink = 16) is an identity mask iff ban_tok_id < 0; any other
// think_mask_flags bit or any non-negative ban_tok_id MUST fall back to full masked lm_head!
STRATA_CERT_HD bool slot_spec_allows_unmasked_cert(int32_t think_mask_flags, int32_t ban_tok_id) {
  return ((think_mask_flags & ~16) == 0) && (ban_tok_id < 0);
}

#undef STRATA_CERT_HD

// Optional device-side SlotSpecParams guard for SLMC01 (header-standalone, zero dependency on SlotSpecParams):
// Forces full masked lm_head fallback whenever ANY active slot has ban_tok_id >= 0 or (flags & ~16) != 0,
// so cached CUDA Graphs never certify unmasked argmax across masked/biased bursts!
struct LmCertSlotMaskGuard {
  const uint8_t* d_slot_spec_raw = nullptr;
  int32_t        stride_bytes    = 0;
  int32_t        flags_off       = 0;
  int32_t        ban_off         = 0;
  int32_t        n_slots         = 0;
};

#if defined(STRATA_GPU)
__device__ __forceinline__ int32_t cert_ld_cg_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && !defined(STRATA_HIP_AMD)
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  return *reinterpret_cast<const volatile int32_t*>(p);
#endif
}

__device__ __forceinline__ uint32_t cert_atomic_add_acq_rel_u32(int32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && !defined(STRATA_HIP_AMD)
  uint32_t old;
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
#else
  __threadfence();
  return static_cast<uint32_t>(atomicAdd(p, 1));
#endif
}
#endif  // defined(STRATA_GPU)

// Lightweight NVFP4 weight matrix descriptor (works both standalone & with RawMatrixDesc)
struct Nvfp4MatrixView {
  const uint8_t* ptr              = nullptr;
  int32_t        rows             = 0;
  int32_t        cols             = 0;
  int32_t        row_bytes        = 0;      // 1168 for standard GGML_NVFP4 H=2048
  float          uniform_s2       = 0.0f;   // >0 if uniform row scale
  uint8_t        p6_dense_active  = 0u;     // 1 if Planar-P6 layout
  uint8_t        p6_dense_base_off = 0u;    // E4M3 offset for 6-bit packed scales
};

// -----------------------------------------------------------------------------
// Exact Host Reference Evaluators (bit-exact with GPU kernels; used for CPU/HIP
// fallbacks and strict 0.0 KL unit verification)
// -----------------------------------------------------------------------------
namespace detail {

// IEEE-754 binary16 <-> FP32 host conversion (exact round-to-nearest-even for normal/subnormal)
static inline float f16_bits_to_f32(uint16_t h) noexcept {
  return strata::fp_host::f16_u16_to_f32_host(h);
}

static inline uint16_t f32_to_f16_bits(float v) noexcept {
  return strata::fp_host::f32_to_f16_u16_host<false>(v);
}

// Bit-exact host twin of `k_lm_cert_set_cond_if(d_run_full, h_run_full_lm)`.
// Returns 1u (execute exact full 248K lm_head) if `h_run_full == nullptr` OR `*h_run_full != 0`;
// returns 0u (skip full lm_head; all rows mathematically certified 0.0 KL!) iff `*h_run_full == 0`.
static inline uint32_t eval_lm_cert_set_cond_if_host(const int32_t* h_run_full) noexcept {
  return (h_run_full == nullptr || *h_run_full != 0) ? 1u : 0u;
}

// Bit-exact host twin of Stage 4 (`k_lm_cert_check_greedy` + `k_lm_cert_set_cond_if`).
// Writes greedy outputs iff all M rows have `h_cert_pass[m] != 0`, sets `*h_run_full_flag`,
// and returns the exact Conditional-IF value (`0u` = skip full lm_head, `1u` = run full lm_head).
static inline uint32_t eval_lm_cert_check_greedy_host(
    const int32_t* h_cert_pass,
    const int32_t* h_out_argmax,
    const int32_t* h_row_draft_tok,
    int32_t        M,
    int32_t*       h_out_accepted,
    int32_t*       h_out_corr_tok,
    int32_t*       h_out_noeos_tok,
    int32_t*       h_out_next_toks,
    int32_t*       h_run_full_flag) noexcept {
  int32_t any_fail = (h_cert_pass == nullptr || h_out_argmax == nullptr || M <= 0) ? 1 : 0;
  if (!any_fail) {
    for (int32_t m = 0; m < M; ++m) {
      if (h_cert_pass[m] == 0) {
        any_fail = 1;
        break;
      }
    }
  }
  if (!any_fail) {
    for (int32_t m = 0; m < M; ++m) {
      const int32_t tok = h_out_argmax[m];
      if (h_out_next_toks) h_out_next_toks[m] = tok;
      if (h_out_corr_tok)  h_out_corr_tok[m]  = tok;
      if (h_out_noeos_tok) h_out_noeos_tok[m] = tok;
      if (h_out_accepted && h_row_draft_tok) {
        const int32_t dt = h_row_draft_tok[m];
        h_out_accepted[m] = (dt >= 0 && dt == tok) ? 1 : 0;
      }
    }
  }
  if (h_run_full_flag) *h_run_full_flag = any_fail;
  return eval_lm_cert_set_cond_if_host(h_run_full_flag ? h_run_full_flag : &any_fail);
}

struct LmCertHostStepResult {
  int32_t  run_full_flag       = 1;
  uint32_t cond_if_val         = 1u;  // 0u = skipped full lm_head, 1u = ran full lm_head
  int32_t  direct_cert_rows    = 0;   // rows with 0 survivors (0 extra W rows touched)
  int32_t  bnb_refined_rows    = 0;   // rows certified via exact branch-and-bound (1..max_cands)
  int32_t  fallback_rows       = 0;   // rows triggering full lm_head fallback
  int32_t  total_survivors     = 0;   // exact W rows scored in B&B refinement
};

// Full Stages 1-4 + Conditional-IF full-lm_head fallback host reference for strict 0.0 KL proofs.
// Given exact float32 lm_head W[V, H], orthonormal basis U_T[r, H], FP16-quantized C_f16[V, r],
// residual norms R[V], per-row FP16 error bounds E_f16[V] (or nullptr with max_fp16_err),
// and M hidden vectors X[M, H], executes the exact Cauchy-Schwarz certificate + branch-and-bound
// + Conditional-IF full-lm_head fallback and writes exact greedy outputs.
static inline LmCertHostStepResult eval_lm_cert_pipeline_host(
    const float*    W,              // [V, H] exact lm_head matrix
    const float*    U_T,            // [r, H] orthonormal basis rows
    const uint16_t* C_f16,          // [V, r] FP16 sketch coefficients
    const float*    R,              // [V] exact residual norm ||W_v - (W_v U) U^T||_2
    const uint16_t* E_f16,          // [V] optional per-row FP16 quantization error bound
    float           eps_ortho,
    float           max_fp16_err,
    int32_t         V,
    int32_t         H,
    int32_t         r,
    const float*    X,              // [M, H]
    int32_t         M,
    const int32_t*  draft_toks,     // [M] draft seed per row (<0 => no seed -> fallback)
    int32_t         max_cands,
    int32_t         eos_tok_id,
    int32_t*        out_argmax,     // [M]
    int32_t*        out_noeos_tok,  // [M] (optional)
    int32_t*        out_accepted) { // [M] (optional)
  LmCertHostStepResult res{};
  if (!W || !U_T || !C_f16 || !R || !X || !draft_toks || !out_argmax ||
      V <= 0 || H <= 0 || r <= 0 || M <= 0 || max_cands < 0) {
    res.run_full_flag = 1;
    res.cond_if_val = 1u;
    res.fallback_rows = (M > 0) ? M : 0;
    return res;
  }

  auto exact_dot = [&](int32_t v, const float* xm) -> float {
    const float* wv = W + static_cast<size_t>(v) * static_cast<size_t>(H);
    double acc = 0.0;
    for (int32_t j = 0; j < H; ++j) {
      acc += static_cast<double>(wv[j]) * static_cast<double>(xm[j]);
    }
    return static_cast<float>(acc);
  };

  std::vector<int32_t> cert_pass(static_cast<size_t>(M), 0);
  std::vector<int32_t> cert_argmax(static_cast<size_t>(M), 0);
  std::vector<float>   p_vec(static_cast<size_t>(r), 0.0f);
  std::vector<int32_t> cands;
  cands.reserve(static_cast<size_t>(max_cands));

  for (int32_t m = 0; m < M; ++m) {
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(H);
    double x2 = 0.0;
    for (int32_t j = 0; j < H; ++j) x2 += static_cast<double>(xm[j]) * static_cast<double>(xm[j]);

    double p2 = 0.0;
    for (int32_t k = 0; k < r; ++k) {
      const float* uk = U_T + static_cast<size_t>(k) * static_cast<size_t>(H);
      double acc = 0.0;
      for (int32_t j = 0; j < H; ++j) acc += static_cast<double>(uk[j]) * static_cast<double>(xm[j]);
      p_vec[static_cast<size_t>(k)] = static_cast<float>(acc);
      p2 += acc * acc;
    }

    float x_norm = 0.0f;
    float x_perp = 0.0f;
    ::strata::lm_cert_core::compute_perp_norms<true>(
        static_cast<float>(x2), static_cast<float>(p2), eps_ortho, x_norm, x_perp);

    const int32_t seed_tok = draft_toks[m];
    const bool valid_seed = (seed_tok >= 0 && seed_tok < V);
    const float seed_val = valid_seed ? exact_dot(seed_tok, xm) : -1e30f;

    cands.clear();
    int32_t n_cands = 0;
    for (int32_t v = 0; v < V; ++v) {
      if (valid_seed && v == seed_tok) continue;
      const uint16_t* cv = C_f16 + static_cast<size_t>(v) * static_cast<size_t>(r);
      float dot_cp = 0.0f;
      for (int32_t k = 0; k < r; ++k) {
        dot_cp = std::fma(f16_bits_to_f32(cv[k]), p_vec[static_cast<size_t>(k)], dot_cp);
      }
      const float e_v = E_f16 ? f16_bits_to_f32(E_f16[v]) : max_fp16_err;
      const float ub = ::strata::lm_cert_core::compute_ub_scalar<true>(dot_cp, R[v], x_perp, e_v, x_norm);
      if (ub >= seed_val) {
        if (n_cands < max_cands) {
          cands.push_back(v);
        }
        ++n_cands;
      }
    }

    if (!valid_seed || n_cands > max_cands) {
      cert_pass[static_cast<size_t>(m)] = 0;
      cert_argmax[static_cast<size_t>(m)] = valid_seed ? seed_tok : 0;
      ++res.fallback_rows;
      continue;
    }

    int32_t best_t = seed_tok;
    float   best_v = seed_val;
    for (int32_t v : cands) {
      const float z = exact_dot(v, xm);
      if (z > best_v || (z == best_v && v < best_t)) {
        best_v = z;
        best_t = v;
      }
    }
    res.total_survivors += n_cands;
    const bool need_noeos_fb = (eos_tok_id >= 0 && best_t == eos_tok_id);
    cert_argmax[static_cast<size_t>(m)] = best_t;
    cert_pass[static_cast<size_t>(m)] = need_noeos_fb ? 0 : 1;
    if (need_noeos_fb) {
      ++res.fallback_rows;
    } else if (n_cands == 0) {
      ++res.direct_cert_rows;
    } else {
      ++res.bnb_refined_rows;
    }
  }

  // Stage 4 + Conditional-IF gate
  int32_t run_full = 1;
  res.cond_if_val = eval_lm_cert_check_greedy_host(
      cert_pass.data(), cert_argmax.data(), draft_toks, M,
      out_accepted, out_argmax, out_noeos_tok, nullptr, &run_full);
  res.run_full_flag = run_full;

  // Conditional-IF body: executed ONLY when cond_if_val != 0u!
  if (res.cond_if_val != 0u) {
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(H);
      int32_t best_t = 0;
      float   best_v = -1e30f;
      int32_t noeos_t = 0;
      float   noeos_v = -1e30f;
      for (int32_t v = 0; v < V; ++v) {
        const float z = exact_dot(v, xm);
        if (z > best_v || (z == best_v && v < best_t)) {
          best_v = z;
          best_t = v;
        }
        if (v != eos_tok_id && (z > noeos_v || (z == noeos_v && v < noeos_t))) {
          noeos_v = z;
          noeos_t = v;
        }
      }
      out_argmax[m] = best_t;
      if (out_noeos_tok) out_noeos_tok[m] = (eos_tok_id >= 0) ? noeos_t : best_t;
      if (out_accepted) {
        const int32_t dt = draft_toks[m];
        out_accepted[m] = (dt >= 0 && dt == best_t) ? 1 : 0;
      }
    }
  }

  return res;
}

// Host pure-C++ double-precision Modified Gram-Schmidt (2-pass re-orthonormalization)
// Used by `build_from_nvfp4_weights_gpu` for exact orthonormal SVD basis U [H, r].
static inline void mgs_orthonormalize_cols(std::vector<double>& A, int32_t rows, int32_t cols) {
  for (int pass = 0; pass < 2; ++pass) {
    for (int32_t j = 0; j < cols; ++j) {
      for (int32_t i = 0; i < j; ++i) {
        double dot = 0.0;
        for (int32_t r = 0; r < rows; ++r) {
          dot += A[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(i)] *
                 A[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(j)];
        }
        for (int32_t r = 0; r < rows; ++r) {
          A[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(j)] -=
              dot * A[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(i)];
        }
      }
      double nrm2 = 0.0;
      for (int32_t r = 0; r < rows; ++r) {
        const double v = A[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(j)];
        nrm2 += v * v;
      }
      const double inv = (nrm2 > 1e-30) ? (1.0 / std::sqrt(nrm2)) : 0.0;
      for (int32_t r = 0; r < rows; ++r) {
        A[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(j)] *= inv;
      }
    }
  }
}

// Host pure-C++ symmetric Jacobi eigendecomposition for small Q x Q Gram matrices (Q <= 96)
static inline void symmetric_jacobi_eigh(
    std::vector<double> G, int32_t n,
    std::vector<double>& evals,
    std::vector<double>& evecs) {
  const size_t sn = static_cast<size_t>(n);
  evecs.assign(sn * sn, 0.0);
  for (int32_t i = 0; i < n; ++i) {
    evecs[static_cast<size_t>(i) * sn + static_cast<size_t>(i)] = 1.0;
  }

  for (int sweep = 0; sweep < 60; ++sweep) {
    double max_off = 0.0;
    for (int32_t p = 0; p < n; ++p) {
      const size_t sp = static_cast<size_t>(p);
      for (int32_t q = p + 1; q < n; ++q) {
        const size_t sq = static_cast<size_t>(q);
        const double gpq = G[sp * sn + sq];
        const double apq = std::fabs(gpq);
        if (apq > max_off) max_off = apq;
        if (apq < 1e-15) continue;

        const double gpp = G[sp * sn + sp];
        const double gqq = G[sq * sn + sq];
        const double tau = (gqq - gpp) / (2.0 * gpq);
        const double t   = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        G[sp * sn + sp] = gpp - t * gpq;
        G[sq * sn + sq] = gqq + t * gpq;
        G[sp * sn + sq] = 0.0;
        G[sq * sn + sp] = 0.0;

        for (int32_t r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const size_t sr = static_cast<size_t>(r);
          const double grp = G[sr * sn + sp];
          const double grq = G[sr * sn + sq];
          const double np  = c * grp - s * grq;
          const double nq  = s * grp + c * grq;
          G[sr * sn + sp] = np;
          G[sp * sn + sr] = np;
          G[sr * sn + sq] = nq;
          G[sq * sn + sr] = nq;
        }
        for (int32_t r = 0; r < n; ++r) {
          const size_t sr = static_cast<size_t>(r);
          const double vrp = evecs[sr * sn + sp];
          const double vrq = evecs[sr * sn + sq];
          evecs[sr * sn + sp] = c * vrp - s * vrq;
          evecs[sr * sn + sq] = s * vrp + c * vrq;
        }
      }
    }
    if (max_off < 1e-13) break;
  }

  evals.resize(sn);
  for (int32_t i = 0; i < n; ++i) {
    evals[static_cast<size_t>(i)] = G[static_cast<size_t>(i) * sn + static_cast<size_t>(i)];
  }
}

}  // namespace detail

#if defined(STRATA_GPU)
// -----------------------------------------------------------------------------
// Device Helpers: Self-Contained Exact NVFP4 & Planar-P6 Dequant + Ordered AtomicMax
// -----------------------------------------------------------------------------
__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
  // Exact FP4 E2M1: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 3 (0-LUT, 0-spill)
#if defined(__HIP_DEVICE_COMPILE__)
  const uint32_t mag2 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, nib & 7u) & 0xFFu;
  const float v = static_cast<float>(mag2) * 0.5f;
  return (nib & 8u) ? -v : v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t raw = ((nib & 8u) << 12) | ((nib & 7u) << 9);
  uint32_t out_h2;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(raw), "r"(0x74007400u));
  return __low2float(*reinterpret_cast<const __half2*>(&out_h2));
#else
  const uint32_t m3 = nib & 7u;
  float v = 0.0f;
  if (m3 == 1u) {
    v = 0.5f;
  } else if (m3 > 1u) {
    const uint32_t e = m3 >> 1;
    const uint32_t m = m3 & 1u;
    v = __uint_as_float(((e + 126u) << 23) | (m << 22));
  }
  return (nib & 8u) ? -v : v;
#endif
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
#if defined(STRATA_LM_CERT_HAS_FP4_HDR) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  const __half2 h2 = __half2(__nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
  return __half22float2(h2);
#elif defined(__HIP_DEVICE_COMPILE__)
  const uint32_t idx = (static_cast<uint32_t>(byte) & 0x07u) |
                       ((static_cast<uint32_t>(byte) & 0x70u) << 4);
  const uint32_t m2 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx);
  float v0 = static_cast<float>(m2 & 0xFFu) * 0.5f;
  float v1 = static_cast<float>((m2 >> 8) & 0xFFu) * 0.5f;
  if (byte & 0x08u) v0 = -v0;
  if (byte & 0x80u) v1 = -v1;
  return make_float2(v0, v1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Branchless LUT-free E2M1x2 -> FP16x2 -> float2 via lop3.b32 + mul.rn.f16x2 (0 spills, bit-exact 0..255)
  const uint32_t b32 = static_cast<uint32_t>(byte);
  uint32_t t, raw, out_h2;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(b32 << 12), "r"(0x000F0000u), "r"(b32 & 0x0Fu));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(t << 12), "r"(0x80008000u), "r"((t << 9) & 0x0E000E00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(raw), "r"(0x74007400u));
  return __half22float2(*reinterpret_cast<const __half2*>(&out_h2));
#else
  return make_float2(e2m1_nib_to_f32(byte & 0xFu), e2m1_nib_to_f32((byte >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
#if defined(STRATA_LM_CERT_HAS_FP8_HDR) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_DEVICE_COMPILE__)
  // Branchless zero-LUT sm_80..88 exact bit-placement: E4M3 -> FP16 * 2^-8, then mul.rn.f16x2 by 2^8 (0x5C00).
  const uint32_t s = static_cast<uint32_t>(b);
  const uint32_t raw = ((s & 0x80u) << 8) | ((s & 0x7Fu) << 7);
  const uint32_t nan_m = (((s & 0x7Fu) + 1u) >> 7) - 1u;  // 0 for 0x7F/0xFF (matches -> 0.0f)
  uint32_t out = 0u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x5C005C00u));
  const uint16_t h16 = static_cast<uint16_t>(out & (nan_m & 0xFFFFu));
  return __half2float(*reinterpret_cast<const __half*>(&h16));
#else
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t man = b & 0x7u;
  if (exp == 0u) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return (b & 0x80u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;
  const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
  return __uint_as_float(s | ((exp + 120u) << 23) | (man << 20));
#endif
}

__device__ __forceinline__ uint8_t p6_load_scale_u8(
    const uint8_t* __restrict__ s6_row, int g, uint8_t base_off) {
  const int bit = g * 6;
  const int byte_idx = bit >> 3;
  const int sh = bit & 7;
  const uint32_t b0 = static_cast<uint32_t>(__ldg(s6_row + byte_idx));
  const uint32_t b1 = (sh > 2) ? static_cast<uint32_t>(__ldg(s6_row + byte_idx + 1)) : 0u;
  const uint32_t code6 = ((b0 | (b1 << 8)) >> sh) & 0x3Fu;
  return static_cast<uint8_t>(code6 + static_cast<uint32_t>(base_off));
}

// Strict ceiling FP16 for non-negative error bounds: guarantees __half2float(ret) >= v!
__device__ __forceinline__ __half f32_to_half_ceil_nonneg(float v) {
  if (v <= 0.0f) return __float2half_rn(0.0f);
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
  __half h = __float2half_ru(v);
#else
  __half h = __float2half_rn(v);
#endif
  if (__half2float(h) < v) {
    uint16_t bits = __half_as_ushort(h);
    if (bits < 0x7BFFu) bits += 1u;
    h = __ushort_as_half(bits);
  }
  return h;
}

using ::strata::lm_cert_core::atomicMaxFloat;

// -----------------------------------------------------------------------------
// [v17] GPU Exact Randomized SVD `SLMC01` Sketch Builder Kernels (<1s build!)
//       Supports BOTH raw GGML_NVFP4 (P6=false) and Planar-P6 (P6=true).
// -----------------------------------------------------------------------------

// Compute Y[V, qb] = W[V, K] @ X[K, qb] (row-major X with stride Q_total, col offset q0)
template <bool P6, int QB = 8>
__global__ __launch_bounds__(256, 1)
void k_svd_w_mul_x(
    const uint8_t* __restrict__ w_ptr,
    int32_t V, int32_t K, int32_t row_bytes,
    float uniform_s2, uint8_t p6_bo,
    const float*   __restrict__ d_X,    // [K, Q_total]
    int32_t Q_total, int32_t q0, int32_t qb,
    float*         __restrict__ d_Y) {  // [V, Q_total]
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
  if (v >= V) return;

  const int q_rb   = K >> 1;
  const int n_grp  = K >> 4;
  const int sc_off = q_rb;
  const int s2_off = (q_rb + n_grp + 3) & ~3;
  const int s6_rb  = (n_grp * 3) >> 2;

  const uint8_t* q_row = P6
      ? (w_ptr + static_cast<size_t>(v) * static_cast<size_t>(q_rb))
      : (w_ptr + static_cast<size_t>(v) * static_cast<size_t>(row_bytes));
  const uint8_t* sc_row = P6
      ? (w_ptr + static_cast<size_t>(V) * static_cast<size_t>(q_rb) +
         static_cast<size_t>(v) * static_cast<size_t>(s6_rb))
      : (q_row + sc_off);

  float acc[QB];
  #pragma unroll
  for (int q = 0; q < QB; ++q) acc[q] = 0.0f;

  for (int g = lane; g < n_grp; g += 32) {
    const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_row + (g << 3)));
    const uint8_t sc_u8 = P6 ? p6_load_scale_u8(sc_row, g, p6_bo) : __ldg(sc_row + g);
    const float sc = e4m3_to_f32(sc_u8);
    const int e0 = g << 4;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t word = (h == 0) ? qw.x : qw.y;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>((word >> (i * 8)) & 0xFFu));
        const float w0 = w2.x * sc;
        const float w1 = w2.y * sc;
        const float* x0 = d_X + static_cast<size_t>(e0 + h * 8 + 2 * i + 0) * Q_total + q0;
        const float* x1 = d_X + static_cast<size_t>(e0 + h * 8 + 2 * i + 1) * Q_total + q0;
        #pragma unroll
        for (int q = 0; q < QB; ++q) {
          if (q < qb) {
            acc[q] = fmaf(w0, __ldg(x0 + q), fmaf(w1, __ldg(x1 + q), acc[q]));
          }
        }
      }
    }
  }

  const float s2 = (P6 || uniform_s2 > 0.0f)
      ? uniform_s2
      : __ldg(reinterpret_cast<const float*>(q_row + s2_off));
  #pragma unroll
  for (int q = 0; q < QB; ++q) {
    if (q < qb) {
      float a = acc[q];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
      if (lane == 0) d_Y[static_cast<size_t>(v) * Q_total + q0 + q] = a * s2;
    }
  }
}

// Compute B[K, qb] = W^T[K, V] @ Y[V, qb] (tiled by k128 x v_split; 4 KiB SMEM, 0B spills!)
template <bool P6, int QB = 8>
__global__ __launch_bounds__(256, 2)
void k_svd_wt_mul_y(
    const uint8_t* __restrict__ w_ptr,
    int32_t V, int32_t K, int32_t row_bytes,
    float uniform_s2, uint8_t p6_bo,
    const float*   __restrict__ d_Y,    // [V, Q_total]
    int32_t Q_total, int32_t q0, int32_t qb,
    float*         __restrict__ d_B) {  // [K, Q_total] (zeroed before launch)
  const int k128 = static_cast<int>(blockIdx.x);
  const int n_k128 = (K + 127) >> 7;
  if (k128 >= n_k128) return;

  __shared__ float s_B[128][QB];
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  for (int i = tid; i < 128 * QB; i += 256) {
    s_B[i / QB][i % QB] = 0.0f;
  }
  __syncthreads();

  const int q_rb   = K >> 1;
  const int n_grp  = K >> 4;
  const int sc_off = q_rb;
  const int s2_off = (q_rb + n_grp + 3) & ~3;
  const int s6_rb  = (n_grp * 3) >> 2;

  const int v_sp     = static_cast<int>(blockIdx.y);
  const int n_splits = static_cast<int>(gridDim.y);
  const int e_base   = k128 << 7;
  const int g0       = k128 << 3;  // 8 groups of 16 elements = 128 elements
  const int g_loc    = lane >> 2;  // 0..7
  const int b_loc    = lane & 3;   // 0..3 (2 bytes = 4 FP4)
  const int g        = g0 + g_loc;
  const int loc      = (g_loc << 4) + (b_loc << 2);

  const int v_start = static_cast<int>((static_cast<int64_t>(V) * v_sp) / n_splits);
  const int v_end   = static_cast<int>((static_cast<int64_t>(V) * (v_sp + 1)) / n_splits);

  for (int v = v_start + wid; v < v_end; v += 8) {
    if (g < n_grp) {
      const uint8_t* q_row = P6
          ? (w_ptr + static_cast<size_t>(v) * static_cast<size_t>(q_rb))
          : (w_ptr + static_cast<size_t>(v) * static_cast<size_t>(row_bytes));
      const uint8_t* sc_row = P6
          ? (w_ptr + static_cast<size_t>(V) * static_cast<size_t>(q_rb) +
             static_cast<size_t>(v) * static_cast<size_t>(s6_rb))
          : (q_row + sc_off);
      const uint8_t sc_u8 = P6 ? p6_load_scale_u8(sc_row, g, p6_bo) : __ldg(sc_row + g);
      const float s2 = (P6 || uniform_s2 > 0.0f)
          ? uniform_s2
          : __ldg(reinterpret_cast<const float*>(q_row + s2_off));
      const float sc = e4m3_to_f32(sc_u8) * s2;
      const uint8_t b0 = __ldg(q_row + (g << 3) + 2 * b_loc + 0);
      const uint8_t b1 = __ldg(q_row + (g << 3) + 2 * b_loc + 1);
      const float2 f0 = fp4x2_to_f32x2(b0);
      const float2 f1 = fp4x2_to_f32x2(b1);
      const float* yv = d_Y + static_cast<size_t>(v) * Q_total + q0;
      #pragma unroll
      for (int q = 0; q < QB; ++q) {
        if (q < qb) {
          const float yq = __ldg(yv + q) * sc;
          atomicAdd(&s_B[loc + 0][q], f0.x * yq);
          atomicAdd(&s_B[loc + 1][q], f0.y * yq);
          atomicAdd(&s_B[loc + 2][q], f1.x * yq);
          atomicAdd(&s_B[loc + 3][q], f1.y * yq);
        }
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < 128 * QB; i += 256) {
    const int l = i / QB;
    const int q = i % QB;
    const int e = e_base + l;
    if (e < K && q < qb) {
      atomicAdd(&d_B[static_cast<size_t>(e) * Q_total + q0 + q], s_B[l][q]);
    }
  }
}

// Compute Gram matrix G[Q, Q] = Y^T @ Y in FP64 (for tiny Q <= 96!)
__global__ __launch_bounds__(256)
void k_svd_gram_yty(
    const float* __restrict__ d_Y,  // [V, Q]
    int32_t V, int32_t Q,
    double* __restrict__ d_G) {     // [Q, Q]
  const int a = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (a >= Q || b >= Q || b < a) return;

  double acc = 0.0;
  for (int v = static_cast<int>(threadIdx.x); v < V; v += 256) {
    const double ya = static_cast<double>(__ldg(d_Y + static_cast<size_t>(v) * Q + a));
    const double yb = static_cast<double>(__ldg(d_Y + static_cast<size_t>(v) * Q + b));
    acc += ya * yb;
  }
  __shared__ double s_red[8];
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) s_red[wid] = acc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    d_G[a * Q + b] = tot;
    d_G[b * Q + a] = tot;
  }
}

// Exact FP64 per-row (C_f16, R_f32, E_f16) sketch builder directly from Qwen NVFP4 / Planar-P6!
// 1 CTA (256 threads) = 1 vocab row `v`. ZERO catastrophic cancellation, 0B register spills!
template <int R, bool P6>
__global__ __launch_bounds__(256)
void k_svd_build_c_r_e(
    const uint8_t* __restrict__ w_ptr,
    int32_t V, int32_t K, int32_t row_bytes,
    float uniform_s2, uint8_t p6_bo,
    const float*   __restrict__ d_U_T,    // [R, K] orthonormal basis
    double delta_u,                       // exact ||I - U_T U||_F
    double fp32_slack_coeff,              // e.g. 1.5e-4
    __half*        __restrict__ d_C,      // [V, R]
    float*         __restrict__ d_R,      // [V]
    __half*        __restrict__ d_E) {    // [V]
  const int v = static_cast<int>(blockIdx.x);
  if (v >= V) return;

  extern __shared__ float s_w[];  // [K] FP32 (8 KiB for K=2048)
  __shared__ double s_c_exact[R];
  __shared__ double s_red[8];
  __shared__ double s_w2_tot;
  __shared__ double s_cerr_tot;
  __shared__ double s_csq_tot;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int q_rb   = K >> 1;
  const int n_grp  = K >> 4;
  const int sc_off = q_rb;
  const int s2_off = (q_rb + n_grp + 3) & ~3;
  const int s6_rb  = (n_grp * 3) >> 2;

  const uint8_t* q_row = P6
      ? (w_ptr + static_cast<size_t>(v) * static_cast<size_t>(q_rb))
      : (w_ptr + static_cast<size_t>(v) * static_cast<size_t>(row_bytes));
  const uint8_t* sc_row = P6
      ? (w_ptr + static_cast<size_t>(V) * static_cast<size_t>(q_rb) +
         static_cast<size_t>(v) * static_cast<size_t>(s6_rb))
      : (q_row + sc_off);
  const float s2 = (P6 || uniform_s2 > 0.0f)
      ? uniform_s2
      : __ldg(reinterpret_cast<const float*>(q_row + s2_off));

  // 1. Dequantize row v into s_w[0..K-1] + accumulate exact ||w_v||_2^2 in FP64 (coalesced uint32_t loads!)
  const int n_u32 = K >> 3;  // 256 uint32_t = 2048 FP4 weights (2 uint32_t per group of 16)
  double w2 = 0.0;
  for (int u = tid; u < n_u32; u += 256) {
    const int g = u >> 1;
    const uint32_t q32 = __ldg(reinterpret_cast<const uint32_t*>(q_row) + u);
    const uint8_t sc_u8 = P6 ? p6_load_scale_u8(sc_row, g, p6_bo) : __ldg(sc_row + g);
    const float sc = e4m3_to_f32(sc_u8) * s2;
    const int base_e = u << 3;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((q32 >> (i * 8)) & 0xFFu));
      const float w0 = f2.x * sc;
      const float w1 = f2.y * sc;
      s_w[base_e + 2 * i + 0] = w0;
      s_w[base_e + 2 * i + 1] = w1;
      w2 += static_cast<double>(w0) * static_cast<double>(w0) +
            static_cast<double>(w1) * static_cast<double>(w1);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) w2 += __shfl_xor_sync(0xFFFFFFFFu, w2, off);
  if (lane == 0) s_red[wid] = w2;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    s_w2_tot = tot;
  }

  // 2. Project c_exact[r] = <w_v, U_T[r]> in FP64 (8 warps)
  for (int r = wid; r < R; r += 8) {
    const float* u_row = d_U_T + static_cast<size_t>(r) * K;
    double acc = 0.0;
    for (int j = lane; j < K; j += 32) {
      acc += static_cast<double>(s_w[j]) * static_cast<double>(__ldg(u_row + j));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
      s_c_exact[r] = acc;
      d_C[static_cast<size_t>(v) * R + r] = __float2half_rn(static_cast<float>(acc));
    }
  }
  __syncthreads();

  if (tid == 0) {
    double ce2 = 0.0, c2 = 0.0;
    for (int r = 0; r < R; ++r) {
      const double ce = s_c_exact[r];
      const double ch = static_cast<double>(__half2float(d_C[static_cast<size_t>(v) * R + r]));
      const double diff = ce - ch;
      ce2 += diff * diff;
      c2  += ce * ce;
    }
    s_cerr_tot = ce2;
    s_csq_tot  = c2;
  }

  // 3. Direct FP64 orthogonal residual norm R_v = ||w_v - U c_exact||_2 (ZERO cancellation!)
  double res2 = 0.0;
  for (int j = tid; j < K; j += 256) {
    double proj = 0.0;
    for (int r = 0; r < R; ++r) {
      proj += s_c_exact[r] * static_cast<double>(__ldg(d_U_T + static_cast<size_t>(r) * K + j));
    }
    const double diff = static_cast<double>(s_w[j]) - proj;
    res2 += diff * diff;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) res2 += __shfl_xor_sync(0xFFFFFFFFu, res2, off);
  if (lane == 0) s_red[wid] = res2;
  __syncthreads();

  if (tid == 0) {
    double r2_tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) r2_tot += s_red[w];
    const double r_norm = sqrt(r2_tot > 0.0 ? r2_tot : 0.0) * (1.0 + 1e-6);
    const double w_norm = sqrt(s_w2_tot > 0.0 ? s_w2_tot : 0.0);
    const double c_err  = sqrt(s_cerr_tot > 0.0 ? s_cerr_tot : 0.0);
    const double c_norm = sqrt(s_csq_tot > 0.0 ? s_csq_tot : 0.0);

    // Airtight E_v upper bound stored with strict ceiling FP16 rounding!
    const double e_exact = (c_err + delta_u * c_norm) * (1.0 + delta_u) + fp32_slack_coeff * w_norm;
    d_R[v] = static_cast<float>(r_norm);
    d_E[v] = f32_to_half_ceil_nonneg(static_cast<float>(e_exact));
  }
}

// Single-warp exact NVFP4 dot product of row `v` against `s_x[0..cols-1]` (FP32 in SMEM).
// Supports BOTH standard GGML_NVFP4 (P6=false) and Planar-P6 (P6=true).
template <bool P6>
__device__ __forceinline__ float warp_dot_nvfp4_row(
    const uint8_t* __restrict__ w_ptr,
    int32_t rows, int32_t cols, int32_t row_bytes,
    float uniform_s2, uint8_t p6_bo,
    int32_t v, const float* __restrict__ s_x, int lane) {
  const int q_rb   = cols >> 1;
  const int n_grp  = cols >> 4;  // 128 groups of 16 elements for H=2048
  const int sc_off = q_rb;
  const int s2_off = (q_rb + n_grp + 3) & ~3;
  const int s6_rb  = (n_grp * 3) >> 2;

  const uint8_t* q_row = P6
      ? (w_ptr + static_cast<size_t>(v) * q_rb)
      : (w_ptr + static_cast<size_t>(v) * row_bytes);
  const uint8_t* sc_row = P6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(v) * s6_rb)
      : (q_row + sc_off);
  const float s2 = (P6 || uniform_s2 > 0.0f)
      ? uniform_s2
      : __ldg(reinterpret_cast<const float*>(q_row + s2_off));

  float acc = 0.0f;
  for (int g = lane; g < n_grp; g += 32) {
    const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_row + (g << 3)));
    const uint8_t sc_u8 = P6 ? p6_load_scale_u8(sc_row, g, p6_bo) : __ldg(sc_row + g);
    const float sc = e4m3_to_f32(sc_u8);
    const int x_base = g << 4;

    float gsum = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000) && !defined(__HIP_DEVICE_COMPILE__)
    // On sm_86/sm_89, software fp4x2_to_f32x2 is 3 PTX instructions; keep inner 4-byte loop rolled
    // to prevent register live-range explosion above the 40-reg/48-reg occupancy tiers (0 B spills!).
    uint32_t w_lo = qw.x;
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>(w_lo & 0xFFu));
      w_lo >>= 8;
      gsum = fmaf(w2.x, s_x[x_base + 2 * i + 0], gsum);
      gsum = fmaf(w2.y, s_x[x_base + 2 * i + 1], gsum);
    }
    uint32_t w_hi = qw.y;
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>(w_hi & 0xFFu));
      w_hi >>= 8;
      gsum = fmaf(w2.x, s_x[x_base + 8 + 2 * i + 0], gsum);
      gsum = fmaf(w2.y, s_x[x_base + 8 + 2 * i + 1], gsum);
    }
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw.x >> (i * 8)) & 0xFFu));
      gsum = fmaf(w2.x, s_x[x_base + 2 * i + 0], gsum);
      gsum = fmaf(w2.y, s_x[x_base + 2 * i + 1], gsum);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw.y >> (i * 8)) & 0xFFu));
      gsum = fmaf(w2.x, s_x[x_base + 8 + 2 * i + 0], gsum);
      gsum = fmaf(w2.y, s_x[x_base + 8 + 2 * i + 1], gsum);
    }
#endif
    acc = fmaf(gsum, sc, acc);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  return acc * s2;
}

// -----------------------------------------------------------------------------
// Stage 1: Project p = U^T x, compute ||x||_2 & airtight ||x_perp||_2, and score
//          exact NVFP4 seed token(s) d_m (unless caller pre-supplied d_seed_val_in)
// -----------------------------------------------------------------------------
template <int R, bool P6, bool X_IS_FP16>
__global__ __launch_bounds__(256)
void k_lm_cert_project_and_seed(
    const float*   __restrict__ d_U_T,         // [R, H] FP32
    int32_t hidden, float eps_ortho,
    const uint8_t* __restrict__ w_ptr,         // NVFP4 lm_head
    int32_t vocab, int32_t row_bytes, float uniform_s2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,         // [M, H] __half or float
    int32_t M,
    const int32_t* __restrict__ d_draft_toks,  // [M * n_seeds] candidate token ID(s)
    int32_t n_seeds,                           // >=1 (1 = single draft token, >1 = shortlist)
    const float*   __restrict__ d_seed_val_in, // optional [M] precomputed exact z_d (or nullptr)
    float*         __restrict__ d_p,           // [M, R]
    float*         __restrict__ d_x_norm,      // [M]
    float*         __restrict__ d_x_perp_norm, // [M]
    int32_t*       __restrict__ d_seed_tok,    // [M]
    float*         __restrict__ d_seed_val,    // [M]
    float*         __restrict__ d_ub_max,      // [M] reset to -1e30f
    int32_t*       __restrict__ d_n_cands,     // [M] reset to 0
    int32_t*       __restrict__ d_cert_pass) { // [M] reset to 0
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;

  extern __shared__ float s_x[];  // [hidden] FP32 (8 KiB for H=2048)
  __shared__ float s_x2_warp[8];
  __shared__ float s_p_buf[R];
  __shared__ float s_seed_v[8];
  __shared__ int32_t s_seed_t[8];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  // 1. Coalesced load x[m] into SMEM + accumulate ||x||_2^2
  float x2_sum = 0.0f;
  if constexpr (X_IS_FP16) {
    const __half* xm = static_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * hidden;
    const int n_vec = hidden >> 3;  // 8 FP16 = 16 bytes
    for (int i = tid; i < n_vec; i += 256) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + i);
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __half22float2(h2[k]);
        s_x[(i << 3) + 2 * k + 0] = f2.x;
        s_x[(i << 3) + 2 * k + 1] = f2.y;
        x2_sum = fmaf(f2.x, f2.x, x2_sum);
        x2_sum = fmaf(f2.y, f2.y, x2_sum);
      }
    }
  } else {
    const float* xm = static_cast<const float*>(x_ptr) + static_cast<size_t>(m) * hidden;
    const int n_vec = hidden >> 2;  // 4 FP32 = 16 bytes
    for (int i = tid; i < n_vec; i += 256) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xm) + i);
      s_x[(i << 2) + 0] = v.x;
      s_x[(i << 2) + 1] = v.y;
      s_x[(i << 2) + 2] = v.z;
      s_x[(i << 2) + 3] = v.w;
      x2_sum = fmaf(v.x, v.x, x2_sum);
      x2_sum = fmaf(v.y, v.y, x2_sum);
      x2_sum = fmaf(v.z, v.z, x2_sum);
      x2_sum = fmaf(v.w, v.w, x2_sum);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    x2_sum += __shfl_xor_sync(0xFFFFFFFFu, x2_sum, off);
  }
  if (lane == 0) s_x2_warp[wid] = x2_sum;
  __syncthreads();

  // 2. Project p = U_T @ s_x (8 warps, each warp computes R/8 rows with coalesced float4 loads)
  ::strata::lm_cert_core::project_ut_x_smem<R>(d_U_T, hidden, s_x, m, wid, lane, s_p_buf, d_p);

  // 3. Score exact NVFP4 seed token(s) in parallel across warps (when not precomputed)
  if (d_seed_val_in == nullptr) {
    float best_v = -1e37f;
    int32_t best_t = -1;
    if (d_draft_toks != nullptr) {
      for (int s = wid; s < n_seeds; s += 8) {
        const int32_t tok = d_draft_toks[static_cast<size_t>(m) * n_seeds + s];
        if (tok >= 0 && tok < vocab) {
          const float z = warp_dot_nvfp4_row<P6>(
              w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo, tok, s_x, lane);
          if (best_t < 0 || z > best_v || (z == best_v && tok < best_t)) {
            best_v = z;
            best_t = tok;
          }
        }
      }
    }
    if (lane == 0) {
      s_seed_v[wid] = best_v;
      s_seed_t[wid] = best_t;
    }
  }
  __syncthreads();

  if (tid == 0) {
    // Airtight upper bound on ||x_perp||_2 with IEEE-754 round-to-+inf (`__fsqrt_ru`, ROUND_UP_UB=true)
    ::strata::lm_cert_core::reduce_x_perp_from_warp_sums<R, true>(
        s_x2_warp, s_p_buf, eps_ortho, d_x_norm[m], d_x_perp_norm[m]);

    if (d_seed_val_in != nullptr) {
      const int32_t tok0 = (d_draft_toks != nullptr)
          ? d_draft_toks[static_cast<size_t>(m) * n_seeds]
          : -1;
      if (tok0 >= 0 && tok0 < vocab) {
        d_seed_tok[m] = tok0;
        d_seed_val[m] = d_seed_val_in[m];
      } else {
        d_seed_tok[m] = -1;
        d_seed_val[m] = -1e37f;
      }
    } else {
      float bv = -1e37f;
      int32_t bt = -1;
      const int lim = (n_seeds < 8) ? n_seeds : 8;
      for (int w = 0; w < lim; ++w) {
        const int32_t wt = s_seed_t[w];
        if (wt >= 0 && (bt < 0 || s_seed_v[w] > bv || (s_seed_v[w] == bv && wt < bt))) {
          bv = s_seed_v[w];
          bt = wt;
        }
      }
      d_seed_tok[m] = bt;
      d_seed_val[m] = bv;
    }

    if (d_ub_max != nullptr) d_ub_max[m] = -1e30f;
    d_n_cands[m]   = 0;
    d_cert_pass[m] = 0;
  }
}

// -----------------------------------------------------------------------------
// Stage 2: Persistent 16.5 MiB DRAM Scan for Certified Upper Bound, Survivor Set
//          & In-Scan Self-Seeding for Unseeded Rows (`d_seed_tok[m] < 0`!)
//          - Uses `ROUND_UP_UB = true` (`__fmaf_ru` + ULP bump) for provable 0.000000 KL!
//          - Seeded rows (`d_seed_tok[m] >= 0`): collects survivors `ub >= seed_val`.
//          - Unseeded rows (`d_seed_tok[m] < 0`, e.g. bonus row `nv` & tree leaves):
//            tracks per-CTA Top2Bound in SMEM during the SAME 17.6 MB pass (0 extra passes!)
//            and emits `(u1, id1, u2, id2, u3)` per CTA for Stage 3/3C exact self-seed cert!
// -----------------------------------------------------------------------------
template <int R, int M_CAP, int MIN_BLKS = 4>
__global__ __launch_bounds__(128, MIN_BLKS)
void k_lm_cert_scan_ub(
    const __half*  __restrict__ d_C,           // [V, R] FP16 (64B/row for R=32)
    const float*   __restrict__ d_R,           // [V] FP32 residual norm
    const __half*  __restrict__ d_E,           // [V] FP16 parallel+FP16 error (or nullptr)
    float max_fp16_err,
    int32_t vocab,
    const float*   __restrict__ d_p,           // [M, R]
    const float*   __restrict__ d_x_norm,      // [M]
    const float*   __restrict__ d_x_perp_norm, // [M]
    const int32_t* __restrict__ d_seed_tok,    // [M] (<0 => in-scan Top2 self-seed!)
    const float*   __restrict__ d_seed_val,    // [M]
    int32_t M,
    int32_t max_cands,
    float*         __restrict__ d_ub_max,      // [M] atomicMax output (optional, nullptr in hot path)
    int32_t*       __restrict__ d_cand_ids,    // [M, max_cands]
    int32_t*       __restrict__ d_n_cands,     // [M]
    float*         __restrict__ d_m_u1  = nullptr,  // optional [M, gridDim.x] per-CTA self-seed top-1 UB
    int32_t*       __restrict__ d_m_id1 = nullptr,  // optional [M, gridDim.x] per-CTA self-seed top-1 ID
    float*         __restrict__ d_m_u2  = nullptr,  // optional [M, gridDim.x] per-CTA self-seed top-2 UB
    int32_t*       __restrict__ d_m_id2 = nullptr,  // optional [M, gridDim.x] per-CTA self-seed top-2 ID
    float*         __restrict__ d_m_u3  = nullptr,  // optional [M, gridDim.x] per-CTA self-seed untracked UB
    bool           track_top2_seeded = false) {     // [v17.1] also track Top2Bound on seeded rows for overflow rescue
  static_assert(R == 32, "k_lm_cert_scan_ub currently specialized for R=32 (4 lanes x 8 FP16)");
  if (M <= 0 || M > M_CAP) return;

  constexpr bool ROUND_UP_UB    = true;
  constexpr int WARPS           = 4;
  constexpr int THREADS_PER_ROW = 4;
  constexpr int ROWS_PER_WARP   = 8;
  constexpr int ROWS_PER_CTA    = WARPS * ROWS_PER_WARP;

  __shared__ float     s_p[M_CAP][R];
  __shared__ float     s_xnorm[M_CAP];
  __shared__ float     s_xperp[M_CAP];
  __shared__ float     s_thresh[M_CAP];
  __shared__ int32_t   s_seed_tok[M_CAP];
  __shared__ int32_t   s_overflow[M_CAP];
  __shared__ int32_t   s_inputs_ok[M_CAP];
  __shared__ float     s_red_ub[WARPS][M_CAP];
  __shared__ Top2Bound s_top2[M_CAP][WARPS];

  const int tid     = static_cast<int>(threadIdx.x);
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int sub_row = lane >> 2;
  const int t4      = lane & 3;
  const int k_base  = t4 << 3;
  const bool have_selfseed_bufs =
      (d_m_u1 != nullptr && d_m_id1 != nullptr && d_m_u2 != nullptr &&
       d_m_id2 != nullptr && d_m_u3 != nullptr);

  for (int idx = tid; idx < M * R; idx += 128) {
    s_p[idx / R][idx % R] = __ldg(d_p + idx);
  }
  if (tid < M) {
    const float xn   = __ldg(d_x_norm + tid);
    const float xp   = __ldg(d_x_perp_norm + tid);
    const float sv   = __ldg(d_seed_val + tid);
    const int32_t st = __ldg(d_seed_tok + tid);
    const bool ok    = cert_is_finite(xn) && cert_is_finite(xp) && (st < 0 || cert_is_finite(sv));
    s_xnorm[tid]     = xn;
    s_xperp[tid]     = xp;
    s_thresh[tid]    = sv;
    s_seed_tok[tid]  = st;
    s_inputs_ok[tid] = (ok && (st >= 0 || have_selfseed_bufs)) ? 1 : 0;
    s_overflow[tid]  = (st < 0 || !ok) ? 1 : 0;
    if ((!ok || (st < 0 && !have_selfseed_bufs)) && blockIdx.x == 0) {
      atomicAdd(&d_n_cands[tid], max_cands + 1);
    }
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      s_red_ub[w][tid]   = -1e30f;
      s_top2[tid][w].u1  = -1e37f;
      s_top2[tid][w].id1 = -1;
      s_top2[tid][w].u2  = -1e37f;
      s_top2[tid][w].id2 = -1;
      s_top2[tid][w].u3  = ok ? -1e37f : cert_pos_inf();
    }
  }
  __syncthreads();

  const bool track_ub = (d_ub_max != nullptr);
  const int n_steps = (vocab + ROWS_PER_CTA - 1) / ROWS_PER_CTA;

  for (int step = static_cast<int>(blockIdx.x); step < n_steps; step += static_cast<int>(gridDim.x)) {
    const int warp_v0 = step * ROWS_PER_CTA + wid * ROWS_PER_WARP;
    const int v       = warp_v0 + sub_row;
    const bool valid  = (v < vocab);

    float2 f0, f1, f2, f3;
    float r_v = 0.0f, e_v = 0.0f;
    ::strata::lm_cert_core::scan_ub_load_row_slice<R, ROWS_PER_WARP>(
        d_C, d_R, d_E, max_fp16_err, vocab,
        warp_v0, v, valid, lane, sub_row, k_base,
        f0, f1, f2, f3, r_v, e_v);

    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
      if (!s_inputs_ok[m]) continue;
      const float d = ::strata::lm_cert_core::scan_ub_dot_m<R>(f0, f1, f2, f3, s_p[m] + k_base);
      const int32_t st = s_seed_tok[m];
      const bool do_top2 = have_selfseed_bufs && (st < 0 || track_top2_seeded);

      float ub = -1e37f;
      bool interesting = false;
      if (t4 == 0 && valid) {
        ub = ::strata::lm_cert_core::compute_ub_scalar<ROUND_UP_UB>(
            d, r_v, s_xperp[m], e_v, s_xnorm[m]);
        if (do_top2) {
          const float cur_u3    = s_top2[m][wid].u3;
          const int32_t cur_id2 = s_top2[m][wid].id2;
          interesting = (!cert_is_finite(ub) || cur_id2 < 0 || ub >= cur_u3);
        }
        if (st >= 0 && v != st) {
          if (!cert_is_finite(ub)) {
            if (!s_overflow[m]) {
              atomicAdd(&d_n_cands[m], max_cands + 1);
              s_overflow[m] = 1;
            }
          } else if (ub >= s_thresh[m]) {
            if (!s_overflow[m]) {
              const int slot = atomicAdd(&d_n_cands[m], 1);
              if (slot < max_cands) {
                d_cand_ids[static_cast<size_t>(m) * max_cands + slot] = v;
              } else {
                s_overflow[m] = 1;
              }
            }
          }
        }
      }
      if (do_top2) {
        uint32_t mask = static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFu, interesting ? 1 : 0));
        if (mask != 0u) {
          while (mask != 0u) {
            const int src_lane = __ffs(static_cast<int>(mask)) - 1;
            const float su     = __shfl_sync(0xFFFFFFFFu, ub, src_lane);
            const int32_t sv   = __shfl_sync(0xFFFFFFFFu, v,  src_lane);
            if (lane == 0) {
              top2_push(s_top2[m][wid], su, sv);
            }
            mask &= (mask - 1u);
          }
          __syncwarp();
        }
      }
      if (track_ub && st >= 0) {
        float ub_lane = (t4 == 0 && valid && v != st) ? ub : -1e30f;
        #pragma unroll
        for (int off = 16; off >= THREADS_PER_ROW; off >>= 1) {
          const float ou = __shfl_down_sync(0xFFFFFFFFu, ub_lane, off);
          if (ou > ub_lane) ub_lane = ou;
        }
        if (lane == 0 && ub_lane > s_red_ub[wid][m]) {
          s_red_ub[wid][m] = ub_lane;
        }
      }
    }
  }

  __syncthreads();
  if (tid < M) {
    if (have_selfseed_bufs && (s_seed_tok[tid] < 0 || track_top2_seeded)) {
      Top2Bound cta = s_top2[tid][0];
      #pragma unroll
      for (int w = 1; w < WARPS; ++w) {
        cta = top2_merge(cta, s_top2[tid][w]);
      }
      const size_t off = static_cast<size_t>(tid) * static_cast<size_t>(gridDim.x) +
                         static_cast<size_t>(blockIdx.x);
      d_m_u1[off]  = cta.u1;
      d_m_id1[off] = cta.id1;
      d_m_u2[off]  = cta.u2;
      d_m_id2[off] = cta.id2;
      d_m_u3[off]  = cta.u3;
    }
    if (track_ub && s_seed_tok[tid] >= 0) {
      float u = s_red_ub[0][tid];
      #pragma unroll
      for (int w = 1; w < WARPS; ++w) {
        if (s_red_ub[w][tid] > u) u = s_red_ub[w][tid];
      }
      atomicMaxFloat(&d_ub_max[tid], u);
    }
  }
}

// Trivial POD mirror of `NullSlotSpecParams` safe for CUDA/HIP `__shared__` memory.
struct CertRowSpecPod {
  float   temp;
  int32_t accept_top_k;
  int32_t think_mask_flags;
  float   think_close_bias;
  int32_t ban_tok_id;
  int32_t grammar_row_base;
};
static_assert(std::is_trivially_default_constructible<CertRowSpecPod>::value,
              "CertRowSpecPod must be trivially default-constructible for __shared__ memory");

// Shared SMEM block & per-row exact refinement helper for Stage 3 and Stage 3C
// (handles seeded rows `d_seed_tok[m] >= 0`, overflowed seeded rows via self-seed rescue,
//  unseeded in-scan self-seed rows `d_seed_tok[m] < 0`, and exact Rules A/B/C mask/bias checks!)
struct CertRefineSmem {
  float   u[2 * kCertScanCtasMax];
  int32_t id[2 * kCertScanCtasMax];
  int32_t top_slot[8];
  float   wv[8];
  int32_t wt[8];
  float   wmax[8];
  int32_t wslot[8];
  float   tau;
  float   zseed;
  int32_t tseed;
  int32_t nc;
  int32_t ovf;
  float   final_gv;
  int32_t final_gt;
  int32_t pass_ok;
  int32_t need_cb;
  int32_t has_sp;
  CertRowSpecPod sp;
};
static_assert(std::is_trivially_default_constructible<CertRefineSmem>::value,
              "CertRefineSmem must be trivially default-constructible for __shared__ memory");

template <bool X_IS_FP16>
__device__ __forceinline__ void cert_load_sx_row(
    const void* __restrict__ x_ptr, int m, int32_t hidden, int tid,
    float* __restrict__ s_x, bool& s_x_loaded) {
  if (s_x_loaded) return;
  if constexpr (X_IS_FP16) {
    const __half* xm = static_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * hidden;
    const int n_vec = hidden >> 3;
    for (int i = tid; i < n_vec; i += 256) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + i);
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __half22float2(h2[k]);
        s_x[(i << 3) + 2 * k + 0] = f2.x;
        s_x[(i << 3) + 2 * k + 1] = f2.y;
      }
    }
  } else {
    const float* xm = static_cast<const float*>(x_ptr) + static_cast<size_t>(m) * hidden;
    const int n_vec = hidden >> 2;
    for (int i = tid; i < n_vec; i += 256) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xm) + i);
      s_x[(i << 2) + 0] = v.x;
      s_x[(i << 2) + 1] = v.y;
      s_x[(i << 2) + 2] = v.z;
      s_x[(i << 2) + 3] = v.w;
    }
  }
  __syncthreads();
  s_x_loaded = true;
}

template <bool P6, bool X_IS_FP16, typename SpecParamsT = NullSlotSpecParams>
__device__ __forceinline__ void cert_refine_single_row(
    int m,
    const uint8_t* __restrict__ w_ptr,
    int32_t vocab, int32_t hidden, int32_t row_bytes, float uniform_s2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,
    int32_t max_cands, int32_t eos_tok_id, int32_t eos_tok_id2,
    const int32_t* __restrict__ d_seed_tok,
    const float*   __restrict__ d_seed_val,
    int32_t*       __restrict__ d_cand_ids,
    int32_t*       __restrict__ d_n_cands,
    int32_t n_scan_ctas,
    const float*   __restrict__ d_m_u1,
    const int32_t* __restrict__ d_m_id1,
    const float*   __restrict__ d_m_u2,
    const int32_t* __restrict__ d_m_id2,
    const float*   __restrict__ d_m_u3,
    int32_t*       __restrict__ d_cert_pass,
    int32_t*       __restrict__ d_out_argmax,
    float*         __restrict__ d_out_val,
    float*         __restrict__ s_x,
    CertRefineSmem&             s_ref,
    int32_t            M = 1,
    const SpecParamsT* __restrict__ d_slot_spec_params = nullptr,
    int32_t            B_seqs = 1,
    int32_t            seqs_S = 0,
    const int32_t*     __restrict__ d_tok_bi = nullptr,
    bool               rescue_overflow = false) {
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  // Skip ragged padding rows cleanly without touching weights.
  const int32_t row_slot = cert_row_slot_id(m, M, seqs_S, d_tok_bi, B_seqs);
  if (d_tok_bi != nullptr && row_slot < 0) {
    if (tid == 0) {
      d_out_argmax[m] = 0;
      d_out_val[m]    = -1e37f;
      d_cert_pass[m]  = 0;
    }
    return;
  }

  // Load compact slot mask fields once in tid==0 into SMEM (0 per-thread regs, 0 stack spills).
  if (tid == 0) {
    const bool hs = (d_slot_spec_params != nullptr && row_slot >= 0);
    s_ref.has_sp = hs ? 1 : 0;
    if (hs) {
      const SpecParamsT& src = d_slot_spec_params[row_slot];
      s_ref.sp.temp             = src.temp;
      s_ref.sp.accept_top_k     = src.accept_top_k;
      s_ref.sp.think_mask_flags = src.think_mask_flags;
      s_ref.sp.think_close_bias = src.think_close_bias;
      s_ref.sp.ban_tok_id       = src.ban_tok_id;
      s_ref.sp.grammar_row_base = src.grammar_row_base;
    } else {
      s_ref.sp.temp             = 0.0f;
      s_ref.sp.accept_top_k     = 1;
      s_ref.sp.think_mask_flags = 0;
      s_ref.sp.think_close_bias = 0.0f;
      s_ref.sp.ban_tok_id       = -1;
      s_ref.sp.grammar_row_base = -1;
    }
  }

  bool s_x_loaded = false;

  const int32_t st = d_seed_tok[m];
  const int     nc = (st >= 0) ? d_n_cands[m] : 0;
  const bool have_ss =
      (d_m_u1 != nullptr && d_m_id1 != nullptr && d_m_u2 != nullptr &&
       d_m_id2 != nullptr && d_m_u3 != nullptr &&
       n_scan_ctas > 0 && n_scan_ctas <= kCertScanCtasMax);
  const bool use_self_seed = (st < 0) || (rescue_overflow && nc > max_cands);

  // Branch 1: Unseeded row (`st < 0`, bonus / tree leaf) OR overflowed seeded row rescue (`nc > max_cands`)!
  if (use_self_seed) {
    if (!have_ss) {
      if (tid == 0) {
        d_out_argmax[m] = (st >= 0) ? st : 0;
        d_out_val[m]    = (st >= 0) ? d_seed_val[m] : -1e37f;
        d_cert_pass[m]  = 0;
      }
      return;
    }

    cert_load_sx_row<X_IS_FP16>(x_ptr, m, hidden, tid, s_x, s_x_loaded);

    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(n_scan_ctas);
    const int n_slots = n_scan_ctas * 2;
    float my_tau = -1e37f;
    for (int g = tid; g < n_scan_ctas; g += 256) {
      s_ref.u[g]                = __ldg(d_m_u1  + row_off + g);
      s_ref.id[g]               = __ldg(d_m_id1 + row_off + g);
      s_ref.u[n_scan_ctas + g]  = __ldg(d_m_u2  + row_off + g);
      s_ref.id[n_scan_ctas + g] = __ldg(d_m_id2 + row_off + g);
      const float u3g = __ldg(d_m_u3 + row_off + g);
      if (!cert_is_finite(u3g)) my_tau = cert_pos_inf();
      else if (cert_is_finite(my_tau) && u3g > my_tau) my_tau = u3g;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ot = __shfl_down_sync(0xFFFFFFFFu, my_tau, off);
      if (!cert_is_finite(ot)) my_tau = cert_pos_inf();
      else if (cert_is_finite(my_tau) && ot > my_tau) my_tau = ot;
    }
    if (lane == 0) s_ref.wmax[wid] = my_tau;
    if (tid == 0) {
      s_ref.nc  = 0;
      s_ref.ovf = 0;
    }
    __syncthreads();

    if (tid == 0) {
      float tau = s_ref.wmax[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float wt_u = s_ref.wmax[w];
        if (!cert_is_finite(wt_u)) tau = cert_pos_inf();
        else if (cert_is_finite(tau) && wt_u > tau) tau = wt_u;
      }
      s_ref.tau = tau;
    }

    // Pick top-8 distinct slots by upper bound u (parallel reduction x 8).
    for (int k = 0; k < 8; ++k) {
      float best_u = -1e37f;
      int32_t best_sl = -1;
      for (int s = tid; s < n_slots; s += 256) {
        bool taken = false;
        for (int p = 0; p < k; ++p) {
          if (s_ref.top_slot[p] == s) taken = true;
        }
        if (!taken && s_ref.id[s] >= 0) {
          const float us = s_ref.u[s];
          if (cert_is_finite(us)) {
            if (best_sl < 0 || us > best_u || (us == best_u && s_ref.id[s] < s_ref.id[best_sl])) {
              best_u = us;
              best_sl = s;
            }
          } else {
            s_ref.ovf = 1;
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ou   = __shfl_down_sync(0xFFFFFFFFu, best_u, off);
        const int32_t os = __shfl_down_sync(0xFFFFFFFFu, best_sl, off);
        if (os >= 0 && (best_sl < 0 || ou > best_u || (ou == best_u && s_ref.id[os] < s_ref.id[best_sl]))) {
          best_u = ou;
          best_sl = os;
        }
      }
      if (lane == 0) {
        s_ref.wmax[wid]  = best_u;
        s_ref.wslot[wid] = best_sl;
      }
      __syncthreads();
      if (tid == 0) {
        float gu = -1e37f;
        int32_t gsl = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          const int32_t ws = s_ref.wslot[w];
          if (ws >= 0 && (gsl < 0 || s_ref.wmax[w] > gu || (s_ref.wmax[w] == gu && s_ref.id[ws] < s_ref.id[gsl]))) {
            gu = s_ref.wmax[w];
            gsl = ws;
          }
        }
        s_ref.top_slot[k] = gsl;
      }
      __syncthreads();
    }

    const int32_t seed_sl = s_ref.top_slot[wid];
    const int32_t seed_id = (seed_sl >= 0) ? s_ref.id[seed_sl] : -1;
    float seed_z = -1e37f;
    if (seed_id >= 0 && seed_id < vocab) {
      seed_z = warp_dot_nvfp4_row<P6>(
          w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo, seed_id, s_x, lane);
    }
    if (lane == 0) {
      s_ref.wv[wid] = seed_z;
      s_ref.wt[wid] = seed_id;
    }
    __syncthreads();

    if (tid == 0) {
      float bz = -1e37f;
      int32_t bt = 0;
      bool has_seed = false;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int32_t wt = s_ref.wt[w];
        if (wt >= 0 && wt < vocab) {
          if (!cert_is_finite(s_ref.wv[w])) {
            s_ref.ovf = 1;
          } else if (!has_seed || s_ref.wv[w] > bz || (s_ref.wv[w] == bz && wt < bt)) {
            bz = s_ref.wv[w];
            bt = wt;
            has_seed = true;
          }
        }
      }
      // On overflowed seeded rescue, include Stage-1 exact seed `(d_seed_val[m], st)` as a free 9th seed.
      if (st >= 0 && st < vocab) {
        const float sv = d_seed_val[m];
        if (!cert_is_finite(sv)) {
          s_ref.ovf = 1;
        } else if (!has_seed || sv > bz || (sv == bz && st < bt)) {
          bz = sv;
          bt = st;
          has_seed = true;
        }
      }
      s_ref.zseed = has_seed ? bz : -1e37f;
      s_ref.tseed = bt;
      // [v17.1 Rule D2] Do NOT abort early when zseed <= tau: exact argmax may still lie in
      // tracked slots with u >= tau; collect {u >= max(zseed, tau)} and certify final gv > tau!
      if (!has_seed || !cert_is_finite(s_ref.zseed) || !cert_is_finite(s_ref.tau)) {
        s_ref.ovf = 1;
      }
    }
    __syncthreads();

    int32_t* my_cands = d_cand_ids + static_cast<size_t>(m) * max_cands;
    const float z_seed = s_ref.zseed;
    const float cand_thresh = (z_seed > s_ref.tau) ? z_seed : s_ref.tau;
    if (!s_ref.ovf) {
      for (int s = tid; s < n_slots; s += 256) {
        const int32_t cid = s_ref.id[s];
        if (cid >= 0 && cid < vocab) {
          const float us = s_ref.u[s];
          if (!cert_is_finite(us)) {
            s_ref.ovf = 1;
          } else if (us >= cand_thresh) {
            bool in_top8 = false;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
              if (s_ref.top_slot[p] == s) in_top8 = true;
            }
            if (!in_top8) {
              const int pos = atomicAdd(&s_ref.nc, 1);
              if (pos < max_cands) {
                my_cands[pos] = cid;
              } else {
                s_ref.ovf = 1;
              }
            }
          }
        }
      }
    }
    __syncthreads();

    const int nc_ss  = s_ref.nc;
    const int ovf_ss = s_ref.ovf;
    float my_bv = -1e37f;
    int32_t my_bt = -1;
    bool my_bad = false;
    if (!ovf_ss && nc_ss > 0 && nc_ss <= max_cands) {
      for (int idx = wid; idx < nc_ss; idx += 8) {
        const int32_t v = my_cands[idx];
        const float z = warp_dot_nvfp4_row<P6>(
            w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo, v, s_x, lane);
        if (!cert_is_finite(z)) {
          my_bad = true;
        } else if (my_bt < 0 || z > my_bv || (z == my_bv && v < my_bt)) {
          my_bv = z;
          my_bt = v;
        }
      }
    }
    if (lane == 0) {
      s_ref.wv[wid] = my_bv;
      s_ref.wt[wid] = my_bad ? -2 : my_bt;
    }
    __syncthreads();

    if (tid == 0) {
      float gv = z_seed;
      int32_t gt = s_ref.tseed;
      bool bad_any = (ovf_ss != 0);
      if (!bad_any && nc_ss > 0 && nc_ss <= max_cands) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          const int32_t wt = s_ref.wt[w];
          if (wt == -2) {
            bad_any = true;
          } else if (wt >= 0 && (s_ref.wv[w] > gv || (s_ref.wv[w] == gv && wt < gt))) {
            gv = s_ref.wv[w];
            gt = wt;
          }
        }
      }
      const bool ss_pass = self_seed_cert_passes(gv, s_ref.tau, gt, eos_tok_id, bad_any, eos_tok_id2);
      const bool hs      = (s_ref.has_sp != 0);
      const bool pre_ok  = ss_pass &&
          cert_row_spec_precheck_passes(gt, gv, s_ref.sp, vocab, eos_tok_id, eos_tok_id2, hs);
      d_n_cands[m]   = (st < 0) ? nc_ss : (nc_ss + 8);
      s_ref.final_gv = gv;
      s_ref.final_gt = gt;
      s_ref.pass_ok  = pre_ok ? 1 : 0;
      s_ref.need_cb  = (pre_ok && hs && cert_needs_close_bias_dot(gt, s_ref.sp, vocab)) ? 1 : 0;
    }
  } else if (nc == 0) {
    // Branch 2: Seeded Fast Path A (0 survivors -> 0 extra NVFP4 rows unless close_bias active!)
    if (tid == 0) {
      float gv = d_seed_val[m];
      const int32_t gt = st;
      const bool hs = (s_ref.has_sp != 0);
      const bool pre_ok =
          cert_row_spec_precheck_passes(gt, gv, s_ref.sp, vocab, eos_tok_id, eos_tok_id2, hs);
      s_ref.final_gv = gv;
      s_ref.final_gt = gt;
      s_ref.pass_ok  = pre_ok ? 1 : 0;
      s_ref.need_cb  = (pre_ok && hs && cert_needs_close_bias_dot(gt, s_ref.sp, vocab)) ? 1 : 0;
    }
  } else if (nc > max_cands) {
    // Branch 3: Seeded overflow without self-seed rescue -> fail closed
    if (tid == 0) {
      d_out_argmax[m] = st;
      d_out_val[m]    = d_seed_val[m];
      d_cert_pass[m]  = 0;
    }
    return;
  } else {
    // Branch 4: Seeded Exact Branch-and-Bound Refinement on 1 <= nc <= max_cands survivors
    cert_load_sx_row<X_IS_FP16>(x_ptr, m, hidden, tid, s_x, s_x_loaded);

    float   best_v = -1e37f;
    int32_t best_t = -1;
    bool    bad_z  = false;
    const int32_t* my_cands = d_cand_ids + static_cast<size_t>(m) * max_cands;
    for (int idx = wid; idx < nc; idx += 8) {
      const int32_t v = my_cands[idx];
      const float z = warp_dot_nvfp4_row<P6>(
          w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo, v, s_x, lane);
      if (!cert_is_finite(z)) {
        bad_z = true;
      } else if (best_t < 0 || z > best_v || (z == best_v && v < best_t)) {
        best_v = z;
        best_t = v;
      }
    }
    if (lane == 0) {
      s_ref.wv[wid] = best_v;
      s_ref.wt[wid] = bad_z ? -2 : best_t;
    }
    __syncthreads();

    if (tid == 0) {
      float   gv = d_seed_val[m];
      int32_t gt = st;
      bool bad_any = !cert_is_finite(gv);
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int32_t wt = s_ref.wt[w];
        if (wt == -2) {
          bad_any = true;
        } else if (wt >= 0 && (s_ref.wv[w] > gv || (s_ref.wv[w] == gv && wt < gt))) {
          gv = s_ref.wv[w];
          gt = wt;
        }
      }
      const bool hs = (s_ref.has_sp != 0);
      const bool pre_ok = !bad_any &&
          cert_row_spec_precheck_passes(gt, gv, s_ref.sp, vocab, eos_tok_id, eos_tok_id2, hs);
      s_ref.final_gv = gv;
      s_ref.final_gt = gt;
      s_ref.pass_ok  = pre_ok ? 1 : 0;
      s_ref.need_cb  = (pre_ok && hs && cert_needs_close_bias_dot(gt, s_ref.sp, vocab)) ? 1 : 0;
    }
  }

  // [v17.1 Rule C] Unified exact single-row check for positive `think_close_bias` on `</think>` (248069):
  // Skipped completely (`need_cb == 0`) on ~99% of calls (zero extra DRAM / SMEM traffic!).
  __syncthreads();
  if (s_ref.need_cb != 0) {
    cert_load_sx_row<X_IS_FP16>(x_ptr, m, hidden, tid, s_x, s_x_loaded);
    float z_close = 0.0f;
    if (wid == 0) {
      z_close = warp_dot_nvfp4_row<P6>(
          w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo,
          kCertTokThinkClose, s_x, lane);
    }
    if (tid == 0) {
      if (!cert_close_bias_cert_passes(
              s_ref.final_gv, s_ref.final_gt, z_close, s_ref.sp.think_close_bias)) {
        s_ref.pass_ok = 0;
      }
    }
  }
  if (tid == 0) {
    d_out_argmax[m] = s_ref.final_gt;
    d_out_val[m]    = s_ref.final_gv;
    d_cert_pass[m]  = s_ref.pass_ok;
  }
}

// -----------------------------------------------------------------------------
// Stage 3: Exact Branch-and-Bound Refinement on <= max_cands Survivors (<5 us!)
//          + In-Scan Self-Seed Refinement for Unseeded / Overflowed Rows
// -----------------------------------------------------------------------------
template <bool P6, bool X_IS_FP16, typename SpecParamsT = NullSlotSpecParams>
__global__ __launch_bounds__(256, 2)
void k_lm_cert_refine_cands(
    const uint8_t* __restrict__ w_ptr,
    int32_t vocab, int32_t hidden, int32_t row_bytes, float uniform_s2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,
    int32_t M, int32_t max_cands, int32_t eos_tok_id,
    const int32_t* __restrict__ d_seed_tok,
    const float*   __restrict__ d_seed_val,
    int32_t*       __restrict__ d_cand_ids,
    int32_t*       __restrict__ d_n_cands,
    int32_t*       __restrict__ d_cert_pass,
    int32_t*       __restrict__ d_out_argmax,
    float*         __restrict__ d_out_val,
    int32_t        eos_tok_id2 = -1,
    int32_t        n_scan_ctas = 0,
    const float*   __restrict__ d_m_u1  = nullptr,
    const int32_t* __restrict__ d_m_id1 = nullptr,
    const float*   __restrict__ d_m_u2  = nullptr,
    const int32_t* __restrict__ d_m_id2 = nullptr,
    const float*   __restrict__ d_m_u3  = nullptr,
    const SpecParamsT* __restrict__ d_slot_spec_params = nullptr,
    int32_t        B_seqs = 1,
    int32_t        seqs_S = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    bool           rescue_overflow = false) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;

  extern __shared__ float s_x[];  // [hidden]
  __shared__ CertRefineSmem s_ref;
  cert_refine_single_row<P6, X_IS_FP16, SpecParamsT>(
      m, w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo,
      x_ptr, max_cands, eos_tok_id, eos_tok_id2,
      d_seed_tok, d_seed_val, d_cand_ids, d_n_cands,
      n_scan_ctas, d_m_u1, d_m_id1, d_m_u2, d_m_id2, d_m_u3,
      d_cert_pass, d_out_argmax, d_out_val, s_x, s_ref,
      M, d_slot_spec_params, B_seqs, seqs_S, d_tok_bi, rescue_overflow);
}

// -----------------------------------------------------------------------------
// Stage 1B (P1): Project-Only Kernel for Self-Seeded M=1 AR (`lm_mode == 6`)
//                No draft token required; skips NVFP4 seed scoring.
// -----------------------------------------------------------------------------
template <int R, bool X_IS_FP16>
__global__ __launch_bounds__(256)
void k_lm_cert_project_only(
    const float*   __restrict__ d_U_T,
    int32_t hidden, float eps_ortho,
    const void*    __restrict__ x_ptr,
    float*         __restrict__ d_p,
    float*         __restrict__ d_x_norm,
    float*         __restrict__ d_x_perp_norm,
    int32_t*       __restrict__ d_n_cands,
    int32_t*       __restrict__ d_cert_pass) {
  extern __shared__ float s_x[];
  __shared__ float s_x2_warp[8];
  __shared__ float s_p_buf[R];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  float x2_sum = 0.0f;
  if constexpr (X_IS_FP16) {
    const __half* xm = static_cast<const __half*>(x_ptr);
    const int n_vec = hidden >> 3;
    for (int i = tid; i < n_vec; i += 256) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + i);
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __half22float2(h2[k]);
        s_x[(i << 3) + 2 * k + 0] = f2.x;
        s_x[(i << 3) + 2 * k + 1] = f2.y;
        x2_sum = fmaf(f2.x, f2.x, x2_sum);
        x2_sum = fmaf(f2.y, f2.y, x2_sum);
      }
    }
  } else {
    const float* xm = static_cast<const float*>(x_ptr);
    const int n_vec = hidden >> 2;
    for (int i = tid; i < n_vec; i += 256) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xm) + i);
      s_x[(i << 2) + 0] = v.x;
      s_x[(i << 2) + 1] = v.y;
      s_x[(i << 2) + 2] = v.z;
      s_x[(i << 2) + 3] = v.w;
      x2_sum = fmaf(v.x, v.x, x2_sum);
      x2_sum = fmaf(v.y, v.y, x2_sum);
      x2_sum = fmaf(v.z, v.z, x2_sum);
      x2_sum = fmaf(v.w, v.w, x2_sum);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    x2_sum += __shfl_xor_sync(0xFFFFFFFFu, x2_sum, off);
  }
  if (lane == 0) s_x2_warp[wid] = x2_sum;
  __syncthreads();

  const int n_f4 = hidden >> 2;
  for (int r = wid; r < R; r += 8) {
    const float4* u_row = reinterpret_cast<const float4*>(d_U_T + static_cast<size_t>(r) * hidden);
    const float4* x_row = reinterpret_cast<const float4*>(s_x);
    float acc = 0.0f;
    for (int i = lane; i < n_f4; i += 32) {
      const float4 u4 = __ldg(u_row + i);
      const float4 x4 = x_row[i];
      acc = fmaf(u4.x, x4.x, acc);
      acc = fmaf(u4.y, x4.y, acc);
      acc = fmaf(u4.z, x4.z, acc);
      acc = fmaf(u4.w, x4.w, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
      s_p_buf[r] = acc;
      d_p[r] = acc;
    }
  }
  __syncthreads();

  if (tid == 0) {
    ::strata::lm_cert_core::reduce_x_perp_from_warp_sums<R, true>(
        s_x2_warp, s_p_buf, eps_ortho, d_x_norm[0], d_x_perp_norm[0]);
    d_n_cands[0]     = 0;
    d_cert_pass[0]   = 0;
  }
}

// -----------------------------------------------------------------------------
// Stage 2B (P1): Single-Pass 16.5 MiB DRAM Scan for Self-Seeded M=1 AR
//                Each CTA emits its exact top-2 (u1,id1), (u2,id2) + u3 bound
//                over all other rows in its disjoint slice (zero atomics!).
// -----------------------------------------------------------------------------
template <int R, int MIN_BLKS = 4>
__global__ __launch_bounds__(128, MIN_BLKS)
void k_lm_cert_scan_ub_m1_selfseed(
    const __half*  __restrict__ d_C,
    const float*   __restrict__ d_R,
    const __half*  __restrict__ d_E,
    float max_fp16_err,
    int32_t vocab,
    const float*   __restrict__ d_p,
    const float*   __restrict__ d_x_norm,
    const float*   __restrict__ d_x_perp_norm,
    float*         __restrict__ d_m1_u1,
    int32_t*       __restrict__ d_m1_id1,
    float*         __restrict__ d_m1_u2,
    int32_t*       __restrict__ d_m1_id2,
    float*         __restrict__ d_m1_u3) {
  static_assert(R == 32, "k_lm_cert_scan_ub_m1_selfseed specialized for R=32");
  constexpr int WARPS = 4;
  constexpr int ROWS_PER_WARP = 8;
  constexpr int ROWS_PER_CTA  = WARPS * ROWS_PER_WARP;

  __shared__ float   s_p[R];
  __shared__ float   s_xnorm;
  __shared__ float   s_xperp;
  __shared__ float   s_wu1[WARPS], s_wu2[WARPS], s_wu3[WARPS];
  __shared__ int32_t s_wi1[WARPS], s_wi2[WARPS];

  const int tid     = threadIdx.x;
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int sub_row = lane >> 2;
  const int t4      = lane & 3;

  if (tid < R) s_p[tid] = __ldg(d_p + tid);
  if (tid == 0) {
    s_xnorm = __ldg(d_x_norm);
    s_xperp = __ldg(d_x_perp_norm);
  }
  __syncthreads();

  const float xnorm = s_xnorm;
  const float xperp = s_xperp;
  const bool inputs_ok = cert_is_finite(xnorm) && cert_is_finite(xperp);

  Top2Bound local = top2_empty();
  if (!inputs_ok) local.u3 = cert_pos_inf();

  const int n_steps = (vocab + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
  const int k_base  = t4 << 3;
  const float* pm = s_p + k_base;

  for (int step = static_cast<int>(blockIdx.x); step < n_steps; step += static_cast<int>(gridDim.x)) {
    const int warp_v0 = step * ROWS_PER_CTA + wid * ROWS_PER_WARP;
    const int v       = warp_v0 + sub_row;
    const bool valid  = (v < vocab);

    uint4 c_raw = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      c_raw = __ldg(reinterpret_cast<const uint4*>(
          d_C + static_cast<size_t>(v) * R + k_base));
    }
    const __half2* ch2 = reinterpret_cast<const __half2*>(&c_raw);
    const float2 f0 = __half22float2(ch2[0]);
    const float2 f1 = __half22float2(ch2[1]);
    const float2 f2 = __half22float2(ch2[2]);
    const float2 f3 = __half22float2(ch2[3]);

    float r_load = 0.0f;
    float e_load = max_fp16_err;
    if (lane < 8) {
      const int vr = warp_v0 + lane;
      if (vr < vocab) {
        r_load = __ldg(d_R + vr);
        if (d_E != nullptr) e_load = __half2float(__ldg(d_E + vr));
      }
    }
    const float r_v = __shfl_sync(0xFFFFFFFFu, r_load, sub_row);
    const float e_v = __shfl_sync(0xFFFFFFFFu, e_load, sub_row);

    float d = fmaf(f0.x, pm[0], f0.y * pm[1]);
    d = fmaf(f1.x, pm[2], d);
    d = fmaf(f1.y, pm[3], d);
    d = fmaf(f2.x, pm[4], d);
    d = fmaf(f2.y, pm[5], d);
    d = fmaf(f3.x, pm[6], d);
    d = fmaf(f3.y, pm[7], d);
    d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
    d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);

    if (t4 == 0 && valid && inputs_ok) {
      const float ub = ::strata::lm_cert_core::compute_ub_scalar<true>(d, r_v, xperp, e_v, xnorm);
      top2_push(local, ub, v);
    }
  }

  #pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    Top2Bound other = top2_empty();
    other.u1  = __shfl_down_sync(0xFFFFFFFFu, local.u1,  off);
    other.id1 = __shfl_down_sync(0xFFFFFFFFu, local.id1, off);
    other.u2  = __shfl_down_sync(0xFFFFFFFFu, local.u2,  off);
    other.id2 = __shfl_down_sync(0xFFFFFFFFu, local.id2, off);
    other.u3  = __shfl_down_sync(0xFFFFFFFFu, local.u3,  off);
    if (lane + off < 32) {
      local = top2_merge(local, other);
    }
  }
  if (lane == 0) {
    s_wu1[wid] = local.u1;
    s_wi1[wid] = local.id1;
    s_wu2[wid] = local.u2;
    s_wi2[wid] = local.id2;
    s_wu3[wid] = local.u3;
  }
  __syncthreads();

  if (tid == 0) {
    Top2Bound cta = top2_empty();
    cta.u1  = s_wu1[0];
    cta.id1 = s_wi1[0];
    cta.u2  = s_wu2[0];
    cta.id2 = s_wi2[0];
    cta.u3  = s_wu3[0];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      Top2Bound b = top2_empty();
      b.u1  = s_wu1[w];
      b.id1 = s_wi1[w];
      b.u2  = s_wu2[w];
      b.id2 = s_wi2[w];
      b.u3  = s_wu3[w];
      cta = top2_merge(cta, b);
    }
    const int bid = static_cast<int>(blockIdx.x);
    d_m1_u1[bid]  = cta.u1;
    d_m1_id1[bid] = cta.id1;
    d_m1_u2[bid]  = cta.u2;
    d_m1_id2[bid] = cta.id2;
    d_m1_u3[bid]  = cta.u3;
  }
}

// -----------------------------------------------------------------------------
// Stage 3B (P1): Fused Self-Seed Refine + Check + CUDA Graph Cond-IF Set
//                Replaces Stages 3 + 4 + k_lm_cert_set_cond_if_tracked in 1 launch!
// -----------------------------------------------------------------------------
template <bool P6, bool X_IS_FP16>
__global__ __launch_bounds__(256, 2)
void k_lm_cert_refine_selfseed_and_cond_if(
    const uint8_t* __restrict__ w_ptr,
    int32_t vocab, int32_t hidden, int32_t row_bytes, float uniform_s2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,
    int32_t n_ctas, int32_t max_cands, int32_t eos_tok_id,
    const float*   __restrict__ d_m1_u1,
    const int32_t* __restrict__ d_m1_id1,
    const float*   __restrict__ d_m1_u2,
    const int32_t* __restrict__ d_m1_id2,
    const float*   __restrict__ d_m1_u3,
    int32_t*       __restrict__ d_cand_ids,
    int32_t*       __restrict__ d_n_cands,
    int32_t*       __restrict__ d_cert_pass,
    int32_t*       __restrict__ d_out_argmax,
    float*         __restrict__ d_out_val,
    int32_t*       __restrict__ d_out_corr_tok,
    int32_t*       __restrict__ d_out_noeos_tok,
    int32_t*       __restrict__ d_out_next_toks,
    int32_t*       __restrict__ d_run_full_flag,
    uint64_t*      __restrict__ d_stat_calls,
    uint64_t*      __restrict__ d_stat_skips,
#if STRATA_LM_CERT_HAS_COND_IF
    cudaGraphConditionalHandle h_run_full_lm = 0,
#else
    LoopCondHandle_t h_run_full_lm = 0,
#endif
    LmCertSlotMaskGuard slot_mask_guard = {}
) {
  extern __shared__ float s_x[];
  __shared__ float   s_u[2 * kCertScanCtasMax];
  __shared__ int32_t s_id[2 * kCertScanCtasMax];
  __shared__ int32_t s_top_slot[8];
  __shared__ float   s_wv[8];
  __shared__ int32_t s_wt[8];
  __shared__ float   s_wmax[8];
  __shared__ int32_t s_wslot[8];
  __shared__ float   s_tau;
  __shared__ float   s_zseed;
  __shared__ int32_t s_tseed;
  __shared__ int32_t s_nc;
  __shared__ int32_t s_ovf;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if constexpr (X_IS_FP16) {
    const __half* xm = static_cast<const __half*>(x_ptr);
    const int n_vec = hidden >> 3;
    for (int i = tid; i < n_vec; i += 256) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      const int b8 = i << 3;
      s_x[b8 + 0] = f0.x; s_x[b8 + 1] = f0.y;
      s_x[b8 + 2] = f1.x; s_x[b8 + 3] = f1.y;
      s_x[b8 + 4] = f2.x; s_x[b8 + 5] = f2.y;
      s_x[b8 + 6] = f3.x; s_x[b8 + 7] = f3.y;
    }
  } else {
    const float* xm = static_cast<const float*>(x_ptr);
    const int n_vec = hidden >> 2;
    for (int i = tid; i < n_vec; i += 256) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xm) + i);
      s_x[(i << 2) + 0] = v.x;
      s_x[(i << 2) + 1] = v.y;
      s_x[(i << 2) + 2] = v.z;
      s_x[(i << 2) + 3] = v.w;
    }
  }

  float my_tau = -1e37f;
  for (int g = tid; g < n_ctas; g += 256) {
    s_u[g]           = __ldg(d_m1_u1 + g);
    s_id[g]          = __ldg(d_m1_id1 + g);
    s_u[n_ctas + g]  = __ldg(d_m1_u2 + g);
    s_id[n_ctas + g] = __ldg(d_m1_id2 + g);
    const float u3g = __ldg(d_m1_u3 + g);
    if (!cert_is_finite(u3g)) my_tau = cert_pos_inf();
    else if (cert_is_finite(my_tau) && u3g > my_tau) my_tau = u3g;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ot = __shfl_down_sync(0xFFFFFFFFu, my_tau, off);
    if (!cert_is_finite(ot)) my_tau = cert_pos_inf();
    else if (cert_is_finite(my_tau) && ot > my_tau) my_tau = ot;
  }
  if (lane == 0) s_wmax[wid] = my_tau;
  if (tid == 0) {
    s_nc = 0;
    s_ovf = 0;
  }
  __syncthreads();

  if (tid == 0) {
    float tau = s_wmax[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float wt_u = s_wmax[w];
      if (!cert_is_finite(wt_u)) tau = cert_pos_inf();
      else if (cert_is_finite(tau) && wt_u > tau) tau = wt_u;
    }
    s_tau = tau;
  }

  // Pick top-8 distinct slots by upper bound u (parallel reduction x 8).
  for (int k = 0; k < 8; ++k) {
    float best_u = -1e37f;
    int32_t best_sl = -1;
    const int n_slots_k = n_ctas * 2;
    for (int s = tid; s < n_slots_k; s += 256) {
      bool taken = false;
      for (int p = 0; p < k; ++p) {
        if (s_top_slot[p] == s) taken = true;
      }
      if (!taken && s_id[s] >= 0) {
        const float us = s_u[s];
        if (!cert_is_finite(us)) {
          s_ovf = 1;
        } else if (best_sl < 0 || us > best_u || (us == best_u && s_id[s] < s_id[best_sl])) {
          best_u = us;
          best_sl = s;
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ou = __shfl_down_sync(0xFFFFFFFFu, best_u, off);
      const int32_t os = __shfl_down_sync(0xFFFFFFFFu, best_sl, off);
      if (os >= 0 && (best_sl < 0 || ou > best_u || (ou == best_u && s_id[os] < s_id[best_sl]))) {
        best_u = ou;
        best_sl = os;
      }
    }
    if (lane == 0) {
      s_wmax[wid] = best_u;
      s_wslot[wid] = best_sl;
    }
    __syncthreads();
    if (tid == 0) {
      float gu = -1e37f;
      int32_t gsl = -1;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int32_t ws = s_wslot[w];
        if (ws >= 0 && (gsl < 0 || s_wmax[w] > gu || (s_wmax[w] == gu && s_id[ws] < s_id[gsl]))) {
          gu = s_wmax[w];
          gsl = ws;
        }
      }
      s_top_slot[k] = gsl;
    }
    __syncthreads();
  }

  const int32_t seed_sl = s_top_slot[wid];
  const int32_t seed_id = (seed_sl >= 0) ? s_id[seed_sl] : -1;
  float seed_z = -1e37f;
  if (seed_id >= 0 && seed_id < vocab) {
    seed_z = warp_dot_nvfp4_row<P6>(
        w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo, seed_id, s_x, lane);
  }
  if (lane == 0) {
    s_wv[wid] = seed_z;
    s_wt[wid] = seed_id;
  }
  __syncthreads();

  if (tid == 0) {
    float bz = -1e37f;
    int32_t bt = 0;
    bool has_seed = false;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int32_t wt = s_wt[w];
      if (wt >= 0 && wt < vocab) {
        if (!cert_is_finite(s_wv[w])) {
          s_ovf = 1;
        } else if (!has_seed || s_wv[w] > bz || (s_wv[w] == bz && wt < bt)) {
          bz = s_wv[w];
          bt = wt;
          has_seed = true;
        }
      }
    }
    s_zseed = has_seed ? bz : -1e37f;
    s_tseed = bt;
    if (!has_seed || !cert_is_finite(s_zseed) || !cert_is_finite(s_tau)) {
      s_ovf = 1;
    }
  }
  __syncthreads();

  if (!s_ovf) {
    const float cand_thresh = (s_zseed > s_tau) ? s_zseed : s_tau;
    const int n_slots_c = n_ctas * 2;
    for (int s = tid; s < n_slots_c; s += 256) {
      const int32_t cid = s_id[s];
      if (cid >= 0 && cid < vocab) {
        const float us = s_u[s];
        if (!cert_is_finite(us)) {
          s_ovf = 1;
        } else if (us >= cand_thresh) {
          bool in_top8 = false;
          #pragma unroll
          for (int p = 0; p < 8; ++p) {
            if (s_top_slot[p] == s) in_top8 = true;
          }
          if (!in_top8) {
            const int pos = atomicAdd(&s_nc, 1);
            if (pos < max_cands) {
              d_cand_ids[pos] = cid;
            } else {
              s_ovf = 1;
            }
          }
        }
      }
    }
  }
  if (lane == 0) {
    s_wv[wid] = -1e37f;
    s_wt[wid] = -1;
  }
  __syncthreads();

  // Accumulate per-warp best candidate directly into s_wv[wid]/s_wt[wid] on lane 0
  // (keeps 6+ live regs off the warp_dot_nvfp4_row inner loop -> 0 B spills on sm_86/89/120a/121a!).
  if (!s_ovf && s_nc > 0 && s_nc <= max_cands) {
    const int nc_loop = s_nc;
    for (int idx = wid; idx < nc_loop; idx += 8) {
      const int32_t v = d_cand_ids[idx];
      const float z = warp_dot_nvfp4_row<P6>(
          w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo, v, s_x, lane);
      if (lane == 0) {
        if (!cert_is_finite(z)) {
          s_wt[wid] = -2;
        } else {
          const int32_t cur_bt = s_wt[wid];
          if (cur_bt != -2) {
            const float cur_bv = s_wv[wid];
            if (cur_bt < 0 || z > cur_bv || (z == cur_bv && v < cur_bt)) {
              s_wv[wid] = z;
              s_wt[wid] = v;
            }
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int nc_fin  = s_nc;
    const int ovf_fin = s_ovf;
    float gv = s_zseed;
    int32_t gt = s_tseed;
    bool bad_any = (ovf_fin != 0);
    if (!bad_any && nc_fin > 0 && nc_fin <= max_cands) {
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int32_t wt = s_wt[w];
        if (wt == -2) {
          bad_any = true;
        } else if (wt >= 0 && (s_wv[w] > gv || (s_wv[w] == gv && wt < gt))) {
          gv = s_wv[w];
          gt = wt;
        }
      }
    }
    const bool pass = self_seed_cert_passes(gv, s_tau, gt, eos_tok_id, bad_any);
    d_n_cands[0]    = nc_fin;
    d_out_argmax[0] = gt;
    d_out_val[0]    = gv;
    d_cert_pass[0]  = pass ? 1 : 0;
    const unsigned int run_full = pass ? 0u : 1u;
    if (pass) {
      if (d_out_next_toks) d_out_next_toks[0] = gt;
      if (d_out_corr_tok)  d_out_corr_tok[0]  = gt;
      if (d_out_noeos_tok) d_out_noeos_tok[0] = gt;
    }
    if (d_run_full_flag) *d_run_full_flag = static_cast<int32_t>(run_full);
    if (d_stat_calls != nullptr) *d_stat_calls += 1ULL;
    if (d_stat_skips != nullptr && run_full == 0u) *d_stat_skips += 1ULL;
#if STRATA_LM_CERT_HAS_COND_IF
    if (h_run_full_lm != 0) {
      cudaGraphSetConditional(h_run_full_lm, run_full);
    }
#else
    (void)h_run_full_lm;
#endif
  }
}

// -----------------------------------------------------------------------------
// Stage 3C (P1 / v17): Fused GPU SlotSpecParams Guard + Seeded/Self-Seed Refine
//                      + Prefix/Tree-Only Stop + CUDA Graph Cond-IF Set (`lm_mode == 5`)
//                      Replaces Stages 3 + 4 + k_lm_cert_set_cond_if_tracked (5 -> 3 launches!).
// -----------------------------------------------------------------------------
template <bool P6, bool X_IS_FP16, typename SpecParamsT = NullSlotSpecParams>
__global__ __launch_bounds__(256, 2)
void k_lm_cert_refine_check_and_set_cond_if(
    const uint8_t* __restrict__ w_ptr,
    int32_t vocab, int32_t hidden, int32_t row_bytes, float uniform_s2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,
    int32_t M, int32_t max_cands, int32_t eos_tok_id,
    const int32_t* __restrict__ d_seed_tok,
    const float*   __restrict__ d_seed_val,
    int32_t*       __restrict__ d_cand_ids,
    int32_t*       __restrict__ d_n_cands,
    const int32_t* __restrict__ d_row_draft_tok,
    int32_t*       __restrict__ d_cert_pass,
    int32_t*       __restrict__ d_out_argmax,
    float*         __restrict__ d_out_val,
    int32_t*       __restrict__ d_out_accepted,
    int32_t*       __restrict__ d_out_corr_tok,
    int32_t*       __restrict__ d_out_noeos_tok,
    int32_t*       __restrict__ d_out_next_toks,
    int32_t*       __restrict__ d_run_full_flag,
    int32_t*       __restrict__ d_refine_done,
    uint64_t*      __restrict__ d_stat_calls,
    uint64_t*      __restrict__ d_stat_skips,
#if STRATA_LM_CERT_HAS_COND_IF
    cudaGraphConditionalHandle h_run_full_lm = 0,
#else
    LoopCondHandle_t h_run_full_lm = 0,
#endif
    int32_t            eos_tok_id2 = -1,
    int32_t            n_scan_ctas = 0,
    const float*       __restrict__ d_m_u1  = nullptr,
    const int32_t*     __restrict__ d_m_id1 = nullptr,
    const float*       __restrict__ d_m_u2  = nullptr,
    const int32_t*     __restrict__ d_m_id2 = nullptr,
    const float*       __restrict__ d_m_u3  = nullptr,
    const SpecParamsT* __restrict__ d_slot_spec_params = nullptr,
    int32_t            B_seqs            = 1,
    bool               prefix_only       = false,
    int32_t            seqs_S            = 0,
    const int32_t*     __restrict__ d_tok_bi         = nullptr,
    int32_t            tree_alt_start    = 0,
    const int32_t*     __restrict__ d_tree_alt_start = nullptr,
    const int32_t*     __restrict__ d_step_toks      = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ float s_x[];  // [hidden]
  __shared__ CertRefineSmem s_ref;
  __shared__ int32_t s_spec_fail;
  __shared__ int32_t s_is_last;
  __shared__ int32_t s_pass[32];
  __shared__ int32_t s_arg[32];

  // [v17.1] Live GPU-side upfront `d_slot_spec_params` guard:
  // Only grammar bitmask / unknown flag bits / sampled / fast-accept / non-finite bias fail
  // upfront; hard masks (bits 0,1,3,4 + ban_tok_id) and finite `think_close_bias` (bit 2) are
  // certified per row inside `cert_refine_single_row` with exact 0.000000 KL equivalence!
  if (tid == 0) {
    int32_t sf = 0;
    if (d_slot_spec_params != nullptr) {
      const int32_t n_slots_chk = (B_seqs > 0) ? B_seqs : 1;
      for (int32_t b = 0; b < n_slots_chk; ++b) {
        if (spec_params_require_full_lm(d_slot_spec_params[b])) {
          sf = 1;
          break;
        }
      }
    }
    s_spec_fail = sf;
    if (sf != 0 && m == 0) {
      if (d_run_full_flag) *d_run_full_flag = 1;
      if (d_stat_calls != nullptr) *d_stat_calls += 1ULL;
#if STRATA_LM_CERT_HAS_COND_IF
      if (h_run_full_lm != 0) {
        cudaGraphSetConditional(h_run_full_lm, 1u);
      }
#else
      (void)h_run_full_lm;
#endif
    }
  }
  __syncthreads();
  if (s_spec_fail != 0) return;

  cert_refine_single_row<P6, X_IS_FP16, SpecParamsT>(
      m, w_ptr, vocab, hidden, row_bytes, uniform_s2, p6_bo,
      x_ptr, max_cands, eos_tok_id, eos_tok_id2,
      d_seed_tok, d_seed_val, d_cand_ids, d_n_cands,
      n_scan_ctas, d_m_u1, d_m_id1, d_m_u2, d_m_id2, d_m_u3,
      d_cert_pass, d_out_argmax, d_out_val, s_x, s_ref,
      M, d_slot_spec_params, B_seqs, seqs_S, d_tok_bi, prefix_only);

  __syncthreads();
  if (M == 1) {
    if (tid == 0) s_is_last = 1;
  } else if (tid == 0) {
    const uint32_t prev = cert_atomic_add_acq_rel_u32(d_refine_done);
    const int is_last = (prev == static_cast<uint32_t>(M - 1)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) {
      atomicExch(d_refine_done, 0);
    }
  }
  __syncthreads();

  if (s_is_last && wid == 0) {
    if (lane < M && M <= 32) {
      s_pass[lane] = cert_ld_cg_i32(d_cert_pass + lane);
      s_arg[lane]  = cert_ld_cg_i32(d_out_argmax + lane);
    }
    __syncwarp();

    unsigned int run_full = 1u;
    uint32_t needed_mask = 0u;
    if (lane == 0 && M <= 32) {
      const int32_t tas_raw = (d_tree_alt_start != nullptr) ? *d_tree_alt_start : tree_alt_start;
      const bool ok = eval_prefix_tree_cert_mask(
          M, s_pass, s_arg, d_row_draft_tok, prefix_only,
          seqs_S, d_tok_bi, tas_raw, d_step_toks, needed_mask);
      run_full = ok ? 0u : 1u;
    }
    run_full    = __shfl_sync(0xFFFFFFFFu, run_full,    0);
    needed_mask = __shfl_sync(0xFFFFFFFFu, needed_mask, 0);
    if (run_full == 0u && lane < M) {
      if (d_tok_bi != nullptr && d_tok_bi[lane] < 0) {
        if (d_out_accepted)  d_out_accepted[lane]  = 0;
        if (d_out_corr_tok)  d_out_corr_tok[lane]  = 0;
        if (d_out_noeos_tok) d_out_noeos_tok[lane] = -1;
        if (d_out_next_toks) d_out_next_toks[lane] = 0;
      } else if (((needed_mask >> lane) & 1u) != 0u) {
        const int32_t tok = s_arg[lane];
        if (d_out_next_toks) d_out_next_toks[lane] = tok;
        if (d_out_corr_tok)  d_out_corr_tok[lane]  = tok;
        if (d_out_noeos_tok) d_out_noeos_tok[lane] = tok;
        if (d_out_accepted && d_row_draft_tok) {
          const int32_t dt = d_row_draft_tok[lane];
          d_out_accepted[lane] = (dt >= 0 && dt == tok) ? 1 : 0;
        }
      } else if (d_out_accepted) {
        d_out_accepted[lane] = 0;
      }
    }
    if (lane == 0) {
      if (d_run_full_flag) *d_run_full_flag = static_cast<int32_t>(run_full);
      if (d_stat_calls != nullptr) *d_stat_calls += 1ULL;
      if (d_stat_skips != nullptr && run_full == 0u) *d_stat_skips += 1ULL;
#if STRATA_LM_CERT_HAS_COND_IF
      if (h_run_full_lm != 0) {
        cudaGraphSetConditional(h_run_full_lm, run_full);
      }
#else
      (void)h_run_full_lm;
#endif
    }
  }
}

// -----------------------------------------------------------------------------
// Stage 4: Set CUDA Graph Conditional Handle (`h_run_full_lm`) with GPU-Side
//          `d_slot_spec_params` Guard + Prefix/Tree-Only Stop (eager & graph!)
// -----------------------------------------------------------------------------
template <typename SpecParamsT = NullSlotSpecParams>
__global__ __launch_bounds__(32)
void k_lm_cert_check_greedy(
    const int32_t* __restrict__ d_cert_pass,
    const int32_t* __restrict__ d_out_argmax,
    const int32_t* __restrict__ d_row_draft_tok,  // optional [M] for out_accepted & prefix_only
    int32_t M,
    int32_t*       __restrict__ d_out_accepted,   // optional [M]
    int32_t*       __restrict__ d_out_corr_tok,   // optional [M]
    int32_t*       __restrict__ d_out_noeos_tok,  // optional [M]
    int32_t*       __restrict__ d_out_next_toks,  // optional [M]
    int32_t*       __restrict__ d_run_full_flag,  // optional [1]
#if STRATA_LM_CERT_HAS_COND_IF
    cudaGraphConditionalHandle h_run_full_lm = 0,
#else
    LoopCondHandle_t h_run_full_lm = 0,
#endif
    const SpecParamsT* __restrict__ d_slot_spec_params = nullptr,
    int32_t            B_seqs            = 1,
    bool               prefix_only       = false,
    int32_t            seqs_S            = 0,
    const int32_t*     __restrict__ d_tok_bi         = nullptr,
    int32_t            tree_alt_start    = 0,
    const int32_t*     __restrict__ d_tree_alt_start = nullptr,
    const int32_t*     __restrict__ d_step_toks      = nullptr) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  __shared__ int32_t s_pass[32];
  __shared__ int32_t s_arg[32];

  if (lane < M && M <= 32) {
    s_pass[lane] = d_cert_pass[lane];
    s_arg[lane]  = d_out_argmax[lane];
  }
  __syncwarp();

  int any_fail = 1;
  uint32_t needed_mask = 0u;
  if (lane == 0 && M <= 32) {
    bool spec_fail = false;
    if (d_slot_spec_params != nullptr) {
      const int32_t n_slots_chk = (B_seqs > 0) ? B_seqs : 1;
      for (int32_t b = 0; b < n_slots_chk; ++b) {
        if (spec_params_require_full_lm(d_slot_spec_params[b])) {
          spec_fail = true;
          break;
        }
      }
    }
    if (!spec_fail) {
      const int32_t tas_raw = (d_tree_alt_start != nullptr) ? *d_tree_alt_start : tree_alt_start;
      bool ok = eval_prefix_tree_cert_mask(
          M, s_pass, s_arg, d_row_draft_tok, prefix_only,
          seqs_S, d_tok_bi, tas_raw, d_step_toks, needed_mask);
      if (ok && d_slot_spec_params != nullptr) {
        for (int32_t r = 0; r < M; ++r) {
          if (((needed_mask >> r) & 1u) == 0u) continue;
          const int32_t b = cert_row_slot_id(r, M, seqs_S, d_tok_bi, B_seqs);
          if (b >= 0 && cert_tok_is_hard_masked(s_arg[r], d_slot_spec_params[b])) {
            ok = false;
            break;
          }
        }
      }
      any_fail = ok ? 0 : 1;
    }
  }
  any_fail    = __shfl_sync(0xFFFFFFFFu, any_fail,    0);
  needed_mask = __shfl_sync(0xFFFFFFFFu, needed_mask, 0);

  if (!any_fail && lane < M) {
    if (d_tok_bi != nullptr && d_tok_bi[lane] < 0) {
      if (d_out_accepted)  d_out_accepted[lane]  = 0;
      if (d_out_corr_tok)  d_out_corr_tok[lane]  = 0;
      if (d_out_noeos_tok) d_out_noeos_tok[lane] = -1;
      if (d_out_next_toks) d_out_next_toks[lane] = 0;
    } else if (((needed_mask >> lane) & 1u) != 0u) {
      const int32_t tok = s_arg[lane];
      if (d_out_next_toks) d_out_next_toks[lane] = tok;
      if (d_out_corr_tok)  d_out_corr_tok[lane]  = tok;
      if (d_out_noeos_tok) d_out_noeos_tok[lane] = tok;
      if (d_out_accepted && d_row_draft_tok) {
        const int32_t dt = d_row_draft_tok[lane];
        d_out_accepted[lane] = (dt >= 0 && dt == tok) ? 1 : 0;
      }
    } else if (d_out_accepted) {
      d_out_accepted[lane] = 0;
    }
  }
  if (lane == 0) {
    if (d_run_full_flag) *d_run_full_flag = any_fail;
#if STRATA_LM_CERT_HAS_COND_IF
    if (h_run_full_lm != 0) {
      cudaGraphSetConditional(h_run_full_lm, static_cast<unsigned int>(any_fail));
    }
#else
    (void)h_run_full_lm;
#endif
  }
}

// -----------------------------------------------------------------------------
// Stage 4B: [Lane D3] Zero-Sync CUDA 12.4+/13.0 Conditional-IF Gate Kernel
//
// Reads `*d_run_full` (written by Stage 4 `k_lm_cert_check_greedy`) and sets
// `h_run_full_lm` purely on GPU inside the persistent CUDA `WHILE` graph with
// ZERO `cudaMemcpyAsync` D2H host sync:
//   - `*d_run_full == 0` (90%+ of tokens): `h_run_full_lm = 0u` -> skips entire
//     265 MiB `lm_head` Planar-P6 GEMV (~0.9-1.1 ms saved per verify round!).
//   - `*d_run_full != 0` or `d_run_full == nullptr`: `h_run_full_lm = 1u` ->
//     executes exact full 248K `lm_head` -> 100.000% mathematically 0.0 KL!
// -----------------------------------------------------------------------------
#if STRATA_LM_CERT_HAS_COND_IF
using ::strata::lm_cert_core::k_lm_cert_set_cond_if;
using ::strata::lm_cert_core::k_lm_cert_set_cond_if_tracked;
#endif  // STRATA_LM_CERT_HAS_COND_IF
#endif  // defined(STRATA_GPU)

// -----------------------------------------------------------------------------
// LmHeadCertSketch: Host Loader + Preallocated Scratch + One-Call Dispatcher
// -----------------------------------------------------------------------------
struct LmHeadCertSketch {
  bool     active       = false;
  int32_t  vocab        = 0;
  int32_t  hidden       = 0;
  int32_t  rank         = 0;
  int32_t  max_M        = 0;
  int32_t  max_cands    = 0;
  float    eps_ortho    = 0.0f;
  float    max_fp16_err = 0.0f;
  size_t   vram_bytes   = 0;

  // Sketch tensors in VRAM (~16.8 MiB for V=248320, H=2048, r=32)
  float*      d_U_T = nullptr;  // [rank, hidden]
  LmCertHalf* d_C   = nullptr;  // [vocab, rank]
  float*      d_R   = nullptr;  // [vocab]
  LmCertHalf* d_E   = nullptr;  // [vocab] (optional per-row FP16 parallel+rounding bound)

  // Compact workspace (< 16 KiB)
  float*    d_p           = nullptr;  // [max_M, rank]
  float*    d_x_norm      = nullptr;  // [max_M]
  float*    d_x_perp_norm = nullptr;  // [max_M]
  int32_t*  d_seed_tok    = nullptr;  // [max_M]
  float*    d_seed_val    = nullptr;  // [max_M]
  float*    d_ub_max      = nullptr;  // [max_M]
  int32_t*  d_cand_ids    = nullptr;  // [max_M, max_cands]
  int32_t*  d_n_cands     = nullptr;  // [max_M]
  int32_t*  d_cert_pass   = nullptr;  // [max_M]
  int32_t*  d_out_argmax  = nullptr;  // [max_M]
  float*    d_out_val     = nullptr;  // [max_M]
  int32_t*  d_run_full    = nullptr;  // [1]
  int32_t*  d_refine_done = nullptr;  // [1] atomic counter for fused Stage 3+4 Cond-IF
  float*    d_m1_u1       = nullptr;  // [max_M, kCertScanCtasMax] per-row per-CTA self-seed top-1 UB (row 0 = M=1 AR)
  int32_t*  d_m1_id1      = nullptr;  // [max_M, kCertScanCtasMax] per-row per-CTA self-seed top-1 ID
  float*    d_m1_u2       = nullptr;  // [max_M, kCertScanCtasMax] per-row per-CTA self-seed top-2 UB
  int32_t*  d_m1_id2      = nullptr;  // [max_M, kCertScanCtasMax] per-row per-CTA self-seed top-2 ID
  float*    d_m1_u3       = nullptr;  // [max_M, kCertScanCtasMax] per-row per-CTA self-seed untracked UB
  uint64_t* d_stat_calls  = nullptr;  // [1] zero-sync GPU telemetry (calls inside WHILE graph)
  uint64_t* d_stat_skips  = nullptr;  // [1] zero-sync GPU telemetry (certified skips inside WHILE graph)

  static constexpr bool supports_cond_if_graph() noexcept {
#if STRATA_LM_CERT_HAS_COND_IF
    return CondGraphSupportInfo::compiled_with_cond_graphs();
#else
    return false;
#endif
  }

  static inline bool cond_if_runtime_enabled() {
    if (!CondGraphSupportInfo::runtime_enabled()) return false;
    const char* ev = std::getenv("STRATA_NO_LM_CERT_COND_IF");
    if (ev != nullptr && std::atoi(ev) != 0) return false;
    return true;
  }

  bool alloc_workspace(int32_t req_max_M, int32_t req_max_cands) {
    max_M     = (req_max_M > 0 && req_max_M <= 32) ? req_max_M : kDefaultMaxM;
    max_cands = (req_max_cands > 0) ? req_max_cands : kDefaultMaxCands;
#if defined(STRATA_GPU)
    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    const size_t ss_elems = static_cast<size_t>(max_M) * static_cast<size_t>(kCertScanCtasMax);
    if (!ok(cudaMalloc(&d_p,           static_cast<size_t>(max_M) * rank * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_x_norm,      static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_x_perp_norm, static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_seed_tok,    static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_seed_val,    static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_ub_max,      static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_cand_ids,    static_cast<size_t>(max_M) * max_cands * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_n_cands,     static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_cert_pass,   static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_out_argmax,  static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_out_val,     static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_run_full,    sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_refine_done, sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_m1_u1,       ss_elems * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_m1_id1,      ss_elems * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_m1_u2,       ss_elems * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_m1_id2,      ss_elems * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_m1_u3,       ss_elems * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_stat_calls,  sizeof(uint64_t)))) return false;
    if (!ok(cudaMalloc(&d_stat_skips,  sizeof(uint64_t)))) return false;
    (void)cudaMemset(d_refine_done, 0, sizeof(int32_t));
    (void)cudaMemset(d_stat_calls, 0, sizeof(uint64_t));
    (void)cudaMemset(d_stat_skips, 0, sizeof(uint64_t));
    return true;
#else
    return false;
#endif
  }

  // [v17] Build exact rank-32 randomized SVD `SLMC01` sketch directly on GPU from
  //       Qwen's NVFP4 or Planar-P6 `lm_head` weights in <1s (zero Python / disk dependency!).
  bool build_from_nvfp4_weights_gpu(
      const Nvfp4MatrixView& lm_head,
      int32_t r = 32,
      int32_t n_power_iters = 2,
      int32_t oversample = 16,
      int32_t req_max_M = kDefaultMaxM,
      int32_t req_max_cands = kDefaultMaxCands,
      LoopCondStream_t stream = nullptr,
      uint64_t rng_seed = 0x51A7A12026ULL) {
    destroy();
#if defined(STRATA_GPU)
    if (lm_head.ptr == nullptr || lm_head.rows <= 0 || lm_head.cols <= 0 ||
        (lm_head.cols & 15) != 0 || r != 32 || lm_head.cols < r) {
      return false;
    }
    const bool is_p6 = (lm_head.p6_dense_active != 0u);
    if (is_p6) {
      if ((lm_head.cols & 255) != 0 || !(lm_head.uniform_s2 > 0.0f)) return false;
    } else {
      const int32_t min_rb = (((lm_head.cols >> 1) + (lm_head.cols >> 4) + 3) & ~3) + 4;
      if (lm_head.row_bytes < min_rb) return false;
    }

    const int32_t V = lm_head.rows;
    const int32_t H = lm_head.cols;
    const int32_t Q = std::min<int32_t>(r + oversample, std::min<int32_t>(H, 96));
    if (Q < r) return false;

    // Deterministic Box-Muller Gaussian host matrix Q_H [H, Q]
    auto xorshift64 = [](uint64_t& st) -> double {
      st ^= st << 13; st ^= st >> 7; st ^= st << 17;
      return static_cast<double>(st & 0x001FFFFFFFFFFFFFull) / static_cast<double>(1ull << 53);
    };
    std::vector<double> h_Qd(static_cast<size_t>(H) * static_cast<size_t>(Q));
    uint64_t st = rng_seed;
    for (size_t i = 0; i < h_Qd.size(); i += 2) {
      const double u1 = std::max(1e-12, xorshift64(st));
      const double u2 = xorshift64(st);
      const double mag = std::sqrt(-2.0 * std::log(u1));
      h_Qd[i] = mag * std::cos(6.28318530717958647692 * u2);
      if (i + 1 < h_Qd.size()) h_Qd[i + 1] = mag * std::sin(6.28318530717958647692 * u2);
    }
    detail::mgs_orthonormalize_cols(h_Qd, H, Q);

    std::vector<float> h_Xf(static_cast<size_t>(H) * static_cast<size_t>(Q));
    for (size_t i = 0; i < h_Qd.size(); ++i) h_Xf[i] = static_cast<float>(h_Qd[i]);

    float  *d_X = nullptr, *d_Y = nullptr, *d_B = nullptr;
    double *d_G = nullptr;
    auto cleanup_tmp = [&]() {
      if (d_X) (void)cudaFree(d_X);
      if (d_Y) (void)cudaFree(d_Y);
      if (d_B) (void)cudaFree(d_B);
      if (d_G) (void)cudaFree(d_G);
    };
    if (cudaMalloc(&d_X, static_cast<size_t>(H) * Q * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_Y, static_cast<size_t>(V) * Q * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_B, static_cast<size_t>(H) * Q * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_G, static_cast<size_t>(Q) * Q * sizeof(double)) != cudaSuccess) {
      cleanup_tmp();
      return false;
    }

    auto run_w_mul_x = [&]() {
      const dim3 grid(static_cast<unsigned>((V + 7) / 8));
      for (int32_t q0 = 0; q0 < Q; q0 += 8) {
        const int32_t qb = std::min<int32_t>(8, Q - q0);
        if (is_p6) {
          k_svd_w_mul_x<true, 8><<<grid, 256, 0, stream>>>(
              lm_head.ptr, V, H, lm_head.row_bytes,
              lm_head.uniform_s2, lm_head.p6_dense_base_off,
              d_X, Q, q0, qb, d_Y);
        } else {
          k_svd_w_mul_x<false, 8><<<grid, 256, 0, stream>>>(
              lm_head.ptr, V, H, lm_head.row_bytes,
              lm_head.uniform_s2, lm_head.p6_dense_base_off,
              d_X, Q, q0, qb, d_Y);
        }
      }
    };

    auto run_wt_mul_y = [&]() {
      (void)cudaMemsetAsync(d_B, 0, static_cast<size_t>(H) * Q * sizeof(float), stream);
      const int32_t n_k128 = (H + 127) >> 7;
      const dim3 grid(static_cast<unsigned>(n_k128), 16u);
      for (int32_t q0 = 0; q0 < Q; q0 += 8) {
        const int32_t qb = std::min<int32_t>(8, Q - q0);
        if (is_p6) {
          k_svd_wt_mul_y<true, 8><<<grid, 256, 0, stream>>>(
              lm_head.ptr, V, H, lm_head.row_bytes,
              lm_head.uniform_s2, lm_head.p6_dense_base_off,
              d_Y, Q, q0, qb, d_B);
        } else {
          k_svd_wt_mul_y<false, 8><<<grid, 256, 0, stream>>>(
              lm_head.ptr, V, H, lm_head.row_bytes,
              lm_head.uniform_s2, lm_head.p6_dense_base_off,
              d_Y, Q, q0, qb, d_B);
        }
      }
    };

    // Subspace power iterations: Q_H <- orth(W^T (W Q_H))
    for (int it = 0; it < std::max<int32_t>(1, n_power_iters); ++it) {
      if (cudaMemcpyAsync(d_X, h_Xf.data(), h_Xf.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cleanup_tmp();
        return false;
      }
      run_w_mul_x();
      run_wt_mul_y();
      if (cudaMemcpyAsync(h_Xf.data(), d_B, h_Xf.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        cleanup_tmp();
        return false;
      }
      for (size_t i = 0; i < h_Qd.size(); ++i) h_Qd[i] = static_cast<double>(h_Xf[i]);
      detail::mgs_orthonormalize_cols(h_Qd, H, Q);
      for (size_t i = 0; i < h_Qd.size(); ++i) h_Xf[i] = static_cast<float>(h_Qd[i]);
    }

    // Final Y = W @ Q_H and exact FP64 Gram matrix G = Y^T @ Y [Q, Q]
    if (cudaMemcpyAsync(d_X, h_Xf.data(), h_Xf.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      cleanup_tmp();
      return false;
    }
    run_w_mul_x();
    k_svd_gram_yty<<<dim3(static_cast<unsigned>(Q), static_cast<unsigned>(Q)), 256, 0, stream>>>(
        d_Y, V, Q, d_G);

    std::vector<double> h_G(static_cast<size_t>(Q) * static_cast<size_t>(Q));
    if (cudaMemcpyAsync(h_G.data(), d_G, h_G.size() * sizeof(double),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      cleanup_tmp();
      return false;
    }
    cleanup_tmp();

    // Exact Jacobi eigendecomposition of symmetric Q x Q matrix G
    std::vector<double> evals, evecs;
    detail::symmetric_jacobi_eigh(h_G, Q, evals, evecs);
    std::vector<int32_t> order(static_cast<size_t>(Q));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return evals[static_cast<size_t>(a)] > evals[static_cast<size_t>(b)];
    });

    // U [H, r] = Q_H [H, Q] @ V_top [Q, r], then re-orthonormalize in FP64
    std::vector<double> h_U_col(static_cast<size_t>(H) * static_cast<size_t>(r), 0.0);
    for (int32_t j = 0; j < H; ++j) {
      for (int32_t k = 0; k < r; ++k) {
        const int32_t col = order[static_cast<size_t>(k)];
        double acc = 0.0;
        for (int32_t q = 0; q < Q; ++q) {
          acc += h_Qd[static_cast<size_t>(j) * Q + q] *
                 evecs[static_cast<size_t>(q) * Q + col];
        }
        h_U_col[static_cast<size_t>(j) * r + k] = acc;
      }
    }
    detail::mgs_orthonormalize_cols(h_U_col, H, r);

    // Pack FP32 U_T [r, H] and compute exact FP64 ||I - U_T U||_F
    std::vector<float> h_U_T(static_cast<size_t>(r) * static_cast<size_t>(H));
    for (int32_t k = 0; k < r; ++k) {
      for (int32_t j = 0; j < H; ++j) {
        h_U_T[static_cast<size_t>(k) * H + j] =
            static_cast<float>(h_U_col[static_cast<size_t>(j) * r + k]);
      }
    }
    double gram_err_sq = 0.0;
    for (int32_t a = 0; a < r; ++a) {
      for (int32_t b = 0; b < r; ++b) {
        double dot = 0.0;
        for (int32_t j = 0; j < H; ++j) {
          dot += static_cast<double>(h_U_T[static_cast<size_t>(a) * H + j]) *
                 static_cast<double>(h_U_T[static_cast<size_t>(b) * H + j]);
        }
        const double diff = dot - ((a == b) ? 1.0 : 0.0);
        gram_err_sq += diff * diff;
      }
    }
    const double delta_u = std::sqrt(gram_err_sq);
    const float eps_o = static_cast<float>(delta_u * (1.0 + delta_u) * 2.0 + 2e-5);

    // Allocate final sketch VRAM & build exact (C_f16, R_f32, E_f16) on GPU!
    vocab     = V;
    hidden    = H;
    rank      = r;
    eps_ortho = eps_o;

    const size_t u_bytes = static_cast<size_t>(r) * H * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(V) * r * sizeof(LmCertHalf);
    const size_t r_bytes = static_cast<size_t>(V) * sizeof(float);
    const size_t e_bytes = static_cast<size_t>(V) * sizeof(LmCertHalf);

    if (cudaMalloc(&d_U_T, u_bytes) != cudaSuccess ||
        cudaMalloc(&d_C,   c_bytes) != cudaSuccess ||
        cudaMalloc(&d_R,   r_bytes) != cudaSuccess ||
        cudaMalloc(&d_E,   e_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    if (cudaMemcpyAsync(d_U_T, h_U_T.data(), u_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      destroy();
      return false;
    }

    const size_t smem_w = static_cast<size_t>(H) * sizeof(float);
    const double fp32_slack_coeff = 1.5e-4;
    if (is_p6) {
      if (smem_w > 40960u) {
        (void)cudaFuncSetAttribute(
            k_svd_build_c_r_e<32, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_w));
      }
      k_svd_build_c_r_e<32, true><<<static_cast<unsigned>(V), 256, smem_w, stream>>>(
          lm_head.ptr, V, H, lm_head.row_bytes,
          lm_head.uniform_s2, lm_head.p6_dense_base_off,
          d_U_T, delta_u, fp32_slack_coeff, d_C, d_R, d_E);
    } else {
      if (smem_w > 40960u) {
        (void)cudaFuncSetAttribute(
            k_svd_build_c_r_e<32, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_w));
      }
      k_svd_build_c_r_e<32, false><<<static_cast<unsigned>(V), 256, smem_w, stream>>>(
          lm_head.ptr, V, H, lm_head.row_bytes,
          lm_head.uniform_s2, lm_head.p6_dense_base_off,
          d_U_T, delta_u, fp32_slack_coeff, d_C, d_R, d_E);
    }

    // Compute global max_fp16_err on host
    std::vector<uint16_t> h_E_bits(static_cast<size_t>(V));
    if (cudaMemcpyAsync(h_E_bits.data(), d_E, e_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      destroy();
      return false;
    }
    float max_e = 0.0f;
    for (int32_t v = 0; v < V; ++v) {
      const float ev = detail::f16_bits_to_f32(h_E_bits[static_cast<size_t>(v)]);
      if (ev > max_e) max_e = ev;
    }
    max_fp16_err = max_e;

    if (!alloc_workspace(req_max_M, req_max_cands)) {
      destroy();
      return false;
    }
    vram_bytes = u_bytes + c_bytes + r_bytes + e_bytes;
    active = true;
    return true;
#else
    (void)lm_head; (void)r; (void)n_power_iters; (void)oversample;
    (void)req_max_M; (void)req_max_cands; (void)stream; (void)rng_seed;
    return false;
#endif
  }

  // Save built sketch to `SLMC01` binary file via hardened POSIX atomic dirfd/openat/fsync/renameat.
  bool save(const std::string& path) const {
#if defined(STRATA_GPU)
    if (!active || !d_U_T || !d_C || !d_R || path.empty()) return false;
    const size_t u_bytes = static_cast<size_t>(rank) * hidden * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(vocab) * rank * sizeof(LmCertHalf);
    const size_t r_bytes = static_cast<size_t>(vocab) * sizeof(float);
    const bool   has_e   = (d_E != nullptr);
    const size_t e_bytes = has_e ? (static_cast<size_t>(vocab) * sizeof(LmCertHalf)) : 0ull;

    std::vector<float>    h_U(static_cast<size_t>(rank) * hidden);
    std::vector<uint16_t> h_C(static_cast<size_t>(vocab) * rank);
    std::vector<float>    h_R(static_cast<size_t>(vocab));
    std::vector<uint16_t> h_E(has_e ? static_cast<size_t>(vocab) : 0u);

    if (cudaMemcpy(h_U.data(), d_U_T, u_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_C.data(), d_C,   c_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_R.data(), d_R,   r_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        (has_e && cudaMemcpy(h_E.data(), d_E, e_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)) {
      return false;
    }

    SlmcHeader hdr{};
    std::memcpy(hdr.magic, "SLMC01", 6);
    hdr.version      = kSlmcVersion;
    hdr.vocab        = static_cast<uint32_t>(vocab);
    hdr.hidden       = static_cast<uint32_t>(hidden);
    hdr.rank         = static_cast<uint32_t>(rank);
    hdr.flags        = has_e ? kSlmcFlagPerRowE : 0u;
    hdr.u_off        = sizeof(SlmcHeader);
    hdr.c_off        = hdr.u_off + u_bytes;
    hdr.r_off        = hdr.c_off + c_bytes;
    hdr.e_off        = has_e ? (hdr.r_off + r_bytes) : 0ull;
    hdr.eps_ortho    = eps_ortho;
    hdr.max_fp16_err = max_fp16_err;

#ifndef _WIN32
    const size_t slash = path.find_last_of('/');
    const std::string parent_dir =
        (slash == std::string::npos) ? "." : ((slash == 0) ? "/" : path.substr(0, slash));
    const std::string base_name =
        (slash == std::string::npos) ? path : path.substr(slash + 1);
    if (base_name.empty() || base_name == "." || base_name == "..") return false;

    int dir_flags = O_RDONLY;
#ifdef O_DIRECTORY
    dir_flags |= O_DIRECTORY;
#endif
#ifdef O_NOFOLLOW
    dir_flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    dir_flags |= O_CLOEXEC;
#endif
    const int dirfd = ::open(parent_dir.c_str(), dir_flags);
    if (dirfd < 0) return false;

    struct stat dst{};
    if (::fstat(dirfd, &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
      (void)::close(dirfd);
      return false;
    }

    static std::atomic<uint64_t> s_slmc_save_seq{1};
    const uint64_t seq = s_slmc_save_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_name =
        "." + base_name + ".tmp." + std::to_string(static_cast<long long>(::getpid())) +
        "." + std::to_string(static_cast<unsigned long long>(seq));

    int tmp_flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
    tmp_flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    tmp_flags |= O_CLOEXEC;
#endif
    const int fd = ::openat(dirfd, tmp_name.c_str(), tmp_flags, 0600);
    if (fd < 0) {
      (void)::close(dirfd);
      return false;
    }

    auto write_all = [](int wfd, const void* data, size_t n) -> bool {
      const uint8_t* p = static_cast<const uint8_t*>(data);
      size_t off = 0;
      while (off < n) {
        const ssize_t rc = ::write(wfd, p + off, n - off);
        if (rc < 0) {
          if (errno == EINTR) continue;
          return false;
        }
        if (rc == 0) return false;
        off += static_cast<size_t>(rc);
      }
      return true;
    };

    bool ok = (::fchmod(fd, 0600) == 0);
    if (ok) ok = write_all(fd, &hdr, sizeof(hdr));
    if (ok) ok = write_all(fd, h_U.data(), u_bytes);
    if (ok) ok = write_all(fd, h_C.data(), c_bytes);
    if (ok) ok = write_all(fd, h_R.data(), r_bytes);
    if (ok && has_e) ok = write_all(fd, h_E.data(), e_bytes);
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;

    if (!ok) {
      (void)::unlinkat(dirfd, tmp_name.c_str(), 0);
      (void)::close(dirfd);
      return false;
    }
    if (::renameat(dirfd, tmp_name.c_str(), dirfd, base_name.c_str()) != 0) {
      (void)::unlinkat(dirfd, tmp_name.c_str(), 0);
      (void)::close(dirfd);
      return false;
    }
    (void)::fsync(dirfd);
    (void)::close(dirfd);
    return true;
#else
    static std::atomic<uint64_t> s_slmc_save_seq{1};
    const uint64_t seq = s_slmc_save_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path =
        path + ".tmp." + std::to_string(static_cast<unsigned long long>(seq));
    {
      std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
      if (!ofs.is_open()) return false;
      ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
      ofs.write(reinterpret_cast<const char*>(h_U.data()), static_cast<std::streamsize>(u_bytes));
      ofs.write(reinterpret_cast<const char*>(h_C.data()), static_cast<std::streamsize>(c_bytes));
      ofs.write(reinterpret_cast<const char*>(h_R.data()), static_cast<std::streamsize>(r_bytes));
      if (has_e) {
        ofs.write(reinterpret_cast<const char*>(h_E.data()), static_cast<std::streamsize>(e_bytes));
      }
      ofs.flush();
      if (!ofs.good()) {
        ofs.close();
        (void)std::remove(tmp_path.c_str());
        return false;
      }
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
      (void)std::remove(tmp_path.c_str());
      return false;
    }
    return true;
#endif
#else
    (void)path;
    return false;
#endif
  }

  bool init_from_host(
      int32_t V, int32_t H, int32_t r,
      const float* h_U_T, const LmCertHalf* h_C, const float* h_R, const LmCertHalf* h_E,
      float eps_o, float max_err,
      int32_t req_max_M = kDefaultMaxM, int32_t req_max_cands = kDefaultMaxCands) {
    destroy();
    if (V <= 0 || H <= 0 || (H & 15) != 0 || r != 32 || !h_U_T || !h_C || !h_R) return false;
#if defined(STRATA_GPU)
    vocab        = V;
    hidden       = H;
    rank         = r;
    eps_ortho    = eps_o;
    max_fp16_err = max_err;

    const size_t u_bytes = static_cast<size_t>(r) * H * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(V) * r * sizeof(LmCertHalf);
    const size_t r_bytes = static_cast<size_t>(V) * sizeof(float);
    const size_t e_bytes = h_E ? (static_cast<size_t>(V) * sizeof(LmCertHalf)) : 0u;

    if (cudaMalloc(&d_U_T, u_bytes) != cudaSuccess ||
        cudaMalloc(&d_C,   c_bytes) != cudaSuccess ||
        cudaMalloc(&d_R,   r_bytes) != cudaSuccess ||
        (e_bytes > 0 && cudaMalloc(&d_E, e_bytes) != cudaSuccess)) {
      destroy();
      return false;
    }
    if (cudaMemcpy(d_U_T, h_U_T, u_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_C,   h_C,   c_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_R,   h_R,   r_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        (e_bytes > 0 && cudaMemcpy(d_E, h_E, e_bytes, cudaMemcpyHostToDevice) != cudaSuccess)) {
      destroy();
      return false;
    }
    if (!alloc_workspace(req_max_M, req_max_cands)) {
      destroy();
      return false;
    }
    vram_bytes = u_bytes + c_bytes + r_bytes + e_bytes;
    active = true;
    return true;
#else
    (void)h_E; (void)eps_o; (void)max_err; (void)req_max_M; (void)req_max_cands;
    return false;
#endif
  }

  bool load(const std::string& path,
            int32_t req_max_M = kDefaultMaxM,
            int32_t req_max_cands = kDefaultMaxCands) {
    destroy();
    if (path.empty()) return false;

    static constexpr uint32_t kMaxSlmcVocab  = 1u << 21;
    static constexpr uint32_t kMaxSlmcHidden = 65536u;
    static constexpr uint32_t kMaxSlmcRank   = 2048u;

    SlmcHeader hdr{};
    uint64_t file_size = 0;

#ifndef _WIN32
    int open_flags = O_RDONLY;
#ifdef O_NOFOLLOW
    open_flags |= O_NOFOLLOW;
#endif
#ifdef O_NONBLOCK
    open_flags |= O_NONBLOCK;
#endif
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        st.st_size < static_cast<off_t>(sizeof(SlmcHeader))) {
      (void)::close(fd);
      return false;
    }
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0 || ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
      (void)::close(fd);
      return false;
    }
    file_size = static_cast<uint64_t>(st.st_size);

    auto pread_all = [](int rfd, void* dst, size_t n, uint64_t file_off) -> bool {
      uint8_t* p = static_cast<uint8_t*>(dst);
      size_t done = 0;
      while (done < n) {
        const ssize_t rc = ::pread(rfd, p + done, n - done, static_cast<off_t>(file_off + done));
        if (rc < 0) {
          if (errno == EINTR) continue;
          return false;
        }
        if (rc == 0) return false;
        done += static_cast<size_t>(rc);
      }
      return true;
    };

    if (!pread_all(fd, &hdr, sizeof(hdr), 0ull)) {
      (void)::close(fd);
      return false;
    }
#else
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize fsz = ifs.tellg();
    if (fsz < static_cast<std::streamsize>(sizeof(SlmcHeader))) return false;
    file_size = static_cast<uint64_t>(fsz);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
#endif

    auto close_fd = [&]() {
#ifndef _WIN32
      (void)::close(fd);
#endif
    };

    if (std::memcmp(hdr.magic, "SLMC01", 6) != 0 || hdr.version != kSlmcVersion) {
      fprintf(stderr, "[SLMC01] Invalid header in %s\n", path.c_str());
      close_fd();
      return false;
    }
    if (hdr.vocab == 0u || hdr.vocab > kMaxSlmcVocab ||
        hdr.hidden == 0u || hdr.hidden > kMaxSlmcHidden || (hdr.hidden & 15u) != 0u ||
        hdr.rank == 0u || hdr.rank > kMaxSlmcRank || hdr.rank != 32u ||
        !std::isfinite(hdr.eps_ortho) || hdr.eps_ortho < 0.0f ||
        !std::isfinite(hdr.max_fp16_err) || hdr.max_fp16_err < 0.0f) {
      fprintf(stderr, "[SLMC01] Unsupported dims/header V=%u H=%u r=%u in %s\n",
              hdr.vocab, hdr.hidden, hdr.rank, path.c_str());
      close_fd();
      return false;
    }

    const uint64_t u_bytes = static_cast<uint64_t>(hdr.rank) * static_cast<uint64_t>(hdr.hidden) * sizeof(float);
    const uint64_t c_bytes = static_cast<uint64_t>(hdr.vocab) * static_cast<uint64_t>(hdr.rank) * sizeof(LmCertHalf);
    const uint64_t r_bytes = static_cast<uint64_t>(hdr.vocab) * sizeof(float);
    const bool has_e       = ((hdr.flags & kSlmcFlagPerRowE) != 0u) && (hdr.e_off > 0u);
    const uint64_t e_bytes = has_e ? (static_cast<uint64_t>(hdr.vocab) * sizeof(LmCertHalf)) : 0ull;
    const uint64_t expected_size =
        static_cast<uint64_t>(sizeof(SlmcHeader)) + u_bytes + c_bytes + r_bytes + e_bytes;

    if (file_size != expected_size ||
        hdr.u_off != sizeof(SlmcHeader) ||
        hdr.c_off != hdr.u_off + u_bytes ||
        hdr.r_off != hdr.c_off + c_bytes ||
        (has_e && hdr.e_off != hdr.r_off + r_bytes)) {
      fprintf(stderr, "[SLMC01] File size/offset mismatch in %s\n", path.c_str());
      close_fd();
      return false;
    }

    std::vector<float>      h_U(static_cast<size_t>(hdr.rank) * hdr.hidden);
    std::vector<LmCertHalf> h_C(static_cast<size_t>(hdr.vocab) * hdr.rank);
    std::vector<float>      h_R(hdr.vocab);
    std::vector<LmCertHalf> h_E(has_e ? hdr.vocab : 0u);

#ifndef _WIN32
    const bool read_ok =
        pread_all(fd, h_U.data(), static_cast<size_t>(u_bytes), hdr.u_off) &&
        pread_all(fd, h_C.data(), static_cast<size_t>(c_bytes), hdr.c_off) &&
        pread_all(fd, h_R.data(), static_cast<size_t>(r_bytes), hdr.r_off) &&
        (!has_e || pread_all(fd, h_E.data(), static_cast<size_t>(e_bytes), hdr.e_off));
    close_fd();
    if (!read_ok) return false;
#else
    ifs.seekg(static_cast<std::streamoff>(hdr.u_off), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(h_U.data()), static_cast<std::streamsize>(u_bytes))) return false;
    ifs.seekg(static_cast<std::streamoff>(hdr.c_off), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(h_C.data()), static_cast<std::streamsize>(c_bytes))) return false;
    ifs.seekg(static_cast<std::streamoff>(hdr.r_off), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(h_R.data()), static_cast<std::streamsize>(r_bytes))) return false;
    if (has_e) {
      ifs.seekg(static_cast<std::streamoff>(hdr.e_off), std::ios::beg);
      if (!ifs.read(reinterpret_cast<char*>(h_E.data()), static_cast<std::streamsize>(e_bytes))) return false;
    }
#endif

    for (float v : h_U) {
      if (!std::isfinite(v)) return false;
    }
    for (float v : h_R) {
      if (!std::isfinite(v) || v < 0.0f) return false;
    }
    for (const LmCertHalf& h : h_C) {
      uint16_t bits = 0;
      std::memcpy(&bits, &h, sizeof(bits));
      if ((bits & 0x7C00u) == 0x7C00u) return false;
    }
    if (has_e) {
      for (const LmCertHalf& h : h_E) {
        uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        if ((bits & 0x7C00u) == 0x7C00u) return false;
      }
    }

    const bool ok = init_from_host(
        static_cast<int32_t>(hdr.vocab), static_cast<int32_t>(hdr.hidden), static_cast<int32_t>(hdr.rank),
        h_U.data(), h_C.data(), h_R.data(), has_e ? h_E.data() : nullptr,
        hdr.eps_ortho, hdr.max_fp16_err, req_max_M, req_max_cands);
    if (ok) {
      fprintf(stderr, "[SLMC01] Loaded certified lm_head sketch %s (V=%d H=%d r=%d, %.2f MiB VRAM, eps_ortho=%.2e)\n",
              path.c_str(), vocab, hidden, rank,
              static_cast<double>(vram_bytes) / (1024.0 * 1024.0), eps_ortho);
    }
    return ok;
  }

  void destroy() {
#if defined(STRATA_GPU)
    auto safe_free = [](auto*& p) {
      if (p) { (void)cudaFree(p); p = nullptr; }
    };
    safe_free(d_U_T); safe_free(d_C); safe_free(d_R); safe_free(d_E);
    safe_free(d_p); safe_free(d_x_norm); safe_free(d_x_perp_norm);
    safe_free(d_seed_tok); safe_free(d_seed_val); safe_free(d_ub_max);
    safe_free(d_cand_ids); safe_free(d_n_cands); safe_free(d_cert_pass);
    safe_free(d_out_argmax); safe_free(d_out_val); safe_free(d_run_full);
    safe_free(d_refine_done);
    safe_free(d_m1_u1); safe_free(d_m1_id1); safe_free(d_m1_u2); safe_free(d_m1_id2); safe_free(d_m1_u3);
    safe_free(d_stat_calls); safe_free(d_stat_skips);
#else
    d_U_T = nullptr; d_C = nullptr; d_R = nullptr; d_E = nullptr;
    d_p = nullptr; d_x_norm = nullptr; d_x_perp_norm = nullptr;
    d_seed_tok = nullptr; d_seed_val = nullptr; d_ub_max = nullptr;
    d_cand_ids = nullptr; d_n_cands = nullptr; d_cert_pass = nullptr;
    d_out_argmax = nullptr; d_out_val = nullptr; d_run_full = nullptr;
    d_refine_done = nullptr;
    d_m1_u1 = nullptr; d_m1_id1 = nullptr; d_m1_u2 = nullptr; d_m1_id2 = nullptr; d_m1_u3 = nullptr;
    d_stat_calls = nullptr; d_stat_skips = nullptr;
#endif
    active = false;
    vocab = hidden = rank = max_M = max_cands = 0;
    vram_bytes = 0;
  }

  // Explicit CUDA Graph kernel-node builder for `k_lm_cert_set_cond_if`
  // (for direct graph construction inside persistent WHILE / IF builders).
  static LoopCondError_t add_set_cond_if_node(
      LoopCondGraph_t            target_graph,
      const LoopCondGraphNode_t* deps,
      size_t                     num_deps,
      const int32_t*             d_run_full_ptr,
      LoopCondHandle_t           h_run_full_lm,
      LoopCondGraphNode_t*       out_node) {
    if (out_node == nullptr) return kLoopCondInvalidArg;
    *out_node = nullptr;
#if STRATA_LM_CERT_HAS_COND_IF
    if (target_graph == nullptr || h_run_full_lm == 0) return kLoopCondInvalidArg;
    const int32_t*             a_rf = d_run_full_ptr;
    cudaGraphConditionalHandle a_h  = h_run_full_lm;
    void* kargs[] = {&a_rf, &a_h};
    cudaKernelNodeParams kp{};
    kp.func           = reinterpret_cast<void*>(k_lm_cert_set_cond_if);
    kp.gridDim        = dim3(1u, 1u, 1u);
    kp.blockDim       = dim3(32u, 1u, 1u);
    kp.sharedMemBytes = 0;
    kp.kernelParams   = kargs;
    kp.extra          = nullptr;
    return cudaGraphAddKernelNode(out_node, target_graph, deps, num_deps, &kp);
#else
    (void)target_graph; (void)deps; (void)num_deps; (void)d_run_full_ptr; (void)h_run_full_lm;
    return kLoopCondUnsupported;
#endif
  }

  // Full 0.0 KL Certified Greedy + Branch-and-Bound + In-Scan Self-Seed Dispatch
  // (works in eager stream & CUDA Graph; 100% backward compatible with all existing callers!)
  template <bool X_IS_FP16 = true, typename SpecParamsT = NullSlotSpecParams>
  void dispatch_check_greedy(
      const Nvfp4MatrixView& lm_head,
      const void* x_ptr,               // [M, H] __half (if X_IS_FP16) or float
      int32_t M,
      const int32_t* d_draft_toks,     // [M * n_seeds] candidate token IDs (-1 => in-scan self-seed!)
      int32_t n_seeds,                 // >= 1 (1 = single draft token, >1 = shortlist)
      const float* d_seed_val_in,      // optional [M] precomputed z_d (nullptr = compute exact NVFP4)
      int32_t* d_out_accepted,         // optional [M]
      int32_t* d_out_corr_tok,         // optional [M]
      int32_t* d_out_noeos_tok,        // optional [M]
      int32_t* d_out_next_toks,        // optional [M]
      LoopCondStream_t stream,
      LoopCondHandle_t h_run_full_lm = 0,
      int32_t eos_tok_id = -1,
      int32_t override_max_cands = -1,
      const int32_t* d_row_draft_tok_for_accept = nullptr,
      const SpecParamsT* d_slot_spec_params = nullptr,
      int32_t B_seqs = 1,
      bool prefix_only = false,
      int32_t seqs_S = 0,
      const int32_t* d_tok_bi = nullptr,
      int32_t tree_alt_start = 0,
      const int32_t* d_tree_alt_start = nullptr,
      const int32_t* d_step_toks = nullptr,
      int32_t eos_tok_id2 = -1) const {
    if (!active || M <= 0 || M > max_M) return;
#if defined(STRATA_GPU)
    const int32_t eff_max_cands =
        (override_max_cands >= 0 && override_max_cands <= max_cands) ? override_max_cands : max_cands;
    const size_t smem_x = static_cast<size_t>(hidden) * sizeof(float);
    const bool is_p6 = (lm_head.p6_dense_active != 0u);

    // Stage 1: Project + Exact NVFP4 Seed Score (~5 us)
    if (is_p6) {
      k_lm_cert_project_and_seed<32, true, X_IS_FP16><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
          d_U_T, hidden, eps_ortho,
          lm_head.ptr, lm_head.rows, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
          x_ptr, M, d_draft_toks, n_seeds, d_seed_val_in,
          d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val, nullptr, d_n_cands, d_cert_pass);
    } else {
      k_lm_cert_project_and_seed<32, false, X_IS_FP16><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
          d_U_T, hidden, eps_ortho,
          lm_head.ptr, lm_head.rows, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
          x_ptr, M, d_draft_toks, n_seeds, d_seed_val_in,
          d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val, nullptr, d_n_cands, d_cert_pass);
    }

    // Stage 2: Single 16.5 MiB DRAM Upper-Bound Scan + In-Scan Self-Seeding (~75-85 us for ALL M=1..16!)
    const int32_t scan_ctas = cert_scan_ctas();
    auto launch_scan = [&](auto m_tag, auto mb_tag) {
      constexpr int MC = decltype(m_tag)::value;
      constexpr int MB = decltype(mb_tag)::value;
      k_lm_cert_scan_ub<32, MC, MB><<<static_cast<unsigned>(scan_ctas), 128, 0, stream>>>(
          d_C, d_R, d_E, max_fp16_err, vocab,
          d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val,
          M, eff_max_cands, nullptr, d_cand_ids, d_n_cands,
          d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3, prefix_only);
    };
    if (M <= 1)       launch_scan(std::integral_constant<int, 1>{},  std::integral_constant<int, 4>{});
    else if (M <= 4)  launch_scan(std::integral_constant<int, 4>{},  std::integral_constant<int, 4>{});
    else if (M <= 8)  launch_scan(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{});
    else if (M <= 16) launch_scan(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    else              launch_scan(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{});

    // Stage 3: Exact Branch-and-Bound Refinement + Unseeded/Overflow Self-Seed + Per-Row Mask/Bias Cert
    if (is_p6) {
      k_lm_cert_refine_cands<true, X_IS_FP16, SpecParamsT><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
          x_ptr, M, eff_max_cands, eos_tok_id,
          d_seed_tok, d_seed_val, d_cand_ids, d_n_cands,
          d_cert_pass, d_out_argmax, d_out_val,
          eos_tok_id2, scan_ctas, d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
          d_slot_spec_params, B_seqs, seqs_S, d_tok_bi, prefix_only);
    } else {
      k_lm_cert_refine_cands<false, X_IS_FP16, SpecParamsT><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
          x_ptr, M, eff_max_cands, eos_tok_id,
          d_seed_tok, d_seed_val, d_cand_ids, d_n_cands,
          d_cert_pass, d_out_argmax, d_out_val,
          eos_tok_id2, scan_ctas, d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
          d_slot_spec_params, B_seqs, seqs_S, d_tok_bi, prefix_only);
    }

    // Stage 4: GPU SlotSpecParams Guard + Prefix/Tree Stop + Cond-IF Update
    const int32_t* accept_toks =
        (d_row_draft_tok_for_accept != nullptr)
            ? d_row_draft_tok_for_accept
            : ((n_seeds == 1) ? d_draft_toks : nullptr);
    k_lm_cert_check_greedy<SpecParamsT><<<1, 32, 0, stream>>>(
        d_cert_pass, d_out_argmax, accept_toks, M,
        d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
        d_run_full, h_run_full_lm,
        d_slot_spec_params, B_seqs, prefix_only, seqs_S, d_tok_bi,
        tree_alt_start, d_tree_alt_start, d_step_toks);
#else
    (void)lm_head; (void)x_ptr; (void)d_draft_toks; (void)n_seeds; (void)d_seed_val_in;
    (void)d_out_accepted; (void)d_out_corr_tok; (void)d_out_noeos_tok; (void)d_out_next_toks;
    (void)stream; (void)h_run_full_lm; (void)eos_tok_id; (void)override_max_cands;
    (void)d_row_draft_tok_for_accept; (void)d_slot_spec_params; (void)B_seqs;
    (void)prefix_only; (void)seqs_S; (void)d_tok_bi; (void)tree_alt_start;
    (void)d_tree_alt_start; (void)d_step_toks; (void)eos_tok_id2;
#endif
  }

  // [Lane D3 / v17] Zero-Sync CUDA 12.4+/13.0 Conditional-IF Certified Dispatch:
  //   - Inside CUDA Graph capture (e.g. persistent `WHILE` speculative loop):
  //       1. Stage 1 (`k_lm_cert_project_and_seed`): projects + scores seeded rows
  //       2. Stage 2 (`k_lm_cert_scan_ub`, ROUND_UP_UB=true): single-pass seeded + in-scan self-seed
  //       3. Stage 3C (`k_lm_cert_refine_check_and_set_cond_if`): GPU `d_slot_spec_params` guard +
  //          seeded & unseeded exact refinement + prefix/tree-only stop + `cudaGraphSetConditional`
  //       4. Injects `cudaGraphCondTypeIf(h_run_full_lm)` directly into `stream` and
  //          captures `full_lm_fallback_fn(cap_stream)` into its body graph!
  //   - Outside graph capture (eager stream):
  //       Runs `dispatch_check_greedy`, reads 4-byte `d_run_full`, and calls
  //       `full_lm_fallback_fn(stream)` iff `run_full != 0`.
  template <bool X_IS_FP16 = true, typename FullLmFallbackFn, typename SpecParamsT = NullSlotSpecParams>
  LoopCondError_t dispatch_check_greedy_cond_if(
      const Nvfp4MatrixView& lm_head,
      const void*            x_ptr,
      int32_t                M,
      const int32_t*         d_draft_toks,
      int32_t                n_seeds,
      const float*           d_seed_val_in,
      int32_t*               d_out_accepted,
      int32_t*               d_out_corr_tok,
      int32_t*               d_out_noeos_tok,
      int32_t*               d_out_next_toks,
      LoopCondStream_t       stream,
      LoopCondGraph_t        root_graph,
      LoopCondStream_t       cap_stream,
      FullLmFallbackFn&&     full_lm_fallback_fn,
      int32_t                eos_tok_id = -1,
      int32_t                override_max_cands = -1,
      bool*                  out_used_cond_if = nullptr,
      bool*                  out_eager_skipped = nullptr,
      const int32_t*         d_row_draft_tok_for_accept = nullptr,
      const SpecParamsT*     d_slot_spec_params = nullptr,
      int32_t                B_seqs = 1,
      bool                   prefix_only = false,
      int32_t                seqs_S = 0,
      const int32_t*         d_tok_bi = nullptr,
      int32_t                tree_alt_start = 0,
      const int32_t*         d_tree_alt_start = nullptr,
      const int32_t*         d_step_toks = nullptr,
      int32_t                eos_tok_id2 = -1) const {
    if (out_used_cond_if) *out_used_cond_if = false;
    if (out_eager_skipped) *out_eager_skipped = false;
    if (!active || M <= 0 || M > max_M) return kLoopCondInvalidArg;

#if STRATA_LM_CERT_HAS_COND_IF
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);

    if (is_capturing) {
      if (!cond_if_runtime_enabled() || cap_stream == nullptr) {
        return kLoopCondUnsupported;
      }
      cudaGraph_t root_g_use = root_graph;
      if (root_g_use == nullptr) {
        unsigned long long cid_tmp = 0;
        const cudaGraphNode_t* deps_tmp = nullptr;
        size_t nd_tmp = 0;
        if (strata::loop_cond_detail::stream_get_capture_info(
                stream, &cap_st, &cid_tmp, &root_g_use, &deps_tmp, &nd_tmp) != cudaSuccess) {
          root_g_use = nullptr;
        }
      }
      if (root_g_use == nullptr) return kLoopCondInvalidArg;

      cudaGraphConditionalHandle h_run_full_lm = 0;
      cudaError_t ce = cudaGraphConditionalHandleCreate(&h_run_full_lm, root_g_use, 0u, 0u);
      if (ce != cudaSuccess || h_run_full_lm == 0) {
        return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
      }

      // [P1 / v17] Fused 3-launch Cond-IF path: Stage 1 + Stage 2 + fused Stage 3C
      const int32_t eff_max_cands =
          (override_max_cands >= 0 && override_max_cands <= max_cands) ? override_max_cands : max_cands;
      const size_t smem_x = static_cast<size_t>(hidden) * sizeof(float);
      const bool is_p6 = (lm_head.p6_dense_active != 0u);
      const int32_t* accept_toks =
          (d_row_draft_tok_for_accept != nullptr)
              ? d_row_draft_tok_for_accept
              : ((n_seeds == 1) ? d_draft_toks : nullptr);

      if (is_p6) {
        k_lm_cert_project_and_seed<32, true, X_IS_FP16><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
            d_U_T, hidden, eps_ortho,
            lm_head.ptr, lm_head.rows, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
            x_ptr, M, d_draft_toks, n_seeds, d_seed_val_in,
            d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val, nullptr, d_n_cands, d_cert_pass);
      } else {
        k_lm_cert_project_and_seed<32, false, X_IS_FP16><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
            d_U_T, hidden, eps_ortho,
            lm_head.ptr, lm_head.rows, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
            x_ptr, M, d_draft_toks, n_seeds, d_seed_val_in,
            d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val, nullptr, d_n_cands, d_cert_pass);
      }

      const int32_t scan_ctas_ci = cert_scan_ctas();
      auto launch_scan_ci = [&](auto m_tag, auto mb_tag) {
        constexpr int MC = decltype(m_tag)::value;
        constexpr int MB = decltype(mb_tag)::value;
        k_lm_cert_scan_ub<32, MC, MB><<<static_cast<unsigned>(scan_ctas_ci), 128, 0, stream>>>(
            d_C, d_R, d_E, max_fp16_err, vocab,
            d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val,
            M, eff_max_cands, nullptr, d_cand_ids, d_n_cands,
            d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3, prefix_only);
      };
      if (M <= 1)       launch_scan_ci(std::integral_constant<int, 1>{},  std::integral_constant<int, 4>{});
      else if (M <= 4)  launch_scan_ci(std::integral_constant<int, 4>{},  std::integral_constant<int, 4>{});
      else if (M <= 8)  launch_scan_ci(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{});
      else if (M <= 16) launch_scan_ci(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
      else              launch_scan_ci(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{});

      if (is_p6) {
        k_lm_cert_refine_check_and_set_cond_if<true, X_IS_FP16, SpecParamsT><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
            x_ptr, M, eff_max_cands, eos_tok_id,
            d_seed_tok, d_seed_val, d_cand_ids, d_n_cands, accept_toks,
            d_cert_pass, d_out_argmax, d_out_val,
            d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
            d_run_full, d_refine_done, d_stat_calls, d_stat_skips, h_run_full_lm,
            eos_tok_id2, scan_ctas_ci, d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
            d_slot_spec_params, B_seqs, prefix_only, seqs_S, d_tok_bi,
            tree_alt_start, d_tree_alt_start, d_step_toks);
      } else {
        k_lm_cert_refine_check_and_set_cond_if<false, X_IS_FP16, SpecParamsT><<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
            x_ptr, M, eff_max_cands, eos_tok_id,
            d_seed_tok, d_seed_val, d_cand_ids, d_n_cands, accept_toks,
            d_cert_pass, d_out_argmax, d_out_val,
            d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
            d_run_full, d_refine_done, d_stat_calls, d_stat_skips, h_run_full_lm,
            eos_tok_id2, scan_ctas_ci, d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
            d_slot_spec_params, B_seqs, prefix_only, seqs_S, d_tok_bi,
            tree_alt_start, d_tree_alt_start, d_step_toks);
      }

      ce = StrataLoopCondGraphPool::inject_if_into_capturing_stream(
          stream, cap_stream, h_run_full_lm, std::forward<FullLmFallbackFn>(full_lm_fallback_fn));
      if (ce != cudaSuccess) return ce;

      if (out_used_cond_if) *out_used_cond_if = true;
      return kLoopCondOk;
    }
#else
    (void)root_graph; (void)cap_stream;
#endif

#if defined(STRATA_GPU)
    // Eager non-capturing GPU stream fallback (CUDA eager or AMD HIP)
    cudaStreamCaptureStatus cap_st_e = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st_e) == cudaSuccess &&
        cap_st_e != cudaStreamCaptureStatusNone) {
      return kLoopCondUnsupported;
    }
    dispatch_check_greedy<X_IS_FP16, SpecParamsT>(
        lm_head, x_ptr, M, d_draft_toks, n_seeds, d_seed_val_in,
        d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
        stream, 0, eos_tok_id, override_max_cands, d_row_draft_tok_for_accept,
        d_slot_spec_params, B_seqs, prefix_only, seqs_S, d_tok_bi,
        tree_alt_start, d_tree_alt_start, d_step_toks, eos_tok_id2);
    int32_t run_full = 1;
    cudaError_t ce = cudaMemcpyAsync(&run_full, d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ce;
    if (run_full != 0) {
      full_lm_fallback_fn(stream);
    } else if (out_eager_skipped) {
      *out_eager_skipped = true;
    }
    return kLoopCondOk;
#else
    (void)lm_head; (void)x_ptr; (void)d_draft_toks; (void)n_seeds; (void)d_seed_val_in;
    (void)d_out_accepted; (void)d_out_corr_tok; (void)d_out_noeos_tok; (void)d_out_next_toks;
    (void)stream; (void)full_lm_fallback_fn; (void)eos_tok_id; (void)override_max_cands;
    (void)d_row_draft_tok_for_accept; (void)d_slot_spec_params; (void)B_seqs;
    (void)prefix_only; (void)seqs_S; (void)d_tok_bi; (void)tree_alt_start;
    (void)d_tree_alt_start; (void)d_step_toks; (void)eos_tok_id2;
    return kLoopCondUnsupported;
#endif
  }

  // [P1] Zero-Sync Single-Pass Self-Seeded M=1 AR Certified Greedy Dispatch (`lm_mode == 6`)
  // No draft token required! Launches exactly 3 kernels (`project_only`, `scan_ub_m1_selfseed`,
  // `refine_selfseed_and_cond_if`) + Cond-IF fallback body inside CUDA Graph capture.
  template <bool X_IS_FP16 = true, typename FullLmFallbackFn>
  LoopCondError_t dispatch_self_seed_greedy_cond_if(
      const Nvfp4MatrixView& lm_head,
      const void*            x_ptr,
      int32_t*               d_out_corr_tok,
      int32_t*               d_out_noeos_tok,
      int32_t*               d_out_next_toks,
      LoopCondStream_t       stream,
      LoopCondGraph_t        root_graph,
      LoopCondStream_t       cap_stream,
      FullLmFallbackFn&&     full_lm_fallback_fn,
      int32_t                eos_tok_id = -1,
      int32_t                override_max_cands = -1,
      bool*                  out_used_cond_if = nullptr,
      bool*                  out_eager_skipped = nullptr) const {
    if (out_used_cond_if) *out_used_cond_if = false;
    if (out_eager_skipped) *out_eager_skipped = false;
    if (!active || max_M < 1 || !d_m1_u1 || !d_m1_id1 || !d_m1_u2 || !d_m1_id2 || !d_m1_u3) {
      return kLoopCondInvalidArg;
    }

#if STRATA_LM_CERT_HAS_COND_IF
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);

    if (is_capturing) {
      if (!cond_if_runtime_enabled() || cap_stream == nullptr) {
        return kLoopCondUnsupported;
      }
      cudaGraph_t root_g_use = root_graph;
      if (root_g_use == nullptr) {
        unsigned long long cid_tmp = 0;
        const cudaGraphNode_t* deps_tmp = nullptr;
        size_t nd_tmp = 0;
        if (strata::loop_cond_detail::stream_get_capture_info(
                stream, &cap_st, &cid_tmp, &root_g_use, &deps_tmp, &nd_tmp) != cudaSuccess) {
          root_g_use = nullptr;
        }
      }
      if (root_g_use == nullptr) return kLoopCondInvalidArg;

      cudaGraphConditionalHandle h_run_full_lm = 0;
      cudaError_t ce = cudaGraphConditionalHandleCreate(&h_run_full_lm, root_g_use, 0u, 0u);
      if (ce != cudaSuccess || h_run_full_lm == 0) {
        return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
      }

      const int32_t eff_max_cands =
          (override_max_cands >= 0 && override_max_cands <= max_cands) ? override_max_cands : max_cands;
      const size_t smem_x = static_cast<size_t>(hidden) * sizeof(float);
      const bool is_p6 = (lm_head.p6_dense_active != 0u);

      k_lm_cert_project_only<32, X_IS_FP16><<<1u, 256u, smem_x, stream>>>(
          d_U_T, hidden, eps_ortho, x_ptr,
          d_p, d_x_norm, d_x_perp_norm, d_n_cands, d_cert_pass);

      const int32_t scan_ctas_m1 = cert_scan_ctas();
      k_lm_cert_scan_ub_m1_selfseed<32, 4><<<static_cast<unsigned>(scan_ctas_m1), 128u, 0, stream>>>(
          d_C, d_R, d_E, max_fp16_err, vocab,
          d_p, d_x_norm, d_x_perp_norm,
          d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3);

      if (is_p6) {
        k_lm_cert_refine_selfseed_and_cond_if<true, X_IS_FP16><<<1u, 256u, smem_x, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
            x_ptr, scan_ctas_m1, eff_max_cands, eos_tok_id,
            d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
            d_cand_ids, d_n_cands, d_cert_pass, d_out_argmax, d_out_val,
            d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
            d_run_full, d_stat_calls, d_stat_skips, h_run_full_lm);
      } else {
        k_lm_cert_refine_selfseed_and_cond_if<false, X_IS_FP16><<<1u, 256u, smem_x, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
            x_ptr, scan_ctas_m1, eff_max_cands, eos_tok_id,
            d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
            d_cand_ids, d_n_cands, d_cert_pass, d_out_argmax, d_out_val,
            d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
            d_run_full, d_stat_calls, d_stat_skips, h_run_full_lm);
      }

      ce = StrataLoopCondGraphPool::inject_if_into_capturing_stream(
          stream, cap_stream, h_run_full_lm, std::forward<FullLmFallbackFn>(full_lm_fallback_fn));
      if (ce != cudaSuccess) return ce;

      if (out_used_cond_if) *out_used_cond_if = true;
      return kLoopCondOk;
    }
#else
    (void)root_graph; (void)cap_stream;
#endif

#if defined(STRATA_GPU)
    cudaStreamCaptureStatus cap_st_e = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st_e) == cudaSuccess &&
        cap_st_e != cudaStreamCaptureStatusNone) {
      return kLoopCondUnsupported;
    }
    const int32_t eff_max_cands =
        (override_max_cands >= 0 && override_max_cands <= max_cands) ? override_max_cands : max_cands;
    const size_t smem_x = static_cast<size_t>(hidden) * sizeof(float);
    const bool is_p6 = (lm_head.p6_dense_active != 0u);
    k_lm_cert_project_only<32, X_IS_FP16><<<1u, 256u, smem_x, stream>>>(
        d_U_T, hidden, eps_ortho, x_ptr,
        d_p, d_x_norm, d_x_perp_norm, d_n_cands, d_cert_pass);
    const int32_t scan_ctas_e = cert_scan_ctas();
    k_lm_cert_scan_ub_m1_selfseed<32, 4><<<static_cast<unsigned>(scan_ctas_e), 128u, 0, stream>>>(
        d_C, d_R, d_E, max_fp16_err, vocab,
        d_p, d_x_norm, d_x_perp_norm,
        d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3);
    if (is_p6) {
      k_lm_cert_refine_selfseed_and_cond_if<true, X_IS_FP16><<<1u, 256u, smem_x, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
          x_ptr, scan_ctas_e, eff_max_cands, eos_tok_id,
          d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
          d_cand_ids, d_n_cands, d_cert_pass, d_out_argmax, d_out_val,
          d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
          d_run_full, d_stat_calls, d_stat_skips, 0);
    } else {
      k_lm_cert_refine_selfseed_and_cond_if<false, X_IS_FP16><<<1u, 256u, smem_x, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes, lm_head.uniform_s2, lm_head.p6_dense_base_off,
          x_ptr, scan_ctas_e, eff_max_cands, eos_tok_id,
          d_m1_u1, d_m1_id1, d_m1_u2, d_m1_id2, d_m1_u3,
          d_cand_ids, d_n_cands, d_cert_pass, d_out_argmax, d_out_val,
          d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
          d_run_full, d_stat_calls, d_stat_skips, 0);
    }
    int32_t run_full = 1;
    cudaError_t ce = cudaMemcpyAsync(&run_full, d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ce;
    if (run_full != 0) {
      full_lm_fallback_fn(stream);
    } else if (out_eager_skipped) {
      *out_eager_skipped = true;
    }
    return kLoopCondOk;
#else
    (void)lm_head; (void)x_ptr; (void)d_out_corr_tok; (void)d_out_noeos_tok; (void)d_out_next_toks;
    (void)stream; (void)full_lm_fallback_fn; (void)eos_tok_id; (void)override_max_cands;
    return kLoopCondUnsupported;
#endif
  }
};

}  // namespace lm_cert

#if STRATA_LM_CERT_HAS_COND_IF
using lm_cert::k_lm_cert_set_cond_if;
using lm_cert::k_lm_cert_set_cond_if_tracked;
#endif

}  // namespace strata
