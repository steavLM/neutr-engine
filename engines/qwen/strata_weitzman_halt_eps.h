// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_weitzman_halt_eps.h — Shared Loop-Pass Constants & Weitzman Halt-Eps
//                              Schedule / Env Precedence Helpers
// =============================================================================
// Pure host header shared between strata_loop_sidecar.cuh and
// strata_loop_cond_graph.cuh (zero CUDA/HIP device dependencies).
// =============================================================================

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata {

static constexpr int32_t kMaxLoopT          = 8;  // [Wave 16-C] Supports T = 1..8 (extra passes p = 1..7)
static constexpr int32_t kMaxTrainedPasses  = 2;  // PLT weight-tied cap: p1 (ep=0), p2 (ep=1); p>=3 ties to p2
static constexpr int32_t kMaxLoopStateSlots = kMaxTrainedPasses;  // 2 physical KV/GDN slots (0 extra VRAM for T=4..8)
static constexpr int32_t kWeitzmanMaxT      = kMaxLoopT;  // Per-pass halt_eps_by_pass[0..7] (idx 0 = Pass-1 always 0.0f)

// Built-in certified Weitzman default schedule (WZ-Hyb0.5-ExpDP, min_T=3, Pass-1 strictly invariant).
static constexpr float kDefaultWeitzmanHaltEps[kWeitzmanMaxT] = {
    0.0f, 0.0f, 0.0f, 0.1416f, 0.3848f, 0.4553f, 0.3420f, 0.0f};

inline bool weitzman_halt_eps_env_enabled_from(const char* ev) {
  if (!ev || !ev[0]) return true;  // Default ON when unset
  std::string s;
  for (const char* p = ev; *p; ++p) {
    if (!std::isspace(static_cast<unsigned char>(*p))) {
      s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
  }
  if (s.empty()) return true;
  if (s == "0" || s == "false" || s == "off" || s == "no") return false;
  return true;
}

inline bool weitzman_halt_eps_env_enabled() {
  return weitzman_halt_eps_env_enabled_from(std::getenv("NEUTR_WEITZMAN_HALT_EPS"));
}

// Pure precedence resolver for Weitzman per-pass halt_eps[0..7]:
//   1. Explicit NEUTR_WEITZMAN_HALT_EPS=0|false|off|no -> OFF (honors scalar STRATA_LOOP_HALT_EPS / 0.0).
//   2. Else if NEUTR_WEITZMAN_HALT_EPS_VEC is non-empty -> ON with parsed custom vector (idx 0 forced 0.0f).
//   3. Else if NEUTR_WEITZMAN_HALT_EPS is unset AND STRATA_LOOP_HALT_EPS is explicitly set -> OFF (honors scalar).
//   4. Else (default startup or explicit NEUTR_WEITZMAN_HALT_EPS=1 without _VEC) -> ON with kDefaultWeitzmanHaltEps.
inline bool resolve_weitzman_halt_eps_env(
    const char* ev_en,
    const char* ev_vec,
    const char* ev_scalar,
    float out_tbl[kWeitzmanMaxT]) {
  for (int i = 0; i < kWeitzmanMaxT; ++i) out_tbl[i] = 0.0f;
  // Rule 1: Explicit disable -> OFF
  if (!weitzman_halt_eps_env_enabled_from(ev_en)) {
    return false;
  }
  // Rule 2: Explicit custom vector -> ON with parsed schedule (Pass-1 idx 0 always 0.0f)
  if (ev_vec && ev_vec[0]) {
    float parsed[kWeitzmanMaxT]{};
    int n_parsed = 0;
    const char* cur = ev_vec;
    while (*cur && n_parsed < kWeitzmanMaxT) {
      while (*cur == ' ' || *cur == ',' || *cur == ';') ++cur;
      if (!*cur) break;
      char* endp = nullptr;
      const float val = std::strtof(cur, &endp);
      if (endp == cur) break;
      parsed[n_parsed++] = (std::isfinite(val) && val > 0.0f) ? val : 0.0f;
      cur = endp;
    }
    if (n_parsed == 6) {
      for (int i = 0; i < 6; ++i) out_tbl[i + 1] = parsed[i];
      return true;
    } else if (n_parsed > 0) {
      for (int i = 1; i < n_parsed && i < kWeitzmanMaxT; ++i) out_tbl[i] = parsed[i];
      return true;
    }
  }
  // Rule 3: NEUTR_WEITZMAN_HALT_EPS unset AND STRATA_LOOP_HALT_EPS explicitly set -> honor scalar
  const bool en_unset = (!ev_en || !ev_en[0]);
  const bool scalar_explicit = (ev_scalar && ev_scalar[0]);
  if (en_unset && scalar_explicit) {
    return false;
  }
  // Rule 4: Default startup or explicit NEUTR_WEITZMAN_HALT_EPS=1 without _VEC -> built-in certified schedule
  for (int i = 0; i < kWeitzmanMaxT; ++i) out_tbl[i] = kDefaultWeitzmanHaltEps[i];
  out_tbl[0] = 0.0f;
  return true;
}

}  // namespace strata
