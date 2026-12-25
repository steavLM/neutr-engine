// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// tools/test_weitzman_halt_eps.cu
//   Unit test for Default-ON Weitzman per-pass halt_eps[0..7] schedule,
//   env precedence, Pass-1 invariance, and C-ABI scalar override behavior.
//
// Build:
//   nvcc -O3 -std=c++17 -DSTRATA_CUDA_ONLY -DSTRATA_GPU \
//     -gencode=arch=compute_121a,code=sm_121a -I . \
//     tools/test_weitzman_halt_eps.cu -o test_weitzman_halt_eps
// =============================================================================

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Include ggml_quant_kernels.cuh before strata_loop_sidecar.cuh (same order as strata_qwen38_flash.cu)
#include "ggml_quant_kernels.cuh"
#include "strata_loop_sidecar.cuh"

#define CHECK_EQ_F(a, b, msg)                                                           \
  do {                                                                                  \
    const float _a = (a), _b = (b);                                                     \
    if (std::fabs(_a - _b) > 1e-6f) {                                                   \
      std::fprintf(stderr, "[FAIL] %s: got %.6f, expected %.6f\n", (msg), _a, _b);      \
      return 1;                                                                         \
    }                                                                                   \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                           \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "[FAIL] %s\n", (msg));                                       \
      return 1;                                                                         \
    }                                                                                   \
  } while (0)

int main() {
  using namespace strata;

  // 1. Built-in certified default schedule: WZ-Hyb0.5-ExpDP (min_T=3, Pass-1 invariant)
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[0], 0.0f, "kDefaultWeitzmanHaltEps[0] must be 0.0f (Pass-1)");
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[1], 0.0f, "kDefaultWeitzmanHaltEps[1] must be 0.0f (min_T=3)");
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[2], 0.0f, "kDefaultWeitzmanHaltEps[2] must be 0.0f (min_T=3)");
  CHECK_TRUE(kDefaultWeitzmanHaltEps[3] > 0.0f, "kDefaultWeitzmanHaltEps[3] must be > 0");
  CHECK_TRUE(kDefaultWeitzmanHaltEps[4] > 0.0f, "kDefaultWeitzmanHaltEps[4] must be > 0");
  CHECK_TRUE(kDefaultWeitzmanHaltEps[5] > 0.0f, "kDefaultWeitzmanHaltEps[5] must be > 0");
  CHECK_TRUE(kDefaultWeitzmanHaltEps[6] > 0.0f, "kDefaultWeitzmanHaltEps[6] must be > 0");
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[3], 0.1416f, "kDefaultWeitzmanHaltEps[3]");
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[4], 0.3848f, "kDefaultWeitzmanHaltEps[4]");
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[5], 0.4553f, "kDefaultWeitzmanHaltEps[5]");
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[6], 0.3420f, "kDefaultWeitzmanHaltEps[6]");
  CHECK_EQ_F(kDefaultWeitzmanHaltEps[7], 0.0f, "kDefaultWeitzmanHaltEps[7]");

  // 2. weitzman_halt_eps_env_enabled() default-ON & explicit opt-out
  unsetenv("NEUTR_WEITZMAN_HALT_EPS");
  CHECK_TRUE(weitzman_halt_eps_env_enabled(), "weitzman_halt_eps_env_enabled() must default true when unset");
  for (const char* off_val : {"0", "false", "FALSE", "off", "Off", "no", "NO", " 0 "}) {
    setenv("NEUTR_WEITZMAN_HALT_EPS", off_val, 1);
    CHECK_TRUE(!weitzman_halt_eps_env_enabled(), "weitzman_halt_eps_env_enabled() must be false on opt-out value");
  }
  for (const char* on_val : {"1", "true", "on", "yes", ""}) {
    setenv("NEUTR_WEITZMAN_HALT_EPS", on_val, 1);
    CHECK_TRUE(weitzman_halt_eps_env_enabled(), "weitzman_halt_eps_env_enabled() must be true on opt-in/empty value");
  }
  unsetenv("NEUTR_WEITZMAN_HALT_EPS");

  // 3. Precedence rules in resolve_weitzman_halt_eps_env()
  float tbl[kWeitzmanMaxT]{};

  // Rule 4a: Default startup (all unset) -> ON with kDefaultWeitzmanHaltEps
  CHECK_TRUE(resolve_weitzman_halt_eps_env(nullptr, nullptr, nullptr, tbl),
             "Default startup must enable Weitzman");
  for (int i = 0; i < kWeitzmanMaxT; ++i) {
    CHECK_EQ_F(tbl[i], kDefaultWeitzmanHaltEps[i], "Default startup table mismatch");
  }

  // Rule 1: Explicit NEUTR_WEITZMAN_HALT_EPS=0 -> OFF even if _VEC or scalar is set
  CHECK_TRUE(!resolve_weitzman_halt_eps_env("0", "0,0,0.2,0.3,0.4,0.5", "0.1", tbl),
             "Explicit NEUTR_WEITZMAN_HALT_EPS=0 must disable per-pass mode");

  // Rule 2: NEUTR_WEITZMAN_HALT_EPS_VEC set -> ON with custom vector, idx 0 forced 0.0f
  CHECK_TRUE(resolve_weitzman_halt_eps_env(nullptr, "0.0,0.0,0.20,0.30,0.40,0.50", "0.15", tbl),
             "6-float NEUTR_WEITZMAN_HALT_EPS_VEC must enable per-pass mode");
  CHECK_EQ_F(tbl[0], 0.0f, "6-float vec idx 0");
  CHECK_EQ_F(tbl[1], 0.0f, "6-float vec idx 1");
  CHECK_EQ_F(tbl[2], 0.0f, "6-float vec idx 2");
  CHECK_EQ_F(tbl[3], 0.20f, "6-float vec idx 3");
  CHECK_EQ_F(tbl[4], 0.30f, "6-float vec idx 4");
  CHECK_EQ_F(tbl[5], 0.40f, "6-float vec idx 5");
  CHECK_EQ_F(tbl[6], 0.50f, "6-float vec idx 6");
  CHECK_EQ_F(tbl[7], 0.0f, "6-float vec idx 7");

  CHECK_TRUE(resolve_weitzman_halt_eps_env(nullptr, "9.9,0.05,0.10,0.15,0.25,0.35,0.45,0.0", nullptr, tbl),
             "8-float NEUTR_WEITZMAN_HALT_EPS_VEC must enable per-pass mode");
  CHECK_EQ_F(tbl[0], 0.0f, "8-float vec must force idx 0 == 0.0f (Pass-1 invariant)");
  CHECK_EQ_F(tbl[1], 0.05f, "8-float vec idx 1");
  CHECK_EQ_F(tbl[6], 0.45f, "8-float vec idx 6");

  // Rule 3: NEUTR_WEITZMAN_HALT_EPS unset AND STRATA_LOOP_HALT_EPS set -> OFF (honors explicit scalar)
  CHECK_TRUE(!resolve_weitzman_halt_eps_env(nullptr, nullptr, "0.25", tbl),
             "Explicit STRATA_LOOP_HALT_EPS without NEUTR_WEITZMAN_HALT_EPS must honor scalar");

  // Rule 4b: Explicit NEUTR_WEITZMAN_HALT_EPS=1 without _VEC -> ON with kDefaultWeitzmanHaltEps
  CHECK_TRUE(resolve_weitzman_halt_eps_env("1", nullptr, "0.25", tbl),
             "Explicit NEUTR_WEITZMAN_HALT_EPS=1 must enable built-in Weitzman schedule");
  for (int i = 0; i < kWeitzmanMaxT; ++i) {
    CHECK_EQ_F(tbl[i], kDefaultWeitzmanHaltEps[i], "Explicit=1 default table mismatch");
  }

  // 4. LoopPackRuntime Pass-1 invariance & adaptive_halt_active(T)
  LoopPackRuntime rt{};
  CHECK_TRUE(!rt.use_per_pass_halt_eps, "Fresh LoopPackRuntime struct default stays false");
  rt.loaded = true;
  CHECK_TRUE(rt.set_per_pass_halt_eps(true, kDefaultWeitzmanHaltEps), "set_per_pass_halt_eps failed");
  CHECK_TRUE(!rt.adaptive_halt_active(1), "T=1 must NEVER trigger adaptive halt");
  CHECK_TRUE(!rt.adaptive_halt_active(2), "T=2 must NEVER trigger adaptive halt");
  CHECK_TRUE(!rt.adaptive_halt_active(3), "T=3 must NEVER trigger adaptive halt");
  CHECK_TRUE(!rt.adaptive_halt_active(4), "T=4 with min_T=3 default (idx 0..2==0) must not halt before pass 4");
  CHECK_TRUE(rt.adaptive_halt_active(5), "T=5 must activate Weitzman at idx 3 (0.1416)");
  CHECK_TRUE(rt.adaptive_halt_active(8), "T=8 must activate Weitzman across idx 3..6");
  CHECK_EQ_F(rt.effective_halt_eps_for_pass(0), 0.0f, "Pass-1 effective_halt_eps must be 0.0f");
  CHECK_EQ_F(rt.effective_halt_eps_for_pass(3), 0.1416f, "Pass-4 effective_halt_eps");

  // Scalar C-ABI override cleanly disables per-pass mode
  rt.halt_eps = 0.0f;
  rt.use_per_pass_halt_eps = false;
  CHECK_TRUE(!rt.adaptive_halt_active(8), "Scalar eps=0 override must disable adaptive halt");

  // 5. Wave 16-C PLT zero-VRAM weight-tied T=8 unrolling & LOOM contractive damping invariants
  static_assert(kMaxLoopT == 8, "Wave 16-C requires kMaxLoopT == 8");
  static_assert(kMaxLoopStateSlots == 2, "Wave 16-C requires kMaxLoopStateSlots == 2");
  rt.trained_max_passes = 3;
  rt.max_passes = kMaxLoopT;
  rt.horizons[0].valid = true;
  rt.horizons[1].valid = true;
  CHECK_TRUE(rt.num_state_slots() == 2, "trained_max_passes=3 must use 2 physical state slots");
  CHECK_TRUE(rt.clamp_passes(8) == 8, "trained_max_passes=3 pack must unroll up to T=8 via PLT");
  CHECK_TRUE(rt.resolve_horizon_idx(8) == 1, "T=8 must resolve to trained T=3 horizon idx 1");
  CHECK_TRUE(rt.resolve_weight_ep(1) == 0, "pass 1 weight ep == 0");
  CHECK_TRUE(rt.resolve_weight_ep(2) == 1, "pass 2 weight ep == 1");
  CHECK_TRUE(rt.resolve_weight_ep(7) == 1, "pass 7 must weight-tie to ep == 1");
  CHECK_TRUE(rt.resolve_state_ep(1) == 0, "pass 1 state ep == 0");
  CHECK_TRUE(rt.resolve_state_ep(7) == 1, "pass 7 must share physical state slot ep == 1");
  CHECK_EQ_F(LoopPackRuntime::loom_pass_gamma(0), 1.0f, "loom_pass_gamma(0) == 1.0f");
  CHECK_EQ_F(LoopPackRuntime::loom_pass_gamma(1), 1.0f, "loom_pass_gamma(1) == 1.0f");
  CHECK_EQ_F(LoopPackRuntime::loom_pass_gamma(2), 1.0f, "loom_pass_gamma(2) == 1.0f");
  CHECK_EQ_F(LoopPackRuntime::loom_pass_gamma(3), std::sqrt(2.0f / 3.0f), "loom_pass_gamma(3) == sqrt(2/3)");
  CHECK_EQ_F(LoopPackRuntime::loom_pass_gamma(4), std::sqrt(0.5f), "loom_pass_gamma(4) == sqrt(2/4)");

  std::printf("[PASS] All Weitzman default-ON schedule, Wave 16-C T=8 PLT, env precedence, and Pass-1 invariance checks passed!\n");
  return 0;
}
