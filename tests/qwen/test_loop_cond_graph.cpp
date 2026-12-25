// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_loop_cond_graph.cpp — Standalone Host Compilation & Semantic Verification
//                            for strata_loop_cond_graph.cuh (GCPU Upgrade #1)
//
// Build & run on macOS / Linux host (fallback mode):
//   clang++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I.. test_loop_cond_graph.cpp -o test_loop_cond_graph && ./test_loop_cond_graph
// =============================================================================

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>

#include "strata_loop_cond_graph.cuh"

static void test_support_info() {
  static_assert(strata::CondGraphSupportInfo::min_cudart_version() == 12040,
                "Minimum CUDART version must be 12040 (CUDA 12.4)");
#if STRATA_HAS_LOOP_COND_GRAPH
  static_assert(strata::CondGraphSupportInfo::compiled_with_cond_graphs(),
                "Expected conditional graphs enabled");
  static_assert(strata::CondGraphSupportInfo::supports_zero_sync_halt(),
                "Expected zero-sync halt enabled");
#else
  static_assert(!strata::CondGraphSupportInfo::compiled_with_cond_graphs(),
                "Expected conditional graphs disabled in host fallback");
  static_assert(!strata::CondGraphSupportInfo::supports_zero_sync_halt(),
                "Expected zero-sync halt disabled in host fallback");
  assert(!strata::CondGraphSupportInfo::runtime_enabled());
#endif
  strata::CondGraphSupportInfo info = strata::StrataLoopCondGraphPool::support_info();
  assert(info.min_cudart_version() == 12040);
  assert(info.compiled_with_cond_graphs() == strata::StrataLoopCondGraphPool::is_supported());
  assert(info.supports_zero_sync_halt() == info.compiled_with_cond_graphs());
}

static void test_pool_fallback_apis_and_lifecycle() {
  using Pool = strata::StrataLoopCondGraphPool;

  const uint64_t k0 = Pool::make_key(strata::LOOP_COND_KIND_SINGLE_DECODE, 6, 1, 0u);
  const uint64_t k1 = Pool::make_key(strata::LOOP_COND_KIND_SINGLE_VERIFY, 6, 1, 0u);
  const uint64_t k2 = Pool::make_key(strata::LOOP_COND_KIND_SINGLE_DECODE, 8, 1, 0u);
  const uint64_t k3 = Pool::make_key(strata::LOOP_COND_KIND_BATCH_DECODE,  6, 8, 0u);
  const uint64_t k4 = Pool::make_key(strata::LOOP_COND_KIND_RESIDENT_KWAY, 32, 4, 0x3u);
  assert(k0 != k1 && k0 != k2 && k0 != k3 && k0 != k4 && k1 != k2);

  Pool pool;
  assert(pool.size() == 0);
  assert(pool.total_launches() == 0);
  assert(!pool.has_slot(k0));
  assert(!pool.has_exec(k0));
  assert(pool.launch_count(k0) == 0);
  assert(pool.slot_handle_count(k0) == 0);

  // Null output parameter checks
  assert(pool.create_root_graph(k0, nullptr) == strata::kLoopCondInvalidArg);
  assert(pool.create_conditional_handle(k0, nullptr) == strata::kLoopCondInvalidArg);
  assert(Pool::create_conditional_handle_raw(nullptr, nullptr) == strata::kLoopCondInvalidArg);
  assert(Pool::add_if_node(nullptr, nullptr, 0, 0, nullptr, nullptr) == strata::kLoopCondInvalidArg);
  assert(Pool::add_while_node(nullptr, nullptr, 0, 0, nullptr, nullptr) == strata::kLoopCondInvalidArg);
  assert(Pool::add_halt_if_kernel_node(nullptr, nullptr, 0, nullptr, 1, 0.05f, 0, nullptr, 2, nullptr) ==
         strata::kLoopCondInvalidArg);
  assert(Pool::add_resident_while_seed_node(nullptr, nullptr, 0, nullptr, nullptr, nullptr, 4, 0, nullptr) ==
         strata::kLoopCondInvalidArg);
  assert(Pool::add_resident_while_ctrl_node(nullptr, nullptr, 0, nullptr, nullptr, nullptr, 4, 0, nullptr) ==
         strata::kLoopCondInvalidArg);

  // Valid out-pointers in fallback mode return kLoopCondUnsupported cleanly
  strata::LoopCondGraph_t     g = nullptr;
  strata::LoopCondHandle_t    h = 0;
  strata::LoopCondGraphNode_t n = nullptr;
  strata::LoopCondGraph_t     body = nullptr;

  assert(pool.create_root_graph(k0, &g, 6, 1) == strata::kLoopCondUnsupported);
  assert(g == nullptr);
  assert(pool.create_conditional_handle(k0, &h, 0u, 0u) == strata::kLoopCondUnsupported);
  assert(h == 0);
  assert(Pool::create_conditional_handle_raw(g, &h, 1u, 1u) == strata::kLoopCondUnsupported);
  assert(Pool::add_if_node(g, nullptr, 0, h, &n, &body) == strata::kLoopCondUnsupported);
  assert(Pool::add_while_node(g, nullptr, 0, h, &n, &body) == strata::kLoopCondUnsupported);
  assert(Pool::add_halt_if_kernel_node(g, nullptr, 0, nullptr, 4, 0.05f, h, nullptr, 2, &n) ==
         strata::kLoopCondUnsupported);
  assert(Pool::add_resident_while_seed_node(g, nullptr, 0, nullptr, nullptr, nullptr, 8, h, &n) ==
         strata::kLoopCondUnsupported);
  assert(Pool::add_resident_while_ctrl_node(g, nullptr, 0, nullptr, nullptr, nullptr, 8, h, &n) ==
         strata::kLoopCondUnsupported);

  auto dummy_body = [](strata::LoopCondStream_t) {};
  auto dummy_pass = [](strata::LoopCondStream_t, int32_t, bool) {};
  assert(Pool::capture_into_graph(nullptr, g, dummy_body) == strata::kLoopCondUnsupported);
  assert(Pool::inject_if_into_capturing_stream(nullptr, nullptr, h, dummy_body, &n) ==
         strata::kLoopCondUnsupported);

  // High-level cascade invalid arg checks + fallback return
  int32_t halted_pass = -1;
  float vel[4] = {0.01f, 0.02f, 0.03f, 0.04f};
  assert(pool.capture_loop_halt_cascade(k0, nullptr, 0, 2, vel, 4, 0.05f, &halted_pass,
                                        dummy_body, dummy_pass, dummy_body) == strata::kLoopCondInvalidArg);
  assert(pool.capture_loop_halt_cascade(k0, nullptr, 9, 2, vel, 4, 0.05f, &halted_pass,
                                        dummy_body, dummy_pass, dummy_body) == strata::kLoopCondInvalidArg);
  assert(pool.capture_loop_halt_cascade(k0, nullptr, 6, 2, vel, 0, 0.05f, &halted_pass,
                                        dummy_body, dummy_pass, dummy_body) == strata::kLoopCondInvalidArg);
  assert(pool.capture_loop_halt_cascade(k0, nullptr, 6, 2, vel, 4, 0.05f, &halted_pass,
                                        dummy_body, dummy_pass, dummy_body) == strata::kLoopCondUnsupported);

  // High-level resident WHILE invalid arg checks + fallback return
  int32_t step_cnt = 0;
  assert(pool.capture_resident_while(k4, nullptr, nullptr, nullptr, nullptr, 16, dummy_body) ==
         strata::kLoopCondInvalidArg);
  assert(pool.capture_resident_while(k4, nullptr, nullptr, nullptr, &step_cnt, -1, dummy_body) ==
         strata::kLoopCondInvalidArg);
  assert(pool.capture_resident_while(k4, nullptr, nullptr, nullptr, &step_cnt, 16, dummy_body) ==
         strata::kLoopCondUnsupported);

  assert(pool.instantiate(k0) == strata::kLoopCondUnsupported);
  assert(pool.launch(k0, nullptr) == strata::kLoopCondUnsupported);

  // Move semantics & idempotent destroy
  Pool moved(std::move(pool));
  Pool moved2;
  moved2 = std::move(moved);
  moved2.destroy_slot(k0);
  moved2.destroy();
  moved2.destroy();
  assert(moved2.size() == 0);
}

static void test_halt_if_decision_parity() {
  using strata::loop_cond_detail::eval_halt_if_decision_host;

  int32_t halted_pass = 999;
  float max_v = -1.0f;

  // 1. All tokens strictly below halt_eps -> HALT (cond = 0u)
  const float v_halt[4] = {0.010f, 0.049f, 0.002f, 0.031f};
  assert(eval_halt_if_decision_host(v_halt, 4, 0.05f, &halted_pass, 2, &max_v) == 0u);
  assert(halted_pass == 2);
  assert(std::fabs(max_v - 0.049f) < 1e-6f);

  // 2. Exact boundary max_vel == halt_eps -> CONTINUE (cond = 1u) and clears halted_pass to -1
  const float v_tie[4] = {0.010f, 0.050f, 0.002f, 0.031f};
  assert(eval_halt_if_decision_host(v_tie, 4, 0.05f, &halted_pass, 2, &max_v) == 1u);
  assert(halted_pass == -1);
  assert(std::fabs(max_v - 0.050f) < 1e-6f);

  // 3. One token above threshold -> CONTINUE (cond = 1u)
  const float v_cont[4] = {0.001f, 0.002f, 0.120f, 0.003f};
  assert(eval_halt_if_decision_host(v_cont, 4, 0.05f, &halted_pass, 3, &max_v) == 1u);
  assert(halted_pass == -1);

  // 4. NaN or Inf velocity -> MUST NOT halt (cond = 1u)
  const float v_nan[3] = {0.001f, std::numeric_limits<float>::quiet_NaN(), 0.002f};
  assert(eval_halt_if_decision_host(v_nan, 3, 0.05f, &halted_pass, 2) == 1u);
  assert(halted_pass == -1);

  const float v_inf[3] = {0.001f, std::numeric_limits<float>::infinity(), 0.002f};
  assert(eval_halt_if_decision_host(v_inf, 3, 0.05f, &halted_pass, 2) == 1u);
  assert(halted_pass == -1);

  // 5. Disabled halt_eps (<= 0 or NaN) or M <= 0 or null -> MUST NOT halt (cond = 1u)
  assert(eval_halt_if_decision_host(v_halt, 4, 0.0f, &halted_pass, 2) == 1u);
  assert(eval_halt_if_decision_host(v_halt, 4, -0.1f, &halted_pass, 2) == 1u);
  assert(eval_halt_if_decision_host(v_halt, 4, std::numeric_limits<float>::quiet_NaN(), &halted_pass, 2) == 1u);
  assert(eval_halt_if_decision_host(v_halt, 0, 0.05f, &halted_pass, 2) == 1u);
  assert(eval_halt_if_decision_host(nullptr, 4, 0.05f, &halted_pass, 2) == 1u);

  // 6. Simulate multi-pass T=8 cascade replay without host memset between launches
  // Launch A: halts at pass 2
  assert(eval_halt_if_decision_host(v_halt, 4, 0.05f, &halted_pass, 2) == 0u);
  assert(halted_pass == 2);
  // Launch B: continues at pass 2, continues at pass 3, halts at pass 4
  assert(eval_halt_if_decision_host(v_cont, 4, 0.05f, &halted_pass, 2) == 1u);
  assert(halted_pass == -1);
  assert(eval_halt_if_decision_host(v_cont, 4, 0.05f, &halted_pass, 3) == 1u);
  assert(halted_pass == -1);
  assert(eval_halt_if_decision_host(v_halt, 4, 0.05f, &halted_pass, 4) == 0u);
  assert(halted_pass == 4);
  // Launch C: runs full T=8 (never halts)
  for (int32_t p = 2; p <= 6; ++p) {
    assert(eval_halt_if_decision_host(v_cont, 4, 0.05f, &halted_pass, p) == 1u);
  }
  assert(halted_pass == -1);
}

static void test_resident_while_and_kway_cancellation() {
  using strata::loop_cond_detail::eval_resident_while_seed_host;
  using strata::loop_cond_detail::eval_resident_while_ctrl_host;

  strata::ResidentWhileCtrlBuf buf;
  assert(!buf.ready());
  assert(buf.init() == strata::kLoopCondOk);
  assert(buf.ready());

  // 1. Standard bounded multi-step decode (max_steps = 5, 1 slot active)
  buf.reset(0b0001);
  int32_t steps_executed = 0;
  uint32_t go = eval_resident_while_seed_host(
      buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 5);
  while (go != 0u) {
    ++steps_executed;
    go = eval_resident_while_ctrl_host(
        buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 5);
  }
  assert(steps_executed == 5);
  assert(buf.current_step() == 5);

  // 2. max_steps == 0 -> 0 iterations
  buf.reset(0b0001);
  go = eval_resident_while_seed_host(
      buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 0);
  assert(go == 0u);
  assert(buf.current_step() == 0);

  // 3. max_steps == 1 -> exactly 1 iteration
  buf.reset(0b0001);
  steps_executed = 0;
  go = eval_resident_while_seed_host(
      buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 1);
  while (go != 0u) {
    ++steps_executed;
    go = eval_resident_while_ctrl_host(
        buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 1);
  }
  assert(steps_executed == 1);
  assert(buf.current_step() == 1);

  // 4. K-way branching (4 branches active = 0b1111):
  //    - After step 1, sibling cancels losing branches 1,2,3 (cancel = 0b1110) -> branch 0 continues!
  //    - After step 3, branch 0 is also cancelled (cancel |= 0b0001) -> instant early termination at step 3!
  buf.reset(0b1111);
  steps_executed = 0;
  go = eval_resident_while_seed_host(
      buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 32);
  while (go != 0u) {
    ++steps_executed;
    if (steps_executed == 1) {
      buf.cancel_bits(0b1110);  // branches 1,2,3 lost; branch 0 still live
    } else if (steps_executed == 3) {
      buf.cancel_bits(0b0001);  // branch 0 also cancelled -> exit immediately
    }
    go = eval_resident_while_ctrl_host(
        buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 32);
  }
  assert(steps_executed == 3);
  assert(buf.current_step() == 3);

  // 5. All slots finish naturally (active_mask becomes 0 at step 2)
  buf.reset(0b0011);
  steps_executed = 0;
  go = eval_resident_while_seed_host(
      buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 16);
  while (go != 0u) {
    ++steps_executed;
    if (steps_executed == 2) buf.set_active_mask(0);
    go = eval_resident_while_ctrl_host(
        buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 16);
  }
  assert(steps_executed == 2);

  // 6. Pre-cancelled before launch -> 0 iterations executed
  buf.reset(0b1111);
  buf.cancel_all();
  go = eval_resident_while_seed_host(
      buf.device_cancel_mask(), buf.device_active_mask(), buf.device_step_counter(), 16);
  assert(go == 0u);
  assert(buf.current_step() == 0);

  // 7. Null active_mask defaults to single slot (1u), null step_counter terminates safely after 1 check
  int32_t cancel_one = 0;
  int32_t sc = 0;
  assert(eval_resident_while_seed_host(&cancel_one, nullptr, &sc, 4) == 1u);
  cancel_one = 1;
  assert(eval_resident_while_ctrl_host(&cancel_one, nullptr, &sc, 4) == 0u);
  cancel_one = 0;
  assert(eval_resident_while_ctrl_host(&cancel_one, nullptr, nullptr, 4) == 0u);

  // 8. Move semantics + deterministic cleanup
  strata::ResidentWhileCtrlBuf moved_buf(std::move(buf));
  assert(!buf.ready());
  assert(moved_buf.ready());
  moved_buf.destroy();
  moved_buf.destroy();
  assert(!moved_buf.ready());
}

static void test_weitzman_per_pass_halt_eps_parity() {
  using strata::loop_cond_detail::eval_halt_if_decision_host;

  const float v[4] = {0.10f, 0.35f, 0.22f, 0.18f};  // max_vel = 0.35f
  int32_t halted_pass = -1;

  // 1. Uniform table == scalar halt_eps is 100% bit-identical across passes 1..6
  const float uniform_tbl[8] = {0.99f, 0.40f, 0.40f, 0.40f, 0.40f, 0.40f, 0.40f, 0.40f};
  for (int32_t p = 1; p <= 6; ++p) {
    int32_t hp_sc = -9, hp_pp = -9;
    float mv_sc = -1.0f, mv_pp = -1.0f;
    const uint32_t c_sc = eval_halt_if_decision_host(v, 4, 0.40f, &hp_sc, p, &mv_sc, nullptr);
    const uint32_t c_pp = eval_halt_if_decision_host(v, 4, 0.01f, &hp_pp, p, &mv_pp, uniform_tbl);
    assert(c_sc == c_pp && hp_sc == hp_pp && mv_sc == mv_pp && c_pp == 0u && hp_pp == p);
  }

  // 2. Pass-1 invariance: pass_idx == 0 NEVER reads table (falls back to scalar=0.0 -> continue)
  assert(eval_halt_if_decision_host(v, 4, 0.0f, &halted_pass, 0, nullptr, uniform_tbl) == 1u);
  assert(halted_pass == -1);

  // 3. Non-uniform Weitzman schedule: pass 1,2 open (0.0 -> continue), pass 3 tight (0.30 -> continue since 0.35>=0.30),
  //    pass 4 relaxed (0.45 -> halt since 0.35 < 0.45)!
  const float wz_tbl[8] = {0.0f, 0.0f, 0.0f, 0.30f, 0.45f, 0.60f, 0.75f, 0.0f};
  assert(eval_halt_if_decision_host(v, 4, 0.03f, &halted_pass, 1, nullptr, wz_tbl) == 1u);
  assert(halted_pass == -1);
  assert(eval_halt_if_decision_host(v, 4, 0.03f, &halted_pass, 2, nullptr, wz_tbl) == 1u);
  assert(halted_pass == -1);
  assert(eval_halt_if_decision_host(v, 4, 0.03f, &halted_pass, 3, nullptr, wz_tbl) == 1u);
  assert(halted_pass == -1);
  assert(eval_halt_if_decision_host(v, 4, 0.03f, &halted_pass, 4, nullptr, wz_tbl) == 0u);
  assert(halted_pass == 4);

  // 4. Built-in default-ON WZ-Hyb0.5-ExpDP (min_T=3) schedule & env helper check
  const float* def_tbl = strata::loop_cond_detail::kDefaultWeitzmanHaltEps;
  assert(def_tbl[0] == 0.0f && def_tbl[1] == 0.0f && def_tbl[2] == 0.0f && def_tbl[7] == 0.0f);
  assert(def_tbl[3] > 0.0f && def_tbl[4] > 0.0f && def_tbl[5] > 0.0f && def_tbl[6] > 0.0f);
  assert(eval_halt_if_decision_host(v, 4, 0.0f, &halted_pass, 0, nullptr, def_tbl) == 1u);
  assert(eval_halt_if_decision_host(v, 4, 0.0f, &halted_pass, 2, nullptr, def_tbl) == 1u);
  assert(eval_halt_if_decision_host(v, 4, 0.0f, &halted_pass, 3, nullptr, def_tbl) == 1u);  // 0.35 >= 0.1416
  assert(eval_halt_if_decision_host(v, 4, 0.0f, &halted_pass, 4, nullptr, def_tbl) == 0u);  // 0.35 < 0.3848
  unsetenv("NEUTR_WEITZMAN_HALT_EPS");
  assert(strata::loop_cond_detail::weitzman_halt_eps_env_enabled());
  setenv("NEUTR_WEITZMAN_HALT_EPS", "0", 1);
  assert(!strata::loop_cond_detail::weitzman_halt_eps_env_enabled());
  setenv("NEUTR_WEITZMAN_HALT_EPS", "false", 1);
  assert(!strata::loop_cond_detail::weitzman_halt_eps_env_enabled());
  setenv("NEUTR_WEITZMAN_HALT_EPS", "1", 1);
  assert(strata::loop_cond_detail::weitzman_halt_eps_env_enabled());
  unsetenv("NEUTR_WEITZMAN_HALT_EPS");
}

int main() {
  test_support_info();
  test_pool_fallback_apis_and_lifecycle();
  test_halt_if_decision_parity();
  test_weitzman_per_pass_halt_eps_parity();
  test_resident_while_and_kway_cancellation();
  std::printf("[PASS] test_loop_cond_graph: all host fallback, lifecycle, halt-IF, Weitzman per-pass, and resident-WHILE checks passed.\n");
  return 0;
}
