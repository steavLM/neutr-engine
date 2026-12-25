// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_photon_stub.cpp — Standalone Host Verification for strata_photon_stub.cuh
//
// Build & run under both C++17 and C++20 with strict warnings as errors:
//   g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror -Iengines/qwen tests/qwen/test_photon_stub.cpp -o /tmp/test_photon_stub_17 && /tmp/test_photon_stub_17
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -Iengines/qwen tests/qwen/test_photon_stub.cpp -o /tmp/test_photon_stub_20 && /tmp/test_photon_stub_20
// =============================================================================

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "strata_photon_stub.cuh"

static void test_constants() {
  static_assert(strata::kPhotonMaxGdnLayers == 32);
  static_assert(strata::kPhotonMaxQsaLayers == 16);
  static_assert(strata::kPhotonMaxWinToks   == 8160);
  static_assert(strata::kPhotonSubWinToks   == 1008);
  static_assert(strata::kPhotonMaxSubWins   == 16);
  static_assert(strata::kPhotonMaxSigTiles  == 32768);
  static_assert(strata::kPhotonLazyMaxSlots == 4);
}

static void test_header_and_layer_structs() {
  strata::PhotonHeader hdr{};
  assert(hdr.magic[0] == '\0' && hdr.magic[1] == '\0' &&
         hdr.magic[2] == '\0' && hdr.magic[3] == '\0');
  assert(hdr.version == 0);
  assert(hdr.hidden_size == 0);
  assert(hdr.num_streams == 0);
  assert(hdr.compress_factor == 0);
  assert(hdr.chunk_gate_dim == 0);
  assert(hdr.chunk_refine_dim == 0);
  assert(hdr.skip_hidden_dim == 0);
  assert(hdr.skip_out_dim == 0);
  assert(hdr.num_gdn_layers == 0);
  assert(hdr.num_qsa_layers == 0);

  strata::PhotonGdnLayerGate gate{};
  assert(gate.decay_mult == nullptr);
  assert(gate.beta_bias == nullptr);
  assert(gate.v_scale == nullptr);
  assert(gate.c_eff == nullptr);

  strata::PhotonQsaSkipLayer skip{};
  assert(skip.norm_w == nullptr);
  assert(skip.w1 == nullptr);
  assert(skip.w2 == nullptr);
  assert(skip.conv_w == nullptr);
  assert(skip.diff_w == nullptr);
  assert(skip.pos_bias == nullptr);
  assert(skip.coarse_alpha == nullptr);
  assert(skip.skip_hidden == 1024);
  assert(!skip.is_v3);
}

static void test_teacher_hook_and_pass_ctx() {
  strata::PhotonTeacherHook th{};
  assert(th.compress_factor == 8);
  assert(th.n_toks == 0);
  assert(th.M_c == 0);
  assert(th.n_q_probes == 0);
  assert(!th.is_coarse_pass);
  assert(th.d_hbar2_tmp == nullptr);
  assert(th.d_coarse_tmp == nullptr);
  assert(th.d_cap_f16 == nullptr);
  assert(th.d_cap_ba_f32 == nullptr);
  assert(th.h_qsa_k_ex_f16 == nullptr);
  assert(th.h_qsa_v_ex_f16 == nullptr);
  assert(th.h_qsa_idxk_ex_f16 == nullptr);
  assert(th.h_qsa_kc_f16 == nullptr);
  assert(th.h_qsa_vc_f16 == nullptr);
  assert(th.h_qsa_idxkc_f16 == nullptr);
  assert(th.h_gdn_qkv_c_f16 == nullptr);
  assert(th.h_gdn_ba_c_f32 == nullptr);
  assert(th.h_qsa_q_ex_f16 == nullptr);
  assert(th.h_qsa_idxq_ex_f16 == nullptr);

  strata::PhotonPassCtx ctx{};
  assert(ctx.mode == 0);
  assert(ctx.slot_id == 0);
  assert(ctx.win_base_pos == 0);
  assert(ctx.win_tokens == 0);
  assert(ctx.compress_factor == 8);
  assert(ctx.d_hbar2 == nullptr);
  assert(ctx.d_blk_excess == nullptr);
  assert(ctx.probe_blk_lo == 0);
  assert(ctx.probe_blk_hi == 0);
  assert(ctx.d_gdn_anchor == nullptr);
  assert(ctx.teacher_hook == nullptr);
}

static void test_lazy_slot_and_weight_set() {
  strata::PhotonLazySlot ls{};
  assert(!ls.active);
  assert(ls.comp_start == 0);
  assert(ls.comp_end == 0);
  assert(ls.prompt_start_pos == 0);
  assert(ls.decode_steps == 0);
  assert(ls.triggers_used == 0);
  assert(ls.prompt_toks.empty());
  assert(ls.h_exact_mask.empty());
  assert(ls.h_gdn_anchor.empty());

  ls.active = true;
  ls.comp_start = 1024;
  ls.comp_end = 2048;
  ls.prompt_start_pos = 16;
  ls.decode_steps = 3;
  ls.triggers_used = 2;
  ls.prompt_toks.push_back(42);
  ls.h_exact_mask.push_back(1);
  ls.h_gdn_anchor.push_back({});
  ls.clear();
  assert(!ls.active);
  assert(ls.comp_start == 0);
  assert(ls.comp_end == 0);
  assert(ls.prompt_start_pos == 0);
  assert(ls.decode_steps == 0);
  assert(ls.triggers_used == 0);
  assert(ls.prompt_toks.empty());
  assert(ls.h_exact_mask.empty());
  assert(ls.h_gdn_anchor.empty());

  strata::PhotonWeightSet ws{};
  assert(!ws.loaded);
  assert(!ws.chunker_fast_rmspool);
  assert(ws.weight_bytes == 0);
  assert(ws.hdr.compress_factor == 0);
  assert(ws.collapse_w == nullptr);
  assert(ws.gate_norm_w == nullptr);
  assert(ws.gate_w1 == nullptr);
  assert(ws.gate_w2 == nullptr);
  assert(ws.gate_pos_bias == nullptr);
  for (int s = 0; s < 4; ++s) {
    assert(ws.refine_norm_w[s] == nullptr);
    assert(ws.refine_down[s] == nullptr);
    assert(ws.refine_up[s] == nullptr);
  }
  assert(ws.allocs.empty());
  assert(ws.alloc_w(4096) == nullptr);
  assert(ws.weight_bytes == 0);
  assert(!ws.load_from_file("nonexistent.hfp", false, nullptr));
  assert(!ws.load_from_file(nullptr, true, nullptr));
  assert(!ws.loaded);

  ws.loaded = true;
  ws.chunker_fast_rmspool = true;
  ws.weight_bytes = 1234;
  ws.hdr.compress_factor = 4;
  ws.hdr.num_gdn_layers = 30;
  ws.hdr.num_qsa_layers = 10;
  ws.qsa_skip[0].is_v3 = true;
  ws.destroy();
  assert(!ws.loaded);
  assert(!ws.chunker_fast_rmspool);
  assert(ws.weight_bytes == 0);
  assert(ws.hdr.compress_factor == 0);
  assert(!ws.qsa_skip[0].is_v3);
  assert(ws.qsa_skip[0].skip_hidden == 1024);
  assert(ws.gdn_gates[0].v_scale == nullptr);
}

static void test_adapter_defaults_and_methods() {
  static_assert(!std::is_copy_constructible_v<strata::PhotonAdapter::ScopedWeightSelect>);
  static_assert(!std::is_copy_assignable_v<strata::PhotonAdapter::ScopedWeightSelect>);

  strata::PhotonAdapter ph{};
  assert(!ph.loaded);
  assert(!ph.c4_loaded);
  assert(!ph.chunker_fast_rmspool);
  assert(ph.threshold == 8192);
  assert(ph.lazy_spans == 32);
  assert(ph.front_anchor == 1024);
  assert(ph.tail_exact == 1536);
  assert(ph.adaptive_r_thresh == 0.0f);
  assert(ph.adaptive_r_c4 == 0.0f);
  assert(ph.decode_lazy == 0);
  assert(ph.anchor_owner_slot == -1);
  assert(ph.total_vram_bytes == 0);
  assert(ph.scratch_vram_bytes == 0);
  assert(ph.hdr.compress_factor == 0);
  assert(!ph.primary_weights.loaded);
  assert(!ph.c4_weights.loaded);
  assert(ph.collapse_w == nullptr);
  assert(ph.gate_norm_w == nullptr);
  assert(ph.gate_w1 == nullptr);
  assert(ph.gate_w2 == nullptr);
  assert(ph.gate_pos_bias == nullptr);
  for (int s = 0; s < 4; ++s) {
    assert(ph.refine_norm_w[s] == nullptr);
    assert(ph.refine_down[s] == nullptr);
    assert(ph.refine_up[s] == nullptr);
  }
  assert(ph.gdn_gates[0].decay_mult == nullptr);
  assert(ph.qsa_skip[0].w1 == nullptr);
  assert(ph.d_hbar == nullptr);
  assert(ph.d_coarse == nullptr);
  assert(ph.d_coarse_cap_mc == 0);
  assert(ph.d_coarse_bytes == 0);
  assert(ph.d_skip_xn == nullptr);
  assert(ph.d_skip_mid == nullptr);
  assert(ph.d_skip_mid_cap_sh == 0);
  assert(ph.d_skip_mid_bytes == 0);
  assert(ph.d_skip_out == nullptr);
  assert(ph.d_gdn_anchor == nullptr);
  assert(ph.d_blk_excess == nullptr);
  assert(ph.blk_excess_cap == 0);
  assert(ph.d_snap_gdn_S == nullptr);
  assert(ph.d_snap_gdn_conv == nullptr);
  assert(ph.d_snap_ple_conv == nullptr);
  assert(ph.d_snap_qsa_raw == nullptr);
  assert(ph.d_ple_conv_zero == nullptr);
  assert(ph.d_gdn_conv_zero == nullptr);
  assert(ph.d_win_rmsloss == nullptr);
  assert(ph.d_subwin_rmsloss == nullptr);
  assert(ph.h_subwin_rmsloss == nullptr);
  assert(!ph.subwin_r_mapped);
  assert(ph.ev_r_ready == nullptr);
  assert(ph.d_tile_sigs == nullptr);
  assert(ph.d_sim_mat == nullptr);
  assert(ph.d_tile_nov == nullptr);
  assert(ph.d_tile_anom == nullptr);
  assert(ph.d_exact_blk_mask == nullptr);
  assert(ph.d_unexact_blk_hits == nullptr);
  for (int32_t s = 0; s < strata::kPhotonLazyMaxSlots; ++s) {
    assert(!ph.lazy_slots[s].active);
  }
  assert(ph.d_chk_hbar_n == nullptr);
  assert(ph.d_chk_gmid == nullptr);
  assert(ph.d_chk_gout == nullptr);
  assert(ph.d_chk_rin == nullptr);
  assert(ph.d_chk_rmid == nullptr);
  assert(ph.d_chk_rout == nullptr);
  assert(ph.allocs.empty());

  assert(ph.alloc_gpu(8192) == nullptr);
  assert(ph.scratch_vram_bytes == 0);
  assert(!ph.load("adapter.hfp", 4096, 128, 64, 16, 32, 16, nullptr));
  assert(!ph.loaded);
  assert(ph.total_vram_bytes == 0);
  assert(!ph.load_c4("adapter_c4.hfp", 1.25f, nullptr));
  assert(!ph.c4_loaded);
  assert(ph.total_vram_bytes == 0);

  {
    strata::PhotonAdapter::ScopedWeightSelect guard(ph, true);
    assert(&guard.ph == &ph);
    assert(!guard.active_c4);
  }

  ph.apply_weight_set(ph.c4_weights);
  ph.recompute_vram_bytes();
  assert(ph.total_vram_bytes == 0);

  ph.loaded = true;
  ph.c4_loaded = true;
  ph.decode_lazy = 1;
  ph.anchor_owner_slot = 2;
  ph.lazy_slots[2].active = true;
  ph.total_vram_bytes = 999;
  ph.scratch_vram_bytes = 555;
  ph.destroy();
  assert(!ph.loaded);
  assert(!ph.c4_loaded);
  assert(ph.decode_lazy == 0);
  assert(ph.anchor_owner_slot == -1);
  assert(!ph.lazy_slots[2].active);
  assert(ph.total_vram_bytes == 0);
  assert(ph.scratch_vram_bytes == 0);
}

static void test_helpers_and_launchers() {
  strata::PhotonAdapter ph{};
  strata::PhotonTeacherHook th{};

  assert(strata::photon_q_probe_pos(0, 8, 1024) == 0);
  assert(strata::photon_q_probe_pos(7, 8, 1024) == 0);

  strata::launch_photon_teacher_capture_q_probes(th, 0, 64, 16, 256, nullptr, nullptr, nullptr);
  strata::launch_photon_chunk_post_l2(ph, nullptr, 64, 0, nullptr, nullptr);
  strata::launch_photon_chunk_post_l2(ph, nullptr, 64, 0, nullptr, nullptr, nullptr);
  strata::launch_photon_repool_c4_from_streams(ph, nullptr, 64, nullptr);
  strata::launch_photon_skip_kv_nvfp4(
      ph, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      0, 0, 0, 0, 0, 0, nullptr,
      0, 2, 256, 64, 1000000.0f, 1e-6f, 1.0f, 32768.0f, nullptr,
      0, 8, nullptr, nullptr);
}

int main() {
  test_constants();
  test_header_and_layer_structs();
  test_teacher_hook_and_pass_ctx();
  test_lazy_slot_and_weight_set();
  test_adapter_defaults_and_methods();
  test_helpers_and_launchers();
  std::puts("test_photon_stub: PASS");
  return 0;
}
