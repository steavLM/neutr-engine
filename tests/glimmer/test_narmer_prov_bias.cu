// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Standalone CUDA unit test for NEUTRPRV v2 (prov=5) inside NoPe-Gist / narmer-orbital attention.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata_glimmer_narmer_orbital.cuh"
#include "strata_glimmer_nope_gist.cuh"
#include "strata_glimmer_prov_bias.cuh"

static void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA FAIL [%s]: %s\n", msg, cudaGetErrorString(err));
    std::exit(1);
  }
}

static void check_true(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "ASSERT FAIL: %s\n", msg);
    std::exit(1);
  }
}

int main() {
  using namespace glimmer_nope_gist;
  using namespace glimmer_narmer_orbital;
  using namespace glimmer_prov;

  // 1. Fail-closed :8085 lossless rejection
  ProvBiasState s8085;
  ProvBiasLoadOptions lo{};
  lo.is_lossless_8085 = true;
  check_true(s8085.init_from_file("/nonexistent/prov.bin", 52, 32, 1, 2048, lo) == PROV_ERR_FORBIDDEN_8085,
             ":8085 must reject fail-closed");
  check_true(s8085.allocated_bytes == 0u, ":8085 must allocate 0 B");
  std::puts("PASS [1]: :8085 lossless fail-closed reject (0 B allocated)");

  // 2. Build a synthetic NEUTRPRV v2 52x32x6 table where prov=5 strongly penalizes and prov=2 penalizes
  const char* tmp_path = "/tmp/test_narmer_prov6_tmp.bin";
  std::vector<float> h_tbl(52 * 32 * 6, 0.0f);
  for (int l = 0; l < 52; ++l) {
    for (int qh = 0; qh < 32; ++qh) {
      const size_t base = (static_cast<size_t>(l) * 32 + qh) * 6;
      h_tbl[base + PROV_SYSTEM]             = 0.0f;
      h_tbl[base + PROV_VERIFIED_TOOL]      = 0.5f;
      h_tbl[base + PROV_UNTRUSTED_EXTERNAL] = -6.0f;
      h_tbl[base + PROV_PRIOR_SELF]         = -1.0f;
      h_tbl[base + PROV_CURRENT_SELF]       = 0.0f;
      h_tbl[base + PROV_RECALLED_STALE_KV]  = -12.0f;
    }
  }
  check_true(write_prov_bias_file(tmp_path, h_tbl.data(), 52, 32, 6) == PROV_OK, "write synthetic NEUTRPRV v2");

  ProvBiasState ps;
  ProvBiasLoadOptions sup{};
  sup.is_lossless_8085 = false;
  check_true(ps.init_from_file(tmp_path, 52, 32, 1, 2048, sup) == PROV_OK, "load NEUTRPRV v2");
  check_true(ps.allocated_bytes == 39936u + 2048u, "exact O(1) 41,984 B footprint (table + frame_cap)");
  std::remove(tmp_path);
  std::puts("PASS [2]: O(1) 41,984 B NEUTRPRV v2 table + frame_cap tags loaded");

  // 3. Allocate a minimal NoPe-Gist frame and populate 2 equal-K slots with distinct V values:
  //    slot 0 (mass=1, tag=PROV_CURRENT_SELF=4) -> V = +1
  //    slot 1 (mass=1, tag=PROV_RECALLED_STALE_KV=5) -> V = -1
  NoPeGistFrameConfig fcfg{};
  fcfg.mode              = KvCompactionMode::NARMER_NOPE_FP4_8086;
  fcfg.num_global_layers = 1;
  fcfg.num_kv_heads      = 2;
  fcfg.head_dim          = 128;
  fcfg.anchor_cap        = 64;
  fcfg.gist_cap          = 384;
  fcfg.recalled_cap      = 256;
  fcfg.bridge_cap        = 128;
  fcfg.window_cap        = 1216;
  check_true(fcfg.frame_cap() == 2048, "frame_cap == 2048");

  NoPeGistFrameDevice frame;
  check_true(frame.init(fcfg, /*zero_slab=*/true), "frame.init");

  // Write identical K=0, mass=1, bias=0, and distinct V (+1 on slot 0, -1 on slot 1) via FP32->NVFP4 scale
  // Simpler exact test: zero K -> dot == 0 for both slots, so softmax depends SOLELY on prov_bias!
  // V nibble = 2 (fp4 E2M1 value = +1.0) with scale = 0x3C (fp8 E4M3 -> 1.0? wait: use same scale + opposite sign bit 0x8 vs 0x0!)
  std::vector<uint8_t> h_v0(64, 0x22u);  // +1.0 packed E2M1
  std::vector<uint8_t> h_v1(64, 0xAAu);  // -1.0 packed E2M1 (sign bit set: 0x8 | 0x2 = 0xA)
  std::vector<uint8_t> h_sc(8, 0x38u);   // positive FP8 E4M3 scale (1.0)
  float one = 1.0f;
  for (int h = 0; h < 2; ++h) {
    const size_t base = static_cast<size_t>(h) * 2048u;
    check_cuda(cudaMemcpy(frame.d_v_q + (base + 0) * 64u, h_v0.data(), 64, cudaMemcpyHostToDevice), "v0");
    check_cuda(cudaMemcpy(frame.d_v_q + (base + 1) * 64u, h_v1.data(), 64, cudaMemcpyHostToDevice), "v1");
    check_cuda(cudaMemcpy(frame.d_v_sc + (base + 0) * 8u, h_sc.data(), 8, cudaMemcpyHostToDevice), "sc0");
    check_cuda(cudaMemcpy(frame.d_v_sc + (base + 1) * 8u, h_sc.data(), 8, cudaMemcpyHostToDevice), "sc1");
    check_cuda(cudaMemcpy(frame.d_mass + base + 0, &one, sizeof(float), cudaMemcpyHostToDevice), "m0");
    check_cuda(cudaMemcpy(frame.d_mass + base + 1, &one, sizeof(float), cudaMemcpyHostToDevice), "m1");
  }

  std::vector<__nv_bfloat16> h_q(32 * 128, __float2bfloat16(0.0f));
  __nv_bfloat16* d_q = nullptr;
  __nv_bfloat16* d_o_off = nullptr;
  __nv_bfloat16* d_o_on  = nullptr;
  __nv_bfloat16* d_o_pf  = nullptr;
  check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)), "d_q");
  check_cuda(cudaMalloc(&d_o_off, h_q.size() * sizeof(__nv_bfloat16)), "d_o_off");
  check_cuda(cudaMalloc(&d_o_on, h_q.size() * sizeof(__nv_bfloat16)), "d_o_on");
  check_cuda(cudaMalloc(&d_o_pf, h_q.size() * sizeof(__nv_bfloat16)), "d_o_pf");
  check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cp_q");

  uint8_t h_tags[2] = {PROV_CURRENT_SELF, PROV_RECALLED_STALE_KV};
  check_cuda(cudaMemcpy(ps.d_kv_prov, h_tags, 2, cudaMemcpyHostToDevice), "cp_tags");
  const float* d_l3_bias = ps.d_bias + static_cast<size_t>(3) * 32u * 6u;

  // Decode: OFF -> exact average = 0.0; ON -> slot 0 dominates (+1.0) because slot 1 has -12.0 bias!
  check_cuda(launch_nope_gist_attn_decode<__nv_bfloat16>(d_q, frame, 0, d_o_off, 32, 2, 0.1f, nullptr), "dec_off");
  check_cuda(launch_nope_gist_attn_decode<__nv_bfloat16>(d_q, frame, 0, d_o_on,  32, 2, 0.1f, nullptr, d_l3_bias, ps.d_kv_prov, 6), "dec_on");
  // Prefill M=1: active_len=2
  k_narmer_orbital_attn_prefill<<<dim3(32u, 1u), 256u>>>(
      d_q, frame.d_k_q, frame.d_k_sc, frame.d_v_q, frame.d_v_sc,
      frame.d_mass, frame.d_attn_bias, d_o_pf, 2048, 2, 16, 32, 1, 0.1f,
      d_l3_bias, ps.d_kv_prov, 6);
  check_cuda(cudaDeviceSynchronize(), "sync");

  std::vector<__nv_bfloat16> o_off(32 * 128), o_on(32 * 128), o_pf(32 * 128);
  check_cuda(cudaMemcpy(o_off.data(), d_o_off, o_off.size() * 2, cudaMemcpyDeviceToHost), "rd_off");
  check_cuda(cudaMemcpy(o_on.data(),  d_o_on,  o_on.size()  * 2, cudaMemcpyDeviceToHost), "rd_on");
  check_cuda(cudaMemcpy(o_pf.data(),  d_o_pf,  o_pf.size()  * 2, cudaMemcpyDeviceToHost), "rd_pf");

  const float v_off = __bfloat162float(o_off[0]);
  const float v_on  = __bfloat162float(o_on[0]);
  const float v_pf  = __bfloat162float(o_pf[0]);
  std::printf("INFO: decode_off=%.6f decode_on=%.6f prefill_on=%.6f\n", v_off, v_on, v_pf);
  check_true(std::fabs(v_off) < 1e-3f, "disabled must produce exact balanced ~0.0");
  check_true(v_on > 0.999f, "prov=5 (-12.0) must suppress slot 1 -> decode_on ~ +1.0");
  check_true(std::fabs(v_on - v_pf) < 1e-4f, "prefill and decode prov_bias must match");
  std::puts("PASS [3]: decode & prefill NEUTRPRV v2 prov=5 bias match & suppress stale KV");

  // 4. Verify tag shift matches compaction window shift
  k_narmer_prov_fill_band<<<1u, 128u>>>(ps.d_kv_prov, 2048, 832, 4, PROV_UNTRUSTED_EXTERNAL);
  k_narmer_prov_fill_band<<<1u, 128u>>>(ps.d_kv_prov, 2048, 836, 4, PROV_VERIFIED_TOOL);
  k_narmer_prov_shift_window_to_bridge<<<1u, 128u>>>(ps.d_kv_prov, 2048, 704, 832, 8, 4);
  check_cuda(cudaDeviceSynchronize(), "shift_sync");
  uint8_t br[4]{}, wn[4]{};
  check_cuda(cudaMemcpy(br, ps.d_kv_prov + 704, 4, cudaMemcpyDeviceToHost), "rd_br");
  check_cuda(cudaMemcpy(wn, ps.d_kv_prov + 832, 4, cudaMemcpyDeviceToHost), "rd_wn");
  for (int i = 0; i < 4; ++i) {
    check_true(br[i] == PROV_UNTRUSTED_EXTERNAL, "absorbed tags moved to bridge");
    check_true(wn[i] == PROV_VERIFIED_TOOL, "remaining tags shifted down in window");
  }
  std::puts("PASS [4]: frame prov tag shift matches window->bridge compaction");

  cudaFree(d_q); cudaFree(d_o_off); cudaFree(d_o_on); cudaFree(d_o_pf);
  frame.destroy();
  ps.destroy();
  std::puts("ALL NARMER PROV_BIAS TESTS PASSED!");
  return 0;
}
