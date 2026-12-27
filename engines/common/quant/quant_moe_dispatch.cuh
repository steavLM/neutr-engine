// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && \
    (defined(STRATA_BATCH32_MOE_TC_HEADER) || __has_include("strata_batch32_moe_tc.cuh"))
#define STRATA_HAS_B32_MOE_TC 1
// [Galaxy G3.1] Persistent Split-GU / Down Tensor-Core MoE for High-Batch (M=32..192, 0.0 KL)
// Forward declarations ensure both include orders (ggml_quant_kernels.cuh <-> strata_batch32_moe_tc.cuh) compile cleanly.
static inline bool strata_b32_moe_tc_enabled();
static inline bool strata_b32_moe_tc_prefill();
static inline int32_t strata_b32_tc_min_cnt();
static inline void strata_launch_b32_moe_gu_p6_tc(
    const uint8_t* gate_base, int64_t gate_exp_bytes,
    const uint8_t* up_base,   int64_t up_exp_bytes,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t K_exp, int32_t inter, int32_t hidden,
    const float* x_f32, float* act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    const __half* x_h,
    const float* gate_p6_s2, const uint8_t* gate_p6_bo,
    const float* up_p6_s2,   const uint8_t* up_p6_bo,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl, int32_t ws_slot, int32_t m_tok);
static inline bool strata_launch_b32_moe_gu_raw_tc_ext(
    const uint8_t* gate_base, int64_t gate_exp_bytes,
    const uint8_t* up_base,   int64_t up_exp_bytes,
    int32_t raw_rb,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t K_exp, int32_t inter, int32_t hidden,
    const float* x_f32, float* act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    const __half* x_h,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl, int32_t m_tok, __half* act_h);
static inline void strata_launch_b32_moe_down_p6_tc(
    const uint8_t* down_base, int64_t down_exp_bytes,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t hidden, int32_t inter,
    const float* act_f32, float* moe_down_tmp,
    const float* sel_weights, int32_t K_exp, float* moe_out_acc,
    const float* down_p6_s2, const uint8_t* down_p6_bo,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl, int32_t ws_slot, int32_t m_tok);
}  // namespace strata
#if defined(STRATA_BATCH32_MOE_TC_HEADER)
#include STRATA_BATCH32_MOE_TC_HEADER
#else
// Legacy fallback when compiling qwen_device_tu.cu without -DSTRATA_BATCH32_MOE_TC_HEADER.
// Pure-common builds without -Iengines/qwen skip this include cleanly.
#include "strata_batch32_moe_tc.cuh"
#endif
namespace strata {
#else
#define STRATA_HAS_B32_MOE_TC 0
static inline bool strata_b32_raw_gu_mixed_p6_enabled() { return false; }
#endif

static inline bool strata_force_hybrid_f16_m8() {
  static const bool v = (getenv("STRATA_FORCE_HYBRID_F16_M8") && atoi(getenv("STRATA_FORCE_HYBRID_F16_M8")) != 0);
  return v;
}

static inline void dispatch_moe_gate_up_swiglu_grouped_cuda(
    const RawMatrixDesc& gate, int64_t gate_eb,
    const RawMatrixDesc& up,   int64_t up_eb,
    const uint8_t* const* grp_g, const uint8_t* const* grp_u,
    const int32_t* d_n_unique, int32_t max_groups,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt, const int32_t* sorted_entry,
    int32_t K_exp, Q8_1Mat xq, float* act_f32, Q8_1Mat act_q, int32_t n_quant_entries, bool quant_indexed,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl, cudaStream_t stream,
    int32_t prefill_mode = 0, const float* x_f32 = nullptr, NVFP4Mat x_nv = {}, NVFP4Mat act_nv = {},
    int32_t f16_min_cnt = 6, bool contig_act = false, bool direct_nv_out = false,
    const __half* x_h = nullptr,
    bool skip_x_fwht = false,
    const RawMatrixDesc* shexp_gate = nullptr,
    const RawMatrixDesc* shexp_up   = nullptr,
    const float* shexp_gate_w = nullptr,
    float* shexp_gate_s = nullptr,
    bool allow_b32_tc = false,
    const int8_t* x_i8_ext = nullptr,
    const void* x_i8s_ext = nullptr,
    uint32_t* b32_gu_done = nullptr,
    int32_t b32_gu_done_stride = 0,
    const void* b32_shexp = nullptr,
    __half* b32_act_h = nullptr,
    bool* b32_out_shexp_fused = nullptr,
    const uint8_t* b32_all_raw_bo = nullptr,
    const int64_t* gate_exp_off = nullptr,
    const int64_t* up_exp_off = nullptr,
    const float* down_in_s2 = nullptr) {
  if (b32_out_shexp_fused != nullptr) *b32_out_shexp_fused = false;
  if (max_groups <= 0) return;
#ifndef STRATA_HIP_AMD
  (void)skip_x_fwht; (void)shexp_gate; (void)shexp_up; (void)shexp_gate_w; (void)shexp_gate_s;
  (void)x_i8_ext; (void)x_i8s_ext;
#else
  (void)allow_b32_tc; (void)b32_gu_done; (void)b32_gu_done_stride;
  (void)b32_shexp; (void)b32_act_h; (void)b32_all_raw_bo;
  (void)gate_exp_off; (void)up_exp_off; (void)down_in_s2;
#endif
#ifdef STRATA_HIP_AMD
  if ((gate.qtype == GGML_I4_H || gate.qtype == GGML_Q3_H || gate.qtype == GGML_Q2_H) && up.qtype == gate.qtype && x_f32 != nullptr &&
      (gate.cols & 127) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0 &&
      (gate_eb & 15) == 0 && (up_eb & 15) == 0) {
    const int32_t qbits = (gate.qtype == GGML_Q2_H) ? 2 : ((gate.qtype == GGML_Q3_H) ? 3 : 4);
    const bool is_sub4_h = (qbits < 4);
    const int32_t M_tok = (K_exp > 0) ? (n_quant_entries / K_exp) : 0;
    const bool use_wmma = (prefill_mode >= 1 && f16_min_cnt > 0 && x_h != nullptr && M_tok > 0 &&
                           act_q.q == nullptr && n_quant_entries > 0 && (gate.rows & 127) == 0);
    const int32_t cold_max_cnt = use_wmma ? (f16_min_cnt - 1) : 0;
    dim3 grid((gate.rows + 7) >> 3, max_groups);
    if (!use_wmma) {
      __half* x_fw = const_cast<__half*>(x_h);
      const bool fuse_sh_gu = (x_fw != nullptr && M_tok >= 2 && M_tok <= 127 &&
                               shexp_gate != nullptr && shexp_up != nullptr &&
                               shexp_gate->ptr != nullptr && shexp_up->ptr != nullptr &&
                               shexp_gate->qtype == GGML_I4_H && shexp_up->qtype == GGML_I4_H &&
                               shexp_gate->rows == gate.rows && shexp_gate->cols == gate.cols &&
                               (shexp_gate->row_bytes & 15) == 0 && (shexp_up->row_bytes & 15) == 0);
      static const bool v21_moe_sudot4 = !(getenv("STRATA_HIP_V21_MOE_SUDOT4") && atoi(getenv("STRATA_HIP_V21_MOE_SUDOT4")) == 0);
      if (v21_moe_sudot4 && qbits == 4 && M_tok >= 9 && M_tok <= 32 && !fuse_sh_gu &&
          (x_fw != nullptr || (x_i8_ext != nullptr && x_i8s_ext != nullptr)) && (gate.cols & 127) == 0) {
        const int8_t* x_i8_use = x_i8_ext;
        const _Float16* x_i8s_use = reinterpret_cast<const _Float16*>(x_i8s_ext);
        if (x_i8_use == nullptr || x_i8s_use == nullptr) {
          const size_t xi8_b = (static_cast<size_t>(M_tok) * static_cast<size_t>(gate.cols) + 255u) & ~size_t(255u);
          int8_t*   x_i8_w  = reinterpret_cast<int8_t*>(x_fw);
          _Float16* x_i8s_w = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(x_fw) + xi8_b);
          if ((gate.cols & 255) == 0) {
            k_rdna35_fwht_quant_i8_blk<256><<<(M_tok * (gate.cols >> 8) + 7) >> 3, 256, 0, stream>>>(x_f32, x_i8_w, x_i8s_w, M_tok, gate.cols);
          } else {
            k_rdna35_fwht_quant_i8_blk<128><<<(M_tok * (gate.cols >> 7) + 7) >> 3, 256, 0, stream>>>(x_f32, x_i8_w, x_i8s_w, M_tok, gate.cols);
          }
          x_i8_use = x_i8_w;
          x_i8s_use = x_i8s_w;
        }
        k_rdna35_moe_gu_i4h_sudot4_v21<<<dim3((gate.rows + 7) >> 3, max_groups), 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_i8_use, x_i8s_use, act_f32,
            is_neutr, tbl, d_ex, d_tl);
        return;
      }
      static const int32_t v17_moe_min_m = []() {
        const char* ev = getenv("STRATA_HIP_V17_MOE_MIN_M");
        return (ev && ev[0]) ? atoi(ev) : 33;
      }();
      static const int32_t v17_moe_cnt_ov = []() {
        const char* ev = getenv("STRATA_HIP_V17_MOE_MIN_CNT");
        return (ev && ev[0]) ? atoi(ev) : 1;
      }();
      const int32_t v17_min_cnt = v17_moe_cnt_ov;
      const bool use_w4a8_dec = (x_fw != nullptr && qbits == 4 && M_tok >= v17_moe_min_m && M_tok <= 127 &&
                                 (gate.rows & 63) == 0 && (gate.cols & 127) == 0);
      const bool v17_single_pass = (use_w4a8_dec && v17_min_cnt == 1 && !fuse_sh_gu);
      if (v17_single_pass) {
        const size_t xi8_b = (static_cast<size_t>(M_tok) * static_cast<size_t>(gate.cols) + 255u) & ~size_t(255u);
        int8_t*   x_i8  = reinterpret_cast<int8_t*>(x_fw);
        _Float16* x_i8s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(x_fw) + xi8_b);
        if ((gate.cols & 255) == 0) {
          k_rdna35_fwht_quant_i8_blk<256><<<(M_tok * (gate.cols >> 8) + 7) >> 3, 256, 0, stream>>>(x_f32, x_i8, x_i8s, M_tok, gate.cols);
        } else {
          k_rdna35_fwht_quant_i8_blk<128><<<(M_tok * (gate.cols >> 7) + 7) >> 3, 256, 0, stream>>>(x_f32, x_i8, x_i8s, M_tok, gate.cols);
        }
        k_rdna35_moe_gu_i4h_iu8_decode_v17<<<dim3((gate.rows + 63) >> 6, max_groups), 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_i8, x_i8s, act_f32,
            is_neutr, tbl, d_ex, d_tl, 1);
        return;
      }
      if (x_fw != nullptr && M_tok > 0 && !skip_x_fwht) {
        if ((gate.cols & 255) == 0) k_rdna35_fwht_f32_to_f16_blk<256><<<(M_tok * (gate.cols >> 8) + 7) >> 3, 256, 0, stream>>>(x_f32, x_fw, M_tok, gate.cols);
        else                        k_rdna35_fwht_f32_to_f16_blk<128><<<(M_tok * (gate.cols >> 7) + 7) >> 3, 256, 0, stream>>>(x_f32, x_fw, M_tok, gate.cols);
      }
      if (x_fw != nullptr && M_tok >= 2 && M_tok <= 127) {
        const bool fuse_sh = fuse_sh_gu;
        if (use_w4a8_dec) {
          const size_t xfw_b = (static_cast<size_t>(M_tok) * static_cast<size_t>(gate.cols) * 2u + 255u) & ~size_t(255u);
          const size_t xi8_b = (static_cast<size_t>(M_tok) * static_cast<size_t>(gate.cols) + 255u) & ~size_t(255u);
          int8_t*   x_i8  = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(x_fw) + xfw_b);
          _Float16* x_i8s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(x_fw) + xfw_b + xi8_b);
          if ((gate.cols & 255) == 0) {
            k_rdna35_fwht_quant_i8_blk<256><<<(M_tok * (gate.cols >> 8) + 7) >> 3, 256, 0, stream>>>(x_f32, x_i8, x_i8s, M_tok, gate.cols);
          } else {
            k_rdna35_fwht_quant_i8_blk<128><<<(M_tok * (gate.cols >> 7) + 7) >> 3, 256, 0, stream>>>(x_f32, x_i8, x_i8s, M_tok, gate.cols);
          }
          k_rdna35_moe_gu_i4h_iu8_decode_v17<<<dim3((gate.rows + 63) >> 6, max_groups), 128, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, x_i8, x_i8s, act_f32,
              is_neutr, tbl, d_ex, d_tl, v17_min_cnt);
        }
        dim3 g_sm((gate.rows + 7) >> 3, max_groups + (fuse_sh ? 1 : 0));
        const uint8_t* sg_p = fuse_sh ? shexp_gate->ptr : nullptr;
        const int32_t sg_rb = fuse_sh ? shexp_gate->row_bytes : 0;
        const uint8_t* su_p = fuse_sh ? shexp_up->ptr : nullptr;
        const int32_t su_rb = fuse_sh ? shexp_up->row_bytes : 0;
        const int32_t sm_max_cnt = use_w4a8_dec ? (v17_min_cnt - 1) : 0;
        auto launch_gu_sm = [&](auto qb_tag) {
          constexpr int QB = decltype(qb_tag)::value;
          k_rdna35_moe_gu_small_i4h_fdot2<QB><<<g_sm, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, M_tok, gate.rows, gate.cols, x_f32, x_fw, act_f32,
              is_neutr, tbl, d_ex, d_tl,
              sg_p, sg_rb, su_p, su_rb, fuse_sh ? shexp_gate_w : nullptr, fuse_sh ? shexp_gate_s : nullptr, sm_max_cnt);
        };
        if (qbits == 2)      launch_gu_sm(std::integral_constant<int, 2>{});
        else if (qbits == 3) launch_gu_sm(std::integral_constant<int, 3>{});
        else                 launch_gu_sm(std::integral_constant<int, 4>{});
        return;
      }
      if (qbits == 2) {
        k_rdna35_moe_gu_grouped_i4h_fdot2<false, 2><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, 0, (M_tok > 0) ? x_fw : nullptr);
      } else if (qbits == 3) {
        k_rdna35_moe_gu_grouped_i4h_fdot2<false, 3><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, 0, (M_tok > 0) ? x_fw : nullptr);
      } else {
        k_rdna35_moe_gu_grouped_i4h_fdot2<false, 4><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, 0, (M_tok > 0) ? x_fw : nullptr);
      }
      return;
    }
    // Always use single-pass 1-scale WMMA for all cnt >= 1 whenever WMMA is enabled:
    // at M >= 128, d_mixed may be BF16 or per-128 INT8 (not FP32), so falling back to FP32-reading fdot2
    // for cold experts (cnt <= cold_max_cnt) at M = 128..511 corrupts activations / trips NeuTR telemetry!
    const bool single_wmma4 = true;
    (void)cold_max_cnt;
    if (!single_wmma4) {
      k_rdna35_moe_gu_grouped_i4h_fdot2<true, 4><<<grid, 256, 0, stream>>>(
          gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
          grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, cold_max_cnt);
    }
    const size_t xq_bytes = ((static_cast<size_t>(M_tok) * gate.cols >> 1) + 15u) & ~size_t(15u);
    const uint32_t* x_q = reinterpret_cast<const uint32_t*>(x_h);
    const _Float16* x_s = reinterpret_cast<const _Float16*>(reinterpret_cast<const uint8_t*>(x_h) + xq_bytes);
    _Float16* act_h = reinterpret_cast<_Float16*>(act_f32);
    dim3 g_wmma((gate.rows + 63) >> 6, max_groups);
    static const int32_t rm4_min = []() {
      const char* ev = getenv("STRATA_HIP_MOE_RM4_MIN");
      return (ev && ev[0]) ? atoi(ev) : 65;
    }();
    static const bool hip_moe_act_i8_en = []() {
      const char* ev = getenv("STRATA_HIP_MOE_ACT_I8");
      return (ev && ev[0]) ? (atoi(ev) != 0) : true;
    }();
    const bool use_pb_moe = (qbits == 4 && strata_hip_i4h_pb_enabled());
    const bool is256_act_pre = ((gate.rows & 255) == 0);
    const bool use_1sc_act_pre = (!use_pb_moe && !is256_act_pre && (gate.rows & 127) == 0 && gate.rows <= 1024);
    const bool use_act_i8 = (!use_pb_moe && hip_moe_act_i8_en && single_wmma4 && use_1sc_act_pre);
    const size_t n_act_pre = static_cast<size_t>(n_quant_entries) * gate.rows;
    const size_t i8_s_off = (n_act_pre + 15u) & ~size_t(15u);
    _Float16* act_i8_s_p = use_act_i8 ? reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(act_f32) + i8_s_off) : nullptr;
    const bool is256_in = ((gate.cols & 255) == 0);
    auto run_gu_wmma = [&](auto blk_tag) {
      constexpr int BLK = decltype(blk_tag)::value;
      if (single_wmma4) {
        // Wave 9 Prefill Rocket: 3-WG/CU BN=64 RM=3 K128 2-stage prefetch (I4_H/Q3_H/Q2_H, 88.3 TOPS verified!) + per-64-col ACT_I8!
        static const int32_t hip_moe_zsp = []() {
          const char* ev = getenv("STRATA_HIP_MOE_ZSP");
          return (ev && ev[0]) ? atoi(ev) : 1;
        }();
        static const bool hip_moe_bn128 = []() {
          const char* ev = getenv("STRATA_HIP_MOE_BN128");
          return (ev && ev[0] == '1');
        }();
        const int32_t z_sp = (M_tok >= 6144 && hip_moe_zsp > 1) ? hip_moe_zsp : 1;
        const bool use_bn128 = (hip_moe_bn128 && (gate.rows & 127) == 0);
        dim3 g_bn64((gate.rows + 63) >> 6, max_groups * z_sp);
        if (use_pb_moe) {
          // Wave V15/V16.3: Cold-DRAM 2-stage-prefetched 8-wave/SIMD turbo<3> (BM=96, 0 spills!) for M_tok >= 2048, RM=2 below!
          if (M_tok >= 2048) {
            k_rdna35_moe_gu_i4h_pb_turbo<3><<<g_bn64, 256, 0, stream>>>(
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, z_sp);
          } else {
            k_rdna35_moe_gu_i4h_pb_turbo<2><<<g_bn64, 256, 0, stream>>>(
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, z_sp);
          }
          return;
        }
        dim3 g_bn128((gate.rows + 127) >> 7, max_groups * z_sp);
        static const int32_t hip_moe_rm = []() {
          const char* ev = getenv("STRATA_HIP_MOE_RM");
          return (ev && ev[0]) ? atoi(ev) : 6;
        }();
        const int32_t eff_rm = (M_tok >= 4096 && !use_bn128 && (hip_moe_rm == 5 || hip_moe_rm == 6)) ? hip_moe_rm : 3;
        auto run_gu_q = [&](auto qb_tag) {
          constexpr int QB = decltype(qb_tag)::value;
          auto launch_bn64 = [&](auto rm_tag) {
            constexpr int RM = decltype(rm_tag)::value;
            if (use_act_i8) {
              k_rdna35_moe_gu_i4h_1sc_bn64_wmma<RM, QB, true><<<g_bn64, 256, 0, stream>>>(
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, 1, 0, z_sp, act_i8_s_p);
            } else {
              k_rdna35_moe_gu_i4h_1sc_bn64_wmma<RM, QB, false><<<g_bn64, 256, 0, stream>>>(
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, 1, 0, z_sp, nullptr);
            }
          };
          if (use_bn128) {
            if (use_act_i8) {
              k_rdna35_moe_gu_i4h_1sc_bn128_wmma<3, QB, true><<<g_bn128, 256, 0, stream>>>(
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, 1, 0, z_sp, act_i8_s_p);
            } else {
              k_rdna35_moe_gu_i4h_1sc_bn128_wmma<3, QB, false><<<g_bn128, 256, 0, stream>>>(
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, 1, 0, z_sp, nullptr);
            }
          } else if (eff_rm == 6) {
            launch_bn64(std::integral_constant<int, 6>{});
          } else if (eff_rm == 5) {
            launch_bn64(std::integral_constant<int, 5>{});
          } else {
            launch_bn64(std::integral_constant<int, 3>{});
          }
        };
        if (qbits == 2)      run_gu_q(std::integral_constant<int, 2>{});
        else if (qbits == 3) run_gu_q(std::integral_constant<int, 3>{});
        else                 run_gu_q(std::integral_constant<int, 4>{});
        return;
      }
      if (rm4_min > f16_min_cnt) {
        const int32_t rm2_max = (rm4_min >= 100000) ? 0 : (rm4_min - 1);
        k_rdna35_moe_gu_i4h_wmma<BLK, 2><<<g_wmma, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, f16_min_cnt, rm2_max);
      }
      if (rm4_min < 100000) {
        const int32_t lo4 = (f16_min_cnt > rm4_min) ? f16_min_cnt : rm4_min;
        k_rdna35_moe_gu_i4h_wmma<BLK, 4><<<g_wmma, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_q, x_s, act_h, is_neutr, tbl, d_ex, d_tl, lo4, 0);
      }
    };
    if (is256_in) run_gu_wmma(std::integral_constant<int, 256>{});
    else          run_gu_wmma(std::integral_constant<int, 128>{});
    // Pack contiguous FP16 act_h -> QuaRot I4_H (act_q + act_s) in upper half of d_moe_act_f32 (2.52 B/elem <= 4.0 B/elem)!
    const size_t n_act = static_cast<size_t>(n_quant_entries) * gate.rows;
    const size_t q_off = (n_act * 2u + 15u) & ~size_t(15u);
    const size_t s_off = (q_off + (n_act >> 1) + 15u) & ~size_t(15u);
    uint32_t* act_q_p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(act_f32) + q_off);
    _Float16* act_s_p = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(act_f32) + s_off);
    const bool is256_act = ((gate.rows & 255) == 0);
    const bool use_1sc_act = (!use_pb_moe && (gate.rows & 127) == 0 && gate.rows <= 1024);
    const int blk_act = is256_act ? 256 : 128;
    const uint32_t qa_grid = static_cast<uint32_t>((static_cast<int64_t>(n_quant_entries) * (gate.rows / blk_act) + 7) >> 3);
    if (use_1sc_act) {
      if (is256_act) {
        if (use_act_i8) {
          k_rdna35_quant_act_to_i4h_1sc<false, true, true, true><<<(n_quant_entries + 7) >> 3, 256, 0, stream>>>(act_h, act_q_p, act_s_p, n_quant_entries, gate.rows, act_i8_s_p);
        } else {
          k_rdna35_quant_act_to_i4h_1sc<true, false, false, true><<<(n_quant_entries + 7) >> 3, 256, 0, stream>>>(act_h, act_q_p, act_s_p, n_quant_entries, gate.rows, nullptr);
        }
      } else {
        if (use_act_i8) {
          k_rdna35_quant_act_to_i4h_1sc<false, true, true, false><<<(n_quant_entries + 7) >> 3, 256, 0, stream>>>(act_h, act_q_p, act_s_p, n_quant_entries, gate.rows, act_i8_s_p);
        } else {
          k_rdna35_quant_act_to_i4h_1sc<true, false, false, false><<<(n_quant_entries + 7) >> 3, 256, 0, stream>>>(act_h, act_q_p, act_s_p, n_quant_entries, gate.rows, nullptr);
        }
      }
    } else if (is256_act) {
      k_rdna35_quant_act_to_i4h<true, 256><<<qa_grid, 256, 0, stream>>>(act_h, act_q_p, act_s_p, n_quant_entries, gate.rows);
    } else {
      k_rdna35_quant_act_to_i4h<true, 128><<<qa_grid, 256, 0, stream>>>(act_h, act_q_p, act_s_p, n_quant_entries, gate.rows);
    }
    return;
  }
#endif
  if ((gate.qtype == GGML_Q3_32 || gate.qtype == GGML_Q2_16) && up.qtype == gate.qtype) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (gate.qtype == GGML_Q3_32 && prefill_mode >= 2 && x_nv.q != nullptr && act_nv.q != nullptr &&
        contig_act && direct_nv_out && (gate.cols & 63) == 0 && (gate.rows & 63) == 0) {
      dim3 g_mma((gate.rows + 63) / 64, max_groups);
      k_moe_gate_up_swiglu_q3_nvfp4_mma<2><<<g_mma, 256, 0, stream>>>(
          gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
          grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, gate.rows, gate.cols, x_nv, nullptr, is_neutr, tbl, d_ex, d_tl, 0, nullptr,
          act_nv, strata_v125_moe_nv_s2());
      return;
    }
#endif
    if (x_f32 != nullptr) {
#ifdef STRATA_HIP_AMD
      if ((gate.cols & 31) == 0) {
        const bool use_wmma = (gate.qtype == GGML_Q3_32 && prefill_mode >= 1 && f16_min_cnt > 0 && (gate.cols & 63) == 0);
        const bool use_act_f16 = (use_wmma && act_q.q == nullptr && (gate.rows & 63) == 0);
        const int32_t cold_max_cnt = use_wmma ? (f16_min_cnt - 1) : 0;
        dim3 grid((gate.rows + 7) >> 3, max_groups);
        if (gate.qtype == GGML_Q3_32) {
          auto run_q3_gu = [&](auto act_tag) {
            constexpr bool AF16 = decltype(act_tag)::value;
            k_rdna35_moe_gu_grouped_fdot2<GGML_Q3_32, AF16><<<grid, 256, 0, stream>>>(
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, cold_max_cnt);
            if (use_wmma) {
              dim3 g_wmma((gate.rows + 63) >> 6, max_groups);
              static const int32_t rm4_min = []() {
                const char* ev = getenv("STRATA_HIP_MOE_RM4_MIN");
                return (ev && ev[0]) ? atoi(ev) : 65;
              }();
              if (rm4_min > f16_min_cnt) {
                const int32_t rm2_max = (rm4_min >= 100000) ? 0 : (rm4_min - 1);
                k_rdna35_moe_gate_up_swiglu_wmma<GGML_Q3_32, 2, AF16><<<g_wmma, 256, 0, stream>>>(
                    gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                    grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                    K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, f16_min_cnt, rm2_max, x_h);
              }
              if (rm4_min < 100000) {
                const int32_t lo4 = (f16_min_cnt > rm4_min) ? f16_min_cnt : rm4_min;
                k_rdna35_moe_gate_up_swiglu_wmma<GGML_Q3_32, 4, AF16><<<g_wmma, 256, 0, stream>>>(
                    gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                    grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                    K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, lo4, 0, x_h);
              }
            }
          };
          if (use_act_f16) run_q3_gu(std::integral_constant<bool, true>{});
          else             run_q3_gu(std::integral_constant<bool, false>{});
        } else {
          k_rdna35_moe_gu_grouped_fdot2<GGML_Q2_16><<<grid, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, 0);
        }
        return;
      }
#endif
      dim3 grid((gate.rows + 7) >> 3, max_groups);
      if (gate.qtype == GGML_Q3_32) {
        k_moe_gate_up_swiglu_sub4_grouped_cp2<GGML_Q3_32><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, 0);
      } else {
        k_moe_gate_up_swiglu_sub4_grouped_cp2<GGML_Q2_16><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, 0);
      }
      return;
    }
  }
  if (gate.qtype == GGML_NVFP4 && up.qtype == GGML_NVFP4) {
    const bool is_p6 = (gate.p6_exp_s2 != nullptr && gate.p6_exp_base_off != nullptr &&
                        up.p6_exp_s2 != nullptr && up.p6_exp_base_off != nullptr &&
                        grp_g == nullptr && grp_u == nullptr);
    const bool has_mixed_p6_gu = (gate_exp_off != nullptr || up_exp_off != nullptr) &&
                                 grp_g == nullptr && grp_u == nullptr;
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (!has_mixed_p6_gu && prefill_mode >= 2 && x_nv.q != nullptr && (is_p6 ? ((gate.cols & 255) == 0) : ((gate.cols & 63) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0)) &&
        (gate_eb & 15) == 0 && (up_eb & 15) == 0) {
      dim3 g_mma((gate.rows + 63) / 64, max_groups);
      const bool use_act_f16 = (n_quant_entries > 0 && act_nv.q != nullptr && act_q.q == nullptr && act_f32 != nullptr);
      __half* act_h = use_act_f16 ? reinterpret_cast<__half*>(act_f32) : nullptr;
      const bool use_contig = (contig_act && use_act_f16 && !quant_indexed && (gate.rows & 15) == 0);
      const uint8_t moe_ef_mma = strata_moe_ef_flag();
      const bool allow_static_direct_nv = (down_in_s2 != nullptr) || strata_v125_moe_nv_s2_explicit();
      const float* const eff_down_in_s2 = strata_v125_moe_nv_s2_explicit() ? nullptr : down_in_s2;
      auto launch_gu_mma = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (use_contig && direct_nv_out && allow_static_direct_nv && (gate.rows & 63) == 0) {
          k_moe_gate_up_swiglu_nvfp4_mma<2, P6><<<g_mma, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, x_nv, nullptr, is_neutr, tbl, d_ex, d_tl, 0, nullptr,
              act_nv, strata_v125_moe_nv_s2(),
              gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off, moe_ef_mma,
              eff_down_in_s2);
        } else if (use_contig) {
          k_moe_gate_up_swiglu_nvfp4_mma<1, P6><<<g_mma, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, x_nv, act_f32, is_neutr, tbl, d_ex, d_tl, 0, act_h,
              NVFP4Mat{}, 0.125f,
              gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off, moe_ef_mma);
          k_quant_nvfp4_entries_f16_v3<<<(n_quant_entries + 7) / 8, 256, 0, stream>>>(
              act_h, act_nv, nullptr, gate.rows, n_quant_entries);
        } else {
          k_moe_gate_up_swiglu_nvfp4_mma<0, P6><<<g_mma, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, x_nv, act_f32, is_neutr, tbl, d_ex, d_tl, 0, act_h,
              NVFP4Mat{}, 0.125f,
              gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off, moe_ef_mma);
          if (use_act_f16) {
            if ((gate.rows & 15) == 0) {
              k_quant_nvfp4_entries_f16_v3<<<(n_quant_entries + 7) / 8, 256, 0, stream>>>(
                  act_h, act_nv, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
            } else {
              k_quant_nvfp4_entries_f16<<<n_quant_entries, 256, 0, stream>>>(
                  act_h, act_nv, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
            }
          } else if (n_quant_entries > 0 && act_nv.q != nullptr) {
            k_quant_nvfp4_entries<<<n_quant_entries, 256, 0, stream>>>(
                act_f32, act_nv, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
          } else if (n_quant_entries > 0 && act_q.q != nullptr) {
            k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_quant_entries), 256, 0, stream>>>(
                act_f32, act_q, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
          }
        }
      };
      if (is_p6) launch_gu_mma(std::integral_constant<bool, true>{});
      else       launch_gu_mma(std::integral_constant<bool, false>{});
      return;
    }
#else
    (void)x_nv; (void)act_nv; (void)direct_nv_out; (void)down_in_s2;
#endif
    if (x_f32 != nullptr) {
#ifdef STRATA_HIP_AMD
      if ((gate.cols & 31) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0 &&
          (gate_eb & 15) == 0 && (up_eb & 15) == 0) {
        const bool use_wmma = (prefill_mode >= 1 && f16_min_cnt > 0 && (gate.cols & 63) == 0);
        const bool use_act_f16 = (use_wmma && act_q.q == nullptr && (gate.rows & 63) == 0);
        const int32_t cold_max_cnt = use_wmma ? (f16_min_cnt - 1) : 0;
        dim3 grid((gate.rows + 7) >> 3, max_groups);
        auto run_nv_gu = [&](auto act_tag) {
          constexpr bool AF16 = decltype(act_tag)::value;
          k_rdna35_moe_gu_grouped_fdot2<GGML_NVFP4, AF16><<<grid, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, cold_max_cnt);
          if (use_wmma) {
            dim3 g_wmma((gate.rows + 63) >> 6, max_groups);
            static const int32_t rm4_min = []() {
              const char* ev = getenv("STRATA_HIP_MOE_RM4_MIN");
              return (ev && ev[0]) ? atoi(ev) : 65;
            }();
            if (rm4_min > f16_min_cnt) {
              const int32_t rm2_max = (rm4_min >= 100000) ? 0 : (rm4_min - 1);
              k_rdna35_moe_gate_up_swiglu_wmma<GGML_NVFP4, 2, AF16><<<g_wmma, 256, 0, stream>>>(
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, f16_min_cnt, rm2_max, x_h);
            }
            if (rm4_min < 100000) {
              const int32_t lo4 = (f16_min_cnt > rm4_min) ? f16_min_cnt : rm4_min;
              k_rdna35_moe_gate_up_swiglu_wmma<GGML_NVFP4, 4, AF16><<<g_wmma, 256, 0, stream>>>(
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, lo4, 0, x_h);
            }
          }
        };
        if (use_act_f16) run_nv_gu(std::integral_constant<bool, true>{});
        else             run_nv_gu(std::integral_constant<bool, false>{});
        if (n_quant_entries > 0 && act_q.q != nullptr) {
          k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_quant_entries), 256, 0, stream>>>(
              act_f32, act_q, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
        }
        return;
      }
#endif
      const int32_t M_tok_gu = (K_exp > 0 && n_quant_entries > 0) ? (n_quant_entries / K_exp) : 0;
      const bool allow_hybrid_f16_gu =
          (M_tok_gu == 0) ||
          (M_tok_gu >= f16_min_cnt && !(M_tok_gu == 8 && f16_min_cnt >= 5 && !strata_force_hybrid_f16_m8()));
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      const bool hybrid_f16 = (prefill_mode == 1 && f16_min_cnt > 0 && allow_hybrid_f16_gu && (is_p6 ? ((gate.cols & 255) == 0) : ((gate.cols & 63) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0)));
#else
      const bool hybrid_f16 = (prefill_mode >= 1 && f16_min_cnt > 0 && allow_hybrid_f16_gu && (is_p6 ? ((gate.cols & 255) == 0) : ((gate.cols & 63) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0)));
#endif
      const int32_t cold_max_cnt = hybrid_f16 ? (f16_min_cnt - 1) : 0;
      const bool use_cp2_direct =
          ((is_p6 || prefill_mode >= 1 ||
            (b32_all_raw_bo != nullptr && strata_b32_raw_gu_mixed_p6_enabled())) &&
           (gate.rows & 3) == 0 && gate.cols <= 2560 && gate.row_bytes <= 1456 &&
           gate.row_bytes == up.row_bytes && (is_p6 ? ((gate.cols & 255) == 0) : ((gate.row_bytes & 15) == 0)) &&
           (gate_eb & 15) == 0 && (up_eb & 15) == 0 &&
           (grp_g != nullptr || (reinterpret_cast<uintptr_t>(gate.ptr) & 15) == 0) &&
           (grp_u != nullptr || (reinterpret_cast<uintptr_t>(up.ptr) & 15) == 0));
      const uint8_t moe_ef_dec = strata_moe_ef_flag();
#if !defined(STRATA_HIP_AMD) && STRATA_HAS_B32_MOE_TC
      // [Galaxy G3.1] Opt-In Lossless (0.0 KL) Persistent Split-GU Blackwell FP16 TC + Cold-Vector MoE (default M >= 32, STRATA_MOE_TC_MIN_M override)
      // Opt-in: STRATA_B32_MOE_TC=1 (skewed-routing high-batch workloads); opt-in prefill: STRATA_B32_MOE_TC_PREFILL=1.
      const int32_t M_b32 = (K_exp > 0) ? (n_quant_entries / K_exp) : 0;
      const bool b32_gu_geom_ok =
          (is_p6 && (gate.rows & 3) == 0 && gate.cols <= 2560 &&
           gate.row_bytes <= 1456 && up.row_bytes <= 1456 &&
           (gate.cols & 255) == 0 &&
           (has_mixed_p6_gu || (gate.row_bytes == up.row_bytes && (gate_eb & 15) == 0 && (up_eb & 15) == 0)) &&
           (reinterpret_cast<uintptr_t>(gate.ptr) & 15) == 0 &&
           (reinterpret_cast<uintptr_t>(up.ptr) & 15) == 0);
      if (is_p6 &&
          (has_mixed_p6_gu ||
           (strata_b32_moe_tc_enabled() && (allow_b32_tc || strata_b32_moe_tc_prefill()) &&
            M_b32 >= strata_moe_tc_min_m() && prefill_mode < 2 && act_nv.q == nullptr)) &&
          (use_cp2_direct || b32_gu_geom_ok) &&
          strata_b32_moe_tc_gu_fits(gate.cols, gate.row_bytes, gate.rows) &&
          strata_b32_moe_tc_gu_fits(up.cols, up.row_bytes, up.rows) &&
          act_f32 != nullptr) {
        const B32MoeShexpDesc b32_sh_gu =
            (b32_shexp != nullptr) ? *static_cast<const B32MoeShexpDesc*>(b32_shexp) : B32MoeShexpDesc{};
        const int32_t b32_gu_raw_rb = has_mixed_p6_gu
            ? ((gate.row_bytes >= nvfp4_row_bytes(gate.cols) && (gate.row_bytes & 15) == 0)
                   ? gate.row_bytes
                   : nvfp4_row_bytes(gate.cols))
            : 0;
        if (strata_launch_b32_moe_gu_p6_tc_ext(
                gate.ptr, gate_eb, up.ptr, up_eb,
                d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                max_groups, K_exp, gate.rows, gate.cols,
                x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
                x_h,
                gate.p6_exp_s2, gate.p6_exp_base_off,
                up.p6_exp_s2, up.p6_exp_base_off,
                moe_ef_dec, strata_b32_tc_min_cnt(), stream,
                /*use_pdl=*/true, strata_ws_rank_slot(), M_b32,
                reinterpret_cast<const uint64_t*>(gate_exp_off),
                reinterpret_cast<const uint64_t*>(up_exp_off),
                b32_gu_raw_rb,
                b32_gu_done, b32_gu_done_stride, b32_sh_gu,
                (act_nv.q == nullptr) ? b32_act_h : nullptr, b32_out_shexp_fused)) {
          if (n_quant_entries > 0 && act_nv.q != nullptr) {
            k_quant_nvfp4_entries<<<n_quant_entries, 256, 0, stream>>>(
                act_f32, act_nv, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
          } else if (n_quant_entries > 0 && act_q.q != nullptr) {
            k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_quant_entries), 256, 0, stream>>>(
                act_f32, act_q, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
          }
          return;
        }
      } else if (!is_p6 && gate.qtype == GGML_NVFP4 && up.qtype == GGML_NVFP4 &&
                 grp_g == nullptr && grp_u == nullptr &&
                 (has_mixed_p6_gu ||
                  (strata_b32_moe_tc_enabled() && (allow_b32_tc || strata_b32_moe_tc_prefill()) &&
                   M_b32 >= strata_moe_tc_min_m() && prefill_mode < 2 && use_cp2_direct && act_nv.q == nullptr)) &&
                 gate.cols <= 2048 && (gate.cols & 255) == 0 && (gate.rows & 1) == 0 &&
                 (has_mixed_p6_gu || (gate.row_bytes == up.row_bytes && (gate.row_bytes & 15) == 0 &&
                                      gate.row_bytes >= ((gate.cols >> 1) + (gate.cols >> 4) + 4))) &&
                 act_f32 != nullptr) {
        // V15.7/V17: reuse k_b32_moe_gu_p6_tc_r32[_m16]<MIXED_P6=true> via per-expert exp_off / 0xFFu sentinel array
        // so L30/L31/L34 get carveout=100, PDL, and fused shared-expert (0.000000 KL).
        const int32_t dk_eff_v157 = has_mixed_p6_gu
            ? strata_b32_direct_kind(M_b32, max_groups, K_exp)
            : strata_b32_eff_direct_kind(M_b32, max_groups, K_exp);
        const uint8_t* const eff_g_bo = (gate.p6_exp_base_off != nullptr) ? gate.p6_exp_base_off : b32_all_raw_bo;
        const uint8_t* const eff_u_bo = (up.p6_exp_base_off   != nullptr) ? up.p6_exp_base_off   : b32_all_raw_bo;
        const int32_t eff_raw_rb_v17 =
            (gate.row_bytes >= nvfp4_row_bytes(gate.cols) && (gate.row_bytes & 15) == 0)
                ? gate.row_bytes
                : nvfp4_row_bytes(gate.cols);
        const bool use_mixed_p6_raw =
            (has_mixed_p6_gu || strata_b32_raw_gu_mixed_p6_enabled()) &&
            eff_g_bo != nullptr && eff_u_bo != nullptr &&
            (has_mixed_p6_gu || (gate.p6_exp_s2 == nullptr && up.p6_exp_s2 == nullptr)) &&
            (has_mixed_p6_gu || dk_eff_v157 > 0) &&
            gate.cols <= kB32Qwen4MaxCols &&
            nvfp4_p6_row_bytes(gate.cols) <= kB32Qwen4MaxColdRb &&
            (gate.rows & 3) == 0 &&
            (has_mixed_p6_gu || ((gate_eb & 15) == 0 && (up_eb & 15) == 0)) &&
            ((reinterpret_cast<uintptr_t>(gate.ptr) | reinterpret_cast<uintptr_t>(up.ptr)) & 15u) == 0u;
        bool b32_raw_launched = false;
        if (use_mixed_p6_raw) {
          const B32MoeShexpDesc b32_sh_gu =
              (b32_shexp != nullptr) ? *static_cast<const B32MoeShexpDesc*>(b32_shexp) : B32MoeShexpDesc{};
          b32_raw_launched = strata_launch_b32_moe_gu_p6_tc_ext(
              gate.ptr, gate_eb, up.ptr, up_eb,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              max_groups, K_exp, gate.rows, gate.cols,
              x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
              x_h,
              gate.p6_exp_s2, eff_g_bo,
              up.p6_exp_s2, eff_u_bo,
              moe_ef_dec, strata_b32_tc_min_cnt(), stream,
              /*use_pdl=*/true, strata_ws_rank_slot(), M_b32,
              reinterpret_cast<const uint64_t*>(gate_exp_off),
              reinterpret_cast<const uint64_t*>(up_exp_off),
              eff_raw_rb_v17,
              b32_gu_done, b32_gu_done_stride, b32_sh_gu,
              (act_nv.q == nullptr) ? b32_act_h : nullptr, b32_out_shexp_fused);
        }
        if (!b32_raw_launched && !has_mixed_p6_gu) {
          b32_raw_launched = strata_launch_b32_moe_gu_raw_tc_ext(
              gate.ptr, gate_eb, up.ptr, up_eb, gate.row_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              max_groups, K_exp, gate.rows, gate.cols,
              x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
              x_h, moe_ef_dec, strata_b32_tc_min_cnt(), stream,
              /*use_pdl=*/false, M_b32, b32_act_h);
        }
        if (b32_raw_launched) {
          if (n_quant_entries > 0 && act_nv.q != nullptr) {
            k_quant_nvfp4_entries<<<n_quant_entries, 256, 0, stream>>>(
                act_f32, act_nv, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
          } else if (n_quant_entries > 0 && act_q.q != nullptr) {
            k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_quant_entries), 256, 0, stream>>>(
                act_f32, act_q, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
          }
          return;
        }
      }
#endif
      auto launch_gu_dec = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (use_cp2_direct) {
          // Fine-grained row tiling for M=1..4 on high-SM GPUs (256..512 CTAs on 170 SMs vs 64..256).
          const bool fine_gu = !strata_no_w8_moe() && gate.cols <= 2048 && gate.row_bytes <= 1168 &&
                               strata_cp2_fine_tile_enabled();
          if (fine_gu && M_tok_gu == 1 && max_groups <= 16) {
            dim3 grid_cp((gate.rows + 15) / 16, max_groups);
            strata_launch_pdl(
                k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<P6, 1168, 4, 16>, grid_cp, dim3(256), 0, stream,
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
                cold_max_cnt, x_h,
                gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off, moe_ef_dec);
          } else if (fine_gu && M_tok_gu >= 2 && M_tok_gu <= 4 && max_groups <= 40) {
            dim3 grid_cp((gate.rows + 31) / 32, max_groups);
            strata_launch_pdl(
                k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<P6, 1168, 4, 32>, grid_cp, dim3(256), 0, stream,
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
                cold_max_cnt, x_h,
                gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off, moe_ef_dec);
          } else {
            const int32_t r_tiles_gu = (gate.rows + 63) / 64;
            const int32_t gy_gu = strata_cp2_grid_y_cap(max_groups, r_tiles_gu, /*is_down=*/false, M_tok_gu);
            dim3 grid_cp(r_tiles_gu, gy_gu);
            // [W8-A / M9-1A] Tight-SMEM <P6, 1168, 4> (39.5 KB -> 2 CTAs/SM) + L2::evict_first + PDL!
            if (!strata_no_w8_moe() && gate.cols <= 2048 && gate.row_bytes <= 1168) {
              strata_launch_pdl(
                  k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<P6, 1168, 4, 64>, grid_cp, dim3(256), 0, stream,
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
                  cold_max_cnt, x_h,
                  gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off, moe_ef_dec);
            } else {
              strata_launch_pdl(
                  k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<P6>, grid_cp, dim3(256), 0, stream,
                  gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                  grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
                  cold_max_cnt, x_h,
                  gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off, moe_ef_dec);
            }
          }
        } else {
          dim3 grid((gate.rows + 7) / 8, max_groups);
          k_moe_gate_up_swiglu_nvfp4_grouped<<<grid, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
              cold_max_cnt);
        }
        if (hybrid_f16) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
          if (x_nv.q != nullptr && act_nv.q != nullptr && (gate_eb & 15) == 0 && (up_eb & 15) == 0) {
            dim3 g_mma((gate.rows + 63) / 64, max_groups);
            k_moe_gate_up_swiglu_nvfp4_mma<0, P6><<<g_mma, 256, 0, stream>>>(
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                K_exp, gate.rows, gate.cols, x_nv, act_f32, is_neutr, tbl, d_ex, d_tl, f16_min_cnt,
                nullptr, NVFP4Mat{}, 0.125f,
                gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off);
            if (n_quant_entries > 0) {
              k_quant_nvfp4_entries<<<n_quant_entries, 256, 0, stream>>>(
                  act_f32, act_nv, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
            }
          } else
#endif
          {
            dim3 g_mma((gate.rows + 127) / 128, max_groups);
            k_moe_gate_up_swiglu_nvfp4_f16_mma<P6><<<g_mma, 256, 0, stream>>>(
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                K_exp, gate.rows, gate.cols, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, f16_min_cnt,
                gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off);
          }
        }
      };
      if (is_p6) launch_gu_dec(std::integral_constant<bool, true>{});
      else       launch_gu_dec(std::integral_constant<bool, false>{});
      if (n_quant_entries > 0 && act_q.q != nullptr) {
        k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_quant_entries), 256, 0, stream>>>(
            act_f32, act_q, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
      }
      return;
    }
  }
  if ((gate.qtype == GGML_IQ3_XXS || gate.qtype == GGML_IQ3_S || gate.qtype == GGML_IQ4_XS || gate.qtype == GGML_IQ2_S) && (gate.cols & 255) == 0) {
    if (prefill_mode >= 2 && xq.q_lo == nullptr && gate.qtype != GGML_IQ2_S) {
      dim3 g_mma((gate.rows + 63) / 64, max_groups);
      if (gate.qtype == GGML_IQ3_S) {
        k_moe_gate_up_swiglu_mma<GGML_IQ3_S><<<g_mma, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else if (gate.qtype == GGML_IQ4_XS) {
        k_moe_gate_up_swiglu_mma<GGML_IQ4_XS><<<g_mma, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else {
        k_moe_gate_up_swiglu_mma<GGML_IQ3_XXS><<<g_mma, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      }
    } else if (prefill_mode >= 1 && xq.q_lo == nullptr) {
      dim3 g8((gate.rows + 7) / 8, max_groups);
      if (gate.qtype == GGML_IQ3_XXS) {
        k_moe_gate_up_swiglu_prefill_w8<GGML_IQ3_XXS><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else if (gate.qtype == GGML_IQ3_S) {
        k_moe_gate_up_swiglu_prefill_w8<GGML_IQ3_S><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else if (gate.qtype == GGML_IQ4_XS) {
        k_moe_gate_up_swiglu_prefill_w8<GGML_IQ4_XS><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else {
        k_moe_gate_up_swiglu_prefill_w8<GGML_IQ2_S><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      }
    } else {
      dim3 g8((gate.rows + 7) / 8, max_groups);
      auto run_grp_w8 = [&](auto q8x2_tag) {
        constexpr bool UQ = decltype(q8x2_tag)::value;
        if (gate.qtype == GGML_IQ3_XXS) {
          k_moe_gate_up_swiglu_grouped_w8<GGML_IQ3_XXS, UQ><<<g8, 128, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
        } else if (gate.qtype == GGML_IQ3_S) {
          k_moe_gate_up_swiglu_grouped_w8<GGML_IQ3_S, UQ><<<g8, 128, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
        } else if (gate.qtype == GGML_IQ4_XS) {
          k_moe_gate_up_swiglu_grouped_w8<GGML_IQ4_XS, UQ><<<g8, 128, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
        } else {
          k_moe_gate_up_swiglu_grouped_w8<GGML_IQ2_S, UQ><<<g8, 128, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
        }
      };
      if (xq.q_lo != nullptr) run_grp_w8(std::integral_constant<bool, true>{});
      else                    run_grp_w8(std::integral_constant<bool, false>{});
    }
    if (n_quant_entries > 0 && act_q.q != nullptr) {
      k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_quant_entries), 256, 0, stream>>>(
          act_f32, act_q, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
    }
    return;
  }
  dim3 grid((gate.rows + 3) / 4, max_groups);
  auto run = [&](auto tag) {
    constexpr int32_t QT = decltype(tag)::value;
    k_moe_gate_up_swiglu_grouped_f32<QT><<<grid, 128, 0, stream>>>(
        gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
        grp_g, grp_u, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
        K_exp, gate.rows, gate.cols, xq, act_f32, is_neutr, tbl, d_ex, d_tl);
  };
  switch (gate.qtype) {
    case GGML_IQ3_XXS: run(std::integral_constant<int32_t, GGML_IQ3_XXS>{}); break;
    case GGML_IQ3_S:   run(std::integral_constant<int32_t, GGML_IQ3_S>{}); break;
    case GGML_IQ4_XS:  run(std::integral_constant<int32_t, GGML_IQ4_XS>{}); break;
    case GGML_IQ2_S:   run(std::integral_constant<int32_t, GGML_IQ2_S>{}); break;
    case GGML_IQ4_NL:  run(std::integral_constant<int32_t, GGML_IQ4_NL>{}); break;
    case GGML_Q5_0:    run(std::integral_constant<int32_t, GGML_Q5_0>{}); break;
    case GGML_Q8_0:    run(std::integral_constant<int32_t, GGML_Q8_0>{}); break;
    case GGML_Q4_0:    run(std::integral_constant<int32_t, GGML_Q4_0>{}); break;
    case GGML_Q4_K:    run(std::integral_constant<int32_t, GGML_Q4_K>{}); break;
    case GGML_Q6_K:    run(std::integral_constant<int32_t, GGML_Q6_K>{}); break;
    default: break;
  }
  if (n_quant_entries > 0 && act_q.q != nullptr) {
    k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_quant_entries), 256, 0, stream>>>(
        act_f32, act_q, quant_indexed ? sorted_entry : nullptr, gate.rows, n_quant_entries);
  }
}

static inline void dispatch_moe_down_grouped_cuda(
    const RawMatrixDesc& down, int64_t down_eb,
    const uint8_t* const* grp_d,
    const int32_t* d_n_unique, int32_t max_groups,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt, const int32_t* sorted_entry,
    Q8_1Mat act_q, float* moe_down_tmp, cudaStream_t stream,
    int32_t prefill_mode = 0, const float* act_f32 = nullptr, NVFP4Mat act_nv = {},
    const float* sel_weights = nullptr, int32_t K_exp = 0, float* moe_out_acc = nullptr,
    int32_t f16_min_cnt = 6, bool swap_grid = false, __nv_bfloat16* moe_out_bf16 = nullptr,
    bool contig_act = false, int32_t n_act_entries = 0, bool out_f16 = false,
    __half* out_i8_s = nullptr, bool out_i4 = false,
    const RawMatrixDesc* shexp_down = nullptr,
    float* shexp_out = nullptr,
    int32_t shexp_M = 0,
    bool allow_b32_tc = false,
    uint32_t* b32_gu_done = nullptr,
    int32_t b32_gu_done_stride = 0,
    const void* b32_shexp = nullptr,
    const __half* b32_act_h = nullptr,
    bool* b32_out_shexp_fused = nullptr,
    const int64_t* down_exp_off = nullptr) {
  if (b32_out_shexp_fused != nullptr) *b32_out_shexp_fused = false;
  if (max_groups <= 0) return;
#ifndef STRATA_HIP_AMD
  (void)out_i4; (void)shexp_down; (void)shexp_out; (void)shexp_M;
#else
  (void)allow_b32_tc; (void)b32_gu_done; (void)b32_gu_done_stride;
  (void)b32_shexp; (void)b32_act_h; (void)down_exp_off;
#endif
#ifdef STRATA_HIP_AMD
  if ((down.qtype == GGML_I4_H || down.qtype == GGML_Q3_H || down.qtype == GGML_Q2_H) && act_f32 != nullptr && (down.cols & 127) == 0 &&
      (down.row_bytes & 15) == 0 && (down_eb & 15) == 0) {
    const int32_t qbits = (down.qtype == GGML_Q2_H) ? 2 : ((down.qtype == GGML_Q3_H) ? 3 : 4);
    const bool is_sub4_h = (qbits < 4);
    const bool use_wmma = (prefill_mode >= 1 && f16_min_cnt > 0 && n_act_entries > 0 &&
                           act_q.q == nullptr && (down.rows & 63) == 0);
    const bool use_out_f16 = (use_wmma && out_f16 && moe_out_acc == nullptr);
    const int32_t cold_max_cnt = use_wmma ? (f16_min_cnt - 1) : 0;
    dim3 grid((down.rows + 15) >> 4, max_groups);
    if (!use_wmma) {
      __half* act_fw = (out_i8_s != nullptr) ? reinterpret_cast<__half*>(out_i8_s) : nullptr;
      const bool use_sm_dn = (act_fw != nullptr && n_act_entries > 0 && n_act_entries <= 2048);
      const bool fuse_sh = (use_sm_dn && shexp_down != nullptr && shexp_down->ptr != nullptr && shexp_out != nullptr &&
                            shexp_M > 0 && shexp_down->qtype == GGML_I4_H &&
                            shexp_down->rows == down.rows && shexp_down->cols == down.cols &&
                            (shexp_down->row_bytes & 15) == 0);
      const int32_t tot_fw_rows = n_act_entries + (fuse_sh ? shexp_M : 0);
      static const bool v21_dn_sudot4 = !(getenv("STRATA_HIP_V21_MOE_SUDOT4") && atoi(getenv("STRATA_HIP_V21_MOE_SUDOT4")) == 0);
      if (v21_dn_sudot4 && use_sm_dn && qbits == 4 && !fuse_sh && (down.cols & 127) == 0 &&
          n_act_entries >= 72 && n_act_entries <= 199) {
        const size_t ai8_b = (static_cast<size_t>(n_act_entries) * static_cast<size_t>(down.cols) + 255u) & ~size_t(255u);
        int8_t*   act_i8  = reinterpret_cast<int8_t*>(act_fw);
        _Float16* act_i8s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(act_fw) + ai8_b);
        if ((down.cols & 255) == 0) {
          k_rdna35_fwht_quant_i8_blk<256><<<(n_act_entries * (down.cols >> 8) + 7) >> 3, 256, 0, stream>>>(act_f32, act_i8, act_i8s, n_act_entries, down.cols);
        } else {
          k_rdna35_fwht_quant_i8_blk<128><<<(n_act_entries * (down.cols >> 7) + 7) >> 3, 256, 0, stream>>>(act_f32, act_i8, act_i8s, n_act_entries, down.cols);
        }
        k_rdna35_moe_dn_i4h_sudot4_v21<<<dim3((down.rows + 15) >> 4, max_groups), 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_i8, act_i8s, moe_down_tmp);
        return;
      }
      static const int32_t v17_dn_min_m = []() {
        const char* ev = getenv("STRATA_HIP_V17_MOE_MIN_M");
        return (ev && ev[0]) ? atoi(ev) : 20;
      }();
      static const int32_t v17_dn_cnt_ov = []() {
        const char* ev = getenv("STRATA_HIP_V17_MOE_MIN_CNT");
        return (ev && ev[0]) ? atoi(ev) : 1;
      }();
      const int32_t v17_dn_min_cnt = v17_dn_cnt_ov;
      const bool use_w4a8_dn = (use_sm_dn && qbits == 4 && n_act_entries >= v17_dn_min_m * 10 &&
                                (down.rows & 63) == 0 && (down.cols & 127) == 0);
      const bool v17_dn_single_pass = (use_w4a8_dn && v17_dn_min_cnt == 1 && !fuse_sh);
      if (v17_dn_single_pass) {
        const size_t ai8_b = (static_cast<size_t>(n_act_entries) * static_cast<size_t>(down.cols) + 255u) & ~size_t(255u);
        int8_t*   act_i8  = reinterpret_cast<int8_t*>(act_fw);
        _Float16* act_i8s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(act_fw) + ai8_b);
        if ((down.cols & 255) == 0) {
          k_rdna35_fwht_quant_i8_blk<256><<<(n_act_entries * (down.cols >> 8) + 7) >> 3, 256, 0, stream>>>(act_f32, act_i8, act_i8s, n_act_entries, down.cols);
        } else {
          k_rdna35_fwht_quant_i8_blk<128><<<(n_act_entries * (down.cols >> 7) + 7) >> 3, 256, 0, stream>>>(act_f32, act_i8, act_i8s, n_act_entries, down.cols);
        }
        k_rdna35_moe_dn_i4h_iu8_decode_v17<<<dim3((down.rows + 63) >> 6, max_groups), 128, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_i8, act_i8s, moe_down_tmp, 1);
        return;
      }
      if (act_fw != nullptr && tot_fw_rows > 0) {
        if ((down.cols & 255) == 0) k_rdna35_fwht_f32_to_f16_blk<256><<<(tot_fw_rows * (down.cols >> 8) + 7) >> 3, 256, 0, stream>>>(act_f32, act_fw, tot_fw_rows, down.cols);
        else                        k_rdna35_fwht_f32_to_f16_blk<128><<<(tot_fw_rows * (down.cols >> 7) + 7) >> 3, 256, 0, stream>>>(act_f32, act_fw, tot_fw_rows, down.cols);
      }
      if (use_sm_dn) {
        if (use_w4a8_dn) {
          const size_t afw_b = (static_cast<size_t>(tot_fw_rows) * static_cast<size_t>(down.cols) * 2u + 255u) & ~size_t(255u);
          const size_t ai8_b = (static_cast<size_t>(n_act_entries) * static_cast<size_t>(down.cols) + 255u) & ~size_t(255u);
          int8_t*   act_i8  = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(act_fw) + afw_b);
          _Float16* act_i8s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(act_fw) + afw_b + ai8_b);
          if ((down.cols & 255) == 0) {
            k_rdna35_fwht_quant_i8_blk<256><<<(n_act_entries * (down.cols >> 8) + 7) >> 3, 256, 0, stream>>>(act_f32, act_i8, act_i8s, n_act_entries, down.cols);
          } else {
            k_rdna35_fwht_quant_i8_blk<128><<<(n_act_entries * (down.cols >> 7) + 7) >> 3, 256, 0, stream>>>(act_f32, act_i8, act_i8s, n_act_entries, down.cols);
          }
          k_rdna35_moe_dn_i4h_iu8_decode_v17<<<dim3((down.rows + 63) >> 6, max_groups), 128, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_i8, act_i8s, moe_down_tmp, v17_dn_min_cnt);
        }
        const uint8_t* sd_p = fuse_sh ? shexp_down->ptr : nullptr;
        const int32_t sd_rb = fuse_sh ? shexp_down->row_bytes : 0;
        const int32_t sm_max_cnt = use_w4a8_dn ? (v17_dn_min_cnt - 1) : 0;
        auto launch_dn_sm = [&](auto qb_tag) {
          constexpr int QB = decltype(qb_tag)::value;
          constexpr int LPR = (QB == 2) ? 8 : 16;
          constexpr int RPC = 256 / LPR;
          dim3 g_sm((down.rows + RPC - 1) / RPC, max_groups + (fuse_sh ? 1 : 0));
          k_rdna35_moe_dn_small_i4h_fdot2<QB, LPR><<<g_sm, 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_fw, moe_down_tmp,
              sd_p, sd_rb, fuse_sh ? shexp_out : nullptr, fuse_sh ? shexp_M : 0, n_act_entries, sm_max_cnt);
        };
        if (qbits == 2)      launch_dn_sm(std::integral_constant<int, 2>{});
        else if (qbits == 3) launch_dn_sm(std::integral_constant<int, 3>{});
        else                 launch_dn_sm(std::integral_constant<int, 4>{});
        return;
      }
      if (qbits == 2) {
        k_rdna35_moe_dn_grouped_i4h_fdot2<false, false, 2><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_f32, moe_down_tmp, 0, (n_act_entries > 0) ? act_fw : nullptr);
      } else if (qbits == 3) {
        k_rdna35_moe_dn_grouped_i4h_fdot2<false, false, 3><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_f32, moe_down_tmp, 0, (n_act_entries > 0) ? act_fw : nullptr);
      } else {
        k_rdna35_moe_dn_grouped_i4h_fdot2<false, false, 4><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_f32, moe_down_tmp, 0, (n_act_entries > 0) ? act_fw : nullptr);
      }
      return;
    }
    const size_t n_act = static_cast<size_t>(n_act_entries) * down.cols;
    const size_t q_off = (n_act * 2u + 15u) & ~size_t(15u);
    const size_t s_off = (q_off + (n_act >> 1) + 15u) & ~size_t(15u);
    const uint32_t* act_q_p = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(act_f32) + q_off);
    const _Float16* act_s_p = reinterpret_cast<const _Float16*>(reinterpret_cast<const uint8_t*>(act_f32) + s_off);
    dim3 g_wmma((down.rows + 127) >> 7, max_groups);
    static const int32_t dn_rm4_min = []() {
      const char* ev = getenv("STRATA_HIP_MOE_DN_RM4_MIN");
      return (ev && ev[0]) ? atoi(ev) : 65;
    }();
    const bool use_pb_dn = (qbits == 4 && strata_hip_i4h_pb_enabled());
    const bool is256_dn = ((down.cols & 255) == 0);
    const bool use_1sc_dn = (!use_pb_dn && (down.cols & 127) == 0 && down.cols <= 1024);
    // Must stay in lockstep with dispatch_moe_gate_up_swiglu_grouped_cuda's single_wmma4 = true
    // (when use_act_i8 is active, act_f32 holds per-64 INT8 rather than FP16, while act_q_p/act_s_p hold I4_H for all cnt >= 1).
    const bool single_wmma4 = true;
    (void)cold_max_cnt;
    auto run_dn_all = [&](auto blk_tag, auto of16_tag) {
      constexpr int BLK = decltype(blk_tag)::value;
      constexpr bool OF16 = decltype(of16_tag)::value;
      if (single_wmma4) {
        if (use_pb_dn) {
          // Wave V15: Per-block Best-of-2 LS-MSE 2-stage-prefetch Turbo Down WMMA (47.0 TOPS, 0 spills, clean FP16/FP32 out!)
          const int32_t M_dn = (K_exp > 0) ? (n_act_entries / K_exp) : (n_act_entries / 10);
          static const int32_t hip_moe_dn_zsp = []() {
            const char* ev = getenv("STRATA_HIP_MOE_ZSP");
            return (ev && ev[0]) ? atoi(ev) : 1;
          }();
          const int32_t z_sp = (M_dn >= 6144 && hip_moe_dn_zsp > 1) ? hip_moe_dn_zsp : 1;
          dim3 g_dn_z((down.rows + 127) >> 7, max_groups * z_sp);
          _Float16* pb_i8_s = (OF16 && out_i8_s != nullptr && !out_i4) ? reinterpret_cast<_Float16*>(out_i8_s) : nullptr;
          if (M_dn >= 2048) {
            k_rdna35_moe_dn_i4h_pb_turbo<3, OF16><<<g_dn_z, 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, z_sp, pb_i8_s);
          } else {
            k_rdna35_moe_dn_i4h_pb_turbo<2, OF16><<<g_dn_z, 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, z_sp, pb_i8_s);
          }
          return;
        }
        if (use_1sc_dn) {
          // Stage 6 Wave 6 + Wave 8 + Wave 11 dedicated 3-WG/CU 1-scale turbo (I4_H/Q3_H/Q2_H, H128 & H256 inter=640/768!)
          const int32_t M_dn = (K_exp > 0) ? (n_act_entries / K_exp) : (n_act_entries / 10);
          static const int32_t hip_moe_dn_zsp = []() {
            const char* ev = getenv("STRATA_HIP_MOE_ZSP");
            return (ev && ev[0]) ? atoi(ev) : 1;
          }();
          const int32_t z_sp = (M_dn >= 6144 && hip_moe_dn_zsp > 1) ? hip_moe_dn_zsp : 1;
          static const int32_t hip_moe_dn_rm = []() {
            const char* ev = getenv("STRATA_HIP_MOE_DN_RM");
            return (ev && ev[0]) ? atoi(ev) : 6;
          }();
          const int32_t eff_dn_rm = (M_dn >= 4096 && (hip_moe_dn_rm == 5 || hip_moe_dn_rm == 6)) ? hip_moe_dn_rm : 3;
          dim3 g_dn_z((down.rows + 127) >> 7, max_groups * z_sp);
          auto run_dn_turbo = [&](auto qb_tag) {
            constexpr int QB = decltype(qb_tag)::value;
            auto launch_dn = [&](auto rm_tag) {
              constexpr int RM = decltype(rm_tag)::value;
              if (out_i8_s != nullptr && out_i4) {
                k_rdna35_moe_dn_i4h_1sc_turbo<false, false, true, QB, RM><<<g_dn_z, 256, 0, stream>>>(
                    down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                    down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, z_sp,
                    reinterpret_cast<_Float16*>(out_i8_s));
              } else if (out_i8_s != nullptr) {
                k_rdna35_moe_dn_i4h_1sc_turbo<false, true, false, QB, RM><<<g_dn_z, 256, 0, stream>>>(
                    down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                    down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, z_sp,
                    reinterpret_cast<_Float16*>(out_i8_s));
              } else {
                k_rdna35_moe_dn_i4h_1sc_turbo<OF16, false, false, QB, RM><<<g_dn_z, 256, 0, stream>>>(
                    down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                    down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, z_sp, nullptr);
              }
            };
            if (eff_dn_rm == 6) launch_dn(std::integral_constant<int, 6>{});
            else if (eff_dn_rm == 5) launch_dn(std::integral_constant<int, 5>{});
            else launch_dn(std::integral_constant<int, 3>{});
          };
          if (qbits == 2)      run_dn_turbo(std::integral_constant<int, 2>{});
          else if (qbits == 3) run_dn_turbo(std::integral_constant<int, 3>{});
          else                 run_dn_turbo(std::integral_constant<int, 4>{});
          return;
        }
        // RM=3 (BM=96 -> 19.2 KiB <= 32 KiB, 31.6 TOPS, matches MoE-GU BM=96!)
        k_rdna35_moe_dn_i4h_wmma<BLK, 3, OF16, false><<<g_wmma, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, 1, 0);
        return;
      }
      k_rdna35_moe_dn_grouped_i4h_fdot2<true, OF16><<<grid, 256, 0, stream>>>(
          down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt);
      if (dn_rm4_min > f16_min_cnt) {
        const int32_t rm2_max = (dn_rm4_min >= 100000) ? 0 : (dn_rm4_min - 1);
        k_rdna35_moe_dn_i4h_wmma<BLK, 2, OF16><<<g_wmma, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, f16_min_cnt, rm2_max);
      }
      if (dn_rm4_min < 100000) {
        const int32_t lo4 = (f16_min_cnt > dn_rm4_min) ? f16_min_cnt : dn_rm4_min;
        k_rdna35_moe_dn_i4h_wmma<BLK, 4, OF16><<<g_wmma, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_q_p, act_s_p, moe_down_tmp, lo4, 0);
      }
    };
    if (is256_dn) {
      if (use_out_f16) run_dn_all(std::integral_constant<int, 256>{}, std::integral_constant<bool, true>{});
      else             run_dn_all(std::integral_constant<int, 256>{}, std::integral_constant<bool, false>{});
    } else {
      if (use_out_f16) run_dn_all(std::integral_constant<int, 128>{}, std::integral_constant<bool, true>{});
      else             run_dn_all(std::integral_constant<int, 128>{}, std::integral_constant<bool, false>{});
    }
    return;
  }
#else
  (void)n_act_entries; (void)out_f16;
#endif
  if (down.qtype == GGML_Q3_32 || down.qtype == GGML_Q2_16) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (down.qtype == GGML_Q3_32 && prefill_mode >= 2 && act_nv.q != nullptr && contig_act && (down.cols & 63) == 0) {
      const int n_slab = 2;
      const int n_slabs = (down.rows + n_slab * 128 - 1) / (n_slab * 128);
      if (moe_out_bf16 != nullptr && (down.rows & 1) == 0) {
        if (swap_grid && max_groups >= 64) {
          k_moe_down_proj_q3_nvfp4_mma_slab2<true, true><<<dim3(max_groups, n_slabs), 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, nullptr, moe_out_bf16, n_slab);
        } else {
          k_moe_down_proj_q3_nvfp4_mma_slab2<false, true><<<dim3(n_slabs, max_groups), 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, nullptr, moe_out_bf16, n_slab);
        }
      } else if (swap_grid && moe_out_acc != nullptr && max_groups >= 64) {
        k_moe_down_proj_q3_nvfp4_mma_slab2<true, false><<<dim3(max_groups, n_slabs), 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, moe_out_acc, nullptr, n_slab);
      } else {
        k_moe_down_proj_q3_nvfp4_mma_slab2<false, false><<<dim3(n_slabs, max_groups), 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, moe_out_acc, nullptr, n_slab);
      }
      return;
    }
#endif
    if (act_f32 != nullptr) {
#ifdef STRATA_HIP_AMD
      if ((down.cols & 31) == 0) {
        const bool use_wmma = (down.qtype == GGML_Q3_32 && prefill_mode >= 1 && f16_min_cnt > 0 && (down.cols & 63) == 0);
        const bool use_act_f16 = (use_wmma && act_q.q == nullptr && (down.rows & 63) == 0);
        const int32_t cold_max_cnt = use_wmma ? (f16_min_cnt - 1) : 0;
        dim3 grid((down.rows + 15) >> 4, max_groups);
        if (down.qtype == GGML_Q3_32) {
          auto run_q3_dn = [&](auto act_tag) {
            constexpr bool AF16 = decltype(act_tag)::value;
            k_rdna35_moe_dn_grouped_fdot2<GGML_Q3_32, AF16><<<grid, 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt, sel_weights, K_exp, moe_out_acc);
            if (use_wmma) {
              dim3 g_wmma((down.rows + 127) >> 7, max_groups);
              k_rdna35_moe_down_proj_wmma<GGML_Q3_32, 4, AF16><<<g_wmma, 256, 0, stream>>>(
                  down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  down.rows, down.cols, act_f32, moe_down_tmp, f16_min_cnt, sel_weights, K_exp, moe_out_acc, 0);
            }
          };
          if (use_act_f16) run_q3_dn(std::integral_constant<bool, true>{});
          else             run_q3_dn(std::integral_constant<bool, false>{});
        } else {
          k_rdna35_moe_dn_grouped_fdot2<GGML_Q2_16><<<grid, 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_f32, moe_down_tmp, 0, sel_weights, K_exp, moe_out_acc);
        }
        return;
      }
#endif
      dim3 grid((down.rows + 15) >> 4, max_groups);
      if (down.qtype == GGML_Q3_32) {
        k_moe_down_proj_sub4_grouped_cp2<GGML_Q3_32><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_f32, moe_down_tmp, 0);
      } else {
        k_moe_down_proj_sub4_grouped_cp2<GGML_Q2_16><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_f32, moe_down_tmp, 0);
      }
      return;
    }
  }
  if (down.qtype == GGML_NVFP4) {
    const bool is_p6 = (down.p6_exp_s2 != nullptr && down.p6_exp_base_off != nullptr && grp_d == nullptr);
    const bool has_mixed_p6_dn = (down_exp_off != nullptr && grp_d == nullptr);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (!has_mixed_p6_dn && prefill_mode >= 2 && act_nv.q != nullptr && (is_p6 ? ((down.cols & 255) == 0) : ((down.cols & 63) == 0 && (down.row_bytes & 15) == 0)) &&
        (down_eb & 15) == 0) {
      const uint8_t moe_ef_dn_mma = strata_moe_ef_flag();
      auto launch_dn_mma = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (contig_act) {
          const int n_slabs2 = (down.rows + 255) / 256;
          if (moe_out_bf16 != nullptr && (down.rows & 1) == 0) {
            if (swap_grid && max_groups >= 64) {
              k_moe_down_proj_nvfp4_mma_slab2<true, true, P6><<<dim3(max_groups, n_slabs2), 256, 0, stream>>>(
                  down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, nullptr, moe_out_bf16,
                  down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
            } else {
              k_moe_down_proj_nvfp4_mma_slab2<false, true, P6><<<dim3(n_slabs2, max_groups), 256, 0, stream>>>(
                  down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, nullptr, moe_out_bf16,
                  down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
            }
          } else if (swap_grid && moe_out_acc != nullptr && max_groups >= 64) {
            k_moe_down_proj_nvfp4_mma_slab2<true, false, P6><<<dim3(max_groups, n_slabs2), 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, moe_out_acc, nullptr,
                down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
          } else {
            k_moe_down_proj_nvfp4_mma_slab2<false, false, P6><<<dim3(n_slabs2, max_groups), 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, moe_out_acc, nullptr,
                down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
          }
        } else {
          const int n_slabs = (down.rows + 127) / 128;
          if (moe_out_bf16 != nullptr && (down.rows & 1) == 0) {
            if (swap_grid && max_groups >= 64) {
              k_moe_down_proj_nvfp4_mma<true, true, P6><<<dim3(max_groups, n_slabs), 256, 0, stream>>>(
                  down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, nullptr, 0, moe_out_bf16,
                  down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
            } else {
              k_moe_down_proj_nvfp4_mma<false, true, P6><<<dim3(n_slabs, max_groups), 256, 0, stream>>>(
                  down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, nullptr, 0, moe_out_bf16,
                  down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
            }
          } else if (swap_grid && moe_out_acc != nullptr && max_groups >= 64) {
            k_moe_down_proj_nvfp4_mma<true, false, P6><<<dim3(max_groups, n_slabs), 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, moe_out_acc, 0, nullptr,
                down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
          } else {
            k_moe_down_proj_nvfp4_mma<false, false, P6><<<dim3(n_slabs, max_groups), 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, moe_out_acc, 0, nullptr,
                down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn_mma);
          }
        }
      };
      if (is_p6) launch_dn_mma(std::integral_constant<bool, true>{});
      else       launch_dn_mma(std::integral_constant<bool, false>{});
      return;
    }
#else
    (void)act_nv; (void)sel_weights; (void)K_exp; (void)moe_out_acc;
#endif
    if (act_f32 != nullptr) {
#ifdef STRATA_HIP_AMD
      if ((down.cols & 31) == 0 && (down.row_bytes & 15) == 0 && (down_eb & 15) == 0) {
        const bool use_wmma = (prefill_mode >= 1 && f16_min_cnt > 0 && (down.cols & 63) == 0);
        const bool use_act_f16 = (use_wmma && act_q.q == nullptr && (down.rows & 63) == 0);
        const int32_t cold_max_cnt = use_wmma ? (f16_min_cnt - 1) : 0;
        dim3 grid((down.rows + 15) >> 4, max_groups);
        auto run_nv_dn = [&](auto act_tag) {
          constexpr bool AF16 = decltype(act_tag)::value;
          k_rdna35_moe_dn_grouped_fdot2<GGML_NVFP4, AF16><<<grid, 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt, sel_weights, K_exp, moe_out_acc);
          if (use_wmma) {
            dim3 g_wmma((down.rows + 127) >> 7, max_groups);
            k_rdna35_moe_down_proj_wmma<GGML_NVFP4, 4, AF16><<<g_wmma, 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_f32, moe_down_tmp, f16_min_cnt, sel_weights, K_exp, moe_out_acc, 0);
          }
        };
        if (use_act_f16) run_nv_dn(std::integral_constant<bool, true>{});
        else             run_nv_dn(std::integral_constant<bool, false>{});
        return;
      }
#endif
      const int32_t M_tok_dn = (K_exp > 0 && n_act_entries > 0) ? (n_act_entries / K_exp) : 0;
      const bool allow_hybrid_f16_dn =
          (M_tok_dn == 0) ||
          (M_tok_dn >= f16_min_cnt && !(M_tok_dn == 8 && f16_min_cnt >= 5 && !strata_force_hybrid_f16_m8()));
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      const bool hybrid_f16 = (prefill_mode == 1 && f16_min_cnt > 0 && allow_hybrid_f16_dn && (is_p6 ? ((down.cols & 255) == 0) : ((down.cols & 63) == 0 && (down.row_bytes & 15) == 0)));
#else
      const bool hybrid_f16 = (prefill_mode >= 1 && f16_min_cnt > 0 && allow_hybrid_f16_dn && (is_p6 ? ((down.cols & 255) == 0) : ((down.cols & 63) == 0 && (down.row_bytes & 15) == 0)));
#endif
      const int32_t cold_max_cnt = hybrid_f16 ? (f16_min_cnt - 1) : 0;
      const bool use_cp2_direct =
          ((is_p6 || prefill_mode >= 1) && (down.rows & 15) == 0 && down.cols <= 768 && down.row_bytes <= 448 &&
           (is_p6 ? ((down.cols & 255) == 0) : ((down.row_bytes & 15) == 0)) && (down_eb & 15) == 0 &&
           (grp_d != nullptr || (reinterpret_cast<uintptr_t>(down.ptr) & 15) == 0));
      const uint8_t moe_ef_dn = strata_moe_ef_flag();
#if !defined(STRATA_HIP_AMD) && STRATA_HAS_B32_MOE_TC
      // [Galaxy G3.1] Opt-In Lossless (0.0 KL) Persistent Blackwell FP16 TC + Cold-Vector Down MoE (default M >= 32, STRATA_MOE_TC_MIN_M override)
      // Opt-in: STRATA_B32_MOE_TC=1 (skewed-routing high-batch workloads); opt-in prefill: STRATA_B32_MOE_TC_PREFILL=1.
      const int32_t M_b32_dn = (K_exp > 0) ? (n_act_entries / K_exp) : (n_act_entries >> 3);
      const bool b32_dn_geom_ok =
          (is_p6 && (down.rows & 15) == 0 && down.cols <= 768 && down.row_bytes <= 448 &&
           (down.cols & 255) == 0 &&
           (has_mixed_p6_dn || (down_eb & 15) == 0) &&
           (reinterpret_cast<uintptr_t>(down.ptr) & 15) == 0);
      if (is_p6 &&
          (has_mixed_p6_dn ||
           (strata_b32_moe_tc_enabled() && (allow_b32_tc || strata_b32_moe_tc_prefill()) &&
            M_b32_dn >= strata_moe_tc_min_m() && prefill_mode < 2 && act_nv.q == nullptr)) &&
          (use_cp2_direct || b32_dn_geom_ok) &&
          strata_b32_moe_tc_down_fits(down.cols, down.row_bytes, down.rows) && moe_out_bf16 == nullptr &&
          ((moe_out_acc != nullptr && K_exp > 0) || (moe_out_acc == nullptr && moe_down_tmp != nullptr))) {
        const B32MoeShexpDesc b32_sh_dn =
            (b32_shexp != nullptr) ? *static_cast<const B32MoeShexpDesc*>(b32_shexp) : B32MoeShexpDesc{};
        const int32_t b32_dn_raw_rb = has_mixed_p6_dn
            ? ((down.row_bytes >= nvfp4_row_bytes(down.cols) && (down.row_bytes & 15) == 0)
                   ? down.row_bytes
                   : nvfp4_row_bytes(down.cols))
            : 0;
        if (strata_launch_b32_moe_down_p6_tc_ext(
                down.ptr, down_eb,
                d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                max_groups, down.rows, down.cols,
                act_f32, moe_down_tmp,
                sel_weights, K_exp, moe_out_acc,
                down.p6_exp_s2, down.p6_exp_base_off,
                moe_ef_dn, strata_b32_tc_min_cnt(), stream,
                /*use_pdl=*/true, strata_ws_rank_slot(), M_b32_dn,
                reinterpret_cast<const uint64_t*>(down_exp_off),
                b32_dn_raw_rb,
                b32_gu_done, b32_gu_done_stride, b32_sh_dn,
                (act_nv.q == nullptr) ? b32_act_h : nullptr, b32_out_shexp_fused)) {
          return;
        }
      }
#endif
      auto launch_dn_dec = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (use_cp2_direct) {
          // Fine-grained row tiling for M=1..4 on high-SM GPUs (256..512 CTAs on 170 SMs vs 64..256).
          const bool fine_dn = !strata_no_w8_moe() && down.cols <= 512 && down.row_bytes <= 320 &&
                               strata_cp2_fine_tile_enabled();
          if (fine_dn && M_tok_dn == 1 && max_groups <= 16) {
            dim3 grid_cp((down.rows + 63) / 64, max_groups);
            strata_launch_pdl(
                k_moe_down_proj_nvfp4_grouped_cp2_direct<P6, 2, 64>, grid_cp, dim3(256), 0, stream,
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt,
                sel_weights, K_exp, moe_out_acc,
                down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn);
          } else if (fine_dn && M_tok_dn >= 2 && M_tok_dn <= 4 && max_groups <= 40) {
            dim3 grid_cp((down.rows + 127) / 128, max_groups);
            strata_launch_pdl(
                k_moe_down_proj_nvfp4_grouped_cp2_direct<P6, 2, 128>, grid_cp, dim3(256), 0, stream,
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt,
                sel_weights, K_exp, moe_out_acc,
                down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn);
          } else {
            const int32_t r_tiles_dn = (down.rows + 255) / 256;
            const int32_t gy_dn = strata_cp2_grid_y_cap(max_groups, r_tiles_dn, /*is_down=*/true, M_tok_dn);
            dim3 grid_cp(r_tiles_dn, gy_dn);
            // [W8-A / M9-1A] Tight-SMEM <P6, 2> (17.1 KB -> 5 CTAs/SM) + L2::evict_first + PDL!
            if (!strata_no_w8_moe() && down.cols <= 512 && down.row_bytes <= 320) {
              strata_launch_pdl(
                  k_moe_down_proj_nvfp4_grouped_cp2_direct<P6, 2, 256>, grid_cp, dim3(256), 0, stream,
                  down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt,
                  sel_weights, K_exp, moe_out_acc,
                  down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn);
            } else {
              strata_launch_pdl(
                  k_moe_down_proj_nvfp4_grouped_cp2_direct<P6>, grid_cp, dim3(256), 0, stream,
                  down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                  down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt,
                  sel_weights, K_exp, moe_out_acc,
                  down.p6_exp_s2, down.p6_exp_base_off, moe_ef_dn);
            }
          }
        } else if (!P6 && !hybrid_f16 && moe_out_acc == nullptr && (down.rows & 15) == 0 && down.cols <= 768 && down.row_bytes <= 448 &&
            (down.row_bytes & 15) == 0 && (down_eb & 15) == 0 &&
            (grp_d != nullptr || (reinterpret_cast<uintptr_t>(down.ptr) & 15) == 0)) {
          const int max_t = max_groups * (down.rows >> 4);
          const int g = (max_t < 2 * strata_cuda_num_sms()) ? max_t : (2 * strata_cuda_num_sms());
          k_moe_down_proj_nvfp4_grouped_cp2<<<g, 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_f32, moe_down_tmp, 0, strata_ws_rank_slot());
        } else {
          const int r_cta = (down.cols <= 768) ? 32 : 16;
          dim3 grid((down.rows + r_cta - 1) / r_cta, max_groups);
          k_moe_down_proj_nvfp4_grouped<<<grid, 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              down.rows, down.cols, act_f32, moe_down_tmp, cold_max_cnt);
        }
        if (hybrid_f16) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
          if (act_nv.q != nullptr && (down_eb & 15) == 0) {
            dim3 g_mma((down.rows + 127) / 128, max_groups);
            k_moe_down_proj_nvfp4_mma<false, false, P6><<<g_mma, 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_nv, moe_down_tmp, sel_weights, K_exp, moe_out_acc, f16_min_cnt, nullptr,
                down.p6_exp_s2, down.p6_exp_base_off);
          } else
#endif
          {
            dim3 g_mma((down.rows + 127) / 128, max_groups);
            k_moe_down_proj_nvfp4_f16_mma<P6><<<g_mma, 256, 0, stream>>>(
                down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
                down.rows, down.cols, act_f32, moe_down_tmp, f16_min_cnt, sel_weights, K_exp, moe_out_acc,
                down.p6_exp_s2, down.p6_exp_base_off);
          }
        }
      };
      if (is_p6) launch_dn_dec(std::integral_constant<bool, true>{});
      else       launch_dn_dec(std::integral_constant<bool, false>{});
      return;
    }
  }
  if (prefill_mode >= 2 && act_q.q_lo == nullptr && (down.cols & 31) == 0 &&
      (down.qtype == GGML_IQ4_NL || down.qtype == GGML_Q5_0 || down.qtype == GGML_Q8_0)) {
    dim3 g_mma((down.rows + 63) / 64, max_groups);
    if (down.qtype == GGML_IQ4_NL) {
      k_moe_down_proj_mma<GGML_IQ4_NL><<<g_mma, 128, 0, stream>>>(
          down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          down.rows, down.cols, act_q, moe_down_tmp);
    } else if (down.qtype == GGML_Q5_0) {
      k_moe_down_proj_mma<GGML_Q5_0><<<g_mma, 128, 0, stream>>>(
          down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          down.rows, down.cols, act_q, moe_down_tmp);
    } else {
      k_moe_down_proj_mma<GGML_Q8_0><<<g_mma, 128, 0, stream>>>(
          down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          down.rows, down.cols, act_q, moe_down_tmp);
    }
    return;
  }
  if ((down.qtype == GGML_Q5_0 || down.qtype == GGML_IQ4_NL) && (down.cols & 31) == 0) {
    dim3 g4((down.rows + 31) / 32, max_groups);
    if (prefill_mode >= 1 && act_q.q_lo == nullptr) {
      if (down.qtype == GGML_Q5_0) {
        k_moe_down_proj_prefill_w4<GGML_Q5_0><<<g4, 128, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_q, moe_down_tmp);
      } else {
        k_moe_down_proj_prefill_w4<GGML_IQ4_NL><<<g4, 128, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_q, moe_down_tmp);
      }
      return;
    }
    auto run_dn_grp = [&](auto q8x2_tag) {
      constexpr bool UQ = decltype(q8x2_tag)::value;
      if (down.qtype == GGML_Q5_0) {
        k_moe_down_proj_grouped_w4<GGML_Q5_0, UQ><<<g4, 128, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_q, moe_down_tmp);
      } else {
        k_moe_down_proj_grouped_w4<GGML_IQ4_NL, UQ><<<g4, 128, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
            down.rows, down.cols, act_q, moe_down_tmp);
      }
    };
    if (act_q.q_lo != nullptr) run_dn_grp(std::integral_constant<bool, true>{});
    else                       run_dn_grp(std::integral_constant<bool, false>{});
    return;
  }
  dim3 grid((down.rows + 7) / 8, max_groups);
  auto run = [&](auto tag) {
    constexpr int32_t QT = decltype(tag)::value;
    k_moe_down_proj_grouped_q8_1<QT><<<grid, 128, 0, stream>>>(
        down.ptr, down.row_bytes, down_eb, grp_d, d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
        down.rows, down.cols, act_q, moe_down_tmp);
  };
  switch (down.qtype) {
    case GGML_Q5_0:    run(std::integral_constant<int32_t, GGML_Q5_0>{}); break;
    case GGML_IQ4_NL:  run(std::integral_constant<int32_t, GGML_IQ4_NL>{}); break;
    case GGML_IQ4_XS:  run(std::integral_constant<int32_t, GGML_IQ4_XS>{}); break;
    case GGML_Q2_0:    run(std::integral_constant<int32_t, GGML_Q2_0>{}); break;
    case GGML_Q8_0:    run(std::integral_constant<int32_t, GGML_Q8_0>{}); break;
    case GGML_Q4_0:    run(std::integral_constant<int32_t, GGML_Q4_0>{}); break;
    case GGML_Q4_K:    run(std::integral_constant<int32_t, GGML_Q4_K>{}); break;
    case GGML_Q6_K:    run(std::integral_constant<int32_t, GGML_Q6_K>{}); break;
    case GGML_IQ3_S:   run(std::integral_constant<int32_t, GGML_IQ3_S>{}); break;
    default: break;
  }
}


// V11 Fused Shared-Expert NVFP4 Gate||Up + SwiGLU + gate_scalar FP16-MMA for M = 1..32 (B=4/8 MTP!)
// Grid: dim3(((inter + 31) / 32) + (fused_gate ? 1 : 0), 1), Block: 128 (warps 0..1 = 32 Gate rows, warps 2..3 = 32 Up rows!)
// CTA n_gu computes shexp_gate_scalar for all M tokens in parallel -> ZERO extra launch!
template <int NT, bool P6 = false>
__global__ __launch_bounds__(64, 6)
void k_shexp_gu_swiglu_nvfp4_f16_mma_t(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, int32_t M,
    float* __restrict__ out_act_f32,
    const float* __restrict__ shexp_gate_w,
    float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float gate_us2 = 0.0f, float up_us2 = 0.0f,
    uint8_t gate_p6 = 0u, uint8_t gate_bo = 0u,
    uint8_t up_p6 = 0u,   uint8_t up_bo = 0u) {
  // 16-row/CTA (64 threads = Warp 0 Gate, Warp 1 Up -> 41 CTAs for shexp_inter=640 across 48 SMs!)
  const int n_gu = (inter + 15) >> 4;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  if (static_cast<int>(blockIdx.x) == n_gu) {
    if (blockIdx.y != 0 || !shexp_gate_w || !shexp_gate_s) return;
    __shared__ float s_w[2560];
    for (int j = tid; j < hidden; j += 64) s_w[j] = __ldg(shexp_gate_w + j);
    __syncthreads();
    float ex = 0.0f, tl = 0.0f;
    for (int m = wid; m < M; m += 2) {
      const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
      float acc = 0.0f;
      for (int j = lane; j < hidden; j += 32) acc = fmaf(__ldg(xm + j), s_w[j], acc);
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp_gate_s[m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  constexpr int M_TILE = NT * 8;
  const int r_cta = static_cast<int>(blockIdx.x) * 16;
  const int m0    = static_cast<int>(blockIdx.y) * M_TILE;
  if (r_cta >= inter || m0 >= M) return;
  const int rem   = min(M_TILE, M - m0);
  alignas(16) __shared__ uint8_t s_aq[2][32][64];     //  4,096 B
  alignas(16) __shared__ uint8_t s_as[32][32];        //  1,024 B
  alignas(16) __shared__ __half  s_b[M_TILE][136];    //  <= 8,704 B
  __shared__ float s_s2[32];                          //    128 B
  __shared__ float s_up_out[M_TILE][16];              //  <= 2,048 B

  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const bool g_p6  = P6 && (gate_p6 != 0u);
  const bool u_p6  = P6 && (up_p6 != 0u);
  const int g_erb  = g_p6 ? q_rb : gate_rb;
  const int u_erb  = u_p6 ? q_rb : up_rb;
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  if (tid < 16) {
    const int rg = min(r_cta + tid, inter - 1);
    s_s2[tid]      = (g_p6 || gate_us2 > 0.0f) ? gate_us2 : __ldg(reinterpret_cast<const float*>(gate_ptr + static_cast<size_t>(rg) * gate_rb + s2_off));
    s_s2[tid + 16] = (u_p6 || up_us2   > 0.0f) ? up_us2   : __ldg(reinterpret_cast<const float*>(up_ptr   + static_cast<size_t>(rg) * up_rb   + s2_off));
  }

  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;   // 0..15 (Gate), 16..31 (Up)
  const int ra8  = ra0 + 8;

  const int nb64  = hidden >> 6;
  const int l_row = tid >> 2;   // 0..15
  const int l_col = tid & 3;    // 0..3
  const int sc_row = tid >> 1;  // 0..31
  const int sc_col = tid & 1;   // 0..1
  const int b_ti   = tid >> 5;  // 0..1
  const int b_tj   = tid & 31;  // 0..31

  const bool sc_is_up = (sc_row >= 16);
  const bool sc_p6    = sc_is_up ? u_p6 : g_p6;
  const uint32_t sc_bo4 = sc_p6 ? (static_cast<uint32_t>(sc_is_up ? up_bo : gate_bo) * 0x01010101u) : 0u;
  const int sc_rg = min(r_cta + (sc_row & 15), inter - 1);
  const uint8_t* sc_rp = sc_is_up
      ? (sc_p6 ? (up_ptr   + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (up_ptr   + static_cast<size_t>(sc_rg) * up_rb   + sc_off))
      : (sc_p6 ? (gate_ptr + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (gate_ptr + static_cast<size_t>(sc_rg) * gate_rb + sc_off));

  auto prefetch_gu = [&](int stage, int k0) {
    const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      const int rg = min(r_cta + l_row, inter - 1);
      const uint8_t* gp = gate_ptr + static_cast<size_t>(rg) * g_erb;
      const uint8_t* up = up_ptr   + static_cast<size_t>(rg) * u_erb;
      const int sw = (l_col ^ ((l_row >> 1) & 3)) << 4;
      cp_async_cg_16_l2(&s_aq[stage][l_row][sw],      gp + (k0 << 5) + (l_col << 4));
      cp_async_cg_16_l2(&s_aq[stage][l_row + 16][sw], up + (k0 << 5) + (l_col << 4));
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  int st = 0;
  if (nb64 > 0) prefetch_gu(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 2) {
    const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
        if (sc_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_sw] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), sc_bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_sw] =
              ldg_cs_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
      }
    }
    const bool b_ok = (b_tj < (n_sub << 4));
    #pragma unroll
    for (int to = 0; to < M_TILE; to += 2) {
      const int ti = to + b_ti;
      __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
      __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
      if (ti < rem && b_ok) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + ti) * hidden + (k0 << 6) + (b_tj << 2)));
        h01 = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
        h23 = __floats2half2_rn(fminf(fmaxf(fv.z, -65000.0f), 65000.0f), fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
      }
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[0] = h01;
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[1] = h23;
    }
    if (k0 + 2 < nb64) { prefetch_gu(st ^ 1, k0 + 2); cp_async_wait<1>(); }
    else               { cp_async_wait<0>(); }
    __syncthreads();

    const int n_k16 = n_sub << 2;
    const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
    for (int s = 0; s < n_k16; ++s) {
      const int sc_sw = sc_a_base + s;
      const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_sw]);
      const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_sw]);
      const int q_sw = (((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4;
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[st][ra0][q_sw]),     hs0);
      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[st][ra8][q_sw]),     hs8);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[st][ra0][q_sw + 4]), hs0);
      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[st][ra8][q_sw + 4]), hs8);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a1, a2, a3, b0, b1);
      }
    }
    st ^= 1;
    if (k0 + 2 < nb64) __syncthreads();
  }

  const float s2_0 = s_s2[ra0], s2_8 = s_s2[ra8];
  if (wid == 1) {
    const int ru0 = ra0 - 16, ru8 = ra8 - 16;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < rem) {
        s_up_out[tok0][ru0] = acc[4 * t + 0] * s2_0;
        s_up_out[tok0][ru8] = acc[4 * t + 2] * s2_8;
      }
      if (tok1 < rem) {
        s_up_out[tok1][ru0] = acc[4 * t + 1] * s2_0;
        s_up_out[tok1][ru8] = acc[4 * t + 3] * s2_8;
      }
    }
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  if (wid == 0) {
    const int r0 = r_cta + ra0, r8 = r_cta + ra8;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (r0 < inter) {
        if (tok0 < rem) out_act_f32[static_cast<size_t>(m0 + tok0) * inter + r0] =
            eval_silu(is_neutr, tbl, acc[4 * t + 0] * s2_0, &ex, &tl) * s_up_out[tok0][ra0];
        if (tok1 < rem) out_act_f32[static_cast<size_t>(m0 + tok1) * inter + r0] =
            eval_silu(is_neutr, tbl, acc[4 * t + 1] * s2_0, &ex, &tl) * s_up_out[tok1][ra0];
      }
      if (r8 < inter) {
        if (tok0 < rem) out_act_f32[static_cast<size_t>(m0 + tok0) * inter + r8] =
            eval_silu(is_neutr, tbl, acc[4 * t + 2] * s2_8, &ex, &tl) * s_up_out[tok0][ra8];
        if (tok1 < rem) out_act_f32[static_cast<size_t>(m0 + tok1) * inter + r8] =
            eval_silu(is_neutr, tbl, acc[4 * t + 3] * s2_8, &ex, &tl) * s_up_out[tok1][ra8];
      }
    }
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// V12.7 Small-Batch (M=12..48) Fused Shared-Expert FP16-Input K=256 Gate||Up + SwiGLU + Gate Scalar -> __half act!
// Fixed double-buffering (prefetch next stage BEFORE cp_async_wait<1>()), double-buffered s_as & cp.async.ca_16_z s_b
// (SB_STAGES=2 for NT<=4, 1 for NT>=5 to stay <=48 KiB static SMEM), coalesced uint2+__shfl_sync P6 scales,
// cp.async.cg.L2::256B weight burst loads, and unrolled inner MMA loop.
template <int NT, bool P6 = false>
__global__ __launch_bounds__(64, (NT >= 5) ? 3 : ((NT >= 3) ? 2 : ((NT == 2) ? 3 : 4)))
void k_shexp_gu_f16in_k256_t(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    const __half* __restrict__ x_h, int32_t M,
    __half* __restrict__ out_act_h,
    const float* __restrict__ shexp_gate_w,
    float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float gate_us2 = 0.0f, float up_us2 = 0.0f,
    uint8_t gate_p6 = 0u, uint8_t gate_bo = 0u,
    uint8_t up_p6 = 0u,   uint8_t up_bo = 0u) {
  constexpr int M_TILE    = NT * 8;
  constexpr int SB_STAGES = (NT <= 4) ? 2 : 1;
  alignas(16) __shared__ union {
    float s_w[2560];
    struct {
      uint8_t s_aq[2][32][128];               //  8,192 B
      uint8_t s_as[2][32][32];                //  2,048 B (double-buffered scales)
      union {
        __half s_b[SB_STAGES][M_TILE][264];   //  8,448..33,792 B (NT<=4), 21,120 B (NT=5)
        float  s_up_out[M_TILE][16];          // <= 2,560 B (reuses s_b at epilogue!)
      } b_or_up;
      float s_s2[32];                         //    128 B
    } gu;
  } sm;  // 18,816 B (NT=1) .. 44,160 B (NT=4) / 31,488 B (NT=5) <= 48 KiB static!

  const int n_gu = (inter + 15) >> 4;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if (static_cast<int>(blockIdx.x) == n_gu) {
    if (blockIdx.y != 0 || !shexp_gate_w || !shexp_gate_s) return;
    if (hidden <= 2560) {
      for (int j = tid; j < hidden; j += 64) sm.s_w[j] = __ldg(shexp_gate_w + j);
      __syncthreads();
    }
    float ex = 0.0f, tl = 0.0f;
    for (int m = wid; m < M; m += 2) {
      const __half* xm = x_h + static_cast<size_t>(m) * hidden;
      float acc = 0.0f;
      if (hidden <= 2560) {
        for (int j = lane; j < hidden; j += 32) acc = fmaf(__half2float(__ldg(xm + j)), sm.s_w[j], acc);
      } else {
        for (int j = lane; j < hidden; j += 32) acc = fmaf(__half2float(__ldg(xm + j)), __ldg(shexp_gate_w + j), acc);
      }
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp_gate_s[m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  const int r_cta = static_cast<int>(blockIdx.x) * 16;
  const int m0    = static_cast<int>(blockIdx.y) * M_TILE;
  if (r_cta >= inter || m0 >= M) return;
  const int rem   = min(M_TILE, M - m0);

  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const bool g_p6  = P6 && (gate_p6 != 0u);
  const bool u_p6  = P6 && (up_p6 != 0u);
  const int g_erb  = g_p6 ? q_rb : gate_rb;
  const int u_erb  = u_p6 ? q_rb : up_rb;
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const uint32_t g_bo4 = g_p6 ? (static_cast<uint32_t>(gate_bo) * 0x01010101u) : 0u;
  const uint32_t u_bo4 = u_p6 ? (static_cast<uint32_t>(up_bo)   * 0x01010101u) : 0u;
  if (tid < 16) {
    const int rg = min(r_cta + tid, inter - 1);
    sm.gu.s_s2[tid]      = (g_p6 || gate_us2 > 0.0f) ? gate_us2 : __ldg(reinterpret_cast<const float*>(gate_ptr + static_cast<size_t>(rg) * gate_rb + s2_off));
    sm.gu.s_s2[tid + 16] = (u_p6 || up_us2   > 0.0f) ? up_us2   : __ldg(reinterpret_cast<const float*>(up_ptr   + static_cast<size_t>(rg) * up_rb   + s2_off));
  }

  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const int nb64 = hidden >> 6;
  const int l_row = tid >> 3;
  const int l_col = tid & 7;

  // Warp-uniform scale load helper: wid=0 loads 16 gate rows, wid=1 loads 16 up rows (0 divergence for __shfl_sync!).
  auto unpack_s_as = [&](int sc_buf, int k0) {
    const bool is_up = (wid == 1);
    const int r_base = is_up ? 16 : 0;
    const uint8_t* const m_ptr = is_up ? up_ptr : gate_ptr;
    const int m_rb = is_up ? up_rb : gate_rb;
    const bool m_p6 = is_up ? u_p6 : g_p6;
    const uint32_t m_bo4 = is_up ? u_bo4 : g_bo4;
    const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
    const bool p6_u2_ok = m_p6 && (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                          ((hidden & 511) == 0) &&
                          ((reinterpret_cast<uintptr_t>(m_ptr) & 7u) == 0u);
    if (p6_u2_ok) {
      const uint8_t* const s6_base = m_ptr + static_cast<size_t>(inter) * q_rb + k0 * 3;
      const int c_s  = lane & 3;
      const int grp4 = lane & ~3;
      #pragma unroll
      for (int r_off = 0; r_off < 16; r_off += 8) {
        const int r_s = r_off + (lane >> 2);
        const int rg = min(r_cta + r_s, inter - 1);
        const int row_idx = r_base + r_s;
        const uint2 w = (c_s < 3)
            ? __ldg(reinterpret_cast<const uint2*>(s6_base + static_cast<size_t>(rg) * s6_rb) + c_s)
            : make_uint2(0u, 0u);
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
        const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
        const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
        const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
        const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
        if (c_s == 0) {
          reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][row_idx])[0 ^ ((row_idx >> 2) & 1)] =
              nvfp4_p6_unpack16(a0, a1, a2, m_bo4);
        } else if (c_s == 1) {
          reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][row_idx])[1 ^ ((row_idx >> 2) & 1)] =
              nvfp4_p6_unpack16(b0, b1, b2, m_bo4);
        }
      }
    } else {
      const int r_s = lane >> 1;
      const int c_s = lane & 1;
      const int rg = min(r_cta + r_s, inter - 1);
      const int row_idx = r_base + r_s;
      if (c_s < n_sc_u4) {
        if (m_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(
              m_ptr + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(rg) * s6_rb + k0 * 3 + c_s * 12);
          reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][row_idx])[c_s ^ ((row_idx >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), m_bo4);
        } else {
          const uint4* sp4 = reinterpret_cast<const uint4*>(
              m_ptr + static_cast<size_t>(rg) * m_rb + sc_off + (k0 << 2));
          reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][row_idx])[c_s ^ ((row_idx >> 2) & 1)] =
              ldg_cs_u4(sp4 + c_s);
        }
      }
    }
  };
  auto prefetch_gu = [&](int stage, int k0) {
    const int n_sub = min(4, nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 3) + l_row;
        const int rg = min(r_cta + r_loc, inter - 1);
        const uint8_t* gp = gate_ptr + static_cast<size_t>(rg) * g_erb;
        const uint8_t* up = up_ptr   + static_cast<size_t>(rg) * u_erb;
        const int sw = (l_col ^ (r_loc & 7)) << 4;
        cp_async_cg_16_l2(&sm.gu.s_aq[stage][r_loc][sw],      gp + (k0 << 5) + (l_col << 4));
        cp_async_cg_16_l2(&sm.gu.s_aq[stage][r_loc + 16][sw], up + (k0 << 5) + (l_col << 4));
      }
    }
  };
  auto prefetch_sb = [&](int s_idx, int k0) {
    const int b_lim_u4 = min(4, nb64 - k0) << 3;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += 64) {
      const int ti   = idx >> 5;
      const int b_tj = idx & 31;
      const bool ok  = (ti < rem && b_tj < b_lim_u4);
      const void* src = ok ? (x_h + static_cast<size_t>(m0 + ti) * hidden + (k0 << 6) + (b_tj << 3)) : x_h;
      cp_async_ca_16_z(&sm.gu.b_or_up.s_b[s_idx][ti][b_tj << 3], src, ok ? 16 : 0);
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (nb64 > 0) {
    prefetch_gu(0, 0);
    if constexpr (SB_STAGES == 2) prefetch_sb(0, 0);
    cp_async_commit();
    unpack_s_as(0, 0);
  }

  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int st = (k0 >> 2) & 1;
    const int sc_buf = (k0 >> 3) & 1;
    const int n_sub = min(4, nb64 - k0);
    const bool has_next = (k0 + 4 < nb64);
    if (has_next) {
      prefetch_gu(st ^ 1, k0 + 4);
      if constexpr (SB_STAGES == 2) prefetch_sb(st ^ 1, k0 + 4);
      cp_async_commit();
      if (((k0 + 4) & 7) == 0) unpack_s_as(sc_buf ^ 1, k0 + 4);
    }
    if constexpr (SB_STAGES == 1) {
      const int b_lim_u4 = n_sub << 3;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * 32; idx += 64) {
        const int ti   = idx >> 5;
        const int b_tj = idx & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ti < rem && b_tj < b_lim_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
              x_h + static_cast<size_t>(m0 + ti) * hidden + (k0 << 6) + (b_tj << 3)));
        }
        reinterpret_cast<uint4*>(&sm.gu.b_or_up.s_b[0][ti][b_tj << 3])[0] = v;
      }
    }
    if (has_next) cp_async_wait<1>();
    else          cp_async_wait<0>();
    __syncthreads();

    const int n_k16 = n_sub << 2;
    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    const int sb_idx = (SB_STAGES == 2) ? st : 0;
    auto exec_k16 = [&](int s) {
      const __half2 hs0 = fp8_scale_to_h2_for_fp4(sm.gu.s_as[sc_buf][ra0][sc_a_base + s]);
      const __half2 hs8 = fp8_scale_to_h2_for_fp4(sm.gu.s_as[sc_buf][ra8][sc_a_base + s]);
      const int q_sw = ((((s >> 1) ^ (grp & 7)) << 4) + ((s & 1) << 3) + t4);
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(sm.gu.s_aq[st][ra0][q_sw]),     hs0);
      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(sm.gu.s_aq[st][ra8][q_sw]),     hs8);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(sm.gu.s_aq[st][ra0][q_sw + 4]), hs0);
      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(sm.gu.s_aq[st][ra8][q_sw + 4]), hs8);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.gu.b_or_up.s_b[sb_idx][tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.gu.b_or_up.s_b[sb_idx][tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a1, a2, a3, b0, b1);
      }
    };
    if (n_sub == 4) {
      if constexpr (NT <= 2) {
        #pragma unroll
        for (int s = 0; s < 16; ++s) exec_k16(s);
      } else {
        #pragma unroll 4
        for (int s = 0; s < 16; ++s) exec_k16(s);
      }
    } else {
      for (int s = 0; s < n_k16; ++s) exec_k16(s);
    }
    if (has_next) __syncthreads();
  }

  __syncthreads();
  const float s2_0 = sm.gu.s_s2[ra0], s2_8 = sm.gu.s_s2[ra8];
  if (wid == 1) {
    const int ru0 = ra0 - 16, ru8 = ra8 - 16;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < rem) {
        sm.gu.b_or_up.s_up_out[tok0][ru0] = acc[4 * t + 0] * s2_0;
        sm.gu.b_or_up.s_up_out[tok0][ru8] = acc[4 * t + 2] * s2_8;
      }
      if (tok1 < rem) {
        sm.gu.b_or_up.s_up_out[tok1][ru0] = acc[4 * t + 1] * s2_0;
        sm.gu.b_or_up.s_up_out[tok1][ru8] = acc[4 * t + 3] * s2_8;
      }
    }
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  if (wid == 0) {
    const int r0 = r_cta + ra0, r8 = r_cta + ra8;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (r0 < inter) {
        if (tok0 < rem) out_act_h[static_cast<size_t>(m0 + tok0) * inter + r0] =
            __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, acc[4 * t + 0] * s2_0, &ex, &tl) * sm.gu.b_or_up.s_up_out[tok0][ra0], -65000.0f), 65000.0f));
        if (tok1 < rem) out_act_h[static_cast<size_t>(m0 + tok1) * inter + r0] =
            __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, acc[4 * t + 1] * s2_0, &ex, &tl) * sm.gu.b_or_up.s_up_out[tok1][ra0], -65000.0f), 65000.0f));
      }
      if (r8 < inter) {
        if (tok0 < rem) out_act_h[static_cast<size_t>(m0 + tok0) * inter + r8] =
            __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, acc[4 * t + 2] * s2_8, &ex, &tl) * sm.gu.b_or_up.s_up_out[tok0][ra8], -65000.0f), 65000.0f));
        if (tok1 < rem) out_act_h[static_cast<size_t>(m0 + tok1) * inter + r8] =
            __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, acc[4 * t + 3] * s2_8, &ex, &tl) * sm.gu.b_or_up.s_up_out[tok1][ra8], -65000.0f), 65000.0f));
      }
    }
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// 4-Warp Cooperative K-Split Fused Shared-Expert NVFP4 (P6 or non-P6) Gate||Up + SwiGLU + Gate Scalar -> __half act!
// Pairs 4 Gate rows (0..3) + 4 Up rows (4..7) = 8 rows/CTA across all 4 warps (128 thr):
//   grid  = dim3(((inter + 3) >> 2) + (fused_gate ? 1 : 0), gy)  -> 129 CTAs on inter=512 (76% of 170 SMs, 3.0 warps/SM!)
//   block = 128
// SMEM: 11,040 B (NT=1), 19,744 B (NT=2), 29,344 B (NT=3), 38,944 B (NT=4), 27,424 B (NT=5, SB_STAGES=1), all <= 48 KiB.
// Exact same parameter list as k_shexp_gu_f16in_k256_t for drop-in wiring in strata_qwen38_flash.cu.
template <int NT, bool P6 = true>
__global__ __launch_bounds__(128, (NT == 1) ? 4 : ((NT == 2) ? 4 : ((NT == 3) ? 3 : 2)))
void k_shexp_gu_p6_f16in_r8_ks4(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    const __half* __restrict__ x_h, int32_t M,
    __half* __restrict__ out_act_h,
    const float* __restrict__ shexp_gate_w,
    float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float gate_us2 = 0.0f, float up_us2 = 0.0f,
    uint8_t gate_p6 = 0u, uint8_t gate_bo = 0u,
    uint8_t up_p6 = 0u,   uint8_t up_bo = 0u) {
  static_assert(NT >= 1 && NT <= 5, "k_shexp_gu_p6_f16in_r8_ks4 supports NT in 1..5");
  constexpr int M_TILE    = NT * 8;
  constexpr int SB_STAGES = (NT <= 4) ? 2 : 1;
  alignas(16) __shared__ union {
    float s_w[2560];
    struct {
      union {
        uint8_t s_aq[2][8][128];              //  2,048 B (double-buffered 4 Gate + 4 Up rows x 128B)
        float   s_red[4][M_TILE][9];          //  1,152..5,760 B fixed-order 4-warp FP32 reduction
      } buf;
      uint8_t s_as[2][8][32];                 //    512 B (double-buffered 8 rows x 8 nb64 scales)
      __half  s_b[SB_STAGES][M_TILE][264];    //  8,448..33,792 B (NT<=4), 21,120 B (NT=5)
      float   s_s2[8];                        //     32 B (0..3 Gate, 4..7 Up)
    } gu;
  } sm;

  const int n_gu = (inter + 3) >> 2;
  const bool has_gate = (shexp_gate_w != nullptr && shexp_gate_s != nullptr);
  const int gate_bx = has_gate ? (static_cast<int>(gridDim.x) - 1) : -1;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if (static_cast<int>(blockIdx.x) == gate_bx) {
    if (blockIdx.y != 0) return;
    if (hidden <= 2560) {
      for (int j = tid; j < hidden; j += 128) sm.s_w[j] = __ldg(shexp_gate_w + j);
      __syncthreads();
    }
    float ex = 0.0f, tl = 0.0f;
    for (int m = wid; m < M; m += 4) {
      const __half* xm = x_h + static_cast<size_t>(m) * hidden;
      float acc = 0.0f;
      if (hidden <= 2560) {
        for (int j = lane; j < hidden; j += 32) acc = fmaf(__half2float(__ldg(xm + j)), sm.s_w[j], acc);
      } else {
        for (int j = lane; j < hidden; j += 32) acc = fmaf(__half2float(__ldg(xm + j)), __ldg(shexp_gate_w + j), acc);
      }
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp_gate_s[m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  const int n_gu_grid = static_cast<int>(gridDim.x) - (has_gate ? 1 : 0);
  if (static_cast<int>(blockIdx.x) >= n_gu_grid) return;
  const int cap_cfg = g_shexp_cta_cap;
  int eff_cap = (cap_cfg > 0 && cap_cfg < n_gu_grid) ? cap_cfg : n_gu_grid;
  if (eff_cap > n_gu) eff_cap = n_gu;
  if (eff_cap <= 0 || static_cast<int>(blockIdx.x) >= eff_cap) return;

  // V14-B: For NT=4, gy=2 (M=41..64), reuse s_b[2][32][264] as s_b1[64][264] (total SMEM stays 38,944 B <= 48 KiB)
  // so blockIdx.y==0 handles all 41..64 tokens in one weight pass and eliminates the duplicate gy=2 weight read.
  const bool merge_gy2 = (NT == 4 && static_cast<int>(gridDim.y) == 2 && M > 32 && M <= 64);
  if (merge_gy2 && blockIdx.y != 0) return;
  const int m0  = merge_gy2 ? 0 : (static_cast<int>(blockIdx.y) * M_TILE);
  if (m0 >= M) return;
  const int rem = merge_gy2 ? M : min(M_TILE, M - m0);

  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const bool g_p6  = P6 && (gate_p6 != 0u);
  const bool u_p6  = P6 && (up_p6 != 0u);
  const int g_erb  = g_p6 ? q_rb : gate_rb;
  const int u_erb  = u_p6 ? q_rb : up_rb;
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const uint32_t g_bo4 = g_p6 ? (static_cast<uint32_t>(gate_bo) * 0x01010101u) : 0u;
  const uint32_t u_bo4 = u_p6 ? (static_cast<uint32_t>(up_bo)   * 0x01010101u) : 0u;
  const int grp   = lane >> 2;  // 0..3 Gate rows, 4..7 Up rows
  const int t4    = lane & 3;
  const int nb64  = hidden >> 6;
  const int l_row = tid >> 3;   // 0..7 when tid < 64 (0..3 Gate, 4..7 Up)
  const int l_col = tid & 7;    // 0..7 (8 x uint4 = 128B full cache line)

  float ex = 0.0f, tl = 0.0f;

  // v14.1: Hoist merge_gy2 outside the tile loop into a constexpr branch so !IS_MERGE keeps zero acc2 regs,
  // pure v13 1-barrier pipelining, and full #pragma unroll (no local-memory stack spill); revert bl_l1 regs to eval_silu/eval_sigmoid.
  auto run_tile = [&](auto merge_tag) {
    constexpr bool IS_MERGE = decltype(merge_tag)::value;
    // Grid-stride over 4-Gate + 4-Up output row tiles (exact same per-tile math/order for any STRATA_SHEXP_CTA_CAP).
    for (int tile = static_cast<int>(blockIdx.x); tile < n_gu; tile += eff_cap) {
      const int r_cta  = tile * 4;
      const int r_rows = min(4, inter - r_cta);
      if (tid < 8) {
        const bool is_up = (tid >= 4);
        const int rg = min(r_cta + (tid & 3), inter - 1);
        if (is_up) {
          sm.gu.s_s2[tid] = (u_p6 || up_us2 > 0.0f)
              ? up_us2 : __ldg(reinterpret_cast<const float*>(up_ptr + static_cast<size_t>(rg) * up_rb + s2_off));
        } else {
          sm.gu.s_s2[tid] = (g_p6 || gate_us2 > 0.0f)
              ? gate_us2 : __ldg(reinterpret_cast<const float*>(gate_ptr + static_cast<size_t>(rg) * gate_rb + s2_off));
        }
      }

      auto prefetch_aq = [&](int st, int k0) {
        const int n_sub = min(4, nb64 - k0);
        if (tid < 64 && l_col < (n_sub << 1)) {
          const bool is_up = (l_row >= 4);
          const int rl = l_row & 3;
          if (rl < r_rows) {
            const uint8_t* rp = (is_up ? up_ptr : gate_ptr) + static_cast<size_t>(r_cta + rl) * (is_up ? u_erb : g_erb);
            cp_async_cg_16_l2(&sm.gu.buf.s_aq[st][l_row][(l_col ^ l_row) << 4], rp + (k0 << 5) + (l_col << 4));
          }
        }
      };
      auto prefetch_sb = [&](int s_idx, int k0) {
        const int b_lim_u4 = min(4, nb64 - k0) << 3;
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 32; idx += 128) {
          const int ti   = idx >> 5;
          const int b_tj = idx & 31;
          const bool ok  = (ti < rem && b_tj < b_lim_u4);
          const void* src = ok ? (x_h + static_cast<size_t>(m0 + ti) * hidden + (k0 << 6) + (b_tj << 3)) : x_h;
          cp_async_ca_16_z(&sm.gu.s_b[s_idx][ti][b_tj << 3], src, ok ? 16 : 0);
        }
      };
      auto load_sb_sync = [&](int s_idx, int k0) {
        const int b_lim_u4 = min(4, nb64 - k0) << 3;
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 32; idx += 128) {
          const int ti   = idx >> 5;
          const int b_tj = idx & 31;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (ti < rem && b_tj < b_lim_u4) {
            v = __ldg(reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(m0 + ti) * hidden + (k0 << 6) + (b_tj << 3)));
          }
          reinterpret_cast<uint4*>(&sm.gu.s_b[s_idx][ti][b_tj << 3])[0] = v;
        }
      };
      auto load_sb_sync_64 = [&](int k0) {
        const int b_lim_u4 = min(4, nb64 - k0) << 3;
        #pragma unroll
        for (int idx = tid; idx < 64 * 32; idx += 128) {
          const int ti   = idx >> 5;
          const int b_tj = idx & 31;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (ti < rem && b_tj < b_lim_u4) {
            v = __ldg(reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(ti) * hidden + (k0 << 6) + (b_tj << 3)));
          }
          reinterpret_cast<uint4*>(&sm.gu.s_b[ti >> 5][ti & 31][b_tj << 3])[0] = v;
        }
      };
      (void)prefetch_sb; (void)load_sb_sync; (void)load_sb_sync_64;
      auto unpack_s_as = [&](int sc_buf, int k0) {
        if (wid == 0) {
          const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
          const bool all_p6_u2 = g_p6 && u_p6 && (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                                 ((hidden & 511) == 0) &&
                                 (((reinterpret_cast<uintptr_t>(gate_ptr) | reinterpret_cast<uintptr_t>(up_ptr)) & 7u) == 0u);
          if (all_p6_u2) {
            const int r_s  = lane >> 2;       // 0..3 Gate, 4..7 Up
            const int c_s  = lane & 3;
            const bool is_up = (r_s >= 4);
            const int rl = r_s & 3;
            const int rg = min(r_cta + rl, inter - 1);
            const uint8_t* const m_ptr = is_up ? up_ptr : gate_ptr;
            const uint32_t m_bo4 = is_up ? u_bo4 : g_bo4;
            const uint2* sp2 = reinterpret_cast<const uint2*>(
                m_ptr + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(rg) * s6_rb + k0 * 3);
            const uint2 w = (rl < r_rows && c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
            const int grp4 = lane & ~3;
            const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
            const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
            const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
            const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
            const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
            const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
            if (rl < r_rows) {
              if (c_s == 0) {
                reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][r_s])[0 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(a0, a1, a2, m_bo4);
              } else if (c_s == 1) {
                reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][r_s])[1 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(b0, b1, b2, m_bo4);
              }
            }
          } else {
            const int r_s = lane >> 1;
            const int c_s = lane & 1;
            if (r_s < 8 && c_s < n_sc_u4) {
              const bool is_up = (r_s >= 4);
              const int rl = r_s & 3;
              if (rl < r_rows) {
                const int rg = r_cta + rl;
                const bool m_p6 = is_up ? u_p6 : g_p6;
                const uint8_t* const m_ptr = is_up ? up_ptr : gate_ptr;
                if (m_p6) {
                  const uint32_t m_bo4 = is_up ? u_bo4 : g_bo4;
                  const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(
                      m_ptr + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(rg) * s6_rb + k0 * 3 + c_s * 12);
                  reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][r_s])[c_s ^ ((r_s >> 2) & 1)] =
                      nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), m_bo4);
                } else {
                  const uint4* sp4 = reinterpret_cast<const uint4*>(
                      m_ptr + static_cast<size_t>(rg) * (is_up ? up_rb : gate_rb) + sc_off + (k0 << 2));
                  reinterpret_cast<uint4*>(sm.gu.s_as[sc_buf][r_s])[c_s ^ ((r_s >> 2) & 1)] =
                      ldg_cs_u4(sp4 + c_s);
                }
              }
            }
          }
        }
      };

      // V14-B: For NT >= 2, transpose MMA to A=16 tokens (s_b, 4 distinct a0..a3), B=8 weight rows (4 Gate + 4 Up).
      // Eliminates 50% dead M-rows on even NT, halves MMAs & acc regs for NT=2,4, and preserves exact wid=0..3 FP32 sum order.
      // For NT == 1 (M <= 8), keep A=weight, B=tokens (1 MMA/ls, 4 acc regs).
      constexpr int P_TILES = (NT == 1) ? 1 : ((NT + 1) >> 1);
      float acc[P_TILES * 4];
      #pragma unroll
      for (int i = 0; i < P_TILES * 4; ++i) acc[i] = 0.0f;
      float acc2[IS_MERGE ? (P_TILES * 4) : 1];
      (void)acc2;
      if constexpr (IS_MERGE) {
        #pragma unroll
        for (int i = 0; i < P_TILES * 4; ++i) acc2[i] = 0.0f;
      }

      if (nb64 > 0) {
        prefetch_aq(0, 0);
        if constexpr (!IS_MERGE && SB_STAGES == 2) prefetch_sb(0, 0);
        cp_async_commit_v9();
        if constexpr (IS_MERGE) {
          if (nb64 > 4) {
            prefetch_aq(1, 4);
            cp_async_commit_v9();
          }
        }
        unpack_s_as(0, 0);
      }

      int st = 0;
      for (int k0 = 0; k0 < nb64; k0 += 4) {
        const int sc_buf  = (k0 >> 3) & 1;
        const int n_sub   = min(4, nb64 - k0);
        const bool has_nxt = (k0 + 4 < nb64);
        if constexpr (IS_MERGE) {
          load_sb_sync_64(k0);
          if (has_nxt) cp_async_wait_v9<1>();
          else         cp_async_wait_v9<0>();
          __syncthreads();
          if (has_nxt && (((k0 + 4) & 7) == 0)) unpack_s_as(sc_buf ^ 1, k0 + 4);
        } else {
          if constexpr (SB_STAGES == 1) {
            load_sb_sync(0, k0);
          }
          cp_async_wait_v9<0>();
          __syncthreads();
          if (has_nxt) {
            prefetch_aq(st ^ 1, k0 + 4);
            if constexpr (SB_STAGES == 2) prefetch_sb(st ^ 1, k0 + 4);
            cp_async_commit_v9();
            if (((k0 + 4) & 7) == 0) unpack_s_as(sc_buf ^ 1, k0 + 4);
          }
        }

        const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
        const int s_base    = wid << 2;
        const int sb_idx    = (SB_STAGES == 2) ? st : 0;
        const int n_k16     = n_sub << 2;
        auto exec_ls = [&](int ls) {
          const int s = s_base + ls;
          const __half2 hs0 = fp8_scale_to_h2_for_fp4(sm.gu.s_as[sc_buf][grp][sc_a_base + s]);
          const int q_sw = (((s >> 1) ^ grp) << 4) + ((s & 1) << 3) + t4;
          const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(sm.gu.buf.s_aq[st][grp][q_sw]),     hs0);
          const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(sm.gu.buf.s_aq[st][grp][q_sw + 4]), hs0);
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t w2 = *reinterpret_cast<const uint32_t*>(&ha2);
          const int sb_off = (s << 4) + (t4 << 1);
          if constexpr (NT == 1) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[sb_idx][grp][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[sb_idx][grp][sb_off + 8]);
            mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], w0, w0, w2, w2, b0, b1);
          } else if constexpr (IS_MERGE) {
            #pragma unroll
            for (int p = 0; p < P_TILES; ++p) {
              const int tok0 = (p << 4) + grp;
              const int tok8 = tok0 + 8;
              const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[0][tok0][sb_off]);
              const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[0][tok8][sb_off]);
              const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[0][tok0][sb_off + 8]);
              const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[0][tok8][sb_off + 8]);
              mma_m16n8k16_f16(acc[4 * p + 0], acc[4 * p + 1], acc[4 * p + 2], acc[4 * p + 3],
                               a0, a1, a2, a3, w0, w2);
              const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[1][tok0][sb_off]);
              const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[1][tok8][sb_off]);
              const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[1][tok0][sb_off + 8]);
              const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[1][tok8][sb_off + 8]);
              mma_m16n8k16_f16(acc2[4 * p + 0], acc2[4 * p + 1], acc2[4 * p + 2], acc2[4 * p + 3],
                               c0, c1, c2, c3, w0, w2);
            }
          } else {
            #pragma unroll
            for (int p = 0; p < P_TILES; ++p) {
              const int tok0 = min((p << 4) + grp,     M_TILE - 1);
              const int tok8 = min((p << 4) + grp + 8, M_TILE - 1);
              const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[sb_idx][tok0][sb_off]);
              const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[sb_idx][tok8][sb_off]);
              const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[sb_idx][tok0][sb_off + 8]);
              const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.gu.s_b[sb_idx][tok8][sb_off + 8]);
              mma_m16n8k16_f16(acc[4 * p + 0], acc[4 * p + 1], acc[4 * p + 2], acc[4 * p + 3],
                               a0, a1, a2, a3, w0, w2);
            }
          }
        };
        if (n_sub == 4) {
          #pragma unroll
          for (int ls = 0; ls < 4; ++ls) exec_ls(ls);
        } else {
          #pragma unroll
          for (int ls = 0; ls < 4; ++ls) {
            if (s_base + ls < n_k16) exec_ls(ls);
          }
        }
        if constexpr (IS_MERGE) {
          if (has_nxt) {
            __syncthreads();
            if (k0 + 8 < nb64) {
              prefetch_aq(st, k0 + 8);
              cp_async_commit_v9();
            }
          }
        } else if constexpr (SB_STAGES == 1) {
          if (has_nxt) __syncthreads();
        }
        st ^= 1;
      }

      auto flush_half = [&](const auto& acc_h, int m_h0, int rem_h) {
        __syncthreads();
        if constexpr (NT == 1) {
          const int tok0 = t4 << 1;
          const int tok1 = tok0 + 1;
          sm.gu.buf.s_red[wid][tok0][grp] = acc_h[0];
          sm.gu.buf.s_red[wid][tok1][grp] = acc_h[1];
          __syncthreads();
          if (wid == 0) {
            const float my_s2 = sm.gu.s_s2[grp];
            const int r_out = r_cta + grp;
            const float my0 = ((sm.gu.buf.s_red[0][tok0][grp] + sm.gu.buf.s_red[1][tok0][grp]) +
                               (sm.gu.buf.s_red[2][tok0][grp] + sm.gu.buf.s_red[3][tok0][grp])) * my_s2;
            const float my1 = ((sm.gu.buf.s_red[0][tok1][grp] + sm.gu.buf.s_red[1][tok1][grp]) +
                               (sm.gu.buf.s_red[2][tok1][grp] + sm.gu.buf.s_red[3][tok1][grp])) * my_s2;
            const float up0 = __shfl_down_sync(0xFFFFFFFFu, my0, 16);
            const float up1 = __shfl_down_sync(0xFFFFFFFFu, my1, 16);
            if (grp < r_rows && r_out < inter) {
              if (tok0 < rem_h) out_act_h[static_cast<size_t>(m_h0 + tok0) * inter + r_out] =
                  __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, my0, &ex, &tl) * up0, -65000.0f), 65000.0f));
              if (tok1 < rem_h) out_act_h[static_cast<size_t>(m_h0 + tok1) * inter + r_out] =
                  __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, my1, &ex, &tl) * up1, -65000.0f), 65000.0f));
            }
          }
        } else {
          // Transposed layout: lane (grp, t4) owns weight rows r_p0=2*t4, r_p1=2*t4+1 for tokens (p*16+grp, p*16+grp+8).
          // t4=0,1 own Gate (0,1),(2,3); t4=2,3 own Up (4,5),(6,7) -> shfl_down_sync(..., 2) pairs Gate with Up!
          const int r_p0 = t4 << 1;
          const int r_p1 = r_p0 + 1;
          #pragma unroll
          for (int p = 0; p < P_TILES; ++p) {
            const int tok0 = (p << 4) + grp;
            const int tok8 = tok0 + 8;
            if (tok0 < M_TILE) {
              sm.gu.buf.s_red[wid][tok0][r_p0] = acc_h[4 * p + 0];
              sm.gu.buf.s_red[wid][tok0][r_p1] = acc_h[4 * p + 1];
            }
            if (tok8 < M_TILE) {
              sm.gu.buf.s_red[wid][tok8][r_p0] = acc_h[4 * p + 2];
              sm.gu.buf.s_red[wid][tok8][r_p1] = acc_h[4 * p + 3];
            }
          }
          __syncthreads();
          if (wid == 0) {
            const float s2_0 = sm.gu.s_s2[r_p0];
            const float s2_1 = sm.gu.s_s2[r_p1];
            const int r_out0 = r_cta + r_p0;
            const int r_out1 = r_cta + r_p1;
            auto emit_tok = [&](int tok) {
              const float my0 = (tok < rem_h)
                  ? (((sm.gu.buf.s_red[0][tok][r_p0] + sm.gu.buf.s_red[1][tok][r_p0]) +
                      (sm.gu.buf.s_red[2][tok][r_p0] + sm.gu.buf.s_red[3][tok][r_p0])) * s2_0)
                  : 0.0f;
              const float my1 = (tok < rem_h)
                  ? (((sm.gu.buf.s_red[0][tok][r_p1] + sm.gu.buf.s_red[1][tok][r_p1]) +
                      (sm.gu.buf.s_red[2][tok][r_p1] + sm.gu.buf.s_red[3][tok][r_p1])) * s2_1)
                  : 0.0f;
              const float up0 = __shfl_down_sync(0xFFFFFFFFu, my0, 2);
              const float up1 = __shfl_down_sync(0xFFFFFFFFu, my1, 2);
              if (t4 < 2 && tok < rem_h) {
                if (r_p0 < r_rows && r_out0 < inter) {
                  out_act_h[static_cast<size_t>(m_h0 + tok) * inter + r_out0] =
                      __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, my0, &ex, &tl) * up0, -65000.0f), 65000.0f));
                }
                if (r_p1 < r_rows && r_out1 < inter) {
                  out_act_h[static_cast<size_t>(m_h0 + tok) * inter + r_out1] =
                      __float2half_rn(fminf(fmaxf(eval_silu(is_neutr, tbl, my1, &ex, &tl) * up1, -65000.0f), 65000.0f));
                }
              }
            };
            #pragma unroll
            for (int p = 0; p < P_TILES; ++p) {
              emit_tok((p << 4) + grp);
              emit_tok((p << 4) + grp + 8);
            }
          }
        }
      };
      if constexpr (IS_MERGE) {
        flush_half(acc,  0,  32);
        flush_half(acc2, 32, M - 32);
      } else {
        flush_half(acc, m0, rem);
      }
      if (tile + eff_cap < n_gu) __syncthreads();
    }
  };
  if constexpr (NT == 4) {
    if (merge_gy2) run_tile(std::integral_constant<bool, true>{});
    else           run_tile(std::integral_constant<bool, false>{});
  } else {
    run_tile(std::integral_constant<bool, false>{});
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

static inline bool dispatch_shexp_fast_q8_1_cuda(
    const RawMatrixDesc& gate, const RawMatrixDesc& up, const RawMatrixDesc& down,
    Q8_1Mat xq, int32_t M, float* tmp_act_f32, float* out_f32,
    const float* shexp_gate_w, const float* x_f32, float* shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl, cudaStream_t stream) {
#ifdef STRATA_HIP_AMD
  if (gate.qtype == GGML_I4_H && up.qtype == GGML_I4_H && down.qtype == GGML_I4_H && x_f32 != nullptr &&
      (gate.cols & 127) == 0 && (down.cols & 127) == 0 &&
      (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0 && (down.row_bytes & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(gate.ptr) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(up.ptr) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(down.ptr) & 15) == 0) {
    const bool fused_i4_gate = (shexp_gate_w != nullptr) && (shexp_gate_s != nullptr) && ((gate.cols & 3) == 0);
    auto launch_i4 = [&](auto bm_tag, int32_t m_off, int32_t m_cnt) {
      constexpr int BM = decltype(bm_tag)::value;
      const int nblk = ((gate.rows + 7) / 8) + (fused_i4_gate ? 1 : 0);
      k_rdna35_shexp_gu_i4h_fdot2<BM><<<nblk, 256, 0, stream>>>(
          gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols,
          x_f32, m_off, m_cnt, tmp_act_f32,
          fused_i4_gate ? shexp_gate_w : nullptr, fused_i4_gate ? shexp_gate_s : nullptr,
          is_neutr, tbl, d_ex, d_tl);
      dispatch_gemm_q8_1_chunk<BM>(down, Q8_1Mat{}, tmp_act_f32, m_off, m_cnt, out_f32, down.rows, 1.0f, stream);
    };
    if (M == 1)      launch_i4(std::integral_constant<int, 1>{}, 0, 1);
    else if (M == 2) launch_i4(std::integral_constant<int, 2>{}, 0, 2);
    else if (M == 3) launch_i4(std::integral_constant<int, 3>{}, 0, 3);
    else if (M == 4) launch_i4(std::integral_constant<int, 4>{}, 0, 4);
    else if (M == 5) launch_i4(std::integral_constant<int, 5>{}, 0, 5);
    else if (M <= 8) launch_i4(std::integral_constant<int, 8>{}, 0, M);
    else {
      for (int32_t off = 0; off < M; off += 8) {
        const int32_t cnt = (M - off < 8) ? (M - off) : 8;
        launch_i4(std::integral_constant<int, 8>{}, off, cnt);
      }
    }
    return fused_i4_gate;
  }
#endif
  // [W14-E] Support NVFP4 gate+up with promoted GGML_F16 / GGML_Q8_0 (or NVFP4/BF16/F32) down (100% stream-isolated!)
  const bool nv_down_direct_ok = (down.qtype == GGML_NVFP4 || down.qtype == GGML_F16 || down.qtype == GGML_BF16 || down.qtype == GGML_F32);
  const bool nv_down_q8_ok     = (down.qtype == GGML_Q8_0 && (down.cols & 31) == 0 &&
                                  (8u * (2u * static_cast<size_t>(down.cols) +
                                         static_cast<size_t>(down.cols >> 5) * sizeof(float2))) <= 40960u);
  if (gate.qtype == GGML_NVFP4 && up.qtype == GGML_NVFP4 && (nv_down_direct_ok || nv_down_q8_ok) && x_f32 != nullptr) {
    const bool fused_nv_gate = (shexp_gate_w != nullptr) && (shexp_gate_s != nullptr) && ((gate.cols & 3) == 0);
    const bool gu_p6 = ((gate.p6_dense_active | up.p6_dense_active) != 0u);
    const bool use_cp2 =
        ((gate.rows & 3) == 0 && gate.cols <= 2560 && gate.row_bytes <= 1456 &&
         (!gu_p6 || (gate.cols & 255) == 0) &&
         gate.row_bytes == up.row_bytes && (gate.row_bytes & 15) == 0 &&
         (reinterpret_cast<uintptr_t>(gate.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(up.ptr) & 15) == 0);
    auto launch_nv = [&](auto bm_tag, int32_t m_off, int32_t m_cnt) {
      constexpr int BM = decltype(bm_tag)::value;
      auto launch_down = [&]() {
        if (nv_down_q8_ok) {
          constexpr int W_DN = 8;
          const int d_blocks = (down.rows + W_DN - 1) / W_DN;
          const size_t smem_d = static_cast<size_t>(BM) * (2u * static_cast<size_t>(down.cols) +
                                                           static_cast<size_t>(down.cols >> 5) * sizeof(float2));
          k_gemm_from_f32_q8_1_typed<GGML_Q8_0, W_DN, BM><<<d_blocks, W_DN * 32, smem_d, stream>>>(
              down.ptr, down.rows, down.cols, down.row_bytes,
              tmp_act_f32, m_off, m_cnt, out_f32, down.rows, 1.0f, 1);
        } else {
          dispatch_gemm_q8_1_chunk<BM>(down, Q8_1Mat{}, tmp_act_f32, m_off, m_cnt, out_f32, down.rows, 1.0f, stream);
        }
      };
#ifdef STRATA_HIP_AMD
      if ((gate.cols & 31) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0 &&
          (reinterpret_cast<uintptr_t>(gate.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(up.ptr) & 15) == 0) {
        const int nblk = ((gate.rows + 7) / 8) + (fused_nv_gate ? 1 : 0);
        k_rdna35_shexp_gu_nvfp4_fdot2<BM><<<nblk, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols,
            x_f32, m_off, m_cnt, tmp_act_f32,
            fused_nv_gate ? shexp_gate_w : nullptr, fused_nv_gate ? shexp_gate_s : nullptr,
            is_neutr, tbl, d_ex, d_tl);
        launch_down();
        return;
      }
#else
      if constexpr (BM <= 5) {
        // [W8-A] Tight-SMEM <BM, P6, 1168, 4> for cols <= 2048 -> 2 CTAs/SM (96 CTAs on GB10 for BM <= 3)!
        if (use_cp2 && !strata_no_w8_moe() && gate.cols <= 2048 && gate.row_bytes <= 1168) {
          const size_t dyn_smem_2k = (BM == 1) ? 0u : static_cast<size_t>(2 * 8 * 1168 + BM * 4 * 16 * 33 * 4);
          if (BM == 1 || static_cast<int32_t>(dyn_smem_2k + 256u) <= strata_cuda_max_optin_smem()) {
            const int n_tiles = gate.rows >> 2;
            const int32_t sms = strata_cuda_num_sms();
            const int max_gu = ((sms >= 80 || BM <= 3) ? (2 * sms) : sms) - (fused_nv_gate ? 1 : 0);
            const int n_gu = (n_tiles < max_gu) ? n_tiles : max_gu;
            if (gu_p6) {
              strata_launch_pdl(
                  k_shexp_gu_nvfp4_cp2<BM, true, 1168, 4>, dim3(n_gu + (fused_nv_gate ? 1 : 0)), dim3(256), dyn_smem_2k, stream,
                  gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols, n_gu,
                  x_f32, m_off, m_cnt, tmp_act_f32,
                  fused_nv_gate ? shexp_gate_w : nullptr, fused_nv_gate ? shexp_gate_s : nullptr,
                  is_neutr, tbl, d_ex, d_tl,
                  gate.p6_dense_active, gate.p6_dense_base_off, gate.uniform_s2,
                  up.p6_dense_active, up.p6_dense_base_off, up.uniform_s2);
            } else {
              strata_launch_pdl(
                  k_shexp_gu_nvfp4_cp2<BM, false, 1168, 4>, dim3(n_gu + (fused_nv_gate ? 1 : 0)), dim3(256), dyn_smem_2k, stream,
                  gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols, n_gu,
                  x_f32, m_off, m_cnt, tmp_act_f32,
                  fused_nv_gate ? shexp_gate_w : nullptr, fused_nv_gate ? shexp_gate_s : nullptr,
                  is_neutr, tbl, d_ex, d_tl,
                  uint8_t(0u), uint8_t(0u), gate.uniform_s2, uint8_t(0u), uint8_t(0u), up.uniform_s2);
            }
            launch_down();
            return;
          }
        }
        const size_t dyn_smem = (BM == 1) ? 0u : static_cast<size_t>(2 * 8 * 1456 + BM * 5 * 16 * 33 * 4);
        if (use_cp2 && (BM == 1 || static_cast<int32_t>(dyn_smem + 256u) <= strata_cuda_max_optin_smem())) {
          const int n_tiles = gate.rows >> 2;
          const int32_t sms = strata_cuda_num_sms();
          const int max_gu = ((sms >= 80) ? (2 * sms) : sms) - (fused_nv_gate ? 1 : 0);
          const int n_gu = (n_tiles < max_gu) ? n_tiles : max_gu;
          if (gu_p6) {
            strata_launch_pdl(
                k_shexp_gu_nvfp4_cp2<BM, true>, dim3(n_gu + (fused_nv_gate ? 1 : 0)), dim3(256), dyn_smem, stream,
                gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols, n_gu,
                x_f32, m_off, m_cnt, tmp_act_f32,
                fused_nv_gate ? shexp_gate_w : nullptr, fused_nv_gate ? shexp_gate_s : nullptr,
                is_neutr, tbl, d_ex, d_tl,
                gate.p6_dense_active, gate.p6_dense_base_off, gate.uniform_s2,
                up.p6_dense_active, up.p6_dense_base_off, up.uniform_s2);
          } else {
            strata_launch_pdl(
                k_shexp_gu_nvfp4_cp2<BM, false>, dim3(n_gu + (fused_nv_gate ? 1 : 0)), dim3(256), dyn_smem, stream,
                gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols, n_gu,
                x_f32, m_off, m_cnt, tmp_act_f32,
                fused_nv_gate ? shexp_gate_w : nullptr, fused_nv_gate ? shexp_gate_s : nullptr,
                is_neutr, tbl, d_ex, d_tl,
                uint8_t(0u), uint8_t(0u), gate.uniform_s2, uint8_t(0u), uint8_t(0u), up.uniform_s2);
          }
          launch_down();
          return;
        }
      }
#endif
      (void)use_cp2;
      const int nblk = ((gate.rows + 7) / 8) + (fused_nv_gate ? 1 : 0);
      k_shexp_gu_nvfp4_f32<BM><<<nblk, 256, 0, stream>>>(
          gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols,
          x_f32, m_off, m_cnt, tmp_act_f32,
          fused_nv_gate ? shexp_gate_w : nullptr, fused_nv_gate ? shexp_gate_s : nullptr,
          is_neutr, tbl, d_ex, d_tl,
          gate.p6_dense_active, gate.p6_dense_base_off, gate.uniform_s2,
          up.p6_dense_active, up.p6_dense_base_off, up.uniform_s2);
      launch_down();
    };
    if (M == 1)      launch_nv(std::integral_constant<int, 1>{}, 0, 1);
    else if (M == 2) launch_nv(std::integral_constant<int, 2>{}, 0, 2);
    else if (M == 3) launch_nv(std::integral_constant<int, 3>{}, 0, 3);
    else if (M == 4) launch_nv(std::integral_constant<int, 4>{}, 0, 4);
    else if (M == 5) launch_nv(std::integral_constant<int, 5>{}, 0, 5);
    else if (M == 8) launch_nv(std::integral_constant<int, 8>{}, 0, 8);
    else {
      for (int32_t off = 0; off < M; off += 4) {
        const int32_t cnt = (M - off < 4) ? (M - off) : 4;
        launch_nv(std::integral_constant<int, 4>{}, off, cnt);
      }
    }
    return fused_nv_gate;
  }
  const int g_blocks = (gate.rows + 7) / 8;
  constexpr int W = 8;
  const int d_blocks = (down.rows + W - 1) / W;
  const bool use_hw16_q6k = (gate.qtype == GGML_Q6_K && (gate.cols & 255) == 0);
  const bool fused_gate = use_hw16_q6k && (shexp_gate_w != nullptr) && (x_f32 != nullptr) && (shexp_gate_s != nullptr);
  const int32_t use_q8x2 = (xq.q_lo != nullptr) ? 1 : 0;
  const size_t q_mult = use_q8x2 ? 2u : 1u;
  auto launch = [&](auto bm_tag, int32_t m_off, int32_t m_cnt) {
    constexpr int BM = decltype(bm_tag)::value;
    const size_t smem_g = static_cast<size_t>(BM) * (q_mult * gate.cols + (gate.cols >> 5) * sizeof(float2));
    const size_t smem_d = static_cast<size_t>(BM) * (q_mult * down.cols + (down.cols >> 5) * sizeof(float2));
    if (use_hw16_q6k) {
      const int nblk = ((gate.rows + 3) / 4) + (fused_gate ? 1 : 0);
      k_shexp_gu_hw16_q6k<BM><<<nblk, 128, 0, stream>>>(
          gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols,
          xq, m_off, m_cnt, tmp_act_f32,
          fused_gate ? shexp_gate_w : nullptr, fused_gate ? x_f32 : nullptr, fused_gate ? shexp_gate_s : nullptr,
          is_neutr, tbl, d_ex, d_tl);
    } else {
      auto run_gu = [&](auto qt_tag) {
        constexpr int32_t QT = decltype(qt_tag)::value;
        k_shexp_gate_up_swiglu_fast<QT, BM><<<g_blocks, 512, smem_g, stream>>>(
            gate.ptr, gate.row_bytes, up.ptr, up.row_bytes, gate.rows, gate.cols,
            xq, m_off, m_cnt, tmp_act_f32, is_neutr, tbl, d_ex, d_tl);
      };
      switch (gate.qtype) {
        case GGML_Q6_K: run_gu(std::integral_constant<int32_t, GGML_Q6_K>{}); break;
        case GGML_Q8_0: run_gu(std::integral_constant<int32_t, GGML_Q8_0>{}); break;
        case GGML_Q5_0: run_gu(std::integral_constant<int32_t, GGML_Q5_0>{}); break;
        default: break;
      }
    }
    auto run_dn = [&](auto qt_tag) {
      constexpr int32_t QT = decltype(qt_tag)::value;
      k_gemm_from_f32_q8_1_typed<QT, W, BM><<<d_blocks, W * 32, smem_d, stream>>>(
          down.ptr, down.rows, down.cols, down.row_bytes,
          tmp_act_f32, m_off, m_cnt, out_f32, down.rows, 1.0f, use_q8x2);
    };
    switch (down.qtype) {
      case GGML_Q6_K: run_dn(std::integral_constant<int32_t, GGML_Q6_K>{}); break;
      case GGML_Q8_0: run_dn(std::integral_constant<int32_t, GGML_Q8_0>{}); break;
      case GGML_Q5_0: run_dn(std::integral_constant<int32_t, GGML_Q5_0>{}); break;
      default: break;
    }
  };
  const size_t smem_g8 = 8u * (q_mult * gate.cols + (gate.cols >> 5) * sizeof(float2));
  const size_t smem_d8 = 8u * (q_mult * down.cols + (down.cols >> 5) * sizeof(float2));
  if (M == 1)      launch(std::integral_constant<int, 1>{}, 0, 1);
  else if (M == 2) launch(std::integral_constant<int, 2>{}, 0, 2);
  else if (M == 3) launch(std::integral_constant<int, 3>{}, 0, 3);
  else if (M == 4) launch(std::integral_constant<int, 4>{}, 0, 4);
  else if (M == 5) launch(std::integral_constant<int, 5>{}, 0, 5);
  else if (M <= 8 && (use_hw16_q6k || smem_g8 <= 40960u) && smem_d8 <= 40960u) {
    launch(std::integral_constant<int, 8>{}, 0, M);
  } else {
    for (int32_t off = 0; off < M; off += 4) {
      const int32_t cnt = (M - off < 4) ? (M - off) : 4;
      launch(std::integral_constant<int, 4>{}, off, cnt);
    }
  }
  return fused_gate;
}

}  // namespace strata
#endif  // STRATA_GPU
