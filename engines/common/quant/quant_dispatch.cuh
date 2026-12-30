// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#include "../strata_arch_macros.h"
#include "../strata_env.h"
#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
#include "../neutr_nvfp4_precision_kernels.cuh"
#include "../strata_blackwell_tma_splitk.cuh"
#endif

#ifdef STRATA_GPU
namespace strata {

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
static inline bool strata_resserve_mext_enabled() noexcept {
  static const bool on = strata_env_bool("STRATA_RESSERVE_MEXT", false);
  return on;
}

static inline strata::blackwell_tma_splitk::SplitKDispatchPolicy strata_tma_splitk_policy() noexcept {
  static const strata::blackwell_tma_splitk::SplitKDispatchPolicy pol =
      strata::blackwell_tma_splitk::SplitKDispatchPolicy::from_env(
          strata_env_bool("STRATA_DETERMINISTIC", false));
  return pol;
}
#endif

// =============================================================================
// Host Dispatchers (Q8_1 / NVFP4 for M=1..8 decode/MTP + Blackwell NVFP4 / W4A16 BF16 / cuBLAS FP16 for M>=12!)
// =============================================================================

static inline bool qtype_supports_dp4a(int32_t qtype) {
  switch (qtype) {
    case GGML_Q8_0: case GGML_Q6_K: case GGML_IQ4_XS: case GGML_IQ4_NL:
    case GGML_IQ3_XXS: case GGML_IQ3_S: case GGML_IQ2_S: case GGML_Q5_0: case GGML_Q4_0:
    case GGML_Q2_0: case GGML_Q4_K:
      return true;
    default:
      return false;
  }
}

template <int BM>
static inline void dispatch_gemm_q8_1_chunk(
    const RawMatrixDesc& m, Q8_1Mat xq, const float* x_f32,
    int32_t m_off, int32_t m_cnt, float* y, int32_t y_stride, float scale, cudaStream_t stream) {
#ifdef STRATA_HIP_AMD
  if (m.qtype == GGML_I4_H && (m.cols & 127) == 0 && (m.row_bytes & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
    k_rdna35_gemm_i4h_fdot2<BM><<<(m.rows + 7) / 8, 256, 0, stream>>>(
        m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale);
    return;
  }
#endif
  if (m.qtype == GGML_NVFP4) {
#ifdef STRATA_HIP_AMD
    if ((m.cols & 31) == 0 && (m.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
      if (m.rows <= 256 && m.cols >= 1024 && BM <= 8) {
        k_rdna35_gemm_small_nvfp4_fdot2<BM><<<m.rows, 256, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale);
      } else {
        k_rdna35_gemm_nvfp4_fdot2<BM><<<(m.rows + 7) / 8, 256, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale);
      }
      return;
    }
#else
    if constexpr (BM <= 5) {
      const bool is_p6 = (m.p6_dense_active != 0u);
      if ((is_p6 ? ((m.cols & 255) == 0) : ((m.row_bytes & 15) == 0)) && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
        const int32_t sms = strata_cuda_num_sms();
        if (m.cols <= 768 && m.row_bytes <= 448 && (m.rows & 15) == 0 && m.rows >= 256) {
          const int n_tiles = m.rows >> 4;
          const int g = (sms >= 80) ? strata_balanced_grid(n_tiles, 3 * sms)
                                    : ((n_tiles < 2 * sms) ? n_tiles : (2 * sms));
          if (is_p6) {
            strata_launch_pdl(
                k_gemm_nvfp4_cp2_smallk<BM, true>, dim3(g), dim3(256), 0, stream,
                m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                m.uniform_s2, m.p6_dense_base_off);
          } else {
            strata_launch_pdl(
                k_gemm_nvfp4_cp2_smallk<BM, false>, dim3(g), dim3(256), 0, stream,
                m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                m.uniform_s2, uint8_t(0u));
          }
          return;
        }
        if (m.cols > 768 && m.cols <= 2048 && m.row_bytes <= 1168 && (m.rows & 7) == 0 && m.rows >= 512) {
          const size_t dyn_smem = (BM == 1) ? 0u : static_cast<size_t>(2 * 8 * 1168 + BM * 4 * 16 * 33 * 4);
          if (BM == 1 || static_cast<int32_t>(dyn_smem) <= strata_cuda_max_optin_smem()) {
            const int n_tiles = m.rows >> 3;
            const int g = (sms >= 80) ? strata_balanced_grid(n_tiles, ((BM == 1) ? 3 : 2) * sms)
                                      : ((n_tiles < 2 * sms) ? n_tiles : (2 * sms));
            if (is_p6) {
              strata_launch_pdl(
                  k_gemm_nvfp4_cp2_2560<BM, 1168, 4, true>, dim3(g), dim3(256), dyn_smem, stream,
                  m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                  m.uniform_s2, m.p6_dense_base_off);
            } else {
              strata_launch_pdl(
                  k_gemm_nvfp4_cp2_2560<BM, 1168, 4, false>, dim3(g), dim3(256), dyn_smem, stream,
                  m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                  m.uniform_s2, uint8_t(0u));
            }
            return;
          }
        }
        if (m.cols > 768 && m.cols <= 2560 && m.row_bytes <= 1456 && (m.rows & 7) == 0 && m.rows >= 512) {
          const size_t dyn_smem = (BM == 1) ? 0u : static_cast<size_t>(2 * 8 * 1456 + BM * 5 * 16 * 33 * 4);
          if (BM == 1 || static_cast<int32_t>(dyn_smem) <= strata_cuda_max_optin_smem()) {
            const int n_tiles = m.rows >> 3;
            const int g = (sms >= 80) ? strata_balanced_grid(n_tiles, ((BM == 1) ? 3 : 2) * sms)
                                      : ((n_tiles < sms) ? n_tiles : sms);
            if (is_p6) {
              strata_launch_pdl(
                  k_gemm_nvfp4_cp2_2560<BM, 1456, 5, true>, dim3(g), dim3(256), dyn_smem, stream,
                  m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                  m.uniform_s2, m.p6_dense_base_off);
            } else {
              strata_launch_pdl(
                  k_gemm_nvfp4_cp2_2560<BM, 1456, 5, false>, dim3(g), dim3(256), dyn_smem, stream,
                  m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                  m.uniform_s2, uint8_t(0u));
            }
            return;
          }
        }
        // [W8-A / M9-1A] Contiguous-range 2-stage cp.async 4K NVFP4 GEMV (ssm_out & attn_o [2048, 4096], BM=1..5) + PDL!
        if (!strata_no_w8_gdn_fuse() && m.cols > 2560 && m.cols <= 4096 && m.row_bytes <= 2320 && (m.rows & 3) == 0 && m.rows >= 512) {
          const int n_tiles = m.rows >> 2;
          const int g = (sms >= 80) ? strata_balanced_grid(n_tiles, 3 * sms)
                                    : ((n_tiles < 2 * sms) ? n_tiles : (2 * sms));
          if (is_p6) {
            strata_launch_pdl(
                k_gemm_nvfp4_cp2_4k<BM, true>, dim3(g), dim3(256), 0, stream,
                m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                m.uniform_s2, m.p6_dense_base_off);
          } else {
            strata_launch_pdl(
                k_gemm_nvfp4_cp2_4k<BM, false>, dim3(g), dim3(256), 0, stream,
                m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                m.uniform_s2, uint8_t(0u));
          }
          return;
        }
        if (m.cols > 2560 && m.cols <= 6144 && m.row_bytes <= 3472 && m.rows >= 512) {
          if constexpr (BM == 1) {
            if ((m.rows & 3) == 0) {
              const int n_tiles = m.rows >> 2;
              if (sms >= 80) {
                const int g = strata_balanced_grid(n_tiles, 3 * sms);
                if (is_p6) {
                  k_gemm_nvfp4_cp2_6k<1, true, true><<<g, 256, 0, stream>>>(
                      m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                      strata_ws_rank_slot(), m.uniform_s2, m.p6_dense_base_off);
                } else {
                  k_gemm_nvfp4_cp2_6k<1, true, false><<<g, 256, 0, stream>>>(
                      m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                      strata_ws_rank_slot(), m.uniform_s2, 0u);
                }
              } else {
                const int g = (n_tiles < sms) ? n_tiles : sms;
                if (is_p6) {
                  k_gemm_nvfp4_cp2_6k<1, false, true><<<g, 256, 0, stream>>>(
                      m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                      strata_ws_rank_slot(), m.uniform_s2, m.p6_dense_base_off);
                } else {
                  k_gemm_nvfp4_cp2_6k<1, false, false><<<g, 256, 0, stream>>>(
                      m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                      strata_ws_rank_slot(), m.uniform_s2, 0u);
                }
              }
              return;
            }
          } else {
            if ((m.rows & 7) == 0) {
              const int n_tiles = m.rows >> 3;
              const int g = (sms >= 80) ? strata_balanced_grid(n_tiles, 3 * sms)
                                        : ((n_tiles < 2 * sms) ? n_tiles : (2 * sms));
              if (is_p6) {
                k_gemm_nvfp4_cp1_8r_6k<BM, true><<<g, 256, 0, stream>>>(
                    m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                    m.uniform_s2, m.p6_dense_base_off);
              } else {
                k_gemm_nvfp4_cp1_8r_6k<BM, false><<<g, 256, 0, stream>>>(
                    m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
                    m.uniform_s2, 0u);
              }
              return;
            }
          }
        }
      }
    }
#endif
    const bool small = (m.rows <= 512 && m.cols >= 1024 && BM <= 8);
    if (small) {
      k_gemm_small_nvfp4_f32<BM><<<m.rows, 256, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
          m.p6_dense_active, m.p6_dense_base_off, m.uniform_s2);
    } else {
      constexpr int W = 8;
      constexpr int R_PER_CTA = (BM <= 5) ? 16 : 8;
      k_gemm_nvfp4_f32<W, BM><<<(m.rows + R_PER_CTA - 1) / R_PER_CTA, W * 32, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
          m.p6_dense_active, m.p6_dense_base_off, m.uniform_s2);
    }
    return;
  }
  if (!qtype_supports_dp4a(m.qtype)) {
    // [LANE-B] 100% Bit-Exact Planar-BF16 P5 fast streaming & fallback GEMV dispatch
    if (m.qtype == GGML_BF16 && m.p5_bf16_active != 0u) {
      if (m.rows <= 512 && m.rows >= 128 && (m.cols & 511) == 0 && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
        k_gemm_bf16_w64<BM, true><<<m.rows, 64, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale,
            m.p5_bf16_per_row, m.p5_bf16_base_exp);
      } else if (m.rows >= 512) {
        constexpr int W = 8;
        k_gemm_warp_bf16_p5_f32<W, BM><<<(m.rows + W - 1) / W, W * 32, 0, stream>>>(
            m.ptr, m.rows, m.cols, x_f32, m_off, m_cnt, y, y_stride, scale,
            m.p5_bf16_per_row, m.p5_bf16_base_exp);
      } else {
        k_gemm_small_bf16_p5_f32<BM><<<m.rows, 256, 0, stream>>>(
            m.ptr, m.rows, m.cols, x_f32, m_off, m_cnt, y, y_stride, scale,
            m.p5_bf16_per_row, m.p5_bf16_base_exp);
      }
      return;
    }
    if (m.qtype == GGML_BF16 && m.rows <= 512 && m.rows >= 128 &&
        (m.cols & 511) == 0 && (m.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
      k_gemm_bf16_w64<BM, false><<<m.rows, 64, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale);
      return;
    }
    auto run_fp = [&](auto tag) {
      constexpr int32_t QT = decltype(tag)::value;
      if (m.rows >= 512) {
        constexpr int W = 8;
        if constexpr (QT == GGML_F32 && W >= 8 && BM >= 5) {
          k_gemm_warp_fp32_typed_f32_regcap<W, BM><<<(m.rows + W - 1) / W, W * 32, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale);
        } else {
          k_gemm_warp_fp32_typed<QT, W, BM><<<(m.rows + W - 1) / W, W * 32, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale);
        }
      } else {
        k_gemm_small_fp32_typed<QT, BM><<<m.rows, 256, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_f32, m_off, m_cnt, y, y_stride, scale);
      }
    };
    if (m.qtype == GGML_F32) run_fp(std::integral_constant<int32_t, GGML_F32>{});
    else if (m.qtype == GGML_F16) run_fp(std::integral_constant<int32_t, GGML_F16>{});
    else if (m.qtype == GGML_BF16) run_fp(std::integral_constant<int32_t, GGML_BF16>{});
    return;
  }

  // Fast path: 16-lane half-warp Q6_K (NO SMEM copy, 1,201 GB/s, 100% bit-exact BM=1..8!)
  if (m.qtype == GGML_Q6_K && (m.cols & 255) == 0 && m.rows > 512) {
    k_gemm_q6k_hw16_q8_1<BM><<<(m.rows + 7) / 8, 128, 0, stream>>>(
        m.ptr, m.rows, m.cols, m.row_bytes, xq, m_off, m_cnt, y, y_stride, scale);
    return;
  }

  const bool small = (m.rows <= 512 && m.cols >= 1024 && BM <= 8);
  const size_t q_mult = (xq.q_lo != nullptr) ? 2u : 1u;
  const size_t smem_bytes = static_cast<size_t>(BM) * (q_mult * m.cols + (m.cols >> 5) * sizeof(float2));
  // WARPS=8 + SMEM is proven 10.6 us vs 16.7 us for Q8_0 ssm_out!
  const bool use_smem = (!small) && (smem_bytes <= 40960u);

  auto run = [&](auto tag) {
    constexpr int32_t QT = decltype(tag)::value;
    if (small) {
      k_gemm_small_q8_1_typed<QT, BM><<<m.rows, 256, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, xq, m_off, m_cnt, y, y_stride, scale);
    } else if (use_smem) {
      constexpr int W = 8;
      k_gemm_q8_1_typed<QT, W, BM, true><<<(m.rows + W - 1) / W, W * 32, smem_bytes, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, xq, m_off, m_cnt, y, y_stride, scale);
    } else {
      constexpr int W = 4;
      k_gemm_q8_1_typed<QT, W, BM, false><<<(m.rows + W - 1) / W, W * 32, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, xq, m_off, m_cnt, y, y_stride, scale);
    }
  };
  switch (m.qtype) {
    case GGML_Q8_0:    run(std::integral_constant<int32_t, GGML_Q8_0>{}); break;
    case GGML_Q6_K:    run(std::integral_constant<int32_t, GGML_Q6_K>{}); break;
    case GGML_IQ4_XS:  run(std::integral_constant<int32_t, GGML_IQ4_XS>{}); break;
    case GGML_IQ4_NL:  run(std::integral_constant<int32_t, GGML_IQ4_NL>{}); break;
    case GGML_IQ3_XXS: run(std::integral_constant<int32_t, GGML_IQ3_XXS>{}); break;
    case GGML_IQ3_S:   run(std::integral_constant<int32_t, GGML_IQ3_S>{}); break;
    case GGML_IQ2_S:   run(std::integral_constant<int32_t, GGML_IQ2_S>{}); break;
    case GGML_Q5_0:    run(std::integral_constant<int32_t, GGML_Q5_0>{}); break;
    case GGML_Q4_0:    run(std::integral_constant<int32_t, GGML_Q4_0>{}); break;
    case GGML_Q2_0:    run(std::integral_constant<int32_t, GGML_Q2_0>{}); break;
    case GGML_Q4_K:    run(std::integral_constant<int32_t, GGML_Q4_K>{}); break;
    default: break;
  }
}

// =============================================================================
// Wave V13.5: Native Blackwell cublasLt NVFP4 Dense Prefill (CUDA_R_4F_E2M1 + VEC16_UE4M3)
//   - 0 B extra VRAM: repacks planar GGML_NVFP4 weights on-the-fly into d_fp16_w (72 MiB)
//     and swizzles activation block-16 scales into d_fp16_x (160 MiB) using Blackwell 128x4 layout.
//   - 0-bit exact parity (cos=1.00000000, max_err=0.0) when weight & activation s2 are uniform!
//   - Autotunes cublasLt heuristic algos ONCE per (N, M, K, out_dt) shape into host cache (~0.5us hit).
// =============================================================================
static inline int32_t strata_lt_min_m() {
  static const int32_t v = []() {
    if (const char* ev = getenv("STRATA_LT_MIN_M"); ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x >= 16 && x <= 4096) return x;
    }
    return 256;
  }();
  return v;
}

#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
__global__ __launch_bounds__(256)
void k_repack_nvfp4_w_for_lt(
    const uint8_t* __restrict__ w_raw, int32_t row_bytes,
    uint8_t* __restrict__ w_lt, uint8_t* __restrict__ s_lt, int32_t N, int32_t K) {
  const int k_sf = K >> 4;
  const int k_sf_tiles4 = k_sf >> 2;
  const int q_bytes = K >> 1;
  const int N_pad = ((N + 127) >> 7) << 7;
  const size_t total = static_cast<size_t>(N_pad) * static_cast<size_t>(k_sf);
  const bool pow2 = (k_sf > 0) && ((k_sf & (k_sf - 1)) == 0);
  const int k_sf_shift = pow2 ? (__ffs(k_sf) - 1) : 0;
  const uint32_t k_sf_mask = static_cast<uint32_t>(k_sf - 1);
  const bool fits_u32 = (total <= 0xFFFFFFFFULL);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    int r, c;
    if (pow2) {
      r = static_cast<int>(idx >> k_sf_shift);
      c = static_cast<int>(static_cast<uint32_t>(idx) & k_sf_mask);
    } else if (fits_u32) {
      const uint32_t i32 = static_cast<uint32_t>(idx);
      const uint32_t d32 = static_cast<uint32_t>(k_sf);
      const uint32_t q32 = i32 / d32;
      r = static_cast<int>(q32);
      c = static_cast<int>(i32 - q32 * d32);
    } else {
      r = static_cast<int>(idx / k_sf);
      c = static_cast<int>(idx % k_sf);
    }
    uint8_t sc = 0u;
    if (r < N) {
      const uint8_t* row = w_raw + static_cast<size_t>(r) * row_bytes;
      const uint64_t q8 = __ldg(reinterpret_cast<const uint64_t*>(row) + c);
      sc = __ldg(row + q_bytes + c);
      *reinterpret_cast<uint64_t*>(w_lt + static_cast<size_t>(r) * q_bytes + (static_cast<size_t>(c) << 3)) = q8;
    }
    const int tile_r = r >> 7, tile_c = c >> 2, r_in = r & 127, sub_r = r_in & 31, grp_r = r_in >> 5, c_in = c & 3;
    const size_t soff = (static_cast<size_t>(tile_r) * k_sf_tiles4 + tile_c) * 512u + sub_r * 16 + grp_r * 4 + c_in;
    s_lt[soff] = sc;
  }
}

__global__ __launch_bounds__(256)
void k_swizzle_nvfp4_p6_sf_for_lt(
    const uint8_t* __restrict__ w_p6_s6, uint8_t p6_bo,
    uint8_t* __restrict__ s_lt, int32_t N, int32_t K) {
  const int k_sf = K >> 4;
  const int k_sf_tiles4 = k_sf >> 2;
  const int s6_rb = nvfp4_p6_s6_row_bytes(K);
  const int N_pad = ((N + 127) >> 7) << 7;
  // Fast 16-scale (12B -> 4x uint32_t) path: zero 64-bit div/mod, 16x fewer unpacks, 4x fewer stores, identical layout.
  if ((K & 255) == 0 && K > 0 &&
      (reinterpret_cast<uintptr_t>(w_p6_s6) & 3u) == 0u &&
      (reinterpret_cast<uintptr_t>(s_lt) & 3u) == 0u) {
    const int k_sf_c4 = K >> 8;
    const size_t total_c4 = static_cast<size_t>(N_pad) * static_cast<size_t>(k_sf_c4);
    const bool pow2 = (k_sf_c4 & (k_sf_c4 - 1)) == 0;
    const int c4_shift = pow2 ? (__ffs(k_sf_c4) - 1) : 0;
    const uint32_t c4_mask = static_cast<uint32_t>(k_sf_c4 - 1);
    const uint32_t bo4 = static_cast<uint32_t>(p6_bo) * 0x01010101u;
    uint32_t* const s_lt_u32 = reinterpret_cast<uint32_t*>(s_lt);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_c4; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const int r_in = static_cast<int>(static_cast<uint32_t>(idx) & 127u);
      const uint32_t tc_idx = static_cast<uint32_t>(idx >> 7);
      uint32_t tile_r, tile_c4;
      if (pow2) {
        tile_r  = tc_idx >> c4_shift;
        tile_c4 = tc_idx & c4_mask;
      } else {
        const uint32_t d32 = static_cast<uint32_t>(k_sf_c4);
        tile_r  = tc_idx / d32;
        tile_c4 = tc_idx - tile_r * d32;
      }
      const int r = (static_cast<int>(tile_r) << 7) | r_in;
      uint4 sv = make_uint4(0u, 0u, 0u, 0u);
      if (r < N) {
        const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(
            w_p6_s6 + static_cast<size_t>(r) * s6_rb + static_cast<size_t>(tile_c4) * 12u);
        sv = nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
      }
      const int sub_r = r_in & 31, grp_r = r_in >> 5;
      const size_t base_u32 =
          (static_cast<size_t>(tile_r) * static_cast<size_t>(k_sf_tiles4) + (static_cast<size_t>(tile_c4) << 2)) * 128u +
          static_cast<size_t>(sub_r * 4 + grp_r);
      s_lt_u32[base_u32]       = sv.x;
      s_lt_u32[base_u32 + 128] = sv.y;
      s_lt_u32[base_u32 + 256] = sv.z;
      s_lt_u32[base_u32 + 384] = sv.w;
    }
    return;
  }
  const size_t total = static_cast<size_t>(N_pad) * static_cast<size_t>(k_sf);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / k_sf);
    const int c = static_cast<int>(idx % k_sf);
    uint8_t sc = 0u;
    if (r < N) {
      const uint32_t* s6_row = reinterpret_cast<const uint32_t*>(w_p6_s6 + static_cast<size_t>(r) * s6_rb);
      sc = nvfp4_p6_get_u8_ldg(s6_row, c, p6_bo);
    }
    const int tile_r = r >> 7, tile_c = c >> 2, r_in = r & 127, sub_r = r_in & 31, grp_r = r_in >> 5, c_in = c & 3;
    const size_t soff = (static_cast<size_t>(tile_r) * k_sf_tiles4 + tile_c) * 512u + sub_r * 16 + grp_r * 4 + c_in;
    s_lt[soff] = sc;
  }
}

__global__ __launch_bounds__(256)
void k_swizzle_nvfp4_x_sf_for_lt(
    const uint8_t* __restrict__ x_sf, uint8_t* __restrict__ s_lt, int32_t M, int32_t K) {
  const int k_sf = K >> 4;
  const int k_sf_tiles4 = k_sf >> 2;
  const int M_pad = ((M + 127) >> 7) << 7;
  const size_t total = static_cast<size_t>(M_pad) * static_cast<size_t>(k_sf);
  const bool pow2 = (k_sf > 0) && ((k_sf & (k_sf - 1)) == 0);
  const int k_sf_shift = pow2 ? (__ffs(k_sf) - 1) : 0;
  const uint32_t k_sf_mask = static_cast<uint32_t>(k_sf - 1);
  const bool fits_u32 = (total <= 0xFFFFFFFFULL);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    int r, c;
    if (pow2) {
      r = static_cast<int>(idx >> k_sf_shift);
      c = static_cast<int>(static_cast<uint32_t>(idx) & k_sf_mask);
    } else if (fits_u32) {
      const uint32_t i32 = static_cast<uint32_t>(idx);
      const uint32_t d32 = static_cast<uint32_t>(k_sf);
      const uint32_t q32 = i32 / d32;
      r = static_cast<int>(q32);
      c = static_cast<int>(i32 - q32 * d32);
    } else {
      r = static_cast<int>(idx / k_sf);
      c = static_cast<int>(idx % k_sf);
    }
    const uint8_t sc = (r < M) ? __ldg(x_sf + static_cast<size_t>(r) * k_sf + c) : 0u;
    const int tile_r = r >> 7, tile_c = c >> 2, r_in = r & 127, sub_r = r_in & 31, grp_r = r_in >> 5, c_in = c & 3;
    const size_t soff = (static_cast<size_t>(tile_r) * k_sf_tiles4 + tile_c) * 512u + sub_r * 16 + grp_r * 4 + c_in;
    s_lt[soff] = sc;
  }
}

// Fused BF16 SwiGLU -> Direct NVFP4 (full FP32 exponent range -> 0 overflow, 16-elem block/thread, 1-pass uint64_t stores!)
__global__ __launch_bounds__(256)
void k_swiglu_bf16_to_nvfp4(
    const __nv_bfloat16* __restrict__ g_bf, const __nv_bfloat16* __restrict__ u_bf,
    NVFP4Mat act_nv, int32_t inter, int32_t M, float direct_nv_s2,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int nb16 = inter >> 4;
  const size_t total = static_cast<size_t>(M) * nb16;
  const float inv_s2 = 1.0f / direct_nv_s2;
  float ex = 0.0f, tl = 0.0f;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = idx / nb16;
    const int b16  = static_cast<int>(idx % nb16);
    const uint4* gp = reinterpret_cast<const uint4*>(g_bf + m * inter) + (b16 << 1);
    const uint4* up = reinterpret_cast<const uint4*>(u_bf + m * inter) + (b16 << 1);
    const uint4 g0 = __ldg(gp + 0), g1 = __ldg(gp + 1);
    const uint4 u0 = __ldg(up + 0), u1 = __ldg(up + 1);
    float v[16];
    auto do2 = [&](uint32_t gu, uint32_t uu, float& o0, float& o1) {
      const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
      const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu));
      o0 = eval_silu(is_neutr, tbl, gf.x, &ex, &tl) * uf.x;
      o1 = eval_silu(is_neutr, tbl, gf.y, &ex, &tl) * uf.y;
    };
    do2(g0.x, u0.x, v[0], v[1]);   do2(g0.y, u0.y, v[2], v[3]);
    do2(g0.z, u0.z, v[4], v[5]);   do2(g0.w, u0.w, v[6], v[7]);
    do2(g1.x, u1.x, v[8], v[9]);   do2(g1.y, u1.y, v[10], v[11]);
    do2(g1.z, u1.z, v[12], v[13]); do2(g1.w, u1.w, v[14], v[15]);
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
    const float sc_q = fp8_e4m3_to_fp32(sc8);
    const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const uint32_t lo =
        static_cast<uint32_t>(float2_to_fp4x2_dev(v[0] * ib, v[1] * ib)) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(v[2] * ib, v[3] * ib)) << 8) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(v[4] * ib, v[5] * ib)) << 16) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(v[6] * ib, v[7] * ib)) << 24);
    const uint32_t hi =
        static_cast<uint32_t>(float2_to_fp4x2_dev(v[8] * ib, v[9] * ib)) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(v[10] * ib, v[11] * ib)) << 8) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(v[12] * ib, v[13] * ib)) << 16) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(v[14] * ib, v[15] * ib)) << 24);
    reinterpret_cast<uint64_t*>(act_nv.q + m * (inter >> 1))[b16] =
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    act_nv.sc[m * nb16 + b16] = sc8;
    if (b16 == 0) act_nv.s2[m] = direct_nv_s2;
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Wave V13.5: Zero-sync tensor-wide FP16 absmax -> device-side {s2, alpha, beta} for CUBLASLT_POINTER_MODE_DEVICE
__global__ __launch_bounds__(256)
void k_reduce_absmax_f16_for_lt(const __half* __restrict__ src, size_t n_elems, uint32_t* __restrict__ d_amax_u32) {
  const size_t n8 = n_elems >> 3;
  const uint4* p8 = reinterpret_cast<const uint4*>(src);
  float am = 0.0f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n8; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint4 u = __ldg(p8 + i);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
  if ((threadIdx.x & 31) == 0 && am > 0.0f) {
    atomicMax(d_amax_u32, __float_as_uint(am));
  }
}

__global__ void k_finalize_s2_alpha_for_lt(float* __restrict__ d_dev_ab, float w_s2, float scale) {
  const float amax = __uint_as_float(*reinterpret_cast<const uint32_t*>(d_dev_ab + 3));
  const float s2 = (amax > 0.0f) ? (amax * (1.0f / (6.0f * 448.0f))) : 1e-6f;
  d_dev_ab[0] = s2;
  d_dev_ab[1] = scale * w_s2 * s2;
  d_dev_ab[2] = 0.0f;
}
#endif

static inline bool dispatch_gemm_nvfp4_lt_cuda(
    cublasLtHandle_t lt, void* d_lt_ws, size_t lt_ws_bytes,
    const RawMatrixDesc& m, NVFP4Mat x_nv, float x_uniform_s2, int32_t M,
    void* y_out, cudaDataType_t out_dt, float scale,
    __half* d_fp16_w, __half* d_fp16_x, cudaStream_t stream,
    bool skip_x_swizzle = false,
    const float* d_alpha_dev = nullptr, const float* d_beta_dev = nullptr) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  const bool dev_pm = (d_alpha_dev != nullptr && d_beta_dev != nullptr);
  if (!lt || !d_lt_ws || !d_fp16_w || !d_fp16_x || !x_nv.q || !x_nv.sc || !y_out) return false;
  if (m.qtype != GGML_NVFP4 || m.uniform_s2 <= 0.0f || (!dev_pm && x_uniform_s2 <= 0.0f)) return false;
  if (M < strata_lt_min_m() || (M & 15) != 0 || m.rows < 256 || (m.rows & 15) != 0 || (m.cols & 63) != 0) return false;
  const bool is_p6_chk = (m.p6_dense_active != 0u);
  const bool p6_rb_ok  = is_p6_chk && !strata_no_fp4_prefill() && ((m.cols & 255) == 0);
  if ((!p6_rb_ok && (m.row_bytes & 15) != 0) || (reinterpret_cast<uintptr_t>(m.ptr) & 15) != 0) return false;
  if (out_dt != CUDA_R_16F && out_dt != CUDA_R_32F && out_dt != CUDA_R_16BF) return false;

  const int32_t N = m.rows, K = m.cols;
  const int32_t N_pad = ((N + 127) >> 7) << 7;
  const int32_t M_pad = ((M + 127) >> 7) << 7;
  const int32_t k_sf  = K >> 4;
  const bool is_p6    = (m.p6_dense_active != 0u);
  if (is_p6 && (K & 255) != 0) return false;
  const size_t w_lt_bytes = is_p6 ? 0u : ((static_cast<size_t>(N) * (K >> 1) + 255u) & ~size_t(255u));
  const size_t w_sf_bytes = (static_cast<size_t>(N_pad) * k_sf + 255u) & ~size_t(255u);
  if (w_lt_bytes + w_sf_bytes > kMaxFp16WeightElems * sizeof(__half)) return false;

  const uint8_t* d_w_lt = is_p6 ? m.ptr : reinterpret_cast<const uint8_t*>(d_fp16_w);
  uint8_t* d_wsf_lt     = reinterpret_cast<uint8_t*>(d_fp16_w) + w_lt_bytes;
  uint8_t* d_xsf_lt     = reinterpret_cast<uint8_t*>(d_fp16_x);

  if (is_p6) {
    // Planar-P6 Q_plane [N, K/2] is ALREADY contiguous 16B-aligned CUDA_R_4F_E2M1 -> ZERO weight copy!
    const size_t total_c4 = static_cast<size_t>(N_pad) * static_cast<size_t>(K >> 8);
    const int g_w_p6 = std::min<int>(384, std::max<int>(1, static_cast<int>((total_c4 + 255u) / 256u)));
    k_swizzle_nvfp4_p6_sf_for_lt<<<g_w_p6, 256, 0, stream>>>(
        m.ptr + static_cast<size_t>(N) * static_cast<size_t>(K >> 1), m.p6_dense_base_off, d_wsf_lt, N, K);
  } else {
    const int g_w = std::min<int>(384, std::max<int>(48, static_cast<int>((static_cast<size_t>(N_pad) * k_sf + 255u) / 256u)));
    k_repack_nvfp4_w_for_lt<<<g_w, 256, 0, stream>>>(m.ptr, m.row_bytes, reinterpret_cast<uint8_t*>(d_fp16_w), d_wsf_lt, N, K);
  }
  if (!skip_x_swizzle) {
    const int g_x = std::min<int>(384, std::max<int>(48, static_cast<int>((static_cast<size_t>(M_pad) * k_sf + 255u) / 256u)));
    k_swizzle_nvfp4_x_sf_for_lt<<<g_x, 256, 0, stream>>>(x_nv.sc, d_xsf_lt, M, K);
  }

  // Thread-local cached cublasLt descriptors/layouts/algo + last scale pointers (zero lock, zero teardown crash,
  // 0 Create/SetAttribute/Destroy per cache hit when scale pointers match!).
  struct Nvfp4LtCacheEntry {
    cublasLtHandle_t lt = nullptr;
    int32_t N = 0, M = 0, K = 0, out_dt = 0;
    bool dev_pm = false;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    const void* last_a_sc = nullptr;
    const void* last_b_sc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
  };
  constexpr int kLtCacheSlots = 64;
  thread_local Nvfp4LtCacheEntry s_cache[kLtCacheSlots];
  thread_local int s_next_slot = 0;

  const float h_alpha = scale * m.uniform_s2 * x_uniform_s2;
  const float h_beta  = 0.0f;
  const void* p_alpha = dev_pm ? static_cast<const void*>(d_alpha_dev) : static_cast<const void*>(&h_alpha);
  const void* p_beta  = dev_pm ? static_cast<const void*>(d_beta_dev)  : static_cast<const void*>(&h_beta);

  auto destroy_entry = [](Nvfp4LtCacheEntry& e) {
    if (e.layC) cublasLtMatrixLayoutDestroy(e.layC);
    if (e.layB) cublasLtMatrixLayoutDestroy(e.layB);
    if (e.layA) cublasLtMatrixLayoutDestroy(e.layA);
    if (e.desc) cublasLtMatmulDescDestroy(e.desc);
    e = Nvfp4LtCacheEntry{};
  };

  for (int i = 0; i < kLtCacheSlots; ++i) {
    Nvfp4LtCacheEntry& e = s_cache[i];
    if (e.valid && e.lt == lt && e.N == N && e.M == M &&
        e.K == K && e.out_dt == static_cast<int32_t>(out_dt) &&
        e.dev_pm == dev_pm) {
      if (e.last_a_sc != d_wsf_lt) {
        if (cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_wsf_lt, sizeof(d_wsf_lt)) != CUBLAS_STATUS_SUCCESS) {
          destroy_entry(e);
          return false;
        }
        e.last_a_sc = d_wsf_lt;
      }
      if (e.last_b_sc != d_xsf_lt) {
        if (cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_xsf_lt, sizeof(d_xsf_lt)) != CUBLAS_STATUS_SUCCESS) {
          destroy_entry(e);
          return false;
        }
        e.last_b_sc = d_xsf_lt;
      }
      if (cublasLtMatmul(lt, e.desc, p_alpha, d_w_lt, e.layA, x_nv.q, e.layB, p_beta,
                         y_out, e.layC, y_out, e.layC, &e.algo, d_lt_ws, lt_ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
        destroy_entry(e);
        return false;
      }
      return true;
    }
  }

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool ok = false;
  do {
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (dev_pm) {
      const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
      if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)) != CUBLAS_STATUS_SUCCESS) break;
    }
    const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode));
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_wsf_lt, sizeof(d_wsf_lt)) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_xsf_lt, sizeof(d_xsf_lt)) != CUBLAS_STATUS_SUCCESS) break;

    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, K, N, K) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, K, M, K) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layC, out_dt, N, M, N) != CUBLAS_STATUS_SUCCESS) break;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
    cublasLtMatmulHeuristicResult_t heurs[8]{};
    int n_ret = 0;
    const cublasStatus_t st_h = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 8, heurs, &n_ret);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st_h != CUBLAS_STATUS_SUCCESS || n_ret <= 0) break;
    int best_i = 0;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (n_ret > 1 && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
        float best_ms = 1e9f;
        for (int i = 0; i < n_ret; ++i) {
          if (cublasLtMatmul(lt, desc, p_alpha, d_w_lt, layA, x_nv.q, layB, p_beta,
                             y_out, layC, y_out, layC, &heurs[i].algo, d_lt_ws, lt_ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
            continue;
          }
          cudaEventRecord(ev0, stream);
          cublasLtMatmul(lt, desc, p_alpha, d_w_lt, layA, x_nv.q, layB, p_beta,
                         y_out, layC, y_out, layC, &heurs[i].algo, d_lt_ws, lt_ws_bytes, stream);
          cublasLtMatmul(lt, desc, p_alpha, d_w_lt, layA, x_nv.q, layB, p_beta,
                         y_out, layC, y_out, layC, &heurs[i].algo, d_lt_ws, lt_ws_bytes, stream);
          cudaEventRecord(ev1, stream);
          cudaEventSynchronize(ev1);
          float ms = 1e9f;
          if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
            best_ms = ms;
            best_i = i;
          }
        }
      }
      if (ev0) cudaEventDestroy(ev0);
      if (ev1) cudaEventDestroy(ev1);
    }
    algo = heurs[best_i].algo;
    if (cublasLtMatmul(lt, desc, p_alpha, d_w_lt, layA, x_nv.q, layB, p_beta,
                       y_out, layC, y_out, layC, &algo, d_lt_ws, lt_ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
      break;
    }
    ok = true;
  } while (false);
  if (ok) {
    Nvfp4LtCacheEntry& slot = s_cache[s_next_slot];
    if (slot.valid) destroy_entry(slot);
    slot = Nvfp4LtCacheEntry{
        lt, N, M, K, static_cast<int32_t>(out_dt), dev_pm,
        desc, layA, layB, layC, d_wsf_lt, d_xsf_lt, algo, true};
    s_next_slot = (s_next_slot + 1) & (kLtCacheSlots - 1);
    return true;
  }
  if (layC) cublasLtMatrixLayoutDestroy(layC);
  if (layB) cublasLtMatrixLayoutDestroy(layB);
  if (layA) cublasLtMatrixLayoutDestroy(layA);
  if (desc) cublasLtMatmulDescDestroy(desc);
  return false;
#else
  (void)lt; (void)d_lt_ws; (void)lt_ws_bytes; (void)m; (void)x_nv; (void)x_uniform_s2;
  (void)M; (void)y_out; (void)out_dt; (void)scale; (void)d_fp16_w; (void)d_fp16_x;
  (void)stream; (void)skip_x_swizzle; (void)d_alpha_dev; (void)d_beta_dev;
  return false;
#endif
}

static inline bool dispatch_gemm_nvfp4_f16_out_cuda(
    const RawMatrixDesc& m, NVFP4Mat x_nv, int32_t M, __half* y_f16, float scale, cudaStream_t stream) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  const bool is_p6 = (m.p6_dense_active != 0u);
  if (m.qtype == GGML_NVFP4 && M >= 64 && x_nv.q != nullptr && y_f16 != nullptr &&
      (is_p6 ? ((m.cols & 255) == 0) : ((m.cols & 63) == 0 && (m.row_bytes & 15) == 0)) &&
      (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
    const int gx = (m.rows + 127) / 128;
    auto run_f16 = [&](auto p6_tag) {
      constexpr bool P6 = decltype(p6_tag)::value;
      if (M >= 256 && (m.cols & 255) == 0 && (m.rows & 7) == 0) {
        k_gemm_nvfp4_128x128<false, true, P6><<<dim3(gx, (M + 127) / 128), 256, 0, stream>>>(
            m.ptr, m.rows, m.row_bytes, nullptr, y_f16,
            nullptr, 0, 0, nullptr, nullptr,
            m.cols, x_nv, M, scale,
            m.p6_dense_active, m.p6_dense_base_off, m.uniform_s2, 0u, 0u, 0.0f);
      } else if (m.rows >= 12288 && M >= 512) {
        k_gemm_nvfp4_mma<true, true, P6><<<dim3(gx, (M + 63) / 64), 256, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_nv, M, nullptr, scale, y_f16, m.uniform_s2, m.p6_dense_base_off);
      } else {
        k_gemm_nvfp4_mma<true, false, P6><<<dim3(gx, (M + 63) / 64), 256, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_nv, M, nullptr, scale, y_f16, m.uniform_s2, m.p6_dense_base_off);
      }
    };
    if (is_p6) run_f16(std::integral_constant<bool, true>{});
    else       run_f16(std::integral_constant<bool, false>{});
    return true;
  }
#else
  (void)m; (void)x_nv; (void)M; (void)y_f16; (void)scale; (void)stream;
#endif
  return false;
}


static inline bool dispatch_dual_gemm_nvfp4_f16_out_cuda(
    const RawMatrixDesc& m0, __half* y0_f16,
    const RawMatrixDesc& m1, __half* y1_f16,
    NVFP4Mat x_nv, int32_t M, float scale, cudaStream_t stream) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  const bool is_p6 = ((m0.p6_dense_active | m1.p6_dense_active) != 0u);
  const bool m0_rb_ok = ((m0.p6_dense_active != 0u) && !strata_no_fp4_prefill()) ? ((m0.cols & 255) == 0) : ((m0.row_bytes & 15) == 0);
  const bool m1_rb_ok = ((m1.p6_dense_active != 0u) && !strata_no_fp4_prefill()) ? ((m1.cols & 255) == 0) : ((m1.row_bytes & 15) == 0);
  if (m0.qtype == GGML_NVFP4 && m1.qtype == GGML_NVFP4 && m0.cols == m1.cols && M >= 64 &&
      x_nv.q != nullptr && y0_f16 != nullptr && y1_f16 != nullptr &&
      (is_p6 ? ((m0.cols & 255) == 0) : ((m0.cols & 63) == 0)) &&
      m0_rb_ok && m1_rb_ok &&
      (reinterpret_cast<uintptr_t>(m0.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(m1.ptr) & 15) == 0) {
    const int gx = ((m0.rows + 127) / 128) + ((m1.rows + 127) / 128);
    auto run_dual_f16 = [&](auto p6_tag) {
      constexpr bool P6 = decltype(p6_tag)::value;
      if (M >= 256 && (m0.cols & 255) == 0 && (m0.rows & 7) == 0 && (m1.rows & 7) == 0) {
        k_gemm_nvfp4_128x128<true, true, P6><<<dim3(gx, (M + 127) / 128), 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, nullptr, y0_f16,
            m1.ptr, m1.rows, m1.row_bytes, nullptr, y1_f16,
            m0.cols, x_nv, M, scale,
            m0.p6_dense_active, m0.p6_dense_base_off, m0.uniform_s2,
            m1.p6_dense_active, m1.p6_dense_base_off, m1.uniform_s2);
      } else {
        k_gemm_dual_nvfp4_f16_mma<P6><<<dim3(gx, (M + 63) / 64), 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0_f16,
            m1.ptr, m1.rows, m1.row_bytes, y1_f16,
            m0.cols, x_nv, M, scale,
            m0.p6_dense_active, m0.p6_dense_base_off, m0.uniform_s2,
            m1.p6_dense_active, m1.p6_dense_base_off, m1.uniform_s2);
      }
    };
    if (is_p6) run_dual_f16(std::integral_constant<bool, true>{});
    else       run_dual_f16(std::integral_constant<bool, false>{});
    return true;
  }
#else
  (void)m0; (void)y0_f16; (void)m1; (void)y1_f16; (void)x_nv; (void)M; (void)scale; (void)stream;
#endif
  return false;
}

static inline bool dispatch_shexp_gu_swiglu_nvfp4_f16_cuda(
    const RawMatrixDesc& gate, const RawMatrixDesc& up,
    NVFP4Mat x_nv, int32_t M, __half* act_f16,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl, cudaStream_t stream,
    NVFP4Mat act_nv = NVFP4Mat{}) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  const bool is_p6 = ((gate.p6_dense_active | up.p6_dense_active) != 0u);
  const bool g_rb_ok = ((gate.p6_dense_active != 0u) && !strata_no_fp4_prefill()) ? ((gate.cols & 255) == 0) : ((gate.row_bytes & 15) == 0);
  const bool u_rb_ok = ((up.p6_dense_active != 0u)   && !strata_no_fp4_prefill()) ? ((up.cols & 255) == 0)   : ((up.row_bytes & 15) == 0);
  if (gate.qtype == GGML_NVFP4 && up.qtype == GGML_NVFP4 &&
      gate.rows == up.rows && gate.cols == up.cols && M >= 64 &&
      x_nv.q != nullptr && (act_f16 != nullptr || act_nv.q != nullptr) &&
      (is_p6 ? ((gate.cols & 255) == 0) : ((gate.cols & 63) == 0)) && (gate.rows & 7) == 0 &&
      g_rb_ok && u_rb_ok &&
      (reinterpret_cast<uintptr_t>(gate.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(up.ptr) & 15) == 0) {
    dim3 g((gate.rows + 63) / 64, (M + 63) / 64);
    auto run_sh = [&](auto p6_tag) -> bool {
      constexpr bool P6 = decltype(p6_tag)::value;
      if (act_nv.q != nullptr && (gate.rows & 63) == 0) {
        k_shexp_gu_swiglu_nvfp4_f16_mma<true, P6><<<g, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, up.ptr, up.row_bytes,
            gate.rows, gate.cols, x_nv, M, nullptr, is_neutr, tbl, d_ex, d_tl,
            act_nv, strata_v125_moe_nv_s2(),
            gate.p6_dense_active, gate.p6_dense_base_off, gate.uniform_s2,
            up.p6_dense_active, up.p6_dense_base_off, up.uniform_s2);
        return true;
      } else if (act_f16 != nullptr) {
        k_shexp_gu_swiglu_nvfp4_f16_mma<false, P6><<<g, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, up.ptr, up.row_bytes,
            gate.rows, gate.cols, x_nv, M, act_f16, is_neutr, tbl, d_ex, d_tl,
            NVFP4Mat{}, 0.125f,
            gate.p6_dense_active, gate.p6_dense_base_off, gate.uniform_s2,
            up.p6_dense_active, up.p6_dense_base_off, up.uniform_s2);
        return true;
      }
      return false;
    };
    return is_p6 ? run_sh(std::integral_constant<bool, true>{})
                 : run_sh(std::integral_constant<bool, false>{});
  }
#else
  (void)gate; (void)up; (void)x_nv; (void)M; (void)act_f16; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl; (void)stream; (void)act_nv;
#endif
  return false;
}

static inline void w3_mat_ptrs(
    const RawMatrixDesc& m,
    const uint32_t*& planes, const uint8_t*& scales, const float*& row_scale,
    int32_t& P, uint32_t& lut_lo, uint32_t& lut_hi) {
  if (m.qtype == GGML_W2) {
    P = 2; lut_lo = kW2LutLo; lut_hi = kW2LutHi;
  } else if (m.qtype == GGML_W3_MTP) {
    P = 3; lut_lo = kW3LutLoMtp; lut_hi = kW3LutHiMtp;
  } else {
    P = 3; lut_lo = kW3LutLoMain; lut_hi = kW3LutHiMain;
  }
  const size_t N = static_cast<size_t>(m.rows);
  const size_t K = static_cast<size_t>(m.cols);
  const size_t planes_bytes = (N * K * static_cast<size_t>(P)) >> 3;
  const size_t scales_bytes = (N * K) >> 5;
  planes    = reinterpret_cast<const uint32_t*>(m.ptr);
  scales    = m.ptr + planes_bytes;
  row_scale = reinterpret_cast<const float*>(m.ptr + planes_bytes + scales_bytes);
}

// Wave V15: Portable Exact Official-NVFP4 Top-16 Rescore for W2 Draft Shortlist (~4 us, CUDA + HIP!)
// Grid: dim3(K_top, M), Block: 128 (4 warps)
__global__ __launch_bounds__(128)
void k_mtp_top16_rescore_nvfp4(
    const uint8_t* __restrict__ w_nv, int32_t rb,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ x_f32,
    float*         __restrict__ out_logits,
    int32_t M, int32_t V, int32_t K, int32_t K_top,
    uint8_t p6_active = 0u, uint8_t p6_bo = 0u, float p6_s2 = 0.0f) {
  const int top_i = static_cast<int>(blockIdx.x);
  const int m     = static_cast<int>(blockIdx.y);
  if (top_i >= K_top || m >= M) return;
  const int tid = threadIdx.x;
  const int row_id = top_ids[m * K_top + top_i];
  if (row_id < 0 || row_id >= V) {
    if (tid == 0) out_logits[m * K_top + top_i] = -1e30f;
    return;
  }
  const int q_rb  = K >> 1;
  const int s6_rb = nvfp4_p6_s6_row_bytes(K);
  const uint8_t* rp = p6_active
      ? (w_nv + static_cast<size_t>(row_id) * q_rb)
      : (w_nv + static_cast<size_t>(row_id) * rb);
  const uint8_t* sc_ptr = p6_active ? nullptr : (rp + nvfp4_scale_off(K));
  const uint32_t* s32 = p6_active
      ? reinterpret_cast<const uint32_t*>(w_nv + static_cast<size_t>(V) * q_rb + static_cast<size_t>(row_id) * s6_rb)
      : nullptr;
  const float* xm = x_f32 + static_cast<size_t>(m) * K;
  const int nb16 = K >> 4;
  float acc = 0.0f;
  for (int b = tid; b < nb16; b += 128) {
    const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(rp + (b << 3)));
    const uint8_t sc_b = p6_active ? nvfp4_p6_get_u8(s32, b, p6_bo) : __ldg(sc_ptr + b);
    const float bs = fp8_e4m3_to_fp32(sc_b);
    const float4* x4 = reinterpret_cast<const float4*>(xm + (b << 4));
    const float4 a0 = __ldg(x4 + 0), a1 = __ldg(x4 + 1), a2 = __ldg(x4 + 2), a3 = __ldg(x4 + 3);
    const uint32_t lo = q8.x, hi = q8.y;
    float g = 0.0f;
    g = fmaf(e2m1_nibble_to_fp32(lo & 0xFu),         a0.x, g);
    g = fmaf(e2m1_nibble_to_fp32((lo >> 4) & 0xFu),  a0.y, g);
    g = fmaf(e2m1_nibble_to_fp32((lo >> 8) & 0xFu),  a0.z, g);
    g = fmaf(e2m1_nibble_to_fp32((lo >> 12) & 0xFu), a0.w, g);
    g = fmaf(e2m1_nibble_to_fp32((lo >> 16) & 0xFu), a1.x, g);
    g = fmaf(e2m1_nibble_to_fp32((lo >> 20) & 0xFu), a1.y, g);
    g = fmaf(e2m1_nibble_to_fp32((lo >> 24) & 0xFu), a1.z, g);
    g = fmaf(e2m1_nibble_to_fp32(lo >> 28),          a1.w, g);
    g = fmaf(e2m1_nibble_to_fp32(hi & 0xFu),         a2.x, g);
    g = fmaf(e2m1_nibble_to_fp32((hi >> 4) & 0xFu),  a2.y, g);
    g = fmaf(e2m1_nibble_to_fp32((hi >> 8) & 0xFu),  a2.z, g);
    g = fmaf(e2m1_nibble_to_fp32((hi >> 12) & 0xFu), a2.w, g);
    g = fmaf(e2m1_nibble_to_fp32((hi >> 16) & 0xFu), a3.x, g);
    g = fmaf(e2m1_nibble_to_fp32((hi >> 20) & 0xFu), a3.y, g);
    g = fmaf(e2m1_nibble_to_fp32((hi >> 24) & 0xFu), a3.z, g);
    g = fmaf(e2m1_nibble_to_fp32(hi >> 28),          a3.w, g);
    acc = fmaf(g, bs, acc);
  }
  __shared__ float s_wsum[4];
  const int wid = tid >> 5, lane = tid & 31;
  acc = warp_reduce_sum(acc);
  if (lane == 0) s_wsum[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 4) ? s_wsum[lane] : 0.0f;
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    if (lane == 0) {
      const float s2 = p6_active ? p6_s2 : (*reinterpret_cast<const float*>(rp + nvfp4_s2_off(K)));
      out_logits[m * K_top + top_i] = v * s2;
    }
  }
}

#ifdef STRATA_HIP_AMD
// Wave V15: Per-block Best-of-2 LS-MSE I4_H (default ON on Strix Halo; env STRATA_HIP_I4H_PER_BLK=0 restores legacy 1-scale)
static inline bool strata_hip_i4h_pb_enabled() {
  static const bool en = !(getenv("STRATA_HIP_I4H_PER_BLK") && atoi(getenv("STRATA_HIP_I4H_PER_BLK")) == 0);
  return en;
}
#endif

static inline void dispatch_w3_gemm_cuda(
    const RawMatrixDesc& m, const float* x_f32, int32_t M,
    float* y, float scale, cudaStream_t stream,
    __half* d_fp16_x, bool skip_x_conv = false, bool x_is_bf16 = false,
    const uint8_t* xq_in = nullptr, const float* xs_in = nullptr, bool out_f16 = false) {
  const uint32_t* planes = nullptr;
  const uint8_t*  scales = nullptr;
  const float*    row_scale = nullptr;
  int32_t P = 3;
  uint32_t lut_lo = kW3LutLoMain, lut_hi = kW3LutHiMain;
  w3_mat_ptrs(m, planes, scales, row_scale, P, lut_lo, lut_hi);

  const int32_t N = m.rows;
  const int32_t K = m.cols;
  const uint8_t* xq_use = nullptr;
  const float*   xs_use = nullptr;
  float*         partial_buf = nullptr;
  if (xq_in != nullptr && xs_in != nullptr) {
    xq_use = xq_in;
    xs_use = xs_in;
    partial_buf = reinterpret_cast<float*>(d_fp16_x);
  } else {
    const size_t xq_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    const size_t xs_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K >> 5) * sizeof(float) + 255u) & ~size_t(255u);
    uint8_t* xq_p = reinterpret_cast<uint8_t*>(d_fp16_x);
    float*   xs_p = reinterpret_cast<float*>(xq_p + xq_bytes);
    partial_buf = reinterpret_cast<float*>(xq_p + xq_bytes + xs_bytes);
    if (!skip_x_conv) {
      if (x_is_bf16) {
        launch_quant_bf16_to_e4m3_g32(reinterpret_cast<const __nv_bfloat16*>(x_f32), xq_p, xs_p, M, K, stream);
      } else {
        launch_quant_f32_to_e4m3_g32(x_f32, xq_p, xs_p, M, K, stream);
      }
    }
    xq_use = xq_p;
    xs_use = xs_p;
  }

  const int32_t nb_tot = N >> 5;
  const int32_t kb_tot = K >> 7;
  if (M <= 32) {
#ifdef STRATA_HIP_AMD
    // Canonical BM=8 IU8 WMMA crossover default is 3 (matches launch_w3_gemm_multi_decode_e4m3).
    static const int32_t hip_iu8_sk_min_m =
        strata_env_int("STRATA_HIP_W3_IU8_MIN_M", 3, INT32_MIN, INT32_MAX);
    if (M >= hip_iu8_sk_min_m && !out_f16 && N <= 4096 && K >= 4096 && (N & 31) == 0 && (K & 127) == 0) {
      const int32_t sp = (M <= 16) ? 4 : 3;
      cudaMemsetAsync(y, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float), stream);
      if (M <= 8) {
        if (P == 2) k_w3_gemm_small_sk<8, 2><<<dim3(N >> 5, sp), 64, 0, stream>>>(planes, scales, row_scale, y, N, xq_use, xs_use, M, K, sp, lut_lo);
        else        k_w3_gemm_small_sk<8, 3><<<dim3(N >> 5, sp), 64, 0, stream>>>(planes, scales, row_scale, y, N, xq_use, xs_use, M, K, sp, lut_lo);
      } else if (M <= 16) {
        if (P == 2) k_w3_gemm_small_sk<16, 2><<<dim3(N >> 5, sp), 64, 0, stream>>>(planes, scales, row_scale, y, N, xq_use, xs_use, M, K, sp, lut_lo);
        else        k_w3_gemm_small_sk<16, 3><<<dim3(N >> 5, sp), 64, 0, stream>>>(planes, scales, row_scale, y, N, xq_use, xs_use, M, K, sp, lut_lo);
      } else {
        if (P == 2) k_w3_gemm_small_sk<32, 2><<<dim3(N >> 5, sp), 64, 0, stream>>>(planes, scales, row_scale, y, N, xq_use, xs_use, M, K, sp, lut_lo);
        else        k_w3_gemm_small_sk<32, 3><<<dim3(N >> 5, sp), 64, 0, stream>>>(planes, scales, row_scale, y, N, xq_use, xs_use, M, K, sp, lut_lo);
      }
      (void)scale;
      return;
    }
#endif
    if (N >= 10240) {
      if (P == 2) {
        launch_w3_gemm_decode_e4m3<2, 4>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 1, nullptr, stream);
      } else {
        launch_w3_gemm_decode_e4m3<3, 4>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 1, nullptr, stream);
      }
    } else if (nb_tot == 80 && kb_tot <= 8) {
      // ffn_down_shexp [2560, 1024]: NW=1, splits=1 -> 80 CTAs, 0 split-K partial writes, 0 reduce!
      if (P == 2) launch_w3_gemm_decode_e4m3<2, 1>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 1, nullptr, stream);
      else        launch_w3_gemm_decode_e4m3<3, 1>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 1, nullptr, stream);
    } else if (nb_tot == 80 && kb_tot >= 32) {
      // ssm_out [2560, 6144] & attn_o [2560, 4096/6144]: NW=2, splits=4 -> 160 CTAs sharing xq/xs across 2 warps (~210 GB/s)!
#ifdef STRATA_HIP_AMD
      // RDNA 3.5: native FP32 atomicAdd into zeroed y eliminates 48 k_w3_splitk_reduce launches + partial_buf DRAM!
      cudaMemsetAsync(y, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float), stream);
      if (P == 2) launch_w3_gemm_decode_e4m3<2, 2>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 4, nullptr, stream);
      else        launch_w3_gemm_decode_e4m3<3, 2>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 4, nullptr, stream);
#else
      if (P == 2) launch_w3_gemm_decode_e4m3<2, 2>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 4, partial_buf, stream);
      else        launch_w3_gemm_decode_e4m3<3, 2>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 4, partial_buf, stream);
#endif
    } else if (nb_tot <= 16 && kb_tot >= 16) {
      // attn_k / attn_v [512, 2560]: NW=1, splits=4 -> 64 CTAs saturating all 48 GB10 SMs!
      if (P == 2) launch_w3_gemm_decode_e4m3<2, 1>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 4, partial_buf, stream);
      else        launch_w3_gemm_decode_e4m3<3, 1>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 4, partial_buf, stream);
    } else if (nb_tot >= 64 && nb_tot <= 96) {
      // Wave V14.6 P3: ssm_out/attn_o (N=2560 -> nb_tot=80): NW=1 splits=1 -> 80 CTAs resident in 1 wave, ZERO split-K reduce!
      if (P == 2) launch_w3_gemm_decode_e4m3<2, 1>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 1, nullptr, stream);
      else        launch_w3_gemm_decode_e4m3<3, 1>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, 1, nullptr, stream);
    } else {
      const int32_t gx2 = (nb_tot + 1) >> 1;
      int32_t splits = 1;
      if (gx2 <= 48 && kb_tot >= 16) {
        splits = 4;
      } else if (gx2 < 96 && kb_tot >= 8) {
        splits = 2;
      }
      if (P == 2) launch_w3_gemm_decode_e4m3<2, 2>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, splits, (splits > 1) ? partial_buf : nullptr, stream);
      else        launch_w3_gemm_decode_e4m3<3, 2>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, splits, (splits > 1) ? partial_buf : nullptr, stream);
    }
  } else {
    if (out_f16) {
      if (P == 2) launch_w3_gemm_wide_e4m3<2, true>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, stream);
      else        launch_w3_gemm_wide_e4m3<3, true>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, stream);
    } else {
      if (P == 2) launch_w3_gemm_wide_e4m3<2, false>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, stream);
      else        launch_w3_gemm_wide_e4m3<3, false>(planes, scales, row_scale, xq_use, xs_use, y, M, N, K, lut_lo, lut_hi, stream);
    }
  }
  (void)scale;
}

static inline void dispatch_w3_gemm_fp4_cuda(
    const RawMatrixDesc& m, NVFP4Mat x_nv, int32_t M,
    void* y, cudaStream_t stream, bool out_f16 = false) {
  const uint32_t* planes = nullptr;
  const uint8_t*  scales = nullptr;
  const float*    row_scale = nullptr;
  int32_t P = 3;
  uint32_t lut_lo = kW3LutLoMain, lut_hi = kW3LutHiMain;
  w3_mat_ptrs(m, planes, scales, row_scale, P, lut_lo, lut_hi);
  const dim3 grid((m.rows + 127) >> 7, (M + 127) >> 7);
  if (out_f16) {
    k_w3_gemm_wide_fp4<true><<<grid, 128, 0, stream>>>(
        planes, scales, row_scale, x_nv.q, x_nv.sc, x_nv.s2, y, M, m.rows, m.cols);
  } else {
    k_w3_gemm_wide_fp4<false><<<grid, 128, 0, stream>>>(
        planes, scales, row_scale, x_nv.q, x_nv.sc, x_nv.s2, y, M, m.rows, m.cols);
  }
}

static inline void dispatch_fp8_mma_gemm_cuda(
    const RawMatrixDesc& m, const float* x_f32, int32_t M,
    float* y, float scale, cudaStream_t stream,
    __half* d_fp16_x, bool skip_x_conv = false, bool x_is_bf16 = false,
    const uint8_t* xq_in = nullptr, const float* xs_in = nullptr) {
  const int32_t N = m.rows;
  const int32_t K = m.cols;
  const uint8_t* xq_use = nullptr;
  const float*   xs_use = nullptr;
  float*         partial_buf = nullptr;
  if (xq_in != nullptr && xs_in != nullptr) {
    xq_use = xq_in;
    xs_use = xs_in;
    partial_buf = reinterpret_cast<float*>(d_fp16_x);
  } else {
    const size_t xq_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    const size_t xs_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K >> 5) * sizeof(float) + 255u) & ~size_t(255u);
    uint8_t* xq_p = reinterpret_cast<uint8_t*>(d_fp16_x);
    float*   xs_p = reinterpret_cast<float*>(xq_p + xq_bytes);
    partial_buf = reinterpret_cast<float*>(xq_p + xq_bytes + xs_bytes);
    if (!skip_x_conv) {
      if (x_is_bf16) {
        launch_quant_bf16_to_e4m3_g32(reinterpret_cast<const __nv_bfloat16*>(x_f32), xq_p, xs_p, M, K, stream);
      } else {
        launch_quant_f32_to_e4m3_g32(x_f32, xq_p, xs_p, M, K, stream);
      }
    }
    xq_use = xq_p;
    xs_use = xs_p;
  }
  if (M > 32 && (K & 127) == 0) {
    launch_fp8_gemm_wide_e4m3(m.ptr, xq_use, xs_use, y, M, N, K, scale, stream);
    return;
  }
  const int32_t gx = ((N >> 4) + 1) >> 1;
  // Router [512, 2560] (gx=16) uses splits=4 -> 64 CTAs saturating all 48 GB10 SMs!
  const int32_t splits = (N <= 64 && K >= 2048) ? 16 : ((gx <= 4 && K >= 2048) ? 8 : ((gx < 40 && K >= 1024) ? 4 : 1));
  launch_fp8_gemm_decode_e4m3(m.ptr, xq_use, xs_use, y, M, N, K, scale, splits, (splits > 1) ? partial_buf : nullptr, stream);
}

static inline void dispatch_w3_multi_decode_cuda(
    const RawMatrixDesc& m0, float* y0,
    const RawMatrixDesc& m1, float* y1,
    const RawMatrixDesc* m2, float* y2,
    const float* x_f32, int32_t M, cudaStream_t stream,
    __half* d_fp16_x, bool skip_x_conv = false,
    const uint8_t* xq_in = nullptr, const float* xs_in = nullptr) {
  const uint32_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr;
  const uint8_t  *s0 = nullptr, *s1 = nullptr, *s2 = nullptr;
  const float    *rs0 = nullptr, *rs1 = nullptr, *rs2 = nullptr;
  int32_t P0 = 3, P1 = 3, P2 = 3;
  uint32_t lo0 = kW3LutLoMain, hi0 = kW3LutHiMain, lo1 = lo0, hi1 = hi0, lo2 = lo0, hi2 = hi0;
  w3_mat_ptrs(m0, p0, s0, rs0, P0, lo0, hi0);
  w3_mat_ptrs(m1, p1, s1, rs1, P1, lo1, hi1);
  int32_t N2 = 0;
  if (m2 != nullptr && y2 != nullptr) {
    w3_mat_ptrs(*m2, p2, s2, rs2, P2, lo2, hi2);
    N2 = m2->rows;
  }
  const int32_t K = m0.cols;
  const uint8_t* xq_use = xq_in;
  const float*   xs_use = xs_in;
  if (xq_use == nullptr || xs_use == nullptr) {
    const size_t xq_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    uint8_t* xq_p = reinterpret_cast<uint8_t*>(d_fp16_x);
    float*   xs_p = reinterpret_cast<float*>(xq_p + xq_bytes);
    if (!skip_x_conv) launch_quant_f32_to_e4m3_g32(x_f32, xq_p, xs_p, M, K, stream);
    xq_use = xq_p;
    xs_use = xs_p;
  }
  // Wave V14.6 P3: NW=2 maximizes GB10 LPDDR5X MLP (ssm_qkv+gate=256 CTAs, attn_q+k+v=192=4x48 exact!)
  // On STRATA_HIP_AMD, launch_w3_gemm_multi_decode_e4m3 routes M>=3 (STRATA_HIP_W3_IU8_MIN_M) to fused 1-launch Native IU8 WMMA!
  if (P0 == 2) launch_w3_gemm_multi_decode_e4m3<2, 2>(p0, s0, rs0, y0, m0.rows, p1, s1, rs1, y1, m1.rows, p2, s2, rs2, y2, N2, xq_use, xs_use, M, K, lo0, hi0, stream);
  else         launch_w3_gemm_multi_decode_e4m3<3, 2>(p0, s0, rs0, y0, m0.rows, p1, s1, rs1, y1, m1.rows, p2, s2, rs2, y2, N2, xq_use, xs_use, M, K, lo0, hi0, stream);
}

static inline void dispatch_fp8_dual_decode_cuda(
    const RawMatrixDesc& m0, float* y0,
    const RawMatrixDesc& m1, float* y1,
    const float* x_f32, int32_t M, float scale, cudaStream_t stream,
    __half* d_fp16_x, bool skip_x_conv = false,
    const uint8_t* xq_in = nullptr, const float* xs_in = nullptr) {
  const int32_t K = m0.cols;
  const uint8_t* xq_use = xq_in;
  const float*   xs_use = xs_in;
  float* partial_buf = nullptr;
  if (xq_use != nullptr && xs_use != nullptr) {
    partial_buf = reinterpret_cast<float*>(d_fp16_x);
  } else {
    const size_t xq_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K) + 255u) & ~size_t(255u);
    const size_t xs_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K >> 5) * sizeof(float) + 255u) & ~size_t(255u);
    uint8_t* xq_p = reinterpret_cast<uint8_t*>(d_fp16_x);
    float*   xs_p = reinterpret_cast<float*>(xq_p + xq_bytes);
    if (!skip_x_conv) launch_quant_f32_to_e4m3_g32(x_f32, xq_p, xs_p, M, K, stream);
    xq_use = xq_p;
    xs_use = xs_p;
    partial_buf = reinterpret_cast<float*>(xq_p + xq_bytes + xs_bytes);
  }
  const int32_t splits = (K >= 2048) ? 16 : 8;
  launch_fp8_gemm_dual_decode_e4m3(m0.ptr, m0.rows, y0, m1.ptr, m1.rows, y1, xq_use, xs_use, partial_buf, M, K, scale, splits, stream);
}

#ifdef STRATA_HIP_AMD
static inline int32_t strata_hip_v18_nvfp4_min_m() {
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_HIP_V18_NVFP4_MIN_M");
    return (ev && ev[0]) ? atoi(ev) : 1;
  }();
  return v;
}
static inline int32_t strata_hip_v18_nvfp4_max_m() {
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_HIP_V18_NVFP4_MAX_M");
    return (ev && ev[0]) ? atoi(ev) : 8;
  }();
  return v;
}
static inline int32_t strata_hip_v17_nvfp4_min_m() {
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_HIP_V17_NVFP4_MIN_M");
    return (ev && ev[0]) ? atoi(ev) : 2;
  }();
  return v;
}
static inline bool strata_hip_v18_nvfp4_ok(
    const RawMatrixDesc& m, int32_t M, bool out_f16, const __half* d_fp16_x, const float* x_f32) {
  return (m.qtype == GGML_NVFP4 &&
          M >= strata_hip_v18_nvfp4_min_m() && M <= strata_hip_v18_nvfp4_max_m() && M >= 1 && M <= 8 &&
          !out_f16 && d_fp16_x != nullptr && x_f32 != nullptr &&
          (m.cols & 31) == 0 && (m.row_bytes & 15) == 0 &&
          (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0 && m.rows >= 64);
}
#endif

static inline void dispatch_gemm_q8_1_cuda(
    const RawMatrixDesc& m, Q8_1Mat xq, const float* x_f32, int32_t M,
    float* y, float scale, cudaStream_t stream,
    cublasHandle_t cublas = nullptr, __half* d_fp16_w = nullptr, __half* d_fp16_x = nullptr,
    bool skip_x_conv = false, NVFP4Mat x_nv = {}, int32_t nvfp4_mma_min_m = 48,
    bool out_f16 = false, bool x_is_bf16 = false, bool x_is_f16 = false) {
  if (is_w3_qtype(m.qtype) && d_fp16_x != nullptr && (m.rows & 31) == 0 && (m.cols & 127) == 0 && !x_is_f16 && (!out_f16 || M > 32)) {
    dispatch_w3_gemm_cuda(m, x_f32, M, y, scale, stream, d_fp16_x, skip_x_conv, x_is_bf16, nullptr, nullptr, out_f16);
    return;
  }
  if (m.qtype == GGML_FP8_MMA && d_fp16_x != nullptr && (m.rows & 15) == 0 && (m.cols & 31) == 0 && !out_f16 && !x_is_f16 && (M <= 32 || (m.cols & 127) == 0)) {
    dispatch_fp8_mma_gemm_cuda(m, x_f32, M, y, scale, stream, d_fp16_x, skip_x_conv, x_is_bf16);
    return;
  }
#ifdef STRATA_HIP_AMD
  // Wave V16: On-load Per-Block Best-of-2 LS-MSE I4_H_PB256/128 Dense Prefill IU4 WMMA (M >= 48 -> 72-81 TOPS, 0 spills!)
  if (m.qtype == GGML_NVFP4 && M >= 48 && m.q8_prefill_ptr != nullptr &&
      (m.q8_prefill_i4h_blk == 256 || m.q8_prefill_i4h_blk == 128) && d_fp16_x != nullptr &&
      x_f32 != nullptr && (m.cols & 127) == 0 && (m.rows & 7) == 0) {
    const bool is256 = (m.q8_prefill_i4h_blk == 256);
    const int blk = is256 ? 256 : 128;
    const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(i4h_pb_x_row_u32(m.cols)) * 4u + 255u) & ~size_t(255u);
    uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
    _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
    if (!skip_x_conv) {
      const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols / blk) + 7) >> 3);
      if (is256) {
        if (x_is_f16)       k_rdna35_quant_to_i4h_pb_ls<true,  256, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        else if (x_is_bf16) k_rdna35_quant_to_i4h_pb_ls<false, 256, true> <<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        else                k_rdna35_quant_to_i4h_pb_ls<false, 256, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      } else {
        if (x_is_f16)       k_rdna35_quant_to_i4h_pb_ls<true,  128, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        else if (x_is_bf16) k_rdna35_quant_to_i4h_pb_ls<false, 128, true> <<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        else                k_rdna35_quant_to_i4h_pb_ls<false, 128, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      }
    }
    static const int32_t v16_rn4_mode = []() {
      const char* ev = getenv("STRATA_HIP_V16_RN4_MODE");
      return (ev && ev[0]) ? atoi(ev) : 0;  // 0=auto (256x64 on N==12288 or small M<=192; 128x128 otherwise), 1=all 256x64, 2=all 128x128
    }();
    const bool use_256x64 = (v16_rn4_mode == 1) || (v16_rn4_mode == 0 && (m.rows == 12288 || (M <= 192 && m.rows >= 256)));
    if (use_256x64) {
      dim3 g((m.rows + 255) >> 8, (M + 63) >> 6);
      if (is256) {
        if (out_f16) k_rdna35_gemm_i4h_pb_turbo<256, 4, 2, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
        else         k_rdna35_gemm_i4h_pb_turbo<256, 4, 2, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
      } else {
        if (out_f16) k_rdna35_gemm_i4h_pb128_turbo<4, 2, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
        else         k_rdna35_gemm_i4h_pb128_turbo<4, 2, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
      }
    } else {
      dim3 g((m.rows + 127) >> 7, (M + 127) >> 7);
      if (is256) {
        if (out_f16) k_rdna35_gemm_i4h_pb_turbo<256, 2, 4, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
        else         k_rdna35_gemm_i4h_pb_turbo<256, 2, 4, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
      } else {
        if (out_f16) k_rdna35_gemm_i4h_pb128_turbo<2, 4, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
        else         k_rdna35_gemm_i4h_pb128_turbo<2, 4, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale);
      }
    }
    return;
  }
  // Wave V15/V20: On-load Exact Q8_256/128 Dense Prefill IU8 WMMA (+64B anti-camping stride + XOR-swizzled LDS -> 42.9 TOPS, 0.0000 KL, 0 spills!)
  if (m.qtype == GGML_NVFP4 && M >= 48 && m.q8_prefill_ptr != nullptr &&
      m.q8_prefill_i4h_blk == 0 && d_fp16_x != nullptr &&
      x_f32 != nullptr && (m.cols & 127) == 0 && (m.rows & 7) == 0) {
    const bool is256 = ((m.cols & 255) == 0);
    const int blk = is256 ? 256 : 128;
    const int32_t xq_row_b = q8_blk_x_row_b(m.cols);
    const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(xq_row_b) + 255u) & ~size_t(255u);
    int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
    _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
    if (!skip_x_conv) {
      const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols / blk) + 7) >> 3);
      if (is256) {
        if (x_is_f16)       k_rdna35_quant_to_q8_blk<true,  256, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols, xq_row_b);
        else if (x_is_bf16) k_rdna35_quant_to_q8_blk<false, 256, true> <<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols, xq_row_b);
        else                k_rdna35_quant_to_q8_blk<false, 256, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols, xq_row_b);
      } else {
        if (x_is_f16)       k_rdna35_quant_to_q8_blk<true,  128, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols, xq_row_b);
        else if (x_is_bf16) k_rdna35_quant_to_q8_blk<false, 128, true> <<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols, xq_row_b);
        else                k_rdna35_quant_to_q8_blk<false, 128, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols, xq_row_b);
      }
    }
    // Wave V20: RM=2 (128x64, 115 VGPR, Occ=12) beats RM=4 on K>=4096 large-N shapes (attn_o: 3.21ms 42.9 TOPS vs 5.41ms)!
    const bool use_rm4 = (M >= 512 && !(is256 && m.cols >= 4096 && m.rows >= 1024));
    if (use_rm4) {
      dim3 g((m.rows + 127) >> 7, (M + 127) >> 7);
      if (is256) {
        if (out_f16) k_rdna35_gemm_q8_blk_iu8_wmma<256, 4, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
        else         k_rdna35_gemm_q8_blk_iu8_wmma<256, 4, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
      } else {
        if (out_f16) k_rdna35_gemm_q8_blk_iu8_wmma<128, 4, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
        else         k_rdna35_gemm_q8_blk_iu8_wmma<128, 4, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
      }
    } else {
      dim3 g((m.rows + 127) >> 7, (M + 63) >> 6);
      if (is256) {
        if (out_f16) k_rdna35_gemm_q8_blk_iu8_wmma<256, 2, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
        else         k_rdna35_gemm_q8_blk_iu8_wmma<256, 2, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
      } else {
        if (out_f16) k_rdna35_gemm_q8_blk_iu8_wmma<128, 2, true> <<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
        else         k_rdna35_gemm_q8_blk_iu8_wmma<128, 2, false><<<g, 256, 0, stream>>>(m.q8_prefill_ptr, m.rows, m.cols, m.q8_prefill_rb, x_q, x_s, M, y, scale, xq_row_b);
      }
    }
    return;
  }
  // Wave V18: 0-LDS Bit-Exact NVFP4 Q8_B16 SUDOT4 (M = 1..5 default, 0 spills, Occ=16!)
  if (strata_hip_v18_nvfp4_ok(m, M, out_f16, d_fp16_x, x_f32)) {
    const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(m.cols) + 255u) & ~size_t(255u);
    int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
    _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
    if (!skip_x_conv) {
      const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols >> 4) + 15) >> 4);
      if (x_is_f16)       k_rdna35_quant_to_q8_b16<true,  false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      else if (x_is_bf16) k_rdna35_quant_to_q8_b16<false, true> <<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      else                k_rdna35_quant_to_q8_b16<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
    }
    auto run_v18 = [&](auto bm_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      if (m.rows <= 1024) {
        k_rdna35_gemm_nvfp4_sudot4_v18<BM, 4><<<(m.rows + 3) >> 2, 128, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, 0, M, y, scale);
      } else {
        k_rdna35_gemm_nvfp4_sudot4_v18<BM, 8><<<(m.rows + 7) >> 3, 256, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, 0, M, y, scale);
      }
    };
    if      (M == 1) run_v18(std::integral_constant<int, 1>{});
    else if (M == 2) run_v18(std::integral_constant<int, 2>{});
    else if (M == 3) run_v18(std::integral_constant<int, 3>{});
    else if (M == 4) run_v18(std::integral_constant<int, 4>{});
    else if (M == 5) run_v18(std::integral_constant<int, 5>{});
    else if (M == 6) run_v18(std::integral_constant<int, 6>{});
    else if (M == 7) run_v18(std::integral_constant<int, 7>{});
    else             run_v18(std::integral_constant<int, 8>{});
    return;
  }
  // Wave V17: Coalesced K_TILE=128 Bit-Exact NVFP4 Decode/Verify IU8 WMMA (M = 6..47, 0 spills, 0.0000 weight loss!)
  const int32_t v17_nvfp4_min_m = strata_hip_v17_nvfp4_min_m();
  if (m.qtype == GGML_NVFP4 && M >= v17_nvfp4_min_m && M <= 47 && !out_f16 && d_fp16_x != nullptr &&
      x_f32 != nullptr && (m.cols & 63) == 0 && (m.row_bytes & 15) == 0 && m.rows >= 64) {
    const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(m.cols) + 255u) & ~size_t(255u);
    int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
    _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
    if (!skip_x_conv) {
      const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols >> 5) + 7) >> 3);
      if (x_is_f16)       k_rdna35_quant_to_q8_b32<true,  false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      else if (x_is_bf16) k_rdna35_quant_to_q8_b32<false, true> <<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      else                k_rdna35_quant_to_q8_b32<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
    }
    if ((m.cols & 127) == 0) {
      const bool use_sk4 = (d_fp16_w != nullptr && m.rows <= 2560 && m.cols >= 2048 &&
                            static_cast<size_t>(4) * static_cast<size_t>(M) * static_cast<size_t>(m.rows) * sizeof(float) <= (32ULL << 20));
      if (use_sk4) {
        float* sk_p = reinterpret_cast<float*>(d_fp16_w);
        if (M <= 16) {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<16, 64, 4><<<dim3((m.rows + 63) >> 6, 4, 1), 128, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, sk_p, scale);
        } else {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<32, 64, 4><<<dim3((m.rows + 63) >> 6, 4, (M + 31) >> 5), 128, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, sk_p, scale);
        }
        const int32_t tot_y = M * m.rows;
        k_rdna35_sk_reduce_f32<4><<<(tot_y + 255) >> 8, 256, 0, stream>>>(sk_p, y, tot_y);
      } else if (M <= 16) {
        if (m.rows <= 2560) {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<16, 32, 1><<<dim3((m.rows + 31) >> 5, 1), 64, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
        } else {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<16, 64, 1><<<dim3((m.rows + 63) >> 6, 1), 128, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
        }
      } else {
        k_rdna35_gemm_nvfp4_iu8_wmma_v17<32, 64, 1><<<dim3((m.rows + 63) >> 6, (M + 31) >> 5), 128, 0, stream>>>(
            m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
      }
    } else if (M <= 16) {
      k_rdna35_gemm_nvfp4_iu8_wmma_small<16><<<dim3((m.rows + 63) >> 6, 1), 128, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
    } else {
      k_rdna35_gemm_nvfp4_iu8_wmma_small<32><<<dim3((m.rows + 63) >> 6, (M + 31) >> 5), 128, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
    }
    return;
  }
  if (m.qtype == GGML_I4_H && M >= 1 && M <= 11 && !out_f16 && !x_is_bf16 && !x_is_f16 &&
      d_fp16_x != nullptr && x_f32 != nullptr &&
      (m.cols & 127) == 0 && (m.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
    const bool is256 = ((m.cols & 255) == 0);
    if (!skip_x_conv) {
      if (is256) {
        const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols >> 8) + 7) >> 3);
        k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(x_f32, d_fp16_x, M, m.cols);
      } else {
        const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols >> 7) + 7) >> 3);
        k_rdna35_fwht_f32_to_f16_blk<128><<<gfw, 256, 0, stream>>>(x_f32, d_fp16_x, M, m.cols);
      }
    }
    const int gx = (m.rows + 7) >> 3;
    auto launch_regx = [&](auto bm_tag, int32_t off) {
      constexpr int BM = decltype(bm_tag)::value;
      k_rdna35_gemm_i4h_fdot2_small_regx<BM><<<gx, 256, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_x, off, BM, y, m.rows, scale);
    };
    if (M == 1) {
      k_rdna35_gemm_i4h_fdot2_m1_regx<<<gx, 256, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_x, y, scale);
    } else if (M == 2) launch_regx(std::integral_constant<int, 2>{}, 0);
    else if (M == 3)   launch_regx(std::integral_constant<int, 3>{}, 0);
    else if (M == 4)   launch_regx(std::integral_constant<int, 4>{}, 0);
    else if (M == 8)   launch_regx(std::integral_constant<int, 8>{}, 0);
    else {
      int32_t off = 0;
      while (M - off >= 4) { launch_regx(std::integral_constant<int, 4>{}, off); off += 4; }
      const int32_t rem = M - off;
      if (rem == 3)      launch_regx(std::integral_constant<int, 3>{}, off);
      else if (rem == 2) launch_regx(std::integral_constant<int, 2>{}, off);
      else if (rem == 1) launch_regx(std::integral_constant<int, 1>{}, off);
    }
    return;
  }
  if (m.qtype == GGML_I4_H && M >= 12 && d_fp16_x != nullptr && (m.cols & 127) == 0 &&
      (m.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
    const bool is256 = ((m.cols & 255) == 0);
    const size_t q_bytes = ((static_cast<size_t>(M) * m.cols >> 1) + 15u) & ~size_t(15u);
    uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
    _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + q_bytes);
    const bool use_pb_dense = strata_hip_i4h_pb_enabled();
    if (!skip_x_conv) {
      if (use_pb_dense) {
        const int blk = is256 ? 256 : 128;
        const uint32_t q_grid = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols / blk) + 7) >> 3);
        if (is256) {
          if (x_is_bf16)     k_rdna35_quant_act_to_i4h<false, 256, true> <<<q_grid, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
          else if (x_is_f16) k_rdna35_quant_act_to_i4h<true,  256, false><<<q_grid, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
          else               k_rdna35_quant_act_to_i4h<false, 256, false><<<q_grid, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        } else {
          if (x_is_bf16)     k_rdna35_quant_act_to_i4h<false, 128, true> <<<q_grid, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
          else if (x_is_f16) k_rdna35_quant_act_to_i4h<true,  128, false><<<q_grid, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
          else               k_rdna35_quant_act_to_i4h<false, 128, false><<<q_grid, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        }
      } else if (is256) {
        if (x_is_bf16)     k_rdna35_quant_act_to_i4h_256_1sc<false, true> <<<M, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        else if (x_is_f16) k_rdna35_quant_act_to_i4h_256_1sc<true,  false><<<M, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
        else               k_rdna35_quant_act_to_i4h_256_1sc<false, false><<<M, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      } else if (m.cols <= 1024) {
        k_rdna35_quant_act_to_i4h_1sc<false><<<(M + 7) >> 3, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      } else {
        const uint32_t q_grid = static_cast<uint32_t>((static_cast<int64_t>(M) * (m.cols >> 7) + 7) >> 3);
        k_rdna35_quant_act_to_i4h<false, 128><<<q_grid, 256, 0, stream>>>(x_f32, x_q, x_s, M, m.cols);
      }
    }
    const bool use_1sc_turbo = (!use_pb_dense && M > 64 && (is256 || m.cols <= 1024));
    if (use_1sc_turbo) {
      static const int32_t hip_rn4_min_n = []() {
        const char* ev = getenv("STRATA_HIP_RN4_MIN_N");
        return (ev && ev[0]) ? atoi(ev) : 2560;
      }();
      if (M >= 4096 && m.rows >= hip_rn4_min_n && (m.rows & 255) == 0) {
        dim3 g((m.rows + 255) >> 8, (M + 127) >> 7);
        if (out_f16) k_rdna35_gemm_i4h_1sc_turbo<4, true> <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
        else         k_rdna35_gemm_i4h_1sc_turbo<4, false><<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
      } else {
        dim3 g((m.rows + 127) >> 7, (M + 127) >> 7);
        if (out_f16) k_rdna35_gemm_i4h_1sc_turbo<2, true> <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
        else         k_rdna35_gemm_i4h_1sc_turbo<2, false><<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
      }
      return;
    }
    const int gx = (m.rows + 127) >> 7;
    auto run_gemm = [&](auto blk_tag, auto of16_tag) {
      constexpr int BLK = decltype(blk_tag)::value;
      constexpr bool OF16 = decltype(of16_tag)::value;
      if (M <= 32) {
        dim3 g(gx, (M + 31) >> 5);
        k_rdna35_gemm_i4h_wmma<BLK, 1, OF16><<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
      } else if (M <= 64) {
        dim3 g(gx, (M + 63) >> 6);
        k_rdna35_gemm_i4h_wmma<BLK, 2, OF16><<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
      } else {
        dim3 g(gx, (M + 127) >> 7);
        k_rdna35_gemm_i4h_wmma<BLK, 4, OF16><<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, x_q, x_s, M, y, scale);
      }
    };
    if (is256) {
      if (out_f16) run_gemm(std::integral_constant<int, 256>{}, std::integral_constant<bool, true>{});
      else         run_gemm(std::integral_constant<int, 256>{}, std::integral_constant<bool, false>{});
    } else {
      if (out_f16) run_gemm(std::integral_constant<int, 128>{}, std::integral_constant<bool, true>{});
      else         run_gemm(std::integral_constant<int, 128>{}, std::integral_constant<bool, false>{});
    }
    return;
  }
#else
  (void)out_f16;
#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
  // Opt-in ResServe M-Ext decode precision recovery for raw GGML_NVFP4 (STRATA_RESSERVE_MEXT=1, default OFF).
  if (strata_resserve_mext_enabled() && m.qtype == GGML_NVFP4 && m.p6_dense_active == 0u &&
      M >= 1 && M <= 16 && (m.cols & 15) == 0 && m.cols >= 128 &&
      x_f32 != nullptr && !skip_x_conv && d_fp16_x != nullptr &&
      reinterpret_cast<const void*>(d_fp16_x) != reinterpret_cast<const void*>(x_f32) &&
      !x_is_bf16 && !x_is_f16 && !out_f16 &&
      (reinterpret_cast<uintptr_t>(m.ptr) & 7u) == 0u &&
      (reinterpret_cast<uintptr_t>(d_fp16_x) & 7u) == 0u && (m.row_bytes & 7) == 0) {
    const size_t scratch_b = static_cast<size_t>(M) * static_cast<size_t>(m.cols) * sizeof(__half);
    if (neutr::nvfp4::cuda::launch_resserve_ggml_nvfp4_gemv(
            x_f32, m.ptr, m.row_bytes, m.uniform_s2, y,
            d_fp16_x, scratch_b, M, m.rows, m.cols, scale, stream) == cudaSuccess) {
      return;
    }
  }
  // Opt-in 1-wave Split-K BF16 decode GEMM (STRATA_TMA_SPLITK_REDUCE=1 auto TMA/2-stage, =2 deterministic 2-stage; default OFF).
  if (m.qtype == GGML_BF16 && m.p5_bf16_active == 0u &&
      M >= 1 && M <= 16 && m.rows >= 64 && (m.rows & 3) == 0 && m.cols >= 512 &&
      m.row_bytes == m.cols * 2 && scale == 1.0f && !out_f16 && !x_is_f16 &&
      x_f32 != nullptr && (reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
    const auto pol = strata_tma_splitk_policy();
    if (pol.is_enabled_via_env()) {
      const bool tma_hw = strata::blackwell_tma_splitk::device_supports_tma_reduce();
      const auto mode   = pol.resolve_mode(tma_hw);
      const __nv_bfloat16* x_bf16 = nullptr;
      if (x_is_bf16) {
        x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_f32);
      } else if (!skip_x_conv && M <= 11 && m.rows < 65536 && d_fp16_x != nullptr &&
                 reinterpret_cast<const void*>(d_fp16_x) != reinterpret_cast<const void*>(x_f32) &&
                 (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u &&
                 (reinterpret_cast<uintptr_t>(d_fp16_x) & 15u) == 0u) {
        auto* dst_bf16 = reinterpret_cast<__nv_bfloat16*>(d_fp16_x);
        const size_t mk = static_cast<size_t>(M) * static_cast<size_t>(m.cols);
        const uint32_t g_cast = static_cast<uint32_t>((((mk + 3u) >> 2) + 255u) >> 8);
        strata::blackwell_tma_splitk::k_cast_f32_to_elem<__nv_bfloat16><<<g_cast, 256, 0, stream>>>(
            x_f32, dst_bf16, mk);
        x_bf16 = dst_bf16;
      }
      if (x_bf16 != nullptr) {
        float* d_partials_ws = nullptr;
        bool can_launch = (mode == strata::blackwell_tma_splitk::SplitKReduceMode::TMA_2D_REDUCE_ADD);
        if (!can_launch) {
          const int32_t sm_cnt  = strata::blackwell_tma_splitk::query_device_sm_count();
          const int32_t split_k = strata::blackwell_tma_splitk::choose_1wave_split_k(M, m.rows, m.cols, sm_cnt);
          const size_t  req_ws  = strata::blackwell_tma_splitk::required_workspace_bytes(
              M, m.rows, split_k, strata::blackwell_tma_splitk::SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
          const size_t  max_ws  = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols) * sizeof(__half);
          if (req_ws == 0u) {
            can_launch = true;
          } else if (d_fp16_w != nullptr && req_ws <= max_ws &&
                     d_fp16_w != d_fp16_x &&
                     reinterpret_cast<const void*>(d_fp16_w) != reinterpret_cast<const void*>(x_f32) &&
                     reinterpret_cast<const void*>(d_fp16_w) != reinterpret_cast<const void*>(m.ptr) &&
                     reinterpret_cast<const void*>(d_fp16_w) != reinterpret_cast<const void*>(y)) {
            d_partials_ws = reinterpret_cast<float*>(d_fp16_w);
            can_launch = true;
          }
        }
        if (can_launch &&
            strata::blackwell_tma_splitk::launch_splitk_gemm<__nv_bfloat16>(
                x_bf16, reinterpret_cast<const __nv_bfloat16*>(m.ptr),
                nullptr, y, d_partials_ws, M, m.rows, m.cols, pol, stream) == cudaSuccess) {
          return;
        }
      }
    }
  }
#else
  (void)x_is_bf16;
#endif
#endif
  const bool is_p6_dense = (m.qtype == GGML_NVFP4 && m.p6_dense_active != 0u);
  if (m.qtype == GGML_NVFP4 && (is_p6_dense ? (M >= 6 || (M >= nvfp4_mma_min_m && x_nv.q != nullptr)) : (M >= 9 || (M >= nvfp4_mma_min_m && x_nv.q != nullptr))) &&
      (is_p6_dense ? ((m.cols & 255) == 0) : ((m.row_bytes & 15) == 0)) &&
      (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (M >= nvfp4_mma_min_m && x_nv.q != nullptr && (is_p6_dense ? ((m.cols & 255) == 0) : ((m.cols & 63) == 0))) {
      auto launch_nv_small = [&](auto nt_tag, auto p6_tag, int gy) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr bool P6 = decltype(p6_tag)::value;
        if (m.rows <= 2560) {
          k_gemm_nvfp4_mma_small<NT, 2, P6><<<dim3((m.rows + 31) / 32, gy), 64, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_nv, M, y, scale, m.uniform_s2, m.p6_dense_base_off);
        } else if (m.rows <= 6144) {
          k_gemm_nvfp4_mma_small<NT, 4, P6><<<dim3((m.rows + 63) / 64, gy), 128, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_nv, M, y, scale, m.uniform_s2, m.p6_dense_base_off);
        } else {
          k_gemm_nvfp4_mma_small<NT, 8, P6><<<dim3((m.rows + 127) / 128, gy), 256, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_nv, M, y, scale, m.uniform_s2, m.p6_dense_base_off);
        }
      };
      auto run_nv_p6 = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (M <= 8)       launch_nv_small(std::integral_constant<int, 1>{}, p6_tag, 1);
        else if (M <= 16) launch_nv_small(std::integral_constant<int, 2>{}, p6_tag, 1);
        else if (M <= 24) launch_nv_small(std::integral_constant<int, 3>{}, p6_tag, 1);
        else if (M <= 32) launch_nv_small(std::integral_constant<int, 4>{}, p6_tag, 1);
        else if (M <= 64 && m.rows <= 6144) launch_nv_small(std::integral_constant<int, 4>{}, p6_tag, (M + 31) / 32);
        else {
          const int gx = (m.rows + 127) / 128;
          if (M >= 256 && m.rows >= 256 && (m.cols & 255) == 0 && (m.rows & 3) == 0) {
            k_gemm_nvfp4_128x128<false, false, P6><<<dim3(gx, (M + 127) / 128), 256, 0, stream>>>(
                m.ptr, m.rows, m.row_bytes, y, nullptr,
                nullptr, 0, 0, nullptr, nullptr,
                m.cols, x_nv, M, scale,
                m.p6_dense_active, m.p6_dense_base_off, m.uniform_s2, 0u, 0u, 0.0f);
          } else if (m.rows >= 12288 && M >= 512) {
            k_gemm_nvfp4_mma<false, true, P6><<<dim3(gx, (M + 63) / 64), 256, 0, stream>>>(
                m.ptr, m.rows, m.cols, m.row_bytes, x_nv, M, y, scale, nullptr, m.uniform_s2, m.p6_dense_base_off);
          } else {
            k_gemm_nvfp4_mma<false, false, P6><<<dim3(gx, (M + 63) / 64), 256, 0, stream>>>(
                m.ptr, m.rows, m.cols, m.row_bytes, x_nv, M, y, scale, nullptr, m.uniform_s2, m.p6_dense_base_off);
          }
        }
      };
      if (is_p6_dense) run_nv_p6(std::integral_constant<bool, true>{});
      else             run_nv_p6(std::integral_constant<bool, false>{});
      return;
    }
#else
    (void)x_nv; (void)nvfp4_mma_min_m;
#endif
#ifndef STRATA_HIP_AMD
    if ((is_p6_dense || (M >= 9 && m.rows >= 512) || (M >= 12 && m.rows >= 128)) && (m.cols & 63) == 0 && x_f32 != nullptr) {
      auto launch_bf16_mma = [&](auto nt_tag, auto p6_tag, int gy) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr bool P6 = decltype(p6_tag)::value;
        // Fill all 48 SMs on GB10 for small/medium output rows (use WARPS=4 for cols>=4096 to avoid FP32->FP16 bottleneck!)
        if (M <= 32 && m.rows <= 2560 && m.cols < 4096) {
          k_gemm_nvfp4_bf16_mma_t<NT, 2, P6><<<dim3((m.rows + 31) / 32, gy), 64, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_f32, M, y, scale, m.uniform_s2, m.p6_dense_base_off);
        } else if ((M <= 40 && m.rows <= 6144) || (M <= 64 && m.rows <= 2560)) {
          k_gemm_nvfp4_bf16_mma_t<NT, 4, P6><<<dim3((m.rows + 63) / 64, gy), 128, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_f32, M, y, scale, m.uniform_s2, m.p6_dense_base_off);
        } else {
          k_gemm_nvfp4_bf16_mma_t<NT, 8, P6><<<dim3((m.rows + 127) / 128, gy), 256, 0, stream>>>(
              m.ptr, m.rows, m.cols, m.row_bytes, x_f32, M, y, scale, m.uniform_s2, m.p6_dense_base_off);
        }
      };
      auto run_bf16_p6 = [&](auto p6_tag) {
        if (M <= 8)       launch_bf16_mma(std::integral_constant<int, 1>{}, p6_tag, 1);
        else if (M <= 16) launch_bf16_mma(std::integral_constant<int, 2>{}, p6_tag, 1);
        else if (M <= 24) launch_bf16_mma(std::integral_constant<int, 3>{}, p6_tag, 1);
        else if (M <= 32) launch_bf16_mma(std::integral_constant<int, 4>{}, p6_tag, 1);
        else if (M <= 40) launch_bf16_mma(std::integral_constant<int, 5>{}, p6_tag, 1);
        else              launch_bf16_mma(std::integral_constant<int, 4>{}, p6_tag, (M + 31) / 32);
      };
      if (is_p6_dense) run_bf16_p6(std::integral_constant<bool, true>{});
      else             run_bf16_p6(std::integral_constant<bool, false>{});
      return;
    }
#endif
  }
  // Keep M = 1..8 (decode + single-seq MTP + B<=8 non-spec) on exact W4A32/Q8x2; allow BF16 lm_head at M>=6!
  const int32_t cublas_min_m = (m.qtype == GGML_BF16 && m.rows >= 65536) ? 6 : 12;
  if (M >= cublas_min_m && dispatch_gemm_fp16_cublas(cublas, m, x_f32, M, y, scale, d_fp16_w, d_fp16_x, stream, skip_x_conv)) {
    return;
  }
  if (M == 1)      dispatch_gemm_q8_1_chunk<1>(m, xq, x_f32, 0, 1, y, m.rows, scale, stream);
  else if (M == 2) dispatch_gemm_q8_1_chunk<2>(m, xq, x_f32, 0, 2, y, m.rows, scale, stream);
  else if (M == 3) dispatch_gemm_q8_1_chunk<3>(m, xq, x_f32, 0, 3, y, m.rows, scale, stream);
  else if (M == 4) dispatch_gemm_q8_1_chunk<4>(m, xq, x_f32, 0, 4, y, m.rows, scale, stream);
  else if (M == 5) dispatch_gemm_q8_1_chunk<5>(m, xq, x_f32, 0, 5, y, m.rows, scale, stream);
#ifdef STRATA_HIP_AMD
  else if (M <= 8) dispatch_gemm_q8_1_chunk<8>(m, xq, x_f32, 0, M, y, m.rows, scale, stream);
#else
  else if (M <= 8) dispatch_gemm_q8_1_chunk<8>(m, xq, x_f32, 0, M, y, m.rows, scale, stream);
#endif
  else if (m.qtype == GGML_Q6_K && (m.cols & 255) == 0 && m.rows > 512) {
    for (int32_t off = 0; off < M; off += 8) {
      const int32_t cnt = (M - off < 8) ? (M - off) : 8;
      dispatch_gemm_q8_1_chunk<8>(m, xq, x_f32, off, cnt, y, m.rows, scale, stream);
    }
  } else {
    for (int32_t off = 0; off < M; off += 4) {
      const int32_t cnt = (M - off < 4) ? (M - off) : 4;
      dispatch_gemm_q8_1_chunk<4>(m, xq, x_f32, off, cnt, y, m.rows, scale, stream);
    }
  }
}

template <int BM>
static inline void dispatch_dual_gemm_q8_1_chunk(
    const RawMatrixDesc& m0, float* y0,
    const RawMatrixDesc& m1, float* y1,
    Q8_1Mat xq, int32_t m_off, int32_t m_cnt, float scale, cudaStream_t stream) {
  const int tot_r = m0.rows + m1.rows;
  if (m0.qtype == GGML_Q6_K && (m0.cols & 255) == 0) {
    k_gemm_dual_q6k_hw16_q8_1<BM><<<(tot_r + 7) / 8, 128, 0, stream>>>(
        m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
        m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
        m0.cols, xq, m_off, m_cnt, scale);
    return;
  }
  constexpr int W = 8;
  const size_t q_mult = (xq.q_lo != nullptr) ? 2u : 1u;
  const size_t smem_bytes = static_cast<size_t>(BM) * (q_mult * m0.cols + (m0.cols >> 5) * sizeof(float2));
  auto run = [&](auto tag) {
    constexpr int32_t QT = decltype(tag)::value;
    k_gemm_dual_q8_1_typed<QT, W, BM><<<(tot_r + W - 1) / W, W * 32, smem_bytes, stream>>>(
        m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
        m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
        m0.cols, xq, m_off, m_cnt, scale);
  };
  if (m0.qtype == GGML_Q6_K) run(std::integral_constant<int32_t, GGML_Q6_K>{});
  else if (m0.qtype == GGML_Q8_0) run(std::integral_constant<int32_t, GGML_Q8_0>{});
}

static inline void dispatch_dual_gemm_q8_1_cuda(
    const RawMatrixDesc& m0, float* y0,
    const RawMatrixDesc& m1, float* y1,
    Q8_1Mat xq, const float* x_f32, int32_t M, float scale, cudaStream_t stream,
    cublasHandle_t cublas = nullptr, __half* d_fp16_w = nullptr, __half* d_fp16_x = nullptr,
    bool skip_x_conv = false, NVFP4Mat x_nv = {}, int32_t nvfp4_mma_min_m = 48,
    bool out_f16 = false, bool x_is_bf16 = false) {
  if (is_w3_qtype(m0.qtype) || is_w3_qtype(m1.qtype)) {
    dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream, cublas, d_fp16_w, d_fp16_x, skip_x_conv, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    const bool skip1 = (is_w3_qtype(m0.qtype) && is_w3_qtype(m1.qtype) && m0.cols == m1.cols);
    dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream, cublas, d_fp16_w, d_fp16_x, skip1, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    return;
  }
  if ((m0.qtype == GGML_FP8_MMA || m1.qtype == GGML_FP8_MMA) && M <= 32) {
    dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream, cublas, d_fp16_w, d_fp16_x, skip_x_conv, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    const bool skip1 = (m0.qtype == GGML_FP8_MMA && m1.qtype == GGML_FP8_MMA && m0.cols == m1.cols);
    dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream, cublas, d_fp16_w, d_fp16_x, skip1, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    return;
  }
#ifdef STRATA_HIP_AMD
  if (m0.qtype == GGML_BF16 && m1.qtype == GGML_BF16 && m0.cols == m1.cols) {
    if (M >= 1 && M <= 63 && m0.rows <= 64 && m1.rows <= 64 && m0.cols <= 3072 &&
        (m0.cols & 7) == 0 && !out_f16 && !x_is_bf16 && x_f32 != nullptr) {
      k_gemm_dual_bf16_f16in<true><<<m0.rows + m1.rows, 128, 0, stream>>>(
          m0.ptr, m0.rows, m0.row_bytes, y0, m1.ptr, m1.rows, m1.row_bytes, y1,
          m0.cols, x_f32, M, scale);
      return;
    }
    if (M >= 12) {
      dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream, cublas, d_fp16_w, d_fp16_x, skip_x_conv, x_nv, nvfp4_mma_min_m, false);
      dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream, cublas, d_fp16_w, d_fp16_x, true, x_nv, nvfp4_mma_min_m, false);
      return;
    }
  }
  if (m0.qtype == GGML_I4_H || m1.qtype == GGML_I4_H) {
    dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream, cublas, d_fp16_w, d_fp16_x, skip_x_conv, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    const bool skip1 = (m0.qtype == m1.qtype && m0.cols == m1.cols);
    dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream, cublas, d_fp16_w, d_fp16_x, skip1, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    return;
  }
  // Wave V18: Fused 1-launch Dual 0-LDS Bit-Exact NVFP4 Q8_B16 SUDOT4 (M = 1..5 default!)
  const bool v18_nv0 = strata_hip_v18_nvfp4_ok(m0, M, out_f16, d_fp16_x, x_f32);
  const bool v18_nv1 = strata_hip_v18_nvfp4_ok(m1, M, out_f16, d_fp16_x, x_f32);
  if (v18_nv0 && v18_nv1 && m0.cols == m1.cols) {
    const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(m0.cols) + 255u) & ~size_t(255u);
    int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
    _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
    if (!skip_x_conv) {
      const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (m0.cols >> 4) + 15) >> 4);
      if (x_is_bf16) k_rdna35_quant_to_q8_b16<false, true> <<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m0.cols);
      else           k_rdna35_quant_to_q8_b16<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, m0.cols);
    }
    const int tot_r = m0.rows + m1.rows;
    auto run_v18_dual = [&](auto bm_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      if (tot_r <= 2048) {
        k_rdna35_gemm_dual_nvfp4_sudot4_v18<BM, 4><<<(tot_r + 3) >> 2, 128, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0, m1.ptr, m1.rows, m1.row_bytes, y1,
            m0.cols, x_q, x_s, 0, M, scale);
      } else {
        k_rdna35_gemm_dual_nvfp4_sudot4_v18<BM, 8><<<(tot_r + 7) >> 3, 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0, m1.ptr, m1.rows, m1.row_bytes, y1,
            m0.cols, x_q, x_s, 0, M, scale);
      }
    };
    if      (M == 1) run_v18_dual(std::integral_constant<int, 1>{});
    else if (M == 2) run_v18_dual(std::integral_constant<int, 2>{});
    else if (M == 3) run_v18_dual(std::integral_constant<int, 3>{});
    else if (M == 4) run_v18_dual(std::integral_constant<int, 4>{});
    else if (M == 5) run_v18_dual(std::integral_constant<int, 5>{});
    else if (M == 6) run_v18_dual(std::integral_constant<int, 6>{});
    else if (M == 7) run_v18_dual(std::integral_constant<int, 7>{});
    else             run_v18_dual(std::integral_constant<int, 8>{});
    return;
  }
  const int32_t v17_nvfp4_dual_min_m = strata_hip_v17_nvfp4_min_m();
  const bool hip_nv0 = v18_nv0 || (m0.qtype == GGML_NVFP4 && d_fp16_x != nullptr && x_f32 != nullptr &&
                        ((M >= 48 && m0.q8_prefill_ptr != nullptr && (m0.cols & 127) == 0 && (m0.rows & 7) == 0) ||
                         (M >= v17_nvfp4_dual_min_m && M <= 47 && !out_f16 && (m0.cols & 63) == 0 && (m0.row_bytes & 15) == 0 && m0.rows >= 64)));
  const bool hip_nv1 = v18_nv1 || (m1.qtype == GGML_NVFP4 && d_fp16_x != nullptr && x_f32 != nullptr &&
                        ((M >= 48 && m1.q8_prefill_ptr != nullptr && (m1.cols & 127) == 0 && (m1.rows & 7) == 0) ||
                         (M >= v17_nvfp4_dual_min_m && M <= 47 && !out_f16 && (m1.cols & 63) == 0 && (m1.row_bytes & 15) == 0 && m1.rows >= 64)));
  if (hip_nv0 || hip_nv1) {
    dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream, cublas, d_fp16_w, d_fp16_x, skip_x_conv, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    const bool skip1 = (hip_nv0 && hip_nv1 && (v18_nv0 == v18_nv1) && m0.cols == m1.cols && m0.q8_prefill_i4h_blk == m1.q8_prefill_i4h_blk);
    dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream, cublas, d_fp16_w, d_fp16_x, skip1, x_nv, nvfp4_mma_min_m, out_f16, x_is_bf16);
    return;
  }
#else
  (void)out_f16; (void)x_is_bf16;
#endif
  if (((M >= 9 && (m0.rows >= 512 || m1.rows >= 512)) || M >= 12 ||
       (M >= nvfp4_mma_min_m && x_nv.q != nullptr)) &&
      (m0.qtype == GGML_NVFP4 || m1.qtype == GGML_NVFP4)) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    const bool dual_p6 = ((m0.p6_dense_active | m1.p6_dense_active) != 0u);
    if (M >= nvfp4_mma_min_m && x_nv.q != nullptr &&
        m0.qtype == GGML_NVFP4 && m1.qtype == GGML_NVFP4 &&
        m0.rows > 0 && m0.rows <= 64 && m1.rows > 0 && m1.rows <= 64 &&
        m0.cols == m1.cols && (dual_p6 ? ((m0.cols & 255) == 0) : ((m0.cols & 63) == 0)) &&
        (m0.row_bytes & 15) == 0 && (m1.row_bytes & 15) == 0) {
      if (dual_p6) {
        k_gemm_dual64_nvfp4_mma<true><<<(M + 63) / 64, 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0,
            m1.ptr, m1.rows, m1.row_bytes, y1,
            m0.cols, x_nv, M, scale,
            m0.p6_dense_active, m0.p6_dense_base_off, m0.uniform_s2,
            m1.p6_dense_active, m1.p6_dense_base_off, m1.uniform_s2);
      } else {
        k_gemm_dual64_nvfp4_mma<false><<<(M + 63) / 64, 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0,
            m1.ptr, m1.rows, m1.row_bytes, y1,
            m0.cols, x_nv, M, scale,
            0u, 0u, m0.uniform_s2, 0u, 0u, m1.uniform_s2);
      }
      return;
    }
    if (M >= 256 && x_nv.q != nullptr &&
        m0.qtype == GGML_NVFP4 && m1.qtype == GGML_NVFP4 &&
        m0.cols == m1.cols && (m0.cols & 255) == 0 &&
        m0.rows >= 128 && m1.rows >= 128 && (m0.rows & 3) == 0 && (m1.rows & 3) == 0 &&
        (m0.row_bytes & 15) == 0 && (m1.row_bytes & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(m0.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(m1.ptr) & 15) == 0) {
      const int gx = ((m0.rows + 127) / 128) + ((m1.rows + 127) / 128);
      if (dual_p6) {
        k_gemm_nvfp4_128x128<true, false, true><<<dim3(gx, (M + 127) / 128), 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0, nullptr,
            m1.ptr, m1.rows, m1.row_bytes, y1, nullptr,
            m0.cols, x_nv, M, scale,
            m0.p6_dense_active, m0.p6_dense_base_off, m0.uniform_s2,
            m1.p6_dense_active, m1.p6_dense_base_off, m1.uniform_s2);
      } else {
        k_gemm_nvfp4_128x128<true, false, false><<<dim3(gx, (M + 127) / 128), 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0, nullptr,
            m1.ptr, m1.rows, m1.row_bytes, y1, nullptr,
            m0.cols, x_nv, M, scale,
            0u, 0u, m0.uniform_s2, 0u, 0u, m1.uniform_s2);
      }
      return;
    }
#endif
    dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream, cublas, d_fp16_w, d_fp16_x, skip_x_conv, x_nv, nvfp4_mma_min_m);
#ifdef STRATA_HIP_AMD
    const bool skip1 = (m0.qtype == m1.qtype);
#else
    const bool skip1 = (m0.qtype == m1.qtype && m0.qtype != GGML_NVFP4);
#endif
    dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream, cublas, d_fp16_w, d_fp16_x, skip1, x_nv, nvfp4_mma_min_m);
    return;
  }
  if (M >= 12 && cublas && d_fp16_w && d_fp16_x && x_f32) {
    dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream, cublas, d_fp16_w, d_fp16_x, skip_x_conv, x_nv, nvfp4_mma_min_m);
#ifdef STRATA_HIP_AMD
    const bool skip1 = (m0.qtype == m1.qtype);
#else
    const bool skip1 = (m0.qtype == m1.qtype && m0.qtype != GGML_NVFP4);
#endif
    dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream, cublas, d_fp16_w, d_fp16_x, skip1, x_nv, nvfp4_mma_min_m);
    return;
  }
  if (m0.qtype == GGML_NVFP4 && m1.qtype == GGML_NVFP4 && (m0.rows + m1.rows) > 512) {
    constexpr int W = 8;
    const int tot_r = m0.rows + m1.rows;
    const bool dual_p6 = ((m0.p6_dense_active | m1.p6_dense_active) != 0u);
    const bool use_cp2 =
        ((m0.rows & 7) == 0 && (m1.rows & 7) == 0 && m0.cols <= 2560 &&
         (!dual_p6 || (m0.cols & 255) == 0) &&
         m0.row_bytes <= 1456 && m0.row_bytes == m1.row_bytes && (m0.row_bytes & 15) == 0 &&
         (reinterpret_cast<uintptr_t>(m0.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(m1.ptr) & 15) == 0);
    auto run_nv = [&](auto bm_tag, int32_t off, int32_t cnt) {
      constexpr int BM = decltype(bm_tag)::value;
#ifdef STRATA_HIP_AMD
      if ((m0.cols & 31) == 0 && (m0.row_bytes & 15) == 0 && (m1.row_bytes & 15) == 0 &&
          (reinterpret_cast<uintptr_t>(m0.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(m1.ptr) & 15) == 0) {
        k_rdna35_gemm_dual_nvfp4_fdot2<BM><<<(tot_r + 7) / 8, 256, 0, stream>>>(
            m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
            m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
            m0.cols, x_f32, off, cnt, scale);
        return;
      }
#else
      if constexpr (BM <= 5) {
        if (use_cp2 && m0.cols <= 2048 && m0.row_bytes <= 1168 && m1.row_bytes <= 1168) {
          const size_t dyn_smem = (BM == 1) ? 0u : static_cast<size_t>(2 * 8 * 1168 + BM * 4 * 16 * 33 * 4);
          if (BM == 1 || static_cast<int32_t>(dyn_smem) <= strata_cuda_max_optin_smem()) {
            const int32_t sms = strata_cuda_num_sms();
            const int n_tiles = tot_r >> 3;
            const int g = (sms >= 80) ? strata_balanced_grid(n_tiles, ((BM == 1) ? 3 : 2) * sms)
                                      : ((n_tiles < 2 * sms) ? n_tiles : (2 * sms));
            if (dual_p6) {
              k_gemm_dual_nvfp4_cp2_2560<BM, 1168, 4, true><<<g, 256, dyn_smem, stream>>>(
                  m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
                  m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
                  m0.cols, x_f32, off, cnt, scale,
                  m0.p6_dense_active, m0.p6_dense_base_off, m0.uniform_s2,
                  m1.p6_dense_active, m1.p6_dense_base_off, m1.uniform_s2);
            } else {
              k_gemm_dual_nvfp4_cp2_2560<BM, 1168, 4, false><<<g, 256, dyn_smem, stream>>>(
                  m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
                  m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
                  m0.cols, x_f32, off, cnt, scale,
                  0u, 0u, m0.uniform_s2, 0u, 0u, m1.uniform_s2);
            }
            return;
          }
        }
        const size_t dyn_smem = (BM == 1) ? 0u : static_cast<size_t>(2 * 8 * 1456 + BM * 5 * 16 * 33 * 4);
        if (use_cp2 && (BM == 1 || static_cast<int32_t>(dyn_smem) <= strata_cuda_max_optin_smem())) {
          const int32_t sms = strata_cuda_num_sms();
          const int n_tiles = tot_r >> 3;
          const int g = (sms >= 80) ? strata_balanced_grid(n_tiles, ((BM == 1) ? 3 : 2) * sms)
                                    : ((n_tiles < sms) ? n_tiles : sms);
          if (dual_p6) {
            k_gemm_dual_nvfp4_cp2_2560<BM, 1456, 5, true><<<g, 256, dyn_smem, stream>>>(
                m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
                m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
                m0.cols, x_f32, off, cnt, scale,
                m0.p6_dense_active, m0.p6_dense_base_off, m0.uniform_s2,
                m1.p6_dense_active, m1.p6_dense_base_off, m1.uniform_s2);
          } else {
            k_gemm_dual_nvfp4_cp2_2560<BM, 1456, 5, false><<<g, 256, dyn_smem, stream>>>(
                m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
                m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
                m0.cols, x_f32, off, cnt, scale,
                0u, 0u, m0.uniform_s2, 0u, 0u, m1.uniform_s2);
          }
          return;
        }
      }
#endif
      (void)use_cp2;
      constexpr int R_PER_CTA = (BM <= 5) ? 16 : 8;
      k_gemm_dual_nvfp4_f32<W, BM><<<(tot_r + R_PER_CTA - 1) / R_PER_CTA, W * 32, 0, stream>>>(
          m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows,
          m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows,
          m0.cols, x_f32, off, cnt, scale,
          m0.p6_dense_active, m0.p6_dense_base_off, m0.uniform_s2,
          m1.p6_dense_active, m1.p6_dense_base_off, m1.uniform_s2);
    };
    if (M == 1)      run_nv(std::integral_constant<int, 1>{}, 0, 1);
    else if (M == 2) run_nv(std::integral_constant<int, 2>{}, 0, 2);
    else if (M == 3) run_nv(std::integral_constant<int, 3>{}, 0, 3);
    else if (M == 4) run_nv(std::integral_constant<int, 4>{}, 0, 4);
    else if (M == 5) run_nv(std::integral_constant<int, 5>{}, 0, 5);
    else if (M == 8) run_nv(std::integral_constant<int, 8>{}, 0, 8);
    else {
      for (int32_t off = 0; off < M; off += 4) {
        const int32_t cnt = (M - off < 4) ? (M - off) : 4;
        run_nv(std::integral_constant<int, 4>{}, off, cnt);
      }
    }
    return;
  }
  const size_t q_mult = (xq.q_lo != nullptr) ? 2u : 1u;
  const size_t row_smem = q_mult * m0.cols + (m0.cols >> 5) * sizeof(float2);
  if (m0.qtype == m1.qtype && (m0.qtype == GGML_Q6_K || m0.qtype == GGML_Q8_0) && 5u * row_smem <= 40960u) {
    if (M == 1)      dispatch_dual_gemm_q8_1_chunk<1>(m0, y0, m1, y1, xq, 0, 1, scale, stream);
    else if (M == 2) dispatch_dual_gemm_q8_1_chunk<2>(m0, y0, m1, y1, xq, 0, 2, scale, stream);
    else if (M == 3) dispatch_dual_gemm_q8_1_chunk<3>(m0, y0, m1, y1, xq, 0, 3, scale, stream);
    else if (M == 4) dispatch_dual_gemm_q8_1_chunk<4>(m0, y0, m1, y1, xq, 0, 4, scale, stream);
    else if (M == 5) dispatch_dual_gemm_q8_1_chunk<5>(m0, y0, m1, y1, xq, 0, 5, scale, stream);
    else if (M <= 8 && (m0.qtype == GGML_Q6_K || 8u * row_smem <= 40960u)) {
      dispatch_dual_gemm_q8_1_chunk<8>(m0, y0, m1, y1, xq, 0, M, scale, stream);
    } else {
      for (int32_t off = 0; off < M; off += 4) {
        const int32_t cnt = (M - off < 4) ? (M - off) : 4;
        dispatch_dual_gemm_q8_1_chunk<4>(m0, y0, m1, y1, xq, off, cnt, scale, stream);
      }
    }
    return;
  }
  if ((m0.qtype == GGML_F32 || m0.qtype == GGML_BF16) && m0.qtype == m1.qtype && scale == 1.0f && (m0.rows + m1.rows) <= 512) {
    const int tot_r = m0.rows + m1.rows;
    auto run_dual_fp = [&](auto qt_tag) {
      constexpr int32_t QT = decltype(qt_tag)::value;
      if (M == 1)      k_gemm_dual_f32_small<QT, 1><<<tot_r, 256, 0, stream>>>(m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows, m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows, m0.cols, x_f32, 0, 1);
      else if (M == 2) k_gemm_dual_f32_small<QT, 2><<<tot_r, 256, 0, stream>>>(m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows, m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows, m0.cols, x_f32, 0, 2);
      else if (M == 3) k_gemm_dual_f32_small<QT, 3><<<tot_r, 256, 0, stream>>>(m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows, m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows, m0.cols, x_f32, 0, 3);
      else if (M == 4) k_gemm_dual_f32_small<QT, 4><<<tot_r, 256, 0, stream>>>(m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows, m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows, m0.cols, x_f32, 0, 4);
      else if (M == 5) k_gemm_dual_f32_small<QT, 5><<<tot_r, 256, 0, stream>>>(m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows, m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows, m0.cols, x_f32, 0, 5);
      else if (M <= 8) k_gemm_dual_f32_small<QT, 8><<<tot_r, 256, 0, stream>>>(m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows, m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows, m0.cols, x_f32, 0, M);
      else {
        for (int32_t off = 0; off < M; off += 4) {
          const int32_t cnt = (M - off < 4) ? (M - off) : 4;
          k_gemm_dual_f32_small<QT, 4><<<tot_r, 256, 0, stream>>>(m0.ptr, m0.rows, m0.row_bytes, y0, m0.rows, m1.ptr, m1.rows, m1.row_bytes, y1, m1.rows, m0.cols, x_f32, off, cnt);
        }
      }
    };
    if (m0.qtype == GGML_F32) run_dual_fp(std::integral_constant<int32_t, GGML_F32>{});
    else                      run_dual_fp(std::integral_constant<int32_t, GGML_BF16>{});
    return;
  }
  dispatch_gemm_q8_1_cuda(m0, xq, x_f32, M, y0, scale, stream);
  dispatch_gemm_q8_1_cuda(m1, xq, x_f32, M, y1, scale, stream);
}

// [W8-A] Host dispatcher for fused 3/4-way 2-stage cp.async NVFP4 (+ optional BF16 tail) GEMV (M=1..8, cols <= 2560)
static inline bool dispatch_quad_nvfp4_cp2_cuda(
    const RawMatrixDesc& m0, float* y0,
    const RawMatrixDesc& m1, float* y1,
    const RawMatrixDesc* m2, float* y2,
    const RawMatrixDesc* m3, float* y3,
    const float* x_f32, int32_t M, float scale, cudaStream_t stream) {
#ifdef STRATA_HIP_AMD
  (void)m0; (void)y0; (void)m1; (void)y1; (void)m2; (void)y2; (void)m3; (void)y3;
  (void)x_f32; (void)M; (void)scale; (void)stream;
  return false;
#else
  if (strata_no_w8_gdn_fuse() || M < 1 || M > 8 || x_f32 == nullptr) return false;
  if (m0.qtype != GGML_NVFP4 || m1.qtype != GGML_NVFP4) return false;
  const int32_t cols = m0.cols;
  if (m1.cols != cols || cols <= 768 || cols > 2560) return false;
  if ((m0.rows & 7) != 0 || (m1.rows & 7) != 0 || m0.rows <= 0 || m1.rows <= 0) return false;
  if ((m0.row_bytes & 15) != 0 || (m1.row_bytes & 15) != 0 || m0.row_bytes > 1456 || m1.row_bytes > 1456) return false;
  if ((reinterpret_cast<uintptr_t>(m0.ptr) & 15) != 0 || (reinterpret_cast<uintptr_t>(m1.ptr) & 15) != 0) return false;

  bool tail_bf16 = false;
  if (m2 != nullptr || m3 != nullptr) {
    if (m2 != nullptr && m3 != nullptr && m2->qtype == GGML_BF16 && m3->qtype == GGML_BF16) {
      tail_bf16 = true;
      if (m2->cols != cols || m3->cols != cols) return false;
      if ((m2->rows & 7) != 0 || (m3->rows & 7) != 0 || m2->rows <= 0 || m3->rows <= 0) return false;
      if (m2->row_bytes != cols * 2 || m3->row_bytes != cols * 2 || (m2->row_bytes & 15) != 0) return false;
      if ((reinterpret_cast<uintptr_t>(m2->ptr) & 15) != 0 || (reinterpret_cast<uintptr_t>(m3->ptr) & 15) != 0) return false;
    } else {
      if (m2 != nullptr) {
        if (m2->qtype != GGML_NVFP4 || m2->cols != cols || (m2->rows & 7) != 0 || m2->rows <= 0 ||
            (m2->row_bytes & 15) != 0 || m2->row_bytes > 1456 || (reinterpret_cast<uintptr_t>(m2->ptr) & 15) != 0) return false;
      }
      if (m3 != nullptr) {
        if (m3->qtype != GGML_NVFP4 || m3->cols != cols || (m3->rows & 7) != 0 || m3->rows <= 0 ||
            (m3->row_bytes & 15) != 0 || m3->row_bytes > 1456 || (reinterpret_cast<uintptr_t>(m3->ptr) & 15) != 0) return false;
      }
    }
  }

  const uint8_t p6_a0 = m0.p6_dense_active, p6_b0 = m0.p6_dense_base_off;
  const uint8_t p6_a1 = m1.p6_dense_active, p6_b1 = m1.p6_dense_base_off;
  const uint8_t p6_a2 = (!tail_bf16 && m2) ? m2->p6_dense_active : 0u;
  const uint8_t p6_b2 = (!tail_bf16 && m2) ? m2->p6_dense_base_off : 0u;
  const uint8_t p6_a3 = (!tail_bf16 && m3) ? m3->p6_dense_active : 0u;
  const uint8_t p6_b3 = (!tail_bf16 && m3) ? m3->p6_dense_base_off : 0u;
  const bool any_p6 = ((p6_a0 | p6_a1 | p6_a2 | p6_a3) != 0u);
  if (any_p6 && (cols & 255) != 0) return false;

  const bool is_2k =
      (cols <= 2048 && m0.row_bytes <= 1168 && m1.row_bytes <= 1168 &&
       (tail_bf16 || !m2 || m2->row_bytes <= 1168) &&
       (tail_bf16 || !m3 || m3->row_bytes <= 1168));
  const int max_rb = is_2k ? 1168 : 1456;
  const int max_kt = is_2k ? 4 : 5;
  const int max_bm = (M <= 5) ? M : 4;
  if (max_bm > 1) {
    const int32_t need_smem = 2 * 8 * max_rb + max_bm * max_kt * 16 * 33 * 4;
    if (need_smem > strata_cuda_max_optin_smem()) return false;
  }

  const int32_t tot_r = m0.rows + m1.rows + (m2 ? m2->rows : 0) + (m3 ? m3->rows : 0);
  const int n_tiles = tot_r >> 3;
  const int32_t sms = strata_cuda_num_sms();
  const uint8_t* w2p = m2 ? m2->ptr : nullptr; const int32_t r2 = m2 ? m2->rows : 0, rb2 = m2 ? m2->row_bytes : 0;
  const uint8_t* w3p = m3 ? m3->ptr : nullptr; const int32_t r3 = m3 ? m3->rows : 0, rb3 = m3 ? m3->row_bytes : 0;
  const float us2_0 = m0.uniform_s2, us2_1 = m1.uniform_s2;
  const float us2_2 = (!tail_bf16 && m2) ? m2->uniform_s2 : 0.0f;
  const float us2_3 = (!tail_bf16 && m3) ? m3->uniform_s2 : 0.0f;

  auto launch_quad = [&](auto bm_tag, auto rb_tag, auto kt_tag, auto p6_tag, auto bf_tag, int32_t off, int32_t cnt) {
    constexpr int BM = decltype(bm_tag)::value;
    constexpr int MRB = decltype(rb_tag)::value;
    constexpr int MKT = decltype(kt_tag)::value;
    constexpr bool P6 = decltype(p6_tag)::value;
    constexpr bool TBF = decltype(bf_tag)::value;
    const size_t dyn_smem = (BM == 1) ? 0u : static_cast<size_t>(2 * 8 * MRB + BM * MKT * 16 * 33 * 4);
    const int g = (sms >= 80)
        ? strata_balanced_grid(n_tiles, ((BM == 1) ? 3 : 2) * sms)
        : ((MRB <= 1168 || BM == 1) ? ((n_tiles < 2 * sms) ? n_tiles : (2 * sms))
                                    : ((n_tiles < sms) ? n_tiles : sms));
    strata_launch_pdl(
        k_gemm_quad_nvfp4_cp2<BM, MRB, MKT, P6, TBF>, dim3(g), dim3(256), dyn_smem, stream,
        m0.ptr, m0.rows, m0.row_bytes, y0,
        m1.ptr, m1.rows, m1.row_bytes, y1,
        w2p, r2, rb2, y2,
        w3p, r3, rb3, y3,
        cols, x_f32, off, cnt, scale,
        p6_a0, p6_b0, us2_0, p6_a1, p6_b1, us2_1,
        p6_a2, p6_b2, us2_2, p6_a3, p6_b3, us2_3,
        strata_moe_ef_flag());
  };
  auto run_chunk = [&](auto bm_tag, int32_t off, int32_t cnt) {
    auto d_bf = [&](auto rb_tag, auto kt_tag, auto p6_tag) {
      if (tail_bf16) launch_quad(bm_tag, rb_tag, kt_tag, p6_tag, std::integral_constant<bool, true>{},  off, cnt);
      else           launch_quad(bm_tag, rb_tag, kt_tag, p6_tag, std::integral_constant<bool, false>{}, off, cnt);
    };
    auto d_p6 = [&](auto rb_tag, auto kt_tag) {
      if (any_p6) d_bf(rb_tag, kt_tag, std::integral_constant<bool, true>{});
      else        d_bf(rb_tag, kt_tag, std::integral_constant<bool, false>{});
    };
    if (is_2k) d_p6(std::integral_constant<int, 1168>{}, std::integral_constant<int, 4>{});
    else       d_p6(std::integral_constant<int, 1456>{}, std::integral_constant<int, 5>{});
  };
  if      (M == 1) run_chunk(std::integral_constant<int, 1>{}, 0, 1);
  else if (M == 2) run_chunk(std::integral_constant<int, 2>{}, 0, 2);
  else if (M == 3) run_chunk(std::integral_constant<int, 3>{}, 0, 3);
  else if (M == 4) run_chunk(std::integral_constant<int, 4>{}, 0, 4);
  else if (M == 5) run_chunk(std::integral_constant<int, 5>{}, 0, 5);
  else {
    run_chunk(std::integral_constant<int, 4>{}, 0, 4);
    const int rem = M - 4;
    if      (rem == 1) run_chunk(std::integral_constant<int, 1>{}, 4, 1);
    else if (rem == 2) run_chunk(std::integral_constant<int, 2>{}, 4, 2);
    else if (rem == 3) run_chunk(std::integral_constant<int, 3>{}, 4, 3);
    else               run_chunk(std::integral_constant<int, 4>{}, 4, 4);
  }
  return true;
#endif
}


}  // namespace strata
#endif  // STRATA_GPU
