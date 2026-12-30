// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Domain 5: qwen_lmhead.cu — Argmax stage 1/2, top1_prob, gather_rows_u8,
// final lm_head dispatch (lm_mode 1/2/3/5/7), shortlist + LSE merge, cert-skip,
// can_use_fused_lm_plain, and [W8-C] DFlash2 teacher dequant/top-K kernels.
// Original strata_qwen38_flash.cu ranges:
//   L7430-L7661, L23980-L24594, L26352-L26367, L41854-L42131.

#ifdef QWEN_FLASH_SEC_LMHEAD_KERNELS
#ifdef STRATA_GPU

// 2-stage parallel exact deterministic argmax (+ optional top-2 & pruned draft vocab_map) over M rows (~15 us!)
static constexpr int kArgmaxBlocks = 64;

__device__ __forceinline__ bool argmax_better(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void argmax_insert_top2(
    float& v1, int32_t& i1, float& v2, int32_t& i2, float cv, int32_t ci) {
  if (ci == i1) return;
  if (argmax_better(cv, ci, v1, i1)) {
    v2 = v1; i2 = i1;
    v1 = cv; i1 = ci;
  } else if (ci != i2 && argmax_better(cv, ci, v2, i2)) {
    v2 = cv; i2 = ci;
  }
}

__global__ __launch_bounds__(256)
void k_argmax_stage1_batch(const float* __restrict__ logits, int32_t vocab,
                           float* __restrict__ part_val, int32_t* __restrict__ part_idx,
                           float* __restrict__ part_val2 = nullptr, int32_t* __restrict__ part_idx2 = nullptr) {
  const int m = blockIdx.y;
  const float* lm = logits + static_cast<size_t>(m) * vocab;
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  __shared__ float s_val2[256];
  __shared__ int32_t s_idx2[256];
  const int tid = threadIdx.x;
  const int gid = blockIdx.x * 256 + tid;
  const int stride = gridDim.x * 256;
  const bool want2 = (part_val2 != nullptr);
  float best_v = -1e38f;
  int32_t best_i = vocab;
  float best_v2 = -1e38f;
  int32_t best_i2 = vocab + 1;
  if (want2) {
    for (int i = gid; i < vocab; i += stride) {
      argmax_insert_top2(best_v, best_i, best_v2, best_i2, __ldg(lm + i), i);
    }
  } else {
    for (int i = gid; i < vocab; i += stride) {
      const float v = __ldg(lm + i);
      if (argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  if (want2) {
    s_val2[tid] = best_v2;
    s_idx2[tid] = best_i2;
  }
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      if (want2) {
        float v1 = s_val[tid], v2 = s_val2[tid];
        int32_t i1 = s_idx[tid], i2 = s_idx2[tid];
        argmax_insert_top2(v1, i1, v2, i2, s_val[tid + s], s_idx[tid + s]);
        argmax_insert_top2(v1, i1, v2, i2, s_val2[tid + s], s_idx2[tid + s]);
        s_val[tid] = v1; s_idx[tid] = i1;
        s_val2[tid] = v2; s_idx2[tid] = i2;
      } else {
        const float ov = s_val[tid + s];
        const int32_t oi = s_idx[tid + s];
        if (argmax_better(ov, oi, s_val[tid], s_idx[tid])) {
          s_val[tid] = ov; s_idx[tid] = oi;
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    part_val[m * kArgmaxBlocks + blockIdx.x] = s_val[0];
    part_idx[m * kArgmaxBlocks + blockIdx.x] = s_idx[0];
    if (want2) {
      part_val2[m * kArgmaxBlocks + blockIdx.x] = s_val2[0];
      part_idx2[m * kArgmaxBlocks + blockIdx.x] = s_idx2[0];
    }
  }
}

__global__ __launch_bounds__(64)
void k_argmax_stage2_batch(const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
                           int32_t* __restrict__ out_toks,
                           const int32_t* __restrict__ vocab_map = nullptr,
                           const float* __restrict__ part_val2 = nullptr,
                           const int32_t* __restrict__ part_idx2 = nullptr,
                           int32_t* __restrict__ out_toks2 = nullptr) {
  const int m = blockIdx.y;
  __shared__ float s_val[64];
  __shared__ int32_t s_idx[64];
  __shared__ float s_val2[64];
  __shared__ int32_t s_idx2[64];
  const int tid = threadIdx.x;
  const bool want2 = (part_val2 != nullptr && out_toks2 != nullptr);
  s_val[tid] = part_val[m * kArgmaxBlocks + tid];
  s_idx[tid] = part_idx[m * kArgmaxBlocks + tid];
  if (want2) {
    s_val2[tid] = part_val2[m * kArgmaxBlocks + tid];
    s_idx2[tid] = part_idx2[m * kArgmaxBlocks + tid];
  }
  __syncthreads();
  for (int s = 32; s > 0; s >>= 1) {
    if (tid < s) {
      if (want2) {
        float v1 = s_val[tid], v2 = s_val2[tid];
        int32_t i1 = s_idx[tid], i2 = s_idx2[tid];
        argmax_insert_top2(v1, i1, v2, i2, s_val[tid + s], s_idx[tid + s]);
        argmax_insert_top2(v1, i1, v2, i2, s_val2[tid + s], s_idx2[tid + s]);
        s_val[tid] = v1; s_idx[tid] = i1;
        s_val2[tid] = v2; s_idx2[tid] = i2;
      } else {
        const float ov = s_val[tid + s];
        const int32_t oi = s_idx[tid + s];
        if (argmax_better(ov, oi, s_val[tid], s_idx[tid])) {
          s_val[tid] = ov; s_idx[tid] = oi;
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    const int32_t raw1 = s_idx[0];
    out_toks[m] = vocab_map ? vocab_map[raw1] : raw1;
    if (want2) {
      const int32_t raw2 = (s_val2[0] > -1e37f) ? s_idx2[0] : raw1;
      out_toks2[m] = vocab_map ? vocab_map[raw2] : raw2;
    }
  }
}

// Compute top-1 softmax probability for a single row [vocab] using exact max from part_val[0..63]
// (1024 thr float4 -> ~14 us, works seamlessly with pruned draft vocab_map!)
__global__ __launch_bounds__(1024)
void k_top1_prob_single(const float* __restrict__ logits, int32_t vocab,
                        const float* __restrict__ part_val, float* __restrict__ out_prob) {
  __shared__ float smem[32];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (wid == 0) {
    float mv = fmaxf(part_val[lane], part_val[lane + 32]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, off));
    if (lane == 0) smem[0] = mv;
  }
  __syncthreads();
  const float max_v = smem[0];
  float sum = 0.0f;
  const int v4 = vocab >> 2;
  const float4* l4 = reinterpret_cast<const float4*>(logits);
  for (int i = threadIdx.x; i < v4; i += 1024) {
    const float4 v = __ldg(l4 + i);
    float d0 = v.x - max_v, d1 = v.y - max_v, d2 = v.z - max_v, d3 = v.w - max_v;
    if (d0 > -20.0f) sum += __expf(d0);
    if (d1 > -20.0f) sum += __expf(d1);
    if (d2 > -20.0f) sum += __expf(d2);
    if (d3 > -20.0f) sum += __expf(d3);
  }
  for (int i = (v4 << 2) + threadIdx.x; i < vocab; i += 1024) {
    const float d = __ldg(logits + i) - max_v;
    if (d > -20.0f) sum += __expf(d);
  }
  sum = warp_reduce_sum(sum);
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  if (wid == 0) {
    float tot = warp_reduce_sum(smem[lane]);
    if (lane == 0) *out_prob = 1.0f / fmaxf(tot, 1.0f);
  }
}

// V12 Batched top-1 softmax probability for B rows [B, vocab] using exact max from part_val[B, 64] (~15 us for B=4!)
__global__ __launch_bounds__(1024)
void k_top1_prob_batch(const float* __restrict__ logits, int32_t vocab,
                       const float* __restrict__ part_val, float* __restrict__ out_prob) {
  __shared__ float smem[32];
  const int b = blockIdx.x;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* pv = part_val + static_cast<size_t>(b) * kArgmaxBlocks;
  if (wid == 0) {
    float mv = fmaxf(pv[lane], pv[lane + 32]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, off));
    if (lane == 0) smem[0] = mv;
  }
  __syncthreads();
  const float max_v = smem[0];
  float sum = 0.0f;
  const float* row = logits + static_cast<size_t>(b) * vocab;
  const int v4 = vocab >> 2;
  const float4* l4 = reinterpret_cast<const float4*>(row);
  for (int i = threadIdx.x; i < v4; i += 1024) {
    const float4 v = __ldg(l4 + i);
    const float d0 = v.x - max_v, d1 = v.y - max_v, d2 = v.z - max_v, d3 = v.w - max_v;
    if (d0 > -20.0f) sum += __expf(d0);
    if (d1 > -20.0f) sum += __expf(d1);
    if (d2 > -20.0f) sum += __expf(d2);
    if (d3 > -20.0f) sum += __expf(d3);
  }
  for (int i = (v4 << 2) + threadIdx.x; i < vocab; i += 1024) {
    const float d = __ldg(row + i) - max_v;
    if (d > -20.0f) sum += __expf(d);
  }
  sum = warp_reduce_sum(sum);
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  if (wid == 0) {
    float tot = warp_reduce_sum(smem[lane]);
    if (lane == 0) out_prob[b] = 1.0f / fmaxf(tot, 1.0f);
  }
}

// V8 Level 1: Gather selected rows of raw quantized lm_head into contiguous pruned draft lm_head
__global__ __launch_bounds__(256)
void k_gather_rows_u8(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                      const int32_t* __restrict__ row_map, int32_t n_rows, int32_t row_bytes) {
  const int r = blockIdx.x;
  if (r >= n_rows) return;
  const int32_t src_r = row_map[r];
  const uint8_t* sp = src + static_cast<size_t>(src_r) * row_bytes;
  uint8_t* dp = dst + static_cast<size_t>(r) * row_bytes;
  if ((row_bytes & 3) == 0) {
    const int rb4 = row_bytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(sp);
    uint32_t* d4 = reinterpret_cast<uint32_t*>(dp);
    for (int i = threadIdx.x; i < rb4; i += 256) d4[i] = s4[i];
  } else {
    for (int i = threadIdx.x; i < row_bytes; i += 256) dp[i] = sp[i];
  }
}

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_LMHEAD_KERNELS

#ifdef QWEN_FLASH_SEC_LMHEAD_FWD
#ifdef STRATA_GPU
    // Save layer-47 output d_res_hc -> d_mtp_rin when MTP is enabled!
    if (save_mtp_rin && has_mtp && d_mtp_rin) {
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin, d_res_hc,
                                 static_cast<size_t>(M) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }

    // Full-Prompt-Hit Zero-Layer Resume: cache final hidden row [hc_dim] (~64 KiB)
    // on EVERY single-seq or slot-0 prefill chunk (BEFORE lm_mode == 2 early return; 100% graph-safe!).
    if (d_single_last_res_hc != nullptr && M >= 1) {
      if (!batch_seqs) {
        CUDA_CHECK(cudaMemcpyAsync(d_single_last_res_hc,
                                   d_res_hc + static_cast<size_t>(M - 1) * hc_dim,
                                   static_cast<size_t>(hc_dim) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        single_last_res_hc_valid = true;
        if (lm_mode == 2) single_last_argmax_tok = -1;
      } else if (is_any_batch_prefill && h_bp_slot_ids != nullptr && h_bp_tok_off != nullptr) {
        for (int32_t bi = 0; bi < B_seqs; ++bi) {
          if (h_bp_slot_ids[bi] == 0) {
            const int32_t last_row = h_bp_tok_off[bi + 1] - 1;
            if (last_row >= 0 && last_row < M) {
              CUDA_CHECK(cudaMemcpyAsync(d_single_last_res_hc,
                                         d_res_hc + static_cast<size_t>(last_row) * hc_dim,
                                         static_cast<size_t>(hc_dim) * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream));
              single_last_res_hc_valid = true;
              if (lm_mode == 2) single_last_argmax_tok = -1;
            }
            break;
          }
        }
      }
    }

    if (lm_mode == 2) {
      if (df2_ovl_launched) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_df2_ovl_done, 0));
        df2_ovl_launched = false;
        df2_preproj_launched = false;
      } else if (df2_preproj_launched) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_df2_preproj_done, 0));
        df2_preproj_launched = false;
      }
      if (prof_on) {
        prof_finish_async();
        int32_t cur_pos0 = 0;
        CUDA_CHECK(cudaMemcpy(&cur_pos0, d_step_pos, sizeof(int32_t), cudaMemcpyDeviceToHost));
        const double tot = p_ple + p_hc + p_gdn_p + p_gdn_r + p_att_p + p_qsa_p + p_qsa_sc + p_qsa_tk + p_att_f + p_moe_rt + p_moe_gu + p_moe_dn + p_shexp + p_comb;
        fprintf(stderr,
                "[STRATA-PROF] pos0=%d M=%d total=%.1fms (%.1f tok/s) | ple=%.1f hc=%.1f gdn_p=%.1f gdn_r=%.1f att_p=%.1f qsa_p=%.1f qsa_sc=%.1f qsa_tk=%.1f att_f=%.1f moe_rt=%.1f moe_gu=%.1f moe_dn=%.1f shexp=%.1f comb=%.1f\n",
                cur_pos0, M, tot, (tot > 1e-3 ? static_cast<double>(M) * 1000.0 / tot : 0.0),
                p_ple, p_hc, p_gdn_p, p_gdn_r, p_att_p, p_qsa_p, p_qsa_sc, p_qsa_tk, p_att_f, p_moe_rt, p_moe_gu, p_moe_dn, p_shexp, p_comb);
        if (!prof_async) {
          CUDA_CHECK(cudaEventDestroy(pev_a));
          CUDA_CHECK(cudaEventDestroy(pev_b));
        }
      }
      return;  // skip head on non-final prefill chunks
    }

    if (lm_mode == 1) {
      // Final token ONLY (prefill last chunk): run hc_head + lm_head on row M-1 only!
      const float* last_res = d_res_hc + static_cast<size_t>(M - 1) * hc_dim;
      bool hip_m1_head_fwht = false;
      bool head_mixed_e4m3_ready = false;
#ifdef STRATA_HIP_AMD
      if (!try_launch_rdna35_hc_mix_i4h(last_res, hc_head_norm, hc_head_down_i4h, hc_head_up_i4h, nullptr, 1,
                                        false, false, false, false, nullptr, true, nullptr, false, nullptr, false,
                                        &hip_m1_head_fwht))
#endif
      launch_hc_mix_batch(last_res, hc_head_norm, hc_head_down, hc_head_up, nullptr, 1,
                          false, false, false, false, nullptr, false, true, false, nullptr,
                          nullptr, nullptr, nullptr, nullptr, nullptr, false, false, -1, false,
                          false, nullptr, &head_mixed_e4m3_ready, false, false, nullptr, false, false,
                          false, nullptr, hc_head_up_soa_ptr);
      const bool skip_lm_x = ((lm_head.qtype == GGML_I4_H && hip_m1_head_fwht) || (head_mixed_e4m3_ready && is_w3_qtype(lm_head.qtype)));
      // [Wave 12 / W12-A] Prefill final token (lm_mode == 1) always uses exact full 248K lm_head
      // (<0.05% of prefill latency, guarantees 0.0% OOV on token #0 of needle/arithmetic/JSON!).
      if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head.qtype)) launch_quant_q8_1(d_mixed, q_mixed, H, 1);  // [W7-A]
      dispatch_gemm_q8_1_cuda(lm_head, q_mixed, d_mixed, 1, d_logits, 1.0f, stream, nullptr, nullptr, d_fp16_x, skip_lm_x);
      k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, 1), 256, 0, stream>>>(d_logits, cfg.vocab, d_argmax_val, d_argmax_idx);
      k_argmax_stage2_batch<<<dim3(1, 1), kArgmaxBlocks, 0, stream>>>(d_argmax_val, d_argmax_idx, d_next_toks);
    } else if (lm_mode == 3) {
      // Batched multi-request prefill: gather each sequence's final row [tok_off[b+1]-1] -> d_res_hc[0..B_seqs-1]!
      if (save_mtp_rin && has_mtp && d_mtp_rin && r_tok_off) {
        k_gather_last_toks_hc<<<dim3((hc_dim + 255) / 256, B_seqs), 256, 0, stream>>>(
            d_mtp_rin, d_res_hc, r_tok_off, hc_dim, B_seqs);
      } else if (h_bp_tok_off) {
        for (int32_t bi = 0; bi < B_seqs; ++bi) {
          const int32_t src_row = h_bp_tok_off[bi + 1] - 1;
          if (src_row != bi) {
            CUDA_CHECK(cudaMemcpyAsync(d_res_hc + static_cast<size_t>(bi) * hc_dim,
                                       d_res_hc + static_cast<size_t>(src_row) * hc_dim,
                                       static_cast<size_t>(hc_dim) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
          }
        }
      }
      const bool b_fast_q8 = (B_seqs >= 4);
      const Q8_1Mat q_mix_u = b_fast_q8 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
      bool head_mixed_e4m3_ready = false;
#ifdef STRATA_HIP_AMD
      if (!try_launch_rdna35_hc_mix_i4h(d_res_hc, hc_head_norm, hc_head_down_i4h, hc_head_up_i4h, nullptr, B_seqs,
                                        false, false, false, false, nullptr, true))
#endif
      launch_hc_mix_batch(d_res_hc, hc_head_norm, hc_head_down, hc_head_up, nullptr, B_seqs, false, b_fast_q8,
                          false, false, nullptr, false, true, false, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, false, false, -1, false, false, nullptr, &head_mixed_e4m3_ready,
                          false, false, nullptr, false, false, false, nullptr, hc_head_up_soa_ptr);
      const NVFP4Mat nv_lm_u = (has_blackwell_fp4_tc && B_seqs >= dense_nvfp4_mma_min_m) ? nv_mixed : NVFP4Mat{};
      // [Wave 12 / W12-A] Batched prefill final tokens (lm_mode == 3) always use exact full 248K lm_head (0.0% OOV!).
      if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head.qtype)) launch_quant_q8_1(d_mixed, q_mix_u, H, B_seqs);  // [W7-A]
      dispatch_gemm_q8_1_cuda(lm_head, q_mix_u, d_mixed, B_seqs, d_logits, 1.0f, stream, cublas, nullptr, d_fp16_x, (head_mixed_e4m3_ready && is_w3_qtype(lm_head.qtype)), nv_lm_u, dense_nvfp4_mma_min_m);
      k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, B_seqs), 256, 0, stream>>>(d_logits, cfg.vocab, d_argmax_val, d_argmax_idx);
      k_argmax_stage2_batch<<<dim3(1, B_seqs), kArgmaxBlocks, 0, stream>>>(d_argmax_val, d_argmax_idx, d_next_toks);
    } else {
      // All M rows (decode M=1, MTP verify M=2..8, continuous batch B=1..64, or batched MTP verify M=B*S<=256!)
      const bool b_fast_q8 = (batch_seqs && M >= 4);
      const Q8_1Mat q_mix_u = b_fast_q8 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
      bool head_mixed_h_ready = false;
      bool head_mixed_e4m3_ready = false;
      bool head_mixed_q8b16_ready = false;
      bool hip_m1_head_fwht = false;
      __half* head_mixed_h_ptr = (allow_batch_f16in && d_hc_gate != nullptr &&
                                  lm_head.qtype == GGML_NVFP4 && (lm_head.cols & 63) == 0 &&
                                  (lm_head.p6_dense_active ? ((lm_head.cols & 255) == 0) : ((lm_head.row_bytes & 15) == 0)))
          ? reinterpret_cast<__half*>(d_hc_gate) : nullptr;
#ifdef STRATA_HIP_AMD
      const bool want_head_q8b16 = (M >= 1 && M <= 8 && lm_head.qtype == GGML_NVFP4 && d_fp16_x != nullptr && (lm_head.cols & 31) == 0);
      if ((!save_verify_bufs || M <= kMaxBatchVerM) &&
          try_launch_rdna35_hc_mix_i4h(d_res_hc, hc_head_norm, hc_head_down_i4h, hc_head_up_i4h, nullptr, M,
                                       false, false, false, false, nullptr, true, nullptr, false, nullptr, false,
                                       (M == 1) ? &hip_m1_head_fwht : nullptr)) {
      } else
      launch_hc_mix_batch(d_res_hc, hc_head_norm, hc_head_down, hc_head_up, nullptr, M, false, b_fast_q8,
                          false, false, nullptr, false, true, false, nullptr, nullptr, nullptr, nullptr,
                          head_mixed_h_ptr, &head_mixed_h_ready, allow_batch_f16in, is_prefill_fast, eff_dense_nv_min_m, false,
                          false, nullptr, &head_mixed_e4m3_ready, false, false, nullptr, false, false,
                          want_head_q8b16, &head_mixed_q8b16_ready);
#else
      // [LANE-B] Single-write d_mixed on hc_head when lm_head reads FP16 head_mixed_h_ptr directly
      launch_hc_mix_batch(d_res_hc, hc_head_norm, hc_head_down, hc_head_up, nullptr, M, false, b_fast_q8,
                          false, false, nullptr, false, (head_mixed_h_ptr == nullptr), false, nullptr, nullptr, nullptr, nullptr,
                          head_mixed_h_ptr, &head_mixed_h_ready, allow_batch_f16in, is_prefill_fast, eff_dense_nv_min_m, false,
                          false, nullptr, &head_mixed_e4m3_ready, false, false, nullptr, false, false,
                          false, nullptr, hc_head_up_soa_ptr);
#endif
      const bool no_fused_lm_inner = strata_fused_lm_disabled();
      static const bool fused_lm_m1_on = []() {
        const char* ev = getenv("NEUTR_QWEN_FUSED_LM_M1");
        return !(ev && ev[0] != '\0' && atoi(ev) == 0);
      }();
      bool lm_fused_greedy_done = false;
#ifndef STRATA_HIP_AMD
      // For M=1..3 (and fused sampled Top-K lm_mode 8/9 when M<=16), convert final d_mixed -> d_hc_gate FP16.
      if (!no_fused_lm_inner &&
          (((fused_lm_m1_on && (lm_mode == 5 || lm_mode == 6) && d_flm_val != nullptr && M >= 1 && M <= 3 &&
             (lm_mode == 6 || d_slot_spec_params != nullptr)) ||
            (strata_lm_fused_sampled_topk_enabled() && (lm_mode == 8 || lm_mode == 9) &&
             d_logits != nullptr && d_slot_spec_params != nullptr && M >= 1 && M <= 16))) &&
          !head_mixed_h_ready && d_mixed != nullptr && d_hc_gate != nullptr &&
          lm_head.qtype == GGML_NVFP4 && lm_head.cols == H && (lm_head.cols & 63) == 0 &&
          (lm_head.p6_dense_active ? ((lm_head.cols & 255) == 0) : ((lm_head.row_bytes & 15) == 0))) {
        __half* m1_h_ptr = reinterpret_cast<__half*>(d_hc_gate);
        const int64_t n_mx = static_cast<int64_t>(M) * static_cast<int64_t>(H);
        k_f32_to_fp16<<<static_cast<uint32_t>(((n_mx >> 2) + 255) / 256), 256, 0, stream>>>(d_mixed, m1_h_ptr, n_mx);
        head_mixed_h_ptr = m1_h_ptr;
        head_mixed_h_ready = true;
      }
#endif
#ifdef STRATA_GPU
      // [Galaxy G1.2 / P1 / v17.1] Certified 0.000000 KL Exact Cauchy-Schwarz lm_head Skip
      // Supports lm_mode==5 (spec verify, including SDL Cond-IF!) AND lm_mode==6 (M=1 AR self-seed Cond-IF!).
      // Live GPU-side `d_slot_spec_params` guard certifies hard masks (bits 0/1/3/4 + ban_tok_id) and
      // positive `think_close_bias` (bit 2, single exact `</think>` dot) per row with exact 0.000000 KL
      // equivalence to `st_apply_logit_mask`, while failing closed (`h_run_full_lm = 1`) for grammar,
      // unknown mask bits, sampled mode, fast top-K, EOS, hard-masked winners, or close-bias flips.
      // Half-Verify (`loop_half_mode != 0`) requires `d_flm_margin` from fused lm_head, so skip SLMC there.
      static_assert(strata::lm_cert::kCertMaskBitThinkClose    == kMaskBitThinkClose,    "SLMC mask bit 0 drift");
      static_assert(strata::lm_cert::kCertMaskBitEos           == kMaskBitEos,           "SLMC mask bit 1 drift");
      static_assert(strata::lm_cert::kCertMaskBitCloseBias     == kMaskBitCloseBias,     "SLMC mask bit 2 drift");
      static_assert(strata::lm_cert::kCertMaskBitControlToks   == kMaskBitControlToks,   "SLMC mask bit 3 drift");
      static_assert(strata::lm_cert::kCertMaskBitBanInThink    == kMaskBitBanInThink,    "SLMC mask bit 4 drift");
      static_assert(strata::lm_cert::kCertMaskBitGrammarBitmap == kMaskBitGrammarBitmap, "SLMC mask bit 5 drift");
      static_assert(strata::lm_cert::kCertTokEosEndOfText      == kTokEosEndOfText,      "SLMC EOS tok drift");
      static_assert(strata::lm_cert::kCertTokImStart           == kTokImStart,           "SLMC im_start tok drift");
      static_assert(strata::lm_cert::kCertTokImEnd             == kTokImEnd,             "SLMC im_end tok drift");
      static_assert(strata::lm_cert::kCertTokThinkClose        == kTokThinkClose,        "SLMC </think> tok drift");
      const bool slmc_lm5_ok =
          (lm_mode == 5 && loop_half_mode == 0 &&
           d_ver_row_draft_tok != nullptr && d_slot_spec_params != nullptr &&
           grammar_bitmap_cap == 0);
      const bool slmc_lm6_ok = (lm_mode == 6 && loop_half_mode == 0 && M == 1 && !batch_seqs);
      if (!no_fused_lm_inner && (slmc_lm5_ok || slmc_lm6_ok) && lm_cert_sketch.active &&
          ((head_mixed_h_ready && head_mixed_h_ptr != nullptr) || d_mixed != nullptr) &&
          lm_head.qtype == GGML_NVFP4 && lm_head.rows == lm_cert_sketch.vocab &&
          lm_head.cols == lm_cert_sketch.hidden && M >= 1 && M <= lm_cert_sketch.max_M) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess) {
          const int32_t eos_id_c = slmc_lm5_ok
              ? ((cfg.vocab > kTokEosEndOfText) ? kTokEosEndOfText
                                                : (cfg.ple_eos_token_id > 0 ? cfg.ple_eos_token_id : -1))
              : -1;
          const int32_t eos_id2_c = slmc_lm5_ok
              ? ((cfg.vocab > kTokImEnd) ? kTokImEnd : -1)
              : -1;
          const int32_t eff_S_c   = std::max<int32_t>(1, seqs_S);
          const int32_t slmc_S_c  = (!batch_seqs || use_ragged) ? 0 : eff_S_c;
          if (cap_st == cudaStreamCaptureStatusNone && !sdl_aql_capturing && slmc_lm5_ok) {
            strata::lm_cert::Nvfp4MatrixView lm_view{};
            lm_view.ptr               = lm_head.ptr;
            lm_view.rows              = lm_head.rows;
            lm_view.cols              = lm_head.cols;
            lm_view.row_bytes         = lm_head.row_bytes;
            lm_view.uniform_s2        = lm_head.uniform_s2;
            lm_view.p6_dense_active   = lm_head.p6_dense_active;
            lm_view.p6_dense_base_off = lm_head.p6_dense_base_off;
            if (head_mixed_h_ready && head_mixed_h_ptr != nullptr) {
              lm_cert_sketch.dispatch_check_greedy<true>(
                  lm_view, head_mixed_h_ptr, M, d_ver_row_draft_tok, 1, nullptr,
                  d_ver_accepted, d_ver_corr_tok, d_ver_noeos_tok, d_next_toks,
                  stream, 0, eos_id_c, -1, nullptr,
                  static_cast<const SlotSpecParams*>(d_slot_spec_params), B_seqs,
                  /*prefix_only=*/true, slmc_S_c, r_tok_bi,
                  tree_alt_start, d_tree_alt_start, d_step_toks, eos_id2_c);
            } else {
              lm_cert_sketch.dispatch_check_greedy<false>(
                  lm_view, d_mixed, M, d_ver_row_draft_tok, 1, nullptr,
                  d_ver_accepted, d_ver_corr_tok, d_ver_noeos_tok, d_next_toks,
                  stream, 0, eos_id_c, -1, nullptr,
                  static_cast<const SlotSpecParams*>(d_slot_spec_params), B_seqs,
                  /*prefix_only=*/true, slmc_S_c, r_tok_bi,
                  tree_alt_start, d_tree_alt_start, d_step_toks, eos_id2_c);
            }
            int32_t run_full = 1;
            CUDA_CHECK(cudaMemcpyAsync(&run_full, lm_cert_sketch.d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ++lm_cert_calls;
            if (run_full == 0) {
              ++lm_cert_skips;
              lm_fused_greedy_done = true;
            }
          }
#if STRATA_LM_CERT_HAS_COND_IF
          else if (cap_st == cudaStreamCaptureStatusActive) {
            static const bool slmc_cond_if_on = []() {
              const char* ev = getenv("NEUTR_QWEN_SLMC_COND_IF");
              return !(ev && ev[0] != '\0' && atoi(ev) == 0);
            }();
            if (slmc_cond_if_on &&
                strata::lm_cert::LmHeadCertSketch::cond_if_runtime_enabled() &&
                hd_short_fb_cap_stream != nullptr) {
              strata::lm_cert::Nvfp4MatrixView lm_view{};
              lm_view.ptr               = lm_head.ptr;
              lm_view.rows              = lm_head.rows;
              lm_view.cols              = lm_head.cols;
              lm_view.row_bytes         = lm_head.row_bytes;
              lm_view.uniform_s2        = lm_head.uniform_s2;
              lm_view.p6_dense_active   = lm_head.p6_dense_active;
              lm_view.p6_dense_base_off = lm_head.p6_dense_base_off;
              // Zero-alloc native CUDA fallback body (no cuBLAS / no cudaMallocAsync inside Conditional-IF).
              auto emit_full_lm_cert_fallback = [&](cudaStream_t fb_stream) {
#ifndef STRATA_HIP_AMD
                if (head_mixed_h_ready && head_mixed_h_ptr != nullptr && d_flm_val != nullptr) {
                  dispatch_lm_head_nvfp4_f16in_fused_greedy(
                      lm_head, head_mixed_h_ptr, M, M, eff_S_c,
                      r_tok_bi, r_tok_s, slmc_lm5_ok ? d_slot_spec_params : nullptr,
                      slmc_lm5_ok ? d_grammar_bitmaps : nullptr,
                      slmc_lm5_ok ? grammar_bitmap_words : 0,
                      slmc_lm5_ok ? grammar_bitmap_cap : 0,
                      d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
                      slmc_lm5_ok ? d_ver_row_draft_tok : nullptr,
                      slmc_lm5_ok ? d_ver_accepted : nullptr,
                      slmc_lm5_ok ? d_ver_corr_tok : nullptr,
                      slmc_lm5_ok ? d_ver_noeos_tok : nullptr,
                      d_next_toks, fb_stream, d_flm_margin, d_flm_val2);
                  return;
                }
#endif
                if (head_mixed_h_ready && head_mixed_h_ptr != nullptr) {
                  dispatch_multi_nvfp4_f16in_cuda(
                      &lm_head, d_logits, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      head_mixed_h_ptr, M, 1.0f, fb_stream);
                } else {
                  const bool skip_lm_x_c = (head_mixed_e4m3_ready && is_w3_qtype(lm_head.qtype));
                  if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head.qtype)) {
                    launch_quant_q8_1(d_mixed, q_mix_u, H, M, fb_stream);
                  }
                  dispatch_gemm_q8_1_cuda(
                      lm_head, q_mix_u, d_mixed, M, d_logits, 1.0f, fb_stream,
                      nullptr, nullptr, d_fp16_x, skip_lm_x_c, nv_mix_u, eff_dense_nv_min_m);
                }
                if (slmc_lm5_ok && d_ver_accepted != nullptr) {
                  k_spec_verify_logits_batch<<<M, 256, 0, fb_stream>>>(
                      d_logits, cfg.vocab, M, eff_S_c,
                      r_tok_bi, r_tok_s, d_slot_spec_params, d_ver_row_draft_tok, nullptr,
                      nullptr, nullptr, d_ver_accepted, d_ver_corr_tok,
                      nullptr, nullptr, nullptr, d_ver_noeos_tok,
                      d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
                      nullptr, nullptr, nullptr);
                } else {
                  k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, M), 256, 0, fb_stream>>>(d_logits, cfg.vocab, d_argmax_val, d_argmax_idx);
                  k_argmax_stage2_batch<<<dim3(1, M), kArgmaxBlocks, 0, fb_stream>>>(d_argmax_val, d_argmax_idx, d_next_toks);
                }
              };
              bool used_cond_if = false;
              LoopCondError_t cond_rc = kLoopCondUnsupported;
              if (slmc_lm5_ok) {
                cond_rc = (head_mixed_h_ready && head_mixed_h_ptr != nullptr)
                    ? lm_cert_sketch.dispatch_check_greedy_cond_if<true>(
                          lm_view, head_mixed_h_ptr, M, d_ver_row_draft_tok, 1, nullptr,
                          d_ver_accepted, d_ver_corr_tok, d_ver_noeos_tok, d_next_toks,
                          stream, hd_short_fb_root_g, hd_short_fb_cap_stream,
                          emit_full_lm_cert_fallback, eos_id_c, -1, &used_cond_if, nullptr, nullptr,
                          static_cast<const SlotSpecParams*>(d_slot_spec_params), B_seqs,
                          /*prefix_only=*/true, slmc_S_c, r_tok_bi,
                          tree_alt_start, d_tree_alt_start, d_step_toks, eos_id2_c)
                    : lm_cert_sketch.dispatch_check_greedy_cond_if<false>(
                          lm_view, d_mixed, M, d_ver_row_draft_tok, 1, nullptr,
                          d_ver_accepted, d_ver_corr_tok, d_ver_noeos_tok, d_next_toks,
                          stream, hd_short_fb_root_g, hd_short_fb_cap_stream,
                          emit_full_lm_cert_fallback, eos_id_c, -1, &used_cond_if, nullptr, nullptr,
                          static_cast<const SlotSpecParams*>(d_slot_spec_params), B_seqs,
                          /*prefix_only=*/true, slmc_S_c, r_tok_bi,
                          tree_alt_start, d_tree_alt_start, d_step_toks, eos_id2_c);
              } else {
                cond_rc = (head_mixed_h_ready && head_mixed_h_ptr != nullptr)
                    ? lm_cert_sketch.dispatch_self_seed_greedy_cond_if<true>(
                          lm_view, head_mixed_h_ptr,
                          nullptr, nullptr, d_next_toks,
                          stream, hd_short_fb_root_g, hd_short_fb_cap_stream,
                          emit_full_lm_cert_fallback, -1, -1, &used_cond_if)
                    : lm_cert_sketch.dispatch_self_seed_greedy_cond_if<false>(
                          lm_view, d_mixed,
                          nullptr, nullptr, d_next_toks,
                          stream, hd_short_fb_root_g, hd_short_fb_cap_stream,
                          emit_full_lm_cert_fallback, -1, -1, &used_cond_if);
              }
              if (cond_rc == kLoopCondOk && used_cond_if) {
                lm_fused_greedy_done = true;
              }
            }
          }
#endif
        }
      }
      // [Wave 11 / H1+H3 + Wave 12 / W12-A] lm_mode == 7:
      //   1. Fast Shortlist GEMM (32K/48K/64K) -> d_short_logits
      //   2. Dynamic Context scoring (<=1,024 per-slot d_df2_dyn_ctx_ids) + exact online LSE merge
      //   3. Calibrated fallback detector -> CUDA Graph Conditional IF / eager exact 248K fallback
      if (!lm_fused_greedy_done && lm_mode == 7 &&
          target_lm_shortlist.active && lm_head_target_short.ptr != nullptr &&
          M <= target_lm_shortlist.max_M) {
        const bool short_use_f16 = (head_mixed_h_ready && head_mixed_h_ptr != nullptr &&
                                    lm_head_target_short.qtype == GGML_NVFP4);
        if (short_use_f16) {
          dispatch_multi_nvfp4_f16in_cuda(&lm_head_target_short, target_lm_shortlist.d_short_logits,
                                          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          head_mixed_h_ptr, M, 1.0f, stream);
        } else {
          const bool skip_lm_x = (head_mixed_e4m3_ready && is_w3_qtype(lm_head_target_short.qtype));
          if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head_target_short.qtype)) {
            launch_quant_q8_1(d_mixed, q_mix_u, H, M, stream);
          }
          dispatch_gemm_q8_1_cuda(lm_head_target_short, q_mix_u, d_mixed, M,
                                  target_lm_shortlist.d_short_logits, 1.0f, stream,
                                  (lm_head_target_short.qtype == GGML_NVFP4) ? nullptr : cublas,
                                  nullptr, d_fp16_x, skip_lm_x, nv_mix_u, eff_dense_nv_min_m);
        }

        // Dynamic context view (reuses existing per-slot d_df2_dyn_ctx_ids / d_df2_dyn_ctx_cnt!)
        strata::hyperdrive::ShortlistDynCtxParams dyn_ctx{};
        if (df2_dyn_ctx_enabled() && d_df2_dyn_ctx_ids != nullptr && d_df2_dyn_ctx_cnt != nullptr) {
          dyn_ctx.d_dyn_ctx_ids  = d_df2_dyn_ctx_ids;
          dyn_ctx.d_dyn_ctx_cnt  = d_df2_dyn_ctx_cnt;
          dyn_ctx.d_slot_ids     = batch_seqs ? ((d_b_slot_ids != nullptr) ? d_b_slot_ids : df2.d_b_slot_ids) : nullptr;
          dyn_ctx.fixed_slot_id  = kDf2SingleDynSlot;
          dyn_ctx.dyn_slot_cap   = kDf2DynSlots;
          dyn_ctx.dyn_ctx_stride = kDf2DynCtxMax;
        }

        const int32_t eff_S = std::max<int32_t>(1, seqs_S);
        // [P1-6(a),(b)] Gate Hyper-LMHead Tier B strictly on uniform non-ragged batches with seqs_S > 0
        // and M <= kHyperLmMaxTreeNodes (64) so no rows are ever silently truncated!
        const bool use_hyperlm_b =
            (hyperlmhead_cfg.enabled && hyperlmhead_rt.initialized &&
             target_lm_shortlist.d_full_to_short != nullptr &&
             !use_ragged && seqs_S > 0 && M <= strata::hyperlmhead::kHyperLmMaxTreeNodes);
        const bool can_hyperlm_comp_nvfp4 =
            (use_hyperlm_b && head_mixed_h_ready && head_mixed_h_ptr != nullptr &&
             lm_head.qtype == GGML_NVFP4 && grammar_bitmap_cap == 0 &&
             hyperlmhead_rt.d_h_fb_f16 != nullptr && hyperlmhead_rt.d_comp_partials != nullptr);

        // [P1-3] Unconditionally inject all M draft tree tokens into per-slot V_dyn BEFORE shortlist
        // scoring so every draft child token is scored in V_active prior to the ancestral walk!
        if (use_hyperlm_b && df2_dyn_ctx_enabled() && d_step_toks != nullptr &&
            d_w2_in_shortlist != nullptr && d_df2_dyn_ctx_ids != nullptr &&
            d_df2_dyn_ctx_cnt != nullptr && d_df2_dyn_ctx_cursor != nullptr) {
          const int32_t hl_n_seqs = std::max<int32_t>(1, M / eff_S);
          k_df2_dyn_ctx_append_toks<<<static_cast<uint32_t>(hl_n_seqs), 256, 0, stream>>>(
              d_step_toks, eff_S, nullptr, eff_S, nullptr,
              dyn_ctx.d_slot_ids, kDf2SingleDynSlot, hl_n_seqs, kDf2DynSlots,
              d_w2_in_shortlist, cfg.vocab, kDf2DynCtxMax,
              d_df2_dyn_ctx_ids, d_df2_dyn_ctx_cnt, d_df2_dyn_ctx_cursor);
        }

        bool is_capturing = false;
        bool want_graph_if = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        cudaGraphConditionalHandle h_short_fb = 0;
        cudaGraphConditionalHandle h_comp_fb  = 0;
        cudaGraph_t root_g_use = nullptr;
        probe_shortlist_fallback_capture(&is_capturing, &want_graph_if, nullptr, &root_g_use);
        if (want_graph_if) {
          if (cudaGraphConditionalHandleCreate(&h_short_fb, root_g_use, 0, 0) != cudaSuccess) {
            h_short_fb = 0;
          }
          // [P1-6(d)] Two-handle CUDA Graph Cond-IF: h_comp_fb for 1..max_fb_rows across ALL M <= 32,
          // h_short_fb for > max_fb_rows OR post-rescore branch-switch escalation!
          if (h_short_fb != 0 && can_hyperlm_comp_nvfp4 && M <= 32) {
            if (cudaGraphConditionalHandleCreate(&h_comp_fb, root_g_use, 0, 0) != cudaSuccess) {
              h_comp_fb = 0;
            }
          }
        }
#else
        probe_shortlist_fallback_capture(&is_capturing, &want_graph_if, nullptr);
        (void)want_graph_if;
#endif

        // Unified shortlist verify + dynamic context scoring + exact online LSE merge + fallback detector.
        // [P1-5] Snapshot pure V_short LSE into d_log_z_short_only BEFORE V_dyn merge (0 +ln(2) double-count!).
        target_lm_shortlist.dispatch_verify_with_dyn_ctx<SlotSpecParams>(
            target_lm_shortlist.d_short_logits, lm_head,
            short_use_f16 ? head_mixed_h_ptr : nullptr,
            short_use_f16 ? nullptr : d_mixed,
            M, stream, dyn_ctx,
            d_ver_row_draft_tok, r_tok_bi,
            d_ver_p1_argmax, d_ver_noeos_tok, d_ver_accepted,
            d_ver_p1_max_l, hd_spec_rt.d_ver_draft_l, hd_spec_rt.d_ver_log_z,
            target_lm_shortlist.d_row_need_fallback,
            target_lm_shortlist.d_need_full_fallback,
            /*compute_lse=*/true,
            -2e30f, -1.0f, -1.0f
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            , use_hyperlm_b ? cudaGraphConditionalHandle(0) : h_short_fb
#endif
            , d_ver_corr_tok, d_slot_spec_params, eff_S,
            use_hyperlm_b ? hyperlmhead_rt.d_log_z_short_only : nullptr);

        const int32_t hl_max_fb = std::max<int32_t>(
            1, std::min<int32_t>(hyperlmhead_cfg.max_fb_rows, strata::hyperlmhead::kHyperLmMaxCompactedRows));
        if (use_hyperlm_b) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
          if (h_short_fb != 0) {
            strata::hyperlmhead::k_hyperlmhead_ancestral_tree_walk<true><<<1, 32, 0, stream>>>(
                M, eff_S, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                tree_alt_start, d_tree_alt_start,
                d_ver_p1_max_l, target_lm_shortlist.d_second_logit, hd_spec_rt.d_ver_log_z,
                d_ver_p1_argmax, target_lm_shortlist.d_row_need_fallback,
                hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh, hl_max_fb,
                /*has_draft_toks=*/(d_ver_row_draft_tok != nullptr),
                hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                target_lm_shortlist.d_need_full_fallback, h_comp_fb, h_short_fb,
                hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
          } else
#endif
          {
            strata::hyperlmhead::k_hyperlmhead_ancestral_tree_walk<false><<<1, 32, 0, stream>>>(
                M, eff_S, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                tree_alt_start, d_tree_alt_start,
                d_ver_p1_max_l, target_lm_shortlist.d_second_logit, hd_spec_rt.d_ver_log_z,
                d_ver_p1_argmax, target_lm_shortlist.d_row_need_fallback,
                hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh, hl_max_fb,
                /*has_draft_toks=*/(d_ver_row_draft_tok != nullptr),
                hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                target_lm_shortlist.d_need_full_fallback
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                , cudaGraphConditionalHandle(0), cudaGraphConditionalHandle(0)
#endif
                , hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
          }
        }

        // Full 248K fallback body (used inside Graph IF body OR in eager non-graph mode!)
        auto emit_full_248k_fallback = [&](cudaStream_t fb_stream) {
          if (head_mixed_h_ready && head_mixed_h_ptr != nullptr && lm_head.qtype == GGML_NVFP4) {
            dispatch_multi_nvfp4_f16in_cuda(&lm_head, d_logits,
                                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            head_mixed_h_ptr, M, 1.0f, fb_stream);
          } else {
            const bool skip_lm_x_f = (head_mixed_e4m3_ready && is_w3_qtype(lm_head.qtype));
            if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head.qtype)) {
              launch_quant_q8_1(d_mixed, q_mix_u, H, M, fb_stream);
            }
            dispatch_gemm_q8_1_cuda(lm_head, q_mix_u, d_mixed, M, d_logits, 1.0f, fb_stream,
                                    nullptr, nullptr, d_fp16_x, skip_lm_x_f, nv_mix_u, eff_dense_nv_min_m);
          }
          strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
              d_logits, cfg.vocab, M, eff_S,
              r_tok_bi, r_tok_s,
              d_slot_spec_params, d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
              d_ver_row_draft_tok,
              d_flm_val, d_flm_idx, d_flm_val2, d_flm_ne_val, d_flm_ne_idx,
              d_ver_p1_max_l, d_ver_p1_argmax, hd_spec_rt.d_ver_log_z,
              d_ver_noeos_tok, hd_spec_rt.d_ver_draft_l,
              d_ver_corr_tok, d_ver_accepted, hd_spec_rt.cfg, fb_stream);
        };

        auto emit_hyperlm_comp_fallback = [&](cudaStream_t fb_stream, int32_t max_rows) {
          const int32_t cap_r = std::max<int32_t>(1, std::min<int32_t>(max_rows, strata::hyperlmhead::kHyperLmMaxCompactedRows));
          const dim3 g_gath(static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(cap_r));
          strata::hyperlmhead::k_hyperlmhead_gather_fb_rows_f16<<<g_gath, 256, 0, fb_stream>>>(
              head_mixed_h_ptr, hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
              cap_r, H, hyperlmhead_rt.d_h_fb_f16);
          const dim3 g_comp(static_cast<uint32_t>(strata::hyperlmhead::kHyperLmCompSplits),
                            static_cast<uint32_t>(cap_r));
          strata::hyperlmhead::k_hyperlmhead_complement_nvfp4_split<SlotSpecParams><<<g_comp, 256, 0, fb_stream>>>(
              lm_head.ptr, lm_head.row_bytes, cfg.vocab, H,
              lm_head.p6_dense_active, lm_head.p6_dense_base_off, lm_head.uniform_s2,
              hyperlmhead_rt.d_h_fb_f16, target_lm_shortlist.d_full_to_short,
              hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb, cap_r, eff_S,
              r_tok_bi, d_ver_row_draft_tok, d_slot_spec_params, hyperlmhead_rt.d_comp_partials);
          strata::hyperlmhead::k_hyperlmhead_complement_merge<<<static_cast<uint32_t>(cap_r), 32, 0, fb_stream>>>(
              hyperlmhead_rt.d_comp_partials, hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb, cap_r,
              d_ver_row_draft_tok, hyperlmhead_rt.d_log_z_short_only,
              d_ver_p1_max_l, target_lm_shortlist.d_second_logit, target_lm_shortlist.d_noeos_logit,
              d_ver_p1_argmax, d_ver_corr_tok, d_ver_noeos_tok,
              hd_spec_rt.d_ver_draft_l, hd_spec_rt.d_ver_log_z, d_ver_accepted);
        };

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (h_short_fb != 0) {
          if (h_comp_fb != 0) {
            // [P1-3 + P1-6(d)] Compacted complement on <= hl_max_fb rows + 1-warp post-rescore branch-switch guard!
            CUDA_CHECK(strata::hyperdrive::inject_conditional_fallback_direct_capture(
                stream, hd_short_fb_cap_stream, h_comp_fb,
                [&](cudaStream_t fb_stream) {
                  emit_hyperlm_comp_fallback(fb_stream, hl_max_fb);
                  strata::hyperlmhead::k_hyperlmhead_post_rescore_check<true><<<1, 32, 0, fb_stream>>>(
                      M, eff_S, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                      tree_alt_start, d_tree_alt_start,
                      d_ver_p1_max_l, target_lm_shortlist.d_second_logit, hd_spec_rt.d_ver_log_z,
                      d_ver_p1_argmax, target_lm_shortlist.d_row_need_fallback,
                      hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh,
                      /*has_draft_toks=*/(d_ver_row_draft_tok != nullptr),
                      hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                      hyperlmhead_rt.d_post_escalate, h_short_fb,
                      hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
                }));
          }
          CUDA_CHECK(strata::hyperdrive::inject_conditional_fallback_direct_capture(
              stream, hd_short_fb_cap_stream, h_short_fb, emit_full_248k_fallback));
        } else
#endif
        if (!is_capturing && !sdl_aql_capturing) {
          if (use_hyperlm_b) {
            int32_t h_m_fb = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_m_fb, hyperlmhead_rt.d_m_fb,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (h_m_fb > 0) {
              if (can_hyperlm_comp_nvfp4 && h_m_fb <= hl_max_fb) {
                emit_hyperlm_comp_fallback(stream, h_m_fb);
                // [P1-3] Post-rescore 2nd-walk check: escalate to full 248K if rescored row switched onto uncertified child!
                strata::hyperlmhead::k_hyperlmhead_post_rescore_check<false><<<1, 32, 0, stream>>>(
                    M, eff_S, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                    tree_alt_start, d_tree_alt_start,
                    d_ver_p1_max_l, target_lm_shortlist.d_second_logit, hd_spec_rt.d_ver_log_z,
                    d_ver_p1_argmax, target_lm_shortlist.d_row_need_fallback,
                    hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh,
                    /*has_draft_toks=*/(d_ver_row_draft_tok != nullptr),
                    hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                    hyperlmhead_rt.d_post_escalate
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                    , cudaGraphConditionalHandle(0)
#endif
                    , hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
                int32_t h_post_esc = 0;
                CUDA_CHECK(cudaMemcpyAsync(&h_post_esc, hyperlmhead_rt.d_post_escalate,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (h_post_esc != 0) {
                  emit_full_248k_fallback(stream);
                }
              } else {
                emit_full_248k_fallback(stream);
              }
            }
          } else {
            // Eager (non-graph) exact 0.0% OOV fallback: 4-byte D2H check
            int32_t h_need_fb = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_need_fb, target_lm_shortlist.d_need_full_fallback,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (h_need_fb != 0) {
              emit_full_248k_fallback(stream);
            }
          }
        }
        lm_fused_greedy_done = true;
      }
#endif
#ifndef STRATA_HIP_AMD
      if (!lm_fused_greedy_done && !no_fused_lm_inner && (lm_mode == 5 || lm_mode == 6) && head_mixed_h_ready && head_mixed_h_ptr != nullptr &&
          lm_head.qtype == GGML_NVFP4 && d_flm_val != nullptr && (lm_mode == 6 || d_slot_spec_params != nullptr)) {
        const bool is_spec_ex_m = (lm_mode == 5);
        // [P1-6(c)] Do not let fused greedy shortlist shadow lm_mode==6 Hyper-LMHead Tier B!
        const bool want_short_fused =
            (!is_spec_ex_m && !hyperlmhead_cfg.enabled &&
             target_lm_shortlist.active && lm_head_target_short.ptr != nullptr &&
             lm_head_target_short.qtype == GGML_NVFP4 && M <= target_lm_shortlist.max_M &&
             grammar_bitmap_cap == 0);
        bool fused_is_capturing = false;
        bool fused_can_cond_if = false;
        bool fused_can_fallback = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        cudaGraph_t fused_root_g = nullptr;
#endif
        if (want_short_fused) {
          probe_shortlist_fallback_capture(
              &fused_is_capturing, &fused_can_cond_if, &fused_can_fallback
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
              , &fused_root_g
#endif
          );
        }
        const bool use_short_fused = want_short_fused && fused_can_fallback;
        if (want_short_fused && !fused_can_fallback) {
          static bool logged_fused_short_bypass = false;
          if (!logged_fused_short_bypass) {
            logged_fused_short_bypass = true;
            fprintf(stderr,
                    "[STRATA-HYPERDRIVE] Bypassing unguarded fused shortlist on lm_mode=%d "
                    "(capturing=%d cond_if=%d) -> using exact full %d-row fused lm_head\n",
                    lm_mode, fused_is_capturing ? 1 : 0, fused_can_cond_if ? 1 : 0, cfg.vocab);
          }
        }
        if (use_short_fused) {
          dispatch_lm_head_nvfp4_f16in_fused_greedy(
              lm_head_target_short, head_mixed_h_ptr, M, M, std::max<int32_t>(1, seqs_S),
              r_tok_bi, r_tok_s, nullptr, nullptr, 0, 0,
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
              nullptr, nullptr, nullptr, nullptr,
              d_next_toks, stream, d_flm_margin, d_flm_val2);
          target_lm_shortlist.dispatch_remap_fused_greedy(
              M, stream, d_next_toks,
              nullptr, nullptr, nullptr,
              r_tok_bi, d_flm_margin, nullptr,
              target_lm_shortlist.d_row_need_fallback,
              target_lm_shortlist.d_need_full_fallback);
          auto emit_full_fused_fallback = [&](cudaStream_t fb_stream) {
            dispatch_lm_head_nvfp4_f16in_fused_greedy(
                lm_head, head_mixed_h_ptr, M, M, std::max<int32_t>(1, seqs_S),
                r_tok_bi, r_tok_s, nullptr, nullptr, 0, 0,
                d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
                nullptr, nullptr, nullptr, nullptr,
                d_next_toks, fb_stream, d_flm_margin, d_flm_val2);
          };
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
          cudaGraphConditionalHandle h_fused_fb = 0;
          if (fused_can_cond_if) {
            if (cudaGraphConditionalHandleCreate(&h_fused_fb, fused_root_g, 0, 0) != cudaSuccess) {
              h_fused_fb = 0;
            }
          }
          if (h_fused_fb != 0) {
            strata::hyperdrive::k_hd_finalize_shortlist_fallback<true><<<1, 32, 0, stream>>>(
                target_lm_shortlist.d_need_full_fallback, nullptr, target_lm_shortlist.d_telemetry, h_fused_fb);
            CUDA_CHECK(strata::hyperdrive::inject_conditional_fallback_direct_capture(
                stream, hd_short_fb_cap_stream, h_fused_fb, emit_full_fused_fallback));
          } else
#endif
          if (!fused_is_capturing && !sdl_aql_capturing) {
            if (target_lm_shortlist.d_telemetry != nullptr) {
              strata::hyperdrive::k_hd_finalize_shortlist_fallback<false><<<1, 32, 0, stream>>>(
                  target_lm_shortlist.d_need_full_fallback, nullptr, target_lm_shortlist.d_telemetry);
            }
            int32_t h_need_fb = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_need_fb, target_lm_shortlist.d_need_full_fallback,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (h_need_fb != 0) {
              emit_full_fused_fallback(stream);
            }
          } else {
            // Unreachable unless ConditionalHandleCreate failed mid-capture: never leave OOV unguarded.
            emit_full_fused_fallback(stream);
          }
        } else {
          dispatch_lm_head_nvfp4_f16in_fused_greedy(
              lm_head, head_mixed_h_ptr, M, M, std::max<int32_t>(1, seqs_S),
              r_tok_bi, r_tok_s, is_spec_ex_m ? d_slot_spec_params : nullptr,
              is_spec_ex_m ? d_grammar_bitmaps : nullptr, grammar_bitmap_words, grammar_bitmap_cap,
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
              is_spec_ex_m ? d_ver_row_draft_tok : nullptr,
              is_spec_ex_m ? d_ver_accepted : nullptr,
              is_spec_ex_m ? d_ver_corr_tok : nullptr,
              is_spec_ex_m ? d_ver_noeos_tok : nullptr,
              d_next_toks, stream, d_flm_margin, d_flm_val2);
        }
        lm_fused_greedy_done = true;
      }
      // Native BF16 fused greedy lm_head (ZERO d_logits write, ZERO cuBLAS -> 100% WHILE graph capture-safe!)
      if (!lm_fused_greedy_done && !no_fused_lm_inner && (lm_mode == 5 || lm_mode == 6) &&
          (lm_mode == 5 || M >= 4 || fused_lm_m1_on) &&
          lm_head.qtype == GGML_BF16 && lm_head.p5_bf16_active == 0u &&
          lm_head.cols == H && lm_head.row_bytes == lm_head.cols * 2 && (lm_head.cols & 63) == 0 &&
          (reinterpret_cast<uintptr_t>(lm_head.ptr) & 15) == 0 &&
          d_mixed != nullptr && d_hc_gate != nullptr && d_flm_val != nullptr &&
          M >= 1 && M <= kMaxBatchVerM && (lm_mode == 6 || d_slot_spec_params != nullptr)) {
        const bool is_spec_ex_m = (lm_mode == 5);
        __nv_bfloat16* head_mixed_bf16 = reinterpret_cast<__nv_bfloat16*>(d_hc_gate);
        const int64_t n_mx = static_cast<int64_t>(M) * static_cast<int64_t>(H);
        k_f32_to_bf16<<<static_cast<uint32_t>(((n_mx >> 2) + 255) / 256), 256, 0, stream>>>(
            d_mixed, head_mixed_bf16, n_mx);
        dispatch_lm_head_bf16_fused_greedy(
            lm_head, head_mixed_bf16, M, M, std::max<int32_t>(1, seqs_S),
            r_tok_bi, r_tok_s, is_spec_ex_m ? d_slot_spec_params : nullptr,
            is_spec_ex_m ? d_grammar_bitmaps : nullptr, grammar_bitmap_words, grammar_bitmap_cap,
            d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
            is_spec_ex_m ? d_ver_row_draft_tok : nullptr,
            is_spec_ex_m ? d_ver_accepted : nullptr,
            is_spec_ex_m ? d_ver_corr_tok : nullptr,
            is_spec_ex_m ? d_ver_noeos_tok : nullptr,
            d_next_toks, stream, d_flm_margin, d_flm_val2);
        lm_fused_greedy_done = true;
      }
      // [v16] Target Sampled (`lm_mode == 8` K_CTA=32, `lm_mode == 9` K_CTA=64) Fused Exact Top-K Epilogue!
      // Bypasses full [M, 248320] FP32 d_logits DRAM write + pass1_splitv + pass2_splitv + logits_batch (0.000000 KL!).
      if (!lm_fused_greedy_done && !no_fused_lm_inner && strata_lm_fused_sampled_topk_enabled() &&
          (lm_mode == 8 || lm_mode == 9) && head_mixed_h_ready && head_mixed_h_ptr != nullptr &&
          lm_head.qtype == GGML_NVFP4 && d_logits != nullptr && d_slot_spec_params != nullptr &&
          M >= 1 && M <= 16) {
        const int32_t k_cta_req = (lm_mode == 8) ? 32 : 64;
        if (dispatch_lm_head_nvfp4_f16in_fused_sampled_topk(
                lm_head, head_mixed_h_ptr, M, M, std::max<int32_t>(1, seqs_S), k_cta_req,
                r_tok_bi, r_tok_s, d_slot_spec_params,
                d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
                d_logits,
                d_ver_row_draft_tok, d_ver_row_draft_q, d_ver_row_q_ids, d_ver_row_q_probs,
                d_ver_accepted, d_ver_corr_tok, d_ver_noeos_tok,
                d_ver_p_ids, d_ver_p_probs, d_ver_p_nkeep, stream)) {
          lm_fused_greedy_done = true;
        }
      }
#else
      if (!lm_fused_greedy_done && !no_fused_lm_inner && (lm_mode == 5 || lm_mode == 6) &&
          lm_head.qtype == GGML_NVFP4 && (lm_head.cols & 127) == 0 && (lm_head.row_bytes & 15) == 0 &&
          d_fp16_x != nullptr && d_flm_val != nullptr && M >= 1 && M <= 8 &&
          (lm_mode == 6 || d_slot_spec_params != nullptr)) {
        const bool is_spec_ex_m = (lm_mode == 5);
        const bool want_short_fused_hip =
            (!is_spec_ex_m &&
             target_lm_shortlist.active && lm_head_target_short.ptr != nullptr &&
             lm_head_target_short.qtype == GGML_NVFP4 &&
             (lm_head_target_short.cols & 127) == 0 &&
             (lm_head_target_short.p6_dense_active == 0u && (lm_head_target_short.row_bytes & 15) == 0) &&
             M <= target_lm_shortlist.max_M && grammar_bitmap_cap == 0 &&
             !sdl_aql_capturing);
        bool hip_fused_capturing = false;
        if (want_short_fused_hip) {
          cudaStreamCaptureStatus hip_fused_cap_st = cudaStreamCaptureStatusNone;
          hip_fused_capturing =
              (cudaStreamIsCapturing(stream, &hip_fused_cap_st) == cudaSuccess &&
               hip_fused_cap_st == cudaStreamCaptureStatusActive);
        }
        const bool use_short_fused = want_short_fused_hip && !hip_fused_capturing;
        if (use_short_fused) {
          dispatch_rdna35_lm_head_nvfp4_fused_greedy(
              lm_head_target_short, d_mixed, d_fp16_x, head_mixed_q8b16_ready,
              M, M, std::max<int32_t>(1, seqs_S),
              r_tok_bi, r_tok_s, nullptr, nullptr, 0, 0,
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
              nullptr, nullptr, nullptr, nullptr,
              d_next_toks, stream, d_flm_margin);
          target_lm_shortlist.dispatch_remap_fused_greedy(
              M, stream, d_next_toks,
              nullptr, nullptr, nullptr,
              r_tok_bi, d_flm_margin, nullptr,
              target_lm_shortlist.d_row_need_fallback,
              target_lm_shortlist.d_need_full_fallback);
          if (target_lm_shortlist.d_telemetry != nullptr) {
            strata::hyperdrive::k_hd_finalize_shortlist_fallback<false><<<1, 32, 0, stream>>>(
                target_lm_shortlist.d_need_full_fallback, nullptr, target_lm_shortlist.d_telemetry);
          }
          int32_t h_need_fb = 0;
          CUDA_CHECK(cudaMemcpyAsync(&h_need_fb, target_lm_shortlist.d_need_full_fallback,
                                     sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          if (h_need_fb != 0) {
            dispatch_rdna35_lm_head_nvfp4_fused_greedy(
                lm_head, d_mixed, d_fp16_x, head_mixed_q8b16_ready,
                M, M, std::max<int32_t>(1, seqs_S),
                r_tok_bi, r_tok_s, nullptr, nullptr, 0, 0,
                d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
                nullptr, nullptr, nullptr, nullptr,
                d_next_toks, stream, d_flm_margin);
          }
        } else {
          dispatch_rdna35_lm_head_nvfp4_fused_greedy(
              lm_head, d_mixed, d_fp16_x, head_mixed_q8b16_ready,
              M, M, std::max<int32_t>(1, seqs_S),
              r_tok_bi, r_tok_s, is_spec_ex_m ? d_slot_spec_params : nullptr,
              is_spec_ex_m ? d_grammar_bitmaps : nullptr, grammar_bitmap_words, grammar_bitmap_cap,
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx,
              is_spec_ex_m ? d_ver_row_draft_tok : nullptr,
              is_spec_ex_m ? d_ver_accepted : nullptr,
              is_spec_ex_m ? d_ver_corr_tok : nullptr,
              is_spec_ex_m ? d_ver_noeos_tok : nullptr,
              d_next_toks, stream, d_flm_margin);
        }
        lm_fused_greedy_done = true;
      }
#endif
      if (!lm_fused_greedy_done) {
#ifdef STRATA_GPU
      // Guard non-lm_mode==7 shortlist argmax against silent OOV drops on greedy-only
      // lm_mode==6: require a real full-248K fallback path (CUDA Graph Conditional IF
      // or eager D2H check) + dyn_ctx + LSE confidence detection (compute_lse=true). Callers
      // needing full logits (lm_mode==0/4), spec verify with SlotSpecParams (lm_mode==5),
      // sampled verify (lm_mode==8/9), or no guarded fallback (e.g. capture without
      // Conditional-IF / HIP capture) bypass shortlist and run exact full 248K lm_head directly.
      // Short-circuit before cudaStreamIsCapturing so default lossless (STRATA_TARGET_SHORTLIST=0)
      // incurs zero extra CUDA driver API calls.
      const bool short_non_lm7_cand =
          (target_lm_shortlist.active && lm_head_target_short.ptr != nullptr &&
           M <= target_lm_shortlist.max_M && lm_mode == 6);
      bool fb_is_capturing = false;
      bool fb_can_cond_if = false;
      bool fb_can_fallback = false;
      bool short_non_lm7_qtype_ok = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
      cudaGraph_t fb_root_g = nullptr;
#endif
      if (short_non_lm7_cand) {
        probe_shortlist_fallback_capture(
            &fb_is_capturing, &fb_can_cond_if, &fb_can_fallback
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            , &fb_root_g
#endif
        );
        short_non_lm7_qtype_ok =
            (lm_head_target_short.qtype == GGML_NVFP4) || (!fb_is_capturing);
      }
      const bool short_non_lm7_ok =
          (short_non_lm7_cand && lm_mode == 6 &&
           grammar_bitmap_cap == 0 && fb_can_fallback && short_non_lm7_qtype_ok);
      if (short_non_lm7_cand && lm_mode == 6 && !short_non_lm7_ok) {
        static bool logged_short_bypass = false;
        if (!logged_short_bypass) {
          logged_short_bypass = true;
          fprintf(stderr,
                  "[STRATA-HYPERDRIVE] Bypassing unguarded shortlist on lm_mode=%d "
                  "(capturing=%d cond_if=%d grammar=%d) -> using exact full %d-row lm_head\n",
                  lm_mode, fb_is_capturing ? 1 : 0, fb_can_cond_if ? 1 : 0,
                  grammar_bitmap_cap > 0 ? 1 : 0, cfg.vocab);
        }
      }
      if (short_non_lm7_ok) {
        const bool short_use_f16_g =
            (head_mixed_h_ready && head_mixed_h_ptr != nullptr &&
             lm_head_target_short.qtype == GGML_NVFP4);
        if (short_use_f16_g) {
          dispatch_multi_nvfp4_f16in_cuda(&lm_head_target_short, target_lm_shortlist.d_short_logits,
                                          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          head_mixed_h_ptr, M, 1.0f, stream);
        } else {
          const bool skip_lm_x = (head_mixed_e4m3_ready && is_w3_qtype(lm_head_target_short.qtype));
          if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head_target_short.qtype)) {
            launch_quant_q8_1(d_mixed, q_mix_u, H, M, stream);
          }
          dispatch_gemm_q8_1_cuda(
              lm_head_target_short, q_mix_u, d_mixed, M, target_lm_shortlist.d_short_logits, 1.0f, stream,
              (lm_head_target_short.qtype == GGML_NVFP4) ? nullptr : cublas,
              nullptr, d_fp16_x, skip_lm_x, nv_mix_u, eff_dense_nv_min_m);
        }

        strata::hyperdrive::ShortlistDynCtxParams dyn_ctx_g{};
        if (df2_dyn_ctx_enabled() && d_df2_dyn_ctx_ids != nullptr && d_df2_dyn_ctx_cnt != nullptr) {
          dyn_ctx_g.d_dyn_ctx_ids  = d_df2_dyn_ctx_ids;
          dyn_ctx_g.d_dyn_ctx_cnt  = d_df2_dyn_ctx_cnt;
          dyn_ctx_g.d_slot_ids     = batch_seqs ? ((d_b_slot_ids != nullptr) ? d_b_slot_ids : df2.d_b_slot_ids) : nullptr;
          dyn_ctx_g.fixed_slot_id  = kDf2SingleDynSlot;
          dyn_ctx_g.dyn_slot_cap   = kDf2DynSlots;
          dyn_ctx_g.dyn_ctx_stride = kDf2DynCtxMax;
        }

        const int32_t eff_S_g = std::max<int32_t>(1, seqs_S);
        // [P1-6(a),(b)] Gate Hyper-LMHead Tier B on uniform non-ragged batches with seqs_S > 0 && M <= 64!
        const bool use_hyperlm_g =
            (hyperlmhead_cfg.enabled && hyperlmhead_rt.initialized &&
             target_lm_shortlist.d_full_to_short != nullptr &&
             !use_ragged && seqs_S > 0 && M <= strata::hyperlmhead::kHyperLmMaxTreeNodes);
        const bool can_hyperlm_comp_g =
            (use_hyperlm_g && head_mixed_h_ready && head_mixed_h_ptr != nullptr &&
             lm_head.qtype == GGML_NVFP4 && grammar_bitmap_cap == 0 &&
             hyperlmhead_rt.d_h_fb_f16 != nullptr && hyperlmhead_rt.d_comp_partials != nullptr);

        // [P1-3] Unconditionally inject draft tree tokens into V_dyn before shortlist scoring
        if (use_hyperlm_g && df2_dyn_ctx_enabled() && d_step_toks != nullptr &&
            d_w2_in_shortlist != nullptr && d_df2_dyn_ctx_ids != nullptr &&
            d_df2_dyn_ctx_cnt != nullptr && d_df2_dyn_ctx_cursor != nullptr) {
          const int32_t hl_n_seqs_g = std::max<int32_t>(1, M / eff_S_g);
          k_df2_dyn_ctx_append_toks<<<static_cast<uint32_t>(hl_n_seqs_g), 256, 0, stream>>>(
              d_step_toks, eff_S_g, nullptr, eff_S_g, nullptr,
              dyn_ctx_g.d_slot_ids, kDf2SingleDynSlot, hl_n_seqs_g, kDf2DynSlots,
              d_w2_in_shortlist, cfg.vocab, kDf2DynCtxMax,
              d_df2_dyn_ctx_ids, d_df2_dyn_ctx_cnt, d_df2_dyn_ctx_cursor);
        }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        cudaGraphConditionalHandle h_greedy_fb = 0;
        cudaGraphConditionalHandle h_comp_fb_g = 0;
        if (fb_can_cond_if) {
          if (cudaGraphConditionalHandleCreate(&h_greedy_fb, fb_root_g, 0, 0) != cudaSuccess) {
            h_greedy_fb = 0;
          }
          if (h_greedy_fb != 0 && can_hyperlm_comp_g && M <= 32) {
            if (cudaGraphConditionalHandleCreate(&h_comp_fb_g, fb_root_g, 0, 0) != cudaSuccess) {
              h_comp_fb_g = 0;
            }
          }
        }
#endif
        target_lm_shortlist.dispatch_verify_with_dyn_ctx<SlotSpecParams>(
            target_lm_shortlist.d_short_logits, lm_head,
            short_use_f16_g ? head_mixed_h_ptr : nullptr,
            short_use_f16_g ? nullptr : d_mixed,
            M, stream, dyn_ctx_g,
            nullptr, r_tok_bi, d_next_toks, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            target_lm_shortlist.d_row_need_fallback,
            target_lm_shortlist.d_need_full_fallback,
            /*compute_lse=*/true,
            -2e30f, -1.0f, -1.0f
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            , use_hyperlm_g ? cudaGraphConditionalHandle(0) : h_greedy_fb
#endif
            , nullptr, nullptr, eff_S_g,
            use_hyperlm_g ? hyperlmhead_rt.d_log_z_short_only : nullptr);

        const int32_t hl_max_fb_g = std::max<int32_t>(
            1, std::min<int32_t>(hyperlmhead_cfg.max_fb_rows, strata::hyperlmhead::kHyperLmMaxCompactedRows));
        if (use_hyperlm_g) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
          if (h_greedy_fb != 0) {
            strata::hyperlmhead::k_hyperlmhead_ancestral_tree_walk<true><<<1, 32, 0, stream>>>(
                M, eff_S_g, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                tree_alt_start, d_tree_alt_start,
                target_lm_shortlist.d_max_logit, target_lm_shortlist.d_second_logit,
                target_lm_shortlist.d_log_z_short, d_next_toks,
                target_lm_shortlist.d_row_need_fallback,
                hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh, hl_max_fb_g,
                /*has_draft_toks=*/false,
                hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                target_lm_shortlist.d_need_full_fallback, h_comp_fb_g, h_greedy_fb,
                hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
          } else
#endif
          {
            strata::hyperlmhead::k_hyperlmhead_ancestral_tree_walk<false><<<1, 32, 0, stream>>>(
                M, eff_S_g, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                tree_alt_start, d_tree_alt_start,
                target_lm_shortlist.d_max_logit, target_lm_shortlist.d_second_logit,
                target_lm_shortlist.d_log_z_short, d_next_toks,
                target_lm_shortlist.d_row_need_fallback,
                hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh, hl_max_fb_g,
                /*has_draft_toks=*/false,
                hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                target_lm_shortlist.d_need_full_fallback
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                , cudaGraphConditionalHandle(0), cudaGraphConditionalHandle(0)
#endif
                , hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
          }
        }

        const bool skip_lm_x_f = ((lm_head.qtype == GGML_I4_H && hip_m1_head_fwht) ||
                                  (head_mixed_e4m3_ready && is_w3_qtype(lm_head.qtype)) ||
                                  (head_mixed_q8b16_ready && lm_head.qtype == GGML_NVFP4 && M <= 8));
        auto emit_full_greedy_fallback = [&](cudaStream_t fb_stream) {
          if (head_mixed_h_ready && head_mixed_h_ptr != nullptr && lm_head.qtype == GGML_NVFP4) {
            dispatch_multi_nvfp4_f16in_cuda(&lm_head, d_logits, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            head_mixed_h_ptr, M, 1.0f, fb_stream);
          } else {
            if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head.qtype)) {
              launch_quant_q8_1(d_mixed, q_mix_u, H, M, fb_stream);
            }
            dispatch_gemm_q8_1_cuda(lm_head, q_mix_u, d_mixed, M, d_logits, 1.0f, fb_stream,
                                    nullptr, nullptr, d_fp16_x, skip_lm_x_f, nv_mix_u, eff_dense_nv_min_m);
          }
          k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, M), 256, 0, fb_stream>>>(d_logits, cfg.vocab, d_argmax_val, d_argmax_idx);
          k_argmax_stage2_batch<<<dim3(1, M), kArgmaxBlocks, 0, fb_stream>>>(d_argmax_val, d_argmax_idx, d_next_toks);
        };

        auto emit_hyperlm_comp_greedy = [&](cudaStream_t fb_stream, int32_t max_rows) {
          const int32_t cap_r = std::max<int32_t>(1, std::min<int32_t>(max_rows, strata::hyperlmhead::kHyperLmMaxCompactedRows));
          const dim3 g_gath(static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(cap_r));
          strata::hyperlmhead::k_hyperlmhead_gather_fb_rows_f16<<<g_gath, 256, 0, fb_stream>>>(
              head_mixed_h_ptr, hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
              cap_r, H, hyperlmhead_rt.d_h_fb_f16);
          const dim3 g_comp(static_cast<uint32_t>(strata::hyperlmhead::kHyperLmCompSplits),
                            static_cast<uint32_t>(cap_r));
          strata::hyperlmhead::k_hyperlmhead_complement_nvfp4_split<void><<<g_comp, 256, 0, fb_stream>>>(
              lm_head.ptr, lm_head.row_bytes, cfg.vocab, H,
              lm_head.p6_dense_active, lm_head.p6_dense_base_off, lm_head.uniform_s2,
              hyperlmhead_rt.d_h_fb_f16, target_lm_shortlist.d_full_to_short,
              hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb, cap_r, eff_S_g,
              r_tok_bi, nullptr, nullptr, hyperlmhead_rt.d_comp_partials);
          strata::hyperlmhead::k_hyperlmhead_complement_merge<<<static_cast<uint32_t>(cap_r), 32, 0, fb_stream>>>(
              hyperlmhead_rt.d_comp_partials, hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb, cap_r,
              nullptr, hyperlmhead_rt.d_log_z_short_only,
              target_lm_shortlist.d_max_logit, target_lm_shortlist.d_second_logit,
              target_lm_shortlist.d_noeos_logit, d_next_toks, nullptr, nullptr,
              nullptr, target_lm_shortlist.d_log_z_short, nullptr);
        };

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (h_greedy_fb != 0) {
          if (h_comp_fb_g != 0) {
            CUDA_CHECK(strata::hyperdrive::inject_conditional_fallback_direct_capture(
                stream, hd_short_fb_cap_stream, h_comp_fb_g,
                [&](cudaStream_t fb_stream) {
                  emit_hyperlm_comp_greedy(fb_stream, hl_max_fb_g);
                  strata::hyperlmhead::k_hyperlmhead_post_rescore_check<true><<<1, 32, 0, fb_stream>>>(
                      M, eff_S_g, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                      tree_alt_start, d_tree_alt_start,
                      target_lm_shortlist.d_max_logit, target_lm_shortlist.d_second_logit,
                      target_lm_shortlist.d_log_z_short, d_next_toks,
                      target_lm_shortlist.d_row_need_fallback,
                      hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh,
                      /*has_draft_toks=*/false,
                      hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                      hyperlmhead_rt.d_post_escalate, h_greedy_fb,
                      hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
                }));
          }
          CUDA_CHECK(strata::hyperdrive::inject_conditional_fallback_direct_capture(
              stream, hd_short_fb_cap_stream, h_greedy_fb, emit_full_greedy_fallback));
        } else
#endif
        if (!fb_is_capturing && !sdl_aql_capturing) {
          if (use_hyperlm_g) {
            int32_t h_m_fb = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_m_fb, hyperlmhead_rt.d_m_fb,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (h_m_fb > 0) {
              if (can_hyperlm_comp_g && h_m_fb <= hl_max_fb_g) {
                emit_hyperlm_comp_greedy(stream, h_m_fb);
                strata::hyperlmhead::k_hyperlmhead_post_rescore_check<false><<<1, 32, 0, stream>>>(
                    M, eff_S_g, r_tok_bi, d_step_toks, target_lm_shortlist.d_full_to_short, cfg.vocab,
                    tree_alt_start, d_tree_alt_start,
                    target_lm_shortlist.d_max_logit, target_lm_shortlist.d_second_logit,
                    target_lm_shortlist.d_log_z_short, d_next_toks,
                    target_lm_shortlist.d_row_need_fallback,
                    hyperlmhead_cfg.margin_thresh, hyperlmhead_cfg.ptop1_thresh,
                    /*has_draft_toks=*/false,
                    hyperlmhead_rt.d_fb_rows, hyperlmhead_rt.d_m_fb,
                    hyperlmhead_rt.d_post_escalate
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                    , cudaGraphConditionalHandle(0)
#endif
                    , hyperlmhead_cfg.argmax_cert_enabled, static_cast<const float*>(nullptr));
                int32_t h_post_esc_g = 0;
                CUDA_CHECK(cudaMemcpyAsync(&h_post_esc_g, hyperlmhead_rt.d_post_escalate,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (h_post_esc_g != 0) {
                  emit_full_greedy_fallback(stream);
                }
              } else {
                emit_full_greedy_fallback(stream);
              }
            }
          } else {
            int32_t h_need_fb = 0;
            CUDA_CHECK(cudaMemcpyAsync(&h_need_fb, target_lm_shortlist.d_need_full_fallback,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (h_need_fb != 0) {
              emit_full_greedy_fallback(stream);
            }
          }
        } else {
          emit_full_greedy_fallback(stream);
        }
      } else
#endif
      {
      if (head_mixed_h_ready && head_mixed_h_ptr != nullptr) {
        dispatch_multi_nvfp4_f16in_cuda(&lm_head, d_logits, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        head_mixed_h_ptr, M, 1.0f, stream);
      } else {
        // Pass cublas + d_fp16_x with d_fp16_w=nullptr: enables zero-scratch in-place BF16 cuBLAS for BF16 lm_head at M>=12!
        const bool skip_lm_x = ((lm_head.qtype == GGML_I4_H && hip_m1_head_fwht) ||
                                (head_mixed_e4m3_ready && is_w3_qtype(lm_head.qtype)) ||
                                (head_mixed_q8b16_ready && lm_head.qtype == GGML_NVFP4 && M <= 8));
        if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head.qtype)) launch_quant_q8_1(d_mixed, q_mix_u, H, M);  // [W7-A]
        dispatch_gemm_q8_1_cuda(lm_head, q_mix_u, d_mixed, M, d_logits, 1.0f, stream, cublas, nullptr, d_fp16_x, skip_lm_x, nv_mix_u, eff_dense_nv_min_m);
      }
      if (lm_mode == 5 && d_ver_accepted != nullptr && d_slot_spec_params != nullptr) {
        const int32_t eff_S_u = std::max<int32_t>(1, seqs_S);
        const bool use_sp1_u = (M <= 64 && d_flm_val != nullptr && d_ver_p1_max_l != nullptr);
        if (use_sp1_u) {
          k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(M)), 256, 0, stream>>>(
              d_logits, cfg.vocab, M, eff_S_u,
              r_tok_bi, r_tok_s, d_slot_spec_params,
              d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx);
          k_spec_verify_pass1_reduce<<<static_cast<unsigned>(M), 32, 0, stream>>>(
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx, M,
              d_ver_p1_max_l, d_ver_p1_argmax, d_ver_p1_noeos, nullptr);
        }
        k_spec_verify_logits_batch<<<M, 256, 0, stream>>>(
            d_logits, cfg.vocab, M, eff_S_u,
            r_tok_bi, r_tok_s, d_slot_spec_params, d_ver_row_draft_tok, nullptr,
            nullptr, nullptr, d_ver_accepted, d_ver_corr_tok,
            nullptr, nullptr, nullptr, d_ver_noeos_tok,
            d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            use_sp1_u ? d_ver_p1_max_l : nullptr,
            use_sp1_u ? d_ver_p1_argmax : nullptr,
            use_sp1_u ? d_ver_p1_noeos : nullptr);
      } else if ((lm_mode == 8 || lm_mode == 9) && d_ver_accepted != nullptr && d_slot_spec_params != nullptr) {
        // Safe exact unfused fallback if STRATA_NO_FUSED_LM=1 or STRATA_LM_FUSED_SAMPLED_TOPK=0
        k_spec_verify_logits_batch<<<M, 256, 0, stream>>>(
            d_logits, cfg.vocab, M, std::max<int32_t>(1, seqs_S),
            r_tok_bi, r_tok_s, d_slot_spec_params, d_ver_row_draft_tok, d_ver_row_draft_q,
            d_ver_row_q_ids, d_ver_row_q_probs, d_ver_accepted, d_ver_corr_tok,
            d_ver_p_ids, d_ver_p_probs, d_ver_p_nkeep, d_ver_noeos_tok,
            d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            nullptr, nullptr, nullptr);
      } else if (lm_mode != 4) {
        k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, M), 256, 0, stream>>>(d_logits, cfg.vocab, d_argmax_val, d_argmax_idx);
        k_argmax_stage2_batch<<<dim3(1, M), kArgmaxBlocks, 0, stream>>>(d_argmax_val, d_argmax_idx, d_next_toks);
      }
      }
      }
    }
    if (defer_df2_ovl_wait && !prof_on) {
      df2_preproj_wait_pending = df2_preproj_launched;
      df2_ovl_wait_pending = df2_ovl_launched;
    } else if (df2_ovl_launched) {
      CUDA_CHECK(cudaStreamWaitEvent(stream, ev_df2_ovl_done, 0));
    } else if (df2_preproj_launched) {
      CUDA_CHECK(cudaStreamWaitEvent(stream, ev_df2_preproj_done, 0));
    }
    if (prof_on) {
      prof_mark(p_lm);
      prof_finish_async();
      if (b8_prof_force_step && d_prof_stats != nullptr && !prof_layer_cap.empty()) {
        std::vector<int32_t> h_prof(static_cast<size_t>(prof_stats_layers) * 513u, 0);
        CUDA_CHECK(cudaMemcpy(h_prof.data(), d_prof_stats, h_prof.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int32_t li = 0; li < cfg.n_layers && li < static_cast<int32_t>(prof_layer_cap.size()); ++li) {
          const int32_t cap = prof_layer_cap[static_cast<size_t>(li)];
          if (cap <= 0) continue;
          const int32_t nu = h_prof[static_cast<size_t>(li)];
          prof_u_tot += nu;
          const int32_t n_rd = std::min<int32_t>(nu, cap);
          if (nu > 0 && nu <= 512) {
            const int32_t* hcnt = h_prof.data() + prof_stats_layers + static_cast<size_t>(li) * 512u;
            for (int32_t ui = 0; ui < n_rd; ++ui) {
              const int c = hcnt[ui];
              if (c == 1) ++prof_c1;
              else if (c == 2) ++prof_c2;
              else if (c == 3) ++prof_c3;
              else if (c == 4) ++prof_c4;
              else if (c <= 8) ++prof_c5_8;
              else ++prof_c9p;
            }
          }
        }
      }
      int32_t cur_pos0 = 0;
      CUDA_CHECK(cudaMemcpy(&cur_pos0, d_step_pos, sizeof(int32_t), cudaMemcpyDeviceToHost));
      const double tot = p_ple + p_hc + p_gdn_p + p_gdn_r + p_att_p + p_qsa_p + p_qsa_sc + p_qsa_tk + p_att_f + p_moe_rt + p_moe_gu + p_moe_dn + p_shexp + p_comb + p_lm;
      fprintf(stderr,
              "[STRATA-PROF] pos0=%d M=%d total=%.1fms (%.1f tok/s) | ple=%.1f hc=%.1f gdn_p=%.1f gdn_r=%.1f att_p=%.1f qsa_p=%.1f qsa_sc=%.1f qsa_tk=%.1f att_f=%.1f moe_rt=%.1f moe_gu=%.1f moe_dn=%.1f shexp=%.1f comb=%.1f lm=%.1f",
              cur_pos0, M, tot, (tot > 1e-3 ? static_cast<double>(M) * 1000.0 / tot : 0.0),
              p_ple, p_hc, p_gdn_p, p_gdn_r, p_att_p, p_qsa_p, p_qsa_sc, p_qsa_tk, p_att_f, p_moe_rt, p_moe_gu, p_moe_dn, p_shexp, p_comb, p_lm);
      if (b8_prof_force_step && prof_u_tot > 0) {
        fprintf(stderr, " | uniq/L=%.1f c1=%.1f c2=%.1f c3=%.1f c4=%.1f c5_8=%.1f c9p=%.1f",
                static_cast<double>(prof_u_tot) / cfg.n_layers,
                static_cast<double>(prof_c1) / cfg.n_layers,
                static_cast<double>(prof_c2) / cfg.n_layers,
                static_cast<double>(prof_c3) / cfg.n_layers,
                static_cast<double>(prof_c4) / cfg.n_layers,
                static_cast<double>(prof_c5_8) / cfg.n_layers,
                static_cast<double>(prof_c9p) / cfg.n_layers);
      }
      fprintf(stderr, "\n");
      if (!prof_async) {
        CUDA_CHECK(cudaEventDestroy(pev_a));
        CUDA_CHECK(cudaEventDestroy(pev_b));
      }
    }
  }

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_LMHEAD_FWD

#ifdef QWEN_FLASH_SEC_LMHEAD_FUSED_CHECK
#ifdef STRATA_GPU
  void probe_shortlist_fallback_capture(
      bool* out_is_capturing,
      bool* out_can_cond_if,
      bool* out_can_fallback
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
      , cudaGraph_t* out_root_g
#endif
      ) const {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_cap =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);
    bool can_if = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    cudaGraph_t root_g = hd_short_fb_root_g;
    if (is_cap && root_g == nullptr) {
      unsigned long long cap_id = 0;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      if (strata::hyperdrive::hd_stream_get_capture_info(
              stream, &cap_st, &cap_id, &root_g, &deps, &nd) != cudaSuccess) {
        root_g = nullptr;
      }
    }
    can_if = (is_cap && root_g != nullptr && hd_short_fb_cap_stream != nullptr);
    if (out_root_g != nullptr) *out_root_g = root_g;
#endif
    if (out_is_capturing != nullptr) *out_is_capturing = is_cap;
    if (out_can_cond_if  != nullptr) *out_can_cond_if  = can_if;
    if (out_can_fallback != nullptr) *out_can_fallback = can_if || (!is_cap && !sdl_aql_capturing);
  }

  bool can_use_fused_lm_plain(int32_t M) const {
#ifndef STRATA_HIP_AMD
    const bool no_fused_lm = strata_fused_lm_disabled();
    if (no_fused_lm || M < 1 || M > kDf2MaxBatchM) return false;
    if (M < 4 && !fused_lm_m1_enabled()) return false;
    if (d_hc_gate == nullptr || d_flm_val == nullptr) return false;
    if (lm_head.qtype == GGML_NVFP4) {
      return (lm_head.cols == cfg.hidden &&
              (lm_head.cols & 63) == 0 &&
              (lm_head.p6_dense_active ? ((lm_head.cols & 255) == 0) : ((lm_head.row_bytes & 15) == 0)) &&
              !(has_blackwell_fp4_tc && M >= dense_nvfp4_mma_min_m));
    }
    if (lm_head.qtype == GGML_BF16 && lm_head.p5_bf16_active == 0u) {
      return (lm_head.cols == cfg.hidden &&
              lm_head.row_bytes == lm_head.cols * 2 &&
              (lm_head.cols & 63) == 0 &&
              (reinterpret_cast<uintptr_t>(lm_head.ptr) & 15) == 0);
    }
    return false;
#else
    (void)M;
    return false;
#endif
  }

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_LMHEAD_FUSED_CHECK

#ifdef QWEN_FLASH_SEC_LMHEAD_W8C_KERNELS
// =============================================================================
// [W8-C] Target-Matched DFlash2 Teacher Extractor, Shared Weights Export &
//        Parity Verifier (100% Strictly Lossless 0.0 KL, Zero-Conflict Tail)
// =============================================================================
#ifdef STRATA_GPU
namespace strata {

// [W8-C] Dequantize a row slice [r0 .. r0 + rc - 1] of any target weight matrix
//        (including Planar-P6 NVFP4, raw NVFP4, Q8_0, Q8_P, BF16, F16, F32) -> BF16!
__global__ __launch_bounds__(256)
void k_w8c_dequant_mat_bf16(
    const uint8_t* __restrict__ w_ptr,
    int32_t qtype, int32_t rb, int32_t V, int32_t K,
    uint8_t p6_active, uint8_t p6_bo, float p6_s2,
    int32_t r0, int32_t rc,
    uint16_t* __restrict__ dst_bf16) {
  const int r_loc = static_cast<int>(blockIdx.y);
  const int c     = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (r_loc >= rc || c >= K) return;
  const int r = r0 + r_loc;
  if (r < 0 || r >= V) return;

  const size_t out_idx = static_cast<size_t>(r_loc) * static_cast<size_t>(K) + static_cast<size_t>(c);
  if (qtype == GGML_BF16) {
    dst_bf16[out_idx] = __ldg(reinterpret_cast<const uint16_t*>(w_ptr + static_cast<size_t>(r) * rb) + c);
    return;
  }

  float v = 0.0f;
  if (qtype == GGML_NVFP4) {
    if (p6_active != 0u) {
      const int q_rb  = K >> 1;
      const int s6_rb = nvfp4_p6_s6_row_bytes(K);
      const uint8_t byte = __ldg(w_ptr + static_cast<size_t>(r) * q_rb + (c >> 1));
      const uint8_t nib  = ((c & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);
      const uint32_t* s32 = reinterpret_cast<const uint32_t*>(
          w_ptr + static_cast<size_t>(V) * q_rb + static_cast<size_t>(r) * s6_rb);
      const uint8_t sc_b = nvfp4_p6_get_u8_ldg(s32, c >> 4, p6_bo);
      v = e2m1_nibble_to_fp32(nib) * fp8_e4m3_to_fp32(sc_b) * p6_s2;
    } else {
      const uint8_t* row = w_ptr + static_cast<size_t>(r) * rb;
      const uint8_t byte = __ldg(row + (c >> 1));
      const uint8_t nib  = ((c & 1) == 0) ? (byte & 0x0Fu) : (byte >> 4);
      const uint8_t sc_b = __ldg(row + nvfp4_scale_off(K) + (c >> 4));
      const float   s2   = __ldg(reinterpret_cast<const float*>(row + nvfp4_s2_off(K)));
      v = e2m1_nibble_to_fp32(nib) * fp8_e4m3_to_fp32(sc_b) * s2;
    }
  } else if (qtype == GGML_Q8_0) {
    const uint8_t* bp = w_ptr + static_cast<size_t>(r) * rb + static_cast<size_t>(c >> 5) * 34;
    const uint16_t dh = static_cast<uint16_t>(__ldg(bp)) | (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
    v = fp16_bits_to_fp32(dh) * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(bp + 2) + (c & 31)));
  } else if (qtype == GGML_Q8_P) {
    const uint8_t* row = w_ptr + static_cast<size_t>(r) * rb;
    const uint16_t dh  = __ldg(reinterpret_cast<const uint16_t*>(row + q8p_scale_off(K)) + (c >> 5));
    v = fp16_bits_to_fp32(dh) * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(row) + c));
  } else if (qtype == GGML_F16) {
    v = fp16_bits_to_fp32(__ldg(reinterpret_cast<const uint16_t*>(w_ptr + static_cast<size_t>(r) * rb) + c));
  } else if (qtype == GGML_F32) {
    v = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(r) * rb) + c);
  }
  if (!isfinite(v)) v = 0.0f;
  uint32_t bits = __float_as_uint(v);
  uint32_t lsb  = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  dst_bf16[out_idx] = static_cast<uint16_t>(bits >> 16);
}

// [W8-C] Single-pass strided Stage-1 exact FP64 partial LSE + Top-16 over full vocab (<= 524,288)
__global__ __launch_bounds__(256)
void k_w8c_topk_lse_stage1(
    const float* __restrict__ logits,
    int32_t n_pos, int32_t vocab,
    float*   __restrict__ part_vals,  // [n_pos, 256, 16]
    int32_t* __restrict__ part_ids,   // [n_pos, 256, 16]
    float*   __restrict__ part_max,   // [n_pos, 256]
    double*  __restrict__ part_sum) { // [n_pos, 256]
  const int p   = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x);
  if (p >= n_pos) return;
  const int tid  = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int grp  = tid >> 3, sub = tid & 7;
  const float* row = logits + static_cast<size_t>(p) * static_cast<size_t>(vocab);

  float   lv[8];
  int32_t li[8];
  int n_loc = 0;
  float tmax = -1e30f;
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t sec = blk + ((r * 32 + grp) << 8);
    const int32_t idx = (sec << 3) + sub;
    if (idx >= vocab) break;
    const float raw = __ldg(row + idx);
    const float v   = isfinite(raw) ? raw : -1e30f;
    lv[n_loc] = v;
    li[n_loc] = idx;
    if (v > tmax) tmax = v;
    ++n_loc;
  }

  __shared__ float   sv[16];
  __shared__ int32_t si[16];
  __shared__ float   wv[8];
  __shared__ int32_t wi[8];
  __shared__ float   s_bmax;
  __shared__ double  s_sum[256];

  // 1. Exact CTA max + FP64 partial sum-exp for full-vocab LSE
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    tmax = fmaxf(tmax, __shfl_down_sync(0xFFFFFFFFu, tmax, off));
  }
  if (lane == 0) wv[wid] = tmax;
  __syncthreads();
  if (tid == 0) {
    float bm = -1e30f;
    for (int w = 0; w < 8; ++w) bm = fmaxf(bm, wv[w]);
    s_bmax = bm;
  }
  __syncthreads();

  const double bmax_d = static_cast<double>(s_bmax);
  double tsum = 0.0;
  for (int j = 0; j < n_loc; ++j) {
    if (lv[j] > -1e29f) tsum += exp(static_cast<double>(lv[j]) - bmax_d);
  }
  s_sum[tid] = tsum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    __syncthreads();
  }
  if (tid == 0) {
    part_max[static_cast<size_t>(p) * 256 + blk] = s_bmax;
    part_sum[static_cast<size_t>(p) * 256 + blk] = s_sum[0];
  }

  // 2. Register-cached Top-16 per CTA
  for (int k = 0; k < 16; ++k) {
    float   bv = -1e30f;
    int32_t bi = -1;
    int best_j = -1;
    for (int j = 0; j < n_loc; ++j) {
      const float   v  = lv[j];
      const int32_t id = li[j];
      if (id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)))) {
        bv = v; bi = id; best_j = j;
      }
    }
    const int32_t my_bi = bi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f;
      int32_t fi = -1;
      for (int w = 0; w < 8; ++w) {
        if (wi[w] >= 0 && (wv[w] > fv || (wv[w] == fv && (fi < 0 || wi[w] < fi)))) {
          fv = wv[w]; fi = wi[w];
        }
      }
      sv[k] = fv;
      si[k] = fi;
    }
    __syncthreads();
    if (best_j >= 0 && my_bi >= 0 && my_bi == si[k]) {
      lv[best_j] = -1e30f;
      li[best_j] = -1;
    }
  }
  if (tid < 16) {
    const size_t out_off = (static_cast<size_t>(p) * 256 + blk) * 16 + tid;
    part_vals[out_off] = sv[tid];
    part_ids[out_off]  = si[tid];
  }
}

// [W8-C] Stage-2 exact FP64 full-vocab LSE + sorted Top-K (1 <= top_k <= 64)
__global__ __launch_bounds__(256)
void k_w8c_topk_lse_stage2(
    const float*   __restrict__ part_vals,  // [n_pos, 4096]
    const int32_t* __restrict__ part_ids,   // [n_pos, 4096]
    const float*   __restrict__ part_max,   // [n_pos, 256]
    const double*  __restrict__ part_sum,   // [n_pos, 256]
    int32_t n_pos, int32_t top_k,
    float*   __restrict__ out_vals,         // [n_pos, top_k]
    int32_t* __restrict__ out_ids,          // [n_pos, top_k]
    float*   __restrict__ out_lse) {        // [n_pos] (optional)
  const int p = static_cast<int>(blockIdx.x);
  if (p >= n_pos) return;
  const int tid  = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;

  __shared__ float   s_pm[256];
  __shared__ double  s_ps[256];
  __shared__ float   wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win_id;

  const float  pm = __ldg(part_max + static_cast<size_t>(p) * 256 + tid);
  const double ps = part_sum[static_cast<size_t>(p) * 256 + tid];
  s_pm[tid] = pm;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_pm[tid] = fmaxf(s_pm[tid], s_pm[tid + s]);
    __syncthreads();
  }
  const double gmax = static_cast<double>(s_pm[0]);
  s_ps[tid] = (ps > 0.0 && pm > -1e29f) ? (ps * exp(static_cast<double>(pm) - gmax)) : 0.0;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) s_ps[tid] += s_ps[tid + s];
    __syncthreads();
  }
  if (tid == 0 && out_lse != nullptr) {
    const double gs = s_ps[0];
    out_lse[p] = (gs > 0.0) ? static_cast<float>(gmax + log(gs)) : -1e30f;
  }

  constexpr int32_t N = 256 * 16;
  const float*   pv = part_vals + static_cast<size_t>(p) * N;
  const int32_t* pi = part_ids  + static_cast<size_t>(p) * N;
  float   lv[16];
  int32_t li[16];
  int n_loc = 0;
  for (int i = tid; i < N && n_loc < 16; i += 256) {
    lv[n_loc] = __ldg(pv + i);
    li[n_loc] = __ldg(pi + i);
    ++n_loc;
  }

  for (int k = 0; k < top_k; ++k) {
    float   bv = -1e30f;
    int32_t bi = -1;
    int best_j = -1;
    for (int j = 0; j < n_loc; ++j) {
      const float   v  = lv[j];
      const int32_t id = li[j];
      if (id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)))) {
        bv = v; bi = id; best_j = j;
      }
    }
    const int32_t my_bi = bi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f;
      int32_t fi = -1;
      for (int w = 0; w < 8; ++w) {
        if (wi[w] >= 0 && (wv[w] > fv || (wv[w] == fv && (fi < 0 || wi[w] < fi)))) {
          fv = wv[w]; fi = wi[w];
        }
      }
      s_win_id = fi;
      out_vals[static_cast<size_t>(p) * top_k + k] = fv;
      out_ids[static_cast<size_t>(p) * top_k + k]  = (fi >= 0) ? fi : 0;
    }
    __syncthreads();
    if (best_j >= 0 && my_bi >= 0 && my_bi == s_win_id) {
      lv[best_j] = -1e30f;
      li[best_j] = -1;
    }
  }
}

}  // namespace strata
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_LMHEAD_W8C_KERNELS
