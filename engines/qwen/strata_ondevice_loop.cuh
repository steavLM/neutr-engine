// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Device-resident conditional CUDA Graph request loop for Strata 177B Qwen3.8-Flash-Next.
// Reuses the 27B ondevice_loop.cuh architecture (seed kernel + cudaGraphCondTypeWhile
// conditional graph body + device-side control kernel), extended with a zero-host-roundtrip
// device-side Layer-1 PLE lookup kernel (k_dl_ple_lookup) for RAM-mapped PLE tables.
//
// Included by strata_qwen38_flash.cu after struct Qwen38Engine.
#pragma once

#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)
#ifdef STRATA_HIP_AMD
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>
#endif
namespace strata {

constexpr int32_t kDevLoopMaxEos = 8;

struct DevLoopPleCfg {
  int32_t enabled;             // 1 if cfg.ple_layer_id >= 0
  int32_t ngram_size;          // <= 8 (3 on Qwen3.8-Flash-Next)
  int32_t heads_per_ngram;     // 8 on Qwen3.8-Flash-Next
  int32_t n_heads;             // <= 32 (16 on Qwen3.8-Flash-Next)
  int32_t head_dim;            // 128 on Qwen3.8-Flash-Next
  int32_t eos_token_id;
  int32_t qtype;
  int32_t row_bytes;
  uint64_t multipliers[8];
  uint32_t head_offsets[32];
  uint32_t head_vocab_sizes[32];
};

struct DevLoopCtl {
  int32_t gen_cnt;             // tokens written to gen_ids so far (kept first for detok ABI)
  int32_t budget;              // max tokens to write to gen_ids (>= 1)
  int32_t ignore_eos;          // 1 = stop on budget only
  int32_t prompt_len;          // decode starts at this KV position
  int32_t n_eos;               // number of valid entries in eos[]
  int32_t eos[kDevLoopMaxEos];
  int32_t stop_reason;         // 0 running, 1 eos, 2 budget
  int32_t seed_skip_first;     // 0 = read *d_next_toks as gen_ids[0]; 1 = decode starting at first_tok
  int32_t first_tok;           // used when seed_skip_first == 1
  int32_t ple_hist_len;        // valid entries in ple_hist[0..7]
  int32_t ple_hist[8];         // ple_hist[0] = most recent prior token, ple_hist[1] = 2nd most recent
};

__device__ __forceinline__ bool dl_is_eos(const DevLoopCtl* c, int32_t t) {
  for (int32_t i = 0; i < c->n_eos && i < kDevLoopMaxEos; ++i) {
    if (c->eos[i] == t) return true;
  }
  return false;
}

__device__ __forceinline__ unsigned dl_decide(DevLoopCtl* c, int32_t t) {
  const bool eos = (c->ignore_eos == 0) && dl_is_eos(c, t);
  const bool more = (c->gen_cnt < c->budget) && !eos;
  c->stop_reason = more ? 0 : (eos ? 1 : 2);
  return more ? 1u : 0u;
}

__device__ __forceinline__ uint16_t dl_load_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t dl_load_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float dl_dequant_elem(int32_t qtype, const uint8_t* row, int32_t cols, int32_t tid) {
  if (qtype == GGML_IQ4_NL) {
    const int b = tid >> 5, j = tid & 31;
    const uint8_t* bp = row + b * 18;
    const uint8_t byte = bp[2 + (j & 15)];
    return fp16_bits_to_fp32(dl_load_u16(bp)) *
           static_cast<float>(d_kvalues_iq4nl[(j < 16) ? (byte & 0x0Fu) : (byte >> 4)]);
  } else if (qtype == GGML_F32) {
    const uint32_t bits = dl_load_u32(row + tid * 4);
    return __uint_as_float(bits);
  } else if (qtype == GGML_F16) {
    return fp16_bits_to_fp32(dl_load_u16(row + tid * 2));
  } else if (qtype == GGML_BF16) {
    return bf16_bits_to_fp32(dl_load_u16(row + tid * 2));
  } else if (qtype == GGML_Q8_0) {
    const int b = tid >> 5, j = tid & 31;
    const uint8_t* bp = row + b * 34;
    return fp16_bits_to_fp32(dl_load_u16(bp)) *
           static_cast<float>(static_cast<int8_t>(bp[2 + j]));
  } else if (qtype == GGML_Q4_0) {
    const int b = tid >> 5, j = tid & 31;
    const uint8_t* bp = row + b * 18;
    const uint8_t byte = bp[2 + (j & 15)];
    const int q = (j < 16) ? static_cast<int>(byte & 0x0Fu) : static_cast<int>(byte >> 4);
    return fp16_bits_to_fp32(dl_load_u16(bp)) * static_cast<float>(q - 8);
  } else if (qtype == GGML_Q5_0) {
    const int b = tid >> 5, j = tid & 31;
    const uint8_t* bp = row + b * 22;
    const uint32_t qh = dl_load_u32(bp + 2);
    const uint8_t byte = bp[6 + (j & 15)];
    const int low4 = (j < 16) ? static_cast<int>(byte & 0x0Fu) : static_cast<int>(byte >> 4);
    const int xh = static_cast<int>(((qh >> j) & 1u) << 4);
    return fp16_bits_to_fp32(dl_load_u16(bp)) * static_cast<float>((low4 | xh) - 16);
  } else if (qtype == GGML_Q2_0) {
    const int b = tid >> 6, j = tid & 63;
    const uint8_t* bp = row + b * 18;
    const int q = static_cast<int>((bp[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u);
    return fp16_bits_to_fp32(dl_load_u16(bp)) * static_cast<float>(q - 1);
  } else if (qtype == GGML_IQ4_XS) {
    const int b = tid >> 8, rem = tid & 255, ib = rem >> 5, j = rem & 31;
    const uint8_t* bp = row + b * 136;
    const float d = fp16_bits_to_fp32(dl_load_u16(bp));
    const uint16_t scales_h = dl_load_u16(bp + 2);
    const int ls = ((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                   (((scales_h >> (2 * ib)) & 3u) << 4);
    const float dl = d * static_cast<float>(ls - 32);
    const uint8_t byte = bp[8 + ib * 16 + (j & 15)];
    return dl * static_cast<float>(d_kvalues_iq4nl[(j < 16) ? (byte & 0x0Fu) : (byte >> 4)]);
  } else if (qtype == GGML_Q6_K) {
    const int b = tid >> 8, rem = tid & 255, h = rem >> 7, r128 = rem & 127;
    const int qslot = r128 >> 5, l = r128 & 31, is_hi = l >> 4;
    const uint8_t* bp = row + b * 210;
    const uint8_t hb = bp[128 + 32 * h + l];
    const uint8_t lb = bp[64 * h + (qslot & 1) * 32 + l];
    const int low4 = (qslot < 2) ? (lb & 0x0Fu) : (lb >> 4);
    const int hi2 = (hb >> (2 * qslot)) & 3u;
    const int q = (low4 | (hi2 << 4)) - 32;
    const int8_t sc = static_cast<int8_t>(bp[192 + 8 * h + is_hi + 2 * qslot]);
    return fp16_bits_to_fp32(dl_load_u16(bp + 208)) * static_cast<float>(sc) * static_cast<float>(q);
  } else if (qtype == GGML_NVFP4) {
    const int b16 = tid >> 4;
    const uint8_t byte = row[tid >> 1];
    const uint8_t nib = (tid & 1) ? (byte >> 4) : (byte & 0x0Fu);
    const uint8_t b_sc = row[nvfp4_scale_off(cols) + b16];
    const float sc = ((b_sc & 0x7Fu) == 0x7Fu) ? 0.0f : fp8_e4m3_to_fp32(b_sc);
    const float s2 = __uint_as_float(dl_load_u32(row + nvfp4_s2_off(cols)));
    const float d = sc * s2;
    return e2m1_nibble_to_fp32(nib) * d;
  }
  return 0.0f;
}

// Exact division-free 64-by-32 unsigned modulo (`x % d`, d > 0): avoids PTX `rem.u64`/`rem.u32`
// GPR spikes (~8 GPRs total!) so 512-thread PLE lookup kernels fit strictly under Blackwell's 40-reg tier (0 B spill!).
__device__ __forceinline__ uint64_t dl_mod_u64_u32(uint64_t x, uint32_t d) {
  const uint64_t d64 = static_cast<uint64_t>(d);
  uint64_t rem = 0ULL;
  #pragma unroll 1
  for (int b = 0; b < 64; ++b) {
    rem = (rem << 1) | (x >> 63);
    x <<= 1;
    if (rem >= d64) rem -= d64;
  }
  return rem;
}

// Vectorized 16-byte (8x BF16 -> 2x float4) coalesced row gather for native BF16 Engram/PLE tables
// (exact bit-for-bit match with scalar dl_dequant_elem(GGML_BF16, ...); 8x fewer C2C/HBM transactions!).
__device__ __forceinline__ void dl_dequant_row(
    int32_t qtype, const uint8_t* __restrict__ row, float* __restrict__ dst,
    int32_t hd, int32_t tid, int32_t stride) {
  if (qtype == GGML_BF16 &&
      ((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u &&
      (hd & 7) == 0) {
    const int32_t n_vec = hd >> 3;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(row);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    #pragma unroll 1
    for (int32_t v = tid; v < n_vec; v += stride) {
      const uint4 raw = __ldg(src4 + v);
      float4 f0;
      f0.x = __uint_as_float((raw.x & 0xFFFFu) << 16);
      f0.y = __uint_as_float(raw.x & 0xFFFF0000u);
      f0.z = __uint_as_float((raw.y & 0xFFFFu) << 16);
      f0.w = __uint_as_float(raw.y & 0xFFFF0000u);
      dst4[v * 2 + 0] = f0;
      float4 f1;
      f1.x = __uint_as_float((raw.z & 0xFFFFu) << 16);
      f1.y = __uint_as_float(raw.z & 0xFFFF0000u);
      f1.z = __uint_as_float((raw.w & 0xFFFFu) << 16);
      f1.w = __uint_as_float(raw.w & 0xFFFF0000u);
      dst4[v * 2 + 1] = f1;
    }
    return;
  }
  #pragma unroll 1
  for (int32_t col = tid; col < hd; col += stride) {
    dst[col] = dl_dequant_elem(qtype, row, hd, col);
  }
}

// Device-side Layer-1 PLE N-gram hash + history update + row dequantization (bit-exact with CPU lookup_ple_host_ram).
__global__ __launch_bounds__(512, 2)
void k_dl_ple_lookup(const int32_t* __restrict__ d_step_toks, DevLoopCtl* __restrict__ ctl,
                     const DevLoopPleCfg* __restrict__ pcfg, const uint8_t* __restrict__ d_ple_table,
                     float* __restrict__ d_ple_emb) {
  __shared__ uint64_t s_rows[32];
  __shared__ uint64_t s_mixed[8];

  // Pass 1 (lane 0): incremental N-gram XOR hash directly into s_mixed[] (zero ctx[8] local array!).
  if (threadIdx.x == 0) {
    const int32_t tok = d_step_toks[0];
    const int n_gram = (pcfg->ngram_size <= 8) ? pcfg->ngram_size : 8;
    const int64_t eos = static_cast<int64_t>(pcfg->eos_token_id);
    uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(tok)) * pcfg->multipliers[0];
    bool cut = false;
    const int hlen = ctl->ple_hist_len;
    #pragma unroll 1
    for (int s = 1; s < n_gram; ++s) {
      const int32_t prev_t = (cut || hlen < s) ? -1 : ctl->ple_hist[s - 1];
      cut = cut || (prev_t < 0) || (prev_t == eos);
      const int64_t ctx_s = cut ? eos : static_cast<int64_t>(prev_t);
      mixed ^= static_cast<uint64_t>(ctx_s) * pcfg->multipliers[s];
      s_mixed[s - 1] = mixed;
    }
    #pragma unroll 1
    for (int k = 7; k >= 1; --k) ctl->ple_hist[k] = ctl->ple_hist[k - 1];
    ctl->ple_hist[0] = tok;
    if (ctl->ple_hist_len < 8) ctl->ple_hist_len += 1;
  }
  __syncthreads();

  // Pass 2: parallel per-head low-reg 64-by-32 modulo across first (n_gram - 1) * per_gram lanes (0 B spill!).
  {
    const int n_gram = (pcfg->ngram_size <= 8) ? pcfg->ngram_size : 8;
    const int per_gram = pcfg->heads_per_ngram;
    const int raw_total_h = (n_gram > 1 && per_gram > 0) ? ((n_gram - 1) * per_gram) : 0;
    const int n_total_h = (raw_total_h < 32) ? raw_total_h : 32;
    const int h_i = static_cast<int>(threadIdx.x);
    if (h_i < n_total_h) {
      int idx_m = 0;
      int rem_h = h_i;
      #pragma unroll 1
      while (rem_h >= per_gram) {
        rem_h -= per_gram;
        ++idx_m;
      }
      s_rows[h_i] = dl_mod_u64_u32(s_mixed[idx_m], pcfg->head_vocab_sizes[h_i]) +
                    static_cast<uint64_t>(pcfg->head_offsets[h_i]);
    }
  }
  __syncthreads();

  // Assign 1 warp (32 lanes) per PLE head so all 16 random row fetches overlap in parallel!
  const int n_heads = pcfg->n_heads;
  const int hd = pcfg->head_dim;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_warps = blockDim.x >> 5;
  const int32_t qtype = pcfg->qtype;
  const uint32_t row_bytes = static_cast<uint32_t>(pcfg->row_bytes);
  #pragma unroll 1
  for (int h_i = wid; h_i < n_heads; h_i += n_warps) {
    const uint8_t* row = d_ple_table + static_cast<size_t>(s_rows[h_i]) * static_cast<size_t>(row_bytes);
    float* dst = d_ple_emb + h_i * hd;
    dl_dequant_row(qtype, row, dst, hd, lane, 32);
  }
}

#ifdef STRATA_HIP_AMD
// Wave 8 Item 8: Native AMD ROCm/HIP HSA-AQL Self-Dispatching GPU WHILE Loop!
// True 1:1 hardware equivalent of NVIDIA cudaGraphCondTypeWhile (which HIP lacks):
//   - Auto-captures exact 64B hsa_kernel_dispatch_packet_t chain + kernargs off E.stream's AQL ring.
//   - On launch, k_dl_aql_seed enqueues iteration 0 onto a dedicated HSA AQL queue & rings HW doorbell.
//   - At the end of each token, k_dl_aql_step runs ON GPU, checks (gen_cnt < budget && !is_eos),
//     and either parallel-enqueues the next iteration + rings HW doorbell OR advances d_done_seq
//     to release hipStreamWaitValue32 on E.stream (0 CPU roundtrips, exact early-exit on EOS!).
struct AqlDevLoopCtx {
  const int32_t* d_next_toks;
  int32_t* d_step_toks;
  int32_t* d_step_pos;
  DevLoopCtl* ctl;
  int32_t* gen_ids;
  hsa_kernel_dispatch_packet_t* tmpl_pkts;
  int32_t n_pkts;
  uint32_t target_seq;
  amd_queue_v2_t* loop_q;
  uint64_t doorbell_ptr;
  uint32_t* d_done_seq;
  int32_t capturing;
  int32_t pad;
};

__global__ void k_dl_aql_get_queue(amd_queue_v2_t** out_q) {
#ifdef __HIP_DEVICE_COMPILE__
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *out_q = reinterpret_cast<amd_queue_v2_t*>(reinterpret_cast<uintptr_t>(__builtin_amdgcn_queue_ptr()));
  }
#else
  (void)out_q;
#endif
}

__device__ __forceinline__ void dl_aql_enqueue_body(AqlDevLoopCtx* ctx) {
  __shared__ uint64_t s_base_idx;
  amd_queue_v2_t* q = ctx->loop_q;
  const int n = ctx->n_pkts;
  if (threadIdx.x == 0) {
    s_base_idx = __atomic_fetch_add(
        const_cast<uint64_t*>(&q->write_dispatch_id), static_cast<uint64_t>(n), __ATOMIC_ACQ_REL);
  }
  __syncthreads();
  const uint64_t base_idx = s_base_idx;
  const uint32_t mask = q->hsa_queue.size - 1u;
  auto* ring = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(q->hsa_queue.base_address);

  // Wave 9B: Coalesced 4-thread-per-packet uint4 copy of all packets (skipping ONLY packet 0 word 0!).
  // Because packet 0's header remains INVALID (0x0001) until published LAST below, the CP cannot
  // advance past packet 0 — so packets 1..n-1 need ZERO per-packet __ATOMIC_RELEASE barriers!
  for (int idx = static_cast<int>(threadIdx.x); idx < n * 4; idx += static_cast<int>(blockDim.x)) {
    const int p = idx >> 2;
    const int q = idx & 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(&ctx->tmpl_pkts[p]);
    uint4* dst4 = reinterpret_cast<uint4*>(&ring[(base_idx + static_cast<uint64_t>(p)) & mask]);
    if (p == 0 && q == 0) {
      const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src4);
      uint32_t* d32 = reinterpret_cast<uint32_t*>(dst4);
      d32[1] = s32[1];
      d32[2] = s32[2];
      d32[3] = s32[3];
    } else {
      dst4[q] = src4[q];
    }
  }
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0) {
    const uint32_t hdr0 = *reinterpret_cast<const uint32_t*>(&ctx->tmpl_pkts[0]);
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(&ring[base_idx & mask]);
    __atomic_store_n(dst0, hdr0, __ATOMIC_RELEASE);
    __threadfence_system();
    volatile uint64_t* db = reinterpret_cast<volatile uint64_t*>(ctx->doorbell_ptr);
    __atomic_store_n(const_cast<uint64_t*>(db), base_idx + static_cast<uint64_t>(n - 1), __ATOMIC_RELEASE);
  }
}

__global__ __launch_bounds__(256)
void k_dl_aql_seed(AqlDevLoopCtx* ctx, uint32_t target_seq) {
  __shared__ unsigned s_go;
  if (threadIdx.x == 0) {
    ctx->target_seq = target_seq;
    DevLoopCtl* ctl = ctx->ctl;
    if (ctl->seed_skip_first == 0) {
      const int32_t t = ctx->d_next_toks[0];
      ctx->gen_ids[0] = t;
      ctl->gen_cnt = 1;
      ctx->d_step_toks[0] = t;
      ctx->d_step_pos[0] = ctl->prompt_len;
      s_go = dl_decide(ctl, t);
    } else {
      ctl->gen_cnt = 0;
      ctx->d_step_toks[0] = ctl->first_tok;
      ctx->d_step_pos[0] = ctl->prompt_len;
      const unsigned go = (ctl->budget > 0) ? 1u : 0u;
      ctl->stop_reason = go ? 0 : 2;
      s_go = go;
    }
  }
  __syncthreads();
  if (s_go != 0u) {
    dl_aql_enqueue_body(ctx);
  } else if (threadIdx.x == 0) {
    __threadfence_system();
    __atomic_store_n(ctx->d_done_seq, target_seq, __ATOMIC_RELEASE);
  }
}

__global__ __launch_bounds__(256)
void k_dl_aql_step(AqlDevLoopCtx* ctx) {
  if (ctx->capturing != 0) return;
  __shared__ unsigned s_go;
  if (threadIdx.x == 0) {
    DevLoopCtl* ctl = ctx->ctl;
    const int32_t t = ctx->d_next_toks[0];
    ctx->gen_ids[ctl->gen_cnt] = t;
    ctl->gen_cnt += 1;
    ctx->d_step_toks[0] = t;
    ctx->d_step_pos[0] += 1;
    s_go = dl_decide(ctl, t);
  }
  __syncthreads();
  if (s_go != 0u) {
    dl_aql_enqueue_body(ctx);
  } else if (threadIdx.x == 0) {
    __threadfence_system();
    __atomic_store_n(ctx->d_done_seq, ctx->target_seq, __ATOMIC_RELEASE);
  }
}

static hsa_status_t dl_find_hsa_gpu_cb(hsa_agent_t agent, void* data) {
  hsa_device_type_t dev_type{};
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev_type) == HSA_STATUS_SUCCESS &&
      dev_type == HSA_DEVICE_TYPE_GPU) {
    struct Target { int want_idx; int cur_idx; hsa_agent_t found; }* t =
        reinterpret_cast<Target*>(data);
    if (t->cur_idx == t->want_idx) {
      t->found = agent;
      return HSA_STATUS_INFO_BREAK;
    }
    t->cur_idx += 1;
  }
  return HSA_STATUS_SUCCESS;
}
#else
// Node 1: seed kernel (sets the WHILE condition for the first iteration).
__global__ void k_dl_seed(const int32_t* __restrict__ d_next_toks, int32_t* __restrict__ d_step_toks,
                          int32_t* __restrict__ d_step_pos, DevLoopCtl* __restrict__ ctl,
                          int32_t* __restrict__ gen_ids, cudaGraphConditionalHandle h) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (ctl->seed_skip_first == 0) {
      const int32_t t = d_next_toks[0];
      gen_ids[0] = t;
      ctl->gen_cnt = 1;
      d_step_toks[0] = t;
      d_step_pos[0] = ctl->prompt_len;
      cudaGraphSetConditional(h, dl_decide(ctl, t));
    } else {
      ctl->gen_cnt = 0;
      d_step_toks[0] = ctl->first_tok;
      d_step_pos[0] = ctl->prompt_len;
      const unsigned go = (ctl->budget > 0) ? 1u : 0u;
      ctl->stop_reason = go ? 0 : 2;
      cudaGraphSetConditional(h, go);
    }
  }
}

// Runs at the end of each WHILE body iteration: records emitted token, advances step token & pos, updates condition.
__global__ void k_dl_step(const int32_t* __restrict__ d_next_toks, int32_t* __restrict__ d_step_toks,
                          int32_t* __restrict__ d_step_pos, DevLoopCtl* __restrict__ ctl,
                          int32_t* __restrict__ gen_ids, cudaGraphConditionalHandle h) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const int32_t t = d_next_toks[0];
    gen_ids[ctl->gen_cnt] = t;
    ctl->gen_cnt += 1;
    d_step_toks[0] = t;
    d_step_pos[0] += 1;
    cudaGraphSetConditional(h, dl_decide(ctl, t));
  }
}

static inline cudaError_t dl_graph_add_node(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* deps,
                                            size_t ndep, cudaGraphNodeParams* np) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}
#endif

static inline bool dl_qtype_supported(int32_t qt) {
  switch (qt) {
    case GGML_F32: case GGML_F16: case GGML_BF16:
    case GGML_Q4_0: case GGML_Q5_0: case GGML_Q8_0: case GGML_Q2_0:
    case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_Q6_K: case GGML_NVFP4:
      return true;
    default:
      return false;
  }
}

#ifndef STRATA_SDL_PLE_PIN_HELPER_DEFINED
#define STRATA_SDL_PLE_PIN_HELPER_DEFINED
// [v17.3] One-shot GPU PLE page prefault kernel (4 KiB stride + trailing byte so 100% of 4 KiB
// pages fault at init on HMM/UMA paths even when Linux THP falls back from 2 MiB!)
__global__ __launch_bounds__(256)
void k_sdl_ple_gpu_prefault(
    const uint8_t* __restrict__ ptr,
    size_t nbytes,
    uint32_t* __restrict__ d_sink) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t off = tid << 12; off < nbytes; off += (stride << 12)) {
    acc ^= static_cast<uint32_t>(__ldg(ptr + off));
  }
  if (tid == 0 && nbytes > 0) {
    acc ^= static_cast<uint32_t>(__ldg(ptr + (nbytes - 1)));
  }
  for (int m = 16; m > 0; m >>= 1) acc ^= __shfl_down_sync(0xFFFFFFFFu, acc, m);
  if ((threadIdx.x & 31) == 0 && d_sink != nullptr) atomicXor(d_sink, acc);
}

static inline int sdl_query_gpu_numa_node(int dev) {
#if defined(__linux__) && !defined(STRATA_HIP_AMD)
  char bus_id[32] = {};
  if (cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), dev) == cudaSuccess && bus_id[0] != '\0') {
    for (char* p = bus_id; *p != '\0'; ++p) {
      if (*p >= 'A' && *p <= 'F') *p = static_cast<char>(*p - 'A' + 'a');
    }
    char path[96] = {};
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bus_id);
    if (FILE* f = fopen(path, "r")) {
      int node = -1;
      const int got = fscanf(f, "%d", &node);
      fclose(f);
      if (got == 1 && node >= 0) return node;
    }
    if (strncmp(bus_id, "0000", 4) == 0 && bus_id[8] == ':') {
      snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bus_id + 4);
      if (FILE* f = fopen(path, "r")) {
        int node = -1;
        const int got = fscanf(f, "%d", &node);
        fclose(f);
        if (got == 1 && node >= 0) return node;
      }
    }
  }
#else
  (void)dev;
#endif
  return -1;
}

// [v17.3.1] Driver-580/595/610 PLE Pinning Helper:
//   - On classic pinned PCIe (pageable == 0) where cudaHostRegister(Mapped) succeeds, pages are
//     ALREADY IOMMU-pinned on the GPU's NUMA node (allocated via qwen_loader.cu pin=1) -> NEVER
//     call cudaMemAdvise(..., Host(0)) or 4 KiB prefault (which triggered 2.38s boot stalls and
//     1.2-2.4 ms/r runtime faults on dual-socket Xeon Driver 595!).
//   - On HMM / UMA paths (pageable != 0), pins SetPreferredLocation(HostNuma(gpu_numa) / Host) +
//     SetAccessedBy(dev) and launches one-shot 4 KiB k_sdl_ple_gpu_prefault (skipping already_reg).
static inline cudaError_t sdl_register_ple_host_pinned(
    const uint8_t* ple_host_ptr,
    size_t nbytes,
    const uint8_t* shard_ptr,
    size_t shard_size,
    cudaStream_t stream,
    bool allow_unpinned_uma,
    const uint8_t*& out_d_ple_table,
    void*& out_ple_reg_ptr,
    std::vector<void*>& out_ple_reg_chunks,
    uint32_t*& out_d_prefault_sink) {
  out_d_ple_table = nullptr;
  out_ple_reg_ptr = nullptr;
  out_ple_reg_chunks.clear();
  if (!ple_host_ptr || nbytes == 0) return cudaErrorInvalidValue;

  int dev = 0;
  (void)cudaGetDevice(&dev);
  int pageable = 0;
  (void)cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, dev);
#ifndef STRATA_HIP_AMD
  int integ = 0, host_pt = 0;
  (void)cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
  (void)cudaDeviceGetAttribute(&host_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
  const bool is_discrete_pcie = (integ == 0 && host_pt == 0);
#else
  const bool is_discrete_pcie = false;
#endif
  const int gpu_numa = sdl_query_gpu_numa_node(dev);

  const uintptr_t raw_addr  = reinterpret_cast<uintptr_t>(ple_host_ptr);
  const uintptr_t base_addr = raw_addr & ~uintptr_t(4095);
  const size_t    delta     = static_cast<size_t>(raw_addr - base_addr);
  size_t          reg_bytes = (nbytes + delta + 4095u) & ~size_t(4095u);
  if (shard_ptr != nullptr && shard_size > 0) {
    const uintptr_t sh_beg = reinterpret_cast<uintptr_t>(shard_ptr);
    const uintptr_t sh_end = sh_beg + shard_size;
    if (base_addr >= sh_beg && base_addr < sh_end && base_addr + reg_bytes > sh_end) {
      reg_bytes = static_cast<size_t>(sh_end - base_addr);
    }
  }
  void* const reg_ptr = reinterpret_cast<void*>(base_addr);

  auto advise_and_prefault = [&](const uint8_t* dev_ptr, const char* path_name, bool is_pinned_reg) {
    out_d_ple_table = dev_ptr;
    const bool already_reg = (strcmp(path_name, "already_reg") == 0);
    // Only advise + prefault on unregistered HMM/UMA paths (!is_pinned_reg);
    // once cudaHostRegister(Mapped) succeeds, IOMMU PTEs are already locked & direct-mapped!
    const bool need_hmm_advise = !is_pinned_reg;
    cudaError_t adv_pref_rc = cudaSuccess;
    cudaError_t adv_acc_rc  = cudaSuccess;
    const char* pref_loc_kind = need_hmm_advise ? "host" : "pinned_skip";
    bool prefault_launched = false;
    if (need_hmm_advise && !already_reg) {
#ifndef STRATA_HIP_AMD
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
      if (gpu_numa >= 0) {
        cudaMemLocation numa_loc{};
        numa_loc.type = cudaMemLocationTypeHostNuma;
        numa_loc.id   = gpu_numa;
        adv_pref_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetPreferredLocation, numa_loc);
        if (adv_pref_rc == cudaSuccess) pref_loc_kind = "host_numa";
      } else {
        adv_pref_rc = cudaErrorNotSupported;
      }
      if (adv_pref_rc != cudaSuccess) {
        (void)cudaGetLastError();
        cudaMemLocation cpu_loc{};
        cpu_loc.type = cudaMemLocationTypeHost;
        cpu_loc.id   = 0;
        adv_pref_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetPreferredLocation, cpu_loc);
        pref_loc_kind = "host";
      }
      cudaMemLocation gpu_loc{};
      gpu_loc.type = cudaMemLocationTypeDevice;
      gpu_loc.id   = dev;
      adv_acc_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetAccessedBy, gpu_loc);
#else
      adv_pref_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
      adv_acc_rc  = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetAccessedBy, dev);
#endif
      (void)cudaGetLastError();
#endif
      static const bool no_prefault = []() {
        const char* ev = getenv("STRATA_PLE_NO_PREFAULT");
        return (ev && atoi(ev) != 0);
      }();
      if (!no_prefault) {
        if (out_d_prefault_sink == nullptr) {
          if (cudaMalloc(&out_d_prefault_sink, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            out_d_prefault_sink = nullptr;
          }
        }
        if (out_d_prefault_sink != nullptr && dev_ptr != nullptr && nbytes > 0) {
          k_sdl_ple_gpu_prefault<<<256, 256, 0, stream>>>(dev_ptr, nbytes, out_d_prefault_sink);
          prefault_launched = true;
        }
      }
    }
    fprintf(stderr,
            "[STRATA-PLE-PIN] path=%s bytes=%.2fGiB dev=%d pageable=%d numa=%d pref_loc=%s advise_pref=%d advise_acc=%d prefault=%d\n",
            path_name, static_cast<double>(reg_bytes) / (1024.0 * 1024.0 * 1024.0),
            dev, pageable, gpu_numa, pref_loc_kind,
            static_cast<int>(adv_pref_rc), static_cast<int>(adv_acc_rc),
            prefault_launched ? 1 : 0);
  };

  auto finish_registered = [&](const uint8_t* dev_ptr, const char* path_name) {
    advise_and_prefault(dev_ptr, path_name, /*is_pinned_reg=*/true);
  };

  auto finish_unregistered_uma = [&](const uint8_t* host_ptr) {
    advise_and_prefault(host_ptr, "uma", /*is_pinned_reg=*/false);
  };

  if (allow_unpinned_uma) {
    const char* force_reg = getenv("STRATA_DEVLOOP_REGISTER_PLE");
    const bool want_reg = (force_reg && force_reg[0]) ? (atoi(force_reg) != 0) : (pageable == 0 || is_discrete_pcie);
    if (!want_reg) {
      finish_unregistered_uma(ple_host_ptr);
      return cudaSuccess;
    }
  }

  void* dp = nullptr;
  // On HMM drivers (pageable != 0, e.g. NVIDIA Open Driver 580/595/610), cudaHostGetDevicePointer
  // returns cudaSuccess even for UNREGISTERED anonymous RAM (cudaMemoryTypeUnregistered)!
  // Verify via cudaPointerGetAttributes that the buffer is genuinely pinned (cudaMemoryTypeHost)
  // before treating it as already_reg; otherwise proceed to cudaHostRegister(Mapped).
  bool genuinely_registered = false;
#ifndef STRATA_HIP_AMD
  {
    cudaPointerAttributes ptr_attr{};
    if (cudaPointerGetAttributes(&ptr_attr, ple_host_ptr) == cudaSuccess) {
      genuinely_registered = (ptr_attr.type == cudaMemoryTypeHost);
    } else {
      (void)cudaGetLastError();
    }
  }
#else
  genuinely_registered = true;
#endif
  cudaError_t r = cudaErrorInvalidValue;
  if (genuinely_registered) {
    r = cudaHostGetDevicePointer(&dp, const_cast<uint8_t*>(ple_host_ptr), 0);
    if (r == cudaSuccess && dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(dp), "already_reg");
      return cudaSuccess;
    }
    (void)cudaGetLastError();
  }

#if defined(cudaHostRegisterReadOnly) || (defined(CUDART_VERSION) && CUDART_VERSION >= 11010)
  const unsigned int flags_primary =
      is_discrete_pcie ? static_cast<unsigned int>(cudaHostRegisterMapped)
                       : static_cast<unsigned int>(cudaHostRegisterMapped | cudaHostRegisterReadOnly);
  const unsigned int flags_fallback =
      is_discrete_pcie ? static_cast<unsigned int>(cudaHostRegisterMapped | cudaHostRegisterReadOnly)
                       : static_cast<unsigned int>(cudaHostRegisterMapped);
#else
  const unsigned int flags_primary  = static_cast<unsigned int>(cudaHostRegisterMapped);
  const unsigned int flags_fallback = static_cast<unsigned int>(cudaHostRegisterMapped);
#endif

  r = cudaHostRegister(reg_ptr, reg_bytes, flags_primary);
  if (r != cudaSuccess && r != cudaErrorHostMemoryAlreadyRegistered && flags_fallback != flags_primary) {
    (void)cudaGetLastError();
    r = cudaHostRegister(reg_ptr, reg_bytes, flags_fallback);
  }
  if (r == cudaSuccess) {
    out_ple_reg_ptr = reg_ptr;
    r = cudaHostGetDevicePointer(&dp, reg_ptr, 0);
    if (r == cudaSuccess && dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(dp) + delta, "whole");
      return cudaSuccess;
    }
    (void)cudaHostUnregister(out_ple_reg_ptr);
    out_ple_reg_ptr = nullptr;
    return (r != cudaSuccess) ? r : cudaErrorInvalidValue;
  }
  if (r == cudaErrorHostMemoryAlreadyRegistered) {
    (void)cudaGetLastError();
    r = cudaHostGetDevicePointer(&dp, const_cast<uint8_t*>(ple_host_ptr), 0);
    if (r == cudaSuccess && dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(dp), "already_reg");
      return cudaSuccess;
    }
    return (r != cudaSuccess) ? r : cudaErrorInvalidValue;
  }

  // Chunked 512 MiB fallback for large contiguous regions (>= 2 GiB, or > 512 MiB)
  if (reg_bytes > (512ULL << 20)) {
    (void)cudaGetLastError();
    constexpr size_t kPleChunkBytes = 512ULL << 20;
    void* base_dp = nullptr;
    bool chunks_ok = true;
    for (size_t off = 0; off < reg_bytes; off += kPleChunkBytes) {
      void* const cptr = reinterpret_cast<void*>(base_addr + off);
      const size_t csz = std::min<size_t>(kPleChunkBytes, reg_bytes - off);
      cudaError_t cr = cudaHostRegister(cptr, csz, flags_primary);
      if (cr != cudaSuccess && cr != cudaErrorHostMemoryAlreadyRegistered && flags_fallback != flags_primary) {
        (void)cudaGetLastError();
        cr = cudaHostRegister(cptr, csz, flags_fallback);
      }
      if (cr == cudaSuccess) {
        out_ple_reg_chunks.push_back(cptr);
      } else if (cr == cudaErrorHostMemoryAlreadyRegistered) {
        (void)cudaGetLastError();
      } else {
        (void)cudaGetLastError();
        chunks_ok = false;
        r = cr;
        break;
      }
      void* cdp = nullptr;
      cr = cudaHostGetDevicePointer(&cdp, cptr, 0);
      if (cr != cudaSuccess || cdp == nullptr) {
        (void)cudaGetLastError();
        chunks_ok = false;
        r = (cr != cudaSuccess) ? cr : cudaErrorInvalidValue;
        break;
      }
      if (off == 0) {
        base_dp = cdp;
      } else if (reinterpret_cast<uintptr_t>(cdp) != reinterpret_cast<uintptr_t>(base_dp) + off) {
        chunks_ok = false;
        r = cudaErrorInvalidValue;
        break;
      }
    }
    if (chunks_ok && base_dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(base_dp) + delta, "chunked");
      return cudaSuccess;
    }
    for (void* cp : out_ple_reg_chunks) (void)cudaHostUnregister(cp);
    out_ple_reg_chunks.clear();
  }
  return r;
}
#endif  // STRATA_SDL_PLE_PIN_HELPER_DEFINED

struct StrataDevLoop {
  Qwen38Engine* eng = nullptr;
  int32_t cap = 0;
  DevLoopCtl* d_ctl = nullptr;
  DevLoopCtl* h_ctl = nullptr;       // pinned host
  DevLoopPleCfg* d_ple_cfg = nullptr;
  const uint8_t* d_ple_table = nullptr;
  void* ple_reg_ptr = nullptr;       // non-null iff contiguous cudaHostRegister was called
  std::vector<void*> ple_reg_chunks; // non-empty iff 512 MiB chunked cudaHostRegister was called
  uint32_t* d_ple_prefault_sink = nullptr;
  bool ple_enabled = false;
  int32_t* d_gen_ids = nullptr;      // [cap]
#ifdef STRATA_HIP_AMD
  hsa_queue_t* aql_loop_q = nullptr;
  AqlDevLoopCtx* d_aql_ctx = nullptr;
  hsa_kernel_dispatch_packet_t* d_tmpl_pkts = nullptr;
  uint8_t* ka_arena = nullptr;
  bool ka_is_dev = false;
  uint32_t* d_done_seq = nullptr;
  uint32_t next_seq = 0;
  int32_t n_captured_pkts = 0;
#else
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaGraphConditionalHandle h{};
#endif
  cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;

  // Bookkeeping for post-finish host tok_hist / cur_pos consistency
  int32_t last_seed_skip_first = 0;
  int32_t last_first_tok = 0;
  int32_t last_start_pos = 0;

  std::string last_error;

  bool fail(const char* what, cudaError_t e) {
    last_error = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
  }

  bool build() {
    Qwen38Engine& E = *eng;
    if (E.dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(E.dist_device_id));
    if (E.ep_size > 1) { last_error = "device loop requires ep_size == 1"; return false; }
    if (E.cfg.exec_mode != 0) { last_error = "device loop requires exec_mode == 0 (full resident)"; return false; }

    int dev = 0;
    cudaGetDevice(&dev);
    cudaError_t e;

    // Resolve zero-copy device access to Layer-1 PLE table if enabled.
    DevLoopPleCfg pcfg{};
    if (E.cfg.ple_layer_id >= 0 && E.cfg.ple_table.nbytes > 0) {
      if (E.ple_io_nvme || !E.ple_host_ptr) {
        last_error = "device loop requires RAM-mapped PLE (unavailable with NVMe O_DIRECT PLE)";
        return false;
      }
      if (!dl_qtype_supported(E.ple_qtype)) {
        last_error = "device loop: unsupported PLE qtype";
        return false;
      }
      if (E.cfg.ple_ngram_size > 8 || E.cfg.ple_n_heads > 32) {
        last_error = "device loop: PLE ngram_size/n_heads exceeds limit";
        return false;
      }
      const uint8_t* sh_ptr = nullptr;
      size_t sh_sz = 0;
      if (E.cfg.ple_table.shard_idx >= 0 &&
          static_cast<size_t>(E.cfg.ple_table.shard_idx) < E.shards.size()) {
        const auto& sh = E.shards[static_cast<size_t>(E.cfg.ple_table.shard_idx)];
        sh_ptr = sh.ptr;
        sh_sz  = sh.size;
      }
      e = sdl_register_ple_host_pinned(
          E.ple_host_ptr, static_cast<size_t>(E.cfg.ple_table.nbytes),
          sh_ptr, sh_sz, E.stream, /*allow_unpinned_uma=*/true,
          d_ple_table, ple_reg_ptr, ple_reg_chunks, d_ple_prefault_sink);
      if (e != cudaSuccess || !d_ple_table) return fail("cudaHostRegister PLE", e);
      ple_enabled = true;
      pcfg.enabled = 1;
      pcfg.ngram_size = E.cfg.ple_ngram_size;
      pcfg.heads_per_ngram = E.cfg.ple_heads_per_ngram;
      pcfg.n_heads = E.cfg.ple_n_heads;
      pcfg.head_dim = E.cfg.ple_head_dim;
      pcfg.eos_token_id = E.cfg.ple_eos_token_id;
      pcfg.qtype = E.ple_qtype;
      pcfg.row_bytes = E.ple_row_bytes;
      for (int i = 0; i < 8; ++i) pcfg.multipliers[i] = E.cfg.ple_multipliers[i];
      for (int i = 0; i < 32; ++i) {
        pcfg.head_offsets[i] = E.cfg.ple_head_offsets[i];
        pcfg.head_vocab_sizes[i] = E.cfg.ple_head_vocab_sizes[i];
      }
    }

    if ((e = cudaMalloc(&d_ctl, sizeof(DevLoopCtl))) != cudaSuccess) return fail("malloc ctl", e);
    if ((e = cudaMallocHost(&h_ctl, sizeof(DevLoopCtl))) != cudaSuccess) return fail("pinned ctl", e);
    if ((e = cudaMalloc(&d_gen_ids, sizeof(int32_t) * static_cast<size_t>(cap))) != cudaSuccess)
      return fail("malloc gen", e);
    if ((e = cudaMemset(d_ctl, 0, sizeof(DevLoopCtl))) != cudaSuccess) return fail("zero ctl", e);
    if ((e = cudaMemset(d_gen_ids, 0, sizeof(int32_t) * static_cast<size_t>(cap))) != cudaSuccess)
      return fail("zero gen", e);
    if (ple_enabled) {
      if ((e = cudaMalloc(&d_ple_cfg, sizeof(DevLoopPleCfg))) != cudaSuccess) return fail("malloc ple_cfg", e);
      if ((e = cudaMemcpy(d_ple_cfg, &pcfg, sizeof(DevLoopPleCfg), cudaMemcpyHostToDevice)) != cudaSuccess)
        return fail("copy ple_cfg", e);
    }
    for (cudaEvent_t* ev : {&ev0, &ev1, &ev2}) {
      if ((e = cudaEventCreate(ev)) != cudaSuccess) return fail("event", e);
    }
#ifdef STRATA_HIP_AMD
    int can_wait = 0;
    (void)hipDeviceGetAttribute(&can_wait, hipDeviceAttributeCanUseStreamWaitValue, dev);
    if (!can_wait) {
      last_error = "HIP AQL devloop requires hipDeviceAttributeCanUseStreamWaitValue";
      return false;
    }
    if ((e = hipHostMalloc(&d_aql_ctx, sizeof(AqlDevLoopCtx), hipHostMallocCoherent)) != hipSuccess)
      return fail("malloc aql_ctx", e);
    if ((e = hipHostMalloc(&d_done_seq, sizeof(uint32_t), hipHostMallocCoherent)) != hipSuccess)
      return fail("malloc done_seq", e);
    memset(d_aql_ctx, 0, sizeof(AqlDevLoopCtx));
    *d_done_seq = 0u;
    next_seq = 0u;
    d_aql_ctx->d_next_toks = E.d_next_toks;
    d_aql_ctx->d_step_toks = E.d_step_toks;
    d_aql_ctx->d_step_pos = E.d_step_pos;
    d_aql_ctx->ctl = d_ctl;
    d_aql_ctx->gen_ids = d_gen_ids;
    d_aql_ctx->d_done_seq = d_done_seq;
    d_aql_ctx->capturing = 1;

    // Force single-stream execution during AQL capture (no copy_stream / cross-stream events!)
    // so 100% of Shared-Expert + MoE + Attention + GDN kernels are captured onto E.stream's AQL ring.
    cudaStream_t saved_copy_stream = E.copy_stream;
    E.copy_stream = nullptr;

    // Ensure single-seq VMM KV chunk 0 is mapped before pos=0 warmup & AQL capture (reset_state() unmaps it right after).
    if (!E.ensure_single_kv_mapped(16)) {
      E.copy_stream = saved_copy_stream;
      last_error = "HIP AQL devloop: ensure_single_kv_mapped(16) failed";
      return false;
    }
    // Warm up 1 forward step at pos=0 so lazy code objects / handles / scratch are initialized before AQL capture.
    if ((e = cudaMemsetAsync(E.d_step_toks, 0, sizeof(int32_t), E.stream)) != cudaSuccess) { E.copy_stream = saved_copy_stream; return fail("zero step_tok", e); }
    if ((e = cudaMemsetAsync(E.d_step_pos, 0, sizeof(int32_t), E.stream)) != cudaSuccess) { E.copy_stream = saved_copy_stream; return fail("zero step_pos", e); }
    if (ple_enabled) {
      k_dl_ple_lookup<<<1, 512, 0, E.stream>>>(E.d_step_toks, d_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
    }
    E.enqueue_cuda_forward_batch(1, 0, false, false);
    if ((e = cudaStreamSynchronize(E.stream)) != cudaSuccess) { E.copy_stream = saved_copy_stream; return fail("warmup sync", e); }

    // Discover E.stream's underlying HSA AQL hardware queue via __builtin_amdgcn_queue_ptr()
    amd_queue_v2_t** d_qptr = nullptr;
    if ((e = hipHostMalloc(&d_qptr, sizeof(amd_queue_v2_t*), hipHostMallocCoherent)) != hipSuccess)
      return fail("malloc qptr", e);
    *d_qptr = nullptr;
    k_dl_aql_get_queue<<<1, 32, 0, E.stream>>>(d_qptr);
    if ((e = cudaStreamSynchronize(E.stream)) != cudaSuccess) {
      (void)hipHostFree(d_qptr);
      E.copy_stream = saved_copy_stream;
      return fail("get_queue sync", e);
    }
    amd_queue_v2_t* stream_q = *d_qptr;
    (void)hipHostFree(d_qptr);
    if (!stream_q || !stream_q->hsa_queue.base_address || stream_q->hsa_queue.size < 256) {
      E.copy_stream = saved_copy_stream;
      last_error = "HIP AQL devloop: failed to discover stream AQL queue";
      return false;
    }

    // Pause stream_q Command Processor with hipStreamWaitValue32 so all enqueued AQL packets remain intact!
    uint32_t* d_gate = nullptr;
    if ((e = hipHostMalloc(&d_gate, sizeof(uint32_t), hipHostMallocCoherent)) != hipSuccess) {
      E.copy_stream = saved_copy_stream;
      return fail("malloc gate", e);
    }
    *d_gate = 0u;
    if ((e = hipStreamWaitValue32(E.stream, d_gate, 1u, hipStreamWaitValueEq, 0xffffffffu)) != hipSuccess) {
      (void)hipHostFree(d_gate);
      E.copy_stream = saved_copy_stream;
      return fail("capture gate wait", e);
    }
    const uint64_t idx_begin = stream_q->write_dispatch_id;

    if (ple_enabled) {
      k_dl_ple_lookup<<<1, 512, 0, E.stream>>>(E.d_step_toks, d_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
    }
    E.enqueue_cuda_forward_batch(1, 0, false, false);
    k_dl_aql_step<<<1, 256, 0, E.stream>>>(d_aql_ctx);
    E.copy_stream = saved_copy_stream;

    const uint64_t idx_end = stream_q->write_dispatch_id;
    const uint64_t raw_cnt = (idx_end >= idx_begin) ? (idx_end - idx_begin) : 0ULL;
    if (raw_cnt == 0 || raw_cnt >= static_cast<uint64_t>(stream_q->hsa_queue.size - 16)) {
      __atomic_store_n(d_gate, 1u, __ATOMIC_RELEASE);
      (void)cudaStreamSynchronize(E.stream);
      (void)hipHostFree(d_gate);
      last_error = "HIP AQL devloop: captured packet count out of ring bounds";
      return false;
    }

    // Snapshot all kernel dispatch AQL packets + clone their kernarg buffers into persistent ka_arena BEFORE releasing gate!
    constexpr size_t kKaStride = 1024;
    constexpr size_t kKaCopyMax = 768;
    std::vector<hsa_kernel_dispatch_packet_t> captured_pkts;
    captured_pkts.reserve(static_cast<size_t>(raw_cnt));
    const char* ka_dev_ev = getenv("STRATA_DEVLOOP_KA_DEV");
    const bool want_ka_dev = !(ka_dev_ev && ka_dev_ev[0] == '0');
    const size_t ka_bytes = static_cast<size_t>(raw_cnt) * kKaStride;
    std::vector<uint8_t> h_ka_stage;
    if (want_ka_dev) {
      e = cudaMalloc(&ka_arena, ka_bytes);
      if (e == cudaSuccess) {
        ka_is_dev = true;
        h_ka_stage.assign(ka_bytes, 0u);
      } else {
        cudaGetLastError();
        ka_arena = nullptr;
        ka_is_dev = false;
      }
    }
    if (!ka_arena) {
      if ((e = hipHostMalloc(&ka_arena, ka_bytes, hipHostMallocCoherent)) != hipSuccess) {
        __atomic_store_n(d_gate, 1u, __ATOMIC_RELEASE);
        (void)cudaStreamSynchronize(E.stream);
        (void)hipHostFree(d_gate);
        return fail("malloc ka_arena", e);
      }
      memset(ka_arena, 0, ka_bytes);
    }

    const auto* sring = reinterpret_cast<const hsa_kernel_dispatch_packet_t*>(stream_q->hsa_queue.base_address);
    const uint32_t smask = stream_q->hsa_queue.size - 1u;
    int32_t non_kd_cnt = 0;
    uint16_t orig_hdr_or = 0;
    uint16_t orig_hdr_and = 0xFFFFu;
    for (uint64_t i = idx_begin; i < idx_end; ++i) {
      hsa_kernel_dispatch_packet_t pkt = sring[i & smask];
      const uint8_t ptype = static_cast<uint8_t>(pkt.header & 0xFFu);
      if (ptype == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
        orig_hdr_or |= pkt.header;
        orig_hdr_and &= pkt.header;
        const size_t ka_off = captured_pkts.size() * kKaStride;
        uint8_t* dst_ka_cpu = ka_is_dev ? (h_ka_stage.data() + ka_off) : (ka_arena + ka_off);
        if (pkt.kernarg_address != nullptr) {
          const uintptr_t ka_addr = reinterpret_cast<uintptr_t>(pkt.kernarg_address);
          const size_t to_2m = (1ULL << 21) - (ka_addr & ((1ULL << 21) - 1ULL));
          const size_t cp_sz = std::min<size_t>(kKaCopyMax, to_2m);
          memcpy(dst_ka_cpu, pkt.kernarg_address, cp_sz);
          pkt.kernarg_address = ka_arena + ka_off;
        }
        pkt.completion_signal.handle = 0;
        // Enforce strict packet ordering + agent cache acquire/release fences (SYSTEM on first/last packet)
        const uint16_t acq = static_cast<uint16_t>((i == idx_begin) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT);
        const uint16_t rel = static_cast<uint16_t>((i + 1 == idx_end) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT);
        pkt.header = static_cast<uint16_t>(
            HSA_PACKET_TYPE_KERNEL_DISPATCH |
            (1u << HSA_PACKET_HEADER_BARRIER) |
            (acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
        captured_pkts.push_back(pkt);
      } else {
        ++non_kd_cnt;
      }
    }
    (void)non_kd_cnt;
    (void)orig_hdr_or;
    (void)orig_hdr_and;

    // Release capture gate, drain dry-run, copy VRAM kernargs, and reset KV/GDN state cleanly!
    __atomic_store_n(d_gate, 1u, __ATOMIC_RELEASE);
    e = cudaStreamSynchronize(E.stream);
    (void)hipHostFree(d_gate);
    if (e != cudaSuccess) return fail("capture release sync", e);
    if (ka_is_dev && !captured_pkts.empty()) {
      if ((e = cudaMemcpy(ka_arena, h_ka_stage.data(), captured_pkts.size() * kKaStride, cudaMemcpyHostToDevice)) != cudaSuccess) {
        return fail("copy ka_arena", e);
      }
    }
    d_aql_ctx->capturing = 0;
    E.reset_state();
    if (captured_pkts.empty()) {
      last_error = "HIP AQL devloop: zero kernel packets captured";
      return false;
    }

    // Create dedicated HSA AQL queue with ring capacity >= 4x body size (power of 2)
    struct GpuFind { int want_idx; int cur_idx; hsa_agent_t found; } gf{dev, 0, {0}};
    (void)hsa_iterate_agents(dl_find_hsa_gpu_cb, &gf);
    if (gf.found.handle == 0) {
      last_error = "HIP AQL devloop: failed to locate HSA GPU agent";
      return false;
    }
    uint32_t ring_sz = 4096u;
    const uint32_t min_ring = static_cast<uint32_t>(captured_pkts.size() * 4u);
    while (ring_sz < min_ring && ring_sz < 131072u) ring_sz <<= 1;
    const hsa_status_t qst = hsa_queue_create(
        gf.found, ring_sz, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &aql_loop_q);
    if (qst != HSA_STATUS_SUCCESS || !aql_loop_q) {
      last_error = "HIP AQL devloop: hsa_queue_create failed";
      return false;
    }
    if ((e = cudaMalloc(&d_tmpl_pkts, captured_pkts.size() * sizeof(hsa_kernel_dispatch_packet_t))) != cudaSuccess)
      return fail("malloc tmpl_pkts", e);
    if ((e = cudaMemcpy(d_tmpl_pkts, captured_pkts.data(),
                        captured_pkts.size() * sizeof(hsa_kernel_dispatch_packet_t),
                        cudaMemcpyHostToDevice)) != cudaSuccess)
      return fail("copy tmpl_pkts", e);

    const auto* db_sig = reinterpret_cast<const amd_signal_t*>(aql_loop_q->doorbell_signal.handle);
    d_aql_ctx->tmpl_pkts = d_tmpl_pkts;
    d_aql_ctx->n_pkts = static_cast<int32_t>(captured_pkts.size());
    d_aql_ctx->loop_q = reinterpret_cast<amd_queue_v2_t*>(aql_loop_q);
    d_aql_ctx->doorbell_ptr = reinterpret_cast<uint64_t>(db_sig->hardware_doorbell_ptr);
    n_captured_pkts = static_cast<int32_t>(captured_pkts.size());
    E.stats.cuda_graph_captured = 1;
    fprintf(stderr, "[STRATA-DEVLOOP-AQL] Captured %d AQL packets (raw=%llu non_kd=%d hdr=0x%04x..0x%04x ring=%u) for GPU-driven ROCm WHILE loop\n",
            n_captured_pkts, static_cast<unsigned long long>(raw_cnt), non_kd_cnt,
            static_cast<unsigned>(orig_hdr_and), static_cast<unsigned>(orig_hdr_or), ring_sz);
    return true;
#else
    if ((e = cudaGraphCreate(&graph, 0)) != cudaSuccess) return fail("graph create", e);
    if ((e = cudaGraphConditionalHandleCreate(&h, graph, 0, 0)) != cudaSuccess)
      return fail("cond handle", e);

    // Node 1: seed kernel (sets the WHILE condition for the first iteration).
    const int32_t* a_next = E.d_next_toks;
    int32_t* a_tok = E.d_step_toks;
    int32_t* a_pos = E.d_step_pos;
    DevLoopCtl* a_ctl = d_ctl;
    int32_t* a_gen = d_gen_ids;
    cudaGraphConditionalHandle a_h = h;
    void* seed_args[] = {&a_next, &a_tok, &a_pos, &a_ctl, &a_gen, &a_h};
    cudaKernelNodeParams kp{};
    kp.func = reinterpret_cast<void*>(k_dl_seed);
    kp.gridDim = dim3(1, 1, 1);
    kp.blockDim = dim3(32, 1, 1);
    kp.sharedMemBytes = 0;
    kp.kernelParams = seed_args;
    cudaGraphNode_t n_seed = nullptr;
    if ((e = cudaGraphAddKernelNode(&n_seed, graph, nullptr, 0, &kp)) != cudaSuccess) return fail("seed node", e);

    // Node 2: WHILE(h) { [k_dl_ple_lookup]; enqueue_cuda_forward_batch(1, 0, false, false); k_dl_step }.
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t n_while = nullptr;
    if ((e = dl_graph_add_node(&n_while, graph, &n_seed, 1, &np)) != cudaSuccess) return fail("while node", e);
    cudaGraph_t body = np.conditional.phGraph_out[0];

    if ((e = cudaStreamSynchronize(E.stream)) != cudaSuccess) return fail("pre-capture sync", e);
    {
      CudaCaptureScopeGuard devloop_cap_guard(E.stream);
      if ((e = cudaStreamBeginCaptureToGraph(E.stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed)) != cudaSuccess) {
        (void)cudaGetLastError();
        return fail("begin capture body", e);
      }
      devloop_cap_guard.active = true;
      if (ple_enabled) {
        k_dl_ple_lookup<<<1, 512, 0, E.stream>>>(E.d_step_toks, d_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
      }
      E.enqueue_cuda_forward_batch(1, 0, false, false);
      k_dl_step<<<1, 32, 0, E.stream>>>(E.d_next_toks, E.d_step_toks, E.d_step_pos, d_ctl, d_gen_ids, h);
      cudaGraph_t captured = nullptr;
      e = cudaStreamEndCapture(E.stream, &captured);
      devloop_cap_guard.active = false;
      if (detail_cap::capture_err_tls() != cudaSuccess) e = detail_cap::capture_err_tls();
      if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return fail("end capture body", e);
      }
    }
    if ((e = cudaGraphInstantiate(&exec, graph, 0)) != cudaSuccess) return fail("instantiate loop", e);
    E.stats.cuda_graph_captured = 1;
    return true;
#endif
  }

  // Full request: reset + prefill (arbitrary prompt_len) + ONE conditional graph launch for decode.
  bool launch(const int32_t* h_prompt_i32, int32_t prompt_len, int32_t budget, int32_t ignore_eos,
              const int32_t* eos_ids, int32_t n_eos) {
    Qwen38Engine& E = *eng;
    if (E.dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(E.dist_device_id));
    if (!h_prompt_i32 || prompt_len < 1 || budget < 1 || budget > cap ||
        prompt_len + budget > E.cfg.max_context || n_eos < 0 || n_eos > kDevLoopMaxEos) {
      last_error = "device loop: invalid prompt_len, budget or EOS list";
      return false;
    }
    E.reset_state();
    if (!E.ensure_single_kv_mapped(prompt_len + budget)) {
      last_error = "device loop: ensure_single_kv_mapped(prompt_len+budget) failed";
      return false;
    }
    cudaError_t e;
    if ((e = cudaEventRecord(ev0, E.stream)) != cudaSuccess) return fail("ev0", e);
    (void)E.cuda_prefill(h_prompt_i32, prompt_len, 0, nullptr);
    if ((e = cudaEventRecord(ev1, E.stream)) != cudaSuccess) return fail("ev1", e);

    DevLoopCtl c{};
    c.gen_cnt = 0;
    c.budget = budget;
    c.ignore_eos = ignore_eos ? 1 : 0;
    c.prompt_len = prompt_len;
    c.n_eos = n_eos;
    for (int32_t i = 0; i < n_eos; ++i) c.eos[i] = eos_ids[i];
    c.seed_skip_first = 0;
    c.first_tok = 0;
    const int32_t hlen = std::min<int32_t>(prompt_len, 8);
    c.ple_hist_len = hlen;
    for (int32_t s = 0; s < hlen; ++s) {
      c.ple_hist[s] = h_prompt_i32[prompt_len - 1 - s];
    }
    *h_ctl = c;
    last_seed_skip_first = 0;
    last_first_tok = 0;
    last_start_pos = prompt_len;

    if ((e = cudaMemcpyAsync(d_ctl, h_ctl, sizeof(DevLoopCtl), cudaMemcpyHostToDevice, E.stream)) != cudaSuccess)
      return fail("ctl h2d", e);
#ifdef STRATA_HIP_AMD
    const uint32_t seq = ++next_seq;
    k_dl_aql_seed<<<1, 256, 0, E.stream>>>(d_aql_ctx, seq);
    if ((e = hipStreamWaitValue32(E.stream, d_done_seq, seq, hipStreamWaitValueGte, 0xffffffffu)) != hipSuccess)
      return fail("aql loop wait", e);
#else
    if ((e = cudaGraphLaunch(exec, E.stream)) != cudaSuccess) return fail("loop graph", e);
#endif
    if ((e = cudaEventRecord(ev2, E.stream)) != cudaSuccess) return fail("ev2", e);
    return true;
  }

  // Decode-only launch (used by Zig serving engine after prefix-cached strata_prefill):
  // Launches ONE conditional graph for up to `budget` tokens starting from (first_tok, start_pos).
  bool launch_decode(int32_t first_tok, int32_t start_pos, int32_t budget, int32_t ignore_eos,
                     const int32_t* eos_ids, int32_t n_eos) {
    Qwen38Engine& E = *eng;
    if (E.dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(E.dist_device_id));
    if (start_pos < 0 || budget < 1 || budget > cap || start_pos + budget > E.cfg.max_context ||
        n_eos < 0 || n_eos > kDevLoopMaxEos) {
      last_error = "device loop decode: invalid start_pos, budget or EOS list";
      return false;
    }
    if (!E.ensure_single_kv_mapped(start_pos + budget)) {
      last_error = "device loop decode: ensure_single_kv_mapped(start_pos+budget) failed";
      return false;
    }
    cudaError_t e;
    if ((e = cudaEventRecord(ev0, E.stream)) != cudaSuccess) return fail("ev0", e);
    if ((e = cudaEventRecord(ev1, E.stream)) != cudaSuccess) return fail("ev1", e);

    DevLoopCtl c{};
    c.gen_cnt = 0;
    c.budget = budget;
    c.ignore_eos = ignore_eos ? 1 : 0;
    c.prompt_len = start_pos;
    c.n_eos = n_eos;
    for (int32_t i = 0; i < n_eos; ++i) c.eos[i] = eos_ids[i];
    c.seed_skip_first = 1;
    c.first_tok = first_tok;
    const int32_t total_h = static_cast<int32_t>(E.tok_hist.size());
    const int32_t hlen = std::min<int32_t>(total_h, 8);
    c.ple_hist_len = hlen;
    for (int32_t s = 0; s < hlen; ++s) {
      c.ple_hist[s] = E.tok_hist[static_cast<size_t>(total_h - 1 - s)];
    }
    *h_ctl = c;
    last_seed_skip_first = 1;
    last_first_tok = first_tok;
    last_start_pos = start_pos;

    if ((e = cudaMemcpyAsync(d_ctl, h_ctl, sizeof(DevLoopCtl), cudaMemcpyHostToDevice, E.stream)) != cudaSuccess)
      return fail("ctl h2d", e);
#ifdef STRATA_HIP_AMD
    const uint32_t seq = ++next_seq;
    k_dl_aql_seed<<<1, 256, 0, E.stream>>>(d_aql_ctx, seq);
    if ((e = hipStreamWaitValue32(E.stream, d_done_seq, seq, hipStreamWaitValueGte, 0xffffffffu)) != hipSuccess)
      return fail("aql loop wait", e);
#else
    if ((e = cudaGraphLaunch(exec, E.stream)) != cudaSuccess) return fail("loop graph", e);
#endif
    if ((e = cudaEventRecord(ev2, E.stream)) != cudaSuccess) return fail("ev2", e);
    return true;
  }

  bool finish(int32_t* gen_ids_out, int32_t* gen_count_out, int32_t* stop_reason_out,
              double* prefill_ms_out, double* decode_ms_out) {
    Qwen38Engine& E = *eng;
    if (E.dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(E.dist_device_id));
    cudaError_t e;
    if ((e = cudaMemcpyAsync(h_ctl, d_ctl, sizeof(DevLoopCtl), cudaMemcpyDeviceToHost, E.stream)) != cudaSuccess)
      return fail("ctl d2h", e);
    if ((e = cudaStreamSynchronize(E.stream)) != cudaSuccess) return fail("sync", e);
    const int32_t n = std::min<int32_t>(std::max<int32_t>(h_ctl->gen_cnt, 0), cap);
    std::vector<int32_t> tmp_ids;
    int32_t* dst = gen_ids_out;
    if (!dst && n > 0) {
      tmp_ids.resize(static_cast<size_t>(n));
      dst = tmp_ids.data();
    }
    if (n > 0) {
      if ((e = cudaMemcpy(dst, d_gen_ids, sizeof(int32_t) * static_cast<size_t>(n), cudaMemcpyDeviceToHost)) != cudaSuccess)
        return fail("gen d2h", e);
      // Keep host tok_hist & cur_pos consistent for any subsequent chunked devloop or step calls.
      if (E.cfg.ple_layer_id >= 0) {
        if (last_seed_skip_first == 0) {
          for (int32_t i = 0; i + 1 < n; ++i) E.tok_hist.push_back(dst[i]);
        } else {
          E.tok_hist.push_back(last_first_tok);
          for (int32_t i = 0; i + 1 < n; ++i) E.tok_hist.push_back(dst[i]);
        }
      }
      E.cur_pos = last_start_pos + ((last_seed_skip_first == 0) ? (n - 1) : n) - 1;
    }
    if (gen_count_out) *gen_count_out = n;
    if (stop_reason_out) *stop_reason_out = h_ctl->stop_reason;
    float pf = 0.f, dc = 0.f;
    cudaEventElapsedTime(&pf, ev0, ev1);
    cudaEventElapsedTime(&dc, ev1, ev2);
    if (prefill_ms_out) *prefill_ms_out = static_cast<double>(pf);
    if (decode_ms_out) *decode_ms_out = static_cast<double>(dc);
    return true;
  }

  ~StrataDevLoop() {
    if (eng && eng->dist_device_id >= 0) (void)cudaSetDevice(eng->dist_device_id);
#ifdef STRATA_HIP_AMD
    if (d_tmpl_pkts) cudaFree(d_tmpl_pkts);
    if (ka_arena) { if (ka_is_dev) cudaFree(ka_arena); else hipHostFree(ka_arena); }
    if (d_done_seq) hipHostFree(d_done_seq);
    if (d_aql_ctx) hipHostFree(d_aql_ctx);
    if (aql_loop_q) hsa_queue_destroy(aql_loop_q);
#else
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
#endif
    for (cudaEvent_t ev : {ev0, ev1, ev2}) if (ev) cudaEventDestroy(ev);
    if (d_ple_cfg) cudaFree(d_ple_cfg);
    if (d_gen_ids) cudaFree(d_gen_ids);
    if (d_ctl) cudaFree(d_ctl);
    if (h_ctl) cudaFreeHost(h_ctl);
    if (d_ple_prefault_sink) { cudaFree(d_ple_prefault_sink); d_ple_prefault_sink = nullptr; }
    if (ple_reg_ptr) { cudaHostUnregister(ple_reg_ptr); ple_reg_ptr = nullptr; }
    for (void* cp : ple_reg_chunks) (void)cudaHostUnregister(cp);
    ple_reg_chunks.clear();
  }
};

}  // namespace strata

extern "C" {

void* strata_devloop_create(void* engine, int32_t cap, char* err_buf, int32_t err_cap) {
  auto* eng = static_cast<strata::Qwen38Engine*>(engine);
  if (!eng || !eng->cfg.use_cuda || cap < 1) {
    if (err_buf && err_cap > 0) snprintf(err_buf, static_cast<size_t>(err_cap), "%s", "devloop_create: bad arguments");
    return nullptr;
  }
  auto* dl = new strata::StrataDevLoop();
  dl->eng = eng;
  dl->cap = cap;
  if (!dl->build()) {
    if (err_buf && err_cap > 0) snprintf(err_buf, static_cast<size_t>(err_cap), "%s", dl->last_error.c_str());
    delete dl;
    return nullptr;
  }
  return dl;
}

void strata_devloop_destroy(void* h) {
  delete static_cast<strata::StrataDevLoop*>(h);
}

const char* strata_devloop_last_error(void* h) {
  auto* dl = static_cast<strata::StrataDevLoop*>(h);
  return dl ? dl->last_error.c_str() : "null devloop";
}

void* strata_stream(void* engine) {
  auto* eng = static_cast<strata::Qwen38Engine*>(engine);
  return eng ? static_cast<void*>(eng->stream) : nullptr;
}

int32_t strata_devloop_buffers(void* h, void** gen_ids, void** gen_count) {
  auto* dl = static_cast<strata::StrataDevLoop*>(h);
  if (!dl) return -1;
  if (gen_ids) *gen_ids = dl->d_gen_ids;
  if (gen_count) *gen_count = &dl->d_ctl->gen_cnt;
  return 0;
}

int32_t strata_devloop_launch(void* h, const int32_t* h_prompt_i32, int32_t prompt_len, int32_t budget,
                              int32_t ignore_eos, const int32_t* eos_ids, int32_t n_eos) {
  auto* dl = static_cast<strata::StrataDevLoop*>(h);
  if (!dl) return -1;
  return dl->launch(h_prompt_i32, prompt_len, budget, ignore_eos, eos_ids, n_eos) ? 0 : -1;
}

int32_t strata_devloop_launch_decode(void* h, int32_t first_tok, int32_t start_pos, int32_t budget,
                                     int32_t ignore_eos, const int32_t* eos_ids, int32_t n_eos) {
  auto* dl = static_cast<strata::StrataDevLoop*>(h);
  if (!dl) return -1;
  return dl->launch_decode(first_tok, start_pos, budget, ignore_eos, eos_ids, n_eos) ? 0 : -1;
}

int32_t strata_devloop_finish(void* h, int32_t* gen_ids_out, int32_t* gen_count_out,
                              int32_t* stop_reason_out, double* prefill_ms_out, double* decode_ms_out) {
  auto* dl = static_cast<strata::StrataDevLoop*>(h);
  if (!dl) return -1;
  return dl->finish(gen_ids_out, gen_count_out, stop_reason_out, prefill_ms_out, decode_ms_out) ? 0 : -1;
}

}  // extern "C"
#else
extern "C" {
void* strata_devloop_create(void*, int32_t, char* err_buf, int32_t err_cap) {
  if (err_buf && err_cap > 0) snprintf(err_buf, static_cast<size_t>(err_cap), "%s", "devloop requires CUDA build");
  return nullptr;
}
void strata_devloop_destroy(void*) {}
const char* strata_devloop_last_error(void*) { return "devloop requires CUDA build"; }
void* strata_stream(void*) { return nullptr; }
int32_t strata_devloop_buffers(void*, void**, void**) { return -1; }
int32_t strata_devloop_launch(void*, const int32_t*, int32_t, int32_t, int32_t, const int32_t*, int32_t) { return -1; }
int32_t strata_devloop_launch_decode(void*, int32_t, int32_t, int32_t, int32_t, const int32_t*, int32_t) { return -1; }
int32_t strata_devloop_finish(void*, int32_t*, int32_t*, int32_t*, double*, double*) { return -1; }
}
#endif
