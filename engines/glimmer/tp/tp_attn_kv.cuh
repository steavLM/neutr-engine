// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tp.cuh (inside namespace glimmer_tp).
// =============================================================================
// 6. 1-KV-Head TP Hybrid KV Cache & Templated Zero-Spill Attention Kernels
//    (TP=2: HQ_LOCAL=16, ZERO KV replication!
//     TP=4: HQ_LOCAL=8,  2x KV savings per GPU!)
// =============================================================================

struct alignas(16) TpBF16TokenKV {
  __nv_bfloat16 k[kTpHd];
  __nv_bfloat16 v[kTpHd];
};
static_assert(sizeof(TpBF16TokenKV) == 512, "TpBF16TokenKV must be 512 bytes");

struct alignas(16) TpBF16Block16KV {
  __nv_bfloat16 k[16][kTpHd];  // 4096 B contiguous
  __nv_bfloat16 v[16][kTpHd];  // 4096 B contiguous
};
static_assert(sizeof(TpBF16Block16KV) == 8192, "TpBF16Block16KV must be 8192 bytes");

struct alignas(16) TpNVFP4Block16KV {
  uint8_t k_q[16][kTpHd / 2];    // 1024 B contiguous
  uint8_t v_q[16][kTpHd / 2];    // 1024 B contiguous
  uint8_t k_sc[16][kTpHd / 16];  //  128 B contiguous
  uint8_t v_sc[16][kTpHd / 16];  //  128 B contiguous
};
static_assert(sizeof(TpNVFP4Block16KV) == 2304, "TpNVFP4Block16KV must be 2304 bytes");

struct GlimmerTpHybridKVCache {
  glimmer_attn::GlimmerKVConfig cfg{};
  bool             ready              = false;
  bool             global_vmm_active  = false;

  TpBF16Block16KV* d_swa_flat         = nullptr;
  size_t           swa_layer_bytes    = static_cast<size_t>(kTpSwaBlocks) * sizeof(TpBF16Block16KV); // 1 MiB

  void*            d_global_flat      = nullptr;
  size_t           global_blk16_bytes = sizeof(TpNVFP4Block16KV);
  size_t           global_layer_bytes = 0;

  strata::StrataVmmChunkPool vmm_pool;
  strata::StrataVmmSlotSet   global_vmm;

  static size_t round_up(size_t val, size_t gran) {
    return (gran == 0) ? val : ((val + gran - 1) / gran) * gran;
  }

  static size_t tokens_to_blk16_bytes(int32_t n_tokens, size_t blk16_bytes) {
    if (n_tokens <= 0) return 0;
    return static_cast<size_t>((n_tokens + 15) >> 4) * blk16_bytes;
  }

  bool init(const glimmer_attn::GlimmerKVConfig& c) {
    destroy();
    if (c.max_slots <= 0 || c.max_slots > kTpMaxSlots || c.max_global_ctx <= 0) return false;
    cfg = c;
    (void)cudaSetDevice(cfg.device_id);

    global_blk16_bytes = (cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT)
                             ? sizeof(TpNVFP4Block16KV)
                             : sizeof(TpBF16Block16KV);
    swa_layer_bytes = static_cast<size_t>(kTpSwaBlocks) * sizeof(TpBF16Block16KV);  // 1 MiB/layer

    const size_t total_swa =
        static_cast<size_t>(cfg.max_slots) * cfg.num_swa_layers * swa_layer_bytes;
    if (cudaMalloc(reinterpret_cast<void**>(&d_swa_flat), total_swa) != cudaSuccess) {
      destroy();
      return false;
    }
    (void)cudaMemset(d_swa_flat, 0, total_swa);

    bool vmm_ok = false;
    if (cfg.use_vmm) {
      vmm_ok = vmm_pool.init(cfg.device_id, cfg.vmm_max_bytes, cfg.vmm_warm_cache_bytes);
    }

    const size_t raw_layer_bytes = tokens_to_blk16_bytes(cfg.max_global_ctx, global_blk16_bytes);
    if (vmm_ok) {
      global_layer_bytes = round_up(raw_layer_bytes, vmm_pool.gran);
      if (!global_vmm.init(&vmm_pool, cfg.max_slots, cfg.num_global_layers, global_layer_bytes)) {
        destroy();
        return false;
      }
      global_vmm_active = true;
    } else {
      global_layer_bytes = raw_layer_bytes;
      const size_t total_glob =
          static_cast<size_t>(cfg.max_slots) * cfg.num_global_layers * global_layer_bytes;
      if (cudaMalloc(reinterpret_cast<void**>(&d_global_flat), total_glob) != cudaSuccess) {
        destroy();
        return false;
      }
      (void)cudaMemset(d_global_flat, 0, total_glob);
    }
    (void)cudaStreamSynchronize(nullptr);
    ready = true;
    return true;
  }

  void destroy() {
    if (ready) (void)cudaSetDevice(cfg.device_id);
    if (global_vmm_active) (void)cudaDeviceSynchronize();
    global_vmm.destroy();
    vmm_pool.destroy();
    if (d_swa_flat)    { cudaFree(d_swa_flat);    d_swa_flat = nullptr; }
    if (d_global_flat) { cudaFree(d_global_flat); d_global_flat = nullptr; }
    global_vmm_active = false;
    ready = false;
  }

  ~GlimmerTpHybridKVCache() { destroy(); }

  bool has_slot_capacity_fast(int32_t slot, int32_t total_tokens) const noexcept {
    if (!ready || slot < 0 || slot >= cfg.max_slots || total_tokens < 0 || total_tokens > cfg.max_global_ctx) {
      return false;
    }
    if (!global_vmm_active || total_tokens == 0) return true;
    const size_t need = tokens_to_blk16_bytes(total_tokens, global_blk16_bytes);
    const size_t mapped = (static_cast<size_t>(slot) < global_vmm.mapped_pages.size())
                              ? (global_vmm.mapped_pages[static_cast<size_t>(slot)] * vmm_pool.gran)
                              : 0ull;
    return mapped >= need;
  }

  bool ensure_slot_capacity(int32_t slot, int32_t total_tokens, cudaStream_t s = nullptr) {
    if (!ready || slot < 0 || slot >= cfg.max_slots || total_tokens < 0 || total_tokens > cfg.max_global_ctx) {
      return false;
    }
    if (global_vmm_active && total_tokens > 0) {
      const size_t need = tokens_to_blk16_bytes(total_tokens, global_blk16_bytes);
      if (!global_vmm.ensure_slot_bytes(slot, need, s)) return false;
    }
    return true;
  }

  void release_slot(int32_t slot, size_t keep_global_pages = 0) {
    if (!ready || !global_vmm_active || slot < 0 || slot >= cfg.max_slots) return;
    if (static_cast<size_t>(slot) < global_vmm.mapped_pages.size() &&
        global_vmm.mapped_pages[static_cast<size_t>(slot)] > keep_global_pages) {
      (void)cudaSetDevice(cfg.device_id);
      (void)cudaDeviceSynchronize();
      global_vmm.release_slot(slot, keep_global_pages);
    }
  }

  TpBF16Block16KV* swa_base_ptr() const { return d_swa_flat; }
  uint8_t* global_base_bytes() const {
    return global_vmm_active ? reinterpret_cast<uint8_t*>(global_vmm.va_base)
                             : reinterpret_cast<uint8_t*>(d_global_flat);
  }
  size_t swa_slot_stride_bytes() const {
    return static_cast<size_t>(cfg.num_swa_layers) * swa_layer_bytes;
  }
  size_t global_slot_stride_bytes() const {
    return static_cast<size_t>(cfg.num_global_layers) * global_layer_bytes;
  }
  TpBF16Block16KV* swa_layer_ptr(int32_t slot, int32_t layer_id) const {
    const int32_t s_idx = glimmer_attn::swa_layer_idx(layer_id);
    const size_t off = (static_cast<size_t>(slot) * cfg.num_swa_layers + s_idx) * swa_layer_bytes;
    return reinterpret_cast<TpBF16Block16KV*>(reinterpret_cast<uint8_t*>(d_swa_flat) + off);
  }
  TpNVFP4Block16KV* global_nvfp4_ptr(int32_t slot, int32_t layer_id) const {
    const int32_t g_idx = glimmer_attn::global_layer_idx(layer_id);
    const size_t off = (static_cast<size_t>(slot) * cfg.num_global_layers + g_idx) * global_layer_bytes;
    return reinterpret_cast<TpNVFP4Block16KV*>(global_base_bytes() + off);
  }
  TpBF16Block16KV* global_bf16_ptr(int32_t slot, int32_t layer_id) const {
    const int32_t g_idx = glimmer_attn::global_layer_idx(layer_id);
    const size_t off = (static_cast<size_t>(slot) * cfg.num_global_layers + g_idx) * global_layer_bytes;
    return reinterpret_cast<TpBF16Block16KV*>(global_base_bytes() + off);
  }
  size_t swa_physical_bytes() const {
    return d_swa_flat ? (static_cast<size_t>(cfg.max_slots) * cfg.num_swa_layers * swa_layer_bytes) : 0ull;
  }
  size_t global_physical_bytes() const {
    if (global_vmm_active) {
      size_t p = 0;
      for (auto mp : global_vmm.mapped_pages) p += mp;
      return p * static_cast<size_t>(cfg.num_global_layers) * vmm_pool.gran;
    }
    return d_global_flat ? (static_cast<size_t>(cfg.max_slots) * cfg.num_global_layers * global_layer_bytes) : 0ull;
  }
};

struct GlimmerTpAttnWorkspace {
  float*         d_part_m     = nullptr;  // [max_M_splitk, hq_local, kMaxSplits]
  float*         d_part_l     = nullptr;
  float*         d_part_o     = nullptr;  // [max_M_splitk, hq_local, kMaxSplits, 128]
  TpBF16TokenKV* d_swa_stage  = nullptr;  // [max_stage_M]
  int32_t        hq_local     = 16;
  int32_t        max_M_splitk = 0;
  int32_t        max_stage_M  = 0;

  bool init(int32_t hq_loc, int32_t m_splitk = 32, int32_t m_stage = 2048) {
    destroy();
    hq_local     = hq_loc;
    max_M_splitk = m_splitk;
    max_stage_M  = m_stage;
    const size_t n_ml = static_cast<size_t>(m_splitk) * hq_loc * glimmer_attn::kMaxSplits;
    const size_t n_o  = n_ml * kTpHd;
    if (cudaMalloc(reinterpret_cast<void**>(&d_part_m), n_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_part_l), n_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_part_o), n_o * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_swa_stage), static_cast<size_t>(m_stage) * sizeof(TpBF16TokenKV)) != cudaSuccess) {
      destroy();
      return false;
    }
    return true;
  }
  void destroy() {
    if (d_part_m)    { cudaFree(d_part_m);    d_part_m = nullptr; }
    if (d_part_l)    { cudaFree(d_part_l);    d_part_l = nullptr; }
    if (d_part_o)    { cudaFree(d_part_o);    d_part_o = nullptr; }
    if (d_swa_stage) { cudaFree(d_swa_stage); d_swa_stage = nullptr; }
  }
  ~GlimmerTpAttnWorkspace() { destroy(); }
};

struct GlimmerTpMixedAttnWorkspace {
  float*         d_part_m             = nullptr;  // [cap_split_part_slots * hq_local]
  float*         d_part_l             = nullptr;
  float*         d_part_o             = nullptr;  // [cap_split_part_slots * hq_local * 128]
  TpBF16TokenKV* d_swa_stage          = nullptr;
  int32_t        hq_local             = 16;
  int32_t        cap_tokens           = 0;
  int32_t        cap_split_part_slots = 0;

  bool init(int32_t hq_loc, int32_t max_toks, int32_t max_part_slots) {
    destroy();
    hq_local             = hq_loc;
    cap_tokens           = max_toks;
    cap_split_part_slots = max_part_slots;
    const size_t n_ml = static_cast<size_t>(max_part_slots) * hq_loc;
    if (cudaMalloc(reinterpret_cast<void**>(&d_part_m), n_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_part_l), n_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_part_o), n_ml * kTpHd * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_swa_stage), static_cast<size_t>(max_toks) * sizeof(TpBF16TokenKV)) != cudaSuccess) {
      destroy();
      return false;
    }
    return true;
  }
  void destroy() {
    if (d_part_m)    { cudaFree(d_part_m);    d_part_m = nullptr; }
    if (d_part_l)    { cudaFree(d_part_l);    d_part_l = nullptr; }
    if (d_part_o)    { cudaFree(d_part_o);    d_part_o = nullptr; }
    if (d_swa_stage) { cudaFree(d_swa_stage); d_swa_stage = nullptr; }
  }
  ~GlimmerTpMixedAttnWorkspace() { destroy(); }
};

// -----------------------------------------------------------------------------
// 6a. 1-KV-Head QK-Norm + NeoX RoPE/NoPE + KV Store (HQ_LOCAL = 16, 8, 4)
// -----------------------------------------------------------------------------
template <int32_t HQ_LOCAL, bool IS_GLOBAL, bool GLOBAL_IS_NVFP4>
__global__ __launch_bounds__(64, 8)
void k_tp_qknorm_rope_kvstore(
    const __nv_bfloat16* __restrict__ qkvg_in,
    int32_t qkvg_stride,
    __nv_bfloat16* __restrict__ q_out,
    TpBF16Block16KV* __restrict__ swa_base,
    uint8_t* __restrict__ global_base_bytes,
    size_t kv_slot_stride_bytes,
    TpBF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float rope_theta,
    float eps) {
  const int32_t t   = static_cast<int32_t>(blockIdx.x);
  const int32_t by  = static_cast<int32_t>(blockIdx.y);  // 0..HQ_LOCAL-1 = Q, HQ_LOCAL = K/V
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (t >= M) return;

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d0   = tid;
  const int32_t d1   = tid + 64;

  glimmer_attn::pdl_wait_prior();

  const int32_t pos = (d_slot_ids != nullptr)
                          ? d_pos0[t]
                          : ((d_pos0 != nullptr ? *d_pos0 : pos0_host) + t);
  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[t] : 0;

  __shared__ float s_w[2];

  if (by < HQ_LOCAL) {
    const __nv_bfloat16* src = qkvg_in + static_cast<int64_t>(t) * qkvg_stride + by * kTpHd;
    __nv_bfloat16* dst = q_out + (static_cast<int64_t>(t) * HQ_LOCAL + by) * kTpHd;

    const float x0 = glimmer_attn::bf16_to_f32(__ldg(src + d0));
    const float x1 = glimmer_attn::bf16_to_f32(__ldg(src + d1));
    const float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kTpHd)) + eps);
    const float q0 = x0 * inv;
    const float q1 = x1 * inv;

    if constexpr (!IS_GLOBAL) {
      float c, s;
      glimmer_attn::compute_rope_cos_sin_f64(pos, tid, rope_theta, c, s);
      dst[d0] = glimmer_attn::f32_to_bf16(q0 * c - q1 * s);
      dst[d1] = glimmer_attn::f32_to_bf16(q1 * c + q0 * s);
    } else {
      dst[d0] = glimmer_attn::f32_to_bf16(q0);
      dst[d1] = glimmer_attn::f32_to_bf16(q1);
    }
  } else {
    constexpr int32_t kQDimLoc = HQ_LOCAL * kTpHd;
    const __nv_bfloat16* k_src = qkvg_in + static_cast<int64_t>(t) * qkvg_stride + kQDimLoc;
    const __nv_bfloat16* v_src = k_src + kTpHd;

    const float kx0 = glimmer_attn::bf16_to_f32(__ldg(k_src + d0));
    const float kx1 = glimmer_attn::bf16_to_f32(__ldg(k_src + d1));
    const __nv_bfloat16 vb0 = __ldg(v_src + d0);
    const __nv_bfloat16 vb1 = __ldg(v_src + d1);

    const float ksq = glimmer_attn::warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) s_w[warp] = ksq;
    __syncthreads();
    const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kTpHd)) + eps);
    const float k0 = kx0 * kinv;
    const float k1 = kx1 * kinv;

    if constexpr (!IS_GLOBAL) {
      float c, s;
      glimmer_attn::compute_rope_cos_sin_f64(pos, tid, rope_theta, c, s);
      const __nv_bfloat16 kb0 = glimmer_attn::f32_to_bf16(k0 * c - k1 * s);
      const __nv_bfloat16 kb1 = glimmer_attn::f32_to_bf16(k1 * c + k0 * s);
      if (swa_stage_opt != nullptr) {
        swa_stage_opt[t].k[d0] = kb0;
        swa_stage_opt[t].k[d1] = kb1;
        swa_stage_opt[t].v[d0] = vb0;
        swa_stage_opt[t].v[d1] = vb1;
      } else {
        TpBF16Block16KV* slot_ptr = reinterpret_cast<TpBF16Block16KV*>(
            reinterpret_cast<uint8_t*>(swa_base) + static_cast<size_t>(slot) * kv_slot_stride_bytes);
        const int32_t blk = (pos >> 4) & kTpSwaBlockMask;
        const int32_t tr  = pos & 15;
        slot_ptr[blk].k[tr][d0] = kb0;
        slot_ptr[blk].k[tr][d1] = kb1;
        slot_ptr[blk].v[tr][d0] = vb0;
        slot_ptr[blk].v[tr][d1] = vb1;
      }
    } else if constexpr (!GLOBAL_IS_NVFP4) {
      TpBF16Block16KV* slot_ptr = reinterpret_cast<TpBF16Block16KV*>(
          global_base_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
      const int32_t blk = pos >> 4;
      const int32_t tr  = pos & 15;
      slot_ptr[blk].k[tr][d0] = glimmer_attn::f32_to_bf16(k0);
      slot_ptr[blk].k[tr][d1] = glimmer_attn::f32_to_bf16(k1);
      slot_ptr[blk].v[tr][d0] = vb0;
      slot_ptr[blk].v[tr][d1] = vb1;
    } else {
      __shared__ float s_k[kTpHd];
      __shared__ float s_v[kTpHd];
      s_k[d0] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k0));
      s_k[d1] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k1));
      s_v[d0] = glimmer_attn::bf16_to_f32(vb0);
      s_v[d1] = glimmer_attn::bf16_to_f32(vb1);
      __syncthreads();
      if (tid < 16) {
        const bool is_v = (tid >= 8);
        const int32_t b16 = tid & 7;
        const float* src_blk = (is_v ? s_v : s_k) + b16 * 16;
        float vals[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) vals[i] = src_blk[i];
        uint2 q_blk;
        uint8_t sc_blk;
        glimmer_attn::quant_block16_nvfp4<false>(vals, 1.0f, q_blk, sc_blk);

        TpNVFP4Block16KV* slot_ptr = reinterpret_cast<TpNVFP4Block16KV*>(
            global_base_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
        const int32_t blk = pos >> 4;
        const int32_t tr  = pos & 15;
        if (!is_v) {
          reinterpret_cast<uint2*>(slot_ptr[blk].k_q[tr])[b16] = q_blk;
          slot_ptr[blk].k_sc[tr][b16] = sc_blk;
        } else {
          reinterpret_cast<uint2*>(slot_ptr[blk].v_q[tr])[b16] = q_blk;
          slot_ptr[blk].v_sc[tr][b16] = sc_blk;
        }
      }
    }
  }
  glimmer_attn::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 6b. 1-KV-Head Contiguous Tile Loader (1 warp, 0 __syncthreads!)
// -----------------------------------------------------------------------------
template <bool IS_SWA, bool IS_NVFP4, int32_t kStride>
__device__ __forceinline__ void tp_warp_load_kv_tile16(
    uint16_t (&s_K)[16][kStride],
    uint16_t (&s_V)[16][kStride],
    const uint8_t* __restrict__ slot_kv_bytes,
    int32_t k0,
    int32_t c_end,
    int32_t lane) {
  if constexpr (IS_NVFP4) {
    const TpNVFP4Block16KV& ht = reinterpret_cast<const TpNVFP4Block16KV*>(slot_kv_bytes)[k0 >> 4];
#pragma unroll
    for (int32_t iter = 0; iter < 2; ++iter) {
      const int32_t idx      = lane + iter * 32;
      const int32_t r        = idx >> 2;
      const int32_t blk_pair = idx & 3;
      uint4* dst_k = reinterpret_cast<uint4*>(&s_K[r][blk_pair * 32]);
      uint4* dst_v = reinterpret_cast<uint4*>(&s_V[r][blk_pair * 32]);
      if (k0 + r < c_end) {
        const uint4 kq = __ldg(reinterpret_cast<const uint4*>(ht.k_q[r]) + blk_pair);
        const uint16_t ksc = __ldg(reinterpret_cast<const uint16_t*>(ht.k_sc[r]) + blk_pair);
        const __half2 ksp = glimmer_attn::ue4m3x2_to_half2(ksc);
        __half2 klo[8], khi[8];
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.x, kq.y), __low2half2(ksp), klo);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.z, kq.w), __high2half2(ksp), khi);
        dst_k[0] = *reinterpret_cast<const uint4*>(&klo[0]);
        dst_k[1] = *reinterpret_cast<const uint4*>(&klo[4]);
        dst_k[2] = *reinterpret_cast<const uint4*>(&khi[0]);
        dst_k[3] = *reinterpret_cast<const uint4*>(&khi[4]);

        const uint4 vq = __ldg(reinterpret_cast<const uint4*>(ht.v_q[r]) + blk_pair);
        const uint16_t vsc = __ldg(reinterpret_cast<const uint16_t*>(ht.v_sc[r]) + blk_pair);
        const __half2 vsp = glimmer_attn::ue4m3x2_to_half2(vsc);
        __half2 vlo[8], vhi[8];
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.x, vq.y), __low2half2(vsp), vlo);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.z, vq.w), __high2half2(vsp), vhi);
        dst_v[0] = *reinterpret_cast<const uint4*>(&vlo[0]);
        dst_v[1] = *reinterpret_cast<const uint4*>(&vlo[4]);
        dst_v[2] = *reinterpret_cast<const uint4*>(&vhi[0]);
        dst_v[3] = *reinterpret_cast<const uint4*>(&vhi[4]);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst_k[0] = z; dst_k[1] = z; dst_k[2] = z; dst_k[3] = z;
        dst_v[0] = z; dst_v[1] = z; dst_v[2] = z; dst_v[3] = z;
      }
    }
  } else {
    const TpBF16Block16KV* blks = reinterpret_cast<const TpBF16Block16KV*>(slot_kv_bytes);
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx = lane + iter * 32;
      const int32_t r   = idx >> 4;
      const int32_t c   = idx & 15;
      const int32_t kp  = k0 + r;
      if (kp < c_end) {
        const int32_t b_idx = IS_SWA ? ((kp >> 4) & kTpSwaBlockMask) : (kp >> 4);
        const int32_t tr    = kp & 15;
        *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = __ldg(reinterpret_cast<const uint4*>(blks[b_idx].k[tr]) + c);
        *reinterpret_cast<uint4*>(&s_V[r][c * 8]) = __ldg(reinterpret_cast<const uint4*>(blks[b_idx].v[tr]) + c);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = z;
        *reinterpret_cast<uint4*>(&s_V[r][c * 8]) = z;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 6c. 1-KV-Head Zero-Barrier 4-Warp TC Split-K Decode (M=1 & Batched)
//     Bit-exact with TP=1 for HQ_LOCAL in {16, 8, 4}!
// -----------------------------------------------------------------------------
template <int32_t HQ_LOCAL, bool IS_SWA, bool IS_NVFP4>
__global__ __launch_bounds__(128, 2)
void k_tp_attn_decode_tc_splitk(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_base,
    size_t kv_slot_stride_bytes,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos,
    int32_t pos_host,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t B,
    int32_t n_splits,
    float attn_scale) {
  const int32_t sp = static_cast<int32_t>(blockIdx.x);
  const int32_t b  = static_cast<int32_t>(blockIdx.z);
  if (b >= B) return;

  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  glimmer_attn::pdl_wait_prior();

  const int32_t q_pos = (d_slot_ids != nullptr)
                            ? d_pos[b]
                            : ((d_pos != nullptr) ? *d_pos : pos_host);
  const int32_t slot  = (d_slot_ids != nullptr) ? d_slot_ids[b] : 0;

  const int32_t win_lo  = IS_SWA ? max(0, q_pos - (kTpSwaWindow - 1)) : 0;
  const int32_t win_hi  = q_pos + 1;
  const int32_t win_len = win_hi - win_lo;

  const int32_t tiles_total = (win_len + 15) >> 4;
  const int32_t tiles_per_split = (tiles_total + n_splits - 1) / n_splits;
  const int32_t c_beg = win_lo + sp * tiles_per_split * 16;
  const int32_t c_end = min(win_hi, c_beg + tiles_per_split * 16);

  if (c_beg >= c_end) {
    if (warp == 0 && tid4 == 0) {
      if (groupID < HQ_LOCAL) {
        const int64_t idx0 = (static_cast<int64_t>(b) * HQ_LOCAL + groupID) * n_splits + sp;
        part_m[idx0] = -1.0e30f;
        part_l[idx0] = 0.0f;
      }
      if constexpr (HQ_LOCAL == 16) {
        const int64_t idx1 = (static_cast<int64_t>(b) * HQ_LOCAL + groupID + 8) * n_splits + sp;
        part_m[idx1] = -1.0e30f;
        part_l[idx1] = 0.0f;
      }
    }
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kTpHd + 8;
  static constexpr int32_t kQRows  = (HQ_LOCAL == 16) ? 16 : 8;
  __shared__ uint16_t s_Q[kQRows][kStride];
  __shared__ union {
    struct {
      uint16_t K[4][16][kStride];
      uint16_t V[4][16][kStride];
    } kv;
    struct {
      float o[4][HQ_LOCAL][kTpHd];
      float m[4][HQ_LOCAL];
      float l[4][HQ_LOCAL];
    } red;
  } sm;

  const __nv_bfloat16* q_tok = q + static_cast<int64_t>(b) * HQ_LOCAL * kTpHd;
  constexpr int32_t kQU4Total = kQRows * 16;  // 256 for 16, 128 for 8
  for (int32_t idx8 = tid; idx8 < kQU4Total; idx8 += 128) {
    const int32_t g = idx8 >> 4;
    const int32_t c = idx8 & 15;
    if (g < HQ_LOCAL) {
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kTpHd + c * 8));
      if constexpr (IS_NVFP4) {
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        __half2 qh[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
        *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
      } else {
        *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = qv;
      }
    } else {
      *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const uint8_t* slot_kv_bytes =
      reinterpret_cast<const uint8_t*>(kv_base) + static_cast<size_t>(slot) * kv_slot_stride_bytes;
  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  for (int32_t k0 = c_beg + warp * 16; k0 < c_end; k0 += 64) {
    tp_warp_load_kv_tile16<IS_SWA, IS_NVFP4, kStride>(
        sm.kv.K[warp], sm.kv.V[warp], slot_kv_bytes, k0, c_end, lane);
    __syncwarp();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
    for (int32_t k_off = 0; k_off < kTpHd; k_off += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID][k_off + tid4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID][k_off + 8 + tid4 * 2]);
      uint32_t a1 = 0u, a3 = 0u;
      if constexpr (HQ_LOCAL == 16) {
        a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
        a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);
      }
      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + tid4 * 2]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + tid4 * 2]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
    }

    const int32_t kp0 = k0 + tid4 * 2;
    const int32_t kp1 = kp0 + 1;
    const int32_t kp4 = kp0 + 8;
    const int32_t kp5 = kp0 + 9;
    const bool v0 = (kp0 < c_end);
    const bool v1 = (kp1 < c_end);
    const bool v4 = (kp4 < c_end);
    const bool v5 = (kp5 < c_end);

    s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
    s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
    s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
    s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;

    float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    const float m0_new = fmaxf(m0, mt0);
    const float al0    = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
    const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f;
    const float p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
    const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f;
    const float p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;
    float lt0 = (p0 + p1) + (p4 + p5);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
    l0 = l0 * al0 + lt0;
    m0 = m0_new;

    uint32_t pa1 = 0u, pa3 = 0u;
    if constexpr (HQ_LOCAL == 16) {
      s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
      s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
      s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
      s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;
      float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
      const float m1_new = fmaxf(m1, mt1);
      const float al1    = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
      const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f;
      const float p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
      const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f;
      const float p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;
      float lt1 = (p2 + p3) + (p6 + p7);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l1 = l1 * al1 + lt1;
      m1 = m1_new;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[j][0] *= al0; o[j][1] *= al0;
        o[j][2] *= al1; o[j][3] *= al1;
      }
      pa1 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p2, p3);
      pa3 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p6, p7);
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[j][0] *= al0; o[j][1] *= al0;
      }
    }

    const uint32_t pa0 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p0, p1);
    const uint32_t pa2 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p4, p5);

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      uint32_t bv0, bv1;
      glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &sm.kv.V[warp][lane & 15][j * 8]);
      glimmer_attn::mma_m16n8k16<IS_NVFP4>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
    }
    __syncwarp();
  }

  __syncthreads();
  if (tid4 == 0) {
    if (groupID < HQ_LOCAL) {
      sm.red.m[warp][groupID] = m0;
      sm.red.l[warp][groupID] = l0;
    }
    if constexpr (HQ_LOCAL == 16) {
      sm.red.m[warp][groupID + 8] = m1;
      sm.red.l[warp][groupID + 8] = l1;
    }
  }
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    const int32_t d = j * 8 + tid4 * 2;
    if (groupID < HQ_LOCAL) {
      *reinterpret_cast<float2*>(&sm.red.o[warp][groupID][d]) = make_float2(o[j][0], o[j][1]);
    }
    if constexpr (HQ_LOCAL == 16) {
      *reinterpret_cast<float2*>(&sm.red.o[warp][groupID + 8][d]) = make_float2(o[j][2], o[j][3]);
    }
  }
  __syncthreads();

  for (int32_t g = 0; g < HQ_LOCAL; ++g) {
    float ma = -1.0e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sm.red.l[w][g] > 0.0f) ma = fmaxf(ma, sm.red.m[w][g]);
    }
    float la = 0.0f;
    float oa = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lw = sm.red.l[w][g];
      if (lw > 0.0f) {
        const float fac = exp2f(sm.red.m[w][g] - ma);
        la += lw * fac;
        oa = fmaf(sm.red.o[w][g][tid], fac, oa);
      }
    }
    const int64_t idx = (static_cast<int64_t>(b) * HQ_LOCAL + g) * n_splits + sp;
    if (tid == 0) {
      part_m[idx] = ma;
      part_l[idx] = la;
    }
    part_o[idx * kTpHd + tid] = oa;
  }

  glimmer_attn::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 6d. 1-KV-Head TC FlashAttention (M=2..16 Verify Split-K & M>16 Prefill)
// -----------------------------------------------------------------------------
template <int32_t HQ_LOCAL, bool IS_SWA, bool IS_NVFP4, bool SPLIT_K, int32_t WARPS>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_tp_attn_tc_gqa(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    const TpBF16TokenKV* __restrict__ swa_stage,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t M,
    int32_t n_splits,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t sp      = SPLIT_K ? static_cast<int32_t>(blockIdx.x) : 0;
  const int32_t t_block = (SPLIT_K ? static_cast<int32_t>(blockIdx.z) : static_cast<int32_t>(blockIdx.x)) * WARPS;
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;
  const int32_t t       = t_block + warp;
  const bool    active  = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0    = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t t_last  = min(t_block + WARPS, M) - 1;
  const int32_t win_lo  = IS_SWA ? max(0, (pos0 + t_block) - (kTpSwaWindow - 1)) : 0;
  const int32_t win_hi  = pos0 + t_last + 1;
  const int32_t win_len = win_hi - win_lo;

  int32_t c_beg = win_lo;
  int32_t c_end = win_hi;
  if constexpr (SPLIT_K) {
    const int32_t tiles_total = (win_len + 15) >> 4;
    const int32_t tiles_per_split = (tiles_total + n_splits - 1) / n_splits;
    c_beg = win_lo + sp * tiles_per_split * 16;
    c_end = min(win_hi, c_beg + tiles_per_split * 16);
    if (c_beg >= c_end) {
      if (active && tid4 == 0) {
        if (groupID < HQ_LOCAL) {
          const int64_t idx0 = (static_cast<int64_t>(t) * HQ_LOCAL + groupID) * n_splits + sp;
          part_m[idx0] = -1.0e30f;
          part_l[idx0] = 0.0f;
        }
        if constexpr (HQ_LOCAL == 16) {
          const int64_t idx1 = (static_cast<int64_t>(t) * HQ_LOCAL + groupID + 8) * n_splits + sp;
          part_m[idx1] = -1.0e30f;
          part_l[idx1] = 0.0f;
        }
      }
      glimmer_attn::pdl_launch_dependents();
      return;
    }
  }

  static constexpr int32_t kStride = kTpHd + 8;
  static constexpr int32_t kQRows  = (HQ_LOCAL == 16) ? 16 : 8;
  __shared__ uint16_t s_Q[WARPS][kQRows][kStride];
  __shared__ uint16_t s_K[16][kStride];
  __shared__ uint16_t s_V[16][kStride];

  if (active) {
    const __nv_bfloat16* q_tok = q + static_cast<int64_t>(t) * HQ_LOCAL * kTpHd;
    constexpr int32_t kIters = (kQRows * 16) / 32;  // 8 for 16, 4 for 8
#pragma unroll
    for (int32_t iter = 0; iter < kIters; ++iter) {
      const int32_t idx8 = lane + iter * 32;
      const int32_t g = idx8 >> 4;
      const int32_t c = idx8 & 15;
      if (g < HQ_LOCAL) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kTpHd + c * 8));
        if constexpr (IS_NVFP4) {
          const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
          __half2 qh[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
          *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
        } else {
          *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = qv;
        }
      } else {
        *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  const int32_t q_pos  = pos0 + t;
  const int32_t k_lo_w = IS_SWA ? max(0, q_pos - (kTpSwaWindow - 1)) : 0;
  const int32_t k_hi_w = q_pos + 1;
  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  for (int32_t k0 = c_beg; k0 < c_end; k0 += 16) {
    if constexpr (WARPS == 8) {
      const int32_t is_v = tid >> 7;
      const int32_t loc  = tid & 127;
      const int32_t r    = loc >> 3;
      const int32_t blk  = loc & 7;
      const int32_t kp   = k0 + r;
      uint4* dst4 = reinterpret_cast<uint4*>((is_v ? s_V[r] : s_K[r]) + blk * 16);
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const TpNVFP4Block16KV& ht = reinterpret_cast<const TpNVFP4Block16KV*>(kv_base)[k0 >> 4];
          const uint2 q64 = __ldg(reinterpret_cast<const uint2*>(is_v ? ht.v_q[r] : ht.k_q[r]) + blk);
          const uint8_t sc8 = __ldg((is_v ? ht.v_sc[r] : ht.k_sc[r]) + blk);
          __half2 dh[8];
          glimmer_attn::dequant_block16_nvfp4_to_half2(q64, glimmer_attn::ue4m3_broadcast_half2(sc8), dh);
          dst4[0] = *reinterpret_cast<const uint4*>(&dh[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&dh[4]);
        } else if (IS_SWA && swa_stage != nullptr && kp >= pos0) {
          const TpBF16TokenKV* tok = swa_stage + (kp - pos0);
          const uint4* src4 = reinterpret_cast<const uint4*>((is_v ? tok->v : tok->k) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & kTpSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const TpBF16Block16KV& ht = reinterpret_cast<const TpBF16Block16KV*>(kv_base)[b_idx];
          const uint4* src4 = reinterpret_cast<const uint4*>((is_v ? ht.v[tr] : ht.k[tr]) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        }
      } else {
        dst4[0] = make_uint4(0u, 0u, 0u, 0u);
        dst4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      const int32_t is_v     = tid >> 6;
      const int32_t loc      = tid & 63;
      const int32_t r        = loc >> 2;
      const int32_t blk_pair = loc & 3;
      const int32_t kp       = k0 + r;
      uint4* dst4 = reinterpret_cast<uint4*>((is_v ? s_V[r] : s_K[r]) + blk_pair * 32);
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const TpNVFP4Block16KV& ht = reinterpret_cast<const TpNVFP4Block16KV*>(kv_base)[k0 >> 4];
          const uint4 q128 = __ldg(reinterpret_cast<const uint4*>(is_v ? ht.v_q[r] : ht.k_q[r]) + blk_pair);
          const uint16_t sc16 = __ldg(reinterpret_cast<const uint16_t*>(is_v ? ht.v_sc[r] : ht.k_sc[r]) + blk_pair);
          const __half2 sc_pair = glimmer_attn::ue4m3x2_to_half2(sc16);
          __half2 d_lo[8], d_hi[8];
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.x, q128.y), __low2half2(sc_pair), d_lo);
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.z, q128.w), __high2half2(sc_pair), d_hi);
          dst4[0] = *reinterpret_cast<const uint4*>(&d_lo[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&d_lo[4]);
          dst4[2] = *reinterpret_cast<const uint4*>(&d_hi[0]);
          dst4[3] = *reinterpret_cast<const uint4*>(&d_hi[4]);
        } else if (IS_SWA && swa_stage != nullptr && kp >= pos0) {
          const TpBF16TokenKV* tok = swa_stage + (kp - pos0);
          const uint4* src4 = reinterpret_cast<const uint4*>((is_v ? tok->v : tok->k) + blk_pair * 32);
          dst4[0] = __ldg(src4 + 0); dst4[1] = __ldg(src4 + 1);
          dst4[2] = __ldg(src4 + 2); dst4[3] = __ldg(src4 + 3);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & kTpSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const TpBF16Block16KV& ht = reinterpret_cast<const TpBF16Block16KV*>(kv_base)[b_idx];
          const uint4* src4 = reinterpret_cast<const uint4*>((is_v ? ht.v[tr] : ht.k[tr]) + blk_pair * 32);
          dst4[0] = __ldg(src4 + 0); dst4[1] = __ldg(src4 + 1);
          dst4[2] = __ldg(src4 + 2); dst4[3] = __ldg(src4 + 3);
        }
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
      }
    }
    __syncthreads();

    const int32_t tile_hi = min(k0 + 16, c_end);
    const bool warp_has_valid = active && (max(k0, k_lo_w) < min(tile_hi, k_hi_w));
    if (warp_has_valid) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
      for (int32_t k_off = 0; k_off < kTpHd; k_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID][k_off + tid4 * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID][k_off + 8 + tid4 * 2]);
        uint32_t a1 = 0u, a3 = 0u;
        if constexpr (HQ_LOCAL == 16) {
          a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + tid4 * 2]);
          a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + 8 + tid4 * 2]);
        }
        const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + tid4 * 2]);
        const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + 8 + tid4 * 2]);
        glimmer_attn::mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

        const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + tid4 * 2]);
        const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + 8 + tid4 * 2]);
        glimmer_attn::mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
      }

      const int32_t k_lim = min(tile_hi, k_hi_w);
      const int32_t kp0 = k0 + tid4 * 2;
      const int32_t kp1 = kp0 + 1;
      const int32_t kp4 = kp0 + 8;
      const int32_t kp5 = kp0 + 9;
      const bool v0 = (kp0 >= k_lo_w && kp0 < k_lim);
      const bool v1 = (kp1 >= k_lo_w && kp1 < k_lim);
      const bool v4 = (kp4 >= k_lo_w && kp4 < k_lim);
      const bool v5 = (kp5 >= k_lo_w && kp5 < k_lim);

      s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
      s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
      s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
      s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;

      float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
      const float m0_new = fmaxf(m0, mt0);
      const float al0    = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
      const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f;
      const float p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
      const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f;
      const float p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;
      float lt0 = (p0 + p1) + (p4 + p5);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      l0 = l0 * al0 + lt0;
      m0 = m0_new;

      uint32_t pa1 = 0u, pa3 = 0u;
      if constexpr (HQ_LOCAL == 16) {
        s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
        s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
        s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
        s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;
        float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
        const float m1_new = fmaxf(m1, mt1);
        const float al1    = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
        const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f;
        const float p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
        const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f;
        const float p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;
        float lt1 = (p2 + p3) + (p6 + p7);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
        l1 = l1 * al1 + lt1;
        m1 = m1_new;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
          o[j][2] *= al1; o[j][3] *= al1;
        }
        pa1 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p2, p3);
        pa3 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p6, p7);
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
        }
      }

      const uint32_t pa0 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p0, p1);
      const uint32_t pa2 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p4, p5);
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        uint32_t bv0, bv1;
        glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[lane & 15][j * 8]);
        glimmer_attn::mma_m16n8k16<IS_NVFP4>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
      }
    }
    __syncthreads();
  }

  if (active) {
    if constexpr (SPLIT_K) {
      if (groupID < HQ_LOCAL) {
        const int64_t idx0 = (static_cast<int64_t>(t) * HQ_LOCAL + groupID) * n_splits + sp;
        if (tid4 == 0) { part_m[idx0] = m0; part_l[idx0] = l0; }
        float* dst0 = part_o + idx0 * kTpHd;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          *reinterpret_cast<float2*>(dst0 + j * 8 + tid4 * 2) = make_float2(o[j][0], o[j][1]);
        }
      }
      if constexpr (HQ_LOCAL == 16) {
        const int64_t idx1 = (static_cast<int64_t>(t) * HQ_LOCAL + groupID + 8) * n_splits + sp;
        if (tid4 == 0) { part_m[idx1] = m1; part_l[idx1] = l1; }
        float* dst1 = part_o + idx1 * kTpHd;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          *reinterpret_cast<float2*>(dst1 + j * 8 + tid4 * 2) = make_float2(o[j][2], o[j][3]);
        }
      }
    } else {
      if (groupID < HQ_LOCAL) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + groupID * kTpHd;
        __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(t) * HQ_LOCAL + groupID) * kTpHd;
        __half* f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * HQ_LOCAL + groupID) * kTpHd) : nullptr;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t d = j * 8 + tid4 * 2;
          const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(
              (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
              (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
          *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
          if (f16_row0) *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
        }
      }
      if constexpr (HQ_LOCAL == 16) {
        const int32_t h1 = groupID + 8;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kTpHd;
        __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(t) * HQ_LOCAL + h1) * kTpHd;
        __half* f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * HQ_LOCAL + h1) * kTpHd) : nullptr;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t d = j * 8 + tid4 * 2;
          const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(
              (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
              (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
          *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
          if (f16_row1) *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }
  glimmer_attn::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 6e. Stage-2 Split-K Reduction + Fused Sigmoid Gate + Optional SWA Commit
// -----------------------------------------------------------------------------
template <int32_t HQ_LOCAL>
__global__ __launch_bounds__(128, 8)
void k_tp_attn_reduce_gate(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    int32_t M,
    int32_t n_splits,
    const TpBF16TokenKV* __restrict__ swa_stage_opt,
    TpBF16Block16KV* __restrict__ swa_ring_opt,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (t >= M || h >= HQ_LOCAL) return;

  glimmer_attn::pdl_wait_prior();
  const int64_t base = (static_cast<int64_t>(t) * HQ_LOCAL + h) * n_splits;
  float ma = -1.0e30f;
  for (int32_t s = 0; s < n_splits; ++s) {
    if (part_l[base + s] > 0.0f) ma = fmaxf(ma, part_m[base + s]);
  }
  float la = 0.0f, oa = 0.0f;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ls = part_l[base + s];
    if (ls > 0.0f) {
      const float w = exp2f(part_m[base + s] - ma);
      la += ls * w;
      oa = fmaf(part_o[(base + s) * kTpHd + d], w, oa);
    }
  }
  const float val = (la > 0.0f) ? (oa / la) : 0.0f;
  const float g   = glimmer_attn::fast_sigmoid(
      glimmer_attn::bf16_to_f32(__ldg(gate + static_cast<int64_t>(t) * gate_stride + h * kTpHd + d)));
  const __nv_bfloat16 out_bf = glimmer_attn::f32_to_bf16(val * g);
  const int64_t out_idx = (static_cast<int64_t>(t) * HQ_LOCAL + h) * kTpHd + d;
  attn_out[out_idx] = out_bf;
  if (pre_f16_out != nullptr) pre_f16_out[out_idx] = glimmer_attn::bf16_to_f16_clamped(out_bf);

  if (swa_stage_opt != nullptr && swa_ring_opt != nullptr && h == 0) {
    const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    const int32_t pos  = pos0 + t;
    const int32_t blk  = (pos >> 4) & kTpSwaBlockMask;
    const int32_t tr   = pos & 15;
    swa_ring_opt[blk].k[tr][d] = swa_stage_opt[t].k[d];
    swa_ring_opt[blk].v[tr][d] = swa_stage_opt[t].v[d];
  }
  glimmer_attn::pdl_launch_dependents();
}

__global__ __launch_bounds__(32, 8)
void k_tp_commit_swa_staged_kv(
    const TpBF16TokenKV* __restrict__ stage_kv,
    TpBF16Block16KV* __restrict__ swa_ring,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t n_commit) {
  const int32_t start_t = max(0, n_commit - kTpSwaWindow);
  const int32_t t = start_t + static_cast<int32_t>(blockIdx.x);
  if (t >= n_commit) return;
  const int32_t pos = ((d_pos0 != nullptr) ? *d_pos0 : pos0_host) + t;
  const int32_t blk = (pos >> 4) & kTpSwaBlockMask;
  const int32_t tr  = pos & 15;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..31 (16 K + 16 V uint4s!)
  const int32_t is_v = tid >> 4;
  const int32_t c    = tid & 15;
  const uint4* src = reinterpret_cast<const uint4*>(is_v ? stage_kv[t].v : stage_kv[t].k);
  uint4*       dst = reinterpret_cast<uint4*>(is_v ? swa_ring[blk].v[tr] : swa_ring[blk].k[tr]);
  dst[c] = __ldg(src + c);
}

// -----------------------------------------------------------------------------
// 6f. 1-KV-Head Mixed-Batch / Tree-16 Kernels & Selective Speculative Commit
// -----------------------------------------------------------------------------
template <int32_t HQ_LOCAL, bool IS_GLOBAL, bool GLOBAL_IS_NVFP4>
__global__ __launch_bounds__(64, 8)
void k_tp_mixed_qknorm_rope_kvstore(
    const __nv_bfloat16* __restrict__ qkvg_in,
    int32_t qkvg_stride,
    __nv_bfloat16* __restrict__ q_out,
    TpBF16Block16KV* __restrict__ swa_slot0,
    uint8_t* __restrict__ global_slot0_bytes,
    size_t kv_slot_stride_bytes,
    TpBF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_M_total,
    const int32_t* __restrict__ d_tok_seq,
    const int32_t* __restrict__ d_tok_slot,
    const int32_t* __restrict__ d_tok_pos,
    const int32_t* __restrict__ d_tok_rope_pos,
    const int32_t* __restrict__ d_seq_q_len,
    const int32_t* __restrict__ d_seq_flags,
    float rope_theta,
    float eps) {
  const int32_t by   = static_cast<int32_t>(blockIdx.y);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d0   = tid;
  const int32_t d1   = tid + 64;

  glimmer_attn::pdl_wait_prior();
  const int32_t M_total = __ldg(d_M_total);
  __shared__ float s_w[2];
  __shared__ float s_k[kTpHd];
  __shared__ float s_v[kTpHd];

  for (int32_t tok = static_cast<int32_t>(blockIdx.x);
       tok < M_total;
       tok += static_cast<int32_t>(gridDim.x)) {
    const int32_t kv_pos   = __ldg(d_tok_pos + tok);
    const int32_t rope_pos = __ldg(d_tok_rope_pos + tok);

    if (by < HQ_LOCAL) {
      const __nv_bfloat16* src = qkvg_in + static_cast<int64_t>(tok) * qkvg_stride + by * kTpHd;
      __nv_bfloat16* dst = q_out + (static_cast<int64_t>(tok) * HQ_LOCAL + by) * kTpHd;
      const float x0 = glimmer_attn::bf16_to_f32(__ldg(src + d0));
      const float x1 = glimmer_attn::bf16_to_f32(__ldg(src + d1));
      const float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
      if (lane == 0) s_w[warp] = sq;
      __syncthreads();
      const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kTpHd)) + eps);
      const float q0 = x0 * inv;
      const float q1 = x1 * inv;
      if constexpr (!IS_GLOBAL) {
        float c, s;
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, tid, rope_theta, c, s);
        dst[d0] = glimmer_attn::f32_to_bf16(q0 * c - q1 * s);
        dst[d1] = glimmer_attn::f32_to_bf16(q1 * c + q0 * s);
      } else {
        dst[d0] = glimmer_attn::f32_to_bf16(q0);
        dst[d1] = glimmer_attn::f32_to_bf16(q1);
      }
    } else {
      constexpr int32_t kQDimLoc = HQ_LOCAL * kTpHd;
      const int32_t slot = __ldg(d_tok_slot + tok);
      const __nv_bfloat16* k_src = qkvg_in + static_cast<int64_t>(tok) * qkvg_stride + kQDimLoc;
      const __nv_bfloat16* v_src = k_src + kTpHd;
      const float kx0 = glimmer_attn::bf16_to_f32(__ldg(k_src + d0));
      const float kx1 = glimmer_attn::bf16_to_f32(__ldg(k_src + d1));
      const __nv_bfloat16 vb0 = __ldg(v_src + d0);
      const __nv_bfloat16 vb1 = __ldg(v_src + d1);
      const float ksq = glimmer_attn::warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
      if (lane == 0) s_w[warp] = ksq;
      __syncthreads();
      const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kTpHd)) + eps);
      const float k0 = kx0 * kinv;
      const float k1 = kx1 * kinv;

      if constexpr (!IS_GLOBAL) {
        float c, s;
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, tid, rope_theta, c, s);
        const __nv_bfloat16 kb0 = glimmer_attn::f32_to_bf16(k0 * c - k1 * s);
        const __nv_bfloat16 kb1 = glimmer_attn::f32_to_bf16(k1 * c + k0 * s);
        const int32_t seq_idx = __ldg(d_tok_seq + tok);
        const int32_t ql      = __ldg(d_seq_q_len + seq_idx);
        const int32_t fl      = __ldg(d_seq_flags + seq_idx);
        const bool use_stage  = (swa_stage_opt != nullptr) &&
                                ((ql > 1) || ((fl & glimmer_mixed::kSeqFlagNoSwaCommit) != 0));
        if (use_stage) {
          swa_stage_opt[tok].k[d0] = kb0;
          swa_stage_opt[tok].k[d1] = kb1;
          swa_stage_opt[tok].v[d0] = vb0;
          swa_stage_opt[tok].v[d1] = vb1;
        } else {
          TpBF16Block16KV* slot_ptr = reinterpret_cast<TpBF16Block16KV*>(
              reinterpret_cast<uint8_t*>(swa_slot0) + static_cast<size_t>(slot) * kv_slot_stride_bytes);
          const int32_t blk = (kv_pos >> 4) & kTpSwaBlockMask;
          const int32_t tr  = kv_pos & 15;
          slot_ptr[blk].k[tr][d0] = kb0;
          slot_ptr[blk].k[tr][d1] = kb1;
          slot_ptr[blk].v[tr][d0] = vb0;
          slot_ptr[blk].v[tr][d1] = vb1;
        }
      } else if constexpr (!GLOBAL_IS_NVFP4) {
        TpBF16Block16KV* slot_ptr = reinterpret_cast<TpBF16Block16KV*>(
            global_slot0_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
        const int32_t blk = kv_pos >> 4;
        const int32_t tr  = kv_pos & 15;
        slot_ptr[blk].k[tr][d0] = glimmer_attn::f32_to_bf16(k0);
        slot_ptr[blk].k[tr][d1] = glimmer_attn::f32_to_bf16(k1);
        slot_ptr[blk].v[tr][d0] = vb0;
        slot_ptr[blk].v[tr][d1] = vb1;
      } else {
        s_k[d0] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k0));
        s_k[d1] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k1));
        s_v[d0] = glimmer_attn::bf16_to_f32(vb0);
        s_v[d1] = glimmer_attn::bf16_to_f32(vb1);
        __syncthreads();
        if (tid < 16) {
          const bool is_v = (tid >= 8);
          const int32_t b16 = tid & 7;
          const float* src_blk = (is_v ? s_v : s_k) + b16 * 16;
          float vals[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) vals[i] = src_blk[i];
          uint2 q_blk;
          uint8_t sc_blk;
          glimmer_attn::quant_block16_nvfp4<false>(vals, 1.0f, q_blk, sc_blk);

          TpNVFP4Block16KV* slot_ptr = reinterpret_cast<TpNVFP4Block16KV*>(
              global_slot0_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
          const int32_t blk = kv_pos >> 4;
          const int32_t tr  = kv_pos & 15;
          if (!is_v) {
            reinterpret_cast<uint2*>(slot_ptr[blk].k_q[tr])[b16] = q_blk;
            slot_ptr[blk].k_sc[tr][b16] = sc_blk;
          } else {
            reinterpret_cast<uint2*>(slot_ptr[blk].v_q[tr])[b16] = q_blk;
            slot_ptr[blk].v_sc[tr][b16] = sc_blk;
          }
        }
      }
    }
    if (tok + static_cast<int32_t>(gridDim.x) < M_total) __syncthreads();
  }
  glimmer_attn::pdl_launch_dependents();
}

template <int32_t HQ_LOCAL, bool IS_SWA, bool IS_NVFP4>
__global__ __launch_bounds__(256, 2)
void k_tp_mixed_attn_tc(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_slot0,
    size_t kv_slot_stride_bytes,
    const TpBF16TokenKV* __restrict__ swa_stage,
    const glimmer_mixed::GlimmerMixedAttnTile* __restrict__ d_tiles,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_tok_part_base,
    const int32_t* __restrict__ d_seq_slot_id,
    const int32_t* __restrict__ d_seq_pos0,
    const int32_t* __restrict__ d_seq_q_offset,
    const int32_t* __restrict__ d_seq_q_len,
    const int32_t* __restrict__ d_seq_flags,
    const uint64_t* __restrict__ d_seq_tree_mask,
    const int32_t* __restrict__ d_tok_rope_pos,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    float attn_scale) {
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  glimmer_attn::pdl_wait_prior();
  const int32_t n_tiles = __ldg(d_num_tiles);
  if (static_cast<int32_t>(blockIdx.x) >= n_tiles) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kTpHd + 8;
  static constexpr int32_t kQRows  = (HQ_LOCAL == 16) ? 16 : 8;
  __shared__ uint16_t s_Q[glimmer_mixed::kQBlockWarps][kQRows][kStride];
  __shared__ uint16_t s_K[16][kStride];
  __shared__ uint16_t s_V[16][kStride];
  __shared__ int32_t  s_meta[8];
  __shared__ uint64_t s_tree_mask[glimmer_mixed::kQBlockWarps];

  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;

  for (int32_t tile_id = static_cast<int32_t>(blockIdx.x);
       tile_id < n_tiles;
       tile_id += static_cast<int32_t>(gridDim.x)) {
    if (tid == 0) {
      const glimmer_mixed::GlimmerMixedAttnTile tile = d_tiles[tile_id];
      const int32_t seq_idx = static_cast<int32_t>(tile.seq_idx);
      s_meta[0] = seq_idx;
      s_meta[1] = static_cast<int32_t>(tile.split_idx);
      s_meta[2] = static_cast<int32_t>(tile.n_splits);
      s_meta[3] = static_cast<int32_t>(tile.q_local_start);
      s_meta[4] = tile.c_beg;
      s_meta[5] = tile.c_end;
      s_meta[6] = __ldg(d_seq_q_offset + seq_idx);
      s_meta[7] = __ldg(d_seq_q_len + seq_idx);
    }
    __syncthreads();

    const int32_t seq_idx  = s_meta[0];
    const int32_t q_ls     = s_meta[3];
    const int32_t c_beg    = s_meta[4];
    const int32_t c_end    = s_meta[5];
    const int32_t q_offset = s_meta[6];
    const int32_t q_len    = s_meta[7];

    const int32_t local_idx = q_ls + warp;
    const bool    active    = (local_idx < q_len);
    const int32_t tok       = q_offset + local_idx;

    if (c_beg >= c_end) {
      const int32_t n_splits = s_meta[2];
      if (n_splits > 1 && active && tid4 == 0) {
        const int32_t sp    = s_meta[1];
        const int32_t pbase = __ldg(d_tok_part_base + tok);
        if (groupID < HQ_LOCAL) {
          const int64_t idx0 = static_cast<int64_t>(pbase + sp) * HQ_LOCAL + groupID;
          part_m[idx0] = -1.0e30f; part_l[idx0] = 0.0f;
        }
        if constexpr (HQ_LOCAL == 16) {
          const int64_t idx1 = static_cast<int64_t>(pbase + sp) * HQ_LOCAL + groupID + 8;
          part_m[idx1] = -1.0e30f; part_l[idx1] = 0.0f;
        }
      }
      if (tile_id + static_cast<int32_t>(gridDim.x) < n_tiles) __syncthreads();
      continue;
    }

    if (active) {
      const __nv_bfloat16* q_tok = q + static_cast<int64_t>(tok) * HQ_LOCAL * kTpHd;
      constexpr int32_t kIters = (kQRows * 16) / 32;
#pragma unroll
      for (int32_t iter = 0; iter < kIters; ++iter) {
        const int32_t idx8 = lane + iter * 32;
        const int32_t g = idx8 >> 4;
        const int32_t c = idx8 & 15;
        if (g < HQ_LOCAL) {
          const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kTpHd + c * 8));
          if constexpr (IS_NVFP4) {
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2 qh[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
            *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
          } else {
            *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = qv;
          }
        } else {
          *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();

    const int32_t slot     = __ldg(d_seq_slot_id + seq_idx);
    const int32_t seq_pos0 = __ldg(d_seq_pos0 + seq_idx);
    const int32_t flags    = __ldg(d_seq_flags + seq_idx);
    const bool has_tree_mask = (flags & glimmer_mixed::kSeqFlagHasTreeMask) != 0;
    const bool use_swa_stage =
        IS_SWA && (swa_stage != nullptr) &&
        ((q_len > 1) || ((flags & glimmer_mixed::kSeqFlagNoSwaCommit) != 0));

    if (lane == 0) {
      s_tree_mask[warp] =
          (active && has_tree_mask)
              ? __ldg(d_seq_tree_mask + seq_idx * glimmer_mixed::kMaxTreeLen + local_idx)
              : ~0ULL;
    }
    __syncwarp();
    const int32_t q_rope_pos = active ? __ldg(d_tok_rope_pos + tok) : seq_pos0;
    const int32_t k_lo_w = IS_SWA ? max(0, q_rope_pos - (kTpSwaWindow - 1)) : 0;
    const int32_t k_hi_w = has_tree_mask ? (seq_pos0 + q_len) : (seq_pos0 + local_idx + 1);

    const uint8_t* slot_kv_bytes =
        reinterpret_cast<const uint8_t*>(kv_slot0) + static_cast<size_t>(slot) * kv_slot_stride_bytes;

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    const int32_t is_v   = tid >> 7;
    const int32_t loc_t  = tid & 127;
    const int32_t r_load = loc_t >> 3;
    const int32_t blk    = loc_t & 7;
    uint4* const  dst4   = reinterpret_cast<uint4*>((is_v ? s_V[r_load] : s_K[r_load]) + blk * 16);

    for (int32_t k0 = c_beg; k0 < c_end; k0 += 16) {
      const int32_t kp = k0 + r_load;
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const TpNVFP4Block16KV& ht = reinterpret_cast<const TpNVFP4Block16KV*>(slot_kv_bytes)[k0 >> 4];
          const uint2 q64 = __ldg(reinterpret_cast<const uint2*>(is_v ? ht.v_q[r_load] : ht.k_q[r_load]) + blk);
          const uint8_t sc8 = __ldg((is_v ? ht.v_sc[r_load] : ht.k_sc[r_load]) + blk);
          __half2 dh[8];
          glimmer_attn::dequant_block16_nvfp4_to_half2(q64, glimmer_attn::ue4m3_broadcast_half2(sc8), dh);
          dst4[0] = *reinterpret_cast<const uint4*>(&dh[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&dh[4]);
        } else if (IS_SWA && use_swa_stage && kp >= seq_pos0) {
          const TpBF16TokenKV* st = swa_stage + (q_offset + (kp - seq_pos0));
          const uint4* src4 = reinterpret_cast<const uint4*>((is_v ? st->v : st->k) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & kTpSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const TpBF16Block16KV& ht = reinterpret_cast<const TpBF16Block16KV*>(slot_kv_bytes)[b_idx];
          const uint4* src4 = reinterpret_cast<const uint4*>((is_v ? ht.v[tr] : ht.k[tr]) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        }
      } else {
        dst4[0] = make_uint4(0u, 0u, 0u, 0u);
        dst4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      const int32_t tile_hi = min(k0 + 16, c_end);
      const bool warp_has_valid = active && (max(k0, k_lo_w) < min(tile_hi, k_hi_w));
      if (warp_has_valid) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
        for (int32_t k_off = 0; k_off < kTpHd; k_off += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID][k_off + tid4 * 2]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID][k_off + 8 + tid4 * 2]);
          uint32_t a1 = 0u, a3 = 0u;
          if constexpr (HQ_LOCAL == 16) {
            a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + tid4 * 2]);
            a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + 8 + tid4 * 2]);
          }
          const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + tid4 * 2]);
          const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

          const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + tid4 * 2]);
          const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
        }

        const int32_t k_lim = min(tile_hi, k_hi_w);
        const int32_t kp0 = k0 + tid4 * 2;
        const int32_t kp1 = kp0 + 1;
        const int32_t kp4 = kp0 + 8;
        const int32_t kp5 = kp0 + 9;
        const uint64_t tm_w = (has_tree_mask && tile_hi > seq_pos0) ? s_tree_mask[warp] : ~0ULL;

        const bool v0 = glimmer_mixed::kv_pos_valid(kp0, seq_pos0, k_lo_w, k_lim, has_tree_mask, tm_w);
        const bool v1 = glimmer_mixed::kv_pos_valid(kp1, seq_pos0, k_lo_w, k_lim, has_tree_mask, tm_w);
        const bool v4 = glimmer_mixed::kv_pos_valid(kp4, seq_pos0, k_lo_w, k_lim, has_tree_mask, tm_w);
        const bool v5 = glimmer_mixed::kv_pos_valid(kp5, seq_pos0, k_lo_w, k_lim, has_tree_mask, tm_w);

        s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
        s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
        s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
        s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;

        float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
        const float m0_new = fmaxf(m0, mt0);
        const float al0    = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
        const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f;
        const float p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
        const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f;
        const float p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;
        float lt0 = (p0 + p1) + (p4 + p5);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
        l0 = l0 * al0 + lt0;
        m0 = m0_new;

        uint32_t pa1 = 0u, pa3 = 0u;
        if constexpr (HQ_LOCAL == 16) {
          s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
          s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
          s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
          s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;
          float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
          mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
          mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
          const float m1_new = fmaxf(m1, mt1);
          const float al1    = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
          const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f;
          const float p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
          const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f;
          const float p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;
          float lt1 = (p2 + p3) + (p6 + p7);
          lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
          lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
          l1 = l1 * al1 + lt1;
          m1 = m1_new;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            o[j][0] *= al0; o[j][1] *= al0;
            o[j][2] *= al1; o[j][3] *= al1;
          }
          pa1 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p2, p3);
          pa3 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p6, p7);
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            o[j][0] *= al0; o[j][1] *= al0;
          }
        }
        const uint32_t pa0 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p0, p1);
        const uint32_t pa2 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p4, p5);
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          uint32_t bv0, bv1;
          glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[lane & 15][j * 8]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
        }
      }
      __syncthreads();
    }

    if (active) {
      const int32_t n_splits = s_meta[2];
      if (n_splits > 1) {
        const int32_t sp    = s_meta[1];
        const int32_t pbase = __ldg(d_tok_part_base + tok);
        if (groupID < HQ_LOCAL) {
          const int64_t idx0 = static_cast<int64_t>(pbase + sp) * HQ_LOCAL + groupID;
          if (tid4 == 0) { part_m[idx0] = m0; part_l[idx0] = l0; }
          float* dst0 = part_o + idx0 * kTpHd;
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(dst0 + j * 8 + tid4 * 2) = make_float2(o[j][0], o[j][1]);
          }
        }
        if constexpr (HQ_LOCAL == 16) {
          const int64_t idx1 = static_cast<int64_t>(pbase + sp) * HQ_LOCAL + groupID + 8;
          if (tid4 == 0) { part_m[idx1] = m1; part_l[idx1] = l1; }
          float* dst1 = part_o + idx1 * kTpHd;
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(dst1 + j * 8 + tid4 * 2) = make_float2(o[j][2], o[j][3]);
          }
        }
      } else {
        if (groupID < HQ_LOCAL) {
          const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
          const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(tok) * gate_stride + groupID * kTpHd;
          __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(tok) * HQ_LOCAL + groupID) * kTpHd;
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) {
            const int32_t d = j * 8 + tid4 * 2;
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
            *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = __floats2bfloat162_rn(
                (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
                (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
          }
        }
        if constexpr (HQ_LOCAL == 16) {
          const int32_t h1 = groupID + 8;
          const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
          const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(tok) * gate_stride + h1 * kTpHd;
          __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(tok) * HQ_LOCAL + h1) * kTpHd;
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) {
            const int32_t d = j * 8 + tid4 * 2;
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
            *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = __floats2bfloat162_rn(
                (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
                (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
          }
        }
      }
    }
    if (tile_id + static_cast<int32_t>(gridDim.x) < n_tiles) __syncthreads();
  }
  glimmer_attn::pdl_launch_dependents();
}

template <int32_t HQ_LOCAL>
__global__ __launch_bounds__(128, 8)
void k_tp_mixed_attn_reduce_gate(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ d_num_split_tokens,
    const int32_t* __restrict__ d_split_tok_map,
    const int32_t* __restrict__ d_split_tok_nsplits,
    const int32_t* __restrict__ d_split_tok_part_base) {
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  glimmer_attn::pdl_wait_prior();
  if (h >= HQ_LOCAL) { glimmer_attn::pdl_launch_dependents(); return; }

  const int32_t n_spt = __ldg(d_num_split_tokens);
  for (int32_t r = static_cast<int32_t>(blockIdx.x); r < n_spt; r += static_cast<int32_t>(gridDim.x)) {
    const int32_t tok   = __ldg(d_split_tok_map + r);
    const int32_t n_sp  = __ldg(d_split_tok_nsplits + r);
    const int32_t pbase = __ldg(d_split_tok_part_base + r);
    float ma = -1.0e30f;
    for (int32_t s = 0; s < n_sp; ++s) {
      const int64_t slot = static_cast<int64_t>(pbase + s) * HQ_LOCAL + h;
      if (part_l[slot] > 0.0f) ma = fmaxf(ma, part_m[slot]);
    }
    float la = 0.0f, oa = 0.0f;
    for (int32_t s = 0; s < n_sp; ++s) {
      const int64_t slot = static_cast<int64_t>(pbase + s) * HQ_LOCAL + h;
      const float ls = part_l[slot];
      if (ls > 0.0f) {
        const float w = exp2f(part_m[slot] - ma);
        la += ls * w;
        oa = fmaf(part_o[slot * kTpHd + d], w, oa);
      }
    }
    const float val = (la > 0.0f) ? (oa / la) : 0.0f;
    const float g   = glimmer_attn::fast_sigmoid(
        glimmer_attn::bf16_to_f32(__ldg(gate + static_cast<int64_t>(tok) * gate_stride + h * kTpHd + d)));
    attn_out[(static_cast<int64_t>(tok) * HQ_LOCAL + h) * kTpHd + d] = glimmer_attn::f32_to_bf16(val * g);
  }
  glimmer_attn::pdl_launch_dependents();
}

// Single-launch selective 1-KV-head SWA commit across all 39 SWA layers
__global__ __launch_bounds__(32, 8)
void k_tp_commit_all_swa_staged(
    const TpBF16TokenKV* __restrict__ d_spec_stage,
    int32_t swa_stage_stride,
    uint8_t* __restrict__ swa_slot_base,
    size_t swa_layer_bytes,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    const int32_t* __restrict__ d_n_commit,
    int32_t n_commit_host,
    const int32_t* __restrict__ d_tree_indices) {
  const int32_t t      = static_cast<int32_t>(blockIdx.x);
  const int32_t s_idx  = static_cast<int32_t>(blockIdx.y);
  const int32_t n_comm = (d_n_commit != nullptr) ? *d_n_commit : n_commit_host;
  if (t >= n_comm) return;
  const int32_t src_t = (d_tree_indices != nullptr) ? d_tree_indices[t] : t;
  if (src_t < 0 || src_t >= swa_stage_stride) return;

  const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t pos  = pos0 + t;
  const int32_t blk  = (pos >> 4) & kTpSwaBlockMask;
  const int32_t tr   = pos & 15;
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..31
  const int32_t is_v = tid >> 4;
  const int32_t c    = tid & 15;

  const TpBF16TokenKV& st = d_spec_stage[static_cast<size_t>(s_idx) * swa_stage_stride + src_t];
  TpBF16Block16KV* ring = reinterpret_cast<TpBF16Block16KV*>(
      swa_slot_base + static_cast<size_t>(s_idx) * swa_layer_bytes);
  const uint4* src = reinterpret_cast<const uint4*>(is_v ? st.v : st.k);
  uint4*       dst = reinterpret_cast<uint4*>(is_v ? ring[blk].v[tr] : ring[blk].k[tr]);
  dst[c] = __ldg(src + c);
}

// Single-launch batched 1-KV-head SWA commit across all B slots and 39 SWA layers
__global__ __launch_bounds__(32, 8)
void k_tp_commit_all_swa_staged_batch(
    const TpBF16TokenKV* __restrict__ d_spec_stage,
    int32_t swa_stage_stride,
    uint8_t* __restrict__ swa_base_all,
    size_t swa_slot_stride,
    size_t swa_layer_bytes,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0_batch,
    const int32_t* __restrict__ d_n_commit,
    int32_t block_stride) {
  const int32_t t     = static_cast<int32_t>(blockIdx.x);
  const int32_t s_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t b     = static_cast<int32_t>(blockIdx.z);
  if (d_n_commit == nullptr || d_slot_ids == nullptr || d_pos0_batch == nullptr) return;
  if (t >= d_n_commit[b]) return;
  const int32_t sid   = d_slot_ids[b];
  const int32_t pos   = d_pos0_batch[b] + t;
  const int32_t blk   = (pos >> 4) & kTpSwaBlockMask;
  const int32_t tr    = pos & 15;
  const int32_t src_t = b * block_stride + t;
  if (src_t >= swa_stage_stride) return;

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t is_v = tid >> 4;
  const int32_t c    = tid & 15;
  const TpBF16TokenKV& st = d_spec_stage[static_cast<size_t>(s_idx) * swa_stage_stride + src_t];
  TpBF16Block16KV* ring = reinterpret_cast<TpBF16Block16KV*>(
      swa_base_all + static_cast<size_t>(sid) * swa_slot_stride +
      static_cast<size_t>(s_idx) * swa_layer_bytes);
  const uint4* src = reinterpret_cast<const uint4*>(is_v ? st.v : st.k);
  uint4*       dst = reinterpret_cast<uint4*>(is_v ? ring[blk].v[tr] : ring[blk].k[tr]);
  dst[c] = __ldg(src + c);
}

// Single-launch SMEM-safe compaction of accepted M<=64 OmniTrie/Tree path across 13 Global NoPE layers (1 KV head)
//   - NVFP4: 64 * (64 + 8) * 2 = 9,216 B SMEM (9 KiB <= 48 KiB), 0B spills!
//   - BF16 : 64 * 32 * 16 = 32,768 B SMEM (32 KiB <= 48 KiB), 0B spills, arbitrary-permutation safe!
template <bool GLOBAL_IS_NVFP4>
__global__ __launch_bounds__(128)
void k_tp_compact_global_tree64(
    uint8_t*       __restrict__ global_slot_base,
    size_t                      global_layer_bytes,
    const int32_t* __restrict__ d_prev_pos0,
    const int32_t* __restrict__ d_n_commit,
    const int32_t* __restrict__ d_tree_indices) {
  const int32_t g_idx  = static_cast<int32_t>(blockIdx.x);
  const int32_t tid    = static_cast<int32_t>(threadIdx.x);
  if (d_n_commit == nullptr || d_prev_pos0 == nullptr || d_tree_indices == nullptr) return;
  const int32_t n_comm = *d_n_commit;
  if (n_comm <= 1 || n_comm > kTpMaxTreeNodes) return;
  const int32_t pos0   = *d_prev_pos0;
  uint8_t* layer_ptr   = global_slot_base + static_cast<size_t>(g_idx) * global_layer_bytes;

  if constexpr (GLOBAL_IS_NVFP4) {
    __shared__ uint8_t s_kq[kTpMaxTreeNodes][64];
    __shared__ uint8_t s_ks[kTpMaxTreeNodes][8];
    __shared__ uint8_t s_vq[kTpMaxTreeNodes][64];
    __shared__ uint8_t s_vs[kTpMaxTreeNodes][8];
    auto* g_blk = reinterpret_cast<TpNVFP4Block16KV*>(layer_ptr);
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t spos = pos0 + d_tree_indices[t];
      const auto& blk = g_blk[spos >> 4];
      const int32_t tr = spos & 15;
      if (tid < 64) {
        s_kq[t][tid] = blk.k_q[tr][tid];
        s_vq[t][tid] = blk.v_q[tr][tid];
      } else if (tid < 72) {
        const int32_t b = tid - 64;
        s_ks[t][b] = blk.k_sc[tr][b];
        s_vs[t][b] = blk.v_sc[tr][b];
      }
    }
    __syncthreads();
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t dpos = pos0 + t;
      auto& blk = g_blk[dpos >> 4];
      const int32_t tr = dpos & 15;
      if (tid < 64) {
        blk.k_q[tr][tid] = s_kq[t][tid];
        blk.v_q[tr][tid] = s_vq[t][tid];
      } else if (tid < 72) {
        const int32_t b = tid - 64;
        blk.k_sc[tr][b] = s_ks[t][b];
        blk.v_sc[tr][b] = s_vs[t][b];
      }
    }
  } else {
    __shared__ uint4 s_kv[kTpMaxTreeNodes][32];
    auto* g_blk = reinterpret_cast<TpBF16Block16KV*>(layer_ptr);
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t spos = pos0 + d_tree_indices[t];
      const auto& blk = g_blk[spos >> 4];
      const int32_t tr = spos & 15;
      if (tid < 32) {
        const int32_t is_v = tid >> 4;
        const int32_t c    = tid & 15;
        const uint4* src = reinterpret_cast<const uint4*>(is_v ? blk.v[tr] : blk.k[tr]);
        s_kv[t][tid] = __ldg(src + c);
      }
    }
    __syncthreads();
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t dpos = pos0 + t;
      auto& blk = g_blk[dpos >> 4];
      const int32_t tr = dpos & 15;
      if (tid < 32) {
        const int32_t is_v = tid >> 4;
        const int32_t c    = tid & 15;
        uint4* dst = reinterpret_cast<uint4*>(is_v ? blk.v[tr] : blk.k[tr]);
        dst[c] = s_kv[t][tid];
      }
    }
  }
}

__global__ __launch_bounds__(64)
void k_tp_fill_tree64_plan(
    glimmer_mixed::GlimmerMixedBatchPlan* __restrict__ d_plan,
    int32_t slot_id,
    const int32_t* __restrict__ d_pos0,
    const uint64_t* __restrict__ d_tree_mask,
    const int32_t* __restrict__ d_tree_depth,
    int32_t q_len,
    int32_t force_splits) {
  if (d_plan == nullptr || d_pos0 == nullptr) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t n_q = (q_len < 1) ? 1 : ((q_len > glimmer_mixed::kMaxTreeLen) ? glimmer_mixed::kMaxTreeLen : q_len);
  if (tid == 0) {
    d_plan->num_seqs       = 1;
    d_plan->force_n_splits = force_splits;
    d_plan->reserved0      = 0;
    d_plan->reserved1      = 0;
    auto& seq = d_plan->seqs[0];
    seq.slot_id   = slot_id;
    seq.seq_pos0  = *d_pos0;
    seq.q_len     = n_q;
    seq.flags     = glimmer_mixed::kSeqFlagHasTreeMask |
                    glimmer_mixed::kSeqFlagHasTreeDepth |
                    glimmer_mixed::kSeqFlagNoSwaCommit;
    seq.tap_start = 0;
    seq.tap_count = n_q;
  }
  if (tid < glimmer_mixed::kMaxTreeLen) {
    d_plan->seqs[0].tree_mask[tid]  = (tid < n_q && d_tree_mask != nullptr) ? d_tree_mask[tid] : 0ULL;
    d_plan->seqs[0].tree_depth[tid] = (tid < n_q && d_tree_depth != nullptr)
                                          ? static_cast<int8_t>(d_tree_depth[tid])
                                          : static_cast<int8_t>(0);
  }
}

__global__ __launch_bounds__(256)
void k_tp_capture_tap_bf16_to_f32(
    const __nv_bfloat16* __restrict__ d_h,
    float*               __restrict__ d_taps,
    int32_t M,
    int32_t H,
    int32_t tap_idx,
    int32_t n_taps,
    int32_t tap_skip = 0,
    int32_t df2_taps_cap = 0) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || d >= H) return;
  if (tap_skip < 0 || m < tap_skip) return;
  const int32_t dst_m = m - tap_skip;
  if (df2_taps_cap > 0 && dst_m >= df2_taps_cap) return;
  const float v = __bfloat162float(__ldg(d_h + static_cast<int64_t>(m) * H + d));
  d_taps[(static_cast<int64_t>(dst_m) * n_taps + tap_idx) * H + d] = v;
}

// Templated dispatch wrappers for 1-KV-head TP attention (HQ_LOCAL = 16, 8, 4)
template <int32_t HQ_LOCAL>
static inline void launch_tp_qknorm_rope_kvstore_t(
    const __nv_bfloat16* qkvg_in, __nv_bfloat16* q_out,
    GlimmerTpHybridKVCache& kv, int32_t layer_id, int32_t slot_id,
    const int32_t* d_slot_ids, const int32_t* d_pos0, int32_t pos0_host,
    int32_t M, TpBF16TokenKV* swa_stage_opt, cudaStream_t s) {
  constexpr int32_t kQkvgStride = HQ_LOCAL * kTpHd * 2 + 2 * kTpHd;
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(HQ_LOCAL + 1));
  const dim3 block(64);
  const bool batched = (d_slot_ids != nullptr);
  if (!glimmer_attn::is_global_layer(layer_id)) {
    TpBF16Block16KV* swa_ptr = kv.swa_layer_ptr(batched ? 0 : slot_id, layer_id);
    TpBF16TokenKV* eff_stage = (!batched && M > 1) ? swa_stage_opt : nullptr;
    glimmer_attn::launch_kernel_pdl(
        k_tp_qknorm_rope_kvstore<HQ_LOCAL, false, false>, grid, block, 0, s,
        qkvg_in, kQkvgStride, q_out, swa_ptr, static_cast<uint8_t*>(nullptr),
        batched ? kv.swa_slot_stride_bytes() : size_t(0),
        eff_stage, d_slot_ids, d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  } else if (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT) {
    uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(batched ? 0 : slot_id, layer_id));
    glimmer_attn::launch_kernel_pdl(
        k_tp_qknorm_rope_kvstore<HQ_LOCAL, true, true>, grid, block, 0, s,
        qkvg_in, kQkvgStride, q_out, static_cast<TpBF16Block16KV*>(nullptr), g_ptr,
        batched ? kv.global_slot_stride_bytes() : size_t(0),
        static_cast<TpBF16TokenKV*>(nullptr), d_slot_ids, d_pos0, pos0_host, M,
        glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  } else {
    uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(batched ? 0 : slot_id, layer_id));
    glimmer_attn::launch_kernel_pdl(
        k_tp_qknorm_rope_kvstore<HQ_LOCAL, true, false>, grid, block, 0, s,
        qkvg_in, kQkvgStride, q_out, static_cast<TpBF16Block16KV*>(nullptr), g_ptr,
        batched ? kv.global_slot_stride_bytes() : size_t(0),
        static_cast<TpBF16TokenKV*>(nullptr), d_slot_ids, d_pos0, pos0_host, M,
        glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  }
}

template <int32_t HQ_LOCAL>
static inline void launch_tp_attention_gated_t(
    const __nv_bfloat16* q, const __nv_bfloat16* gate, int32_t gate_stride,
    __nv_bfloat16* attn_out, GlimmerTpHybridKVCache& kv, GlimmerTpAttnWorkspace& ws,
    int32_t layer_id, int32_t slot_id, const int32_t* d_pos0, int32_t pos0_host,
    int32_t M, const TpBF16TokenKV* swa_stage_opt, bool commit_swa_after,
    float attn_scale, int32_t n_splits_override, cudaStream_t s, __half* pre_f16_out) {
  if (M <= 0) return;
  const bool is_glob  = glimmer_attn::is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);
  const void* kv_ptr  = !is_glob
                            ? static_cast<const void*>(kv.swa_layer_ptr(slot_id, layer_id))
                            : (is_nvfp4 ? static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, layer_id))
                                        : static_cast<const void*>(kv.global_bf16_ptr(slot_id, layer_id)));
  TpBF16Block16KV* swa_ring = !is_glob ? kv.swa_layer_ptr(slot_id, layer_id) : nullptr;
  const int32_t ctx_hint = (pos0_host > 0) ? (pos0_host + M) : (is_glob ? 4096 : kTpSwaWindow);

  if (M == 1) {
    // Use exact same split count as TP=1 -> 100% bit-identical softmax reduction order!
    const int32_t ns = glimmer_attn::choose_n_splits(1, ctx_hint, !is_glob, n_splits_override);
    const dim3 grid(static_cast<unsigned>(ns), 1u, 1u);
    if (!is_glob) {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_decode_tc_splitk<HQ_LOCAL, true, false>, grid, dim3(128), 0, s,
          q, kv_ptr, size_t(0), static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, 1, ns, attn_scale);
    } else if (is_nvfp4) {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_decode_tc_splitk<HQ_LOCAL, false, true>, grid, dim3(128), 0, s,
          q, kv_ptr, size_t(0), static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, 1, ns, attn_scale);
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_decode_tc_splitk<HQ_LOCAL, false, false>, grid, dim3(128), 0, s,
          q, kv_ptr, size_t(0), static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, 1, ns, attn_scale);
    }
    glimmer_attn::launch_kernel_pdl(
        k_tp_attn_reduce_gate<HQ_LOCAL>, dim3(1u, static_cast<unsigned>(HQ_LOCAL)), dim3(kTpHd), 0, s,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out, 1, ns,
        static_cast<const TpBF16TokenKV*>(nullptr), static_cast<TpBF16Block16KV*>(nullptr),
        d_pos0, pos0_host, pre_f16_out);
  } else if (M <= 64 && M <= ws.max_M_splitk) {
    const int32_t split_cap = (M <= 16) ? glimmer_attn::kMaxSplits : ((M <= 32) ? 8 : 4);
    const int32_t raw_ns    = glimmer_attn::choose_n_splits(M, ctx_hint, !is_glob, n_splits_override);
    const int32_t ns        = std::max<int32_t>(1, std::min<int32_t>(raw_ns, split_cap));
    const dim3 grid(static_cast<unsigned>(ns), 1u, static_cast<unsigned>((M + 3) / 4));
    if (!is_glob) {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_tc_gqa<HQ_LOCAL, true, false, true, 4>, grid, dim3(128), 0, s,
          q, gate, gate_stride, attn_out, kv_ptr, swa_stage_opt, d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale, static_cast<__half*>(nullptr));
    } else if (is_nvfp4) {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_tc_gqa<HQ_LOCAL, false, true, true, 4>, grid, dim3(128), 0, s,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const TpBF16TokenKV*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale, static_cast<__half*>(nullptr));
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_tc_gqa<HQ_LOCAL, false, false, true, 4>, grid, dim3(128), 0, s,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const TpBF16TokenKV*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale, static_cast<__half*>(nullptr));
    }
    glimmer_attn::launch_kernel_pdl(
        k_tp_attn_reduce_gate<HQ_LOCAL>, dim3(static_cast<unsigned>(M), static_cast<unsigned>(HQ_LOCAL)), dim3(kTpHd), 0, s,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out, M, ns,
        (commit_swa_after && !is_glob) ? swa_stage_opt : static_cast<const TpBF16TokenKV*>(nullptr),
        (commit_swa_after && !is_glob) ? swa_ring : static_cast<TpBF16Block16KV*>(nullptr),
        d_pos0, pos0_host, pre_f16_out);
  } else {
    const dim3 grid(static_cast<unsigned>((M + 7) / 8), 1u, 1u);
    if (!is_glob) {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_tc_gqa<HQ_LOCAL, true, false, false, 8>, grid, dim3(256), 0, s,
          q, gate, gate_stride, attn_out, kv_ptr, swa_stage_opt, d_pos0, pos0_host,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          M, 1, attn_scale, pre_f16_out);
      if (commit_swa_after && swa_stage_opt != nullptr) {
        const int32_t gx = std::min<int32_t>(std::max<int32_t>(1, M), kTpSwaWindow);
        k_tp_commit_swa_staged_kv<<<static_cast<unsigned>(gx), 32u, 0, s>>>(
            swa_stage_opt, swa_ring, d_pos0, pos0_host, M);
      }
    } else if (is_nvfp4) {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_tc_gqa<HQ_LOCAL, false, true, false, 8>, grid, dim3(256), 0, s,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const TpBF16TokenKV*>(nullptr), d_pos0, pos0_host,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          M, 1, attn_scale, pre_f16_out);
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_tp_attn_tc_gqa<HQ_LOCAL, false, false, false, 8>, grid, dim3(256), 0, s,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const TpBF16TokenKV*>(nullptr), d_pos0, pos0_host,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          M, 1, attn_scale, pre_f16_out);
    }
  }
}

template <int32_t HQ_LOCAL>
static inline void launch_tp_attention_decode_batched_t(
    const __nv_bfloat16* q, const __nv_bfloat16* gate, int32_t gate_stride,
    __nv_bfloat16* attn_out, GlimmerTpHybridKVCache& kv, GlimmerTpAttnWorkspace& ws,
    int32_t layer_id, const int32_t* d_slot_ids, const int32_t* d_pos_ids,
    int32_t B, float attn_scale, int32_t n_splits, cudaStream_t s, __half* pre_f16_out) {
  if (B <= 0) return;
  const int32_t ns    = std::min<int32_t>(std::max<int32_t>(1, n_splits), glimmer_attn::kMaxSplits);
  const bool is_glob  = glimmer_attn::is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);
  const dim3 grid(static_cast<unsigned>(ns), 1u, static_cast<unsigned>(B));
  if (!is_glob) {
    glimmer_attn::launch_kernel_pdl(
        k_tp_attn_decode_tc_splitk<HQ_LOCAL, true, false>, grid, dim3(128), 0, s,
        q, static_cast<const void*>(kv.swa_layer_ptr(0, layer_id)), kv.swa_slot_stride_bytes(),
        d_slot_ids, d_pos_ids, 0, ws.d_part_m, ws.d_part_l, ws.d_part_o, B, ns, attn_scale);
  } else if (is_nvfp4) {
    glimmer_attn::launch_kernel_pdl(
        k_tp_attn_decode_tc_splitk<HQ_LOCAL, false, true>, grid, dim3(128), 0, s,
        q, static_cast<const void*>(kv.global_nvfp4_ptr(0, layer_id)), kv.global_slot_stride_bytes(),
        d_slot_ids, d_pos_ids, 0, ws.d_part_m, ws.d_part_l, ws.d_part_o, B, ns, attn_scale);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_tp_attn_decode_tc_splitk<HQ_LOCAL, false, false>, grid, dim3(128), 0, s,
        q, static_cast<const void*>(kv.global_bf16_ptr(0, layer_id)), kv.global_slot_stride_bytes(),
        d_slot_ids, d_pos_ids, 0, ws.d_part_m, ws.d_part_l, ws.d_part_o, B, ns, attn_scale);
  }
  glimmer_attn::launch_kernel_pdl(
      k_tp_attn_reduce_gate<HQ_LOCAL>, dim3(static_cast<unsigned>(B), static_cast<unsigned>(HQ_LOCAL)), dim3(kTpHd), 0, s,
      ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out, B, ns,
      static_cast<const TpBF16TokenKV*>(nullptr), static_cast<TpBF16Block16KV*>(nullptr),
      static_cast<const int32_t*>(nullptr), 0, pre_f16_out);
}

template <int32_t HQ_LOCAL>
static inline void launch_tp_mixed_attention_t(
    const __nv_bfloat16* qkvg, __nv_bfloat16* q_rot, __nv_bfloat16* attn_out,
    GlimmerTpHybridKVCache& kv, GlimmerTpMixedAttnWorkspace& ws,
    int32_t layer_id, const glimmer_mixed::GlimmerRaggedBatchDesc& desc,
    TpBF16TokenKV* swa_stage_override, float attn_scale, cudaStream_t s) {
  constexpr int32_t kQDimLoc    = HQ_LOCAL * kTpHd;
  constexpr int32_t kQkvgStride = kQDimLoc * 2 + 2 * kTpHd;
  const bool is_glob  = glimmer_attn::is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);
  TpBF16TokenKV* eff_swa = (swa_stage_override != nullptr) ? swa_stage_override : ws.d_swa_stage;

  // 1. QK-Norm + RoPE + KV Store
  const int32_t qk_gx = std::min<int32_t>(desc.max_tokens, 512);
  const dim3 qk_grid(static_cast<unsigned>(qk_gx), static_cast<unsigned>(HQ_LOCAL + 1));
  if (!is_glob) {
    glimmer_attn::launch_kernel_pdl(
        k_tp_mixed_qknorm_rope_kvstore<HQ_LOCAL, false, false>, qk_grid, dim3(64), 0, s,
        qkvg, kQkvgStride, q_rot, kv.swa_layer_ptr(0, layer_id), static_cast<uint8_t*>(nullptr),
        kv.swa_slot_stride_bytes(), eff_swa, desc.d_M_total, desc.d_tok_seq, desc.d_tok_slot,
        desc.d_tok_pos, desc.d_tok_rope_pos, desc.d_seq_q_len, desc.d_seq_flags,
        glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  } else if (is_nvfp4) {
    glimmer_attn::launch_kernel_pdl(
        k_tp_mixed_qknorm_rope_kvstore<HQ_LOCAL, true, true>, qk_grid, dim3(64), 0, s,
        qkvg, kQkvgStride, q_rot, static_cast<TpBF16Block16KV*>(nullptr),
        reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(0, layer_id)),
        kv.global_slot_stride_bytes(), static_cast<TpBF16TokenKV*>(nullptr),
        desc.d_M_total, desc.d_tok_seq, desc.d_tok_slot, desc.d_tok_pos, desc.d_tok_rope_pos,
        desc.d_seq_q_len, desc.d_seq_flags, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_tp_mixed_qknorm_rope_kvstore<HQ_LOCAL, true, false>, qk_grid, dim3(64), 0, s,
        qkvg, kQkvgStride, q_rot, static_cast<TpBF16Block16KV*>(nullptr),
        reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(0, layer_id)),
        kv.global_slot_stride_bytes(), static_cast<TpBF16TokenKV*>(nullptr),
        desc.d_M_total, desc.d_tok_seq, desc.d_tok_slot, desc.d_tok_pos, desc.d_tok_rope_pos,
        desc.d_seq_q_len, desc.d_seq_flags, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  }

  // 2. Stage-1 Mixed TC Attention
  const auto& sc = is_glob ? desc.global_sched : desc.swa_sched;
  const int32_t grid_tiles = std::min<int32_t>(desc.max_tiles, 192);
  const void* kv_slot0 = !is_glob
      ? static_cast<const void*>(kv.swa_layer_ptr(0, layer_id))
      : (is_nvfp4 ? static_cast<const void*>(kv.global_nvfp4_ptr(0, layer_id))
                  : static_cast<const void*>(kv.global_bf16_ptr(0, layer_id)));
  const size_t slot_stride = is_glob ? kv.global_slot_stride_bytes() : kv.swa_slot_stride_bytes();
  const __nv_bfloat16* gate_ptr = qkvg + (kQDimLoc + 2 * kTpHd);

  const dim3 grid1(static_cast<unsigned>(grid_tiles), 1u);
  if (!is_glob) {
    glimmer_attn::launch_kernel_pdl(
        k_tp_mixed_attn_tc<HQ_LOCAL, true, false>, grid1, dim3(256), 0, s,
        q_rot, gate_ptr, kQkvgStride, attn_out, kv_slot0, slot_stride, eff_swa,
        sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
        desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
        desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale);
  } else if (is_nvfp4) {
    glimmer_attn::launch_kernel_pdl(
        k_tp_mixed_attn_tc<HQ_LOCAL, false, true>, grid1, dim3(256), 0, s,
        q_rot, gate_ptr, kQkvgStride, attn_out, kv_slot0, slot_stride, static_cast<const TpBF16TokenKV*>(nullptr),
        sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
        desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
        desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_tp_mixed_attn_tc<HQ_LOCAL, false, false>, grid1, dim3(256), 0, s,
        q_rot, gate_ptr, kQkvgStride, attn_out, kv_slot0, slot_stride, static_cast<const TpBF16TokenKV*>(nullptr),
        sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
        desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
        desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale);
  }

  // 3. Stage-2 Split-K Reduction + Gate
  const int32_t grid_spt = std::min<int32_t>(desc.max_split_tokens, 128);
  glimmer_attn::launch_kernel_pdl(
      k_tp_mixed_attn_reduce_gate<HQ_LOCAL>,
      dim3(static_cast<unsigned>(grid_spt), static_cast<unsigned>(HQ_LOCAL)), dim3(kTpHd), 0, s,
      ws.d_part_m, ws.d_part_l, ws.d_part_o, gate_ptr, kQkvgStride, attn_out,
      sc.d_num_split_tokens, sc.d_split_tok_map, sc.d_split_tok_nsplits, sc.d_split_tok_part_base);
}

