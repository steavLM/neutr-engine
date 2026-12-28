// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tp.cuh (inside namespace glimmer_tp).

// =============================================================================
// 0. Compile-Time Constants, Enums & Blackwell System-Scope PTX Primitives
// =============================================================================

static constexpr int32_t kMaxTp             = 8;
static constexpr int32_t kRingSlots         = 4;
static constexpr int32_t kRingMask          = kRingSlots - 1;
static constexpr int32_t kMaxArCtas         = 32;
static constexpr int32_t kMaxSharpCtas      = 16;
static constexpr int32_t kArCtasSmall       = 8;     // Channel 0a default: M <= 4 (3.86us TP2 / 6.09us TP4!)
static constexpr int32_t kArCtasLarge       = 16;    // Channel 0b default: M > 4  (11.45us TP2 / Sharp TP4!)
static constexpr int32_t kFlagStrideU32     = 16;    // 64B cache-line stride (0 Xeon L3 false sharing!)
static constexpr int32_t kArMaxSmallM       = 4;
static constexpr int32_t kArChunkM          = 256;                          // 2x fewer M=512 prefill AR barriers; 17 MiB fits Xeon L3
static constexpr int32_t kMaxArMetaTokens   = 512;
static constexpr int32_t kTpMaxSlots        = glimmer_attn::kMaxSlots;      // 64
static constexpr int32_t kTpLogitsChunk     = 32;                           // Bounded TP pinned/local logits chunk
static constexpr int32_t kTpMaxGraphM       = 64;                           // Wave 10: Graph capture up to M=64 (OmniTrie-64 + B=64!)
static constexpr int32_t kTpMaxTreeNodes    = 64;                           // Full OmniTrie-64 / Tree-32 / Tree-16 support
static constexpr int32_t kTpVerifyGraphCacheSize = 8;                       // 8-entry LRU verify graph cache (M in {1,2,4,8,16,32,48,64})
static constexpr int32_t kTpBatchGraphCacheSize  = 8;                       // 8-entry LRU batched decode graph cache (B=1..64)
static constexpr int32_t kTpPrefillChunk    = 1024;

__host__ __device__ __forceinline__ bool tp_is_canonical_graph_m(int32_t M) noexcept {
  return M == 1 || M == 2 || M == 4 || M == 8 || M == 16 || M == 32 || M == 48 || M == 64;
}

__host__ __device__ __forceinline__ int32_t tp_graph_m_bucket(int32_t M) noexcept {
  if (M <= 1)  return 1;
  if (M <= 2)  return 2;
  if (M <= 4)  return 4;
  if (M <= 8)  return 8;
  if (M <= 16) return 16;
  if (M <= 32) return 32;
  if (M <= 48) return 48;
  if (M <= 64) return 64;
  return 0;
}
static constexpr int32_t kTpMaxBatchSpec    = 512;
static constexpr int32_t kTpHidden          = GLIMMER_HIDDEN_SIZE;          // 6656
static constexpr int32_t kTpInter           = GLIMMER_INTERMEDIATE_SIZE;    // 19968
static constexpr int32_t kTpNumLayers       = GLIMMER_NUM_LAYERS;           // 52
static constexpr int32_t kTpNumSwaLayers    = 39;
static constexpr int32_t kTpNumGlobalLayers = 13;
static constexpr int32_t kTpHd              = GLIMMER_HEAD_DIM;             // 128
static constexpr int32_t kTpVocab           = GLIMMER_VOCAB_SIZE;           // 202048
static constexpr int32_t kTpSwaWindow       = GLIMMER_SLIDING_WINDOW;       // 2048
static constexpr int32_t kTpSwaBlocks       = kTpSwaWindow >> 4;            // 128
static constexpr int32_t kTpSwaBlockMask    = kTpSwaBlocks - 1;             // 127
static constexpr int32_t kTpDFlashTaps      = GLIMMER_DFLASH_N_TAPS;        // 5
static_assert(kTpSwaBlocks == 128 && (kTpSwaBlocks * 16) == kTpSwaWindow && kTpSwaWindow == 2048,
              "TP SWA ring geometry must remain canonical 128x16 = 2048 slots!");
static constexpr uint32_t kTpMaxSpinIters   = 0x40000000u;                  // Bounded spin watchdog

enum TpTransportMode : int32_t {
  TP_TRANS_NONE       = 0,
  TP_TRANS_P2P_PUSH   = 1,  // Direct CUDA P2P posted writes + local GDDR7 flag poll
  TP_TRANS_PINNED_ZC  = 2,  // Host-pinned mapped zero-copy (CUDA-Graph safe fallback)
  TP_TRANS_NCCL       = 3,  // Dynamic libnccl.so.2 AllReduce (optional A/B)
  TP_TRANS_HOST       = 4,  // Host-staged reference fallback (diagnostics)
};

// Wraparound-safe 32-bit monotonic sequence comparison (survives 2^32 wraparound cleanly!)
__host__ __device__ __forceinline__ bool tp_seq_reached(uint32_t observed, uint32_t target) noexcept {
  return static_cast<int32_t>(observed - target) >= 0;
}

// System-scope release store & acquire load PTX (Blackwell sm_120a / sm_121a safe!)
__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t val;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory");
#else
  val = *reinterpret_cast<const volatile uint32_t*>(ptr);
  __threadfence_system();
#endif
  return val;
}

// Wraparound-safe bounded spin wait with host/peer abort escape (0 hot-path extra loads!)
// PCIE_BACKOFF=true relieves PCIe non-posted read-tag contention during host-pinned polls!
template <bool PCIE_BACKOFF = false>
__device__ __forceinline__ bool tp_spin_wait_seq(
    const uint32_t* fp, uint32_t seq, uint32_t* abort_flag) noexcept {
  uint32_t spins = 0u;
  while (!tp_seq_reached(ld_acquire_sys_u32(fp), seq)) {
    ++spins;
    if constexpr (PCIE_BACKOFF) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      if (spins >= 2u) {
        const uint32_t ns = (spins < 32u) ? 64u : 256u;
        asm volatile("nanosleep.u32 %0;\n" :: "r"(ns));
      }
#endif
    }
    if ((spins & 0xFFFFu) == 0u) {
      if (abort_flag != nullptr && ld_acquire_sys_u32(abort_flag) != 0u) {
        return false;
      }
      if (spins >= kTpMaxSpinIters) {
        if (abort_flag != nullptr) st_release_sys_u32(abort_flag, 1u);
        return false;
      }
    }
  }
  return true;
}

__device__ __forceinline__ void st_wt_u4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *ptr = v;
#endif
}

// Cache-volatile (.cv) cross-GPU / host-LLC loads: bypasses BOTH GPU L1 AND GPU L2
// so peer-written host-pinned ring slots NEVER hit stale GPU L2 lines across wraparounds!
__device__ __forceinline__ uint4 ld_cg_u4(const uint4* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
  float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.global.cv.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ uint64_t ld_cg_u64(const uint64_t* ptr) {
  uint64_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.global.cv.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ uint16_t ld_cg_u16(const uint16_t* ptr) {
  uint16_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.global.cv.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* ptr) {
  int32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.global.cv.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
#else
  v = *ptr;
#endif
  return v;
}

// =============================================================================
// 1. Per-Device SM Count & Direct Opt-In SMEM Pre-Warmer
//    (Fixes process-global static cache in glimmer_tma::ensure_optin_smem &
//     glimmer_tc::detail::ensure_optin_smem_tc across multiple CUDA devices,
//     AND warms BOTH OBF=true and OBF=false instantiations before graph capture!)
// =============================================================================

static inline int32_t tp_device_sm_count(int32_t dev_id) {
  int sm = 48;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_id) != cudaSuccess || sm <= 0) {
    sm = 48;
  }
  return sm;
}

template <typename KernelFn>
static inline void tp_set_optin_smem(KernelFn fn, size_t smem_bytes) {
  if (smem_bytes > 48u * 1024u) {
    (void)cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  }
}

static inline void tp_prewarm_optin_smem_for_current_device() {
  if (glimmer_hw::glimmer_device_profile().has_pdl_tma) {
  // 1. TMA W4A16 (QKVGate, O-Proj [BOTH OBF=true and OBF=false!], LM-Head)
  auto warm_w4a16 = [&](auto nt_tag, auto stg_tag, auto p6_tag) {
    constexpr int  NT     = decltype(nt_tag)::value;
    constexpr int  STAGES = decltype(stg_tag)::value;
    constexpr bool P6     = decltype(p6_tag)::value;
    constexpr size_t smem_b = glimmer_tma::detail::varB_tma_w4a16_smem_bytes<NT, STAGES, P6>();
    tp_set_optin_smem(glimmer_tma::detail::k_varB_tma_w4a16_mb<NT, P6, true,  false, true, STAGES>, smem_b);
    tp_set_optin_smem(glimmer_tma::detail::k_varB_tma_w4a16_mb<NT, P6, false, false, true, STAGES>, smem_b);
    tp_set_optin_smem(glimmer_tma::detail::k_varB_tma_w4a16_mb<NT, P6, false, true,  true, STAGES>, smem_b);
  };
  warm_w4a16(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::true_type{});
  warm_w4a16(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{});
  warm_w4a16(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{});
  warm_w4a16(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::false_type{});
  warm_w4a16(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
  warm_w4a16(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::false_type{});

  // 2. TMA2D W4A4 (Down-Proj: BOTH OBF=true and OBF=false, NT=2/4/8!)
  auto warm_w4a4 = [&](auto nt_tag, auto stg_tag, auto k128_tag, auto p6_tag) {
    constexpr int  NT     = decltype(nt_tag)::value;
    constexpr int  STAGES = decltype(stg_tag)::value;
    constexpr int  K128PW = decltype(k128_tag)::value;
    constexpr bool P6     = decltype(p6_tag)::value;
    constexpr size_t smem_b =
        glimmer_tma::detail::varB_tma2d_w4a4_smem_bytes<4, NT, STAGES, K128PW, P6>();
    tp_set_optin_smem(glimmer_tma::detail::k_varB_tma2d_w4a4_mb<4, NT, P6, true,  true, STAGES, K128PW>, smem_b);
    tp_set_optin_smem(glimmer_tma::detail::k_varB_tma2d_w4a4_mb<4, NT, P6, false, true, STAGES, K128PW>, smem_b);
  };
  warm_w4a4(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::true_type{});
  warm_w4a4(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{}, std::true_type{});
  warm_w4a4(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, std::true_type{});
  warm_w4a4(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::false_type{});
  warm_w4a4(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{}, std::false_type{});
  warm_w4a4(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, std::false_type{});

  // 3. TMA Fused GateUp + SwiGLU (NT=2/4/8)
  auto warm_gu = [&](auto nt_tag, auto stg_tag, auto p6_tag) {
    constexpr int  NT     = decltype(nt_tag)::value;
    constexpr int  STAGES = decltype(stg_tag)::value;
    constexpr bool P6     = decltype(p6_tag)::value;
    constexpr size_t smem_b = glimmer_tma::detail::varC_tma_gate_up_smem_bytes<NT, STAGES, P6>();
    tp_set_optin_smem(glimmer_tma::detail::k_varC_tma_gate_up_swiglu_mb<NT, P6, true, STAGES>, smem_b);
  };
  warm_gu(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::true_type{});
  warm_gu(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{});
  warm_gu(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{});
  warm_gu(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::false_type{});
  warm_gu(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
  warm_gu(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::false_type{});
  }

  // 4. Prefill 128x128 TC kernels (BOTH OBF=true and OBF=false!)
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a4_prefill_128x128_cutlass<true,  true>,  sizeof(glimmer_tc::detail::PrefillW4A4Smem<true>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a4_prefill_128x128_cutlass<true,  false>, sizeof(glimmer_tc::detail::PrefillW4A4Smem<true>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a4_prefill_128x128_cutlass<false, true>,  sizeof(glimmer_tc::detail::PrefillW4A4Smem<false>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a4_prefill_128x128_cutlass<false, false>, sizeof(glimmer_tc::detail::PrefillW4A4Smem<false>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a16_prefill_128x128_cutlass<true,  true>,  sizeof(glimmer_tc::detail::PrefillW4A16Smem<true>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a16_prefill_128x128_cutlass<true,  false>, sizeof(glimmer_tc::detail::PrefillW4A16Smem<true>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a16_prefill_128x128_cutlass<false, true>,  sizeof(glimmer_tc::detail::PrefillW4A16Smem<false>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a16_prefill_128x128_cutlass<false, false>, sizeof(glimmer_tc::detail::PrefillW4A16Smem<false>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a4_gate_up_swiglu_prefill_cutlass<true>,  sizeof(glimmer_tc::detail::PrefillGateUpSmem<true>));
  tp_set_optin_smem(glimmer_tc::detail::k_nvfp4_w4a4_gate_up_swiglu_prefill_cutlass<false>, sizeof(glimmer_tc::detail::PrefillGateUpSmem<false>));

  // 5. Wave 8/10 Stream-K M=1 + PDL Stage-3 O-Proj opt-in SMEM (zero cudaFuncSetAttribute during capture!)
  auto warm_sk = [&](auto p6_tag, auto l2n_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool L2N = decltype(l2n_tag)::value;
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a16_m1<P6, L2N, true, 8192>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a16_m1_smem_bytes<P6, 8192>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a16_m1<P6, L2N, true, 20480>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a16_m1_smem_bytes<P6, 20480>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a4_m1<P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a4_m1_smem_bytes<P6>()));
  };
  warm_sk(std::true_type{},  std::false_type{});
  warm_sk(std::false_type{}, std::false_type{});
  warm_sk(std::true_type{},  std::true_type{});
  warm_sk(std::false_type{}, std::true_type{});
  // PDL Stage-3 M=1 O-Proj (K <= 4096 -> <= 8 KiB dynamic SMEM; pre-warmed cleanly)
  constexpr int pdl_m1_dyn = static_cast<int>(16ull * 256ull * sizeof(__nv_bfloat16));
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_bf16_res_sumsq_m1<true,  glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>, pdl_m1_dyn, 784);
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_bf16_res_sumsq_m1<false, glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>, pdl_m1_dyn, 784);
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_res_sumsq_m1<true,  glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>, pdl_m1_dyn, 784);
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_res_sumsq_m1<false, glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>, pdl_m1_dyn, 784);
}

// =============================================================================
// 2. Zero-Spill AllReduce, Max-Reduce, Broadcast & Logit-Scatter Kernels
//    (100% CUDA-Graphable via per-CTA device-resident monotonic seq counters!)
// =============================================================================

struct TpPeerPtrs {
  void*     inbox[kMaxTp]{};    // [kRingSlots][kMaxTp][slot_bytes] on each peer (or mapped device ptr)
  uint32_t* flags[kMaxTp]{};    // [kRingSlots][kMaxTp][n_ctas] on each peer (or mapped device ptr)
  uint32_t* abort_flag = nullptr; // Host-pinned mapped device abort flag (bounded spin escape!)
};

// Fixed-size POD packets for zero-host-sync GPU broadcast inside CUDA Graphs (M <= 64 OmniTrie-64!)
struct alignas(16) TpVerifyMetaPkt {
  int32_t  pos0;
  int32_t  n_tokens;
  int32_t  is_tree;
  int32_t  pad0;
  int32_t  tokens[kTpMaxTreeNodes];
  uint64_t tree_mask[kTpMaxTreeNodes];
  int32_t  tree_depth[kTpMaxTreeNodes];
};
static_assert(sizeof(TpVerifyMetaPkt) % sizeof(uint4) == 0 &&
              sizeof(TpVerifyMetaPkt) / sizeof(uint4) <= 128,
              "TpVerifyMetaPkt must fit within 128-thread uint4 broadcast");

struct alignas(16) TpCommitMetaPkt {
  int32_t prev_pos0;
  int32_t n_committed;
  int32_t has_tree_indices;
  int32_t pad0;
  int32_t tree_indices[kTpMaxTreeNodes];
};
static_assert(sizeof(TpCommitMetaPkt) % sizeof(uint4) == 0 &&
              sizeof(TpCommitMetaPkt) / sizeof(uint4) <= 64,
              "TpCommitMetaPkt must fit within 64-thread uint4 broadcast");

// -----------------------------------------------------------------------------
// 2a. Single-Kernel Posted PCIe Push AllReduce (P2P Primary)
//     - Zero remote PCIe reads: every rank pushes its partial slice into every
//       peer's local GDDR7 inbox, signals peer's local GDDR7 flag, polls its own
//       local GDDR7 flags, then reduces locally in strict rank order 0..W-1!
//     - IS_FP32=true  : reads FP32 partials, pushes FP32, sums FP32 -> BF16 (0.000000 KL!)
//     - IS_FP32=false : reads BF16 partials, pushes BF16 (2x less wire!), sums FP32 -> BF16
//     - 0B stack / 0B local spills (static W unrolling)!
// -----------------------------------------------------------------------------
template <bool IS_FP32, int32_t W>
__global__ __launch_bounds__(256, 4)
void k_tp_ar_p2p_push(
    int32_t          my_rank,
    TpPeerPtrs       peers,
    void*            __restrict__ my_inbox,
    uint32_t*        __restrict__ my_flags_base,
    uint32_t*        __restrict__ d_cta_seq,       // [n_ctas]
    size_t           ring_slot_stride_bytes,       // W * rank_stride_bytes
    size_t           rank_stride_bytes,            // max_elems * sizeof(WireT)
    int32_t          n_ctas,
    const void*      __restrict__ in_partial,      // FP32 or BF16 [total_elems]
    __nv_bfloat16*   __restrict__ out_bf16,        // [total_elems]
    int32_t          total_elems) {                // multiple of 8 (6656 = 832 * 8)
  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (cta >= n_ctas) return;

  __shared__ uint32_t s_seq;
  __shared__ int32_t  s_aborted;
  if (tid == 0) {
    const uint32_t next_seq = d_cta_seq[cta] + 1u;
    d_cta_seq[cta] = next_seq;
    s_seq     = next_seq;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t seq  = s_seq;
  const int32_t  slot = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));

  // Partition [0 .. total_vec) cleanly across n_ctas CTAs (vec = 4 floats or 8 bf16s = 16B!)
  constexpr int32_t kElemsPerVec = IS_FP32 ? 4 : 8;
  const int32_t total_vec = total_elems / kElemsPerVec;
  const int32_t v_beg     = (total_vec * cta) / n_ctas;
  const int32_t v_end     = (total_vec * (cta + 1)) / n_ctas;

  const uint4* src_v = reinterpret_cast<const uint4*>(in_partial);
  const size_t slot_off = static_cast<size_t>(slot) * ring_slot_stride_bytes;
  const size_t my_off   = slot_off + static_cast<size_t>(my_rank) * rank_stride_bytes;

  // Step 1: Coalesced 16B posted PCIe writes to every peer's GDDR7 inbox + per-thread system fence!
  for (int32_t v = v_beg + tid; v < v_end; v += 256) {
    const uint4 val = __ldg(src_v + v);
#pragma unroll
    for (int32_t p = 0; p < W; ++p) {
      if (p != my_rank) {
        uint4* dst_p = reinterpret_cast<uint4*>(static_cast<uint8_t*>(peers.inbox[p]) + my_off);
        dst_p[v] = val;
      }
    }
  }
  __threadfence_system();
  __syncthreads();

  // Step 2: Signal every peer's local flag (64B padded), then wraparound-safely poll OWN local flags
  if (tid == 0) {
    const int32_t flag_slot_base = slot * W * kMaxArCtas * kFlagStrideU32;
#pragma unroll
    for (int32_t p = 0; p < W; ++p) {
      if (p != my_rank) {
        st_release_sys_u32(
            peers.flags[p] + flag_slot_base + (my_rank * kMaxArCtas + cta) * kFlagStrideU32, seq);
      }
    }
    uint32_t* my_flags = my_flags_base + flag_slot_base;
#pragma unroll
    for (int32_t p = 0; p < W; ++p) {
      if (p != my_rank) {
        const uint32_t* fp = my_flags + (p * kMaxArCtas + cta) * kFlagStrideU32;
        if (!tp_spin_wait_seq(fp, seq, peers.abort_flag)) {
          s_aborted = 1;
          break;
        }
      }
    }
  }
  __syncthreads();
  if (s_aborted != 0) return;

  // Step 3: Strict deterministic rank-ordered FP32 reduction (r = 0..W-1) -> single BF16 round!
  const uint8_t* my_inbox_slot = static_cast<const uint8_t*>(my_inbox) + slot_off;
  if constexpr (IS_FP32) {
    uint2* dst_bf4 = reinterpret_cast<uint2*>(out_bf16);  // 4 BF16s = 8B
    for (int32_t v = v_beg + tid; v < v_end; v += 256) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int32_t r = 0; r < W; ++r) {
        uint4 u;
        if (r == my_rank) {
          u = __ldg(src_v + v);
        } else {
          const uint4* rp = reinterpret_cast<const uint4*>(
              my_inbox_slot + static_cast<size_t>(r) * rank_stride_bytes);
          u = ld_cg_u4(rp + v);
        }
        const float4 f = *reinterpret_cast<const float4*>(&u);
        a0 += f.x;
        a1 += f.y;
        a2 += f.z;
        a3 += f.w;
      }
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(a0, a1);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(a2, a3);
      uint2 packed;
      memcpy(&packed.x, &b01, sizeof(uint32_t));
      memcpy(&packed.y, &b23, sizeof(uint32_t));
      dst_bf4[v] = packed;
    }
  } else {
    uint4* dst_bf8 = reinterpret_cast<uint4*>(out_bf16);  // 8 BF16s = 16B
    for (int32_t v = v_beg + tid; v < v_end; v += 256) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
      for (int32_t r = 0; r < W; ++r) {
        uint4 u;
        if (r == my_rank) {
          u = __ldg(src_v + v);
        } else {
          const uint4* rp = reinterpret_cast<const uint4*>(
              my_inbox_slot + static_cast<size_t>(r) * rank_stride_bytes);
          u = ld_cg_u4(rp + v);
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        a0 += f0.x; a1 += f0.y;
        a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y;
        a6 += f3.x; a7 += f3.y;
      }
      uint4 out_u;
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
      ob[0] = __floats2bfloat162_rn(a0, a1);
      ob[1] = __floats2bfloat162_rn(a2, a3);
      ob[2] = __floats2bfloat162_rn(a4, a5);
      ob[3] = __floats2bfloat162_rn(a6, a7);
      dst_bf8[v] = out_u;
    }
  }
}

// -----------------------------------------------------------------------------
// 2b. Single-Kernel Host-Pinned Zero-Copy AllReduce (Automatic Non-P2P Fallback)
//     - Every rank writes ONCE to shared host-pinned LLC buffer, signals its own
//       host flag, polls peers' host flags, and reduces deterministically 0..W-1!
//     - 100% CUDA-Graph capture & replay safe, ZERO host CPU sync!
// -----------------------------------------------------------------------------
template <bool IS_FP32, int32_t W>
__global__ __launch_bounds__(256, 4)
void k_tp_ar_pinned_zc(
    int32_t          my_rank,
    void*            __restrict__ pinned_inbox,    // [kRingSlots][W][rank_stride_bytes]
    uint32_t*        __restrict__ pinned_flags,    // [kRingSlots][W][n_ctas]
    uint32_t*        __restrict__ d_cta_seq,       // [n_ctas]
    size_t           ring_slot_stride_bytes,
    size_t           rank_stride_bytes,
    int32_t          n_ctas,
    const void*      __restrict__ in_partial,
    __nv_bfloat16*   __restrict__ out_bf16,
    int32_t          total_elems,
    uint32_t*        __restrict__ abort_flag = nullptr) {
  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (cta >= n_ctas) return;

  __shared__ uint32_t s_seq;
  __shared__ int32_t  s_aborted;
  if (tid == 0) {
    const uint32_t next_seq = d_cta_seq[cta] + 1u;
    d_cta_seq[cta] = next_seq;
    s_seq     = next_seq;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t seq  = s_seq;
  const int32_t  slot = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));

  constexpr int32_t kElemsPerVec = IS_FP32 ? 4 : 8;
  const int32_t total_vec = total_elems / kElemsPerVec;
  const int32_t v_beg     = (total_vec * cta) / n_ctas;
  const int32_t v_end     = (total_vec * (cta + 1)) / n_ctas;

  const uint4* src_v   = reinterpret_cast<const uint4*>(in_partial);
  const size_t slot_off = static_cast<size_t>(slot) * ring_slot_stride_bytes;
  uint4* my_dst = reinterpret_cast<uint4*>(
      static_cast<uint8_t*>(pinned_inbox) + slot_off + static_cast<size_t>(my_rank) * rank_stride_bytes);

  for (int32_t v = v_beg + tid; v < v_end; v += 256) {
    st_wt_u4(my_dst + v, __ldg(src_v + v));
  }
  __threadfence_system();
  __syncthreads();

  if (tid == 0) {
    uint32_t* fl_slot = pinned_flags + slot * W * kMaxArCtas * kFlagStrideU32;
    st_release_sys_u32(fl_slot + (my_rank * kMaxArCtas + cta) * kFlagStrideU32, seq);
#pragma unroll
    for (int32_t p = 0; p < W; ++p) {
      if (p != my_rank) {
        const uint32_t* fp = fl_slot + (p * kMaxArCtas + cta) * kFlagStrideU32;
        if (!tp_spin_wait_seq<true>(fp, seq, abort_flag)) {
          s_aborted = 1;
          break;
        }
      }
    }
  }
  __syncthreads();
  if (s_aborted != 0) return;

  const uint8_t* slot_base = static_cast<const uint8_t*>(pinned_inbox) + slot_off;
  if constexpr (IS_FP32) {
    uint2* dst_bf4 = reinterpret_cast<uint2*>(out_bf16);
    for (int32_t v = v_beg + tid; v < v_end; v += 256) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int32_t r = 0; r < W; ++r) {
        uint4 u;
        if (r == my_rank) {
          u = __ldg(src_v + v);
        } else {
          const uint4* rp = reinterpret_cast<const uint4*>(
              slot_base + static_cast<size_t>(r) * rank_stride_bytes);
          u = ld_cg_u4(rp + v);
        }
        const float4 f = *reinterpret_cast<const float4*>(&u);
        a0 += f.x; a1 += f.y; a2 += f.z; a3 += f.w;
      }
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(a0, a1);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(a2, a3);
      uint2 packed;
      memcpy(&packed.x, &b01, sizeof(uint32_t));
      memcpy(&packed.y, &b23, sizeof(uint32_t));
      dst_bf4[v] = packed;
    }
  } else {
    uint4* dst_bf8 = reinterpret_cast<uint4*>(out_bf16);
    for (int32_t v = v_beg + tid; v < v_end; v += 256) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
      for (int32_t r = 0; r < W; ++r) {
        uint4 u;
        if (r == my_rank) {
          u = __ldg(src_v + v);
        } else {
          const uint4* rp = reinterpret_cast<const uint4*>(
              slot_base + static_cast<size_t>(r) * rank_stride_bytes);
          u = ld_cg_u4(rp + v);
        }
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        a0 += f0.x; a1 += f0.y;
        a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y;
        a6 += f3.x; a7 += f3.y;
      }
      uint4 out_u;
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
      ob[0] = __floats2bfloat162_rn(a0, a1);
      ob[1] = __floats2bfloat162_rn(a2, a3);
      ob[2] = __floats2bfloat162_rn(a4, a5);
      ob[3] = __floats2bfloat162_rn(a6, a7);
      dst_bf8[v] = out_u;
    }
  }
}

// -----------------------------------------------------------------------------
// 2b-ii. Sharp-on-Xeon-L3 AllReduce Kernel (2x-3x Less PCIe Traffic on TP>=4!)
//        - Each GPU writes ONLY 1x S TX into Socket-0 L3 via st.global.wt,
//          releases in_flags[slot][rank][cta], then waits on out_flags[slot][cta]
//          while pinned NUMA-0 AVX-512 Xeon threads sum r=0..W-1 in L3 (<1us)
//          using bit-identical deterministic IEEE FP32 -> RNE BF16!
//        - Each GPU reads ONLY 1x S BF16 RX (vs 3x BF16 or 6x FP32!),
//          cutting GPU-1 x8 RX wire traffic by 3x-6x!
//        - 100% CUDA-Graph capture & infinite replay safe, 0B register spills!
// -----------------------------------------------------------------------------
template <bool IS_FP32, int32_t W>
__global__ __launch_bounds__(256, 4)
void k_tp_ar_sharp_l3(
    int32_t          my_rank,
    void*            __restrict__ pinned_inbox,    // [kRingSlots][W][rank_stride_bytes]
    void*            __restrict__ pinned_out,      // [kRingSlots][out_slot_stride_bytes] (BF16)
    uint32_t*        __restrict__ pinned_in_flags, // [kRingSlots][W][kMaxArCtas * kFlagStrideU32]
    uint32_t*        __restrict__ pinned_out_flags,// [kRingSlots][kMaxArCtas * kFlagStrideU32]
    uint32_t*        __restrict__ pinned_meta,     // [kRingSlots][kMaxArCtas * kFlagStrideU32]
    uint32_t*        __restrict__ d_cta_seq,       // [n_ctas]
    size_t           ring_slot_stride_bytes,       // W * rank_stride_bytes
    size_t           rank_stride_bytes,
    size_t           out_slot_stride_bytes,        // kArChunkM * kTpHidden * 2
    int32_t          n_ctas,
    const void*      __restrict__ in_partial,
    __nv_bfloat16*   __restrict__ out_bf16,
    int32_t          total_elems,                  // multiple of 8 (6656 = 832 * 8)
    uint32_t*        __restrict__ abort_flag = nullptr) {
  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (cta >= n_ctas) return;

  __shared__ uint32_t s_seq;
  __shared__ int32_t  s_aborted;
  if (tid == 0) {
    const uint32_t next_seq = d_cta_seq[cta] + 1u;
    d_cta_seq[cta] = next_seq;
    s_seq     = next_seq;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t seq  = s_seq;
  const int32_t  slot = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));

  // Partition on 8-element BF16 output vectors so TX and RX boundaries match Xeon thread slice 1:1!
  const int32_t out_vec_total = total_elems >> 3;
  const int32_t ov_beg        = (out_vec_total * cta) / n_ctas;
  const int32_t ov_end        = (out_vec_total * (cta + 1)) / n_ctas;

  const uint4* src_v = reinterpret_cast<const uint4*>(in_partial);
  const size_t in_slot_off = static_cast<size_t>(slot) * ring_slot_stride_bytes;
  uint4* my_dst = reinterpret_cast<uint4*>(
      static_cast<uint8_t*>(pinned_inbox) + in_slot_off + static_cast<size_t>(my_rank) * rank_stride_bytes);

  if constexpr (IS_FP32) {
    // Each 8-elem output vector = 2 x uint4 FP32 vectors (32B)
    const int32_t iv_beg = ov_beg << 1;
    const int32_t iv_end = ov_end << 1;
    for (int32_t v = iv_beg + tid; v < iv_end; v += 256) {
      st_wt_u4(my_dst + v, __ldg(src_v + v));
    }
  } else {
    for (int32_t v = ov_beg + tid; v < ov_end; v += 256) {
      st_wt_u4(my_dst + v, __ldg(src_v + v));
    }
  }
  __threadfence_system();
  __syncthreads();

  if (tid == 0) {
    const int32_t meta_idx = (slot * kMaxArCtas + cta) * kFlagStrideU32;
    if (my_rank == 0) {
      // Encode (total_elems << 1) | IS_FP32 BEFORE rank-0 release flag!
      st_release_sys_u32(
          pinned_meta + meta_idx,
          (static_cast<uint32_t>(total_elems) << 1) | (IS_FP32 ? 1u : 0u));
    }
    uint32_t* fl_slot = pinned_in_flags + slot * W * kMaxArCtas * kFlagStrideU32;
    st_release_sys_u32(fl_slot + (my_rank * kMaxArCtas + cta) * kFlagStrideU32, seq);
    const uint32_t* out_fp = pinned_out_flags + meta_idx;
    if (!tp_spin_wait_seq<true>(out_fp, seq, abort_flag)) {
      s_aborted = 1;
    }
  }
  __syncthreads();
  if (s_aborted != 0) return;

  // Coalesced 1x S BF16 RX from Xeon Socket-0 L3!
  const uint4* out_slot_v = reinterpret_cast<const uint4*>(
      static_cast<const uint8_t*>(pinned_out) + static_cast<size_t>(slot) * out_slot_stride_bytes);
  uint4* dst_bf8 = reinterpret_cast<uint4*>(out_bf16);
  for (int32_t v = ov_beg + tid; v < ov_end; v += 256) {
    dst_bf8[v] = ld_cg_u4(out_slot_v + v);
  }
}

// Host-side exact deterministic IEEE FP32 -> RNE BF16 reducers for Sharp-on-Xeon-L3
// Preserves quiet NaN bits (never overflows NaN payload into Inf/-0.0!).
static inline uint16_t sharp_f32_to_bf16_rne(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

static inline float sharp_bf16_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline void sharp_reduce_slice_scalar(
    const uint8_t* slot_in_base,
    size_t rank_stride_bytes,
    uint16_t* slot_out_bf16,
    int32_t W,
    bool is_fp32,
    int32_t e_beg,
    int32_t e_end) noexcept {
  if (is_fp32) {
    for (int32_t i = e_beg; i < e_end; ++i) {
      float acc = 0.0f;
      for (int32_t r = 0; r < W; ++r) {
        acc += reinterpret_cast<const float*>(slot_in_base + static_cast<size_t>(r) * rank_stride_bytes)[i];
      }
      slot_out_bf16[i] = sharp_f32_to_bf16_rne(acc);
    }
  } else {
    for (int32_t i = e_beg; i < e_end; ++i) {
      float acc = 0.0f;
      for (int32_t r = 0; r < W; ++r) {
        acc += sharp_bf16_to_f32(
            reinterpret_cast<const uint16_t*>(slot_in_base + static_cast<size_t>(r) * rank_stride_bytes)[i]);
      }
      slot_out_bf16[i] = sharp_f32_to_bf16_rne(acc);
    }
  }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw")))
static inline void sharp_reduce_slice_avx512(
    const uint8_t* slot_in_base,
    size_t rank_stride_bytes,
    uint16_t* slot_out_bf16,
    int32_t W,
    bool is_fp32,
    int32_t e_beg,
    int32_t e_end) noexcept {
  const __m512i kOne     = _mm512_set1_epi32(1);
  const __m512i kBias    = _mm512_set1_epi32(0x7FFF);
  const __m512i kAbsMask = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512i kInfBits = _mm512_set1_epi32(0x7F800000);
  const __m512i kQNaNBit = _mm512_set1_epi32(0x00400000);
  const __m512  kZeroF   = _mm512_setzero_ps();
  int32_t i = e_beg;

#define TP_SHARP_ST_BF16_RNE(idx_, s_)                                                     \
  do {                                                                                     \
    __m512i u_ = _mm512_castps_si512(s_);                                                  \
    __mmask16 nan_m_ = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u_, kAbsMask), kInfBits);  \
    __m512i rnd_ = _mm512_add_epi32(                                                       \
        u_, _mm512_add_epi32(kBias, _mm512_and_si512(_mm512_srli_epi32(u_, 16), kOne)));   \
    rnd_ = _mm512_mask_or_epi32(rnd_, nan_m_, u_, kQNaNBit);                               \
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(slot_out_bf16 + (idx_)),                \
                        _mm512_cvtepi32_epi16(_mm512_srli_epi32(rnd_, 16)));               \
  } while (0)

  // Seed with +0.0f (matching GPU & scalar tail) so all-(-0.0f) inputs yield bit-exact +0.0f!
  if (is_fp32) {
    if (W == 4) {
      const float* p0 = reinterpret_cast<const float*>(slot_in_base);
      const float* p1 = reinterpret_cast<const float*>(slot_in_base + rank_stride_bytes);
      const float* p2 = reinterpret_cast<const float*>(slot_in_base + rank_stride_bytes * 2);
      const float* p3 = reinterpret_cast<const float*>(slot_in_base + rank_stride_bytes * 3);
      for (; i + 16 <= e_end; i += 16) {
        if (i + 64 < e_end) {
          _mm_prefetch(reinterpret_cast<const char*>(p0 + i + 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(p1 + i + 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(p2 + i + 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(p3 + i + 64), _MM_HINT_T0);
        }
        __m512 s = _mm512_add_ps(kZeroF, _mm512_loadu_ps(p0 + i));
        s = _mm512_add_ps(s, _mm512_loadu_ps(p1 + i));
        s = _mm512_add_ps(s, _mm512_loadu_ps(p2 + i));
        s = _mm512_add_ps(s, _mm512_loadu_ps(p3 + i));
        TP_SHARP_ST_BF16_RNE(i, s);
      }
    } else {
      for (; i + 16 <= e_end; i += 16) {
        __m512 s = kZeroF;
        for (int32_t r = 0; r < W; ++r) {
          s = _mm512_add_ps(
              s, _mm512_loadu_ps(reinterpret_cast<const float*>(slot_in_base + static_cast<size_t>(r) * rank_stride_bytes) + i));
        }
        TP_SHARP_ST_BF16_RNE(i, s);
      }
    }
  } else {
#define TP_SHARP_LD_BF16_F32(ptr_) \
  _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr_))), 16))
    if (W == 4) {
      const uint16_t* p0 = reinterpret_cast<const uint16_t*>(slot_in_base);
      const uint16_t* p1 = reinterpret_cast<const uint16_t*>(slot_in_base + rank_stride_bytes);
      const uint16_t* p2 = reinterpret_cast<const uint16_t*>(slot_in_base + rank_stride_bytes * 2);
      const uint16_t* p3 = reinterpret_cast<const uint16_t*>(slot_in_base + rank_stride_bytes * 3);
      for (; i + 16 <= e_end; i += 16) {
        if (i + 128 < e_end) {
          _mm_prefetch(reinterpret_cast<const char*>(p0 + i + 128), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(p1 + i + 128), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(p2 + i + 128), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(p3 + i + 128), _MM_HINT_T0);
        }
        __m512 s = _mm512_add_ps(kZeroF, TP_SHARP_LD_BF16_F32(p0 + i));
        s = _mm512_add_ps(s, TP_SHARP_LD_BF16_F32(p1 + i));
        s = _mm512_add_ps(s, TP_SHARP_LD_BF16_F32(p2 + i));
        s = _mm512_add_ps(s, TP_SHARP_LD_BF16_F32(p3 + i));
        TP_SHARP_ST_BF16_RNE(i, s);
      }
    } else {
      for (; i + 16 <= e_end; i += 16) {
        __m512 s = kZeroF;
        for (int32_t r = 0; r < W; ++r) {
          s = _mm512_add_ps(
              s, TP_SHARP_LD_BF16_F32(reinterpret_cast<const uint16_t*>(slot_in_base + static_cast<size_t>(r) * rank_stride_bytes) + i));
        }
        TP_SHARP_ST_BF16_RNE(i, s);
      }
    }
#undef TP_SHARP_LD_BF16_F32
  }
#undef TP_SHARP_ST_BF16_RNE
  if (i < e_end) {
    sharp_reduce_slice_scalar(slot_in_base, rank_stride_bytes, slot_out_bf16, W, is_fp32, i, e_end);
  }
}
#endif

static inline bool sharp_cpu_has_avx512() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
#else
  return false;
#endif
}

static inline void sharp_pin_thread_core(int core_id) noexcept {
#if defined(__linux__)
  if (core_id < 0 || core_id >= CPU_SETSIZE) return;
  cpu_set_t cs;
  CPU_ZERO(&cs);
  CPU_SET(core_id, &cs);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
  (void)core_id;
#endif
}

// Discover physical cores on NUMA Node 0 from sysfs (fallback: process affinity / [0..hw-1])
static inline std::vector<int> sharp_discover_numa0_cores() {
  std::vector<int> cores;
#if defined(__linux__)
  FILE* fp = std::fopen("/sys/devices/system/node/node0/cpulist", "r");
  if (fp != nullptr) {
    char buf[1024]{};
    if (std::fgets(buf, sizeof(buf), fp) != nullptr) {
      const char* p = buf;
      while (*p != '\0' && *p != '\n') {
        char* end1 = nullptr;
        long lo = std::strtol(p, &end1, 10);
        if (end1 == p) break;
        long hi = lo;
        if (*end1 == '-') {
          char* end2 = nullptr;
          hi = std::strtol(end1 + 1, &end2, 10);
          p = end2;
        } else {
          p = end1;
        }
        if (lo >= 0 && hi >= lo && hi < CPU_SETSIZE) {
          for (long c = lo; c <= hi; ++c) cores.push_back(static_cast<int>(c));
        }
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
      }
    }
    std::fclose(fp);
  }
  if (cores.empty()) {
    cpu_set_t avail;
    CPU_ZERO(&avail);
    if (pthread_getaffinity_np(pthread_self(), sizeof(avail), &avail) == 0) {
      for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &avail)) cores.push_back(c);
      }
    }
  }
#endif
  if (cores.empty()) {
    const int hw = std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency()));
    for (int c = 0; c < hw; ++c) cores.push_back(c);
  }
  return cores;
}

// -----------------------------------------------------------------------------
// 2c. 1-CTA AllReduce-Max-f32 (Exact Global s2 for DYNAMIC_PER_TOKEN A4 MLP!)
//     Grid: 1, Block: 256, supports M <= 1024 (4..4096 B). 0B spills, Graph-safe!
// -----------------------------------------------------------------------------
template <bool USE_P2P, int32_t W>
__global__ __launch_bounds__(256)
void k_tp_allreduce_max_f32(
    int32_t          my_rank,
    TpPeerPtrs       peers,
    void*            __restrict__ my_inbox,
    uint32_t*        __restrict__ my_flags_base,
    uint32_t*        __restrict__ d_seq,
    int32_t          rank_stride_elems,   // e.g. 1024 floats (4096B)
    const float*     __restrict__ in_amax,
    float*           __restrict__ out_amax,
    int32_t          M) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ uint32_t s_seq;
  __shared__ int32_t  s_aborted;
  if (tid == 0) {
    const uint32_t ns = d_seq[0] + 1u;
    d_seq[0]  = ns;
    s_seq     = ns;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t seq  = s_seq;
  const int32_t  slot = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));
  const int32_t  slot_off = slot * W * rank_stride_elems;
  const int32_t  my_off   = slot_off + my_rank * rank_stride_elems;

  if constexpr (USE_P2P) {
    for (int32_t m = tid; m < M; m += 256) {
      const float v = __ldg(in_amax + m);
#pragma unroll
      for (int32_t p = 0; p < W; ++p) {
        if (p != my_rank) {
          static_cast<float*>(peers.inbox[p])[my_off + m] = v;
        }
      }
    }
  } else {
    float* dst = static_cast<float*>(peers.inbox[0]) + my_off;
    for (int32_t m = tid; m < M; m += 256) {
      dst[m] = __ldg(in_amax + m);
    }
  }
  __threadfence_system();
  __syncthreads();

  if (tid == 0) {
    const int32_t fbase = slot * W * kFlagStrideU32;
    if constexpr (USE_P2P) {
#pragma unroll
      for (int32_t p = 0; p < W; ++p) {
        if (p != my_rank) st_release_sys_u32(peers.flags[p] + fbase + my_rank * kFlagStrideU32, seq);
      }
      uint32_t* my_fl = my_flags_base + fbase;
#pragma unroll
      for (int32_t p = 0; p < W; ++p) {
        if (p != my_rank) {
          if (!tp_spin_wait_seq(my_fl + p * kFlagStrideU32, seq, peers.abort_flag)) {
            s_aborted = 1;
            break;
          }
        }
      }
    } else {
      uint32_t* fl = peers.flags[0] + fbase;
      st_release_sys_u32(fl + my_rank * kFlagStrideU32, seq);
#pragma unroll
      for (int32_t p = 0; p < W; ++p) {
        if (p != my_rank) {
          if (!tp_spin_wait_seq(fl + p * kFlagStrideU32, seq, peers.abort_flag)) {
            s_aborted = 1;
            break;
          }
        }
      }
    }
  }
  __syncthreads();
  if (s_aborted != 0) return;

  const float* base_in =
      static_cast<const float*>(USE_P2P ? my_inbox : peers.inbox[0]) + slot_off;
  for (int32_t m = tid; m < M; m += 256) {
    float mx = __ldg(in_amax + m);
#pragma unroll
    for (int32_t r = 0; r < W; ++r) {
      if (r != my_rank) {
        mx = fmaxf(mx, ld_cg_f32(base_in + r * rank_stride_elems + m));
      }
    }
    out_amax[m] = mx;
  }
}

// -----------------------------------------------------------------------------
// 2d. 1-CTA Vocab-Parallel LM-Head Argmax-u64 Reduction (8 bytes/token!)
//     Reduces lm_ws.d_argmax_keys[0..M-1] across all ranks (keys ALREADY encode
//     (ordered_u32(pre_tanh_logit) << 32) | ~global_vocab_id via row_id_map!)
//     and unpacks exact global argmax ID + softcapped val on Rank 0!
// -----------------------------------------------------------------------------
template <bool USE_P2P, int32_t W>
__global__ __launch_bounds__(256)
void k_tp_allreduce_max_u64_unpack(
    int32_t          my_rank,
    TpPeerPtrs       peers,
    uint32_t*        __restrict__ my_flags_base,
    uint32_t*        __restrict__ d_seq,
    int32_t          rank_stride_u64,     // e.g. 512 uint64s (4096B)
    const uint64_t*  __restrict__ in_keys,
    int32_t*         __restrict__ out_ids_r0,
    float*           __restrict__ out_vals_r0,
    int32_t          M,
    float            deferred_softcap) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ uint32_t s_seq;
  __shared__ int32_t  s_aborted;
  if (tid == 0) {
    const uint32_t ns = d_seq[0] + 1u;
    d_seq[0]  = ns;
    s_seq     = ns;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t seq  = s_seq;
  const int32_t  slot = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));
  const int32_t  slot_off = slot * W * rank_stride_u64;
  const int32_t  my_off   = slot_off + my_rank * rank_stride_u64;

  // Only Rank 0 needs the final argmax IDs, but all ranks participate in the barrier!
  if (my_rank != 0) {
    uint64_t* dst0 = static_cast<uint64_t*>(peers.inbox[0]) + my_off;
    for (int32_t m = tid; m < M; m += 256) {
      dst0[m] = __ldg(in_keys + m);
    }
    __threadfence_system();
  }
  __syncthreads();

  const int32_t fbase = slot * W * kFlagStrideU32;
  if (tid == 0) {
    if constexpr (USE_P2P) {
      if (my_rank != 0) {
        st_release_sys_u32(peers.flags[0] + fbase + my_rank * kFlagStrideU32, seq);
      } else {
        uint32_t* fl0 = peers.flags[0] + fbase;
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          if (!tp_spin_wait_seq(fl0 + p * kFlagStrideU32, seq, peers.abort_flag)) {
            s_aborted = 1;
            break;
          }
        }
      }
    } else {
      uint32_t* fl = peers.flags[0] + fbase;
      if (my_rank != 0) {
        st_release_sys_u32(fl + my_rank * kFlagStrideU32, seq);
      } else {
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          if (!tp_spin_wait_seq(fl + p * kFlagStrideU32, seq, peers.abort_flag)) {
            s_aborted = 1;
            break;
          }
        }
      }
    }
  }
  __syncthreads();
  if (s_aborted != 0) return;

  if (my_rank == 0) {
    const uint64_t* base_u64 = static_cast<const uint64_t*>(peers.inbox[0]) + slot_off;
    for (int32_t m = tid; m < M; m += 256) {
      uint64_t best = __ldg(in_keys + m);
#pragma unroll
      for (int32_t r = 1; r < W; ++r) {
        const uint64_t kv = ld_cg_u64(base_u64 + r * rank_stride_u64 + m);
        if (kv > best) best = kv;
      }
      const uint32_t ord = static_cast<uint32_t>(best >> 32);
      const uint32_t id  = ~static_cast<uint32_t>(best & 0xFFFFFFFFull);
      float val = glimmer_tc::detail::ordered_u32_to_float(ord);
      if (deferred_softcap > 0.0f) {
        val = deferred_softcap * tanhf(val);
      }
      if (out_ids_r0)  out_ids_r0[m]  = static_cast<int32_t>(id);
      if (out_vals_r0) out_vals_r0[m] = val;
    }
  }
  __syncthreads();
  // Clean 2-way completion ack so back-to-back LM chunks never wrap ch1b!
  if (tid == 0) {
    if constexpr (USE_P2P) {
      if (my_rank == 0) {
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          st_release_sys_u32(peers.flags[p] + fbase, seq);
        }
      } else {
        (void)tp_spin_wait_seq(my_flags_base + fbase, seq, peers.abort_flag);
      }
    } else {
      uint32_t* fl = peers.flags[0] + fbase;
      if (my_rank == 0) {
        st_release_sys_u32(fl, seq);
      } else {
        (void)tp_spin_wait_seq(fl, seq, peers.abort_flag);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 2e. 1-CTA Zero-Host-Sync GPU Broadcast Kernels (Verify Meta & Commit Meta)
//     Used INSIDE pre-captured multi-GPU CUDA Graphs for DFlash-2 / OmniTrie-64!
// -----------------------------------------------------------------------------
template <bool USE_P2P, int32_t W>
__global__ __launch_bounds__(128)
void k_tp_bcast_verify_meta(
    int32_t          my_rank,
    TpPeerPtrs       peers,
    void*            __restrict__ my_inbox,
    uint32_t*        __restrict__ my_flags_base,
    uint32_t*        __restrict__ d_seq,
    const int32_t*   __restrict__ r0_tokens,      // only read on rank 0
    const int32_t*   __restrict__ r0_pos0,        // only read on rank 0
    const uint64_t*  __restrict__ r0_tree_mask,   // only read on rank 0 (may be null)
    const int32_t*   __restrict__ r0_tree_depth,  // only read on rank 0 (may be null)
    int32_t          n_tokens,
    int32_t          is_tree,
    int32_t*         __restrict__ dst_tokens,     // written on ranks 1..W-1
    int32_t*         __restrict__ dst_pos0,       // written on ranks 1..W-1
    uint64_t*        __restrict__ dst_tree_mask,  // written on ranks 1..W-1
    int32_t*         __restrict__ dst_tree_depth) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ uint32_t s_seq;
  __shared__ int32_t  s_aborted;
  if (tid == 0) {
    const uint32_t ns = d_seq[0] + 1u;
    d_seq[0]  = ns;
    s_seq     = ns;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t seq   = s_seq;
  const int32_t  slot  = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));
  const int32_t  fbase = slot * W * kFlagStrideU32;
  const int32_t  n_cl  = (n_tokens < 0) ? 0 : ((n_tokens > kTpMaxTreeNodes) ? kTpMaxTreeNodes : n_tokens);

  __shared__ TpVerifyMetaPkt s_pkt;
  if (my_rank == 0) {
    if (tid == 0) {
      s_pkt.pos0     = (r0_pos0 != nullptr) ? *r0_pos0 : 0;
      s_pkt.n_tokens = n_cl;
      s_pkt.is_tree  = is_tree;
      s_pkt.pad0     = 0;
    }
    if (tid < kTpMaxTreeNodes) {
      s_pkt.tokens[tid]     = (tid < n_cl && r0_tokens != nullptr) ? r0_tokens[tid] : 0;
      s_pkt.tree_mask[tid]  = (is_tree && tid < n_cl && r0_tree_mask != nullptr) ? r0_tree_mask[tid] : 0ULL;
      s_pkt.tree_depth[tid] = (is_tree && tid < n_cl && r0_tree_depth != nullptr) ? r0_tree_depth[tid] : tid;
    }
    __syncthreads();

    constexpr int32_t kPktU4 = static_cast<int32_t>(sizeof(TpVerifyMetaPkt) / sizeof(uint4));
    const uint4* sp4 = reinterpret_cast<const uint4*>(&s_pkt);
    if (tid < kPktU4) {
      const uint4 v = sp4[tid];
      if constexpr (USE_P2P) {
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          uint4* dp4 = reinterpret_cast<uint4*>(static_cast<TpVerifyMetaPkt*>(peers.inbox[p]) + slot);
          dp4[tid] = v;
        }
      } else {
        uint4* dp4 = reinterpret_cast<uint4*>(static_cast<TpVerifyMetaPkt*>(peers.inbox[0]) + slot);
        dp4[tid] = v;
      }
      __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
      if constexpr (USE_P2P) {
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          st_release_sys_u32(peers.flags[p] + fbase, seq);
        }
      } else {
        st_release_sys_u32(peers.flags[0] + fbase, seq);
      }
    }
  } else {
    if (tid == 0) {
      const uint32_t* fp = USE_P2P ? (my_flags_base + fbase) : (peers.flags[0] + fbase);
      if (!tp_spin_wait_seq<!USE_P2P>(fp, seq, peers.abort_flag)) {
        s_aborted = 1;
      }
    }
    __syncthreads();
    if (s_aborted != 0) return;
    constexpr int32_t kPktU4 = static_cast<int32_t>(sizeof(TpVerifyMetaPkt) / sizeof(uint4));
    const uint4* sp4 = reinterpret_cast<const uint4*>(
        static_cast<const TpVerifyMetaPkt*>(USE_P2P ? my_inbox : peers.inbox[0]) + slot);
    uint4* lp4 = reinterpret_cast<uint4*>(&s_pkt);
    if (tid < kPktU4) {
      lp4[tid] = ld_cg_u4(sp4 + tid);
    }
    __syncthreads();
    if (tid == 0 && dst_pos0 != nullptr) {
      *dst_pos0 = s_pkt.pos0;
    }
    if (tid < kTpMaxTreeNodes) {
      if (tid < n_cl && dst_tokens != nullptr) dst_tokens[tid] = s_pkt.tokens[tid];
      if (is_tree && tid < n_cl && dst_tree_mask != nullptr)  dst_tree_mask[tid]  = s_pkt.tree_mask[tid];
      if (is_tree && tid < n_cl && dst_tree_depth != nullptr) dst_tree_depth[tid] = s_pkt.tree_depth[tid];
    }
  }
}

// 1-CTA Zero-Host-Sync Commit Meta Broadcast WITH 2-way peer completion ack (M <= 64!)
// (guarantees back-to-back commit_meta calls NEVER wrap & overwrite an unread ring slot!)
template <bool USE_P2P, int32_t W>
__global__ __launch_bounds__(64)
void k_tp_bcast_commit_meta(
    int32_t         my_rank,
    TpPeerPtrs      peers,
    void*           __restrict__ my_inbox,
    uint32_t*       __restrict__ my_flags_base,
    uint32_t*       __restrict__ d_seq,
    const int32_t*  __restrict__ r0_prev_pos0,
    const int32_t*  __restrict__ r0_n_committed,
    const int32_t*  __restrict__ r0_tree_indices,
    int32_t         has_tree_indices,
    int32_t*        __restrict__ dst_prev_pos0,
    int32_t*        __restrict__ dst_n_committed,
    int32_t*        __restrict__ dst_tree_indices) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ uint32_t s_seq;
  __shared__ int32_t  s_aborted;
  if (tid == 0) {
    const uint32_t ns = d_seq[0] + 1u;
    d_seq[0]  = ns;
    s_seq     = ns;
    s_aborted = 0;
  }
  __syncthreads();
  const uint32_t seq   = s_seq;
  const int32_t  slot  = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));
  const int32_t  fbase = slot * W * kFlagStrideU32;

  __shared__ TpCommitMetaPkt s_pkt;
  if (my_rank == 0) {
    if (tid == 0) {
      s_pkt.prev_pos0        = (r0_prev_pos0 != nullptr) ? *r0_prev_pos0 : 0;
      s_pkt.n_committed      = (r0_n_committed != nullptr) ? *r0_n_committed : 0;
      s_pkt.has_tree_indices = has_tree_indices;
      s_pkt.pad0             = 0;
    }
    if (tid < kTpMaxTreeNodes) {
      s_pkt.tree_indices[tid] =
          (has_tree_indices && r0_tree_indices != nullptr) ? r0_tree_indices[tid] : tid;
    }
    __syncthreads();

    constexpr int32_t kPktU4 = static_cast<int32_t>(sizeof(TpCommitMetaPkt) / sizeof(uint4));
    const uint4* sp4 = reinterpret_cast<const uint4*>(&s_pkt);
    if (tid < kPktU4) {
      const uint4 v = sp4[tid];
      if constexpr (USE_P2P) {
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          uint4* dp4 = reinterpret_cast<uint4*>(static_cast<TpCommitMetaPkt*>(peers.inbox[p]) + slot);
          dp4[tid] = v;
        }
      } else {
        uint4* dp4 = reinterpret_cast<uint4*>(static_cast<TpCommitMetaPkt*>(peers.inbox[0]) + slot);
        dp4[tid] = v;
      }
      __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
      if constexpr (USE_P2P) {
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          st_release_sys_u32(peers.flags[p] + fbase, seq);
        }
        uint32_t* fl0 = my_flags_base + fbase;
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          if (!tp_spin_wait_seq<false>(fl0 + p * kFlagStrideU32, seq, peers.abort_flag)) {
            break;
          }
        }
      } else {
        uint32_t* fl = peers.flags[0] + fbase;
        st_release_sys_u32(fl, seq);
#pragma unroll
        for (int32_t p = 1; p < W; ++p) {
          if (!tp_spin_wait_seq<true>(fl + p * kFlagStrideU32, seq, peers.abort_flag)) {
            break;
          }
        }
      }
    }
  } else {
    if (tid == 0) {
      const uint32_t* fp = USE_P2P ? (my_flags_base + fbase) : (peers.flags[0] + fbase);
      if (!tp_spin_wait_seq<!USE_P2P>(fp, seq, peers.abort_flag)) {
        s_aborted = 1;
      }
    }
    __syncthreads();
    if (s_aborted != 0) return;
    constexpr int32_t kPktU4 = static_cast<int32_t>(sizeof(TpCommitMetaPkt) / sizeof(uint4));
    const uint4* sp4 = reinterpret_cast<const uint4*>(
        static_cast<const TpCommitMetaPkt*>(USE_P2P ? my_inbox : peers.inbox[0]) + slot);
    uint4* lp4 = reinterpret_cast<uint4*>(&s_pkt);
    if (tid < kPktU4) {
      lp4[tid] = ld_cg_u4(sp4 + tid);
    }
    __syncthreads();
    if (tid == 0) {
      // Ack back to Rank 0 AFTER all 64 threads finished consuming slot `slot`!
      uint32_t* ack_p = peers.flags[0] + fbase + my_rank * kFlagStrideU32;
      st_release_sys_u32(ack_p, seq);
      if (dst_prev_pos0)   *dst_prev_pos0   = s_pkt.prev_pos0;
      if (dst_n_committed) *dst_n_committed = s_pkt.n_committed;
    }
    if (tid < kTpMaxTreeNodes && has_tree_indices && dst_tree_indices != nullptr) {
      dst_tree_indices[tid] = s_pkt.tree_indices[tid];
    }
  }
}

// Pack local FusedArgmaxLMHead (post-softcap val, global_id) -> monotonic uint64 key
// Canonicalizes -0.0f -> +0.0f so exact float ties across TP shards break strictly to smaller global token ID!
__global__ __launch_bounds__(64)
void k_tp_pack_argmax_keys_u64(
    const float*   __restrict__ vals,
    const int32_t* __restrict__ global_ids,
    uint64_t*      __restrict__ out_keys,
    int32_t                     M) {
  const int32_t m = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;
  float v = __ldg(vals + m);
  if (v == 0.0f) v = 0.0f;
  const uint32_t gid = static_cast<uint32_t>(__ldg(global_ids + m));
  out_keys[m] = glimmer_tc::detail::mk_argmax_key(v, gid);
}

// Coalesced scatter of [M, V_local] FP32 shard into Rank 0's [M, V_full] at col v_offset
__global__ __launch_bounds__(256)
void k_tp_scatter_logits_f32(
    const float* __restrict__ src_local,   // [M, V_local]
    float*       __restrict__ dst_full_r0, // [M, V_full] (P2P or pinned)
    int32_t                   M,
    int32_t                   V_local,
    int32_t                   v_offset,
    int32_t                   V_full) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t v4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t n4 = V_local >> 2;
  if (m >= M || v4 >= n4) return;
  const uint4* sp = reinterpret_cast<const uint4*>(src_local + static_cast<int64_t>(m) * V_local);
  uint4* dp = reinterpret_cast<uint4*>(dst_full_r0 + static_cast<int64_t>(m) * V_full + v_offset);
  dp[v4] = __ldg(sp + v4);
}

// Fast tie-consistent argmax over materialized [M, V] FP32 logits (smallest idx wins ties)
__global__ __launch_bounds__(256)
void k_tp_argmax_f32(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    float*       __restrict__ out_vals,
    int32_t                   M,
    int32_t                   V) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const float* row = logits + static_cast<int64_t>(m) * V;
  float   bv = -1e38f;
  int32_t bi = 0;
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < V; j += 256) {
    const float v = __ldg(row + j);
    if (v > bv || (v == bv && j < bi)) { bv = v; bi = j; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float   sv[8];
  __shared__ int32_t si[8];
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    bv = (lane < 8) ? sv[lane] : -1e38f;
    bi = (lane < 8) ? si[lane] : 0;
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      if (out_ids)  out_ids[m]  = bi;
      if (out_vals) out_vals[m] = bv;
    }
  }
}

// =============================================================================
// 3. Dynamic-A4 Global-amax Quantizer (Bit-Exact with TP=1!) & 256-Padded Alloc
// =============================================================================

inline cudaError_t alloc_nvfp4_act_tp256(int32_t max_M, int32_t K, glimmer_tc::Nvfp4ActMatrix* out) {
  *out = glimmer_tc::Nvfp4ActMatrix{};
  out->M     = max_M;
  out->K     = K;
  out->K_pad = (K + 255) & ~255;  // 256-aligned so TMA-2D scale stride (K_pad>>4) % 16 == 0!
  const size_t qb = static_cast<size_t>(max_M) * static_cast<size_t>(out->K_pad >> 1);
  const size_t sb = static_cast<size_t>(max_M) * static_cast<size_t>(out->K_pad >> 4);
  const size_t s2b = static_cast<size_t>(max_M) * sizeof(float);
  cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&out->q), qb);
  if (err != cudaSuccess) return err;
  err = cudaMalloc(reinterpret_cast<void**>(&out->sc), sb);
  if (err != cudaSuccess) { glimmer_tc::free_nvfp4_act(out); return err; }
  err = cudaMalloc(reinterpret_cast<void**>(&out->s2), s2b);
  if (err != cudaSuccess) { glimmer_tc::free_nvfp4_act(out); return err; }
  (void)cudaMemset(out->q, 0, qb);
  (void)cudaMemset(out->sc, 0, sb);
  (void)cudaMemset(out->s2, 0, s2b);
  (void)cudaStreamSynchronize(nullptr);
  return cudaSuccess;
}

// Compute per-row local abs-max over [M, K_local] BF16 (0B spills!)
__global__ __launch_bounds__(256, 4)
void k_tp_row_amax_bf16(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ out_amax,
    int32_t                           M,
    int32_t                           K_local) {
  GLIMMER_PDL_WAIT();
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t n_u4  = K_local >> 3;  // 8 BF16s per uint4
  const uint4*  row4  = reinterpret_cast<const uint4*>(src + static_cast<size_t>(m) * K_local);

  float mx = 0.0f;
  for (int32_t i = tid; i < n_u4; i += 256) {
    const uint4 u = __ldg(row4 + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(b2[k]);
      mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  mx = glimmer_attn::warp_reduce_max(mx);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_w[tid] : 0.0f;
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    if (tid == 0) out_amax[m] = v;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Quantize [M, K_local] BF16 -> NVFP4 using global per-row amax[m] (100% bit-exact with TP=1!)
__global__ __launch_bounds__(256, 4)
void k_tp_quant_bf16_to_nvfp4_given_amax(
    const __nv_bfloat16*        __restrict__ src,
    const float*                __restrict__ d_global_amax,
    glimmer_tc::Nvfp4ActMatrix               dst,
    int32_t                                  M,
    int32_t                                  K_local) {
  GLIMMER_PDL_WAIT();
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t nb16     = K_local >> 4;
  const int32_t nb16_pad = dst.K_pad >> 4;

  const float am     = fmaxf(__ldg(d_global_amax + m), 1.0e-12f);
  const float inv_s2 = glimmer_tc::kNvfp4GlobalDenom / am;
  if (tid == 0) {
    dst.s2[m] = am * (1.0f / glimmer_tc::kNvfp4GlobalDenom);
  }

  const __nv_bfloat16* row = src + static_cast<size_t>(m) * K_local;
  uint2*   dst_q8 = reinterpret_cast<uint2*>(dst.q + static_cast<size_t>(m) * (dst.K_pad >> 1));
  uint8_t* dst_sc = dst.sc + static_cast<size_t>(m) * nb16_pad;

  for (int32_t b16 = tid; b16 < nb16_pad; b16 += 256) {
    if (b16 < nb16) {
      float v[16];
      glimmer_tc::detail::load16_as_f32(row + (b16 << 4), v);
      uint2   q0;
      uint8_t sc8;
      glimmer_tc::detail::quant_block16_nvfp4(v, inv_s2, q0, sc8);
      dst_q8[b16] = q0;
      dst_sc[b16] = sc8;
    } else {
      dst_q8[b16] = make_uint2(0u, 0u);
      dst_sc[b16] = 0u;
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// =============================================================================
// 4. Optional Dynamic NCCL Loader (`dlopen("libnccl.so.2")`) for A/B Bench
// =============================================================================

struct TpNcclApi {
  using ncclComm_t = void*;
  enum ncclResult_t : int { ncclSuccess = 0 };
  enum ncclDataType_t : int { ncclFloat32 = 7, ncclBfloat16 = 9 };
  enum ncclRedOp_t : int { ncclSum = 0, ncclMax = 2 };

  void* handle = nullptr;
  ncclResult_t (*commInitAll)(ncclComm_t*, int, const int*) = nullptr;
  ncclResult_t (*commDestroy)(ncclComm_t) = nullptr;
  ncclResult_t (*allReduce)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t) = nullptr;
  ncclResult_t (*groupStart)() = nullptr;
  ncclResult_t (*groupEnd)() = nullptr;

  bool load() {
    if (handle != nullptr) return true;
    const char* cands[] = {
        "libnccl.so.2",
        "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
        "/usr/local/cuda/lib64/libnccl.so.2",
        "/usr/lib/aarch64-linux-gnu/libnccl.so.2",
    };
    for (const char* p : cands) {
      handle = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
      if (handle != nullptr) break;
    }
    if (!handle) return false;
    commInitAll = reinterpret_cast<decltype(commInitAll)>(dlsym(handle, "ncclCommInitAll"));
    commDestroy = reinterpret_cast<decltype(commDestroy)>(dlsym(handle, "ncclCommDestroy"));
    allReduce   = reinterpret_cast<decltype(allReduce)>(dlsym(handle, "ncclAllReduce"));
    groupStart  = reinterpret_cast<decltype(groupStart)>(dlsym(handle, "ncclGroupStart"));
    groupEnd    = reinterpret_cast<decltype(groupEnd)>(dlsym(handle, "ncclGroupEnd"));
    if (!commInitAll || !commDestroy || !allReduce || !groupStart || !groupEnd) {
      dlclose(handle);
      handle = nullptr;
      return false;
    }
    return true;
  }

  void unload() {
    if (handle) { dlclose(handle); handle = nullptr; }
    commInitAll = nullptr; commDestroy = nullptr; allReduce = nullptr;
    groupStart = nullptr; groupEnd = nullptr;
  }
};

// Simple FP32->BF16 conversion kernel after NCCL/Host FP32 AllReduce
__global__ __launch_bounds__(256)
void k_tp_f32_to_bf16(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t                     n) {
  const int32_t i4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i4 * 4 + 3 < n) {
    const float4 f = __ldg(reinterpret_cast<const float4*>(src) + i4);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(f.x, f.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(f.z, f.w);
    uint2 pk;
    memcpy(&pk.x, &b01, sizeof(uint32_t));
    memcpy(&pk.y, &b23, sizeof(uint32_t));
    reinterpret_cast<uint2*>(dst)[i4] = pk;
  } else {
    for (int32_t k = 0; k < 4; ++k) {
      const int32_t idx = i4 * 4 + k;
      if (idx < n) dst[idx] = __float2bfloat16_rn(__ldg(src + idx));
    }
  }
}

// =============================================================================
// 5. GlimmerTpComm — Multi-Channel AllReduce / Broadcast / Gather Transport
// =============================================================================

struct GlimmerTpComm {
  int32_t         tp_size          = 1;
  int32_t         dev_ids[kMaxTp]{};
  TpTransportMode mode             = TP_TRANS_NONE;
  bool            p2p_mesh_full    = false;
  bool            ar_bf16_wire     = false;
  int32_t         ar_ctas_small    = kArCtasSmall;
  int32_t         ar_ctas_large    = kArCtasLarge;
  bool            initialized      = false;

  // Channel 0a (M <= 4, kArCtasSmall=8) & Channel 0b (M > 4, kArCtasLarge=16 / Sharp-L3)
  size_t          ch0a_rank_bytes  = 0;
  size_t          ch0a_slot_bytes  = 0;
  size_t          ch0b_rank_bytes  = 0;
  size_t          ch0b_slot_bytes  = 0;
  TpPeerPtrs      ch0a_peers{};
  TpPeerPtrs      ch0b_peers{};
  uint32_t*       d_ch0a_seq[kMaxTp]{};
  uint32_t*       d_ch0b_seq[kMaxTp]{};

  // Sharp-on-Xeon-L3 state (pinned Socket-0 AVX-512 threads reducing Channel 0b in L3!)
  bool            sharp_l3_enabled       = false;
  bool            sharp_has_avx512       = false;
  int32_t         sharp_n_ctas           = 8;
  int32_t         sharp_min_m            = kArMaxSmallM + 1;  // default M >= 5 (M=16 DF2, B>=8, Prefill)
  size_t          ch0b_out_slot_bytes    = 0;
  void*           h_ch0b_sharp_out       = nullptr;  // Host ptr [kRingSlots][kArChunkM * kTpHidden * 2]
  void*           ch0b_sharp_out         = nullptr;  // Device-mapped ptr via cudaHostGetDevicePointer
  uint32_t*       h_ch0b_sharp_out_flags = nullptr;  // Host ptr [kRingSlots][kMaxArCtas * kFlagStrideU32]
  uint32_t*       ch0b_sharp_out_flags   = nullptr;  // Device-mapped ptr
  uint32_t*       h_ch0b_sharp_meta      = nullptr;  // Host ptr [kRingSlots][kMaxArCtas * kFlagStrideU32]
  uint32_t*       ch0b_sharp_meta        = nullptr;  // Device-mapped ptr
  std::atomic<bool> sharp_stop{false};
  std::thread     sharp_threads[kMaxSharpCtas];

  // Host pointers for non-P2P mapped pinned comm buffers (distinct from device-mapped ptrs!)
  void*           h_ch0a_inbox           = nullptr;
  uint32_t*       h_ch0a_flags           = nullptr;
  void*           h_ch0b_inbox           = nullptr;
  uint32_t*       h_ch0b_flags           = nullptr;
  void*           h_ch1a_inbox           = nullptr;
  uint32_t*       h_ch1a_flags           = nullptr;
  void*           h_ch1b_inbox           = nullptr;
  uint32_t*       h_ch1b_flags           = nullptr;
  void*           h_ch2a_inbox           = nullptr;
  uint32_t*       h_ch2a_flags           = nullptr;
  void*           h_ch2b_inbox           = nullptr;
  uint32_t*       h_ch2b_flags           = nullptr;

  // Shared mapped abort flag visible to ALL GPUs & Sharp host threads (bounded spin escape!)
  uint32_t*       h_abort_flag           = nullptr;
  uint32_t*       d_abort_flag           = nullptr;

  // Channel 1a (Max-f32 for dynamic A4 s2, 1 CTA) & Channel 1b (Max-u64 for LM argmax, 1 CTA)
  static constexpr int32_t kCh1MaxStrideF32 = 1024;
  static constexpr int32_t kCh1MaxStrideU64 = 512;
  TpPeerPtrs      ch1a_peers{};
  TpPeerPtrs      ch1b_peers{};
  uint32_t*       d_ch1a_seq[kMaxTp]{};
  uint32_t*       d_ch1b_seq[kMaxTp]{};

  // Channel 2a (Verify Meta Bcast, 1 CTA) & Channel 2b (Commit Meta Bcast, 1 CTA)
  TpPeerPtrs      ch2a_peers{};
  TpPeerPtrs      ch2b_peers{};
  uint32_t*       d_ch2a_seq[kMaxTp]{};
  uint32_t*       d_ch2b_seq[kMaxTp]{};

  // Shared pinned logit staging for non-P2P scatter [32, V] (allocated lazily if needed)
  float*          h_pinned_logits_stage = nullptr;
  float*          d_pinned_logits_stage = nullptr;

  // Optional NCCL state
  TpNcclApi       nccl_api{};
  TpNcclApi::ncclComm_t nccl_comms[kMaxTp]{};
  bool            nccl_ready = false;

  // Telemetry counters
  std::atomic<uint64_t> ar_calls{0};
  std::atomic<uint64_t> ar_bytes{0};
  double                ar_ms_est = 0.0;

  void signal_abort() noexcept {
    if (h_abort_flag != nullptr) {
      reinterpret_cast<std::atomic<uint32_t>*>(h_abort_flag)->store(1u, std::memory_order_release);
    }
  }

  void clear_abort() noexcept {
    if (h_abort_flag != nullptr) {
      reinterpret_cast<std::atomic<uint32_t>*>(h_abort_flag)->store(0u, std::memory_order_release);
    }
  }

  bool is_aborted() const noexcept {
    return h_abort_flag != nullptr &&
           reinterpret_cast<const std::atomic<uint32_t>*>(h_abort_flag)->load(std::memory_order_acquire) != 0u;
  }

  bool init(int32_t W, const int32_t* devs) {
    destroy();
    if (W != 2 && W != 4 && W != 8) return false;
    tp_size = W;
    for (int32_t r = 0; r < W; ++r) dev_ids[r] = devs[r];

    // Check env overrides (finalized after transport selection: FP32 opt-in via NEUTR_TP_AR_FP32=1,
    // BF16 wire controlled via NEUTR_TP_AR_BF16!)
    const char* ev_bf16 = std::getenv("NEUTR_TP_AR_BF16");
    const char* ev_fp32 = std::getenv("NEUTR_TP_AR_FP32");
    ar_bf16_wire = true;
    ar_ctas_small = kArCtasSmall;
    ar_ctas_large = (W == 2) ? kArCtasLarge : 8;
    if (const char* ev = std::getenv("NEUTR_TP_AR_CTAS_SMALL")) {
      const int v = std::atoi(ev);
      if (v >= 1 && v <= kMaxArCtas) ar_ctas_small = v;
    }
    if (const char* ev = std::getenv("NEUTR_TP_AR_CTAS_LARGE")) {
      const int v = std::atoi(ev);
      if (v >= 1 && v <= kMaxArCtas) ar_ctas_large = v;
    }

    // Probe full-mesh CUDA P2P
    p2p_mesh_full = true;
    for (int32_t i = 0; i < W && p2p_mesh_full; ++i) {
      for (int32_t j = 0; j < W; ++j) {
        if (i == j) continue;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, dev_ids[i], dev_ids[j]) != cudaSuccess || can == 0) {
          p2p_mesh_full = false;
          break;
        }
      }
    }
    if (p2p_mesh_full) {
      for (int32_t i = 0; i < W; ++i) {
        (void)cudaSetDevice(dev_ids[i]);
        for (int32_t j = 0; j < W; ++j) {
          if (i == j) continue;
          cudaError_t ce = cudaDeviceEnablePeerAccess(dev_ids[j], 0);
          if (ce != cudaSuccess && ce != cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            p2p_mesh_full = false;
            break;
          }
          if (ce == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        }
      }
    }

    // Select transport mode (prefer P2P_PUSH on direct peer mesh, else PINNED_ZC)
    mode = p2p_mesh_full ? TP_TRANS_P2P_PUSH : TP_TRANS_PINNED_ZC;
    if (const char* tr = std::getenv("NEUTR_TP_TRANSPORT")) {
      if (std::strcmp(tr, "p2p") == 0 && p2p_mesh_full) mode = TP_TRANS_P2P_PUSH;
      else if (std::strcmp(tr, "pinned") == 0)                 mode = TP_TRANS_PINNED_ZC;
      else if (std::strcmp(tr, "nccl") == 0)                   mode = TP_TRANS_NCCL;
      else if (std::strcmp(tr, "host") == 0)                   mode = TP_TRANS_HOST;
    }

    if (mode == TP_TRANS_NCCL) {
      if (nccl_api.load() &&
          nccl_api.commInitAll(nccl_comms, W, dev_ids) == TpNcclApi::ncclSuccess) {
        nccl_ready = true;
      } else {
        std::fprintf(stderr, "[glimmer-tp] NCCL requested but unavailable; falling back to %s\n",
                     p2p_mesh_full ? "P2P_PUSH" : "PINNED_ZC");
        mode = p2p_mesh_full ? TP_TRANS_P2P_PUSH : TP_TRANS_PINNED_ZC;
      }
    }

    ar_bf16_wire = (ev_bf16 != nullptr) ? (std::atoi(ev_bf16) != 0) : true;
    if (ev_fp32 != nullptr && std::atoi(ev_fp32) != 0) {
      ar_bf16_wire = false;
    }

    // Allocate device sequence counters on every rank
    for (int32_t r = 0; r < W; ++r) {
      (void)cudaSetDevice(dev_ids[r]);
      if (cudaMalloc(reinterpret_cast<void**>(&d_ch0a_seq[r]), kMaxArCtas * sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&d_ch0b_seq[r]), kMaxArCtas * sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&d_ch1a_seq[r]), sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&d_ch1b_seq[r]), sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&d_ch2a_seq[r]), sizeof(uint32_t)) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&d_ch2b_seq[r]), sizeof(uint32_t)) != cudaSuccess) {
        destroy();
        return false;
      }
      (void)cudaMemset(d_ch0a_seq[r], 0, kMaxArCtas * sizeof(uint32_t));
      (void)cudaMemset(d_ch0b_seq[r], 0, kMaxArCtas * sizeof(uint32_t));
      (void)cudaMemset(d_ch1a_seq[r], 0, sizeof(uint32_t));
      (void)cudaMemset(d_ch1b_seq[r], 0, sizeof(uint32_t));
      (void)cudaMemset(d_ch2a_seq[r], 0, sizeof(uint32_t));
      (void)cudaMemset(d_ch2b_seq[r], 0, sizeof(uint32_t));
      (void)cudaStreamSynchronize(nullptr);
    }

    // Allocate shared mapped abort flag visible to ALL ranks and host Sharp threads
    (void)cudaSetDevice(dev_ids[0]);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_abort_flag), sizeof(uint32_t) * kFlagStrideU32,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_abort_flag), h_abort_flag, 0) != cudaSuccess) {
      destroy();
      return false;
    }
    std::memset(h_abort_flag, 0, sizeof(uint32_t) * kFlagStrideU32);

    // Always allocate FP32-sized inboxes so wire mode can be toggled at runtime if needed!
    ch0a_rank_bytes = static_cast<size_t>(kArMaxSmallM) * kTpHidden * sizeof(float);
    ch0a_slot_bytes = static_cast<size_t>(W) * ch0a_rank_bytes;
    ch0b_rank_bytes = static_cast<size_t>(kArChunkM) * kTpHidden * sizeof(float);
    ch0b_slot_bytes = static_cast<size_t>(W) * ch0b_rank_bytes;

    const size_t ch0a_tot = static_cast<size_t>(kRingSlots) * ch0a_slot_bytes;
    const size_t ch0b_tot = static_cast<size_t>(kRingSlots) * ch0b_slot_bytes;
    const size_t ch0a_fl  = static_cast<size_t>(kRingSlots) * W * kMaxArCtas * kFlagStrideU32 * sizeof(uint32_t);
    const size_t ch0b_fl  = static_cast<size_t>(kRingSlots) * W * kMaxArCtas * kFlagStrideU32 * sizeof(uint32_t);

    const size_t ch1a_tot = static_cast<size_t>(kRingSlots) * W * kCh1MaxStrideF32 * sizeof(float);
    const size_t ch1b_tot = static_cast<size_t>(kRingSlots) * W * kCh1MaxStrideU64 * sizeof(uint64_t);
    const size_t ch1_fl   = static_cast<size_t>(kRingSlots) * W * kFlagStrideU32 * sizeof(uint32_t);

    const size_t ch2a_tot = static_cast<size_t>(kRingSlots) * sizeof(TpVerifyMetaPkt);
    const size_t ch2b_tot = static_cast<size_t>(kRingSlots) * sizeof(TpCommitMetaPkt);
    // 64B-strided per-rank slots on ch2 so k_tp_bcast_commit_meta supports 2-way peer acks!
    const size_t ch2_fl   = static_cast<size_t>(kRingSlots) * W * kFlagStrideU32 * sizeof(uint32_t);

    const bool alloc_p2p = p2p_mesh_full && (mode == TP_TRANS_P2P_PUSH || mode == TP_TRANS_NCCL);
    if (alloc_p2p) {
      for (int32_t r = 0; r < W; ++r) {
        (void)cudaSetDevice(dev_ids[r]);
        if (cudaMalloc(reinterpret_cast<void**>(&ch0a_peers.inbox[r]), ch0a_tot) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch0a_peers.flags[r]), ch0a_fl)  != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch0b_peers.inbox[r]), ch0b_tot) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch0b_peers.flags[r]), ch0b_fl)  != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch1a_peers.inbox[r]), ch1a_tot) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch1a_peers.flags[r]), ch1_fl)   != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch1b_peers.inbox[r]), ch1b_tot) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch1b_peers.flags[r]), ch1_fl)   != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch2a_peers.inbox[r]), ch2a_tot) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch2a_peers.flags[r]), ch2_fl)   != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch2b_peers.inbox[r]), ch2b_tot) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ch2b_peers.flags[r]), ch2_fl)   != cudaSuccess) {
          destroy();
          return false;
        }
        (void)cudaMemset(ch0a_peers.flags[r], 0, ch0a_fl);
        (void)cudaMemset(ch0b_peers.flags[r], 0, ch0b_fl);
        (void)cudaMemset(ch1a_peers.flags[r], 0, ch1_fl);
        (void)cudaMemset(ch1b_peers.flags[r], 0, ch1_fl);
        (void)cudaMemset(ch2a_peers.flags[r], 0, ch2_fl);
        (void)cudaMemset(ch2b_peers.flags[r], 0, ch2_fl);
        (void)cudaStreamSynchronize(nullptr);
      }
    } else {
      // Single host-pinned mapped & portable allocation visible to ALL GPUs via cudaHostGetDevicePointer!
      // Run first-touch on a NUMA-0 core discovered from sysfs so pages land on Socket-0 L3/DRAM!
      (void)cudaSetDevice(dev_ids[0]);
      const std::vector<int> numa0_cores = sharp_discover_numa0_cores();
      const int touch_core = numa0_cores[std::min<size_t>(numa0_cores.size() - 1, 4u)];
      auto alloc_pin_mapped = [&](auto*& h_ptr, auto*& d_ptr, size_t nbytes) -> bool {
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_ptr), nbytes,
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
          return false;
        }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ptr), h_ptr, 0) != cudaSuccess) {
          cudaFreeHost(h_ptr);
          h_ptr = nullptr;
          d_ptr = nullptr;
          return false;
        }
        std::thread([&]() {
          sharp_pin_thread_core(touch_core);
          std::memset(h_ptr, 0, nbytes);  // fault physical pages onto NUMA Node 0!
        }).join();
        return true;
      };
      if (!alloc_pin_mapped(h_ch0a_inbox, ch0a_peers.inbox[0], ch0a_tot) ||
          !alloc_pin_mapped(h_ch0a_flags, ch0a_peers.flags[0], ch0a_fl)  ||
          !alloc_pin_mapped(h_ch0b_inbox, ch0b_peers.inbox[0], ch0b_tot) ||
          !alloc_pin_mapped(h_ch0b_flags, ch0b_peers.flags[0], ch0b_fl)  ||
          !alloc_pin_mapped(h_ch1a_inbox, ch1a_peers.inbox[0], ch1a_tot) ||
          !alloc_pin_mapped(h_ch1a_flags, ch1a_peers.flags[0], ch1_fl)   ||
          !alloc_pin_mapped(h_ch1b_inbox, ch1b_peers.inbox[0], ch1b_tot) ||
          !alloc_pin_mapped(h_ch1b_flags, ch1b_peers.flags[0], ch1_fl)   ||
          !alloc_pin_mapped(h_ch2a_inbox, ch2a_peers.inbox[0], ch2a_tot) ||
          !alloc_pin_mapped(h_ch2a_flags, ch2a_peers.flags[0], ch2_fl)   ||
          !alloc_pin_mapped(h_ch2b_inbox, ch2b_peers.inbox[0], ch2b_tot) ||
          !alloc_pin_mapped(h_ch2b_flags, ch2b_peers.flags[0], ch2_fl)) {
        destroy();
        return false;
      }
      for (int32_t r = 1; r < W; ++r) {
        ch0a_peers.inbox[r] = ch0a_peers.inbox[0]; ch0a_peers.flags[r] = ch0a_peers.flags[0];
        ch0b_peers.inbox[r] = ch0b_peers.inbox[0]; ch0b_peers.flags[r] = ch0b_peers.flags[0];
        ch1a_peers.inbox[r] = ch1a_peers.inbox[0]; ch1a_peers.flags[r] = ch1a_peers.flags[0];
        ch1b_peers.inbox[r] = ch1b_peers.inbox[0]; ch1b_peers.flags[r] = ch1b_peers.flags[0];
        ch2a_peers.inbox[r] = ch2a_peers.inbox[0]; ch2a_peers.flags[r] = ch2a_peers.flags[0];
        ch2b_peers.inbox[r] = ch2b_peers.inbox[0]; ch2b_peers.flags[r] = ch2b_peers.flags[0];
      }

      // Optional Sharp-on-Xeon-L3 (auto-enabled on x86_64 AVX-512 when W >= 4 & PINNED_ZC!)
      sharp_has_avx512 = sharp_cpu_has_avx512();
      int sharp_env = -1;
      if (const char* ev = std::getenv("NEUTR_TP_SHARP_L3")) sharp_env = std::atoi(ev);
      const bool want_sharp =
          (mode == TP_TRANS_PINNED_ZC) &&
          ((sharp_env > 0) || (sharp_env < 0 && sharp_has_avx512 && W >= 4));
      if (want_sharp) {
        const int32_t hw_thr = static_cast<int32_t>(std::thread::hardware_concurrency());
        const int32_t auto_sharp = std::min<int32_t>(kMaxSharpCtas, std::max<int32_t>(4, hw_thr / 4));
        sharp_n_ctas = auto_sharp;
        if (const char* ev = std::getenv("NEUTR_TP_SHARP_CTAS")) {
          const int v = std::atoi(ev);
          if (v >= 1 && v <= kMaxSharpCtas) sharp_n_ctas = v;
        }
        sharp_min_m = (sharp_env >= 2) ? 1 : (kArMaxSmallM + 1);
        if (const char* ev = std::getenv("NEUTR_TP_SHARP_MIN_M")) {
          const int v = std::atoi(ev);
          if (v >= 1 && v <= kArChunkM) sharp_min_m = v;
        }
        ch0b_out_slot_bytes = static_cast<size_t>(kArChunkM) * kTpHidden * sizeof(__nv_bfloat16);
        const size_t out_tot   = static_cast<size_t>(kRingSlots) * ch0b_out_slot_bytes;
        const size_t out_fl_b  = static_cast<size_t>(kRingSlots) * kMaxArCtas * kFlagStrideU32 * sizeof(uint32_t);
        if (!alloc_pin_mapped(h_ch0b_sharp_out, ch0b_sharp_out, out_tot) ||
            !alloc_pin_mapped(h_ch0b_sharp_out_flags, ch0b_sharp_out_flags, out_fl_b) ||
            !alloc_pin_mapped(h_ch0b_sharp_meta, ch0b_sharp_meta, out_fl_b)) {
          destroy();
          return false;
        }
        // Select NUMA-0 core IDs dynamically (skipping 0..3 when enough NUMA-0 cores exist)
        const size_t base_off = (numa0_cores.size() >= static_cast<size_t>(sharp_n_ctas) + 4u) ? 4u : 0u;
        sharp_stop.store(false, std::memory_order_release);
        for (int32_t cta = 0; cta < sharp_n_ctas; ++cta) {
          const int pin_core = numa0_cores[(base_off + static_cast<size_t>(cta)) % numa0_cores.size()];
          sharp_threads[cta] = std::thread([this, cta, pin_core]() {
            sharp_pin_thread_core(pin_core);
            const int32_t W_loc       = tp_size;
            const int32_t n_ctas_loc  = sharp_n_ctas;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
            const bool    use_avx512  = sharp_has_avx512;
#endif
            const uint8_t* in_base    = static_cast<const uint8_t*>(h_ch0b_inbox);
            uint8_t*       out_base   = static_cast<uint8_t*>(h_ch0b_sharp_out);
            const auto*    in_fl_base = reinterpret_cast<const std::atomic<uint32_t>*>(h_ch0b_flags);
            auto*          out_fl_base = reinterpret_cast<std::atomic<uint32_t>*>(h_ch0b_sharp_out_flags);
            const auto*    meta_base  = reinterpret_cast<const std::atomic<uint32_t>*>(h_ch0b_sharp_meta);
            const auto*    abort_atom = reinterpret_cast<const std::atomic<uint32_t>*>(h_abort_flag);

            uint32_t seq = 1u;
            for (;;) {
              const int32_t slot = static_cast<int32_t>(seq & static_cast<uint32_t>(kRingMask));
              const int32_t fl_slot_off = slot * W_loc * kMaxArCtas * kFlagStrideU32;
              const int32_t meta_idx    = (slot * kMaxArCtas + cta) * kFlagStrideU32;

              // Wait wraparound-safely for all W GPUs to release in_flags[slot][r][cta] >= seq
              int32_t idle_spins = 0;
              for (;;) {
                bool all_ready = true;
                for (int32_t r = 0; r < W_loc; ++r) {
                  const uint32_t obs = in_fl_base[fl_slot_off + (r * kMaxArCtas + cta) * kFlagStrideU32]
                                           .load(std::memory_order_acquire);
                  if (!tp_seq_reached(obs, seq)) {
                    all_ready = false;
                    break;
                  }
                }
                if (all_ready) break;
                if (sharp_stop.load(std::memory_order_acquire) ||
                    (abort_atom != nullptr && abort_atom->load(std::memory_order_acquire) != 0u)) {
                  return;
                }
                if (idle_spins < 150000) {
                  ++idle_spins;
#if defined(__x86_64__) || defined(_M_X64)
                  _mm_pause();
#elif defined(__aarch64__)
                  asm volatile("yield" ::: "memory");
#endif
                } else {
                  std::this_thread::sleep_for(std::chrono::microseconds(25));
                }
              }

              const uint32_t meta        = meta_base[meta_idx].load(std::memory_order_acquire);
              const int32_t  total_elems = static_cast<int32_t>(meta >> 1);
              const bool     is_fp32     = (meta & 1u) != 0u;
              const int32_t  out_vec_tot = total_elems >> 3;
              const int32_t  e_beg       = ((out_vec_tot * cta) / n_ctas_loc) << 3;
              const int32_t  e_end       = ((out_vec_tot * (cta + 1)) / n_ctas_loc) << 3;

              const uint8_t* slot_in  = in_base + static_cast<size_t>(slot) * ch0b_slot_bytes;
              uint16_t*      slot_out = reinterpret_cast<uint16_t*>(
                  out_base + static_cast<size_t>(slot) * ch0b_out_slot_bytes);

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
              if (use_avx512) {
                sharp_reduce_slice_avx512(slot_in, ch0b_rank_bytes, slot_out, W_loc, is_fp32, e_beg, e_end);
              } else
#endif
              {
                sharp_reduce_slice_scalar(slot_in, ch0b_rank_bytes, slot_out, W_loc, is_fp32, e_beg, e_end);
              }

              out_fl_base[meta_idx].store(seq, std::memory_order_release);
              ++seq;
            }
          });
        }
        sharp_l3_enabled = true;
      }
    }

    ch0a_peers.abort_flag = d_abort_flag;
    ch0b_peers.abort_flag = d_abort_flag;
    ch1a_peers.abort_flag = d_abort_flag;
    ch1b_peers.abort_flag = d_abort_flag;
    ch2a_peers.abort_flag = d_abort_flag;
    ch2b_peers.abort_flag = d_abort_flag;

    (void)cudaSetDevice(dev_ids[0]);
    initialized = true;
    return true;
  }

  bool uses_p2p_buffers() const noexcept {
    return p2p_mesh_full && (mode == TP_TRANS_P2P_PUSH || mode == TP_TRANS_NCCL);
  }

  void destroy() {
    signal_abort();
    if (sharp_l3_enabled) {
      sharp_stop.store(true, std::memory_order_release);
      for (int32_t cta = 0; cta < kMaxSharpCtas; ++cta) {
        if (sharp_threads[cta].joinable()) sharp_threads[cta].join();
      }
      sharp_l3_enabled = false;
    }
    if (h_ch0b_sharp_out)       { cudaFreeHost(h_ch0b_sharp_out);       h_ch0b_sharp_out       = nullptr; ch0b_sharp_out       = nullptr; }
    if (h_ch0b_sharp_out_flags) { cudaFreeHost(h_ch0b_sharp_out_flags); h_ch0b_sharp_out_flags = nullptr; ch0b_sharp_out_flags = nullptr; }
    if (h_ch0b_sharp_meta)      { cudaFreeHost(h_ch0b_sharp_meta);      h_ch0b_sharp_meta      = nullptr; ch0b_sharp_meta      = nullptr; }

    if (nccl_ready) {
      for (int32_t r = 0; r < tp_size; ++r) {
        if (nccl_comms[r]) {
          (void)cudaSetDevice(dev_ids[r]);
          (void)nccl_api.commDestroy(nccl_comms[r]);
          nccl_comms[r] = nullptr;
        }
      }
      nccl_ready = false;
    }
    nccl_api.unload();

    const bool p2p_alloc = uses_p2p_buffers();
    for (int32_t r = 0; r < kMaxTp; ++r) {
      if (d_ch0a_seq[r] || d_ch0b_seq[r] || d_ch1a_seq[r] || d_ch1b_seq[r] ||
          d_ch2a_seq[r] || d_ch2b_seq[r]) {
        (void)cudaSetDevice(dev_ids[r]);
        if (d_ch0a_seq[r]) { cudaFree(d_ch0a_seq[r]); d_ch0a_seq[r] = nullptr; }
        if (d_ch0b_seq[r]) { cudaFree(d_ch0b_seq[r]); d_ch0b_seq[r] = nullptr; }
        if (d_ch1a_seq[r]) { cudaFree(d_ch1a_seq[r]); d_ch1a_seq[r] = nullptr; }
        if (d_ch1b_seq[r]) { cudaFree(d_ch1b_seq[r]); d_ch1b_seq[r] = nullptr; }
        if (d_ch2a_seq[r]) { cudaFree(d_ch2a_seq[r]); d_ch2a_seq[r] = nullptr; }
        if (d_ch2b_seq[r]) { cudaFree(d_ch2b_seq[r]); d_ch2b_seq[r] = nullptr; }
      }
      if (p2p_alloc) {
        (void)cudaSetDevice(dev_ids[r]);
        if (ch0a_peers.inbox[r]) { cudaFree(ch0a_peers.inbox[r]); ch0a_peers.inbox[r] = nullptr; }
        if (ch0a_peers.flags[r]) { cudaFree(ch0a_peers.flags[r]); ch0a_peers.flags[r] = nullptr; }
        if (ch0b_peers.inbox[r]) { cudaFree(ch0b_peers.inbox[r]); ch0b_peers.inbox[r] = nullptr; }
        if (ch0b_peers.flags[r]) { cudaFree(ch0b_peers.flags[r]); ch0b_peers.flags[r] = nullptr; }
        if (ch1a_peers.inbox[r]) { cudaFree(ch1a_peers.inbox[r]); ch1a_peers.inbox[r] = nullptr; }
        if (ch1a_peers.flags[r]) { cudaFree(ch1a_peers.flags[r]); ch1a_peers.flags[r] = nullptr; }
        if (ch1b_peers.inbox[r]) { cudaFree(ch1b_peers.inbox[r]); ch1b_peers.inbox[r] = nullptr; }
        if (ch1b_peers.flags[r]) { cudaFree(ch1b_peers.flags[r]); ch1b_peers.flags[r] = nullptr; }
        if (ch2a_peers.inbox[r]) { cudaFree(ch2a_peers.inbox[r]); ch2a_peers.inbox[r] = nullptr; }
        if (ch2a_peers.flags[r]) { cudaFree(ch2a_peers.flags[r]); ch2a_peers.flags[r] = nullptr; }
        if (ch2b_peers.inbox[r]) { cudaFree(ch2b_peers.inbox[r]); ch2b_peers.inbox[r] = nullptr; }
        if (ch2b_peers.flags[r]) { cudaFree(ch2b_peers.flags[r]); ch2b_peers.flags[r] = nullptr; }
      }
    }
    if (h_ch0a_inbox) { cudaFreeHost(h_ch0a_inbox); h_ch0a_inbox = nullptr; }
    if (h_ch0a_flags) { cudaFreeHost(h_ch0a_flags); h_ch0a_flags = nullptr; }
    if (h_ch0b_inbox) { cudaFreeHost(h_ch0b_inbox); h_ch0b_inbox = nullptr; }
    if (h_ch0b_flags) { cudaFreeHost(h_ch0b_flags); h_ch0b_flags = nullptr; }
    if (h_ch1a_inbox) { cudaFreeHost(h_ch1a_inbox); h_ch1a_inbox = nullptr; }
    if (h_ch1a_flags) { cudaFreeHost(h_ch1a_flags); h_ch1a_flags = nullptr; }
    if (h_ch1b_inbox) { cudaFreeHost(h_ch1b_inbox); h_ch1b_inbox = nullptr; }
    if (h_ch1b_flags) { cudaFreeHost(h_ch1b_flags); h_ch1b_flags = nullptr; }
    if (h_ch2a_inbox) { cudaFreeHost(h_ch2a_inbox); h_ch2a_inbox = nullptr; }
    if (h_ch2a_flags) { cudaFreeHost(h_ch2a_flags); h_ch2a_flags = nullptr; }
    if (h_ch2b_inbox) { cudaFreeHost(h_ch2b_inbox); h_ch2b_inbox = nullptr; }
    if (h_ch2b_flags) { cudaFreeHost(h_ch2b_flags); h_ch2b_flags = nullptr; }
    if (h_abort_flag) { cudaFreeHost(h_abort_flag); h_abort_flag = nullptr; d_abort_flag = nullptr; }

    ch0a_peers = {}; ch0b_peers = {};
    ch1a_peers = {}; ch1b_peers = {};
    ch2a_peers = {}; ch2b_peers = {};
    if (h_pinned_logits_stage) {
      cudaFreeHost(h_pinned_logits_stage);
      h_pinned_logits_stage = nullptr;
      d_pinned_logits_stage = nullptr;
    }
    initialized = false;
  }

  ~GlimmerTpComm() { destroy(); }

  // Enqueue hidden-state AllReduce [M, 6656] -> BF16 (100% CUDA-Graph safe!)
  void enqueue_allreduce_hidden(
      int32_t rank,
      const float* in_f32,          // non-null when !ar_bf16_wire
      const __nv_bfloat16* in_bf16, // non-null when ar_bf16_wire
      __nv_bfloat16* out_bf16,
      float* nccl_tmp_f32,          // [M, 6656] used only in TP_TRANS_NCCL FP32 mode
      int32_t M,
      cudaStream_t s) {
    if (M <= 0) return;
    if (rank == 0) {
      ar_calls.fetch_add(1, std::memory_order_relaxed);
      ar_bytes.fetch_add(
          static_cast<uint64_t>(M) * kTpHidden * (ar_bf16_wire ? 2ull : 4ull),
          std::memory_order_relaxed);
    }

    if (mode == TP_TRANS_NCCL && nccl_ready) {
      const size_t cnt = static_cast<size_t>(M) * kTpHidden;
      if (ar_bf16_wire) {
        (void)nccl_api.allReduce(
            in_bf16, out_bf16, cnt, TpNcclApi::ncclBfloat16, TpNcclApi::ncclSum, nccl_comms[rank], s);
      } else {
        (void)nccl_api.allReduce(
            in_f32, nccl_tmp_f32, cnt, TpNcclApi::ncclFloat32, TpNcclApi::ncclSum, nccl_comms[rank], s);
        const int32_t n = static_cast<int32_t>(cnt);
        k_tp_f32_to_bf16<<<static_cast<unsigned>((n / 4 + 255) / 256), 256u, 0, s>>>(
            nccl_tmp_f32, out_bf16, n);
      }
      return;
    }

    auto dispatch_w = [&](auto fp32_tag, auto p2p_tag) {
      constexpr bool IS_FP32 = decltype(fp32_tag)::value;
      constexpr bool IS_P2P  = decltype(p2p_tag)::value;

      auto launch_chunk = [&](int32_t m_off, int32_t m_cnt, bool use_small) {
        const int32_t elems = m_cnt * kTpHidden;
        const void* src_ptr = IS_FP32
            ? static_cast<const void*>(in_f32 + static_cast<size_t>(m_off) * kTpHidden)
            : static_cast<const void*>(in_bf16 + static_cast<size_t>(m_off) * kTpHidden);
        __nv_bfloat16* dst_ptr = out_bf16 + static_cast<size_t>(m_off) * kTpHidden;
        const TpPeerPtrs& pr = use_small ? ch0a_peers : ch0b_peers;
        uint32_t* d_seq = use_small ? d_ch0a_seq[rank] : d_ch0b_seq[rank];
        const size_t s_stride = use_small ? ch0a_slot_bytes : ch0b_slot_bytes;
        const size_t r_stride = use_small ? ch0a_rank_bytes : ch0b_rank_bytes;
        const int32_t n_ctas  = use_small ? ar_ctas_small : ar_ctas_large;

        if constexpr (IS_P2P) {
          if (tp_size == 2) {
            k_tp_ar_p2p_push<IS_FP32, 2><<<static_cast<unsigned>(n_ctas), 256u, 0, s>>>(
                rank, pr, pr.inbox[rank], pr.flags[rank], d_seq, s_stride, r_stride, n_ctas, src_ptr, dst_ptr, elems);
          } else if (tp_size == 4) {
            k_tp_ar_p2p_push<IS_FP32, 4><<<static_cast<unsigned>(n_ctas), 256u, 0, s>>>(
                rank, pr, pr.inbox[rank], pr.flags[rank], d_seq, s_stride, r_stride, n_ctas, src_ptr, dst_ptr, elems);
          } else {
            k_tp_ar_p2p_push<IS_FP32, 8><<<static_cast<unsigned>(n_ctas), 256u, 0, s>>>(
                rank, pr, pr.inbox[rank], pr.flags[rank], d_seq, s_stride, r_stride, n_ctas, src_ptr, dst_ptr, elems);
          }
        } else if (!use_small && sharp_l3_enabled) {
          const int32_t s_ctas = sharp_n_ctas;
          if (tp_size == 2) {
            k_tp_ar_sharp_l3<IS_FP32, 2><<<static_cast<unsigned>(s_ctas), 256u, 0, s>>>(
                rank, pr.inbox[0], ch0b_sharp_out, pr.flags[0], ch0b_sharp_out_flags, ch0b_sharp_meta,
                d_seq, s_stride, r_stride, ch0b_out_slot_bytes, s_ctas, src_ptr, dst_ptr, elems, d_abort_flag);
          } else if (tp_size == 4) {
            k_tp_ar_sharp_l3<IS_FP32, 4><<<static_cast<unsigned>(s_ctas), 256u, 0, s>>>(
                rank, pr.inbox[0], ch0b_sharp_out, pr.flags[0], ch0b_sharp_out_flags, ch0b_sharp_meta,
                d_seq, s_stride, r_stride, ch0b_out_slot_bytes, s_ctas, src_ptr, dst_ptr, elems, d_abort_flag);
          } else {
            k_tp_ar_sharp_l3<IS_FP32, 8><<<static_cast<unsigned>(s_ctas), 256u, 0, s>>>(
                rank, pr.inbox[0], ch0b_sharp_out, pr.flags[0], ch0b_sharp_out_flags, ch0b_sharp_meta,
                d_seq, s_stride, r_stride, ch0b_out_slot_bytes, s_ctas, src_ptr, dst_ptr, elems, d_abort_flag);
          }
        } else {
          if (tp_size == 2) {
            k_tp_ar_pinned_zc<IS_FP32, 2><<<static_cast<unsigned>(n_ctas), 256u, 0, s>>>(
                rank, pr.inbox[0], pr.flags[0], d_seq, s_stride, r_stride, n_ctas, src_ptr, dst_ptr, elems, d_abort_flag);
          } else if (tp_size == 4) {
            k_tp_ar_pinned_zc<IS_FP32, 4><<<static_cast<unsigned>(n_ctas), 256u, 0, s>>>(
                rank, pr.inbox[0], pr.flags[0], d_seq, s_stride, r_stride, n_ctas, src_ptr, dst_ptr, elems, d_abort_flag);
          } else {
            k_tp_ar_pinned_zc<IS_FP32, 8><<<static_cast<unsigned>(n_ctas), 256u, 0, s>>>(
                rank, pr.inbox[0], pr.flags[0], d_seq, s_stride, r_stride, n_ctas, src_ptr, dst_ptr, elems, d_abort_flag);
          }
        }
      };

      const int32_t small_lim = sharp_l3_enabled ? std::min<int32_t>(kArMaxSmallM, sharp_min_m - 1) : kArMaxSmallM;
      if (M <= small_lim) {
        launch_chunk(0, M, /*use_small=*/true);
      } else {
        for (int32_t m0 = 0; m0 < M; m0 += kArChunkM) {
          const int32_t mc = std::min<int32_t>(kArChunkM, M - m0);
          launch_chunk(m0, mc, /*use_small=*/false);
        }
      }
    };

    const bool use_p2p = uses_p2p_buffers();
    if (!ar_bf16_wire) {
      if (use_p2p) dispatch_w(std::true_type{}, std::true_type{});
      else         dispatch_w(std::true_type{}, std::false_type{});
    } else {
      if (use_p2p) dispatch_w(std::false_type{}, std::true_type{});
      else         dispatch_w(std::false_type{}, std::false_type{});
    }
  }

  // Enqueue 1-CTA AllReduce-Max-f32 over [M] floats (exact global s2 for Dynamic A4!)
  void enqueue_allreduce_max_f32(
      int32_t rank, const float* in_amax, float* out_amax, int32_t M, cudaStream_t s) {
    if (M <= 0) return;
    auto go = [&](auto p2p_tag) {
      constexpr bool P2P = decltype(p2p_tag)::value;
      if (tp_size == 2) {
        k_tp_allreduce_max_f32<P2P, 2><<<1u, 256u, 0, s>>>(
            rank, ch1a_peers, ch1a_peers.inbox[rank], ch1a_peers.flags[rank], d_ch1a_seq[rank], kCh1MaxStrideF32, in_amax, out_amax, M);
      } else if (tp_size == 4) {
        k_tp_allreduce_max_f32<P2P, 4><<<1u, 256u, 0, s>>>(
            rank, ch1a_peers, ch1a_peers.inbox[rank], ch1a_peers.flags[rank], d_ch1a_seq[rank], kCh1MaxStrideF32, in_amax, out_amax, M);
      } else {
        k_tp_allreduce_max_f32<P2P, 8><<<1u, 256u, 0, s>>>(
            rank, ch1a_peers, ch1a_peers.inbox[rank], ch1a_peers.flags[rank], d_ch1a_seq[rank], kCh1MaxStrideF32, in_amax, out_amax, M);
      }
    };
    if (uses_p2p_buffers()) go(std::true_type{});
    else                    go(std::false_type{});
  }

  // Enqueue 1-CTA Vocab-Parallel LM-Head Argmax-u64 reduction -> Rank 0
  void enqueue_allreduce_max_u64_unpack(
      int32_t rank, const uint64_t* in_keys, int32_t* out_ids_r0, float* out_vals_r0,
      int32_t M, float deferred_softcap, cudaStream_t s) {
    if (M <= 0) return;
    auto go = [&](auto p2p_tag) {
      constexpr bool P2P = decltype(p2p_tag)::value;
      if (tp_size == 2) {
        k_tp_allreduce_max_u64_unpack<P2P, 2><<<1u, 256u, 0, s>>>(
            rank, ch1b_peers, ch1b_peers.flags[rank], d_ch1b_seq[rank], kCh1MaxStrideU64,
            in_keys, out_ids_r0, out_vals_r0, M, deferred_softcap);
      } else if (tp_size == 4) {
        k_tp_allreduce_max_u64_unpack<P2P, 4><<<1u, 256u, 0, s>>>(
            rank, ch1b_peers, ch1b_peers.flags[rank], d_ch1b_seq[rank], kCh1MaxStrideU64,
            in_keys, out_ids_r0, out_vals_r0, M, deferred_softcap);
      } else {
        k_tp_allreduce_max_u64_unpack<P2P, 8><<<1u, 256u, 0, s>>>(
            rank, ch1b_peers, ch1b_peers.flags[rank], d_ch1b_seq[rank], kCh1MaxStrideU64,
            in_keys, out_ids_r0, out_vals_r0, M, deferred_softcap);
      }
    };
    if (uses_p2p_buffers()) go(std::true_type{});
    else                    go(std::false_type{});
  }

  // Enqueue 1-CTA zero-host-sync GPU broadcast of DFlash-2 verify meta (Graph-safe!)
  void enqueue_bcast_verify_meta(
      int32_t rank,
      const int32_t* r0_tokens, const int32_t* r0_pos0,
      const uint64_t* r0_tree_mask, const int32_t* r0_tree_depth,
      int32_t n_tokens, int32_t is_tree,
      int32_t* dst_tokens, int32_t* dst_pos0,
      uint64_t* dst_tree_mask, int32_t* dst_tree_depth,
      cudaStream_t s) {
    auto go = [&](auto p2p_tag) {
      constexpr bool P2P = decltype(p2p_tag)::value;
      if (tp_size == 2) {
        k_tp_bcast_verify_meta<P2P, 2><<<1u, 128u, 0, s>>>(
            rank, ch2a_peers, ch2a_peers.inbox[rank], ch2a_peers.flags[rank], d_ch2a_seq[rank],
            r0_tokens, r0_pos0, r0_tree_mask, r0_tree_depth, n_tokens, is_tree,
            dst_tokens, dst_pos0, dst_tree_mask, dst_tree_depth);
      } else if (tp_size == 4) {
        k_tp_bcast_verify_meta<P2P, 4><<<1u, 128u, 0, s>>>(
            rank, ch2a_peers, ch2a_peers.inbox[rank], ch2a_peers.flags[rank], d_ch2a_seq[rank],
            r0_tokens, r0_pos0, r0_tree_mask, r0_tree_depth, n_tokens, is_tree,
            dst_tokens, dst_pos0, dst_tree_mask, dst_tree_depth);
      } else {
        k_tp_bcast_verify_meta<P2P, 8><<<1u, 128u, 0, s>>>(
            rank, ch2a_peers, ch2a_peers.inbox[rank], ch2a_peers.flags[rank], d_ch2a_seq[rank],
            r0_tokens, r0_pos0, r0_tree_mask, r0_tree_depth, n_tokens, is_tree,
            dst_tokens, dst_pos0, dst_tree_mask, dst_tree_depth);
      }
    };
    if (uses_p2p_buffers()) go(std::true_type{});
    else                    go(std::false_type{});
  }

  // Enqueue 1-CTA zero-host-sync GPU broadcast of DFlash-2 commit meta
  void enqueue_bcast_commit_meta(
      int32_t rank,
      const int32_t* r0_prev_pos0, const int32_t* r0_n_committed,
      const int32_t* r0_tree_indices, int32_t has_tree_indices,
      int32_t* dst_prev_pos0, int32_t* dst_n_committed, int32_t* dst_tree_indices,
      cudaStream_t s) {
    auto go = [&](auto p2p_tag) {
      constexpr bool P2P = decltype(p2p_tag)::value;
      if (tp_size == 2) {
        k_tp_bcast_commit_meta<P2P, 2><<<1u, 64u, 0, s>>>(
            rank, ch2b_peers, ch2b_peers.inbox[rank], ch2b_peers.flags[rank], d_ch2b_seq[rank],
            r0_prev_pos0, r0_n_committed, r0_tree_indices, has_tree_indices,
            dst_prev_pos0, dst_n_committed, dst_tree_indices);
      } else if (tp_size == 4) {
        k_tp_bcast_commit_meta<P2P, 4><<<1u, 64u, 0, s>>>(
            rank, ch2b_peers, ch2b_peers.inbox[rank], ch2b_peers.flags[rank], d_ch2b_seq[rank],
            r0_prev_pos0, r0_n_committed, r0_tree_indices, has_tree_indices,
            dst_prev_pos0, dst_n_committed, dst_tree_indices);
      } else {
        k_tp_bcast_commit_meta<P2P, 8><<<1u, 64u, 0, s>>>(
            rank, ch2b_peers, ch2b_peers.inbox[rank], ch2b_peers.flags[rank], d_ch2b_seq[rank],
            r0_prev_pos0, r0_n_committed, r0_tree_indices, has_tree_indices,
            dst_prev_pos0, dst_n_committed, dst_tree_indices);
      }
    };
    if (uses_p2p_buffers()) go(std::true_type{});
    else                    go(std::false_type{});
  }

  bool ensure_pinned_logits_stage() {
    if (h_pinned_logits_stage != nullptr) return true;
    const size_t bytes = static_cast<size_t>(kTpLogitsChunk) * kTpVocab * sizeof(float);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_pinned_logits_stage), bytes,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
      return false;
    }
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_pinned_logits_stage), h_pinned_logits_stage, 0) != cudaSuccess) {
      cudaFreeHost(h_pinned_logits_stage);
      h_pinned_logits_stage = nullptr;
      return false;
    }
    return true;
  }
};

