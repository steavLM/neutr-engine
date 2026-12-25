// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tree64_spec.cuh (inside namespace glimmer_tree64).
// =============================================================================
// 1. Canonical Architecture & Ring-67 SWA Constants
// =============================================================================

static constexpr int32_t kHq                 = glimmer_attn::kHq;         // 32
static constexpr int32_t kHkv                = glimmer_attn::kHkv;        // 2
static constexpr int32_t kGqaRatio           = glimmer_attn::kGqaRatio;   // 16
static constexpr int32_t kHd                 = glimmer_attn::kHd;         // 128
static constexpr int32_t kVocabSize          = GLIMMER_VOCAB_SIZE;        // 202048
static constexpr int32_t kSwaWindow          = glimmer_attn::kSwaWindow;  // 2048
static constexpr int32_t kTree64MaxNodes     = 64;
static constexpr float   kAttnScale          = glimmer_attn::kAttnScale;  // 3.87 / sqrt(128)
static constexpr float   kLog2E              = glimmer_attn::kLog2E;

// 67-Block SWA-2048 Ring Aliasing Guard:
//   With block size B_blk = 32 tokens and max speculative tree M = 64 (span +63),
//   a worst-case unaligned SWA window start offset (+31 within a 32-token block)
//   simultaneously spans up to ceil((2048 + 31 + 63) / 32) = 67 blocks!
//   A naive 64-block ring (2048/32) clobbers Blocks 0..1 at pos=2048..2111
//   before Phase A finishes reading [1..2047]. 67 blocks eliminates this provably!
static constexpr int32_t kSwaRingBlockTokens = 32;
static constexpr int32_t kSwaRing67Blocks    =
    (kSwaWindow + (kSwaRingBlockTokens - 1) + (kTree64MaxNodes - 1) + (kSwaRingBlockTokens - 1)) /
    kSwaRingBlockTokens;
static_assert(kSwaRing67Blocks == 67,
              "SWA-2048 M=64 ring MUST have exactly 67 blocks of 32 tokens!");
static constexpr int32_t kSwaRing67Slots     = kSwaRing67Blocks * kSwaRingBlockTokens;  // 2144

// Hardware M* Ridge Budget Table for OmniTrie-64
enum class HardwareRidge : int32_t {
  GB10_UMA        = 51,  // NVIDIA DGX Spark GB10 (sm_121a: 48 SMs, 273 GB/s UMA)
  RTX5090_1X_W416 = 32,  // 1x RTX 5090 (sm_120a: 170 SMs, 1.79 TB/s; M=16 warm, M=32 truly cold)
  RTX5090_4X_PCIE = 54,  // 4x RTX 5090 PCIe5 TP4
  MAX_TREE64      = 64,  // Full uint64_t bitmask capacity
};

__host__ __device__ __forceinline__ HardwareRidge detect_hardware_ridge(
    int32_t sm_arch_tag, int32_t num_sms, int32_t tp_world_size = 1) noexcept {
  if (sm_arch_tag == 86) {
    // RTX 3090 (sm_86, 82 SMs, 6 MiB L2): cap strictly at OmniTrie-32 (never OmniTrie-64!).
    return HardwareRidge::RTX5090_1X_W416;
  }
  if (sm_arch_tag == 120 || num_sms > 64) {
    return (tp_world_size >= 4) ? HardwareRidge::RTX5090_4X_PCIE : HardwareRidge::RTX5090_1X_W416;
  }
  return HardwareRidge::GB10_UMA;
}

__host__ __device__ __forceinline__ int32_t clamp_m_ridge(int32_t m_budget, HardwareRidge ridge) noexcept {
  const int32_t r = static_cast<int32_t>(ridge);
  int32_t m = (m_budget > 0) ? m_budget : r;
  if (m > r) m = r;
  if (m > kTree64MaxNodes) m = kTree64MaxNodes;
  if (m < 1) m = 1;
  return m;
}

// 32-token head-grouped BF16 KV superblock (32 KiB, 16-byte aligned).
// 67 blocks = 2,144 token slots = 2,144 KiB/layer (only +96 KiB over naive 64-block ring).
struct alignas(16) BF16Block32KV {
  struct alignas(16) HeadTile {
    __nv_bfloat16 k[kSwaRingBlockTokens][kHd];  // 8192 B contiguous
    __nv_bfloat16 v[kSwaRingBlockTokens][kHd];  // 8192 B contiguous
  } head[kHkv];                                 // 16384 B/head x 2 = 32768 B
};
static_assert(sizeof(BF16Block32KV) == 32768, "BF16Block32KV must be exactly 32768 bytes");

// =============================================================================
// 2. Blackwell PTX Primitives (XOR Swizzle, cp.async, ldmatrix.x4, wrap_swa67)
// =============================================================================

namespace detail {

__device__ __forceinline__ int32_t swz_col8(int32_t row, int32_t c8) noexcept {
  return (c8 ^ (row & 7)) << 3;
}

template <bool IS_SWA>
__host__ __device__ __forceinline__ int32_t wrap_block32(int32_t blk) noexcept {
  if constexpr (!IS_SWA) {
    return blk;
  } else {
    return static_cast<int32_t>(static_cast<uint32_t>(blk) % static_cast<uint32_t>(kSwaRing67Blocks));
  }
}

__device__ __forceinline__ void cp_async_cg_16_l2_256(void* dst_smem, const void* src_gmem) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
               :: "r"(addr), "l"(src_gmem));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(addr), "l"(src_gmem));
#else
  *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256_z(
    void* dst_smem, const void* src_gmem, int src_bytes) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#else
  *reinterpret_cast<uint4*>(dst_smem) =
      src_bytes ? *reinterpret_cast<const uint4*>(src_gmem) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ uint4 ldg_l2_256_u4(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 r;
  asm volatile("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr), "l"(pol));
  return r;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 r;
  asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
#else
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ uint4 bf16x8_u4_to_f16x8_u4(uint4 v) noexcept {
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
  __half2 hp[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    hp[k] = glimmer_attn::bf16x2_to_f16x2_clamped(bp[k]);
  }
  uint4 out;
  memcpy(&out, hp, sizeof(out));
  return out;
}

// Stateless fixed-randomness hash + Gumbel-Max (Wave 4/5 compat) &
// Wave 8 Philox-4x32-10 53-bit Exponential-Race (bit-identical to strata_glimmer_lm_unified.cuh!)
__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ uint64_t stateless_hash64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const uint64_t h = splitmix64(
      req_seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ULL));
  return splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok_id)) * 0xbf58476d1ce4e5b9ULL));
}

__host__ __device__ __forceinline__ double gumbel_noise_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const uint64_t m52 = stateless_hash64(req_seed, abs_pos, tok_id) >> 12;
  const double u = (static_cast<double>(m52) + 0.5) * 0x1.0p-52;
  return -log(-log(u));
}

__host__ __device__ __forceinline__ uint32_t mulhi_u32(uint32_t a, uint32_t b) noexcept {
#ifdef __CUDA_ARCH__
  return __umulhi(a, b);
#else
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

__host__ __device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) noexcept {
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = mulhi_u32(M0, ctr.x);
    const uint32_t lo0 = M0 * ctr.x;
    const uint32_t hi1 = mulhi_u32(M1, ctr.z);
    const uint32_t lo1 = M1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (r < 9) {
      key.x += W0;
      key.y += W1;
    }
  }
  return ctr;
}

__host__ __device__ __forceinline__ uint64_t philox_u64(
    uint64_t req_seed, uint32_t abs_pos, uint32_t vocab_id, uint32_t stream_tag = 0u) noexcept {
  const uint4 out = philox4x32_10(
      make_uint4(vocab_id, abs_pos, stream_tag, 0u),
      make_uint2(static_cast<uint32_t>(req_seed & 0xFFFFFFFFULL),
                 static_cast<uint32_t>(req_seed >> 32)));
  return (static_cast<uint64_t>(out.y) << 32) | static_cast<uint64_t>(out.x);
}

// Bit-identical to glimmer_lm_unified::exp_race_neg_log_e_f64(philox_u64(...)) for Wave 8 coupling!
__host__ __device__ __forceinline__ double philox_exp_race_noise_f64(
    uint64_t req_seed, uint32_t abs_pos, uint32_t vocab_id, uint32_t stream_tag = 0u) noexcept {
  const uint64_t u64 = philox_u64(req_seed, abs_pos, vocab_id, stream_tag);
  const uint64_t m53 = u64 >> 11;
  const double u_raw = (static_cast<double>(m53) + 0.5) * 0x1.0p-53;
  const double u_v   = (u_raw < 1.0) ? u_raw : 0x1.fffffffffffffp-1;
  return -log(-log(u_v));
}

// Cooperative Bc=32 KV tile loader for Phase A (256 threads = 8 warps).
// 32 rows x 16 chunks of 8 elems = 512 uint4s for K + 512 uint4s for V.
// Each thread loads 2 rows x 1 chunk of K + 2 rows x 1 chunk of V (zero branch fast path!).
template <bool IS_SWA, bool USE_FP16_MMA>
__device__ __forceinline__ void load_block32_kv_tile_256(
    uint16_t (&s_K)[32][kHd],
    uint16_t (&s_V)[32][kHd],
    const BF16Block32KV* __restrict__ kv_blocks,
    int32_t h_kv,
    int32_t k0,         // ALWAYS 32-aligned!
    int32_t split_end,  // <= ctx_len
    int32_t tid) noexcept {
  const int32_t r0      = tid >> 4;        // 0..15
  const int32_t r1      = r0 + 16;         // 16..31
  const int32_t c8      = tid & 15;        // 0..15 (x8 elems = 16B)
  // Notice (r1 & 7) == (r0 & 7) because 16 % 8 == 0 -> single swizzle calc!
  const int32_t col_swz = swz_col8(r0, c8);
  const int32_t b_idx   = wrap_block32<IS_SWA>(k0 >> 5);
  const auto&   ht      = kv_blocks[b_idx].head[h_kv];

  const bool full_blk = (k0 + 32 <= split_end);
  if constexpr (!USE_FP16_MMA) {
    if (full_blk) {
      cp_async_cg_16_l2_256(&s_K[r0][col_swz], &ht.k[r0][c8 * 8]);
      cp_async_cg_16_l2_256(&s_K[r1][col_swz], &ht.k[r1][c8 * 8]);
      cp_async_cg_16_l2_256(&s_V[r0][col_swz], &ht.v[r0][c8 * 8]);
      cp_async_cg_16_l2_256(&s_V[r1][col_swz], &ht.v[r1][c8 * 8]);
    } else {
      const int b0 = (k0 + r0 < split_end) ? 16 : 0;
      const int b1 = (k0 + r1 < split_end) ? 16 : 0;
      cp_async_cg_16_l2_256_z(&s_K[r0][col_swz], &ht.k[r0][c8 * 8], b0);
      cp_async_cg_16_l2_256_z(&s_K[r1][col_swz], &ht.k[r1][c8 * 8], b1);
      cp_async_cg_16_l2_256_z(&s_V[r0][col_swz], &ht.v[r0][c8 * 8], b0);
      cp_async_cg_16_l2_256_z(&s_V[r1][col_swz], &ht.v[r1][c8 * 8], b1);
    }
    cp_async_commit();
    cp_async_wait_all();
  } else {
    if (full_blk) {
      // 4x-MLP burst load before BF16->FP16 bit-exact conversion
      const uint4 k0_u = ldg_l2_256_u4(&ht.k[r0][c8 * 8]);
      const uint4 k1_u = ldg_l2_256_u4(&ht.k[r1][c8 * 8]);
      const uint4 v0_u = ldg_l2_256_u4(&ht.v[r0][c8 * 8]);
      const uint4 v1_u = ldg_l2_256_u4(&ht.v[r1][c8 * 8]);
      *reinterpret_cast<uint4*>(&s_K[r0][col_swz]) = bf16x8_u4_to_f16x8_u4(k0_u);
      *reinterpret_cast<uint4*>(&s_K[r1][col_swz]) = bf16x8_u4_to_f16x8_u4(k1_u);
      *reinterpret_cast<uint4*>(&s_V[r0][col_swz]) = bf16x8_u4_to_f16x8_u4(v0_u);
      *reinterpret_cast<uint4*>(&s_V[r1][col_swz]) = bf16x8_u4_to_f16x8_u4(v1_u);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      const bool ok0 = (k0 + r0 < split_end);
      const bool ok1 = (k0 + r1 < split_end);
      *reinterpret_cast<uint4*>(&s_K[r0][col_swz]) =
          ok0 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht.k[r0][c8 * 8])) : z;
      *reinterpret_cast<uint4*>(&s_K[r1][col_swz]) =
          ok1 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht.k[r1][c8 * 8])) : z;
      *reinterpret_cast<uint4*>(&s_V[r0][col_swz]) =
          ok0 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht.v[r0][c8 * 8])) : z;
      *reinterpret_cast<uint4*>(&s_V[r1][col_swz]) =
          ok1 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht.v[r1][c8 * 8])) : z;
    }
  }
}

// Cooperative Bc=32 KV tile loader from TWO canonical 16-token BF16Block16KV superblocks!
// Enables Bitmask64-TcTreeVerify Phase A to read directly from strata_glimmer_flash.cu's
// canonical 128x16 SWA-2048 ring (2 MiB/layer) OR linear Global BF16 KV with ZERO clobber
// (since speculative tree KVs stay in tree_kv_stage[64] until accepted slots commit!).
template <bool IS_SWA, bool USE_FP16_MMA>
__device__ __forceinline__ void load_block16_pair_kv_tile_256(
    uint16_t (&s_K)[32][kHd],
    uint16_t (&s_V)[32][kHd],
    const glimmer_attn::BF16Block16KV* __restrict__ kv_blocks,
    int32_t h_kv,
    int32_t k0,         // ALWAYS 32-aligned!
    int32_t split_end,  // <= ctx_len
    int32_t tid) noexcept {
  const int32_t r0      = tid >> 4;        // 0..15 (within block 0 & block 1!)
  const int32_t r1      = r0 + 16;         // 16..31
  const int32_t c8      = tid & 15;        // 0..15 (x8 elems = 16B)
  const int32_t col_swz = swz_col8(r0, c8);
  const int32_t raw_b0  = k0 >> 4;
  const int32_t b0_idx  = IS_SWA ? (raw_b0 & glimmer_attn::kSwaBlockMask) : raw_b0;
  const int32_t b1_idx  = IS_SWA ? ((raw_b0 + 1) & glimmer_attn::kSwaBlockMask) : (raw_b0 + 1);
  const auto&   ht0     = kv_blocks[b0_idx].head[h_kv];
  const auto&   ht1     = kv_blocks[b1_idx].head[h_kv];

  const bool full_blk = (k0 + 32 <= split_end);
  if constexpr (!USE_FP16_MMA) {
    if (full_blk) {
      cp_async_cg_16_l2_256(&s_K[r0][col_swz], &ht0.k[r0][c8 * 8]);
      cp_async_cg_16_l2_256(&s_K[r1][col_swz], &ht1.k[r0][c8 * 8]);
      cp_async_cg_16_l2_256(&s_V[r0][col_swz], &ht0.v[r0][c8 * 8]);
      cp_async_cg_16_l2_256(&s_V[r1][col_swz], &ht1.v[r0][c8 * 8]);
    } else {
      const int b0 = (k0 + r0 < split_end) ? 16 : 0;
      const int b1 = (k0 + r1 < split_end) ? 16 : 0;
      cp_async_cg_16_l2_256_z(&s_K[r0][col_swz], &ht0.k[r0][c8 * 8], b0);
      cp_async_cg_16_l2_256_z(&s_K[r1][col_swz], &ht1.k[r0][c8 * 8], b1);
      cp_async_cg_16_l2_256_z(&s_V[r0][col_swz], &ht0.v[r0][c8 * 8], b0);
      cp_async_cg_16_l2_256_z(&s_V[r1][col_swz], &ht1.v[r0][c8 * 8], b1);
    }
    cp_async_commit();
    cp_async_wait_all();
  } else {
    if (full_blk) {
      const uint4 k0_u = ldg_l2_256_u4(&ht0.k[r0][c8 * 8]);
      const uint4 k1_u = ldg_l2_256_u4(&ht1.k[r0][c8 * 8]);
      const uint4 v0_u = ldg_l2_256_u4(&ht0.v[r0][c8 * 8]);
      const uint4 v1_u = ldg_l2_256_u4(&ht1.v[r0][c8 * 8]);
      *reinterpret_cast<uint4*>(&s_K[r0][col_swz]) = bf16x8_u4_to_f16x8_u4(k0_u);
      *reinterpret_cast<uint4*>(&s_K[r1][col_swz]) = bf16x8_u4_to_f16x8_u4(k1_u);
      *reinterpret_cast<uint4*>(&s_V[r0][col_swz]) = bf16x8_u4_to_f16x8_u4(v0_u);
      *reinterpret_cast<uint4*>(&s_V[r1][col_swz]) = bf16x8_u4_to_f16x8_u4(v1_u);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      const bool ok0 = (k0 + r0 < split_end);
      const bool ok1 = (k0 + r1 < split_end);
      *reinterpret_cast<uint4*>(&s_K[r0][col_swz]) =
          ok0 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht0.k[r0][c8 * 8])) : z;
      *reinterpret_cast<uint4*>(&s_K[r1][col_swz]) =
          ok1 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht1.k[r0][c8 * 8])) : z;
      *reinterpret_cast<uint4*>(&s_V[r0][col_swz]) =
          ok0 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht0.v[r0][c8 * 8])) : z;
      *reinterpret_cast<uint4*>(&s_V[r1][col_swz]) =
          ok1 ? bf16x8_u4_to_f16x8_u4(ldg_l2_256_u4(&ht1.v[r0][c8 * 8])) : z;
    }
  }
}

}  // namespace detail

