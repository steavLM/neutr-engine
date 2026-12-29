// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Pure shared internal header for the NeuTR Strata Qwen 3.8 / Qwen 4 multi-TU backend.
// Strictly limited to:
//   - Standard C/C++17 & POSIX headers (deduplicated)
//   - Shared compile-time constants & C ABI descriptor structs
//   - Forward declarations for engine/kernel structs (zero kernel headers!)
//   - Inline host utilities & standalone host loader-IO declarations
//   - strata::cabi_impl declarations for pure-host qwen_runtime.cu
// Contains ZERO non-inline definitions, ZERO __global__ kernels, ZERO __constant__ vars.
#pragma once

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#include <linux/io_uring.h>
#include <atomic>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "strata_arch_macros.h"
#include "strata_manifest_contract.h"

// [Wave 11 / H5] Live Hyperdrive Telemetry C-ABI struct (56-byte Zig ABI)
#ifndef STRATA_QWEN_CABI_H
struct StrataHyperdriveCStats {
  uint64_t lenient_accepts;
  uint64_t exact_accepts;
  double   mean_lenient_nll;
  double   avg_k_eff;
  int32_t  skipped_moe_layers;
  int32_t  shortlist_vocab;
  uint64_t shortlist_fallbacks;
  float    lenient_eps;
  uint32_t pad0;
};

struct alignas(8) StrataQwenOrbitalStats {
  uint64_t orbital_blocks_injected_total;
  uint64_t orbital_calls_total;
  uint64_t orbital_evictions_total;
  uint64_t orbital_rejects_total;
  uint64_t tier_commit_hash;
  uint32_t tier_magic;
  uint32_t last_status;
  int32_t  enabled;
  int32_t  max_slots;
  int32_t  max_forced;
  int32_t  qsa_blk_tokens;
};

struct alignas(8) StrataKvCodecStats {
  int32_t  mode;
  int32_t  green_ctx_active;
  int32_t  codec_sms;
  int32_t  reserved0;
  uint64_t encode_calls;
  uint64_t decode_calls;
  uint64_t raw_bytes_total;
  uint64_t compressed_bytes_total;
  uint64_t literal_fallbacks;
  uint64_t crc_errors;
  double   encode_ms_total;
  double   decode_ms_total;
};

struct alignas(8) StrataAsyncGrammarStats {
  int32_t  initialized;
  int32_t  active_slots;
  int32_t  last_fail_closed;
  int32_t  max_compact_rows;
  uint64_t req_epoch;
  uint64_t resp_epoch;
  uint64_t gpu_wait_hits;
  uint64_t gpu_wait_stalls;
  uint64_t gpu_timeouts;
  uint64_t gpu_wait_ns_total;
};

// Option A1 post-draft grammar FSM validation callback (mirrors qwen_cabi.h).
typedef int32_t (*StrataGrammarDraftCb)(
    void* ctx,
    int32_t B,
    const int32_t* slot_ids,
    const int32_t* drafts,
    int32_t* in_out_slot_k,
    const int32_t* in_gram_active,
    int32_t* out_row_base,
    int32_t words_per_row,
    const uint32_t** out_host_bitmaps);
#endif  // STRATA_QWEN_CABI_H
static_assert(sizeof(StrataHyperdriveCStats) == 56, "StrataHyperdriveCStats must be 56 bytes (Zig ABI match)");
static_assert(sizeof(StrataKvCodecStats) == 80, "StrataKvCodecStats must be 80 bytes (Zig ABI match)");
static_assert(sizeof(StrataAsyncGrammarStats) == 64, "StrataAsyncGrammarStats must be 64 bytes (Zig ABI match)");

namespace strata {

typedef int32_t (*strata_token_cb_t)(const int32_t* toks, int32_t n_toks, void* user_data);

// Forward declarations (defined in single-owner device TU headers).
struct SplinePack;
struct SlotSpecParams;
struct Qwen38Engine;

// =============================================================================
// V11 Zero-Page-Cache NVMe io_uring (O_DIRECT) PLE Reader + Bounded Hot Cache
//   - Frees ~28.1 GiB of unified RAM (28.61 GiB resident mmap -> 512 MiB bounded cache, 0 B page cache!)
//   - Raw Linux syscalls (SYS_io_uring_setup / SYS_io_uring_enter): ZERO external liburing link dep!
//   - 4 parallel io_uring rings for large prefill batches; 0-thread direct ring-0 for low-latency decode!
//   - Graceful O_RDONLY pread fallback on non-O_DIRECT filesystems (macOS / tmpfs unit tests) -> 0.0 bit-exact!
// =============================================================================
struct alignas(16) PleCacheSlot {
  uint64_t key_p1;     // 0 = empty, else (row_idx + 1)
  uint8_t  data[120];  // holds 96 B NVFP4 or 90 B IQ4_NL row cleanly (total 128 B/slot!)
};
static_assert(sizeof(PleCacheSlot) == 128, "PleCacheSlot must be 128 bytes");

struct PleIoRing {
  static constexpr uint32_t kQueueDepth = 256;
  static constexpr uint32_t kMaxBatch   = 128;
  static constexpr size_t   kSlotBufSz  = 8192;

  int ring_fd = -1;
  uint8_t* sq_ring = nullptr;
  size_t sq_ring_sz = 0;
  uint8_t* cq_ring = nullptr;
  size_t cq_ring_sz = 0;
  void* sqes_raw = nullptr;
  size_t sqes_sz = 0;
  uint32_t* sq_head = nullptr;
  uint32_t* sq_tail = nullptr;
  uint32_t* sq_mask = nullptr;
  uint32_t* sq_array = nullptr;
  uint32_t* cq_head = nullptr;
  uint32_t* cq_tail = nullptr;
  uint32_t* cq_mask = nullptr;
  void* cqes_raw = nullptr;
  uint8_t* bounce = nullptr;

  bool init();
  void close_ring();
};

struct PleNvmeReader {
  static constexpr int kNumRings = 4;

  bool active = false;
  bool direct_ok = false;
  int fd_direct = -1;
  int fd_buf = -1;
  uint64_t base_file_off = 0;
  int32_t row_bytes = 0;
  int32_t qtype = STRATA_QTYPE_NVFP4;
  int32_t head_dim = 160;

  PleCacheSlot* cache = nullptr;
  size_t cache_slots = 0;
  uint64_t cache_mask = 0;
  int cache_shift = 0;
  size_t cache_nbytes = 0;

  PleIoRing rings[kNumRings];

  struct MissItem {
    uint64_t row;
    float* dst;  // nullptr => cache-warming prefetch only (skip CPU dequant!)
    size_t slot;
  };

  // V12.7 Persistent 3-worker pool for rings 1..3 (zero thread spawn overhead; main thread runs ring 0!)
  std::mutex wp_mu;
  std::condition_variable wp_cv;
  std::condition_variable wp_done_cv;
  bool wp_stop = false;
  uint64_t wp_gen = 0;
  int wp_remaining = 0;
  const MissItem* wp_ptrs[kNumRings]{};
  int wp_cnts[kNumRings]{};
  std::thread wp_threads[kNumRings - 1];
  bool wp_started = false;

  // V12.7 Event-driven NVMe PS0 keepalive (prevents 100ms APST deep sleep during GPU verify; 0 I/O when idle!)
  std::mutex ka_mu;
  std::condition_variable ka_cv;
  bool ka_stop = false;
  bool ka_armed = false;
  void* ka_buf = nullptr;
  std::thread ka_thread;
  bool ka_started = false;

  uint64_t cache_hits = 0;
  uint64_t cache_misses = 0;

  void start_workers_and_keepalive();
  void keepalive_arm();
  void keepalive_disarm();
  bool open_file(const char* path, uint64_t file_off, int32_t rb, int32_t qt, int32_t hd, size_t cache_mb);
  void close_all();
  ~PleNvmeReader();

  inline size_t slot_of(uint64_t row) const {
    return static_cast<size_t>((row * 11400714819323198485ULL) >> cache_shift);
  }

  void fetch_misses_on_ring(int ring_idx, const MissItem* items, int count, bool update_cache);
  void fetch_misses(const std::vector<MissItem>& misses);
};

// Implemented inside qwen_device_tu.cu (delegates to ggml_quant_kernels.cuh cpu_dequant_row).
void loader_cpu_dequant_row(int32_t qtype, const uint8_t* src, float* dst, int32_t n);

// -----------------------------------------------------------------------------
// Per-layer W-TinyLFU (4-bit CMS + SLRU + Cold-Bypass) / Classic LRU Hot-Expert Cache
// -----------------------------------------------------------------------------

struct CountMinSketch4 {
  static constexpr int kRows = 4;
  static constexpr int kWidth = 512;
  static constexpr uint32_t kMask = kWidth - 1;
  uint8_t tbl[kRows][kWidth]{};
  uint32_t accesses = 0;
  uint32_t reset_window = 512;

  static inline uint32_t hash_row(uint32_t key, int r) {
    if (r == 0) return key & kMask;  // Exact collision-free row for n_experts <= 512!
    static constexpr uint32_t kSeeds[4] = {0x9e3779b1u, 0x85ebca77u, 0xc2b2ae3du, 0x27d4eb2fu};
    uint32_t h = (key ^ kSeeds[r]) * 0x27d4eb2du;
    h ^= h >> 15;
    return h & kMask;
  }

  void reset();

  inline uint8_t estimate(int32_t key) const {
    uint8_t m = 15;
    const uint32_t uk = static_cast<uint32_t>(key);
    for (int r = 0; r < kRows; ++r) {
      const uint8_t v = tbl[r][hash_row(uk, r)];
      if (v < m) m = v;
    }
    return m;
  }

  uint8_t increment(int32_t key);
};

struct LayerExpertCache {
  int32_t n_experts = 0;
  int32_t n_slots = 0;
  int32_t policy = 1;           // 0 = classic_lru, 1 = w_tinylfu (Window-LRU + Main SLRU + TinyLFU filter!)
  int32_t win_cap = 0;
  int32_t protected_cap = 0;
  int64_t gate_exp_bytes = 0;
  int64_t up_exp_bytes = 0;
  int64_t down_exp_bytes = 0;
  int64_t aligned_gb = 0;
  int64_t aligned_ub = 0;
  int64_t slot_stride = 0;

  // Base pointer of this layer's GPU (or CPU simulated) cache slab
  uint8_t* pool_base = nullptr;

  // Host mmap pointers to all 512 experts
  const uint8_t* host_gate_base = nullptr;
  const uint8_t* host_up_base = nullptr;
  const uint8_t* host_down_base = nullptr;

  // Optional contiguous pinned host arena: [n_experts * slot_stride] packed [gate|pad|up|pad|down]
  uint8_t* pinned_arena_base = nullptr;
  bool pinned_arena_registered = false;
  bool pinned_arena_cuda_alloc = false;

  // Generation counter: protects slots touched/loaded during the current token/batch from eviction!
  uint64_t cur_gen = 0;
  std::vector<uint64_t> slot_gen;

  // True W-TinyLFU segments (front = MRU, back = LRU):
  //   slot_seg: 0 = Main Probation, 1 = Main Protected, 2 = Window LRU, 3 = Free
  std::list<int32_t> free_slots;
  std::list<int32_t> win_slots;
  std::list<int32_t> prob_slots;
  std::list<int32_t> prot_slots;
  std::vector<std::list<int32_t>::iterator> slot_iters;
  std::vector<uint8_t> slot_seg;
  std::vector<int32_t> slot_to_expert;  // [n_slots], -1 if empty
  std::vector<int32_t> expert_to_slot;  // [n_experts], -1 if not cached
  CountMinSketch4 cms;

  void init(int32_t ne, int32_t slots, int32_t pol, int64_t gb, int64_t ub, int64_t db,
            uint8_t* pool, const uint8_t* hg, const uint8_t* hu, const uint8_t* hd);
  void reset();

  inline uint8_t* slot_gate(int32_t s) const { return pool_base + static_cast<size_t>(s) * slot_stride; }
  inline uint8_t* slot_up(int32_t s) const { return pool_base + static_cast<size_t>(s) * slot_stride + aligned_gb; }
  inline uint8_t* slot_down(int32_t s) const { return pool_base + static_cast<size_t>(s) * slot_stride + aligned_gb + aligned_ub; }

  inline void begin_batch() { ++cur_gen; }

  void touch_hit(int32_t slot, int32_t eid);
  int32_t resolve_miss(int32_t eid, bool allow_bypass);
};

// -----------------------------------------------------------------------------
// Zero-VRAM Verified Suffix/N-Gram Speculative Drafter (Host RAM, O(1) ~1 us!)
// Strictly verified by exact target forward pass + exact graphed rollback!
// -----------------------------------------------------------------------------

struct SuffixNgramCache {
  static constexpr size_t kMaxRing = 131072;  // full 128K context coverage (~512 KB host RAM)
  std::vector<int32_t> ring_toks;  // session token history separated by -1 sentinels
  std::vector<int32_t> cur_toks;   // current request tokens (prompt + accepted)
  std::unordered_map<uint64_t, int32_t> map5;       // 5-gram -> latest valid index in ring_toks
  std::unordered_map<uint64_t, int32_t> map4;       // 4-gram -> latest valid index in ring_toks
  std::unordered_map<uint64_t, int32_t> map3;       // 3-gram -> latest valid index in ring_toks
  std::unordered_map<uint64_t, int32_t> start_map2; // request-start 2-gram -> latest index in ring_toks
  std::unordered_map<uint64_t, int32_t> cur_map2;   // 2-gram -> latest valid index in cur_toks

  static inline uint64_t hash5(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) {
    uint64_t h = hash4(a, b, c, d);
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(e)) * 0x9e3779b97f4a7c15ULL;
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    return h;
  }

  static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0xd6e8feb86659fd93ULL;
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    return h;
  }

  static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
    return hash4(a, b, c, 0x517cc1b7);
  }

  static inline uint64_t hash2(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
  }

  void clear_all();
  void rebuild_ring_maps();
  void begin_request();
  void push_token(int32_t tok);
  int32_t propose(int32_t max_k_strong, int32_t max_k_weak, bool allow_short_grams, int32_t* out_drafts) const;
};

static constexpr int32_t kMaxGdnScalarM   = 4352;  // SMEM cap for M<64 scalar GDN fallback kernels (<48 KiB)
#ifdef STRATA_HIP_AMD
static constexpr int32_t kMaxPrefillChunk = 16384; // Strix Halo 128 GiB: 16K chunk amortizes 46 GiB W3 MoE weights 2x better!
#else
static constexpr int32_t kMaxPrefillChunk = 8192;  // Wave V13.4: 8K chunk amortizes Q3/NVFP4 MoE expert weights 1.23x better!
#endif
static constexpr int32_t kAttnScoreChunk  = 16;   // M>=16 prefill uses zero-scratch FlashAttention-2 BF16 Tensor Cores!
static constexpr int32_t kMaxVerifyM      = 16;   // supports adaptive suffix K up to 15 (M <= 16) and neural MTP/DFlash2 K up to 7!
static constexpr int32_t kMaxMtpDraftK    = 7;    // max neural draft steps (MTP chain/tree & DFlash2 block_size-1)
static constexpr int32_t kMaxBatchSlots   = 64;   // continuous batching & batched MTP up to B = 64 concurrent slots!
static constexpr int32_t kMaxBatchDraftK  = 8;    // V14 ragged/adaptive batched MTP supports up to K = 8 drafts/slot (S_b <= 9)
static constexpr int32_t kMaxBatchVerM    = 256;  // B <= 64 slots * S <= 256 verify tokens in 1 graph (B=64 K=3 -> 256)!
static constexpr int32_t kMaxSplitKM      = 16;   // split-K attention only triggers for M <= 16 (saves 94 MiB vs 256!)
static constexpr int32_t kMaxBypassSlots  = 40;   // handles M <= 4 worst-case misses in 1 shot!


static inline bool is_stop_token_in(int32_t tok, const int32_t* stop_toks, int32_t n_stop_toks) {
  for (int32_t i = 0; i < n_stop_toks; ++i) {
    if (stop_toks[i] == tok) return true;
  }
  return false;
}

static inline void drop_file_cache_range(const int fd, uint8_t* ptr, size_t total_size, size_t off, size_t len) {
  if (!ptr || total_size == 0 || off >= total_size || len == 0) return;
  const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t end = std::min(total_size, off + len);
  const size_t a_off = (off + ps - 1) & ~(ps - 1);
  const size_t a_end = end & ~(ps - 1);
  if (a_end <= a_off) return;
  const size_t a_len = a_end - a_off;
  madvise(ptr + a_off, a_len, MADV_DONTNEED);
#ifdef __linux__
  if (fd >= 0) {
    (void)posix_fadvise(fd, static_cast<off_t>(a_off), static_cast<off_t>(a_len), POSIX_FADV_DONTNEED);
  }
#else
  (void)fd;
#endif
}

// [W12-C] Return freed glibc heap/arena pages back to OS after bulk load/warmup/prefix_free.
static inline void strata_host_malloc_trim() {
#ifdef __GLIBC__
  (void)malloc_trim(0);
#endif
}

// -----------------------------------------------------------------------------
// C ABI descriptors (matched 1:1 by ctypes in strata_qwen38_flash.py)
// -----------------------------------------------------------------------------

struct TensorSpec {
  int32_t shard_idx;     // index into shard_paths (or mem_shards)
  int32_t qtype;         // GGML type ID
  int32_t rows;          // ne1 (or 1 for 1D)
  int32_t cols;          // ne0
  int32_t n_experts;     // ne2 (1 for 2D/1D, 512 for MoE expert stacks)
  int32_t row_bytes;     // bytes per row of length cols
  int64_t file_offset;   // byte offset inside shard
  int64_t nbytes;        // total tensor bytes
};

struct LayerSpec {
  int32_t is_full;       // 0 = GDN (linear_attention), 1 = full_attention
  int32_t is_ple;        // 1 on layer 1 (PLE injection before attn HC mix)
  int32_t state_index;   // index into linear_states or full_kv_caches
  int32_t pad0;

  // Hyper-Connections (attn + ffn)
  TensorSpec hc_attn_norm;
  TensorSpec hc_attn_down;
  TensorSpec hc_attn_up;
  TensorSpec hc_attn_inject;

  TensorSpec hc_ffn_norm;
  TensorSpec hc_ffn_down;
  TensorSpec hc_ffn_up;
  TensorSpec hc_ffn_inject;

  // PLE layer tensors (only valid if is_ple == 1)
  TensorSpec ple_key;
  TensorSpec ple_value;
  TensorSpec ple_norm_key;
  TensorSpec ple_norm_query;
  TensorSpec ple_norm_conv;
  TensorSpec ple_conv1d;

  // GDN tensors (only valid if is_full == 0)
  TensorSpec ssm_qkv;
  TensorSpec ssm_gate;     // z
  TensorSpec ssm_beta;
  TensorSpec ssm_alpha;
  TensorSpec ssm_conv1d;
  TensorSpec ssm_dt;       // bias
  TensorSpec ssm_a;        // already -exp(A_log)
  TensorSpec ssm_norm;
  TensorSpec ssm_out;

  // Full Attention tensors (only valid if is_full == 1)
  TensorSpec attn_q;       // interleaved [q|gate]
  TensorSpec attn_k;
  TensorSpec attn_v;
  TensorSpec attn_o;
  TensorSpec attn_q_norm;
  TensorSpec attn_k_norm;

  // MoE + Shared Expert
  TensorSpec ffn_gate_inp;
  TensorSpec ffn_gate_exps;
  TensorSpec ffn_up_exps;
  TensorSpec ffn_down_exps;
  TensorSpec ffn_gate_inp_shexp;
  TensorSpec ffn_gate_shexp;
  TensorSpec ffn_up_shexp;
  TensorSpec ffn_down_shexp;
};

struct Qwen38Config {
  int32_t n_layers;
  int32_t n_linear;
  int32_t n_full;
  int32_t hidden;
  int32_t vocab;
  int32_t hc_count;
  int32_t hc_lowrank;

  // Full attention
  int32_t n_heads;
  int32_t n_kv_heads;
  int32_t head_dim;
  int32_t rotary_dim;
  int32_t max_context;
  float rope_theta;
  float rms_eps;

  // GDN
  int32_t gdn_key_heads;
  int32_t gdn_value_heads;
  int32_t gdn_key_dim;
  int32_t gdn_value_dim;
  int32_t gdn_conv_kernel;

  // MoE
  int32_t n_experts;
  int32_t n_experts_used;
  int32_t moe_inter;
  int32_t shexp_inter;

  // PLE / Host-RAM N-gram
  int32_t ple_layer_id;          // -1 if disabled, 1 for Qwen3.8-Flash-Next
  int32_t ple_ngram_size;        // 3
  int32_t ple_heads_per_ngram;   // 8
  int32_t ple_n_heads;           // 16
  int32_t ple_head_dim;          // 160
  int32_t ple_conv_kernel;       // 4
  int32_t ple_eos_token_id;      // 248044
  int32_t pad0;
  uint64_t ple_multipliers[8];
  uint32_t ple_head_offsets[32];
  uint32_t ple_head_vocab_sizes[32];

  // Runtime execution options
  int32_t is_neutr;              // 0 = reference FP32, 1 = NeuTR splines + telemetry
  int32_t use_cuda;              // 0 = CPU fallback, 1 = CUDA
  int32_t exec_mode;             // 0 = all_in_vram (auto-fallback if vram_budget_bytes >= 0), 1 = strata_tiered_cache
  int32_t use_cuda_graph;        // 1 = capture single-launch graph in mode 0 & MTP
  int64_t vram_budget_bytes;     // >0: tiered cache cap; 0: auto-size on fallback; <0: strict all_in_vram

  // Global tensors
  TensorSpec tok_embd;
  TensorSpec lm_head;
  TensorSpec hc_head_norm;
  TensorSpec hc_head_down;
  TensorSpec hc_head_up;
  TensorSpec ple_table;          // Shard 4: stays 100% in host RAM (0 VRAM)!

  // Wave-10 v2 appended fields (100% ABI-preserving!)
  int32_t cache_policy;          // 0 = classic_lru, 1 = w_tinylfu_slru_bypass
  int32_t use_pinned_cold_arena; // 1 = pack 56 GiB cold experts into pinned host arena (0 CPU memcpy on miss)
  int32_t has_mtp;               // 1 = MTP drafter enabled
  int32_t mtp_quant_q4;          // 1 = quantize MTP Q8_0 experts to Q4_0 at load time (-1.17 GiB VRAM, 2x draft speed)
  TensorSpec mtp_enorm;
  TensorSpec mtp_hnorm;
  TensorSpec mtp_eh_proj;
  TensorSpec mtp_hc_head_norm;
  TensorSpec mtp_hc_head_down;
  TensorSpec mtp_hc_head_up;
  LayerSpec mtp_layer;

  // Wave-10b appended fields (100% ABI-preserving!)
  int32_t use_q8x2;              // 0 = 8-bit Q8_1, 1 = 15-bit dual-byte Q8x2 (__dp4a)
  int32_t suffix_lookup;         // 0 = pure MTP, 1 = verified hybrid suffix/n-gram lookup + MTP

  // V8 appended fields (100% ABI-preserving!)
  int32_t mtp_draft_vocab;       // 0 = auto (65536 if vocab >= 131072 else full), <0 = full vocab, >0 = shortlist size
  int32_t tree_spec;             // 0 = linear MTP chain, 1 = top-2 root tree (K_alt=1, 0 extra drafts), 2 = top-2 root tree (K_alt=2)
};

struct RuntimeStats {
  int64_t backbone_vram_bytes;
  int64_t experts_vram_bytes;
  int64_t state_vram_bytes;
  int64_t total_vram_bytes;
  int64_t ple_host_ram_bytes;
  int64_t cold_experts_host_ram_bytes;
  int64_t strata_total_slots;
  int64_t strata_hits;
  int64_t strata_misses;
  int64_t strata_pcie_bytes;
  double strata_miss_copy_ms;
  int64_t ple_lookups;
  double ple_lookup_us_sum;
  int32_t cuda_graph_captured;
  int32_t pad0;

  // Wave-10 v2 appended stats
  int64_t mtp_vram_bytes;
  int64_t strata_bypass_misses;
  int64_t strata_admitted_misses;
  int64_t spec_rounds;
  int64_t spec_drafts_offered;
  int64_t spec_drafts_accepted;
  double spec_draft_ms;
  double spec_verify_ms;
  int32_t pinned_arena_active;
  int32_t mtp_graph_captured;

  // Wave-10b appended stats
  int64_t spec_suffix_drafts_offered;
  int64_t spec_suffix_drafts_accepted;
};

struct StrataScaleInfo {
  int32_t ep_rank;
  int32_t ep_size;
  int32_t ep_e_beg;
  int32_t ep_e_local;
  int32_t dist_device_id;
  int32_t dist_backend;         // 0=inproc_host, 1=cuda_p2p, 2=nccl_dlopen
  int32_t kv_is_fp16;
  int32_t batch_kv_is_fp16;
  int32_t splitk_enabled;
  int32_t max_batch_slots;
  int32_t max_batch_ver_m;
  int32_t max_context;
  int64_t local_experts_bytes;
  int64_t total_experts_bytes;
};

// -----------------------------------------------------------------------------
// Mapped shard container (supports file mmap OR caller-owned memory buffers)
// -----------------------------------------------------------------------------

struct MappedShard {
  int fd = -1;
  uint8_t* ptr = nullptr;
  size_t size = 0;
  bool owned_mmap = false;
  std::string path;

  void close() {
    if (owned_mmap && ptr && ptr != MAP_FAILED) {
      munmap(ptr, size);
    }
    if (fd >= 0) {
      ::close(fd);
    }
    fd = -1;
    ptr = nullptr;
    size = 0;
    owned_mmap = false;
    path.clear();
  }
};


static inline uint16_t fp32_to_fp16_bits(float f) {
  uint32_t x = 0;
  memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}


// Pure-host C ABI backend implementation hooks (defined in qwen_runtime_impl.cuh
// inside single device-module owner qwen_device_tu.cu; invoked by qwen_runtime.cu).
namespace cabi_impl {
void* strata_create(const strata::Qwen38Config* cfg, const strata::LayerSpec* layers, const strata::SplinePack* splines, int32_t n_shards, const char* const* shard_paths, const uint8_t* const* mem_shards, const int64_t* mem_sizes);
void* strata_create_distributed(const strata::Qwen38Config* cfg, const strata::LayerSpec* layers, const strata::SplinePack* splines, int32_t n_shards, const char* const* shard_paths, const uint8_t* const* mem_shards, const int64_t* mem_sizes, int32_t ep_rank, int32_t ep_size, int32_t device_id, int32_t group_id);
void strata_get_scale_info(void* handle, strata::StrataScaleInfo* out_info);
void strata_destroy(void* handle);
void strata_reset(void* handle);
void strata_reset_cache_stats(void* handle, int32_t flush_cache);
int32_t strata_step(void* handle, int32_t tok, int32_t pos, float* out_logits);
int32_t strata_prefill(void* handle, const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits);
int32_t strata_prefill_interruptible(void* handle, const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits, const volatile uint8_t* preempt_flag, int32_t* out_done_toks);
int32_t strata_spec_decode(void* handle, int32_t first_tok, int32_t start_pos, int32_t n_gen, int32_t draft_k, float min_p, int32_t* out_tokens);
int32_t strata_spec_decode_stream(void* handle, int32_t first_tok, int32_t start_pos, int32_t n_gen, int32_t draft_k, float min_p, const int32_t* stop_toks, int32_t n_stop_toks, strata::strata_token_cb_t on_tokens, void* user_data, int32_t* out_tokens);
int32_t strata_spec_verify_custom(void* handle, int32_t first_tok, int32_t start_pos, const int32_t* custom_drafts, int32_t draft_k, int32_t* out_accepted);
int32_t strata_generate_batch(void* handle, int32_t B, const int32_t* prompts_flat, const int32_t* prompt_offsets, int32_t n_gen, int32_t* out_tokens, double* out_prefill_ms, double* out_decode_ms);
int32_t strata_slot_pool_init(void* handle, int32_t max_slots);
int32_t strata_single_to_slot(void* handle, int32_t slot_id, int32_t kv_len);
int32_t strata_slot_to_single(void* handle, int32_t slot_id, int32_t kv_len);
int32_t strata_slot_step_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* toks, const int32_t* positions, int32_t* out_next_toks, float* out_logits);
int32_t strata_slot_spec_step_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* positions, int32_t draft_k, int32_t* out_emitted, int32_t* out_counts);
int32_t strata_slot_prefill_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* toks_flat, const int32_t* tok_offsets, const int32_t* start_positions, int32_t* out_first_toks, float* out_logits);
int32_t strata_warmup_batch_graphs(void* handle, int32_t max_slots, int32_t draft_k);
int32_t strata_prefix_save(void* handle, int32_t kv_len);
int32_t strata_slot_prefix_save(void* handle, int32_t slot_id, int32_t kv_len);
int32_t strata_prefix_restore(void* handle, int32_t snap_id);
void strata_prefix_free(void* handle, int32_t snap_id);
int32_t strata_resume_lm_head(void* handle, float* out_last_logits);
int32_t strata_get_cached_argmax(void* handle);
void strata_get_telemetry(void* handle, float* out_excess, float* out_tail);
void strata_get_stats(void* handle, strata::RuntimeStats* out_stats);
void strata_slot_release(void* handle, int32_t slot_id);
int32_t strata_get_vmm_stats(void* handle, int64_t* out_mapped_bytes, int64_t* out_cap_bytes, int64_t* out_free_cache_bytes, int64_t* out_peak_bytes);
int64_t strata_get_vmm_warm_cap(void* handle);
float strata_set_single_yarn(void* handle, int32_t need_ctx);
float strata_set_slot_yarn(void* handle, int32_t slot_id, int32_t need_ctx);
int32_t strata_get_yarn_info(void* handle, float* out_orig_max_pos, float* out_max_yarn, int32_t* out_dynamic);
int32_t strata_get_moe_info(void* handle, int32_t* out_mode, float* out_mass_thresh, int32_t* out_min_k, int32_t* out_max_k, int64_t* out_experts_vram_bytes);
void strata_test_dequant_row(int32_t qtype, const uint8_t* src, float* dst, int32_t cols);
void strata_set_batch_spec_params(void* handle, float min_p, int32_t min_k);
void strata_clear_suffix_cache(void* handle);
void strata_set_prefill_chunk(void* handle, int32_t chunk_m);
void strata_set_prefill_profile(void* handle, int32_t enabled);
void strata_set_w3_fp4_prefill(int32_t mode);
void strata_set_v135_lt_mask(void* handle, int32_t mask);
int32_t strata_hotswap_moe(void* handle, int32_t target_mode, float mass_thresh, int32_t min_k, int32_t max_k, int64_t vmm_cap_mib, int64_t vmm_warm_mib);
int32_t strata_sleep(void* handle, int32_t level);
int32_t strata_wake_up(void* handle);
int32_t strata_is_sleeping(void* handle);
void strata_set_qsa_enabled(void* handle, int32_t enabled);
void strata_test_q8x2_quant_dequant(const float* src, float* dst, int32_t cols);
int32_t strata_load_dflash2(void* handle, const char* dir_path);
void strata_set_dflash2_enabled(void* handle, int32_t enabled);
int32_t strata_load_loop_pack(void* handle, const char* dir_path);
int32_t strata_set_default_loop_passes(void* handle, int32_t num_passes);
int32_t strata_set_single_loop_passes(void* handle, int32_t num_passes);
int32_t strata_set_slot_loop_passes(void* handle, int32_t slot_id, int32_t num_passes);
float strata_set_default_loop_cd_omega(void* handle, float omega);
float strata_set_single_loop_cd_omega(void* handle, float omega);
float strata_set_slot_loop_cd_omega(void* handle, int32_t slot_id, float omega);
int32_t strata_get_loop_info(void* handle, int32_t* out_loaded, int32_t* out_default_passes, int32_t* out_max_passes, int32_t* out_core_start, int32_t* out_core_end);
int32_t strata_get_loop_cond_graph_info(void* handle, int32_t* out_compiled, int32_t* out_runtime_enabled, int32_t* out_captured_slots, uint64_t* out_total_launches, int32_t* out_last_halted_pass);
int32_t strata_set_loop_halt_eps(void* handle, float halt_eps);
int32_t strata_set_loop_halt_eps_by_pass(void* handle, int32_t enabled, const float* eps_by_pass_8);
int32_t strata_get_last_tok_vel(void* handle, float* out_vel, int32_t max_m);
int32_t strata_set_w2_draft_lm_head(void* handle, const uint8_t* host_ptr, int32_t rows, int32_t cols, int64_t nbytes, const int32_t* vocab_map);
int32_t strata_load_w2_draft_lm_head_vmap_file(void* handle, const char* file_path, const char* vmap_path, int64_t file_offset, int32_t rows, int32_t cols, int64_t nbytes);
int32_t strata_load_w2_draft_lm_head_file(void* handle, const char* file_path, int64_t file_offset, int32_t rows, int32_t cols, int64_t nbytes);
void strata_set_moe_union_budget(void* handle, int32_t cap_per_req, int32_t cap_max, int32_t keep_min, float beta);
void strata_set_moe_union_cap(void* handle, int32_t cap_per_req, int32_t cap_max, int32_t keep_core, float beta);
void strata_set_moe_skip_mask(void* handle, uint64_t skip_mask);
void strata_set_moe_mass_prune(void* handle, float mass_thresh, int32_t min_k, int32_t max_k, int32_t prune_all);
void strata_set_spec_verify_params(void* handle, int32_t accept_top_k, float accept_margin, float accept_soft, int32_t mtp_sample);
int32_t strata_slot_spec_step_batch_ex(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* positions, int32_t draft_k, const strata::SlotSpecParams* slot_params, int32_t* out_emitted, int32_t* out_counts);
int32_t strata_slot_spec_last_noeos(void* handle, int32_t B, int32_t* out_noeos);
int32_t strata_slot_set_grammar_bitmaps(void* handle, const uint32_t* host_bitmaps, int32_t n_rows, int32_t words_per_row);
int32_t strata_slot_set_grammar_draft_cb(void* handle, ::StrataGrammarDraftCb cb, void* ctx);
int32_t strata_cuda_device_name(char* buf, int32_t max_len);
int32_t strata_load_vision_ex(void* handle, const char* model_dir, int32_t dynamic_mode);
int32_t strata_load_vision(void* handle, const char* model_dir);
int32_t strata_get_vision_mode(void* handle);
int32_t strata_get_vision_info(void* handle, int32_t* out_loaded, int32_t* out_hidden, int32_t* out_patch_size, int32_t* out_merge_size, int64_t* out_vram_bytes);
int32_t strata_vision_encode_image(void* handle, const float* patches_f32, int32_t grid_t, int32_t grid_h, int32_t grid_w, float* out_embeds_host);
int32_t strata_prefill_vision(void* handle, const int32_t* toks, int32_t n_tok, int32_t start_pos, const int32_t* mrope_pos3, int32_t rope_delta, const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis, int32_t want_logits, float* out_logits);
int32_t strata_slot_prefill_vision(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_tok, int32_t start_pos, const int32_t* mrope_pos3, int32_t rope_delta, const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis, int32_t want_logits, float* out_logits);
int32_t strata_seed_shared_sam(void* handle, const int32_t* toks, int32_t n_toks);
int32_t strata_set_rope_delta(void* handle, int32_t slot_id, int32_t delta);
int64_t strata_slot_prefix_state_bytes(void* h, int32_t sid, int32_t kv_len);
int64_t strata_slot_export_prefix_state(void* h, int32_t sid, int32_t kv_len, uint8_t* out, int64_t cap);
int32_t strata_slot_import_prefix_state(void* h, int32_t sid, const uint8_t* in, int64_t nbytes);
int32_t strata_slot_set_cpu_suffix_hints(void* h, int32_t sid, const int32_t* ids, int32_t len);
int32_t strata_slot_set_cpu_suffix_hints_ex(void* handle, int32_t slot_id, const int32_t* hint_ids, int32_t hint_len, int32_t matched_len, int32_t from_cursor, int32_t source_kind, int32_t recommended_tier);
const uint8_t* strata_get_ple_host_ptr(void* h, int64_t* out_nbytes, int32_t* out_row_bytes);
int32_t strata_slot_loopd_pipeline(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t* out_toks, int32_t* out_eos_guard_saves);
int32_t strata_load_loopd_lora(void* handle, const char* ldra_path);
int32_t strata_get_loopd_info(void* handle, int32_t* out_lora_loaded, int32_t* out_rank, int32_t* out_has_bridge, int64_t* out_vram_bytes);
int32_t strata_test_loopd_parity(void* handle, int32_t slot_id, const int32_t* prompt_toks, int32_t n_prompt, int32_t n_steps, int32_t target_T, int32_t* out_ref_toks, int32_t* out_pipe_toks, float* out_unsafe_excess);
int32_t strata_extract_loopd_teacher(void* handle, const int32_t* prompt_toks, int32_t n_prompt, int32_t n_gen, int32_t target_T, int32_t top_k, int32_t* out_rollout_toks, int32_t* out_topk_ids, float* out_topk_probs, uint16_t* out_p1_anchor_f16, uint16_t* out_p1_s0_f16, uint16_t* out_pT_hfinal_f16);
int32_t strata_slot_loop_self_spec(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k_df2, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t self_spec_mode, int32_t* out_toks, int32_t* out_eos_guard_saves);
int32_t strata_slot_ponder_on_fork(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k_df2, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, float tau_ponder, float fork_omega, int32_t* out_toks, int32_t* out_eos_guard_saves);
int32_t strata_test_half_verify_logits(void* handle, int32_t slot_id, const int32_t* toks, int32_t N, int32_t pos0, int32_t target_T, int32_t run_half, float* out_logits_f32);
int32_t strata_slot_spec_devloop(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t* out_toks, int32_t* out_eos_guard_saves);
int32_t strata_slot_spec_devloop_batch(void* handle, int32_t B, const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* pos0s, int32_t draft_k, int32_t max_rounds, const int32_t* token_budgets, const strata::SlotSpecParams* sp_arr, const int32_t* eos_ids, int32_t n_eos, const int32_t* ignore_eos_arr, const int32_t* block_premature_eos_arr, int32_t out_stride, int32_t* out_toks, int32_t* out_counts, int32_t* out_eos_guard_saves);
int32_t strata_extract_dflash2_taps(void* handle, const int32_t* toks, int32_t n_toks, int32_t loop_passes, uint16_t* out_bf16_feats);
int32_t strata_df2_copy_last_taps(void* handle, float* host_out, int32_t max_rows);
int32_t strata_extract_dflash2_taps_and_hfinal(void* handle, const int32_t* toks, int32_t n_toks, int32_t loop_passes, uint16_t* out_bf16_feats, uint16_t* out_bf16_h_final);
int32_t strata_export_lm_head_fp16(void* handle, uint16_t* out_fp16);
int32_t strata_load_photon_ex(void* handle, const char* hfp_path, int32_t threshold, int32_t lazy_spans, int32_t front_anchor, int32_t tail_exact, float adaptive_r_thresh, int32_t decode_lazy);
int32_t strata_load_photon(void* handle, const char* hfp_path, int32_t threshold, int32_t lazy_spans);
int32_t strata_load_photon_c4(void* handle, const char* hfp_c4_path, float adaptive_r_c4);
int32_t strata_slot_prefill_photon_ex(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_toks, int32_t start_pos, float adaptive_r_override, int32_t force_c4, int32_t* out_first_tok, float* out_logits);
int32_t strata_slot_prefill_photon(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_toks, int32_t start_pos, int32_t* out_first_tok, float* out_logits);
int32_t strata_slot_photon_lazy_tick(void* handle, int32_t slot_id);
int32_t strata_get_photon_info(void* handle, int32_t* out_loaded, int32_t* out_compress_factor, int32_t* out_threshold, int32_t* out_lazy_spans, int64_t* out_vram_bytes);
int32_t strata_get_photon_info_ex(void* handle, int32_t* out_front_anchor, int32_t* out_tail_exact, float* out_adaptive_r_thresh, int32_t* out_decode_lazy);
int32_t strata_get_photon_c4_info(void* handle, int32_t* out_c4_loaded, float* out_adaptive_r_c4, int64_t* out_c4_weight_bytes);
int32_t strata_extract_photon_teacher_v2(void* handle, const int32_t* toks, int32_t n_toks, int32_t compress_factor, uint16_t* out_hbar2_f16, uint16_t* out_qsa_k_ex_f16, uint16_t* out_qsa_v_ex_f16, uint16_t* out_qsa_idxk_ex_f16, uint16_t* out_qsa_kc_f16, uint16_t* out_qsa_vc_f16, uint16_t* out_qsa_idxkc_f16, uint16_t* out_gdn_qkv_c_f16, float* out_gdn_ba_c_f32, uint16_t* out_gdn_S_ex_f16, float* out_gdn_dt_a_f32, float* out_qsa_knorm_f32, float* out_qsa_idxknorm_f32, int32_t n_q_probes, uint16_t* out_qsa_q_ex_f16, uint16_t* out_qsa_idxq_ex_f16);
int32_t strata_extract_photon_teacher(void* handle, const int32_t* toks, int32_t n_toks, int32_t compress_factor, uint16_t* out_hbar2_f16, uint16_t* out_qsa_k_ex_f16, uint16_t* out_qsa_v_ex_f16, uint16_t* out_qsa_idxk_ex_f16, uint16_t* out_qsa_kc_f16, uint16_t* out_qsa_vc_f16, uint16_t* out_qsa_idxkc_f16, uint16_t* out_gdn_qkv_c_f16, float* out_gdn_ba_c_f32, uint16_t* out_gdn_S_ex_f16, float* out_gdn_dt_a_f32, float* out_qsa_knorm_f32, float* out_qsa_idxknorm_f32);
int32_t strata_load_l20_probe(void* handle, const char* path, float tau_override);
int32_t strata_extract_l20_traces(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t max_steps, int32_t draft_k, uint16_t* out_h20_fp16, uint16_t* out_emb_fp16, uint8_t* out_rejected, int32_t* out_draft_pos, int32_t max_samples);
int32_t strata_load_l12_probe(void* handle, const char* path, float tau_override);
int32_t strata_extract_l12_traces(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t max_steps, int32_t draft_k, uint16_t* out_h12_fp16, uint16_t* out_emb_fp16, uint8_t* out_rejected, int32_t* out_draft_pos, int32_t max_samples);
int32_t strata_slot_sparse_self_spec(void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k, int32_t max_rounds, int32_t token_budget, const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos, int32_t block_premature_eos, int32_t* out_toks, int32_t* out_eos_guard_saves);
int32_t strata_get_dense_int8_info(void* handle, int32_t* out_loaded, int32_t* out_n_tensors, int64_t* out_vram_bytes);
int32_t strata_extract_dflash2_teacher(void* handle, const int32_t* toks, int32_t n_toks, int32_t top_k, uint16_t* out_taps_bf16, int32_t* out_topk_ids, float* out_topk_logits, float* out_lse_f32, float* out_unsafe_excess);
int32_t strata_export_dflash2_shared_weights(void* handle, uint16_t* out_tok_embd_bf16, uint16_t* out_lm_head_bf16);
int32_t strata_dflash2_debug_draft(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t anchor_tok, int32_t draft_k, int32_t use_w2_shortlist, int32_t* out_drafts, int32_t* out_top_ids, float* out_top_vals, float* out_sel_hid, uint16_t* out_taps_bf16);
int32_t strata_load_lm_cert_sketch(void* handle, const char* path);
int32_t strata_eval_lm_cert_skip_on_prompt(void* handle, const int32_t* prompt_ids, int32_t prompt_len, int32_t n_decode_steps, int32_t draft_k, int32_t max_cands, int32_t* out_total_rows, int32_t* out_direct_pass, int32_t* out_refine_pass, int32_t* out_exact_matches, double* out_avg_cands, double* out_cert_ms, double* out_full_ms);
int32_t strata_collect_moe_hessians(void* handle, const int32_t* toks_flat, const int32_t* seq_offs, int32_t n_seqs, float* out_H_gu, float* out_H_dn);
int32_t strata_get_hyperdrive_stats(void* handle, StrataHyperdriveCStats* out);
int32_t strata_qwen_orbital_init(void* handle, uint64_t tier_commit_hash, int32_t max_slots, int32_t max_forced, int32_t sink_blks, int32_t local_blks);
void*   strata_qwen_orbital_get_ring_ptr(void* handle, int32_t* out_max_slots);
int32_t strata_qwen_orbital_set_forced_blocks(void* handle, int32_t slot_id, uint64_t tier_commit_hash, const uint32_t* blk_ids, int32_t count, int32_t query_pos, uint32_t max_l1_blk_hint, uint32_t flags);
int32_t strata_qwen_orbital_clear_slot(void* handle, int32_t slot_id);
int32_t strata_qwen_orbital_get_stats(void* handle, StrataQwenOrbitalStats* out_stats);
int32_t strata_qwen_orbital_disable(void* handle);
int32_t strata_set_kv_codec_mode(void* handle, int32_t mode, int32_t codec_sms);
int32_t strata_get_kv_codec_stats(void* handle, StrataKvCodecStats* out_stats);
void*   strata_get_grammar_mailbox_ptr(void* handle, uint64_t* out_bytes);
int32_t strata_slot_set_async_grammar(void* handle, int32_t slot_id, uint64_t generation, int32_t enable);
int32_t strata_slot_clear_async_grammar_carryover(void* handle, int32_t slot_id);
int32_t strata_get_grammar_mailbox_stats(void* handle, StrataAsyncGrammarStats* out_stats);
}  // namespace cabi_impl

}  // namespace strata
