/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * qwen_cabi.h — Canonical C11/C++17 ABI for `libstrata_qwen38_cuda.so`
 *               (and `libstrata_qwen38_hip.so`)
 *
 * Extracted verbatim from all `extern "C"` definitions inside:
 *   - engines/qwen/qwen_runtime.cu (140 exported functions)
 *   - engines/qwen/strata_ondevice_loop.cuh (8 exported functions)
 * Total: 148 exported C ABI symbols.
 *
 * Zero CUDA/HIP/device types; uses only standard `<stddef.h>` and `<stdint.h>`.
 * Struct layouts match `namespace strata` definitions and `zig/src/cabi.zig`
 * byte-for-byte.
 * ============================================================================ */

#ifndef STRATA_QWEN_CABI_H
#define STRATA_QWEN_CABI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define STRATA_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define STRATA_API __attribute__((visibility("default")))
#else
#define STRATA_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Binary-Exact POD ABI Structs & Callback Typedef
 *
 * Note: `StrataTensorSpec`, `StrataLayerSpec`, `StrataQwen38Config`,
 * `StrataSplinePack`, `StrataRuntimeStats`, and `StrataSlotSpecParams` use a
 * `Strata*` prefix at global C scope so `strata_qwen38_flash.cu` can later
 * `#include "qwen_cabi.h"` without colliding with `strata::*` structs.
 * `StrataScaleInfo` lives in `namespace strata` in the monolith and
 * `StrataHyperdriveCStats` lives at global scope (to be deduplicated once
 * `strata_qwen38_flash.cu` includes this header directly).
 * ============================================================================ */

typedef struct StrataTensorSpec {
  int32_t shard_idx;     /* index into shard_paths (or mem_shards) */
  int32_t qtype;         /* GGML type ID */
  int32_t rows;          /* ne1 (or 1 for 1D) */
  int32_t cols;          /* ne0 */
  int32_t n_experts;     /* ne2 (1 for 2D/1D, 512 for MoE expert stacks) */
  int32_t row_bytes;     /* bytes per row of length cols */
  int64_t file_offset;   /* byte offset inside shard */
  int64_t nbytes;        /* total tensor bytes */
} StrataTensorSpec;

typedef struct StrataLayerSpec {
  int32_t is_full;       /* 0 = GDN (linear_attention), 1 = full_attention */
  int32_t is_ple;        /* 1 on layer 1 (PLE injection before attn HC mix) */
  int32_t state_index;   /* index into linear_states or full_kv_caches */
  int32_t pad0;

  /* Hyper-Connections (attn + ffn) */
  StrataTensorSpec hc_attn_norm;
  StrataTensorSpec hc_attn_down;
  StrataTensorSpec hc_attn_up;
  StrataTensorSpec hc_attn_inject;

  StrataTensorSpec hc_ffn_norm;
  StrataTensorSpec hc_ffn_down;
  StrataTensorSpec hc_ffn_up;
  StrataTensorSpec hc_ffn_inject;

  /* PLE layer tensors (only valid if is_ple == 1) */
  StrataTensorSpec ple_key;
  StrataTensorSpec ple_value;
  StrataTensorSpec ple_norm_key;
  StrataTensorSpec ple_norm_query;
  StrataTensorSpec ple_norm_conv;
  StrataTensorSpec ple_conv1d;

  /* GDN tensors (only valid if is_full == 0) */
  StrataTensorSpec ssm_qkv;
  StrataTensorSpec ssm_gate;
  StrataTensorSpec ssm_beta;
  StrataTensorSpec ssm_alpha;
  StrataTensorSpec ssm_conv1d;
  StrataTensorSpec ssm_dt;
  StrataTensorSpec ssm_a;
  StrataTensorSpec ssm_norm;
  StrataTensorSpec ssm_out;

  /* Full Attention tensors (only valid if is_full == 1) */
  StrataTensorSpec attn_q;
  StrataTensorSpec attn_k;
  StrataTensorSpec attn_v;
  StrataTensorSpec attn_o;
  StrataTensorSpec attn_q_norm;
  StrataTensorSpec attn_k_norm;

  /* MoE + Shared Expert */
  StrataTensorSpec ffn_gate_inp;
  StrataTensorSpec ffn_gate_exps;
  StrataTensorSpec ffn_up_exps;
  StrataTensorSpec ffn_down_exps;
  StrataTensorSpec ffn_gate_inp_shexp;
  StrataTensorSpec ffn_gate_shexp;
  StrataTensorSpec ffn_up_shexp;
  StrataTensorSpec ffn_down_shexp;
} StrataLayerSpec;

typedef struct StrataQwen38Config {
  int32_t n_layers;
  int32_t n_linear;
  int32_t n_full;
  int32_t hidden;
  int32_t vocab;
  int32_t hc_count;
  int32_t hc_lowrank;

  /* Full attention */
  int32_t n_heads;
  int32_t n_kv_heads;
  int32_t head_dim;
  int32_t rotary_dim;
  int32_t max_context;
  float   rope_theta;
  float   rms_eps;

  /* GDN */
  int32_t gdn_key_heads;
  int32_t gdn_value_heads;
  int32_t gdn_key_dim;
  int32_t gdn_value_dim;
  int32_t gdn_conv_kernel;

  /* MoE */
  int32_t n_experts;
  int32_t n_experts_used;
  int32_t moe_inter;
  int32_t shexp_inter;

  /* PLE / Host-RAM N-gram */
  int32_t  ple_layer_id;
  int32_t  ple_ngram_size;
  int32_t  ple_heads_per_ngram;
  int32_t  ple_n_heads;
  int32_t  ple_head_dim;
  int32_t  ple_conv_kernel;
  int32_t  ple_eos_token_id;
  int32_t  pad0;
  uint64_t ple_multipliers[8];
  uint32_t ple_head_offsets[32];
  uint32_t ple_head_vocab_sizes[32];

  /* Runtime execution options */
  int32_t is_neutr;
  int32_t use_cuda;
  int32_t exec_mode;             /* 0 = all_in_vram (auto-fallback if vram_budget_bytes >= 0), 1 = strata_tiered_cache */
  int32_t use_cuda_graph;
  int64_t vram_budget_bytes;     /* >0: tiered cache cap; 0: auto-size on fallback; <0: strict all_in_vram */

  /* Global tensors */
  StrataTensorSpec tok_embd;
  StrataTensorSpec lm_head;
  StrataTensorSpec hc_head_norm;
  StrataTensorSpec hc_head_down;
  StrataTensorSpec hc_head_up;
  StrataTensorSpec ple_table;

  /* Wave-10 v2 appended fields */
  int32_t          cache_policy;
  int32_t          use_pinned_cold_arena;
  int32_t          has_mtp;
  int32_t          mtp_quant_q4;
  StrataTensorSpec mtp_enorm;
  StrataTensorSpec mtp_hnorm;
  StrataTensorSpec mtp_eh_proj;
  StrataTensorSpec mtp_hc_head_norm;
  StrataTensorSpec mtp_hc_head_down;
  StrataTensorSpec mtp_hc_head_up;
  StrataLayerSpec  mtp_layer;

  /* Wave-10b appended fields */
  int32_t use_q8x2;
  int32_t suffix_lookup;

  /* Wave-13 V8 appended fields */
  int32_t mtp_draft_vocab;
  int32_t tree_spec;
} StrataQwen38Config;

typedef struct StrataSplinePack {
  const float*   data;      /* [4, total_M]: knots, values, left_inv, right_inv */
  const int64_t* offsets;   /* [TBL_COUNT + 1] */
  const float*   guards;    /* [TBL_COUNT, 4]: ex_lo, ex_hi, tl_lo, tl_hi */
  int64_t        total_M;
} StrataSplinePack;

typedef struct StrataRuntimeStats {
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
  double  strata_miss_copy_ms;
  int64_t ple_lookups;
  double  ple_lookup_us_sum;
  int32_t cuda_graph_captured;
  int32_t pad0;

  /* Wave-10 v2 appended stats */
  int64_t mtp_vram_bytes;
  int64_t strata_bypass_misses;
  int64_t strata_admitted_misses;
  int64_t spec_rounds;
  int64_t spec_drafts_offered;
  int64_t spec_drafts_accepted;
  double  spec_draft_ms;
  double  spec_verify_ms;
  int32_t pinned_arena_active;
  int32_t mtp_graph_captured;

  /* Wave-10b appended stats */
  int64_t spec_suffix_drafts_offered;
  int64_t spec_suffix_drafts_accepted;
} StrataRuntimeStats;

typedef struct StrataScaleInfo {
  int32_t ep_rank;
  int32_t ep_size;
  int32_t ep_e_beg;
  int32_t ep_e_local;
  int32_t dist_device_id;
  int32_t dist_backend;         /* 0=inproc_host, 1=cuda_p2p, 2=nccl_dlopen */
  int32_t kv_is_fp16;
  int32_t batch_kv_is_fp16;
  int32_t splitk_enabled;
  int32_t max_batch_slots;
  int32_t max_batch_ver_m;
  int32_t max_context;
  int64_t local_experts_bytes;
  int64_t total_experts_bytes;
} StrataScaleInfo;

typedef struct StrataSlotSpecParams {
  float    temp;             /* <= 0.0f => greedy T=0; > 0.0f => sampled */
  float    top_p;            /* (0, 1], default 1.0f */
  int32_t  top_k;            /* <= 0 => full/64, else exact top_k (1..128) */
  float    min_p;            /* >= 0.0f, default 0.0f */
  uint64_t rng_seed;         /* unique per-slot per-round seed */
  int32_t  accept_top_k;     /* <= 1 => exact greedy; > 1 => fast greedy top-K */
  float    accept_margin;    /* fast greedy max_logit - draft_logit <= margin */
  float    accept_soft;      /* <= 0 => exact sampled; > 0 => fast sampled s */
  int32_t  think_mask_flags; /* bitmask for think/EOS/bias/ctrl/ban/grammar */
  float    think_close_bias; /* positive logit bias for </think> when bit 2 set */
  int32_t  mtp_sample;       /* 1 => draw MTP/DFlash2 draft from sampling law */
  int32_t  ban_tok_id;       /* bit 4: token ID banned while in thinking (<0 none) */
  int32_t  grammar_row_base; /* bit 5: row offset into grammar bitmaps (<0 none) */
  int32_t  slot_max_k;       /* 0 => batch K; <0 => force dk=0; >0 => per-slot cap */
} StrataSlotSpecParams;

typedef struct StrataHyperdriveCStats {
  uint64_t lenient_accepts;
  uint64_t exact_accepts;
  double   mean_lenient_nll;
  double   avg_k_eff;
  int32_t  skipped_moe_layers;
  int32_t  shortlist_vocab;
  uint64_t shortlist_fallbacks;
  float    lenient_eps;
  uint32_t pad0;
} StrataHyperdriveCStats;

#define STRATA_QWEN_ORBITAL_TIER_MAGIC     (0x4F524253u) /* "ORBS" (:8086 ONLY) */
#define STRATA_QWEN_ORBITAL_MAX_SLOTS      (64)
#define STRATA_QWEN_ORBITAL_MAX_FORCED     (128)
#define STRATA_QWEN_ORBITAL_QSA_BLK_TOKENS (4)

#if defined(__cplusplus)
#define STRATA_QWEN_ALIGNAS(n) alignas(n)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define STRATA_QWEN_ALIGNAS(n) _Alignas(n)
#elif defined(__GNUC__) || defined(__clang__)
#define STRATA_QWEN_ALIGNAS(n) __attribute__((aligned(n)))
#else
#define STRATA_QWEN_ALIGNAS(n)
#endif

/* Wire-identical 576B (9 cache lines) C2C coherent forced-block entry.
 * Mirrors glimmer_qsa4m::GlimmerOrbitalForcedBlocks & zig GlimmerOrbitalForcedBlocks. */
typedef struct StrataQwenOrbitalForcedBlocks {
  STRATA_QWEN_ALIGNAS(64) uint32_t seq_gen;           /* offset  0: even non-zero = published; odd = writer active */
  uint32_t seq_commit;        /* offset  4: must equal seq_gen after payload read */
  uint32_t tier_magic;        /* offset  8: must equal 0x4F524253u ("ORBS") */
  uint32_t count;             /* offset 12: valid QSA block IDs in blk_ids[0..count-1] (0..128) */
  uint64_t tier_commit_hash;  /* offset 16: non-zero :8086 tier commit hash (exact match) */
  int32_t  slot_id;           /* offset 24: target KV slot ID */
  int32_t  query_pos;         /* offset 28: informational query pos (-1 = wildcard) */
  uint32_t checksum_xor;      /* offset 32: position-mixed XOR integrity checksum */
  uint32_t flags;             /* offset 36: reserved flags */
  uint32_t max_l1_blk_hint;   /* offset 40: optional host n_l1_blks snapshot */
  uint32_t reserved[5];       /* offset 44..63: must be zero */
  uint32_t blk_ids[STRATA_QWEN_ORBITAL_MAX_FORCED]; /* offset 64..575: 512 B */
} StrataQwenOrbitalForcedBlocks;

/* 64B telemetry snapshot for Qwen 4 Tier 2 Orbital C2C forced-block injection. */
typedef struct StrataQwenOrbitalStats {
  STRATA_QWEN_ALIGNAS(8) uint64_t orbital_blocks_injected_total; /* offset  0: unique valid forced blocks ensured in qsa_sel_blks */
  uint64_t orbital_calls_total;           /* offset  8: selector rows processed with non-empty forced blocks */
  uint64_t orbital_evictions_total;       /* offset 16: interior non-sink/non-tail blocks replaced */
  uint64_t orbital_rejects_total;         /* offset 24: torn/bad-magic/hash/slot/count/checksum rejects */
  uint64_t tier_commit_hash;              /* offset 32: active :8086 tier commit hash (0 when disabled) */
  uint32_t tier_magic;                    /* offset 40: 0x4F524253u ("ORBS") when armed, else 0 */
  uint32_t last_status;                   /* offset 44: OrbitalStatus code from most recent read */
  int32_t  enabled;                       /* offset 48: 1 when armed, 0 otherwise */
  int32_t  max_slots;                     /* offset 52: ring slot capacity */
  int32_t  max_forced;                    /* offset 56: max forced blocks per slot (<= 128) */
  int32_t  qsa_blk_tokens;                /* offset 60: tokens per QSA block (4) */
} StrataQwenOrbitalStats;

typedef struct StrataKvCodecStats {
  STRATA_QWEN_ALIGNAS(8) int32_t mode;    /* 0=off, 1=cpu, 2=gpu */
  int32_t  green_ctx_active;              /* 1 if disjoint CUDA 13 Green Context active */
  int32_t  codec_sms;                     /* SMs assigned to codec partition */
  int32_t  reserved0;
  uint64_t encode_calls;
  uint64_t decode_calls;
  uint64_t raw_bytes_total;
  uint64_t compressed_bytes_total;
  uint64_t literal_fallbacks;
  uint64_t crc_errors;
  double   encode_ms_total;
  double   decode_ms_total;
} StrataKvCodecStats;                     /* 80 bytes */

typedef struct StrataAsyncGrammarStats {
  STRATA_QWEN_ALIGNAS(8) int32_t initialized; /* 0 or 1 */
  int32_t  active_slots;                  /* slots with async grammar armed */
  int32_t  last_fail_closed;              /* 1 if last GPU wait failed closed */
  int32_t  max_compact_rows;              /* compact mask rows per staging frame */
  uint64_t req_epoch;
  uint64_t resp_epoch;
  uint64_t gpu_wait_hits;
  uint64_t gpu_wait_stalls;
  uint64_t gpu_timeouts;
  uint64_t gpu_wait_ns_total;
} StrataAsyncGrammarStats;                /* 64 bytes */

typedef int32_t (*strata_token_cb_t)(const int32_t* toks, int32_t n_toks, void* user_data);

/* Option A1 post-draft grammar FSM validation callback (called synchronously on scheduler thread
 * after Step-1 drafts are finalized and before Step-2 packing/verify).
 * drafts: [B * 16] stride 16; in_out_slot_k: [B] (callback may only shrink kb);
 * in_gram_active: [B] (1 if grammar active); out_row_base: [B] (updated row base, -1 if inactive);
 * out_host_bitmaps: receives callback-owned contiguous [n_total_rows, words_per_row] host buffer.
 * Returns n_total_rows >= 0 on success, < 0 on error. */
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

/* ============================================================================
 * 1. Lifecycle & Metadata Queries
 * ============================================================================ */

STRATA_API void* strata_create(
    const StrataQwen38Config* cfg,
    const StrataLayerSpec* layers,
    const StrataSplinePack* splines,
    int32_t n_shards,
    const char* const* shard_paths,
    const uint8_t* const* mem_shards,
    const int64_t* mem_sizes);

STRATA_API void* strata_create_distributed(
    const StrataQwen38Config* cfg,
    const StrataLayerSpec* layers,
    const StrataSplinePack* splines,
    int32_t n_shards,
    const char* const* shard_paths,
    const uint8_t* const* mem_shards,
    const int64_t* mem_sizes,
    int32_t ep_rank,
    int32_t ep_size,
    int32_t device_id,
    int32_t group_id);

STRATA_API void    strata_get_scale_info(void* handle, StrataScaleInfo* out_info);
STRATA_API void    strata_destroy(void* handle);
STRATA_API void    strata_reset(void* handle);
STRATA_API void    strata_reset_cache_stats(void* handle, int32_t flush_cache);
STRATA_API int32_t strata_cuda_device_name(char* buf, int32_t max_len);

/* ============================================================================
 * 2. Core Step, Prefill & Single-Sequence Speculative Decode
 * ============================================================================ */

STRATA_API int32_t strata_step(
    void* handle,
    int32_t tok,
    int32_t pos,
    float* out_logits);

STRATA_API int32_t strata_prefill(
    void* handle,
    const int32_t* toks,
    int32_t n_toks,
    int32_t start_pos,
    float* out_last_logits);

STRATA_API int32_t strata_prefill_interruptible(
    void* handle,
    const int32_t* toks,
    int32_t n_toks,
    int32_t start_pos,
    float* out_last_logits,
    const volatile uint8_t* preempt_flag,
    int32_t* out_done_toks);

STRATA_API int32_t strata_spec_decode(
    void* handle,
    int32_t first_tok,
    int32_t start_pos,
    int32_t n_gen,
    int32_t draft_k,
    float min_p,
    int32_t* out_tokens);

STRATA_API int32_t strata_spec_decode_stream(
    void* handle,
    int32_t first_tok,
    int32_t start_pos,
    int32_t n_gen,
    int32_t draft_k,
    float min_p,
    const int32_t* stop_toks,
    int32_t n_stop_toks,
    strata_token_cb_t on_tokens,
    void* user_data,
    int32_t* out_tokens);

STRATA_API int32_t strata_spec_verify_custom(
    void* handle,
    int32_t first_tok,
    int32_t start_pos,
    const int32_t* custom_drafts,
    int32_t draft_k,
    int32_t* out_accepted);

STRATA_API int32_t strata_generate_batch(
    void* handle,
    int32_t B,
    const int32_t* prompts_flat,
    const int32_t* prompt_offsets,
    int32_t n_gen,
    int32_t* out_tokens,
    double* out_prefill_ms,
    double* out_decode_ms);

/* ============================================================================
 * 3. Continuous Batching & Slot Pool
 * ============================================================================ */

STRATA_API int32_t strata_slot_pool_init(void* handle, int32_t max_slots);
STRATA_API int32_t strata_single_to_slot(void* handle, int32_t slot_id, int32_t kv_len);
STRATA_API int32_t strata_slot_to_single(void* handle, int32_t slot_id, int32_t kv_len);
STRATA_API void    strata_slot_release(void* handle, int32_t slot_id);

STRATA_API int32_t strata_slot_step_batch(
    void* handle,
    int32_t B,
    const int32_t* slot_ids,
    const int32_t* toks,
    const int32_t* positions,
    int32_t* out_next_toks,
    float* out_logits);

STRATA_API int32_t strata_slot_spec_step_batch(
    void* handle,
    int32_t B,
    const int32_t* slot_ids,
    const int32_t* cur_toks,
    const int32_t* positions,
    int32_t draft_k,
    int32_t* out_emitted,
    int32_t* out_counts);

STRATA_API int32_t strata_slot_spec_step_batch_ex(
    void* handle,
    int32_t B,
    const int32_t* slot_ids,
    const int32_t* cur_toks,
    const int32_t* positions,
    int32_t draft_k,
    const StrataSlotSpecParams* slot_params,
    int32_t* out_emitted,
    int32_t* out_counts);

STRATA_API int32_t strata_slot_spec_last_noeos(
    void* handle,
    int32_t B,
    int32_t* out_noeos);

STRATA_API int32_t strata_slot_prefill_batch(
    void* handle,
    int32_t B,
    const int32_t* slot_ids,
    const int32_t* toks_flat,
    const int32_t* tok_offsets,
    const int32_t* start_positions,
    int32_t* out_first_toks,
    float* out_logits);

STRATA_API int32_t strata_warmup_batch_graphs(
    void* handle,
    int32_t max_slots,
    int32_t draft_k);

STRATA_API int32_t strata_slot_set_grammar_bitmaps(
    void* handle,
    const uint32_t* host_bitmaps,
    int32_t n_rows,
    int32_t words_per_row);

STRATA_API int32_t strata_slot_set_grammar_draft_cb(
    void* handle,
    StrataGrammarDraftCb cb,
    void* ctx);

STRATA_API int32_t strata_slot_set_cpu_suffix_hints(
    void* h,
    int32_t sid,
    const int32_t* ids,
    int32_t len);

STRATA_API int32_t strata_slot_set_cpu_suffix_hints_ex(
    void* handle,
    int32_t slot_id,
    const int32_t* hint_ids,
    int32_t hint_len,
    int32_t matched_len,
    int32_t from_cursor,
    int32_t source_kind,
    int32_t recommended_tier);

/* ============================================================================
 * 4. Prefix Cache & Persistent Checkpoints
 * ============================================================================ */

STRATA_API int32_t strata_prefix_save(void* handle, int32_t kv_len);
STRATA_API int32_t strata_slot_prefix_save(void* handle, int32_t slot_id, int32_t kv_len);
STRATA_API int32_t strata_prefix_restore(void* handle, int32_t snap_id);
STRATA_API void    strata_prefix_free(void* handle, int32_t snap_id);
STRATA_API int32_t strata_resume_lm_head(void* handle, float* out_last_logits);
STRATA_API int32_t strata_get_cached_argmax(void* handle);

STRATA_API int64_t strata_slot_prefix_state_bytes(void* h, int32_t sid, int32_t kv_len);
STRATA_API int64_t strata_slot_export_prefix_state(
    void* h,
    int32_t sid,
    int32_t kv_len,
    uint8_t* out,
    int64_t cap);
STRATA_API int32_t strata_slot_import_prefix_state(
    void* h,
    int32_t sid,
    const uint8_t* in,
    int64_t nbytes);

STRATA_API const uint8_t* strata_get_ple_host_ptr(
    void* h,
    int64_t* out_nbytes,
    int32_t* out_row_bytes);

/* ============================================================================
 * 5. Telemetry, Stats, VMM, YaRN & Runtime Controls
 * ============================================================================ */

STRATA_API void    strata_get_telemetry(void* handle, float* out_excess, float* out_tail);
STRATA_API void    strata_get_stats(void* handle, StrataRuntimeStats* out_stats);
STRATA_API int32_t strata_get_vmm_stats(
    void* handle,
    int64_t* out_mapped_bytes,
    int64_t* out_cap_bytes,
    int64_t* out_free_cache_bytes,
    int64_t* out_peak_bytes);
STRATA_API int64_t strata_get_vmm_warm_cap(void* handle);

STRATA_API float   strata_set_single_yarn(void* handle, int32_t need_ctx);
STRATA_API float   strata_set_slot_yarn(void* handle, int32_t slot_id, int32_t need_ctx);
STRATA_API int32_t strata_get_yarn_info(
    void* handle,
    float* out_orig_max_pos,
    float* out_max_yarn,
    int32_t* out_dynamic);

STRATA_API int32_t strata_get_moe_info(
    void* handle,
    int32_t* out_mode,
    float* out_mass_thresh,
    int32_t* out_min_k,
    int32_t* out_max_k,
    int64_t* out_experts_vram_bytes);

STRATA_API int32_t strata_hotswap_moe(
    void* handle,
    int32_t target_mode,
    float mass_thresh,
    int32_t min_k,
    int32_t max_k,
    int64_t vmm_cap_mib,
    int64_t vmm_warm_mib);

STRATA_API int32_t strata_sleep(void* handle, int32_t level);
STRATA_API int32_t strata_wake_up(void* handle);
STRATA_API int32_t strata_is_sleeping(void* handle);

STRATA_API void    strata_set_batch_spec_params(void* handle, float min_p, int32_t min_k);
STRATA_API void    strata_clear_suffix_cache(void* handle);
STRATA_API void    strata_set_prefill_chunk(void* handle, int32_t chunk_m);
STRATA_API void    strata_set_prefill_profile(void* handle, int32_t enabled);
STRATA_API void    strata_set_w3_fp4_prefill(int32_t mode);
STRATA_API void    strata_set_v135_lt_mask(void* handle, int32_t mask);
STRATA_API void    strata_set_qsa_enabled(void* handle, int32_t enabled);
STRATA_API void    strata_set_moe_union_budget(
    void* handle,
    int32_t cap_per_req,
    int32_t cap_max,
    int32_t keep_min,
    float beta);
STRATA_API void    strata_set_moe_union_cap(
    void* handle,
    int32_t cap_per_req,
    int32_t cap_max,
    int32_t keep_core,
    float beta);
STRATA_API void    strata_set_moe_skip_mask(void* handle, uint64_t skip_mask);
STRATA_API void    strata_set_moe_mass_prune(
    void* handle,
    float mass_thresh,
    int32_t min_k,
    int32_t max_k,
    int32_t prune_all);
STRATA_API void    strata_set_spec_verify_params(
    void* handle,
    int32_t accept_top_k,
    float accept_margin,
    float accept_soft,
    int32_t mtp_sample);
STRATA_API int32_t strata_seed_shared_sam(void* handle, const int32_t* toks, int32_t n_toks);
STRATA_API int32_t strata_set_rope_delta(void* handle, int32_t slot_id, int32_t delta);
STRATA_API int32_t strata_get_last_tok_vel(void* handle, float* out_vel, int32_t max_m);
STRATA_API int32_t strata_get_dense_int8_info(
    void* handle,
    int32_t* out_loaded,
    int32_t* out_n_tensors,
    int64_t* out_vram_bytes);
STRATA_API int32_t strata_get_hyperdrive_stats(void* handle, StrataHyperdriveCStats* out);

/* ============================================================================
 * 5b. Tier 2 Orbital C2C Forced-Block Injection (:8086 Superluminal ONLY)
 *     Reuses Qwen 4's existing 4-token-block QSA selector (kQsaTopkBlks=512).
 *     Fail-closed rc=-2 on :8085 lossless, STRATA_NO_HYPERDRIVE=1, TP/EP>1, CPU.
 * ============================================================================ */

STRATA_API int32_t strata_qwen_orbital_init(
    void* handle,
    uint64_t tier_commit_hash,
    int32_t max_slots,
    int32_t max_forced,
    int32_t sink_blks,
    int32_t local_blks);
STRATA_API void*   strata_qwen_orbital_get_ring_ptr(
    void* handle,
    int32_t* out_max_slots);
STRATA_API int32_t strata_qwen_orbital_set_forced_blocks(
    void* handle,
    int32_t slot_id,
    uint64_t tier_commit_hash,
    const uint32_t* blk_ids,
    int32_t count,
    int32_t query_pos,
    uint32_t max_l1_blk_hint,
    uint32_t flags);
STRATA_API int32_t strata_qwen_orbital_clear_slot(
    void* handle,
    int32_t slot_id);
STRATA_API int32_t strata_qwen_orbital_get_stats(
    void* handle,
    StrataQwenOrbitalStats* out_stats);
STRATA_API int32_t strata_qwen_orbital_disable(void* handle);

/* ============================================================================
 * 6. DFlash-2, Draft LM Head Shortlist & LM Cert-Skip
 * ============================================================================ */

STRATA_API int32_t strata_load_dflash2(void* handle, const char* dir_path);
STRATA_API void    strata_set_dflash2_enabled(void* handle, int32_t enabled);
STRATA_API int32_t strata_set_w2_draft_lm_head(
    void* handle,
    const uint8_t* host_ptr,
    int32_t rows,
    int32_t cols,
    int64_t nbytes,
    const int32_t* vocab_map);
STRATA_API int32_t strata_load_w2_draft_lm_head_vmap_file(
    void* handle,
    const char* file_path,
    const char* vmap_path,
    int64_t file_offset,
    int32_t rows,
    int32_t cols,
    int64_t nbytes);
STRATA_API int32_t strata_load_w2_draft_lm_head_file(
    void* handle,
    const char* file_path,
    int64_t file_offset,
    int32_t rows,
    int32_t cols,
    int64_t nbytes);
STRATA_API int32_t strata_extract_dflash2_taps(
    void* handle,
    const int32_t* toks,
    int32_t n_toks,
    int32_t loop_passes,
    uint16_t* out_bf16_feats);
STRATA_API int32_t strata_df2_copy_last_taps(void* handle, float* host_out, int32_t max_rows);
STRATA_API int32_t strata_extract_dflash2_taps_and_hfinal(
    void* handle,
    const int32_t* toks,
    int32_t n_toks,
    int32_t loop_passes,
    uint16_t* out_bf16_feats,
    uint16_t* out_bf16_h_final);
STRATA_API int32_t strata_extract_dflash2_teacher(
    void* handle,
    const int32_t* toks,
    int32_t n_toks,
    int32_t top_k,
    uint16_t* out_taps_bf16,
    int32_t* out_topk_ids,
    float* out_topk_logits,
    float* out_lse_f32,
    float* out_unsafe_excess);
STRATA_API int32_t strata_export_dflash2_shared_weights(
    void* handle,
    uint16_t* out_tok_embd_bf16,
    uint16_t* out_lm_head_bf16);
STRATA_API int32_t strata_dflash2_debug_draft(
    void* handle,
    const int32_t* prompt_ids,
    int32_t prompt_len,
    int32_t anchor_tok,
    int32_t draft_k,
    int32_t use_w2_shortlist,
    int32_t* out_drafts,
    int32_t* out_top_ids,
    float* out_top_vals,
    float* out_sel_hid,
    uint16_t* out_taps_bf16);
STRATA_API int32_t strata_load_lm_cert_sketch(void* handle, const char* path);
STRATA_API int32_t strata_eval_lm_cert_skip_on_prompt(
    void* handle,
    const int32_t* prompt_ids,
    int32_t prompt_len,
    int32_t n_decode_steps,
    int32_t draft_k,
    int32_t max_cands,
    int32_t* out_total_rows,
    int32_t* out_direct_pass,
    int32_t* out_refine_pass,
    int32_t* out_exact_matches,
    double* out_avg_cands,
    double* out_cert_ms,
    double* out_full_ms);

/* ============================================================================
 * 7. Looped Core, LoopD Pipeline & Conditional Graphs
 * ============================================================================ */

STRATA_API int32_t strata_load_loop_pack(void* handle, const char* dir_path);
STRATA_API int32_t strata_set_default_loop_passes(void* handle, int32_t num_passes);
STRATA_API int32_t strata_set_single_loop_passes(void* handle, int32_t num_passes);
STRATA_API int32_t strata_set_slot_loop_passes(void* handle, int32_t slot_id, int32_t num_passes);
STRATA_API float   strata_set_default_loop_cd_omega(void* handle, float omega);
STRATA_API float   strata_set_single_loop_cd_omega(void* handle, float omega);
STRATA_API float   strata_set_slot_loop_cd_omega(void* handle, int32_t slot_id, float omega);
STRATA_API int32_t strata_get_loop_info(
    void* handle,
    int32_t* out_loaded,
    int32_t* out_default_passes,
    int32_t* out_max_passes,
    int32_t* out_core_start,
    int32_t* out_core_end);
STRATA_API int32_t strata_get_loop_cond_graph_info(
    void* handle,
    int32_t* out_compiled,
    int32_t* out_runtime_enabled,
    int32_t* out_captured_slots,
    uint64_t* out_total_launches,
    int32_t* out_last_halted_pass);
STRATA_API int32_t strata_set_loop_halt_eps(void* handle, float halt_eps);
STRATA_API int32_t strata_set_loop_halt_eps_by_pass(
    void* handle,
    int32_t enabled,
    const float* eps_by_pass_8);

STRATA_API int32_t strata_slot_loopd_pipeline(
    void* handle,
    int32_t slot_id,
    int32_t cur_tok,
    int32_t pos0,
    int32_t max_rounds,
    int32_t token_budget,
    const StrataSlotSpecParams* sp,
    const int32_t* eos_ids,
    int32_t n_eos,
    int32_t ignore_eos,
    int32_t block_premature_eos,
    int32_t* out_toks,
    int32_t* out_eos_guard_saves);
STRATA_API int32_t strata_load_loopd_lora(void* handle, const char* ldra_path);
STRATA_API int32_t strata_get_loopd_info(
    void* handle,
    int32_t* out_lora_loaded,
    int32_t* out_rank,
    int32_t* out_has_bridge,
    int64_t* out_vram_bytes);
STRATA_API int32_t strata_test_loopd_parity(
    void* handle,
    int32_t slot_id,
    const int32_t* prompt_toks,
    int32_t n_prompt,
    int32_t n_steps,
    int32_t target_T,
    int32_t* out_ref_toks,
    int32_t* out_pipe_toks,
    float* out_unsafe_excess);
STRATA_API int32_t strata_extract_loopd_teacher(
    void* handle,
    const int32_t* prompt_toks,
    int32_t n_prompt,
    int32_t n_gen,
    int32_t target_T,
    int32_t top_k,
    int32_t* out_rollout_toks,
    int32_t* out_topk_ids,
    float* out_topk_probs,
    uint16_t* out_p1_anchor_f16,
    uint16_t* out_p1_s0_f16,
    uint16_t* out_pT_hfinal_f16);
STRATA_API int32_t strata_slot_loop_self_spec(
    void* handle,
    int32_t slot_id,
    int32_t cur_tok,
    int32_t pos0,
    int32_t draft_k_df2,
    int32_t max_rounds,
    int32_t token_budget,
    const StrataSlotSpecParams* sp,
    const int32_t* eos_ids,
    int32_t n_eos,
    int32_t ignore_eos,
    int32_t block_premature_eos,
    int32_t self_spec_mode,
    int32_t* out_toks,
    int32_t* out_eos_guard_saves);
STRATA_API int32_t strata_slot_ponder_on_fork(
    void* handle,
    int32_t slot_id,
    int32_t cur_tok,
    int32_t pos0,
    int32_t draft_k_df2,
    int32_t max_rounds,
    int32_t token_budget,
    const StrataSlotSpecParams* sp,
    const int32_t* eos_ids,
    int32_t n_eos,
    int32_t ignore_eos,
    int32_t block_premature_eos,
    float tau_ponder,
    float fork_omega,
    int32_t* out_toks,
    int32_t* out_eos_guard_saves);
STRATA_API int32_t strata_test_half_verify_logits(
    void* handle,
    int32_t slot_id,
    const int32_t* toks,
    int32_t N,
    int32_t pos0,
    int32_t target_T,
    int32_t run_half,
    float* out_logits_f32);

/* ============================================================================
 * 8. On-Device DevLoop & Speculative DevLoop
 *    (strata_ondevice_loop.cuh + strata_qwen38_flash.cu)
 * ============================================================================ */

STRATA_API void*       strata_devloop_create(
    void* engine,
    int32_t cap,
    char* err_buf,
    int32_t err_cap);
STRATA_API void        strata_devloop_destroy(void* h);
STRATA_API const char* strata_devloop_last_error(void* h);
STRATA_API void*       strata_stream(void* engine);
STRATA_API int32_t     strata_devloop_buffers(void* h, void** gen_ids, void** gen_count);
STRATA_API int32_t     strata_devloop_launch(
    void* h,
    const int32_t* h_prompt_i32,
    int32_t prompt_len,
    int32_t budget,
    int32_t ignore_eos,
    const int32_t* eos_ids,
    int32_t n_eos);
STRATA_API int32_t     strata_devloop_launch_decode(
    void* h,
    int32_t first_tok,
    int32_t start_pos,
    int32_t budget,
    int32_t ignore_eos,
    const int32_t* eos_ids,
    int32_t n_eos);
STRATA_API int32_t     strata_devloop_finish(
    void* h,
    int32_t* gen_ids_out,
    int32_t* gen_count_out,
    int32_t* stop_reason_out,
    double* prefill_ms_out,
    double* decode_ms_out);

STRATA_API int32_t strata_slot_spec_devloop(
    void* handle,
    int32_t slot_id,
    int32_t cur_tok,
    int32_t pos0,
    int32_t draft_k,
    int32_t max_rounds,
    int32_t token_budget,
    const StrataSlotSpecParams* sp,
    const int32_t* eos_ids,
    int32_t n_eos,
    int32_t ignore_eos,
    int32_t block_premature_eos,
    int32_t* out_toks,
    int32_t* out_eos_guard_saves);

STRATA_API int32_t strata_slot_spec_devloop_batch(
    void* handle,
    int32_t B,
    const int32_t* slot_ids,
    const int32_t* cur_toks,
    const int32_t* pos0s,
    int32_t draft_k,
    int32_t max_rounds,
    const int32_t* token_budgets,
    const StrataSlotSpecParams* sp_arr,
    const int32_t* eos_ids,
    int32_t n_eos,
    const int32_t* ignore_eos_arr,
    const int32_t* block_premature_eos_arr,
    int32_t out_stride,
    int32_t* out_toks,
    int32_t* out_counts,
    int32_t* out_eos_guard_saves);

/* ============================================================================
 * 9. Vision Encoder & Multimodal Prefill
 * ============================================================================ */

STRATA_API int32_t strata_load_vision_ex(void* handle, const char* model_dir, int32_t dynamic_mode);
STRATA_API int32_t strata_load_vision(void* handle, const char* model_dir);
STRATA_API int32_t strata_get_vision_mode(void* handle);
STRATA_API int32_t strata_get_vision_info(
    void* handle,
    int32_t* out_loaded,
    int32_t* out_hidden,
    int32_t* out_patch_size,
    int32_t* out_merge_size,
    int64_t* out_vram_bytes);
STRATA_API int32_t strata_vision_encode_image(
    void* handle,
    const float* patches_f32,
    int32_t grid_t,
    int32_t grid_h,
    int32_t grid_w,
    float* out_embeds_host);
STRATA_API int32_t strata_prefill_vision(
    void* handle,
    const int32_t* toks,
    int32_t n_tok,
    int32_t start_pos,
    const int32_t* mrope_pos3,
    int32_t rope_delta,
    const float* vis_embeds,
    const int32_t* vis_tok_idx,
    int32_t n_vis,
    int32_t want_logits,
    float* out_logits);
STRATA_API int32_t strata_slot_prefill_vision(
    void* handle,
    int32_t slot_id,
    const int32_t* toks,
    int32_t n_tok,
    int32_t start_pos,
    const int32_t* mrope_pos3,
    int32_t rope_delta,
    const float* vis_embeds,
    const int32_t* vis_tok_idx,
    int32_t n_vis,
    int32_t want_logits,
    float* out_logits);

/* ============================================================================
 * 10. Photon Hierarchical Prefix Compression
 * ============================================================================ */

STRATA_API int32_t strata_load_photon_ex(
    void* handle,
    const char* hfp_path,
    int32_t threshold,
    int32_t lazy_spans,
    int32_t front_anchor,
    int32_t tail_exact,
    float adaptive_r_thresh,
    int32_t decode_lazy);
STRATA_API int32_t strata_load_photon(
    void* handle,
    const char* hfp_path,
    int32_t threshold,
    int32_t lazy_spans);
STRATA_API int32_t strata_load_photon_c4(
    void* handle,
    const char* hfp_c4_path,
    float adaptive_r_c4);
STRATA_API int32_t strata_slot_prefill_photon_ex(
    void* handle,
    int32_t slot_id,
    const int32_t* toks,
    int32_t n_toks,
    int32_t start_pos,
    float adaptive_r_override,
    int32_t force_c4,
    int32_t* out_first_tok,
    float* out_logits);
STRATA_API int32_t strata_slot_prefill_photon(
    void* handle,
    int32_t slot_id,
    const int32_t* toks,
    int32_t n_toks,
    int32_t start_pos,
    int32_t* out_first_tok,
    float* out_logits);
STRATA_API int32_t strata_slot_photon_lazy_tick(void* handle, int32_t slot_id);
STRATA_API int32_t strata_get_photon_info(
    void* handle,
    int32_t* out_loaded,
    int32_t* out_compress_factor,
    int32_t* out_threshold,
    int32_t* out_lazy_spans,
    int64_t* out_vram_bytes);
STRATA_API int32_t strata_get_photon_info_ex(
    void* handle,
    int32_t* out_front_anchor,
    int32_t* out_tail_exact,
    float* out_adaptive_r_thresh,
    int32_t* out_decode_lazy);
STRATA_API int32_t strata_get_photon_c4_info(
    void* handle,
    int32_t* out_c4_loaded,
    float* out_adaptive_r_c4,
    int64_t* out_c4_weight_bytes);
STRATA_API int32_t strata_extract_photon_teacher_v2(
    void* handle,
    const int32_t* toks,
    int32_t n_toks,
    int32_t compress_factor,
    uint16_t* out_hbar2_f16,
    uint16_t* out_qsa_k_ex_f16,
    uint16_t* out_qsa_v_ex_f16,
    uint16_t* out_qsa_idxk_ex_f16,
    uint16_t* out_qsa_kc_f16,
    uint16_t* out_qsa_vc_f16,
    uint16_t* out_qsa_idxkc_f16,
    uint16_t* out_gdn_qkv_c_f16,
    float* out_gdn_ba_c_f32,
    uint16_t* out_gdn_S_ex_f16,
    float* out_gdn_dt_a_f32,
    float* out_qsa_knorm_f32,
    float* out_qsa_idxknorm_f32,
    int32_t n_q_probes,
    uint16_t* out_qsa_q_ex_f16,
    uint16_t* out_qsa_idxq_ex_f16);
STRATA_API int32_t strata_extract_photon_teacher(
    void* handle,
    const int32_t* toks,
    int32_t n_toks,
    int32_t compress_factor,
    uint16_t* out_hbar2_f16,
    uint16_t* out_qsa_k_ex_f16,
    uint16_t* out_qsa_v_ex_f16,
    uint16_t* out_qsa_idxk_ex_f16,
    uint16_t* out_qsa_kc_f16,
    uint16_t* out_qsa_vc_f16,
    uint16_t* out_qsa_idxkc_f16,
    uint16_t* out_gdn_qkv_c_f16,
    float* out_gdn_ba_c_f32,
    uint16_t* out_gdn_S_ex_f16,
    float* out_gdn_dt_a_f32,
    float* out_qsa_knorm_f32,
    float* out_qsa_idxknorm_f32);

/* ============================================================================
 * 11. Early-Exit Probes & Sparse Self-Speculation
 * ============================================================================ */

STRATA_API int32_t strata_load_l20_probe(void* handle, const char* path, float tau_override);
STRATA_API int32_t strata_extract_l20_traces(
    void* handle,
    const int32_t* prompt_ids,
    int32_t prompt_len,
    int32_t max_steps,
    int32_t draft_k,
    uint16_t* out_h20_fp16,
    uint16_t* out_emb_fp16,
    uint8_t* out_rejected,
    int32_t* out_draft_pos,
    int32_t max_samples);
STRATA_API int32_t strata_load_l12_probe(void* handle, const char* path, float tau_override);
STRATA_API int32_t strata_extract_l12_traces(
    void* handle,
    const int32_t* prompt_ids,
    int32_t prompt_len,
    int32_t max_steps,
    int32_t draft_k,
    uint16_t* out_h12_fp16,
    uint16_t* out_emb_fp16,
    uint8_t* out_rejected,
    int32_t* out_draft_pos,
    int32_t max_samples);
STRATA_API int32_t strata_slot_sparse_self_spec(
    void* handle,
    int32_t slot_id,
    int32_t cur_tok,
    int32_t pos0,
    int32_t draft_k,
    int32_t max_rounds,
    int32_t token_budget,
    const StrataSlotSpecParams* sp,
    const int32_t* eos_ids,
    int32_t n_eos,
    int32_t ignore_eos,
    int32_t block_premature_eos,
    int32_t* out_toks,
    int32_t* out_eos_guard_saves);

/* ============================================================================
 * 12. Parity, Export & Calibration Helpers
 * ============================================================================ */

STRATA_API void    strata_test_dequant_row(
    int32_t qtype,
    const uint8_t* src,
    float* dst,
    int32_t cols);
STRATA_API void    strata_test_q8x2_quant_dequant(
    const float* src,
    float* dst,
    int32_t cols);
STRATA_API int32_t strata_export_lm_head_fp16(void* handle, uint16_t* out_fp16);
STRATA_API int32_t strata_collect_moe_hessians(
    void* handle,
    const int32_t* toks_flat,
    const int32_t* seq_offs,
    int32_t n_seqs,
    float* out_H_gu,
    float* out_H_dn);

/* ============================================================================
 * 13. Lossless KV + GDN Codec & Async Grammar Mailbox
 * ============================================================================ */

STRATA_API int32_t strata_set_kv_codec_mode(void* handle, int32_t mode, int32_t codec_sms);
STRATA_API int32_t strata_get_kv_codec_stats(void* handle, StrataKvCodecStats* out_stats);
STRATA_API void*   strata_get_grammar_mailbox_ptr(void* handle, uint64_t* out_bytes);
STRATA_API int32_t strata_slot_set_async_grammar(void* handle, int32_t slot_id, uint64_t generation, int32_t enable);
STRATA_API int32_t strata_slot_clear_async_grammar_carryover(void* handle, int32_t slot_id);
STRATA_API int32_t strata_get_grammar_mailbox_stats(void* handle, StrataAsyncGrammarStats* out_stats);

/* ============================================================================
 * Compile-Time ABI Layout Assertions (exact parity with `zig/src/cabi.zig`
 * and `zig/src/hyperdrive.zig`)
 * ============================================================================ */

#if defined(__cplusplus)
static_assert(sizeof(StrataTensorSpec) == 40, "StrataTensorSpec must be 40B");
static_assert(sizeof(StrataLayerSpec) == 1496, "StrataLayerSpec must be 1496B");
static_assert(sizeof(StrataQwen38Config) == 2480, "StrataQwen38Config must be 2480B");
static_assert(offsetof(StrataQwen38Config, ple_multipliers) == 128, "ple_multipliers offset");
static_assert(offsetof(StrataQwen38Config, is_neutr) == 448, "is_neutr offset");
static_assert(offsetof(StrataQwen38Config, tok_embd) == 472, "tok_embd offset");
static_assert(offsetof(StrataQwen38Config, cache_policy) == 712, "cache_policy offset");
static_assert(offsetof(StrataQwen38Config, mtp_layer) == 968, "mtp_layer offset");
static_assert(offsetof(StrataQwen38Config, use_q8x2) == 2464, "use_q8x2 offset");
static_assert(offsetof(StrataQwen38Config, mtp_draft_vocab) == 2472, "mtp_draft_vocab offset");
static_assert(offsetof(StrataQwen38Config, tree_spec) == 2476, "tree_spec offset");
static_assert(sizeof(StrataSplinePack) == 32, "StrataSplinePack must be 32B");
static_assert(sizeof(StrataRuntimeStats) == 200, "StrataRuntimeStats must be 200B");
static_assert(sizeof(StrataScaleInfo) == 64, "StrataScaleInfo must be 64B");
static_assert(sizeof(StrataSlotSpecParams) == 64, "StrataSlotSpecParams must be 64B");
static_assert(offsetof(StrataSlotSpecParams, rng_seed) == 16, "rng_seed offset");
static_assert(offsetof(StrataSlotSpecParams, accept_top_k) == 24, "accept_top_k offset");
static_assert(offsetof(StrataSlotSpecParams, think_mask_flags) == 36, "think_mask_flags offset");
static_assert(offsetof(StrataSlotSpecParams, mtp_sample) == 44, "mtp_sample offset");
static_assert(offsetof(StrataSlotSpecParams, ban_tok_id) == 48, "ban_tok_id offset");
static_assert(offsetof(StrataSlotSpecParams, grammar_row_base) == 52, "grammar_row_base offset");
static_assert(offsetof(StrataSlotSpecParams, slot_max_k) == 56, "slot_max_k offset");
static_assert(sizeof(StrataHyperdriveCStats) == 56, "StrataHyperdriveCStats must be 56B");
static_assert(offsetof(StrataHyperdriveCStats, lenient_accepts) == 0, "lenient_accepts offset");
static_assert(offsetof(StrataHyperdriveCStats, exact_accepts) == 8, "exact_accepts offset");
static_assert(offsetof(StrataHyperdriveCStats, mean_lenient_nll) == 16, "mean_lenient_nll offset");
static_assert(offsetof(StrataHyperdriveCStats, avg_k_eff) == 24, "avg_k_eff offset");
static_assert(offsetof(StrataHyperdriveCStats, skipped_moe_layers) == 32, "skipped_moe_layers offset");
static_assert(offsetof(StrataHyperdriveCStats, shortlist_vocab) == 36, "shortlist_vocab offset");
static_assert(offsetof(StrataHyperdriveCStats, shortlist_fallbacks) == 40, "shortlist_fallbacks offset");
static_assert(offsetof(StrataHyperdriveCStats, lenient_eps) == 48, "lenient_eps offset");
static_assert(sizeof(StrataQwenOrbitalForcedBlocks) == 576, "StrataQwenOrbitalForcedBlocks must be 576B");
static_assert(alignof(StrataQwenOrbitalForcedBlocks) == 64, "StrataQwenOrbitalForcedBlocks must be 64B aligned");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, seq_gen) == 0, "orb seq_gen offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, seq_commit) == 4, "orb seq_commit offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, tier_magic) == 8, "orb tier_magic offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, count) == 12, "orb count offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, tier_commit_hash) == 16, "orb tier_commit_hash offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, slot_id) == 24, "orb slot_id offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, query_pos) == 28, "orb query_pos offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, checksum_xor) == 32, "orb checksum_xor offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, flags) == 36, "orb flags offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, max_l1_blk_hint) == 40, "orb max_l1_blk_hint offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, reserved) == 44, "orb reserved offset");
static_assert(offsetof(StrataQwenOrbitalForcedBlocks, blk_ids) == 64, "orb blk_ids offset");
static_assert(sizeof(StrataQwenOrbitalStats) == 64, "StrataQwenOrbitalStats must be 64B");
static_assert(offsetof(StrataQwenOrbitalStats, orbital_blocks_injected_total) == 0, "orb injected offset");
static_assert(offsetof(StrataQwenOrbitalStats, orbital_calls_total) == 8, "orb calls offset");
static_assert(offsetof(StrataQwenOrbitalStats, orbital_evictions_total) == 16, "orb evictions offset");
static_assert(offsetof(StrataQwenOrbitalStats, orbital_rejects_total) == 24, "orb rejects offset");
static_assert(offsetof(StrataQwenOrbitalStats, tier_commit_hash) == 32, "orb hash offset");
static_assert(offsetof(StrataQwenOrbitalStats, tier_magic) == 40, "orb magic offset");
static_assert(offsetof(StrataQwenOrbitalStats, last_status) == 44, "orb status offset");
static_assert(offsetof(StrataQwenOrbitalStats, enabled) == 48, "orb enabled offset");
static_assert(offsetof(StrataQwenOrbitalStats, max_slots) == 52, "orb max_slots offset");
static_assert(offsetof(StrataQwenOrbitalStats, max_forced) == 56, "orb max_forced offset");
static_assert(offsetof(StrataQwenOrbitalStats, qsa_blk_tokens) == 60, "orb qsa_blk_tokens offset");
static_assert(sizeof(StrataKvCodecStats) == 80, "StrataKvCodecStats must be 80B");
static_assert(alignof(StrataKvCodecStats) == 8, "StrataKvCodecStats must be 8B aligned");
static_assert(offsetof(StrataKvCodecStats, mode) == 0, "kvcodec mode offset");
static_assert(offsetof(StrataKvCodecStats, encode_calls) == 16, "kvcodec encode_calls offset");
static_assert(offsetof(StrataKvCodecStats, encode_ms_total) == 64, "kvcodec encode_ms_total offset");
static_assert(offsetof(StrataKvCodecStats, decode_ms_total) == 72, "kvcodec decode_ms_total offset");
static_assert(sizeof(StrataAsyncGrammarStats) == 64, "StrataAsyncGrammarStats must be 64B");
static_assert(alignof(StrataAsyncGrammarStats) == 8, "StrataAsyncGrammarStats must be 8B aligned");
static_assert(offsetof(StrataAsyncGrammarStats, initialized) == 0, "async_gram initialized offset");
static_assert(offsetof(StrataAsyncGrammarStats, req_epoch) == 16, "async_gram req_epoch offset");
static_assert(offsetof(StrataAsyncGrammarStats, gpu_wait_ns_total) == 56, "async_gram gpu_wait_ns_total offset");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(StrataTensorSpec) == 40, "StrataTensorSpec must be 40B");
_Static_assert(sizeof(StrataLayerSpec) == 1496, "StrataLayerSpec must be 1496B");
_Static_assert(sizeof(StrataQwen38Config) == 2480, "StrataQwen38Config must be 2480B");
_Static_assert(offsetof(StrataQwen38Config, ple_multipliers) == 128, "ple_multipliers offset");
_Static_assert(offsetof(StrataQwen38Config, is_neutr) == 448, "is_neutr offset");
_Static_assert(offsetof(StrataQwen38Config, tok_embd) == 472, "tok_embd offset");
_Static_assert(offsetof(StrataQwen38Config, cache_policy) == 712, "cache_policy offset");
_Static_assert(offsetof(StrataQwen38Config, mtp_layer) == 968, "mtp_layer offset");
_Static_assert(offsetof(StrataQwen38Config, use_q8x2) == 2464, "use_q8x2 offset");
_Static_assert(offsetof(StrataQwen38Config, mtp_draft_vocab) == 2472, "mtp_draft_vocab offset");
_Static_assert(offsetof(StrataQwen38Config, tree_spec) == 2476, "tree_spec offset");
_Static_assert(sizeof(StrataSplinePack) == 32, "StrataSplinePack must be 32B");
_Static_assert(sizeof(StrataRuntimeStats) == 200, "StrataRuntimeStats must be 200B");
_Static_assert(sizeof(StrataScaleInfo) == 64, "StrataScaleInfo must be 64B");
_Static_assert(sizeof(StrataSlotSpecParams) == 64, "StrataSlotSpecParams must be 64B");
_Static_assert(offsetof(StrataSlotSpecParams, rng_seed) == 16, "rng_seed offset");
_Static_assert(offsetof(StrataSlotSpecParams, accept_top_k) == 24, "accept_top_k offset");
_Static_assert(offsetof(StrataSlotSpecParams, think_mask_flags) == 36, "think_mask_flags offset");
_Static_assert(offsetof(StrataSlotSpecParams, mtp_sample) == 44, "mtp_sample offset");
_Static_assert(offsetof(StrataSlotSpecParams, ban_tok_id) == 48, "ban_tok_id offset");
_Static_assert(offsetof(StrataSlotSpecParams, grammar_row_base) == 52, "grammar_row_base offset");
_Static_assert(offsetof(StrataSlotSpecParams, slot_max_k) == 56, "slot_max_k offset");
_Static_assert(sizeof(StrataHyperdriveCStats) == 56, "StrataHyperdriveCStats must be 56B");
_Static_assert(offsetof(StrataHyperdriveCStats, lenient_accepts) == 0, "lenient_accepts offset");
_Static_assert(offsetof(StrataHyperdriveCStats, exact_accepts) == 8, "exact_accepts offset");
_Static_assert(offsetof(StrataHyperdriveCStats, mean_lenient_nll) == 16, "mean_lenient_nll offset");
_Static_assert(offsetof(StrataHyperdriveCStats, avg_k_eff) == 24, "avg_k_eff offset");
_Static_assert(offsetof(StrataHyperdriveCStats, skipped_moe_layers) == 32, "skipped_moe_layers offset");
_Static_assert(offsetof(StrataHyperdriveCStats, shortlist_vocab) == 36, "shortlist_vocab offset");
_Static_assert(offsetof(StrataHyperdriveCStats, shortlist_fallbacks) == 40, "shortlist_fallbacks offset");
_Static_assert(offsetof(StrataHyperdriveCStats, lenient_eps) == 48, "lenient_eps offset");
_Static_assert(sizeof(StrataQwenOrbitalForcedBlocks) == 576, "StrataQwenOrbitalForcedBlocks must be 576B");
_Static_assert(_Alignof(StrataQwenOrbitalForcedBlocks) == 64, "StrataQwenOrbitalForcedBlocks must be 64B aligned");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, seq_gen) == 0, "orb seq_gen offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, seq_commit) == 4, "orb seq_commit offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, tier_magic) == 8, "orb tier_magic offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, count) == 12, "orb count offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, tier_commit_hash) == 16, "orb tier_commit_hash offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, slot_id) == 24, "orb slot_id offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, query_pos) == 28, "orb query_pos offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, checksum_xor) == 32, "orb checksum_xor offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, flags) == 36, "orb flags offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, max_l1_blk_hint) == 40, "orb max_l1_blk_hint offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, reserved) == 44, "orb reserved offset");
_Static_assert(offsetof(StrataQwenOrbitalForcedBlocks, blk_ids) == 64, "orb blk_ids offset");
_Static_assert(sizeof(StrataQwenOrbitalStats) == 64, "StrataQwenOrbitalStats must be 64B");
_Static_assert(offsetof(StrataQwenOrbitalStats, orbital_blocks_injected_total) == 0, "orb injected offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, orbital_calls_total) == 8, "orb calls offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, orbital_evictions_total) == 16, "orb evictions offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, orbital_rejects_total) == 24, "orb rejects offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, tier_commit_hash) == 32, "orb hash offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, tier_magic) == 40, "orb magic offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, last_status) == 44, "orb status offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, enabled) == 48, "orb enabled offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, max_slots) == 52, "orb max_slots offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, max_forced) == 56, "orb max_forced offset");
_Static_assert(offsetof(StrataQwenOrbitalStats, qsa_blk_tokens) == 60, "orb qsa_blk_tokens offset");
_Static_assert(sizeof(StrataKvCodecStats) == 80, "StrataKvCodecStats must be 80B");
_Static_assert(_Alignof(StrataKvCodecStats) == 8, "StrataKvCodecStats must be 8B aligned");
_Static_assert(offsetof(StrataKvCodecStats, mode) == 0, "kvcodec mode offset");
_Static_assert(offsetof(StrataKvCodecStats, encode_calls) == 16, "kvcodec encode_calls offset");
_Static_assert(offsetof(StrataKvCodecStats, encode_ms_total) == 64, "kvcodec encode_ms_total offset");
_Static_assert(offsetof(StrataKvCodecStats, decode_ms_total) == 72, "kvcodec decode_ms_total offset");
_Static_assert(sizeof(StrataAsyncGrammarStats) == 64, "StrataAsyncGrammarStats must be 64B");
_Static_assert(_Alignof(StrataAsyncGrammarStats) == 8, "StrataAsyncGrammarStats must be 8B aligned");
_Static_assert(offsetof(StrataAsyncGrammarStats, initialized) == 0, "async_gram initialized offset");
_Static_assert(offsetof(StrataAsyncGrammarStats, req_epoch) == 16, "async_gram req_epoch offset");
_Static_assert(offsetof(StrataAsyncGrammarStats, gpu_wait_ns_total) == 56, "async_gram gpu_wait_ns_total offset");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* STRATA_QWEN_CABI_H */
