/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Wave 8 Unified C-ABI Extension for Meta Muse Glimmer 1.5 (`libstrata_glimmer_cuda.so`)
 *
 * Strictly enforces:
 *   1. Lossless 0.000000 KL invariant on `:8085` (hyperdrive_mode < 2).
 *      Any Superluminal-only flag (bits 16..23) is HARD-REJECTED (-2 / -EPERM)
 *      unless hyperdrive_mode == 2 (`:8086`).
 *   2. Exact binary ABI parity with `strata_glimmer_penalties.cuh`,
 *      `strata_glimmer_warp_pda.cuh`, `zig/src/glimmer_grammar_pda.zig`,
 *      and `zig/src/glimmer_api_v2_wire.zig`.
 *   3. Backward compatibility: all Wave 8 symbols are optional via `dlsym`
 *      from Zig and additive on top of the 62 Wave 4-7 C-ABI exports.
 */
#ifndef STRATA_GLIMMER_WAVE8_CABI_H
#define STRATA_GLIMMER_WAVE8_CABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#  define GLIMMER_W8_ALIGNAS(n) alignas(n)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#  define GLIMMER_W8_ALIGNAS(n) _Alignas(n)
#elif defined(__GNUC__) || defined(__clang__)
#  define GLIMMER_W8_ALIGNAS(n) __attribute__((aligned(n)))
#else
#  define GLIMMER_W8_ALIGNAS(n)
#endif

#ifndef GLIMMER_API
#  if defined(_WIN32)
#    define GLIMMER_API __declspec(dllexport)
#  elif defined(__GNUC__) || defined(__clang__)
#    define GLIMMER_API __attribute__((visibility("default")))
#  else
#    define GLIMMER_API
#  endif
#endif

#ifndef STRATA_GLIMMER_HANDLE_FWD
#define STRATA_GLIMMER_HANDLE_FWD
typedef struct GlimmerHandle GlimmerHandle;
#endif

/* ============================================================================
 * Wave 8 Feature Flag Bitmask
 *   Bits  0..15 : Strictly LOSSLESS (0.000000 KL / 0 ULP) — permitted on :8085 & :8086
 *   Bits 16..23 : Strictly SUPERLUMINAL (KL > 0) — HARD-REJECTED on :8085 (rc = -2)
 * ============================================================================ */
#define GLIMMER_W8_FLAG_STREAMK_GEMM       (1ULL << 0)  /* 0-ULP Stream-K GEMM + L2 inversion + roofline tuner */
#define GLIMMER_W8_FLAG_PDL_ATTN           (1ULL << 1)  /* PDL tail-chained attention + 0-ULP Stage 3/4 */
#define GLIMMER_W8_FLAG_LM_UNIFIED         (1ULL << 2)  /* 64-bit Exp-Race + SpecTr + HierMask-202K + FP64 tanh */
#define GLIMMER_W8_FLAG_ADAPTIVE_K_STAR    (1ULL << 3)  /* [F5-3] Adaptive K* (K*=7 on effort=none cold prose) */
#define GLIMMER_W8_FLAG_TREE64_OMNITRIE    (1ULL << 4)  /* Bitmask64-TcTreeVerify + OmniTrie-64 + online DF2 */
#define GLIMMER_W8_FLAG_CHUNKED_BATCH_B64  (1ULL << 5)  /* B=64 chunked-prefill hybrid CUDA graphs */
#define GLIMMER_W8_FLAG_WARP_PDA_SPLICE    (1ULL << 6)  /* WarpPDA-ForcedSplice constrained decoding */
#define GLIMMER_W8_FLAG_GPU_PENALTIES      (1ULL << 7)  /* GPU-native penalties + 168B/tok top_logprobs */
#define GLIMMER_W8_FLAG_ASYNC_GRAMMAR      (1ULL << 8)  /* Async MappedHost grammar mailbox (lossless) */

#define GLIMMER_W8_LOSSLESS_MASK           (0x000000000000FFFFULL)
#define GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS  (GLIMMER_W8_FLAG_STREAMK_GEMM    | \
                                            GLIMMER_W8_FLAG_PDL_ATTN        | \
                                            GLIMMER_W8_FLAG_LM_UNIFIED      | \
                                            GLIMMER_W8_FLAG_ADAPTIVE_K_STAR | \
                                            GLIMMER_W8_FLAG_WARP_PDA_SPLICE | \
                                            GLIMMER_W8_FLAG_GPU_PENALTIES)

/* Strictly :8086 Superluminal (hyperdrive_mode == 2) ONLY */
#define GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV  (1ULL << 16) /* TurboQuant-QJL + Cauchy-Schwarz cert */
#define GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA    (1ULL << 17) /* LexHash-QSA sparse retrieval */
#define GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE   (1ULL << 18) /* ThoughtGate-SAM-PID stagnation breaker */
/* Wave 11 (:8086 Superluminal ONLY, strictly inside bits 19..23 of GLIMMER_W8_SUPERLUMINAL_MASK) */
#define GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K   (1ULL << 19) /* 4 KiB NVMe-aligned paged KV + Exact-LRU pool */
#define GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L  (1ULL << 20) /* 2-layer Global NoPE lookahead prefetcher */
#define GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO (1ULL << 21) /* Lock-free 64B SQ/CQ async NVMe I/O ring */
#define GLIMMER_W11_FLAG_SUPER_EXL3_MLP      (1ULL << 22) /* Live 52L EXL3-H128 MLP (2.90 bpw) */
#define GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE   (1ULL << 23) /* TurboQuant 2b-QJL 4 KiB KV storage */
#define GLIMMER_W11_ALL_SUPER_FLAGS          (GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K   | \
                                              GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L  | \
                                              GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO | \
                                              GLIMMER_W11_FLAG_SUPER_EXL3_MLP      | \
                                              GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE)
#define GLIMMER_W8_SUPERLUMINAL_MASK         (0x0000000000FF0000ULL)

#define GLIMMER_W11_MFLASH_TIER_MAGIC        (0x4F524253u) /* "ORBS" (:8086 ONLY) */
#define GLIMMER_W11_EXL3_TIER_MAGIC          (0x53555052u) /* "SUPR" (:8086 ONLY) */

/* Error codes */
#define GLIMMER_W8_OK               (0)
#define GLIMMER_W8_ERR_INVALID      (-1)
#define GLIMMER_W8_ERR_SUPER_DENIED (-2)  /* Superluminal bit requested on lossless (:8085) engine */
#define GLIMMER_W8_ERR_UNSUPPORTED  (-3)
#define GLIMMER_W8_ERR_IO           (-4)
#define GLIMMER_W8_ERR_CUDA         (-5)

/* Effort levels passed to glimmer_set_slot_draft_k_hint */
#define GLIMMER_EFFORT_NONE         (0)
#define GLIMMER_EFFORT_LOW          (1)
#define GLIMMER_EFFORT_MEDIUM       (2)
#define GLIMMER_EFFORT_HIGH         (3)
#define GLIMMER_EFFORT_XHIGH        (4)

/* Exact byte-size constants locked across CUDA and Zig */
#define GLIMMER_W8_MAX_TOP_LOGPROBS        (20)
#define GLIMMER_W8_WARP_PDA_TABLE_BYTES          (144256u)
#define GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES      (202048u)
#define GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES (GLIMMER_W8_WARP_PDA_TABLE_BYTES + GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES)

/* ============================================================================
 * POD C-ABI Structs (byte-exact with glimmer_penalties & glimmer_api_v2_wire.zig)
 * ============================================================================ */

/* 168 B, align 8 — exact mirror of glimmer_penalties::GlimmerTopLogprobsResult */
typedef struct GlimmerWave8TopLogprobsResult {
  GLIMMER_W8_ALIGNAS(8) int32_t chosen_token_id;                         /* offset  0,  4 B */
  float   chosen_logprob;                          /* offset  4,  4 B */
  int32_t top_token_ids[GLIMMER_W8_MAX_TOP_LOGPROBS]; /* offset  8, 80 B */
  float   top_logprobs[GLIMMER_W8_MAX_TOP_LOGPROBS];  /* offset 88, 80 B */
} GlimmerWave8TopLogprobsResult;

/* 32 B, align 16 — exact mirror of glimmer_penalties::GlimmerSlotPenaltyConfig */
typedef struct GlimmerWave8SlotPenaltyConfig {
  GLIMMER_W8_ALIGNAS(16) float   repeat_penalty;     /* offset  0 */
  float   presence_penalty;   /* offset  4 */
  float   frequency_penalty;  /* offset  8 */
  int32_t n_hist_unique;      /* offset 12 */
  int32_t n_bias;             /* offset 16 */
  int32_t hist_offset;        /* offset 20 */
  int32_t bias_offset;        /* offset 24 */
  int32_t max_hist_capacity;  /* offset 28 */
} GlimmerWave8SlotPenaltyConfig;

/* 128 B, align 8 — live Wave 8 telemetry snapshot exported to /health & /metrics */
typedef struct GlimmerWave8Telemetry {
  uint64_t active_flags;                 /* offset   0: active GLIMMER_W8_FLAG_* bitmask */
  uint64_t streamk_gemm_dispatches;      /* offset   8: 0-ULP Stream-K GEMM dispatches */
  uint64_t pdl_attn_dispatches;          /* offset  16: PDL tail-chained attention dispatches */
  uint64_t lm_unified_dispatches;        /* offset  24: 64-bit Exp-Race / SpecTr / HierMask calls */
  uint64_t warp_pda_spliced_tokens;      /* offset  32: zero-decode forced-spliced structural tokens */
  uint64_t warp_pda_masked_steps;        /* offset  40: GPU-masked constrained decode steps */
  uint64_t adaptive_k_star_overrides;    /* offset  48: [F5-3] K* adjustments (e.g. K*=7 cold prose) */
  uint64_t tree64_omnitrie_steps;        /* offset  56: Bitmask64/OmniTrie-64 verify steps */
  uint64_t chunked_batch_steps;          /* offset  64: B=64 chunked prefill+decode steps */
  uint64_t gpu_penalty_steps;            /* offset  72: GPU-native penalty/bias steps */
  uint64_t top_logprobs_tokens;          /* offset  80: GPU top_logprobs tokens materialized */
  uint64_t mmap_brain_loads;             /* offset  88: CRC32-verified MmapKV-Brain mounts */
  uint64_t super_thought_gate_triggers;  /* offset  96: (:8086 only) ThoughtGate interventions */
  uint64_t super_turboquant_certified;   /* offset 104: (:8086 only) TurboQuant Cauchy-Schwarz certs */
  double   unsafe_excess_total;          /* offset 112: MUST remain 0.0 on :8085 */
  int32_t  sm_count;                     /* offset 120: detected SM count (48 GB10 / 170 5090) */
  int32_t  active_k_star_slot0;          /* offset 124: current effective draft K for slot 0 */
} GlimmerWave8Telemetry;

/* ============================================================================
 * Exported Wave 8 C-ABI Functions (10 additive symbols on top of Wave 4-7 62)
 * ============================================================================ */

/* Configure Wave 8 flags; rejects GLIMMER_W8_SUPERLUMINAL_MASK if hyperdrive_mode < 2 (rc=-2). */
GLIMMER_API int32_t  glimmer_wave8_set_flags(void* h, uint64_t flags);

/* Query active Wave 8 flags bitmask (returns 0 on null handle). */
GLIMMER_API uint64_t glimmer_wave8_get_flags(const void* h);

/* Bind or clear a compiled WarpPdaTable for slot_id (enable=0 clears).
 * Pass GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES (346,304 B = [WarpPdaTable | token_trans_cls[202048]])
 * for all real multi-token-class schemas. Table-only 144,256 B is rejected (-1) if any class has >1 token. */
GLIMMER_API int32_t  glimmer_wave8_set_slot_warp_pda(
    void* h, int32_t slot_id, const void* pda_table_144256b, uint32_t table_bytes, int32_t enable);

/* Transfer WarpPDA state (table, token class map, cursor) from src_slot to dst_slot without
 * resetting cursor to {start_state, 0}; preserves dst_slot device addresses for CUDA Graphs. */
GLIMMER_API int32_t  glimmer_wave8_move_slot_warp_pda(
    void* h, int32_t dst_slot, int32_t src_slot);

/* Configure GPU-native penalties + optional logit_bias for slot_id (cfg==NULL clears). */
GLIMMER_API int32_t  glimmer_wave8_set_slot_penalties(
    void* h, int32_t slot_id,
    const GlimmerWave8SlotPenaltyConfig* cfg,
    const int32_t* bias_token_ids, const float* bias_values, int32_t n_bias);

/* Enable/disable GPU top_logprobs capture for slot_id (top_k in 0..20; 0 disables). */
GLIMMER_API int32_t  glimmer_wave8_set_slot_logprobs(void* h, int32_t slot_id, int32_t top_k);

/* Drain materialized GPU top_logprobs records for slot_id into caller buffer; returns count >= 0. */
GLIMMER_API int32_t  glimmer_wave8_get_slot_top_logprobs(
    const void* h, int32_t slot_id,
    GlimmerWave8TopLogprobsResult* out_buf, int32_t max_records);

/* Hint [F5-3] adaptive draft K* for slot_id based on reasoning effort (k_hint<=0 restores auto). */
GLIMMER_API int32_t  glimmer_wave8_set_slot_draft_k_hint(
    void* h, int32_t slot_id, int32_t effort_level, int32_t k_hint);

/* Save/load CRC32-verified MmapKV-Brain snapshot for slot_id (<1 ms zero-copy mount). */
GLIMMER_API int32_t  glimmer_wave8_mmap_brain_save(void* h, int32_t slot_id, const char* path);
GLIMMER_API int32_t  glimmer_wave8_mmap_brain_load(void* h, int32_t slot_id, const char* path);

/* Read 128-byte Wave 8 telemetry struct for /health and /metrics. */
GLIMMER_API int32_t  glimmer_wave8_get_telemetry(const void* h, GlimmerWave8Telemetry* out);

/* Async Mid-Graph MappedHost Grammar Mailbox (64 B POD, lossless on :8085 and :8086) */
typedef struct GlimmerAsyncGrammarStats {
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
} GlimmerAsyncGrammarStats;        /* 64 bytes */

GLIMMER_API void*   glimmer_wave8_get_grammar_mailbox_ptr(GlimmerHandle* h, uint64_t* out_bytes);
GLIMMER_API int32_t glimmer_wave8_set_slot_async_grammar(GlimmerHandle* h, int32_t slot_id, uint64_t generation, int32_t enable);
GLIMMER_API int32_t glimmer_wave8_move_slot_async_grammar(GlimmerHandle* h, int32_t dst_slot, int32_t src_slot);
GLIMMER_API int32_t glimmer_wave8_get_grammar_mailbox_stats(const GlimmerHandle* h, GlimmerAsyncGrammarStats* out_stats);

/* ============================================================================
 * Wave 11 (:8086 Superluminal ONLY) MFlashKV + EXL3 + TQ2 POD Structs & C-ABI
 *   6 additive symbols (48 -> 54 total exported glimmer_* symbols).
 *   ALL mutators hard-reject :8085 Lossless (hyperdrive_mode < 2 or TP) with -2.
 * ============================================================================ */
typedef struct GlimmerWave11MFlashConfig {
  GLIMMER_W8_ALIGNAS(8) uint32_t tier_magic;          /* offset  0: Must be 0x4F524253u ("ORBS") */
  uint32_t hbm_pool_pages_4k;   /* offset  4: Unified 4 KiB HBM frame budget */
  uint64_t tier_commit_hash;    /* offset  8: Non-zero :8086 tier commit hash */
  uint64_t max_nvme_bytes;      /* offset 16: Bounded anonymous spill capacity */
  int32_t  prefetch_lookahead;  /* offset 24: Global NoPE lookahead depth (default 2 -> 8 layers) */
  int32_t  use_gds_if_avail;    /* offset 28: 1 = dlopen libcufile.so when present, else io_uring */
  int32_t  pin_scales_in_hbm;   /* offset 32: 1 = pin 512B/L1 FP8 scales in HBM */
  int32_t  reserved0;           /* offset 36: pad to 40 B */
} GlimmerWave11MFlashConfig;

typedef struct GlimmerWave11Telemetry {
  GLIMMER_W8_ALIGNAS(8) uint64_t mflash_hbm_hits;         /* offset   0 */
  uint64_t mflash_hbm_misses;       /* offset   8 */
  uint64_t mflash_prefetch_issued;  /* offset  16 */
  uint64_t mflash_prefetch_useful;  /* offset  24 */
  uint64_t mflash_late_miss_stalls; /* offset  32 */
  uint64_t ssd_4k_reads;            /* offset  40 */
  uint64_t ssd_4k_writes;           /* offset  48 */
  uint64_t tq2_pass2_fallbacks;     /* offset  56 */
  uint64_t io_crc_errors;           /* offset  64 */
  double   ssd_read_amp_ratio;      /* offset  72 */
  double   avg_nvme_read_us;        /* offset  80 */
  double   unsafe_excess_total;     /* offset  88: MUST remain 0.0 on :8085 */
  int32_t  exl3_layers_active;      /* offset  96: 0 on :8085; 52 on :8086 EXL3 mode */
  int32_t  tq2_storage_active;      /* offset 100: 0 on :8085; 1 on :8086 TQ2 mode */
  int32_t  io_backend_mode;         /* offset 104: 0=OFF, 1=IO_URING, 2=GDS_CUFILE, 3=ODIRECT */
  int32_t  pool_resident_pages;     /* offset 108: Live resident frames in GlimmerUnifiedKvPool */
  uint64_t reserved[2];             /* offset 112..127 */
} GlimmerWave11Telemetry;

/* Configure :8086-only MFlashKV 4 KiB unified HBM pool & async I/O ring (rc=-2 on :8085). */
GLIMMER_API int32_t  glimmer_wave11_mflash_configure(
    void* h, const GlimmerWave11MFlashConfig* cfg);

/* Retrieve mapped SQ/CQ ring pointers and capacity (rc=-2 on :8085, rc=-3 if unconfigured). */
GLIMMER_API int32_t  glimmer_wave11_get_io_rings(
    void* h, void** out_sq_ring, void** out_cq_ring, int32_t* out_cap);

/* Load 2-layer Global NoPE lookahead predictor weights strictly on :8086 (rc=-2 on :8085). */
GLIMMER_API int32_t  glimmer_wave11_load_lookahead_weights(void* h, const char* path);

/* Load live 52L EXL3-H128 MLP checkpoint directory strictly on :8086 (rc=-2 on :8085). */
GLIMMER_API int32_t  glimmer_wave11_load_exl3_dir(void* h, const char* exl3_dir);

/* Enable/disable TurboQuant 2b-QJL 4 KiB storage strictly on :8086 (rc=-2 on :8085). */
GLIMMER_API int32_t  glimmer_wave11_set_tq2_storage(void* h, int32_t enable, float cert_eps);

/* Read 128-byte Wave 11 telemetry struct (safe read-only on :8085: always returns 0s). */
GLIMMER_API int32_t  glimmer_wave11_get_telemetry(const void* h, GlimmerWave11Telemetry* out);

/* ============================================================================
 * Wave 12 (:8086 Superluminal ONLY) Glimmer-PHOTON (`GHF1`, 0 B when unloaded)
 *   Additive Glimmer-PHOTON loader and calibration tap C-ABI exports.
 *   HARD-REJECTED on :8085 Lossless (hyperdrive_mode < 2 or TP) with -2.
 * ============================================================================ */
typedef struct GlimmerWave12PhotonConfig {
  GLIMMER_W8_ALIGNAS(8) uint32_t tier_magic;          /* offset  0: Must be 0x4F524253u ("ORBS") */
  uint32_t flags;               /* offset  4: Must be 0 */
  uint64_t tier_commit_hash;    /* offset  8: Non-zero :8086 tier commit hash */
  int32_t  win_tokens;          /* offset 16: 0 = header default, else mult of 64 in [64, 8192] */
  int32_t  tail_exact;          /* offset 20: 0 = header default, else >= 2048 (SWA-2048 exact) */
  int32_t  enable_teacher_taps; /* offset 24: 0 or 1 (arms Pass A/B GHF1 calibration taps) */
  int32_t  reserved0;           /* offset 28: Must be 0 (pad to 32 B) */
} GlimmerWave12PhotonConfig;

/* Load & CRC32-verify a GHF1 Glimmer-PHOTON adapter strictly on :8086 (rc=-2 on :8085/TP). */
GLIMMER_API int32_t  glimmer_wave12_load_photon(
    void* h, const char* path, const GlimmerWave12PhotonConfig* cfg);

/* Wave 12 offline calibration config (32 B POD) for Pass A/B GHF1 teacher-tap capture. */
typedef struct GlimmerWave12CalibConfig {
  GLIMMER_W8_ALIGNAS(8) uint32_t tier_magic;       /* offset  0: Must be 0x4F524253u ("ORBS") */
  uint32_t flags;            /* offset  4: Must be 0 */
  int32_t  compress_factor;  /* offset  8: 4 or 8 (0 = default 8) */
  int32_t  win_tokens;       /* offset 12: mult of 64 in [64, 8192] (0 = default 8192) */
  int32_t  k_early_layers;   /* offset 16: 1..3 (0 = default 3) */
  int32_t  dtype_f16;        /* offset 20: 0 = BF16 raw .bin taps, 1 = FP16 raw .bin taps */
  int32_t  reserved0;        /* offset 24: Must be 0 */
  int32_t  reserved1;        /* offset 28: Must be 0 (pad to 32 B) */
} GlimmerWave12CalibConfig;

/* Capture Pass A (exact) & Pass B (coarse) teacher taps to out_dir (:8086 ONLY, rc=-2 on :8085/TP).
 * Writes hbar_l2.bin, exact_k.bin, exact_v.bin, coarse_k.bin, coarse_v.bin, and meta.json.
 * Returns calibrated token count (>0, truncated to mult of win_tokens) or negative error code. */
GLIMMER_API int32_t  glimmer_wave12_calibrate_photon_taps(
    void* h, const int32_t* tokens, int32_t n_tokens,
    const char* out_dir, const GlimmerWave12CalibConfig* cfg);

/* Wave 12 (:8086 Superluminal ONLY) ORB2 BF16 Embedding Splice Prefill (40 B POD).
 * Fail-closed verifies 80 B Orb2FrameHeader + record CRC32 + NEUTRPRV v2 prov_tag in {2,5}
 * + encoder_id_hash == active_vit_hash + whole-frame grid + system_prefix_end firewall,
 * then splices payload_bf16 directly into d_h via zero-spill k_glimmer_orb2_splice_bf16
 * and executes the real 52L Glimmer decoder prefill. */
typedef struct GlimmerWave12Orb2SpliceConfig {
  GLIMMER_W8_ALIGNAS(8) uint32_t tier_magic;               /* offset  0: Must be 0x4F524253u ("ORBS") */
  uint32_t stored_rec_crc32;                               /* offset  4: IEEE CRC32(wire_hdr_80b || payload_bf16) */
  uint64_t expected_tier_commit_hash;                      /* offset  8: Non-zero :8086 tier commit hash */
  uint64_t active_vit_hash;                                /* offset 16: Active ViT/JEPA encoder hash */
  int32_t  dst_start_tok;                                  /* offset 24: Prompt token start for media splice */
  int32_t  system_prefix_end;                              /* offset 28: Protected system token boundary */
  int32_t  expected_placeholder_tok;                       /* offset 32: 0 = skip check, >0 = verify token IDs match */
  int32_t  reserved0;                                      /* offset 36: Must be 0 (pad to 40 B) */
} GlimmerWave12Orb2SpliceConfig;

/* Returns greedy argmax next token ID (>= 0) or negative fail-closed error code. */
GLIMMER_API int32_t  glimmer_wave12_prefill_orb2_bf16(
    void* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    const uint8_t* wire_hdr_80b,
    const uint16_t* payload_bf16,
    size_t payload_bytes,
    const GlimmerWave12Orb2SpliceConfig* cfg,
    float* out_logits_or_null);

/* ============================================================================
 * Certified Selective Global-KV Attention (:8086 Superluminal ONLY, default OFF)
 *   Edmundson-Madansky secant KL certificate L_g = log(Z^+ / Z_hat) with
 *   fail-closed fallback to exact attention whenever L_g > kl_budget.
 *   HARD-REJECTED on :8085 Lossless (hyperdrive_mode < 2 or TP) with -2.
 * ============================================================================ */
typedef struct GlimmerSelectiveKvConfig {
  GLIMMER_W8_ALIGNAS(8) uint32_t tier_magic;       /* offset  0: Must be 0x4F524253u ("ORBS") */
  uint32_t flags;                                  /* offset  4: Must be 0 */
  uint64_t tier_commit_hash;                       /* offset  8: Non-zero :8086 tier commit hash */
  float    kl_budget;                              /* offset 16: Certified KL threshold in (0, 2.0] */
  int32_t  block_size;                             /* offset 20: 16 or 64 */
  int32_t  top_p_blocks;                           /* offset 24: Selected cold blocks (>= 1) */
  int32_t  eta_summary;                            /* offset 28: 0 or 1 (pad to 32 B) */
} GlimmerSelectiveKvConfig;

typedef struct GlimmerSelectiveKvTelemetry {
  GLIMMER_W8_ALIGNAS(8) int32_t active;            /* offset  0: 1 if active on :8086, else 0 */
  int32_t  block_size;                             /* offset  4 */
  int32_t  top_p_blocks;                           /* offset  8 */
  int32_t  eta_summary;                            /* offset 12 */
  double   kl_budget;                              /* offset 16 */
  double   max_observed_kl_bound;                  /* offset 24 */
  uint64_t steps_evaluated;                        /* offset 32 */
  uint64_t steps_certified;                        /* offset 40 */
  uint64_t steps_fallback_exact;                   /* offset 48 */
  uint64_t reserved0;                              /* offset 56 (pad to 64 B) */
} GlimmerSelectiveKvTelemetry;

/* Configure Certified Selective Global-KV GPU attention strictly on :8086
 * (rc=-2 on :8085/TP; allocates per-slot block summaries lazily on demand). */
GLIMMER_API int32_t  glimmer_selective_kv_configure(
    void* h, const GlimmerSelectiveKvConfig* cfg);

/* Read 64-byte Certified Selective Global-KV telemetry (safe read-only on :8085: returns 0s). */
GLIMMER_API int32_t  glimmer_selective_kv_get_telemetry(
    const void* h, GlimmerSelectiveKvTelemetry* out);

/* ============================================================================
 * Compile-Time ABI Layout Assertions
 * ============================================================================ */
#if defined(__cplusplus)
static_assert(sizeof(GlimmerWave8TopLogprobsResult) == 168, "GlimmerWave8TopLogprobsResult must be 168B");
static_assert(offsetof(GlimmerWave8TopLogprobsResult, top_token_ids) == 8, "top_token_ids offset");
static_assert(offsetof(GlimmerWave8TopLogprobsResult, top_logprobs) == 88, "top_logprobs offset");
static_assert(sizeof(GlimmerWave8SlotPenaltyConfig) == 32, "GlimmerWave8SlotPenaltyConfig must be 32B");
static_assert(offsetof(GlimmerWave8SlotPenaltyConfig, max_hist_capacity) == 28, "max_hist_capacity offset");
static_assert(sizeof(GlimmerWave8Telemetry) == 128, "GlimmerWave8Telemetry must be 128B");
static_assert(offsetof(GlimmerWave8Telemetry, unsafe_excess_total) == 112, "unsafe_excess_total offset");
static_assert(offsetof(GlimmerWave8Telemetry, active_k_star_slot0) == 124, "active_k_star_slot0 offset");
static_assert((GLIMMER_W11_ALL_SUPER_FLAGS & GLIMMER_W8_LOSSLESS_MASK) == 0ULL,
              "HARD DUAL-PORT FIREWALL: Wave 11 flags MUST NEVER intersect :8085 lossless mask");
static_assert((GLIMMER_W11_ALL_SUPER_FLAGS & ~GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL,
              "HARD DUAL-PORT FIREWALL: Wave 11 flags MUST lie strictly inside GLIMMER_W8_SUPERLUMINAL_MASK");
static_assert(sizeof(GlimmerWave11MFlashConfig) == 40, "GlimmerWave11MFlashConfig must be 40B");
static_assert(offsetof(GlimmerWave11MFlashConfig, tier_commit_hash) == 8, "tier_commit_hash offset");
static_assert(offsetof(GlimmerWave11MFlashConfig, reserved0) == 36, "reserved0 offset");
static_assert(sizeof(GlimmerWave11Telemetry) == 128, "GlimmerWave11Telemetry must be 128B");
static_assert(offsetof(GlimmerWave11Telemetry, unsafe_excess_total) == 88, "w11 unsafe_excess_total offset");
static_assert(offsetof(GlimmerWave11Telemetry, exl3_layers_active) == 96, "exl3_layers_active offset");
static_assert(offsetof(GlimmerWave11Telemetry, pool_resident_pages) == 108, "pool_resident_pages offset");
static_assert(sizeof(GlimmerWave12PhotonConfig) == 32, "GlimmerWave12PhotonConfig must be 32B");
static_assert(offsetof(GlimmerWave12PhotonConfig, tier_commit_hash) == 8, "w12 tier_commit_hash offset");
static_assert(offsetof(GlimmerWave12PhotonConfig, reserved0) == 28, "w12 reserved0 offset");
static_assert(sizeof(GlimmerWave12CalibConfig) == 32, "GlimmerWave12CalibConfig must be 32B");
static_assert(offsetof(GlimmerWave12CalibConfig, compress_factor) == 8, "w12 calib compress_factor offset");
static_assert(offsetof(GlimmerWave12CalibConfig, reserved1) == 28, "w12 calib reserved1 offset");
static_assert(sizeof(GlimmerWave12Orb2SpliceConfig) == 40, "GlimmerWave12Orb2SpliceConfig must be 40B");
static_assert(offsetof(GlimmerWave12Orb2SpliceConfig, stored_rec_crc32) == 4, "w12 orb2 crc offset");
static_assert(offsetof(GlimmerWave12Orb2SpliceConfig, expected_tier_commit_hash) == 8, "w12 orb2 commit offset");
static_assert(offsetof(GlimmerWave12Orb2SpliceConfig, active_vit_hash) == 16, "w12 orb2 vit hash offset");
static_assert(offsetof(GlimmerWave12Orb2SpliceConfig, dst_start_tok) == 24, "w12 orb2 dst_start offset");
static_assert(offsetof(GlimmerWave12Orb2SpliceConfig, reserved0) == 36, "w12 orb2 reserved0 offset");
static_assert(sizeof(GlimmerSelectiveKvConfig) == 32, "GlimmerSelectiveKvConfig must be 32B");
static_assert(offsetof(GlimmerSelectiveKvConfig, tier_commit_hash) == 8, "selective_kv commit offset");
static_assert(offsetof(GlimmerSelectiveKvConfig, kl_budget) == 16, "selective_kv kl_budget offset");
static_assert(sizeof(GlimmerSelectiveKvTelemetry) == 64, "GlimmerSelectiveKvTelemetry must be 64B");
static_assert(offsetof(GlimmerSelectiveKvTelemetry, kl_budget) == 16, "selective_kv tel kl_budget offset");
static_assert(offsetof(GlimmerSelectiveKvTelemetry, steps_evaluated) == 32, "selective_kv steps_evaluated offset");
static_assert((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_LOSSLESS_MASK) != 0ULL,
              "GLIMMER_W8_FLAG_ASYNC_GRAMMAR must lie inside GLIMMER_W8_LOSSLESS_MASK");
static_assert((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL,
              "GLIMMER_W8_FLAG_ASYNC_GRAMMAR must not intersect GLIMMER_W8_SUPERLUMINAL_MASK");
static_assert(sizeof(GlimmerAsyncGrammarStats) == 64, "GlimmerAsyncGrammarStats must be 64B");
static_assert(offsetof(GlimmerAsyncGrammarStats, req_epoch) == 16, "GlimmerAsyncGrammarStats.req_epoch offset");
static_assert(offsetof(GlimmerAsyncGrammarStats, gpu_wait_ns_total) == 56, "GlimmerAsyncGrammarStats.gpu_wait_ns_total offset");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(GlimmerWave8TopLogprobsResult) == 168, "GlimmerWave8TopLogprobsResult must be 168B");
_Static_assert(sizeof(GlimmerWave8SlotPenaltyConfig) == 32, "GlimmerWave8SlotPenaltyConfig must be 32B");
_Static_assert(sizeof(GlimmerWave8Telemetry) == 128, "GlimmerWave8Telemetry must be 128B");
_Static_assert((GLIMMER_W11_ALL_SUPER_FLAGS & GLIMMER_W8_LOSSLESS_MASK) == 0ULL,
               "Wave 11 flags MUST NEVER intersect lossless mask");
_Static_assert((GLIMMER_W11_ALL_SUPER_FLAGS & ~GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL,
               "Wave 11 flags MUST lie strictly inside superluminal mask");
_Static_assert(sizeof(GlimmerWave11MFlashConfig) == 40, "GlimmerWave11MFlashConfig must be 40B");
_Static_assert(sizeof(GlimmerWave11Telemetry) == 128, "GlimmerWave11Telemetry must be 128B");
_Static_assert(sizeof(GlimmerWave12PhotonConfig) == 32, "GlimmerWave12PhotonConfig must be 32B");
_Static_assert(sizeof(GlimmerWave12CalibConfig) == 32, "GlimmerWave12CalibConfig must be 32B");
_Static_assert(sizeof(GlimmerWave12Orb2SpliceConfig) == 40, "GlimmerWave12Orb2SpliceConfig must be 40B");
_Static_assert(sizeof(GlimmerSelectiveKvConfig) == 32, "GlimmerSelectiveKvConfig must be 32B");
_Static_assert(sizeof(GlimmerSelectiveKvTelemetry) == 64, "GlimmerSelectiveKvTelemetry must be 64B");
_Static_assert((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_LOSSLESS_MASK) != 0ULL,
               "GLIMMER_W8_FLAG_ASYNC_GRAMMAR must lie inside lossless mask");
_Static_assert((GLIMMER_W8_FLAG_ASYNC_GRAMMAR & GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL,
               "GLIMMER_W8_FLAG_ASYNC_GRAMMAR must not intersect superluminal mask");
_Static_assert(sizeof(GlimmerAsyncGrammarStats) == 64, "GlimmerAsyncGrammarStats must be 64B");
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* STRATA_GLIMMER_WAVE8_CABI_H */
