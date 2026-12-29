/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * glimmer_cabi.h — Clean C11/C++20 ABI for `libstrata_glimmer_cuda.so`
 *                  Meta Muse Glimmer 1.5 (30B NVFP4 + DFlash-2 + 50L ViT-G/14)
 *
 * Consumed by:
 *   - Native Zig OpenAI-compatible HTTP server (`@cImport`-clean)
 *   - Standalone C/C++/Python parity & benchmark harnesses
 * ============================================================================ */

#ifndef STRATA_GLIMMER_CABI_H
#define STRATA_GLIMMER_CABI_H

#include <stddef.h>
#include <stdint.h>

#include "glimmer_config.h"

#if defined(_WIN32)
#define GLIMMER_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define GLIMMER_API __attribute__((visibility("default")))
#else
#define GLIMMER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Status Codes, Creation Flags, and Hyperdrive Modes
 * ============================================================================ */

typedef enum GlimmerStatus {
  GLIMMER_OK               =   0,
  GLIMMER_ERR_INVALID_ARG  =  -1,
  GLIMMER_ERR_OOM          =  -2,
  GLIMMER_ERR_IO           =  -3,
  GLIMMER_ERR_BAD_FORMAT   =  -4,
  GLIMMER_ERR_CUDA         =  -5,
  GLIMMER_ERR_UNSUPPORTED  =  -6,
  GLIMMER_ERR_BUFFER_SMALL =  -7,
  GLIMMER_ERR_STATE        =  -8
} GlimmerStatus;

/* Bitmask flags passed to `glimmer_create()` */
#define GLIMMER_FLAG_NVFP4_W4A4_MLP   (1u << 0)  /* Native Blackwell W4A4 FP4 TC MLP (default on sm_121a) */
#define GLIMMER_FLAG_NVFP4_GLOBAL_KV  (1u << 1)  /* QAT NVFP4 unit-scale blk16 KV on 13 global NoPE layers */
#define GLIMMER_FLAG_FP8_GLOBAL_KV    (1u << 2)  /* FP8 E4M3 KV cache on 13 global NoPE layers */
#define GLIMMER_FLAG_FP8_SWA_KV       (1u << 3)  /* FP8 E4M3 KV cache on 39 SWA-2048 layers (default BF16) */
#define GLIMMER_FLAG_NEUTR_SPLINES    (1u << 4)  /* Certified NeuTR piecewise-linear ReLU splines + telemetry */
#define GLIMMER_FLAG_NO_DFLASH        (1u << 5)  /* Disable 5-layer DFlash-2 speculative drafter */
#define GLIMMER_FLAG_NO_VIT           (1u << 6)  /* Skip 50-layer ViT-G/14 vision encoder */
#define GLIMMER_FLAG_VMM_KV           (1u << 7)  /* On-demand CUDA VMM paged global KV (0 MiB idle VRAM) */
#define GLIMMER_FLAG_ODIRECT_LOAD     (1u << 8)  /* Stream safetensors via O_DIRECT (0 B page cache bloat) */
#define GLIMMER_FLAG_NO_SAM           (1u << 9)  /* Disable lossless Online/Shared SAM + n-gram drafter */
#define GLIMMER_FLAG_NO_GRAPHS        (1u << 10) /* Disable persistent CUDA Graph capture (parity/debug) */
#define GLIMMER_FLAG_NO_LM_SHORTLIST  (1u << 11) /* Disable certified lm_head shortlist (always full vocab) */
#define GLIMMER_FLAG_DETERMINISTIC    (1u << 12) /* Batch-invariant deterministic decode (no split-K) */
#define GLIMMER_FLAG_DYNAMIC_A4_MLP   (1u << 13) /* Dynamic per-token 2688/row_amax A4 scale (QAT recipe) */
#define GLIMMER_FLAG_EAGER_VIT        (1u << 14) /* Eagerly stage 50L ViT-G/14 weights in VRAM on startup */

typedef enum GlimmerHyperdriveMode {
  GLIMMER_HYPERDRIVE_OFF     = 0,  /* Strictly lossless baseline */
  GLIMMER_HYPERDRIVE_SAFE    = 1,  /* Lossless CUDA Graph + SpecDevLoop + certified shortlist */
  GLIMMER_HYPERDRIVE_TURBO   = 2,  /* Lenient SpecDec++ (`lenient_eps` KL/TV budget) + max K */
  GLIMMER_HYPERDRIVE_EXTREME = 3   /* Aggressive lenient burst + full speculative overlap */
} GlimmerHyperdriveMode;

/* Wave 5 Global NoPE KV Management Modes (:8085 Lossless strictly enforces FULL_VMM only!) */
typedef enum GlimmerKvMode {
  GLIMMER_KV_FULL_VMM     = 0,  /* Full VMM Global NoPE KV (:8085 Lossless 0.000000 KL default) */
  GLIMMER_KV_QSA          = 1,  /* :8086 Wave 4 Hierarchical 2-Level QSA */
  GLIMMER_KV_ORBITAL_QSA  = 2,  /* :8086 Wave 5 3-Level QSA-4M + Grace C2C Orbital Ring + NVMe Pager */
  GLIMMER_KV_NARMER_NOPE  = 3,  /* :8086 Wave 5 NoPe-Gist NVFP4 Fixed-Frame O(1) Compactor */
  GLIMMER_KV_KIVI2          = 4,  /* :8086 Opt-In KIVI-INT2-g64 Global NoPE KV (160 B/tok/layer) */
  GLIMMER_KV_KEEPKV_20_80   = 5,  /* :8086 Opt-In keepkv 20/80 L51 +v_t NVFP4/KIVI-2 (~185.6 B/tok/layer) */
  GLIMMER_KV_NARMER_ORBITAL = 6,  /* :8086 NoPe-Gist O(1) GPU Frame + Orbital Ring + 100M NVMe Recall */
  GLIMMER_KV_ORBITAL_KIVI2  = 7   /* :8086 KIVI-INT2-g64 (160 B/tok/L) + 3-Level QSA-4M + Orbital Ring */
} GlimmerKvMode;

/* ============================================================================
 * Opaque Handle & Shared ABI Structs
 * ============================================================================ */

#ifndef STRATA_GLIMMER_HANDLE_FWD
#define STRATA_GLIMMER_HANDLE_FWD
typedef struct GlimmerHandle GlimmerHandle;
#endif

/* Binary-identical to `neutr_splines.cuh::SplinePack` and `Inkling2SplinePack` */
typedef struct GlimmerSplinePack {
  const float*   data;      /* [4, total_M]: knots, values, left_inv, right_inv */
  const int64_t* offsets;   /* [8] (TBL_COUNT + 1) */
  const float*   guards;    /* [28] (TBL_COUNT * 4) */
  int64_t        total_M;
} GlimmerSplinePack;

/* Per-slot or shared sampling configuration (temperature <= 0 selects greedy argmax) */
typedef struct GlimmerSamplingParams {
  float    temperature;     /* <= 0.0f => greedy argmax */
  float    top_p;           /* nucleus threshold in (0, 1]; 1.0f disables */
  int32_t  top_k;           /* <= 0 disables */
  float    min_p;           /* <= 0.0f disables */
  float    repeat_penalty;  /* 1.0f disables */
  int32_t  reserved0;
  uint64_t seed;            /* PRNG state/seed; updated in-place by stateful sampled calls */
} GlimmerSamplingParams;

/* Live runtime, throughput, speculative decoding & certified spline telemetry */
typedef struct GlimmerTelemetry {
  /* Throughput & token counters */
  double   prefill_tok_s;
  double   decode_tok_s;
  double   prefill_ms_total;
  double   decode_ms_total;
  uint64_t prefill_tokens_total;
  uint64_t decode_tokens_total;

  /* DFlash-2 + N-gram/SAM speculative decoding counters */
  uint64_t spec_rounds;
  uint64_t drafts_offered;
  uint64_t drafts_accepted;
  uint64_t ngram_hits;
  uint64_t sam_hits;
  double   mean_accept_len;

  /* Certified NeuTR spline telemetry (certified == 0.0) */
  double   unsafe_excess_total;
  float    unsafe_excess_16[16];
  float    tail_excess_16[16];

  /* Memory & runtime state */
  uint64_t vram_bytes;
  double   kv_mib;
  int32_t  graph_captured;
  int32_t  hyperdrive_mode;
  int32_t  reserved_pad0;
  int32_t  active_slots;
  int32_t  seq_len;
  int32_t  has_dflash;
  int32_t  has_vit;
  int32_t  reserved0;
} GlimmerTelemetry;

/* Wave 7 Multi-GPU Tensor Parallelism Stats (168B, TP=1/2/4/8) */
typedef struct GlimmerTpStats {
  int32_t  tp_size;                  /* offset   0: 1, 2, 4, or 8 */
  int32_t  transport_mode;           /* offset   4: 0=NONE, 1=P2P_PUSH, 2=PINNED_ZC, 3=NCCL */
  int32_t  p2p_mesh_full;            /* offset   8: 1 if full CUDA P2P mesh active */
  int32_t  ar_bf16_wire;             /* offset  12: 0=FP32 wire (default), 1=BF16 wire */
  uint64_t allreduce_calls;          /* offset  16 */
  uint64_t allreduce_bytes;          /* offset  24 */
  double   allreduce_ms_est;         /* offset  32 */
  int32_t  device_ids[8];            /* offset  40..71 */
  int32_t  sm_counts[8];             /* offset  72..103 */
  uint64_t vram_bytes_per_rank[8];   /* offset 104..167 */
} GlimmerTpStats;

/* ============================================================================
 * 1. Lifecycle & Metadata Queries
 * ============================================================================ */

/* Create Muse Glimmer 1.5 engine.
 * - model_dir:   Directory containing base 5-shard safetensors + config.json.
 * - dflash_dir:  Optional directory containing Muse-Glimmer-1.5-30B-NVFP4-assistant (NULL disables).
 * - spline_pack: Optional certified NeuTR SplinePack (NULL auto-loads if GLIMMER_FLAG_NEUTR_SPLINES set).
 * - max_ctx:     Maximum sequence context per slot (e.g. 8192 .. 1048576).
 * - max_slots:   Maximum concurrent continuous-batching slots (1 .. 32).
 * - flags:       Bitmask of GLIMMER_FLAG_*.
 * Returns opaque engine handle, or NULL on failure. */
GLIMMER_API GlimmerHandle* glimmer_create(
    const char* model_dir,
    const char* dflash_dir,
    const GlimmerSplinePack* spline_pack,
    int32_t max_ctx,
    int32_t max_slots,
    uint32_t flags);

/* Create Multi-GPU Tensor Parallel Muse Glimmer 1.5 engine (tp_size in {1, 2, 4, 8}).
 * - tp_size:            Number of GPUs (1, 2, 4, or 8; must be <= visible CUDA devices).
 * - device_ids_or_null: Optional array of `tp_size` CUDA device IDs (NULL uses 0..tp_size-1).
 * All existing `glimmer_*` entrypoints transparently execute in full TP when tp_size > 1. */
GLIMMER_API GlimmerHandle* glimmer_create_tp(
    const char* model_dir,
    const char* dflash_dir,
    const GlimmerSplinePack* spline_pack,
    int32_t max_ctx,
    int32_t max_slots,
    uint32_t flags,
    int32_t tp_size,
    const int32_t* device_ids_or_null);

GLIMMER_API int32_t glimmer_get_tp_size(const GlimmerHandle* h);
GLIMMER_API int32_t glimmer_get_tp_stats(const GlimmerHandle* h, GlimmerTpStats* out_stats);

GLIMMER_API void    glimmer_destroy(GlimmerHandle* h);
GLIMMER_API void    glimmer_reset(GlimmerHandle* h);
GLIMMER_API int32_t glimmer_slot_reset(GlimmerHandle* h, int32_t slot_id);
GLIMMER_API int32_t glimmer_seq_len(const GlimmerHandle* h);
GLIMMER_API int32_t glimmer_slot_seq_len(const GlimmerHandle* h, int32_t slot_id);
GLIMMER_API int32_t glimmer_vocab_size(const GlimmerHandle* h);
GLIMMER_API int32_t glimmer_has_dflash(const GlimmerHandle* h);
GLIMMER_API int32_t glimmer_has_vit(const GlimmerHandle* h);
GLIMMER_API int32_t glimmer_get_config(const GlimmerHandle* h, GlimmerConfig* out_cfg);

/* ============================================================================
 * 2. Prefill & Multimodal VLM Prefill
 * ============================================================================ */

/* Prefill tokens into slot 0 (automatically chunked); seeds 5-tap DFlash-2 context KV.
 * Returns greedy argmax next token ID (>= 0) or < 0 on error.
 * If out_logits_or_null != NULL, copies [vocab_size] FP32 softcapped logits of last token. */
GLIMMER_API int32_t glimmer_prefill(
    GlimmerHandle* h,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits_or_null);

/* Prefill tokens into independent continuous-batching slot `slot_id` (0 <= slot_id < max_slots). */
GLIMMER_API int32_t glimmer_slot_prefill(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits_or_null);

/* Chunk-aware prefill into `slot_id` for HTTP chunked prefill schedulers:
 * - `total_prompt_end`: final prompt length so DFlash-2 taps & context KV injection only run
 *   on the trailing GLIMMER_DFLASH_SLIDING_WINDOW (2048) tokens across multi-chunk prompts.
 * - `is_final_chunk`: 0 skips lm_head, FR-Spec dynamic packing, DF2 rollback, SAM argmax
 *   ingest, and stream synchronization (returns GLIMMER_OK unless out_logits_or_null != NULL). */
GLIMMER_API int32_t glimmer_slot_prefill_chunk(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t total_prompt_end,
    int32_t is_final_chunk,
    float* out_logits_or_null);

/* Optional burst-coalescing prefill extension (additive, leaves existing 55 symbols unchanged):
 * - glimmer_slot_prefill_chunk_nosync: enqueues a final greedy prefill chunk without calling
 *   cudaStreamSynchronize(); stages argmax token into d_argmax_ids[kMaxSlots + slot_id].
 *   Only valid for greedy, non-mask, non-Wave8-PDA/logprobs slots; returns GLIMMER_OK (0) or < 0.
 * - glimmer_prefill_burst_sync: performs ONE cudaMemcpyAsync + ONE cudaStreamSynchronize()
 *   and returns staged first tokens for `slot_ids[0..n_slots-1]` in `out_next_toks`. */
GLIMMER_API int32_t glimmer_slot_prefill_chunk_nosync(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t total_prompt_end,
    int32_t is_final_chunk);

GLIMMER_API int32_t glimmer_prefill_burst_sync(
    GlimmerHandle* h,
    const int32_t* slot_ids,
    int32_t n_slots,
    int32_t* out_next_toks);

/* Multimodal VLM prefill (image or video):
 * - pixel_patches: Flat FP32 patches [n_patches, 1176] (`patch_temporal * 3 * 14 * 14`).
 * - grid_thw:      [n_media, 3] int32 tuples `(t, h, w)` in patch coordinates.
 * - is_video:      0 = image (`image_token_id=200092`), 1 = video (`video_token_id=200091`).
 * Runs 50L ViT-G/14 (MXFP8 attn/fc2 + NVFP4 fc1) -> pixel_shuffle -> vision_adapter ->
 * vision_projection -> unweighted perception_emb_norm, scatters into placeholder token
 * positions, and prefills the 52L decoder. Returns greedy argmax next token ID (>= 0) or < 0. */
GLIMMER_API int32_t glimmer_prefill_vlm(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    const float* pixel_patches,
    int32_t n_patches,
    const int32_t* grid_thw,
    int32_t n_media,
    int32_t is_video,
    float* out_logits_or_null);

/* ============================================================================
 * 3. Autoregressive Decode & Continuous Batching (B = 1..32)
 * ============================================================================ */

/* Single CUDA-graphed M=1 AR decode step on slot 0.
 * Returns greedy argmax next token ID (>= 0) or < 0 on error. */
GLIMMER_API int32_t glimmer_decode_step(
    GlimmerHandle* h,
    int32_t tok,
    float* out_logits_or_null);

/* Single batched decode step across `n_active` independent slots (1 <= n_active <= 32)
 * sharing one weight read across all active slots.
 * - sampling_or_null: NULL (or temperature <= 0) => greedy argmax; otherwise per-slot
 *                     array of `n_active` GlimmerSamplingParams for GPU-resident sampling.
 * - out_tokens:       [n_active] output next token IDs.
 * - out_logits_or_null: Optional [n_active, vocab_size] FP32 softcapped logits.
 * Returns GLIMMER_OK (0) on success, or < 0 on error. */
GLIMMER_API int32_t glimmer_slot_decode_batch(
    GlimmerHandle* h,
    int32_t n_active,
    const int32_t* slot_ids,
    const int32_t* in_tokens,
    const GlimmerSamplingParams* sampling_or_null,
    int32_t* out_tokens,
    float* out_logits_or_null);

/* ============================================================================
 * 4. Native DFlash-2 Speculative Decoding (K=15 Single-Step, DevLoop & Batched)
 * ============================================================================ */

/* Greedy DFlash-2 speculative step (or multi-round GPU-resident SpecDevLoop burst when
 * `max_rounds > 1`) on slot 0.
 * - anchor_tok:     Current anchor token to verify/advance from.
 * - k_verify:       Draft length K (1..15; 0 uses default 15 = block_size - 1).
 * - max_rounds:     1 = single draft+verify step (emits 1..K+1 tokens);
 *                   >1 = persistent CUDA Graph SpecDevLoop up to `max_rounds` or EOS/max_out.
 * - eos_ids_or_null / n_eos: Optional stop tokens for multi-round devloop (NULL uses config EOS).
 * - out_tokens:     Caller buffer of size `max_out_tokens` (must be >= k_verify + 1).
 * - out_n_tokens:   Total committed tokens written to `out_tokens`.
 * - out_accepted:   Total draft tokens accepted (excluding bonus tokens).
 * Returns last committed token ID (>= 0) on success, or < 0 on error. */
GLIMMER_API int32_t glimmer_dflash_step(
    GlimmerHandle* h,
    int32_t anchor_tok,
    int32_t k_verify,
    int32_t max_rounds,
    const int32_t* eos_ids_or_null,
    int32_t n_eos,
    int32_t* out_tokens,
    int32_t max_out_tokens,
    int32_t* out_n_tokens,
    int32_t* out_accepted);

/* Sampled DFlash-2 speculative step / devloop (temperature, top_p, top_k, min_p, seed +
 * optional lenient Hyperdrive tolerance configured via `glimmer_set_hyperdrive`).
 * Updates `*rng_state` in-place. Falls back cleanly to greedy if `temperature <= 0.0f`.
 * Returns last committed token ID (>= 0) on success, or < 0 on error. */
GLIMMER_API int32_t glimmer_dflash_step_sampled(
    GlimmerHandle* h,
    int32_t anchor_tok,
    int32_t k_verify,
    int32_t max_rounds,
    float temperature,
    float top_p,
    int32_t top_k,
    float min_p,
    uint64_t* rng_state,
    const int32_t* eos_ids_or_null,
    int32_t n_eos,
    int32_t* out_tokens,
    int32_t max_out_tokens,
    int32_t* out_n_tokens,
    int32_t* out_accepted);

/* Continuous batched DFlash-2 speculative round across `n_active` independent slots (1..32).
 * - out_tokens_flat: Row-major [n_active, max_out_per_slot] output committed tokens.
 * - out_n_tokens:    [n_active] committed tokens per slot (1..k_verify+1).
 * - out_accepted:    [n_active] accepted draft tokens per slot.
 * Returns total tokens committed across all slots (> 0) on success, or < 0 on error. */
GLIMMER_API int32_t glimmer_dflash_batch_step(
    GlimmerHandle* h,
    int32_t n_active,
    const int32_t* slot_ids,
    const int32_t* anchor_toks,
    int32_t k_verify,
    const GlimmerSamplingParams* sampling_or_null,
    int32_t* out_tokens_flat,
    int32_t max_out_per_slot,
    int32_t* out_n_tokens,
    int32_t* out_accepted);

/* Configure Hyperdrive acceleration mode (`GlimmerHyperdriveMode`), SpecDec++ lenient
 * acceptance epsilon (`0.0f` = strictly lossless), and dynamic max draft length `max_k` (0..15). */
GLIMMER_API int32_t glimmer_set_hyperdrive(
    GlimmerHandle* h,
    int32_t mode,
    float lenient_eps,
    int32_t max_k);

/* Set or clear per-slot GPU vocab bitmask for constrained/grammar decoding (NULL clears). */
GLIMMER_API int32_t glimmer_set_logit_mask(
    GlimmerHandle* h,
    int32_t slot_id,
    const uint32_t* bitmask_or_null,
    int32_t n_words);

/* Feed prompt or workspace tokens into the lossless Online (shared=0) or Shared (shared=1) SAM. */
GLIMMER_API void glimmer_sam_seed(
    GlimmerHandle* h,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t shared);

/* ============================================================================
 * 5. GPU & Host Prefix Snapshot Cache (52L KV + 5L DFlash-2 Context KV)
 * ============================================================================ */

/* GPU-resident prefix snapshot slots (~1 ms pure D2D, zero host RAM bounce). */
GLIMMER_API int32_t glimmer_gpu_prefix_save(
    GlimmerHandle* h,
    int32_t slot_id,
    int32_t prefix_slot_id,
    size_t* out_bytes_or_null);

GLIMMER_API int32_t glimmer_gpu_prefix_load(
    GlimmerHandle* h,
    int32_t slot_id,
    int32_t prefix_slot_id);

GLIMMER_API void glimmer_gpu_prefix_free(
    GlimmerHandle* h,
    int32_t prefix_slot_id);

/* Host-RAM prefix snapshot save/load (pass host_buf == NULL to query required byte size). */
GLIMMER_API int32_t glimmer_host_prefix_save(
    const GlimmerHandle* h,
    int32_t slot_id,
    void* host_buf,
    size_t buf_cap,
    size_t* out_bytes);

GLIMMER_API int32_t glimmer_host_prefix_load(
    GlimmerHandle* h,
    int32_t slot_id,
    const void* host_buf,
    size_t nbytes);

/* Bit-exact lossless NTLK prefix KV codec controls and telemetry (80 B POD). */
typedef struct GlimmerKvCodecStats {
  int32_t  mode;                   /* 0=off, 1=cpu, 2=gpu */
  int32_t  green_ctx_active;       /* 1 if disjoint CUDA 13 Green Context active */
  int32_t  codec_sms;              /* SMs assigned to codec partition */
  int32_t  reserved0;
  uint64_t encode_calls;
  uint64_t decode_calls;
  uint64_t raw_bytes_total;
  uint64_t compressed_bytes_total;
  uint64_t literal_fallbacks;
  uint64_t crc_errors;
  double   encode_ms_total;
  double   decode_ms_total;
} GlimmerKvCodecStats;             /* 80 bytes */

GLIMMER_API int32_t glimmer_set_kv_codec_mode(GlimmerHandle* h, int32_t mode, int32_t codec_sms);
GLIMMER_API int32_t glimmer_get_kv_codec_stats(const GlimmerHandle* h, GlimmerKvCodecStats* out_stats);

/* ============================================================================
 * 6. Telemetry
 * ============================================================================ */

GLIMMER_API int32_t glimmer_telemetry(
    const GlimmerHandle* h,
    GlimmerTelemetry* out);

GLIMMER_API int32_t glimmer_gpu_mem_info(
    const GlimmerHandle* h,
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes);

GLIMMER_API void glimmer_reset_telemetry(GlimmerHandle* h);

/* ============================================================================
 * 7. Hyperdrive & Grace SoC Runtime Controls
 * ============================================================================ */

GLIMMER_API int32_t glimmer_set_hyperdrive_eps(
    GlimmerHandle* handle,
    float eps);

GLIMMER_API void* glimmer_get_grace_mailbox_ptr(GlimmerHandle* handle);

GLIMMER_API void* glimmer_get_grace_cancel_mask_ptr(GlimmerHandle* handle);

/* Wave 5 Telemetry & C ABI (`CascadeDF2` + `QSA-4M/Orbital` + `NoPe-Gist NVFP4`) */
typedef struct GlimmerWave5Telemetry {
  int32_t  kv_mode;
  int32_t  qsa_enabled;
  int32_t  cascade_df2_enabled;
  int32_t  max_context;
  double   vmm_used_mib;
  double   nvme_spilled_mib;
  uint64_t cascade_m16_steps;
  uint64_t cascade_m32_df2_steps;
  uint64_t cascade_m32_sam_steps;
  uint64_t orbital_blocks_injected_total;
  uint64_t nope_gist_compactions_total;
} GlimmerWave5Telemetry;

GLIMMER_API int32_t glimmer_set_kv_mode(void* h, int32_t kv_mode, uint64_t tier_commit_hash);

GLIMMER_API int32_t glimmer_set_cascade_df2(void* h, int32_t enable);

GLIMMER_API void*   glimmer_get_orbital_ring_ptr(void* h, int32_t* out_max_slots);

GLIMMER_API int32_t glimmer_get_wave5_telemetry(void* h, GlimmerWave5Telemetry* out);

/* Reflexive Adaptive Multi-Hop Hyper-Flash (1x..4x DFlash-2 + Tree-64 + SAM-64) Telemetry */
typedef struct GlimmerHyperFlashStats {
  int32_t  enabled;                 /* offset  0: 1 if cascade_df2 + hyperflash active */
  int32_t  max_hops;                /* offset  4: configured GLIMMER_HYPERFLASH_MAX_HOPS (1..4) */
  uint64_t hyperflash_hop1_steps;   /* offset  8: Mode 0 (M16_1HOP) */
  uint64_t hyperflash_hop2_steps;   /* offset 16: Mode 1 (M32_2HOP) */
  uint64_t hyperflash_hop3_steps;   /* offset 24: Mode 2 (M48_3HOP) */
  uint64_t hyperflash_hop4_steps;   /* offset 32: Mode 3 (M64_4HOP) */
  uint64_t hyperflash_sam32_steps;  /* offset 40: Mode 4 (M32_SAM_EXTEND) */
  uint64_t hyperflash_sam64_steps;  /* offset 48: Mode 5 (M64_SAM_EXTEND) */
  double   hyperflash_mean_hops;    /* offset 56: weighted mean DFlash hops across steps */
} GlimmerHyperFlashStats;

GLIMMER_API int32_t glimmer_get_hyperflash_stats(const void* h, GlimmerHyperFlashStats* out);

/* Opt-in per-token NEUTRPRV v2 provenance span descriptor (:8086 Superluminal ONLY; 12 B) */
typedef struct GlimmerProvSpan {
  int32_t start;
  int32_t len;
  uint8_t tag;     /* 0=SYSTEM, 1=VERIFIED_TOOL, 2=UNTRUSTED_EXT, 3=PRIOR_SELF, 4=CURRENT_SELF, 5=RECALLED_STALE_KV */
  uint8_t pad[3];
} GlimmerProvSpan;

/* Applies per-token provenance tags onto `slot_id` (`[0..prompt_len)` from spans,
 * remainder `[tail..max_ctx)` defaulted to PROV_CURRENT_SELF=4 for future causal decode).
 * Returns GLIMMER_OK (0) when disabled/applied, or -8085 on lossless :8085 tier. */
GLIMMER_API int32_t glimmer_slot_set_prov_spans(
    GlimmerHandle* h,
    int32_t slot_id,
    const GlimmerProvSpan* spans,
    int32_t n_spans);

/* Deterministic host-RAM SHA-256 VisionCache stats (48 B; 0 B persistent GPU VRAM;
 * lossless 0.000000 KL safe on both :8085 and :8086). */
typedef struct GlimmerVisionCacheStats {
  int32_t  enabled;       /* offset  0: 1 if max_bytes > 0, else 0 */
  int32_t  entries;       /* offset  4: currently cached embeddings */
  uint64_t max_bytes;     /* offset  8: host-RAM LRU cap in bytes */
  uint64_t current_bytes; /* offset 16: host-RAM bytes currently used */
  uint64_t hits;          /* offset 24: deterministic SHA-256 cache hits */
  uint64_t misses;        /* offset 32: cache misses */
  uint64_t evictions;     /* offset 40: LRU evictions */
} GlimmerVisionCacheStats;

/* Configure host-RAM SHA-256 VisionCache cap in MiB (0 disables & frees host RAM; 1..16384 enables). */
GLIMMER_API int32_t glimmer_set_vision_cache_mb(
    GlimmerHandle* h,
    int32_t max_mb);

/* Query host-RAM SHA-256 VisionCache telemetry snapshot (safe read-only on :8085 and :8086). */
GLIMMER_API int32_t glimmer_get_vision_cache_stats(
    const GlimmerHandle* h,
    GlimmerVisionCacheStats* out);

/* Zero-recapture CUDA VMM Sleep & Wake (preserves reserved VAs & captured CUDA Graphs). */
GLIMMER_API int32_t glimmer_sleep(GlimmerHandle* h, int32_t level);
GLIMMER_API int32_t glimmer_wake_up(GlimmerHandle* h);
GLIMMER_API int32_t glimmer_is_sleeping(const GlimmerHandle* h);

/* Full-prompt-hit zero-layer Resume (runs only LM-Head on cached 13 KiB post-norm hidden state). */
GLIMMER_API int32_t glimmer_slot_resume_lm_head(GlimmerHandle* h, int32_t slot_id, float* out_logits_or_null);
GLIMMER_API int32_t glimmer_slot_cached_argmax(const GlimmerHandle* h, int32_t slot_id);

/* ============================================================================
 * Compile-Time ABI Layout Assertions (binary parity with `strata_qwen38_flash.cu`)
 * ============================================================================ */

#if defined(__cplusplus)
static_assert(sizeof(GlimmerWave5Telemetry) == 72, "GlimmerWave5Telemetry must be 72B");
static_assert(sizeof(GlimmerHyperFlashStats) == 64, "GlimmerHyperFlashStats must be 64B");
static_assert(offsetof(GlimmerHyperFlashStats, hyperflash_hop1_steps) == 8, "GlimmerHyperFlashStats.hop1 offset");
static_assert(offsetof(GlimmerHyperFlashStats, hyperflash_sam64_steps) == 48, "GlimmerHyperFlashStats.sam64 offset");
static_assert(offsetof(GlimmerHyperFlashStats, hyperflash_mean_hops) == 56, "GlimmerHyperFlashStats.mean_hops offset");
static_assert(sizeof(GlimmerProvSpan) == 12, "GlimmerProvSpan must be 12B");
static_assert(sizeof(GlimmerVisionCacheStats) == 48, "GlimmerVisionCacheStats must be 48B");
static_assert(offsetof(GlimmerVisionCacheStats, max_bytes) == 8, "GlimmerVisionCacheStats.max_bytes offset");
static_assert(offsetof(GlimmerVisionCacheStats, hits) == 24, "GlimmerVisionCacheStats.hits offset");
static_assert(sizeof(GlimmerTpStats) == 168, "GlimmerTpStats ABI size (168B)");
static_assert(offsetof(GlimmerTpStats, allreduce_calls) == 16, "GlimmerTpStats.allreduce_calls offset");
static_assert(offsetof(GlimmerTpStats, device_ids) == 40, "GlimmerTpStats.device_ids offset");
static_assert(offsetof(GlimmerTpStats, vram_bytes_per_rank) == 104, "GlimmerTpStats.vram_bytes_per_rank offset");
static_assert(sizeof(GlimmerKvCodecStats) == 80, "GlimmerKvCodecStats must be 80B");
static_assert(offsetof(GlimmerKvCodecStats, encode_calls) == 16, "GlimmerKvCodecStats.encode_calls offset");
static_assert(offsetof(GlimmerKvCodecStats, encode_ms_total) == 64, "GlimmerKvCodecStats.encode_ms_total offset");
static_assert(offsetof(GlimmerKvCodecStats, decode_ms_total) == 72, "GlimmerKvCodecStats.decode_ms_total offset");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(GlimmerWave5Telemetry) == 72, "GlimmerWave5Telemetry must be 72B");
_Static_assert(sizeof(GlimmerHyperFlashStats) == 64, "GlimmerHyperFlashStats must be 64B");
_Static_assert(sizeof(GlimmerProvSpan) == 12, "GlimmerProvSpan must be 12B");
_Static_assert(sizeof(GlimmerVisionCacheStats) == 48, "GlimmerVisionCacheStats must be 48B");
_Static_assert(sizeof(GlimmerTpStats) == 168, "GlimmerTpStats ABI size (168B)");
_Static_assert(sizeof(GlimmerKvCodecStats) == 80, "GlimmerKvCodecStats must be 80B");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

/* Wave 8 Additive C-ABI Extension (10 optional symbols on top of Wave 4-7 62) */
#include "glimmer_wave8_cabi.h"

#endif /* STRATA_GLIMMER_CABI_H */
