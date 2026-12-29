/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * glimmer_config.h — Exact Architecture Constants, POD Config Structs &
 *                    Zero-Dependency JSON Parser for Meta Muse Glimmer 1.5
 *                    (30B NVFP4 Base + 5-Layer DFlash-2 Assistant + 50L ViT-G/14)
 *
 * Pure C11 / C++20 / Zig `@cImport`-clean header.
 * ============================================================================ */

#ifndef STRATA_GLIMMER_CONFIG_H
#define STRATA_GLIMMER_CONFIG_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/strata_env.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Architectural Compile-Time Constants (Muse Glimmer 1.5 30B NVFP4)
 * ============================================================================ */

#define GLIMMER_MAX_TEXT_LAYERS     64
#define GLIMMER_MAX_VISION_LAYERS   64
#define GLIMMER_MAX_DFLASH_LAYERS   8
#define GLIMMER_MAX_DFLASH_TAPS     8
#define GLIMMER_MAX_EOS_TOKENS      8

/* Text Backbone (MuseGlimmerTextConfig) */
#define GLIMMER_HIDDEN_SIZE         6656
#define GLIMMER_NUM_LAYERS          52
#define GLIMMER_INTERMEDIATE_SIZE   19968
#define GLIMMER_NUM_HEADS           32
#define GLIMMER_NUM_KV_HEADS        2
#define GLIMMER_GQA_GROUPS          16    /* Hq / Hkv = 32 / 2 */
#define GLIMMER_HEAD_DIM            128
#define GLIMMER_ATTN_Q_DIM          4096  /* Hq * Hd = 32 * 128 (!= H=6656) */
#define GLIMMER_ATTN_KV_DIM         256   /* Hkv * Hd = 2 * 128 */
#define GLIMMER_VOCAB_SIZE          202048
#define GLIMMER_SLIDING_WINDOW      2048
#define GLIMMER_MAX_POS_EMBED       1048576
#define GLIMMER_ROPE_THETA_LOCAL    500000.0f
#define GLIMMER_ROPE_THETA_GLOBAL   0.0f  /* NoPE on il % 4 == 3 */
#define GLIMMER_QK_SCALE_FACTOR     3.87f
#define GLIMMER_ATTN_SCALE          0.3420629032064132f  /* 3.87 / sqrt(128) */
#define GLIMMER_RMS_NORM_EPS        1e-5f
#define GLIMMER_POST_NORM_EPS       1e-8f
#define GLIMMER_OUTPUT_MULTIPLIER   0.19611613513818404  /* 1 / sqrt(6656 / 256) */
#define GLIMMER_LOGIT_SOFTCAP       20.0f

/* NVFP4 / MXFP8 Quantization Constants */
#define GLIMMER_NVFP4_GROUP_SIZE    16
#define GLIMMER_NVFP4_GLOBAL_DENOM  2688.0f  /* FP4_E2M1_MAX (6.0) * FP8_E4M3_MAX (448.0) */
#define GLIMMER_MXFP8_GROUP_SIZE    32
#define GLIMMER_UE8M0_BIAS          127

/* Special Token IDs (tokenizer.json / config.json / generation_config.json) */
#define GLIMMER_TOK_BOS             200000  /* <|begin_of_text|> */
#define GLIMMER_TOK_EOS_TEXT        200001  /* <|end_of_text|> */
#define GLIMMER_TOK_EOM             200007  /* <|eom|> */
#define GLIMMER_TOK_EOS_EOT         200008  /* <|eot|> */
#define GLIMMER_TOK_PAD             200018  /* <|finetune_right_pad|> */
#define GLIMMER_TOK_START           200022  /* <|start|> */
#define GLIMMER_TOK_MESSAGE         200023  /* <|message|> */
#define GLIMMER_TOK_IMAGE_START     200080  /* <|image_start|> */
#define GLIMMER_TOK_IMAGE_END       200081  /* <|image_end|> */
#define GLIMMER_TOK_VID_START       200082  /* <|vid_start|> */
#define GLIMMER_TOK_VID_END         200083  /* <|vid_end|> */
#define GLIMMER_TOK_VID_FRAME_SEP   200087  /* <|vid_frame_separator|> */
#define GLIMMER_TOK_IMAGE_TAG       200090  /* <|image|> */
#define GLIMMER_TOK_VIDEO           200091  /* <|video|> */
#define GLIMMER_TOK_IMAGE_PATCH     200092  /* <|patch|> (image_token_id) */
#define GLIMMER_TOK_DFLASH_MASK     201818  /* <|reserved_special_token_1818|> */

/* DFlash-2 Assistant (Muse-Glimmer-1.5-30B-NVFP4-assistant) */
#define GLIMMER_DFLASH_NUM_LAYERS     5
#define GLIMMER_DFLASH_HIDDEN_SIZE    6656
#define GLIMMER_DFLASH_INTER_SIZE     19968
#define GLIMMER_DFLASH_NUM_HEADS      32
#define GLIMMER_DFLASH_NUM_KV_HEADS   8
#define GLIMMER_DFLASH_HEAD_DIM       128
#define GLIMMER_DFLASH_ROPE_THETA     500000.0f
#define GLIMMER_DFLASH_SLIDING_WINDOW 2048
#define GLIMMER_DFLASH_BLOCK_SIZE     16    /* 1 anchor + K=15 draft tokens */
#define GLIMMER_DFLASH_N_TAPS         5     /* entering layers {1, 13, 25, 37, 49} */
#define GLIMMER_DFLASH_CONV_KERNEL    2
#define GLIMMER_DFLASH_CONV_GROUP     16    /* 416 groups -> kernel_proj out = 1664 */
#define GLIMMER_DFLASH_SELECTOR_RANK  256
#define GLIMMER_DFLASH_SELECTOR_TOPK  16

/* Vision Encoder (MuseGlimmerVisionConfig — 50L ViT-G/14) */
#define GLIMMER_VIT_NUM_LAYERS        50
#define GLIMMER_VIT_HIDDEN_SIZE       1536
#define GLIMMER_VIT_INTER_SIZE        8960
#define GLIMMER_VIT_NUM_HEADS         16
#define GLIMMER_VIT_HEAD_DIM          96    /* 1536 / 16 */
#define GLIMMER_VIT_PATCH_SIZE        14
#define GLIMMER_VIT_PATCH_TEMPORAL    2
#define GLIMMER_VIT_PATCH_INPUT_DIM   1176  /* 2 * 3 * 14 * 14 */
#define GLIMMER_VIT_MERGE_SIZE        2
#define GLIMMER_VIT_POS_EMB_H         32
#define GLIMMER_VIT_POS_EMB_W         32
#define GLIMMER_VIT_MAX_POS_EMBED     1024  /* 32 * 32 */
#define GLIMMER_VIT_WINDOW_SIZE       448   /* 32 * 14 */
#define GLIMMER_VIT_ROPE_THETA        10000.0f
#define GLIMMER_VIT_LN_EPS            1e-5f
#define GLIMMER_VIT_OUT_HIDDEN_SIZE   6144  /* 1536 * 2 * 2 */
#define GLIMMER_VIT_PROJ_HIDDEN_SIZE  4096
#define GLIMMER_VIT_VIDEO_COMP_RATIO  4

/* Layer attention type enum */
typedef enum GlimmerLayerType {
  GLIMMER_LAYER_SLIDING = 0,  /* sliding_attention (text SWA=2048) / window_attention (ViT) */
  GLIMMER_LAYER_FULL    = 1   /* full_attention (text global NoPE / ViT global) */
} GlimmerLayerType;

/* ============================================================================
 * POD Sub-Config Structs
 * ============================================================================ */

typedef struct GlimmerVisionConfig {
  int32_t num_hidden_layers;                           /* 50 */
  int32_t hidden_size;                                 /* 1536 */
  int32_t intermediate_size;                           /* 8960 */
  int32_t num_attention_heads;                         /* 16 */
  int32_t head_dim;                                    /* 96 */
  int32_t patch_size;                                  /* 14 */
  int32_t patch_temporal;                              /* 2 */
  int32_t merge_size;                                  /* 2 */
  int32_t pos_emb_height;                              /* 32 */
  int32_t pos_emb_width;                               /* 32 */
  int32_t max_position_embeddings;                     /* 1024 */
  int32_t use_ij_pos_encoding;                         /* 1 (true) */
  int32_t video_compression_ratio;                     /* 4 */
  int32_t out_hidden_size;                             /* 6144 */
  int32_t projector_hidden_size;                       /* 4096 */
  float   layer_norm_eps;                              /* 1e-5f */
  float   rope_theta;                                  /* 10000.0f */
  int32_t layer_types[GLIMMER_MAX_VISION_LAYERS];      /* 0=window, 1=full */
} GlimmerVisionConfig;

typedef struct GlimmerDFlashConfig {
  int32_t enabled;                                     /* 1 if assistant loaded */
  int32_t num_hidden_layers;                           /* 5 */
  int32_t hidden_size;                                 /* 6656 */
  int32_t intermediate_size;                           /* 19968 */
  int32_t num_attention_heads;                         /* 32 */
  int32_t num_key_value_heads;                         /* 8 */
  int32_t head_dim;                                    /* 128 */
  int32_t sliding_window;                              /* 2048 */
  int32_t block_size;                                  /* 16 (anchor + 15 drafts) */
  int32_t mask_token_id;                               /* 201818 */
  int32_t n_taps;                                      /* 5 */
  int32_t target_layer_ids[GLIMMER_MAX_DFLASH_TAPS];   /* {1, 13, 25, 37, 49} */
  int32_t conv_kernel_size;                            /* 2 */
  int32_t conv_group_size;                             /* 16 */
  int32_t selector_rank;                               /* 256 */
  int32_t selector_top_k;                              /* 16 */
  int32_t is_causal;                                   /* 0 (non-causal within draft block) */
  float   rms_norm_eps;                                /* 1e-5f */
  float   rope_theta;                                  /* 500000.0f */
} GlimmerDFlashConfig;

typedef struct GlimmerConfig {
  /* Core text decoder dimensions */
  int32_t hidden_size;                                 /* 6656 */
  int32_t num_hidden_layers;                           /* 52 */
  int32_t intermediate_size;                           /* 19968 */
  int32_t num_attention_heads;                         /* 32 */
  int32_t num_key_value_heads;                         /* 2 */
  int32_t head_dim;                                    /* 128 */
  int32_t vocab_size;                                  /* 202048 */
  int32_t sliding_window;                              /* 2048 */
  int32_t max_position_embeddings;                     /* 1048576 */
  int32_t tie_word_embeddings;                         /* 0 */

  /* Per-layer hybrid attention + NoPE schedule */
  int32_t layer_types[GLIMMER_MAX_TEXT_LAYERS];        /* 0=sliding, 1=full */
  float   layer_rope_theta[GLIMMER_MAX_TEXT_LAYERS];   /* 500000.0f local / 0.0f global NoPE */

  /* Attention / norm / logit scaling constants */
  float   rope_theta;                                  /* 500000.0f */
  float   qk_scale_factor;                             /* 3.87f */
  float   attn_scale;                                  /* 3.87f / sqrtf(128.0f) */
  float   rms_norm_eps;                                /* 1e-5f */
  float   post_norm_eps;                               /* 1e-8f */
  double  output_multiplier;                           /* 0.19611613513818404 */
  float   final_logit_softcapping;                     /* 20.0f */

  /* Special tokens */
  int32_t bos_token_id;                                /* 200000 */
  int32_t n_eos_tokens;                                /* 2 */
  int32_t eos_token_ids[GLIMMER_MAX_EOS_TOKENS];       /* {200001, 200008} */
  int32_t pad_token_id;                                /* 200018 */
  int32_t image_token_id;                              /* 200092 */
  int32_t video_token_id;                              /* 200091 */

  /* Quantization summary flags */
  int32_t mlp_is_w4a4_nvfp4;                           /* 1 (static input_scale present) */
  int32_t attn_is_w4a16_nvfp4;                         /* 1 */
  int32_t has_vision_tower;                            /* 1 */

  /* Sub-configs */
  GlimmerVisionConfig vision;
  GlimmerDFlashConfig dflash;
} GlimmerConfig;

/* ============================================================================
 * Canonical Default Initializer (exact Muse-Glimmer-1.5-30B-NVFP4 defaults)
 * ============================================================================ */

static inline GlimmerConfig glimmer_config_default(void) {
  GlimmerConfig c;
  memset(&c, 0, sizeof(c));

  c.hidden_size             = GLIMMER_HIDDEN_SIZE;
  c.num_hidden_layers       = GLIMMER_NUM_LAYERS;
  c.intermediate_size       = GLIMMER_INTERMEDIATE_SIZE;
  c.num_attention_heads     = GLIMMER_NUM_HEADS;
  c.num_key_value_heads     = GLIMMER_NUM_KV_HEADS;
  c.head_dim                = GLIMMER_HEAD_DIM;
  c.vocab_size              = GLIMMER_VOCAB_SIZE;
  c.sliding_window          = GLIMMER_SLIDING_WINDOW;
  c.max_position_embeddings = GLIMMER_MAX_POS_EMBED;
  c.tie_word_embeddings     = 0;

  for (int32_t i = 0; i < GLIMMER_NUM_LAYERS; ++i) {
    const int32_t is_global = ((i % 4) == 3) ? 1 : 0;
    c.layer_types[i]      = is_global ? GLIMMER_LAYER_FULL : GLIMMER_LAYER_SLIDING;
    c.layer_rope_theta[i] = is_global ? GLIMMER_ROPE_THETA_GLOBAL : GLIMMER_ROPE_THETA_LOCAL;
  }

  c.rope_theta              = GLIMMER_ROPE_THETA_LOCAL;
  c.qk_scale_factor         = GLIMMER_QK_SCALE_FACTOR;
  c.attn_scale              = GLIMMER_QK_SCALE_FACTOR / sqrtf((float)GLIMMER_HEAD_DIM);
  c.rms_norm_eps            = GLIMMER_RMS_NORM_EPS;
  c.post_norm_eps           = GLIMMER_POST_NORM_EPS;
  c.output_multiplier       = GLIMMER_OUTPUT_MULTIPLIER;
  c.final_logit_softcapping = GLIMMER_LOGIT_SOFTCAP;

  c.bos_token_id            = GLIMMER_TOK_BOS;
  c.n_eos_tokens            = 2;
  c.eos_token_ids[0]        = GLIMMER_TOK_EOS_TEXT;
  c.eos_token_ids[1]        = GLIMMER_TOK_EOS_EOT;
  c.pad_token_id            = GLIMMER_TOK_PAD;
  c.image_token_id          = GLIMMER_TOK_IMAGE_PATCH;
  c.video_token_id          = GLIMMER_TOK_VIDEO;

  c.mlp_is_w4a4_nvfp4       = 1;
  c.attn_is_w4a16_nvfp4     = 1;
  c.has_vision_tower        = 1;

  /* Vision (50L ViT-G/14) */
  c.vision.num_hidden_layers       = GLIMMER_VIT_NUM_LAYERS;
  c.vision.hidden_size             = GLIMMER_VIT_HIDDEN_SIZE;
  c.vision.intermediate_size       = GLIMMER_VIT_INTER_SIZE;
  c.vision.num_attention_heads     = GLIMMER_VIT_NUM_HEADS;
  c.vision.head_dim                = GLIMMER_VIT_HEAD_DIM;
  c.vision.patch_size              = GLIMMER_VIT_PATCH_SIZE;
  c.vision.patch_temporal          = GLIMMER_VIT_PATCH_TEMPORAL;
  c.vision.merge_size              = GLIMMER_VIT_MERGE_SIZE;
  c.vision.pos_emb_height          = GLIMMER_VIT_POS_EMB_H;
  c.vision.pos_emb_width           = GLIMMER_VIT_POS_EMB_W;
  c.vision.max_position_embeddings = GLIMMER_VIT_MAX_POS_EMBED;
  c.vision.use_ij_pos_encoding     = 1;
  c.vision.video_compression_ratio = GLIMMER_VIT_VIDEO_COMP_RATIO;
  c.vision.out_hidden_size         = GLIMMER_VIT_OUT_HIDDEN_SIZE;
  c.vision.projector_hidden_size   = GLIMMER_VIT_PROJ_HIDDEN_SIZE;
  c.vision.layer_norm_eps          = GLIMMER_VIT_LN_EPS;
  c.vision.rope_theta              = GLIMMER_VIT_ROPE_THETA;
  for (int32_t i = 0; i < GLIMMER_VIT_NUM_LAYERS; ++i) {
    const int32_t is_full = (((i + 1) % 4 == 0) || (i == GLIMMER_VIT_NUM_LAYERS - 1)) ? 1 : 0;
    c.vision.layer_types[i] = is_full ? GLIMMER_LAYER_FULL : GLIMMER_LAYER_SLIDING;
  }

  /* DFlash-2 Assistant */
  c.dflash.enabled              = 0;
  c.dflash.num_hidden_layers    = GLIMMER_DFLASH_NUM_LAYERS;
  c.dflash.hidden_size          = GLIMMER_DFLASH_HIDDEN_SIZE;
  c.dflash.intermediate_size    = GLIMMER_DFLASH_INTER_SIZE;
  c.dflash.num_attention_heads  = GLIMMER_DFLASH_NUM_HEADS;
  c.dflash.num_key_value_heads  = GLIMMER_DFLASH_NUM_KV_HEADS;
  c.dflash.head_dim             = GLIMMER_DFLASH_HEAD_DIM;
  c.dflash.sliding_window       = GLIMMER_DFLASH_SLIDING_WINDOW;
  c.dflash.block_size           = GLIMMER_DFLASH_BLOCK_SIZE;
  c.dflash.mask_token_id        = GLIMMER_TOK_DFLASH_MASK;
  c.dflash.n_taps               = GLIMMER_DFLASH_N_TAPS;
  c.dflash.target_layer_ids[0]  = 1;
  c.dflash.target_layer_ids[1]  = 13;
  c.dflash.target_layer_ids[2]  = 25;
  c.dflash.target_layer_ids[3]  = 37;
  c.dflash.target_layer_ids[4]  = 49;
  c.dflash.conv_kernel_size     = GLIMMER_DFLASH_CONV_KERNEL;
  c.dflash.conv_group_size      = GLIMMER_DFLASH_CONV_GROUP;
  c.dflash.selector_rank        = GLIMMER_DFLASH_SELECTOR_RANK;
  c.dflash.selector_top_k       = GLIMMER_DFLASH_SELECTOR_TOPK;
  c.dflash.is_causal            = 0;
  c.dflash.rms_norm_eps         = GLIMMER_RMS_NORM_EPS;
  c.dflash.rope_theta           = GLIMMER_DFLASH_ROPE_THETA;

  return c;
}

static inline int32_t glimmer_is_eos_token(const GlimmerConfig* c, int32_t tok) {
  if (!c) return (tok == GLIMMER_TOK_EOS_TEXT || tok == GLIMMER_TOK_EOS_EOT) ? 1 : 0;
  for (int32_t i = 0; i < c->n_eos_tokens && i < GLIMMER_MAX_EOS_TOKENS; ++i) {
    if (c->eos_token_ids[i] == tok) return 1;
  }
  return 0;
}

static inline int32_t glimmer_is_global_layer(const GlimmerConfig* c, int32_t layer_idx) {
  if (!c || layer_idx < 0 || layer_idx >= c->num_hidden_layers) return 0;
  return (c->layer_types[layer_idx] == GLIMMER_LAYER_FULL) ? 1 : 0;
}

static inline int32_t glimmer_layer_uses_rope(const GlimmerConfig* c, int32_t layer_idx) {
  if (!c || layer_idx < 0 || layer_idx >= c->num_hidden_layers) return 0;
  return (c->layer_rope_theta[layer_idx] > 0.0f) ? 1 : 0;
}

/* ============================================================================
 * Zero-Dependency C JSON Parser for `config.json` (+ optional assistant config)
 * ============================================================================ */

static inline const char* glimmer_json_skip_ws(const char* p, const char* end) {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  return p;
}

static inline const char* glimmer_json_skip_val(const char* p, const char* end) {
  p = glimmer_json_skip_ws(p, end);
  if (p >= end) return end;
  if (*p == '"') {
    ++p;
    while (p < end) {
      if (*p == '\\' && p + 1 < end) { p += 2; continue; }
      if (*p == '"') return p + 1;
      ++p;
    }
    return end;
  }
  if (*p == '{' || *p == '[') {
    char open = *p, close = (open == '{') ? '}' : ']';
    int depth = 1;
    ++p;
    while (p < end && depth > 0) {
      if (*p == '"') { p = glimmer_json_skip_val(p, end); continue; }
      if (*p == open) ++depth;
      else if (*p == close) --depth;
      ++p;
    }
    return p;
  }
  while (p < end && *p != ',' && *p != '}' && *p != ']' &&
         *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
    ++p;
  }
  return p;
}

/* Find direct top-level key `key` inside a JSON object slice [obj_beg, obj_end).
 * Returns pointer to value start (after ':'), or NULL if not found. */
static inline const char* glimmer_json_find_key(
    const char* obj_beg, const char* obj_end, const char* key, const char** out_val_end) {
  const size_t klen = strlen(key);
  const char* p = glimmer_json_skip_ws(obj_beg, obj_end);
  if (p >= obj_end || *p != '{') return NULL;
  ++p;
  while (p < obj_end) {
    p = glimmer_json_skip_ws(p, obj_end);
    if (p >= obj_end || *p == '}') return NULL;
    if (*p != '"') return NULL;
    const char* kstart = ++p;
    while (p < obj_end && *p != '"') {
      if (*p == '\\' && p + 1 < obj_end) p += 2;
      else ++p;
    }
    const size_t cur_len = (size_t)(p - kstart);
    if (p >= obj_end) return NULL;
    ++p; /* skip closing '"' */
    p = glimmer_json_skip_ws(p, obj_end);
    if (p >= obj_end || *p != ':') return NULL;
    ++p;
    p = glimmer_json_skip_ws(p, obj_end);
    const char* vend = glimmer_json_skip_val(p, obj_end);
    if (cur_len == klen && memcmp(kstart, key, klen) == 0) {
      if (out_val_end) *out_val_end = vend;
      return p;
    }
    p = glimmer_json_skip_ws(vend, obj_end);
    if (p < obj_end && *p == ',') ++p;
  }
  return NULL;
}

static inline int32_t glimmer_json_get_i32(
    const char* ob, const char* oe, const char* key, int32_t def_val) {
  const char* ve = NULL;
  const char* vs = glimmer_json_find_key(ob, oe, key, &ve);
  if (!vs || vs >= ve || *vs == 'n') return def_val;
  if (*vs == 't') return 1;
  if (*vs == 'f') return 0;
  char* endp = NULL;
  long v = strtol(vs, &endp, 10);
  return (endp && endp > vs) ? (int32_t)v : def_val;
}

static inline double glimmer_json_get_f64(
    const char* ob, const char* oe, const char* key, double def_val) {
  const char* ve = NULL;
  const char* vs = glimmer_json_find_key(ob, oe, key, &ve);
  if (!vs || vs >= ve || *vs == 'n') return def_val;
  char* endp = NULL;
  double v = strtod(vs, &endp);
  return (endp && endp > vs) ? v : def_val;
}

static inline int32_t glimmer_json_get_i32_array(
    const char* ob, const char* oe, const char* key, int32_t* out, int32_t max_n) {
  const char* ve = NULL;
  const char* vs = glimmer_json_find_key(ob, oe, key, &ve);
  if (!vs || vs >= ve) return 0;
  if (*vs != '[') {
    if (*vs == 'n') return 0;
    char* endp = NULL;
    long v = strtol(vs, &endp, 10);
    if (endp && endp > vs && max_n > 0) { out[0] = (int32_t)v; return 1; }
    return 0;
  }
  const char* p = vs + 1;
  int32_t n = 0;
  while (p < ve && n < max_n) {
    p = glimmer_json_skip_ws(p, ve);
    if (p >= ve || *p == ']') break;
    char* endp = NULL;
    long v = strtol(p, &endp, 10);
    if (!endp || endp == p) break;
    out[n++] = (int32_t)v;
    p = glimmer_json_skip_ws(endp, ve);
    if (p < ve && *p == ',') ++p;
  }
  return n;
}

static inline int32_t glimmer_json_get_f32_array(
    const char* ob, const char* oe, const char* key, float* out, int32_t max_n) {
  const char* ve = NULL;
  const char* vs = glimmer_json_find_key(ob, oe, key, &ve);
  if (!vs || vs >= ve || *vs != '[') return 0;
  const char* p = vs + 1;
  int32_t n = 0;
  while (p < ve && n < max_n) {
    p = glimmer_json_skip_ws(p, ve);
    if (p >= ve || *p == ']') break;
    char* endp = NULL;
    double v = strtod(p, &endp);
    if (!endp || endp == p) break;
    out[n++] = (float)v;
    p = glimmer_json_skip_ws(endp, ve);
    if (p < ve && *p == ',') ++p;
  }
  return n;
}

static inline int32_t glimmer_json_get_layer_types(
    const char* ob, const char* oe, const char* key, int32_t* out, int32_t max_n) {
  const char* ve = NULL;
  const char* vs = glimmer_json_find_key(ob, oe, key, &ve);
  if (!vs || vs >= ve || *vs != '[') return 0;
  const char* p = vs + 1;
  int32_t n = 0;
  while (p < ve && n < max_n) {
    p = glimmer_json_skip_ws(p, ve);
    if (p >= ve || *p == ']') break;
    if (*p != '"') break;
    const char* s = ++p;
    while (p < ve && *p != '"') ++p;
    const size_t slen = (size_t)(p - s);
    out[n++] = (slen == 14 && memcmp(s, "full_attention", 14) == 0)
                   ? GLIMMER_LAYER_FULL
                   : GLIMMER_LAYER_SLIDING;
    if (p < ve && *p == '"') ++p;
    p = glimmer_json_skip_ws(p, ve);
    if (p < ve && *p == ',') ++p;
  }
  return n;
}

static inline char* glimmer_read_entire_file(const char* path, size_t* out_len) {
  if (out_len) *out_len = 0;
  FILE* fp = fopen(path, "rb");
  if (!fp) return NULL;
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
  long sz = ftell(fp);
  if (sz <= 0) { fclose(fp); return NULL; }
  rewind(fp);
  char* buf = (char*)malloc((size_t)sz + 1);
  if (!buf) { fclose(fp); return NULL; }
  size_t got = fread(buf, 1, (size_t)sz, fp);
  fclose(fp);
  if (got != (size_t)sz) { free(buf); return NULL; }
  buf[sz] = '\0';
  if (out_len) *out_len = (size_t)sz;
  return buf;
}

/* Parse `<model_dir>/config.json` (and optional `<model_dir>/generation_config.json` +
 * `<dflash_dir_or_null>/config.json`) into `*out_cfg`. Returns 0 on success, <0 on error. */
static inline int32_t glimmer_config_load_dir(
    const char* model_dir,
    const char* dflash_dir_or_null,
    GlimmerConfig* out_cfg) {
  if (!model_dir || !out_cfg) return -1;
  *out_cfg = glimmer_config_default();

  char path[1024];
  snprintf(path, sizeof(path), "%s/config.json", model_dir);
  size_t len = 0;
  char* text = glimmer_read_entire_file(path, &len);
  if (!text) return -2;

  const char* beg = text;
  const char* end = text + len;

  /* Top-level multimodal fields */
  out_cfg->image_token_id               = glimmer_json_get_i32(beg, end, "image_token_id", out_cfg->image_token_id);
  out_cfg->video_token_id               = glimmer_json_get_i32(beg, end, "video_token_id", out_cfg->video_token_id);
  out_cfg->vision.out_hidden_size       = glimmer_json_get_i32(beg, end, "out_hidden_size", out_cfg->vision.out_hidden_size);
  out_cfg->vision.projector_hidden_size = glimmer_json_get_i32(beg, end, "projector_hidden_size", out_cfg->vision.projector_hidden_size);

  /* text_config (or top-level if text-only export) */
  const char* t_end = NULL;
  const char* t_beg = glimmer_json_find_key(beg, end, "text_config", &t_end);
  if (!t_beg) { t_beg = beg; t_end = end; }

  out_cfg->hidden_size             = glimmer_json_get_i32(t_beg, t_end, "hidden_size", out_cfg->hidden_size);
  out_cfg->num_hidden_layers       = glimmer_json_get_i32(t_beg, t_end, "num_hidden_layers", out_cfg->num_hidden_layers);
  out_cfg->intermediate_size       = glimmer_json_get_i32(t_beg, t_end, "intermediate_size", out_cfg->intermediate_size);
  out_cfg->num_attention_heads     = glimmer_json_get_i32(t_beg, t_end, "num_attention_heads", out_cfg->num_attention_heads);
  out_cfg->num_key_value_heads     = glimmer_json_get_i32(t_beg, t_end, "num_key_value_heads", out_cfg->num_key_value_heads);
  out_cfg->head_dim                = glimmer_json_get_i32(t_beg, t_end, "head_dim", out_cfg->head_dim);
  out_cfg->vocab_size              = glimmer_json_get_i32(t_beg, t_end, "vocab_size", out_cfg->vocab_size);
  out_cfg->sliding_window          = glimmer_json_get_i32(t_beg, t_end, "sliding_window", out_cfg->sliding_window);
  out_cfg->max_position_embeddings = glimmer_json_get_i32(t_beg, t_end, "max_position_embeddings", out_cfg->max_position_embeddings);
  out_cfg->tie_word_embeddings     = glimmer_json_get_i32(t_beg, t_end, "tie_word_embeddings", out_cfg->tie_word_embeddings);
  out_cfg->qk_scale_factor         = (float)glimmer_json_get_f64(t_beg, t_end, "qk_scale_factor", (double)out_cfg->qk_scale_factor);
  out_cfg->rms_norm_eps            = (float)glimmer_json_get_f64(t_beg, t_end, "rms_norm_eps", (double)out_cfg->rms_norm_eps);
  out_cfg->post_norm_eps           = (float)glimmer_json_get_f64(t_beg, t_end, "post_norm_eps", (double)out_cfg->post_norm_eps);
  out_cfg->output_multiplier       = glimmer_json_get_f64(t_beg, t_end, "output_multiplier", out_cfg->output_multiplier);
  out_cfg->final_logit_softcapping = (float)glimmer_json_get_f64(t_beg, t_end, "final_logit_softcapping", (double)out_cfg->final_logit_softcapping);
  out_cfg->bos_token_id            = glimmer_json_get_i32(t_beg, t_end, "bos_token_id", out_cfg->bos_token_id);
  out_cfg->pad_token_id            = glimmer_json_get_i32(t_beg, t_end, "pad_token_id", out_cfg->pad_token_id);

  {
    int32_t eos_tmp[GLIMMER_MAX_EOS_TOKENS];
    int32_t n_eos = glimmer_json_get_i32_array(t_beg, t_end, "eos_token_id", eos_tmp, GLIMMER_MAX_EOS_TOKENS);
    if (n_eos > 0) {
      out_cfg->n_eos_tokens = n_eos;
      for (int32_t i = 0; i < n_eos; ++i) out_cfg->eos_token_ids[i] = eos_tmp[i];
    }
  }

  const char* rp_end = NULL;
  const char* rp_beg = glimmer_json_find_key(t_beg, t_end, "rope_parameters", &rp_end);
  if (rp_beg) {
    out_cfg->rope_theta = (float)glimmer_json_get_f64(rp_beg, rp_end, "rope_theta", (double)out_cfg->rope_theta);
  }
  if (out_cfg->head_dim <= 0) {
    free(text);
    return -4;
  }
  out_cfg->attn_scale = out_cfg->qk_scale_factor / sqrtf((float)out_cfg->head_dim);

  glimmer_json_get_layer_types(t_beg, t_end, "layer_types", out_cfg->layer_types, GLIMMER_MAX_TEXT_LAYERS);
  glimmer_json_get_f32_array(t_beg, t_end, "layer_rope_theta", out_cfg->layer_rope_theta, GLIMMER_MAX_TEXT_LAYERS);

  /* vision_config */
  const char* v_end = NULL;
  const char* v_beg = glimmer_json_find_key(beg, end, "vision_config", &v_end);
  if (v_beg) {
    out_cfg->has_vision_tower               = 1;
    out_cfg->vision.num_hidden_layers       = glimmer_json_get_i32(v_beg, v_end, "num_hidden_layers", out_cfg->vision.num_hidden_layers);
    out_cfg->vision.hidden_size             = glimmer_json_get_i32(v_beg, v_end, "hidden_size", out_cfg->vision.hidden_size);
    out_cfg->vision.intermediate_size       = glimmer_json_get_i32(v_beg, v_end, "intermediate_size", out_cfg->vision.intermediate_size);
    out_cfg->vision.num_attention_heads     = glimmer_json_get_i32(v_beg, v_end, "num_attention_heads", out_cfg->vision.num_attention_heads);
    if (out_cfg->vision.num_attention_heads > 0) {
      out_cfg->vision.head_dim = out_cfg->vision.hidden_size / out_cfg->vision.num_attention_heads;
    }
    out_cfg->vision.patch_size              = glimmer_json_get_i32(v_beg, v_end, "patch_size", out_cfg->vision.patch_size);
    out_cfg->vision.patch_temporal          = glimmer_json_get_i32(v_beg, v_end, "patch_temporal", out_cfg->vision.patch_temporal);
    out_cfg->vision.merge_size              = glimmer_json_get_i32(v_beg, v_end, "merge_size", out_cfg->vision.merge_size);
    out_cfg->vision.pos_emb_height          = glimmer_json_get_i32(v_beg, v_end, "pos_emb_height", out_cfg->vision.pos_emb_height);
    out_cfg->vision.pos_emb_width           = glimmer_json_get_i32(v_beg, v_end, "pos_emb_width", out_cfg->vision.pos_emb_width);
    out_cfg->vision.max_position_embeddings = glimmer_json_get_i32(v_beg, v_end, "max_position_embeddings", out_cfg->vision.max_position_embeddings);
    out_cfg->vision.use_ij_pos_encoding     = glimmer_json_get_i32(v_beg, v_end, "use_ij_pos_encoding", out_cfg->vision.use_ij_pos_encoding);
    out_cfg->vision.video_compression_ratio = glimmer_json_get_i32(v_beg, v_end, "video_compression_ratio", out_cfg->vision.video_compression_ratio);
    out_cfg->vision.layer_norm_eps          = (float)glimmer_json_get_f64(v_beg, v_end, "layer_norm_eps", (double)out_cfg->vision.layer_norm_eps);
    const char* vrp_end = NULL;
    const char* vrp_beg = glimmer_json_find_key(v_beg, v_end, "rope_parameters", &vrp_end);
    if (vrp_beg) {
      out_cfg->vision.rope_theta = (float)glimmer_json_get_f64(vrp_beg, vrp_end, "rope_theta", (double)out_cfg->vision.rope_theta);
    }
    glimmer_json_get_layer_types(v_beg, v_end, "layer_types", out_cfg->vision.layer_types, GLIMMER_MAX_VISION_LAYERS);
  } else {
    out_cfg->has_vision_tower = 0;
  }

  free(text);

  /* Merge multi-EOS list from generation_config.json if present (includes both 200001 and 200008!) */
  snprintf(path, sizeof(path), "%s/generation_config.json", model_dir);
  size_t glen = 0;
  char* gtext = glimmer_read_entire_file(path, &glen);
  if (gtext) {
    int32_t eos_tmp[GLIMMER_MAX_EOS_TOKENS];
    int32_t n_eos = glimmer_json_get_i32_array(gtext, gtext + glen, "eos_token_id", eos_tmp, GLIMMER_MAX_EOS_TOKENS);
    if (n_eos > 0) {
      out_cfg->n_eos_tokens = n_eos;
      for (int32_t i = 0; i < n_eos; ++i) out_cfg->eos_token_ids[i] = eos_tmp[i];
    }
    free(gtext);
  }

  /* Optional DFlash-2 assistant config */
  if (dflash_dir_or_null && dflash_dir_or_null[0] != '\0') {
    snprintf(path, sizeof(path), "%s/config.json", dflash_dir_or_null);
    size_t dlen = 0;
    char* dtext = glimmer_read_entire_file(path, &dlen);
    if (!dtext) return -3;
    const char* db = dtext;
    const char* de = dtext + dlen;
    out_cfg->dflash.enabled             = 1;
    out_cfg->dflash.num_hidden_layers   = glimmer_json_get_i32(db, de, "num_hidden_layers", out_cfg->dflash.num_hidden_layers);
    out_cfg->dflash.hidden_size         = glimmer_json_get_i32(db, de, "hidden_size", out_cfg->dflash.hidden_size);
    out_cfg->dflash.intermediate_size   = glimmer_json_get_i32(db, de, "intermediate_size", out_cfg->dflash.intermediate_size);
    out_cfg->dflash.num_attention_heads = glimmer_json_get_i32(db, de, "num_attention_heads", out_cfg->dflash.num_attention_heads);
    out_cfg->dflash.num_key_value_heads = glimmer_json_get_i32(db, de, "num_key_value_heads", out_cfg->dflash.num_key_value_heads);
    out_cfg->dflash.head_dim            = glimmer_json_get_i32(db, de, "head_dim", out_cfg->dflash.head_dim);
    out_cfg->dflash.sliding_window      = glimmer_json_get_i32(db, de, "sliding_window", out_cfg->dflash.sliding_window);
    out_cfg->dflash.is_causal           = glimmer_json_get_i32(db, de, "is_causal", out_cfg->dflash.is_causal);
    out_cfg->dflash.rms_norm_eps        = (float)glimmer_json_get_f64(db, de, "rms_norm_eps", (double)out_cfg->dflash.rms_norm_eps);
    const char* drp_end = NULL;
    const char* drp_beg = glimmer_json_find_key(db, de, "rope_parameters", &drp_end);
    if (drp_beg) {
      out_cfg->dflash.rope_theta = (float)glimmer_json_get_f64(drp_beg, drp_end, "rope_theta", (double)out_cfg->dflash.rope_theta);
    }
    const char* dc_end = NULL;
    const char* dc_beg = glimmer_json_find_key(db, de, "dflash_config", &dc_end);
    if (dc_beg) {
      out_cfg->dflash.block_size       = glimmer_json_get_i32(dc_beg, dc_end, "block_size", out_cfg->dflash.block_size);
      out_cfg->dflash.mask_token_id    = glimmer_json_get_i32(dc_beg, dc_end, "mask_token_id", out_cfg->dflash.mask_token_id);
      out_cfg->dflash.conv_kernel_size = glimmer_json_get_i32(dc_beg, dc_end, "conv_kernel_size", out_cfg->dflash.conv_kernel_size);
      out_cfg->dflash.conv_group_size  = glimmer_json_get_i32(dc_beg, dc_end, "conv_group_size", out_cfg->dflash.conv_group_size);
      out_cfg->dflash.selector_rank    = glimmer_json_get_i32(dc_beg, dc_end, "selector_rank", out_cfg->dflash.selector_rank);
      out_cfg->dflash.selector_top_k   = glimmer_json_get_i32(dc_beg, dc_end, "selector_top_k", out_cfg->dflash.selector_top_k);
      int32_t nt = glimmer_json_get_i32_array(
          dc_beg, dc_end, "target_layer_ids", out_cfg->dflash.target_layer_ids, GLIMMER_MAX_DFLASH_TAPS);
      if (nt > 0) out_cfg->dflash.n_taps = nt;
    }
    free(dtext);
  }

  return 0;
}

/* ============================================================================
 * Runtime Configuration Parsed Once From Environment via strata_env.h
 * ============================================================================ */

typedef struct GlimmerRuntimeConfig {
  int32_t kv_codec_mode;             /* 0=off, 1=cpu, 2=gpu */
  int32_t kv_codec_green_ctx;        /* 0 or 1 */
  int32_t kv_codec_sms;              /* clamped [1, 256], default 8 */
  int32_t grammar_timeout_ms;        /* clamped [10, 30000], default 500 */
  int32_t grammar_max_compact_rows;  /* clamped [16, 512], default 128 */
  int32_t hyperlmhead_zero_mat;      /* STRATA_HYPERLMHEAD_ZERO_MAT (default 0, 0.000000 KL) */
  int32_t hyperlmhead_tierb;         /* STRATA_HYPERLMHEAD_TIERB (default 0, :8086 only) */
  int32_t hyperprefill_multiq32;     /* GLIMMER_HYPERPREFILL_MULTIQ32 (default 0, 0.000000 KL) */
  int32_t hyperprefill_qsa4m;        /* GLIMMER_HYPERPREFILL_QSA4M (default 0, :8086 only) */
} GlimmerRuntimeConfig;

static inline GlimmerRuntimeConfig glimmer_runtime_config_default(void) {
  GlimmerRuntimeConfig rc;
  rc.kv_codec_mode            = 0;
  rc.kv_codec_green_ctx       = 0;
  rc.kv_codec_sms             = 8;
  rc.grammar_timeout_ms       = 500;
  rc.grammar_max_compact_rows = 128;
  rc.hyperlmhead_zero_mat     = 0;
  rc.hyperlmhead_tierb        = 0;
  rc.hyperprefill_multiq32    = 0;
  rc.hyperprefill_qsa4m       = 0;
  return rc;
}

static inline GlimmerRuntimeConfig glimmer_runtime_config_from_env(void) {
  GlimmerRuntimeConfig rc = glimmer_runtime_config_default();
  const char* mode_raw = strata_env_str("NEUTR_KV_CODEC", "off");
  const char* mode_span = NULL;
  size_t mode_len = 0u;
  if (strata_env_trim_span_(mode_raw, &mode_span, &mode_len)) {
    if (strata_env_ieq_span_(mode_span, mode_len, "gpu") ||
        strata_env_ieq_span_(mode_span, mode_len, "2")) {
      rc.kv_codec_mode = 2;
    } else if (strata_env_ieq_span_(mode_span, mode_len, "cpu") ||
               strata_env_ieq_span_(mode_span, mode_len, "1")) {
      rc.kv_codec_mode = 1;
    } else {
      rc.kv_codec_mode = 0;
    }
  }
  rc.kv_codec_green_ctx       = strata_env_bool("NEUTR_KV_CODEC_GREEN_CTX", false) ? 1 : 0;
  rc.kv_codec_sms             = strata_env_int("NEUTR_KV_CODEC_SMS", 8, 1, 256);
  rc.grammar_timeout_ms       = strata_env_int("NEUTR_GRAMMAR_TIMEOUT_MS", 500, 10, 30000);
  rc.grammar_max_compact_rows = strata_env_int("NEUTR_GRAMMAR_MAX_COMPACT_ROWS", 128, 16, 512);
  rc.hyperlmhead_zero_mat     = strata_env_bool("STRATA_HYPERLMHEAD_ZERO_MAT", false) ? 1 : 0;
  rc.hyperlmhead_tierb        = strata_env_bool("STRATA_HYPERLMHEAD_TIERB", false) ? 1 : 0;
  rc.hyperprefill_multiq32    = strata_env_bool("GLIMMER_HYPERPREFILL_MULTIQ32", false) ? 1 : 0;
  rc.hyperprefill_qsa4m       = strata_env_bool("GLIMMER_HYPERPREFILL_QSA4M", false) ? 1 : 0;
  return rc;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* STRATA_GLIMMER_CONFIG_H */
