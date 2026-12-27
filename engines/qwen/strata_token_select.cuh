// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_token_select.cuh — Shared Token-Selection & Logit-Masking Seam (Wave 0)
// =============================================================================
// Single source of truth for ThinkGuard, EOS guard, control-token masking,
// ban_in_think (e.g. masking <tool_call> while inside <think>), and per-row
// XML/JSON grammar vocab bitmask enforcement across BOTH target verification
// (`k_spec_verify_logits_batch`) and speculative drafters (MTP / DFlash2).
//
// Precedence contract:
//   1. Soft `think_close_bias` (bit 2) is ALWAYS applied BEFORE hard masks.
//   2. Hard masks (bits 0, 1, 3, 4, 5) set masked logits to `-1e30f` and
//      strictly override any soft bias.
// =============================================================================
#pragma once

#include <stdint.h>
#include "strata_gpu_compat.cuh"

namespace strata {

// Bit flags packed into `SlotSpecParams::think_mask_flags`:
static constexpr int32_t kMaskBitThinkClose    = 1 << 0;  // mask </think> (248069)
static constexpr int32_t kMaskBitEos           = 1 << 1;  // mask EOS (248044, 248046)
static constexpr int32_t kMaskBitCloseBias     = 1 << 2;  // add think_close_bias to </think> (248069)
static constexpr int32_t kMaskBitControlToks   = 1 << 3;  // mask <|im_start|> (248045) and >= 248077
static constexpr int32_t kMaskBitBanInThink    = 1 << 4;  // mask `ban_tok_id` (e.g. <tool_call>=248058)
static constexpr int32_t kMaskBitGrammarBitmap = 1 << 5;  // enforce packed uint32_t vocab bitmask row
static constexpr int32_t kMaskBitAsyncGrammar  = 1 << 6;  // async MappedHost grammar mailbox (applied in-place)

// Qwen4 / Qwen3.8 special token IDs used by masking fast-paths
static constexpr int32_t kTokEosEndOfText  = 248044;
static constexpr int32_t kTokImStart       = 248045;
static constexpr int32_t kTokImEnd         = 248046;
static constexpr int32_t kTokVisionStart   = 248053;
static constexpr int32_t kTokVisionEnd     = 248054;
static constexpr int32_t kTokImagePad      = 248056;
static constexpr int32_t kTokVideoPad      = 248057;
static constexpr int32_t kTokToolCallOpen  = 248058;
static constexpr int32_t kTokToolCallClose = 248059;
static constexpr int32_t kTokThinkOpen     = 248068;
static constexpr int32_t kTokThinkClose    = 248069;

#ifdef STRATA_GPU

__device__ __forceinline__ float st_apply_logit_mask(
    int32_t tok_id, float lv, int32_t flags, float close_bias,
    int32_t ban_tok_id = -1,
    const uint32_t* row_bitmap = nullptr,
    int32_t vocab_size = 0) {
  if (flags != 0) {
    // 1. Soft close bias BEFORE hard masks so hard masks always win cleanly.
    if ((flags & kMaskBitCloseBias) && tok_id == kTokThinkClose) {
      lv += close_bias;
    }
    // 2. Hard ThinkGuard / EOS / control masks
    if ((flags & kMaskBitThinkClose) && tok_id == kTokThinkClose) return -1e30f;
    if ((flags & kMaskBitEos) && (tok_id == kTokEosEndOfText || tok_id == kTokImEnd)) return -1e30f;
    if ((flags & kMaskBitControlToks) && (tok_id == kTokImStart || tok_id >= 248077)) return -1e30f;
    // 3. Stateless ban_in_think mask (e.g. <tool_call> banned while in_thinking == true)
    if ((flags & kMaskBitBanInThink) && ban_tok_id >= 0 && tok_id == ban_tok_id) return -1e30f;
    // 4. Grammar-constrained packed uint32_t vocab bitmask (bit=1 => allowed, bit=0 => masked)
    if ((flags & kMaskBitGrammarBitmap) && row_bitmap != nullptr && tok_id >= 0 &&
        (vocab_size <= 0 || tok_id < vocab_size)) {
      const uint32_t w = __ldg(row_bitmap + (tok_id >> 5));
      if (((w >> (tok_id & 31)) & 1u) == 0u) return -1e30f;
    }
  }
  return lv;
}

#endif  // STRATA_GPU

}  // namespace strata
