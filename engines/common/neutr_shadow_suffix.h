// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_shadow_suffix.h — Lossless Shadow Suffix Automaton, Polynomial Numeric
//                         Drafter, Adaptive W=16/32/64 Escalation Policy, and
//                         Exact Exponential-Race (T > 0) Speculative Sampler
//
// Strictly 0.000000 KL Lossless (:8085-safe), 0 B GPU VRAM, C++20 Header-Only.
//
// Motivation:
//   1. Agentic tool calls and unified diffs frequently copy prompt code/data
//      through JSON string escaping (`\"`, `\n`) or line-number stripping, which
//      shifts BPE token boundaries and breaks raw token-ID suffix matching.
//      Lazy shadow views remain 100% dormant (zero decode/encode calls) on
//      plain prose and build a compact shadow Suffix Automaton only after a
//      structural cue appears in the reply.
//   2. Repeating structured outputs (numbered rows, JSON arrays, sequential IDs,
//      tables) often follow polynomial numeric progressions (degree 0..3).
//      Confirmed finite differences propose exact continuations with zero GPU
//      compute.
//   3. Adaptive verify-width escalation (`W=16 -> W=32 -> W=64`) promotes to a
//      wider verification pass ONLY when a continuation strictly exceeds the
//      lower tier's capacity (`>= 18 / 22` for W=32; `>= 36 / 42` for W=64),
//      avoiding wasted verify latency on 14-17 token matches.
//   4. Bijective SplitMix64 Exponential-Race sampling preserves exact target
//      marginal probabilities (`Pr[argmax_i ln(U_i)/p_i == j] == p_j`) so
//      lossless speculative drafting stays active at standard chat/agent
//      temperatures (T > 0).
// =============================================================================

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace neutr_spec {

// =============================================================================
// 1. Constants, Enums & Adaptive Wide-Verify Escalation Policy (W=16/32/64)
// =============================================================================

static constexpr int32_t kShadowMaxDraftK         = 63;       // Matches K_max = 63 (T=64 = 1 anchor + 63 drafts)
static constexpr size_t  kShadowSamDefaultMaxToks = 131072u;  // 128K token window

enum WideVerifyTier : int32_t {
  WIDE_VERIFY_16 = 16,  // Standard T=16 verify (1 anchor + up to 15 drafts)
  WIDE_VERIFY_32 = 32,  // Escalated T=32 verify (1 anchor + up to 31 drafts)
  WIDE_VERIFY_64 = 64,  // Escalated T=64 verify (1 anchor + up to 63 drafts)
};

enum ShadowDraftSource : int32_t {
  SHADOW_SRC_NONE       = 0,
  SHADOW_SRC_RAW_SAM    = 1,  // Direct token-ID Suffix Automaton / cursor match
  SHADOW_SRC_NUMERIC    = 2,  // Polynomial finite-difference numeric progression (deg 0..3)
  SHADOW_SRC_JSON_VIEW  = 3,  // Lazy JSON-escaped prompt shadow SAM
  SHADOW_SRC_DIFF_VIEW  = 4,  // Lazy unified-diff prompt shadow SAM
  SHADOW_SRC_LINE_STRIP = 5,  // Lazy line-number-stripped prompt shadow SAM
};

enum ShadowCueFlags : uint32_t {
  SHADOW_CUE_NONE       = 0u,
  SHADOW_CUE_JSON       = 1u << 0,  // Detected JSON string escape cues (\" or \n)
  SHADOW_CUE_DIFF       = 1u << 1,  // Detected unified-diff cues (@@, ---/+++, \n+/\n-)
  SHADOW_CUE_LINE_STRIP = 1u << 2,  // Prompt had monotonic line-number prefixes & reply emits code
};

// Non-wasteful escalation thresholds:
//   - Standard T=16 already covers 1..15 draft tokens; paying W=32 cost on a
//     14-15 token continuation wastes latency for zero extra coverage.
//   - Promote to W=32 only when continuation strictly exceeds T=16 capacity:
//       >= 18 tokens (cursor-locked or matched_len >= 5) or >= 22 (matched_len >= 4).
//   - Promote to W=64 only when continuation strictly exceeds T=32 capacity:
//       >= 36 tokens (cursor-locked or matched_len >= 5) or >= 42 (matched_len >= 4).
struct WideVerifyPolicy {
  int32_t w32_min_cont_strong  = 18;
  int32_t w32_min_cont_general = 22;
  int32_t w64_min_cont_strong  = 36;
  int32_t w64_min_cont_general = 42;
  int32_t strong_match_len     = 5;
  int32_t general_match_len    = 4;
  int32_t max_allowed_width    = WIDE_VERIFY_64;

  [[nodiscard]] bool can_wide32(int32_t cont_len, int32_t matched_len, bool from_cursor) const noexcept {
    if (max_allowed_width < WIDE_VERIFY_32) return false;
    if ((from_cursor || matched_len >= strong_match_len) && cont_len >= w32_min_cont_strong) {
      return true;
    }
    return matched_len >= general_match_len && cont_len >= w32_min_cont_general;
  }

  [[nodiscard]] bool can_wide64(int32_t cont_len, int32_t matched_len, bool from_cursor) const noexcept {
    if (max_allowed_width < WIDE_VERIFY_64) return false;
    if ((from_cursor || matched_len >= strong_match_len) && cont_len >= w64_min_cont_strong) {
      return true;
    }
    return matched_len >= general_match_len && cont_len >= w64_min_cont_general;
  }

  [[nodiscard]] WideVerifyTier select_tier(int32_t cont_len, int32_t matched_len, bool from_cursor) const noexcept {
    if (can_wide64(cont_len, matched_len, from_cursor)) return WIDE_VERIFY_64;
    if (can_wide32(cont_len, matched_len, from_cursor)) return WIDE_VERIFY_32;
    return WIDE_VERIFY_16;
  }
};

// =============================================================================
// 2. Exact Zero-Entropy / SplitMix64 Exponential-Race Sampler (T > 0 Lossless)
// =============================================================================

// Bijective SplitMix64 mixing -> deterministic i.i.d. Uniform(2^-53, 1.0].
[[nodiscard]] inline uint64_t splitmix64_mix(uint64_t z) noexcept {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

[[nodiscard]] inline double exp_race_u(uint64_t seed, uint64_t abs_pos, uint32_t token_id) noexcept {
  const uint64_t z = splitmix64_mix(
      seed + abs_pos * 0x9e3779b97f4a7c15ULL +
      static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL);
  const uint64_t mant = (z >> 11) | 1ULL;  // strictly in [1, 2^53 - 1]
  return static_cast<double>(mant) * (1.0 / static_cast<double>(1ULL << 53));
}

// Exact Exponential-Race draw over (token_id, prob) pairs.
// By the competing-exponentials identity, for independent U_i ~ Uniform(0, 1):
//   E_i = -ln(U_i) / p_i ~ Exp(rate = p_i), so
//   Pr[argmin_i E_i == j] == Pr[argmax_i ln(U_i)/p_i == j] == p_j / sum_k p_k.
// Preserves the exact target marginal distribution (0.000000 KL).
struct ExpRaceResult {
  int32_t token_id = -1;
  float   prob     = 0.0f;
};

[[nodiscard]] inline ExpRaceResult exp_race_draw(
    const int32_t* token_ids,
    const float*   probs,
    size_t         count,
    uint64_t       seed,
    uint64_t       abs_pos) noexcept {
  ExpRaceResult best{};
  if (!token_ids || !probs || count == 0) return best;
  double best_score = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < count; ++i) {
    const float p = probs[i];
    if (!(p > 0.0f) || !std::isfinite(p)) continue;
    const double u = exp_race_u(seed, abs_pos, static_cast<uint32_t>(token_ids[i]));
    const double sc = std::log(u) / static_cast<double>(p);
    if (sc > best_score || (sc == best_score && token_ids[i] < best.token_id)) {
      best_score    = sc;
      best.token_id = token_ids[i];
      best.prob     = p;
    }
  }
  return best;
}

// =============================================================================
// 3. Lazy Shadow Text Transforms (JSON Escape, Line-Number Strip, Cue Detect)
// =============================================================================

// Escape raw UTF-8 text as a JSON string body (without enclosing quotes).
[[nodiscard]] inline std::string shadow_json_escape(std::string_view raw) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(raw.size() + raw.size() / 8 + 16);
  for (unsigned char c : raw) {
    switch (c) {
      case '"':  out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\n': out.append("\\n");  break;
      case '\r': out.append("\\r");  break;
      case '\t': out.append("\\t");  break;
      case '\b': out.append("\\b");  break;
      case '\f': out.append("\\f");  break;
      default:
        if (c < 0x20u) {
          out.append("\\u00");
          out.push_back(kHex[(c >> 4) & 0x0Fu]);
          out.push_back(kHex[c & 0x0Fu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

// Strip contiguous monotonic line-number prefixes (>= 5 consecutive lines with
// n_{i+1} == n_i + 1 and identical delimiter ':', '|', '\t', or "->").
// Rejects short runs and pure-numeric values (e.g. YAML port maps, timestamps).
[[nodiscard]] inline bool shadow_strip_line_numbers(std::string_view raw, std::string& out) {
  out.clear();
  if (raw.empty()) return false;

  struct LineSlice {
    size_t start;
    size_t len;
    bool   has_num;
    int64_t num;
    uint8_t delim_kind;  // 1=':', 2='|', 3='\t', 4="->"
    size_t body_off;     // byte offset within line after prefix + optional single space
  };

  std::vector<LineSlice> lines;
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t nl = raw.find('\n', pos);
    const size_t end = (nl == std::string_view::npos) ? raw.size() : (nl + 1);
    const std::string_view sv = raw.substr(pos, end - pos);

    LineSlice ls{pos, end - pos, false, 0, 0, 0};
    size_t i = 0;
    while (i < sv.size() && (sv[i] == ' ' || sv[i] == '\t')) ++i;
    const size_t d0 = i;
    int64_t val = 0;
    bool overflow = false;
    while (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') {
      if (i - d0 >= 9) { overflow = true; break; }
      val = val * 10 + (sv[i] - '0');
      ++i;
    }
    if (!overflow && i > d0 && i < sv.size()) {
      uint8_t dk = 0;
      size_t after = i;
      if (sv[i] == ':') { dk = 1; after = i + 1; }
      else if (sv[i] == '|') { dk = 2; after = i + 1; }
      else if (sv[i] == '\t') { dk = 3; after = i + 1; }
      else if (sv[i] == '-' && i + 1 < sv.size() && sv[i + 1] == '>') { dk = 4; after = i + 2; }
      if (dk != 0) {
        if (after < sv.size() && sv[after] == ' ') ++after;
        // Require non-empty body that isn't purely digits (protects YAML port maps / timestamps)
        size_t body_end = sv.size();
        while (body_end > after && (sv[body_end - 1] == '\n' || sv[body_end - 1] == '\r' || sv[body_end - 1] == ' ')) {
          --body_end;
        }
        bool all_digits_or_colon = (body_end > after);
        for (size_t k = after; k < body_end; ++k) {
          const char ch = sv[k];
          if (!((ch >= '0' && ch <= '9') || ch == ':' || ch == '.')) {
            all_digits_or_colon = false;
            break;
          }
        }
        if (!all_digits_or_colon) {
          ls.has_num    = true;
          ls.num        = val;
          ls.delim_kind = dk;
          ls.body_off   = after;
        }
      }
    }
    lines.push_back(ls);
    pos = end;
  }

  std::vector<uint8_t> strip_mask(lines.size(), 0u);
  bool any_stripped = false;
  size_t idx = 0;
  while (idx < lines.size()) {
    if (!lines[idx].has_num) { ++idx; continue; }
    size_t run_end = idx + 1;
    while (run_end < lines.size() &&
           lines[run_end].has_num &&
           lines[run_end].delim_kind == lines[idx].delim_kind &&
           lines[run_end].num == lines[run_end - 1].num + 1) {
      ++run_end;
    }
    if (run_end - idx >= 5u) {
      any_stripped = true;
      for (size_t k = idx; k < run_end; ++k) strip_mask[k] = 1u;
    }
    idx = run_end;
  }

  if (!any_stripped) return false;
  out.reserve(raw.size());
  for (size_t k = 0; k < lines.size(); ++k) {
    const auto& ls = lines[k];
    if (strip_mask[k]) {
      out.append(raw.data() + ls.start + ls.body_off, ls.len - ls.body_off);
    } else {
      out.append(raw.data() + ls.start, ls.len);
    }
  }
  return true;
}

// Prefix every line of `raw` with `prefix` ('+' or ' ') to form a unified-diff shadow view.
[[nodiscard]] inline std::string shadow_unified_diff_view(std::string_view raw, char line_prefix = '+') {
  std::string out;
  out.reserve(raw.size() + raw.size() / 16 + 16);
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t nl = raw.find('\n', pos);
    const size_t end = (nl == std::string_view::npos) ? raw.size() : (nl + 1);
    out.push_back(line_prefix);
    out.append(raw.data() + pos, end - pos);
    pos = end;
  }
  return out;
}

// Fast structural cue detector over recent decoded reply bytes.
// Returns SHADOW_CUE_NONE on plain prose so shadow views stay 100% dormant.
[[nodiscard]] inline uint32_t shadow_detect_cues(std::string_view reply_tail) noexcept {
  uint32_t cues = SHADOW_CUE_NONE;
  if (reply_tail.size() < 2) return cues;
  for (size_t i = 0; i + 1 < reply_tail.size(); ++i) {
    const char c0 = reply_tail[i];
    const char c1 = reply_tail[i + 1];
    if (c0 == '\\' && (c1 == '"' || c1 == 'n' || c1 == 't')) {
      cues |= SHADOW_CUE_JSON;
    }
    if (c0 == '@' && c1 == '@') {
      cues |= SHADOW_CUE_DIFF;
    }
    if (c0 == '\n' && (c1 == '+' || c1 == '-')) {
      cues |= SHADOW_CUE_DIFF;
    }
    if (i + 3 < reply_tail.size() &&
        ((c0 == '-' && c1 == '-' && reply_tail[i + 2] == '-' && reply_tail[i + 3] == ' ') ||
         (c0 == '+' && c1 == '+' && reply_tail[i + 2] == '+' && reply_tail[i + 3] == ' '))) {
      cues |= SHADOW_CUE_DIFF;
    }
  }
  return cues;
}

// =============================================================================
// 4. Polynomial Finite-Difference Numeric Progression Drafter (Degree 0..3)
// =============================================================================

namespace detail {

struct PolyColumnFit {
  bool    ok      = false;
  int32_t deg     = 0;
  int64_t tab[4]  = {0, 0, 0, 0};

  int64_t advance() noexcept {
    for (int32_t k = deg - 1; k >= 0; --k) {
      tab[k] += tab[k + 1];
    }
    return tab[0];
  }
};

inline bool fit_polynomial_column(const std::vector<int64_t>& vals, PolyColumnFit& fit) noexcept {
  const size_t n = vals.size();
  if (n < 3u || n > 12u) return false;
  int64_t lvl[4][12];
  size_t  len[4] = {0, 0, 0, 0};
  len[0] = n;
  for (size_t i = 0; i < n; ++i) lvl[0][i] = vals[i];
  for (int32_t k = 1; k < 4; ++k) {
    len[k] = (len[k - 1] > 0u) ? (len[k - 1] - 1u) : 0u;
    for (size_t i = 0; i < len[k]; ++i) {
      lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
  }
  for (int32_t deg = 0; deg < 4; ++deg) {
    // Require the deg-th difference to be confirmed at least twice
    const size_t need = (deg == 0) ? 3u : static_cast<size_t>(deg + 2);
    if (n < need || len[deg] < 2u) continue;
    bool constant = true;
    for (size_t i = 1; i < len[deg]; ++i) {
      if (lvl[deg][i] != lvl[deg][0]) { constant = false; break; }
    }
    if (!constant) continue;
    fit.ok  = true;
    fit.deg = deg;
    for (int32_t k = 0; k <= deg; ++k) fit.tab[k] = lvl[k][len[k] - 1u];
    return true;
  }
  return false;
}

inline bool is_digit_tok(int32_t tok, int32_t digit0) noexcept {
  return tok >= digit0 && tok <= digit0 + 9;
}

}  // namespace detail

// Proposes up to `max_k` exact continuation tokens for repeating structured
// templates containing polynomial numeric columns (degrees 0..3) over single-digit
// token IDs `[digit0, digit0 + 9]`.
// Example:
//   "row 1: 1\nrow 2: 4\nrow 3: 9\nrow 4: 16\nrow 5: 25\n"
//   -> proposes "row 6: 36\nrow 7: 49\n..."
[[nodiscard]] inline int32_t numeric_progression_draft(
    const std::vector<int32_t>& hist,
    int32_t                     digit0,
    int32_t                     max_k,
    int32_t*                    out) {
  if (!out || max_k <= 0 || digit0 < 0) return 0;
  const int32_t cap_k = std::min<int32_t>(max_k, kShadowMaxDraftK);
  const size_t n = hist.size();
  if (n < 9u) return 0;

  // Represent each token stream tail as alternating literal segments and integer runs.
  struct TokSeg {
    bool                 is_num;
    int64_t              value;
    int32_t              width;      // zero-padding digit width when leading zero present
    bool                 zero_pad;
    size_t               lit_start;
    size_t               lit_len;
  };

  // Scan the last <= 512 tokens into segments.
  const size_t win_start = (n > 512u) ? (n - 512u) : 0u;
  std::vector<TokSeg> segs;
  segs.reserve(128);
  size_t i = win_start;
  while (i < n) {
    if (detail::is_digit_tok(hist[i], digit0)) {
      const size_t d0 = i;
      int64_t val = 0;
      bool overflow = false;
      while (i < n && detail::is_digit_tok(hist[i], digit0)) {
        if (i - d0 >= 12u) { overflow = true; break; }
        val = val * 10 + static_cast<int64_t>(hist[i] - digit0);
        ++i;
      }
      if (overflow) {
        // Consume remainder of oversized digit run as literal
        while (i < n && detail::is_digit_tok(hist[i], digit0)) ++i;
        segs.push_back(TokSeg{false, 0, 0, false, d0, i - d0});
      } else {
        const int32_t w = static_cast<int32_t>(i - d0);
        const bool zpad = (w > 1 && hist[d0] == digit0);
        segs.push_back(TokSeg{true, val, w, zpad, d0, static_cast<size_t>(w)});
      }
    } else {
      const size_t l0 = i;
      while (i < n && !detail::is_digit_tok(hist[i], digit0)) ++i;
      segs.push_back(TokSeg{false, 0, 0, false, l0, i - l0});
    }
  }

  const size_t ns = segs.size();
  if (ns < 6u) return 0;

  auto seg_lit_eq = [&](const TokSeg& a, const TokSeg& b) noexcept -> bool {
    if (a.is_num || b.is_num) return false;
    if (a.lit_len != b.lit_len) return false;
    return std::memcmp(hist.data() + a.lit_start, hist.data() + b.lit_start, a.lit_len * sizeof(int32_t)) == 0;
  };

  // Search for a repeating row stride P in [2..16] segments ending at `ns`
  // (allowing a partial trailing literal match into the next row).
  for (size_t P = 2u; P <= 16u; ++P) {
    // Check both aligned row end (partial_off == 0) and partial literal prefix of the next row.
    for (size_t tail_lit = 0u; tail_lit <= 1u; ++tail_lit) {
      if (tail_lit == 1u && segs[ns - 1u].is_num) continue;
      const size_t end_s = ns - tail_lit;
      if (end_s < 3u * P) continue;

      // Verify at least 3 full rows have identical (is_num, literal tokens) structure.
      size_t n_rows = 1u;
      while (n_rows < 8u && end_s >= (n_rows + 1u) * P) {
        const size_t row_cur  = end_s - (n_rows + 1u) * P;
        const size_t row_last = end_s - P;
        bool match = true;
        for (size_t j = 0; j < P; ++j) {
          if (segs[row_cur + j].is_num != segs[row_last + j].is_num) { match = false; break; }
          if (!segs[row_cur + j].is_num && !seg_lit_eq(segs[row_cur + j], segs[row_last + j])) {
            match = false;
            break;
          }
        }
        if (!match) break;
        ++n_rows;
      }
      if (n_rows < 3u) continue;

      // If tail_lit == 1, verify the trailing literal is a prefix of seg[0] of the row template.
      size_t start_seg_j = 0u;
      size_t lit_skip_toks = 0u;
      if (tail_lit == 1u) {
        const auto& tpl0 = segs[end_s - P];
        const auto& tail = segs[ns - 1u];
        if (tpl0.is_num || tail.lit_len > tpl0.lit_len) continue;
        if (std::memcmp(hist.data() + tpl0.lit_start,
                        hist.data() + tail.lit_start,
                        tail.lit_len * sizeof(int32_t)) != 0) {
          continue;
        }
        if (tail.lit_len == tpl0.lit_len) {
          start_seg_j   = 1u;
          lit_skip_toks = 0u;
        } else {
          start_seg_j   = 0u;
          lit_skip_toks = tail.lit_len;
        }
      }

      // Fit every numeric column across the `n_rows` matched rows.
      std::vector<detail::PolyColumnFit> col_fits(P);
      std::vector<int32_t> col_pad_width(P, 0);
      bool all_cols_ok = true;
      bool any_num_col = false;
      for (size_t j = 0; j < P; ++j) {
        const size_t ref_idx = end_s - P + j;
        if (!segs[ref_idx].is_num) continue;
        any_num_col = true;
        std::vector<int64_t> col_vals;
        col_vals.reserve(n_rows);
        bool all_zpad = true;
        int32_t zwidth = segs[ref_idx].width;
        for (size_t r = 0; r < n_rows; ++r) {
          const auto& s = segs[end_s - (n_rows - r) * P + j];
          col_vals.push_back(s.value);
          if (!s.zero_pad || s.width != zwidth) all_zpad = false;
        }
        if (!detail::fit_polynomial_column(col_vals, col_fits[j])) {
          all_cols_ok = false;
          break;
        }
        if (all_zpad) col_pad_width[j] = zwidth;
      }
      if (!all_cols_ok || !any_num_col) continue;

      // Emit up to `cap_k` continuation tokens!
      int32_t emitted = 0;
      size_t j = start_seg_j;
      size_t first_skip = lit_skip_toks;
      while (emitted < cap_k) {
        const auto& tpl = segs[end_s - P + j];
        if (!tpl.is_num) {
          for (size_t t = first_skip; t < tpl.lit_len && emitted < cap_k; ++t) {
            out[emitted++] = hist[tpl.lit_start + t];
          }
          first_skip = 0u;
        } else {
          const int64_t next_v = col_fits[j].advance();
          if (next_v < 0) return emitted;
          char digits[24];
          int32_t nd = 0;
          int64_t tmp = next_v;
          do {
            digits[nd++] = static_cast<char>('0' + (tmp % 10));
            tmp /= 10;
          } while (tmp > 0 && nd < 20);
          while (nd < col_pad_width[j] && nd < 20) {
            digits[nd++] = '0';
          }
          for (int32_t d = nd - 1; d >= 0 && emitted < cap_k; --d) {
            out[emitted++] = digit0 + static_cast<int32_t>(digits[d] - '0');
          }
        }
        j = (j + 1u) % P;
      }
      if (emitted > 0) return emitted;
    }
  }
  return 0;
}

// =============================================================================
// 5. Incremental Suffix Automaton (128K Window) + Lazy Shadow Views
// =============================================================================

struct ShadowCodec {
  void* ctx = nullptr;
  bool (*decode)(void* ctx, const int32_t* ids, size_t n, std::string& out) = nullptr;
  bool (*encode)(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) = nullptr;
};

struct ShadowProposal {
  int32_t           draft_len        = 0;
  int32_t           matched_len      = 0;
  bool              from_cursor      = false;
  ShadowDraftSource source           = SHADOW_SRC_NONE;
  WideVerifyTier    recommended_tier = WIDE_VERIFY_16;
  uint32_t          source_end_pos   = 0u;
};

struct ShadowDrafterTelemetry {
  uint64_t queries             = 0;
  uint64_t raw_hits            = 0;
  uint64_t numeric_hits        = 0;
  uint64_t json_shadow_builds  = 0;
  uint64_t json_shadow_hits    = 0;
  uint64_t diff_shadow_builds  = 0;
  uint64_t diff_shadow_hits    = 0;
  uint64_t strip_shadow_builds = 0;
  uint64_t strip_shadow_hits   = 0;
  uint64_t wide32_escalations  = 0;
  uint64_t wide64_escalations  = 0;
};

// Compact online Suffix Automaton over int32_t token streams (O(1) amortized extend).
class TokenSuffixAutomaton {
public:
  struct State {
    int32_t  len      = 0;
    int32_t  link     = -1;
    uint32_t end_pos  = 0u;   // most recent end index (0-based token index of last char)
    uint32_t prev_pos = 0u;   // previous end index before `end_pos` (for non-self match!)
    uint32_t occ      = 0u;   // number of distinct append occurrences
    std::unordered_map<int32_t, int32_t> next;
  };

  explicit TokenSuffixAutomaton(size_t max_tokens = kShadowSamDefaultMaxToks)
      : max_tokens_(max_tokens) {
    reset();
  }

  void reset() {
    toks_.clear();
    states_.clear();
    states_.push_back(State{0, -1, 0u, 0u, 0u, {}});
    last_ = 0;
  }

  void push(int32_t tok) {
    if (toks_.size() >= max_tokens_) return;
    const uint32_t pos = static_cast<uint32_t>(toks_.size());
    toks_.push_back(tok);

    const int32_t cur = static_cast<int32_t>(states_.size());
    states_.push_back(State{states_[static_cast<size_t>(last_)].len + 1, 0, pos, pos, 1u, {}});

    int32_t p = last_;
    while (p != -1) {
      auto it = states_[static_cast<size_t>(p)].next.find(tok);
      if (it != states_[static_cast<size_t>(p)].next.end()) break;
      states_[static_cast<size_t>(p)].next.emplace(tok, cur);
      p = states_[static_cast<size_t>(p)].link;
    }

    if (p == -1) {
      states_[static_cast<size_t>(cur)].link = 0;
    } else {
      const int32_t q = states_[static_cast<size_t>(p)].next[tok];
      if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
        states_[static_cast<size_t>(cur)].link = q;
      } else {
        const int32_t clone = static_cast<int32_t>(states_.size());
        State cs = states_[static_cast<size_t>(q)];
        cs.len = states_[static_cast<size_t>(p)].len + 1;
        states_.push_back(std::move(cs));
        while (p != -1) {
          auto it = states_[static_cast<size_t>(p)].next.find(tok);
          if (it == states_[static_cast<size_t>(p)].next.end() || it->second != q) break;
          it->second = clone;
          p = states_[static_cast<size_t>(p)].link;
        }
        states_[static_cast<size_t>(q)].link   = clone;
        states_[static_cast<size_t>(cur)].link = clone;
      }
    }

    // Propagate recent end_pos up bounded suffix-link chain so queries see recency in O(1).
    int32_t u = states_[static_cast<size_t>(cur)].link;
    int32_t hops = 0;
    while (u > 0 && hops < 32) {
      auto& st = states_[static_cast<size_t>(u)];
      if (st.end_pos != pos) {
        st.prev_pos = st.end_pos;
        st.end_pos  = pos;
        st.occ     += 1u;
      }
      u = st.link;
      ++hops;
    }
    last_ = cur;
  }

  void push_slice(const int32_t* ids, size_t n) {
    if (!ids) return;
    for (size_t i = 0; i < n; ++i) push(ids[i]);
  }

  [[nodiscard]] size_t size() const noexcept { return toks_.size(); }
  [[nodiscard]] const std::vector<int32_t>& tokens() const noexcept { return toks_; }

  // Find longest suffix of `query` occurring strictly earlier in `toks_`
  // (when `exclude_self_end == true`, ignores an end_pos == toks_.size() - 1).
  // Supports optional multi-occurrence consensus when `consensus_min_single > 0`.
  struct QueryMatch {
    int32_t  matched_len    = 0;
    int32_t  draft_len      = 0;
    uint32_t source_end_pos = 0u;
    uint32_t occ            = 0u;
  };

  [[nodiscard]] QueryMatch query_suffix(
      const int32_t* query,
      size_t         qlen,
      int32_t*       out,
      int32_t        max_k,
      int32_t        min_match,
      bool           exclude_self_end,
      int32_t        consensus_min_single = 0) const {
    QueryMatch res{};
    if (!query || !out || qlen == 0 || max_k <= 0 || toks_.size() < 2u) return res;
    const int32_t cap_k = std::min<int32_t>(max_k, kShadowMaxDraftK);

    // Match the longest suffix of `query` present in the SAM by feeding the last <= 64 query tokens.
    const size_t feed_n = std::min<size_t>(qlen, 64u);
    const int32_t* qptr = query + (qlen - feed_n);
    int32_t st = 0;
    int32_t mlen = 0;
    for (size_t i = 0; i < feed_n; ++i) {
      const int32_t tok = qptr[i];
      while (st != -1) {
        auto it = states_[static_cast<size_t>(st)].next.find(tok);
        if (it != states_[static_cast<size_t>(st)].next.end()) {
          st = it->second;
          mlen += 1;
          break;
        }
        st = states_[static_cast<size_t>(st)].link;
        if (st != -1) mlen = states_[static_cast<size_t>(st)].len;
      }
      if (st == -1) {
        st = 0;
        mlen = 0;
      }
    }

    const uint32_t self_end = static_cast<uint32_t>(toks_.size() - 1u);
    // Walk up suffix links until we find a state with a valid earlier occurrence + continuation.
    int32_t cur = st;
    int32_t cur_mlen = mlen;
    while (cur > 0 && cur_mlen >= min_match) {
      const auto& node = states_[static_cast<size_t>(cur)];
      const int32_t eff_mlen = std::min<int32_t>(cur_mlen, node.len);
      if (eff_mlen < min_match) break;

      uint32_t cand_end = node.end_pos;
      if (exclude_self_end && cand_end == self_end) {
        cand_end = node.prev_pos;
      }
      const bool valid_occ =
          (!exclude_self_end || cand_end < self_end) &&
          (static_cast<size_t>(cand_end) + 1u < toks_.size());

      if (valid_occ) {
        // Verify continuation tokens exist after `cand_end`.
        const size_t avail = toks_.size() - (static_cast<size_t>(cand_end) + 1u);
        int32_t k = static_cast<int32_t>(std::min<size_t>(avail, static_cast<size_t>(cap_k)));

        // Optional multi-occurrence consensus: if `prev_pos` is a distinct earlier occurrence
        // and `eff_mlen < consensus_min_single`, keep only the continuation prefix they AGREE on.
        if (consensus_min_single > 0 && eff_mlen < consensus_min_single) {
          uint32_t other_end = node.prev_pos;
          if (exclude_self_end && node.end_pos == self_end) {
            // Find any earlier occurrence of the exact suffix in `toks_` (bounded scan).
            other_end = cand_end;
            const size_t scan_lo = (cand_end > 4096u) ? (cand_end - 4096u) : static_cast<size_t>(eff_mlen - 1);
            for (size_t pos = cand_end; pos-- > scan_lo;) {
              if (pos + 1u < static_cast<size_t>(eff_mlen)) break;
              bool eq = true;
              for (int32_t b = 0; b < eff_mlen; ++b) {
                if (toks_[pos - static_cast<size_t>(b)] != toks_[cand_end - static_cast<size_t>(b)]) {
                  eq = false;
                  break;
                }
              }
              if (eq) { other_end = static_cast<uint32_t>(pos); break; }
            }
          }
          if (other_end != cand_end && static_cast<size_t>(other_end) + 1u < toks_.size()) {
            int32_t agree = 0;
            while (agree < k &&
                   static_cast<size_t>(other_end) + 1u + static_cast<size_t>(agree) < toks_.size() &&
                   toks_[static_cast<size_t>(cand_end) + 1u + static_cast<size_t>(agree)] ==
                       toks_[static_cast<size_t>(other_end) + 1u + static_cast<size_t>(agree)]) {
              ++agree;
            }
            k = agree;
          } else {
            // Single occurrence below consensus threshold -> reject short speculative copy.
            k = 0;
          }
        }

        if (k > 0) {
          for (int32_t j = 0; j < k; ++j) {
            out[j] = toks_[static_cast<size_t>(cand_end) + 1u + static_cast<size_t>(j)];
          }
          res.matched_len    = eff_mlen;
          res.draft_len      = k;
          res.source_end_pos = cand_end;
          res.occ            = node.occ;
          return res;
        }
      }

      cur = node.link;
      if (cur > 0) cur_mlen = states_[static_cast<size_t>(cur)].len;
    }
    return res;
  }

private:
  size_t                max_tokens_;
  std::vector<int32_t>  toks_;
  std::vector<State>    states_;
  int32_t               last_ = 0;
};

// Unified Lossless Shadow Suffix + Numeric Progression + Adaptive Wide-Verify Drafter.
class ShadowSuffixDrafter {
public:
  explicit ShadowSuffixDrafter(
      int32_t          min_match  = 3,
      size_t           max_tokens = kShadowSamDefaultMaxToks,
      WideVerifyPolicy policy     = {})
      : min_match_(std::max<int32_t>(2, min_match)),
        policy_(policy),
        raw_sam_(max_tokens),
        json_shadow_sam_(max_tokens),
        diff_shadow_sam_(max_tokens),
        strip_shadow_sam_(max_tokens) {}

  void set_codec(ShadowCodec codec) noexcept { codec_ = codec; }
  void set_digit0(int32_t digit0) noexcept { digit0_ = digit0; }
  void set_consensus_min_single(int32_t min_single) noexcept { consensus_min_single_ = std::max<int32_t>(0, min_single); }
  void set_wide_policy(WideVerifyPolicy policy) noexcept { policy_ = policy; }

  void reset() {
    raw_sam_.reset();
    prompt_len_          = 0u;
    reply_start_         = 0u;
    cursor_active_       = false;
    cursor_pos_          = 0u;
    cursor_match_len_    = 0;
    detected_cues_       = SHADOW_CUE_NONE;
    json_shadow_built_   = false;
    diff_shadow_built_   = false;
    strip_shadow_built_  = false;
    json_shadow_sam_.reset();
    diff_shadow_sam_.reset();
    strip_shadow_sam_.reset();
    prompt_utf8_cached_  = false;
    prompt_utf8_.clear();
  }

  void seed_prompt(const int32_t* ids, size_t n) {
    reset();
    if (!ids || n == 0) return;
    raw_sam_.push_slice(ids, n);
    prompt_len_  = raw_sam_.size();
    reply_start_ = prompt_len_;
  }

  void observe_reply_tokens(const int32_t* ids, size_t n) {
    if (!ids || n == 0) return;
    for (size_t i = 0; i < n; ++i) {
      const int32_t tok = ids[i];
      // Advance O(1) sequential cursor hint if still matching prior history.
      if (cursor_active_) {
        const auto& toks = raw_sam_.tokens();
        if (cursor_pos_ + 1u < toks.size() && toks[cursor_pos_ + 1u] == tok) {
          cursor_pos_       += 1u;
          cursor_match_len_ += 1;
        } else {
          cursor_active_    = false;
          cursor_match_len_ = 0;
        }
      }
      raw_sam_.push(tok);
    }
    // Lazily scan only the newly appended reply slice for JSON/Diff cues (dormant if codec unset).
    if (codec_.decode != nullptr && codec_.encode != nullptr && prompt_len_ > 0u) {
      const auto& toks = raw_sam_.tokens();
      const size_t scan_n = std::min<size_t>(toks.size() - reply_start_, 64u);
      if (scan_n > 0u) {
        std::string tail_utf8;
        if (codec_.decode(codec_.ctx, toks.data() + (toks.size() - scan_n), scan_n, tail_utf8)) {
          detected_cues_ |= shadow_detect_cues(tail_utf8);
        }
      }
    }
  }

  [[nodiscard]] ShadowProposal propose(int32_t* out, int32_t max_k = kShadowMaxDraftK) {
    ShadowProposal best{};
    if (!out || max_k <= 0) return best;
    const int32_t cap_k = std::min<int32_t>(max_k, kShadowMaxDraftK);
    telemetry_.queries += 1u;

    const auto& toks = raw_sam_.tokens();
    if (toks.size() < static_cast<size_t>(min_match_)) return best;

    int32_t cand_buf[kShadowMaxDraftK];

    // 1. O(1) sequential cursor continuation (fast path for active verbatim copy).
    if (cursor_active_ && cursor_match_len_ >= min_match_ &&
        cursor_pos_ + 1u < toks.size() - 1u) {
      const size_t avail = (toks.size() - 1u) - (cursor_pos_ + 1u);
      const int32_t k = static_cast<int32_t>(std::min<size_t>(avail, static_cast<size_t>(cap_k)));
      if (k > 0) {
        std::memcpy(out, toks.data() + cursor_pos_ + 1u, static_cast<size_t>(k) * sizeof(int32_t));
        best.draft_len        = k;
        best.matched_len      = cursor_match_len_;
        best.from_cursor      = true;
        best.source           = SHADOW_SRC_RAW_SAM;
        best.source_end_pos   = cursor_pos_;
      }
    }

    // 2. Raw 128K Incremental Suffix Automaton query.
    if (best.draft_len == 0) {
      const auto m = raw_sam_.query_suffix(
          toks.data(), toks.size(), cand_buf, cap_k, min_match_,
          /*exclude_self_end=*/true, consensus_min_single_);
      if (m.draft_len > 0) {
        std::memcpy(out, cand_buf, static_cast<size_t>(m.draft_len) * sizeof(int32_t));
        best.draft_len      = m.draft_len;
        best.matched_len    = m.matched_len;
        best.from_cursor    = false;
        best.source         = SHADOW_SRC_RAW_SAM;
        best.source_end_pos = m.source_end_pos;
        cursor_active_      = true;
        cursor_pos_         = m.source_end_pos;
        cursor_match_len_   = m.matched_len;
      }
    }

    // 3. Lazy Shadow Views (only materialize & query when structural cues are active!).
    if (codec_.decode != nullptr && codec_.encode != nullptr && prompt_len_ > 0u) {
      const size_t reply_n = toks.size() - reply_start_;
      if (reply_n >= static_cast<size_t>(min_match_)) {
        if ((detected_cues_ & SHADOW_CUE_JSON) != 0u) {
          ensure_json_shadow();
          if (json_shadow_sam_.size() >= static_cast<size_t>(min_match_)) {
            const auto jm = json_shadow_sam_.query_suffix(
                toks.data() + reply_start_, reply_n, cand_buf, cap_k, min_match_,
                /*exclude_self_end=*/false, 0);
            if (jm.draft_len > best.draft_len ||
                (jm.draft_len == best.draft_len && jm.matched_len > best.matched_len)) {
              std::memcpy(out, cand_buf, static_cast<size_t>(jm.draft_len) * sizeof(int32_t));
              best.draft_len      = jm.draft_len;
              best.matched_len    = jm.matched_len;
              best.from_cursor    = false;
              best.source         = SHADOW_SRC_JSON_VIEW;
              best.source_end_pos = jm.source_end_pos;
            }
          }
        }
        if ((detected_cues_ & SHADOW_CUE_DIFF) != 0u) {
          ensure_diff_shadow();
          if (diff_shadow_sam_.size() >= static_cast<size_t>(min_match_)) {
            const auto dm = diff_shadow_sam_.query_suffix(
                toks.data() + reply_start_, reply_n, cand_buf, cap_k, min_match_,
                /*exclude_self_end=*/false, 0);
            if (dm.draft_len > best.draft_len ||
                (dm.draft_len == best.draft_len && dm.matched_len > best.matched_len)) {
              std::memcpy(out, cand_buf, static_cast<size_t>(dm.draft_len) * sizeof(int32_t));
              best.draft_len      = dm.draft_len;
              best.matched_len    = dm.matched_len;
              best.from_cursor    = false;
              best.source         = SHADOW_SRC_DIFF_VIEW;
              best.source_end_pos = dm.source_end_pos;
            }
          }
        }
        // Line-number-stripped shadow: activates only when raw SAM missed or was short AND
        // prompt has monotonic line numbers (built lazily at most once per request).
        if (best.draft_len < 6 && (detected_cues_ & SHADOW_CUE_LINE_STRIP) != 0u) {
          ensure_strip_shadow();
          if (strip_shadow_sam_.size() >= static_cast<size_t>(min_match_)) {
            const auto sm = strip_shadow_sam_.query_suffix(
                toks.data() + reply_start_, reply_n, cand_buf, cap_k, min_match_,
                /*exclude_self_end=*/false, 0);
            if (sm.draft_len > best.draft_len ||
                (sm.draft_len == best.draft_len && sm.matched_len > best.matched_len)) {
              std::memcpy(out, cand_buf, static_cast<size_t>(sm.draft_len) * sizeof(int32_t));
              best.draft_len      = sm.draft_len;
              best.matched_len    = sm.matched_len;
              best.from_cursor    = false;
              best.source         = SHADOW_SRC_LINE_STRIP;
              best.source_end_pos = sm.source_end_pos;
            }
          }
        }
      }
    }

    // 4. Polynomial Numeric Progression Drafter (wins when proposing >= as many tokens as lookup).
    if (digit0_ >= 0) {
      const int32_t nk = numeric_progression_draft(toks, digit0_, cap_k, cand_buf);
      if (nk > 0 && nk >= best.draft_len) {
        std::memcpy(out, cand_buf, static_cast<size_t>(nk) * sizeof(int32_t));
        best.draft_len      = nk;
        best.matched_len    = std::max<int32_t>(best.matched_len, policy_.strong_match_len);
        best.from_cursor    = true;
        best.source         = SHADOW_SRC_NUMERIC;
        best.source_end_pos = static_cast<uint32_t>(toks.size() - 1u);
      }
    }

    if (best.draft_len > 0) {
      best.recommended_tier = policy_.select_tier(best.draft_len, best.matched_len, best.from_cursor);
      switch (best.source) {
        case SHADOW_SRC_RAW_SAM:    telemetry_.raw_hits += 1u; break;
        case SHADOW_SRC_NUMERIC:    telemetry_.numeric_hits += 1u; break;
        case SHADOW_SRC_JSON_VIEW:  telemetry_.json_shadow_hits += 1u; break;
        case SHADOW_SRC_DIFF_VIEW:  telemetry_.diff_shadow_hits += 1u; break;
        case SHADOW_SRC_LINE_STRIP: telemetry_.strip_shadow_hits += 1u; break;
        default: break;
      }
      if (best.recommended_tier == WIDE_VERIFY_32) telemetry_.wide32_escalations += 1u;
      if (best.recommended_tier == WIDE_VERIFY_64) telemetry_.wide64_escalations += 1u;
    }
    return best;
  }

  // Allow caller to arm the line-number-strip cue if prompt inspection detects numbered code.
  void arm_line_strip_cue() noexcept { detected_cues_ |= SHADOW_CUE_LINE_STRIP; }

  [[nodiscard]] const ShadowDrafterTelemetry& telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] uint32_t detected_cues() const noexcept { return detected_cues_; }

private:
  bool ensure_prompt_utf8() {
    if (prompt_utf8_cached_) return !prompt_utf8_.empty();
    prompt_utf8_cached_ = true;
    if (!codec_.decode || prompt_len_ == 0u) return false;
    const auto& toks = raw_sam_.tokens();
    const size_t n = std::min<size_t>(prompt_len_, toks.size());
    return codec_.decode(codec_.ctx, toks.data(), n, prompt_utf8_);
  }

  void ensure_json_shadow() {
    if (json_shadow_built_) return;
    json_shadow_built_ = true;
    if (!ensure_prompt_utf8() || !codec_.encode) return;
    const std::string escaped = shadow_json_escape(prompt_utf8_);
    std::vector<int32_t> shadow_ids;
    if (codec_.encode(codec_.ctx, escaped.data(), escaped.size(), shadow_ids) && !shadow_ids.empty()) {
      json_shadow_sam_.push_slice(shadow_ids.data(), shadow_ids.size());
      telemetry_.json_shadow_builds += 1u;
    }
  }

  void ensure_diff_shadow() {
    if (diff_shadow_built_) return;
    diff_shadow_built_ = true;
    if (!ensure_prompt_utf8() || !codec_.encode) return;
    const std::string diffed = shadow_unified_diff_view(prompt_utf8_, '+');
    std::vector<int32_t> shadow_ids;
    if (codec_.encode(codec_.ctx, diffed.data(), diffed.size(), shadow_ids) && !shadow_ids.empty()) {
      diff_shadow_sam_.push_slice(shadow_ids.data(), shadow_ids.size());
      telemetry_.diff_shadow_builds += 1u;
    }
  }

  void ensure_strip_shadow() {
    if (strip_shadow_built_) return;
    strip_shadow_built_ = true;
    if (!ensure_prompt_utf8() || !codec_.encode) return;
    std::string stripped;
    if (!shadow_strip_line_numbers(prompt_utf8_, stripped)) return;
    std::vector<int32_t> shadow_ids;
    if (codec_.encode(codec_.ctx, stripped.data(), stripped.size(), shadow_ids) && !shadow_ids.empty()) {
      strip_shadow_sam_.push_slice(shadow_ids.data(), shadow_ids.size());
      telemetry_.strip_shadow_builds += 1u;
    }
  }

  int32_t          min_match_            = 3;
  WideVerifyPolicy policy_{};
  ShadowCodec      codec_{};
  int32_t          digit0_               = -1;
  int32_t          consensus_min_single_ = 0;

  TokenSuffixAutomaton raw_sam_;
  TokenSuffixAutomaton json_shadow_sam_;
  TokenSuffixAutomaton diff_shadow_sam_;
  TokenSuffixAutomaton strip_shadow_sam_;

  size_t      prompt_len_         = 0u;
  size_t      reply_start_        = 0u;
  bool        cursor_active_      = false;
  uint32_t    cursor_pos_         = 0u;
  int32_t     cursor_match_len_   = 0;
  uint32_t    detected_cues_      = SHADOW_CUE_NONE;
  bool        json_shadow_built_  = false;
  bool        diff_shadow_built_  = false;
  bool        strip_shadow_built_ = false;
  bool        prompt_utf8_cached_ = false;
  std::string prompt_utf8_;

  ShadowDrafterTelemetry telemetry_{};
};

}  // namespace neutr_spec
