// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_shadow_suffix.cpp — Host C++20 Unit Tests for neutr_shadow_suffix.h
//
// Validates:
//   1. Adaptive Wide-Verify Escalation Policy (W=16 / W=32 / W=64 thresholds)
//   2. Lazy JSON-Escape, Unified-Diff & Line-Number-Strip Shadow Views
//   3. Zero-overhead dormancy on plain prose (0 codec calls)
//   4. BPE boundary-shift recovery across JSON-escaped tool-call copies
//   5. Multi-occurrence consensus (shared JSON keys kept, diverging values dropped)
//   6. Polynomial finite-difference numeric progression drafter (deg 0, 1, 2, 3)
//   7. Exact SplitMix64 Exponential-Race (T > 0) marginal fidelity & coupling
// =============================================================================

#include "neutr_shadow_suffix.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static int g_failures = 0;

#define CHECK(cond, msg)                                                      \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                           \
    }                                                                         \
  } while (0)

// Deterministic toy BPE-like tokenizer with boundary-shifting multi-char tokens
// (`\"` and `\n` merge into dedicated token IDs distinct from `"` and newline!)
// so we can directly verify that raw token-ID SAM misses JSON-escaped copies
// while the lazy JSON shadow view recovers the full continuation!
struct MockBpeCodec {
  int decode_calls = 0;
  int encode_calls = 0;

  static constexpr int32_t kTokEscQuote = 256;  // `\"`
  static constexpr int32_t kTokEscNl    = 257;  // `\n`
  static constexpr int32_t kTokPlusLine = 258;  // `\n+`

  static bool decode_cb(void* ctx, const int32_t* ids, size_t n, std::string& out) {
    auto* self = static_cast<MockBpeCodec*>(ctx);
    self->decode_calls += 1;
    out.clear();
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
      const int32_t id = ids[i];
      if (id == kTokEscQuote) out.append("\\\"");
      else if (id == kTokEscNl) out.append("\\n");
      else if (id == kTokPlusLine) out.append("\n+");
      else if (id >= 0 && id < 256) out.push_back(static_cast<char>(id));
    }
    return true;
  }

  static bool encode_cb(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) {
    auto* self = static_cast<MockBpeCodec*>(ctx);
    self->encode_calls += 1;
    out.clear();
    out.reserve(len);
    size_t i = 0;
    while (i < len) {
      if (i + 1 < len && data[i] == '\\' && data[i + 1] == '"') {
        out.push_back(kTokEscQuote);
        i += 2;
      } else if (i + 1 < len && data[i] == '\\' && data[i + 1] == 'n') {
        out.push_back(kTokEscNl);
        i += 2;
      } else if (i + 1 < len && data[i] == '\n' && data[i + 1] == '+') {
        out.push_back(kTokPlusLine);
        i += 2;
      } else {
        out.push_back(static_cast<int32_t>(static_cast<unsigned char>(data[i])));
        i += 1;
      }
    }
    return true;
  }

  std::vector<int32_t> encode_direct(std::string_view s) {
    std::vector<int32_t> ids;
    int saved = encode_calls;
    encode_cb(this, s.data(), s.size(), ids);
    encode_calls = saved;
    return ids;
  }
};

void test_wide_verify_policy() {
  neutr_spec::WideVerifyPolicy pol{};
  // 14..17 tokens fit in T=16 or are below non-wasteful W=32 threshold
  CHECK(pol.select_tier(14, 10, true)  == neutr_spec::WIDE_VERIFY_16, "14 tok must stay W=16");
  CHECK(pol.select_tier(15, 10, true)  == neutr_spec::WIDE_VERIFY_16, "15 tok must stay W=16");
  CHECK(pol.select_tier(17, 10, true)  == neutr_spec::WIDE_VERIFY_16, "17 tok must stay W=16");
  // >= 18 strong/cursor -> W=32; general (match_len=4, !cursor) requires >= 22
  CHECK(pol.select_tier(18, 5, false)  == neutr_spec::WIDE_VERIFY_32, "18 tok strong match -> W=32");
  CHECK(pol.select_tier(18, 3, true)   == neutr_spec::WIDE_VERIFY_32, "18 tok cursor -> W=32");
  CHECK(pol.select_tier(21, 4, false)  == neutr_spec::WIDE_VERIFY_16, "21 tok weak match stays W=16");
  CHECK(pol.select_tier(22, 4, false)  == neutr_spec::WIDE_VERIFY_32, "22 tok general match -> W=32");
  // >= 36 strong/cursor -> W=64; general requires >= 42
  CHECK(pol.select_tier(35, 10, true)  == neutr_spec::WIDE_VERIFY_32, "35 tok stays W=32");
  CHECK(pol.select_tier(36, 5, false)  == neutr_spec::WIDE_VERIFY_64, "36 tok strong match -> W=64");
  CHECK(pol.select_tier(41, 4, false)  == neutr_spec::WIDE_VERIFY_32, "41 tok weak match stays W=32");
  CHECK(pol.select_tier(42, 4, false)  == neutr_spec::WIDE_VERIFY_64, "42 tok general match -> W=64");
  // Respect max_allowed_width cap
  pol.max_allowed_width = neutr_spec::WIDE_VERIFY_32;
  CHECK(pol.select_tier(50, 12, true)  == neutr_spec::WIDE_VERIFY_32, "cap W=32 enforced");
}

void test_shadow_text_transforms() {
  const std::string esc = neutr_spec::shadow_json_escape("fn(\"ok\")\n\t\x01");
  CHECK(esc == "fn(\\\"ok\\\")\\n\\t\\u0001", "shadow_json_escape exact output");

  // Line-number stripping (>= 5 consecutive lines)
  const std::string numbered =
      "101: fn alpha() {\n"
      "102:     return 1;\n"
      "103: }\n"
      "104: fn beta() {\n"
      "105:     return 2;\n"
      "106: }\n";
  std::string stripped;
  CHECK(neutr_spec::shadow_strip_line_numbers(numbered, stripped), "strip >= 5 monotonic lines");
  CHECK(stripped.find("101:") == std::string::npos, "line prefixes removed");
  CHECK(stripped.find("fn alpha() {\n    return 1;\n") != std::string::npos, "code body preserved");

  // Reject short (< 5) runs & YAML port maps
  const std::string ports =
      "1: 8080\n2: 8081\n3: 8082\n4: 8083\n5: 8084\n6: 8085\n";
  std::string ports_out;
  CHECK(!neutr_spec::shadow_strip_line_numbers(ports, ports_out), "must not strip numeric YAML port map");

  const std::string short_run = "1: alpha\n2: beta\n3: gamma\n4: delta\n";
  CHECK(!neutr_spec::shadow_strip_line_numbers(short_run, ports_out), "must not strip < 5 lines");

  // Cue detector stays dormant on plain prose
  CHECK(neutr_spec::shadow_detect_cues("The quick brown fox jumps over the lazy dog.") == neutr_spec::SHADOW_CUE_NONE,
        "plain prose triggers zero shadow cues");
  CHECK((neutr_spec::shadow_detect_cues("{\"code\":\"fn(\\\"x\\\")\\n") & neutr_spec::SHADOW_CUE_JSON) != 0u,
        "JSON escape cue detected");
  CHECK((neutr_spec::shadow_detect_cues("@@ -1,3 +1,3 @@\n+fn foo()") & neutr_spec::SHADOW_CUE_DIFF) != 0u,
        "Unified diff cue detected");
}

void test_json_shadow_bpe_shift_and_dormancy() {
  MockBpeCodec mock{};
  neutr_spec::ShadowSuffixDrafter d(4);
  d.set_codec(neutr_spec::ShadowCodec{&mock, &MockBpeCodec::decode_cb, &MockBpeCodec::encode_cb});

  // 1) Plain prose: zero shadow builds (100% dormant)
  const auto prose_prompt = mock.encode_direct("Explain how virtual memory works in modern kernels.");
  const auto prose_reply  = mock.encode_direct("Virtual memory maps process addresses to physical frames.");
  d.seed_prompt(prose_prompt.data(), prose_prompt.size());
  d.observe_reply_tokens(prose_reply.data(), prose_reply.size());
  int32_t out[neutr_spec::kShadowMaxDraftK];
  (void)d.propose(out, 63);
  CHECK(mock.encode_calls == 0, "plain prose must incur 0 shadow encode calls");
  CHECK(d.telemetry().json_shadow_builds == 0, "plain prose must build 0 JSON shadow SAMs");

  // 2) JSON-escaped tool call copying prompt code with BPE boundary shifts (`\"` and `\n`)
  const std::string code_prompt =
      "File app.py:\n"
      "def greet(user):\n"
      "    print(\"hello\", user)\n"
      "    return \"done_greet_status_ok\"\n";
  const auto prompt_ids = mock.encode_direct(code_prompt);
  d.seed_prompt(prompt_ids.data(), prompt_ids.size());

  // Tool call emits JSON-escaped prefix where `\"` and `\n` merge into different token IDs!
  const std::string tool_prefix = "{\"content\":\"def greet(user):\\n    print(\\\"hello\\\"";
  const auto reply_ids = mock.encode_direct(tool_prefix);
  d.observe_reply_tokens(reply_ids.data(), reply_ids.size());

  const auto prop = d.propose(out, 63);
  CHECK(prop.source == neutr_spec::SHADOW_SRC_JSON_VIEW, "JSON shadow view must win across BPE boundary shift");
  CHECK(prop.draft_len >= 24, "JSON shadow view must recover long continuation (>= 24 tok)");
  CHECK(prop.recommended_tier == neutr_spec::WIDE_VERIFY_32 || prop.recommended_tier == neutr_spec::WIDE_VERIFY_64,
        "Long JSON tool-call continuation must escalate to W=32 or W=64");
  CHECK(d.telemetry().json_shadow_builds == 1, "JSON shadow SAM built lazily exactly once");

  std::string decoded_draft;
  MockBpeCodec::decode_cb(&mock, out, static_cast<size_t>(prop.draft_len), decoded_draft);
  CHECK(decoded_draft.find(", user)\\n    return \\\"done_greet_status_ok\\\"") == 0,
        "Decoded JSON shadow draft must match exact escaped continuation");
}

void test_consensus_and_numeric_progression() {
  // 1) Multi-occurrence consensus keeps shared JSON keys, drops diverging values
  neutr_spec::TokenSuffixAutomaton sam{};
  // Record 1: [10, 11, 12, 20, 21, 100]  Record 2: [10, 11, 12, 20, 21, 200]  Query tail: [10, 11, 12]
  const std::vector<int32_t> stream = {10, 11, 12, 20, 21, 100, 99, 10, 11, 12, 20, 21, 200, 99, 10, 11, 12};
  sam.push_slice(stream.data(), stream.size());
  int32_t out[neutr_spec::kShadowMaxDraftK];
  const auto cm = sam.query_suffix(stream.data(), stream.size(), out, 15, 3, /*exclude_self_end=*/true,
                                   /*consensus_min_single=*/6);
  CHECK(cm.draft_len == 2 && out[0] == 20 && out[1] == 21,
        "consensus must emit shared prefix [20, 21] and stop at diverging value 100 vs 200");

  // 2) Polynomial numeric progression drafter: linear (deg 1) + quadratic (deg 2) + cubic (deg 3)
  constexpr int32_t kDigit0 = '0';
  auto to_ascii_ids = [](std::string_view s) {
    std::vector<int32_t> v;
    for (unsigned char c : s) v.push_back(static_cast<int32_t>(c));
    return v;
  };
  auto from_ascii_ids = [](const int32_t* p, int32_t n) {
    std::string s;
    for (int32_t i = 0; i < n; ++i) s.push_back(static_cast<char>(p[i]));
    return s;
  };

  // Degree 1 + Degree 2 simultaneous columns: "id=1,sq=1\nid=2,sq=4\nid=3,sq=9\nid=4,sq=16\nid=5,sq=25\n"
  const auto hist_quad = to_ascii_ids("id=1,sq=1\nid=2,sq=4\nid=3,sq=9\nid=4,sq=16\nid=5,sq=25\n");
  const int32_t nk_quad = neutr_spec::numeric_progression_draft(hist_quad, kDigit0, 32, out);
  const std::string pred_quad = from_ascii_ids(out, nk_quad);
  CHECK(pred_quad.find("id=6,sq=36\nid=7,sq=49\n") == 0,
        "numeric drafter must predict simultaneous linear + quadratic columns");

  // Degree 3 cubic: "k=0:0\nk=1:1\nk=2:8\nk=3:27\nk=4:64\nk=5:125\n"
  const auto hist_cube = to_ascii_ids("k=0:0\nk=1:1\nk=2:8\nk=3:27\nk=4:64\nk=5:125\n");
  const int32_t nk_cube = neutr_spec::numeric_progression_draft(hist_cube, kDigit0, 24, out);
  const std::string pred_cube = from_ascii_ids(out, nk_cube);
  CHECK(pred_cube.find("k=6:216\nk=7:343\n") == 0, "numeric drafter must predict degree-3 cubic column");

  // Non-polynomial primes must be rejected (zero false positives)
  const auto hist_nonpoly = to_ascii_ids("p=2\np=3\np=5\np=7\np=11\np=13\n");
  CHECK(neutr_spec::numeric_progression_draft(hist_nonpoly, kDigit0, 16, out) == 0,
        "non-polynomial sequence must be rejected");

  // Integrated drafter promotes numeric progression into W=64 when generating long repeating table!
  neutr_spec::ShadowSuffixDrafter drafter(3);
  drafter.set_digit0(kDigit0);
  drafter.seed_prompt(hist_quad.data(), hist_quad.size());
  const auto nprop = drafter.propose(out, 63);
  CHECK(nprop.source == neutr_spec::SHADOW_SRC_NUMERIC, "drafter picks numeric progression");
  CHECK(nprop.draft_len == 63, "numeric progression fills full K=63");
  CHECK(nprop.recommended_tier == neutr_spec::WIDE_VERIFY_64, "K=63 numeric burst escalates to W=64");
}

void test_exponential_race_marginal_fidelity() {
  const int32_t ids[5]  = {10, 20, 30, 40, 50};
  const float   prob[5] = {0.55f, 0.25f, 0.12f, 0.05f, 0.03f};
  uint64_t counts[5]    = {0, 0, 0, 0, 0};

  constexpr uint64_t kSamples = 100000ULL;
  constexpr uint64_t kSeed    = 0x20261226DEADBEEFULL;
  for (uint64_t pos = 0; pos < kSamples; ++pos) {
    const auto r = neutr_spec::exp_race_draw(ids, prob, 5, kSeed, pos);
    CHECK(r.token_id >= 10 && r.token_id <= 50 && (r.token_id % 10 == 0), "valid drawn id");
    counts[(r.token_id / 10) - 1] += 1u;
  }

  for (int i = 0; i < 5; ++i) {
    const double emp = static_cast<double>(counts[i]) / static_cast<double>(kSamples);
    const double err = std::fabs(emp - static_cast<double>(prob[i]));
    CHECK(err < 0.005, "Exponential-Race empirical marginal must match exact target prob within 0.005");
  }

  // Deterministic coupling: identical (seed, abs_pos, dist) draws identical token regardless of candidate order!
  const int32_t rev_ids[5]  = {50, 40, 30, 20, 10};
  const float   rev_prob[5] = {0.03f, 0.05f, 0.12f, 0.25f, 0.55f};
  for (uint64_t pos = 0; pos < 512ULL; ++pos) {
    const auto a = neutr_spec::exp_race_draw(ids, prob, 5, kSeed, pos);
    const auto b = neutr_spec::exp_race_draw(rev_ids, rev_prob, 5, kSeed, pos);
    CHECK(a.token_id == b.token_id, "Exponential-Race must be permutation-invariant (exact coupling)");
  }
}

}  // namespace

int main() {
  test_wide_verify_policy();
  test_shadow_text_transforms();
  test_json_shadow_bpe_shift_and_dormancy();
  test_consensus_and_numeric_progression();
  test_exponential_race_marginal_fidelity();
  if (g_failures != 0) {
    std::fprintf(stderr, "test_shadow_suffix FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("test_shadow_suffix: ALL PASSED\n");
  return 0;
}
