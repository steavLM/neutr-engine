// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_safetensors_json.cpp — Pure-Host Unit Tests for safetensors_json.h
// =============================================================================

#include "safetensors_json.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

using namespace strata::safetensors_json;

std::string make_temp_path() {
  char tmpl[] = "/tmp/neutr_st_json_test_XXXXXX";
  const int fd = ::mkstemp(tmpl);
  if (fd < 0) return std::string();
  ::close(fd);
  return std::string(tmpl);
}

void write_u64_le(std::string& dst, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    dst.push_back(static_cast<char>((v >> (i * 8)) & 0xFFu));
  }
}

void test_scope_exit() {
  int count = 0;
  {
    auto g = make_scope_exit([&]() { ++count; });
    CHECK(count == 0);
  }
  CHECK(count == 1);

  {
    auto g = make_scope_exit([&]() { ++count; }, false);
    (void)g;
  }
  CHECK(count == 1);

  {
    auto g = make_scope_exit([&]() { ++count; });
    g.dismiss();
  }
  CHECK(count == 1);

  // Move semantics: destructor must run exactly once.
  {
    auto g1 = make_scope_exit([&]() { count += 10; });
    auto g2 = std::move(g1);
    (void)g2;
  }
  CHECK(count == 11);

  // Lvalue callable safety (std::decay_t).
  auto inc = [&]() { count += 5; };
  {
    auto g = make_scope_exit(inc);
    (void)g;
  }
  CHECK(count == 16);
}

void test_file_io_and_pread() {
  const std::string path = make_temp_path();
  CHECK(!path.empty());
  auto rm_guard = make_scope_exit([&]() {
    if (!path.empty()) ::unlink(path.c_str());
  });

  const std::string payload = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  {
    FILE* fp = std::fopen(path.c_str(), "wb");
    CHECK(fp != nullptr);
    CHECK(std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size());
    std::fclose(fp);
  }

  std::string out;
  CHECK(read_file_all(path, out));
  CHECK(out == payload);

  // Exact cap passes, cap - 1 fails and clears out.
  CHECK(read_file_all(path, out, payload.size()));
  CHECK(out == payload);
  CHECK(!read_file_all(path, out, payload.size() - 1u));
  CHECK(out.empty());
  CHECK(!read_file_all(path + ".does_not_exist", out));

  // Empty file succeeds even with max_bytes == 0.
  const std::string empty_path = make_temp_path();
  auto rm_empty = make_scope_exit([&]() {
    if (!empty_path.empty()) ::unlink(empty_path.c_str());
  });
  CHECK(read_file_all(empty_path, out, 0u));
  CHECK(out.empty());

  // POSIX pread_all checks.
  const int fd = ::open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0);
  auto fd_guard = make_scope_exit([fd]() { ::close(fd); });
  char buf[16] = {};
  CHECK(pread_all(fd, buf, 10u, 10u));
  CHECK(std::memcmp(buf, "abcdefghij", 10u) == 0);
  CHECK(pread_all(fd, nullptr, 0u, 0u));                       // zero-length no-op
  CHECK(!pread_all(fd, buf, 16u, payload.size() - 4u));        // short read past EOF
  CHECK(!pread_all(fd, buf, 1u, payload.size()));              // exact EOF
  CHECK(!pread_all(-1, buf, 1u, 0u));                          // invalid fd
}

void test_json_scanners() {
  // skip_ws
  {
    const std::string s = " \t\r\nX";
    size_t p = 0u;
    skip_ws(s, p, s.size());
    CHECK(p == 4u && s[p] == 'X');
  }

  // parse_json_string with escapes and UTF-8 / surrogate pairs.
  {
    const std::string s = R"(  "a\"b\\c\/d\b\f\n\r\t\u0041\u00e9\uD83D\uDE00" )";
    size_t p = 0u;
    std::string out;
    CHECK(parse_json_string(s, p, s.size(), out));
    const std::string expected = std::string("a\"b\\c/d\b\f\n\r\tA") +
                                 "\xC3\xA9" + "\xF0\x9F\x98\x80";
    CHECK(out == expected);
  }
  // Malformed strings rejected.
  {
    std::string out;
    size_t p = 0u;
    CHECK(!parse_json_string("\"unterminated", p, 13u, out));
    p = 0u;
    CHECK(!parse_json_string("\"bad\\q\"", p, 7u, out));
    p = 0u;
    CHECK(!parse_json_string("\"bad\\u12z4\"", p, 11u, out));
    p = 0u;
    CHECK(!parse_json_string("\"lone\\uD800\"", p, 12u, out));
    p = 0u;
    const std::string ctrl = std::string("\"a") + '\n' + "\"";
    CHECK(!parse_json_string(ctrl, p, ctrl.size(), out));
  }

  // skip_json_value nested containers + bracket-in-string + mismatch rejection.
  {
    const std::string s = R"({"a":[1,{"k":"v}]{["},true,null,-3.5e+2],"b":0}!)";
    size_t p = 0u;
    CHECK(skip_json_value(s, p, s.size()));
    CHECK(p < s.size() && s[p] == '!');
    p = 0u;
    const std::string bad1 = "{[}]";
    CHECK(!skip_json_value(bad1, p, bad1.size()));
    p = 0u;
    const std::string bad2 = "{\"a\": [1, 2}";
    CHECK(!skip_json_value(bad2, p, bad2.size()));
    p = 0u;
    const std::string bad3 = ",123";
    CHECK(!skip_json_value(bad3, p, bad3.size()));
  }

  // extract_json_object, read_json_int, read_json_float, read_json_int_array, parse_json_string_map.
  {
    const std::string doc = R"({
      "meta": {"nested": {"vision_config": {"hidden_size": 999}}},
      "vision_config": {
        "depth": 27,
        "neg": -42,
        "big": 9000000000,
        "eps": 1e-5,
        "dims": [16, -2, 0, 1152],
        "weight_map": {"a.b": "s1.safetensors", "c.d": "s2.safetensors"}
      }
    })";
    size_t vb = 0u, ve = 0u;
    CHECK(extract_json_object(doc, 0u, doc.size(), "vision_config", vb, ve));
    std::string vc_str;
    CHECK(extract_json_object(doc, "vision_config", vc_str));
    CHECK(vc_str == doc.substr(vb, ve - vb));

    int32_t depth = 0, neg = 0, trunc = 0;
    int64_t big = 0;
    float eps = 0.0f;
    CHECK(read_json_int(doc, vb, ve, "depth", depth) && depth == 27);
    CHECK(read_json_int(doc, vb, ve, "neg", neg) && neg == -42);
    CHECK(!read_json_int(doc, vb, ve, "big", trunc));  // overflows int32_t
    CHECK(read_json_int(doc, vb, ve, "big", big) && big == 9000000000LL);
    CHECK(read_json_float(doc, vb, ve, "eps", eps) && std::fabs(eps - 1e-5f) < 1e-10f);
    CHECK(!read_json_int(doc, vb, ve, "missing", depth));
    CHECK(!read_json_int(doc, vb, ve, "eps", depth));

    size_t wb = 0u, we = 0u;
    CHECK(extract_json_object(doc, vb, ve, "weight_map", wb, we));
    std::unordered_map<std::string, std::string> wmap;
    CHECK(parse_json_string_map(doc, wb, we, wmap));
    CHECK(wmap.size() == 2u);
    CHECK(wmap["a.b"] == "s1.safetensors");
    CHECK(wmap["c.d"] == "s2.safetensors");

    const std::string arr_s = " [ 16 , -2 , 0 , 1152 ] ";
    size_t ap = 0u;
    std::vector<int64_t> iv;
    CHECK(read_json_int_array(arr_s, ap, arr_s.size(), iv));
    CHECK(iv.size() == 4u && iv[0] == 16 && iv[1] == -2 && iv[2] == 0 && iv[3] == 1152);

    ap = 0u;
    const std::string bad_arr = "[1, 2,]";
    CHECK(!read_json_int_array(bad_arr, ap, bad_arr.size(), iv));
    ap = 0u;
    const std::string empty_arr = "[]";
    CHECK(read_json_int_array(empty_arr, ap, empty_arr.size(), iv) && iv.empty());
  }

  // Strict bounds-check when slice ends before trailing digits.
  {
    const std::string s = "{\"n\": 123456}";
    int64_t v = 0;
    size_t p = 6u;
    CHECK(parse_json_int64(s, p, 9u, v) && v == 123 && p == 9u);
    p = 0u;
    std::string bad = "123abc";
    CHECK(!parse_json_int64(bad, p, bad.size(), v));
    p = 0u;
    std::string plus_num = "+5";
    CHECK(!parse_json_int64(plus_num, p, plus_num.size(), v));
    p = 0u;
    std::string ovf = "999999999999999999999999999";
    CHECK(!parse_json_int64(ovf, p, ovf.size(), v));
  }
}

void test_safetensors_header() {
  const std::string hdr = R"({
    "__metadata__": {"format": "pt", "nested": {"k": [1, 2, 3]}},
    "model.visual.patch_embed.weight": {
      "dtype": "BF16",
      "shape": [1152, 3, 2, 16, 16],
      "data_offsets": [0, 3538944],
      "extra": {"note": "ignored"}
    },
    "model.language_model.norm.weight": {
      "dtype": "F32",
      "shape": [2048],
      "data_offsets": [3538944, 3547136]
    },
    "scalar.bias": {
      "dtype": "F16",
      "shape": [],
      "data_offsets": [3547136, 3547138]
    }
  })";

  // Without filter.
  std::unordered_map<std::string, SafeTensorMeta> all;
  CHECK(parse_safetensors_header(hdr, all, {}, 100u, 3));
  CHECK(all.size() == 3u);
  CHECK(all.find("__metadata__") == all.end());
  const SafeTensorMeta& pw = all["model.visual.patch_embed.weight"];
  CHECK(pw.shard_idx == 3);
  CHECK(pw.dtype == "BF16");
  CHECK(pw.shape.size() == 5u && pw.numel() == 1769472u);
  CHECK(pw.off_begin == 0u && pw.off_end == 3538944u);
  CHECK(pw.file_offset == 100u && pw.byte_length == 3538944u);
  CHECK(all["scalar.bias"].numel() == 0u);

  // With key filter predicate.
  std::unordered_map<std::string, SafeTensorMeta> vis;
  auto is_vis = [](const std::string& k) { return k.rfind("model.visual.", 0) == 0; };
  CHECK(parse_safetensors_header(hdr, vis, is_vis, 64u, 1));
  CHECK(vis.size() == 1u);
  CHECK(vis.count("model.visual.patch_embed.weight") == 1u);
  CHECK(vis["model.visual.patch_embed.weight"].file_offset == 64u);
  CHECK(vis["model.visual.patch_embed.weight"].shard_idx == 1);

  // File/fd/fp wrappers round-trip.
  const std::string st_path = make_temp_path();
  auto rm_st = make_scope_exit([&]() {
    if (!st_path.empty()) ::unlink(st_path.c_str());
  });
  std::string raw_file;
  write_u64_le(raw_file, static_cast<uint64_t>(hdr.size()));
  raw_file += hdr;
  raw_file += "payload";
  {
    FILE* fp = std::fopen(st_path.c_str(), "wb");
    CHECK(fp != nullptr);
    CHECK(std::fwrite(raw_file.data(), 1, raw_file.size(), fp) == raw_file.size());
    std::fclose(fp);
  }
  const uint64_t expected_base = 8u + static_cast<uint64_t>(hdr.size());

  std::unordered_map<std::string, SafeTensorMeta> from_path, from_fd, from_fp;
  uint64_t db_path = 0u, db_fd = 0u, db_fp = 0u;
  CHECK(parse_safetensors_header_from_path(st_path, from_path, is_vis, 2, &db_path));
  CHECK(db_path == expected_base && from_path.size() == 1u);
  CHECK(from_path["model.visual.patch_embed.weight"].file_offset == expected_base);

  const int fd = ::open(st_path.c_str(), O_RDONLY);
  CHECK(fd >= 0);
  auto fd_guard = make_scope_exit([fd]() { ::close(fd); });
  CHECK(parse_safetensors_header_from_fd(fd, from_fd, {}, 4, &db_fd));
  CHECK(db_fd == expected_base && from_fd.size() == 3u);
  CHECK(from_fd["model.language_model.norm.weight"].file_offset == expected_base + 3538944u);

  FILE* fp = std::fopen(st_path.c_str(), "rb");
  CHECK(fp != nullptr);
  auto fp_guard = make_scope_exit([fp]() { std::fclose(fp); });
  CHECK(parse_safetensors_header_from_fp(fp, from_fp, {}, 5, &db_fp));
  CHECK(db_fp == expected_base && from_fp.size() == 3u);
  CHECK(from_fp["model.language_model.norm.weight"].byte_length == 8192u);

  // Max header bytes cap enforced.
  std::unordered_map<std::string, SafeTensorMeta> capped;
  CHECK(!parse_safetensors_header_from_fd(fd, capped, {}, 0, nullptr, hdr.size() - 1u));

  // Malformed JSON / invalid metadata rejected.
  std::unordered_map<std::string, SafeTensorMeta> bad;
  CHECK(!parse_safetensors_header("", bad));
  CHECK(!parse_safetensors_header("[]", bad));
  CHECK(!parse_safetensors_header("{", bad));
  CHECK(!parse_safetensors_header(R"({"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},})", bad));
  CHECK(!parse_safetensors_header(R"({"a":{"dtype":"F16","shape":[1],"data_offsets":[4,2]}})", bad));
  CHECK(!parse_safetensors_header(R"({"a":{"dtype":"F16","shape":[1],"data_offsets":[0]}})", bad));
  CHECK(!parse_safetensors_header(R"({"a":{"dtype":"F16","data_offsets":[0,2]}})", bad));
  CHECK(!parse_safetensors_header(R"({"a":{"dtype":"F16","shape":[-1],"data_offsets":[0,2]}})", bad));
  CHECK(!parse_safetensors_header(R"({"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}} trailing)", bad));
  CHECK(!parse_safetensors_header(
      R"({"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]} "b":{"dtype":"F16","shape":[1],"data_offsets":[2,4]}})",
      bad));
}

void test_real_dflash_nested_config_fixtures() {
  // Real-world HuggingFace Qwen4-35B-A3B DFlash-2 config.json shape:
  // block_size, mask_token_id, target_layer_ids live inside nested "dflash_config",
  // while rope_theta lives inside nested "rope_parameters" (not top-level!).
  const std::string qwen4_df2_cfg = R"({
    "architectures": ["Qwen3DFlashDraftModel"],
    "model_type": "dflash",
    "num_hidden_layers": 5,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "sliding_window": 2048,
    "vocab_size": 248320,
    "rms_norm_eps": 1e-6,
    "is_causal": true,
    "dflash_config": {
      "block_size": 16,
      "mask_token_id": 151670,
      "conv_kernel_size": 4,
      "conv_group_size": 64,
      "selector_rank": 256,
      "selector_top_k": 16,
      "target_layer_ids": [1, 10, 19, 28, 37]
    },
    "rope_parameters": {
      "rope_type": "default",
      "rope_theta": 1000000.0
    }
  })";

  size_t dc_b = 0u, dc_e = 0u;
  CHECK(extract_json_object(qwen4_df2_cfg, 0u, qwen4_df2_cfg.size(), "dflash_config", dc_b, dc_e));
  size_t rp_b = 0u, rp_e = 0u;
  CHECK(extract_json_object(qwen4_df2_cfg, 0u, qwen4_df2_cfg.size(), "rope_parameters", rp_b, rp_e));

  // Top-level lookup must NOT accidentally match nested fields, and nested lookup MUST succeed.
  int32_t block_size = 0, mask_token_id = 0, selector_rank = 0, selector_top_k = 0;
  float rope_theta = 0.0f;
  CHECK(!read_json_int(qwen4_df2_cfg, 0u, qwen4_df2_cfg.size(), "block_size", block_size));
  CHECK(!read_json_float(qwen4_df2_cfg, 0u, qwen4_df2_cfg.size(), "rope_theta", rope_theta));

  CHECK(read_json_int(qwen4_df2_cfg, dc_b, dc_e, "block_size", block_size) && block_size == 16);
  CHECK(read_json_int(qwen4_df2_cfg, dc_b, dc_e, "mask_token_id", mask_token_id) && mask_token_id == 151670);
  CHECK(read_json_int(qwen4_df2_cfg, dc_b, dc_e, "selector_rank", selector_rank) && selector_rank == 256);
  CHECK(read_json_int(qwen4_df2_cfg, dc_b, dc_e, "selector_top_k", selector_top_k) && selector_top_k == 16);
  CHECK(read_json_float(qwen4_df2_cfg, rp_b, rp_e, "rope_theta", rope_theta) &&
        std::fabs(rope_theta - 1000000.0f) < 1e-2f);

  size_t tap_b = 0u, tap_e = 0u;
  CHECK(detail::find_object_value_span(qwen4_df2_cfg, dc_b, dc_e, "target_layer_ids", tap_b, tap_e));
  std::vector<int64_t> taps;
  CHECK(read_json_int_array(qwen4_df2_cfg, tap_b, tap_e, taps));
  CHECK(taps.size() == 5u && taps[0] == 1 && taps[1] == 10 && taps[2] == 19 && taps[3] == 28 && taps[4] == 37);

  // Real-world Muse Glimmer 1.5 assistant config.json shape (nested dflash_config + top-level rope_theta).
  const std::string glimmer_df2_cfg = R"({
    "model_type": "muse_glimmer_dflash",
    "num_hidden_layers": 5,
    "hidden_size": 6656,
    "vocab_size": 202048,
    "rope_theta": 500000.0,
    "dflash_config": {
      "block_size": 16,
      "mask_token_id": 200019,
      "target_layer_ids": [1, 13, 25, 37, 49]
    }
  })";
  size_t gdc_b = 0u, gdc_e = 0u;
  CHECK(extract_json_object(glimmer_df2_cfg, 0u, glimmer_df2_cfg.size(), "dflash_config", gdc_b, gdc_e));
  float g_theta = 0.0f;
  CHECK(read_json_float(glimmer_df2_cfg, 0u, glimmer_df2_cfg.size(), "rope_theta", g_theta) &&
        std::fabs(g_theta - 500000.0f) < 1e-2f);
  int32_t g_mask = 0;
  CHECK(read_json_int(glimmer_df2_cfg, gdc_b, gdc_e, "mask_token_id", g_mask) && g_mask == 200019);
  size_t gtap_b = 0u, gtap_e = 0u;
  CHECK(detail::find_object_value_span(glimmer_df2_cfg, gdc_b, gdc_e, "target_layer_ids", gtap_b, gtap_e));
  std::vector<int64_t> gtaps;
  CHECK(read_json_int_array(glimmer_df2_cfg, gtap_b, gtap_e, gtaps));
  CHECK(gtaps.size() == 5u && gtaps[0] == 1 && gtaps[4] == 49);
}

}  // namespace

int main() {
  test_scope_exit();
  test_file_io_and_pread();
  test_json_scanners();
  test_safetensors_header();
  test_real_dflash_nested_config_fixtures();
  if (g_failures != 0) {
    std::fprintf(stderr, "[test_safetensors_json] FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[test_safetensors_json] PASS (%d checks)\n", g_checks);
  return 0;
}
