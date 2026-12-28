// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_neutr_cartridge.cpp -- Host Unit Tests for NeuTR Knowledge Cartridges
// =============================================================================

#include "neutr_cartridge.hpp"
#include "neutr_knowledge_router.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void test_json_depth_and_utf8() {
  // Depth cap rejects deeply nested payloads cleanly without stack overflow.
  std::string deep(128, '[');
  deep += std::string(128, ']');
  bool threw = false;
  try {
    (void)neutr::json::parse(deep);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);

  // Escape & scalar roundtrip
  auto v = neutr::json::parse("{\"k\":\"line1\\nline2\",\"n\":42,\"f\":3.5,\"ok\":true}");
  CHECK(v.is_object());
  CHECK(v.get("k").as_string() == "line1\nline2");
  CHECK(v.get("n").as_int() == 42);
  CHECK(std::fabs(v.get("f").as_double() - 3.5) < 1e-9);
  CHECK(v.get("ok").as_bool());

  // Trailing garbage must throw; trailing whitespace must succeed.
  auto must_throw = [](const char* bad) {
    bool caught = false;
    try {
      (void)neutr::json::parse(bad);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    return caught;
  };
  CHECK(neutr::json::parse("{\"a\":1} \t\r\n ").get("a").as_int() == 1);
  CHECK(must_throw("{\"a\":1} junk"));
  CHECK(must_throw("[1,2] extra"));
  CHECK(must_throw("42 43"));
  CHECK(must_throw("true false"));
  CHECK(must_throw("\"ok\"x"));

  // UTF-16 surrogate pair handling: valid pair vs lone high surrogate before \uXXXX.
  auto sp_ok = neutr::json::parse("\"\\uD83D\\uDE80\"");
  CHECK(sp_ok.as_string() == "\xF0\x9F\x9A\x80");
  auto sp_lone_then_ascii = neutr::json::parse("\"\\uD83D\\u0041\"");
  CHECK(sp_lone_then_ascii.as_string() == "\xEF\xBF\xBD" "A");
  auto sp_lone_then_pair = neutr::json::parse("\"\\uD83D\\uD83D\\uDE80\"");
  CHECK(sp_lone_then_pair.as_string() == "\xEF\xBF\xBD\xF0\x9F\x9A\x80");
  auto sp_lone_low = neutr::json::parse("\"\\uDC00z\"");
  CHECK(sp_lone_low.as_string() == "\xEF\xBF\xBD" "z");
  CHECK(must_throw("\"\\uD83D\\u12\""));

  // Strict RFC 8259 number grammar.
  CHECK(must_throw("-"));
  CHECK(must_throw("1."));
  CHECK(must_throw("1e"));
  CHECK(must_throw("1e+"));
  CHECK(must_throw("1e-"));
  CHECK(must_throw("01"));
  CHECK(must_throw("-01"));
  CHECK(must_throw("1.2.3"));
  CHECK(must_throw("[1.2.3]"));
  CHECK(must_throw("123abc"));
  CHECK(must_throw("1e99999"));
  CHECK(neutr::json::parse("0").as_int() == 0);
  CHECK(neutr::json::parse("-0").as_int() == 0);
  CHECK(neutr::json::parse("-42").as_int() == -42);
  CHECK(std::fabs(neutr::json::parse("1.25e-2").as_double() - 0.0125) < 1e-12);
  CHECK(std::fabs(neutr::json::parse("1E+2").as_double() - 100.0) < 1e-12);
}

void test_http_ipv6_parse_url() {
  auto u1 = neutr::http::parse_url("http://[::1]:8080/v1/embeddings");
  CHECK(u1.valid);
  CHECK(u1.host == "::1");
  CHECK(u1.port == 8080);
  CHECK(u1.path == "/v1/embeddings");
  CHECK(neutr::http::format_host_header(u1) == "[::1]:8080");

  auto u2 = neutr::http::parse_url("http://[::1]/health");
  CHECK(u2.valid);
  CHECK(u2.host == "::1");
  CHECK(u2.port == 80);
  CHECK(u2.path == "/health");
  CHECK(neutr::http::format_host_header(u2) == "[::1]:80");

  auto u3 = neutr::http::parse_url("https://[2001:db8::1]:8443/v1/chat");
  CHECK(u3.valid);
  CHECK(u3.host == "2001:db8::1");
  CHECK(u3.port == 8443);
  CHECK(u3.path == "/v1/chat");

  auto u4 = neutr::http::parse_url("https://[2001:db8::1]");
  CHECK(u4.valid);
  CHECK(u4.host == "2001:db8::1");
  CHECK(u4.port == 443);
  CHECK(u4.path == "/");

  auto u5 = neutr::http::parse_url("http://127.0.0.1:8085/v1/models");
  CHECK(u5.valid);
  CHECK(u5.host == "127.0.0.1");
  CHECK(u5.port == 8085);
  CHECK(neutr::http::format_host_header(u5) == "127.0.0.1:8085");

  CHECK(!neutr::http::parse_url("http://[::1").valid);
  CHECK(!neutr::http::parse_url("http://[]/v1").valid);
  CHECK(!neutr::http::parse_url("http://[::1]:abc/v1").valid);
  CHECK(!neutr::http::parse_url("http://[::1]:99999/v1").valid);
  CHECK(!neutr::http::parse_url("http://[::1]junk/v1").valid);
  CHECK(!neutr::http::parse_url("http://::1/v1").valid);
}

bool is_valid_utf8(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    unsigned char b = static_cast<unsigned char>(s[i]);
    if ((b & 0x80u) == 0u) {
      ++i;
    } else if ((b & 0xE0u) == 0xC0u) {
      if (i + 1 >= s.size() || (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u) return false;
      i += 2;
    } else if ((b & 0xF0u) == 0xE0u) {
      if (i + 2 >= s.size() ||
          (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u ||
          (static_cast<unsigned char>(s[i + 2]) & 0xC0u) != 0x80u) return false;
      i += 3;
    } else if ((b & 0xF8u) == 0xF0u) {
      if (i + 3 >= s.size() ||
          (static_cast<unsigned char>(s[i + 1]) & 0xC0u) != 0x80u ||
          (static_cast<unsigned char>(s[i + 2]) & 0xC0u) != 0x80u ||
          (static_cast<unsigned char>(s[i + 3]) & 0xC0u) != 0x80u) return false;
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

void test_safe_id_and_traversal_guards(const std::string& td) {
  using neutr::cartridge::is_safe_id;
  CHECK(!is_safe_id(""));
  CHECK(!is_safe_id("."));
  CHECK(!is_safe_id(".."));
  CHECK(!is_safe_id("../escape"));
  CHECK(!is_safe_id("a/b"));
  CHECK(!is_safe_id("a\\b"));
  CHECK(!is_safe_id("a..b"));
  CHECK(!is_safe_id(".hidden"));
  CHECK(!is_safe_id("has space"));
  CHECK(!is_safe_id("has\nnewline"));
  CHECK(!is_safe_id("has\ttab"));
  CHECK(!is_safe_id(std::string("nul\0byte", 8)));
  CHECK(!is_safe_id(std::string(129, 'a')));

  CHECK(is_safe_id("a"));
  CHECK(is_safe_id("agi-math-formal-proof"));
  CHECK(is_safe_id("card_v1.2-beta"));
  CHECK(is_safe_id(std::string(128, 'z')));

  // save_ncrt and save_source_json fail closed on unsafe IDs without creating files.
  neutr::cartridge::Cartridge bad;
  bad.id = "../pwn";
  bad.title = "Bad";
  bool threw_ncrt = false;
  try {
    neutr::cartridge::save_ncrt(bad, td + "/should_not_exist.ncrt");
  } catch (const std::runtime_error&) {
    threw_ncrt = true;
  }
  CHECK(threw_ncrt);
  CHECK(!std::filesystem::exists(td + "/should_not_exist.ncrt"));

  bool threw_json = false;
  try {
    neutr::cartridge::save_source_json(bad, td + "/should_not_exist.json");
  } catch (const std::runtime_error&) {
    threw_json = true;
  }
  CHECK(threw_json);
  CHECK(!std::filesystem::exists(td + "/should_not_exist.json"));

  // load_source_json fails closed when JSON contains a path-traversal id or card_id.
  std::string evil_jp = td + "/evil_src.json";
  {
    std::ofstream ofs(evil_jp, std::ios::trunc);
    ofs << "{\"id\":\"../evil\",\"title\":\"Evil\",\"cards\":[]}\n";
  }
  bool threw_load = false;
  try {
    (void)neutr::cartridge::load_source_json(evil_jp);
  } catch (const std::runtime_error&) {
    threw_load = true;
  }
  CHECK(threw_load);
}

void test_dense_embedding_preservation_on_no_embed(const std::string& td) {
  neutr::cartridge::Cartridge orig;
  orig.id = "emb-pack";
  orig.title = "Embedding Pack";
  orig.embed_dim = 4;
  {
    neutr::cartridge::KnowledgeCard a;
    a.card_id = "c_keep_1";
    a.topic = "Alpha";
    a.content = "Unchanged content alpha.";
    a.embedding = {1.0f, 0.0f, 0.0f, 0.0f};
    orig.cards.push_back(a);

    neutr::cartridge::KnowledgeCard b;
    b.card_id = "c_keep_2";
    b.topic = "Beta";
    b.content = "Unchanged content beta.";
    b.embedding = {0.0f, 1.0f, 0.0f, 0.0f};
    orig.cards.push_back(b);

    neutr::cartridge::KnowledgeCard c;
    c.card_id = "c_edit";
    c.topic = "Gamma";
    c.content = "Original content gamma.";
    c.embedding = {0.0f, 0.0f, 1.0f, 0.0f};
    orig.cards.push_back(c);

    neutr::cartridge::KnowledgeCard d;
    d.card_id = "c_pruned";
    d.topic = "Delta";
    d.content = "Soon pruned card.";
    d.embedding = {0.0f, 0.0f, 0.0f, 1.0f};
    orig.cards.push_back(d);
  }
  orig.centroid = {0.5f, 0.5f, 0.5f, 0.5f};
  std::string ncrt_path = td + "/emb-pack.ncrt";
  neutr::cartridge::save_ncrt(orig, ncrt_path);

  // Simulate --no-embed repack: c_keep_1 & c_keep_2 unchanged (telemetry updated),
  // c_edit modified (must drop stale embedding), c_pruned removed.
  neutr::cartridge::Cartridge repacked;
  repacked.id = orig.id;
  repacked.title = orig.title;
  repacked.cards.push_back(orig.cards[0]);
  repacked.cards[0].embedding.clear();
  repacked.cards[0].hit_count = 42;
  repacked.cards.push_back(orig.cards[1]);
  repacked.cards[1].embedding.clear();
  repacked.cards.push_back(orig.cards[2]);
  repacked.cards[2].embedding.clear();
  repacked.cards[2].content = "Edited content gamma — old embedding must not survive.";

  size_t preserved = neutr::cartridge::preserve_existing_embeddings(repacked, ncrt_path);
  CHECK(preserved == 2u);
  CHECK(repacked.embed_dim == 4u);
  CHECK(repacked.cards[0].embedding.size() == 4u && std::fabs(repacked.cards[0].embedding[0] - 1.0f) < 1e-6f);
  CHECK(repacked.cards[1].embedding.size() == 4u && std::fabs(repacked.cards[1].embedding[1] - 1.0f) < 1e-6f);
  CHECK(repacked.cards[2].embedding.empty());
  // Recomputed centroid from {1,0,0,0} + {0,1,0,0} normalized -> {0.7071, 0.7071, 0, 0}
  CHECK(repacked.centroid.size() == 4u);
  CHECK(std::fabs(repacked.centroid[0] - 0.70710678f) < 1e-5f);
  CHECK(std::fabs(repacked.centroid[1] - 0.70710678f) < 1e-5f);
  CHECK(std::fabs(repacked.centroid[2]) < 1e-6f);
  CHECK(std::fabs(repacked.centroid[3]) < 1e-6f);

  // If zero cards survive with matching text, embed_dim and centroid reset cleanly.
  neutr::cartridge::Cartridge all_edited;
  all_edited.id = orig.id;
  all_edited.title = orig.title;
  all_edited.cards.push_back(repacked.cards[2]);
  CHECK(neutr::cartridge::preserve_existing_embeddings(all_edited, ncrt_path) == 0u);
  CHECK(all_edited.embed_dim == 0u);
  CHECK(all_edited.centroid.empty());
}

void test_flock_mutual_exclusion(const std::string& td) {
  std::string lock_path = td + "/.neutr_cartridge.lock";
  std::string counter_path = td + "/counter.txt";
  {
    std::ofstream ofs(counter_path, std::ios::trunc);
    ofs << "0\n";
  }

  constexpr int kThreads = 4;
  constexpr int kIters = 25;
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&]() {
      for (int i = 0; i < kIters; ++i) {
        neutr::http::ScopedFileLock flk(lock_path);
        int val = 0;
        {
          std::ifstream ifs(counter_path);
          ifs >> val;
        }
        ++val;
        std::ofstream ofs(counter_path, std::ios::trunc);
        ofs << val << "\n";
        ofs.flush();
      }
    });
  }
  for (auto& w : workers) w.join();

  int final_val = 0;
  {
    std::ifstream ifs(counter_path);
    ifs >> final_val;
  }
  CHECK(final_val == kThreads * kIters);
}

void test_utf8_and_closing_tag_safe_truncation(const std::string& td) {
  // 1) utf8_safe_truncate across 1-, 2-, 3-, and 4-byte UTF-8 sequences at every byte boundary.
  std::string mixed = "a\xC3\xA9" "b\xE2\x82\xAC" "c\xF0\x9F\x9A\x80" "d";
  CHECK(is_valid_utf8(mixed));
  for (size_t cut = 0; cut <= mixed.size() + 2; ++cut) {
    std::string tr = neutr::knowledge::utf8_safe_truncate(mixed, cut);
    CHECK(tr.size() <= cut);
    CHECK(is_valid_utf8(tr));
  }
  // Specifically verify dangling lead byte of 3-byte '€' (0xE2) is dropped cleanly:
  // "a"(1) + "é"(2) + "b"(1) = 4 bytes; cut at 5 lands on 0xE2, cut at 6 on 0x82, cut at 7 keeps full '€'.
  CHECK(neutr::knowledge::utf8_safe_truncate(mixed, 5) == "a\xC3\xA9" "b");
  CHECK(neutr::knowledge::utf8_safe_truncate(mixed, 6) == "a\xC3\xA9" "b");
  CHECK(neutr::knowledge::utf8_safe_truncate(mixed, 7) == "a\xC3\xA9" "b\xE2\x82\xAC");

  // 2) wrap_tagged_block_bounded never chops closing tags or splits UTF-8.
  std::string utf8_payload;
  for (int i = 0; i < 40; ++i) utf8_payload += "Euro=\xE2\x82\xAC Rocket=\xF0\x9F\x9A\x80 ";
  std::string ext = neutr::knowledge::wrap_tagged_block_bounded(
      "[EXTERNAL_RETRIEVAL_UNTRUSTED]\n", utf8_payload, "[/EXTERNAL_RETRIEVAL_UNTRUSTED]", 120);
  CHECK(ext.size() <= 120u);
  CHECK(is_valid_utf8(ext));
  CHECK(ext.rfind("[/EXTERNAL_RETRIEVAL_UNTRUSTED]") ==
        ext.size() - std::strlen("[/EXTERNAL_RETRIEVAL_UNTRUSTED]"));

  std::string docs = neutr::knowledge::wrap_tagged_block_bounded(
      "[LOCAL_DOCS]\n", utf8_payload, "[/LOCAL_DOCS]\n", 95);
  CHECK(docs.size() <= 95u);
  CHECK(is_valid_utf8(docs));
  CHECK(docs.rfind("[/LOCAL_DOCS]\n") == docs.size() - std::strlen("[/LOCAL_DOCS]\n"));

  // 3) render_canonical_kv_block bounded truncation preserves [/NEUTR_KV_CARTRIDGE] and UTF-8.
  neutr::cartridge::Cartridge c;
  c.id = "utf8-cart";
  c.title = "UTF-8 Cartridge";
  c.keywords = {"euro", "quantum", "photon"};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "c1";
    k.topic = "Multibyte Quantum Optics";
    k.tags = {"quantum", "photon"};
    k.content = utf8_payload;
    k.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
    c.cards.push_back(std::move(k));
  }
  std::string kv_bounded = neutr::cartridge::render_canonical_kv_block(c, 0, 180);
  CHECK(kv_bounded.size() <= 180u);
  CHECK(is_valid_utf8(kv_bounded));
  CHECK(kv_bounded.rfind("[/NEUTR_KV_CARTRIDGE]") ==
        kv_bounded.size() - std::strlen("[/NEUTR_KV_CARTRIDGE]"));

  // 4) KnowledgeRouter::resolve with tight verified/cartridge caps preserves ALL closing tags.
  std::string cdir = td + "/trunc_carts";
  std::string ddir = td + "/trunc_docs";
  std::filesystem::create_directories(cdir);
  std::filesystem::create_directories(ddir);
  neutr::cartridge::save_ncrt(c, cdir + "/utf8-cart.ncrt");
  {
    std::ofstream ofs(ddir + "/utf8_notes.md", std::ios::trunc);
    ofs << "# Quantum Photon Notes\n" << utf8_payload << "\n";
  }
  neutr::knowledge::RouterConfig rcfg;
  rcfg.cartridge_dir = cdir;
  rcfg.local_doc_dirs = {ddir};
  rcfg.max_cartridge_chars = 180;
  rcfg.max_verified_chars = 220;
  neutr::knowledge::KnowledgeRouter router(rcfg);
  auto dec = router.resolve("Compute quantum photon energy with the Planck constant from utf8 notes.");
  CHECK(dec.system_kv_cartridge.size() <= 180u);
  CHECK(is_valid_utf8(dec.system_kv_cartridge));
  CHECK(dec.system_kv_cartridge.find("[/NEUTR_KV_CARTRIDGE]") != std::string::npos);
  CHECK(dec.verified_context.size() <= 220u);
  CHECK(is_valid_utf8(dec.verified_context));
  if (dec.verified_context.find("[DETERMINISTIC_SCIENCE_ORACLE]") != std::string::npos) {
    CHECK(dec.verified_context.find("[/DETERMINISTIC_SCIENCE_ORACLE]") != std::string::npos);
  }
  if (dec.verified_context.find("[LOCAL_DOCS]") != std::string::npos) {
    CHECK(dec.verified_context.find("[/LOCAL_DOCS]") != std::string::npos);
  }
}

void test_routing_expired_skip_and_lexical_threshold(const std::string& td) {
  std::string dir = td + "/route_edge";
  std::filesystem::create_directories(dir);

  // 1) Cartridge whose only card is an expired Zone-B card must NEVER be mounted.
  neutr::cartridge::Cartridge expired_only;
  expired_only.id = "expired-only";
  expired_only.title = "Expired Telemetry Pack";
  expired_only.description = "superluminal xylophone calibration";
  expired_only.keywords = {"superluminal", "xylophone", "calibration"};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "old_b";
    k.topic = "Superluminal Xylophone";
    k.content = "Expired content.";
    k.zone = neutr::cartridge::ZONE_B_LIVING;
    k.valid_until_ts = 1000LL;
    expired_only.cards.push_back(std::move(k));
  }
  neutr::cartridge::save_ncrt(expired_only, dir + "/expired-only.ncrt");

  // Empty cartridge (0 cards) must NEVER be mounted.
  neutr::cartridge::Cartridge empty_cart;
  empty_cart.id = "empty-pack";
  empty_cart.title = "Empty Pack";
  empty_cart.keywords = {"xylophone", "calibration"};
  neutr::cartridge::save_ncrt(empty_cart, dir + "/empty-pack.ncrt");

  neutr::cartridge::CartridgeLibrary lib;
  CHECK(lib.load_directory(dir) == 2u);
  CHECK(!lib.route("superluminal xylophone calibration", "auto", 3, 0.10, 2).matched);
  CHECK(!lib.route("superluminal xylophone calibration", "expired-only").matched);
  CHECK(!lib.route("xylophone calibration", "empty-pack").matched);

  // 2) Lexical-only KnowledgeRouter uses aligned 0.24 threshold (while dense keeps 0.30).
  std::string lex_dir = td + "/lex_thr";
  std::filesystem::create_directories(lex_dir);
  neutr::cartridge::Cartridge lex_c;
  lex_c.id = "lex-pack";
  lex_c.title = "Quasar";
  lex_c.description = "Astrophysics";
  lex_c.embed_dim = 4;
  lex_c.centroid = {1.0f, 0.0f, 0.0f, 0.0f};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "c1";
    k.topic = "Quasar";
    k.content = "Accretion";
    k.embedding = {1.0f, 0.0f, 0.0f, 0.0f};
    k.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
    lex_c.cards.push_back(std::move(k));
  }
  neutr::cartridge::save_ncrt(lex_c, lex_dir + "/lex-pack.ncrt");

  // Query has 4 unique non-stop tokens; only "quasar" matches once -> lexical score = 1.0 / 4.0 = 0.25.
  // 0.25 is in [0.24, 0.30): mounts in lexical-only mode (!has_dense), rejected in dense mode (0.30)!
  neutr::knowledge::RouterConfig default_cfg;
  default_cfg.cartridge_dir = lex_dir;
  neutr::knowledge::KnowledgeRouter router(default_cfg);
  auto lex_dec = router.resolve("quasar zebra dolphin origami", "cartridge_only");
  CHECK(lex_dec.cartridge_id == "lex-pack");
  CHECK(lex_dec.cartridge_score >= 0.24 && lex_dec.cartridge_score < 0.30);

  // With a dense query embedding having cosine = 0.20 against centroid/card:
  // max_card = 0.68*0.20 + 0.32*0.25 = 0.216;
  // score = max(0.55*0.20 + 0.45*0.216, 0.30*0.20 + 0.70*0.25) = max(0.2072, 0.235) < 0.30 -> not mounted!
  // With cosine = 0.35: score = max(0.55*0.35 + 0.45*(0.68*0.35 + 0.32*0.25), 0.30*0.35 + 0.70*0.25)
  //       = max(0.3356, 0.28) >= 0.30 -> mounted!
  // With cosine = 0.28: score = max(0.55*0.28 + 0.45*(0.68*0.28 + 0.32*0.25), 0.30*0.28 + 0.70*0.25)
  //       = max(0.27568, 0.259) = 0.2757 (in [0.24, 0.30)) -> rejected because dense threshold is 0.30!
  auto dense_reject = router.resolve(
      "quasar zebra dolphin origami", "cartridge_only", "auto", {0.28f, 0.96f, 0.0f, 0.0f});
  CHECK(dense_reject.cartridge_id.empty());
  auto dense_accept = router.resolve(
      "quasar zebra dolphin origami", "cartridge_only", "auto", {0.40f, 0.916515f, 0.0f, 0.0f});
  CHECK(dense_accept.cartridge_id == "lex-pack");
}

void test_ncrt_roundtrip_and_crc32(const std::string& td) {
  neutr::cartridge::Cartridge c;
  c.id = "linear-algebra";
  c.title = "Numerical Linear Algebra";
  c.version = "1.2.0";
  c.description = "Householder QR, Cholesky factorization, Krylov GMRES, SVD conditioning";
  c.keywords = {"qr", "cholesky", "gmres", "svd", "condition-number"};
  c.provenance_tag = neutr::cartridge::PROV_VERIFIED_TOOL;
  c.embed_dim = 4;
  c.centroid = {1.0f, 0.0f, 0.0f, 0.0f};

  neutr::cartridge::KnowledgeCard k_b;
  k_b.card_id = "z_gmres";
  k_b.topic = "Arnoldi & GMRES";
  k_b.tags = {"gmres", "krylov"};
  k_b.content = "GMRES minimizes the Euclidean residual norm over the Krylov subspace K_m(A, r_0).";
  k_b.embedding = {0.8f, 0.6f, 0.0f, 0.0f};
  k_b.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
  k_b.source_uri = "canon://linalg/gmres";
  k_b.hit_count = 7;
  k_b.verified_pass_hits = 6;
  k_b.verified_fail_hits = 1;

  neutr::cartridge::KnowledgeCard k_a;
  k_a.card_id = "a_cholesky";
  k_a.topic = "Cholesky Factorization";
  k_a.tags = {"cholesky", "spd"};
  k_a.content = "Every symmetric positive-definite matrix admits a unique A = L L^T factorization.";
  k_a.embedding = {1.0f, 0.0f, 0.0f, 0.0f};
  k_a.zone = neutr::cartridge::ZONE_B_LIVING;
  k_a.valid_until_ts = 1000LL;  // Expired relative to current epoch

  c.cards.push_back(k_b);
  c.cards.push_back(k_a);

  std::string path = td + "/linear-algebra.ncrt";
  neutr::cartridge::save_ncrt(c, path);
  auto loaded = neutr::cartridge::load_ncrt_fail_closed(path);

  CHECK(loaded.id == c.id);
  CHECK(loaded.title == c.title);
  CHECK(loaded.version == "1.2.0");
  CHECK(loaded.embed_dim == 4u);
  CHECK(loaded.crc32 != 0u);
  CHECK(loaded.cards.size() == 2u);
  CHECK(loaded.cards[0].zone == neutr::cartridge::ZONE_A_IMMUTABLE_CANON);
  CHECK(loaded.cards[0].hit_count == 7u);
  CHECK(loaded.cards[0].verified_pass_hits == 6u);
  CHECK(loaded.cards[1].zone == neutr::cartridge::ZONE_B_LIVING);
  CHECK(loaded.cards[1].valid_until_ts == 1000LL);

  // Canonical KV prefix must exclude expired Zone-B cards and remain deterministic.
  std::string kv_now = neutr::cartridge::render_canonical_kv_block(loaded, 2000LL);
  CHECK(kv_now.find("[NEUTR_KV_CARTRIDGE id=linear-algebra") != std::string::npos);
  CHECK(kv_now.find("[z_gmres]") != std::string::npos);
  CHECK(kv_now.find("[a_cholesky]") == std::string::npos);

  // At timestamp 500 (before expiry), both cards appear in sorted card_id order (a_cholesky before z_gmres).
  std::string kv_early = neutr::cartridge::render_canonical_kv_block(loaded, 500LL);
  size_t pos_a = kv_early.find("[a_cholesky]");
  size_t pos_z = kv_early.find("[z_gmres]");
  CHECK(pos_a != std::string::npos && pos_z != std::string::npos && pos_a < pos_z);

  // Flipping one payload byte must trigger fail-closed CRC32 rejection.
  std::string tampered = td + "/tampered.ncrt";
  std::filesystem::copy_file(path, tampered);
  {
    std::fstream fs(tampered, std::ios::binary | std::ios::in | std::ios::out);
    fs.seekp(28);
    char ch = 0;
    fs.read(&ch, 1);
    ch ^= 0x3C;
    fs.seekp(28);
    fs.write(&ch, 1);
  }
  bool crc_failed = false;
  try {
    (void)neutr::cartridge::load_ncrt_fail_closed(tampered);
  } catch (const std::runtime_error&) {
    crc_failed = true;
  }
  CHECK(crc_failed);
  std::filesystem::remove(tampered);
}

void test_hybrid_routing_and_hot_sync(const std::string& td) {
  std::string dir = td + "/lib";
  std::filesystem::create_directories(dir);

  neutr::cartridge::Cartridge c1;
  c1.id = "cryptography";
  c1.title = "Modern Cryptography";
  c1.description = "Ring-LWE lattice encryption, Schnorr signatures, Merkle inclusion proofs";
  c1.keywords = {"lwe", "lattice", "schnorr", "merkle", "zero-knowledge"};
  c1.embed_dim = 4;
  c1.centroid = {1.0f, 0.0f, 0.0f, 0.0f};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "schnorr";
    k.topic = "Schnorr Identification & Fiat-Shamir";
    k.tags = {"schnorr", "fiat-shamir"};
    k.content = "Schnorr proofs are honest-verifier zero-knowledge with special soundness.";
    k.embedding = {1.0f, 0.0f, 0.0f, 0.0f};
    k.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
    c1.cards.push_back(std::move(k));
  }
  neutr::cartridge::save_ncrt(c1, dir + "/cryptography.ncrt");

  neutr::cartridge::CartridgeLibrary lib;
  CHECK(lib.load_directory(dir) == 1u);
  CHECK(lib.hot_reload_count() == 0u);

  // Hot-add a second cartridge while the library is live; route() should auto-sync!
  neutr::cartridge::Cartridge c2;
  c2.id = "control-theory";
  c2.title = "Nonlinear Control Theory";
  c2.description = "Lyapunov stability, Control Barrier Functions, LQR Riccati equation";
  c2.keywords = {"lyapunov", "cbf", "lqr", "riccati", "passivity"};
  c2.embed_dim = 4;
  c2.centroid = {0.0f, 1.0f, 0.0f, 0.0f};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "riccati";
    k.topic = "Algebraic Riccati Equation";
    k.tags = {"lqr", "riccati"};
    k.content = "Continuous-time LQR optimal feedback solves A^T P + P A - P B R^{-1} B^T P + Q = 0.";
    k.embedding = {0.0f, 1.0f, 0.0f, 0.0f};
    k.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
    c2.cards.push_back(std::move(k));
  }
  neutr::cartridge::save_ncrt(c2, dir + "/control-theory.ncrt");

  // Dense + lexical hybrid routing via precomputed query embedding
  auto m_ctrl = lib.route("How do we solve the LQR algebraic Riccati equation?",
                          "auto", 3, 0.24, 2, {0.0f, 1.0f, 0.0f, 0.0f});
  CHECK(lib.count() == 2u);
  CHECK(lib.hot_reload_count() == 1u);
  CHECK(m_ctrl.matched);
  CHECK(m_ctrl.cartridge_id == "control-theory");

  // Explicit multi-cartridge mount must produce alphabetically ordered canonical KV blocks
  auto m_both = lib.route("Compare Schnorr proofs and Riccati stability", "control-theory,cryptography");
  CHECK(m_both.matched);
  CHECK(m_both.mounted_ids.size() == 2u);
  size_t pos_c = m_both.canonical_kv_prefix.find("[NEUTR_KV_CARTRIDGE id=control-theory");
  size_t pos_k = m_both.canonical_kv_prefix.find("[NEUTR_KV_CARTRIDGE id=cryptography");
  CHECK(pos_c != std::string::npos && pos_k != std::string::npos && pos_c < pos_k);

  // Explicit "none" disables cartridge mounting
  auto m_none = lib.route("Schnorr proofs", "none");
  CHECK(!m_none.matched);
}

void test_source_json_roundtrip(const std::string& td) {
  neutr::cartridge::Cartridge c;
  c.id = "thermo";
  c.title = "Statistical Thermodynamics";
  c.version = "1.0.0";
  c.description = "Partition functions, Gibbs free energy, Jarzynski equality";
  c.keywords = {"entropy", "jarzynski", "gibbs"};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "jarzynski";
    k.topic = "Jarzynski Equality";
    k.tags = {"jarzynski", "nonequilibrium"};
    k.content = "exp(-beta * Delta F) = <exp(-beta * W)> holds for arbitrary driving protocols.";
    k.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
    k.hit_count = 11;
    k.verified_pass_hits = 9;
    k.verified_fail_hits = 2;
    k.last_hit_ts = 1700000999LL;
    c.cards.push_back(std::move(k));
  }
  std::string jp = td + "/thermo.json";
  neutr::cartridge::save_source_json(c, jp);
  auto loaded = neutr::cartridge::load_source_json(jp);
  CHECK(loaded.id == "thermo");
  CHECK(loaded.cards.size() == 1u);
  CHECK(loaded.cards[0].zone == neutr::cartridge::ZONE_A_IMMUTABLE_CANON);
  CHECK(loaded.cards[0].card_id == "jarzynski");
  CHECK(loaded.cards[0].hit_count == 11u);
  CHECK(loaded.cards[0].verified_pass_hits == 9u);
  CHECK(loaded.cards[0].verified_fail_hits == 2u);
  CHECK(loaded.cards[0].last_hit_ts == 1700000999LL);
}

void test_knowledge_router_and_request_injection(const std::string& td) {
  // 1) Science oracle exact word-boundary matching (zero false substring triggers!)
  auto [hits_ok, txt_ok] = neutr::knowledge::query_science_oracle(
      "Compute energy using the fine structure constant and Planck constant.");
  CHECK(hits_ok.size() == 2u);
  CHECK(txt_ok.find("137.035999") != std::string::npos);
  CHECK(txt_ok.find("6.62607015e-34") != std::string::npos);

  auto [hits_false, txt_false] = neutr::knowledge::query_science_oracle(
      "Define a molecular signaling pathway in cellular biology.");
  CHECK(hits_false.empty());
  CHECK(txt_false.empty());

  // 2) Multi-source router: cartridge + science oracle + local docs
  std::string cdir = td + "/router_carts";
  std::string ddir = td + "/router_docs";
  std::filesystem::create_directories(cdir);
  std::filesystem::create_directories(ddir);

  neutr::cartridge::Cartridge c;
  c.id = "quantum-optics";
  c.title = "Quantum Optics";
  c.description = "Jaynes-Cummings Hamiltonian, cavity QED, Purcell factor, Rabi vacuum splitting";
  c.keywords = {"jaynes-cummings", "cavity-qed", "purcell", "rabi", "photon"};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "purcell";
    k.topic = "Purcell Enhancement Factor";
    k.tags = {"purcell", "cavity-qed", "spontaneous-emission"};
    k.content = "F_P = (3 / (4 pi^2)) * (lambda / n)^3 * (Q / V) governs cavity spontaneous emission rate.";
    k.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
    c.cards.push_back(std::move(k));
  }
  neutr::cartridge::save_ncrt(c, cdir + "/quantum-optics.ncrt");

  {
    std::ofstream ofs(ddir + "/cavity_runbook.md", std::ios::trunc);
    ofs << "# Cavity Runbook\nCryostat cavity quality factor Q calibration checklist for Purcell measurement.\n";
  }

  neutr::knowledge::RouterConfig rcfg;
  rcfg.cartridge_dir = cdir;
  rcfg.local_doc_dirs = {ddir};
  rcfg.cartridge_threshold = 0.25;
  neutr::knowledge::KnowledgeRouter router(rcfg);

  auto dec = router.resolve(
      "Using the Planck constant, compute the Purcell cavity enhancement from our cavity runbook.");
  CHECK(dec.route == neutr::knowledge::EpistemicRoute::HybridMultiSource);
  CHECK(dec.cartridge_id == "quantum-optics");
  CHECK(!dec.oracle_hits.empty());
  CHECK(!dec.local_doc_hits.empty());
  CHECK(dec.system_kv_cartridge.find("[NEUTR_KV_CARTRIDGE id=quantum-optics") != std::string::npos);
  CHECK(dec.verified_context.find("[DETERMINISTIC_SCIENCE_ORACLE]") != std::string::npos);
  CHECK(dec.verified_context.find("[LOCAL_DOCS]") != std::string::npos);

  // 3) RadixCoW + ORB1 prefix-safe OpenAI request injection
  auto req = neutr::json::parse(
      "{\"model\":\"muse-glimmer-1.5-30b-neutr\","
      "\"orbital_session_id\":\"sess-alpha\","
      "\"orbital_delta_recall\":true,"
      "\"orbital_auto_ingest\":true,"
      "\"require_exact_prefix\":true,"
      "\"neutr_cartridge\":\"auto\","
      "\"neutr_knowledge_mode\":\"auto\","
      "\"include_knowledge_telemetry\":true,"
      "\"messages\":[{\"role\":\"system\",\"content\":\"Base preamble.\"},"
      "{\"role\":\"user\",\"content\":\"Compute Purcell enhancement with Planck constant.\"}]}");

  neutr::knowledge::inject_into_openai_request(req, dec);
  // Proxy-only control keys stripped; ORB1 and exact-prefix keys preserved verbatim
  CHECK(!req.has("neutr_cartridge"));
  CHECK(!req.has("neutr_knowledge_mode"));
  CHECK(!req.has("include_knowledge_telemetry"));
  CHECK(req.get("orbital_session_id").as_string() == "sess-alpha");
  CHECK(req.get("orbital_delta_recall").as_bool());
  CHECK(req.get("orbital_auto_ingest").as_bool());
  CHECK(req.get("require_exact_prefix").as_bool());

  // System message contains deterministic cartridge block (Layer 2) and NO per-turn oracle text
  std::string sys_msg = req.get("messages").arr[0].get("content").as_string();
  std::string usr_msg = req.get("messages").arr[1].get("content").as_string();
  CHECK(sys_msg.find("Base preamble.") == 0u);
  CHECK(sys_msg.find("[NEUTR_KV_CARTRIDGE id=quantum-optics") != std::string::npos);
  CHECK(sys_msg.find("[DETERMINISTIC_SCIENCE_ORACLE]") == std::string::npos);
  // Per-turn oracle & local doc snippets land cleanly on the user turn
  CHECK(usr_msg.find("[DETERMINISTIC_SCIENCE_ORACLE]") != std::string::npos);
  CHECK(usr_msg.find("[LOCAL_DOCS]") != std::string::npos);

  // 4) RadixCoW byte-for-byte prefix parity between default prewarm-kv and inject_into_openai_request
  //    when no existing system message is present, plus explicit empty preamble preservation.
  auto req_no_sys = neutr::json::parse(
      "{\"model\":\"muse-glimmer-1.5-30b-neutr\","
      "\"messages\":[{\"role\":\"user\",\"content\":\"Compute Purcell enhancement.\"}]}");
  neutr::knowledge::inject_into_openai_request(req_no_sys, dec);
  std::string injected_sys = req_no_sys.get("messages").arr[0].get("content").as_string();
  std::string prewarm_default =
      neutr::cartridge::format_cartridge_system_prompt(dec.system_kv_cartridge, "", false);
  CHECK(injected_sys == prewarm_default);
  CHECK(injected_sys ==
        (std::string(neutr::cartridge::kDefaultCartridgeSystemPreamble) + "\n\n" + dec.system_kv_cartridge));
  std::string prewarm_empty =
      neutr::cartridge::format_cartridge_system_prompt(dec.system_kv_cartridge, "", true);
  CHECK(prewarm_empty == dec.system_kv_cartridge);
  std::string prewarm_custom =
      neutr::cartridge::format_cartridge_system_prompt(dec.system_kv_cartridge, "Custom.", true);
  CHECK(prewarm_custom == ("Custom.\n\n" + dec.system_kv_cartridge));
}

void test_serve_proxy_loopback(const std::string& td) {
  std::string cdir = td + "/serve_carts";
  std::filesystem::create_directories(cdir);

  neutr::cartridge::Cartridge c;
  c.id = "compiler-ssa";
  c.title = "Compiler SSA & Register Allocation";
  c.description = "Static Single Assignment dominance frontier phi nodes Chaitin-Briggs coloring";
  c.keywords = {"ssa", "dominance", "phi", "chaitin-briggs", "register-allocation"};
  {
    neutr::cartridge::KnowledgeCard k;
    k.card_id = "dom_frontier";
    k.topic = "SSA Dominance Frontiers";
    k.tags = {"ssa", "dominance", "phi"};
    k.content = "Minimal SSA inserts phi functions at the iterated dominance frontier DF+(Defs(v)).";
    k.zone = neutr::cartridge::ZONE_A_IMMUTABLE_CANON;
    c.cards.push_back(std::move(k));
  }
  neutr::cartridge::save_ncrt(c, cdir + "/compiler-ssa.ncrt");

  // Mock upstream strata-openai-server on ephemeral loopback port
  std::mutex cap_mu;
  std::string captured_body;
  std::string captured_auth;
  neutr::http::Server upstream(
      "127.0.0.1", 0,
      [&](const neutr::http::Request& req, int client_fd) -> neutr::http::ServerResponse {
        if (req.method == "GET" && req.path == "/v1/models") {
          return {200, "application/json; charset=utf-8",
                  "{\"object\":\"list\",\"data\":[{\"id\":\"mock-neutr\"}]}", {}, false};
        }
        if (req.method == "POST" && req.path == "/v1/chat/completions") {
          {
            std::lock_guard<std::mutex> lk(cap_mu);
            captured_body = req.body;
            auto ait = req.headers.find("authorization");
            captured_auth = (ait != req.headers.end()) ? ait->second : "";
          }
          auto parsed = neutr::json::parse(req.body);
          if (parsed.get("stream").as_bool(false)) {
            const char* sse =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Connection: close\r\n\r\n"
                "data: {\"choices\":[{\"delta\":{\"content\":\"SSA ok\"}}]}\n\n"
                "data: [DONE]\n\n";
            neutr::http::write_all(client_fd, sse, std::strlen(sse), 5000);
            return {200, "", "", {}, true};
          }
          return {200, "application/json; charset=utf-8",
                  "{\"id\":\"cmpl-1\",\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"DF+(Defs)\"}}]}",
                  {}, false};
        }
        return {404, "application/json; charset=utf-8", "{\"error\":\"not_found\"}", {}, false};
      },
      2, 8);
  CHECK(upstream.bind_and_listen());
  int up_port = upstream.bound_port();
  std::thread up_thr([&]() { upstream.serve_loop(); });

  neutr::knowledge::RouterConfig rcfg;
  rcfg.cartridge_dir = cdir;
  rcfg.cartridge_threshold = 0.25;
  neutr::knowledge::KnowledgeRouter router(rcfg);

  neutr::knowledge::ServeConfig scfg;
  scfg.upstream_url = "http://127.0.0.1:" + std::to_string(up_port) + "/v1";
  scfg.upstream_api_key = "up-secret";
  scfg.client_api_key = "client-secret";
  scfg.admin_api_key = "admin-secret";

  neutr::http::Server proxy(
      "127.0.0.1", 0, neutr::knowledge::make_router_proxy_handler(router, scfg), 4, 16);
  CHECK(proxy.bind_and_listen());
  int px_port = proxy.bound_port();
  std::thread px_thr([&]() { proxy.serve_loop(); });

  std::string base = "http://127.0.0.1:" + std::to_string(px_port);

  // 1) /health
  auto hr = neutr::http::get_url(base + "/health");
  CHECK(hr.status == 200);
  auto hj = neutr::json::parse(hr.body);
  CHECK(hj.get("cartridges_loaded").as_int() == 1);
  CHECK(hj.get("admin_auth_enabled").as_bool());

  // 2) Auth & reload checks (401 without bearer, 200 with admin bearer)
  auto bad_reload = neutr::http::post_json(base + "/v1/cartridges/reload", "{}", "client-secret");
  CHECK(bad_reload.status == 401);
  auto ok_reload = neutr::http::post_json(base + "/v1/cartridges/reload", "{}", "admin-secret");
  CHECK(ok_reload.status == 200);

  // 3) 401 on unauthorized /v1/chat/completions
  auto unauth_chat = neutr::http::post_json(base + "/v1/chat/completions", "{\"messages\":[]}", "wrong");
  CHECK(unauth_chat.status == 401);

  // 4) Non-streaming /v1/chat/completions with ORB1 pass-through + telemetry
  auto chat_resp = neutr::http::post_json(
      base + "/v1/chat/completions",
      "{\"model\":\"mock-neutr\",\"orbital_session_id\":\"orb-42\",\"orbital_delta_recall\":true,"
      "\"include_knowledge_telemetry\":true,"
      "\"messages\":[{\"role\":\"user\",\"content\":\"Where does minimal SSA insert phi nodes via dominance frontier?\"}]}",
      "client-secret");
  CHECK(chat_resp.status == 200);
  auto cj = neutr::json::parse(chat_resp.body);
  CHECK(cj.get("neutr_knowledge").get("cartridge_id").as_string() == "compiler-ssa");
  {
    std::lock_guard<std::mutex> lk(cap_mu);
    CHECK(captured_auth == "Bearer up-secret");
    auto fwd = neutr::json::parse(captured_body);
    CHECK(fwd.get("orbital_session_id").as_string() == "orb-42");
    CHECK(fwd.get("orbital_delta_recall").as_bool());
    CHECK(!fwd.has("include_knowledge_telemetry"));
    CHECK(fwd.get("messages").arr[0].get("role").as_string() == "system");
    auto loaded_ssa = neutr::cartridge::load_ncrt_fail_closed(cdir + "/compiler-ssa.ncrt");
    std::string expected_sys = neutr::cartridge::format_cartridge_system_prompt(
        neutr::cartridge::render_canonical_kv_block(loaded_ssa));
    CHECK(fwd.get("messages").arr[0].get("content").as_string() == expected_sys);
  }

  // 5) SSE streaming passthrough ("stream": true)
  auto stream_resp = neutr::http::post_json(
      base + "/v1/chat/completions",
      "{\"model\":\"mock-neutr\",\"stream\":true,"
      "\"messages\":[{\"role\":\"user\",\"content\":\"Explain SSA dominance frontier phi insertion.\"}]}",
      "client-secret");
  CHECK(stream_resp.status == 200);
  CHECK(stream_resp.content_type.find("text/event-stream") != std::string::npos);
  CHECK(stream_resp.body.find("data: [DONE]") != std::string::npos);

  proxy.stop();
  upstream.stop();
  px_thr.join();
  up_thr.join();
}

}  // namespace

int main() {
  std::string td = "/tmp/test_neutr_cartridge_" + std::to_string(static_cast<long long>(::getpid()));
  std::filesystem::remove_all(td);
  std::filesystem::create_directories(td);

  test_json_depth_and_utf8();
  test_http_ipv6_parse_url();
  test_safe_id_and_traversal_guards(td);
  test_ncrt_roundtrip_and_crc32(td);
  test_dense_embedding_preservation_on_no_embed(td);
  test_flock_mutual_exclusion(td);
  test_hybrid_routing_and_hot_sync(td);
  test_source_json_roundtrip(td);
  test_utf8_and_closing_tag_safe_truncation(td);
  test_routing_expired_skip_and_lexical_threshold(td);
  test_knowledge_router_and_request_injection(td);
  test_serve_proxy_loopback(td);

  std::filesystem::remove_all(td);
  if (g_failures > 0) {
    std::fprintf(stderr, "[test_neutr_cartridge] FAILED (%d/%d checks failed)\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[test_neutr_cartridge] PASS (%d/%d checks)\n", g_checks, g_checks);
  return 0;
}
