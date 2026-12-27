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

  // Surrogate pair & escape roundtrip
  auto v = neutr::json::parse("{\"k\":\"line1\\nline2\",\"n\":42,\"f\":3.5,\"ok\":true}");
  CHECK(v.is_object());
  CHECK(v.get("k").as_string() == "line1\nline2");
  CHECK(v.get("n").as_int() == 42);
  CHECK(std::fabs(v.get("f").as_double() - 3.5) < 1e-9);
  CHECK(v.get("ok").as_bool());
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
    c.cards.push_back(std::move(k));
  }
  std::string jp = td + "/thermo.json";
  neutr::cartridge::save_source_json(c, jp);
  auto loaded = neutr::cartridge::load_source_json(jp);
  CHECK(loaded.id == "thermo");
  CHECK(loaded.cards.size() == 1u);
  CHECK(loaded.cards[0].zone == neutr::cartridge::ZONE_A_IMMUTABLE_CANON);
  CHECK(loaded.cards[0].card_id == "jarzynski");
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
    CHECK(fwd.get("messages").arr[0].get("content").as_string().find("[NEUTR_KV_CARTRIDGE id=compiler-ssa") !=
          std::string::npos);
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
  test_ncrt_roundtrip_and_crc32(td);
  test_hybrid_routing_and_hot_sync(td);
  test_source_json_roundtrip(td);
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
