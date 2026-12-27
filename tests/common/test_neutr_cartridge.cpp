// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_neutr_cartridge.cpp -- Host Unit Tests for NeuTR Knowledge Cartridges
// =============================================================================

#include "neutr_cartridge.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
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

}  // namespace

int main() {
  std::string td = "/tmp/test_neutr_cartridge_" + std::to_string(static_cast<long long>(::getpid()));
  std::filesystem::remove_all(td);
  std::filesystem::create_directories(td);

  test_json_depth_and_utf8();
  test_ncrt_roundtrip_and_crc32(td);
  test_hybrid_routing_and_hot_sync(td);
  test_source_json_roundtrip(td);

  std::filesystem::remove_all(td);
  if (g_failures > 0) {
    std::fprintf(stderr, "[test_neutr_cartridge] FAILED (%d/%d checks failed)\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[test_neutr_cartridge] PASS (%d/%d checks)\n", g_checks, g_checks);
  return 0;
}
