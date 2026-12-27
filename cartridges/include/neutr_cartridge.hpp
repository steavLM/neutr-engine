// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// Standalone Native C++20 NeuTR Knowledge Cartridge Engine (zero Python, zero external libs).
//
// Binary Cartridge Format (.ncrt, Magic "NCRT0002", IEEE 802.3 CRC32 fail-closed):
//   - Compact binary pack holding cartridge metadata, optional L2-normalized dense centroid,
//     structured domain knowledge cards + per-card embeddings, Zone-A/Zone-B governance
//     (Zone-A immutable canon vs. Zone-B TTL-expirable, lift-prunable living cards),
//     NEUTRPRV v2 provenance tag (default PROV_VERIFIED_TOOL = 1), and telemetry counters.
//   - Sub-millisecond Hybrid Router (dense cosine + BM25-like lexical scoring) with automatic
//     zero-network lexical fallback when no embedding server is configured.
//   - Deterministic, score-free canonical KV prefix rendering (`[NEUTR_KV_CARTRIDGE ...]`)
//     designed to hit NeuTR Engine's RadixCoW GPU/RAM/NVMe prefix cache (`POST /v1/prefill`).
//   - Thread-safe, zero-restart directory hot-sync via `std::shared_mutex`.

#include "neutr_cartridge_http.hpp"
#include "neutr_cartridge_json.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace neutr {
namespace cartridge {

// Shared default system preamble used by both `prewarm-kv` and `inject_into_openai_request`
// so default KV pre-warming and `neutr-cartridge serve` produce a byte-identical RadixCoW prefix.
inline constexpr const char* kDefaultCartridgeSystemPreamble =
    "You are a precise technical assistant. Ground factual answers in the mounted knowledge cartridge below.";

// Validate cartridge IDs and card IDs against path traversal and control/whitespace injection.
// Allows [A-Za-z0-9._-] with non-leading '.', no "..", and length 1..128.
inline bool is_safe_id(const std::string& id) {
  if (id.empty() || id.size() > 128) return false;
  if (id.front() == '.') return false;
  if (id.find("..") != std::string::npos) return false;
  for (unsigned char c : id) {
    bool ok = (c >= 'A' && c <= 'Z') ||
              (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') ||
              c == '.' || c == '_' || c == '-';
    if (!ok) return false;
  }
  return true;
}

inline void require_safe_id(const std::string& id, const char* label) {
  if (!is_safe_id(id)) {
    throw std::runtime_error(
        std::string("Unsafe ") + (label ? label : "id") +
        " (must match [A-Za-z0-9._-], non-leading '.', no '..', len 1..128): '" + id + "'");
  }
}

// Truncate UTF-8 text to at most max_bytes without ever splitting a multi-byte UTF-8 sequence.
inline std::string utf8_safe_truncate(const std::string& s, size_t max_bytes) {
  if (s.size() <= max_bytes) return s;
  if (max_bytes == 0) return "";
  size_t n = max_bytes;
  while (n > 0 && (static_cast<unsigned char>(s[n - 1]) & 0xC0u) == 0x80u) {
    --n;
  }
  if (n == 0) return "";
  unsigned char lead = static_cast<unsigned char>(s[n - 1]);
  size_t seq_len = 1;
  if ((lead & 0x80u) == 0x00u) seq_len = 1;
  else if ((lead & 0xE0u) == 0xC0u) seq_len = 2;
  else if ((lead & 0xF0u) == 0xE0u) seq_len = 3;
  else if ((lead & 0xF8u) == 0xF0u) seq_len = 4;
  else return s.substr(0, n - 1);
  if ((n - 1) + seq_len <= max_bytes) {
    return s.substr(0, (n - 1) + seq_len);
  }
  return s.substr(0, n - 1);
}

// Assemble system message content from an optional preamble and a canonical KV cartridge block.
// When preamble_explicit is false, uses kDefaultCartridgeSystemPreamble.
// When preamble_explicit is true and system_preamble is empty, emits kv_block verbatim.
inline std::string format_cartridge_system_prompt(
    const std::string& kv_block,
    const std::string& system_preamble = "",
    bool preamble_explicit = false) {
  const std::string preamble = preamble_explicit
      ? system_preamble
      : std::string(kDefaultCartridgeSystemPreamble);
  if (kv_block.empty()) return preamble;
  return preamble.empty() ? kv_block : (preamble + "\n\n" + kv_block);
}

// IEEE 802.3 CRC32 (matches zlib.crc32 and NeuTR NEUTRPRV binary integrity checks).
inline uint32_t ieee_crc32(const void* data, size_t len, uint32_t seed = 0u) {
  static const std::array<uint32_t, 256> table = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  uint32_t crc = ~seed;
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  }
  return ~crc;
}

// NEUTRPRV v2 6-tag token provenance taxonomy (mirrors NeuTR Engine provenance attention).
enum ProvenanceTag : uint8_t {
  PROV_SYSTEM             = 0,
  PROV_VERIFIED_TOOL      = 1,
  PROV_UNTRUSTED_EXTERNAL = 2,
  PROV_PRIOR_SELF         = 3,
  PROV_CURRENT_SELF       = 4,
  PROV_RECALLED_STALE_KV  = 5
};

inline const char* provenance_tag_name(uint8_t tag) {
  switch (tag) {
    case PROV_SYSTEM:             return "PROV_SYSTEM";
    case PROV_VERIFIED_TOOL:      return "PROV_VERIFIED_TOOL";
    case PROV_UNTRUSTED_EXTERNAL: return "PROV_UNTRUSTED_EXTERNAL";
    case PROV_PRIOR_SELF:         return "PROV_PRIOR_SELF";
    case PROV_CURRENT_SELF:       return "PROV_CURRENT_SELF";
    case PROV_RECALLED_STALE_KV:  return "PROV_RECALLED_STALE_KV";
    default:                      return "PROV_UNKNOWN";
  }
}

// Two-zone knowledge governance:
//   Zone A (0): Human-curated immutable canon. Automated upserts cannot overwrite a Zone-A
//               card (they emit a `.proposal.json` sidecar instead), and TTL/low-lift pruning
//               always skips Zone-A cards.
//   Zone B (1): Living operational cards with optional Unix-epoch TTL and lift telemetry.
enum CardZone : uint8_t {
  ZONE_A_IMMUTABLE_CANON = 0,
  ZONE_B_LIVING          = 1
};

struct KnowledgeCard {
  std::string card_id;
  std::string topic;
  std::vector<std::string> tags;
  std::string content;
  std::vector<float> embedding;  // L2-normalized [embed_dim], empty if lexical-only
  uint8_t zone = ZONE_B_LIVING;
  int64_t valid_until_ts = 0;    // 0 = timeless; nonzero = Unix epoch TTL expiry (Zone B only)
  std::string source_uri;        // Optional provenance URI (e.g. "doc://spec/v1")
  uint32_t hit_count = 0;
  uint32_t verified_pass_hits = 0;
  uint32_t verified_fail_hits = 0;
  int64_t last_hit_ts = 0;       // Optional JSON telemetry timestamp (not part of NCRT0002 wire header)
};

struct Cartridge {
  std::string id;
  std::string title;
  std::string version = "1.0.0";
  std::string description;
  std::vector<std::string> keywords;
  uint8_t provenance_tag = PROV_VERIFIED_TOOL;
  uint32_t embed_dim = 0;
  uint32_t crc32 = 0;
  std::vector<float> centroid;  // L2-normalized [embed_dim]
  std::vector<KnowledgeCard> cards;
  std::string source_file;
};

struct RouteMatch {
  bool matched = false;
  std::string cartridge_id;              // Top-scoring mounted cartridge
  std::string cartridge_title;
  double cartridge_score = 0.0;
  std::vector<std::string> mounted_ids;  // All mounted cartridges (1..max_cartridges)
  std::vector<double> mounted_scores;
  uint8_t provenance_tag = PROV_VERIFIED_TOOL;
  std::vector<std::string> card_ids;     // "cartridge_id:card_id" pairs
  std::string canonical_kv_prefix;       // Deterministic, score-free system-boundary KV block
  std::string injected_context;          // Query-ranked compact excerpt for inspection/RAG
  double elapsed_ms = 0.0;
};

inline bool is_card_expired(const KnowledgeCard& card, int64_t now_ts) {
  return (card.zone != ZONE_A_IMMUTABLE_CANON) &&
         (card.valid_until_ts > 0) &&
         (card.valid_until_ts < now_ts);
}

// Render 100% deterministic, score-free canonical KV block for a cartridge (sorted by card_id).
// Score-free formatting guarantees byte-identical system prefixes across distinct user queries,
// enabling zero-prefill RadixCoW GPU/RAM/NVMe prefix-cache hits on NeuTR Engine.
// When max_bytes > 0, truncates the inner payload on a UTF-8 boundary BEFORE appending the
// closing [/NEUTR_KV_CARTRIDGE] tag so the closing fence is never chopped.
inline std::string render_canonical_kv_block(
    const Cartridge& c, int64_t now_ts = 0, size_t max_bytes = 0) {
  if (now_ts <= 0) now_ts = static_cast<int64_t>(std::time(nullptr));
  std::vector<const KnowledgeCard*> sorted_cards;
  sorted_cards.reserve(c.cards.size());
  for (const auto& card : c.cards) {
    if (!is_card_expired(card, now_ts)) sorted_cards.push_back(&card);
  }
  std::sort(sorted_cards.begin(), sorted_cards.end(),
            [](const KnowledgeCard* a, const KnowledgeCard* b) { return a->card_id < b->card_id; });

  char crc_buf[16];
  std::snprintf(crc_buf, sizeof(crc_buf), "%08x", c.crc32);
  std::ostringstream hdr;
  hdr << "[NEUTR_KV_CARTRIDGE id=" << c.id << " ver=" << c.version
      << " crc=0x" << crc_buf << " title=\"" << c.title << "\"]\n";
  std::string open_tag = hdr.str();
  const std::string close_tag = "[/NEUTR_KV_CARTRIDGE]";

  std::ostringstream body;
  for (const auto* card : sorted_cards) {
    body << "## " << card->topic << " [" << card->card_id << "]\n" << card->content << "\n\n";
  }
  std::string inner = body.str();
  if (max_bytes > 0 && open_tag.size() + inner.size() + close_tag.size() > max_bytes) {
    const size_t overhead = open_tag.size() + close_tag.size();
    if (max_bytes <= overhead) {
      inner.clear();
    } else {
      size_t budget = max_bytes - overhead;
      inner = utf8_safe_truncate(inner, budget > 0 ? (budget - 1) : 0);
      if (!inner.empty() && inner.back() != '\n') inner.push_back('\n');
    }
  }
  return open_tag + inner + close_tag;
}

// ============================================================================
// Text Tokenization & Portable Vector Math Helpers
// ============================================================================
inline std::vector<std::string> tokenize_terms(const std::string& text) {
  std::vector<std::string> out;
  std::string cur;
  auto flush = [&]() {
    if (cur.size() >= 2) out.push_back(cur);
    cur.clear();
  };
  for (unsigned char c : text) {
    if (std::isalnum(c) || c == '_' || c == '-' || c == '/') {
      cur.push_back(static_cast<char>(std::tolower(c)));
    } else {
      flush();
    }
  }
  flush();
  return out;
}

inline void l2_normalize(std::vector<float>& v) {
  double s = 0.0;
  for (float x : v) s += static_cast<double>(x) * x;
  if (s > 1e-18) {
    float inv = static_cast<float>(1.0 / std::sqrt(s));
    for (float& x : v) x *= inv;
  }
}

inline double dot_product(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.empty() || a.size() != b.size()) return 0.0;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  size_t i = 0;
  const size_t n = a.size();
  for (; i + 4 <= n; i += 4) {
    s0 += static_cast<double>(a[i]) * b[i];
    s1 += static_cast<double>(a[i + 1]) * b[i + 1];
    s2 += static_cast<double>(a[i + 2]) * b[i + 2];
    s3 += static_cast<double>(a[i + 3]) * b[i + 3];
  }
  double s = (s0 + s1) + (s2 + s3);
  for (; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
  return s;
}

inline void batch_dot_f32(const float* q, const float* mat, int n_rows, int dim, float* out) {
  if (n_rows <= 0 || dim <= 0) return;
  for (int r = 0; r < n_rows; ++r) {
    const float* row = mat + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int d = 0;
    for (; d + 4 <= dim; d += 4) {
      a0 += q[d] * row[d];
      a1 += q[d + 1] * row[d + 1];
      a2 += q[d + 2] * row[d + 2];
      a3 += q[d + 3] * row[d + 3];
    }
    float s = (a0 + a1) + (a2 + a3);
    for (; d < dim; ++d) s += q[d] * row[d];
    out[r] = s;
  }
}

// Fast lexical BM25-like overlap score normalized into [0, 1].
inline double lexical_score(
    const std::vector<std::string>& q_terms,
    const std::string& doc_text,
    const std::vector<std::string>& bonus_terms = {}) {
  if (q_terms.empty()) return 0.0;
  std::map<std::string, int> tf;
  for (const auto& t : tokenize_terms(doc_text)) ++tf[t];
  for (const auto& b : bonus_terms) {
    for (const auto& t : tokenize_terms(b)) tf[t] += 3;
  }
  static const std::set<std::string> kStop = {
      "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
      "what", "how", "when", "where", "why", "who", "can", "you", "your", "our",
      "into", "onto", "about", "have", "has", "had", "not", "but", "all", "any",
      "use", "using", "make", "need", "should", "would", "could", "does", "will"
  };
  double hits = 0.0;
  double denom = 0.0;
  std::set<std::string> seen_q;
  for (const auto& qt : q_terms) {
    if (kStop.count(qt) || !seen_q.insert(qt).second) continue;
    denom += 1.0;
    auto it = tf.find(qt);
    if (it != tf.end()) {
      double f = static_cast<double>(it->second);
      hits += (f * 2.2) / (f + 1.2);
    } else if (qt.size() >= 4) {
      for (const auto& [dt, cnt] : tf) {
        (void)cnt;
        if (dt.find(qt) != std::string::npos ||
            (dt.size() >= 4 && qt.find(dt) != std::string::npos)) {
          hits += 0.65;
          break;
        }
      }
    }
  }
  if (denom < 1e-6) return 0.0;
  return std::clamp(hits / denom, 0.0, 1.0);
}

// ============================================================================
// OpenAI-Compatible Embedding Client (e.g. bge-small-en-v1.5 on /v1/embeddings)
// ============================================================================
inline std::vector<float> fetch_embedding(
    const std::string& embed_url,
    const std::string& api_key,
    const std::string& text,
    const std::string& model = "bge-small-en-v1.5",
    int timeout_sec = 5) {
  if (embed_url.empty() || text.empty()) return {};
  // Retry at a shorter cap if dense technical/math text exceeds a 512-token embedding window.
  const size_t caps[2] = {950, 520};
  for (size_t cap : caps) {
    std::string clipped = utf8_safe_truncate(text, cap);
    if (clipped.empty()) return {};
    json::Value body = json::Value::object();
    body["model"] = model;
    body["input"] = clipped;
    auto resp = http::post_json(embed_url, json::dump(body), api_key, timeout_sec);
    if (resp.status != 200 || resp.body.empty()) {
      if (text.size() <= cap) return {};
      continue;
    }
    try {
      auto d = json::parse(resp.body);
      const auto& data = d.get("data");
      if (!data.is_array() || data.arr.empty()) return {};
      const auto& emb = data.arr[0].get("embedding");
      if (!emb.is_array() || emb.arr.empty()) return {};
      std::vector<float> out;
      out.reserve(emb.arr.size());
      for (const auto& x : emb.arr) out.push_back(static_cast<float>(x.as_double(0.0)));
      l2_normalize(out);
      return out;
    } catch (...) {
      return {};
    }
  }
  return {};
}

// ============================================================================
// Binary .ncrt Serialization (Magic "NCRT0002" + IEEE 802.3 CRC32 fail-closed)
// ============================================================================
namespace detail {

inline void push_u8(std::vector<uint8_t>& buf, uint8_t v) { buf.push_back(v); }
inline void push_u32(std::vector<uint8_t>& buf, uint32_t v) {
  uint8_t b[4];
  std::memcpy(b, &v, 4);
  buf.insert(buf.end(), b, b + 4);
}
inline void push_i64(std::vector<uint8_t>& buf, int64_t v) {
  uint8_t b[8];
  std::memcpy(b, &v, 8);
  buf.insert(buf.end(), b, b + 8);
}
inline void push_str(std::vector<uint8_t>& buf, const std::string& s) {
  push_u32(buf, static_cast<uint32_t>(s.size()));
  buf.insert(buf.end(), s.begin(), s.end());
}
inline void push_str_vec(std::vector<uint8_t>& buf, const std::vector<std::string>& vs) {
  push_u32(buf, static_cast<uint32_t>(vs.size()));
  for (const auto& s : vs) push_str(buf, s);
}
inline void push_f32_vec(std::vector<uint8_t>& buf, const std::vector<float>& vf) {
  push_u32(buf, static_cast<uint32_t>(vf.size()));
  if (!vf.empty()) {
    const auto* p = reinterpret_cast<const uint8_t*>(vf.data());
    buf.insert(buf.end(), p, p + vf.size() * sizeof(float));
  }
}

struct Reader {
  const uint8_t* p = nullptr;
  size_t n = 0;
  size_t pos = 0;

  void need(size_t k) {
    if (k > n || pos > n - k) throw std::runtime_error("NCRT: truncated binary payload");
  }
  uint8_t u8() { need(1); return p[pos++]; }
  uint32_t u32() {
    need(4);
    uint32_t v = 0;
    std::memcpy(&v, p + pos, 4);
    pos += 4;
    return v;
  }
  int64_t i64() {
    need(8);
    int64_t v = 0;
    std::memcpy(&v, p + pos, 8);
    pos += 8;
    return v;
  }
  std::string str() {
    uint32_t len = u32();
    need(len);
    std::string s(reinterpret_cast<const char*>(p + pos), len);
    pos += len;
    return s;
  }
  std::vector<std::string> str_vec() {
    uint32_t cnt = u32();
    if (cnt > 1000000u) throw std::runtime_error("NCRT: string vector count exceeds bound");
    std::vector<std::string> out;
    out.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) out.push_back(str());
    return out;
  }
  std::vector<float> f32_vec() {
    uint32_t cnt = u32();
    if (cnt > 65536u) throw std::runtime_error("NCRT: embedding vector exceeds bound");
    size_t bytes = static_cast<size_t>(cnt) * sizeof(float);
    need(bytes);
    std::vector<float> out(cnt);
    if (cnt > 0) std::memcpy(out.data(), p + pos, bytes);
    pos += bytes;
    return out;
  }
};

}  // namespace detail

inline void save_ncrt(const Cartridge& c, const std::string& path) {
  require_safe_id(c.id, "cartridge.id");
  for (const auto& card : c.cards) {
    require_safe_id(card.card_id, "card_id");
  }
  std::vector<uint8_t> payload;
  payload.reserve(65536);
  detail::push_str(payload, c.id);
  detail::push_str(payload, c.title);
  detail::push_str(payload, c.version);
  detail::push_str(payload, c.description);
  detail::push_str_vec(payload, c.keywords);
  detail::push_u8(payload, c.provenance_tag);
  detail::push_u32(payload, c.embed_dim);
  detail::push_f32_vec(payload, c.centroid);
  detail::push_u32(payload, static_cast<uint32_t>(c.cards.size()));
  for (const auto& card : c.cards) {
    detail::push_str(payload, card.card_id);
    detail::push_str(payload, card.topic);
    detail::push_str_vec(payload, card.tags);
    detail::push_str(payload, card.content);
    detail::push_f32_vec(payload, card.embedding);
    detail::push_u8(payload, card.zone);
    detail::push_i64(payload, card.valid_until_ts);
    detail::push_str(payload, card.source_uri);
    detail::push_u32(payload, card.hit_count);
    detail::push_u32(payload, card.verified_pass_hits);
    detail::push_u32(payload, card.verified_fail_hits);
  }

  uint32_t crc = ieee_crc32(payload.data(), payload.size());
  uint32_t ver = 2u;
  uint64_t plen = payload.size();

  std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("NCRT: cannot write " + tmp_path);
    ofs.write("NCRT0002", 8);
    ofs.write(reinterpret_cast<const char*>(&ver), 4);
    ofs.write(reinterpret_cast<const char*>(&crc), 4);
    ofs.write(reinterpret_cast<const char*>(&plen), 8);
    ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
    if (!ofs) throw std::runtime_error("NCRT: write failed " + tmp_path);
  }
  std::filesystem::rename(tmp_path, path);
}

inline Cartridge load_ncrt_fail_closed(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("NCRT: cannot open " + path);
  char magic[8];
  uint32_t ver = 0, crc = 0;
  uint64_t plen = 0;
  ifs.read(magic, 8);
  ifs.read(reinterpret_cast<char*>(&ver), 4);
  ifs.read(reinterpret_cast<char*>(&crc), 4);
  ifs.read(reinterpret_cast<char*>(&plen), 8);
  if (!ifs || std::memcmp(magic, "NCRT0002", 8) != 0 || ver != 2u ||
      plen > 256ULL * 1024 * 1024) {
    throw std::runtime_error("NCRT: invalid header in " + path);
  }
  std::vector<uint8_t> payload(static_cast<size_t>(plen));
  ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(plen));
  if (!ifs || static_cast<uint64_t>(ifs.gcount()) != plen) {
    throw std::runtime_error("NCRT: truncated payload in " + path);
  }
  uint32_t actual_crc = ieee_crc32(payload.data(), payload.size());
  if (actual_crc != crc) {
    throw std::runtime_error("NCRT: CRC32 mismatch in " + path);
  }

  detail::Reader r{payload.data(), payload.size(), 0};
  Cartridge c;
  c.id = r.str();
  c.title = r.str();
  c.version = r.str();
  c.description = r.str();
  c.keywords = r.str_vec();
  c.provenance_tag = r.u8();
  c.embed_dim = r.u32();
  c.centroid = r.f32_vec();
  uint32_t n_cards = r.u32();
  if (n_cards > 100000u) throw std::runtime_error("NCRT: card count exceeds bound");
  c.cards.reserve(n_cards);
  for (uint32_t i = 0; i < n_cards; ++i) {
    KnowledgeCard card;
    card.card_id = r.str();
    card.topic = r.str();
    card.tags = r.str_vec();
    card.content = r.str();
    card.embedding = r.f32_vec();
    card.zone = r.u8();
    card.valid_until_ts = r.i64();
    card.source_uri = r.str();
    card.hit_count = r.u32();
    card.verified_pass_hits = r.u32();
    card.verified_fail_hits = r.u32();
    c.cards.push_back(std::move(card));
  }
  c.crc32 = actual_crc;
  c.source_file = path;
  require_safe_id(c.id, "cartridge.id");
  for (const auto& card : c.cards) {
    require_safe_id(card.card_id, "card_id");
  }
  return c;
}

// 64-bit FNV-1a hash over the embedded text fields (cartridge title, card topic, card content)
// used to ensure dense embeddings are preserved on --no-embed repacks only when card text is unchanged.
inline uint64_t card_text_hash(const std::string& cart_title, const KnowledgeCard& card) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const std::string& s) {
    for (unsigned char ch : s) {
      h ^= static_cast<uint64_t>(ch);
      h *= 1099511628211ULL;
    }
    h ^= 0xFFULL;
    h *= 1099511628211ULL;
  };
  mix(cart_title);
  mix(card.topic);
  mix(card.content);
  return h;
}

// Preserve dense embeddings from an existing valid .ncrt binary during --no-embed repacks
// (apply-telemetry, prune-low-lift, upsert). Copies per-card embeddings matched by card_id
// only when (cartridge.title, card.topic, card.content) text hash & content are unchanged,
// and recomputes the L2-normalized centroid strictly from surviving embedded cards.
inline size_t preserve_existing_embeddings(Cartridge& target, const std::string& existing_ncrt_path) {
  if (!std::filesystem::exists(existing_ncrt_path)) return 0;
  try {
    auto existing = load_ncrt_fail_closed(existing_ncrt_path);
    if (existing.embed_dim == 0) return 0;
    std::map<std::string, const KnowledgeCard*> prev_by_id;
    for (const auto& oc : existing.cards) {
      if (!oc.embedding.empty() && oc.embedding.size() == existing.embed_dim) {
        prev_by_id[oc.card_id] = &oc;
      }
    }
    std::vector<float> sum_vec(existing.embed_dim, 0.0f);
    size_t n_emb = 0;
    for (auto& card : target.cards) {
      auto it = prev_by_id.find(card.card_id);
      if (it == prev_by_id.end()) {
        card.embedding.clear();
        continue;
      }
      const KnowledgeCard* oc = it->second;
      if (card_text_hash(existing.title, *oc) == card_text_hash(target.title, card) &&
          existing.title == target.title &&
          oc->topic == card.topic &&
          oc->content == card.content) {
        card.embedding = oc->embedding;
        for (size_t i = 0; i < existing.embed_dim; ++i) sum_vec[i] += card.embedding[i];
        ++n_emb;
      } else {
        card.embedding.clear();
      }
    }
    if (n_emb > 0) {
      target.embed_dim = existing.embed_dim;
      target.centroid = std::move(sum_vec);
      l2_normalize(target.centroid);
    } else {
      target.embed_dim = 0;
      target.centroid.clear();
    }
    return n_emb;
  } catch (...) {
    return 0;
  }
}

inline Cartridge load_source_json(const std::string& json_path) {
  std::ifstream ifs(json_path);
  if (!ifs) throw std::runtime_error("Cannot open cartridge JSON: " + json_path);
  std::ostringstream oss;
  oss << ifs.rdbuf();
  auto d = json::parse(oss.str());
  Cartridge c;
  c.id = d.get("id").as_string();
  c.title = d.get("title").as_string();
  c.version = d.has("version") ? d.get("version").as_string() : "1.0.0";
  c.description = d.get("description").as_string();
  c.provenance_tag = static_cast<uint8_t>(
      d.has("provenance_tag") ? d.get("provenance_tag").as_int(PROV_VERIFIED_TOOL)
                              : static_cast<int64_t>(PROV_VERIFIED_TOOL));
  const auto& kws = d.get("keywords");
  if (kws.is_array()) {
    for (const auto& k : kws.arr) c.keywords.push_back(k.as_string());
  }
  const auto& cards = d.get("cards");
  if (cards.is_array()) {
    for (const auto& x : cards.arr) {
      KnowledgeCard card;
      card.card_id = x.get("id").as_string();
      card.topic = x.get("topic").as_string();
      card.content = x.get("content").as_string();
      if (x.has("immutable") && x.get("immutable").as_bool(false)) {
        card.zone = ZONE_A_IMMUTABLE_CANON;
      } else if (x.has("zone")) {
        card.zone = static_cast<uint8_t>(x.get("zone").as_int(ZONE_B_LIVING));
      }
      card.valid_until_ts = x.get("valid_until_ts").as_int(0);
      card.source_uri = x.get("source_uri").as_string();
      card.hit_count = static_cast<uint32_t>(x.get("hit_count").as_int(0));
      card.verified_pass_hits = static_cast<uint32_t>(x.get("verified_pass_hits").as_int(0));
      card.verified_fail_hits = static_cast<uint32_t>(x.get("verified_fail_hits").as_int(0));
      card.last_hit_ts = x.get("last_hit_ts").as_int(0);
      const auto& ts = x.get("tags");
      if (ts.is_array()) {
        for (const auto& t : ts.arr) card.tags.push_back(t.as_string());
      }
      require_safe_id(card.card_id, "card_id");
      c.cards.push_back(std::move(card));
    }
  }
  require_safe_id(c.id, "cartridge.id");
  c.source_file = json_path;
  return c;
}

inline void save_source_json(const Cartridge& c, const std::string& path) {
  require_safe_id(c.id, "cartridge.id");
  for (const auto& card : c.cards) {
    require_safe_id(card.card_id, "card_id");
  }
  json::Value root = json::Value::object();
  root["id"] = c.id;
  root["title"] = c.title;
  root["version"] = c.version;
  root["description"] = c.description;
  root["provenance_tag"] = static_cast<int>(c.provenance_tag);
  json::Value kws = json::Value::array();
  for (const auto& k : c.keywords) kws.push_back(k);
  root["keywords"] = std::move(kws);
  json::Value cards = json::Value::array();
  for (const auto& card : c.cards) {
    json::Value co = json::Value::object();
    co["id"] = card.card_id;
    co["topic"] = card.topic;
    json::Value ts = json::Value::array();
    for (const auto& t : card.tags) ts.push_back(t);
    co["tags"] = std::move(ts);
    co["content"] = card.content;
    co["zone"] = static_cast<int>(card.zone);
    co["immutable"] = (card.zone == ZONE_A_IMMUTABLE_CANON);
    if (card.valid_until_ts > 0) co["valid_until_ts"] = card.valid_until_ts;
    if (!card.source_uri.empty()) co["source_uri"] = card.source_uri;
    if (card.hit_count > 0) co["hit_count"] = static_cast<int64_t>(card.hit_count);
    if (card.verified_pass_hits > 0) co["verified_pass_hits"] = static_cast<int64_t>(card.verified_pass_hits);
    if (card.verified_fail_hits > 0) co["verified_fail_hits"] = static_cast<int64_t>(card.verified_fail_hits);
    if (card.last_hit_ts > 0) co["last_hit_ts"] = card.last_hit_ts;
    cards.push_back(std::move(co));
  }
  root["cards"] = std::move(cards);
  std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
  {
    std::ofstream ofs(tmp_path, std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot write JSON: " + tmp_path);
    ofs << json::dump(root) << "\n";
    ofs.flush();
    if (!ofs) throw std::runtime_error("Write failed JSON: " + tmp_path);
  }
  std::filesystem::rename(tmp_path, path);
}

// ============================================================================
// CartridgeLibrary: Thread-Safe Hot-Sync Multi-Cartridge Hybrid Router
// ============================================================================
class CartridgeLibrary {
 public:
  void set_embed_endpoint(std::string url, std::string api_key = "", std::string model = "bge-small-en-v1.5") {
    std::unique_lock<std::shared_mutex> lk(mu_);
    embed_url_ = std::move(url);
    api_key_ = std::move(api_key);
    embed_model_ = std::move(model);
  }

  size_t load_directory(const std::string& dir_path) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    dir_path_ = dir_path;
    return reload_unlocked(false);
  }

  // Zero-restart directory stat check: detects added, modified, or deleted .ncrt files.
  bool maybe_hot_sync() {
    std::string d;
    std::string prev_fp;
    {
      std::shared_lock<std::shared_mutex> rlk(mu_);
      d = dir_path_;
      prev_fp = dir_fingerprint_;
    }
    if (d.empty() || !std::filesystem::exists(d)) return false;
    std::string cur_fp = compute_dir_fingerprint(d);
    if (cur_fp == prev_fp) return false;
    std::unique_lock<std::shared_mutex> wlk(mu_);
    if (cur_fp == dir_fingerprint_) return false;
    reload_unlocked(true);
    return true;
  }

  size_t force_reload() {
    std::unique_lock<std::shared_mutex> wlk(mu_);
    return reload_unlocked(true);
  }

  size_t count() const {
    std::shared_lock<std::shared_mutex> rlk(mu_);
    return cartridges_.size();
  }

  uint64_t hot_reload_count() const {
    std::shared_lock<std::shared_mutex> rlk(mu_);
    return hot_reloads_;
  }

  std::string dir_path() const {
    std::shared_lock<std::shared_mutex> rlk(mu_);
    return dir_path_;
  }

  bool has_dense_embeddings() const {
    std::shared_lock<std::shared_mutex> rlk(mu_);
    return std::any_of(cartridges_.begin(), cartridges_.end(),
                       [](const Cartridge& c) { return c.embed_dim > 0 && !c.centroid.empty(); });
  }

  RouteMatch route(
      const std::string& query,
      const std::string& requested_id = "auto",
      int top_k_cards = 3,
      double min_threshold = 0.24,
      int max_cartridges = 2,
      const std::vector<float>& precomputed_query_emb = {},
      size_t max_kv_bytes = 0) {
    maybe_hot_sync();

    RouteMatch out;
    auto t0 = std::chrono::steady_clock::now();
    if (requested_id == "none") return out;

    std::string emb_url, key, model;
    bool has_dense = false;
    {
      std::shared_lock<std::shared_mutex> rlk(mu_);
      if (cartridges_.empty()) return out;
      emb_url = embed_url_;
      key = api_key_;
      model = embed_model_;
      has_dense = std::any_of(cartridges_.begin(), cartridges_.end(),
                              [](const Cartridge& c) { return c.embed_dim > 0 && !c.centroid.empty(); });
    }

    std::vector<std::string> q_terms = tokenize_terms(query);
    std::vector<float> q_emb = precomputed_query_emb;
    if (!q_emb.empty()) {
      l2_normalize(q_emb);
    } else if (has_dense && !emb_url.empty()) {
      q_emb = fetch_embedding(emb_url, key, query, model);
    }

    std::shared_lock<std::shared_mutex> rlk(mu_);
    if (cartridges_.empty()) return out;

    std::vector<float> flat_card_cos;
    std::vector<float> flat_cent_cos;
    bool use_flat = (!q_emb.empty() && flat_dim_ > 0 &&
                     static_cast<int>(q_emb.size()) == flat_dim_ && n_flat_cards_ > 0);
    if (use_flat) {
      flat_card_cos.resize(static_cast<size_t>(n_flat_cards_), 0.0f);
      batch_dot_f32(q_emb.data(), flat_card_embs_.data(), n_flat_cards_, flat_dim_, flat_card_cos.data());
      if (n_flat_centroids_ > 0) {
        flat_cent_cos.resize(static_cast<size_t>(n_flat_centroids_), 0.0f);
        batch_dot_f32(q_emb.data(), flat_centroid_embs_.data(), n_flat_centroids_, flat_dim_, flat_cent_cos.data());
      }
    }

    auto card_dense_cos = [&](size_t ci, size_t ki, const KnowledgeCard& card) -> double {
      if (use_flat && ci < card_flat_idx_.size() && ki < card_flat_idx_[ci].size()) {
        int fi = card_flat_idx_[ci][ki];
        if (fi >= 0 && fi < n_flat_cards_) {
          return std::max(0.0, static_cast<double>(flat_card_cos[static_cast<size_t>(fi)]));
        }
      }
      return (!q_emb.empty() && card.embedding.size() == q_emb.size())
                 ? std::max(0.0, dot_product(q_emb, card.embedding))
                 : 0.0;
    };

    auto cent_dense_cos = [&](size_t ci, const Cartridge& c) -> double {
      if (use_flat && ci < cent_flat_idx_.size()) {
        int fi = cent_flat_idx_[ci];
        if (fi >= 0 && fi < n_flat_centroids_) {
          return std::max(0.0, static_cast<double>(flat_cent_cos[static_cast<size_t>(fi)]));
        }
      }
      return (!q_emb.empty() && c.centroid.size() == q_emb.size())
                 ? std::max(0.0, dot_product(q_emb, c.centroid))
                 : 0.0;
    };

    struct ScoredCart {
      const Cartridge* ptr = nullptr;
      size_t cart_idx = 0;
      double score = 0.0;
    };
    constexpr double kCardDenseWeight = 0.68;
    constexpr double kCardLexWeight = 0.32;
    std::vector<ScoredCart> ranked_carts;
    int64_t now_ts = static_cast<int64_t>(std::time(nullptr));

    auto has_active_cards = [&](const Cartridge& c) -> bool {
      for (const auto& card : c.cards) {
        if (!is_card_expired(card, now_ts)) return true;
      }
      return false;
    };

    if (!requested_id.empty() && requested_id != "auto") {
      std::istringstream iss(requested_id);
      std::string tok;
      while (std::getline(iss, tok, ',')) {
        for (size_t ci = 0; ci < cartridges_.size(); ++ci) {
          if (cartridges_[ci].id == tok) {
            if (has_active_cards(cartridges_[ci])) {
              ranked_carts.push_back({&cartridges_[ci], ci, 1.0});
            }
            break;
          }
        }
      }
    } else {
      for (size_t ci = 0; ci < cartridges_.size(); ++ci) {
        const auto& c = cartridges_[ci];
        int active_cards = 0;
        double max_card_score = 0.0;
        for (size_t ki = 0; ki < c.cards.size(); ++ki) {
          const auto& card = c.cards[ki];
          if (is_card_expired(card, now_ts)) continue;
          ++active_cards;
          double c_lex = lexical_score(q_terms, card.topic + " " + card.content, card.tags);
          double c_den = card_dense_cos(ci, ki, card);
          double cs = (!q_emb.empty() && !card.embedding.empty())
                          ? (kCardDenseWeight * c_den + kCardLexWeight * c_lex)
                          : c_lex;
          if (cs > max_card_score) max_card_score = cs;
        }
        if (active_cards == 0) continue;
        double lex = lexical_score(q_terms, c.title + " " + c.description, c.keywords);
        double cent_den = cent_dense_cos(ci, c);
        double score = (!q_emb.empty() && !c.centroid.empty())
                           ? std::max(0.55 * cent_den + 0.45 * max_card_score, 0.30 * cent_den + 0.70 * lex)
                           : std::max(0.40 * lex + 0.60 * max_card_score, lex);
        if (score >= min_threshold) {
          ranked_carts.push_back({&c, ci, score});
        }
      }
      std::sort(ranked_carts.begin(), ranked_carts.end(),
                [](const ScoredCart& a, const ScoredCart& b) { return a.score > b.score; });
    }

    auto finish = [&]() -> RouteMatch {
      auto t1 = std::chrono::steady_clock::now();
      out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      return out;
    };

    if (ranked_carts.empty()) return finish();

    std::vector<ScoredCart> mounted;
    mounted.push_back(ranked_carts[0]);
    double best = ranked_carts[0].score;
    for (size_t i = 1; i < ranked_carts.size() && static_cast<int>(mounted.size()) < std::max(1, max_cartridges); ++i) {
      if (requested_id != "auto" || ranked_carts[i].score >= std::max(min_threshold, best * 0.85)) {
        mounted.push_back(ranked_carts[i]);
      }
    }

    struct ScoredCard {
      const Cartridge* cart;
      const KnowledgeCard* card;
      double score;
    };
    std::vector<ScoredCard> selected;
    std::vector<ScoredCard> pool;
    for (const auto& mc : mounted) {
      std::vector<ScoredCard> local;
      for (size_t ki = 0; ki < mc.ptr->cards.size(); ++ki) {
        const auto& card = mc.ptr->cards[ki];
        if (is_card_expired(card, now_ts)) continue;
        double c_lex = lexical_score(q_terms, card.topic + " " + card.content, card.tags);
        double c_den = card_dense_cos(mc.cart_idx, ki, card);
        double s = (!q_emb.empty() && !card.embedding.empty())
                       ? (kCardDenseWeight * c_den + kCardLexWeight * c_lex)
                       : c_lex;
        local.push_back({mc.ptr, &card, s});
      }
      std::sort(local.begin(), local.end(), [](const ScoredCard& a, const ScoredCard& b) { return a.score > b.score; });
      if (!local.empty()) {
        selected.push_back(local[0]);
        for (size_t j = 1; j < local.size(); ++j) pool.push_back(local[j]);
      }
    }
    std::sort(pool.begin(), pool.end(), [](const ScoredCard& a, const ScoredCard& b) { return a.score > b.score; });
    int budget = std::max(top_k_cards, static_cast<int>(mounted.size()));
    for (size_t j = 0; j < pool.size() && static_cast<int>(selected.size()) < budget; ++j) {
      selected.push_back(pool[j]);
    }

    const Cartridge* primary = mounted[0].ptr;
    out.matched = true;
    out.cartridge_id = primary->id;
    out.cartridge_title = primary->title;
    out.cartridge_score = std::round(mounted[0].score * 10000.0) / 10000.0;
    out.provenance_tag = primary->provenance_tag;

    std::ostringstream ctx;
    for (const auto& mc : mounted) {
      double sc = std::round(mc.score * 10000.0) / 10000.0;
      out.mounted_ids.push_back(mc.ptr->id);
      out.mounted_scores.push_back(sc);
      ctx << "[CARTRIDGE id=" << mc.ptr->id << " title=\"" << mc.ptr->title << "\" score=" << sc << "]\n";
      for (const auto& scard : selected) {
        if (scard.cart != mc.ptr) continue;
        out.card_ids.push_back(mc.ptr->id + ":" + scard.card->card_id);
        ctx << "### " << scard.card->topic << " (" << scard.card->card_id << ")\n"
            << scard.card->content << "\n\n";
      }
      ctx << "[/CARTRIDGE]\n";
    }
    out.injected_context = ctx.str();

    std::vector<const Cartridge*> canonical_order;
    canonical_order.reserve(mounted.size());
    for (const auto& mc : mounted) canonical_order.push_back(mc.ptr);
    std::sort(canonical_order.begin(), canonical_order.end(),
              [](const Cartridge* a, const Cartridge* b) { return a->id < b->id; });
    std::ostringstream kv_oss;
    for (size_t i = 0; i < canonical_order.size(); ++i) {
      if (i) kv_oss << "\n\n";
      kv_oss << render_canonical_kv_block(*canonical_order[i], now_ts);
    }
    out.canonical_kv_prefix = kv_oss.str();
    if (max_kv_bytes > 0 && out.canonical_kv_prefix.size() > max_kv_bytes && !canonical_order.empty()) {
      const size_t sep_bytes = 2 * (canonical_order.size() - 1);
      const size_t per_cart_cap = (max_kv_bytes > sep_bytes)
                                      ? ((max_kv_bytes - sep_bytes) / canonical_order.size())
                                      : 1;
      std::ostringstream bounded_oss;
      for (size_t i = 0; i < canonical_order.size(); ++i) {
        if (i) bounded_oss << "\n\n";
        bounded_oss << render_canonical_kv_block(*canonical_order[i], now_ts, per_cart_cap);
      }
      out.canonical_kv_prefix = bounded_oss.str();
    }

    rlk.unlock();
    {
      std::unique_lock<std::shared_mutex> wlk(mu_);
      for (const auto& cid : out.mounted_ids) ++mount_hits_[cid];
    }
    return finish();
  }

  json::Value summary_json() {
    maybe_hot_sync();
    std::shared_lock<std::shared_mutex> rlk(mu_);
    json::Value arr = json::Value::array();
    for (const auto& c : cartridges_) {
      json::Value o = json::Value::object();
      o["id"] = c.id;
      o["title"] = c.title;
      o["version"] = c.version;
      o["n_cards"] = static_cast<int64_t>(c.cards.size());
      o["embed_dim"] = static_cast<int64_t>(c.embed_dim);
      o["crc32"] = static_cast<int64_t>(c.crc32);
      o["provenance_tag"] = static_cast<int>(c.provenance_tag);
      o["provenance_name"] = provenance_tag_name(c.provenance_tag);
      auto hit_it = mount_hits_.find(c.id);
      o["mount_hits"] = static_cast<int64_t>(hit_it == mount_hits_.end() ? 0 : hit_it->second);
      arr.push_back(std::move(o));
    }
    return arr;
  }

 private:
  mutable std::shared_mutex mu_;
  std::string dir_path_;
  std::string dir_fingerprint_;
  std::string embed_url_;
  std::string api_key_;
  std::string embed_model_ = "bge-small-en-v1.5";
  std::vector<Cartridge> cartridges_;
  std::vector<float> flat_card_embs_;
  std::vector<float> flat_centroid_embs_;
  std::vector<std::vector<int>> card_flat_idx_;
  std::vector<int> cent_flat_idx_;
  int flat_dim_ = 0;
  int n_flat_cards_ = 0;
  int n_flat_centroids_ = 0;
  std::map<std::string, uint64_t> mount_hits_;
  uint64_t hot_reloads_ = 0;

  void rebuild_flat_index_unlocked() {
    flat_card_embs_.clear();
    flat_centroid_embs_.clear();
    card_flat_idx_.assign(cartridges_.size(), {});
    cent_flat_idx_.assign(cartridges_.size(), -1);
    flat_dim_ = 0;
    n_flat_cards_ = 0;
    n_flat_centroids_ = 0;

    for (const auto& c : cartridges_) {
      if (c.embed_dim > 0) {
        flat_dim_ = static_cast<int>(c.embed_dim);
        break;
      }
    }
    if (flat_dim_ <= 0) return;

    const size_t dim = static_cast<size_t>(flat_dim_);
    for (size_t ci = 0; ci < cartridges_.size(); ++ci) {
      const auto& c = cartridges_[ci];
      if (c.centroid.size() == dim) {
        cent_flat_idx_[ci] = n_flat_centroids_++;
        flat_centroid_embs_.insert(flat_centroid_embs_.end(), c.centroid.begin(), c.centroid.end());
      }
      card_flat_idx_[ci].assign(c.cards.size(), -1);
      for (size_t ki = 0; ki < c.cards.size(); ++ki) {
        if (c.cards[ki].embedding.size() == dim) {
          card_flat_idx_[ci][ki] = n_flat_cards_++;
          flat_card_embs_.insert(flat_card_embs_.end(),
                                 c.cards[ki].embedding.begin(), c.cards[ki].embedding.end());
        }
      }
    }
  }

  static std::string compute_dir_fingerprint(const std::string& dir_path) {
    std::vector<std::string> entries;
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(dir_path, ec)) {
      if (!ent.is_regular_file(ec) || ent.path().extension() != ".ncrt") continue;
      auto sz = ent.file_size(ec);
      auto mt = static_cast<long long>(ent.last_write_time(ec).time_since_epoch().count());
      entries.push_back(ent.path().filename().string() + ":" + std::to_string(sz) + ":" + std::to_string(mt));
    }
    std::sort(entries.begin(), entries.end());
    std::ostringstream oss;
    for (const auto& e : entries) oss << e << "|";
    return oss.str();
  }

  size_t reload_unlocked(bool is_hot) {
    cartridges_.clear();
    if (dir_path_.empty() || !std::filesystem::exists(dir_path_)) {
      dir_fingerprint_.clear();
      rebuild_flat_index_unlocked();
      return 0;
    }
    dir_fingerprint_ = compute_dir_fingerprint(dir_path_);
    std::vector<std::string> files;
    for (const auto& ent : std::filesystem::directory_iterator(dir_path_)) {
      if (ent.is_regular_file() && ent.path().extension() == ".ncrt") {
        files.push_back(ent.path().string());
      }
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
      try {
        cartridges_.push_back(load_ncrt_fail_closed(f));
      } catch (...) {
        // Fail-closed: skip corrupted or truncated cartridge files.
      }
    }
    if (is_hot) ++hot_reloads_;
    rebuild_flat_index_unlocked();
    return cartridges_.size();
  }
};

}  // namespace cartridge
}  // namespace neutr
