// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// Standalone Native C++20 Multi-Source Smart Knowledge Router for NeuTR Cartridges.
//
// Gathers context in parallel across up to four orthogonal sources with strict
// provenance and RadixCoW prefix-cache separation:
//   (1) .ncrt Knowledge Cartridges (dense BGE cosine + BM25 lexical)  -> system boundary (PROV=1)
//   (2) Deterministic CODATA 2022 + Periodic Table Science Oracle     -> user verified context (PROV=1)
//   (3) Optional Local Markdown/Text Directory BM25 Scanner           -> user verified context (PROV=1)
//   (4) Optional Opt-In Live Wikipedia + arXiv Grounding              -> user untrusted context (PROV=2)
//
// Placing ONLY deterministic score-free `[NEUTR_KV_CARTRIDGE ...]` blocks in the `system`
// message keeps GPU/RAM/NVMe RadixCoW prefix caches 100% warm across turns and tenants,
// while composing cleanly above ORB1 pinned & delta recall on :8086 Superluminal.

#include "neutr_cartridge.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace neutr {
namespace knowledge {

using neutr::cartridge::utf8_safe_truncate;

// Wrap payload inside open_tag + payload + close_tag while strictly bounding total bytes
// to max_bytes, truncating ONLY the inner payload on a valid UTF-8 boundary BEFORE appending
// close_tag so closing fences are never chopped.
inline std::string wrap_tagged_block_bounded(
    const std::string& open_tag,
    const std::string& payload,
    const std::string& close_tag,
    size_t max_bytes) {
  const size_t overhead = open_tag.size() + close_tag.size();
  if (max_bytes <= overhead) return "";
  const size_t budget = max_bytes - overhead;
  std::string inner = payload;
  if (inner.size() > budget) {
    inner = utf8_safe_truncate(inner, budget > 0 ? (budget - 1) : 0);
    if (inner.empty() || inner.back() != '\n') inner.push_back('\n');
  }
  return open_tag + inner + close_tag;
}

enum class EpistemicRoute {
  PureReasoning,
  CartridgeDomain,
  LocalOracle,
  ExternalLookup,
  HybridMultiSource
};

inline const char* route_name(EpistemicRoute r) {
  switch (r) {
    case EpistemicRoute::PureReasoning:     return "PURE_REASONING";
    case EpistemicRoute::CartridgeDomain:   return "CARTRIDGE_DOMAIN";
    case EpistemicRoute::LocalOracle:       return "LOCAL_ORACLE";
    case EpistemicRoute::ExternalLookup:    return "EXTERNAL_LOOKUP";
    case EpistemicRoute::HybridMultiSource: return "HYBRID_MULTI_SOURCE";
  }
  return "UNKNOWN";
}

struct RouterConfig {
  std::string cartridge_dir;
  std::string embed_url;
  std::string embed_model = "bge-small-en-v1.5";
  std::string embed_api_key;
  std::vector<std::string> local_doc_dirs;
  bool enable_web_lookup = false;  // Explicit opt-in for live Wikipedia/arXiv lookup
  double cartridge_threshold = 0.30;          // Default threshold when dense embeddings are active
  double lexical_cartridge_threshold = 0.24;  // Aligned default threshold for lexical-only routing
  bool threshold_explicit = false;
  int top_k_cards = 3;
  int max_cartridges = 2;
  size_t max_cartridge_chars = 0;  // 0 = unlimited; when >0 truncates inner KV payload before closing tag
  size_t max_verified_chars = 3400;
  size_t max_external_chars = 2400;
};

struct KnowledgeDecision {
  EpistemicRoute route = EpistemicRoute::PureReasoning;
  std::string cartridge_id;
  std::string cartridge_title;
  double cartridge_score = 0.0;
  std::vector<std::string> mounted_cartridges;
  std::vector<double> mounted_scores;
  std::vector<std::string> cartridge_cards;
  std::vector<std::string> oracle_hits;
  std::vector<std::string> local_doc_hits;
  std::vector<std::string> external_hits;
  std::string system_kv_cartridge;  // Deterministic score-free KV block for system boundary (PROV=1)
  std::string verified_context;     // Per-query oracle / local doc facts (PROV=1, placed on user turn)
  std::string external_context;     // Opt-in external retrieval (PROV=2, fenced untrusted on user turn)
  double elapsed_ms = 0.0;

  json::Value to_telemetry_json() const {
    json::Value v = json::Value::object();
    v["route"] = route_name(route);
    v["cartridge_id"] = cartridge_id;
    v["cartridge_title"] = cartridge_title;
    v["cartridge_score"] = cartridge_score;
    json::Value mc = json::Value::array();
    for (const auto& s : mounted_cartridges) mc.push_back(s);
    v["mounted_cartridges"] = std::move(mc);
    json::Value ms = json::Value::array();
    for (double sc : mounted_scores) ms.push_back(sc);
    v["mounted_scores"] = std::move(ms);
    json::Value cc = json::Value::array();
    for (const auto& s : cartridge_cards) cc.push_back(s);
    v["cartridge_cards"] = std::move(cc);
    json::Value oh = json::Value::array();
    for (const auto& s : oracle_hits) oh.push_back(s);
    v["oracle_hits"] = std::move(oh);
    json::Value dh = json::Value::array();
    for (const auto& s : local_doc_hits) dh.push_back(s);
    v["local_doc_hits"] = std::move(dh);
    json::Value eh = json::Value::array();
    for (const auto& s : external_hits) eh.push_back(s);
    v["external_hits"] = std::move(eh);
    v["web_used"] = (!external_hits.empty() || !external_context.empty());
    v["system_kv_cartridge_chars"] = static_cast<int64_t>(system_kv_cartridge.size());
    v["verified_chars"] = static_cast<int64_t>(verified_context.size());
    v["external_chars"] = static_cast<int64_t>(external_context.size());
    v["elapsed_ms"] = std::round(elapsed_ms * 100.0) / 100.0;
    return v;
  }
};

// ============================================================================
// Built-in Deterministic Science Oracle (CODATA 2022 + Periodic Table, < 0.05 ms)
// Uses strict word-boundary phrase matching to prevent false substring triggers.
// ============================================================================
struct ScienceFact {
  const char* id;
  const char* phrases;  // Pipe-separated exact word/phrase triggers
  const char* fact;
};

inline bool contains_word_phrase(const std::string& hay, const std::string& phrase) {
  if (phrase.empty()) return false;
  size_t pos = 0;
  while ((pos = hay.find(phrase, pos)) != std::string::npos) {
    bool left_ok = (pos == 0 || !std::isalnum(static_cast<unsigned char>(hay[pos - 1])));
    size_t end = pos + phrase.size();
    bool right_ok = (end >= hay.size() || !std::isalnum(static_cast<unsigned char>(hay[end])));
    if (left_ok && right_ok) return true;
    pos = end;
  }
  return false;
}

inline std::pair<std::vector<std::string>, std::string> query_science_oracle(const std::string& query) {
  static const ScienceFact kFacts[] = {
      {"codata_c",     "speed of light|vacuum speed|c_0",
       "Speed of light in vacuum c = 299,792,458 m/s (exact, CODATA 2022)."},
      {"codata_h",     "planck constant|planck's constant|hbar|reduced planck",
       "Planck constant h = 6.62607015e-34 J*s (exact); hbar = h/(2*pi) = 1.054571817e-34 J*s = 6.582119569e-16 eV*s."},
      {"codata_kb",    "boltzmann constant|boltzmann's constant|k_b|thermal energy",
       "Boltzmann constant k_B = 1.380649e-23 J/K (exact) = 8.617333262e-5 eV/K; at 300 K, k_B*T = 25.852 meV."},
      {"codata_na",    "avogadro|avogadro's|molar gas constant|ideal gas constant",
       "Avogadro constant N_A = 6.02214076e23 mol^-1 (exact); molar gas constant R = N_A*k_B = 8.314462618 J/(mol*K)."},
      {"codata_e",     "elementary charge|electron volt|faraday constant",
       "Elementary charge e = 1.602176634e-19 C (exact); Faraday constant F = N_A*e = 96,485.33212 C/mol."},
      {"codata_g",     "gravitational constant|newton's constant|newtonian constant",
       "Newtonian constant of gravitation G = 6.67430(15)e-11 m^3 kg^-1 s^-2 (CODATA 2022)."},
      {"codata_me_mp", "electron mass|proton mass|neutron mass|atomic mass unit",
       "m_e = 9.1093837139e-31 kg (0.51099895069 MeV/c^2); m_p = 1.67262192595e-27 kg (938.27208943 MeV/c^2); m_n = 1.67492750056e-27 kg (939.56542194 MeV/c^2); u = 1.66053906892e-27 kg."},
      {"codata_alpha", "fine structure constant|fine-structure constant|rydberg|bohr radius",
       "Fine-structure constant alpha = 7.2973525643e-3 (1/alpha = 137.035999177); Bohr radius a_0 = 5.29177210544e-11 m; Rydberg energy = 13.60569312299 eV."},
      {"codata_eps0",  "vacuum permittivity|vacuum permeability|coulomb constant|stefan-boltzmann|stefan boltzmann",
       "Vacuum electric permittivity eps_0 = 8.8541878188e-12 F/m; vacuum magnetic permeability mu_0 = 1.25663706127e-6 N/A^2; Stefan-Boltzmann sigma = 5.670374419e-8 W m^-2 K^-4."},
      {"elem_hcno",    "atomic weight|molar mass|atomic mass",
       "Standard atomic weights: H(Z=1)=1.008, He(Z=2)=4.0026, C(Z=6)=12.011, N(Z=7)=14.007, O(Z=8)=15.999, F(Z=9)=18.998, Na(Z=11)=22.990, Mg(Z=12)=24.305, Al(Z=13)=26.982, Si(Z=14)=28.085, P(Z=15)=30.974, S(Z=16)=32.06, Cl(Z=17)=35.45."},
      {"elem_metals",  "molar mass|atomic weight|platinum|uranium|tungsten",
       "Key heavier elements: Fe(Z=26)=55.845, Cu(Z=29)=63.546, Zn(Z=30)=65.38, Ag(Z=47)=107.868, Sn(Z=50)=118.71, I(Z=53)=126.904, W(Z=74)=183.84, Pt(Z=78)=195.084, Au(Z=79)=196.967, Hg(Z=80)=200.592, Pb(Z=82)=207.2, U(Z=92)=238.029."}
  };

  std::string low = http::to_lower(query);
  std::vector<std::string> hits;
  std::ostringstream oss;
  for (const auto& f : kFacts) {
    std::string plist(f.phrases);
    bool matched = false;
    size_t start = 0;
    while (start < plist.size()) {
      size_t bar = plist.find('|', start);
      std::string ph = (bar == std::string::npos) ? plist.substr(start) : plist.substr(start, bar - start);
      if (contains_word_phrase(low, ph)) {
        matched = true;
        break;
      }
      if (bar == std::string::npos) break;
      start = bar + 1;
    }
    if (matched) {
      hits.push_back(f.id);
      oss << "- [" << f.id << "] " << f.fact << "\n";
    }
  }
  return {hits, oss.str()};
}

// ============================================================================
// Fast Local Markdown/Text BM25 Scanner (Zero Index Overhead)
// ============================================================================
inline std::pair<std::vector<std::string>, std::string> scan_local_docs(
    const std::string& query,
    const std::vector<std::string>& dirs,
    int max_hits = 2) {
  if (dirs.empty()) return {{}, ""};
  auto q_terms = cartridge::tokenize_terms(query);
  if (q_terms.empty()) return {{}, ""};

  struct DocHit {
    double score;
    std::string name;
    std::string snippet;
  };
  std::vector<DocHit> ranked;

  for (const auto& d : dirs) {
    std::error_code ec;
    if (!std::filesystem::exists(d, ec)) continue;
    for (const auto& ent : std::filesystem::directory_iterator(d, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      auto ext = ent.path().extension().string();
      if (ext != ".md" && ext != ".txt") continue;
      if (ent.file_size(ec) > 256u * 1024u) continue;
      std::ifstream ifs(ent.path());
      if (!ifs) continue;
      std::ostringstream buf;
      buf << ifs.rdbuf();
      std::string content = buf.str();
      double s = cartridge::lexical_score(q_terms, ent.path().filename().string() + " " + content);
      if (s >= 0.35) {
        std::string low_c = http::to_lower(content);
        size_t best_pos = 0;
        for (const auto& qt : q_terms) {
          if (qt.size() < 4) continue;
          size_t p = low_c.find(qt);
          if (p != std::string::npos) {
            best_pos = (p > 120) ? (p - 120) : 0;
            while (best_pos < content.size() &&
                   (static_cast<unsigned char>(content[best_pos]) & 0xC0u) == 0x80u) {
              ++best_pos;
            }
            break;
          }
        }
        ranked.push_back({s, ent.path().filename().string(),
                          utf8_safe_truncate(content.substr(best_pos), 600)});
      }
    }
  }
  std::sort(ranked.begin(), ranked.end(), [](const DocHit& a, const DocHit& b) { return a.score > b.score; });

  std::vector<std::string> names;
  std::ostringstream oss;
  int take = std::min<int>(max_hits, static_cast<int>(ranked.size()));
  for (int i = 0; i < take; ++i) {
    names.push_back(ranked[static_cast<size_t>(i)].name);
    oss << "### Local Doc: " << ranked[static_cast<size_t>(i)].name << "\n"
        << ranked[static_cast<size_t>(i)].snippet << "\n\n";
  }
  return {names, oss.str()};
}

// ============================================================================
// Optional Live External Grounding (Wikipedia + arXiv, PROV_UNTRUSTED_EXTERNAL=2)
// ============================================================================
inline std::string url_encode(const std::string& s) {
  std::ostringstream oss;
  for (unsigned char c : s) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      oss << static_cast<char>(c);
    } else if (c == ' ') {
      oss << '+';
    } else {
      char buf[4];
      std::snprintf(buf, sizeof(buf), "%%%02X", static_cast<unsigned>(c));
      oss << buf;
    }
  }
  return oss.str();
}

inline std::string strip_html_tags(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  bool in_tag = false;
  for (char c : in) {
    if (c == '<') { in_tag = true; continue; }
    if (c == '>') { in_tag = false; continue; }
    if (!in_tag) out.push_back(c);
  }
  return out;
}

inline std::string extract_web_search_query(const std::string& prompt, size_t max_terms = 4) {
  std::string stem = prompt;
  for (const char* cut : {"\nAnswer Choices:", "\nA)", "\nA.", "\n(A)"}) {
    size_t p = stem.find(cut);
    if (p != std::string::npos && p >= 20) { stem = stem.substr(0, p); break; }
  }
  static const std::set<std::string> kStop = {
      "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what", "which",
      "following", "given", "consider", "suppose", "assume", "let", "find", "compute", "calculate",
      "determine", "explain", "describe", "answer", "option", "choice", "correct", "true", "false",
      "boxed", "final", "exact", "single", "letter", "give", "only", "your", "their", "about",
      "between", "into", "over", "under", "where", "when", "have", "does", "will", "would", "could",
      "should", "there", "these", "those", "such", "than", "then", "also", "using", "based", "value",
      "condition", "papers", "paper", "arxiv", "wikipedia", "question", "problem"
  };
  struct ScoredTerm {
    std::string low;
    double score;
    size_t pos;
  };
  std::vector<ScoredTerm> cands;
  std::set<std::string> seen;
  size_t i = 0;
  size_t ord = 0;
  while (i < stem.size()) {
    while (i < stem.size() && !std::isalnum(static_cast<unsigned char>(stem[i]))) ++i;
    size_t j = i;
    while (j < stem.size() && (std::isalnum(static_cast<unsigned char>(stem[j])) || stem[j] == '-')) ++j;
    if (j > i) {
      std::string raw = stem.substr(i, j - i);
      std::string low = http::to_lower(raw);
      bool all_dig = std::all_of(low.begin(), low.end(), [](unsigned char c) { return std::isdigit(c); });
      if (low.size() >= 3 && !kStop.count(low) && !(all_dig && low.size() < 4) && seen.insert(low).second) {
        double sc = static_cast<double>(std::min<size_t>(low.size(), 14));
        if (ord > 0 && std::isupper(static_cast<unsigned char>(raw[0]))) sc += 8.0;
        if (raw.find('-') != std::string::npos) sc += 4.0;
        cands.push_back({low, sc, ord});
      }
      ++ord;
    }
    i = j;
  }
  std::stable_sort(cands.begin(), cands.end(), [](const ScoredTerm& a, const ScoredTerm& b) {
    return a.score > b.score;
  });
  size_t take = std::min(max_terms, cands.size());
  std::vector<ScoredTerm> top(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(take));
  std::sort(top.begin(), top.end(), [](const ScoredTerm& a, const ScoredTerm& b) { return a.pos < b.pos; });
  std::ostringstream oss;
  for (size_t k = 0; k < top.size(); ++k) {
    if (k) oss << " ";
    oss << top[k].low;
  }
  return oss.str();
}

inline std::pair<std::vector<std::string>, std::string> fetch_external_wikipedia(const std::string& search_q) {
  if (search_q.empty()) return {{}, ""};
  const std::map<std::string, std::string> hdrs = {{"User-Agent", "NeuTRCartridge/1.0 (local-router)"}};

  auto run_search = [&](const std::string& q) -> std::string {
    std::string url = "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=" +
                      url_encode(q) + "&srlimit=2&format=json";
    auto r = http::get_url(url, "", 3, hdrs);
    return (r.status == 200) ? r.body : "";
  };

  std::string body = run_search(search_q);
  if (!body.empty() && body.find("\"search\":[]") != std::string::npos) {
    std::istringstream iss(search_q);
    std::string w1, w2;
    iss >> w1 >> w2;
    if (!w1.empty() && !w2.empty()) body = run_search(w1 + " " + w2);
  }
  if (body.empty()) return {{}, ""};

  std::vector<std::string> hits;
  std::ostringstream oss;
  try {
    auto d = json::parse(body);
    const auto& arr = d.get("query").get("search");
    if (!arr.is_array()) return {{}, ""};
    for (size_t i = 0; i < std::min<size_t>(2, arr.arr.size()); ++i) {
      std::string title = arr.arr[i].get("title").as_string();
      std::string snip = strip_html_tags(arr.arr[i].get("snippet").as_string());
      if (title.empty()) continue;
      hits.push_back("wiki:" + utf8_safe_truncate(title, 60));

      std::string extract = snip;
      if (i == 0) {
        std::string slug = title;
        for (char& ch : slug) if (ch == ' ') ch = '_';
        std::string sum_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + url_encode(slug);
        auto sr = http::get_url(sum_url, "", 3, hdrs);
        if (sr.status == 200 && !sr.body.empty()) {
          try {
            auto sd = json::parse(sr.body);
            std::string ex = http::trim(sd.get("extract").as_string());
            if (!ex.empty()) extract = utf8_safe_truncate(ex, 750);
          } catch (...) {}
        }
      }
      oss << "[Wikipedia: " << title << "]\n" << extract << "\n\n";
    }
  } catch (...) {}
  return {hits, oss.str()};
}

inline std::pair<std::vector<std::string>, std::string> fetch_external_arxiv(const std::string& search_q) {
  if (search_q.empty()) return {{}, ""};
  const std::map<std::string, std::string> hdrs = {{"User-Agent", "NeuTRCartridge/1.0 (local-router)"}};
  std::string q = utf8_safe_truncate(search_q, 80);
  std::string url = "https://export.arxiv.org/api/query?search_query=all:" + url_encode(q) + "&start=0&max_results=2";
  auto r = http::get_url(url, "", 3, hdrs);
  if (r.status != 200 || r.body.empty()) return {{}, ""};

  std::vector<std::string> hits;
  std::ostringstream oss;
  size_t pos = 0;
  int found = 0;
  while (found < 2) {
    size_t e0 = r.body.find("<entry>", pos);
    if (e0 == std::string::npos) break;
    size_t e1 = r.body.find("</entry>", e0);
    if (e1 == std::string::npos) break;
    std::string entry = r.body.substr(e0, e1 - e0);
    auto tag_val = [&](const std::string& tag) {
      size_t a = entry.find("<" + tag + ">");
      size_t b = entry.find("</" + tag + ">");
      if (a == std::string::npos || b == std::string::npos || b <= a) return std::string();
      return http::trim(entry.substr(a + tag.size() + 2, b - (a + tag.size() + 2)));
    };
    std::string title = tag_val("title");
    std::string sum = tag_val("summary");
    if (!title.empty()) {
      hits.push_back("arxiv:" + utf8_safe_truncate(title, 60));
      oss << "[arXiv] " << title << "\n" << utf8_safe_truncate(sum, 500) << "\n\n";
      ++found;
    }
    pos = e1 + 8;
  }
  return {hits, oss.str()};
}

inline std::pair<std::vector<std::string>, std::string> fetch_external_web_bundle(const std::string& prompt) {
  std::string sq = extract_web_search_query(prompt);
  if (sq.empty()) return {{}, ""};
  auto fw = std::async(std::launch::async, [&]() { return fetch_external_wikipedia(sq); });
  auto fa = std::async(std::launch::async, [&]() { return fetch_external_arxiv(sq); });
  auto [wh, wt] = fw.get();
  auto [ah, at] = fa.get();
  std::vector<std::string> hits;
  hits.insert(hits.end(), wh.begin(), wh.end());
  hits.insert(hits.end(), ah.begin(), ah.end());
  return {hits, wt + at};
}

// ============================================================================
// RadixCoW + ORB1 Prefix-Safe OpenAI Request Injection Helper
// ============================================================================
// - Places deterministic score-free `[NEUTR_KV_CARTRIDGE ...]` into the `system`
//   message (Layer 2) so GPU/RAM/NVMe RadixCoW prefix caches stay hot across turns
//   and tenants, strictly above ORB1 /pin and orbital_delta_recall on :8086.
// - Places per-query oracle/doc facts and untrusted web retrieval on the last
//   `user` message so per-turn lookups never invalidate the system KV prefix.
// - Preserves all OpenAI and ORB1 fields untouched while removing proxy-only keys.
inline std::string extract_latest_user_prompt(const json::Value& req_body) {
  const auto& msgs = req_body.get("messages");
  if (!msgs.is_array()) return "";
  std::string last_user;
  for (const auto& m : msgs.arr) {
    if (m.get("role").as_string() != "user") continue;
    const auto& content = m.get("content");
    if (content.is_string()) {
      last_user = content.as_string();
    } else if (content.is_array()) {
      std::string joined;
      for (const auto& part : content.arr) {
        if (part.get("type").as_string() == "text" && part.get("text").is_string()) {
          if (!joined.empty()) joined += "\n";
          joined += part.get("text").as_string();
        }
      }
      if (!joined.empty()) last_user = std::move(joined);
    }
  }
  return http::trim(last_user);
}

inline void inject_into_openai_request(json::Value& req_body, const KnowledgeDecision& dec) {
  if (!req_body.is_object()) return;

  // Strip router-only control fields before forwarding upstream; preserve all ORB1/OpenAI fields.
  req_body.obj.erase("neutr_knowledge_mode");
  req_body.obj.erase("neutr_cartridge");
  req_body.obj.erase("include_knowledge_telemetry");

  if (!req_body.has("messages") || !req_body.get("messages").is_array()) return;
  auto& msgs = req_body["messages"].arr;

  // 1) Mount deterministic score-free cartridge block into the system message (Layer 2).
  if (!dec.system_kv_cartridge.empty()) {
    bool injected_sys = false;
    for (auto& m : msgs) {
      if (m.get("role").as_string() == "system") {
        std::string cur = m.get("content").as_string();
        if (cur.find(dec.system_kv_cartridge) == std::string::npos) {
          m["content"] = cur.empty() ? dec.system_kv_cartridge : (cur + "\n\n" + dec.system_kv_cartridge);
        }
        injected_sys = true;
        break;
      }
    }
    if (!injected_sys) {
      json::Value sys = json::Value::object();
      sys["role"] = "system";
      sys["content"] = cartridge::format_cartridge_system_prompt(dec.system_kv_cartridge);
      msgs.insert(msgs.begin(), std::move(sys));
    }
  }

  // 2) Attach query-specific verified (oracle/local docs) and untrusted external blocks
  //    to the last user turn so the cached system prefix remains byte-identical across turns.
  std::string turn_prefix;
  if (!dec.verified_context.empty()) turn_prefix += dec.verified_context + "\n";
  if (!dec.external_context.empty()) turn_prefix += dec.external_context + "\n";
  if (!turn_prefix.empty()) {
    for (size_t idx = msgs.size(); idx > 0; --idx) {
      auto& m = msgs[idx - 1];
      if (m.get("role").as_string() != "user") continue;
      if (m.get("content").is_string()) {
        m["content"] = turn_prefix + "\n" + m.get("content").as_string();
      } else if (m.get("content").is_array()) {
        json::Value tp = json::Value::object();
        tp["type"] = "text";
        tp["text"] = turn_prefix;
        m["content"].arr.insert(m["content"].arr.begin(), std::move(tp));
      }
      break;
    }
  }
}

// ============================================================================
// Unified Multi-Source Smart Knowledge Router
// ============================================================================
class KnowledgeRouter {
 public:
  explicit KnowledgeRouter(RouterConfig cfg) : cfg_(std::move(cfg)) {
    library_.set_embed_endpoint(cfg_.embed_url, cfg_.embed_api_key, cfg_.embed_model);
    if (!cfg_.cartridge_dir.empty()) {
      library_.load_directory(cfg_.cartridge_dir);
    }
  }

  cartridge::CartridgeLibrary& library() { return library_; }
  const cartridge::CartridgeLibrary& library() const { return library_; }
  const RouterConfig& config() const { return cfg_; }
  size_t reload_cartridges() { return library_.force_reload(); }

  KnowledgeDecision resolve(
      const std::string& prompt,
      const std::string& knowledge_mode = "auto",   // "auto" | "none" | "cartridge_only" | "full"
      const std::string& requested_cartridge = "auto",
      const std::vector<float>& precomputed_query_emb = {}) {
    KnowledgeDecision dec;
    auto t0 = std::chrono::steady_clock::now();
    if (knowledge_mode == "none" || prompt.empty()) {
      dec.route = EpistemicRoute::PureReasoning;
      return dec;
    }

    library_.maybe_hot_sync();
    const bool has_dense = library_.has_dense_embeddings() &&
                           (!cfg_.embed_url.empty() || !precomputed_query_emb.empty());
    const double effective_threshold =
        (cfg_.threshold_explicit || std::fabs(cfg_.cartridge_threshold - 0.30) > 1e-9)
            ? cfg_.cartridge_threshold
            : (has_dense ? cfg_.cartridge_threshold : cfg_.lexical_cartridge_threshold);

    auto f_cart = std::async(std::launch::async, [&]() {
      return library_.route(prompt, requested_cartridge, cfg_.top_k_cards,
                            effective_threshold, cfg_.max_cartridges,
                            precomputed_query_emb, cfg_.max_cartridge_chars);
    });
    auto f_oracle = std::async(std::launch::async, [&]() {
      if (knowledge_mode == "cartridge_only") {
        return std::pair<std::vector<std::string>, std::string>{{}, ""};
      }
      return query_science_oracle(prompt);
    });
    auto f_docs = std::async(std::launch::async, [&]() {
      if (knowledge_mode == "cartridge_only" || cfg_.local_doc_dirs.empty()) {
        return std::pair<std::vector<std::string>, std::string>{{}, ""};
      }
      return scan_local_docs(prompt, cfg_.local_doc_dirs, 2);
    });

    bool do_web = (cfg_.enable_web_lookup || knowledge_mode == "full") &&
                  knowledge_mode != "cartridge_only";
    std::future<std::pair<std::vector<std::string>, std::string>> f_ext;
    if (do_web) {
      f_ext = std::async(std::launch::async, [&]() { return fetch_external_web_bundle(prompt); });
    }

    auto cm = f_cart.get();
    auto [o_hits, o_txt] = f_oracle.get();
    auto [d_hits, d_txt] = f_docs.get();
    std::vector<std::string> e_hits;
    std::string e_txt;
    if (do_web) {
      auto er = f_ext.get();
      e_hits = std::move(er.first);
      e_txt = std::move(er.second);
    }

    if (cm.matched) {
      dec.cartridge_id = cm.cartridge_id;
      dec.cartridge_title = cm.cartridge_title;
      dec.cartridge_score = cm.cartridge_score;
      dec.mounted_cartridges = cm.mounted_ids;
      dec.mounted_scores = cm.mounted_scores;
      dec.cartridge_cards = cm.card_ids;
      dec.system_kv_cartridge = cm.canonical_kv_prefix;
    }

    const std::string kOracleOpen = "[DETERMINISTIC_SCIENCE_ORACLE]\n";
    const std::string kOracleClose = "[/DETERMINISTIC_SCIENCE_ORACLE]\n";
    const std::string kDocsOpen = "[LOCAL_DOCS]\n";
    const std::string kDocsClose = "[/LOCAL_DOCS]\n";
    const std::string kExtOpen = "[EXTERNAL_RETRIEVAL_UNTRUSTED]\n";
    const std::string kExtClose = "[/EXTERNAL_RETRIEVAL_UNTRUSTED]";

    std::string oracle_block;
    std::string docs_block;
    const bool has_oracle = !o_hits.empty();
    const bool has_docs = !d_hits.empty();
    if (has_oracle && has_docs) {
      const size_t full_oracle_len = kOracleOpen.size() + o_txt.size() + kOracleClose.size();
      const size_t min_docs_reserve = kDocsOpen.size() + kDocsClose.size() + 64;
      size_t oracle_budget = (cfg_.max_verified_chars > min_docs_reserve &&
                              full_oracle_len <= cfg_.max_verified_chars - min_docs_reserve)
                                 ? full_oracle_len
                                 : (cfg_.max_verified_chars / 2);
      oracle_block = wrap_tagged_block_bounded(kOracleOpen, o_txt, kOracleClose, oracle_budget);
      size_t docs_budget = (cfg_.max_verified_chars > oracle_block.size())
                               ? (cfg_.max_verified_chars - oracle_block.size())
                               : 0;
      docs_block = wrap_tagged_block_bounded(kDocsOpen, d_txt, kDocsClose, docs_budget);
    } else if (has_oracle) {
      oracle_block = wrap_tagged_block_bounded(kOracleOpen, o_txt, kOracleClose, cfg_.max_verified_chars);
    } else if (has_docs) {
      docs_block = wrap_tagged_block_bounded(kDocsOpen, d_txt, kDocsClose, cfg_.max_verified_chars);
    }

    if (!oracle_block.empty()) {
      dec.oracle_hits = std::move(o_hits);
      dec.verified_context += oracle_block;
    }
    if (!docs_block.empty()) {
      dec.local_doc_hits = std::move(d_hits);
      dec.verified_context += docs_block;
    }
    if (!e_hits.empty()) {
      std::string ext_block = wrap_tagged_block_bounded(kExtOpen, e_txt, kExtClose, cfg_.max_external_chars);
      if (!ext_block.empty()) {
        dec.external_hits = std::move(e_hits);
        dec.external_context = std::move(ext_block);
      }
    }

    int sources = static_cast<int>(cm.matched) +
                  static_cast<int>(!dec.oracle_hits.empty()) +
                  static_cast<int>(!dec.local_doc_hits.empty()) +
                  static_cast<int>(!dec.external_hits.empty());
    if (sources == 0) dec.route = EpistemicRoute::PureReasoning;
    else if (sources > 1) dec.route = EpistemicRoute::HybridMultiSource;
    else if (cm.matched) dec.route = EpistemicRoute::CartridgeDomain;
    else if (!dec.oracle_hits.empty() || !dec.local_doc_hits.empty()) dec.route = EpistemicRoute::LocalOracle;
    else dec.route = EpistemicRoute::ExternalLookup;

    auto t1 = std::chrono::steady_clock::now();
    dec.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return dec;
  }

 private:
  RouterConfig cfg_;
  cartridge::CartridgeLibrary library_;
};

// ============================================================================
// Drop-In OpenAI-Compatible Smart Router Proxy Handler (`neutr-cartridge serve`)
// ============================================================================
// Fronts strata-openai-server (:8085 Lossless or :8086 Superluminal + ORB1):
//   GET  /health
//   GET  /v1/models                 (proxies upstream /v1/models)
//   GET  /v1/cartridges             (lists loaded .ncrt packs & mount counters)
//   POST /v1/cartridges/reload      (admin-bearer fail-closed hot reload)
//   POST /v1/knowledge/route        (dry-run multi-source routing decision)
//   POST /v1/chat/completions       (auto-routes cartridges + oracle/docs/web,
//                                    injects [NEUTR_KV_CARTRIDGE ...] into system
//                                    boundary, preserves ORB1 fields, relays JSON or SSE)
struct ServeConfig {
  std::string upstream_url = "http://127.0.0.1:8085/v1";
  std::string upstream_api_key;
  std::string client_api_key;  // Optional: if non-empty, requires Bearer token on client routes
  std::string admin_api_key;   // Fail-closed: if empty, POST /v1/cartridges/reload returns 403
  int upstream_timeout_sec = 600;
};

namespace detail {

inline bool has_json_content_type(const http::Request& req) {
  auto it = req.headers.find("content-type");
  if (it == req.headers.end()) return false;
  return http::to_lower(it->second).find("application/json") != std::string::npos;
}

inline bool has_valid_bearer(const http::Request& req, const std::string& expected_token) {
  if (expected_token.empty()) return false;
  auto it = req.headers.find("authorization");
  if (it == req.headers.end()) return false;
  const std::string& val = it->second;
  if (val.size() <= 7) return false;
  if (http::to_lower(val.substr(0, 7)) != "bearer ") return false;
  return http::constant_time_eq(http::trim(val.substr(7)), expected_token);
}

inline std::string join_csv(const std::vector<std::string>& items) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i) out += ",";
    out += items[i];
  }
  return out;
}

}  // namespace detail

inline http::Server::StreamHandler make_router_proxy_handler(
    KnowledgeRouter& router,
    const ServeConfig& scfg) {
  std::string upstream_base = scfg.upstream_url;
  while (!upstream_base.empty() && upstream_base.back() == '/') upstream_base.pop_back();

  return [&router, scfg, upstream_base](const http::Request& req, int client_fd) -> http::ServerResponse {
    auto check_client_auth = [&]() -> bool {
      if (scfg.client_api_key.empty()) return true;
      return detail::has_valid_bearer(req, scfg.client_api_key) ||
             (!scfg.admin_api_key.empty() && detail::has_valid_bearer(req, scfg.admin_api_key));
    };

    if (req.method == "GET" && req.path == "/health") {
      json::Value h = json::Value::object();
      h["status"] = "ok";
      h["engine"] = "neutr-cartridge-router-cpp20";
      h["upstream_url"] = upstream_base;
      h["cartridge_dir"] = router.library().dir_path();
      h["cartridges_loaded"] = static_cast<int64_t>(router.library().count());
      h["cartridge_hot_reloads"] = static_cast<int64_t>(router.library().hot_reload_count());
      h["web_lookup_enabled"] = router.config().enable_web_lookup;
      h["local_doc_dirs"] = static_cast<int64_t>(router.config().local_doc_dirs.size());
      h["client_auth_enabled"] = !scfg.client_api_key.empty();
      h["admin_auth_enabled"] = !scfg.admin_api_key.empty();
      return http::ServerResponse{200, "application/json; charset=utf-8", json::dump(h), {}, false};
    }

    if (req.method == "GET" && (req.path == "/v1/cartridges" || req.path == "/cartridges")) {
      if (!check_client_auth()) {
        return http::ServerResponse{401, "application/json; charset=utf-8",
                                    "{\"error\":\"unauthorized_bearer_required\"}", {}, false};
      }
      json::Value resp = json::Value::object();
      resp["object"] = "list";
      resp["cartridge_dir"] = router.library().dir_path();
      resp["hot_reloads"] = static_cast<int64_t>(router.library().hot_reload_count());
      resp["data"] = router.library().summary_json();
      return http::ServerResponse{200, "application/json; charset=utf-8", json::dump(resp), {}, false};
    }

    if (req.method == "POST" && (req.path == "/v1/cartridges/reload" || req.path == "/v1/knowledge/reload")) {
      if (scfg.admin_api_key.empty()) {
        return http::ServerResponse{403, "application/json; charset=utf-8",
                                    "{\"error\":\"admin_key_not_configured\"}", {}, false};
      }
      if (!detail::has_valid_bearer(req, scfg.admin_api_key)) {
        return http::ServerResponse{401, "application/json; charset=utf-8",
                                    "{\"error\":\"unauthorized_admin_bearer_required\"}", {}, false};
      }
      size_t n = router.reload_cartridges();
      json::Value resp = json::Value::object();
      resp["status"] = "reloaded";
      resp["cartridges_loaded"] = static_cast<int64_t>(n);
      resp["hot_reloads"] = static_cast<int64_t>(router.library().hot_reload_count());
      return http::ServerResponse{200, "application/json; charset=utf-8", json::dump(resp), {}, false};
    }

    if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
      if (!check_client_auth()) {
        return http::ServerResponse{401, "application/json; charset=utf-8",
                                    "{\"error\":\"unauthorized_bearer_required\"}", {}, false};
      }
      auto up = http::get_url(upstream_base + "/models", scfg.upstream_api_key, 15);
      if (up.status <= 0) {
        return http::ServerResponse{502, "application/json; charset=utf-8",
                                    "{\"error\":\"upstream_unreachable\",\"detail\":\"" +
                                        http::json_escape_min(up.error) + "\"}",
                                    {}, false};
      }
      std::string ctype = up.content_type.empty() ? "application/json; charset=utf-8" : up.content_type;
      return http::ServerResponse{up.status, ctype, std::move(up.body), {}, false};
    }

    if (req.method == "POST" && req.path == "/v1/knowledge/route") {
      if (!detail::has_json_content_type(req)) {
        return http::ServerResponse{415, "application/json; charset=utf-8",
                                    "{\"error\":\"content_type_application_json_required\"}", {}, false};
      }
      if (!check_client_auth()) {
        return http::ServerResponse{401, "application/json; charset=utf-8",
                                    "{\"error\":\"unauthorized_bearer_required\"}", {}, false};
      }
      json::Value body = json::parse(req.body);
      std::string prompt = body.has("prompt") ? body.get("prompt").as_string()
                                              : (body.has("query") ? body.get("query").as_string()
                                                                   : extract_latest_user_prompt(body));
      std::string kmode = body.has("knowledge_mode") ? body.get("knowledge_mode").as_string() : "auto";
      std::string cid = body.has("cartridge") ? body.get("cartridge").as_string() : "auto";
      auto dec = router.resolve(prompt, kmode, cid);
      json::Value resp = dec.to_telemetry_json();
      resp["system_kv_cartridge"] = dec.system_kv_cartridge;
      resp["verified_context"] = dec.verified_context;
      resp["external_context"] = dec.external_context;
      return http::ServerResponse{200, "application/json; charset=utf-8", json::dump(resp), {}, false};
    }

    if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
      if (!detail::has_json_content_type(req)) {
        return http::ServerResponse{415, "application/json; charset=utf-8",
                                    "{\"error\":\"content_type_application_json_required\"}", {}, false};
      }
      if (!check_client_auth()) {
        return http::ServerResponse{401, "application/json; charset=utf-8",
                                    "{\"error\":\"unauthorized_bearer_required\"}", {}, false};
      }
      json::Value body = json::parse(req.body);
      std::string user_prompt = extract_latest_user_prompt(body);
      std::string kmode = body.has("neutr_knowledge_mode") ? body.get("neutr_knowledge_mode").as_string() : "auto";
      std::string req_cart = body.has("neutr_cartridge") ? body.get("neutr_cartridge").as_string() : "auto";
      bool want_telemetry = body.get("include_knowledge_telemetry").as_bool(false);
      bool want_stream = body.get("stream").as_bool(false);

      auto dec = router.resolve(user_prompt, kmode, req_cart);
      inject_into_openai_request(body, dec);

      std::vector<std::pair<std::string, std::string>> hdrs = {
          {"X-Neutr-Knowledge-Route", route_name(dec.route)},
          {"X-Neutr-Cartridge-Ids", detail::join_csv(dec.mounted_cartridges)}
      };

      std::string fwd_body = json::dump(body);
      std::string chat_url = upstream_base + "/chat/completions";

      if (want_stream && chat_url.rfind("http://", 0) == 0) {
        if (http::relay_http_post_streaming(client_fd, chat_url, fwd_body, scfg.upstream_api_key,
                                            hdrs, scfg.upstream_timeout_sec)) {
          return http::ServerResponse{200, "", "", {}, true};
        }
        return http::ServerResponse{502, "application/json; charset=utf-8",
                                    "{\"error\":\"upstream_stream_failed\"}", hdrs, false};
      }

      auto up = http::post_json(chat_url, fwd_body, scfg.upstream_api_key, scfg.upstream_timeout_sec);
      if (up.status <= 0) {
        return http::ServerResponse{502, "application/json; charset=utf-8",
                                    "{\"error\":\"upstream_unreachable\",\"detail\":\"" +
                                        http::json_escape_min(up.error) + "\"}",
                                    hdrs, false};
      }

      std::string resp_body = std::move(up.body);
      std::string ctype = up.content_type.empty() ? "application/json; charset=utf-8" : up.content_type;
      if (want_telemetry && up.status == 200 &&
          http::to_lower(ctype).find("application/json") != std::string::npos) {
        try {
          auto parsed = json::parse(resp_body);
          if (parsed.is_object()) {
            parsed["neutr_knowledge"] = dec.to_telemetry_json();
            resp_body = json::dump(parsed);
          }
        } catch (...) {}
      }
      return http::ServerResponse{up.status, ctype, std::move(resp_body), std::move(hdrs), false};
    }

    return http::ServerResponse{404, "application/json; charset=utf-8",
                                "{\"error\":\"not_found\"}", {}, false};
  };
}

}  // namespace knowledge
}  // namespace neutr
