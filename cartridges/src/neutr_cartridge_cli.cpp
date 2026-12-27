// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Standalone Native C++20 CLI for NeuTR Knowledge Cartridges (zero Python).
//
// Subcommands:
//   neutr-cartridge pack <src_dir> <out_dir> [--embed-url <url> | --no-embed] [--embed-model <m>] [--api-key <k>]
//   neutr-cartridge list <cartridge_dir>
//   neutr-cartridge inspect <file.ncrt> [--kv-block]
//   neutr-cartridge route <cartridge_dir> "<query>" [--id auto|<id>] [--top-k 3] [--min-threshold 0.24]
//                         [--max-cartridges 2] [--embed-url <url> | --no-embed] [--show-context] [--show-kv-block]
//   neutr-cartridge upsert <src_dir> <out_dir> --card-json <file> [--merge-threshold 0.58]
//                          [--new-id <id>] [--new-title <title>] [--embed-url <url> | --no-embed]
//   neutr-cartridge audit-ttl <cartridge_dir>
//   neutr-cartridge apply-telemetry <src_dir> <out_dir> --log <hits.jsonl> [--keep-log] [--embed-url <url> | --no-embed]
//   neutr-cartridge prune-low-lift <src_dir> <out_dir> [--min-hits 20] [--min-lift 0.05] [--dry-run] [--embed-url <url> | --no-embed]
//   neutr-cartridge prewarm-kv <cartridge_dir> [--ids a,b | --all] [--server-url http://127.0.0.1:8085/v1]
//                              [--model <model>] [--api-key <k>] [--system-preamble <text>] [--no-verify]
//   neutr-cartridge kv-status [--server-url http://127.0.0.1:8085] [--api-key <k>]
//   neutr-cartridge resolve <cartridge_dir> "<query>" [--mode auto|none|cartridge_only|full]
//                           [--cartridge auto|<id>|none] [--threshold 0.30] [--max-cartridges 2]
//                           [--local-doc-dir <dir>] [--enable-web-lookup] [--embed-url <url> | --no-embed]
//                           [--show-context]
//   neutr-cartridge serve <cartridge_dir> [--host 127.0.0.1] [--port 8094]
//                         [--upstream-url http://127.0.0.1:8085/v1] [--upstream-api-key <k>]
//                         [--embed-url <url> | --no-embed] [--embed-model <m>] [--local-doc-dir <dir>]
//                         [--threshold 0.30] [--max-cartridges 2] [--enable-web-lookup]
//                         [--api-key <k>] [--admin-key <k>] [--workers 16]
//   neutr-cartridge self-test

#include "neutr_cartridge.hpp"
#include "neutr_knowledge_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace neutr;

namespace {

double round2(double x) { return std::round(x * 100.0) / 100.0; }
double round4(double x) { return std::round(x * 10000.0) / 10000.0; }

std::string resolve_api_key(const std::string& explicit_key) {
  if (!explicit_key.empty()) return explicit_key;
  if (const char* env_key = std::getenv("OPENAI_API_KEY"); env_key && env_key[0] != '\0') {
    return std::string(env_key);
  }
  return "";
}

void embed_cartridge_cards(
    cartridge::Cartridge& c,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key) {
  if (embed_url.empty()) return;
  std::vector<float> sum_vec;
  int n_emb = 0;
  for (auto& card : c.cards) {
    std::string txt = c.title + " -- " + card.topic + "\n" + card.content;
    card.embedding = cartridge::fetch_embedding(embed_url, api_key, txt, embed_model);
    if (!card.embedding.empty()) {
      if (sum_vec.empty()) sum_vec.assign(card.embedding.size(), 0.0f);
      if (card.embedding.size() == sum_vec.size()) {
        for (size_t i = 0; i < sum_vec.size(); ++i) sum_vec[i] += card.embedding[i];
        ++n_emb;
      }
    }
  }
  if (n_emb > 0) {
    c.embed_dim = static_cast<uint32_t>(sum_vec.size());
    c.centroid = std::move(sum_vec);
    cartridge::l2_normalize(c.centroid);
  }
}

void repack_single_cartridge(
    cartridge::Cartridge& target,
    const std::string& src_dir,
    const std::string& out_dir,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key) {
  std::filesystem::create_directories(out_dir);
  std::string target_json = src_dir + "/" + target.id + ".json";
  cartridge::save_source_json(target, target_json);
  embed_cartridge_cards(target, embed_url, embed_model, api_key);
  std::string final_ncrt = out_dir + "/" + target.id + ".ncrt";
  cartridge::save_ncrt(target, final_ncrt);
}

int cmd_pack(
    const std::string& src_dir,
    const std::string& out_dir,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key) {
  std::filesystem::create_directories(out_dir);
  std::vector<std::string> files;
  for (const auto& ent : std::filesystem::directory_iterator(src_dir)) {
    if (!ent.is_regular_file() || ent.path().extension() != ".json") continue;
    std::string fn = ent.path().filename().string();
    if (fn.find(".proposal.json") != std::string::npos) continue;
    files.push_back(ent.path().string());
  }
  std::sort(files.begin(), files.end());

  int packed = 0;
  for (const auto& jf : files) {
    auto c = cartridge::load_source_json(jf);
    if (c.id.empty()) continue;
    embed_cartridge_cards(c, embed_url, embed_model, api_key);
    std::string out_ncrt = out_dir + "/" + c.id + ".ncrt";
    cartridge::save_ncrt(c, out_ncrt);
    auto verified = cartridge::load_ncrt_fail_closed(out_ncrt);
    auto fsize = std::filesystem::file_size(out_ncrt);
    std::cout << "[pack] " << verified.id << " -> " << out_ncrt
              << " (" << fsize << " B, cards=" << verified.cards.size()
              << ", embed_dim=" << verified.embed_dim
              << ", crc=0x" << std::hex << std::setw(8) << std::setfill('0')
              << verified.crc32 << std::dec << ")\n";
    ++packed;
  }
  std::cout << "[pack] Packed and CRC32-verified " << packed
            << " cartridges into " << out_dir << "\n";
  return 0;
}

int cmd_list(const std::string& dir) {
  cartridge::CartridgeLibrary lib;
  lib.load_directory(dir);
  std::cout << json::dump(lib.summary_json()) << "\n";
  return 0;
}

int cmd_inspect(const std::string& ncrt_path, bool show_kv_block) {
  auto c = cartridge::load_ncrt_fail_closed(ncrt_path);
  if (show_kv_block) {
    std::cout << cartridge::render_canonical_kv_block(c) << "\n";
    return 0;
  }
  json::Value out = json::Value::object();
  out["id"] = c.id;
  out["title"] = c.title;
  out["version"] = c.version;
  out["description"] = c.description;
  out["embed_dim"] = static_cast<int64_t>(c.embed_dim);
  out["crc32"] = static_cast<int64_t>(c.crc32);
  out["provenance_tag"] = static_cast<int>(c.provenance_tag);
  out["provenance_name"] = cartridge::provenance_tag_name(c.provenance_tag);
  json::Value kws = json::Value::array();
  for (const auto& k : c.keywords) kws.push_back(k);
  out["keywords"] = std::move(kws);
  json::Value cards = json::Value::array();
  for (const auto& card : c.cards) {
    json::Value co = json::Value::object();
    co["id"] = card.card_id;
    co["topic"] = card.topic;
    co["zone"] = static_cast<int>(card.zone);
    co["immutable"] = (card.zone == cartridge::ZONE_A_IMMUTABLE_CANON);
    co["valid_until_ts"] = card.valid_until_ts;
    co["source_uri"] = card.source_uri;
    co["hit_count"] = static_cast<int64_t>(card.hit_count);
    co["verified_pass_hits"] = static_cast<int64_t>(card.verified_pass_hits);
    co["verified_fail_hits"] = static_cast<int64_t>(card.verified_fail_hits);
    co["content_chars"] = static_cast<int64_t>(card.content.size());
    co["has_embedding"] = !card.embedding.empty();
    cards.push_back(std::move(co));
  }
  out["cards"] = std::move(cards);
  std::cout << json::dump(out) << "\n";
  return 0;
}

int cmd_route(
    const std::string& dir,
    const std::string& query,
    const std::string& req_id,
    int top_k,
    double min_threshold,
    int max_cartridges,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key,
    bool show_context,
    bool show_kv_block) {
  cartridge::CartridgeLibrary lib;
  lib.set_embed_endpoint(embed_url, api_key, embed_model);
  lib.load_directory(dir);
  auto m = lib.route(query, req_id, top_k, min_threshold, max_cartridges);

  json::Value out = json::Value::object();
  out["matched"] = m.matched;
  out["cartridge_id"] = m.cartridge_id;
  out["cartridge_title"] = m.cartridge_title;
  out["score"] = m.cartridge_score;
  out["elapsed_ms"] = round2(m.elapsed_ms);
  json::Value mids = json::Value::array();
  for (const auto& id : m.mounted_ids) mids.push_back(id);
  out["mounted_ids"] = std::move(mids);
  json::Value mscores = json::Value::array();
  for (double sc : m.mounted_scores) mscores.push_back(sc);
  out["mounted_scores"] = std::move(mscores);
  json::Value ids = json::Value::array();
  for (const auto& cid : m.card_ids) ids.push_back(cid);
  out["card_ids"] = std::move(ids);
  out["injected_chars"] = static_cast<int64_t>(m.injected_context.size());
  out["canonical_kv_chars"] = static_cast<int64_t>(m.canonical_kv_prefix.size());
  if (show_context) out["injected_context"] = m.injected_context;
  if (show_kv_block) out["canonical_kv_prefix"] = m.canonical_kv_prefix;
  std::cout << json::dump(out) << "\n";
  return 0;
}

int cmd_upsert(
    const std::string& src_dir,
    const std::string& out_dir,
    const std::string& card_json_path,
    double merge_threshold,
    const std::string& new_id,
    const std::string& new_title,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key) {
  std::ifstream ifs(card_json_path);
  if (!ifs) {
    std::cerr << "[upsert] Cannot open card JSON: " << card_json_path << "\n";
    return 1;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  auto cj = json::parse(oss.str());

  cartridge::KnowledgeCard nc;
  nc.card_id = cj.get("id").as_string();
  nc.topic = cj.get("topic").as_string();
  nc.content = cj.get("content").as_string();
  nc.zone = (cj.has("immutable") && cj.get("immutable").as_bool(false))
                ? static_cast<uint8_t>(cartridge::ZONE_A_IMMUTABLE_CANON)
                : static_cast<uint8_t>(cj.has("zone") ? cj.get("zone").as_int(cartridge::ZONE_B_LIVING)
                                                      : static_cast<int64_t>(cartridge::ZONE_B_LIVING));
  nc.valid_until_ts = cj.get("valid_until_ts").as_int(0);
  nc.source_uri = cj.get("source_uri").as_string();
  if (cj.get("tags").is_array()) {
    for (const auto& t : cj.get("tags").arr) nc.tags.push_back(t.as_string());
  }
  if (nc.card_id.empty() || nc.topic.empty() || nc.content.empty()) {
    std::cerr << "[upsert] Card requires non-empty id, topic, and content\n";
    return 2;
  }

  std::filesystem::create_directories(src_dir);
  std::filesystem::create_directories(out_dir);

  // Fail-closed Zone-A scan across all cartridges BEFORE routing:
  // an automated Zone-B upsert cannot bypass Zone-A immutability by targeting another cartridge.
  for (const auto& ent : std::filesystem::directory_iterator(src_dir)) {
    if (!ent.is_regular_file() || ent.path().extension() != ".json") continue;
    std::string fname = ent.path().filename().string();
    if (fname.find(".proposal.json") != std::string::npos) continue;
    try {
      auto existing_cart = cartridge::load_source_json(ent.path().string());
      for (const auto& existing : existing_cart.cards) {
        if (existing.card_id == nc.card_id &&
            existing.zone == cartridge::ZONE_A_IMMUTABLE_CANON &&
            nc.zone != cartridge::ZONE_A_IMMUTABLE_CANON) {
          std::string prop_path = src_dir + "/" + existing_cart.id + "." + nc.card_id + ".proposal.json";
          std::ofstream pfs(prop_path, std::ios::trunc);
          pfs << json::dump(cj) << "\n";
          json::Value out = json::Value::object();
          out["action"] = "ZONE_A_IMMUTABLE_PROPOSAL_STAGED";
          out["cartridge_id"] = existing_cart.id;
          out["card_id"] = nc.card_id;
          out["proposal_path"] = prop_path;
          std::cout << json::dump(out) << "\n";
          return 0;
        }
      }
    } catch (...) {}
  }

  cartridge::CartridgeLibrary lib;
  lib.set_embed_endpoint(embed_url, api_key, embed_model);
  lib.load_directory(out_dir);

  std::string probe = nc.topic + " " + nc.content;
  auto m = lib.route(probe, "auto", 1, merge_threshold, 1);

  std::string target_id;
  std::string action;
  cartridge::Cartridge target;
  if (m.matched && !m.cartridge_id.empty() &&
      std::filesystem::exists(src_dir + "/" + m.cartridge_id + ".json")) {
    target_id = m.cartridge_id;
    target = cartridge::load_source_json(src_dir + "/" + target_id + ".json");
    bool replaced = false;
    for (auto& existing : target.cards) {
      if (existing.card_id == nc.card_id) {
        existing = nc;
        replaced = true;
        break;
      }
    }
    if (!replaced) target.cards.push_back(nc);
    for (const auto& t : nc.tags) {
      if (std::find(target.keywords.begin(), target.keywords.end(), t) == target.keywords.end()) {
        target.keywords.push_back(t);
      }
    }
    action = replaced ? "UPDATED_EXISTING_CARD" : "MERGED_INTO_EXISTING";
  } else {
    target_id = !new_id.empty() ? new_id : ("custom-" + nc.card_id);
    target.id = target_id;
    target.title = !new_title.empty() ? new_title : nc.topic;
    target.version = "1.0.0";
    target.description = nc.topic;
    target.keywords = nc.tags;
    target.provenance_tag = cartridge::PROV_VERIFIED_TOOL;
    target.cards.push_back(nc);
    action = "CREATED_NEW_CARTRIDGE";
  }

  repack_single_cartridge(target, src_dir, out_dir, embed_url, embed_model, api_key);

  json::Value out = json::Value::object();
  out["action"] = action;
  out["cartridge_id"] = target_id;
  out["match_score"] = m.cartridge_score;
  out["merge_threshold"] = merge_threshold;
  out["total_cards"] = static_cast<int64_t>(target.cards.size());
  std::cout << json::dump(out) << "\n";
  return 0;
}

int cmd_audit_ttl(const std::string& dir) {
  int64_t now = static_cast<int64_t>(std::time(nullptr));
  json::Value out = json::Value::object();
  out["checked_ts"] = now;
  json::Value expired = json::Value::array();
  json::Value low_lift = json::Value::array();
  int total_cards = 0, zone_a = 0, zone_b = 0;

  for (const auto& ent : std::filesystem::directory_iterator(dir)) {
    if (!ent.is_regular_file() || ent.path().extension() != ".ncrt") continue;
    auto c = cartridge::load_ncrt_fail_closed(ent.path().string());
    for (const auto& card : c.cards) {
      ++total_cards;
      if (card.zone == cartridge::ZONE_A_IMMUTABLE_CANON) ++zone_a;
      else ++zone_b;
      if (cartridge::is_card_expired(card, now)) {
        json::Value e = json::Value::object();
        e["cartridge"] = c.id;
        e["card_id"] = card.card_id;
        e["expired_ts"] = card.valid_until_ts;
        expired.push_back(std::move(e));
      }
      if (card.zone != cartridge::ZONE_A_IMMUTABLE_CANON && card.hit_count >= 20) {
        double lift = static_cast<double>(card.verified_pass_hits) /
                      std::max<uint32_t>(1, card.hit_count);
        if (lift < 0.05) {
          json::Value l = json::Value::object();
          l["cartridge"] = c.id;
          l["card_id"] = card.card_id;
          l["hit_count"] = static_cast<int64_t>(card.hit_count);
          l["verified_lift"] = round4(lift);
          low_lift.push_back(std::move(l));
        }
      }
    }
  }
  out["total_cards"] = total_cards;
  out["zone_a_immutable"] = zone_a;
  out["zone_b_living"] = zone_b;
  out["expired_cards"] = std::move(expired);
  out["low_lift_cards"] = std::move(low_lift);
  std::cout << json::dump(out) << "\n";
  return 0;
}

int cmd_apply_telemetry(
    const std::string& src_dir,
    const std::string& out_dir,
    const std::string& log_path,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key,
    bool keep_log) {
  std::string read_path = log_path;
  std::string proc_path = log_path + ".processing." + std::to_string(static_cast<long long>(::getpid()));
  if (!keep_log) {
    http::ScopedFileLock flk(log_path + ".lock");
    if (!std::filesystem::exists(log_path)) {
      json::Value out = json::Value::object();
      out["events_processed"] = 0;
      out["cartridges_updated"] = 0;
      out["note"] = "no_telemetry_log";
      std::cout << json::dump(out) << "\n";
      return 0;
    }
    std::error_code ec;
    std::filesystem::rename(log_path, proc_path, ec);
    if (!ec) read_path = proc_path;
  }

  std::ifstream ifs(read_path);
  if (!ifs) {
    json::Value out = json::Value::object();
    out["events_processed"] = 0;
    out["cartridges_updated"] = 0;
    out["note"] = "no_telemetry_log";
    std::cout << json::dump(out) << "\n";
    return 0;
  }

  struct Delta { uint32_t hits = 0, pass = 0, fail = 0; };
  std::map<std::string, std::map<std::string, Delta>> deltas;
  int events = 0;
  std::string line;
  while (std::getline(ifs, line)) {
    line = http::trim(line);
    if (line.empty()) continue;
    try {
      auto ev = json::parse(line);
      bool vp = ev.get("verified_pass").as_bool(false);
      bool vf = ev.get("verified_fail").as_bool(false);
      const auto& cards = ev.get("cards");
      if (!cards.is_array()) continue;
      ++events;
      for (const auto& c : cards.arr) {
        std::string full = c.as_string();
        size_t col = full.find(':');
        if (col == std::string::npos || col == 0 || col + 1 >= full.size()) continue;
        std::string cid = full.substr(0, col);
        std::string kid = full.substr(col + 1);
        auto& d = deltas[cid][kid];
        ++d.hits;
        if (vp) ++d.pass;
        if (vf) ++d.fail;
      }
    } catch (...) {}
  }
  ifs.close();

  int updated_carts = 0, updated_cards = 0;
  for (const auto& [cid, card_map] : deltas) {
    std::string jpath = src_dir + "/" + cid + ".json";
    if (!std::filesystem::exists(jpath)) continue;
    auto cart = cartridge::load_source_json(jpath);
    bool changed = false;
    for (auto& card : cart.cards) {
      auto it = card_map.find(card.card_id);
      if (it != card_map.end()) {
        card.hit_count += it->second.hits;
        card.verified_pass_hits += it->second.pass;
        card.verified_fail_hits += it->second.fail;
        changed = true;
        ++updated_cards;
      }
    }
    if (changed) {
      repack_single_cartridge(cart, src_dir, out_dir, embed_url, embed_model, api_key);
      ++updated_carts;
    }
  }

  if (!keep_log && read_path == proc_path) {
    if (events > 0) {
      std::ofstream archive(log_path + ".applied", std::ios::app);
      std::ifstream src_in(proc_path);
      if (archive && src_in) archive << src_in.rdbuf();
    }
    std::error_code ec;
    std::filesystem::remove(proc_path, ec);
  }

  json::Value out = json::Value::object();
  out["events_processed"] = events;
  out["cartridges_updated"] = updated_carts;
  out["cards_updated"] = updated_cards;
  std::cout << json::dump(out) << "\n";
  return 0;
}

int cmd_prune_low_lift(
    const std::string& src_dir,
    const std::string& out_dir,
    uint32_t min_hits,
    double min_lift,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key,
    bool dry_run) {
  int64_t now = static_cast<int64_t>(std::time(nullptr));
  std::string archive_path = src_dir + "/_pruned_zone_b_archive.jsonl";
  int pruned_expired = 0, pruned_low_lift = 0, protected_zone_a = 0, carts_repacked = 0;
  json::Value pruned_list = json::Value::array();

  for (const auto& ent : std::filesystem::directory_iterator(src_dir)) {
    if (!ent.is_regular_file() || ent.path().extension() != ".json") continue;
    std::string fname = ent.path().filename().string();
    if (fname.find(".proposal.json") != std::string::npos) continue;
    auto cart = cartridge::load_source_json(ent.path().string());
    if (cart.id.empty()) continue;

    std::vector<cartridge::KnowledgeCard> kept;
    bool changed = false;
    for (auto& card : cart.cards) {
      bool is_expired = (card.valid_until_ts > 0 && card.valid_until_ts < now);
      bool is_low_lift = (card.hit_count >= min_hits &&
                          (static_cast<double>(card.verified_pass_hits) /
                           std::max<uint32_t>(1, card.hit_count)) < min_lift);
      if (is_expired || is_low_lift) {
        if (card.zone == cartridge::ZONE_A_IMMUTABLE_CANON) {
          ++protected_zone_a;
          kept.push_back(std::move(card));
          continue;
        }
        changed = true;
        if (is_expired) ++pruned_expired;
        else ++pruned_low_lift;
        json::Value rec = json::Value::object();
        rec["ts"] = now;
        rec["cartridge_id"] = cart.id;
        rec["card_id"] = card.card_id;
        rec["reason"] = is_expired ? "ttl_expired" : "low_verified_lift";
        rec["hit_count"] = static_cast<int64_t>(card.hit_count);
        rec["verified_pass_hits"] = static_cast<int64_t>(card.verified_pass_hits);
        rec["verified_fail_hits"] = static_cast<int64_t>(card.verified_fail_hits);
        if (!dry_run) {
          std::ofstream afs(archive_path, std::ios::app);
          if (afs) afs << json::dump(rec) << "\n";
        }
        pruned_list.push_back(std::move(rec));
      } else {
        kept.push_back(std::move(card));
      }
    }

    if (changed && !dry_run) {
      if (!kept.empty()) {
        cart.cards = std::move(kept);
        repack_single_cartridge(cart, src_dir, out_dir, embed_url, embed_model, api_key);
        ++carts_repacked;
      } else {
        std::error_code rec;
        std::filesystem::remove(out_dir + "/" + cart.id + ".ncrt", rec);
        std::filesystem::remove(src_dir + "/" + cart.id + ".json", rec);
        ++carts_repacked;
      }
    }
  }

  json::Value out = json::Value::object();
  out["dry_run"] = dry_run;
  out["pruned_expired"] = pruned_expired;
  out["pruned_low_lift"] = pruned_low_lift;
  out["protected_zone_a_skipped"] = protected_zone_a;
  out["cartridges_repacked"] = carts_repacked;
  out["pruned"] = std::move(pruned_list);
  std::cout << json::dump(out) << "\n";
  return 0;
}

json::Value fetch_health_json(const std::string& base_url, const std::string& api_key) {
  std::string url = base_url;
  while (!url.empty() && url.back() == '/') url.pop_back();
  if (url.size() >= 3 && url.substr(url.size() - 3) == "/v1") url = url.substr(0, url.size() - 3);
  auto resp = http::get_url(url + "/health", api_key, 10);
  if (resp.status != 200 || resp.body.empty()) return json::Value::object();
  try {
    return json::parse(resp.body);
  } catch (...) {
    return json::Value::object();
  }
}

int cmd_kv_status(const std::string& server_url, const std::string& api_key) {
  auto h = fetch_health_json(server_url, api_key);
  json::Value out = json::Value::object();
  out["server"] = server_url;
  out["kv_global_dtype"] = h.get("kv_global_dtype");
  out["prefix_cache_gpu_entries"] = h.get("prefix_cache_gpu_entries");
  out["prefix_cache_gpu_hits"] = h.get("prefix_cache_gpu_hits");
  out["prefix_cache_gpu_mb"] = h.get("prefix_cache_gpu_mb");
  out["prefix_cache_ram_entries"] = h.get("prefix_cache_entries");
  out["prefix_cache_ram_hits"] = h.get("prefix_cache_hits");
  out["prefix_cache_disk_entries"] = h.get("prefix_cache_disk_entries");
  out["prefix_cache_disk_hits"] = h.get("prefix_cache_disk_hits");
  out["segment_cache_entries"] = h.get("segment_cache_entries");
  out["segment_cache_hits"] = h.get("segment_cache_hits");
  out["segment_cache_tokens_saved"] = h.get("segment_cache_tokens_saved");
  std::cout << json::dump(out) << "\n";
  return 0;
}

// Pre-warm canonical KV cartridge blocks into strata-openai-server's RadixCoW GPU/RAM/NVMe
// prefix cache using zero-decode POST /v1/prefill (with fallback to /v1/chat/completions).
int cmd_prewarm_kv(
    const std::string& dir,
    const std::string& ids_csv,
    const std::string& server_url,
    const std::string& model_name,
    const std::string& api_key,
    const std::string& system_preamble,
    bool verify_hit) {
  std::vector<std::string> targets;
  if (!ids_csv.empty() && ids_csv != "all") {
    std::istringstream iss(ids_csv);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
      tok = http::trim(tok);
      if (!tok.empty()) targets.push_back(dir + "/" + tok + ".ncrt");
    }
  } else {
    for (const auto& ent : std::filesystem::directory_iterator(dir)) {
      if (ent.is_regular_file() && ent.path().extension() == ".ncrt") {
        targets.push_back(ent.path().string());
      }
    }
    std::sort(targets.begin(), targets.end());
  }

  auto h_before = fetch_health_json(server_url, api_key);
  int64_t gpu_hits_0 = h_before.get("prefix_cache_gpu_hits").as_int(0);
  int64_t ram_hits_0 = h_before.get("prefix_cache_hits").as_int(0);
  int64_t seg_saved_0 = h_before.get("segment_cache_tokens_saved").as_int(0);

  auto send_probe = [&](const std::string& sys_prompt, const std::string& user_msg) -> std::pair<bool, double> {
    std::string url = server_url;
    while (!url.empty() && url.back() == '/') url.pop_back();

    json::Value pbody = json::Value::object();
    pbody["model"] = model_name;
    json::Value pmsgs = json::Value::array();
    {
      json::Value m = json::Value::object();
      m["role"] = "system";
      m["content"] = sys_prompt;
      pmsgs.push_back(std::move(m));
    }
    {
      json::Value m = json::Value::object();
      m["role"] = "user";
      m["content"] = user_msg;
      pmsgs.push_back(std::move(m));
    }
    pbody["messages"] = std::move(pmsgs);

    auto pr = http::post_json(url + "/prefill", json::dump(pbody), api_key, 180);
    if (pr.status == 200) {
      return {true, pr.elapsed_sec * 1000.0};
    }

    pbody["max_tokens"] = 1;
    pbody["temperature"] = 0.0;
    auto resp = http::post_json(url + "/chat/completions", json::dump(pbody), api_key, 180);
    return {resp.status == 200, resp.elapsed_sec * 1000.0};
  };

  const std::string preamble = system_preamble.empty()
      ? "You are a precise technical assistant. Ground factual answers in the mounted knowledge cartridge below."
      : system_preamble;

  json::Value items = json::Value::array();
  for (const auto& f : targets) {
    if (!std::filesystem::exists(f)) continue;
    auto c = cartridge::load_ncrt_fail_closed(f);
    std::string kv_block = cartridge::render_canonical_kv_block(c);
    std::string sys_prompt = preamble + "\n\n" + kv_block;

    std::string u1 = "Warm and lock the canonical KV prefix snapshot for cartridge " + c.id +
                     " into GPU VRAM and Host RAM prefix memory for fast reuse. Acknowledge readiness briefly.";
    auto [ok1, cold_ms] = send_probe(sys_prompt, u1);

    double warm_ms = 0.0;
    bool ok2 = false;
    if (verify_hit && ok1) {
      std::string u2 = "Verify prefix-cache reuse on a distinct user turn for cartridge " + c.id +
                       " covering " + c.title + " without recomputing the system cartridge block. Reply with OK.";
      auto p2 = send_probe(sys_prompt, u2);
      ok2 = p2.first;
      warm_ms = p2.second;
    }

    json::Value row = json::Value::object();
    row["id"] = c.id;
    row["cards"] = static_cast<int64_t>(c.cards.size());
    row["system_chars"] = static_cast<int64_t>(sys_prompt.size());
    row["compiled_ok"] = ok1;
    row["cold_ms"] = round2(cold_ms);
    if (verify_hit) {
      row["warm_hit_ok"] = ok2;
      row["warm_ms"] = round2(warm_ms);
      row["speedup"] = (warm_ms > 0.1) ? round2(cold_ms / warm_ms) : 0.0;
    }
    items.push_back(std::move(row));
  }

  auto h_after = fetch_health_json(server_url, api_key);
  json::Value summary = json::Value::object();
  summary["server"] = server_url;
  summary["compiled_cartridges"] = static_cast<int64_t>(items.arr.size());
  summary["gpu_kv_entries"] = h_after.get("prefix_cache_gpu_entries");
  summary["gpu_kv_mb"] = h_after.get("prefix_cache_gpu_mb");
  summary["gpu_kv_hits_delta"] = h_after.get("prefix_cache_gpu_hits").as_int(0) - gpu_hits_0;
  summary["ram_kv_hits_delta"] = h_after.get("prefix_cache_hits").as_int(0) - ram_hits_0;
  summary["segment_tokens_saved_delta"] = h_after.get("segment_cache_tokens_saved").as_int(0) - seg_saved_0;
  summary["items"] = std::move(items);
  std::cout << json::dump(summary) << "\n";
  return 0;
}

int cmd_selftest() {
  std::string td = "/tmp/neutr_cartridge_selftest_" + std::to_string(static_cast<long long>(::getpid()));
  std::filesystem::remove_all(td);
  std::filesystem::create_directories(td);

  auto fail = [&](const char* msg) -> int {
    std::filesystem::remove_all(td);
    std::cerr << "[FAIL] " << msg << "\n";
    return 1;
  };

  cartridge::Cartridge c1;
  c1.id = "founder-finance";
  c1.title = "Startup Founder OS";
  c1.description = "Delaware C-Corp formation, 83(b) election, SAFE fundraising, 409A, runway";
  c1.keywords = {"83(b)", "delaware", "safe", "409a", "vesting", "runway"};
  {
    cartridge::KnowledgeCard k1;
    k1.card_id = "formation_83b";
    k1.topic = "Delaware C-Corp & 83(b) Election";
    k1.tags = {"83(b)", "vesting", "incorporation"};
    k1.content = "File IRS Section 83(b) election within 30 calendar days of restricted stock grant.";
    k1.zone = cartridge::ZONE_A_IMMUTABLE_CANON;
    c1.cards.push_back(std::move(k1));
  }
  cartridge::save_ncrt(c1, td + "/founder-finance.ncrt");

  cartridge::Cartridge c2;
  c2.id = "gpu-kernels";
  c2.title = "Blackwell & Hopper Quantization";
  c2.description = "Planar-P6 NVFP4 scales, speculative decoding, RadixCoW KV prefix cache";
  c2.keywords = {"nvfp4", "planar-p6", "dflash2", "radixcow", "prefix-cache"};
  {
    cartridge::KnowledgeCard k2;
    k2.card_id = "nvfp4_p6";
    k2.topic = "Planar-P6 NVFP4 & DFlash-2";
    k2.tags = {"nvfp4", "planar-p6", "dflash2"};
    k2.content = "Planar-P6 packs 6-bit offset-exponent scales at 4.375 bpw with bit-exact parity.";
    k2.zone = cartridge::ZONE_B_LIVING;
    c2.cards.push_back(std::move(k2));
  }
  cartridge::save_ncrt(c2, td + "/gpu-kernels.ncrt");

  // 1. CRC32 tamper detection
  std::string bad = td + "/tampered.ncrt";
  std::filesystem::copy_file(td + "/founder-finance.ncrt", bad);
  {
    std::fstream fs(bad, std::ios::binary | std::ios::in | std::ios::out);
    fs.seekp(30);
    char ch = 0;
    fs.read(&ch, 1);
    ch ^= 0x5A;
    fs.seekp(30);
    fs.write(&ch, 1);
  }
  bool caught = false;
  try { (void)cartridge::load_ncrt_fail_closed(bad); } catch (...) { caught = true; }
  if (!caught) return fail("CRC32 tamper check did not reject corrupted .ncrt");
  std::filesystem::remove(bad);

  // 2. Lexical routing & deterministic canonical KV prefix
  cartridge::CartridgeLibrary lib;
  if (lib.load_directory(td) != 2) return fail("Expected 2 cartridges loaded");
  auto m1 = lib.route("When is the deadline to file my 83(b) election for Delaware C-Corp vesting?");
  if (!m1.matched || m1.cartridge_id != "founder-finance") return fail("Failed routing to founder-finance");
  auto m2 = lib.route("How does Planar-P6 NVFP4 pack scales for DFlash-2?");
  if (!m2.matched || m2.cartridge_id != "gpu-kernels") return fail("Failed routing to gpu-kernels");
  if (m1.canonical_kv_prefix.find("[NEUTR_KV_CARTRIDGE id=founder-finance") == std::string::npos) {
    return fail("Missing canonical KV header");
  }

  // 3. Zone-A immunity + apply-telemetry + prune-low-lift
  std::string src_td = td + "/src";
  std::string out_td = td + "/out";
  std::filesystem::create_directories(src_td);
  std::filesystem::create_directories(out_td);
  c1.cards[0].zone = cartridge::ZONE_A_IMMUTABLE_CANON;
  c1.cards[0].valid_until_ts = 1000LL;
  c1.cards[0].hit_count = 25;
  c1.cards[0].verified_pass_hits = 0;
  {
    cartridge::KnowledgeCard z_bad;
    z_bad.card_id = "stale_zone_b";
    z_bad.topic = "Stale Fact";
    z_bad.content = "Outdated operational note.";
    z_bad.zone = cartridge::ZONE_B_LIVING;
    z_bad.valid_until_ts = 1000LL;
    c1.cards.push_back(z_bad);

    cartridge::KnowledgeCard z_good;
    z_good.card_id = "fresh_zone_b";
    z_good.topic = "Fresh Fact";
    z_good.content = "Active verified living card.";
    z_good.zone = cartridge::ZONE_B_LIVING;
    c1.cards.push_back(z_good);
  }
  cartridge::save_source_json(c1, src_td + "/founder-finance.json");
  cartridge::save_ncrt(c1, out_td + "/founder-finance.ncrt");

  std::string tlog = td + "/hits.jsonl";
  {
    std::ofstream tf(tlog, std::ios::trunc);
    tf << "{\"cards\":[\"founder-finance:fresh_zone_b\"],\"verified_pass\":true,\"verified_fail\":false}\n";
  }
  if (cmd_apply_telemetry(src_td, out_td, tlog, "", "", "", true) != 0) {
    return fail("apply-telemetry failed");
  }
  auto after_tel = cartridge::load_ncrt_fail_closed(out_td + "/founder-finance.ncrt");
  bool saw_hit = false;
  for (const auto& cc : after_tel.cards) {
    if (cc.card_id == "fresh_zone_b" && cc.hit_count == 1 && cc.verified_pass_hits == 1) {
      saw_hit = true;
    }
  }
  if (!saw_hit) return fail("Telemetry hit not recorded");

  if (cmd_prune_low_lift(src_td, out_td, 20, 0.05, "", "", "", false) != 0) {
    return fail("prune-low-lift failed");
  }
  auto after_prune = cartridge::load_ncrt_fail_closed(out_td + "/founder-finance.ncrt");
  bool has_zone_a = false, has_stale_b = false, has_fresh_b = false;
  for (const auto& cc : after_prune.cards) {
    if (cc.card_id == "formation_83b") has_zone_a = true;
    if (cc.card_id == "stale_zone_b") has_stale_b = true;
    if (cc.card_id == "fresh_zone_b") has_fresh_b = true;
  }
  if (!has_zone_a || has_stale_b || !has_fresh_b) {
    return fail("Zone-A preservation or Zone-B TTL prune invariant failed");
  }

  std::filesystem::remove_all(td);
  std::cout << "[PASS] neutr-cartridge self-test: NCRT0002 CRC32 + Zone-A/B governance + telemetry + prune + routing ("
            << m1.cartridge_id << "=" << m1.cartridge_score << ", "
            << m2.cartridge_id << "=" << m2.cartridge_score << ")\n";
  return 0;
}

int cmd_resolve(
    const std::string& dir,
    const std::string& query,
    const std::string& knowledge_mode,
    const std::string& requested_cartridge,
    double threshold,
    int top_k,
    int max_cartridges,
    const std::vector<std::string>& local_doc_dirs,
    bool enable_web_lookup,
    const std::string& embed_url,
    const std::string& embed_model,
    const std::string& api_key,
    bool show_context) {
  knowledge::RouterConfig cfg;
  cfg.cartridge_dir = dir;
  cfg.embed_url = embed_url;
  cfg.embed_model = embed_model;
  cfg.embed_api_key = api_key;
  cfg.local_doc_dirs = local_doc_dirs;
  cfg.enable_web_lookup = enable_web_lookup;
  cfg.cartridge_threshold = threshold;
  cfg.top_k_cards = top_k;
  cfg.max_cartridges = max_cartridges;

  knowledge::KnowledgeRouter router(std::move(cfg));
  auto dec = router.resolve(query, knowledge_mode, requested_cartridge);
  json::Value out = dec.to_telemetry_json();
  if (show_context) {
    out["system_kv_cartridge"] = dec.system_kv_cartridge;
    out["verified_context"] = dec.verified_context;
    out["external_context"] = dec.external_context;
  }
  std::cout << json::dump(out) << "\n";
  return 0;
}

int cmd_serve(
    const std::string& host,
    int port,
    size_t workers,
    knowledge::RouterConfig rcfg,
    knowledge::ServeConfig scfg) {
  knowledge::KnowledgeRouter router(std::move(rcfg));
  auto handler = knowledge::make_router_proxy_handler(router, scfg);
  http::Server srv(host, port, std::move(handler), workers, std::max<size_t>(64, workers * 4));
  if (!srv.bind_and_listen()) {
    std::cerr << "[serve] Failed to bind " << host << ":" << port << "\n";
    return 1;
  }
  std::cout << "[neutr-cartridge serve] Listening on http://" << host << ":" << srv.bound_port()
            << " -> upstream=" << scfg.upstream_url
            << " cartridges=" << router.library().count()
            << " local_doc_dirs=" << router.config().local_doc_dirs.size()
            << " web_lookup=" << (router.config().enable_web_lookup ? "on" : "off")
            << " client_auth=" << (scfg.client_api_key.empty() ? "off" : "bearer")
            << " admin_reload=" << (scfg.admin_api_key.empty() ? "disabled" : "bearer")
            << "\n" << std::flush;
  srv.serve_loop();
  return 0;
}

void print_usage() {
  std::cerr
      << "Usage: neutr-cartridge <command> [args]\n"
      << "Commands:\n"
      << "  pack <src_dir> <out_dir> [--embed-url <url> | --no-embed] [--embed-model <m>] [--api-key <k>]\n"
      << "  list <cartridge_dir>\n"
      << "  inspect <file.ncrt> [--kv-block]\n"
      << "  route <cartridge_dir> \"<query>\" [--id auto|<id>] [--top-k 3] [--min-threshold 0.24]\n"
      << "        [--max-cartridges 2] [--embed-url <url> | --no-embed] [--show-context] [--show-kv-block]\n"
      << "  resolve <cartridge_dir> \"<query>\" [--mode auto|none|cartridge_only|full] [--cartridge auto|<id>|none]\n"
      << "          [--threshold 0.30] [--top-k 3] [--max-cartridges 2] [--local-doc-dir <dir>]\n"
      << "          [--enable-web-lookup] [--embed-url <url> | --no-embed] [--show-context]\n"
      << "  serve <cartridge_dir> [--host 127.0.0.1] [--port 8094] [--upstream-url http://127.0.0.1:8085/v1]\n"
      << "        [--upstream-api-key <k>] [--embed-url <url> | --no-embed] [--embed-model <m>]\n"
      << "        [--local-doc-dir <dir>] [--threshold 0.30] [--max-cartridges 2] [--enable-web-lookup]\n"
      << "        [--api-key <k>] [--admin-key <k>] [--workers 16]\n"
      << "  upsert <src_dir> <out_dir> --card-json <file> [--merge-threshold 0.58]\n"
      << "         [--new-id <id>] [--new-title <title>] [--embed-url <url> | --no-embed]\n"
      << "  audit-ttl <cartridge_dir>\n"
      << "  apply-telemetry <src_dir> <out_dir> --log <hits.jsonl> [--keep-log] [--embed-url <url> | --no-embed]\n"
      << "  prune-low-lift <src_dir> <out_dir> [--min-hits 20] [--min-lift 0.05] [--dry-run] [--embed-url <url> | --no-embed]\n"
      << "  prewarm-kv <cartridge_dir> [--ids a,b | --all] [--server-url http://127.0.0.1:8085/v1]\n"
      << "             [--model <model>] [--api-key <k>] [--system-preamble <text>] [--no-verify]\n"
      << "  kv-status [--server-url http://127.0.0.1:8085] [--api-key <k>]\n"
      << "  self-test\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }
  std::string cmd = argv[1];
  try {
    if (cmd == "self-test") return cmd_selftest();
    if (cmd == "pack" && argc >= 4) {
      std::string embed_url, embed_model = "bge-small-en-v1.5", api_key;
      for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--embed-url" && i + 1 < argc) embed_url = argv[++i];
        else if (a == "--embed-model" && i + 1 < argc) embed_model = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--no-embed") embed_url.clear();
      }
      return cmd_pack(argv[2], argv[3], embed_url, embed_model, resolve_api_key(api_key));
    }
    if (cmd == "list" && argc >= 3) return cmd_list(argv[2]);
    if (cmd == "inspect" && argc >= 3) {
      bool kv_block = false;
      for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--kv-block") kv_block = true;
      }
      return cmd_inspect(argv[2], kv_block);
    }
    if (cmd == "route" && argc >= 4) {
      std::string req_id = "auto", embed_url, embed_model = "bge-small-en-v1.5", api_key;
      int top_k = 3, max_cartridges = 2;
      double min_threshold = 0.24;
      bool show_context = false, show_kv_block = false;
      for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--id" && i + 1 < argc) req_id = argv[++i];
        else if (a == "--top-k" && i + 1 < argc) top_k = std::max(1, std::atoi(argv[++i]));
        else if (a == "--min-threshold" && i + 1 < argc) min_threshold = std::atof(argv[++i]);
        else if (a == "--max-cartridges" && i + 1 < argc) max_cartridges = std::max(1, std::atoi(argv[++i]));
        else if (a == "--embed-url" && i + 1 < argc) embed_url = argv[++i];
        else if (a == "--embed-model" && i + 1 < argc) embed_model = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--no-embed") embed_url.clear();
        else if (a == "--show-context") show_context = true;
        else if (a == "--show-kv-block") show_kv_block = true;
      }
      return cmd_route(argv[2], argv[3], req_id, top_k, min_threshold, max_cartridges,
                       embed_url, embed_model, resolve_api_key(api_key), show_context, show_kv_block);
    }
    if (cmd == "resolve" && argc >= 4) {
      std::string kmode = "auto", req_cart = "auto", embed_url, embed_model = "bge-small-en-v1.5", api_key;
      std::vector<std::string> local_doc_dirs;
      int top_k = 3, max_cartridges = 2;
      double threshold = 0.30;
      bool enable_web = false, show_context = false;
      for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) kmode = argv[++i];
        else if (a == "--cartridge" && i + 1 < argc) req_cart = argv[++i];
        else if (a == "--threshold" && i + 1 < argc) threshold = std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::max(1, std::atoi(argv[++i]));
        else if (a == "--max-cartridges" && i + 1 < argc) max_cartridges = std::max(1, std::atoi(argv[++i]));
        else if (a == "--local-doc-dir" && i + 1 < argc) local_doc_dirs.push_back(argv[++i]);
        else if (a == "--enable-web-lookup") enable_web = true;
        else if (a == "--embed-url" && i + 1 < argc) embed_url = argv[++i];
        else if (a == "--embed-model" && i + 1 < argc) embed_model = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--no-embed") embed_url.clear();
        else if (a == "--show-context") show_context = true;
      }
      return cmd_resolve(argv[2], argv[3], kmode, req_cart, threshold, top_k, max_cartridges,
                         local_doc_dirs, enable_web, embed_url, embed_model, resolve_api_key(api_key), show_context);
    }
    if (cmd == "serve" && argc >= 3) {
      std::string host = "127.0.0.1";
      int port = 8094;
      size_t workers = 16;
      knowledge::RouterConfig rcfg;
      rcfg.cartridge_dir = argv[2];
      knowledge::ServeConfig scfg;
      for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--workers" && i + 1 < argc) workers = static_cast<size_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--upstream-url" && i + 1 < argc) scfg.upstream_url = argv[++i];
        else if (a == "--upstream-api-key" && i + 1 < argc) scfg.upstream_api_key = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) scfg.client_api_key = argv[++i];
        else if (a == "--admin-key" && i + 1 < argc) scfg.admin_api_key = argv[++i];
        else if (a == "--embed-url" && i + 1 < argc) rcfg.embed_url = argv[++i];
        else if (a == "--embed-model" && i + 1 < argc) rcfg.embed_model = argv[++i];
        else if (a == "--local-doc-dir" && i + 1 < argc) rcfg.local_doc_dirs.push_back(argv[++i]);
        else if (a == "--threshold" && i + 1 < argc) rcfg.cartridge_threshold = std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) rcfg.top_k_cards = std::max(1, std::atoi(argv[++i]));
        else if (a == "--max-cartridges" && i + 1 < argc) rcfg.max_cartridges = std::max(1, std::atoi(argv[++i]));
        else if (a == "--enable-web-lookup") rcfg.enable_web_lookup = true;
        else if (a == "--no-embed") rcfg.embed_url.clear();
      }
      if (scfg.upstream_api_key.empty()) scfg.upstream_api_key = resolve_api_key("");
      rcfg.embed_api_key = scfg.upstream_api_key;
      return cmd_serve(host, port, workers, std::move(rcfg), std::move(scfg));
    }
    if (cmd == "upsert" && argc >= 4) {
      std::string card_json, new_id, new_title, embed_url, embed_model = "bge-small-en-v1.5", api_key;
      double merge_thr = 0.58;
      for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--card-json" && i + 1 < argc) card_json = argv[++i];
        else if (a == "--merge-threshold" && i + 1 < argc) merge_thr = std::atof(argv[++i]);
        else if (a == "--new-id" && i + 1 < argc) new_id = argv[++i];
        else if (a == "--new-title" && i + 1 < argc) new_title = argv[++i];
        else if (a == "--embed-url" && i + 1 < argc) embed_url = argv[++i];
        else if (a == "--embed-model" && i + 1 < argc) embed_model = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--no-embed") embed_url.clear();
      }
      if (card_json.empty()) {
        std::cerr << "[upsert] --card-json is required\n";
        return 2;
      }
      return cmd_upsert(argv[2], argv[3], card_json, merge_thr, new_id, new_title,
                        embed_url, embed_model, resolve_api_key(api_key));
    }
    if (cmd == "audit-ttl" && argc >= 3) return cmd_audit_ttl(argv[2]);
    if (cmd == "apply-telemetry" && argc >= 4) {
      std::string log_path, embed_url, embed_model = "bge-small-en-v1.5", api_key;
      bool keep_log = false;
      for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--log" && i + 1 < argc) log_path = argv[++i];
        else if (a == "--embed-url" && i + 1 < argc) embed_url = argv[++i];
        else if (a == "--embed-model" && i + 1 < argc) embed_model = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--no-embed") embed_url.clear();
        else if (a == "--keep-log") keep_log = true;
      }
      if (log_path.empty()) {
        std::cerr << "[apply-telemetry] --log <path.jsonl> is required\n";
        return 2;
      }
      return cmd_apply_telemetry(argv[2], argv[3], log_path, embed_url, embed_model,
                                 resolve_api_key(api_key), keep_log);
    }
    if (cmd == "prune-low-lift" && argc >= 4) {
      uint32_t min_hits = 20;
      double min_lift = 0.05;
      std::string embed_url, embed_model = "bge-small-en-v1.5", api_key;
      bool dry_run = false;
      for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--min-hits" && i + 1 < argc) min_hits = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--min-lift" && i + 1 < argc) min_lift = std::atof(argv[++i]);
        else if (a == "--embed-url" && i + 1 < argc) embed_url = argv[++i];
        else if (a == "--embed-model" && i + 1 < argc) embed_model = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--no-embed") embed_url.clear();
        else if (a == "--dry-run") dry_run = true;
      }
      return cmd_prune_low_lift(argv[2], argv[3], min_hits, min_lift, embed_url, embed_model,
                                resolve_api_key(api_key), dry_run);
    }
    if (cmd == "kv-status") {
      std::string url = "http://127.0.0.1:8085", api_key;
      for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--server-url" && i + 1 < argc) url = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
      }
      return cmd_kv_status(url, resolve_api_key(api_key));
    }
    if (cmd == "prewarm-kv" && argc >= 3) {
      std::string ids = "all", url = "http://127.0.0.1:8085/v1", model = "muse-glimmer-1.5-30b-neutr";
      std::string api_key, preamble;
      bool verify = true;
      for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ids" && i + 1 < argc) ids = argv[++i];
        else if (a == "--all") ids = "all";
        else if (a == "--server-url" && i + 1 < argc) url = argv[++i];
        else if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--system-preamble" && i + 1 < argc) preamble = argv[++i];
        else if (a == "--no-verify") verify = false;
      }
      return cmd_prewarm_kv(argv[2], ids, url, model, resolve_api_key(api_key), preamble, verify);
    }
  } catch (const std::exception& e) {
    std::cerr << "[error] " << e.what() << "\n";
    return 1;
  }

  print_usage();
  return 2;
}
