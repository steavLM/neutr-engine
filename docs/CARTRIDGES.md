<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# NeuTR Knowledge Cartridges Architecture & Specification

This document specifies the standalone C++20 **NeuTR Knowledge Cartridge**
format (`NCRT0002`), two-zone governance contract, hybrid router, CLI commands,
and zero-prefill KV prefix-caching integration with NeuTR Engine
(`strata-openai-server`).

---

## 1. Layout

```text
cartridges/
  include/
    neutr_cartridge_json.hpp   # Depth-capped RFC 8259 JSON parser/serializer
    neutr_cartridge_http.hpp   # POSIX HTTP/1.1 client, SSE relay, bounded server, flock
    neutr_cartridge.hpp        # NCRT0002 codec, CRC32, Zone-A/B & CartridgeLibrary
    neutr_knowledge_router.hpp # Parallel multi-source KnowledgeRouter & OpenAI proxy handler
  src/
    neutr_cartridge_cli.cpp    # Standalone CLI + drop-in router server (neutr-cartridge)
  packs/                       # 25 curated Zone-A starter JSON cartridges
  Makefile                     # Standalone build & self-test
  README.md                    # Quick start
tests/common/
  test_neutr_cartridge.cpp     # Host C++20 unit test (wired into make test-host)
```

---

## 2. Binary Format Specification (`NCRT0002`)

Compiled `.ncrt` files are little-endian, self-contained binary archives with a
24-byte header followed by a CRC32-verified payload (maximum payload size:
`256 MiB`, fail-closed):

| Offset | Size (B) | Type | Field |
| ---: | ---: | --- | --- |
| `0` | `8` | `char[8]` | Magic bytes `"NCRT0002"` |
| `8` | `4` | `uint32` | Format version (`2`) |
| `12` | `4` | `uint32` | IEEE 802.3 CRC32 over `payload[0..plen)` |
| `16` | `8` | `uint64` | Payload byte length `plen` (`<= 268,435,456`) |
| `24` | `plen` | `uint8[]` | Serialized cartridge body |

Strings are encoded as `uint32 byte_len` + raw UTF-8 bytes; string vectors as
`uint32 count` + `count` strings; float32 embedding vectors as `uint32 count` +
`count * 4` IEEE 754 `float` bytes.

### Payload Field Order

1. `id` (`string`), `title` (`string`), `version` (`string`), `description` (`string`)
2. `keywords` (`string[]`)
3. `provenance_tag` (`uint8`, matching `NEUTRPRV` v2 tags: `0=PROV_SYSTEM`, `1=PROV_VERIFIED_TOOL`, `2=PROV_UNTRUSTED_EXTERNAL`, `3=PROV_PRIOR_SELF`, `4=PROV_CURRENT_SELF`, `5=PROV_RECALLED_STALE_KV`)
4. `embed_dim` (`uint32`), `centroid` (`float32[embed_dim]`, L2-normalized)
5. `cards` (`uint32 n_cards`, followed by `n_cards` card records):
   - `card_id` (`string`), `topic` (`string`), `tags` (`string[]`), `content` (`string`)
   - `embedding` (`float32[]`, L2-normalized or empty for lexical-only packs)
   - `zone` (`uint8`: `0 = ZONE_A_IMMUTABLE_CANON`, `1 = ZONE_B_LIVING`)
   - `valid_until_ts` (`int64`: `0` = timeless, nonzero = Unix epoch TTL expiry)
   - `source_uri` (`string`)
   - `hit_count` (`uint32`), `verified_pass_hits` (`uint32`), `verified_fail_hits` (`uint32`)

Writes use atomic write-to-temporary-file + `std::filesystem::rename` so
concurrent readers executing `maybe_hot_sync()` never observe partial files.

---

## 3. Two-Zone Governance & Lifecycle

| Zone | Value | Mutability | TTL Expiry | Lift Pruning |
| --- | ---: | --- | --- | --- |
| **Zone A (Immutable Canon)** | `0` | Automated `upsert` calls stage `<cartridge>.<card>.proposal.json` instead of mutating canon (even if `--card-json` specifies `"zone": 0`); explicit `--allow-zone-a-write` is required to update Zone-A in place | Immune | Always preserved |
| **Zone B (Living)** | `1` | Consolidation-first `upsert` updates existing `card_id` in place (preserving telemetry), or merges into highest-scoring pack (`>= --merge-threshold`), or creates a new pack | Excluded from routing and KV rendering once `valid_until_ts < now` | Pruned when expired or `hit_count >= min_hits` and `verified_pass_hits / hit_count < min_lift` (archived to `_pruned_zone_b_archive.jsonl`) |

### Telemetry Loop (Optional)

Applications that track downstream answer verification can append JSONL records
to a hit log:

```json
{"cards":["my-pack:card_1"],"verified_pass":true,"verified_fail":false}
```

Then fold telemetry and prune stale Zone-B cards safely with POSIX `flock`
atomicity:

```bash
neutr-cartridge apply-telemetry ./packs ./packed --log ./hits.jsonl --no-embed
neutr-cartridge audit-ttl ./packed
neutr-cartridge prune-low-lift ./packs ./packed --min-hits 20 --min-lift 0.05 --dry-run --no-embed
```

---

## 4. Hybrid Router & Canonical KV Prefix Caching

`CartridgeLibrary::route()` evaluates every loaded cartridge against the query:

1. **Hot-Sync:** Scans `.ncrt` filenames, byte sizes, and mtimes under a shared
   lock; reloads atomically only when the directory fingerprint changes.
2. **Scoring:**
   - When embeddings are present (via `--embed-url` or caller-supplied
     `precomputed_query_emb`), scores cards with `0.68 * dense_cosine + 0.32 * lexical`
     for both cartridge selection and per-card ranking using a contiguous flat
     `float32` matrix across all loaded cartridges (default `KnowledgeRouter`
     threshold: `0.30`).
   - When no embedding endpoint is configured (`--no-embed`), falls back
     seamlessly to pure zero-network BM25-like lexical scoring (aligned default
     threshold: `0.24`), and skips any cartridge with zero non-expired cards.
3. **Multi-Cartridge Mounting:** Mounts the primary match plus complementary
   secondary cartridges clearing `max(min_threshold, 0.85 * best_score)` up to
   `max_cartridges`.
4. **Canonical KV Rendering:** Sorts mounted cartridges alphabetically by `id`
   and cards alphabetically by `card_id`, omitting dynamic match scores and
   expired Zone-B cards:

```text
[NEUTR_KV_CARTRIDGE id=agi-math-formal-proof ver=1.0.0 crc=0x1234abcd title="..."]
## Topic [card_id]
...
[/NEUTR_KV_CARTRIDGE]
```

### Pairing with NeuTR Engine (`strata-openai-server`)

Because the rendered `[NEUTR_KV_CARTRIDGE ...]` system block is byte-identical
for every query that mounts the same cartridge set:

1. Pre-warm cartridges at startup using zero-decode `POST /v1/prefill` via
   `neutr-cartridge prewarm-kv`.
2. Pass `canonical_kv_prefix` inside the `system` message on subsequent
   `/v1/chat/completions` or `/v1/responses` calls.
3. Optionally set `"require_exact_prefix": true` to fail closed (`HTTP 409`) if
   the cartridge prefix is ever evicted rather than silently paying full
   re-prefill latency.

---

## 5. Combining Cartridges with `ORB1` Three-Tier Orbital Memory

NeuTR's **`ORB1` Three-Tier Orbital Memory** ([THREE_TIER_ORBITAL.md](THREE_TIER_ORBITAL.md))
and **Knowledge Cartridges (`NCRT0002`)** are designed to compose cleanly without
duplicating responsibilities:

- **Cartridges (`.ncrt`)** hold **cross-session, curated domain canon** (static
  or slow-changing specs, playbooks, and scientific reference packs) shared
  across users and protected by Zone-A immutability + IEEE CRC32.
- **`ORB1` (`records.orb1`)** holds **per-tenant (`owner_hash`), high-churn
  episodic session memory** (`10M–100M+` tokens on NVMe with circular
  `ring/seg_*.orb1` windows, `mmap` `dense.f16`, background `live_auto_ingest`,
  `/pin`, GDPR `/forget`, `/supersede`, `/branch`, and `as_of` point-in-time
  travel).

### 5.1 Prefix-Cache-Safe Composition Order

To preserve `RadixCoW` GPU/RAM/NVMe prefix-cache hits when both subsystems are
active on `:8086` Superluminal, keep the prompt prefix strictly ordered from
most static/shared to most dynamic/per-turn:

```text
Layer 1  System Preamble                           (shared, static)          -> RadixCoW GPU KV Hit
Layer 2  [NEUTR_KV_CARTRIDGE ...]                  (shared, deterministic)   -> RadixCoW GPU KV Hit (PROV=1)
Layer 3  ORB1 Pinned Session Facts (/pin)          (per-tenant, stable)      -> RadixCoW Hit (exempt from roll-off)
Layer 4  ORB1 Delta Recall (orbital_delta_recall)  (per-tenant, per-turn)    -> Dynamic tail recall (PROV=2/5)
Layer 5  Active User Turn                          (per-turn query)
```

Because Layer 2 (`canonical_kv_prefix` from `CartridgeLibrary::route()`) omits
per-query scores and sorts mounted cartridges and cards deterministically, every
turn in an `ORB1` session — and every concurrent tenant mounting the same
cartridge — reuses the identical cached prefix tokens for Layers 1–2 instead of
re-prefilling domain reference text on every turn.

### 5.2 Provenance & Dual-Port Firewall Guarantees

| Property | `:8085` Lossless | `:8086` Superluminal (`Cartridges + ORB1`) |
| --- | --- | --- |
| **Knowledge Cartridges** | Supported (`POST /v1/prefill`, `RadixCoW`, `require_exact_prefix`, `0.000000 KL`) | Supported (shared system prefix above `ORB1` recall) |
| **`ORB1` Routes & Persistence** | Hard-rejected (HTTP `403` / CLI exit `2`) | Enabled (`--orbital-persist-dir`, `records.orb1`, `orbital_delta_recall`) |
| **GPU `d_kv_prov` Bias (`NEUTRPRV` v2)** | Hard-rejected (`-8085`) | Active (`STRATA_PROV_BIAS_PATH`): Cartridges default to `PROV_VERIFIED_TOOL` (`1`), while `ORB1` recalled spans carry `PROV_UNTRUSTED_EXTERNAL` (`2`) or `PROV_RECALLED_STALE_KV` (`5`) |

### 5.3 Example Integration Flow (`:8086` Superluminal)

1. **Pack & pre-warm** shared cartridges once at startup:

```bash
neutr-cartridge pack cartridges/packs /var/lib/neutr/packed \
  --embed-url http://127.0.0.1:8082/v1/embeddings
neutr-cartridge prewarm-kv /var/lib/neutr/packed --all \
  --server-url http://127.0.0.1:8086/v1
```

2. **Start `neutr-cartridge serve`** in front of `:8086` (or call
   `KnowledgeRouter::resolve()` directly in C++20):

```bash
neutr-cartridge serve /var/lib/neutr/packed \
  --host 127.0.0.1 --port 8094 \
  --upstream-url http://127.0.0.1:8086/v1 \
  --embed-url http://127.0.0.1:8082/v1/embeddings
```

3. **Send** `/v1/chat/completions` to `http://127.0.0.1:8094/v1/chat/completions`
   with the tenant's `ORB1` session fields (`orbital_session_id`,
   `orbital_delta_recall`, and optional `orbital_auto_ingest`):
   - `neutr-cartridge serve` runs the parallel multi-source `KnowledgeRouter`
     (`.ncrt` cartridges + CODATA 2022 science oracle + optional `--local-doc-dir`
     BM25 + opt-in `--enable-web-lookup`), injects only the deterministic
     `[NEUTR_KV_CARTRIDGE ...]` block into the `system` message (Layer 2) while
     placing per-turn oracle/doc/web hits on the final `user` turn, strips
     router-only keys (`neutr_cartridge`, `neutr_knowledge_mode`,
     `include_knowledge_telemetry`), and forwards all OpenAI and `ORB1` fields
     straight to `:8086` (both non-streaming JSON and live SSE `"stream": true`).
   - `strata-openai-server` matches Layers 1–2 in the `RadixCoW` prefix cache,
     appends the tenant's `ORB1` pinned and delta-recalled facts under untrusted
     recalled provenance, and (when `live_auto_ingest` is enabled) enqueues the
     completed turn back into `records.orb1` on a background CPU worker with
     `0 ms` GPU decode stall.

### 5.4 Decision Guide: Cartridge vs. `ORB1`

- **Store in a Cartridge (`.ncrt`)** when knowledge is cross-user/cross-session,
  curated, versioned, and needs Zone-A write protection or `:8085` lossless
  prefix caching.
- **Store in `ORB1` (`records.orb1`)** when knowledge is user- or session-scoped,
  evolves across turns, requires GDPR `/forget`, `/supersede`, `/branch`, or
  `as_of` point-in-time queries, or spans multi-million-token episodic logs.
- **Promote explicitly when appropriate:** Teams can audit stable session
  knowledge via `GET /v1/orbital/sessions/{id}/records` and promote verified
  reference cards into a shared cartridge with `neutr-cartridge upsert` (staging
  a `.proposal.json` sidecar if updating a Zone-A card).

---

## 6. Starter Pack Catalog (`cartridges/packs/`)

25 curated Zone-A starter packs are included under [cartridges/packs/](../cartridges/packs/):

- **Core Reasoning & Computing:** `agi-math-formal-proof`, `agi-systems-compilers-os`, `agi-ml-jepa-cybernetics`, `agi-autonomous-agent-ops`, `agi-epistemology-meta-reasoning`, `agi-game-theory-econ`, `phd-software-craft-devops-web`, `phd-cryptography-security-theory`, `phd-quantum-computing-info`, `phd-linguistics-logic-philosophy`
- **Mathematics & Physical Sciences:** `phd-algebraic-topology-geometry`, `phd-real-functional-pde-analysis`, `agi-physics-world-model`, `phd-qft-particle-astro-cosmo`, `phd-electrical-rf-photonics-asic`, `phd-robotics-mechatronics-aero`, `phd-earth-climate-geology-energy`
- **Life Sciences, Chemistry & Medicine:** `agi-bio-chem-materials`, `phd-organic-inorganic-spectroscopy`, `phd-genetics-evolution-ecology`, `phd-medicine-anatomy-biochem`, `phd-neuroscience-cogsci-psych`
- **Humanities, Law & Operations:** `phd-classics-literature-art-music`, `phd-history-law-geopolitics`, `startup-founder-os`

All starter packs can be compiled and CRC32-verified locally with
`make -C cartridges pack-starter`; the standalone CLI, binary codec, governance
invariants, and router proxy are tested by `make -C cartridges test` and
`make test-host` (with `make hygiene` enforcing repository-level SPDX, link,
path, and secret hygiene).
