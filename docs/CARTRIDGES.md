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
    neutr_cartridge_http.hpp   # POSIX HTTP/1.1 client + advisory flock guard
    neutr_cartridge.hpp        # NCRT0002 codec, CRC32, Zone-A/B & CartridgeLibrary
  src/
    neutr_cartridge_cli.cpp    # Standalone CLI binary (neutr-cartridge)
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
| **Zone A (Immutable Canon)** | `0` | Automated Zone-B upserts stage `<cartridge>.<card>.proposal.json` instead of mutating canon | Immune | Always preserved |
| **Zone B (Living)** | `1` | Consolidation-first `upsert` merges into highest-scoring pack (`>= --merge-threshold`) or creates a new pack | Excluded from routing and KV rendering once `valid_until_ts < now` | Pruned when expired or `hit_count >= min_hits` and `verified_pass_hits / hit_count < min_lift` (archived to `_pruned_zone_b_archive.jsonl`) |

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
     using a contiguous flat `float32` matrix across all loaded cartridges.
   - When no embedding endpoint is configured, falls back seamlessly to pure
     zero-network BM25-like lexical scoring.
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

## 5. Starter Pack Catalog (`cartridges/packs/`)

25 curated Zone-A starter packs are included under [cartridges/packs/](../cartridges/packs/):

- **Core Reasoning & Computing:** `agi-math-formal-proof`, `agi-systems-compilers-os`, `agi-ml-jepa-cybernetics`, `agi-autonomous-agent-ops`, `agi-epistemology-meta-reasoning`, `agi-game-theory-econ`, `phd-software-craft-devops-web`, `phd-cryptography-security-theory`, `phd-quantum-computing-info`, `phd-linguistics-logic-philosophy`
- **Mathematics & Physical Sciences:** `phd-algebraic-topology-geometry`, `phd-real-functional-pde-analysis`, `agi-physics-world-model`, `phd-qft-particle-astro-cosmo`, `phd-electrical-rf-photonics-asic`, `phd-robotics-mechatronics-aero`, `phd-earth-climate-geology-energy`
- **Life Sciences, Chemistry & Medicine:** `agi-bio-chem-materials`, `phd-organic-inorganic-spectroscopy`, `phd-genetics-evolution-ecology`, `phd-medicine-anatomy-biochem`, `phd-neuroscience-cogsci-psych`
- **Humanities, Law & Operations:** `phd-classics-literature-art-music`, `phd-history-law-geopolitics`, `startup-founder-os`

All starter packs are verified during `make hygiene` and can be compiled locally
with `make -C cartridges pack-starter`.
