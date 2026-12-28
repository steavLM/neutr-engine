<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# NeuTR Knowledge Cartridges (`NCRT0002`)

Standalone, zero-dependency C++20 binary knowledge packs and hybrid semantic +
lexical router for local LLMs — built to pair with NeuTR Engine's `RadixCoW`
GPU/RAM/NVMe prefix cache (`POST /v1/prefill`, `require_exact_prefix`) and
`NEUTRPRV` v2 token provenance tags, with **zero Python in the runtime**.

---

## Why Cartridges?

Standard RAG pipelines re-chunk text, prepend variable similarity scores, and
inject dynamic prompt wrappers on every turn — invalidating KV prefix caches and
forcing full prompt prefill on every request.

NeuTR Knowledge Cartridges compile structured domain cards into compact,
CRC32-verified `.ncrt` binary packs (`NCRT0002`) with:

- **Deterministic, Score-Free Canonical KV Blocks:** `render_canonical_kv_block`
  sorts active cards by `card_id` and emits a byte-identical
  `[NEUTR_KV_CARTRIDGE id=... ver=... crc=0x...]` system block across distinct
  user queries, maximizing GPU/RAM/NVMe KV prefix-cache reuse on
  `strata-openai-server`.
- **Two-Zone Governance (`Zone A` vs. `Zone B`):**
  - **Zone A (`0`, immutable canon):** Human-curated reference cards. `upsert`
    operations cannot silently overwrite a Zone-A card (even if `--card-json`
    contains `"zone": 0`) without the explicit `--allow-zone-a-write` flag —
    otherwise they stage a `*.proposal.json` sidecar for human review, and
    TTL/low-lift pruning always preserves Zone-A cards.
  - **Zone B (`1`, living cards):** Operational cards with optional Unix-epoch
    `valid_until_ts` TTL expiration and per-card hit/pass/fail lift telemetry.
- **Hybrid Dense + Lexical Routing:** Combines L2-normalized dense embeddings
  (any OpenAI-compatible `/v1/embeddings` endpoint, e.g. `bge-small-en-v1.5`)
  with a fast BM25-like lexical scorer (`0.68 * dense_cosine + 0.32 * lexical`
  for card scoring; `0.30` dense / `0.24` lexical-only default router
  thresholds) and automatic zero-network lexical fallback when `--no-embed` is
  used.
- **Zero-Restart Hot-Sync:** `neutr::cartridge::CartridgeLibrary` uses
  `std::shared_mutex` and a sub-millisecond directory fingerprint scan to hot-load
  added, updated, or removed `.ncrt` packs without restarting callers.
- **Fail-Closed Integrity:** Every `.ncrt` binary is verified against an
  IEEE 802.3 CRC32 checksum over its full payload before loading.

---

## Quick Start

### Build & Run Self-Test

```bash
make -C cartridges test
```

### Pack the 25 Included Starter Cartridges

The `packs/` directory ships 25 Zone-A reference cartridges covering mathematics,
physics, computer systems, machine learning, cryptography, control theory,
biology, chemistry, medicine, linguistics, law, and startup operations.

```bash
# Lexical-only pack (zero network, zero external services)
./cartridges/build/neutr-cartridge pack cartridges/packs /tmp/neutr-packed --no-embed

# Hybrid dense + lexical pack using a local OpenAI-compatible embedding server
./cartridges/build/neutr-cartridge pack cartridges/packs /tmp/neutr-packed \
  --embed-url http://127.0.0.1:8082/v1/embeddings \
  --embed-model bge-small-en-v1.5
```

### List, Route, and Inspect

```bash
# List loaded cartridges and CRC32 digests
./cartridges/build/neutr-cartridge list /tmp/neutr-packed

# Route a query and print the deterministic canonical KV block
./cartridges/build/neutr-cartridge route /tmp/neutr-packed \
  "How does Cheeger's inequality bound graph expansion via lambda_2?" \
  --no-embed --show-kv-block

# Inspect metadata or canonical KV block of a single .ncrt binary
./cartridges/build/neutr-cartridge inspect /tmp/neutr-packed/agi-math-formal-proof.ncrt
./cartridges/build/neutr-cartridge inspect /tmp/neutr-packed/agi-math-formal-proof.ncrt --kv-block
```

### Run the Drop-In Smart Router Proxy (`neutr-cartridge serve`)

Run `neutr-cartridge serve` in front of `strata-openai-server` (`:8085` Lossless
or `:8086` Superluminal + `ORB1`) so any OpenAI client gets automatic
multi-source routing (`.ncrt` cartridges + CODATA 2022 science oracle + optional
local docs BM25 + opt-in Wikipedia/arXiv), `RadixCoW`-safe system prefix
injection, transparent `ORB1` field pass-through, and live SSE streaming:

```bash
# Dry-run multi-source routing decision from CLI
./cartridges/build/neutr-cartridge resolve /tmp/neutr-packed \
  "Using the Planck constant, explain Cheeger bounds on graph expansion." --no-embed

# Start drop-in OpenAI smart router on :8094 fronting strata-openai-server on :8085 (or :8086)
./cartridges/build/neutr-cartridge serve /tmp/neutr-packed \
  --host 127.0.0.1 --port 8094 \
  --upstream-url http://127.0.0.1:8085/v1 \
  --local-doc-dir ./docs
```

Exposed endpoints:
- `GET /health` and `GET /v1/cartridges`
- `GET /v1/models` (proxied to upstream)
- `POST /v1/knowledge/route` (dry-run multi-source routing decision)
- `POST /v1/cartridges/reload` (fail-closed; enabled only when `--admin-key` is configured)
- `POST /v1/chat/completions` (injects `[NEUTR_KV_CARTRIDGE ...]` into `system`,
  per-turn oracle/doc/web snippets onto the last `user` turn, relays JSON or SSE,
  and emits `X-Neutr-Knowledge-Route` and `X-Neutr-Cartridge-Ids` headers)

### Pre-Warm NeuTR Engine's KV Prefix Cache

```bash
# Warm canonical cartridge prefixes into strata-openai-server via zero-decode POST /v1/prefill
./cartridges/build/neutr-cartridge prewarm-kv /tmp/neutr-packed \
  --ids agi-math-formal-proof,agi-systems-compilers-os \
  --server-url http://127.0.0.1:8085/v1 \
  --model muse-glimmer-1.5-30b-neutr

# Check live GPU/RAM/NVMe prefix cache hits
./cartridges/build/neutr-cartridge kv-status --server-url http://127.0.0.1:8085
```

---

## How Cartridges Work with `ORB1` (Three-Tier Orbital Memory)

NeuTR Knowledge Cartridges (`NCRT0002`) and NeuTR's **`ORB1` Three-Tier Orbital
Memory** ([docs/THREE_TIER_ORBITAL.md](../docs/THREE_TIER_ORBITAL.md)) solve
complementary layers of long-horizon memory:

| Dimension | Knowledge Cartridges (`.ncrt`) | `ORB1` Orbital Memory (`records.orb1`) |
| --- | --- | --- |
| **Role** | Shared, curated domain reference knowledge (specs, manuals, PhD/engineering playbooks) | Per-tenant (`owner_hash`), high-churn episodic session memory (`10M–100M+` tokens) |
| **Storage & Integrity** | Compact `NCRT0002` binary packs with IEEE CRC32 fail-closed verification and hot-sync | Per-tenant NVMe `meta.bin`, append-only `records.orb1`, circular `ring/seg_*.orb1`, and zero-copy `mmap` `dense.f16` |
| **Governance & Ops** | Zone-A immutable canon (`.proposal.json` guard) + Zone-B TTL expiry and lift pruning | Intrinsic band-pass write gate, background `live_auto_ingest`, `/pin`, GDPR `/forget`, `/supersede`, `/branch`, `as_of` time travel |
| **KV Prefix Cache** | Deterministic, score-free `[NEUTR_KV_CARTRIDGE ...]` block locked at the system boundary (`RadixCoW` hit across turns and tenants) | Prefix-cache-safe `/pin` block + per-turn `orbital_delta_recall` appended below the shared system prefix |
| **`NEUTRPRV` v2 Provenance** | `PROV_VERIFIED_TOOL` (`1`) — curated reference authority | `PROV_UNTRUSTED_EXTERNAL` (`2`) / `PROV_RECALLED_STALE_KV` (`5`) — enforced on GPU via `:8086` `d_kv_prov` |
| **Port Compatibility** | **`:8085` Lossless** (`POST /v1/prefill`, `require_exact_prefix`) and **`:8086` Superluminal** | **`:8086` Superluminal only** (`:8085` fails closed with HTTP `403`) |

### Prefix-Cache-Safe Prompt Stacking (`Cartridges + ORB1`)

Mount the deterministic cartridge block in the `system` message so it sits
strictly above `ORB1`'s per-session pinned and delta recall blocks:

```text
[System Preamble]                           -> Static RadixCoW GPU KV hit
[NEUTR_KV_CARTRIDGE ...]                    -> Shared Zone-A/B domain canon (PROV=1), RadixCoW hit across turns & users
[ORB1 Pinned Session Facts (/pin)]          -> Per-tenant stable facts exempt from circular roll-off, RadixCoW hit
[ORB1 Delta Recall (orbital_delta_recall)]  -> Per-turn episodic hits from records.orb1 / ring/seg_*.orb1 (PROV=2/5)
[Active User Turn]                          -> Current request
```

Key properties of combining both layers:

1. **Zero Prefix Thrash:** Because `render_canonical_kv_block` is byte-identical
   across distinct user queries (sorted by `card_id`, zero similarity scores),
   re-querying `ORB1` on every turn never invalidates the shared cartridge KV
   prefix cached in GPU VRAM / Host RAM `RadixCoW`.
2. **Provenance Isolation on `:8086`:** With `STRATA_PROV_BIAS_PATH` enabled,
   `d_kv_prov` keeps recalled `ORB1` episodic history (`PROV=2` or `5`)
   strictly separated from curated cartridge canon (`PROV=1`), preventing stale
   conversation turns or injected external text in `records.orb1` from
   overriding Zone-A specifications.
3. **Aligned `bge-small-en-v1.5` Embeddings:** Both `neutr-cartridge`
   (`--embed-model bge-small-en-v1.5`, 384-d L2-normalized) and `ORB1`'s
   in-process pure-Zig auto-embedder (`glimmer_orbital_embedder.zig`) operate in
   the same 384-d semantic space.
4. **Clean Separation of Ownership (and Manual Promotion):** Keep tenant-private,
   evolving, or GDPR-deletable facts inside `ORB1` (`DELETE /v1/orbital/sessions/{id}`,
   `/forget`, `/supersede`). When an audited fact becomes reusable cross-tenant
   reference knowledge, inspect it via `GET /v1/orbital/sessions/{id}/records`
   and promote it explicitly into a cartridge with `neutr-cartridge upsert`
   (which stages a `.proposal.json` sidecar if touching Zone-A canon).

---

## C++20 Header-Only Embedding

Include `cartridges/include/neutr_cartridge.hpp` directly in any C++20 host
application (`-std=c++20 -pthread`, no external dependencies):

```cpp
#include "neutr_cartridge.hpp"

neutr::cartridge::CartridgeLibrary lib;
lib.load_directory("/path/to/packed_ncrt");

auto match = lib.route("Explain the Nagumo forward invariance condition for CBFs.");
if (match.matched) {
  // Pass match.canonical_kv_prefix as a deterministic system block to NeuTR Engine
  // for RadixCoW KV prefix-cache reuse.
}
```

See [docs/CARTRIDGES.md](../docs/CARTRIDGES.md) for the complete `NCRT0002`
binary wire format specification, Zone-A/Zone-B governance rules, telemetry
pruning workflow, and integration patterns with `strata-openai-server`.
