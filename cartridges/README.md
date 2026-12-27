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
  - **Zone A (`0`, immutable canon):** Human-curated reference cards. Automated
    `upsert` operations cannot overwrite a Zone-A card (they stage a
    `*.proposal.json` sidecar for human review), and TTL/low-lift pruning always
    preserves Zone-A cards.
  - **Zone B (`1`, living cards):** Operational cards with optional Unix-epoch
    `valid_until_ts` TTL expiration and per-card hit/pass/fail lift telemetry.
- **Hybrid Dense + Lexical Routing:** Combines L2-normalized dense embeddings
  (any OpenAI-compatible `/v1/embeddings` endpoint, e.g. `bge-small-en-v1.5`)
  with a fast BM25-like lexical scorer and automatic zero-network lexical
  fallback when `--no-embed` is used.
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
