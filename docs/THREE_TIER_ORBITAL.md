<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Engine-Native Three-Tier Memory (`QSA-4M`/`KIVI-2`/`PHOTON` + Warm Session Memory + `ORB1`/`ORB2` NVMe)

This document specifies NeuTR's **Engine-Native Three-Tier Memory** architecture
for Meta Muse Glimmer 1.5 (`52` layers = `39` SWA-2048 + `13` Global NoPE,
`H = 6656`, `H_kv = 2`, `H_d = 128`, NVFP4) on the opt-in **`:8086` Superluminal**
tier. All three tiers are strictly forbidden on the **`:8085` Lossless** tier
(`0.000000 KL` invariant; CLI exit `2`, HTTP `403`, C-ABI `-2` / `GLIMMER_W8_ERR_SUPER_DENIED`).

> **Architecture Framing:** NeuTR treats long-horizon recall as **engine-native
> three-tier memory** — *not* `100M` dense quadratic context or attention:
> - **Tier 1 — Hot GPU Working Memory (`64K–1M`):** `QSA-4M` / `KIVI-2` /
>   `PHOTON C=8` + active `:8086` GPU `d_kv_prov` provenance bias + Stage-1
>   intrinsic salience + Dense-Assisted `PHOTON` Stage-3b exact refresh + GPU
>   Radix Prefix Cache.
> - **Tier 2 — Warm RAM / Pinned Session Memory (`<= 256` Hot Sessions):**
>   Pure-Zig in-process `BAAI/bge-small-en-v1.5` auto-embedder (zero external
>   dependencies) + 3-regime zero-regex intrinsic band-pass write gate +
>   prefix-cache-safe pinned & delta recall (`orbital_delta_recall`) +
>   first-class memory ops (`/pin`, GDPR `/forget`, `/supersede`, `/branch`,
>   `/records`) + hardened latest-value recall + `as_of` point-in-time travel.
> - **Tier 3 — Cold Persistent NVMe Episodic Memory (`10M–100M+` tok, `<= 16,384`
>   Sessions):** Restart-safe `ORB1` (`records.orb1`) + `ORB2` (`media.orb2`) +
>   zero-copy `mmap` FP16 `dense.f16` + LRU catalog eviction (`~6.5 MiB / 1M tok`
>   on NVMe, `0 B` idle RAM, `0 B` idle GPU VRAM). Keeps `.orb1` and `.orb2` on
>   shutdown, reloads at startup with strict fail-closed CRC32 checksum &
>   `owner_hash` checks, and deletes ONLY on explicit `DELETE`.

---

## 1. Engine-Native Three-Tier Memory Overview

Rather than forcing quadratic KV attention to carry every historical turn and
document, the engine separates memory into three clean, orthogonal tiers with
zero weight mutation and full restart durability:

```mermaid
flowchart TD
    CHAT["Live Chat / Tools / Documents / Multimodal<br/>(:8086 Superluminal ONLY; :8085 Lossless = HTTP 403 / rc=-2)"]

    subgraph TIER2["Tier 2: Warm RAM / Pinned Session Memory (<= 256 Hot Sessions)"]
        GATE["3-Regime Intrinsic Band-Pass Write Gate<br/>(Zero-Regex H1 bpb + Bigram Innovation; bpb > 5.5 Shed)"]
        BGE["Pure-Zig In-Process BGE Auto-Embedder<br/>(BAAI/bge-small-en-v1.5, 384-d FP32, ~15.5 ms Grace CPU)"]
        MEMOPS["Memory Operations & Versioned Recall<br/>(/pin · GDPR /forget · /supersede · /branch · as_of · Latest-Value)<br/>Prefix-Cache-Safe Pinned + Delta Recall (orbital_delta_recall)"]
        GATE --> BGE --> MEMOPS
    end

    subgraph TIER3["Tier 3: Cold Persistent NVMe Episodic Memory (10M-100M+ tok, <= 16,384 Sessions)"]
        ORB1["records.orb1<br/>(Append-Only CRC32 Frames + Mutations)"]
        ORB2["media.orb2<br/>(ORB2 64B Header + 80B Framed Media/Blobs + CRC32)"]
        DENSE["dense.f16 + dense.ids<br/>(Zero-Copy mmap IEEE FP16 Slab, O(1) Cold Boot)"]
        LRU["LRU Session Catalog & Restart Guard<br/>(Keep ORB1+ORB2 on Shutdown · Fail-Closed CRC32 & owner_hash Reload · Delete ONLY on Explicit DELETE)"]
        ORB1 --- LRU
        ORB2 --- LRU
        DENSE --- LRU
    end

    subgraph TIER1["Tier 1: Hot GPU Working Memory (64K-1M Live Context)"]
        PHOTON["QSA-4M / KIVI-2 / PHOTON C=8<br/>Stage-1 Intrinsic Salience (MAD Outlier + ORBS Reservation)<br/>Dense-Assisted Stage-3b Exact Refresh"]
        PROV["Active GPU d_kv_prov Provenance Bias<br/>(NEUTRPRV v1/v2 across Full-VMM, QSA-4M, KIVI-2, TC-Flash)"]
        RADIX["GPU Radix Prefix Cache + Unified NVFP4 Decode"]
        PHOTON --> PROV --> RADIX
    end

    CHAT --> GATE
    CHAT --> PHOTON
    MEMOPS <-->|"LRU Evict / Cold Reload"| LRU
    MEMOPS -->|"ORBS C2C Forced Blocks (<1 ms) + Pinned/Delta Recall"| PHOTON
```

### Tier Responsibilities

| Memory Tier | Backing Store | Footprint | Role & Strengths |
|---|---|---|---|
| **Tier 1 — Hot GPU Working Memory** | Hot GPU VMM NVFP4 (`orbital-qsa`) or INT2-g64 (`orbital-kivi2`) + `PHOTON C=8` Stage-3b exact refresh (`64K–1M`) + Radix Prefix Cache | `~32–424 MiB` for `16K–64K` working KV (vs `4,010 MiB` for `1M` NVFP4) | Active turn/diff attention, `ORBS` C2C + dense-assisted Stage-3b exact refresh, Stage-1 intrinsic-salience spans, and active GPU `d_kv_prov` provenance bias tagging recalled memories untrusted. |
| **Tier 2 — Warm RAM / Pinned Session Memory** | In-process pure-Zig `BAAI/bge-small-en-v1.5` embedder (`glimmer_orbital_embedder.zig`) + Grace lexical/entity/NEON SIMD `DenseStore` + LRU hot cache (`<= 256` sessions) | `~130 MiB` shared embedder weights + active session RAM (`<= 256` hot) | Automatic semantic embeddings (zero client embedding plumbing), noise-gated ingestion, latest-value overwrite resolution (`v1 -> v2 -> v3`), `as_of` point-in-time filtering, prefix-cache-safe delta recall, and first-class memory ops (`/pin`, `/forget`, `/supersede`, `/branch`). |
| **Tier 3 — Cold Persistent NVMe Episodic Memory** | Per-tenant `<persist_dir>/<owner_hex16>/<session_id>/` (`0o700` dirs, `O_NOFOLLOW \| 0o600` files): `meta.bin`, `records.orb1`, `media.orb2`, `dense.f16`, `dense.ids` | `~6.5 MiB / 1M tok` on NVMe (`~650 MiB` @ `100M`), `0 B` idle RAM, `0 B` idle GPU VRAM | Restart-safe multi-tenant episodic memory up to `16,384` sessions on disk. Survives server restarts intact; verified fail-closed via CRC32 & `owner_hash` on startup reload; wiped only on explicit `DELETE`. |

---

## 2. Tier 1: Hot GPU Working Memory (`PHOTON` Salience, Dense Stage-3b & `:8086` `d_kv_prov`)

### 2.1 PHOTON Stage-1 Intrinsic Salience Pinning (`STRATA_PHOTON_INTRINSIC_SALIENCE=1`)

When `STRATA_PHOTON_INTRINSIC_SALIENCE=1` is set on `:8086` Superluminal (strictly
forbidden on `:8085` lossless and multi-GPU TP), `engines/glimmer/strata_glimmer_photon.cuh`
computes a zero-spill per-32-token-block intrinsic salience score directly from
Stage-1 `d_hbar` (`[win_tokens, 6656]` BF16) using token-to-token residual
innovation norm and sub-block variance:

- A **Regime-1 floor** (`0.08`) and **Regime-3 band-pass noise-flood ceiling**
  (`1.45` plus uniform high-noise mean `> 1.15` / burst `< 0.25` reject) shed
  repetitive filler and near-uniform high-entropy noise blocks.
- **Robust Median + MAD Outlier Selectivity:** Only blocks exceeding
  `max(0.18, 2.0 * median, median + 3.0 * sigma_rob)` (where
  `sigma_rob = 1.4826 * MAD` across positive band-pass scores) are selected, so
  homogeneous filler and pure-noise windows emit `0` false-positive spans while
  genuine outliers are pinned.
- **Strict Per-Window & Global ORBS Priority Reservation:** Pinning is capped at
  `<= 2` non-overlapping spans per 8K window and `kStage3bMaxSalienceRefresh = 2048`
  tokens globally; explicit `ORBS` query-matched spans across all remaining
  windows always hold first claim on `kStage3bMaxRefresh = 8192`, so unsolicited
  salience spans consume only remaining slack and can never starve `ORBS`.
- Top salient spans are unioned with `ORBS` spans before Stage-3b exact refresh,
  logging `salience_spans=...` in `PHOTON stats:`.

### 2.2 Dense-Assisted `PHOTON` Stage-3b Exact Refresh

For zero-lexical-overlap needles (e.g., NoLiMa paraphrases) inside a live
`64K–1M` working-memory tail, `/v1/chat/completions` supports dense-assisted
Stage-3b block selection (either automatically via the in-process pure-Zig BGE
embedder or via explicit per-content-part `"embedding"` / `"orbital_tail_dense_blocks"`),
forcing the top semantic blocks (`orbital_tail_dense_top_k`, `orbital_dense_margin`)
into `PHOTON` Stage-3b exact refresh alongside lexical `ORBS` hits.

### 2.3 Active `:8086` GPU `d_kv_prov` Provenance Bias

The `GLIMMER_KV_FULL_VMM`-only restriction is lifted on `:8086` Superluminal so
that `d_kv_prov` (populated via `glimmer_slot_set_prov_spans` from structural
post-escaper token offsets, using `NEUTRPRV` v1 5-tag or v2 6-tag tables loaded
via `STRATA_PROV_BIAS_PATH`) is actively read and applied as provenance
attention bias across **all `:8086` KV modes**:

- `FULL_VMM` (`strata_glimmer_flash.cu`)
- `QSA-4M` / `ORBITAL_QSA` (`strata_glimmer_qsa_4m.cuh`)
- `KIVI-2` / `ORBITAL_KIVI2` (`strata_glimmer_kivi2_runtime.cuh`)
- TC-Flash prefill (`strata_glimmer_tc_flash_prefill.cuh`)

Provenance tags (`0..5`): `0 = PROV_SYSTEM`, `1 = PROV_VERIFIED_TOOL`,
`2 = PROV_UNTRUSTED_EXTERNAL`, `3 = PROV_PRIOR_SELF`, `4 = PROV_CURRENT_SELF`,
`5 = PROV_RECALLED_STALE_KV`. When `STRATA_PROV_BIAS_PATH` is unset, `0 B` is
allocated and logit diff is `0.0`. On `:8085` lossless, non-empty
`STRATA_PROV_BIAS_PATH` is hard-rejected (`PROV_ERR_FORBIDDEN_8085 = -8085`).

The CUDA shared library keeps its exact **`62/62`** C-ABI surface (`glimmer_wave8_cabi.h`)
with **`0 B` local-memory spills** across `sm_86`, `sm_89`, `sm_120a`, and `sm_121a`.

---

## 3. Tier 2: Warm RAM / Pinned Session Memory

### 3.1 Three-Regime Intrinsic Band-Pass Salience (Zero-Regex)

In `zig/src/glimmer_orbital_qsa.zig` (`computeIntrinsicSalienceBpb`,
`computeIntrinsicSalienceBpbWithConfig`, `evaluateWriteGate`), every statement
is scored without English regexes or heap allocations using exact Shannon byte
entropy $H_1$ (bits/byte, `bpb`), scale-invariant 256-byte windowed byte-bigram
innovation, and opaque base64/hex run statistics:

| Regime | Enum Value | Criteria | Write-Gate Action |
|---|---|---|---|
| **Regime 1 — Low-Entropy Filler** | `.low_entropy_filler` (`1`) | Short/repetitive filler below `min_salience_bytes`, `min_salience_bpb`, or `min_salience_bigram_innovation` | Filtered unless explicit factual assignment or high GPU `surprisal_nll`. |
| **Regime 2 — Structured Salient** | `.structured_salient` (`2`) | `len >= min_salience_bytes`, `min_salience_bpb <= H_1 <= max_salience_bpb` (`<= 5.5 bpb`), `bigram_innovation >= min_salience_bigram_innovation` | **Admitted** cleanly across any language (French, German, SQL, code, prose) with zero English keyword heuristics. |
| **Regime 3 — Random Noise / DoS Flood** | `.random_noise_flood` (`3`) | `H_1 > 5.5 bpb`, OR opaque base64 runs (`len >= 60`, `max_b64 >= 60`, `b64_ratio >= 0.95`, `ws_ratio <= 0.05`, `H_1 >= 5.0`, `innov >= 0.85`), OR long base64 runs (`>= 128`, `H_1 >= 5.15`), OR hex floods (`>= 128`, `hex_ratio >= 0.92`, `H_1 >= 3.5`) | **Shed (`admit = false`)** anti-DoS. Short structured `.tool` `key=val` needles (`<= 256` bytes, `max_b64_run < 128`, `max_hex_run < 128`) are preserved. |

### 3.2 Pure-Zig In-Process Auto-Embedder (`zig/src/glimmer_orbital_embedder.zig`)

`glimmer_orbital_embedder.zig` runs `BAAI/bge-small-en-v1.5` (`12L`, `H = 384`,
`12` heads, `FFN = 1536`, `V = 30522`, `max_pos = 512`) natively in-process
with **zero external dependencies** (no Python sidecar, no ONNX Runtime, no
GPU VRAM):

- Reads `config.json`, `model.safetensors` (`F32`/`F16`/`BF16`), and
  `tokenizer.json` (with `vocab.txt` fallback), implementing full BERT
  normalization, pre-tokenization, greedy WordPiece, cache-tiled `4x4` SIMD
  GEMM, exact `erf` GELU, Post-LayerNorm, CLS pooling, and L2 normalization.
- Auto-discovers weights via `--orbital-embed-model <dir|auto>` /
  `STRATA_ORBITAL_EMBED_MODEL` -> `$HF_HOME/hub/models--BAAI--bge-small-en-v1.5/snapshots/*`
  -> `$HOME/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/*`.
- Verified bit-tight against PyTorch `BAAI/bge-small-en-v1.5` (`>= 0.999999`
  cosine similarity, `~15.5 ms` average query latency on Grace CPU).
- Automatically embeds records on `/append` / `/ingest` and queries on
  `/v1/chat/completions` whenever the client omits explicit `"embedding"` /
  `"orbital_query_vec"` vectors, enabling zero-lexical-overlap semantic recall
  out of the box.

### 3.3 Prefix-Cache-Safe Delta Recall, Latest-Value Resolution & Memory Ops

- **Prefix-Cache-Safe Pinned + Delta Recall (`orbital_delta_recall`):**
  Splits recalled context into a stable pinned prefix block (preserving GPU
  Radix Prefix Cache hits across multi-turn conversations) plus a per-turn
  delta recall block containing only newly relevant episodic facts.
- **Hardened Latest-Value Recall & `as_of` Time Travel:**
  Chronological overwrite chains (`v1 -> v2 -> v3`, via both natural-language
  updates and explicit `/supersede`) promote the strictly newest un-superseded
  revision in ranking while `orbital_as_of_tokens` filters out any record
  ingested after the requested token watermark (`0` future leakage).
- **First-Class Memory Control Plane (`orbital_routes.zig`):**
  - `POST /v1/orbital/sessions/{id}/pin` — pin/unpin high-priority facts into
    the stable prefix block.
  - `POST /v1/orbital/sessions/{id}/forget` — GDPR tombstone + immediate text
    redaction (persisted via tombstone frame; `0%` post-forget recall).
  - `POST /v1/orbital/sessions/{id}/supersede` — explicit `old_record_id ->
    new_record_id` revision edge.
  - `POST /v1/orbital/sessions/{id}/branch` — isolated CoW session fork under
    the same `owner_hash` (mutations on the branch never affect the parent).
  - `GET /v1/orbital/sessions/{id}/records` — inspect active, pinned,
    superseded, and tombstoned records.

---

## 4. Tier 3: Cold Persistent NVMe Episodic Memory (`zig/src/glimmer_orbital_persist.zig`)

### 4.1 Per-Tenant Directory Layout & Wire Format

Enabled via `--orbital-persist-dir <dir>` or `STRATA_ORBITAL_PERSIST_DIR` on
`:8086` Superluminal ONLY (`0o700` directories, `O_NOFOLLOW | 0o600` regular
files, strict `uid == geteuid()` ownership checks):

```text
<persist_dir>/
  <owner_hash_hex16>/
    <sanitized_session_id>/
      meta.bin           # Fixed LE header ("ORBM" v1=176B, v2=216B, v3=256B) + pinned_ids[u32] + trailing IEEE CRC32
                         # v3 stores owner_hash[32], total_tokens (u64), record_count, last_access_ns,
                         # orb1_bytes/crc32, orb2_bytes/crc32/frame_count/tier_commit_hash,
                         # rolling_window_tokens, rolling_segment_tokens, rolling_floor_tokens (u64),
                         # and era_chronicle_count/bytes/crc32. Written atomically via temp + fsync + rename.
      records.orb1       # Append-only CRC32-framed ORB1 record & mutation log ("ORBP" v2: u64 abs_end_tok +
                         # ERA_CHRONICLE flag bit; legacy v1 frames remain readable):
                         # FrameKind: record(1), tombstone(2), pin_flag(3), supersede_edge(4).
      era_chronicle.orb1 # Append-only CRC32-framed Tier-3 Era Chronicle log sealed in meta.bin v3;
                         # survives hot circular segment roll-off across 1T+ lifetime token spans.
      ring/seg_*.orb1    # Bounded rolling circular hot-window segments (evicted & unlinked in O(1) on roll-off).
      media.orb2         # ORB2 multimodal blob/tensor sidecar (glimmer_orbital_orb2.zig format):
                         # 64 B "ORB2" file header + 80 B framed records + streaming rec_crc32.
      dense.f16          # 64 B LE header ("ORBD" v1, dim, count, payload_bytes, payload_crc32,
                         # header_crc32) + flat IEEE-754 FP16 [count * dim]f16 slab (zero-copy mmap!).
      dense.ids          # 16 B LE header ("ORBI" v1 + CRC32) + [count]u32 record_id map.
```

### 4.2 Shutdown Survival, Fail-Closed Startup Reload & Explicit DELETE

1. **Keep `ORB1` and `ORB2` on Shutdown (`flushAndKeepOnShutdown`):**
   On graceful server shutdown or LRU cold eviction, the server verifies and
   `fsync`s `records.orb1`, `media.orb2`, `dense.f16`, and `dense.ids`, seals
   exact `orb1_bytes`/`orb1_crc32` and `orb2_bytes`/`orb2_crc32`/`orb2_frame_count`
   into `meta.bin` atomically, and **NEVER unlinks `.orb1` or `.orb2`**.
2. **Strict Fail-Closed Startup Reload (`scanCatalogDetailed` / `loadSessionFromDisk`):**
   At server startup, every discovered `<owner_hex16>/<session_id>/` directory
   undergoes strict fail-closed verification before admission into the catalog
   (using `0 B` persistent record/dense RAM):
   - **`meta.bin`**: magic/version/length/CRC32 check + `owner_hash` prefix
     match against `<owner_hex16>` + full 32-byte `owner_hash` match on every
     session lookup (`error.InsecureOwner` on mismatch).
   - **`records.orb1`**: streaming verification of EVERY `"ORBP"` frame's
     magic, version, kind, bounds, per-frame CRC32, zero trailing garbage, AND
     sealed `orb1_bytes`/`orb1_crc32` check (`error.CorruptRecordFrame` /
     `error.CorruptOrb1Crc` / `error.MissingOrb1File`).
   - **`media.orb2`**: streaming verification of the 64 B `"ORB2"` file header
     (`tier_magic == "ORBS"`, `tier_commit_hash != 0`, `header_crc32`), EVERY
     80 B frame header (`frame_magic`, `blob_id`, `modality`, `payload_kind`,
     `prov_tag in {2, 5}`, `encoder_id_hash`, `payload_bytes <= 256 MiB`,
     `frame_hdr_crc32`), streaming `rec_crc32` over `frame_hdr || payload`,
     exact EOF, AND sealed `orb2_bytes`/`orb2_crc32`/`orb2_frame_count`
     (`error.CorruptOrb2Header` / `error.CorruptOrb2Frame` /
     `error.CorruptOrb2Crc` / `error.MissingOrb2File`).
   - **`dense.f16`**: streaming 64 B header + payload CRC32 verification on
     catalog scan, and zero-copy `PROT_READ | MAP_SHARED` `mmap` on cold-to-hot
     session load (`O(1)` cold boot, `0` heap copy).
   - Corrupted or wrong-owner sessions are rejected cleanly (`rejected_corrupt`
     / `rejected_owner` counters) without crashing the server.
3. **LRU Capacity (`SessionLruCatalog`):**
   Supports up to `MAX_PERSISTED_SESSIONS = 16,384` sessions on disk at `0 B`
   idle RAM & `0 B` idle GPU VRAM while capping resident hot RAM sessions at
   `<= 256` (`DEFAULT_MAX_HOT_RAM_SESSIONS`), cleanly evicting LRU sessions to
   cold disk without deleting their `.orb1`/`.orb2` files.
4. **Delete ONLY on Explicit `DELETE` (`deleteSessionDir`):**
   Only an authenticated `DELETE /v1/orbital/sessions/{id}` verifies
   `owner_hash`, unlinks `records.orb1`, `era_chronicle.orb1`, `ring/seg_*.orb1`,
   `media.orb2`, `dense.f16`, `dense.ids`, and `meta.bin`, and removes the
   session directory cleanly.

### 4.3 Per-User Configurable Rolling Circular `ORB1` (`<= 100M` Hot Window over `1T+` Lifetime) & Tier-3 Era Compaction

Each tenant session can independently configure a bounded circular hot rolling
window (`rolling_window_tokens <= 100M`) that rolls cleanly over `1T+` total
lifetime tokens using full `u64` token timelines (including 64-bit
`as_of_tokens` point-in-time travel) alongside continuous background chat-log
ingestion during batched GPU decode and non-destructive Tier-3 Era Compaction:

- **Create with per-user rolling config (`POST /v1/orbital/sessions`):**
  Pass optional `"rolling_window_tokens"` (`1024..100000000` = `1K..100M` hot
  window, `0` = legacy unbounded), `"rolling_segment_tokens"`
  (`256..10000000` = `256..10M`, default `1000000` ≈ `6.5 MiB`/segment), and
  `"live_auto_ingest"` (`true`/`false`).
- **Live runtime resize (`PATCH /v1/orbital/sessions/{id}/config` or `POST .../config`):**
  Owner-authenticated update of `rolling_window_tokens` (`1K..100M`) and
  `live_auto_ingest` at runtime; shrinking immediately advances
  `rolling_floor_tokens = total_tokens -| rolling_window_tokens`, compacts
  expiring segments into durable Tier-3 Era Chronicles (`era_chronicle.orb1`),
  evicts expired non-pinned hot records in amortized `O(1)`, and unlinks
  expired NVMe segments `<sdir>/ring/seg_XXXXXXXX.orb1` in `O(1)` (`~130 MiB`
  constant NVMe for a `20M` hot window, `~650 MiB` for `100M`, while preserving
  distilled Era Chronicles across a `1T+`-token session lifetime).
- **Explicit Tier-3 Era Compaction & Inspection Routes:**
  - `POST /v1/orbital/sessions/{id}/compact-era` — owner-authenticated manual
    or on-demand compaction of eligible cold segments into CRC32-sealed
    `era_chronicle.orb1` (`ORB1` `REC_VERSION=2` frames with `u64 abs_end_tok`
    and `ERA_CHRONICLE` flag bit).
  - `GET /v1/orbital/sessions/{id}/eras` — inspect compacted Tier-3 Era
    Chronicles, token spans (`u64`), and persisted chronicle byte/CRC metadata.
- **Pinned invariants & Era Chronicles survive roll-off:** Records marked via
  `/pin` and compacted Tier-3 Era Chronicles are exempt from circular eviction
  and are persisted in non-evicting `records.orb1` and `era_chronicle.orb1` so
  they survive both segment roll-off and server restarts (sealed in `meta.bin`
  v3 `256 B` header with strict fail-closed IEEE CRC32 and full `u64`
  `total_tokens`/`rolling_floor_tokens`/`as_of_tokens` counters).
- **Zero-stall batched-decode auto-ingest:** When `live_auto_ingest=true` (or
  `"orbital_auto_ingest": true` per request), completed streaming SSE and
  non-streaming `/v1/chat/completions` turns enqueue `(user, assistant)` text
  into a bounded lock-protected ring drained by a dedicated background CPU
  worker thread AFTER the HTTP response finishes (`0 ms` GPU decode stall).

---

## 5. Security Invariants & `:8085` Lossless Firewall

1. **Hard `:8085` Lossless Firewall (`0.000000 KL`):** `:8085` refuses
   `PHOTON` intrinsic salience, `STRATA_PROV_BIAS_PATH`, `ORB1`/`ORB2` routes,
   and orbital persistence at CLI (`rc = 2`), HTTP (`403`), router (`403`), and
   C-ABI (`-2` / `-8085`).
2. **Untrusted Recall Provenance (`d_kv_prov`):** All recalled `ORB1` and
   `ORB2` spans carry untrusted/recalled provenance tags (`2` or `5`, never
   `0` system) enforced on GPU via `d_kv_prov`.
3. **Multi-Tenant Isolation (`owner_hash`):** Every session directory, catalog
   lookup, reload, fork, and `DELETE` verifies the full 32-byte `owner_hash`
   and rejects path traversal (`../`, `/`) and symlinks (`O_NOFOLLOW`) fail-closed.
4. **Checksum Integrity & Entropy-Flood Anti-DoS:** Any 1-bit flip in
   `meta.bin`, `records.orb1`, `media.orb2`, or `dense.f16` fails closed on
   startup scan and reload. `1M`-char random base64 floods are shed by Regime-3
   (`bpb > 5.5`) while Stage-3b refresh stays bounded (`<= kStage3bMaxRefresh`).
5. **GDPR `/forget` & `as_of` Non-Leakage:** Tombstoned records are redacted on
   replay (`0%` recall across restarts) and `orbital_as_of_tokens` enforces
   strict point-in-time isolation (`0` future leaks).

---

## 6. Runtime Environment Variables

See [ENV_VARS.md](ENV_VARS.md) for the complete inventory. Key toggles for
Engine-Native Three-Tier Memory:

- `STRATA_PHOTON_INTRINSIC_SALIENCE` (`0` default; `1` enables Stage-1 intrinsic
  band-pass salience pinning under `PHOTON` on `:8086` Superluminal ONLY).
- `STRATA_PROV_BIAS_PATH` (unset default; path to `NEUTRPRV` v1/v2 table for
  active `:8086` `d_kv_prov` attention bias across `full-vmm`, `QSA-4M`,
  `orbital-qsa`, `KIVI-2`, and `orbital-kivi2`; hard-rejected on `:8085`).
- `STRATA_ORBITAL_EMBED_MODEL` (`auto` or model directory path for the pure-Zig
  in-process `BAAI/bge-small-en-v1.5` auto-embedder on `:8086` Superluminal).
- `STRATA_ORBITAL_PERSIST_DIR` (directory path for restart-safe per-tenant
  `ORB1` + `ORB2` + `dense.f16` persistence and LRU session catalog on `:8086`).
