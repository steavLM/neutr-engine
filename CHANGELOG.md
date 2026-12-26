# Changelog

All notable changes to **NeuTR Engine** are documented in this file.
This project uses [Semantic Versioning](https://semver.org/).

## [1.4.1] - 2026-12-26

### Fixed

- **Live GPU `--selective-kv` dispatch (`:8086` Superluminal only):** Wired `engines/glimmer/strata_glimmer_selective_kv.cuh` into Glimmer `:8086` single-GPU `full-vmm` linear decode/verify (`M=1..16`, non-tree, non-deterministic, provenance bias off) with live zero-spill GPU block summaries, Top-`p` + rotating Round-Robin cold selection, exact Edmundson-Madansky KL certification + inline per-head fail-closed exact fallback, prefix-restore / tree-compaction rebuilds, and live GPU telemetry (`/health` + Prometheus `strata_selective_kv_*`), verified `0 B` spills across `sm_86`, `sm_89`, `sm_120a`, and `sm_121a`.
- **CUDA 13.0+ runtime requirement docs & `install.sh` preflight:** Documented CUDA 13.0+ driver (`>= 580`) and runtime library requirements (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`) in `README.md` and added POSIX runtime detection in `install.sh`.
- **Release workflow `SIGPIPE` (`exit 141`) fix:** Avoided early-exit `nm -D ... | grep -q` under `set -euo pipefail` in `.github/workflows/release.yml` so `linux-x86_64-sm_120a` and `linux-aarch64-sm_121a` release builds publish reliably.

## [1.4.0] - 2026-12-26

### Added

- **Per-User Configurable Rolling Circular `ORB1` & Async Batched-Decode Auto-Ingest (`:8086` Superluminal only; strictly `403` forbidden on `:8085` Lossless):**
  - Per-user bounded NVMe circular rings (`rolling_window_tokens` `1024..100000000`, default segment `1M` tokens ≈ `6.5 MiB`), live runtime window resize via `PATCH /v1/orbital/sessions/{id}/config` (`20M <-> 50M <-> 100M`, strictly owner-authenticated), monotonic `u64` watermarks, and `O(1)` segment unlink (`~130 MiB` NVMe cap for `20M`, `~650 MiB` for `100M`) with zero compaction pauses.
  - `/pin` invariants remain exempt in `records.orb1` across segment roll-off and restarts; `meta.bin` v2 + fail-closed IEEE CRC32 validation; clean `DELETE` removes all session files.
  - Zero-stall asynchronous batched-decode auto-ingest (`live_auto_ingest: true`, post-flush non-blocking queue `cap = 4096`, `< 2 us` push, `0 ms` GPU decode stall, clean drain on shutdown).
- **Certified Selective Global-KV GPU Attention & 6th Lean 4 Formal Certificate (`:8086` Superluminal only, default OFF):**
  - Added header-only C++17/C++20/CUDA certified selective global-KV math primitives (`engines/common/neutr_selective_kv_cert.h`) and live zero-spill GPU kernel runtime (`engines/glimmer/strata_glimmer_selective_kv.cuh`) maintaining per-block `[mean_k, mean_v, outward-rounded min_k/max_k]` summaries across all 13 Global NoPE layers (NVFP4-unit and BF16), Top-`p` + rotating Round-Robin cold block selection, exact shifted Jensen lower bound (`Z_hat <= Z^Q`), numerically stable Edmundson-Madansky secant upper bound (`Z^Q <= Z^+`), per-head certified KL bound `L_g = log(Z^+ / Z_hat)`, and inline per-head fail-closed exact attention fallback whenever `L_g > kl_budget` or any bound is non-finite.
  - Added 6th pure-`Init` Lean 4.35 formal certificate (`formal/lean/NeuTRGlimmerSelectiveKvCert.lean`, zero `sorry`, standard axioms only) machine-checking dual-port `:8085` isolation, partition conservation, box support soundness, Jensen & Edmundson-Madansky bounds, fail-closed fallback, zero-width guard, and GQA Round-Robin fairness.
  - Wired into Glimmer `:8086` single-GPU `full-vmm` linear decode/verify (`M=1..16`, non-tree, non-deterministic, provenance bias off) with live GPU telemetry (`glimmer_selective_kv_configure`, `glimmer_selective_kv_get_telemetry`, `/health`, Prometheus `strata_selective_kv_*`), prefix-restore summary rebuilds, and host C++20 unit suite (`tests/common/test_selective_kv_cert.cpp`). Strictly rejected on `:8085` Lossless and multi-GPU TP.
- **Deterministic Host-RAM SHA-256 `VisionCache` (`:8085` Lossless & `:8086`, default OFF):**
  - Added thread-safe bounded host-RAM LRU embedding cache (`engines/common/neutr_vision_cache.h`) keyed by full 256-bit FIPS 180-4 SHA-256 over ViT fingerprint, `(gt, gh, gw, is_video)`, and raw patch bytes, with strict finite BF16 validation (`NaN`/`Inf` rejected before caching) and `0 B` persistent GPU VRAM.
  - Wired into `glimmer_prefill_vlm` so repeat images skip both dynamic `1.61 GiB` `ScopedVitStage` weight staging and the 50-layer ViT-G/14 forward pass while preserving bit-exact `0.000000 KL` BF16 output.
  - Added C-ABI exports (`glimmer_set_vision_cache_mb`, `glimmer_get_vision_cache_stats`), CLI flag `--vision-cache-mb <0..16384>`, env var `NEUTR_VISION_CACHE_MB`, `/health` + `/metrics` (`strata_vision_cache_*`), and host C++20 unit suite (`tests/common/test_vision_cache.cpp`).

## [1.3.1] - 2026-12-25

### Added

- **Engine-Native Three-Tier Memory (`:8086` Superluminal only; strictly denied
  on `:8085` Lossless):**
  - **Tier 1 (Hot GPU Working Memory):** active `:8086` GPU `d_kv_prov`
    provenance bias across Full-VMM, `QSA-4M`, `KIVI-2`, and TC-Flash, plus
    Stage-1 intrinsic salience and dense-assisted `PHOTON` Stage-3b refresh.
  - **Tier 2 (Warm RAM / Pinned Session Memory):** pure-Zig in-process
    `BAAI/bge-small-en-v1.5` auto-embedder (`--orbital-embed-model`),
    3-regime zero-regex intrinsic band-pass write gate, prefix-cache-safe
    pinned & delta recall (`orbital_delta_recall`), and first-class memory
    operations (`/pin`, GDPR `/forget`, `/supersede`, `/branch`, `/records`,
    and `as_of` point-in-time travel).
  - **Tier 3 (Cold Persistent NVMe Episodic Memory):** restart-safe `ORB1`
    (`records.orb1`), `ORB2` (`media.orb2`), and zero-copy `mmap` FP16
    `dense.f16` slabs (`--orbital-persist-dir`) with LRU session catalog
    eviction, fail-closed CRC32 and `owner_hash` checks on reload, and
    explicit-`DELETE`-only cleanup (see
    [`docs/THREE_TIER_ORBITAL.md`](docs/THREE_TIER_ORBITAL.md)).

### Fixed

- **Portable `x86_64` AVX2 (`x86_64_v3`) release & Docker binaries (zero AVX-512):**
  The `v1.3.0` Zig release binaries were built without `-Dcpu`, causing Zig to
  target the build runner's native AVX-512 CPU and crash with
  `Illegal instruction` on CPUs without AVX-512. Prebuilt `x86_64` releases and
  `amd64` Docker builds now default to `-Dcpu=x86_64_v3` (AVX2, zero AVX-512),
  and `aarch64` builds target `-Dcpu=baseline`. Users on pre-AVX2 CPUs can build
  pure SSE2 binaries with `make zig-build ZIG_CPU=baseline` (or
  `docker build --build-arg ZIG_CPU=baseline ...`). If `v1.3.0` failed with
  `Illegal instruction`, install `v1.3.1`.
- Both CI and the release workflow now disassemble every `x86_64` Zig binary
  and fail closed if any AVX-512 instruction is emitted.

### Documentation

- Added research whitepapers under [`docs/papers/`](docs/papers/README.md) with
  reference PDFs, self-contained arXiv LaTeX sources, GitHub Markdown, and
  SHA-256 media pins: the original NeuTR single-graph paper (6 December 2026),
  deferred partial-report KV eviction and cold-tier NVMe re-cueing,
  out-of-band `NEUTRPRV` provenance attention logit biases, and non-evicting
  `MXFP4+KIVI2` KV rescue with Weitzman hybrid Bellman adaptive-depth halting.
- README: added Qwen download and packing steps, a Qwen 4 launch example
  (covered by `zig/src/cli_config.zig` README CLI tests), and `ZIG_CPU` /
  `-Dcpu` build override instructions for pre-AVX2 or native CPUs.
- README: updated the RTX 5090 Qwen 3.8 tiered-cache example from
  `--vram-budget-gib 28` to `26` (28 GiB could OOM on 32 GiB cards).

## [1.3.0] - 2026-12-25

First public release.

Desktop release integrating the `v17.5` Glimmer WarpPDA Tree-16 & Qwen 4 `K=15`
devloop stack, `ORB2` multimodal chat recall and live BF16 GPU splice (`:8086`),
`KIVI-2` PHOTON Stage-2/3b integration, `strata-orbital-router` binary, Qwen
tiered-cache VRAM auto-fallback, and comprehensive security, concurrency, POSIX
I/O, and PTX register-spill hardening.

### Added

- **Glimmer & Qwen 4 `v17.5`–`v17.7` serving optimizations:** WarpPDA Tree-16
  tool-call decode, full-vocabulary `W2-202K+P6R64` DFlash-2 draft LM head and
  calibrated `CascadeDF2 M=32` high-acceptance promotion on >26 GiB high-SM GPUs
  (eliminating FRSpec-32K subword OOV drops on agentic tool calls and code while
  preserving `FRSpec-32K` VRAM headroom on 24 GiB RTX 3090/4090 and GB10),
  Qwen 4 `K=15` speculative devloop, PLE/PDL improvements, and defense-in-depth
  `:8085` lossless firewall enforcement across OpenAI, Anthropic, admin, and
  scheduler paths.
- **ORB2 media recall into Orbital chat turns (`:8086` opt-in, default off):**
  - Multimodal `POST /v1/orbital/sessions/{id}/append`: text parts go to `ORB1`;
    inline `data:` images are stored in `ORB2` as `media_compressed`
    (`prov_tag=untrusted_external`), linked to the turn's first `ORB1` record.
    Remote URLs, video and audio parts are counted as skipped and never fetched;
    a bad image fails the whole batch before anything is written.
  - Chat requests with `orbital_media_recall: true` (and optional
    `orbital_max_media`, 1-8, default 4) re-inject the stored images of the
    recalled turns into the memory message, labelled with their turn text and
    marked untrusted. Capping keeps the most relevant turns. Stale or cached
    tensors encountered during automatic `orbital_media_recall` fall back to the
    stored image or become a text stub rather than being spliced (explicit BF16
    GPU splicing remains separate via `orb2_splice_blob_id` on `:8086`).
  - Glimmer, Qwen `/v1/chat/completions` and Qwen `/v1/messages` share the path.
    Glimmer `/metrics` adds `strata_orbital_media_*` counters and a split of the
    last multimodal prefill into ViT encode and decoder prefill.
  - Video and audio blobs stay in `ORB2` but are not recalled into the model.
- **Live ORB2 BF16 GPU splice, KIVI-2 PHOTON, TP ORBS & `strata-orbital-router` (`:8086`):**
  - Wired `glimmer_wave12_prefill_orb2_bf16` with host SHA-256 + BF16 `NaN`/`Inf`
    validation, server-derived `system_prefix_end`, active ViT hash checks,
    multi-tenant `owner_hash` isolation, and splice-aware `NEUTRPRV` spans.
  - Wired PHOTON Stage-2 Skip-KV and Stage-3b exact refresh into INT2-g64
    `KIVI-2` / `orbital-kivi2` with strict causal sealed bounds and QSA-4M L2/L3
    preservation.
  - Added the standalone `strata-orbital-router` binary (`orbital_router_main.zig`)
    with `--api-key`/`--admin-key`/`STRATA_API_KEYS`/`STRATA_ADMIN_KEYS` auth,
    order-independent CLI parsing, bounded per-connection concurrency, and
    `SIGPIPE`/`SIGINT`/`SIGTERM` handling.
- **Qwen tiered-cache CLI & VRAM auto-fallback:** Documented `--exec-mode` and
  `--vram-budget-gib` (`0.25..65536.0` GiB validated) in `README.md` and added
  pre-allocation Mode 0 -> `strata_tiered_cache` VRAM auto-fallback with
  overflow-safe budget checks and clean OOM diagnostics.

### Fixed & Hardened

- **Orbital retrieval & segmentation:** Anchored lowercase `snake_case` keys,
  stopped 2-hop clique echo and bridge-hop BM25 self-inflation, raised
  `MAX_QUERY_TERMS` (`192`), `MAX_QUERY_ENTITIES` (`64`), and session
  `max_records` (`12M`), bounded `segmentText` code fences / JSON object depth,
  and excluded exact-tail self-echoes aligned to the 2,048-token local window.
- **Multimodal & provenance correctness:** Extracted Glimmer Orbital chat media
  from rendered (rewritten) messages, applied `NEUTRPRV` provenance spans on
  Glimmer multimodal & ORB2-splice prefills using renderer-reported byte ranges,
  synchronized the resident ViT stream before starting the decoder prefill clock,
  blocked video-flagged blobs from stale-tensor image fallback, rejected
  `blob_id == u64::MAX`, counted raw-base64 hot-tail images toward the media
  byte budget, and added upfront `:8085` rejection for `orb2_splice_blob_id`.
- **PTX register-spill & POSIX I/O hardening:** Eliminated `v17.5` Qwen PTX
  register spills across `k_sdl_ovl_gate`, `k_sdl_commit_and_decide`,
  `k_lm_cert_refine_*`, `k_svd_wt_mul_y`, `k_attn_gqa8_*`,
  `k_gdn_conv_silu_l2_batch_seqs_k4_v17_1w`, `k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef`,
  `k_gemm_nvfp4_f32`, and `k_hd_dyn_ctx_split_score`; hardened
  `LmHeadCertSketch::save()`/`load()` with `O_DIRECTORY | O_NOFOLLOW`, `0o600`
  atomic temp + `fsync` + `renameat`, bounds checks, and finite-value checks;
  hardened `AGENTS.md` and `tools/check_repo_hygiene.py`.
