# NeuTR Engine

**Source-Available · PolyForm Noncommercial 1.0.0 · DGX Spark · RTX 5090 · RTX 4090 · RTX 3090 · AMD Strix Halo**

NeuTR Engine is a native CUDA, ROCm/HIP, and Zig LLM inference engine built for
local desktop and workstation AI accelerators — with **zero Python in the serving
path**, **strict `0 B` PTX/SASS register-spill audits** across both Glimmer and
Qwen on all four supported NVIDIA desktop architectures, and **7 machine-checked
Lean 4 formal specification certificates** (mathematical model proofs, distinct
from empirical GPU kernel parity tests).

Drop-in compatible with OpenAI (`/v1/chat/completions`, `/v1/completions`,
`/v1/responses`) and Anthropic (`/v1/messages`) clients.

---

## What's New (`v1.3` → `v1.7`)

High-level release highlights — see [CHANGELOG.md](CHANGELOG.md) for full details and benchmarks.

| Release | Highlights |
| --- | --- |
| **`v1.7.0`** | **Strict `0 B` PTX register spills across all 4 NVIDIA desktop architectures** (`sm_120a`/`sm_121a`/`sm_89`/`sm_86`, Glimmer + Qwen4 = `22,436/22,436` audited kernel builds), **7th Lean 4.35 formal certificate** (`NeuTRGlimmerOutputCert.lean`), opt-in `:8086` exact fractional output certification (`σ_𝒴`/`σ_𝒪`, sharp `tanh(Δ/4)`, subspace-split IR+ortho RoPE envelope, anytime cold-block pull) & greedy argmax margin gates, Reflexive Multi-Hop Hyper-Flash (`1x..4x` Tree-64 Cascade + `M64_SAM_EXTEND` + `spec_draft_hint`), Glimmer `WarpPDA M=64` + Hyper-Grammar singleton sentinels & forced-run splicing, Glimmer Hyper-LMHead Tier A/B & Hyper-Prefill (`MultiQ-32` + `QSA-4M`), Qwen4 Hyper-MoE / Hyper-Loop (100% Knowledge+Reasoning parity) / Hyper-LMHead / QSA cold-start hardening, opt-in `:8086` Desktop Coherence Suite (IR-band Pre-RoPE QSA scoring, `PR_*` Adaptive Top-K, Zero-Embedder IR `ORB1` boundary cuts w/ local cosine-minimum snap, Attention Lock/Mirror monitor), Hyper-Prefix VoI `O_DIRECT` NVMe prefetch, 1T-lifetime circular `ORB1` Era Compaction (`meta.bin` v3 + `era_chronicle.orb1`), Qwen BF16 Split-K + desktop Blackwell TMA Reduce, hardware Green Context SM quotas, and NVFP4 precision recovery + Hadamard W3/W4, balanced SVD residual, & dead-head ridge repair CLI. |
| **`v1.6.0`** | Standalone C++20 Knowledge Cartridges (`NCRT0002`), 25 starter packs, drop-in multi-source OpenAI router proxy (`neutr-cartridge serve`), native lossless BF16 `lm_head` on-GPU `WHILE` CUDA Graph loop (`lm_qt=30`), cross-arch `ptxas` `"cutlass"` prefill/MMA speedups, CUDA Graph capture hardening, Qwen4 `v4_s4` `W>16` fix, and fresh max-watt 4-GPU benchmarks. |
| **`v1.5.1`** | Bit-exact GPU lossless KV & GDN compression (`NTLK`), async mid-graph arbitrary grammar delivery (`W > 1`), fail-closed `require_exact_prefix`, and calibrated ModelOpt MoE `input_scale` auto-loading. |
| **`v1.5.0`** | Lossless Shadow Suffix (`W=16/32/64`), exact `T > 0` Exponential-Race speculative verification, Qwen4 `NVFP4_SH9` shared-expert fusion, zero-recapture VMM GPU sleep/wake, streaming prefill (`POST /v1/prefill`), and grammar-only `allowed_tools`. |
| **`v1.4.0`–`1.4.1`** | Rolling circular `ORB1` (`10M–100M+` tok) with async auto-ingest, certified selective global-KV attention (`--selective-kv`) + 6th Lean 4 formal certificate, and deterministic host-RAM `VisionCache`. |
| **`v1.3.1`** | Engine-native Three-Tier Orbital Memory (`ORB1`/`ORB2` + in-process embedder), portable `x86_64_v3` AVX2 release binaries (zero AVX-512), and five research whitepapers under [`docs/papers/`](docs/papers/README.md). |
| **`v1.3.0`** | Initial public desktop release: Glimmer `WarpPDA` Tree-16 & `CascadeDF2`, Qwen4 `K=15` speculative devloop, `ORB2` multimodal recall, `strata-orbital-router`, and tiered-cache VRAM auto-fallback. |

---

## Why NeuTR Engine?

Most inference engines layer a Python scheduler over a general-purpose runtime,
bouncing back to the CPU on speculative drafting, grammar masking, and loop
halting. NeuTR moves both the data plane and control loop directly onto the
accelerator behind a minimal native Zig server.

![Side-by-side architecture comparison: Traditional inference engine vs NeuTR Engine](docs/assets/architecture-compare.svg)

![Side-by-side execution loop comparison: Host-synced decode loop vs NeuTR on-GPU zero-sync loop](docs/assets/execution-loop-compare.svg)

| | Traditional Engine | NeuTR Engine |
| --- | --- | --- |
| **Serving runtime** | Python + framework wrapper | Zero-dependency native **Zig 0.14+** |
| **Loop & draft control** | Host-synced per step | **On-GPU** CUDA Graphs / Conditional-IF |
| **Kernel & cache discipline** | Generic mixed-precision loads | Native NVFP4 / WMMA, `L2::evict_first`, **PTX/SASS spill audits** |
| **Speculation & grammar** | Separate draft path / CPU masks | **0.0 KL** DFlash-2 + fused on-GPU **WarpPDA** |
| **Long-context KV** | Fixed contiguous RAM cache | Hybrid SWA/NoPE, VMM NVFP4 KV, **RadixCoW + NVMe** |
| **Verification** | Empirical tests only | Empirical GPU parity tests **plus** **7 Lean 4.35** formal specification certificates |

---

## Performance

### NeuTR Engine `v1.7.0` Max-Watt Multi-GPU Benchmarks (2026-12-30)

Fresh standalone `:8085` Lossless (`--hyperdrive lossless`) benchmarks across all
four supported NVIDIA desktop/workstation GPUs at matched maximum enforced TDP
(`0` HW/SW thermal slowdowns verified via 1 Hz power/clock traces on RTX 4090 &
RTX 3090), CUDA 13.0, prefix cache off (`prefix_cache_hits = 0`), temperature `0`,
medians of 5 decode runs / 3 prefill runs (raw decode: `--no-dflash`, 5 runs),
with `unsafe_excess_total = 0.0` verified before and after every workload.

**Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (`0 B` strict PTX register spills across all 4 archs — `1,350/1,350` lossless & `1,539/1,539` superluminal on `sm_120a`; `5/5` valid tool calls & `1/1` needle PASS on every GPU):**

| GPU (Arch, TDP) | Prose | Code | Math | Tool call | JSON | Raw decode | TTFT prose | TTFT tool | Prefill 1K | Prefill 8K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 5090** (`sm_120a`, 600W/600W) | **282.3** | **347.5** | **564.2** | **799.5** | **1,130.3** | **97.8** | **47.8 ms** | **191.7 ms** | **9.00K** | **9.88K** |
| **RTX 4090** (`sm_89`, 600W/600W) | 153.0 | 171.1 | 314.9 | 377.5 | 598.3 | 58.7 | 101.8 ms | 508.5 ms | 3.11K | 3.84K |
| **RTX 3090** (`sm_86`, 430W/520W) | 141.0 | 145.3 | 248.1 | 321.3 | 490.6 | 51.9 | 173.9 ms | 932.3 ms | 1.67K | 1.89K |
| **DGX Spark GB10** (`sm_121a`, UMA SoC) | 53.2 | 58.3 | 89.8 | 114.0 | 174.8 | 16.3 | 186.0 ms | 745.9 ms | 2.45K | 2.73K |

**Qwen4-35B-A3B-NVFP4 + DFlash-2 (native exact BF16 `lm_head` + on-GPU `WHILE` `lm_qt=30`, **`0 B` strict PTX register spills** across all 4 archs — `2,734` on `sm_120a`/`sm_121a` & `2,706` on `sm_89`/`sm_86`; `1/1` 2K needle PASS & `unsafe_excess = 0.0` on every GPU):**

| GPU (Arch, TDP) | Placement (`--exec-mode`) | Raw decode | Prose | Code | Math | Prefill 2K | TTFT | Needle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **RTX 5090** (`sm_120a`, 600W/600W) | `all_in_vram` (32 GiB) | **182.2** | **309.8** | **485.2** | **498.6** | **16.33K** | **24.3 ms** | PASS (`569.9`) |
| **RTX 4090** (`sm_89`, 600W/600W) | `strata_tiered_cache` (24 GiB) | 110.2 | 167.6 | 274.0 | 318.6 | 2.02K | 71.3 ms | PASS (`231.9`) |
| **RTX 3090** (`sm_86`, 430W/520W) | `strata_tiered_cache` (24 GiB) | 91.0 | 131.9 | 185.4 | 194.2 | 1.20K | 102.1 ms | PASS (`173.1`) |
| **DGX Spark GB10** (`sm_121a`, UMA SoC) | `all_in_vram` (128 GiB UMA) | 40.2 | 66.9 | 113.4 | 110.6 | 4.16K | 101.4 ms | PASS (`103.6`) |

**Looped Qwen4-35B-A3B Knowledge (`n=30` multi-domain STEM/CS/Law/History MCQ) & Reasoning (`n=15` exact math/logic/code) Non-Regression Ablation (RTX 5090 600W, `T = 0.0`, `unsafe_excess = 0.0`):**

| Mode | Port / Tier | Knowledge (`n=30`) | Reasoning (`n=15`) | 256-tok Decode | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Unlooped Baseline (`T = 1`)** | `:8085` Lossless | **30/30 (100.0%)** | **14/15 (93.3%)** | 283.6 tok/s | Stock `Qwen4-35B-A3B-NVFP4` |
| **Fixed Looped (`T = 2`, `--loop-pack`)** | `:8085` Lossless | **30/30 (100.0%)** | **14/15 (93.3%)** | 213.1 tok/s | Zero knowledge or reasoning regression |
| **Fixed Looped (`T = 3`, `--loop-pack`)** | `:8085` Lossless | **30/30 (100.0%)** | **14/15 (93.3%)** | 158.1 tok/s | Zero knowledge or reasoning regression |
| **`STRATA_HYPERLOOP=1` Clean (`T = 2`, `ULOOP=0, EARLY_TOPK=8`)** | `:8086` Opt-In | **30/30 (100.0%)** | **14/15 (93.3%)** | **233.5 tok/s** (`+9.6%` vs `T=2`) | **100% item-for-item parity with `base_t2`** |
| **`STRATA_HYPERLOOP=1` + `ATTN_MONITOR=1` (`T = 2`, `ULOOP=0, EARLY_TOPK=8`)** | `:8086` Opt-In | **30/30 (100.0%)** | **14/15 (93.3%)** | **232.8 tok/s** (`+9.3%` vs `T=2`) | `<0.3%` Lock/Mirror monitor overhead |
| **`STRATA_HYPERLOOP=1` Clean (`T = 3`, `ULOOP=0, EARLY_TOPK=8`)** | `:8086` Opt-In | **30/30 (100.0%)** | **14/15 (93.3%)** | **167.1 tok/s** (`+5.7%` / `+27.3%` R) | Zero regression across `T = 3` reasoning |
| **`STRATA_HYPERLOOP=1` Default (`T = 2`, `ULOOP=1, EARLY_TOPK=4`)** | `:8086` Opt-In | 28/30 (93.3%) | **14/15 (93.3%)** | **225.7 tok/s** (`+5.9%` vs `T=2`) | Faster Knowledge (`112.7 tok/s`), 2-item trade-off |

- **Notes & provenance:** All decode speeds in tok/s (`512` max tokens; `256` for raw decode; Glimmer JSON throughput measured over 512-token greedy schema output). Glimmer ran `--kv-mode full-vmm` (`--max-context 131072` on 5090/GB10, `32768` on 4090/3090); Qwen4 ran `--max-slots 1 --chat-template qwen4` (`--max-context 16384` on 5090/GB10, `8192` on 4090/3090) with 100% unquantized exact BF16 target `lm_head` (`lm_qt=30`). Drivers & verified TDP: `595.99.02` (RTX 5090, 600W/600W), `595.99.02` (RTX 4090, 600W/600W, Ryzen 9 9950X, peak 457.5 W, rock-solid 2,490 MHz, 0 thermal slowdowns), `620.73.04` (RTX 3090, 430W/520W, Ryzen 7 5800XT, peak 428.7 W, max 51.2°C, 0 thermal slowdowns), `620.85.02` (DGX Spark GB10, CUDA 13.5 driver API). Matched-TDP `v1.7.0` vs `v1.6.0` deltas: RTX 4090 Glimmer `+16.7%` to `+25.5%` decode & `+44.9%` to `+45.9%` prefill, Qwen4 `+17.2%` raw & `+169%` to `+331%` speculative decode; RTX 3090 Glimmer `+0.8%` to `+5.5%` decode (and `+14%` to `+24%` over the initial 350W cap), Qwen4 `+3.9%` raw, `+8.3%` to `+42.5%` speculative decode & `+64.4%` prefill 2K.
- **Opt-in `:8086` Hyper-Suite & hardware tests (`prefix_cache_hits = 0`, `unsafe_excess = 0.0`):**
  - On RTX 5090 600W (`:8086`), Qwen4 Hyper-Suite (`STRATA_HYPERMOE_TREE_CTRL=1`, `STRATA_HYPERMOE_MASS_EPS=0.05`, `STRATA_HYPERLMHEAD_SHORTLIST=1`, `STRATA_TMA_SPLITK_REDUCE=1`) reached **`514.5 tok/s`** Math (`+3.2%`) and **`17.25K tok/s`** Prefill 2K (`+5.7%`, TTFT `23.2 ms`); Glimmer Hyper-Suite (`orbital-qsa` + Tier A/B + `QSA-4M`) reached **`286.3`** Prose / **`807.5`** Tool (`3/3` PASS) / **`1,138.6`** JSON / **`9.98K`** Prefill 8K, with Zero-Mat `T = 0.7` sampled decode at **`237.6 tok/s`** and Hyper-Grammar strict JSON at **`513.3 tok/s` (`5/5` PASS)**.
  - On DGX Spark GB10 (`:8086`), Qwen4 Hyper-Suite reached **`122.1 tok/s`** Code (`+7.7%`), **`4.67K tok/s`** Prefill 2K (`+12.2%`), and **`157.6 tok/s`** Needle (`+52.1%`, `1/1` PASS); Glimmer Hyper-Suite reached **`101.0 tok/s`** Math (`+12.5%`) and **`2.74K tok/s`** Prefill 1K (`+12.2%`).
  - Hardware-isolated Green Context SM quotas (`STRATA_SM_QUOTA_PCT=50`) verified live on both RTX 5090 (`88/170 SMs`) and DGX Spark GB10 (`24/48 SMs`, CUDA 13.5 driver `13050`), alongside `test_nvfp4_precision.cu` (ResServe `NMSE 0.0296 -> 0.0155`, SpliceGEMM `0.0041`) and `test_param_graph_locality.cu` (`499/499` PASS on all 4 NVIDIA desktop architectures).
- **0 B strict Qwen4 spill-elimination parity check (same-host RTX 5090, 600W/600W, CUDA 13.0):** Eliminating all remaining Qwen4 PTX register spills across all 4 architectures (`DEFAULT_QWEN_MAX_SPILLS=0`, `0/2,734` on `sm_120a`/`sm_121a`, `0/2,706` on `sm_89`/`sm_86`) matched or beat the pre-fix build head-to-head: raw decode `182.6 -> 182.9 tok/s` (`+0.13%`), prose `285.2 -> 313.9 tok/s` (`+10.08%`), math `444.2 -> 487.6 tok/s` (`+9.77%`), back-to-back 5-run 2K prefill `16.73K -> 16.97K tok/s` (`+1.38%`), `unsafe_excess = 0.0`, `needle 1/1 PASS`.
- **24 GiB Qwen4 tiered-cache behavior:** Because Qwen4-35B-A3B `all_in_vram` needs ~27.7 GiB VRAM, 24 GiB cards (`RTX 4090`, `RTX 3090`) automatically fall back to lossless `strata_tiered_cache` (~8,480–8,560 hot expert slots in VRAM + hybrid CPU-cold MoE overlap; on-GPU `WHILE` activates on `>= 32 GiB` `all_in_vram` GPUs).

### Same-Machine Cross-Engine Baseline (`v1.3.0`, 2026-12-25)

**Four engines on one RTX 5090 (400 W).** Muse Glimmer 1.5 30B, one request at a time,
prefix and prompt caches off, each engine run in turn on the same machine
(2026-12-25; kept as our apples-to-apples cross-engine reference — `v1.7.0` numbers
above are standalone max-watt runs on different prompts). Decode speed in tok/s;
lower is better for first token.

| Engine | Prose | Code | Math | Tool call | Raw decode | First token, prose | First token, tool call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NeuTR Engine v1.3.0** | **249.4** | **291.2** | 384.1 | 861.4 | **94.5** | **55.3 ms** | 161.4 ms |
| vLLM | 216.7 | 267.2 | **409.8** | **938.5** | 91.1 | 58.2 ms | 150.3 ms |
| Meta `muse-inference` 0.1.0rc7 | 189.9 | 219.4 | 366.7 | 730.8 | 91.4 | 59.5 ms | **144.3 ms** |
| SGLang | 188.8 | 214.5 | 351.8 | 819.6 | 81.9 | 107.7 ms | 334.1 ms |

- NeuTR leads on prose, code and raw decode. vLLM leads on math and on this
  tool call, and both vLLM and Meta return the first token of a tool call sooner.
- Medians of 10 runs at temperature 0 (raw decode: drafting off, 5 runs). GPU
  limited to 400 W, driver 610.57.04, CUDA 13.0. NeuTR, vLLM (`5e2296e44`) and
  SGLang (`cc2621c`) ran the NVFP4 checkpoint, Meta its ExecuTorch NVFP4 text
  export. `unsafe_excess` read 0.0 before and after every NeuTR run.
- NeuTR's drafting settings were tuned on these prompts. Results on five more
  prompts, prefill, and the other supported GPUs are in the
  [release post](https://steav.io/news/neutr-engine-source-available).

**Public `llm-bench.io` runs (ours, development builds).** The site uses its own
prompts and also scores output quality (`Q`, out of 100), so these do not
compare with the table above.

| GPU | Model | Speed | Quality |
| --- | --- | ---: | ---: |
| 1x RTX 5090 | Qwen4-35B-A3B | [613.3 tok/s](https://llm-bench.io/benchmarks/cmy2q6kvu01iw01mm7r5o08iz) | 86.3 |
| 1x RTX 3090 | Qwen4-35B-A3B | [263.6 tok/s](https://llm-bench.io/benchmarks/cmy2ly2rp01fc01mmz1a7wttk) | 87.4 |
| 1x RTX 5090 | Qwen3.8-Flash-Next (177B, with system memory) | [140.7 tok/s](https://llm-bench.io/benchmarks/cmy0a7qsh006601mm4x5qpxk2) | 73.5 |
| 1x RTX 4090 | Qwen3.8-Flash-Next (177B, with system memory) | [70.5 tok/s](https://llm-bench.io/benchmarks/cmy0er34k009k01mmfznxt31i) | 78.6 |

The technical report in `docs/papers/` predates this release: its figures come
from earlier builds and a different harness, so they do not compare with these.

**Cross-arch `ptxas` `"cutlass"` prefill & MMA scheduling (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`, CUDA 13.0, 2026-12-27).**
Following [Henry Zhu's analysis](https://maknee.github.io/blog/2025/Maybe-Consider-Putting-Cutlass-In-Your-CUDA-Kernels/)
of NVIDIA `ptxas`'s `"cutlass"` symbol-name scheduling pass, we ran interleaved
baseline vs. `_cutlass` A/B benchmarks across all four supported NVIDIA desktop
GPUs (bit-exact output hash checks, `0 B` register spills verified by `ptxas`
across all four architectures) and kept the hint strictly on proven winners:

| Kernel | RTX 5090 (`sm_120a`) | DGX Spark GB10 (`sm_121a`) | RTX 4090 (`sm_89`) | RTX 3090 (`sm_86`) | Scope |
| --- | ---: | ---: | ---: | ---: | --- |
| `k_nvfp4_w4a16_prefill_128x128_cutlass` | **`+0.7% .. +1.5%`** | **`+3.5% .. +4.8%`** | **`+0.9% .. +6.5%`** | **`+6.1% .. +16.9%`** | All archs |
| `k_nvfp4_w4a4_prefill_128x128_cutlass` | **`+1.1% .. +2.7%`** (`+24 TF`) | **`+1.6% .. +4.0%`** | N/A (Blackwell FP4) | N/A (Blackwell FP4) | Blackwell |
| `k_nvfp4_w4a4_gate_up_swiglu_prefill_cutlass` | **`+1.3% .. +2.5%`** (`+23 TF`) | **`+0.9% .. +3.5%`** | N/A (Blackwell FP4) | N/A (Blackwell FP4) | Blackwell |
| `k_nvfp4_w4a16_bf16_mma_mb_cutlass` (`M=8..16`) | untouched | untouched (`-1.4%..-2.0%` avoided) | **`+4.0% .. +5.6%`** | **`+5.5% .. +6.2%`** | `sm_8x` only |
| `k_probe_fp4_mma_tflops_cutlass` / `bf16_mma` | **`+7.9%`** (`+137 TF`) / flat | flat | **`+5.1%`** (BF16) | **`+4.8%`** (BF16) | All archs |

- Bandwidth-bound decode (`attn_kv`, `lmhead`, `pdl_attn`, `streamk` `M<=16`) and
  128-register-capped kernels (`bk128_occ2`, `tc_flash_prefill`) showed `0%` to
  `-3.1%` (`-14%` on `O W4A16 M=1`) and remain untouched.

Datacenter GPUs are not supported in this repository. They are covered by a
separately licensed commercial edition: contact `nicholas@steav.io`.

---

## Server Profiles & Loadout Flags (`:8085` vs. `:8086`)

NeuTR enforces a hard dual-port firewall separating strict `0.000000 KL`
lossless endpoints (`:8085`, `--hyperdrive lossless` — exact speculative
verification, bit-exact weight repacking, and bit-exact KV/GDN compression with
respect to the checkpoint's quantized distribution, using calibrated ModelOpt
`input_scale` on Blackwell NVFP4 MoE prefill) from experimental high-speed or
compressed-KV endpoints (`:8086`, `--hyperdrive superluminal`).
Every `:8086`-only mode or env var fails closed if passed to `:8085`.

### `:8085` Lossless (`--hyperdrive lossless`, `0.000000 KL`, fail-closed)

| Flag / Env Var | Default | Purpose |
| --- | --- | --- |
| `--kv-mode full-vmm` | default on `:8085` | Exact NVFP4 VMM KV cache (`3,744 B/tok`, `13` global layers x `288 B/tok/layer`). |
| `--exec-mode auto\|all_in_vram\|strata_tiered_cache` | `auto` | Qwen MoE expert placement: `all_in_vram` when experts fit, or automatic fallback to lossless `strata_tiered_cache` (W-TinyLFU GPU cache + pinned host-RAM arena, e.g. Qwen 3.8 177B on 24–32 GiB GPUs). |
| `--vram-budget-gib <GiB>` | `24` (explicit) / auto-sized (fallback) | Target GPU VRAM cap when `--exec-mode strata_tiered_cache` is active (e.g. `28` on a 32 GiB RTX 5090, `21` on a 24 GiB RTX 4090). |
| `--no-dflash` | off (auto-load drafter) | Disables explicit and sibling DFlash-2 drafter auto-load for raw `M=1` AR baselines. |
| `--max-context auto --kv-mode auto` | explicit size | Deterministic VRAM auto-sizer: `24 GB` -> `32K` (`max_slots=16` cap), `32 GB` -> `131K`, `<=200 GB` -> `262K`, `>200 GB` -> `1M` (`full-vmm` on `:8085`). |
| `NEUTR_SM8X_ALLOW_OMNI64=1` | `0` (routes to Tree16) | Opt-in `OmniTrie64` on Ampere/Ada (`sm_86`/`sm_89`); off by default where TMA/PDL are absent. |
| `NEUTR_BATCH_MAX_M=512` | `512` (`<=64` SMs) / `64` (`>64` SMs or `TP>=2`) | Auto-defaults to `512` on low-BW GPUs (e.g., GB10 `48` SMs) and `64` on high-BW GPUs / multi-GPU; explicit overrides clamp to `[64, 512]`. |
| `NEUTR_L2_PERSIST_MB=<MB>` | `48` (`>=64 MiB` L2) / `25` (`>=40`) | Overrides L2 persisting cache carveout (`0` disables; caps at device max). |
| `NEUTR_SM120_WS_MB=<MB>` | `128` | Overrides RTX 5090 cuBLASLt NVFP4 workspace (`0..512 MiB`) when `NEUTR_SM120_CUBLASLT_MLP=1`. |
| `NEUTR_PREFILL_CHUNK=<N>` | `2048` (`>=28 GiB`) / `4096` (`>=96 GiB` UMA) / `1024` | Overrides prefill chunk cap on `sm_12x` GPUs (rounded to `64`, min `1024`). |
| `NEUTR_SM120_CUBLASLT_MLP=1` | `0` (off) | Opt-in RTX 5090 (`sm_120a`) cuBLASLt W4A4 MLP (`+10.86 GiB` shadow weights; keep `0` for `1M/64`). |
| `NEUTR_DF2_DOWN_V8=0` | `1` (on) | Disables DFlash-2 `VAR_A_V8` down-projection kernel on `sm_12x` (`>64` SMs, `M<=16`). |
| `NEUTR_CASCADE_EMA_THRESH=<F>` | `5.0` | Overrides CascadeDF2 Deep-Spine `acc_ema` threshold (`0.0..20.0`). |
| `NEUTR_CASCADE_P1_THRESH=<F>` | `0.85` | Overrides CascadeDF2 Deep-Spine root `p1` threshold (`0.0..1.0`). |
| `NEUTR_TC_PF_BR16=1` | `0` (off) | Opt-in `Br=16` NVFP4 TC prefill attention kernel (default `0` after `32K/128K` A/B evaluation; pair w/ `NEUTR_TC_PF_DBUF=1`, `NEUTR_TC_PF_BR16_MIN_M`). |
| `NEUTR_TC_PF_DBUF=1` | `0` (off) | Opt-in double-buffered staging for `Br=16` NVFP4 TC prefill attention. |
| `STRATA_PF_FAST=0` | `1` (on) | Disables the fast FP16-activation prefill path (`M > 64`) when troubleshooting parity. |
| `STRATA_GB10_UNBLOCK_SK=0` | `1` (on) | Blocks Stream-K QKVGate on GB10 when `PDL_ATTN` is enabled. |
| `return_token_ids` (JSON) | `false` | `/v1/responses` RLVR flag: returns `prompt_token_ids`, `output_token_ids`, and aligned token-level logprobs. |
| `raw_token_logprobs` (JSON) | `false` | `/v1/completions` RLVR flag: emits collision-free token IDs and raw per-step packets unaffected by stop trimming. |
| `skip_special: false` (JSON) | `true` | `/v1/completions` flag (also accepts `skip_special_tokens`): preserves special tokens verbatim during decode. |
| `continue_final_message` (JSON) | `false` | `/v1/chat/completions` flag: continues the final `assistant` message prefix without closing the turn. |
| `GET /metrics` | enabled | Prometheus-style telemetry (plus `?format=json`), including `unsafe_excess_total` zero-leak assertions. |
| `--vision-cache-mb <0..16384>` / `NEUTR_VISION_CACHE_MB` | `0` (off) | Opt-in host-RAM SHA-256 VisionCache (`0 B` persistent GPU VRAM); skips dynamic ViT staging and 50L ViT-G/14 encode on repeat media with bit-exact `0.000000 KL` BF16 output. |
| `--lossless-kv-compression off\|cpu\|gpu` / `NEUTR_KV_CODEC` | `off` | Bit-exact `0.000000 KL` `NTLK` lossless KV and GDN recurrent-state prefix codec (permitted on `:8085` and `:8086`); pair GPU mode with `--kv-codec-green-ctx` (`NEUTR_KV_CODEC_GREEN_CTX`) and `--kv-codec-sms <1..256>` (`NEUTR_KV_CODEC_SMS`, default `8`) for disjoint CUDA 13 Green Context SM partitioning. |
| `--async-grammar off\|auto\|on` / `NEUTR_ASYNC_GRAMMAR` | `auto` | Async mid-graph `MappedHost` grammar delivery at full `W > 1` speculative width for arbitrary regex, Lark/GBNF CFG, and JSON Schema constraints with zero prompt mutation (`on` also routes Qwen XML tools and Glimmer `B > 1` WarpPDA through the mailbox; fail-closed watchdog via `NEUTR_GRAMMAR_TIMEOUT_MS`). |
| `NEUTR_HYPER_GRAMMAR=1` / `NEUTR_HYPER_GRAMMAR_SINGLETON=1` | `0` (off) | Lossless (`0.000000 KL`) Hyper-Grammar forced-run prefix splicing (up to `NEUTR_HYPER_GRAMMAR_MAX_RUN=32` tokens) and zero-byte mailbox singleton sentinels (`-(3 + tok_id)`), paired with `WarpPDA M=64` on Glimmer. |
| `NEUTR_HYPER_PREFIX_PREFETCH=1` | `0` (off) | Lossless (`0.000000 KL`) Value-of-Information (VoI)-gated tool-turn `O_DIRECT` NVMe prefix prefetch with background `NTLK` staging and strict `1.25x` VMM headroom guard. |
| `GLIMMER_HYPERFLASH_MAX_HOPS=<1..4>` | `2` | Bellman-gated Reflexive Multi-Hop Hyper-Flash cascade (`3`/`4` opts into `Tree-64` 3/4-hop cascade + `M64_SAM_EXTEND` + `spec_draft_hint` shared-SAM seeding; `0.000000 KL` across greedy and `T > 0` ZE). |
| `STRATA_HYPERLMHEAD_ZERO_MAT=1` / `GLIMMER_HYPERPREFILL_MULTIQ32=1` | `0` (off) | Lossless (`0.000000 KL`) Glimmer Hyper-LMHead Tier A zero-materialization `Tree-64` online ZE epilogue and `MultiQ-32` (`32 Q/CTA`) Global NoPE prefill (`8x` lower Global KV DRAM traffic). |
| `STRATA_HYPERMOE_TREE_CTRL=1` | `0` (off) | Lossless (`0.000000 KL`) Qwen4 Hyper-MoE Mode A Coupon-Collector Bellman tree-width controller (`M* in {4, 8, 16, 24, 32}`) paired with `kGdnMaxPendS=32` deferred GDN ring. |
| `require_exact_prefix` / `parent_prefix_id` / `require_exact_prefix_tokens` (JSON) | `false` / unset | Fail-closed KV prefix reuse contract across OpenAI and Anthropic routes: guarantees cached prefix reuse or returns HTTP `409 Conflict` without burning redundant prefill compute. |

### `:8086` Superluminal (`--hyperdrive superluminal`, rejected on `:8085`)

| Flag / Env Var | Optimizes | Measured Benefit | Trade-off / Caveat |
| --- | --- | --- | --- |
| `--kv-mode keepkv20` | More KV/context + spec stability | `2,371 B/tok` config ref (`2.85 bpe`, `-36.7%` raw global KV vs. `3,744 B/tok`); `1,322 MiB` VMM @ `524K` on GB10 (`-39.1%` vs. `2,172 MiB` est.); `auto` selects `64K` on `24 GB`; preserves DFlash-2 acceptance (`1.88` avg accepted / `2.88 tok/rd`, `30.71 tok/s` @ `262K`, `27.61 tok/s` @ `524K`). | Lossy `:8086`-only. On `Qwen2.5-7B-Instruct-1M` coupling probe, `keepkv20_int4` holds `kl=0.0006` (`hcos=0.9997`) at `32K`; Glimmer 128-token chain-of-thought probe `KL=0.0204`. |
| `--kv-mode kivi2` | Minimum in-VRAM KV bytes | `2,080 B/tok` (`13 x 160 B/tok/layer`, `-44.4%` raw global KV vs. `3,744 B/tok`); `1,134 MiB` VMM @ `524K` on GB10 (`-47.8%` vs. `2,172 MiB` est.). | Lossy `:8086`-only. `Qwen2.5-7B-Instruct-1M` coupling probe shows `kivi2` target KL degrades `7.7x` from `8K->32K` (`0.0426->0.3288`, `hcos=0.9386`); live GB10 `262K` DFlash-2 dropped to `0.25` accepted (`13.57 tok/s`, `0.89x` vs. AR). |
| `--kv-mode narmer-orbital` | Cold recall at extreme context | Fixed `7.72 MiB` hot GPU frame (`8,093,696 B` slab) + up to `100M`-token (`3,125,000` L1 block) cold NVMe recall via `O_DIRECT` + Castagnoli CRC32C (`STRATA_GLIMMER_NVME_DIR`, `STRATA_GLIMMER_NVME_MAX_GB`). | `:8086`-only; latency depends on NVMe bandwidth and cold-hit rate. |
| `--kv-mode narmer-nope` | Fixed O(1) GPU KV memory | Fixed `7.72 MiB` O(1) GPU frame for Glimmer 1.5 (`7.67 MB` KV + `0.43 MB` meta = `8.09 MB`). | `:8086`-only; evicts older non-sink context without NVMe recall. |
| `--kv-mode qsa` / `orbital-qsa` | Sparse long-context recall | Exact `32`-token block query-aware recall past `--qsa-threshold` (default `65536`; `orbital-qsa` spills cold blocks to NVMe up to `4M` tokens). | `:8086`-only; recall quality depends on `--qsa-threshold` and block scoring. |
| `--mflash-kv` | Flash-paged KV / EXL3 (`:8086`) | Optional `--mflash-kv-pages` (default `4096`), `--mflash-lookahead-weights`, `--mflash-exl3-dir`, `--mflash-tq2`. | Default OFF; strictly isolated to `:8086`. |
| `--selective-kv` | Certified selective global KV (`:8086`) | Live GPU block summaries (`strata_glimmer_selective_kv.cuh`, `block_size` `16`\|`64`, Top-`p` + rotating RR cold selection) with per-head Edmundson-Madansky KL certificate `L_g = log(Z^+ / Z_hat)`, opt-in exact fractional output certification (`σ_𝒴`/`σ_𝒪`, sharp `tanh(Δ/4)` Dobrushin bound, subspace-split IR+ortho RoPE envelope, anytime incremental cold-block pull via `GLIMMER_SELECTIVE_KV_OUTPUT_CERT=1`, `GLIMMER_SELECTIVE_KV_ANYTIME_PULLS`), and inline fail-closed exact fallback (`--selective-kv-kl-budget 0.05`, `--selective-kv-top-p 32`); verified by `NeuTRGlimmerSelectiveKvCert.lean` and `NeuTRGlimmerOutputCert.lean`. | Default OFF; `:8086` single-GPU `full-vmm` linear decode/verify (`M=1..16`, non-tree, provenance bias off); rejected on `:8085` and TP. |
| `--wave8-turboquant` / `--wave8-lexhash` / `--wave8-thought-gate` | Experimental Wave 8 speed/memory | Opt-in bitflags for TurboQuant KV, LexHash QSA indexing, and dynamic ThoughtGate control. | Default OFF; strictly rejected on `:8085`. |
| `STRATA_SPERLING_RING=1` | Retroactive KV rescue | Opt-in Sperling ring buffer (`STRATA_SPERLING_RING_TOK`, `STRATA_SPERLING_TTL`, `STRATA_SPERLING_KEEP_PCT`). | Default OFF; hard-rejected (`-8085`) on lossless port. |
| `STRATA_PROV_BIAS_PATH=<file>` | Provenance attention bias | Loads `"NEUTRPRV"` binary table (`v1`: `n_tags=5`, `33,280 B`; `v2`: `n_tags=6`, `39,936 B`, tag `5 = PROV_RECALLED_STALE_KV`). | Default OFF; hard-rejected (`-8085`) on lossless port; strict CRC32 check. |
| `--enable-somatic-telemetry` | Per-step confidence telemetry | Emits opt-in `choices[0].message.somatic_signals` (also request-level `include_somatic_signals: true`). | Default OFF; adds response payload metadata only when enabled. |
| `STRATA_HYPERMOE_MASS_EPS=<F>` / `STRATA_HYPERLOOP=1` | Qwen4 MoE bandwidth & adaptive loop depth | Depth-aware router-mass expert pruning restricted to the 24 audited safe middle GDN layers (`STRATA_HYPERMOE_MIN_K`), plus single-horizon Bellman reflexive loop depth (`STRATA_HYPERLOOP_*`; `ULOOP=0, EARLY_TOPK=8` matches fixed `T=2`/`T=3` 100% on Knowledge+Reasoning at `+9.6%` decode / `+27.3%` `T=3` reasoning speedup). | Default OFF; strictly blocked on `:8085` lossless tier. |
| `STRATA_QSA_IR_BAND=1` / `STRATA_QSA_PR_TOPK=1` / `STRATA_ORB1_IR_CUT=1` / `STRATA_HYPERLOOP_ATTN_MONITOR=1` | Long-context QSA coherence, adaptive sparse top-K, zero-embedder `ORB1` cuts, & Lock/Mirror monitor | Mean-centered Infrared-band Pre-RoPE QSA scoring (`GLIMMER_QSA_IR_BAND=1` on Glimmer), Participation-Ratio adaptive top-K (`GLIMMER_QSA_PR_TOPK=1`), zero-embedder IR boundary cuts for `ORB1` Era Compaction (`STRATA_QSA_IR_CUT=1`), and training-free Lock/Mirror loop escalation (`<0.3%` overhead). | Default OFF; strictly `:8086`-only (`0`-bit diff on `:8085`, `0 B` spills). |
| `STRATA_HYPERLMHEAD_SHORTLIST=1` / `STRATA_HYPERLMHEAD_TIERB=1` / `GLIMMER_HYPERPREFILL_QSA4M=1` | Large-vocab LM-head & sparse 4M prefill | Ancestral tree-walk `32K + 1K DynCtx` shortlist with row-compacted complement fallback (`Qwen4` & `Glimmer`), opt-in Band 6 exact greedy argmax certification gates (`GLIMMER_HYPERLMHEAD_ARGMAX_CERT=1`, `STRATA_HYPERLMHEAD_ARGMAX_CERT=1`, `STRATA_HYPERLOOP_ARGMAX_CERT=1`), and Centroid-Radius Cauchy-Schwarz mass-certified `QSA-4M` sparse Global NoPE prefill (`Glimmer`). | Default OFF; strictly isolated to `:8086` fast mode. |
| `STRATA_SHEXP_PARITY_UNFUSED=1` | Shared-expert numeric parity (`Qwen`) | Forces unfused shared-expert dispatch for `M < 256` to remove the fused-vs-unfused cliff (`engines/qwen/qwen_moe.cu`). | Default OFF; slower than fused Qwen dispatch. |

### Launch Examples

```bash
# 1. :8085 Lossless auto-sized (any supported NVIDIA GPU)
./zig/zig-out/bin/strata-openai-server \
  --arch glimmer --model-dir /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --lib-path ./engines/glimmer/libstrata_glimmer_cuda.so \
  --splines-dir ./splines \
  --hyperdrive lossless --max-context auto --kv-mode auto --host 0.0.0.0 --port 8085

# 2. :8085 Lossless Qwen 3.8 (177B MoE) on a 32 GiB RTX 5090 via tiered expert cache
#    (--exec-mode auto also auto-selects strata_tiered_cache when experts exceed free VRAM)
./zig/zig-out/bin/strata-openai-server \
  --arch qwen --model-dir /models/Qwen3.8-Flash-Next-NVFP4 \
  --lib-path ./engines/qwen/libstrata_qwen38_cuda.so \
  --splines-dir ./splines \
  --exec-mode strata_tiered_cache --vram-budget-gib 26 \
  --hyperdrive lossless --host 0.0.0.0 --port 8085

# 3. :8085 Lossless Qwen 4 with its draft model on an RTX 5090 (pack the weights first, see Quick Start)
./zig/zig-out/bin/strata-openai-server \
  --arch qwen --model-dir /models/Qwen4-35B-A3B-NVFP4 \
  --dflash2-dir /models/Qwen4-35B-A3B-Dflash2 \
  --lib-path ./engines/qwen/libstrata_qwen38_cuda.so \
  --splines-dir ./splines \
  --max-slots 1 --max-context 16384 \
  --hyperdrive lossless --host 0.0.0.0 --port 8085

# 4. :8086 Superluminal long-context keepkv20 (or swap in narmer-orbital for 100M NVMe recall)
# Build Glimmer with superluminal headers enabled first:
#   make glimmer-superluminal CUDA_ARCH=sm_120a
./zig/zig-out/bin/strata-openai-server \
  --arch glimmer --model-dir /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --lib-path ./engines/glimmer/libstrata_glimmer_cuda.so \
  --splines-dir ./splines \
  --hyperdrive superluminal --max-context 524288 --kv-mode keepkv20 --host 0.0.0.0 --port 8086

STRATA_GLIMMER_NVME_DIR=/path/to/nvme_spill STRATA_GLIMMER_NVME_MAX_GB=64 \
  ./zig/zig-out/bin/strata-openai-server \
  --arch glimmer --model-dir /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --lib-path ./engines/glimmer/libstrata_glimmer_cuda.so \
  --splines-dir ./splines \
  --hyperdrive superluminal --max-context 100000000 --kv-mode narmer-orbital --host 0.0.0.0 --port 8086
```

---

## Highlights

- **Zero-Python Control Plane:** Single native Zig binary serving OpenAI and
  Anthropic APIs, streaming SSE, tool calling, legacy `/v1/completions`
  `logprobs`, and SIMD tokenization with direct `dlopen` into GPU libraries.
- **Multi-Arch Desktop Kernels:** Native Blackwell `m16n8k64` NVFP4 Tensor
  Cores (`sm_121a`, `sm_120a`), Ada/Ampere W4A16 peak kernels (`sm_89`,
  `sm_86`), plus wave32 WMMA and hipBLASLt on AMD Strix Halo (`gfx1151`).
- **Exact `0.0 KL` Speculation, Compression & Constrained Decoding:** DFlash-2,
  Shadow Suffix, tree-based verification (`OmniTrie64`), exact `T > 0`
  Exponential-Race sampling, bit-exact `Planar-P6`/`NTLK` compression, and
  fused on-GPU `WarpPDA` + async arbitrary CFG/regex grammar enforcement inside
  the speculative verify loop (exact with respect to the checkpoint's quantized
  target distribution).
- **Memory & Prefix Efficiency:** Tier-isolated `RadixCoW` GPU + NVMe prefix
  caching, hybrid SWA/NoPE VMM KV paging, sink-protected eviction, and
  standalone zero-Python **Knowledge Cartridges** (`NCRT0002`, deterministic
  KV prefix blocks for `POST /v1/prefill` reuse; see
  [docs/CARTRIDGES.md](docs/CARTRIDGES.md)).
- **Strict Dual-Port Isolation:** Hard firewall separating lossless (`:8085`)
  from experimental high-speed tiers (`:8086`) — experimental features fail
  closed on lossless endpoints.
- **Machine-Checked Formal Specification Certificates:** Seven pure Lean 4.35
  formal specification proofs (`Init` only, zero `sorry`, standard axioms only)
  certifying mathematical models of spline bounds, speculative parity,
  deterministic TP reductions, grammar soundness, selective-KV KL and exact
  fractional output / greedy argmax bounds, and tier isolation alongside
  empirical GPU kernel parity tests.

---

## Supported Hardware

| Accelerator | Arch | Models |
| --- | --- | --- |
| **NVIDIA DGX Spark (GB10)** | `sm_121a` | Muse Glimmer 1.5, Qwen 3.8 / Qwen 4 |
| **NVIDIA GeForce RTX 5090** | `sm_120a` | Muse Glimmer 1.5, Qwen 3.8 / Qwen 4 |
| **NVIDIA GeForce RTX 4090** | `sm_89` | Muse Glimmer 1.5, Qwen 3.8 / Qwen 4 |
| **NVIDIA GeForce RTX 3090** | `sm_86` | Muse Glimmer 1.5, Qwen 3.8 / Qwen 4 |
| **AMD Ryzen AI Max+ (Strix Halo)** | `gfx1151` | Qwen 3.8 / Qwen 4 |

---

## Quick Start

### Download Model Weights

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

Qwen models need one extra step after the download. The packer needs Python 3 with
`numpy`, and writes a `.neutr_nvfp4_cache` folder inside the model folder. The
server stops with `FileNotFound` if that folder is missing. The folder takes about
35 GB for Qwen 4 and 104 GB for Qwen 3.8.

```bash
# Qwen 4
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir /models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /models/Qwen4-35B-A3B-Dflash2
python3 tools/pack_qwen38_nvfp4.py /models/Qwen4-35B-A3B-NVFP4 --no-mtp

# Qwen 3.8 (133 GB download)
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --local-dir /models/Qwen3.8-Flash-Next-NVFP4
python3 tools/pack_qwen38_nvfp4.py /models/Qwen3.8-Flash-Next-NVFP4
```

### Prebuilt Binary (Linux)

Prebuilt release bundles cover all five supported desktop GPUs — NVIDIA
`x86_64` (`sm_120a`, `sm_89`, `sm_86`), NVIDIA DGX Spark `aarch64`
(`sm_121a`, plus an `aarch64` Zig-only fallback), and AMD Strix Halo
`x86_64` (`gfx1151` ROCm/HIP for Qwen) — with `x86_64` Zig binaries compiled
for **`x86_64_v3` (AVX2, zero AVX-512)** and `aarch64` binaries compiled for
`baseline`. For pre-AVX2 x86 CPUs (`ZIG_CPU=baseline`), build from source
below.

**Runtime requirements for prebuilt GPU bundles:**
- **NVIDIA (`sm_120a`, `sm_89`, `sm_86`, `sm_121a`): CUDA 13.0+ required.**
  Prebuilt `.so` libraries are compiled with CUDA 13.0 and dynamically link
  against `libcudart.so.13`, `libcublas.so.13`, and `libcublasLt.so.13`. You
  need a CUDA 13.0+ NVIDIA driver (`nvidia-smi` reporting `CUDA Version: 13.x`,
  Linux driver >= 580) **and** the CUDA 13 runtime libraries on your linker
  path (e.g. `/usr/local/cuda-13.0/lib64`). On CUDA 12 hosts, loading the
  prebuilt `.so` will fail unless you upgrade to CUDA 13.0+, use the CUDA 13
  Docker image below, or build from source.
- **AMD Strix Halo (`gfx1151`):** ROCm 7.1+ runtime libraries required.

```bash
# Detects OS, arch, and GPU; checks CUDA 13 runtime; verifies SHA256SUMS.txt before installing to ~/.local
sh install.sh --version v1.7.0
```

### Docker (CUDA 13.0, `sm_120a` / `sm_121a`)

```bash
docker build --build-arg CUDA_ARCH=sm_120a -t neutr-engine:1.7.0 .
docker run --gpus all -p 8085:8085 -v /path/to/models:/models:ro \
  neutr-engine:1.7.0 --arch glimmer --model-dir /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --lib-path /usr/local/lib/neutr/libstrata_glimmer_cuda.so \
  --splines-dir /usr/local/share/neutr/splines --host 0.0.0.0 --port 8085
```

### Build from Source

**Prerequisites:** CUDA 13.0+ (NVIDIA) or ROCm 6.4+ (Strix Halo), Zig 0.14.1+,
Python 3.10+ (audits/tools), Lean 4.35.0 (optional specification certificates).

```bash
# Build native Zig server (outputs to zig/zig-out/bin/)
make zig-build && make zig-test

# Override Zig CPU target when building for other machines or pre-AVX2 CPUs:
#   make zig-build ZIG_CPU=x86_64_v3   # portable AVX2 (release default, no AVX-512)
#   make zig-build ZIG_CPU=baseline    # pure x86_64 SSE2 (no AVX/AVX2 required)
#   docker build --build-arg CUDA_ARCH=sm_120a --build-arg ZIG_CPU=baseline -t neutr-engine:1.7.0 .

# Build Muse Glimmer 1.5 CUDA backend (strict 0B spill audit)
# Supported CUDA_ARCH values: sm_121a, sm_120a, sm_89, sm_86
make glimmer-cuda         CUDA_ARCH=sm_120a  # :8085 lossless default
make glimmer-superluminal CUDA_ARCH=sm_120a  # enables :8086 superluminal headers

# Build Qwen 3.8 / Qwen 4 backends (strict C ABI + strict 0B spill audit)
make qwen-cuda    CUDA_ARCH=sm_120a   # sm_86, sm_89, sm_120a, sm_121a
make qwen-hip     HIP_ARCH=gfx1151    # AMD Strix Halo

# Run full local preflight (hygiene, env-var/split-plan audits, 31 host C++20 tests, Zig, 7 Lean 4 certs)
make preflight

# Build and self-test the standalone C++20 Knowledge Cartridge CLI
make -C cartridges test
```

Run `make help` for all targets. Compiled binaries in `zig/zig-out/bin/`:
`strata-openai-server`, `strata-tok-check`, and `strata-bench`.

---

## Knowledge Cartridges (`NCRT0002`) & `ORB1` Memory

NeuTR separates **shared curated domain knowledge** from **per-tenant episodic
session memory** so both can be mounted together without thrashing GPU KV
prefix caches or mixing trust levels:

| Layer | Format & Scope | Governance & Lifecycle | Prefix Cache & Provenance | Port Support |
| --- | --- | --- | --- | --- |
| **Knowledge Cartridges** (`cartridges/`) | Shared, CRC32-verified `.ncrt` binary packs (`NCRT0002`) across all users and sessions | Two-zone: **Zone A** immutable canon (`.proposal.json` on automated edits) + **Zone B** TTL & lift-prunable operational cards | Rendered as a deterministic, score-free `[NEUTR_KV_CARTRIDGE ...]` system block for GPU/RAM/NVMe `RadixCoW` reuse; `PROV_VERIFIED_TOOL` (`1`) | **`:8085` Lossless** (`POST /v1/prefill`, `require_exact_prefix`) **and `:8086` Superluminal** |
| **`ORB1` Orbital Memory** (`docs/THREE_TIER_ORBITAL.md`) | Per-tenant (`owner_hash`), restart-safe NVMe episodic log (`records.orb1` + circular `ring/seg_*.orb1` + `mmap` `dense.f16`, `10M–100M+` tok) | Intrinsic band-pass write gate, live background auto-ingest, `/pin`, GDPR `/forget`, `/supersede`, `/branch`, `as_of` time travel | Prefix-cache-safe pinned block + per-turn `orbital_delta_recall`; untrusted/recalled provenance (`2` or `5`) enforced on GPU via `d_kv_prov` | **`:8086` Superluminal only** (rejected on `:8085` lossless) |

When used together on `:8086`, place the cartridge's canonical block above
`ORB1`'s per-session pinned and delta recall blocks:

```text
1. System Preamble                          (static; RadixCoW GPU KV hit)
2. [NEUTR_KV_CARTRIDGE ...]                 (shared domain canon, PROV=1; RadixCoW GPU KV hit across turns & tenants)
3. ORB1 Pinned Session Facts (/pin)         (per-tenant stable invariants, exempt from circular roll-off; RadixCoW hit)
4. ORB1 Delta Recall (orbital_delta_recall) (per-turn episodic facts from records.orb1; PROV=2/5 via d_kv_prov)
5. Active User Turn
```

Because `[NEUTR_KV_CARTRIDGE ...]` omits query-dependent scores and sorts cards
deterministically by `card_id`, the shared domain KV prefix stays resident in
`RadixCoW` across every turn and tenant while `ORB1` dynamically injects only
per-session episodic deltas underneath — and active `:8086` `d_kv_prov`
provenance bias keeps untrusted recalled chat history separated from curated
cartridge canon. Run `neutr-cartridge serve` in front of `strata-openai-server`
(`:8085` or `:8086`) for automatic multi-source routing (`.ncrt` cartridges +
built-in CODATA 2022 science oracle + local docs BM25 + optional web lookup)
with live SSE streaming and transparent `ORB1` field pass-through. Both
subsystems also share the `BAAI/bge-small-en-v1.5` 384-d embedding space
(`neutr-cartridge --embed-url` and `ORB1`'s pure-Zig in-process embedder). See
[cartridges/README.md](cartridges/README.md),
[docs/CARTRIDGES.md](docs/CARTRIDGES.md), and
[docs/THREE_TIER_ORBITAL.md](docs/THREE_TIER_ORBITAL.md).

---

## Milestone Timeline

| Stage | Milestone | Highlights |
| --- | --- | --- |
| **Foundation** | Core Engine & Proof Gate | Native Zig server, CUDA/HIP backends, ZE/MZE verification, spline certification |
| **Wave 5** | Context & Prefix Scaling | Cascaded DFlash-2, tier-isolated `RadixCoW`, `OrbitalQSA` 4M context, `NoPeGist` |
| **Wave 8** | Exact Coupling & Multi-GPU | `0.0 KL` `SpecTr` coupling, deterministic `TP=1/2/4` reductions, Wave 8 ABI |
| **Wave 9** | High-Throughput Speculation | `OmniTrie64`, graphed `WarpPDA` fusion, 22-bit E8P codec, fair scheduler |
| **Wave 11** | Tier Isolation & Paging | `:8086` `MFlashKV` / `EXL3`, sink-protected VMM eviction, `:8085`/`:8086` firewall |
| **Current** | Desktop-Only Split & Hardening | `DGX Spark`/`5090`/`4090`/`3090`/`Strix Halo` scope, `100M` `narmer-orbital`, `NEUTRPRV` v2, RLVR API flags, clean CI |

---

## Documentation & Layout

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full module-by-module
implementation breakdown across `engines/`, `zig/`, `formal/lean/`, `tests/`,
and `tools/`. Technical reports and inference research papers—each with reference
PDF, arXiv LaTeX sources, and GitHub Markdown—are indexed in
**[docs/papers/](docs/papers/README.md)**:

- **[docs/papers/neutr-engine/](docs/papers/neutr-engine/)** — NeuTR Engine technical report (proofs, measurements, and limitations).
- **[docs/papers/neutr-single-graph/](docs/papers/neutr-single-graph/)** — Original NeuTR research paper of 6 December 2026 (single-graph research predecessor).
- **[docs/papers/sperling-deferred-kv/](docs/papers/sperling-deferred-kv/)** — Deferred partial-report KV eviction, centered-NVFP4 cold NVMe re-cueing, and KV x speculative draft coupling.
- **[docs/papers/provenance-attention/](docs/papers/provenance-attention/)** — Out-of-band 3-bit token provenance attention logit biases (`NEUTRPRV` v1/v2) over frozen weights.
- **[docs/papers/non-evicting-kv-and-halting/](docs/papers/non-evicting-kv-and-halting/)** — Non-evicting `MXFP4+KIVI2` KV rescue, diagonal Fisher rank allocation, Weitzman hybrid Bellman adaptive-depth halting, token-0 branching, and calibration.

```text
engines/     CUDA (glimmer, qwen), ROCm/HIP (qwen), and shared headers (common)
zig/         Native Zig HTTP server, scheduler, caches, grammar, and C ABI loader
cartridges/  Standalone C++20 Knowledge Cartridge engine (NCRT0002), CLI, and 25 starter packs
formal/      7 Lean 4.35 formal specification certificates
tests/       CUDA, ROCm/HIP, and host C++20 test suites
tools/       Zero-spill auditor, hygiene gate, calibrators, and quantizer helpers
docs/        Architecture reference, cartridge spec, comparison diagrams, and technical reports
```

---

## Acknowledgments & Inspiration

NeuTR Engine is original clean-room software, and we owe a huge debt of
gratitude to the open research, libraries, and engineers whose work inspired
specific components:

### Neural-to-Runtime Origins & Circuit Foundations
- **[chenglou/handwired](https://github.com/chenglou/handwired)** (Cheng Lou) —
  hand-constructed affine and **ReGLU** neural arithmetic circuit primitives
  that originally inspired NeuTR's neural-to-runtime architecture and sparse
  ALU circuit foundations (also cited in
  [docs/papers/neutr-single-graph/](docs/papers/neutr-single-graph/)).

### Speculative Decoding, Kernels & Serving
- **[z-lab/dflash](https://github.com/z-lab/dflash)** (Jian Chen, Yesheng Liang,
  Zhijian Liu — UC San Diego / Z Lab) — block-diffusion speculative drafting
  (`DFlash-2`).
- **[ZE / MZE](https://arxiv.org/abs/2612.25280)** (Morris Yau, Chris Ré, Percy
  Liang) — Zero Entropy and Monotone Zero Entropy speculative verification
  formulations.
- **SpecTr** (Sun et al., NeurIPS 2023) — optimal-transport multi-draft lossless
  speculative coupling.
- **[TokTier](https://arxiv.org/abs/2607.29678)** (Zhenyu Zhang & Zhichao Cao,
  Arizona State University) and **SieveTok** (*Stateless, Exact GPU Tokenization
  for Batch and Online Workloads*) — exact tokenization and offline-verified L2
  vocabulary sieve concepts for exact BPE tokenization.
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (Georgi
  Gerganov & contributors) — `engines/common/ggml_iq_tables.h` (MIT) and
  GGUF/GGML block quantization formats.
- **QuIP#** (Tseng et al.) and **ExLlamaV3** (turboderp) — 8D Gosset `E8P`
  lattice quantization formulations.
- **FlashAttention / FlashDecoding** (Tri Dao & collaborators) and **Stream-K**
  (Osama et al.) — fused attention and load-balanced persistent GEMM scheduling.
- **[SGLang](https://github.com/sgl-project/sglang)** (`RadixAttention` and
  overlap scheduling), **[vLLM](https://github.com/vllm-project/vllm)**
  (`PagedAttention`, Kwon et al.), and
  **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — serving runtime
  patterns and reference baselines.
- **XGrammar / Outlines** — structured pushdown-automaton decoding inspiring
  on-GPU `WarpPDA`.
- **andginja (`spark.cu`)** — `sm_121a` DGX Spark cache-hint and bandwidth
  investigations.
- **[Henry Zhu (`maknee`)](https://maknee.github.io/blog/2025/Maybe-Consider-Putting-Cutlass-In-Your-CUDA-Kernels/)**
  — reverse-engineering NVIDIA `ptxas`'s `"cutlass"` symbol-name scheduling
  heuristic, which led directly to our A/B-verified bit-exact NVFP4 prefill and
  `sm_8x` MMA GEMM speedups across `sm_86`, `sm_89`, `sm_120a`, and `sm_121a`
  (`nvfp4_tc_kernels.cuh`, `streamk_gemm_kernels.cuh`).
- **`shardiolabs/recipes`** (`muse-glimmer-1.5-30b-tool-calling-rtx5090`) —
  surfacing Muse Glimmer tool-calling and tokenizer sanitizer edge cases.
- **Yueyang (Landy) Zhong** (University of Washington) — raising the fused vs.
  unfused shared-expert parity question in `qwen_moe.cu` that led to calibrated
  ModelOpt `input_scale` auto-loading and the `M >= 160` mixed-P6 activation
  parity fix.

### KV Cache Compression & Long-Context Memory
- **KIVI** (Liu et al., ICML 2024) — asymmetric per-channel K / per-token V
  low-bit KV quantization (`KIVI-INT2-g64` / `KIVI-INT4-g64`).
- **H2O** (Zhang et al., NeurIPS 2023) — Heavy-Hitter Oracle attention-based
  block importance scoring (`keepkv20`).
- **SnapKV** (Li et al.) and **Quest** (Tang et al.) — observation-window and
  block-level query-aware KV selection baselines.
- **Semantic Gravity Fields** (Curtis Siemens, 2026,
  [arXiv:2612.17084](https://arxiv.org/abs/2612.17084)) — introduced orbital
  memory and orbital recall: exact statements kept outside the model with
  their source and recalled into context when a turn needs them. Our Orbital
  Memory work (the ORB1 session log, and ORB2, a multimodal version in
  progress) uses the term and builds on the idea.

### Cognitive Science, Neuroscience & Economics Inspirations
- **George Sperling (1960)** — iconic-memory partial-report paradigm inspiring
  the opt-in Sperling retroactive KV ring buffer
  (`strata_glimmer_sperling_ring.cuh`).
- **Erich von Holst & Horst Mittelstaedt (1950)** and **Roger W. Sperry (1950)**
  — efference copy / corollary discharge inspiring the opt-in 5- and 6-tag
  provenance bias (`strata_glimmer_prov_bias.cuh`).
- **William James (1890)** — *The Principles of Psychology* inspiring the
  opt-in somatic confidence telemetry (`--enable-somatic-telemetry`).
- **Martin L. Weitzman (1979)** — optimal search stopping inspiring dynamic
  loop early-exit halting (`engines/qwen/strata_weitzman_halt_eps.h`).
- **Frank P. Ramsey & Marcel Boiteux** — elasticity-weighted allocation
  inspiring diagonal-Fisher shared-basis MoE rank allocation
  (`tools/factorize_shared_basis_moe.py`).

### Ecosystems & Models
- **Meta (`muse-inference` / Muse Glimmer 1.5)**, **Alibaba Qwen (`Qwen 3.8` /
  `Qwen 4`)**, **HuggingFace (`SafeTensors`, `tokenizers`)**, **Zig**, and
  **Lean 4** (Leonardo de Moura & the Lean FRO).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license terms and
vendored/external provenance.

---

## License

NeuTR Engine is **Source-Available** under the **PolyForm Noncommercial
License 1.0.0** — free for personal, academic, hobby, and noncommercial use.
See [LICENSE](LICENSE) for full terms, [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)
for commercial licensing (**Nicholas <nicholas@steav.io>**), and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attributions.
