# Changelog

All notable changes to **NeuTR Engine** are documented in this file.
This project uses [Semantic Versioning](https://semver.org/).

## [1.7.0] - 2026-12-29

### Added

- **Strict `0 B` PTX Register Spills Across All 4 NVIDIA Desktop Architectures (`sm_120a`, `sm_121a`, `sm_89`, `sm_86`, Qwen4 + Glimmer):**
  - Eliminated every remaining Qwen4 CUDA PTX register spill across `engines/common/quant/` (`quant_p5_bf16.cuh`, `quant_dispatch.cuh`, `quant_hc_combine.cuh`, `quant_gemm_nvfp4.cuh`, `quant_gemv_dp4a.cuh`, `quant_hc_mma_and_w4a16.cuh`, `quant_hc_up.cuh`, `quant_moe_dp4a_mma.cuh`, `quant_nvfp4_p6.cuh`), `engines/common/neutr_dist_comm.cuh`, `engines/common/neutr_nvfp4_precision_kernels.cuh`, and `engines/qwen/` while preserving hot-kernel SM occupancy (isolating `__launch_bounds__(W*32, 2)` strictly to spilling `GGML_F32 W>=8 BM>=5` instantiations and factoring shared-memory unions for `MoeShexpCombineCacheSmem` and `RouterBatchPhaseSmem`).
  - Promoted `engines/qwen/build_cuda.sh` (`DEFAULT_QWEN_MAX_SPILLS=0`), `Makefile`, `.github/workflows/ci.yml`, and all four `tools/spill_baselines/qwen_sm_{86,89,120a,121a}.json` baselines to **`STRATA_SPILL_AUDIT=strict`** (`0` spilling kernels, `0 B` max spill).
- **Exact Fractional Output Certification (`σ_𝒴`, `σ_𝒪`), Sharp `tanh(Δ/4)` Bound, Anytime Cold-Block Pull, Greedy Argmax Margin Gates, & 7th Lean 4.35 Formal Certificate (`:8086` Opt-In, Default OFF = Zero-Diff on `:8085`):**
  - Added header-only C++20/CUDA `engines/common/neutr_output_cert.hpp` and wired it into `engines/glimmer/strata_glimmer_selective_kv.cuh` (`GLIMMER_SELECTIVE_KV_OUTPUT_CERT=1`, `GLIMMER_SELECTIVE_KV_ANYTIME_PULLS`, `GLIMMER_SELECTIVE_KV_OUTPUT_EPS`): exact fractional support function `σ_𝒴(p)` via `O(|J| log |J|)` sorted threshold scan, additive multi-head Minkowski sum `σ_𝒪(p) = p^T b + sum_h σ_{𝒴_h}(W_h^T p)`, sharp Dobrushin `tanh(Δ/4)` softmax output bound, subspace-split IR+ortho RoPE key envelope (`engines/common/strata_ir_coherence.cuh`) with outward directed FP32 rounding, anytime incremental top-1..4 cold-block pulls before exact fallback, and fail-closed `NaN`/`+Inf`/OOB guards.
  - Wired exact greedy argmax certification (`max_{j != k} (σ_𝒪(w_j - w_k) + β_j - β_k) < 0`) into Glimmer Hyper-LMHead Tier B (`GLIMMER_HYPERLMHEAD_ARGMAX_CERT=1`), Qwen4 Hyper-LMHead (`STRATA_HYPERLMHEAD_ARGMAX_CERT=1`, `STRATA_HYPERLMHEAD_ARGMAX_PERT_RADIUS`), and Qwen4 Hyper-Loop (`STRATA_HYPERLOOP_ARGMAX_CERT=1`, `STRATA_HYPERLOOP_ARGMAX_WDN_BOUND`) strictly under `:8086` opt-in with `:8085` lossless firewall enforcement in `engines/qwen/qwen_loader.cu`.
  - Added **7th pure-`Init` Lean 4.35 formal certificate** (`formal/lean/NeuTRGlimmerOutputCert.lean`, `0 sorry`, `0 warnings`, standard axioms `[propext, Classical.choice, Quot.sound]` only, default `maxHeartbeats`), machine-checking `:8085` firewall isolation, fractional support `σ_𝒴(p)`, additive multi-head `σ_𝒪(p)`, iff greedy argmax preservation, sharp `tanh(Δ/4)` + 2-point sharpness witness, subspace-split IR+ortho key envelope, and anytime incremental pull monotonicity.
- **Local Cosine-Minimum `ORB1` Boundary Snap & Offline Hadamard W3/W4, Balanced SVD Residual, & Dead-Head Pruning with Closed-Form Ridge Repair:**
  - Upgraded `zig/src/ir_boundary_cut.zig` with symmetric local cosine-minimum boundary snapping (`ρ̄_{x*} + 1e-4 < ρ̄_x => x <- x*`) clamped cleanly to full sliding windows.
  - Added zero-dependency C++20 `engines/common/neutr_head_prune_ridge.hpp` and CLI subcommands (`head-prune-ridge`, `output-cert-eval`) in `tools/neutr_precision_cli.cpp`: fast Walsh-Hadamard W3/W4 quantization (`T = H D P`), scale-invariant balanced low-rank SVD residual (`F^T F == G G^T`) with certified residual spectral perturbation bound, and zero-retrain dead-head pruning with closed-form ridge repair and affine composition.
- **Reflexive Multi-Hop Hyper-Flash (`1x..4x` Bellman-Gated Tree-64 Cascade, `M64_SAM_EXTEND`, `PASTree`, & `"spec_draft_hint"` GPU SAM Seeding — `0.000000 KL`):**
  - Added `engines/glimmer/strata_glimmer_hyperflash.cuh` and `engines/glimmer/glimmer_hyperflash_policy.h`, implementing Bellman-gated 1x/2x/3x/4x speculative cascades (`GLIMMER_HYPERFLASH_MAX_HOPS=1..4`, default `2`), `M32`/`M64_SAM_EXTEND`, `PASTree` pairwise branch coupling, `%globaltimer` online latency EMA (non-shadowing until observed on matching mode tag), `kMaxFront=96` best-first frontier recycling, and `drafts_accepted <= drafts_offered` accounting across greedy and `T > 0` (`SPEC_SAMPLED_ZE`) verification.
  - Added `"spec_draft_hint"` request-level GPU shared-SAM seeding via a pinned-host bounce ring and parallel `<<<32,256>>>` 131,072-token ring ingest with `-1` boundary sentinels, unlocked Wave9 Burst-1 and SAM-bypass confidence (`0.99f`), and exposed `glimmer_get_hyperflash_stats` through C ABI (`engines/glimmer/glimmer_cabi.h`), `zig/src/cabi.zig`, and `zig/src/glimmer_server.zig` `/health` telemetry.
- **Hyper-Grammar (`0.000000 KL` Singleton Sentinel, Terminal Suffix / Forced-Run Splicing, & Glimmer `WarpPDA M=64`):**
  - Upgraded Glimmer `WarpPDA` speculative batch capacity from `M=16` to `M=64` (`kWarpPdaMaxM = 64` in `engines/glimmer/lmhead_0kl_turbo/`) so `Tree-64` and `M64_SAM_EXTEND` execute natively under constrained tool-calling grammars.
  - Added opt-in lossless deterministic forced-run / terminal-suffix splicing (`NEUTR_HYPER_GRAMMAR=1`, `NEUTR_HYPER_GRAMMAR_MAX_RUN=32`) and end-to-end Zig-to-CUDA/HIP zero-byte `MappedHost` mailbox singleton sentinels (`NEUTR_HYPER_GRAMMAR_SINGLETON=1`, `NEUTR_GM_MASK_SINGLETON_BASE = -3` encoding `row_idx = -(3 + forced_tok_id)` in `engines/common/neutr_grammar_mailbox.cuh` and `zig/src/grammar_mailbox_worker.zig`) to skip 25–31 KiB 1-hot bitmask DMA when `allowed == 1`.
- **Qwen4 Hyper-MoE, Hyper-Loop, & QSA Cold-Start Hardening (`engines/qwen/`):**
  - Added `engines/qwen/strata_qwen_hypermoe.cuh` with **Mode A (`0.000000 KL`)** `kGdnMaxPendS = 32` deferred GDN ring expansion + Coupon-Collector Bellman speculative tree-width controller (`STRATA_HYPERMOE_TREE_CTRL=1`, `STRATA_HYPERMOE_DRAM_BW_GBPS`, selecting `M* in {4, 8, 16, 24, 32}`) and **Mode B (opt-in `:8086`)** depth-aware router-mass expert pruning (`STRATA_HYPERMOE_MASS_EPS`, `STRATA_HYPERMOE_DEPTH_GAMMA`, `STRATA_HYPERMOE_MIN_K`) strictly restricted to the 24 audited safe middle GDN layers with safe `M==1` GGML dp4a negative-sentinel routing.
  - Added desktop-only `engines/qwen/strata_qwen_hyperloop.cuh` (`STRATA_HYPERLOOP=1`, `STRATA_HYPERLOOP_MAX_T`, `STRATA_HYPERLOOP_COST_LAMBDA`, `STRATA_HYPERLOOP_ULOOP`, `STRATA_HYPERLOOP_EARLY_TOPK`) implementing Bellman reflexive loop depth with single-horizon `{1, base_T}` selection, full-horizon prefill with unconditional confidence reset, zero-sync vectorized GPU bank propagation (`k_hyperloop_clone_gdn_S_slot`), hole-free multi-bank minimum pass floors, lockstep `M > 1` batch/verify halting, safety-capped U-Loop non-uniform suffix spans with anchored re-entry (`arXiv:2612.41726`), and LatentLoop early-visit MoE thinning (always full `K=8` on final pass).
  - Hardened Qwen4 QSA cold-start boundary handling in `engines/qwen/qwen_attn_gdn.cu` and `engines/qwen/qwen_runtime_impl.cuh`.
- **Desktop Coherence Suite (Opt-In `:8086`, Default OFF = Zero-Diff on `:8085`, `0 B` Spills across Qwen4 & Glimmer):**
  - Added shared zero-dependency IR-band & coherence primitives (`engines/common/strata_ir_coherence.cuh`, `tests/common/test_ir_coherence.cpp`, `441/441` ASan+UBSan checks) and pure-Zig semantic boundary segmentation (`zig/src/ir_boundary_cut.zig`).
  - **IR-Band Pre-RoPE QSA Scoring + Mean-Centering (`STRATA_QSA_IR_BAND=1`, `GLIMMER_QSA_IR_BAND=1`):** Restricts sparse block centroids to low-frequency Infrared RoPE + non-RoPE dimensions (`theta_j * (B - 1) < pi / 2`) with per-head mean centering (`k_qsa_score_decode_ir_band*_fp16`, `k_glimmer_qsa4m_update_head_mean_k`, `kQsa4MScoreIrCenteredBox`).
  - **Participation-Ratio Adaptive Top-K (`STRATA_QSA_PR_TOPK=1`, `GLIMMER_QSA_PR_TOPK=1`):** Dynamically scales sparse KV top-K from softmax effective support `PR(pi) = (sum pi_b)^2 / sum pi_b^2` (`k_eff = clip(ceil(gamma * PR), k_min, N_b)`) across Qwen4 QSA decode and Glimmer `QSA-4M` / `HyperPrefillQsa4M`.
  - **Zero-Embedder Pre-RoPE IR Boundary Cuts (`STRATA_ORB1_IR_CUT=1`, `STRATA_QSA_IR_CUT=1`):** Segments `ORB1` Era Compaction chunks (`zig/src/glimmer_orbital_sessions.zig`, `zig/src/orbital_routes.zig`, `zig/src/qwen_orbital_live.zig`) directly from sliding pre-RoPE IR key cosine similarity (`k_ir_key_window_cosine_fp16`) with zero external embedder calls.
  - **Training-Free Attention Lock vs. Mirror Monitor (`STRATA_HYPERLOOP_ATTN_MONITOR=1`):** Tracks robust Median/MAD attention Lock z-scores and forward/reverse Mirror symmetry on Qwen4 QSA blocks to escalate Hyper-Loop depth during repetition/echo stalls (`<0.3%` decode overhead).
- **Hyper-LMHead Dual-Tier Accelerator (`engines/glimmer/strata_glimmer_hyperlmhead.cuh`, `engines/qwen/strata_qwen_hyperlmhead.cuh`):**
  - **Tier A (`STRATA_HYPERLMHEAD_ZERO_MAT=1`, strictly `0.000000 KL`, `:8085` & `:8086` on Glimmer):** Zero-materialization `Tree-64` online SplitMix64 Exponential-Race ZE epilogue (bit-identical to Glimmer's canonical draft-target ZE coupling) with exact single-row fallback when `top_p`/`top_k`/`min_p` reaches rank 64 on an accepted-path node (`0 B` `[M, V]` `d_logits` DRAM traffic).
  - **Tier B (`STRATA_HYPERLMHEAD_TIERB=1` on Glimmer, `STRATA_HYPERLMHEAD_SHORTLIST=1` on Qwen4, `:8086` fast mode only):** Ancestral tree-walk `32K + 1K DynCtx` shortlist checking margin (`STRATA_HYPERLMHEAD_MARGIN`), LSE probability (`STRATA_HYPERLMHEAD_PTOP1`), and OOV guards strictly on accepted path rows with row-compacted complement fallback (`STRATA_HYPERLMHEAD_MAX_FB_ROWS`).
- **Hyper-Prefill Global NoPE Accelerator (`engines/glimmer/strata_glimmer_hyperprefill.cuh`):**
  - **Path 1 (`GLIMMER_HYPERPREFILL_MULTIQ32=1`, strictly `0.000000 KL`, `:8085` & `:8086`):** `MultiQ-32` (`8 warps/CTA`, `32 Q/CTA`) Global NoPE FlashAttention-2 prefill sharing each `Bc=64` NVFP4 KV tile across 32 Q tokens (`8x` Global KV DRAM traffic reduction, `32 KiB` SMEM).
  - **Path 2 (`GLIMMER_HYPERPREFILL_QSA4M=1`, `:8086` only):** Centroid-Radius Cauchy-Schwarz mass-certified `QSA-4M` sparse Global NoPE prefill preserving exact anchor sinks `[0..256)` and local window `[pos0-4096..pos0+M)`.
- **Hyper-Prefix VoI NVMe Prefetcher (`zig/src/`):**
  - Added opt-in lossless Hyper-Prefix (`NEUTR_HYPER_PREFIX_PREFETCH=1`) in `zig/src/nvme_prefix_cache.zig` and `zig/src/glimmer_server.zig`: Value-of-Information (VoI)-gated tool-turn `O_DIRECT` NVMe prefetch with bounded pinned staging (`1.5 GiB` cap), strict `1.25x` VMM headroom guard, and background `NTLK` staging.
- **1T-Lifetime Rolling Circular `ORB1` (`<= 100M` Hot Window) & Tier-3 Era Compaction (`:8086`, `zig/src/glimmer_orbital_*`, `docs/THREE_TIER_ORBITAL.md`):**
  - Added bounded circular era ring segments (`ring/seg_*.orb1`, `rolling_window_tokens <= 100M`, `rolling_segment_tokens <= 10M`) rolling over `1T+` total lifetime tokens via Tier-3 Era Chronicles (`era_chronicle.orb1`), `meta.bin` v3 (`256 B`), `ORB1` `REC_VERSION=2` (`u64 abs_end_tok` + `ERA_CHRONICLE` flag), `POST /v1/orbital/sessions/{id}/compact-era`, `GET /v1/orbital/sessions/{id}/eras`, full 64-bit `as_of_tokens`, per-owner segment isolation, pinned-fact preservation, and restart-safe CRC32 replay.
- **Qwen BF16 Split-K + Desktop Blackwell TMA Reduce, Hardware Green Context SM Quotas, & Reusable CUDA 13.5 Graph Compatibility (`engines/common/`):**
  - Wired `engines/common/strata_blackwell_tma_splitk.cuh` into Qwen `engines/common/quant/quant_dispatch.cuh` (`STRATA_TMA_SPLITK_REDUCE=1` for desktop Blackwell `sm_120a`/`sm_121a` 1-wave 2-D TMA reduce with automatic deterministic two-stage fallback on `sm_86`/`sm_89` or under `STRATA_DETERMINISTIC=1`, and `=2` for explicit deterministic two-stage Split-K).
  - Wired `engines/common/strata_locality_domain_compat.cuh` (`ProcessSmQuotaPartitioner` with `create_aux_stream` and `effective_sms`, controlled by `STRATA_SM_QUOTA_*` and `STRATA_LOCALITY_DOMAIN_ID`) across Glimmer and Qwen engine streams for hardware-isolated Green Context SM quotas.
  - Added reusable CUDA 12.4/13.0/13.5 conditional and parameterized graph compatibility helpers (`engines/common/cuda_cond_graph_compat.cuh`, including `ParameterizedOverlayGraphController` and `graph_add_memcpy_batch_1d_compat`), verified in `tests/common/test_param_graph_locality.cu`.
- **NVFP4 Precision Recovery, Looped/Speculative Decoding Primitives, & Offline Planning CLI (`engines/common/`, `tools/neutr_precision_cli.cpp`):**
  - Added zero-dependency header-only `engines/common/neutr_nvfp4_precision.hpp` + CUDA kernels `engines/common/neutr_nvfp4_precision_kernels.cuh` (`ResServe` M-Ext/K-Ext/ResAttn `arXiv:2611.08713`, `FlipQuant` `16x64` E2M1/E0M3 MixFP4 `arXiv:2611.18769`, `SpliceGEMM` sparse BF16 hot-channel compensation `arXiv:2611.04887`, exact OCP E2M1/E0M3/UE4M3/FourOverSix codecs) with opt-in live raw `GGML_NVFP4` dispatch via `STRATA_RESSERVE_MEXT=1` in `engines/common/quant/quant_dispatch.cuh`.
  - Added zero-dependency `engines/common/neutr_loop_spec.hpp` (`U-Loop+EARS`, `LatentLoop`, `LoopKV`, `LoopVQ`, `PASTree`, `DraftPort`, `DSpine2+SpecDiag`) and standalone offline calibration/planning CLI `tools/neutr_precision_cli.cpp`.
- **Host C++20 & CUDA Test Coverage:**
  - Added `tests/common/test_output_cert.cpp` (`8/8` suites), `tests/common/test_head_prune_ridge.cpp` (`1,133` checks), `tests/common/test_ir_coherence.cpp` (`2,375` checks), `tests/qwen/test_qwen_hyper_suite.cpp` (`784` checks), `tests/glimmer/test_glimmer_hyper_suite.cpp` (`2,186` checks), `tests/common/test_nvfp4_precision.{cpp,cu}`, `tests/common/test_loop_spec.cpp`, `tests/common/test_blackwell_tma_splitk.cu`, `tests/common/test_param_graph_locality.cu`, and `tests/glimmer/test_hyperflash.cu`, wired into `Makefile` (`31` host C++20 checks, `7` Lean 4.35 certs) and `.github/workflows/ci.yml` (host + 4-arch strict `0 B` CUDA matrix + `tests/qwen/test_moe_input_scales.py`).

### Verified (`v1.7.0` Strict `0 B` 4-Arch CUDA 13.0 Matrix, Max-Watt 4-GPU Benchmarks, `unsafe_excess = 0.0`, `needle = PASS` Everywhere)

- **Multi-Architecture Strict `0 B` Spill Audits & Real-GPU Tests (`sm_120a`, `sm_121a`, `sm_89`, `sm_86`, CUDA 13.0.1 `V13.0.88`):**
  - Glimmer CUDA default (`STRATA_SPILL_AUDIT=strict`): **`0` spills / `0 B`** across all 4 arches (`1,350` kernels/arch, `79/79` C ABI exports).
  - Glimmer CUDA superluminal (`STRATA_SPILL_AUDIT=strict`): **`0` spills / `0 B`** across all 4 arches (`1,539` kernels/arch, `79/79` C ABI exports).
  - Qwen4 CUDA (`STRATA_SPILL_AUDIT=strict`): **`0` spills / `0 B`** across all 4 arches (`2,734` kernels on `sm_120a`/`sm_121a`, `2,706` kernels on `sm_89`/`sm_86`, `0` NVCC device warnings, `148/148` C ABI exports; `22,436/22,436` total kernel instantiations across all 12 builds at `0 B`).
  - Same-host 600W/600W RTX 5090 `0 B` Qwen4 spill-elimination parity A/B: raw decode `182.6 -> 182.9 tok/s` (`+0.13%`), prose `285.2 -> 313.9 tok/s` (`+10.08%`), math `444.2 -> 487.6 tok/s` (`+9.77%`), back-to-back 5-run `prefill_2k` `16.73K -> 16.97K tok/s` (`+1.38%`), `unsafe_excess = 0.0`, `needle 1/1 PASS`.
  - 4-arch `nvcc -std=c++20 -x cu` fatbin verification of `test_output_cert.cpp` (`8/8` suites), `test_ir_coherence.cpp` (`2,375/2,375`), and live GPU `score_ir_ortho_envelope_f32` directed-rounding boundary smoke: **PASS (`0` warnings)**.
  - `tests/common/test_nvfp4_precision.cu` (ResServe `NMSE 0.0296 -> 0.0155`, SpliceGEMM `0.0041`) and `tests/common/test_param_graph_locality.cu` (`499/499` checks, `0` failures) verified on all 4 architectures, plus live Green Context SM quotas (`STRATA_SM_QUOTA_PCT=50`: `88/170 SMs` on RTX 5090, `24/48 SMs` on GB10).
- **Muse Glimmer 1.5 30B NVFP4 (`:8085` Lossless + DFlash-2, `prefix_cache_hits = 0`, `5/5` valid tool calls & `1/1` needle PASS, matched max-watt TDP):**
  - RTX 5090 (`sm_120a`, 600W/600W): Prose **282.3** · Code **347.5** · Math **564.2** · Tool **799.5** · JSON **1,130.3** · Raw **97.8 tok/s** · Prefill 1K **9.00K** · Prefill 8K **9.88K tok/s** · TTFT Prose **47.8 ms** (opt-in `:8086` Hyper-Suite: Prose **286.3** · Tool **807.5** · JSON **1,138.6** · Prefill 8K **9.98K** · Zero-Mat `T=0.7` **237.6 tok/s** · Hyper-Grammar **513.3 tok/s** `5/5` PASS)
  - RTX 4090 (`sm_89`, 600W/600W, peak `457.5 W`, `0` slowdowns): Prose **153.0** (`+18.0%` vs `v1.6.0`) · Code **171.1** (`+23.2%`) · Math **314.9** (`+25.5%`) · Tool **377.5** (`+16.7%`) · JSON **598.3** (`+21.8%`) · Raw **58.7 tok/s** · Prefill 1K **3.11K** (`+45.9%`) · Prefill 8K **3.84K tok/s** (`+44.9%`) · TTFT Prose **101.8 ms** (`-28.7%`) · Needle **204.4 tok/s** (`+52.8%`)
  - RTX 3090 (`sm_86`, 430W/520W, peak `428.7 W`, max `51.2°C`, `0` slowdowns): Prose **141.0** (`+5.4%` vs `v1.6.0`) · Code **145.3** · Math **248.1** (`+5.5%`) · Tool **321.3** (`+1.4%`) · JSON **490.6** (`+1.8%`) · Raw **51.9 tok/s** · Prefill 1K **1.67K** (`+2.6%`) · Prefill 8K **1.89K tok/s** (`+0.9%`) · TTFT Prose **173.9 ms** · Needle **303.7 tok/s**
  - DGX Spark GB10 (`sm_121a`, UMA SoC): Prose **53.2** · Code **58.3** · Math **89.8** · Tool **114.0** · JSON **174.8** · Raw **16.3 tok/s** · Prefill 1K **2.45K** · Prefill 8K **2.73K tok/s** (opt-in `:8086`: Math **101.0** `+12.5%` · Prefill 1K **2.74K** `+12.2%`)
- **Qwen4-35B-A3B-NVFP4 (`:8085` Lossless + DFlash-2, `prefix_cache_hits = 0`, `1/1` 2K needle PASS, matched max-watt TDP):**
  - RTX 5090 (`sm_120a`, 600W/600W, `all_in_vram`): Raw **182.2** · Prose **309.8** · Code **485.2** · Math **498.6** · Needle **569.9 tok/s** · Prefill 2K **16.33K tok/s** · TTFT **24.3 ms** (opt-in `:8086` Hyper-Suite: Math **514.5** `+3.2%` · Prefill 2K **17.25K** `+5.7%` · TTFT **23.2 ms**)
  - RTX 4090 (`sm_89`, 600W/600W, `strata_tiered_cache`, `0` slowdowns): Raw **110.2** (`+17.2%` vs `v1.6.0`) · Prose **167.6** (`+169.2%`) · Code **274.0** (`+331.4%`) · Math **318.6** (`+251.9%`) · Needle **231.9 tok/s** (`+412.7%`) · Prefill 2K **2.02K tok/s** · TTFT **71.3 ms**
  - RTX 3090 (`sm_86`, 430W/520W, `strata_tiered_cache`, `0` slowdowns): Raw **91.0** (`+3.9%` vs `v1.6.0`) · Prose **131.9** (`+14.6%`) · Code **185.4** (`+42.5%`) · Math **194.2** (`+8.3%`) · Needle **173.1 tok/s** (`+13.3%`) · Prefill 2K **1.20K tok/s** (`+64.4%`) · TTFT **102.1 ms** (`-32.2%`)
  - DGX Spark GB10 (`sm_121a`, `all_in_vram`): Raw **40.2** · Prose **66.9** · Code **113.4** · Math **110.6** · Needle **103.6 tok/s** · Prefill 2K **4.16K tok/s** · TTFT **101.4 ms** (opt-in `:8086` Hyper-Suite: Code **122.1** `+7.7%` · Prefill 2K **4.67K** `+12.2%` · Needle **157.6 tok/s** `+52.1%`)
- **Looped Qwen4 Knowledge (`n=30`) & Reasoning (`n=15`) Non-Regression Ablation & Desktop Coherence Smoke (RTX 5090 600W/600W, `T=0.0`, `unsafe_excess = 0.0`):**
  - Unlooped `T=1` (`:8085`): **30/30 (100.0%)** Knowledge · **14/15 (93.3%)** Reasoning · **283.6 tok/s**
  - Fixed Looped `T=2` (`:8085 --loop-pack`): **30/30 (100.0%)** Knowledge · **14/15 (93.3%)** Reasoning · **213.1 tok/s** (zero collapse)
  - Fixed Looped `T=3` (`:8085 --loop-pack`): **30/30 (100.0%)** Knowledge · **14/15 (93.3%)** Reasoning · **158.1 tok/s** (zero collapse)
  - `STRATA_HYPERLOOP=1` Clean (`:8086`, `T=2`, `ULOOP=0, EARLY_TOPK=8`, `lenient_eps=0`): **30/30 (100.0%)** Knowledge · **14/15 (93.3%)** Reasoning (**100% item-for-item parity with `base_t2`**) · **233.5 tok/s** (**`+9.6%`** vs fixed `T=2`)
  - `STRATA_HYPERLOOP=1` + `STRATA_HYPERLOOP_ATTN_MONITOR=1` (`:8086`, `T=2`, `ULOOP=0, EARLY_TOPK=8`): **30/30 (100.0%)** Knowledge · **14/15 (93.3%)** Reasoning · **232.8 tok/s** (**`+9.3%`** vs fixed `T=2`, `<0.3%` monitor overhead)
  - `STRATA_HYPERLOOP=1` Clean (`:8086`, `T=3`, `ULOOP=0, EARLY_TOPK=8`): **30/30 (100.0%)** Knowledge · **14/15 (93.3%)** Reasoning · **167.1 tok/s** (`+5.7%` sustained / **`+27.3%`** reasoning decode tok/s vs fixed `T=3`)
  - `STRATA_HYPERLOOP=1` Default (`:8086`, `T=2`, `ULOOP=1, EARLY_TOPK=4`): **28/30 (93.3%)** Knowledge · **14/15 (93.3%)** Reasoning · **225.7 tok/s** (`+5.9%` vs fixed `T=2`)
  - Live `:8086` Desktop Coherence Suite smoke (`STRATA_QSA_IR_BAND=1`, `STRATA_QSA_PR_TOPK=1`, `STRATA_QSA_IR_CUT=1` / `GLIMMER_QSA_IR_BAND=1`, `GLIMMER_QSA_PR_TOPK=1`, `STRATA_ORB1_IR_CUT=1`): **PASS** on both Qwen4 (`4,353`-tok needle) and Glimmer (`4,235`-tok needle + tool call) with `unsafe_excess = 0.0` and default-OFF `:8085` parity verified.

## [1.6.0] - 2026-12-27

### Added

- **Standalone C++20 Knowledge Cartridge Engine (`NCRT0002`), Multi-Source Smart Router Proxy (`neutr-cartridge serve`), & 25 Starter Packs (`:8085` Lossless & `:8086` Superluminal):**
  - Added zero-dependency C++20 Knowledge Cartridge runtime and CLI (`cartridges/include/neutr_cartridge.hpp`, `neutr_knowledge_router.hpp`, `neutr_cartridge_json.hpp`, `neutr_cartridge_http.hpp`, `cartridges/src/neutr_cartridge_cli.cpp`) with CRC32-verified binary `.ncrt` packs (`NCRT0002`), two-zone governance (**Zone A** immutable canon staging `.proposal.json` on automated edits unless `--allow-zone-a-write` is explicitly passed; **Zone B** TTL & lift-prunable operational cards), hybrid lexical + dense (`BAAI/bge-small-en-v1.5` 384-d) recall, and deterministic score-free `[NEUTR_KV_CARTRIDGE ...]` system-block rendering for cross-turn and cross-tenant GPU/RAM/NVMe `RadixCoW` prefix reuse (`prewarm-kv` via `POST /v1/prefill` + `require_exact_prefix`).
  - Added multi-source `KnowledgeRouter` and drop-in OpenAI-compatible proxy (`neutr-cartridge serve`) fusing `.ncrt` cartridges, a built-in CODATA 2022 science oracle, local docs BM25, and optional web lookup with live SSE streaming and transparent `ORB1` session-field pass-through.
  - Shipped 25 curated starter packs (`cartridges/packs/*.json`) spanning STEM, systems, math, and founder operations, plus comprehensive composition docs showing how shared Knowledge Cartridges (`PROV_VERIFIED_TOOL`) layer above per-tenant `:8086` `ORB1` Orbital Memory (`cartridges/README.md`, `docs/CARTRIDGES.md`, `README.md`).
  - Hardened parser, locking, and safety boundaries: dense embedding preservation on `--no-embed` repacks, exact `prewarm-kv`/`serve` `RadixCoW` prefix match, path traversal guards, POSIX `flock` (`ScopedDirLocks`) concurrency protection, UTF-8/closing-tag-safe truncation, strict RFC 8259 JSON & IPv6 URL parsing, `238` host C++20 unit checks (`tests/common/test_neutr_cartridge.cpp`), and end-to-end `make -C cartridges test` CI verification.
- **Cross-Arch `ptxas` `"cutlass"` Prefill & `sm_8x` MMA Scheduling (`sm_86`, `sm_89`, `sm_120a`, `sm_121a`, `0 B` Spills, Bit-Exact):**
  - *Thanks to **Henry Zhu (`maknee`)** for reverse-engineering NVIDIA `ptxas`'s `"cutlass"` symbol-name scheduling heuristic.*
  - Ran interleaved baseline vs. `_cutlass` A/B benchmarks across all four supported NVIDIA desktop GPUs (`RTX 5090 sm_120a`, `DGX Spark GB10 sm_121a`, `RTX 4090 sm_89`, `RTX 3090 sm_86`, CUDA 13.0) with strict `0 B` register-spill verification and enabled `_cutlass` strictly on verified net winners (`engines/glimmer/nvfp4_tc/`, `engines/glimmer/streamk_gemm/`, `engines/glimmer/tp/`):
    - `k_nvfp4_w4a16_prefill_128x128_cutlass`: **`+0.7%..+1.5%`** (RTX 5090), **`+3.5%..+4.8%`** (GB10), **`+0.9%..+6.5%`** (RTX 4090), **`+6.1%..+16.9%`** (RTX 3090).
    - `k_nvfp4_w4a4_prefill_128x128_cutlass`: **`+1.1%..+2.7%`** (`+24 TF`, RTX 5090), **`+1.6%..+4.0%`** (GB10).
    - `k_nvfp4_w4a4_gate_up_swiglu_prefill_cutlass`: **`+1.3%..+2.5%`** (`+23 TF`, RTX 5090), **`+0.9%..+3.5%`** (GB10).
    - `k_nvfp4_w4a16_bf16_mma_mb_cutlass` (`M=5..16`, runtime-dispatched to `sm_8x` only): **`+4.0%..+5.6%`** (RTX 4090), **`+5.5%..+6.2%`** (RTX 3090); Blackwell (`sm_12x`) remains on the plain kernel to avoid a `-1.4%..-2.0%` GB10 regression.
    - Roofline probes: `k_probe_fp4_mma_tflops_cutlass` (**`+7.9%`**, `+137 TF` on RTX 5090) and `k_probe_bf16_mma_tflops_cutlass` (**`+5.1%`** RTX 4090, **`+4.8%`** RTX 3090).
  - Bandwidth-bound decode and 128-register-capped kernels remain untouched where A/B measurements were flat or negative.
- **Native Exact BF16 Fused Greedy `lm_head` & Zero-Sync On-GPU `WHILE` CUDA Graph Loop (`lm_qt=30`, `0.000000 KL`, `0 B` Spills):**
  - Added lossless exact BF16 fused greedy `lm_head` kernels (`k_lm_head_bf16_vec_m13` for `M=1..3` streaming `ld_global_evict_first_u4`, `k_lm_head_bf16_fused_greedy` for `M>=4` using 2-stage `cp.async` XOR-swizzled SMEM + BF16 Tensor Core `mma_m16n8k16_bf16 -> FP32`, and `dispatch_lm_head_bf16_fused_greedy` feeding `k_lm_head_fused_greedy_stage2`) in `engines/qwen/strata_lossless_kernels.cuh` and `engines/qwen/qwen_lmhead.cu` — keeping target `eng->lm_head` 100% unquantized BF16 (zero `d_logits` DRAM traffic and zero cuBLAS inside `WHILE`).
  - Enabled `GGML_BF16` (`qtype=30`) `lm_head` checkpoints (such as `nvidia/Qwen4-35B-A3B-NVFP4`) natively inside `StrataSpecDevLoop::run_burst()`, `run_burst_batch()`, and `enqueue_sparse_verify()` (`engines/qwen/strata_spec_devloop.cuh`), quantized only the draft-side 98,304-row shortlist (`lm_head_mtp_short`, `384 MiB -> 109.5 MiB` NVFP4) in `engines/qwen/qwen_loader.cu` to unlock overlapped drafting, and added `CUDA_R_16BF` cuBLAS warmup.
  - Verified `0` spill regressions across all 4 CUDA architectures (`sm_120a` `6` improved, `sm_121a` `6` improved, `sm_89` `16` improved, `sm_86` `12` improved; all `14/14` `k_lm_head_bf16*` instantiations `STACK:0 LOCAL:0`), `4/4` bit-exact fused vs. unfused parity (`M=1` and `WHILE`), and **`+16.1%` Code (`537.3 tok/s`) / `+20.9%` Math (`448.7 tok/s`) / `+34.2%` Needle (`561.8 tok/s`)** on RTX 5090 plus **`+23.1%` Math (`123.3 tok/s`)** on DGX Spark GB10.
- **Runtime Looped-Transformer Halting Admin API (`GET`/`POST /v1/admin/loop_halt_eps`) & `/health` Telemetry:**
  - Added admin-authenticated `GET`/`POST /v1/admin/loop_halt_eps` in `zig/src/admin_routes.zig` and `zig/src/engine.zig` (`strata_set_loop_halt_eps_schedule` C-ABI hook) allowing runtime updates and inspection of per-pass Weitzman halting thresholds (`halt_eps[0..7]`) with startup state synchronization and `/health` `loop_pack.halt_eps_enabled` / `halt_eps_by_pass` reporting.

### Fixed

- **Permanent Qwen4 & Muse Glimmer 1.5 CUDA Graph Capture Hardening (`engines/qwen/`, `engines/glimmer/`, `zig/`):**
  - Eliminated concurrent `/health` stream-capture invalidation (`cudaErrorStreamCaptureInvalidated`) by caching HyperDrive, Orbital C2C, and Glimmer telemetry snapshots on the owning GPU scheduler thread outside capture so HTTP `/health` worker threads never call `cudaMemcpyAsync` or `cudaStreamSynchronize` on an actively capturing compute stream.
  - Switched engine compute streams to `cudaStreamNonBlocking`, pre-warmed `cublas_s2` before graph capture, isolated `copy_stream` shared-expert scratch (`disp_cublas` / `disp_fp16_w` / `disp_fp16_x`), deduplicated `ev_sh_cur` fork/join guards, guarded Stream-K L2 attributes and `cudaFuncSetAttribute` carveouts against active capture, fixed `lmhead_0kl_turbo` capture-abort double-free, and added graceful eager fallback on any capture/instantiation failure.
  - Verified live on RTX 5090 (`sm_120a`) under a `20 req/s` × `10 s` concurrent `/health` capture hammer (`200/200` HTTP 200, `max=1.35 ms`, `0` crashes, `unsafe_excess=0.0`).
- **Qwen4 `>= 80`-SM GDN `v4_s4` Silent Early-Return for `sb > 16` (`engines/qwen/qwen_attn_gdn.cu`):**
  - Removed the stray `sb > kMaxVerifyM` early return in `k_gdn_recurrence_batch_seqs_v4_s4` (matching `v4_s2`, as all `kMaxVerifyM`-sized shared arrays in `v4_s4` are already guarded by `pre_splines`, `do_defer_now`, and `sb <= kMaxVerifyM`). Fixes silent skipping of all 30 GDN layers during `WIDE_VERIFY_32/64` suffix bursts (`sb = 18..64`) and ragged batch prefills (`16 < len < 64`) on RTX 5090 / 4090 / 3090, restoring 100% bit-exact parity (`needle 3/3 PASS`, `unsafe_excess = 0.0`) and reducing `sm_120a` spilling kernels (`0` regressions, `6` improved).
- **ROCm/HIP 7.1.1 (`gfx1151`) Capture Compatibility (`engines/common/strata_gpu_compat.cuh`):**
  - Added `using cudaStreamCaptureMode = hipStreamCaptureMode;` so capture-hardened Qwen dense/HC kernels compile cleanly under ROCm/HIP 7.1.1 (`gfx1151`).

### Verified (`v1.6.0` Max-Watt Multi-GPU Benchmarks, `unsafe_excess = 0.0`, `needle = PASS` Everywhere)

- **Muse Glimmer 1.5 30B NVFP4 (`:8085` Lossless + DFlash-2, `0 B` spills across all 4 archs, `5/5` valid tool calls):**
  - RTX 5090 (`sm_120a`, 600W): Prose **270.1** · Code **321.5** · Math **531.8** · Tool **762.9** · JSON **1,143.2** · Raw **97.5 tok/s** · Prefill 8K **9.60K tok/s**
  - RTX 4090 (`sm_89`, 600W): Prose **129.6** · Code **138.9** · Math **250.9** · Tool **323.6** · JSON **491.4** · Raw **58.2 tok/s** · Prefill 8K **2.65K tok/s**
  - RTX 3090 (`sm_86`, 420W): Prose **133.8** · Code **147.4** · Math **235.2** · Tool **317.0** · JSON **481.7** · Raw **51.5 tok/s** · Prefill 8K **1.88K tok/s**
  - DGX Spark GB10 (`sm_121a`, UMA): Prose **53.9** · Code **53.4** · Math **97.2** · Tool **119.8** · JSON **175.9** · Raw **16.4 tok/s** · Prefill 8K **2.78K tok/s**
- **Qwen4-35B-A3B-NVFP4 (`:8085` Lossless + DFlash-2 + native exact BF16 `lm_head` on-GPU `WHILE`, `0` spill regressions across all 4 archs, `needle PASS` 4/4):**
  - RTX 5090 (`sm_120a`, 600W, `all_in_vram`, `WHILE lm_qt=30`): Raw **177.3** · Prose **294.6** · Code **537.3** · Math **448.7** · Needle **561.8 tok/s** · Prefill 2K **14.87K tok/s** · TTFT **28.4 ms**
  - DGX Spark GB10 (`sm_121a`, `all_in_vram`, `WHILE lm_qt=30`): Raw **41.6** · Prose **68.0** · Code **109.3** · Math **123.3** · Needle **125.9 tok/s** · Prefill 2K **4.62K tok/s** · TTFT **96.5 ms**
  - RTX 3090 (`sm_86`, 420W, `strata_tiered_cache`): Raw **87.6** · Prose **115.2** · Code **130.1** · Math **179.4** · Needle **152.8 tok/s** · Prefill 2K **732 tok/s** · TTFT **150.6 ms**
  - RTX 4090 (`sm_89`, 600W, `strata_tiered_cache`): Raw **94.1** · Prose **62.3** · Code **63.5** · Math **90.5** · Needle **45.2 tok/s** · Prefill 2K **2.31K tok/s** · TTFT **58.8 ms**

### Documentation

- Added high-level `What's New (v1.3 -> v1.6)` table and max-watt 4-GPU `v1.6.0` benchmark tables to `README.md`, plus **[chenglou/handwired](https://github.com/chenglou/handwired)** (Cheng Lou — affine and ReGLU neural arithmetic circuit foundations) and **Henry Zhu (`maknee`)** to Acknowledgments, the 4-GPU `ptxas` A/B benchmark table, and the Knowledge Cartridges + `ORB1` integration guide.

## [1.5.1] - 2026-12-27

### Added

- **Bit-Exact Lossless GPU KV & Recurrent-State Compression (`NTLK`, `:8085` Lossless & `:8086`, `0.000000 KL`):**
  - Added GPU/host lossless KV and GDN recurrent-state codec (`engines/common/neutr_lossless_kv_codec_gpu.cu`, `neutr_lossless_kv_codec.cuh`, `neutr_lossless_kv_codec_host.hpp`, `neutr_green_ctx.cuh`) using 64-pivot low-rank FP32 matrix prediction, zigzag bit-packing, 2-warp interleaved 12-bit rANS32 coding, XOR shared-memory swizzle, coalesced `uint4` transfers, wave-streamed scratch (`<= 32 MiB`) for large prefix payloads, GPU-side IEEE CRC32 verification, and optional CUDA 13 Green Context SM partitioning (`--lossless-kv-compression auto|gpu|cpu|off`).
  - Wired into Qwen4 (`strata_kv_checkpoint.cuh`) and Muse Glimmer 1.5 (`glimmer_flash_cabi_ops.cuh`) Tier-3 NVMe prefix checkpoints (`GLMRPFX4` / `QWN4PFX5`) with zero-bounce `encode_gpu_gathered` and `/health` + `/metrics` codec telemetry (`0` CRC errors verified across `sm_120a`, `sm_89`, and `sm_86`, achieving `1.30x-1.44x` exact compression and `4.9x-5.4x` faster 136 MiB Glimmer export on RTX 5090).
- **Async Mid-Graph Arbitrary Grammar Delivery (`MappedHost` Mailbox) at Full `W > 1` (`:8085` Lossless & `:8086`):**
  - Added pure-Zig arbitrary grammar engines (`zig/src/grammar_cfg.zig`, `grammar_regex.zig`, `grammar_json_schema.zig`, `grammar_request.zig`, `grammar_mailbox_worker.zig`) and shared GPU/host lock-free mailbox (`engines/common/neutr_grammar_mailbox.cuh`) supporting JSON Schema, regular expressions, and Lark context-free grammars across speculative verify windows up to `W=64` (`--async-grammar auto|on|off`).
  - Added literal-to-regex boundary first-byte & expected-terminal DFA fast-paths, compile-time `allowed_bytes` fast-reject, zero-alloc Earley summary hashing, per-lane state-key and host-RAM shadow mask dedup, 25 ms hot-spin with `PR_SET_TIMERSLACK`, 150 ms per-lane budget cap, fail-closed timeout enforcement, and a 64-entry LRU `CompiledGrammarCache`.
- **Fail-Closed `require_exact_prefix=true` Request Guard (`POST /v1/chat/completions`, `POST /v1/messages`):**
  - Returns HTTP `409 Conflict` instead of silently recomputing when a client mutates a prompt prefix or passes a mismatched `parent_prefix_id` with `require_exact_prefix: true`, across both OpenAI and Anthropic endpoints on Qwen4 and Muse Glimmer 1.5.
- **Calibrated ModelOpt MoE `input_scale` Auto-Loading on Blackwell NVFP4 Prefill:**
  - *Thanks to **Yueyang (Landy) Zhong** (University of Washington) for raising the fused vs. unfused shared-expert parity question in `qwen_moe.cu` that prompted this investigation.*
  - `tools/pack_qwen38_nvfp4.py` now persists per-expert ModelOpt `input_scale` (`s2 = amax / 2688.0`) in `<cache_dir>/moe_input_scales.bin` (~41 KiB), and `engines/qwen/qwen_runtime_impl.cuh` auto-loads it on startup (with zero-repack `pread` auto-discovery from parent Hugging Face safetensors shards for existing caches, opt-out via `STRATA_NO_MOE_INPUT_SCALE=1`).
  - Eliminates Layer 0-12 17x scale underflow (`0.00744` vs `0.125`) and Layer 39 9.5x clipping (`1.1905` vs `0.125`) with zero spill regressions across `sm_86`, `sm_89`, `sm_120a`, and `sm_121a`, delivering `1.20x` faster cold `M=2048` prefill TTFT on RTX 5090 (`172.1 ms` vs `206.3 ms` W4A16).

### Fixed

- **Qwen4 `v1.5.0` RTX 5090 startup `unsafe_excess=inf` crash on partial mixed-P6 layers (`qwen_moe.cu`):** Guarded mixed-P6 `M=1` entry on `has_mixed_p6_gu_l && has_mixed_p6_dn_l` and `use_moe_bf16` on `!has_mixed_p6_dn_l` so `120/120` Planar-P6 MoE slabs boot cleanly on RTX 5090 with zero environment workarounds.
- **Qwen4 `M >= 12` shared-expert `skip_sh` stale `d_fp16_x` bug (`qwen_dense_hc.cu`):** Removed the unsafe `M >= 12` clause from `skip_sh` so BF16 shared experts no longer read unpopulated `d_fp16_x` buffers during `M = 12..16` speculative verification when Planar-P5 routers read FP32 `d_mixed` directly.
- **Qwen4 24 GiB tiered-cache (`exec_mode != 0`) and `--no-graphs` conditional devloop capture crash (`strata_spec_devloop.cuh`):** Guarded `StrataSpecDevLoop::init` and `SparseSelfSpecState::ensure_init` on `use_cuda_graph`, `exec_mode == 0`, and `ep_graph_safe()`, fixing the `operation not permitted on an event last recorded in a capturing stream` crash on RTX 4090 and RTX 3090 running Qwen4 + DFlash-2 in `strata_tiered_cache` mode.
- **Qwen4 `M >= 160` mixed-P6 MoE activation parity & determinism (`qwen_moe.cu`):** Capped mixed-P6 routed MoE slabs to `moe_prefill_mode <= 1` (`act_f32` entry-indexed end-to-end) across all dispatch sites.
- **Qwen4 `--no-suffix-lookup --dflash2-dir` rollback guard (`qwen_devloop.cu`):** Guarded `cuda_spec_decode_stream` on non-null GDN backup buffers.
- **Fail-closed Qwen `sleep(level=2)` (`qwen_runtime_impl.cuh`):** `POST /v1/sleep` with `level=2` on Qwen4 now fails closed with HTTP `500` until disk-reload wake is implemented so `/v1/wake_up` cannot remap uninitialized VRAM.
- **Muse Glimmer Token-0 async grammar masking & prefix-save sync (`glimmer_server.zig`, `glimmer_flash_cabi_ops.cuh`):** Fixed Token-0 masking across all 4 prefill paths (`maskLogitsSync` + `advanceDirectSync`) and async tail sync ordering before NTLK codec export.
- **Opt-in `STRATA_FAST_ROUTER=1` guard (`qwen_moe.cu`):** Added missing `L.ffn_gate_inp.p5_bf16_active == 0u` check.

### Changed

- **Runtime & Graph Cache Optimizations:** Added CUDA graph LRU caps on Glimmer and Qwen, `WarpPdaMaskCache`, Qwen4 `LINE_STRIP` shadow suffix cue, `O(1)` `PrefixCache` fast-reject, and zero-copy `PAGE_ALIGN` NVMe promotion.
- **Multi-Architecture Live Verification (`unsafe_excess = 0.0`, `needle = True` everywhere):**
  - `benchmarks/run_suite.sh` on RTX 4090 (`sm_89`): Qwen4-35B-A3B M=1 AR **154.2 tok/s** / DFlash-2 **228.0 tok/s** (`--max-context 8192 --max-slots 1`, tiered cache); Muse Glimmer 1.5 30B M=1 AR **59.3 tok/s** / DFlash-2 **141.8 tok/s**.
  - `benchmarks/run_suite.sh` on RTX 3090 (`sm_86`): Qwen4-35B-A3B M=1 AR **44.3 tok/s** / DFlash-2 **58.5 tok/s** (`--max-context 8192 --max-slots 1`, tiered cache); Muse Glimmer 1.5 30B M=1 AR **49.8 tok/s** / DFlash-2 **116.1 tok/s**.
  - Full v1.5.1 feature suite (`5/5` valid async grammars, `0` timeouts, `0` NTLK CRC errors, `409` exact-prefix guards, VMM sleep/wake) verified live on RTX 5090 (`sm_120a`), RTX 4090 (`sm_89`), and RTX 3090 (`sm_86`), with strict `0 B` spills across 1,276 Glimmer kernels and `0` spill regressions (`5`/`16`/`12` kernels improved) on Qwen4.

## [1.5.0] - 2026-12-26

### Added

- **Lossless Shadow Suffix (Lazy JSON-Escaped, Unified-Diff & Line-Strip Views) + Polynomial Numeric Drafter + Adaptive `W=16/32/64` Escalation (`:8085` Lossless & `:8086`, `0 B` extra VRAM, `0.000000 KL`):**
  - Added header-only C++17/C++20 `engines/common/neutr_shadow_suffix.h`, pure-Zig mirror `zig/src/shadow_suffix.zig`, and host C++20 unit suite `tests/common/test_shadow_suffix.cpp` (128K incremental SAM + `O(1)` cursor continuation, lazy JSON-escaped / unified-diff / line-number-stripped shadow views 100% dormant on plain prose, degree `0..3` finite-difference numeric progression drafter, non-wasteful `WideVerifyPolicy` `>=18/22` for `W=32` & `>=36/42` for `W=64`, and bijective SplitMix64 Exponential-Race sampler).
  - **Muse Glimmer 1.5:** Enabled PCIe and WarpPDA Grace coherent mailbox polling by default (`NEUTR_DISABLE_GRACE_POLL` opt-out); added additive `GraceFlags` (`WIDE_32`, `WIDE_64`, `FROM_CURSOR`, `SHADOW_VIEW`, `NUMERIC_PROG`, preserving 320 B `GlimmerMailboxChannel` layout); wired `WideVerifyPolicy` and a sibling `IF(h_ver64)` branch into the CascadeDF2 conditional CUDA Graph (`spec_devloop_runner.cuh`, `spec_devloop_kernels.cuh`); removed the `K=15` poll clamp on `SPEC_GREEDY_TREE64` and updated `W=64` context-edge & DynCtx guards.
  - **Qwen4:** Added `strata_slot_set_cpu_suffix_hints_ex` (up to 63 tokens + metadata), per-slot `ShadowSuffixDrafter`, and host-orchestrated `B=1` `W=32/64` wide target verify reusing existing `kMaxBatchVerM=256` buffers (`STRATA_WIDE_VERIFY=1`).
- **Exact Exponential-Race (`T > 0`) Lossless Sampled Speculative Verification (`0.000000 KL`):**
  - **Muse Glimmer 1.5:** Unlocked `CascadeDF2` (`W=32`) and added a 0B-spill 2-stage `W=64` pruned Gumbel-Max / Exponential-Race verifier (`k_glimmer_verify_tree64_ze_*`, bit-exact with `glimmer_okc::gumbel_noise_f64`) on `:8085 SAFE` at `T > 0`.
  - **Qwen4:** Removed the `!req.needs_sampling` CPU suffix hint gate in `zig/src/engine.zig` and wired `neutr_spec::exp_race_draw` into `cuda_slot_spec_step_batch` and `W=32/64` wide verify keyed on immutable `(req_seed, abs_pos)` (`STRATA_EXP_RACE_SPEC=1`).
- **Qwen4 `sm_120` 9th-Route Shared-Expert Fusion (`NVFP4_SH9`):**
  - Default-enabled `B32MoeShexpDesc` 9th-route shared-expert fusion on `sm_120` (`STRATA_NO_B32_FUSE_SHEXP=1` kill-switch) and closed the `M=1` mixed-P6 (3/40 outlier layers) and `M=2..7` (`strata_moe_tc_min_m` -> `4` on `sm_120`) unfused shared-expert gaps with zero `__global__` kernel modifications and zero spill regressions across all 4 CUDA architectures.
- **Zero-Recapture VMM GPU Sleep & Wake (`POST /v1/sleep`, `POST /v1/wake_up`, `--sleep-on-idle`, `--sleep-level`):**
  - Added `StrataVmmSlab` and `StrataVmmArena` in `engines/common/strata_vmm_kv.cuh` (CUDA + ROCm HIP), wrapped Qwen4 weight slabs (`d_backbone`, `d_experts`, `d_mtp_weights`) + VMM KV pools and Glimmer VMM KV/prefix pools, and exported `glimmer_sleep` / `glimmer_wake_up` / `glimmer_is_sleeping` and `strata_sleep` / `strata_wake_up` / `strata_is_sleeping` unmapping physical VRAM while preserving virtual addresses and captured CUDA/HIP graphs (zero graph recapture on wake).
  - Wired `POST /v1/sleep?level=1|2`, `POST /v1/wake_up`, `--sleep-on-idle <sec>` (`NEUTR_SLEEP_ON_IDLE_SEC`), `--sleep-level <1|2>` (`NEUTR_SLEEP_LEVEL`), automatic wake-on-request, `/health` sleep state fields, and Prometheus `neutr_gpu_sleeping` / `neutr_gpu_sleep_total` across both Glimmer and Qwen servers.
- **Agentic Zero-Decode Streaming Prefill (`POST`/`DELETE /v1/prefill`), Full-Prompt-Hit Zero-Layer `Resume`, & Grammar-Only Tool Subsetting (`allowed_tools`):**
  - **Zero-Layer Exact-Hit `Resume`:** Captures the final pre-LM-head hidden vector (13 KiB BF16 in Glimmer `GLMRPFX3`, 64 KiB FP32 in Qwen) plus unconstrained greedy `cached_argmax_tok` on every prefill chunk; exact length-`N` prefix hits execute **0 transformer layers** (Tier A cached argmax -> 0 LM-head; Tier B `glimmer_slot_resume_lm_head` / `strata_resume_lm_head` -> 1-row LM-head with full WarpPDA, sampling, and logprobs).
  - **Zero-Decode Streaming Prefill:** Added `POST /v1/prefill`, `DELETE /v1/prefill`, `max_tokens: 0` / `prefill_only: true`, and `ephemeral: true` (evict-first, skip NVMe offload) across both servers so agentic post-tool prefill overlaps with local tool execution.
  - **Grammar-Only Tool Subsetting (`allowed_tools`):** Stops mutating token-0 `tools`/`system` prompts across `allowed_tools` and `tool_choice` changes for 100% KV prefix reuse; enforces callable tool subsets strictly in Glimmer WarpPDA (`.required_subset` & `.auto_subset`, including `/v1/messages`) and Qwen `ToolGrammarState` (`.free_or_tool_call` + permanent `<tool_call>` ban on empty subset) with defense-in-depth post-parse filtering in `glimmer_template.zig` and `tokenizer.zig`.

## [1.4.1] - 2026-12-26

### Fixed

- **Live GPU `--selective-kv` dispatch (`:8086` Superluminal only; landed post-`v1.4.0` in PR #10, first shipped in `v1.4.1`):** Wired `engines/glimmer/strata_glimmer_selective_kv.cuh` into Glimmer `:8086` single-GPU `full-vmm` linear decode/verify (`M=1..16`, non-tree, non-deterministic, provenance bias off) with live zero-spill GPU block summaries, Top-`p` + rotating Round-Robin cold selection, exact Edmundson-Madansky KL certification + inline per-head fail-closed exact fallback, prefix-restore / tree-compaction rebuilds, and live GPU telemetry (`/health` + Prometheus `strata_selective_kv_*`), verified `0 B` spills across `sm_86`, `sm_89`, `sm_120a`, and `sm_121a`.
- **Release workflow `SIGPIPE` (`exit 141`) fix (PR #11):** Avoided early-exit `nm -D ... | grep -q` under `set -euo pipefail` in `.github/workflows/release.yml` so `linux-x86_64-sm_120a` and `linux-aarch64-sm_121a` release builds publish reliably.

### Documentation

- **CUDA 13.0+ runtime requirements & `install.sh` preflight (landed post-`v1.4.0` in PR #9, first shipped in `v1.4.1`):** Documented CUDA 13.0+ driver (`>= 580`) and runtime library requirements (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`) in `README.md` and added POSIX runtime detection in `install.sh`.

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
