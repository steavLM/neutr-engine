<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Runtime Environment Variable Inventory (`STRATA_*` / `NEUTR_*` / `GLIMMER_*`)

Runtime `STRATA_*`, `NEUTR_*`, and `GLIMMER_*` environment variable inventory (enforced in CI via `tools/audit_env_vars.py --strict-macros --check-docs docs/ENV_VARS.md`). Locations and reference counts are synced directly from `engines/qwen/`, `engines/glimmer/`, `engines/common/`, and `zig/src/`.

## Summary

- **Total documented runtime variables:** **805** (`651` `STRATA_*`, `142` `NEUTR_*`, `12` `GLIMMER_*`)
- **Directly scanned by `tools/audit_env_vars.py`:** **789** unique variables (**1304** references across **286** source files)
- **Wrapper-only & indirect/table-driven keys:** **16** (11 local typed wrappers + 5 indirect/table-driven keys)
- **Safety classes:** each entry is classified into one of four tiers:
  - `lossless`: preserves strict `0.000000 KL` / exact parity or configures server/path plumbing.
  - `perf-tuning`: alters kernel dispatch, tiling, or kill-switches; parity must be verified per toggle.
  - `debug`: logging, profiling, dumps, tracing, or parity assertions.
  - `experimental`: opt-in / `:8086`-only / lossy / prototype paths (e.g., PHOTON, KIVI-2, MFlashKV, LoopD, Sperling, Narmer, SpecDec++ lenient modes, sparse MoE).

## Consolidation Plan (`qwen_config.h` / `glimmer_config.h`)

Per `AGENTS.md` Section 4, runtime configuration should be parsed **once** at engine creation into typed POD structs rather than read via scattered `getenv()` calls and `static const bool` lazy-init lambdas inside per-layer or per-step launch sites:

- **`engines/qwen/qwen_config.h`:** consolidates core Qwen 3.8 / Qwen 4 runtime toggles (currently dispersed across `qwen_loader.cu`, `qwen_attn_gdn.cu`, `qwen_moe.cu`, `qwen_dense_hc.cu`, `qwen_devloop.cu`, `qwen_runtime_impl.cuh`, `strata_dflash2.cuh`, `strata_spec_devloop.cuh`, `strata_mix1_tc_prefill.cuh`, `strata_hyperdrive_*.cuh`, `strata_sampled_spec_turbo.cuh`, and `strata_loop*.cuh`) into a parsed-once `QwenEngineConfig` with single-line JSON echo. Remaining toggles from this inventory should migrate incrementally into `QwenEngineConfig`.
- **`engines/glimmer/glimmer_config.h`:** holds compile-time architecture constants and the zero-dependency JSON parser for `config.json`. Extend it with a `GlimmerRuntimeConfig` struct populated once in engine init (absorbing `parse_env_bool` / `resolve_*_env` calls across `engines/glimmer/`).
- **`zig/src/server_http_common.zig`:** absorb server/CLI/port/auth/cache env vars and align CLI flags across `main.zig` and `glimmer_server.zig`.
- **Static enforcement (`tools/audit_env_vars.py`):** gates CI so all runtime `STRATA_*` / `NEUTR_*` / `GLIMMER_*` variables remain documented with exact live definitions and safety classes.
- **Note on helper unification:** several duplicate env-parsing helpers currently exist (`hd_parse_env_{int,float}`, `sst_parse_env_{int,float}`, `parse_env_{bool,int}`, `galaxy_env_is_one`, `parseEnv{Bool,Float,I32,Shortlist}`, `envFlagTruthy`). Replace them with one shared helper per language.

## Subsystem Breakdown

| Subsystem | Count | `STRATA_*` | `NEUTR_*` | `GLIMMER_*` |
|---|---:|---:|---:|---:|
| [Loader/Quant](#loaderquant) | 21 | 19 | 2 | 0 |
| [Dense/HC](#densehc) | 61 | 31 | 30 | 0 |
| [MoE](#moe) | 68 | 61 | 7 | 0 |
| [Attention/GDN/QSA](#attentiongdnqsa) | 90 | 61 | 29 | 0 |
| [LM-Head/CertSkip](#lm-headcertskip) | 31 | 22 | 9 | 0 |
| [DFlash-2/DevLoop](#dflash-2devloop) | 167 | 144 | 23 | 0 |
| [Zig Server](#zig-server) | 41 | 30 | 11 | 0 |
| [Debug/Profile](#debugprofile) | 15 | 9 | 6 | 0 |
| [AMD HIP](#amd-hip) | 82 | 82 | 0 | 0 |
| [Additional Runtime Variables](#additional-runtime-variables-synced-with-auditenvvarspy---check-docs) | 131 | 112 | 10 | 9 |
| [V16 Runtime Tuning Keys](#v16-runtime-tuning-keys-lossless-0000000-kl) | 22 | 22 | 0 | 0 |
| [V17 Runtime Tuning Keys](#v17-runtime-tuning-keys-lossless-0000000-kl) | 49 | 37 | 11 | 1 |
| [V17 Hyper Subsystem Runtime Keys](#v17-hyper-subsystem-runtime-keys) | 22 | 16 | 4 | 2 |
| [Indirect / Table-Driven Keys](#indirect-table-driven-keys-not-literal-in-getenv) | 5 | 5 | 0 | 0 |
| **Total** | **805** | **651** | **142** | **12** |

## Loader/Quant

Total: **21** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_PLE_CACHE_MB` | `512` | `lossless` | 3 | `engines/qwen/qwen_loader.cu:2089` |
| `NEUTR_PLE_IO` | `false` | `perf-tuning` | 4 | `engines/qwen/qwen_loader.cu:2085` |
| `STRATA_DENSE_NVFP4_MMA_MIN_M` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3952` |
| `STRATA_FORCE_HYBRID_F16_M8` | `0 (off)` | `perf-tuning` | 2 | `engines/common/quant/quant_moe_dispatch.cuh:68` |
| `STRATA_FP4_ACT_PREFILL` | `0 (off; preset="1" for superluminal/singularity)` | `perf-tuning` | 8 | `engines/common/quant/quant_ptx_helpers.cuh:1131` |
| `STRATA_FP8_HC` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2476` |
| `STRATA_HC_NVFP4` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2214` |
| `STRATA_NO_CP2_CAP` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/common/quant/quant_ptx_helpers.cuh:675` |
| `STRATA_NO_DENSE_P6` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:3609` |
| `STRATA_NO_FP4_PREFILL` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/common/quant/quant_ptx_helpers.cuh:1126` |
| `STRATA_NO_NVFP4_P6` | `0 (enabled; 1 disables)` | `perf-tuning` | 4 | `engines/qwen/qwen_loader.cu:1156` |
| `STRATA_NVFP4_MMA_MIN_M` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3948` |
| `STRATA_QUANT_HC_Q8` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2464` |
| `STRATA_SKIP_PREWARM` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:6411` |
| `STRATA_TRACK_TAIL` | `0 (off)` | `perf-tuning` | 1 | `engines/common/neutr_splines.cuh:238` |
| `STRATA_V125_MIXED_NV_S2` | `0.0625f` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:3880` |
| `STRATA_V134_FP8_PREFILL` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2145` |
| `STRATA_V135_LT_NVFP4` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2151` |
| `STRATA_VISION_DYNAMIC` | `0 (off)` | `perf-tuning` | 3 | `engines/qwen/qwen_runtime_impl.cuh:3101` |
| `STRATA_W2_VMAP_PATH` | `unset (path)` | `experimental` | 2 | `engines/qwen/qwen_runtime_impl.cuh:1484` |
| `STRATA_W3_FP4_PREFILL` | `2` | `experimental` | 1 | `engines/qwen/strata_w3_kernels.cuh:4893` |

## Dense/HC

Total: **61** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_5090_DOWN_FINE` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/streamk_gemm/streamk_gemm_ptx.cuh:46` |
| `NEUTR_5090_DROP_DEAD_F16` | `1 (on)` | `experimental` | 3 | `engines/glimmer/glimmer_flash_forward.cuh:368` |
| `NEUTR_5090_M1_SPLITS` | `1 (on)` | `perf-tuning` | 2 | `engines/glimmer/glimmer_flash_forward.cuh:1959` |
| `NEUTR_GB10_SK_S2` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/streamk_gemm/streamk_gemm_ptx.cuh:25` |
| `NEUTR_L2_PERSIST_MB` | `0` | `perf-tuning` | 2 | `engines/glimmer/glimmer_device_profile.cuh:186` |
| `NEUTR_P2P_GPU_SYNC` | `1 (on)` | `perf-tuning` | 1 | `engines/common/neutr_dist_comm.cuh:386` |
| `NEUTR_PF_FAST_P8_OCC3` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_prefill_fast.cuh:362` |
| `NEUTR_SK_W4A4_M1_MULT` | `3` | `perf-tuning` | 2 | `engines/glimmer/streamk_gemm/streamk_gemm_dispatch.cuh:331` |
| `NEUTR_SK_W4A4_MB` | `0 (off)` | `perf-tuning` | 3 | `engines/glimmer/glimmer_flash_forward.cuh:1023` |
| `NEUTR_SK_W4A4_MB_MAX_M` | `16` | `perf-tuning` | 3 | `engines/glimmer/glimmer_flash_forward.cuh:1027` |
| `NEUTR_SM120_CUBLASLT_MLP` *(helper)* | `0 (false)` | `perf-tuning` | 2 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:66` |
| `NEUTR_SM120_WS_MB` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/cublaslt_nvfp4/cublaslt_nvfp4_primitives.cuh:15` |
| `NEUTR_SM86_DOWN_SK3` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_sm8x_peak.cuh:2480` |
| `NEUTR_SM86_INCTA_SK_MB` | `-1` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_sm8x_peak.cuh:2466` |
| `NEUTR_SM86_STRIDE4` | `-1` | `perf-tuning` | 1 | `engines/glimmer/nvfp4_tc/nvfp4_tc_types.cuh:167` |
| `NEUTR_SM8X_INCTA_SK` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_sm8x_peak.cuh:2491` |
| `NEUTR_SM8X_PF_STAGES` | `2` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_sm8x_peak.cuh:2508` |
| `NEUTR_TMA_GATEUP_KSPLIT` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/tma_fast/tma_fast_dispatch.cuh:452` |
| `NEUTR_TMA_GATEUP_M1_MULT` | `2` | `perf-tuning` | 1 | `engines/glimmer/glimmer_device_profile.cuh:133` |
| `NEUTR_TMA_GATEUP_M1_S4` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/tma_fast/tma_fast_dispatch.cuh:447` |
| `NEUTR_TMA_GATEUP_MULT` | `0` | `perf-tuning` | 1 | `engines/glimmer/glimmer_device_profile.cuh:122` |
| `NEUTR_TMA_W4A4_3CTA` | `1` | `perf-tuning` | 1 | `engines/glimmer/glimmer_device_profile.cuh:93` |
| `NEUTR_TP_AR_BF16` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1734` |
| `NEUTR_TP_AR_CTAS_LARGE` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1743` |
| `NEUTR_TP_AR_CTAS_SMALL` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1739` |
| `NEUTR_TP_AR_FP32` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1735` |
| `NEUTR_TP_LOCAL_DYN_A4` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_engine.cuh:430` |
| `NEUTR_TP_SHARP_CTAS` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1937` |
| `NEUTR_TP_SHARP_L3` | `-1` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1929` |
| `NEUTR_USE_NCCL` | `0 (off)` | `perf-tuning` | 1 | `engines/common/neutr_dist_comm.cuh:392` |
| `STRATA_DENSE_INT8` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:2977` |
| `STRATA_DET_PREFILL_MAX_M` | `1024` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:3046` |
| `STRATA_DR_BAL_SMALL` | `1 (on)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:755` |
| `STRATA_DR_P6_V2_NOBA` | `0 (off)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:908` |
| `STRATA_GB10_UNBLOCK_SK` | `1 (on)` | `perf-tuning` | 2 | `engines/glimmer/glimmer_flash_forward.cuh:547` |
| `STRATA_GLIMMER_NO_WAVE8` | `0 (enabled; 1 disables)` | `lossless` | 1 | `engines/glimmer/glimmer_flash_wave8_rt.cuh:101` |
| `STRATA_GLIMMER_ROOFLINE_CALIB` | `unset (auto)` | `lossless` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:1326` |
| `STRATA_GLIMMER_WAVE8_FLAGS` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_wave8_rt.cuh:107` |
| `STRATA_HC_RES_BF16` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2117` |
| `STRATA_HC_S8_MMA` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2135` |
| `STRATA_HC_SP` | `0` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:1129` |
| `STRATA_HC_UP_CHUNK` | `512` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:3854` |
| `STRATA_M9_HC` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/strata_blackwell_moonshot.cuh:270` |
| `STRATA_NO_BF16_P5` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:3752` |
| `STRATA_NO_FUSED_BF16_HC` | `0 (enabled; 1 disables)` | `perf-tuning` | 6 | `engines/qwen/qwen_attn_gdn.cu:12671` |
| `STRATA_NO_HYPERDRIVE` | `0 (enabled; 1 disables)` | `perf-tuning` | 7 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2300` |
| `STRATA_NO_M9_HC` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_blackwell_moonshot.cuh:269` |
| `STRATA_NO_SPLITV_PASS2` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/qwen_engine_state.cuh:1114` |
| `STRATA_NO_SW2V` | `0 (enabled; 1 disables)` | `perf-tuning` | 6 | `engines/qwen/qwen_runtime_impl.cuh:1500` |
| `STRATA_NO_W8_HC` | `0 (enabled; 1 disables)` | `perf-tuning` | 4 | `engines/qwen/qwen_dense_hc.cu:2075` |
| `STRATA_NO_WIDE_HC_COMBINE` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:949` |
| `STRATA_PF_DOUBLE_F16` | `1 (on)` | `perf-tuning` | 2 | `engines/glimmer/glimmer_flash_forward.cuh:331` |
| `STRATA_PF_FAST` | `1 (on)` | `perf-tuning` | 2 | `engines/glimmer/glimmer_flash_forward.cuh:327` |
| `STRATA_PREFILL_DENSE_NV_MIN_M` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3956` |
| `STRATA_V123_HC_FUSED_INJ` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2114` |
| `STRATA_V124_PREFILL` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2123` |
| `STRATA_V125_FUSED_HC_UP` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2132` |
| `STRATA_V135_LT_MASK` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2154` |
| `STRATA_W3_FC2_S4` | `1 (on)` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:3043` |
| `STRATA_W8_HC_CP2` | `0 (off)` | `perf-tuning` | 4 | `engines/qwen/qwen_dense_hc.cu:2506` |
| `STRATA_WIDE_HC_COMBINE` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:950` |

## MoE

Total: **68** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_5090_GU_FUSED_KS2` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/tma_fast/tma_fast_dispatch.cuh:456` |
| `NEUTR_CPU_MOE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:5561` |
| `NEUTR_CPU_MOE_MAX_M` | `32` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:5567` |
| `NEUTR_CPU_MOE_PIN` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_qwen38_cpu_moe.h:265` |
| `NEUTR_CPU_MOE_PROMO_CAP` | `32` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:5568` |
| `NEUTR_CPU_MOE_THREADS` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_qwen38_cpu_moe.h:256` |
| `NEUTR_QWEN_MOE_M1_FINE` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_nvfp4_p6.cuh:3604` |
| `STRATA_B32_DOWN_PERS_COLD1` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:407` |
| `STRATA_B32_MOE_TC` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:250` |
| `STRATA_B32_MOE_TC_PREFILL` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:266` |
| `STRATA_B32_RAW_GU_MIXED_P6` | `false` (default OFF) | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:504` |
| `STRATA_B32_TC_MIN_CNT` | `3` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:223` |
| `STRATA_CP2_DN_MULT` | `-1` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:682` |
| `STRATA_CP2_GU_MULT` | `-1` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:678` |
| `STRATA_FAST_ROUTER` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:4395` |
| `STRATA_FUSE_ROUTER_GROUP` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:602` |
| `STRATA_GLIMMER_MIX1` | `unset (auto)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:752` |
| `STRATA_HYPERDRIVE` | `unset (auto)` | `experimental` | 2 | `engines/qwen/strata_hyperdrive_sparsity.cuh:285` |
| `STRATA_HYPERDRIVE_PRESET` | `preset=cfg.tier.asStrZ()` | `experimental` | 7 | `engines/qwen/strata_hyperdrive_sparsity.cuh:283` |
| `STRATA_MIX1` *(helper)* | `0 (off)` | `experimental` | 1 | `zig/src/glimmer_server.zig:851` |
| `STRATA_MIX1_TC_MIN_AVG_CNT` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_mix1_tc_prefill.cuh:1028` |
| `STRATA_MIX1_TC_MIN_AVG_CNT_DOWN` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_mix1_tc_prefill.cuh:1043` |
| `STRATA_MIX1_TC_MIN_AVG_CNT_GU` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_mix1_tc_prefill.cuh:1036` |
| `STRATA_MIX1_TC_MIN_M` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_mix1_tc_prefill.cuh:1024` |
| `STRATA_MIX1_TC_PREROT_MIN_M` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_mix1_tc_prefill.cuh:1047` |
| `STRATA_MIX1_TC_USE_DEVICE_DISPATCH` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_mix1_tc_prefill.cuh:1051` |
| `STRATA_MOE_ATOMIC_M1` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3960` |
| `STRATA_MOE_BF16_ACC` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2120` |
| `STRATA_MOE_CACHE` | `unset (path)` | `lossless` | 1 | `engines/qwen/qwen_loader.cu:1276` |
| `STRATA_MOE_CACHE_PATH` | `unset (path)` | `lossless` | 1 | `engines/qwen/qwen_loader.cu:1281` |
| `STRATA_MOE_EVICT_FIRST` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1115` |
| `STRATA_MOE_F16_MIN_CNT` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3969` |
| `STRATA_MOE_GRP_TILE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2138` |
| `STRATA_MOE_HYBRID_FP4` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3966` |
| `STRATA_MOE_MASS_TAU` | `preset=cfg.moe_mass_tau` | `experimental` | 11 | `engines/qwen/qwen_loader.cu:2161` |
| `STRATA_MOE_MASS_THRESH` | `preset=cfg.moe_mass_tau` | `experimental` | 9 | `engines/qwen/qwen_loader.cu:2164` |
| `STRATA_MOE_MAX_K` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2172` |
| `STRATA_MOE_MIN_K` | `preset=cfg.moe_min_k` | `experimental` | 7 | `engines/qwen/qwen_loader.cu:2168` |
| `STRATA_MOE_MIX1` | `unset (auto)` | `experimental` | 1 | `engines/qwen/qwen_loader.cu:5425` |
| `STRATA_MOE_PRUNE_ALL` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2176` |
| `STRATA_MOE_QUANT` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2185` |
| `STRATA_MOE_SINGLETON_EPS` | `0.0f` | `perf-tuning` | 3 | `engines/qwen/qwen_moe.cu:4405` |
| `STRATA_MOE_SINGLETON_KEEP` | `4` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:4870` |
| `STRATA_MOE_SKIP_COUNT` | `preset=cfg.moe_skip_count` | `experimental` | 6 | `engines/qwen/strata_hyperdrive_sparsity.cuh:331` |
| `STRATA_MOE_SKIP_MASK` | `unset (auto)` | `experimental` | 2 | `engines/qwen/strata_hyperdrive_sparsity.cuh:327` |
| `STRATA_MOE_SKIP_SHEXP_SCALE` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_hyperdrive_sparsity.cuh:340` |
| `STRATA_MOE_TC_MIN_M` | `8` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1062` |
| `STRATA_MOE_UNION_BETA` | `unset (auto)` | `experimental` | 2 | `engines/qwen/qwen_loader.cu:2246` |
| `STRATA_MOE_UNION_BUDGET` | `preset=uz` | `experimental` | 9 | `engines/qwen/qwen_loader.cu:2238` |
| `STRATA_MOE_UNION_CAP` | `unset (auto)` | `experimental` | 5 | `engines/qwen/qwen_loader.cu:2235` |
| `STRATA_MOE_UNION_KEEP` | `unset (auto)` | `experimental` | 2 | `engines/qwen/qwen_loader.cu:2242` |
| `STRATA_MOE_UNION_STRICT` | `0 (off)` | `lossless` | 2 | `engines/qwen/qwen_devloop.cu:1385` |
| `STRATA_NO_B32_MOE_TC` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:248` |
| `STRATA_NO_FUSE_ROUTER_GROUP` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:601` |
| `STRATA_NO_MIX1_TC` | `0 (enabled; 1 disables)` | `experimental` | 1 | `engines/qwen/strata_mix1_tc_prefill.cuh:1021` |
| `STRATA_NO_MOE_EVICT_FIRST` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1114` |
| `STRATA_NO_ROUTER_TOPK_FUSE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:4399` |
| `STRATA_NO_W8_MOE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/common/quant/quant_nvfp4_p6.cuh:3596` |
| `STRATA_PREFILL_TOP_K` | `preset=cfg.moe_prefill_k` | `experimental` | 6 | `engines/qwen/strata_hyperdrive_sparsity.cuh:308` |
| `STRATA_ROUTER_TOPK_FUSE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:4400` |
| `STRATA_SBM_MOE` | `unset (auto)` | `experimental` | 1 | `engines/qwen/qwen_loader.cu:5441` |
| `STRATA_SBM_MOE_PASS_GE1` | `0 (off)` | `experimental` | 1 | `engines/qwen/qwen_loader.cu:5446` |
| `STRATA_SHEXP_JOIN_PRE_MOE` | `0 (off)` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5320` |
| `STRATA_SHEXP_LATE_JOIN` | `1` | `experimental` | 1 | `engines/qwen/qwen_config.h:235` |
| `STRATA_SHEXP_PARITY_UNFUSED` | `0 (off)` | `experimental` | 2 | `engines/qwen/qwen_moe.cu:2304` |
| `STRATA_V125_FUSED_MOE_NV` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2129` |
| `STRATA_V125_MOE_NV_S2` | `0.125f` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:3867` |
| `STRATA_W3_MOE_BM` | `0` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:2937` |

## Attention/GDN/QSA

Total: **90** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_5090_L2_PIN_MB` | `16` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:673` |
| `NEUTR_5090_OPROJ_832` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/pdl_attn/pdl_attn_stage1_ptx.cuh:29` |
| `NEUTR_5090_QKV_BAL` | `0` | `perf-tuning` | 1 | `engines/glimmer/streamk_gemm/streamk_gemm_ptx.cuh:34` |
| `NEUTR_5090_SHARED_ROPE` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/pdl_attn/pdl_attn_stage1_ptx.cuh:37` |
| `NEUTR_GB10_OPROJ_416` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/pdl_attn/pdl_attn_stage4_pipeline.cuh:692` |
| `NEUTR_GDN_WY64` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:2105` |
| `NEUTR_PDL_OPROJ_M1_416` | `1 (on)` | `perf-tuning` | 2 | `engines/glimmer/pdl_attn/pdl_attn_stage4_pipeline.cuh:750` |
| `NEUTR_PHOTON` | `unset (auto)` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1650` |
| `NEUTR_PHOTON_ADAPTIVE_R` | `unset (auto)` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1657` |
| `NEUTR_PHOTON_ADAPTIVE_R_C4` | `0.0f` | `experimental` | 2 | `engines/qwen/qwen_runtime_impl.cuh:1663` |
| `NEUTR_PHOTON_C4` | `unset` | `experimental` | 2 | `engines/qwen/qwen_runtime_impl.cuh:1661` |
| `NEUTR_PHOTON_DECODE_LAZY` | `unset (auto)` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1658` |
| `NEUTR_PHOTON_FRONT` | `unset (auto)` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1655` |
| `NEUTR_PHOTON_LAZY_SPANS` | `0.0f` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1654` |
| `NEUTR_PHOTON_MODE` | `unset` | `experimental` | 1 | `zig/src/main.zig:1629` |
| `NEUTR_PHOTON_TAIL` | `unset (auto)` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1656` |
| `NEUTR_PHOTON_THRESHOLD` | `0.0f` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1653` |
| `NEUTR_PREFILL_CHUNK` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_kernels.cuh:93` |
| `NEUTR_QSA` | `unset (auto)` | `perf-tuning` | 4 | `engines/qwen/qwen_loader.cu:5078` |
| `NEUTR_QSA_PATH` | `unset (path)` | `lossless` | 1 | `engines/qwen/qwen_loader.cu:5085` |
| `NEUTR_SM8X_UNIFY_SPLITK` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_sm8x_peak.cuh:2500` |
| `NEUTR_TC_PF_BR16` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_tc_flash_prefill.cuh:2524` |
| `NEUTR_TC_PF_BR16_MIN_M` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_tc_flash_prefill.cuh:2532` |
| `NEUTR_TC_PF_BR8` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_tc_flash_prefill.cuh:2536` |
| `NEUTR_TC_PF_BR8_MIN_M` | `8` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_tc_flash_prefill.cuh:2540` |
| `NEUTR_TC_PF_DBUF` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_tc_flash_prefill.cuh:2528` |
| `NEUTR_TC_PF_SWA_BR8` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_tc_flash_prefill.cuh:2500` |
| `NEUTR_TC_PF_SWA_BR8_MIN_M` | `1024` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_tc_flash_prefill.cuh:2504` |
| `NEUTR_VMM_RESIDENCY_POLICY` | `unset` | `lossless` | 5 | `engines/glimmer/strata_glimmer_qsa_4m.cuh:2148` |
| `STRATA_BATCH_KV_FP16` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:3118` |
| `STRATA_BATCH_QSA` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2232` |
| `STRATA_C2C_ZEROCOPY` | `0 (off)` | `experimental` | 1 | `engines/qwen/strata_c2c_zerocopy.cuh:70` |
| `STRATA_DYNAMIC_YARN` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2062` |
| `STRATA_GDN_TC_WY` | `2` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:179` |
| `STRATA_GLIMMER_DYNCTX_V` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:677` |
| `STRATA_GLIMMER_HOT_KV_SLABS` | `unset (auto)` | `perf-tuning` | 2 | `engines/glimmer/glimmer_flash_cabi_ops.cuh:762` |
| `STRATA_GLIMMER_QSA` | `true` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:716` |
| `STRATA_GLIMMER_QSA_THRESH` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:872` |
| `STRATA_GLIMMER_QSA_THRESHOLD` | `65536` | `perf-tuning` | 3 | `engines/glimmer/glimmer_flash_handle_state.cuh:662` |
| `STRATA_GQA8_SPLITK` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:237` |
| `STRATA_GREEN_CTX` | `0 (off)` | `experimental` | 2 | `engines/qwen/strata_green_ctx.cuh:121` |
| `STRATA_GREEN_CTX_AUX_SMS` | `8` | `experimental` | 1 | `engines/qwen/strata_green_ctx.cuh:128` |
| `STRATA_GREEN_CTX_FORCE` | `0` | `experimental` | 2 | `engines/qwen/strata_lossless_kernels.cuh:3957` |
| `STRATA_GREEN_CTX_SIDE_SMS` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_lossless_kernels.cuh:3992` |
| `STRATA_KEEPKV_AGG` | `unset (auto)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_kivi2_runtime.cuh:2720` |
| `STRATA_KEEPKV_FMT` | `unset (auto)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_kivi2_runtime.cuh:2717` |
| `STRATA_KEEPKV_SIGNAL` | `unset (auto)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_kivi2_runtime.cuh:2714` |
| `STRATA_KEEPKV_VEL_AGG` | `unset (auto)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_kivi2_runtime.cuh:2722` |
| `STRATA_KV_FP16` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2037` |
| `STRATA_KV_FP8` | `unset (auto)` | `perf-tuning` | 7 | `engines/qwen/qwen_loader.cu:2032` |
| `STRATA_KV_NVFP4` | `false` | `perf-tuning` | 8 | `engines/qwen/qwen_loader.cu:2028` |
| `STRATA_L2_PIN` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:302` |
| `STRATA_NARMER_BOUNDED_GLOBAL_VMM` | `unset (auto)` | `experimental` | 2 | `engines/glimmer/glimmer_flash_cabi_ops.cuh:829` |
| `STRATA_NO_GDN_DEFER` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_devloop.cu:3256` |
| `STRATA_NO_GDN_REC_NORM_FUSE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_attn_gdn.cu:8987` |
| `STRATA_NO_GQA8_NVFP4_ATTN` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_engine_state.cuh:16` |
| `STRATA_NO_L2_PIN` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:301` |
| `STRATA_NO_PDL` | `1 (PDL disabled by default; opt-in via STRATA_PDL=1)` | `perf-tuning` | 4 | `engines/common/quant/quant_ptx_helpers.cuh:1102` |
| `STRATA_NO_PHOTON_ANOM` | `0 (enabled; 1 disables)` | `experimental` | 2 | `engines/qwen/qwen_devloop.cu:7139` |
| `STRATA_NO_QSA_HIER` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:5200` |
| `STRATA_NO_QSA_MULTITOK` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_attn_gdn.cu:9913` |
| `STRATA_NO_QSA_PREFILL_GRP` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/qwen_attn_gdn.cu:10394` |
| `STRATA_NO_W8_GDN_FUSE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/common/quant/quant_nvfp4_p6.cuh:2811` |
| `STRATA_ORIG_MAX_POS` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2045` |
| `STRATA_PDL` | `0 (off)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1103` |
| `STRATA_PHOTON_INTRINSIC_SALIENCE` | `0 (off; 1/true/on enables Stage-1 band-pass salience pinning on :8086 only)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_photon.cuh:85` |
| `STRATA_PHOTON_PROF` | `0.0` | `experimental` | 3 | `engines/qwen/qwen_devloop.cu:7138` |
| `STRATA_PREFILL_CHUNK` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:240` |
| `STRATA_QSA` | `0 (off)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:5080` |
| `STRATA_QSA4M_MAX_FORCED` | `128 (0..128)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:907` |
| `STRATA_QSA4M_SPARSE_PREFILL` | `1 (enabled on :8086; 0 disables)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:804` |
| `STRATA_QSA4M_TOP_L1` | `440 (1..512)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:910` |
| `STRATA_QSA4M_TOP_L2` | `128 (1..256)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:909` |
| `STRATA_QSA4M_TOP_L3` | `128 (1..256)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:908` |
| `STRATA_QSA_FP8_BLKK` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:5202` |
| `STRATA_QSA_SP_THRESH` | `2048` | `perf-tuning` | 1 | `engines/qwen/qwen_runtime_impl.cuh:922` |
| `STRATA_SPERLING_KEEP_PCT` *(helper)* | `20` | `experimental` | 1 | `engines/glimmer/strata_glimmer_sperling_ring.cuh:180` |
| `STRATA_SPERLING_RING` | `0 (off)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_sperling_ring.cuh:167` |
| `STRATA_SPERLING_RING_TOK` *(helper)* | `32768` | `experimental` | 1 | `engines/glimmer/strata_glimmer_sperling_ring.cuh:176` |
| `STRATA_SPERLING_TTL` *(helper)* | `2` | `experimental` | 1 | `engines/glimmer/strata_glimmer_sperling_ring.cuh:179` |
| `STRATA_SPLITK_ATTN` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2041` |
| `STRATA_V123_GDN_TC` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2108` |
| `STRATA_V123_MOE_SWAP` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2111` |
| `STRATA_V134_QSA_GRP10` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2148` |
| `STRATA_VMM_KV` | `-1` | `lossless` | 1 | `engines/qwen/qwen_loader.cu:4153` |
| `STRATA_VMM_KV_MAX_MIB` | `40960` | `lossless` | 3 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:381` |
| `STRATA_VMM_KV_WARM_MIB` | `unset (auto)` | `lossless` | 3 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:386` |
| `STRATA_VMM_PREWARM_SLOTS` | `8` | `lossless` | 1 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:635` |
| `STRATA_W3_PDL` | `1 (on)` | `experimental` | 1 | `engines/qwen/strata_w3_kernels.cuh:287` |
| `STRATA_YARN_FACTOR` | `false` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2054` |

## LM-Head/CertSkip

Total: **31** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_5090_LM_OPT` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_lmhead_argmax_fused.cuh:2068` |
| `NEUTR_DF2_FRSPEC_32K` *(helper)* | `1 (true)` | `perf-tuning` | 2 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:82` |
| `NEUTR_FUSED_LMHEAD_ARGMAX` *(helper)* | `1 (true)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:80` |
| `NEUTR_LMHEAD_TMA_CHUNK16` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:1668` |
| `NEUTR_QWEN_FUSED_LM_M1` | `1` | `perf-tuning` | 3 | `engines/qwen/qwen_config.h:266` |
| `NEUTR_QWEN_SLMC_COND_IF` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_lmhead.cu:456` |
| `NEUTR_SM120_LM_M1_FUSED` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:1581` |
| `NEUTR_SM121_LM_M1_FUSED` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:1585` |
| `NEUTR_SM86_LMHEAD_SM8X` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:1613` |
| `STRATA_DF2_FULL_VOCAB` | `false` | `perf-tuning` | 10 | `engines/qwen/qwen_config.h:217` |
| `STRATA_DF2_W2_SHORTLIST` | `unset (auto)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_callbacks.cuh:282` |
| `STRATA_FORCE_FUSED_LM` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1079` |
| `STRATA_FRSPEC_WIDE` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:1982` |
| `STRATA_HD_SHORT_FB_MARGIN` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2334` |
| `STRATA_HD_SHORT_FB_MAXL` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2320` |
| `STRATA_HD_SHORT_FB_PTOP1` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2348` |
| `STRATA_LM_CERT_PATH` | `unset (path)` | `lossless` | 2 | `engines/qwen/qwen_runtime_impl.cuh:1676` |
| `STRATA_LM_CERT_SKIP` | `0 (off; opt-in =1, 0.0 KL with live mask/bias cert)` | `lossless` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1642` |
| `STRATA_LM_VEC_M13` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_lossless_kernels.cuh:455` |
| `STRATA_MTP_DRAFT_VOCAB` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:5363` |
| `STRATA_NO_FUSED_LM` | `auto (1 when 0 < cc < 120 unless STRATA_FORCE_FUSED_LM=1, where cc = maj*10+min; 0 on sm_120+ [cc >= 120], cc == 0, and HIP)` | `perf-tuning` | 7 | `engines/qwen/qwen_config.h:269` |
| `STRATA_NO_LM_CERT_COND_IF` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_lm_cert_skip.cuh:1718` |
| `STRATA_NO_LM_P6` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/qwen_loader.cu:3607` |
| `STRATA_NO_LM_VEC_M13` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_lossless_kernels.cuh:454` |
| `STRATA_SAMPLED_DF2_FULL_VOCAB` | `struct default` | `perf-tuning` | 3 | `engines/qwen/qwen_devloop.cu:4588` |
| `STRATA_SHORTLIST_FALLBACK_THRESH` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2324` |
| `STRATA_SHORTLIST_MARGIN_THRESH` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2338` |
| `STRATA_SHORTLIST_PTOP1_THRESH` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2352` |
| `STRATA_TARGET_SHORTLIST` | `0` | `perf-tuning` | 7 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2301` |
| `STRATA_TARGET_SHORTLIST_VMAP` | `unset (path)` | `perf-tuning` | 1 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2376` |
| `STRATA_W2_SHORTLIST` | `unset (auto: 96k)` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1446` |

## DFlash-2/DevLoop

Total: **167** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_5090_COLD_P1_THRESH` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_wave9_coldprose.cuh:204` |
| `NEUTR_CASCADE_EMA_THRESH` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_wave9_coldprose.cuh:184` |
| `NEUTR_CASCADE_MIN_E1` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_wave9_coldprose.cuh:196` |
| `NEUTR_CASCADE_MIN_P_TAIL` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_wave9_coldprose.cuh:200` |
| `NEUTR_CASCADE_P1_THRESH` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_wave9_coldprose.cuh:188` |
| `NEUTR_DF2_CONV_BF12` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_callbacks.cuh:262` |
| `NEUTR_DF2_DOWN_INPUT_SCALE` | `0.0` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:1879` |
| `NEUTR_DF2_DOWN_V8` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:1906` |
| `NEUTR_DF2_FUSED_MLP_NVFP4` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:1875` |
| `NEUTR_DF2_SM8X_F16ACC` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:728` |
| `NEUTR_DF2_WIDE_EMBED` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:1722` |
| `NEUTR_DF2_WIDE_NORM` | `0 (off)` | `perf-tuning` | 2 | `engines/glimmer/dflash2/dflash2_engine.cuh:1198` |
| `NEUTR_GB10_DC_WIDE_NVFP4` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:746` |
| `NEUTR_SAM_ASYNC_PREFILL` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_ngram_sam.cuh:1095` |
| `NEUTR_SM86_DF2_OPT` | `-1` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_gemm_kernels.cuh:1023` |
| `NEUTR_SM86_OMNI32` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:1606` |
| `NEUTR_SM8X_ALLOW_OMNI64` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:1602` |
| `NEUTR_SM8X_DF2_F16TC` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:726` |
| `NEUTR_TP_OMNITRIE_MAX_M` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_wave9_coldprose.cuh:179` |
| `NEUTR_TP_SHARP_MIN_M` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1942` |
| `NEUTR_UNLOCK_EFFORT_NONE` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/strata_glimmer_wave9_coldprose.cuh:192` |
| `NEUTR_WEITZMAN_HALT_EPS` | `1 (on)` | `lossless` | 3 | `engines/qwen/strata_loop_cond_graph.cuh:203` |
| `NEUTR_WEITZMAN_HALT_EPS_VEC` | `unset (auto)` | `lossless` | 1 | `engines/qwen/strata_loop_sidecar.cuh:2573` |
| `STRATA_ADAPTIVE_DEVLOOP_K` | `2` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:262` |
| `STRATA_BATCH_DEVLOOP` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/qwen_runtime_impl.cuh:3669` |
| `STRATA_BATCH_MTP_COND` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3963` |
| `STRATA_BATCH_SPEC_MIN_K` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2073` |
| `STRATA_BATCH_SPEC_MIN_P` | `unset (auto)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:2070` |
| `STRATA_BLOCK_VERIFY` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2252` |
| `STRATA_COACT_LAMBDA` | `0.04` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:11627` |
| `STRATA_COACT_V2` *(helper)* | `0 (off; 1 enables)` | `perf-tuning` | 1 | `engines/qwen/strata_galaxy_spec.cuh:68` |
| `STRATA_DEVLOOP_KA_DEV` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_ondevice_loop.cuh:657` |
| `STRATA_DEVLOOP_MAX_GRAPHS` | `4` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:4007` |
| `STRATA_DEVLOOP_PLE_CPU` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:3919` |
| `STRATA_DEVLOOP_REGISTER_PLE` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_ondevice_loop.cuh:500` |
| `STRATA_DF2_ADAPTIVE_PMIN` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:2583` |
| `STRATA_DF2_ATTN_R16` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:345` |
| `STRATA_DF2_BATCH_PMIN` | `-1.0` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:4466` |
| `STRATA_DF2_BATCH_SINGLE` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_cabi_decode.cuh:1002` |
| `STRATA_DF2_BATCH_SLOTS` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:9705` |
| `STRATA_DF2_CONV_SK4` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:1100` |
| `STRATA_DF2_DC_BF16_SK` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:736` |
| `STRATA_DF2_DC_W4A16` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:718` |
| `STRATA_DF2_FC_OVERRIDE` | `unset (path)` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:12479` |
| `STRATA_DF2_GEMM_MODE` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_callbacks.cuh:241` |
| `STRATA_DF2_NO_NVFP4` | `0` | `lossless` | 1 | `engines/qwen/strata_dflash2.cuh:12320` |
| `STRATA_DF2_NO_SUFFIX` | `false` | `lossless` | 4 | `engines/qwen/qwen_devloop.cu:2643` |
| `STRATA_DF2_NO_W2` | `0 (enabled; 1 disables)` | `lossless` | 5 | `engines/qwen/qwen_devloop.cu:2688` |
| `STRATA_DF2_NVFP4_KEEP_FC` | `0 (off)` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:12329` |
| `STRATA_DF2_P6` | `0` | `perf-tuning` | 3 | `engines/qwen/qwen_config.h:218` |
| `STRATA_DF2_PMIN_T2` | `0.12` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:2587` |
| `STRATA_DF2_PMIN_T3` | `0.18` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:2591` |
| `STRATA_DF2_RESCORE_K` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:12271` |
| `STRATA_DF2_S2_HDR` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:337` |
| `STRATA_DF2_SEQ_S12` | `auto (K>7)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:394` |
| `STRATA_DF2_TOPK` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:12264` |
| `STRATA_DF2_WIDE_NVFP4` | `0 (off)` | `perf-tuning` | 1 | `engines/glimmer/dflash2/dflash2_engine.cuh:743` |
| `STRATA_DFLASH2_CAUSAL` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:12279` |
| `STRATA_DFLASH2_TAP_MODE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:12285` |
| `STRATA_DYN_PMIN` *(helper)* | `0 (off; 1 enables)` | `perf-tuning` | 6 | `engines/qwen/strata_galaxy_spec.cuh:62` |
| `STRATA_FORCE_HD_L20` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:4225` |
| `STRATA_GLIMMER_CASCADE_DF2` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:45` |
| `STRATA_GRAMMAR_SPEC` | `1 (on)` | `lossless` | 2 | `engines/qwen/qwen_devloop.cu:5021` |
| `STRATA_HD_ALLOW_SL12` | `0.08f` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:4202` |
| `STRATA_HD_L20_TAU_BOOST` | `0.08f` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:4206` |
| `STRATA_HV_DEVLOOP` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_loop_self_spec.cuh:1345` |
| `STRATA_HV_K` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_loop_self_spec.cuh:1277` |
| `STRATA_HV_TAU` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_loop_self_spec.cuh:1281` |
| `STRATA_KEEP_MTP_PREFILL_WITH_DF2` | `0 (off)` | `perf-tuning` | 4 | `engines/qwen/qwen_runtime_impl.cuh:878` |
| `STRATA_L12_PROBE` | `unset (auto)` | `perf-tuning` | 6 | `engines/qwen/qwen_runtime_impl.cuh:1569` |
| `STRATA_L12_PROBE_PATH` | `unset (path)` | `lossless` | 3 | `engines/qwen/qwen_runtime_impl.cuh:1568` |
| `STRATA_L12_TAU` | `-1.0f` | `perf-tuning` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1572` |
| `STRATA_L20_PROBE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1554` |
| `STRATA_LEGACY_SAM_BOUNCE` | `2` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:6279` |
| `STRATA_LOOPD_EXACT_F32` | `0` | `experimental` | 1 | `engines/qwen/strata_loopd_pipeline.cuh:2921` |
| `STRATA_LOOPD_FALLBACK` | `0 (off)` | `experimental` | 1 | `engines/qwen/strata_loopd_pipeline.cuh:2917` |
| `STRATA_LOOPD_K` | `0 (off)` | `experimental` | 1 | `engines/qwen/strata_loopd_pipeline.cuh:2913` |
| `STRATA_LOOPD_LORA` | `unset (auto)` | `experimental` | 1 | `engines/qwen/strata_loopd_pipeline.cuh:2902` |
| `STRATA_LOOPD_PIPE` | `0` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:3521` |
| `STRATA_LOOPD_VERIFY` | `0` | `experimental` | 1 | `engines/qwen/strata_loopd_pipeline.cuh:2929` |
| `STRATA_LOOP_AITKEN` | `0 (off)` | `perf-tuning` | 3 | `engines/qwen/strata_loop_self_spec.cuh:2101` |
| `STRATA_LOOP_AITKEN_MAX` | `0.45` | `perf-tuning` | 3 | `engines/qwen/strata_loop_self_spec.cuh:2105` |
| `STRATA_LOOP_HALT_EPS` | `0.0f` | `perf-tuning` | 1 | `engines/qwen/strata_loop_sidecar.cuh:2558` |
| `STRATA_LOOP_MERGE_TINY` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_loop_sidecar.cuh:1854` |
| `STRATA_LOOP_SELF_SPEC` | `3` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:3560` |
| `STRATA_LOOP_VEL_KEEP` | `2` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:4878` |
| `STRATA_LOOP_VEL_TAU` | `0.0f` | `perf-tuning` | 4 | `engines/qwen/qwen_dense_hc.cu:3609` |
| `STRATA_MTP_NVFP4` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2495` |
| `STRATA_MTP_QSA_GUIDE_LAYER` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2221` |
| `STRATA_MTP_QSA_LOCAL` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2228` |
| `STRATA_MTP_QSA_MIN_CTX` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2224` |
| `STRATA_MTP_QSA_SHARE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2218` |
| `STRATA_MTP_SAMPLE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2249` |
| `STRATA_NO_BATCH_GPU_SUFFIX` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:8989` |
| `STRATA_NO_COACT_TREE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_devloop.cu:9731` |
| `STRATA_NO_COACT_V2` *(helper)* | `0 (off; 1 enables)` | `perf-tuning` | 1 | `engines/qwen/strata_galaxy_spec.cuh:67` |
| `STRATA_NO_CPU_SUFFIX_HINTS` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_sampled_spec_turbo.cuh:109` |
| `STRATA_NO_DF2_DYN_CTX` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:410` |
| `STRATA_NO_DF2_FAST_ATTN` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:419` |
| `STRATA_NO_DF2_FC_OVERRIDE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:12480` |
| `STRATA_NO_DF2_OVERLAP` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/qwen_config.h:220` |
| `STRATA_NO_DF2_P6` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:12440` |
| `STRATA_NO_DYN_PMIN` *(helper)* | `0 (off; 1 enables)` | `perf-tuning` | 1 | `engines/qwen/strata_galaxy_spec.cuh:61` |
| `STRATA_NO_GPU_SUFFIX` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/strata_dflash2.cuh:8987` |
| `STRATA_NO_HD_L20` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:4198` |
| `STRATA_NO_HD_OVL_WITH_TB` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_spec_devloop.cuh:4211` |
| `STRATA_NO_HV_GDN_STASH` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/strata_loop_self_spec.cuh:1381` |
| `STRATA_NO_L12_PROBE` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/qwen_runtime_impl.cuh:1567` |
| `STRATA_NO_L20_PROBE` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/qwen_runtime_impl.cuh:1553` |
| `STRATA_NO_LOOP_COND_GRAPH` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_loop_cond_graph.cuh:177` |
| `STRATA_NO_MULTIBRANCH_TREE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:195` |
| `STRATA_NO_OVERLAP_DRAFT` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:229` |
| `STRATA_NO_SAMPLED_OVL_DRAFT` *(helper)* | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:152` |
| `STRATA_NO_SAMPLED_TREE` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/strata_sampled_spec_turbo.cuh:194` |
| `STRATA_NO_SAMPLED_TURBO` | `0 (enabled; 1 disables)` | `experimental` | 2 | `engines/qwen/qwen_devloop.cu:4587` |
| `STRATA_NO_SEQUOIA_TREE` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:11610` |
| `STRATA_NO_SPEC_DEVLOOP` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_runtime_impl.cuh:3501` |
| `STRATA_NO_SPEC_DEVLOOP_TREE` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:6276` |
| `STRATA_NO_TREE4` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:197` |
| `STRATA_NO_W2_DRAFT` | `0 (enabled; 1 disables)` | `experimental` | 7 | `engines/qwen/qwen_devloop.cu:974` |
| `STRATA_NO_W2_ZCAL` | `0 (enabled; 1 disables)` | `experimental` | 4 | `engines/qwen/strata_dflash2.cuh:11612` |
| `STRATA_OVERLAP_DRAFT` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:219` |
| `STRATA_OVL_MIN_S` | `4` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:4782` |
| `STRATA_PONDER_EXACT_CODA` | `0` | `lossless` | 1 | `engines/qwen/strata_loop_self_spec.cuh:1762` |
| `STRATA_PONDER_OMEGA` | `0.0` | `perf-tuning` | 1 | `engines/qwen/qwen_runtime_impl.cuh:3546` |
| `STRATA_PONDER_ON_FORK` | `0` | `perf-tuning` | 1 | `engines/qwen/qwen_runtime_impl.cuh:3538` |
| `STRATA_PONDER_TAU` | `1.40` | `perf-tuning` | 1 | `engines/qwen/qwen_runtime_impl.cuh:3542` |
| `STRATA_SAMPLED_CPU_SUFFIX_HINTS` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:110` |
| `STRATA_SAMPLED_DEVLOOP` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:6228` |
| `STRATA_SAMPLED_GPU_SUFFIX` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:103` |
| `STRATA_SAMPLED_HD_SOFT_BOOST` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:228` |
| `STRATA_SAMPLED_HD_TRUST_BURST` *(helper)* | `struct default` | `experimental` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:236` |
| `STRATA_SAMPLED_L20_COMPACT` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:4229` |
| `STRATA_SAMPLED_OVL_DRAFT` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:154` |
| `STRATA_SAMPLED_PMIN` *(helper)* | `struct default` | `perf-tuning` | 4 | `engines/qwen/strata_sampled_spec_turbo.cuh:167` |
| `STRATA_SAMPLED_S16_MIN_ML` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:121` |
| `STRATA_SAMPLED_SUFFIX_MIN_ML` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:115` |
| `STRATA_SAMPLED_THINK_PMIN` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:181` |
| `STRATA_SAMPLED_TREE_MAX_BR` *(helper)* | `struct default` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:209` |
| `STRATA_SHARED_SAM` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_engine_state.cuh:2536` |
| `STRATA_SPARSE_SELF_SPEC` | `0 (off)` | `experimental` | 1 | `engines/qwen/qwen_runtime_impl.cuh:3582` |
| `STRATA_SPARSE_SELF_SPEC_EXPS` | `3` | `experimental` | 1 | `engines/qwen/strata_spec_devloop.cuh:7066` |
| `STRATA_SPARSE_SELF_SPEC_K` | `15` | `experimental` | 1 | `engines/qwen/strata_spec_devloop.cuh:7070` |
| `STRATA_SPARSE_SELF_SPEC_TAU` | `1.20f` | `experimental` | 1 | `engines/qwen/strata_spec_devloop.cuh:7082` |
| `STRATA_SPEC_ACCEPT_MARGIN` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2278` |
| `STRATA_SPEC_ACCEPT_SOFT` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2288` |
| `STRATA_SPEC_ACCEPT_TOPK` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2266` |
| `STRATA_SPEC_LENIENT_EPS` *(helper)* | `struct default` | `experimental` | 9 | `engines/qwen/strata_hyperdrive_spec.cuh:233` |
| `STRATA_SPEC_LENIENT_HIENT_EPS` *(helper)* | `struct default` | `experimental` | 3 | `engines/qwen/strata_hyperdrive_spec.cuh:263` |
| `STRATA_SPEC_LENIENT_HIENT_PFLOOR` *(helper)* | `struct default` | `experimental` | 3 | `engines/qwen/strata_hyperdrive_spec.cuh:258` |
| `STRATA_SPEC_LENIENT_HIENT_PTOP1` *(helper)* | `struct default` | `experimental` | 3 | `engines/qwen/strata_hyperdrive_spec.cuh:253` |
| `STRATA_SPEC_LENIENT_PFLOOR` *(helper)* | `struct default` | `experimental` | 8 | `engines/qwen/strata_hyperdrive_spec.cuh:238` |
| `STRATA_SPEC_LENIENT_PTOP1_CEIL` *(helper)* | `struct default` | `experimental` | 3 | `engines/qwen/strata_hyperdrive_spec.cuh:248` |
| `STRATA_SPEC_LENIENT_STREAK` *(helper)* | `struct default` | `experimental` | 8 | `engines/qwen/strata_hyperdrive_spec.cuh:243` |
| `STRATA_SPEC_MIN_P` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:2636` |
| `STRATA_SPEC_MODE` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2255` |
| `STRATA_SUFFIX_MAX_K` | `unset (auto)` | `perf-tuning` | 4 | `engines/qwen/qwen_devloop.cu:2639` |
| `STRATA_TREE_BRANCHES` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:199` |
| `STRATA_TREE_MULTI_DEPTH` | `2` | `perf-tuning` | 2 | `engines/qwen/qwen_devloop.cu:4626` |
| `STRATA_TREE_SPEC` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:2632` |
| `STRATA_TRUST_BURST_K` *(helper)* | `struct default` | `experimental` | 3 | `engines/qwen/strata_hyperdrive_spec.cuh:273` |
| `STRATA_TRUST_BURST_P` *(helper)* | `struct default` | `experimental` | 8 | `engines/qwen/strata_hyperdrive_spec.cuh:268` |
| `STRATA_VERIFY_M8_MODE1` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2126` |
| `STRATA_VER_SWITCH_PMIN` | `0.06f` | `perf-tuning` | 5 | `engines/qwen/qwen_config.h:248` |
| `STRATA_VER_SWITCH_SAMPLED` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:6296` |
| `STRATA_W2_DRAFT_PATH` | `unset (path)` | `experimental` | 2 | `engines/qwen/qwen_runtime_impl.cuh:1483` |
| `STRATA_WARMUP_LEGACY_MTP` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:6482` |

## Zig Server

Total: **41** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_BATCH_MAX_M` | `unset` | `lossless` | 1 | `zig/src/glimmer_server.zig:13057` |
| `NEUTR_GLIMMER_DIR` | `unset (path)` | `lossless` | 1 | `zig/src/model_registry.zig:2180` |
| `NEUTR_GLIMMER_TOKENIZER` | `unset (path)` | `lossless` | 3 | `zig/src/glimmer_api_v2_wire.zig:2188` |
| `NEUTR_GLIMMER_TOKENIZER_JSON` | `unset (path)` | `lossless` | 4 | `zig/src/glimmer_grammar_pda.zig:4132` |
| `NEUTR_MAX_COALESCED_SLOTS` | `unset` | `lossless` | 1 | `zig/src/glimmer_server.zig:13058` |
| `NEUTR_MODELS_ROOT` | `unset (path)` | `lossless` | 1 | `zig/src/model_registry.zig:2226` |
| `NEUTR_MODEL_CACHE` | `unset` | `lossless` | 2 | `zig/src/model_registry.zig:1939` |
| `NEUTR_SPLINES_DIR` | `unset` | `lossless` | 1 | `zig/src/model_registry.zig:1682` |
| `NEUTR_STREAM_ITL_MS` | `unset` | `lossless` | 1 | `zig/src/glimmer_server.zig:13062` |
| `NEUTR_TP_TRANSPORT` | `unset (auto)` | `lossless` | 1 | `engines/glimmer/tp/tp_collectives_comm.cuh:1778` |
| `NEUTR_WARM_PREFILL_BUDGET` | `unset` | `lossless` | 1 | `zig/src/glimmer_server.zig:13059` |
| `STRATA_ADAPTIVE_BATCH_K` | `unset` | `lossless` | 1 | `zig/src/main.zig:1233` |
| `STRATA_ADMIN_KEYS` | `unset (comma-separated)` | `lossless` | 1 | `zig/src/orbital_router_main.zig:298` |
| `STRATA_API_KEYS` | `unset (comma-separated)` | `lossless` | 1 | `zig/src/orbital_router_main.zig:297` |
| `STRATA_BOARD_EMBED_KEY_FILE` | `unset (path)` | `lossless` | 1 | `zig/src/cli_config.zig:765` |
| `STRATA_BOARD_EMBED_MODEL` | `unset` | `lossless` | 1 | `zig/src/cli_config.zig:766` |
| `STRATA_BOARD_EMBED_URL` | `unset` | `lossless` | 1 | `zig/src/cli_config.zig:764` |
| `STRATA_DETERMINISTIC` | `unset` | `lossless` | 2 | `zig/src/cli_config.zig:774` |
| `STRATA_GLIMMER_LIB` | `unset` | `lossless` | 4 | `zig/src/cabi.zig:1395` |
| `STRATA_GLIMMER_NVME_DIR` | `unset (path)` | `lossless` | 3 | `engines/glimmer/glimmer_flash_cabi_ops.cuh:758` |
| `STRATA_GLIMMER_NVME_MAX_GB` | `unset (auto)` | `lossless` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:560` |
| `STRATA_GREEN_CTX_IGNORE_COSCHED` | `false` | `experimental` | 1 | `engines/qwen/strata_green_ctx.cuh:132` |
| `STRATA_INTERACTIVE_IDLE_MS` | `unset (auto)` | `lossless` | 1 | `zig/src/engine.zig:1981` |
| `STRATA_NO_BATCH_AFFINITY` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `zig/src/engine.zig:2386` |
| `STRATA_NO_DOWNLOAD` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `zig/src/cli_config.zig:397` |
| `STRATA_NO_GRACE_CORPUS` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `zig/src/engine.zig:2315` |
| `STRATA_NO_GRACE_PLE_PREFETCH` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `zig/src/engine.zig:2274` |
| `STRATA_NO_GRACE_SUFFIX` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `zig/src/engine.zig:2258` |
| `STRATA_ORBITAL_EMBED_MODEL` | `unset (off; set 'auto' or <dir> on :8086)` | `experimental` | 2 | `zig/src/cli_config.zig:769` |
| `STRATA_ORBITAL_PERSIST_DIR` | `unset (path; :8086 only)` | `experimental` | 1 | `zig/src/cli_config.zig:770` |
| `STRATA_OUT_DK_DL` *(helper)* | `15` | `perf-tuning` | 1 | `zig/src/engine.zig:2424` |
| `STRATA_OUT_MAX_RDS` *(helper)* | `8` | `perf-tuning` | 1 | `zig/src/engine.zig:2420` |
| `STRATA_SAM_SEED_FILE` | `unset` | `lossless` | 1 | `zig/src/engine.zig:2629` |
| `STRATA_SHARED_SAM_PRESEED` | `unset` | `lossless` | 1 | `zig/src/engine.zig:2544` |
| `STRATA_TEAM_AFFINITY_BONUS` | `unset` | `lossless` | 1 | `zig/src/engine.zig:2393` |
| `STRATA_THINK_CONVERGE` | `unset` | `lossless` | 1 | `zig/src/engine.zig:3542` |
| `STRATA_THINK_COOL_AFTER` | `unset` | `lossless` | 1 | `zig/src/engine.zig:3535` |
| `STRATA_THINK_DK_DL` *(helper)* | `15` | `perf-tuning` | 1 | `zig/src/engine.zig:2419` |
| `STRATA_THINK_MAX_RDS` *(helper)* | `8` | `perf-tuning` | 1 | `zig/src/engine.zig:2418` |
| `STRATA_VIDEO_MAX_TOKENS` | `unset` | `lossless` | 1 | `zig/src/cli_config.zig:773` |
| `STRATA_VISION_MODE` | `unset` | `lossless` | 1 | `zig/src/cli_config.zig:770` |

## Debug/Profile

Total: **15** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `NEUTR_CASCADE_TELEMETRY` | `1 (on)` | `debug` | 1 | `engines/glimmer/spec_devloop/spec_devloop_runner.cuh:1000` |
| `NEUTR_DISABLE_GRACE_POLL` *(helper)* | `0 (false)` | `lossless` | 2 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:513` |
| `NEUTR_LOG_PREFILL_SPLIT` | `unset` | `debug` | 1 | `zig/src/glimmer_server.zig:4922` |
| `NEUTR_ORB_DEBUG` | `unset` | `debug` | 3 | `zig/src/glimmer_orbital_sessions.zig:978` |
| `NEUTR_PARITY_STRICT` | `0 (off)` | `debug` | 5 | `engines/glimmer/glimmer_flash_handle_state.cuh:2307` |
| `NEUTR_TELEM_REFRESH_MS` | `unset` | `debug` | 1 | `zig/src/glimmer_server.zig:13061` |
| `STRATA_B8_PROFILE` | `unset (auto)` | `debug` | 1 | `engines/qwen/qwen_loader.cu:3979` |
| `STRATA_DECODE_PROFILE` | `0` | `debug` | 1 | `engines/qwen/qwen_config.h:263` |
| `STRATA_DEVLOOP_TIMING` | `0` | `debug` | 2 | `engines/qwen/qwen_config.h:264` |
| `STRATA_HV_STATS` | `0` | `debug` | 2 | `engines/qwen/strata_loop_self_spec.cuh:1285` |
| `STRATA_LOOPD_STATS` | `0` | `debug` | 1 | `engines/qwen/strata_loopd_pipeline.cuh:2925` |
| `STRATA_PREFILL_PROFILE` | `unset (auto)` | `debug` | 2 | `engines/qwen/qwen_loader.cu:3976` |
| `STRATA_SPEC_STEP_STATS` | `0 (off)` | `debug` | 1 | `engines/qwen/qwen_devloop.cu:5835` |
| `STRATA_TRACE_EX` | `0 (off)` | `debug` | 2 | `engines/qwen/qwen_runtime_impl.cuh:1960` |
| `STRATA_TREE_STATS` | `0` | `debug` | 3 | `engines/qwen/qwen_config.h:265` |

## AMD HIP

Total: **82** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `STRATA_HIP_ATTN_F16_IO` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:9369` |
| `STRATA_HIP_ATTN_U4` | `0 (off)` | `perf-tuning` | 2 | `engines/qwen/qwen_attn_gdn.cu:9377` |
| `STRATA_HIP_BA96` | `2` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:7706` |
| `STRATA_HIP_BF16_WMMA` | `1 (on)` | `perf-tuning` | 2 | `engines/common/quant/quant_hc_combine.cuh:4557` |
| `STRATA_HIP_COMB_BF16_READ` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:4499` |
| `STRATA_HIP_DF2_NVFP4` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:12312` |
| `STRATA_HIP_F16_WMMA` | `1 (on)` | `perf-tuning` | 4 | `engines/common/quant/quant_hc_combine.cuh:4587` |
| `STRATA_HIP_FLASH_I4QK` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_attn_gdn.cu:9373` |
| `STRATA_HIP_FLASH_I8KV` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:12110` |
| `STRATA_HIP_FUSE_ROUTER` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:4049` |
| `STRATA_HIP_GDN_HK3` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:8019` |
| `STRATA_HIP_GDN_I8` | `2` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:7674` |
| `STRATA_HIP_GDN_R_V2` | `1` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:8895` |
| `STRATA_HIP_GDN_V64` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:8023` |
| `STRATA_HIP_GDN_WY32` | `2` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:7670` |
| `STRATA_HIP_HC_DECODE_I4H` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_dense_hc.cu:647` |
| `STRATA_HIP_HC_DN_160` | `0` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:867` |
| `STRATA_HIP_HC_DN_160F32` | `1` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:875` |
| `STRATA_HIP_HC_DN_BM64` | `1` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:871` |
| `STRATA_HIP_HC_WMMA_MIN_M` | `10` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:636` |
| `STRATA_HIP_I4H_PER_BLK` | `1 (on)` | `perf-tuning` | 2 | `engines/common/quant/quant_dispatch.cuh:936` |
| `STRATA_HIP_IU4` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:2181` |
| `STRATA_HIP_MIXED_I8` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:3164` |
| `STRATA_HIP_MOE_ACT_I8` | `1 (on)` | `perf-tuning` | 1 | `engines/common/quant/quant_moe_dispatch.cuh:258` |
| `STRATA_HIP_MOE_ATOMIC` | `0 (off)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:5706` |
| `STRATA_HIP_MOE_BN128` | `0 (off)` | `perf-tuning` | 1 | `engines/common/quant/quant_moe_dispatch.cuh:278` |
| `STRATA_HIP_MOE_DN_I4` | `1 (on)` | `perf-tuning` | 4 | `engines/qwen/qwen_moe.cu:5203` |
| `STRATA_HIP_MOE_DN_LDS` | `0 (off)` | `perf-tuning` | 2 | `engines/common/quant/quant_sub4_moe.cuh:1306` |
| `STRATA_HIP_MOE_DN_RM` | `6` | `perf-tuning` | 1 | `engines/common/quant/quant_moe_dispatch.cuh:1062` |
| `STRATA_HIP_MOE_DN_RM4_MIN` | `65` | `perf-tuning` | 1 | `engines/common/quant/quant_moe_dispatch.cuh:1018` |
| `STRATA_HIP_MOE_GRP_TILE` | `192` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:5459` |
| `STRATA_HIP_MOE_RM` | `6` | `perf-tuning` | 1 | `engines/common/quant/quant_moe_dispatch.cuh:301` |
| `STRATA_HIP_MOE_RM4_MIN` | `65` | `perf-tuning` | 3 | `engines/common/quant/quant_moe_dispatch.cuh:254` |
| `STRATA_HIP_MOE_WMMA_MIN_M` | `128` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:5469` |
| `STRATA_HIP_MOE_ZSP` | `1` | `perf-tuning` | 3 | `engines/common/quant/quant_moe_dispatch.cuh:274` |
| `STRATA_HIP_MTP_EARLY_EXIT` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_devloop.cu:4674` |
| `STRATA_HIP_NO_DENSE_I4H` | `0 (enabled; 1 disables)` | `lossless` | 4 | `engines/qwen/qwen_loader.cu:2541` |
| `STRATA_HIP_NO_DENSE_Q8` | `256` | `lossless` | 4 | `engines/qwen/qwen_loader.cu:3368` |
| `STRATA_HIP_NO_HC_I4H` | `0 (enabled; 1 disables)` | `lossless` | 2 | `engines/qwen/qwen_loader.cu:3216` |
| `STRATA_HIP_NO_HC_Q8` | `256` | `lossless` | 2 | `engines/qwen/qwen_loader.cu:3369` |
| `STRATA_HIP_NO_MTP_I4H` | `0 (enabled; 1 disables)` | `lossless` | 6 | `engines/qwen/qwen_loader.cu:2539` |
| `STRATA_HIP_NO_Q8P_HC` | `0 (enabled; 1 disables)` | `lossless` | 6 | `engines/qwen/qwen_attn_gdn.cu:12704` |
| `STRATA_HIP_NVFP4_BR64` | `1 (on)` | `perf-tuning` | 6 | `engines/qwen/qwen_attn_gdn.cu:10293` |
| `STRATA_HIP_OVERLAP_SHEXP` | `3` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:3868` |
| `STRATA_HIP_QSA_SPARSE_KV_CONV` | `1 (on)` | `experimental` | 2 | `engines/qwen/qwen_attn_gdn.cu:11607` |
| `STRATA_HIP_RN4_MIN_N` | `2560` | `perf-tuning` | 1 | `engines/common/quant/quant_dispatch.cuh:1464` |
| `STRATA_HIP_ROUTER_I4H` | `0 (off)` | `perf-tuning` | 4 | `engines/qwen/qwen_loader.cu:3290` |
| `STRATA_HIP_ROUTER_Q8` | `1 (on)` | `perf-tuning` | 5 | `engines/qwen/qwen_dense_hc.cu:3168` |
| `STRATA_HIP_ROUTER_TOPK_FIRST` | `1` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:4684` |
| `STRATA_HIP_RT_FLAT` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:4118` |
| `STRATA_HIP_V16_DENSE_PB` | `256` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:3371` |
| `STRATA_HIP_V16_KEEP_Q8_OUT` | `0 (off)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:3374` |
| `STRATA_HIP_V16_MOE_DN_I8` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:5766` |
| `STRATA_HIP_V16_Q8_OUT_MASK` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3376` |
| `STRATA_HIP_V16_QSA_Q8` | `0 (off)` | `perf-tuning` | 2 | `engines/qwen/qwen_loader.cu:5147` |
| `STRATA_HIP_V16_RN4_MODE` | `0` | `perf-tuning` | 1 | `engines/common/quant/quant_dispatch.cuh:1245` |
| `STRATA_HIP_V16_SHEXP_Q8` | `0 (off)` | `experimental` | 2 | `engines/qwen/qwen_loader.cu:3384` |
| `STRATA_HIP_V16_SSM_OUT_PB128` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3381` |
| `STRATA_HIP_V17_HC_Q8` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_dense_hc.cu:1316` |
| `STRATA_HIP_V17_MOE_MIN_CNT` | `1` | `perf-tuning` | 2 | `engines/common/quant/quant_moe_dispatch.cuh:154` |
| `STRATA_HIP_V17_MOE_MIN_M` | `33` | `perf-tuning` | 2 | `engines/common/quant/quant_moe_dispatch.cuh:150` |
| `STRATA_HIP_V17_NVFP4_MIN_M` | `2` | `perf-tuning` | 1 | `engines/common/quant/quant_dispatch.cuh:1193` |
| `STRATA_HIP_V18_COMBINE` | `1 (on)` | `perf-tuning` | 4 | `engines/qwen/qwen_attn_gdn.cu:12702` |
| `STRATA_HIP_V18_HC_Q8P` | `1 (on)` | `perf-tuning` | 6 | `engines/qwen/qwen_attn_gdn.cu:12703` |
| `STRATA_HIP_V18_NVFP4_MAX_M` | `8` | `perf-tuning` | 1 | `engines/common/quant/quant_dispatch.cuh:1186` |
| `STRATA_HIP_V18_NVFP4_MIN_M` | `1` | `perf-tuning` | 1 | `engines/common/quant/quant_dispatch.cuh:1179` |
| `STRATA_HIP_V18_ROUTER` | `false` | `perf-tuning` | 4 | `engines/qwen/qwen_devloop.cu:846` |
| `STRATA_HIP_V19_HC` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_dense_hc.cu:1481` |
| `STRATA_HIP_V21_MOE_SUDOT4` | `1 (on)` | `perf-tuning` | 4 | `engines/common/quant/quant_moe_dispatch.cuh:125` |
| `STRATA_HIP_VMM_KEEP_PAGES` | `2` | `lossless` | 1 | `engines/qwen/qwen_engine_state.cuh:1545` |
| `STRATA_HIP_W3_DIRECT_MOE` | `1` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5021` |
| `STRATA_HIP_W3_ECHUNK1` | `8` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5141` |
| `STRATA_HIP_W3_ECHUNK2` | `16` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5248` |
| `STRATA_HIP_W3_GRP_TILE` | `-1` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5033` |
| `STRATA_HIP_W3_I4H_ASYNC` | `1 (on)` | `experimental` | 2 | `engines/qwen/qwen_attn_gdn.cu:7738` |
| `STRATA_HIP_W3_IU8_MIN_M` | `3` | `experimental` | 3 | `engines/common/quant/quant_dispatch.cuh:985` |
| `STRATA_HIP_W3_TIER3` | `1 (on)` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5094` |
| `STRATA_HIP_W3_WIDE_BM` | `1 (on)` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5098` |
| `STRATA_HIP_W3_XCLIP_FC1` | `4.5` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5025` |
| `STRATA_HIP_W3_XCLIP_FC2` | `-1` | `experimental` | 1 | `engines/qwen/qwen_moe.cu:5029` |
| `STRATA_HIP_XN_I4` | `false` | `perf-tuning` | 1 | `engines/qwen/qwen_dense_hc.cu:3160` |
| `STRATA_NO_HIP_AQL_SPEC` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:347` |

## Additional Runtime Variables (Synced with `audit_env_vars.py --check-docs`)

Total: **131** variable(s) synced with `tools/audit_env_vars.py --check-docs docs/ENV_VARS.md`.

| Env Var | Default | Safety Class | Refs | First Definition Site |
|---|---|---|---:|---|
| `GLIMMER_CTAS_OVERRIDE` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_device_profile.cuh:296` |
| `GLIMMER_DF2_NEUTR_SPLINES` | `0 (off)` | `experimental` | 1 | `engines/glimmer/glimmer_flash_callbacks.cuh:224` |
| `GLIMMER_L2_PERSIST` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_device_profile.cuh:301` |
| `GLIMMER_MFLASH_KV` | `unset (off; :8086 only)` | `experimental` | 1 | `zig/src/main.zig:786` |
| `GLIMMER_MIX1` | `0 (off)` | `perf-tuning` | 1 | `zig/src/glimmer_server.zig:851` |
| `GLIMMER_MIX1_PLAN` | `0 (off)` | `perf-tuning` | 1 | `zig/src/glimmer_server.zig:851` |
| `GLIMMER_PROFILE` | `0 (off)` | `debug` | 1 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:42` |
| `GLIMMER_QSA` | `0 (off)` | `experimental` | 1 | `zig/src/glimmer_server.zig:855` |
| `GLIMMER_TC_FLASH_PREFILL` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:43` |
| `NEUTR_CASCADE_M32` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/spec_devloop/spec_devloop_types.cuh:137` |
| `NEUTR_CASCADE_TDRAFT_MS` | `-1.0` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:2797` |
| `NEUTR_CASCADE_TVER16_MS` | `-1.0` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:2785` |
| `NEUTR_CASCADE_TVER32_MS` | `-1.0` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_forward.cuh:2791` |
| `NEUTR_LMHEAD_ASYNC_DISPATCH` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/lmhead_0kl_turbo/lmhead_0kl_turbo_constants.cuh:39` |
| `NEUTR_LMHEAD_SPARSE_CAP` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/lmhead_0kl_turbo/lmhead_0kl_turbo_constants.cuh:26` |
| `NEUTR_MAX_PREFILL_CHUNK` | `unset (auto)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_kernels.cuh:47` |
| `NEUTR_SOLO_PREFILL_CAP` | `unset` | `perf-tuning` | 1 | `zig/src/glimmer_server.zig:13060` |
| `NEUTR_WARPPDA_MAX_ROUNDS` | `8` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:1922` |
| `NEUTR_WARPPDA_SAM` | `1 (on)` | `perf-tuning` | 1 | `engines/glimmer/glimmer_flash_handle_state.cuh:1930` |
| `STRATA_ALLOW_FULL_TREE` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:667` |
| `STRATA_B32_DIRECT_M8` | `unset (auto)` | `lossless` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:297` |
| `STRATA_B32_DIRECT_MAX_M` | `12` | `lossless` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:309` |
| `STRATA_B32_DIRECT_NT2` | `unset (auto)` | `lossless` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:441` |
| `STRATA_B32_DN_CAP` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:348` |
| `STRATA_B32_DN_VEC4` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:379` |
| `STRATA_B32_EF_FIX` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:421` |
| `STRATA_B32_FUSE_SHEXP` | `1 on sm_120 (0 elsewhere)` | `lossless` | 2 | `engines/qwen/strata_batch32_moe_tc.cuh:456` |
| `STRATA_B32_GU_ACT_F16` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:533` |
| `STRATA_B32_GU_CAP` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:340` |
| `STRATA_B32_GU_DONE_OVERLAP` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:476` |
| `STRATA_B32_GU_NO_M16` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:461` |
| `STRATA_B32_MAX_GROUPS` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:332` |
| `STRATA_B32_PERS_COLD1` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:393` |
| `STRATA_B32_RAW_PERS` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:608` |
| `STRATA_BURST_SSE_COALESCE` | `false` (default OFF) | `perf-tuning` | 1 | `zig/src/engine.zig:2425` |
| `STRATA_CP2_FINE_TILE` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1049` |
| `STRATA_DENSE_8ROW` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:711` |
| `STRATA_DENSE_DR_P6` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:813` |
| `STRATA_DENSE_DR_P6_R16` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:828` |
| `STRATA_DENSE_EVICT_FIRST` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:798` |
| `STRATA_DENSE_KS4` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:726` |
| `STRATA_DENSE_KS4_BAL` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:741` |
| `STRATA_DENSE_MULTI_KS4` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:769` |
| `STRATA_DEVLOOP_DIRECT_CAP` | `1 (on)` | `lossless` | 1 | `engines/qwen/strata_spec_devloop.cuh:1051` |
| `STRATA_DF2_DR_P6` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:402` |
| `STRATA_DF2_FAST_ATTN_RED` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:361` |
| `STRATA_DF2_FAST_SWIGLU` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:313` |
| `STRATA_DF2_FAST_WALK` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:321` |
| `STRATA_DF2_FUSE_CONV_NORM` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:369` |
| `STRATA_DF2_FUSE_F16_H` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:305` |
| `STRATA_DF2_FUSE_QROPE_KV` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:377` |
| `STRATA_DF2_FUSE_S2` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:329` |
| `STRATA_DF2_LM_CARVEOUT` | `-1` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:273` |
| `STRATA_DF2_LM_EF` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:255` |
| `STRATA_DF2_LM_FUSE_CTAS` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:293` |
| `STRATA_DF2_LM_FUSE_TOPK` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:285` |
| `STRATA_DF2_LM_KSTEP` | `4` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:263` |
| `STRATA_DF2_PAR_WCAND` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:353` |
| `STRATA_DF2_SEQ_CAL` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:385` |
| `STRATA_DF2_TAP_F32` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:154` |
| `STRATA_DR_P6_HC_FUSE` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:880` |
| `STRATA_DR_P6_R32_V2` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:894` |
| `STRATA_DR_P6_R32_WIDE` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:936` |
| `STRATA_DR_P6_R64_CFG` | `1` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:847` |
| `STRATA_DR_P6_R64_RED` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:864` |
| `STRATA_DR_P6_W1_BA` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:922` |
| `STRATA_DR_P6_WIDE_KS` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:978` |
| `STRATA_FUSED_COMBINE` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:229` |
| `STRATA_FUSED_LM_CTAS` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_lossless_kernels.cuh:1270` |
| `STRATA_FUSED_LM_W8` | `-1` | `perf-tuning` | 1 | `engines/qwen/strata_lossless_kernels.cuh:1265` |
| `STRATA_GDN_CONV_L2_PAR` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:3740` |
| `STRATA_GDN_CONV_L2_V2` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:3733` |
| `STRATA_GDN_FUSE_BA_DR` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:646` |
| `STRATA_GDN_ROLLBACK_FUSE` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:532` |
| `STRATA_GDN_VSPLIT` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_attn_gdn.cu:8071` |
| `STRATA_GDN_W16C_2W` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:8075` |
| `STRATA_GDN_WY_SPLIT_BT` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_gdn_tc_wy.cuh:3245` |
| `STRATA_GQA_FUSE_MERGE` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_scale_kernels.cuh:9168` |
| `STRATA_HC_COMB_B512` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:963` |
| `STRATA_HC_DOWN_1PASS` | `0` | `perf-tuning` | 3 | `engines/qwen/qwen_config.h:233` |
| `STRATA_HC_DOWN_1PASS_TC` | `1` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:69` |
| `STRATA_HC_DOWN_R32_B512` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:137` |
| `STRATA_HC_DOWN_SK` | `16` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:125` |
| `STRATA_HC_DOWN_SPLITK` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:98` |
| `STRATA_HC_DOWN_SPLITK_SK` | `16` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:126` |
| `STRATA_HC_FUSE_B256` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:194` |
| `STRATA_HC_FUSE_COMB` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:184` |
| `STRATA_HC_FUSE_DOWN_UP` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:164` |
| `STRATA_HC_FUSE_MOE_RED` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:239` |
| `STRATA_HC_FUSE_WUP_POS` | `0 (off)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:174` |
| `STRATA_HC_UP_D16` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:153` |
| `STRATA_HC_UP_SOA` | `auto (1 on >=80 SMs, else 0)` | `perf-tuning` | 1 | `engines/qwen/qwen_loader.cu:3861` |
| `STRATA_LT_MIN_M` | `256` | `perf-tuning` | 1 | `engines/common/quant/quant_dispatch.cuh:288` |
| `STRATA_NARMER_KEEP_NVME_FILE` | `unset (path)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_qsa_4m.cuh:2219` |
| `STRATA_NO_B32_DIRECT_M8` | `0 (enabled; 1 disables)` | `lossless` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:296` |
| `STRATA_NO_DENSE_EVICT_FIRST` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:797` |
| `STRATA_NO_DF2_LM_EF` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:246` |
| `STRATA_NO_DR_P6_HC_FUSE` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:879` |
| `STRATA_NO_F16IN_M23` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/qwen_devloop.cu:146` |
| `STRATA_NO_FUSED_COMBINE` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:563` |
| `STRATA_NO_GDN_CONV_L2_FUSE` | `0 (enabled; 1 disables)` | `perf-tuning` | 3 | `engines/qwen/qwen_config.h:230` |
| `STRATA_NO_HC_FAST_BF16` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:519` |
| `STRATA_NO_HC_TURBO` | `0 (enabled; 1 disables)` | `perf-tuning` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:50` |
| `STRATA_NO_P4A_M1` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_attn_gdn.cu:8988` |
| `STRATA_NO_ROUTER_FUSE_GEMM_BATCH` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/common/quant/quant_ptx_helpers.cuh:618` |
| `STRATA_NO_ROUTER_FUSE_SMALL` | `0 (enabled; 1 disables)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:527` |
| `STRATA_OVL_ALT0` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:635` |
| `STRATA_OVL_EMA_FRAC` | `0.40` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:655` |
| `STRATA_OVL_MAX_K` | `auto` (`7` for `K<=7`, `min(K, 15)` for `K>7`; `3..15`) | `lossless` | 1 | `engines/qwen/strata_spec_devloop.cuh:719` |
| `STRATA_OVL_TAU` | `0.40 (0.0 if OVL_PJOINT=0)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:610` |
| `STRATA_PDL_ATTN` | `unset (auto)` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:3777` |
| `STRATA_ROUTER_BLK` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:232` |
| `STRATA_ROUTER_EXP_L1` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:2411` |
| `STRATA_ROUTER_FULL_X16` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:2383` |
| `STRATA_ROUTER_FUSE_BATCH` | `0` | `perf-tuning` | 3 | `engines/qwen/qwen_config.h:231` |
| `STRATA_ROUTER_FUSE_GEMM_BATCH` | `unset (auto)` | `perf-tuning` | 2 | `engines/common/quant/quant_ptx_helpers.cuh:619` |
| `STRATA_ROUTER_N512` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:2397` |
| `STRATA_ROUTER_P3_WARPS` | `0` | `perf-tuning` | 2 | `engines/common/quant/quant_hc_combine.cuh:2338` |
| `STRATA_ROUTER_P5_COOP_M16` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1035` |
| `STRATA_ROUTER_R2` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:2369` |
| `STRATA_ROUTER_R8` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_hc_combine.cuh:2425` |
| `STRATA_ROUTER_RAGGED_P5` | `1 (on)` | `perf-tuning` | 2 | `engines/qwen/qwen_moe.cu:4457` |
| `STRATA_SAMPLED_PMIN_EMA_SCALE` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:187` |
| `STRATA_SAMPLED_TREE4` | `1` | `perf-tuning` | 1 | `engines/qwen/strata_sampled_spec_turbo.cuh:195` |
| `STRATA_SDL_S12` | `1 (on)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:578` |
| `STRATA_SHEXP_CTA_CAP` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:459` |
| `STRATA_SHEXP_HC_COMB_B512` | `unset (auto)` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:660` |
| `STRATA_SHEXP_KS4` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:234` |
| `STRATA_TARGET_SHORTLIST_ALLOW_PREFIX` | `0 (off; 1 allows token-ID prefix fallback when no vmap is found)` | `experimental` | 1 | `engines/qwen/strata_hyperdrive_lmhead.cuh:2757` |
| `STRATA_V7_DENSE_KS4` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:236` |
| `STRATA_WIDE_HC_SPLIT` | `4` | `perf-tuning` | 1 | `engines/qwen/qwen_moe.cu:571` |

## V16 Runtime Tuning Keys (Lossless 0.000000 KL)

Total: **22** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site | Notes |
|---|---|---|---:|---|---|
| `STRATA_GDN_W32C_4W` | `1` | `lossless` | 1 | `engines/qwen/qwen_attn_gdn.cu:3761` | 1-wave 4-warp `v4_w32c_4w` GDN recurrence |
| `STRATA_GDN_DEFER_CONV` | `1` | `lossless` | 1 | `engines/qwen/qwen_attn_gdn.cu:3747` | Defers 3-tap conv state commit to `cuda_commit_deferred_gdn` |
| `STRATA_GDN_PDL` | `1` (`0` if `STRATA_NO_PDL=1`) | `lossless` | 1 | `engines/qwen/qwen_attn_gdn.cu:3768` | Scoped Blackwell PDL overlap across GDN stages |
| `STRATA_ATTN_PDL` | `1` (`0` if `STRATA_NO_PDL=1`) | `lossless` | 1 | `engines/qwen/qwen_attn_gdn.cu:3776` | Scoped Blackwell PDL overlap across Full-Attn stages |
| `STRATA_GDN_FUSE_VCONV` | `0` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:3754` | Opt-in V-conv fusion into recurrence prologue |
| `STRATA_GDN_L2_DIET` | `0` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:3792` | Opt-in L2 diet scratch reuse for deferred tree state |
| `STRATA_GDN_FUSE_NORM_GATE` | `0` | `perf-tuning` | 2 | `engines/qwen/qwen_attn_gdn.cu:3799` | Opt-in norm+gate fusion into GDN recurrence |
| `STRATA_GQA8_DYN_NS` | `0` | `perf-tuning` | 1 | `engines/qwen/qwen_attn_gdn.cu:3785` | Opt-in dynamic Split-K wave cap for GQA-8 attention |
| `STRATA_HC_DOWN_SPLITK_PDL` | `sm_120a+` (`0` if `STRATA_NO_PDL=1`) | `lossless` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:111` | Scoped PDL on `k_m9_hc_fused_down_up_r16_q8p` independent of global `STRATA_PDL` |
| `STRATA_DF2_SHORT_VOCAB` | `98304` (`sm_80+`, `V>=131072`) | `lossless` | 3 | `engines/qwen/qwen_loader.cu:5348` | Planar-P6 DF2 draft shortlist + `dyn_ctx` (`0` forces full 248K) |
| `STRATA_DF2_DYN_CTX` | `1` | `lossless` | 1 | `engines/qwen/strata_dflash2.cuh:411` | Scores prompt/context rows outside shortlist against exact full `lm_head` |
| `STRATA_DF2_FUSE_GATE_UP_SWIGLU` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_dflash2.cuh:436` | Opt-in fused DF2 FFN gate+up+SwiGLU kernel |
| `STRATA_OVL_PJOINT` | `1` | `lossless` | 1 | `engines/qwen/strata_spec_devloop.cuh:589` | Joint top-1 probability OVL launch gate (`STRATA_OVL_TAU`, `STRATA_OVL_TREE`) |
| `STRATA_OVL_TREE` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:600` | Opt-in overlapped DF2 draft on tree rounds (`STRATA_OVL_TREE_TAU`) |
| `STRATA_OVL_TREE_TAU` | `max(ovl_tau, 0.45)` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:623` | Joint top-1 probability threshold for tree rounds and `k_eff > 7` OVL launches |
| `STRATA_LM_FUSED_SAMPLED_TOPK` | `1` | `lossless` | 1 | `engines/qwen/strata_lossless_kernels.cuh:1414` | Fused sampled Top-K LM head (`lm_mode=8/9`) |
| `STRATA_LM_CERT_CTAS` | SM-aware (`340` on 170-SM) | `lossless` | 1 | `engines/qwen/strata_lm_cert_skip.cuh:110` | Runtime CTA count for `SLMC01` Cauchy-Schwarz scan |
| `STRATA_ROUTER_RAW_BF16` | `0` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1022` | Opt-in 128-CTA 4-warp zero-dynamic-SMEM raw-BF16 router |
| `STRATA_DR_P6_INCTA_KS` | `0` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:992` | Opt-in in-CTA 8-warp K-split Planar-P6 dense GEMM |
| `STRATA_DR_P6_R16_SLIDE` | `0` | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1007` | Opt-in `R_CTA=16` sliding-prefetch Planar-P6 dense GEMM |
| `STRATA_B32_DN_SLIM` | `0` | `perf-tuning` | 2 | `engines/qwen/strata_batch32_moe_tc.cuh:4815` | Opt-in slim-SMEM direct `act_h` read in B32 MoE Down (`s128`) |
| `STRATA_B32_GU_2STG` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_batch32_moe_tc.cuh:518` | Opt-in 2-stage SMEM `r32` B32 MoE Gate+Up |

## V17 Runtime Tuning Keys (Lossless 0.000000 KL)

Total: **49** variable(s).

| Env Var | Default | Safety Class | Refs | First Definition Site | Notes |
|---|---|---|---:|---|---|
| `STRATA_GQA8_MSHARED_TC` | `1` (`sm_86`/`sm_89`, `0` on `sm_120a`/`sm_121a`/HIP) | `lossless` | 1 | `engines/qwen/qwen_engine_state.cuh:26` | M-shared `BM=4 x G=8` FP16 Tensor Core (`m16n8k16`) NVFP4 Split-K attention (`k_attn_gqa8_mshared_tc_splitk_nvfp4`) |
| `STRATA_HC_V17_2K` | `1` (`sm_120a+`, or `sm_86+` with `sms>=80`) | `lossless` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:187` | 2-kernel MMA Q8_P Hyper-Connection (`SK=16` down + `256`-CTA up, PDL on `sm_120a+`) |
| `STRATA_HC_V17_FUSE_COMB` | `1` (`sm_86+`) | `lossless` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:206` | Fuses Phase-0 `Combine + RMSNorm` (Mode 1 + Mode 2 MoE reduce) directly into `k_v17_hc_down_q8p_mma_reg` |
| `STRATA_HC_V17_UP_BAL` | `1` (`sm_86+`) | `lossless` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:8121` | Wave-balanced `k_v17_hc_up_q8p_mma_reg` grid (`340` 5090 / `328` 3090 / `256` 4090; `0` reverts to `256`) |
| `STRATA_HC_V17_M1` | `1` (`sm_86+`) | `lossless` | 1 | `engines/qwen/strata_blackwell_moonshot.cuh:8131` | Extends V17 2K HC MMA + Mode-1/2 `FUSE_COMB` (`BM=4`) to `M == 1` decode rounds |
| `STRATA_ROUTER_V17_2S` | `1` (`sm_120a+`, or `sm_86+` with `sms>=80`) | `lossless` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1396` | 2-stage BF16 MoE router (`SK=8` S1 + 1-CTA S2 for `M=2..8`, fenced multi-CTA for `M=1,9..16`; PDL disabled to avoid `sm_120a` S1->S2 race) and in-place zero-VRAM alias on `< 28 GiB` GPUs |
| `STRATA_ROUTER_V17_1CTA` | `1` | `lossless` | 1 | `engines/common/quant/quant_hc_combine.cuh:3865` | 1-CTA Stage-2 router reduction for `M=2..8` (`0` forces fenced multi-CTA Stage-2) |
| `STRATA_DR_P6_INCTA_KS4` | `1` (`sm_120a+`, or `sm_86+` with `sms>=80`) | `lossless` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1007` | Wave-balanced in-CTA `KS={8,4,2}` zero-atomic Planar-P6 dense GEMM (`rows in [256,2560]`, wide `cols` incl. DF2) |
| `STRATA_DR_P6_MULTI_WB` | `0` (opt-in `=1`; `0` uses default `wb_r8_ks1`) | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1024` | Opt-in wave-balanced in-CTA K-split multi-matrix Planar-P6 GEMM (`wb_ks2` / `wb_ks4`); `0` uses bit-exact `wb_r8_ks1` |
| `STRATA_DR_P6_PDL` | `1` (`sm_120a+`, `0` if `STRATA_NO_PDL=1`) | `lossless` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1368` | Scoped Blackwell PDL overlap on Planar-P6 dense kernels |
| `STRATA_MOE_PDL` | `1` (`sm_120a+`, `0` if `STRATA_NO_PDL=1`) | `lossless` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1382` | Scoped Blackwell PDL overlap between B32 MoE Gate+Up and Down |
| `STRATA_FUSED_LM_SM8X` | `0` (opt-in `=1` on `sm_86`/`sm_89`) | `perf-tuning` | 1 | `engines/common/quant/quant_ptx_helpers.cuh:1116` | Opt-in A/B enable for pure-`sm_80+` fused `lm_head` kernels on `sm_86`/`sm_89` (overridden by `STRATA_NO_FUSED_LM` / `STRATA_FORCE_FUSED_LM`) |
| `STRATA_NO_MOE_MIXED_P6` | `0` (enabled) | `lossless` | 2 | `engines/qwen/qwen_loader.cu:1693` | Disables mixed Planar-P6 + raw outlier expert packing (`1` forces uniform raw) |
| `STRATA_NO_MOE_INPUT_SCALE` | `0` (enabled) | `lossless` | 1 | `engines/qwen/qwen_runtime_impl.cuh:1697` | Disables auto-loading calibrated ModelOpt per-expert MoE `input_scale` tensors (`1` falls back to dynamic per-token `s2`) |
| `STRATA_GDN_K4_1W` | `1` (`sm_80+`) | `lossless` | 1 | `engines/qwen/qwen_attn_gdn.cu:3934` | 1-wave 8-warp 256-thread `k_gdn_conv_silu_l2_batch_seqs_k4_v17_1w` conv+SiLU+L2 kernel |
| `STRATA_PLE_ANON` | `auto` (`auto\|0\|1`) | `lossless` | 1 | `engines/qwen/qwen_loader.cu:2656` | Controls discrete PCIe anonymous RAM (`MADV_HUGEPAGE`) PLE shard backing |
| `STRATA_PLE_NO_PREFAULT` | `0` | `perf-tuning` | 2 | `engines/qwen/strata_ondevice_loop.cuh:579` | Opt-out of one-shot 4 KiB `k_sdl_ple_gpu_prefault` on HMM/UMA (`pageable != 0`) host PLE paths (pinned `pageable == 0` skips prefault automatically) |
| `STRATA_DF2_HOP2_CASCADE` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:640` | Opt-in 2-hop DFlash-2 draft cascade (`STRATA_DF2_HOP2_TAU`, `STRATA_DF2_HOP2_SELFKV`) |
| `STRATA_DF2_HOP2_TAU` | `0.45` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:650` | Hop-1 joint top-1 probability threshold to trigger Hop-2 Cascade |
| `STRATA_DF2_HOP2_SELFKV` | `0` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:412` | Copy Hop-1 intra-layer FP16 K/V into `d_ovl_kc`/`vc` so Hop-2 attends to `ovl_len=K` |
| `STRATA_WIDE_TREE_S16` | `0` | `perf-tuning` | 2 | `engines/qwen/strata_dflash2.cuh:403` | Opt-in `S=16` wide speculative verification tree |
| `STRATA_OVL_MAP` | `0` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:617` | Opt-in MAP overlapped DFlash-2 draft |
| `STRATA_OVL_MAP_TAU` | `0.36` | `perf-tuning` | 1 | `engines/qwen/strata_spec_devloop.cuh:627` | Minimum MAP landing probability to launch single-hypothesis OVL |
| `STRATA_ADAPT2_LOW_EMA_S4` | `1` | `lossless` | 1 | `engines/qwen/strata_spec_devloop.cuh:759` | `F_{-1}`-measurable EMA-aware `S=4` throttling in `adapt2` for low-acceptance rounds (`0` disables) |
| `STRATA_ADAPT2_S4_EMA` | `2.05` | `lossless` | 1 | `engines/qwen/strata_spec_devloop.cuh:768` | EMA acceptance threshold below which `adapt2` routes to `S=4` (`K=3`) to cut MoE active experts in half |
| `STRATA_DF2_TC_ATTN` | `1` (`sm_80+`, `0` on HIP) | `lossless` | 1 | `engines/qwen/strata_dflash2.cuh:448` | Tensor-Core M-shared FlashAttention-2 Split-KV GQA-4 attention for DFlash-2 draft (`0` forces SIMT) |
| `STRATA_DF2_PDL` | `1` (`sm_120a+`, `0` if `STRATA_NO_PDL=1`) | `lossless` | 1 | `engines/qwen/strata_dflash2.cuh:465` | End-to-end Blackwell PDL overlap chain across DFlash-2 draft kernels |
| `NEUTR_SM86_WAVE_OPT` | `1` (`sm_86`) | `lossless` | 1 | `engines/glimmer/strata_glimmer_sm8x_peak.cuh:2520` | Glimmer `sm_86` wave-balanced `O`-proj `m16` kernel (regressive `qkvg` variant removed) |
| `NEUTR_SM86_DF2_F16ACC_SEL` | `0` | `perf-tuning` | 2 | `engines/glimmer/dflash2/dflash2_engine.cuh:735` | Opt-in FP16-accum DF2 selector on `sm_86` (default OFF to preserve exact acceptance) |
| `NEUTR_VISION_CACHE_MB` | `0` (`0..16384`) | `lossless` | 1 | `zig/src/cli_config.zig:795` | Opt-in host-RAM SHA-256 VisionCache cap in MiB (`0` disables; `0 B` persistent GPU VRAM; bit-exact BF16 reuse on `:8085` and `:8086`) |
| `STRATA_NO_B32_FUSE_SHEXP` | `0` | `lossless` | 2 | `engines/qwen/strata_batch32_moe_tc.cuh:457` | Kill-switch disabling `sm_120` default-ON 9th-route NVFP4 shared-expert fusion (`NVFP4_SH9`) and reverting `strata_moe_tc_min_m()` default back to `8` |
| `STRATA_EXP_RACE_SPEC` | `1` | `lossless` | 1 | `engines/qwen/qwen_engine_state.cuh:2681` | Exact SplitMix64 Exponential-Race (`exp_race_draw`) lossless `T > 0` speculative verification (`0.000000 KL`) |
| `STRATA_WIDE_VERIFY` | `1` | `lossless` | 1 | `engines/qwen/qwen_engine_state.cuh:2686` | Host-orchestrated `B = 1` wide target verify (`W = 32 / 64`) when `WideVerifyPolicy` authorizes escalation on long Shadow Suffix continuations |
| `NEUTR_SLEEP_ON_IDLE_SEC` | `0` | `lossless` | 1 | `zig/src/cli_config.zig:812` | Auto-sleep idle timeout in seconds (`0` disables; overridden by `--sleep-on-idle <sec>`) for zero-recapture VMM GPU sleep |
| `NEUTR_SLEEP_LEVEL` | `1` (`1..2`) | `lossless` | 1 | `zig/src/cli_config.zig:820` | Default VMM GPU sleep level (`1` = host RAM weight backup + instant wake; `2` = discard backing; overridden by `--sleep-level <1|2>`) |
| `NEUTR_KV_CODEC` | `off` (`off\|cpu\|gpu`) | `lossless` | 6 | `engines/qwen/qwen_config.h:307` | Bit-exact `NTLK` lossless KV and GDN recurrent-state compression mode (`0.000000 KL`, permitted on `:8085` and `:8086`; overridden by `--lossless-kv-compression`) |
| `NEUTR_KV_CODEC_GREEN_CTX` | `0 (off)` | `lossless` | 6 | `engines/qwen/qwen_config.h:320` | Enable disjoint CUDA 13 Green Context SM partition for GPU `NTLK` codec stream (falls back cleanly to low-priority non-blocking stream when unsupported; overridden by `--kv-codec-green-ctx`) |
| `NEUTR_KV_CODEC_SMS` | `8` (`1..256`) | `lossless` | 6 | `engines/qwen/qwen_config.h:321` | Requested SM count for disjoint CUDA 13 Green Context KV codec partition (clamped to device alignment and headroom; overridden by `--kv-codec-sms`) |
| `NEUTR_ASYNC_GRAMMAR` | `auto` (`off\|auto\|on`) | `lossless` | 2 | `zig/src/cli_config.zig:837` | Async mid-graph `MappedHost` grammar delivery mode at full `W > 1` (`auto` = arbitrary regex/CFG/Lark/GBNF/JSON-Schema and Glimmer complex-schema fallback; `on` = also routes Qwen XML tools and Glimmer `B > 1` WarpPDA through mailbox; `off` = disabled; overridden by `--async-grammar`) |
| `NEUTR_GRAMMAR_TIMEOUT_MS` | `500` (`10..30000`) | `lossless` | 2 | `engines/qwen/qwen_config.h:322` | GPU watchdog timeout in milliseconds for async `MappedHost` grammar mailbox response before fail-closed stop |
| `NEUTR_GRAMMAR_MAX_COMPACT_ROWS` | `128` (`16..512`) | `lossless` | 2 | `engines/qwen/qwen_config.h:323` | Maximum deduplicated compact bitmask rows per staging frame in the async `MappedHost` grammar mailbox |
| `STRATA_TMA_SPLITK_REDUCE` | `0 (off)` (`0\|1\|2`) | `perf-tuning` | 2 | `engines/common/strata_blackwell_tma_splitk.cuh:87` | Opt-in 1-wave Split-K BF16 decode GEMM in Qwen dispatch (`1` = Blackwell `sm_120a`/`sm_121a` hardware 2-D TMA reduce with deterministic two-stage fallback on `sm_86`/`sm_89` or when `STRATA_DETERMINISTIC=1`; `2` = explicit deterministic two-stage Split-K) |
| `STRATA_SM_QUOTA_COUNT` | `0 (off)` | `lossless` | 1 | `engines/common/strata_locality_domain_compat.cuh:336` | Explicit hardware SM quota count for CUDA 12.4+/13.5 Green Context / Locality Domain process stream partitioning |
| `STRATA_SM_QUOTA_PCT` | `0.0 (off)` | `lossless` | 1 | `engines/common/strata_locality_domain_compat.cuh:337` | Percentage `(0..100]` of GPU SMs for hardware Green Context process stream partitioning (overridden by `STRATA_SM_QUOTA_COUNT`) |
| `STRATA_LOCALITY_DOMAIN_ID` | `-1 (unset)` | `lossless` | 1 | `engines/common/strata_locality_domain_compat.cuh:338` | Target CUDA 13.5+ Locality Domain ID (`0..15`) for hardware SM partition affinity |
| `STRATA_SM_QUOTA_IGNORE_COSCHED` | `0 (off)` | `perf-tuning` | 1 | `engines/common/strata_locality_domain_compat.cuh:343` | Allow fine SM split granularity ignoring coscheduled SM alignment when creating Green Context SM quota partitions |
| `STRATA_SM_QUOTA_SUPPLEMENTAL_SMS` | `1 (on)` | `perf-tuning` | 1 | `engines/common/strata_locality_domain_compat.cuh:344` | Allow CUDA 13.5+ supplemental SMs flag when splitting SMs inside a requested locality domain |
| `STRATA_RESSERVE_MEXT` | `0 (off)` | `experimental` | 1 | `engines/common/quant/quant_dispatch.cuh:16` | Opt-in ResServe M-Ext two-pass base+residue NVFP4 decode precision recovery (`arXiv:2611.08713`) for raw `GGML_NVFP4` matrices |
| `GLIMMER_HYPERFLASH_MAX_HOPS` | `2` (`1..4`) | `lossless` | 1 | `engines/glimmer/glimmer_flash_cabi_lifecycle.cuh:55` | Maximum Bellman-gated Reflexive Multi-Hop Hyper-Flash cascade hops (`2` = default CascadeDF2 M=32; `3` or `4` opts into Tree-64 3/4-hop cascade + `M64_SAM_EXTEND`) |

## V17 Hyper Subsystem Runtime Keys

Total: **22** variable(s). All opt-in (`default OFF` unless enabled via parent master toggle); strictly isolated between `:8085` lossless (`0.000000 KL`) and `:8086` experimental tiers.

| Env Var | Default | Safety Class | Refs | First Definition Site | Notes |
|---|---|---|---:|---|---|
| `NEUTR_HYPER_GRAMMAR` | `0 (off)` | `lossless` | 1 | `zig/src/glimmer_server.zig:232` | Enables `0.000000 KL` Hyper-Grammar forced-run prefix splicing for deterministic grammar/tool-call spans (`WarpPDA` + mailbox) |
| `NEUTR_HYPER_GRAMMAR_MAX_RUN` | `32` (`1..63`) | `lossless` | 1 | `zig/src/glimmer_server.zig:244` | Maximum deterministic forced-run token length spliced per speculative step when `NEUTR_HYPER_GRAMMAR=1` |
| `NEUTR_HYPER_GRAMMAR_SINGLETON` | `0 (off)` | `lossless` | 2 | `zig/src/glimmer_server.zig:237` | Enables zero-byte `MappedHost` mailbox singleton sentinel `-(3 + forced_tok_id)` skipping 25-31 KiB 1-hot bitmask DMA when `allowed == 1` |
| `NEUTR_HYPER_PREFIX_PREFETCH` | `0 (off)` | `lossless` | 2 | `zig/src/glimmer_server.zig:251` | Enables `0.000000 KL` Value-of-Information (VoI)-gated tool-turn `O_DIRECT` NVMe prefix prefetch + background `NTLK` staging (`1.25x` VMM headroom guard) |
| `STRATA_HYPERMOE_TREE_CTRL` | `0 (off)` | `lossless` | 2 | `engines/qwen/qwen_config.h:399` | Qwen4 Hyper-MoE Mode A (`0.000000 KL`): Coupon-Collector Bellman speculative tree-width controller (`M* in {4, 8, 16, 24, 32}`) paired with `kGdnMaxPendS=32` |
| `STRATA_HYPERMOE_DRAM_BW_GBPS` | `240.0` (`40.0..4000.0`) | `perf-tuning` | 2 | `engines/qwen/qwen_config.h:400` | Sustained DRAM bandwidth (GB/s) parameter for the Hyper-MoE Mode A Coupon-Collector Bellman cost model |
| `STRATA_HYPERMOE_MASS_EPS` | `0.0` (`0.0..0.40`) | `experimental` | 2 | `engines/qwen/qwen_config.h:401` | Qwen4 Hyper-MoE Mode B (`> 0.0` enables): depth-aware router-mass expert pruning epsilon restricted to the 24 audited safe middle GDN layers (`k_l(m) in [min_k, 8]`) |
| `STRATA_HYPERMOE_DEPTH_GAMMA` | `0.12` (`0.0..0.50`) | `experimental` | 2 | `engines/qwen/qwen_config.h:402` | Hyper-MoE Mode B speculative verification depth slope scaling allowed pruned tail mass along tree depth |
| `STRATA_HYPERMOE_MIN_K` | `2` (`2..8`) | `experimental` | 2 | `engines/qwen/qwen_config.h:403` | Hyper-MoE Mode B minimum retained routed experts per token on eligible safe middle GDN layers |
| `STRATA_HYPERLOOP` | `0 (off)` | `experimental` | 2 | `engines/qwen/qwen_config.h:404` | Qwen4 Hyper-Loop master toggle enabling Bellman reflexive loop depth, lockstep batch halting, hole-free multi-bank floor, U-Loop suffix spans, and LatentLoop early-pass thinning |
| `STRATA_HYPERLOOP_MAX_T` | `4` (`1..8`) | `experimental` | 2 | `engines/qwen/qwen_config.h:405` | Maximum reflexive loop depth `T_max` when `STRATA_HYPERLOOP=1` |
| `STRATA_HYPERLOOP_COST_LAMBDA` | `0.15` (`0.0..10.0`) | `experimental` | 2 | `engines/qwen/qwen_config.h:406` | Bellman marginal per-pass compute cost penalty (`lambda`) controlling reflexive loop depth selection and mid-loop velocity halting |
| `STRATA_HYPERLOOP_ULOOP` | `1 (on when HYPERLOOP=1)` | `experimental` | 2 | `engines/qwen/qwen_config.h:407` | Enables U-Loop non-uniform intermediate suffix spans with anchored re-entry (`arXiv:2612.41726`), strictly gated on hole-free KV/GDN bank and anchor-manifold safety invariants |
| `STRATA_HYPERLOOP_EARLY_TOPK` | `4` (`2..8`) | `experimental` | 2 | `engines/qwen/qwen_config.h:408` | LatentLoop early-visit MoE routed expert count on non-final passes (final pass always executes full `K=8`) |
| `STRATA_HYPERLMHEAD_SHORTLIST` | `0 (off)` | `experimental` | 2 | `engines/qwen/qwen_config.h:409` | Qwen4 Hyper-LMHead Tier B (`:8086` fast mode): Ancestral Tree-Walk `32K + 1K DynCtx` shortlist guard with row-compacted complement fallback |
| `STRATA_HYPERLMHEAD_MARGIN` | `0.50` (`0.0..10.0`) | `experimental` | 2 | `engines/qwen/qwen_config.h:410` | Hyper-LMHead Tier B ancestral-path `z_(1) - z_(2)` logit margin threshold below which a path row enters complement fallback |
| `STRATA_HYPERLMHEAD_PTOP1` | `0.15` (`0.0..1.0`) | `experimental` | 2 | `engines/qwen/qwen_config.h:411` | Hyper-LMHead Tier B ancestral-path active-shortlist top-1 probability threshold below which a path row enters complement fallback |
| `STRATA_HYPERLMHEAD_MAX_FB_ROWS` | `2` (`1..16`) | `experimental` | 2 | `engines/qwen/qwen_config.h:412` | Hyper-LMHead Tier B maximum compacted uncertain accepted-path rows scored against `V \ V_short` before escalating to full `248K` fallback |
| `STRATA_HYPERLMHEAD_ZERO_MAT` | `0 (off)` | `lossless` | 1 | `engines/glimmer/glimmer_config.h:724` | Glimmer Hyper-LMHead Tier A (`0.000000 KL`, `:8085` and `:8086`): zero-materialization `Tree-64` online Philox-4x32-10 ZE epilogue with exact single-row fallback |
| `STRATA_HYPERLMHEAD_TIERB` | `0 (off)` | `experimental` | 1 | `engines/glimmer/glimmer_config.h:725` | Glimmer Hyper-LMHead Tier B (`:8086` only): ancestral tree-walk `32K + 1K DynCtx` shortlist with row-compacted `M_fb <= 2` complement `Cond-IF` fallback |
| `GLIMMER_HYPERPREFILL_MULTIQ32` | `0 (off)` | `lossless` | 1 | `engines/glimmer/glimmer_config.h:726` | Glimmer Hyper-Prefill Path 1 (`0.000000 KL`, `:8085` and `:8086`): `MultiQ-32` (`32 Q/CTA`) Global NoPE FlashAttention-2 prefill reducing Global KV DRAM reads `8x` |
| `GLIMMER_HYPERPREFILL_QSA4M` | `0 (off)` | `experimental` | 1 | `engines/glimmer/glimmer_config.h:727` | Glimmer Hyper-Prefill Path 2 (`:8086` only): Centroid-Radius Cauchy-Schwarz mass-certified `QSA-4M` sparse Global NoPE prefill |

## V17 IR Coherence & Attention Monitor Runtime Keys

Total: **24** variable(s). All opt-in (`default OFF`); strictly blocked on `:8085` lossless / deterministic tiers (`0`-bit diff when OFF).

| Env Var | Default | Safety Class | Refs | First Definition Site | Notes |
|---|---|---|---:|---|---|
| `STRATA_QSA_IR_BAND` | `0 (off)` | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:93` | Enables Infrared-Band pre-RoPE subspace (`M_IR`) + per-head mean-centered block centroids + exact min/max envelope scoring in QSA / QSA-4M (`:8086` only) |
| `STRATA_QSA_IR_CENTROID_W` | `0.5` (`0.0..8.0`) | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:98` | Blend weight applied to the mean-centered normalized centroid dot product when `STRATA_QSA_IR_BAND=1` |
| `STRATA_QSA_PR_TOPK` | `0 (off)` | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:223` | Enables `O(K)` Participation-Ratio adaptive Top-K (`PR_*`) dynamic sparse KV block budget in Glimmer QSA-4M / Hyper-Prefill and Qwen4 QSA (`:8086` only) |
| `STRATA_QSA_PR_TAU` | `1.0` (`0.05..16.0`) | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:224` | Softmax temperature multiplier (`tau * sigma`) for `PR_*` effective support computation |
| `STRATA_QSA_PR_GAMMA` | `1.5` (`0.5..8.0`) | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:225` | Safety multiplier `ceil(gamma * PR_*)` converting effective support to retained middle block count `k_eff` |
| `STRATA_QSA_PR_KMIN` | `16` (`1..1024`; `32` Qwen) | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:226` | Minimum retained middle block count floor under `STRATA_QSA_PR_TOPK=1` |
| `STRATA_QSA_IR_CUT` | `0 (off)` | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:405` | Enables zero-embedder sliding-window pre-RoPE IR-key cosine semantic boundary detection on GPU QSA/QSA-4M streams (`:8086` only) |
| `STRATA_QSA_IR_CUT_W` | `16` (`2..128`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:406` | Sliding half-window length `w` (tokens/blocks) for GPU IR-key cosine `cos(K_{t-2w:t-w}, K_{t-w:t})` |
| `STRATA_QSA_IR_CUT_MIN_SEG` | `64` (`4..65536`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:407` | Minimum segment length before an online Welford cosine drop can trigger a semantic cut |
| `STRATA_QSA_IR_CUT_MAX_SEG` | `1024` (`min_seg..262144`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:408` | Maximum segment length before a forced cap cut is emitted |
| `STRATA_QSA_IR_CUT_Z` | `1.5` (`0.1..8.0`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:409` | Welford z-score drop threshold `rho_t < mu_{t-1} - z_c * sigma_{t-1}` for GPU IR boundary cuts |
| `STRATA_ORB1_IR_CUT` | `0 (off)` | `experimental` | 1 | `zig/src/ir_boundary_cut.zig:91` | Enables zero-embedder IR semantic boundary splitting for `:8086` `ORB1` Era Compaction (`era_chronicle.orb1`) and live-tail chunking |
| `STRATA_ORB1_IR_CUT_W` | `16` (`1..256`) | `experimental` | 1 | `zig/src/ir_boundary_cut.zig:92` | Sliding half-window width `w` for Zig `ORB1` IR semantic boundary detection |
| `STRATA_ORB1_IR_CUT_MIN_SEG` | `64` (`1..65536`) | `experimental` | 1 | `zig/src/ir_boundary_cut.zig:93` | Minimum segment length for Zig `ORB1` IR semantic boundary cuts |
| `STRATA_ORB1_IR_CUT_MAX_SEG` | `1024` (`min_seg..65536`) | `experimental` | 1 | `zig/src/ir_boundary_cut.zig:94` | Maximum segment length before a forced cut in Zig `ORB1` IR semantic boundary detection |
| `STRATA_ORB1_IR_CUT_Z` | `1.5` (`0.1..10.0`) | `experimental` | 1 | `zig/src/ir_boundary_cut.zig:95` | Welford z-score drop threshold `z_c` for Zig `ORB1` IR semantic boundary detection |
| `STRATA_HYPERLOOP_ATTN_MONITOR` | `0 (off)` | `experimental` | 2 | `engines/common/strata_ir_coherence.cuh:604` | Enables training-free robust Median/MAD attention `Lock` vs. `Mirror` monitor feeding Qwen4 `STRATA_HYPERLOOP=1` depth escalation (`:8086` only) |
| `STRATA_ATTN_LOCK_Z_THRESH` | `2.0` (`0.25..10.0`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:605` | Robust z-score excess floor `P_u` required for isolated attention `Lock` classification |
| `STRATA_ATTN_LOCK_R_MIN` | `0.08` (`0.01..0.99`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:606` | Minimum peak isolation ratio `s_u = (P_u - D_u) / P_u` required for attention `Lock` |
| `STRATA_ATTN_LOCK_M_COH` | `0.20` (`0.01..0.99`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:607` | Minimum top-1 vs. top-2 excess coherence margin `M_2` required for attention `Lock` |
| `STRATA_ATTN_LOCK_PR_MAX` | `6.0` (`1.1..64.0`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:608` | Maximum effective support `PR_*(e)` for sharp attention `Lock` |
| `STRATA_ATTN_LOCK_PEAK_PAD` | `2` (`0..16`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:611` | Block neighborhood radius excluded around dominant peak `j_u` when computing distractor ceiling `D_u` |
| `STRATA_ATTN_MIRROR_M3_MIN` | `0.15` (`0.01..0.99`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:609` | Minimum forward/reverse geometric-mean dominance ratio `M_3` for `Mirror` echo detection |
| `STRATA_ATTN_MIRROR_SYM_TH` | `0.68` (`0.10..0.999`) | `experimental` | 1 | `engines/common/strata_ir_coherence.cuh:610` | Normalized forward/reverse geometric symmetry floor triggering `Mirror` depth escalation |
| `STRATA_ORB1_IR_CUT_SNAP_R` | `0 (off)` (`0..64`) | `experimental` | 1 | `zig/src/ir_boundary_cut.zig:103` | Local cosine-minimum boundary snap radius (`rho_bar(x*) + 1e-4 < rho_bar(x) => x <- x*`) refining semantic `ORB1` cuts (`:8086` only; forced `0` on `:8085`) |
| `STRATA_SELKV_OUTPUT_CERT` | `0 (off)` | `experimental` | 1 | `engines/glimmer/strata_glimmer_selective_kv.cuh:120` | Enables value-aware output-ball radius certification and anytime incremental cold-block pull in Glimmer `--selective-kv` (`:8086` superluminal only) |
| `STRATA_SELKV_OUTPUT_EPS` | `0.05` (`1e-6..2.0`) | `experimental` | 1 | `engines/glimmer/strata_glimmer_selective_kv.cuh:121` | Maximum certified output L2 error radius allowed before anytime cold-block pull or exact fallback under `STRATA_SELKV_OUTPUT_CERT=1` |
| `STRATA_SELKV_ANYTIME_PULL_K` | `4` (`0..16`) | `experimental` | 1 | `engines/glimmer/strata_glimmer_selective_kv.cuh:122` | Maximum highest-slack cold blocks incrementally pulled into the exact active set before full exact fallback under `STRATA_SELKV_OUTPUT_CERT=1` |
| `STRATA_HYPERLMHEAD_ARGMAX_CERT` | `0 (off)` | `experimental` | 2 | `engines/qwen/strata_qwen_hyperlmhead.cuh:93` | Enables exact greedy argmax margin certificate gating in Qwen4 and Glimmer Tier B shortlist ancestral tree-walk (`:8086` only; preserves OOV fail-closed) |
| `STRATA_HYPERLMHEAD_PERT_RADIUS` | `0.0` (`0.0..10.0`) | `experimental` | 2 | `engines/qwen/strata_qwen_hyperlmhead.cuh:94` | Output-ball perturbation radius `R` for Tier B shortlist+complement exact greedy argmax certification (`:8086` only) |
| `STRATA_HYPERLOOP_ARGMAX_CERT` | `0 (off)` | `experimental` | 1 | `engines/qwen/strata_qwen_hyperloop.cuh:78` | Enables exact greedy argmax early-exit halt certificate in Qwen4 Hyper-Loop mid-loop halting (`:8086` only) |
| `STRATA_HYPERLOOP_WDIFF_BOUND` | `2.0` (`0.01..100.0`) | `experimental` | 1 | `engines/qwen/strata_qwen_hyperloop.cuh:82` | All-challenger upper bound on `max_{j != k} ||w_j - w_k||_2` (e.g. `2 * max_v ||w_v||_2`, NOT runner-up-only `||w_2 - w_1||_2`) used by `STRATA_HYPERLOOP_ARGMAX_CERT=1` to certify early-exit argmax preservation across the full vocabulary |

## Indirect / Table-Driven Keys (Not Literal in `getenv`)

These 5 variables appear as string constants/tables passed indirectly to `getenv` / `std.posix.getenv` rather than literal arguments:

| Env Var | Default | Safety Class | First Reference | Notes |
|---|---|---|---|---|
| `STRATA_L20_TAU` | `unset (auto)` | `perf-tuning` | `engines/qwen/strata_dflash2.cuh:5766` | Selected via `tau_env_name` ternary alongside `STRATA_L12_TAU` |
| `STRATA_PROV_BIAS_PATH` | `unset (path)` | `experimental` | `engines/glimmer/strata_glimmer_prov_bias.cuh:86` | Stored in `kProvBiasEnvVar` constant, read via `has_nonempty_env_path` |
| `STRATA_LIB` | `unset (path)` | `lossless` | `zig/src/model_registry.zig:1472` | Fallback shared-library path in registry table |
| `STRATA_QWEN4_LIB` | `unset (path)` | `lossless` | `zig/src/model_registry.zig:1472` | Primary Qwen shared-library override in registry table |
| `STRATA_DEEPSEEK_LIB` | `unset (path)` | `lossless` | `zig/src/model_registry.zig:1483` | DeepSeek backend shared-library override in registry table |

## Build-Script & Non-Prefixed Env Vars (Out of Primary Count)

For reference, the following build-time and toolchain variables are excluded from the 805-variable runtime count above:

- **Build scripts (`build_cuda.sh`, `build_glimmer_cuda.sh`, `build_hip.sh`):** `STRATA_CUDA_ARCH`, `STRATA_HIP_ARCH`, `STRATA_SPILL_AUDIT`, `STRATA_SPILL_AUDIT_MAX_SPILLS`, `STRATA_SPILL_BASELINE`, `STRATA_REQUIRE_CABI_EXPORTS`, `NVCC`, `HIPCC`, `ROCM_PATH`, `ROCM_LIB`, `CLANG_OFFLOAD_BUNDLER`, `LLVM_READOBJ`, `LLVM_OBJDUMP`.
