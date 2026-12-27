<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# NeuTR Engine Architecture & Refactor Blueprint

This document is the module-level implementation reference for `neutr-engine`.
It records the active split layout for `engines/qwen/`, `engines/common/`,
`engines/glimmer/`, and `zig/src/`, the machine-readable manifest enforced by
`tools/check_flash_split_plan.py`, and the remaining follow-up work.

---

## 1. Current State

### 1.1 Line Counts by Subsystem

All counts below are measured across tracked code, tests, scripts, and formal
certificates (excluding generated docs/assets and `__pycache__`).

| Area | Files | Lines | Largest Files |
|---|---:|---:|---|
| `engines/qwen/` (`.cu/.cuh/.h/.sh`) | 59 | 189,534 | `hip/strata_rdna35_kernels.cuh` (14,780), `qwen_attn_gdn.cu` (13,045), `strata_dflash2.cuh` (12,820), `strata_scale_kernels.cuh` (12,199), `qwen_devloop.cu` (10,040) |
| `engines/glimmer/` (`.cu/.cuh/.h/.sh`) | 118 | 150,140 | `nvfp4_tc/nvfp4_tc_kernels.cuh` (4,561), `strata_glimmer_kivi2_runtime.cuh` (3,746), `tma_fast/tma_fast_kernels.cuh` (3,475), `strata_glimmer_mix1_e8p.cuh` (3,330) |
| `engines/experimental/` (`.cu/.cuh/.h/.sh`) | 1 | 1,828 | `glimmer/strata_glimmer_top4_branch_trie64.cuh` (1,828) |
| `engines/common/` (`.cu/.cuh/.h`) | 32 | 39,893 | `quant/quant_hc_mma_and_w4a16.cuh` (5,022), `quant/quant_hc_combine.cuh` (4,679), `quant/quant_nvfp4_p6.cuh` (3,817), `quant/quant_moe_dispatch.cuh` (2,675), `quant/quant_gemm_nvfp4.cuh` (2,515) |
| `zig/src/` (`.zig`) | 54 | 137,627 | `glimmer_server.zig` (22,238), `engine.zig` (10,881), `glimmer_orbital_qsa.zig` (7,039), `glimmer_template.zig` (5,646) |
| `tests/glimmer/` (`.cu/.cuh/.h/.cpp/.py/.sh`) | 36 | 42,640 | `test_glimmer_tree64_spec.cu` (2,890), `test_glimmer_parity.cu` (2,562), `test_glimmer_dflash2.cu` (2,537), `test_glimmer_okc_spec.cu` (1,932) |
| `tests/qwen/` (`.cu/.cuh/.h/.cpp/.py/.sh`) | 7 | 5,076 | `test_strix_w16_hyperdrive_rocm.cu` (2,342), `test_pack_qwen38_nvfp4.py` (772), `test_sbm1_v2_diag_fisher.cu` (650), `test_q38_cpu_moe.cpp` (505) |
| `tests/common/` (`.cu/.cuh/.h/.cpp/.py/.sh`) | 15 | 4,459 | `test_verify_parity_and_determinism.py` (663), `test_safetensors_json.cpp` (453), `test_p6_format.cpp` (372), `test_manifest_contract.cpp` (354), `test_strata_env.cpp` (324), `test_audit_env_vars.py` (275), `test_dflash2_core.cpp` (266), `test_tp2_orbital_gpu.cu` (258), `test_tp2_tcp_crossnode.cu` (255), `test_check_cabi_exports.py` (247), `test_lm_cert_core.cpp` (233), `test_fp_host_math.cpp` (207), `test_orbital_tp_sync.cpp` (184), `test_mix1_e8p_primitives.cpp` (132), `test_dist_group_orbital_tp.cpp` (72) |
| `formal/lean/` (`.lean`) | 6 | 14,951 | `NeuTRGlimmerWave9Cert.lean` (4,841), `NeuTRGlimmerWave8Cert.lean` (4,757), `NeuTRGlimmerWave5Cert.lean` (2,134), `NeuTRGlimmerWave11Cert.lean` (1,901), `NeuTRGlimmerCert.lean` (761), `NeuTRGlimmerSelectiveKvCert.lean` (557) |
| `tools/` (`.py/.sh/.zig/.cpp/.h`) | 13 | 14,511 | `moe_convert/export_exl3_52l_multigpu.py` (3,764), `factorize_shared_basis_moe.py` (2,220), `pack_qwen38_nvfp4.py` (1,865), `moe_convert/quantize_glimmer_exl3_h128.py` (1,784), `verify_parity_and_determinism.py` (1,388) |

Total code, scripts, tests, and formal certificates across the categories above:
**340 files, 600,102 lines**.

### 1.2 Translation-Unit Architecture

- **Qwen (`engines/qwen/`):** The former `42,757`-line
  `strata_qwen38_flash.cu` monolith is now a **21-line** unity compatibility
  shim (`#define QWEN_FLASH_UNITY_BUILD 1`) that includes 3 parallel TUs:
  - `qwen_device_tu.cu` (214 L): single device-module owner assembling the 6
    GPU domain `.cu` files (`qwen_loader.cu`, `qwen_dense_hc.cu`, `qwen_moe.cu`,
    `qwen_attn_gdn.cu`, `qwen_lmhead.cu`, `qwen_devloop.cu`),
    `qwen_engine_state.cuh`, `qwen_runtime_impl.cuh`, and (under
    `#ifdef STRATA_HIP_AMD`) `hip/qwen_rdna35_router.cuh`. It remains a single
    device TU because `engines/common/` headers still define non-inline
    `__global__` kernels, 5 `__device__` arrays in `quant_ptx_helpers.cuh`, and
    default single-TU `__constant__ FastSplineMeta c_spline_meta[TBL_COUNT]`
    in `neutr_splines.cuh` (multi-TU opt-in macros exist but are not yet turned
    on across all callers).
  - `qwen_loader_io.cu` (769 L): standalone pure-host TU (`PleIoRing` raw Linux
    `io_uring` `O_DIRECT`, `PleNvmeReader`, `CountMinSketch4`,
    `LayerExpertCache`, `SuffixNgramCache`).
  - `qwen_runtime.cu` (571 L): standalone pure-host C ABI TU exporting all
    **140** `extern "C"` functions matching `qwen_cabi.h` (the other **8** of
    **148** live in `strata_ondevice_loop.cuh`).
  - `engines/qwen/build_cuda.sh` compiles the **4** CUDA TUs in parallel
    (`qwen_device_tu.cu`, `qwen_loader_io.cu`, `qwen_runtime.cu`, and
    `engines/common/neutr_lossless_kv_codec_gpu.cu`) and keeps
    `-Xcicc --Xopt=-inline-total-budget=50000000` scoped to `qwen_device_tu.cu`.
    `engines/qwen/CMakeLists.txt` defaults to `QWEN_MODULAR_BUILD=ON` (opt-in
    4-TU parallel CMake build). `engines/qwen/build_hip.sh` compiles the
    `strata_qwen38_flash.cu` unity shim with `-I "$HERE/hip"` and the HIP
    header flags (`STRATA_RDNA35_KERNELS_HEADER`,
    `STRATA_RDNA35_SCALE_HIP_HEADERS=1`, `STRATA_W3_HIP_HEADERS=1`).
- **Glimmer (`engines/glimmer/`):** `engines/glimmer/build_glimmer_cuda.sh`
  compiles a **2-TU** CUDA build (`strata_glimmer_flash.cu` +
  `engines/common/neutr_lossless_kv_codec_gpu.cu`). `strata_glimmer_flash.cu`
  is a **153-line** umbrella including 9 `glimmer_flash_*.cuh` subsystem modules
  (13,949 L total), kept as a single core CUDA device TU while Glimmer headers
  still define non-template `__global__` kernels and `neutr_splines.cuh` uses
  single-TU `c_spline_meta` by default. Nine former `>4K`-line headers are split
  into umbrella headers plus subdirectories (`dflash2`, `tp`, `spec_devloop`,
  `nvfp4_tc`, `cublaslt_nvfp4`, `tma_fast`, `pdl_attn`, `streamk_gemm`,
  `okc_spec`).
- **Common (`engines/common/`):** `ggml_quant_kernels.cuh` is a **19-line**
  umbrella including 14 ordered headers under `engines/common/quant/`
  (32,696 L). Shared pure-host and cross-engine core headers include
  `strata_arch_macros.h` (113 L), `strata_manifest_contract.h` (398 L),
  `strata_p6_format.h` (397 L), `strata_env.h` (186 L), `fp_host_math.h`
  (161 L), `safetensors_json.h` (807 L), `lm_cert_core.cuh` (545 L),
  `dflash2_core.cuh` (159 L), `mix1_e8p_primitives.cuh` (133 L),
  `cuda_cond_graph_compat.cuh` (130 L), and `ptx_primitives.cuh` (197 L).

### 1.3 Environment Variable & Macro Audit (`tools/audit_env_vars.py --strict-macros`)

Current summary:

- **Files scanned:** `256` (`engines/qwen`, `engines/glimmer`, `engines/common`, `zig/src`)
- **Unique env vars:** `713` (`STRATA_`: `581`, `NEUTR_`: `123`, `GLIMMER_`: `9`)
- **Total references:** `1,167`
- **Unsafe `STRATA_HAS_BLACKWELL_FP4` macro checks:** `0`
- **Dead `if (false && ...)` branches (`.cu`/`.cuh`):** `0`

Unique env vars appearing in each directory (vars referenced in multiple
directories are counted in each scope):

| Scope | Unique Vars | `STRATA_*` | `NEUTR_*` | `GLIMMER_*` |
|---|---:|---:|---:|---:|
| `engines/qwen/` | 471 | 448 | 23 | 0 |
| `engines/glimmer/` | 124 | 37 | 82 | 5 |
| `engines/common/` | 83 | 80 | 3 | 0 |
| `zig/src/` | 78 | 52 | 22 | 4 |

---

## 2. Qwen Split Layout & Verification Manifest

### 2.1 Active 14-File Split Layout (`engines/qwen/`)

| File | Lines | Role |
|---|---:|---|
| `engines/qwen/strata_qwen38_flash.cu` | 21 | Thin unity-build shim (`QWEN_FLASH_UNITY_BUILD=1`) including `qwen_device_tu.cu`, `qwen_loader_io.cu`, `qwen_runtime.cu` (used by `build_hip.sh` and CMake `-DQWEN_MODULAR_BUILD=OFF`) |
| `engines/qwen/qwen_flash_internal.cuh` | 772 | Shared pure internal header declaring `namespace strata` structs, `cabi_impl`, and cross-TU contracts (`strata_arch_macros.h`, `strata_manifest_contract.h`) |
| `engines/qwen/qwen_engine_state.cuh` | 2,558 | Domain header includes (with gated prototype macros + duplicate `strata_lossless_kernels.cuh` under `#ifndef STRATA_GPU`), `ResolvedLayer`, `Qwen38Engine` state, VMM KV and loop structs |
| `engines/qwen/qwen_runtime_impl.cuh` | 4,998 | `strata::cabi_impl::*` host/runtime implementations backing the `qwen_runtime.cu` exports (with widened stubs for the 5 gated opt-in prototype headers) |
| `engines/qwen/qwen_device_tu.cu` | 214 | Single device-module owner TU assembling the 6 domain `.cu` files, `hip/qwen_rdna35_router.cuh` (inside `#ifdef STRATA_HIP_AMD`), `qwen_engine_state.cuh`, and `qwen_runtime_impl.cuh` |
| `engines/qwen/qwen_loader_io.cu` | 769 | Standalone pure-host TU (`io_uring` `O_DIRECT` PLE reader, W-TinyLFU `LayerExpertCache`, `SuffixNgramCache`) |
| `engines/qwen/qwen_runtime.cu` | 523 | Standalone pure-host C ABI TU exporting `extern "C"` functions matching `qwen_cabi.h` (0 declarations, 0 device templates) |
| `engines/qwen/qwen_loader.cu` | 5,640 | Repackers, `init_engine`, `cleanup`, `load_mode0_moe_experts`, Planar-P6 loading, YaRN/RoPE delta, `cpu_step` reference fallback |
| `engines/qwen/qwen_dense_hc.cu` | 4,644 | RMSNorm, SiLU, HC gate/collapse/mix/combine, PLE gate/conv kernels, `launch_quant_*`, Weitzman velocity gate |
| `engines/qwen/qwen_moe.cu` | 5,815 | Router softmax/Top-K, singleton tail pruning, hybrid CPU+GPU reduction, `launch_shexp_batch`, `launch_w3_moe_layer`, tiered MoE dispatch |
| `engines/qwen/qwen_attn_gdn.cu` | 13,045 | GDN conv/recurrence/WY64 TC-SMEM32, Full GQA & FA2, QSA sparse prefill/decode, KV store; contains the 3 remaining HIP `if (false)` stubs |
| `engines/qwen/qwen_lmhead.cu` | 1,416 | Argmax stage 1/2, `k_top1_prob_*`, `lm_head` dispatch (`lm_mode 1/2/3/5/7`), shortlist + LSE merge, cert-skip, `[W8-C]` kernels (`0` `if (false && ...)` branches) |
| `engines/qwen/qwen_devloop.cu` | 10,040 | DFlash-2, MTP, conditional `WHILE`/`IF` graphs, batch slot pool, `cuda_generate_batch`, PHOTON/LoopD/SDL hooks |
| `engines/qwen/hip/qwen_rdna35_router.cuh` | 527 | `STRATA_HIP_AMD`-guarded RDNA 3.5 MoE router kernels (excluded from NVIDIA builds) |
| **Total (14 split files)** | **50,982** | Header-driven exact C ABI match: `qwen_runtime.cu \| strata_ondevice_loop.cuh == qwen_cabi.h` |

Additional `engines/qwen/` highlights:

- **`engines/qwen/hip/` (7 files, 28,877 lines):**
  `strata_rdna35_kernels.cuh` (14,780 L), `strata_rdna35_v15_kernels.cuh`
  (6,835 L), `strata_rdna35_gdn_wy.cuh` (3,267 L, extracted from
  `strata_scale_kernels.cuh`), `strata_rdna35_flash_prefill.cuh` (2,903 L,
  extracted from `strata_scale_kernels.cuh`), `qwen_rdna35_router.cuh` (527 L),
  `strata_w3_hip_small.cuh` (358 L), and `strata_w3_hip_helpers.cuh` (207 L).
  The direct `engines/common/` -> `engines/qwen/strata_rdna35_kernels.cuh`
  include was replaced with a `#if defined(STRATA_HIP_AMD) && defined(STRATA_RDNA35_KERNELS_HEADER)` hook in `quant_hc_combine.cuh`.
- **5 gated opt-in prototype headers (`-7,266` lines default parse):**
  `strata_loopd_pipeline.cuh` (3,682 L), `strata_loop_self_spec.cuh` (2,329 L),
  `strata_dense_int8.cuh` (629 L), `strata_green_ctx.cuh` (330 L), and
  `strata_c2c_zerocopy.cuh` (296 L) are gated behind value-safe `*_ENABLED`
  predicates in `engines/common/strata_arch_macros.h` (default `0`).
  `strata_photon_kernels.cuh` (2,196 L) remains un-gated due to 250 external
  references across 8 files.
- **Shared Weitzman halt-eps header:** `engines/qwen/strata_weitzman_halt_eps.h`
  (94 L) extracted from `strata_loop_sidecar.cuh` (now 2,991 L) and reused by
  `strata_loop_cond_graph.cuh` (1,428 L).
- **Config & dead kernel cleanup:** `engines/qwen/qwen_config.h` (324 L) uses
  `strata_env_*` helpers; dead `k_m9_gemm_nvfp4_otf_mma` was removed from
  `strata_blackwell_moonshot.cuh` (1,750 -> 1,561 L, `-189` L).

### 2.2 Machine-Readable Split Manifest (`schema_version: 3`)

`tools/check_flash_split_plan.py` parses the JSON block below. With no args, it
validates the active 14-file Qwen split invariants (`schema_version: 3`) without
brittle exact per-file line pins or hardcoded C ABI symbol counts:
- All 14 split files exist and are non-empty, and `strata_qwen38_flash.cu` stays
  a thin unity shim (`<= 50` lines).
- Every quoted `#include` resolves within the file's directory or `include_dirs`.
- `hip/qwen_rdna35_router.cuh` remains guarded inside `#ifdef STRATA_HIP_AMD`.
- Header-driven exact C ABI set equality: `qwen_runtime.cu | strata_ondevice_loop.cuh == qwen_cabi.h`
  with zero declarations in `qwen_runtime.cu` and zero unexpected `extern "C"` blocks elsewhere.
- Dead-branch ratchet (`max_dead_branches: 3` HIP stubs; `0` `if (false && ...)` branches allowed).
- Layering ratchet (`common_inverted_include_ratchet`: at most `2` legacy fallbacks in `engines/common/`).
Passing `--source <legacy_file>` validates against the archived `legacy_monolith` (`dc1956c`) spec.

<!-- FLASH_SPLIT_PLAN_JSON_START -->
```json
{
  "schema_version": 3,
  "baseline_commit": "58c3160",
  "unity_shim": "engines/qwen/strata_qwen38_flash.cu",
  "unity_shim_max_lines": 50,
  "device_tu": "engines/qwen/qwen_device_tu.cu",
  "parallel_tus": [
    "engines/qwen/qwen_device_tu.cu",
    "engines/qwen/qwen_loader_io.cu",
    "engines/qwen/qwen_runtime.cu"
  ],
  "include_dirs": [
    "engines/qwen",
    "engines/qwen/hip",
    "engines/common"
  ],
  "required_device_tu_includes": [
    "qwen_flash_internal.cuh",
    "qwen_loader.cu",
    "qwen_dense_hc.cu",
    "qwen_attn_gdn.cu",
    "qwen_moe.cu",
    "hip/qwen_rdna35_router.cuh",
    "qwen_lmhead.cu",
    "qwen_devloop.cu",
    "qwen_engine_state.cuh",
    "qwen_runtime_impl.cuh"
  ],
  "hip_guarded_device_tu_includes": [
    "hip/qwen_rdna35_router.cuh"
  ],
  "cabi_contract": {
    "header": "engines/qwen/qwen_cabi.h",
    "runtime_tu": "engines/qwen/qwen_runtime.cu",
    "expected_runtime_decls": 0,
    "extra_def_headers": [
      {
        "path": "engines/qwen/strata_ondevice_loop.cuh"
      }
    ]
  },
  "max_dead_branches": 3,
  "common_inverted_include_ratchet": {
    "max_count": 2,
    "allowed": [
      {
        "file": "engines/common/quant/quant_env_and_types.cuh",
        "include": "strata_w3_kernels.cuh"
      },
      {
        "file": "engines/common/quant/quant_moe_dispatch.cuh",
        "include": "strata_batch32_moe_tc.cuh"
      }
    ]
  },
  "files": [
    {
      "path": "engines/qwen/strata_qwen38_flash.cu",
      "max_lines": 50,
      "role": "Unity compatibility shim including the 3 parallel TUs"
    },
    {
      "path": "engines/qwen/qwen_flash_internal.cuh",
      "role": "Shared pure internal declarations and contracts"
    },
    {
      "path": "engines/qwen/qwen_engine_state.cuh",
      "role": "Domain includes, ResolvedLayer, Qwen38Engine state"
    },
    {
      "path": "engines/qwen/qwen_runtime_impl.cuh",
      "role": "strata::cabi_impl implementations backing qwen_runtime.cu"
    },
    {
      "path": "engines/qwen/qwen_device_tu.cu",
      "role": "Single device-module owner TU"
    },
    {
      "path": "engines/qwen/qwen_loader_io.cu",
      "role": "Standalone pure-host io_uring and cache TU"
    },
    {
      "path": "engines/qwen/qwen_runtime.cu",
      "role": "Standalone pure-host C ABI TU (header-driven exact match with qwen_cabi.h)"
    },
    {
      "path": "engines/qwen/qwen_loader.cu",
      "role": "Repackers, init_engine, Planar-P6 loader, cpu_step"
    },
    {
      "path": "engines/qwen/qwen_dense_hc.cu",
      "role": "RMSNorm, SiLU, HC mix/combine, PLE, quant launchers"
    },
    {
      "path": "engines/qwen/qwen_moe.cu",
      "role": "Router Top-K, shared/routed/tiered MoE dispatch"
    },
    {
      "path": "engines/qwen/qwen_attn_gdn.cu",
      "role": "GDN, Full GQA/FA2, QSA sparse prefill/decode, KV store"
    },
    {
      "path": "engines/qwen/qwen_lmhead.cu",
      "role": "Argmax, lm_head modes, shortlist, cert-skip, W8-C kernels"
    },
    {
      "path": "engines/qwen/qwen_devloop.cu",
      "role": "DFlash-2, MTP, cond graphs, slot pool, PHOTON/LoopD/SDL"
    },
    {
      "path": "engines/qwen/hip/qwen_rdna35_router.cuh",
      "role": "STRATA_HIP_AMD RDNA 3.5 MoE router kernels"
    }
  ],
  "legacy_monolith": {
    "baseline_commit": "dc1956c",
    "source": "engines/qwen/strata_qwen38_flash.cu",
    "total_lines": 42757,
    "allowed_tus": [
      "qwen_loader.cu",
      "qwen_dense_hc.cu",
      "qwen_moe.cu",
      "qwen_attn_gdn.cu",
      "qwen_lmhead.cu",
      "qwen_devloop.cu",
      "qwen_runtime.cu",
      "qwen_internal.cuh",
      "rdna35/"
    ],
    "extern_c_policy": {
      "default_tu": "qwen_runtime.cu",
      "expected_defs": 121,
      "expected_decls": 1,
      "exceptions": {}
    },
    "dead_branches": [
      { "line": 19344, "tu": "qwen_attn_gdn.cu", "kind": "if_false", "note": "STRATA_HIP_AMD batched QSA stub" },
      { "line": 20509, "tu": "qwen_attn_gdn.cu", "kind": "else_if_false", "note": "STRATA_HIP_AMD FA2 prefill stub" },
      { "line": 21020, "tu": "qwen_attn_gdn.cu", "kind": "if_false", "note": "STRATA_HIP_AMD QSA union-8 stub" },
      { "line": 24031, "tu": "qwen_lmhead.cu", "kind": "if_false_and", "note": "W12-A lm_mode==1 shortlist disabled" },
      { "line": 24076, "tu": "qwen_lmhead.cu", "kind": "if_false_and", "note": "W12-A lm_mode==3 shortlist disabled" }
    ],
    "ranges": [
      { "start": 1, "end": 71, "tu": "qwen_internal.cuh", "summary": "Includes and namespace strata" },
      { "start": 72, "end": 597, "tu": "qwen_loader.cu", "summary": "PleCacheSlot, PleIoRing, PleNvmeReader" },
      { "start": 598, "end": 825, "tu": "qwen_internal.cuh", "summary": "TensorSpec, LayerSpec, Qwen38Config, RuntimeStats" },
      { "start": 826, "end": 1419, "tu": "qwen_loader.cu", "summary": "CountMinSketch4, LayerExpertCache, SuffixNgramCache, repackers" },
      { "start": 1420, "end": 2004, "tu": "qwen_dense_hc.cu", "summary": "RMSNorm, SiLU, HC gate/combine, PLE kernels" },
      { "start": 2005, "end": 6360, "tu": "qwen_attn_gdn.cu", "summary": "GDN, Full GQA/FA2, verify/rollback kernels" },
      { "start": 6361, "end": 6908, "tu": "qwen_moe.cu", "summary": "MoE router softmax/Top-K kernels" },
      { "start": 6909, "end": 7429, "tu": "rdna35/", "summary": "RDNA 3.5 MoE router kernels" },
      { "start": 7430, "end": 7661, "tu": "qwen_lmhead.cu", "summary": "Argmax and top1_prob kernels" },
      { "start": 7662, "end": 7789, "tu": "qwen_devloop.cu", "summary": "MTP and conditional WHILE graph kernels" },
      { "start": 7790, "end": 7839, "tu": "qwen_internal.cuh", "summary": "Domain header includes" },
      { "start": 7840, "end": 8024, "tu": "qwen_devloop.cu", "summary": "GDN WY dispatch and SDL hist kernels" },
      { "start": 8025, "end": 8108, "tu": "qwen_internal.cuh", "summary": "Duplicate lossless include, ViT, dense_int8, ResolvedLayer" },
      { "start": 8109, "end": 8138, "tu": "qwen_moe.cu", "summary": "Hybrid GPU+CPU MoE reduction" },
      { "start": 8139, "end": 10483, "tu": "qwen_internal.cuh", "summary": "Qwen38Engine state, VMM KV, loop structs" },
      { "start": 10484, "end": 11409, "tu": "qwen_loader.cu", "summary": "Cleanup, PLE lookup, YaRN/RoPE delta" },
      { "start": 11410, "end": 12105, "tu": "qwen_runtime.cu", "summary": "CPU reference fallback" },
      { "start": 12106, "end": 12495, "tu": "qwen_dense_hc.cu", "summary": "launch_quant_* and RDNA 3.5 HC mix" },
      { "start": 12496, "end": 13344, "tu": "qwen_moe.cu", "summary": "launch_shexp_batch, launch_w3_moe_layer" },
      { "start": 13345, "end": 14860, "tu": "qwen_dense_hc.cu", "summary": "can_use_fp8_hc, launch_hc_mix_batch" },
      { "start": 14861, "end": 15514, "tu": "qwen_moe.cu", "summary": "enqueue_strata_tiered_moe_layer" },
      { "start": 15515, "end": 16541, "tu": "qwen_dense_hc.cu", "summary": "Prelude, tok_embd, HC Attn Mix" },
      { "start": 16542, "end": 21774, "tu": "qwen_attn_gdn.cu", "summary": "GDN, Full GQA/QSA/FA2, 3 HIP stubs" },
      { "start": 21775, "end": 23500, "tu": "qwen_moe.cu", "summary": "Routed MoE dispatch" },
      { "start": 23501, "end": 23979, "tu": "qwen_dense_hc.cu", "summary": "HC FFN combine and Weitzman velocity gate" },
      { "start": 23980, "end": 24594, "tu": "qwen_lmhead.cu", "summary": "Final lm_head dispatch and 2 W12-A branches" },
      { "start": 24595, "end": 26351, "tu": "qwen_devloop.cu", "summary": "Loop cond halt graph, MTP forward" },
      { "start": 26352, "end": 26367, "tu": "qwen_lmhead.cu", "summary": "can_use_fused_lm_plain" },
      { "start": 26368, "end": 27048, "tu": "qwen_runtime.cu", "summary": "cuda_step and cuda_prefill wrappers" },
      { "start": 27049, "end": 31560, "tu": "qwen_devloop.cu", "summary": "Spec decode, batch pool, cuda_generate_batch" },
      { "start": 31561, "end": 34602, "tu": "qwen_devloop.cu", "summary": "PHOTON, slot/prefix wrappers" },
      { "start": 34603, "end": 39031, "tu": "qwen_loader.cu", "summary": "load_mode0_moe_experts and init_engine" },
      { "start": 39032, "end": 40783, "tu": "qwen_runtime.cu", "summary": "extern C block 1 (78 defs, 1 fwd decl)" },
      { "start": 40784, "end": 40790, "tu": "qwen_devloop.cu", "summary": "Late mid-file includes" },
      { "start": 40791, "end": 40818, "tu": "qwen_runtime.cu", "summary": "extern C block 2 (5 defs)" },
      { "start": 40819, "end": 40903, "tu": "qwen_devloop.cu", "summary": "g_loopd_map and SDL destroy" },
      { "start": 40904, "end": 41853, "tu": "qwen_runtime.cu", "summary": "extern C block 3 (31 defs)" },
      { "start": 41854, "end": 42132, "tu": "qwen_lmhead.cu", "summary": "W8-C kernels interleaved in C ABI tail" },
      { "start": 42133, "end": 42757, "tu": "qwen_runtime.cu", "summary": "extern C block 4 (7 defs)" }
    ]
  }
}
```
<!-- FLASH_SPLIT_PLAN_JSON_END -->

---

## 3. Shared `engines/common/` Architecture

`engines/common/` holds **32 files (39,893 lines)**, including the split
`quant/` directory (**14 files, 32,696 lines**).

### 3.1 Completed Modules

| File / Directory | Lines | Purpose |
|---|---:|---|
| `ggml_quant_kernels.cuh` | 19 | Umbrella header including the 14 ordered `quant/*.cuh` headers |
| `quant/quant_env_and_types.cuh` | 648 | Quant env/type definitions (still contains `#include "strata_w3_kernels.cuh"` legacy fallback) |
| `quant/quant_ptx_helpers.cuh` | 1,400 | Shared PTX helpers + 5 `__device__` lookup/counter arrays (`d_kvalues_iq4nl`, `d_iq3xxs_grid`, `d_iq3s_grid`, `d_iq2s_grid`, `g_strata_ws_ctr`) |
| `quant/quant_gemv_dp4a.cuh` | 703 | DP4A GEMV kernels |
| `quant/quant_p5_bf16.cuh` | 992 | P5/BF16 quant kernels |
| `quant/quant_hc_up.cuh` | 680 | Hyper-Connection up-projection kernels |
| `quant/quant_moe_dp4a_mma.cuh` | 2,342 | MoE DP4A/MMA kernels |
| `quant/quant_hc_combine.cuh` | 4,675 | HC combine kernels; RDNA 3.5 include replaced by `STRATA_HIP_AMD && STRATA_RDNA35_KERNELS_HEADER` macro hook |
| `quant/quant_nvfp4_p6.cuh` | 3,817 | Planar-P6 NVFP4 kernels |
| `quant/quant_moe_nvfp4_p6.cuh` | 1,975 | Planar-P6 MoE NVFP4 kernels |
| `quant/quant_gemm_nvfp4.cuh` | 2,515 | NVFP4 GEMM kernels |
| `quant/quant_hc_mma_and_w4a16.cuh` | 5,006 | HC MMA and W4A16 kernels |
| `quant/quant_dispatch.cuh` | 2,061 | Dense dispatch helpers |
| `quant/quant_sub4_moe.cuh` | 2,207 | Sub-4-bit MoE kernels |
| `quant/quant_moe_dispatch.cuh` | 2,675 | MoE dispatch helpers (still contains `#include "strata_batch32_moe_tc.cuh"` legacy fallback) |
| `strata_arch_macros.h` | 113 | Value-safe `STRATA_HAS_BLACKWELL_FP4` and 6 `STRATA_ENABLE_*_ENABLED` opt-in predicates |
| `strata_manifest_contract.h` | 398 | Shared manifest dtype and `uniform_s2` validator |
| `strata_p6_format.h` | 397 | Canonical Planar-P6 layout helpers (tested by `test_p6_format.cpp`) |
| `strata_env.h` | 186 | Canonical C/C++ `strata_env_{bool,int,float,str}` helpers (tested by `test_strata_env.cpp`) |
| `fp_host_math.h` | 161 | Pure-host FP16/BF16/E4M3/E2M1 math helpers (tested by `test_fp_host_math.cpp`) |
| `safetensors_json.h` | 807 | Pure-host safetensors JSON parser (tested by `test_safetensors_json.cpp`) |
| `lm_cert_core.cuh` | 545 | Shared LM certificate skip core primitives — **COMPLETED** (tested by `test_lm_cert_core.cpp`) |
| `dflash2_core.cuh` | 159 | Shared DFlash-2 draft/verify core primitives — **COMPLETED** (tested by `test_dflash2_core.cpp`) |
| `mix1_e8p_primitives.cuh` | 133 | Shared 8D Gosset E8P lattice primitives — **COMPLETED** (tested by `test_mix1_e8p_primitives.cpp`) |
| `cuda_cond_graph_compat.cuh` | 130 | Shared CUDA 12.4+ conditional graph compatibility helpers |
| `ptx_primitives.cuh` | 197 | Shared low-level PTX inline helpers |
| `neutr_splines.cuh` | 2,075 | Certified splines; supports opt-in multi-TU `STRATA_SPLINE_META_EXTERN` / `STRATA_SPLINE_META_DEFINE` around `c_spline_meta` (defaults to single-TU definition) |
| `strata_gpu_compat.cuh` | 841 | CUDA/HIP compatibility layer (contains 2 HIP `__global__` kernels) |
| `neutr_dist_comm.cuh` | 532 | Multi-GPU collective helpers (contains 6 `__global__` kernels) |
| `strata_vmm_kv.cuh` | 532 | VMM paged KV pool shared by Qwen and Glimmer |
| `ggml_iq_tables.h` | 384 | IQ quantization lookup tables (MIT SPDX exception) |

### 3.2 Remaining Common Extractions / Layering Items

- **Two remaining `common/` -> `qwen/` inverted includes (ratcheted `<= 2`):**
  `engines/common/quant/quant_env_and_types.cuh` (`strata_w3_kernels.cuh`)
  and `engines/common/quant/quant_moe_dispatch.cuh`
  (`strata_batch32_moe_tc.cuh`).
- **Multi-TU device globals:** `engines/common/quant/` contains non-inline
  `__global__` kernels and 5 `__device__` arrays in `quant_ptx_helpers.cuh`;
  `neutr_dist_comm.cuh` defines 6 `__global__` kernels; `strata_gpu_compat.cuh`
  defines 2 HIP `__global__` kernels; `c_spline_meta` multi-TU macros are
  opt-in and not yet wired across multiple device TUs.

---

## 4. Glimmer Engine Layout (`engines/glimmer/`)

`engines/glimmer/` holds **118 files (150,140 lines)**, plus the quarantined
header in `engines/experimental/glimmer/strata_glimmer_top4_branch_trie64.cuh`
(1,828 L).

### 4.1 `strata_glimmer_flash.cu` Umbrella (153 L + 9 Modules = 14,102 L)

| Module | Lines |
|---|---:|
| `glimmer_flash_kernels.cuh` | 1,198 |
| `glimmer_flash_wave8_rt.cuh` | 497 |
| `glimmer_flash_internal.cuh` | 539 |
| `glimmer_flash_handle_state.cuh` | 2,414 |
| `glimmer_flash_forward.cuh` | 2,858 |
| `glimmer_flash_callbacks.cuh` | 396 |
| `glimmer_flash_cabi_lifecycle.cuh` | 2,205 |
| `glimmer_flash_cabi_decode.cuh` | 1,370 |
| `glimmer_flash_cabi_ops.cuh` | 2,472 |

### 4.2 Nine Split `>4K` Monolith Umbrella Headers

| Umbrella Header | Umbrella L | Subdirectory | Files | Subdir L |
|---|---:|---|---:|---:|
| `strata_glimmer_dflash2.cuh` | 82 | `dflash2/` | 6 | 9,117 |
| `strata_glimmer_tp.cuh` | 90 | `tp/` | 4 | 7,211 |
| `strata_glimmer_spec_devloop.cuh` | 75 | `spec_devloop/` | 3 | 7,253 |
| `strata_glimmer_nvfp4_tc.cuh` | 100 | `nvfp4_tc/` | 4 | 5,726 |
| `strata_glimmer_cublaslt_nvfp4.cuh` | 65 | `cublaslt_nvfp4/` | 4 | 5,432 |
| `strata_glimmer_tma_fast.cuh` | 61 | `tma_fast/` | 4 | 5,253 |
| `strata_glimmer_pdl_attn.cuh` | 91 | `pdl_attn/` | 4 | 4,838 |
| `strata_glimmer_streamk_gemm.cuh` | 90 | `streamk_gemm/` | 4 | 4,150 |
| `strata_glimmer_okc_spec.cuh` | 65 | `okc_spec/` | 4 | 3,954 |

### 4.3 C ABI Contract (`glimmer_cabi.h` + `glimmer_wave8_cabi.h`)

`engines/glimmer/glimmer_cabi.h` and `engines/glimmer/glimmer_wave8_cabi.h`
together declare the canonical `glimmer_*` C ABI surface (verified by
header-driven exact matching via `tools/check_cabi_exports.py --strict` in
`build_glimmer_cuda.sh`, with zero hardcoded symbol counts). `build_glimmer_cuda.sh`
enforces both `STRATA_SPILL_AUDIT=strict` (`0 B` spills) and exact `glimmer_*`
export matching across both default and `--superluminal` builds.

---

## 5. Zig Control Plane (`zig/src/`)

`zig/src/` holds **54 `.zig` files (137,627 lines)**. `main.zig` was reduced
from **6,850** lines to **1,680** lines by wiring it through
`server_http_common.zig`, `engine_vtable.zig`, and focused route/config
modules:

| Module | Lines | Responsibility |
|---|---:|---|
| `main.zig` | 1,680 | Server entrypoint, lifecycle, route wiring (down from 6,850 L) |
| `cli_config.zig` | 1,963 | CLI flag parsing and config structs |
| `server_ctx.zig` | 957 | Shared server context and slot/session state |
| `admin_routes.zig` | 1,139 | Admin, MoE mode, branch/session management routes |
| `openai_routes.zig` | 1,026 | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/tokenize` |
| `anthropic_routes.zig` | 463 | `/v1/messages` and `/v1/messages/count_tokens` |
| `qwen_vtable.zig` | 239 | `QwenEngineAdapter` implementing `EngineVTable` |
| `engine_vtable.zig` | 382 | Backend-agnostic `EngineVTable` contract |
| `server_http_common.zig` | 1,253 | Shared env helpers (`envStr`, `envBool`, `envI32`, `envF32`, `envFlagTruthy`), common CLI flags, constant-time Bearer auth, CORS, bounded body reader, keep-alive, JSON errors, SSE headers |
| `glimmer_server.zig` | 21,810 | Glimmer server (adopts shared env helpers from `server_http_common.zig`; full route/VTable migration pending) |

---

## 6. Formal Certificates, Tests & Tooling

- **Lean 4.35 formal specification certificates (`formal/lean/`, `Init` only, zero `sorry`, standard axioms — 6 certificates):**
  `NeuTRGlimmerCert.lean` (761 L), `NeuTRGlimmerSelectiveKvCert.lean` (557 L),
  `NeuTRGlimmerWave5Cert.lean` (2,134 L), `NeuTRGlimmerWave8Cert.lean` (4,757 L),
  `NeuTRGlimmerWave9Cert.lean` (4,841 L), `NeuTRGlimmerWave11Cert.lean` (1,901 L).
- **Tests:**
  - `tests/glimmer/`: 36 files (42,640 L)
  - `tests/qwen/`: 7 files (5,076 L)
  - `tests/common/`: 15 files (4,459 L) — `test_p6_format.cpp`,
    `test_manifest_contract.cpp`, `test_strata_env.cpp`, `test_fp_host_math.cpp`,
    `test_safetensors_json.cpp`, `test_lm_cert_core.cpp`,
    `test_dflash2_core.cpp`, `test_mix1_e8p_primitives.cpp`,
    `test_dist_group_orbital_tp.cpp`, `test_orbital_tp_sync.cpp`,
    `test_tp2_orbital_gpu.cu`, `test_tp2_tcp_crossnode.cu`,
    `test_audit_env_vars.py`, `test_check_cabi_exports.py`,
    `test_verify_parity_and_determinism.py`
  - `zig/`: native Zig unit tests (invoked via `zig build test --summary all`)
- **Tooling (`tools/`, 13 code files, 14,511 L):**
  - `check_flash_split_plan.py`: validates `schema_version: 3` 14-file Qwen
    split layout, quoted `#include` existence, `hip/` guard, header-driven exact
    C ABI set equality (`qwen_runtime.cu | strata_ondevice_loop.cuh == qwen_cabi.h`),
    dead-branch ratchet (`<= 3` HIP stubs, `0` `if (false && ...)`), and
    `engines/common/` layering ratchet (`<= 2` inverted includes).
  - `audit_env_vars.py`: env-var, doc-sync (`--check-docs`), arch-macro, and
    `if (false && ...)` auditor (`0` unsafe `STRATA_HAS_BLACKWELL_FP4` checks,
    `0` `if (false && ...)` branches).
  - `check_cabi_exports.py`: header-driven exact symbol gate (`glimmer_*`,
    `strata_*`).
  - `check_repo_hygiene.py`: SPDX, license, spline SHA-256 presence, secret,
    path, slang/codename, datacenter-arch, emoji, and doc-link gate.
  - `audit_ptx_spills.py`, `verify_parity_and_determinism.py`,
    `calibrate_weitzman_halt_eps.py`, `factorize_shared_basis_moe.py`,
    `pack_qwen38_nvfp4.py`, and `tools/moe_convert/` EXL3 helpers.

---

## 7. Repository Layout

```text
neutr-engine/
  engines/
    common/        Umbrella ggml_quant_kernels.cuh + quant/ (14 files), pure-host contracts, shared core primitives, splines, VMM KV, TP comm (32 files)
    experimental/  Quarantined headers (glimmer/strata_glimmer_top4_branch_trie64.cuh)
    glimmer/       2-TU CUDA build (strata_glimmer_flash.cu + neutr_lossless_kv_codec_gpu.cu), 9 glimmer_flash_*.cuh modules, 9 split subdirs, header-driven C ABI
    qwen/          21-L unity shim, 4-TU CUDA build (+ neutr_lossless_kv_codec_gpu.cu), 6 domain .cu files, hip/ (7 files), qwen_cabi.h, qwen_config.h
  zig/             Native Zig HTTP server, split Qwen routes/config/VTable, shared HTTP/env helpers (54 .zig files)
  formal/lean/     6 Lean 4.35 formal specification certificates (zero sorry, Init only)
  tests/
    common/        10 host C++20 contract/primitive tests + 2 CUDA TP tests + 3 Python tooling tests (15 files)
    glimmer/       Glimmer CUDA & host unit and parity tests (36 files)
    qwen/          Qwen host C++20, CUDA, ROCm/HIP, and Python tests (7 files)
  tools/           Split-plan verifier, spill/env auditors, C ABI & parity gates, hygiene gate, calibrator, factorizer
    moe_convert/   EXL3/MIX1 quantizer helpers
  docs/            Architecture reference, env-var catalog, README diagrams
  .github/         CI workflows, Dependabot config, and PR template
  Makefile         Top-level build, test, and verification entrypoints
```
