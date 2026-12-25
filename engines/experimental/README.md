<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# `engines/experimental/` — Quarantine Contract

This directory holds opt-in prototypes, unshipped speculative/compression research headers, and A/B-pending kernels that are **not** part of the default production build for `libstrata_qwen38_cuda.so`, `libstrata_qwen38_hip.so`, or `libstrata_glimmer_cuda.so`.

See [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) for the module layout and [AGENTS.md](../../AGENTS.md) for repository-wide architecture rules.

## Quarantine Rules (Mandatory)

1. **Excluded from default builds:**
   - `engines/qwen/build_cuda.sh`, `engines/qwen/build_hip.sh`, and `engines/glimmer/build_glimmer_cuda.sh` **must not** add `-I engines/experimental` or compile any file under `engines/experimental/` by default.
   - Default builds must succeed identically if `engines/experimental/` is empty or absent.
2. **Opt-in build flag only:**
   - Experimental code is enabled strictly via an explicit, non-default compiler flag (e.g., `-DSTRATA_ENABLE_EXPERIMENTAL_<NAME>=1` passed via an opt-in build script flag or `EXTRA_FLAGS`).
   - Never pass `-DFLAG=0` for experimental guards; test value-safe predicates from `engines/common/strata_arch_macros.h` (never bare `#if defined(FLAG)`).
3. **Zero production hot-path `#include`s:**
   - No file in `engines/common/`, `engines/qwen/`, or `engines/glimmer/` may unconditionally `#include` a header from `engines/experimental/`.
   - Do **not** leave `if (false && ...)` branches or commented-out `// #include "..."` stubs inside `strata_qwen38_flash.cu`, `strata_glimmer_flash.cu`, or any hot decode kernel. If an integration hook is required, guard the `#include` and minimal call site behind the opt-in build flag so default builds parse zero experimental code.
4. **Zero default VRAM or ABI impact:**
   - When an experimental build flag is omitted, **0 B** of extra VRAM is allocated, **0** extra runtime env vars are read, and the exported C ABI symbol table (`qwen_cabi.h` / `glimmer_cabi.h` / `glimmer_wave8_cabi.h`) is unchanged.
5. **Standalone tests & hygiene still apply:**
   - Every file in `engines/experimental/` must carry `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`, target desktop accelerators only (`sm_86`, `sm_89`, `sm_120a`, `sm_121a`, `gfx1151`), contain zero personal paths or emojis, and pass `python3 tools/check_repo_hygiene.py .`.
   - Unit/parity tests for quarantined headers live in `tests/qwen/` or `tests/glimmer/` and pass `-I engines/experimental` explicitly (never relying on production build scripts).

## Graduation Criteria (Experimental -> Production)

Before moving a module out of `engines/experimental/` into `engines/qwen/`, `engines/glimmer/`, or `engines/common/`:

1. **Strict correctness & lossless gate:** greedy-token and logit parity verified (`R1 == R2`), `unsafe_excess_total == 0.0` before and after benchmarking (or explicitly scoped behind `:8086` Superluminal dual-port firewall when non-lossless).
2. **Measured A/B win:** reproducible benchmark receipt against the baseline on the exact same harness, prompt set, temperature, context length, and hardware.
3. **Register-spill compliance:** `0 B` local-memory / stack spills on new or modified hot kernels via `python3 tools/audit_ptx_spills.py` (Glimmer `--strict`; Qwen ratchet or `0 B`).
4. **Config & ABI compliance:** runtime toggles registered in `qwen_config.h` or `glimmer_config.h` (no scattered per-step `getenv()`), any exported `extern "C"` symbol declared in the backend C ABI header and validated by `tools/check_cabi_exports.py`.
5. **Header hygiene:** `#pragma once` or unique `#ifndef` include guard, zero reverse includes from `engines/common/` into backend directories, and focused translation unit size (no monolithic growth).
6. **Removal SLA:** prototypes that remain unreferenced or fail A/B evaluation for two consecutive refactor waves should be removed from the tree (preserving design notes in git history or `docs/`).

## Directory Layout Convention

```text
engines/experimental/
  README.md                 # This contract
  qwen/                     # Optional Qwen 3.8 / Qwen 4 prototypes (e.g., loopd, photon)
  glimmer/                  # Optional Muse Glimmer 1.5 prototypes (e.g., top4_branch_trie64)
```

Create `qwen/` or `glimmer/` subdirectories only when the first header is moved in.
