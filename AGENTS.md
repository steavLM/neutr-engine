<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# AGENTS.md — NeuTR Engine Architecture, Security, Anti-Regression & Public-Repo Guidelines

This document defines mandatory engineering, architecture, security,
verification, and professionalism rules for humans and coding agents working in
`neutr-engine`. It complements [CONTRIBUTING.md](CONTRIBUTING.md) (CLA and
licensing) and [SECURITY.md](SECURITY.md).

Every policy here is backed by a mechanical gate in `Makefile`, `tools/`, or
`.github/workflows/ci.yml`. If a rule is not checked automatically, treat any
drift as a bug in both the code and the test suite.

---

## 1. Repository Scope, Commercial IP Isolation & Branch Discipline

- **Desktop-only repository:** `neutr-engine` targets consumer and workstation
  accelerators only:
  - NVIDIA CUDA: `sm_86` (RTX 3090), `sm_89` (RTX 4090), `sm_120a` (RTX 5090),
    `sm_121a` (DGX Spark GB10).
  - AMD ROCm/HIP: `gfx1151` (Strix Halo / RDNA 3.5).
- **Strict commercial datacenter IP isolation:** Never introduce datacenter GPU
  build targets (`sm_90*`, `sm_100*`, `sm_103*`, `gfx942`, `gfx90a`), datacenter
  kernels, profiles, tests, or scripts into `neutr-engine`. Do not add casual
  references to Hopper, H200, B200, or B300 inside source code, build scripts,
  or kernel comments. Datacenter engines live in a separate commercial
  repository; only explicit Commercial Datacenter Edition disclaimers in
  top-level documentation/reports and target-refusal guardrails in
  `CMakeLists.txt` / `tools/check_repo_hygiene.py` may reference them.
- **Clean branch, tag, and release hygiene:**
  - Branch strictly from `origin/main`. Never merge or cherry-pick branches
    carrying stale or unrelated pre-cleanup ancestry onto `main`.
  - Delete merged feature branches promptly and never push scratch or backup
    tags (`backup/*`, `wip/*`).
  - Before tagging any release, verify `make preflight` and all CI jobs pass
    green on the exact release commit.
  - Because GitHub permanently retains closed/merged pull-request refs
    (`refs/pull/*/head`), never flip a private development repository containing
    historical commercial IP to Public in place — publish public repositories
    only from a clean orphan commit exported from a verified `main` tree.
- **One branch, one worktree, one active owner:** Never edit, reset, or build
  inside a dirty worktree owned by another active session. Create a dedicated
  worktree (`git worktree add`) for every independent track and land changes
  incrementally back to `main`.
- **Single-track modular development (no monolith-then-port):** Never develop
  features on an unrefactored fork or monolithic copy and bulk-port them later.
  Every kernel, loader, and route change lands directly in the modular layout
  so CI gates and unit tests run against the real code on every commit.

---

## 2. Target Architecture & Hard Module Boundaries

All changes must preserve and strengthen the modular layout:

```text
engines/
  common/              # Shared CUDA/HIP/C++ primitives & contracts (zero model-specific logic)
    strata_arch_macros.h        # Value-safe predicates (never `#if defined(FLAG)` on =0 macros)
    strata_manifest_contract.h  # Canonical GGML qtype, role & uniform_s2 validation
    strata_env.h                # Canonical C/C++ typed env helpers (`strata_env_*`)
    strata_p6_format.h          # Canonical Planar-P6 layout helpers
    safetensors_json.h          # Pure-host JSON & SafeTensors header parser
    fp_host_math.h              # Pure-host FP16/BF16/E4M3/E2M1 math helpers
    strata_gpu_compat.cuh       # CUDA/HIP compatibility layer
    strata_vmm_kv.cuh           # Shared VMM paged KV pool
    ggml_quant_kernels.cuh      # Umbrella for engines/common/quant/*.cuh (never fork per engine)
    neutr_splines.cuh           # Certified NeuTR splines
    neutr_dist_comm.cuh         # Shared multi-GPU collective helpers
  qwen/                # Qwen 3.8 / Qwen 4 backend (modular 3-TU CUDA build)
    qwen_cabi.h                 # Canonical extern "C" ABI (header-driven exact export check)
    qwen_config.h               # Parsed-once QwenEngineConfig + structured startup echo
    qwen_device_tu.cu           # Single device-module TU aggregating domain .cu files
    qwen_loader_io.cu           # Pure-host io_uring / cache TU
    qwen_runtime.cu             # Pure-host C ABI export TU
    strata_qwen38_flash.cu      # Thin unity compatibility shim (<= 50 lines)
    hip/                        # STRATA_HIP_AMD-guarded RDNA 3.5 kernels (excluded on NVIDIA)
    build_cuda.sh / build_hip.sh
  glimmer/             # Muse Glimmer 1.5 backend
    glimmer_cabi.h / glimmer_wave8_cabi.h
    glimmer_config.h
    strata_glimmer_flash.cu     # Umbrella including glimmer_flash_*.cuh modules
    build_glimmer_cuda.sh
  experimental/        # Opt-in prototypes excluded from default production builds
zig/src/
  server_http_common.zig  # Shared HTTP, SSE, auth, health, env helpers, and canonical CLI flags
  engine_vtable.zig       # Typed EngineVTable contract
  cli_config.zig          # CLI flag parsing, auto-sizing, and fail-closed :8085/:8086 policy
  main.zig                # Thin entrypoint wiring shared routes and backends
  glimmer_server.zig      # Glimmer adapter delegating HTTP/env/CLI contracts to shared layer
tools/
  check_cabi_exports.py   # Header-driven exact symbol export gate (no magic counts)
  check_flash_split_plan.py # Structural layout, HIP-guard, C ABI set, and layering ratchet gate
  audit_env_vars.py       # Env-var, doc-sync (`--check-docs`), and arch-macro gate
  audit_ptx_spills.py     # PTX/SASS register-spill gate (`--strict` and `--ratchet`)
  check_repo_hygiene.py   # SPDX, license, path, secret, slang, emoji, and doc-link gate
  spill_baselines/        # Checked-in per-arch Qwen spill ratchet baselines
```

### Hard Boundary Rules

1. **No monolithic regression:** `strata_qwen38_flash.cu` must remain a thin
   unity shim (`<= 50` lines). Put new subsystems in focused headers or domain
   `.cu`/`.zig` modules and wire them via minimal hooks.
2. **No new inverted `common/ -> engine/` includes:** `engines/common/` must
   never add new `#include`s referencing `engines/qwen/` or `engines/glimmer/`.
   The two legacy fallbacks (`quant_env_and_types.cuh`, `quant_moe_dispatch.cuh`)
   are ratcheted by `tools/check_flash_split_plan.py` and may only shrink.
3. **One shared primitive, one file:** Shared primitives (Planar-P6 packing,
   conditional CUDA Graph helpers, SafeTensors/JSON parsing, VMM KV, arch
   macros, manifest validation) belong in `engines/common/`. Never copy-paste
   `.cuh` files between `engines/qwen/` and `engines/glimmer/`.
4. **Header-driven C ABI only (zero magic counts):** Every exported `strata_*`
   or `glimmer_*` function must be declared in `qwen_cabi.h` or
   `glimmer_cabi.h` / `glimmer_wave8_cabi.h`. Validate `.so` exports strictly
   against headers via `tools/check_cabi_exports.py --strict` — never hardcode
   symbol counts like `>= 54` or `== 129`.
5. **Thin shared Zig HTTP/CLI layer:** New OpenAI/Anthropic parameters, auth,
   SSE framing, health fields, and canonical CLI flags belong in
   `zig/src/server_http_common.zig` and `zig/src/cli_config.zig` so Qwen and
   Glimmer never drift. Do not silently clobber engine env/auto defaults when a
   CLI flag was not explicitly passed (check `*_set`).
6. **Backend & experimental isolation:** AMD RDNA 3.5 (`gfx1151`) kernels stay
   under `engines/qwen/hip/` guarded by `STRATA_HIP_AMD`. Experimental code
   lives in `engines/experimental/` or behind opt-in `STRATA_ENABLE_*_ENABLED`
   build predicates, never as `if (false && ...)` branches in hot decode paths.

---

## 3. Translation Unit, Multi-Arch & Register Spill Policy

- **Architecture targeting:** Always use `sm_120a` / `sm_121a` (never bare
  `sm_120` / `sm_121`, which disables arch-accelerated PTX) and `sm_86` / `sm_89`
  (never `sm_86a` / `sm_89a`). When invoking build scripts under `nice`, pass
  `STRATA_CUDA_ARCH=...` *before* `nice`.
- **No `-DFLAG=0` hazards:** Never pass `-DSTRATA_HAS_BLACKWELL_FP4=0` (or any
  feature macro `=0`) to compilers. Always test value-safe predicates from
  `engines/common/strata_arch_macros.h` (`#if STRATA_HAS_BLACKWELL_FP4_ENABLED`),
  enforced by `tools/audit_env_vars.py --strict-macros`.
- **Honest per-backend PTX/SASS spill gates:**
  - **Glimmer (`libstrata_glimmer_cuda.so`):** `STRATA_SPILL_AUDIT=strict`
    (`0 B` stack and local memory spills across ALL kernels) on all 4 desktop
    architectures (`sm_86`, `sm_89`, `sm_120a`, `sm_121a`) in both default and
    `--superluminal` builds.
  - **Qwen (`libstrata_qwen38_cuda.so`):** `STRATA_SPILL_AUDIT=ratchet` against
    `tools/spill_baselines/qwen_<arch>.json` on all 4 desktop architectures.
    **Zero new spilling kernels and zero spill-byte increases are permitted.**
    When you reduce or eliminate spills, tighten the baseline JSON in the same
    commit using `tools/audit_ptx_spills.py --write-baseline`.
- **Strict C ABI verification on every `.so` build:** Both `build_glimmer_cuda.sh`
  and CI/Makefile `build_cuda.sh` runs must pass `STRATA_CABI_CHECK=strict`.
- **No `-march=native`:** Host CPU MoE dispatch (`strata_qwen38_cpu_moe.h`) must
  keep runtime CPUID dispatch (`avx512` / `avx2` / `scalar`) for portability.
- **Keep device helpers compact:** Do not grow functions in ways that force
  raising `-Xcicc --Xopt=-inline-total-budget=...` or spilling hot registers.

---

## 4. Configuration, Default-OFF Policy & Env-Var Discipline

Unchecked env-var sprawl and prematurely defaulted toggles are the #1 source of
performance and correctness regressions. Follow these four rules strictly:

1. **Default-OFF rule for every new optimization toggle:** Any new kernel path,
   tiling/split-K switch, speculative heuristic, short-vocab trick, or PDL/fusion
   knob **MUST default OFF (`false` / `0`)** when first introduced. It may only
   be flipped to default ON in a follow-up change after an uncontended A/B
   receipt verifies ALL of the following:
   - Strict determinism (`R1 == R2` bit-exact) and `unsafe_excess_total == 0.0`
     before and after the run.
   - Greedy `temp=0` token parity against the baseline (if *any* prompt changes
     greedy output SHA, investigate and prove `0.000000 KL` / numeric invariance
     before flipping default — never shrug off unexplained SHA shifts).
   - No regression across supported draft-K settings, target models, or GPU
     architectures (`sm_86`, `sm_89`, `sm_120a`, `sm_121a`).
   - Net end-to-end gain on the full benchmark suite, not just a microbenchmark.
2. **Use canonical typed helpers — no new raw `getenv()` sprawl:**
   - C/C++/CUDA: use `strata_env_{bool,int,float,str}` (`engines/common/strata_env.h`)
     and parse once at startup into `QwenEngineConfig` (`qwen_config.h`) or
     `GlimmerRuntimeConfig` (`glimmer_config.h`). Do not add raw `getenv()`
     calls or `static const bool` lazy-init lambdas inside per-layer/per-step
     launch sites.
   - Zig: use `server_http_common.envBool` / `envI32` / `envF32` / `envStr` /
     `envFlagTruthy`.
3. **Document every env var in `docs/ENV_VARS.md`:** Every `STRATA_*`,
   `NEUTR_*`, or `GLIMMER_*` env var read in `engines/` or `zig/src/` must be
   documented in `docs/ENV_VARS.md` with its default and safety class
   (`lossless`, `perf-tuning`, `debug`, `experimental`). Enforced in CI via
   `tools/audit_env_vars.py --strict-macros --check-docs docs/ENV_VARS.md`.
4. **Safe, self-describing defaults:** Default settings must be strictly
   lossless (`0.000000 KL`), bootable within the target GPU's VRAM, and echoed
   in a single structured startup config line so receipts are reproducible.

---

## 5. Model Packing & Manifest Contract

- **Explicit dtype & scale contract:** Every matrix role in
  `.neutr_nvfp4_cache/manifest.json` follows the `qtype` and `uniform_s2`
  invariants in `engines/common/strata_manifest_contract.h`:
  - `ffn_*_exps`, `ssm_qkv`, `ssm_gate`, `ssm_out`, `attn_q/k/v/o`,
    `ffn_*_shexp`, `lm_head`: `GGML_NVFP4 (40)` with uniform per-matrix `s2`
    (`per_row_s2=False`) whenever quantized for Planar-P6 / `cublasLt` FP4.
  - `hc_*`, `ffn_gate_inp`, `tok_embd`: `BF16 (30)` (or `F16` / `F32` where
    specified).
  - Norms, `ssm_dt`, `ssm_a`, `ssm_conv1d`, `ple_conv1d`, `ffn_gate_inp_shexp`:
    `F32 (0)`.
- **No silent precision promotion or silent fast-path skip:** Packers
  (`tools/pack_qwen38_nvfp4.py`) preserve `BF16`/`F16` unless `--quant-dense
  nvfp4` is requested. Loaders log a loud diagnostic if expected `uniform_s2`
  is absent instead of silently bypassing Planar-P6 / FP4 paths.

---

## 6. Correctness, Real-Fixture Regression Tests & Honest Benchmarking

- **Real-world fixture tests are mandatory for every parser/CLI/protocol change:**
  - Never rely solely on flat synthetic JSON mocks. When touching config/JSON
    loaders (`safetensors_json.h`, `glimmer_config.h`, `strata_dflash2.cuh`),
    add tests using real nested HuggingFace `config.json` shapes (including
    nested `dflash_config`, `rope_parameters`, `text_config`, `vision_config`).
  - When touching CLI flags or README launch commands, keep the README smoke
    tests in `zig/src/cli_config.zig` passing against the exact documented flags.
  - Every bugfix or regression fix must add a regression test that would have
    caught the bug before it landed.
- **Strict dual-port isolation (`:8085` vs `:8086`):** Production and lossless
  leaderboard runs use `--hyperdrive lossless` on `:8085` with
  `unsafe_excess_total == 0.0` verified before and after. Experimental or lossy
  KV/spec modes must fail closed on `:8085`.
- **Inspect protocol & metric telemetry alongside TPS:** Verify SSE streaming
  chunk behavior, reasoning/content token accounting, tool-call JSON types, and
  quality score (`Q`) — never optimize TPS by degrading protocol compliance or
  silently breaking client token accounting.
- **Honest comparisons only:** Never claim a win over another engine or
  checkpoint unless measured with the same harness, prompt set, temperature,
  thinking mode, context length, and hardware. Report regressions alongside wins.

### Mandatory Preflight Before Every Commit / PR

Run:

```bash
make preflight
```

This runs, in order:
1. `make hygiene` (`tools/check_repo_hygiene.py`, shell syntax, Python compile)
2. `make audit` (`audit_env_vars.py --strict-macros --check-docs docs/ENV_VARS.md`, `check_flash_split_plan.py`)
3. `make test-host` (all 17 host C++20 unit tests + all Python tooling/packer tests)
4. `make zig-test` and `make zig-build`

Additionally, whenever changing CUDA/HIP code or C ABI headers:
5. Run the GPU build (`make glimmer-cuda` / `make qwen-cuda` / `make qwen-hip`)
   with strict C ABI and spill checks (`strict` for Glimmer, `ratchet` for Qwen)
   across affected architectures, plus a live `ex=0.0/0.0` smoke test.
6. Whenever touching `formal/lean/`, run `make verify-lean`.

---

## 7. Security, Concurrency, Memory & Filesystem Safety Invariants

Every HTTP route, cache, loader, binary wire format, and GPU/host boundary must
uphold these invariants without exception:

### HTTP/1.1, JSON, Auth & Dual-Port Firewall
- **Request/response smuggling defense:** Reject `Transfer-Encoding` on
  non-chunked endpoints and proxies, reject duplicate `Content-Length` /
  `Authorization` / `X-Admin-Key` / routing headers, reject whitespace before
  `:` (RFC 7230/9112), reject bare `\r`/`\n`/NUL in request/status lines and
  headers, and validate strict RFC 9112 hex digits (no `_` separators or leading
  whitespace) in chunked decoders.
- **Bodyless responses (`HEAD`, `1xx`, `204`, `304`):** Never write a response
  body on `HEAD` (including error responses and HTTP proxies), and never attempt
  to read a `Content-Length` body on `HEAD` responses in reverse proxies.
- **Bounded JSON & DoS protection:** Enforce JSON nesting depth `<= 64` before
  parsing untrusted bodies, strip repeated UTF-8 BOMs, cap initial body buffer
  pre-allocation, enforce array/message count caps (`MAX_APPEND_MESSAGES`), and
  bound concurrent expensive pre-admission index builds.
- **Fail-closed `:8085` lossless firewall:** Enforce `:8085` tier rejection
  *before* reading large request bodies. Canonicalize/reject percent-encoding,
  matrix `;` parameters, path traversal, and unicode-escape (`\u`) fallback
  evasions across every OpenAI, Anthropic, and proxy route (`/v1/chat/completions`,
  `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`,
  and `/v1/orbital/*`).
- **Auth & multi-tenant isolation:** Require authentication whenever *either*
  `valid_keys` or `admin_keys` is configured (never fall open on admin-only
  configs). Gate detailed `/health` telemetry behind auth when keys are set
  (returning only `{"status":"ok"|"degraded"}` unauthenticated, and never
  leaking host filesystem paths). Scope stateful sessions (`OrbitalSession`) to
  a constant-time tenant `owner_hash` derived from the authenticated key (zero
  hash only when auth is disabled), with per-owner quotas and lease eviction /
  rollback on upstream failures.

### Multi-Threaded Host & GPU Lifetime Safety
- **Reference-counted shared session handles:** Any heap-allocated object
  returned past a manager mutex (such as `OrbitalSession`) must use atomic
  reference counting (`acquire()` / `release()`) so concurrent `DELETE` cannot
  trigger heap UAF or destroy mutexes/FDs in use by another thread.
- **Strict LIFO shutdown ordering:** Initialize GPU/mapped-ring subsystems
  *before* spawning background scheduler threads so `defer` teardown joins the
  scheduler thread before freeing CUDA streams, mapped host rings, or device
  telemetry buffers.
- **Single-thread CUDA stream ownership:** Never call `cudaMemcpyAsync` or
  `cudaStreamSynchronize` on the scheduler's CUDA stream from HTTP worker
  threads. Poll device telemetry exclusively on the scheduler thread into a
  mutex-protected snapshot, and guard any stream query with
  `cudaStreamIsCapturing`.
- **Unconditional CUDA graph invalidation & C2C ordering:** Invalidate cached
  CUDA graphs whenever re-initialization frees previously armed device buffers
  (even if subsequent reallocation fails). Lock-free CPU↔GPU seqlocks must issue
  warp-wide `fence.acq_rel.sys` before relaxed payload loads on GPU and
  outer-shareable `dmb oshst`/`dmb oshld` barriers on ARM64 C2C.

### Filesystem, Wire Integrity & Test Hygiene
- **Hardened POSIX file & directory I/O:** For all caches, spill logs,
  calibration taps, adapter loaders, and Python tooling: open parent directories
  with `O_DIRECTORY | O_NOFOLLOW`, verify via `fstat` that `S_ISDIR`,
  `uid == geteuid()`, and `(mode & 0o077) == 0`; open files with
  `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, verify `S_ISREG` and `uid == geteuid()`,
  enforce `0o600` (`fchmod`), write via unique temp + `fsync` + atomic rename,
  and unlink while holding exclusive locks using monotonic per-instance
  filenames.
- **Linux Zig `tmpDir` portability:** Never call `std.posix.fchmod(tmp.dir.fd, ...)`
  on `std.testing.tmpDir` (Linux opens `tmpDir` with `O_PATH`, returning
  `EBADF`); always use `std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0)`.
- **Cryptographic integrity & finite numerics:** Verify SHA-256 digests (not
  CRC32 alone) and reject `NaN`/`Inf` FP32/FP16/BF16 values before uploading
  adapters or splicing media tensors into GPU memory. Never leave untrusted
  bytes in output structs on deserialization failure.
- **Always-evaluated C/C++ test checks:** Never put side-effecting calls inside
  `assert(...)`. Use an always-evaluated `TEST_CHECK(...)` macro so every host
  test builds and passes under `-DNDEBUG -Wall -Wextra -Wpedantic -Werror`.

---

## 8. Public-Repo Professionalism, Hygiene & Operational Safety

This repository is public-facing under `PolyForm-Noncommercial-1.0.0`. Every
file must read like clean, disciplined systems engineering:

- **SPDX & Attribution:** Include `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`
  in lines 1–6 of every new source/script/header/proof file. Commit author:
  `Nicholas <nicholas@steav.io>` (no AI co-author trailers).
- **Professional tone & zero embarrassment policy:**
  - Write comments, file banners, `stderr` diagnostics, tests, commit messages,
    and docs in calm, objective engineering language.
  - **Forbidden in code, comments, logs, tests, and docs:**
    - Internal sprint/lane/wave/ticket/PR work-item tags in user-facing logs or
      new code (`[W6-A]`, `[M9-B1]`, `[LANE-C]`, `[W12-E]`, `P0-1`, `A3C-*`,
      `PR-*-*`, `Track N`, `Strike #N`, `Phase 1/2` internal scaffolding) — use
      clear subsystem prefixes (`[qwen]`, `[glimmer]`, `[neutr]`, `[orbital]`).
    - Hyperbolic or promotional phrasing (`World-Record`, `Silicon Exploit`,
      `Breakthrough`, `Ultra-Fast`, `Rocket`, `kills`, `crushes`, `godmode`),
      double exclamation marks (`!!`), ALL-CAPS shouting, profanity, emojis,
      or internal agent codenames.
    - Unfinished documentation placeholders (`[verify]`, `see source` stubs,
      dead file/line pointers, duplicate table rows) or dead unparsed CLI
      `--help` flags.
    - Personal paths (`/Users/...`, `/home/...`, `/root/...`, `/workspace/...`),
      internal repository/worktree paths, API keys, private keys, hardcoded
      secrets, or personal cloud-rental automation.
- **Cross-document factual consistency:**
  - Keep version tags synchronized across `README.md`, `Dockerfile`,
    `install.sh`, and `CHANGELOG.md`, and keep test counts synchronized across
    `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `Makefile`, and
    `.github/PULL_REQUEST_TEMPLATE.md`.
  - Claims and benchmark numbers across `README.md`, SVG charts, `CHANGELOG.md`,
    and `docs/papers/` must never contradict each other: distinguish same-box
    vs. cross-machine runs, cached vs. uncached TTFT, and sample sizes
    consistently everywhere, and distinguish Glimmer's `0 B` strict spill gate
    from Qwen's per-arch spill ratchet.
- **Operational safety:**
  - Never use `pkill -f` on shared or remote hosts; kill only by verified PID.
  - Never disturb unrelated services or sibling instances; confirm cloud
    instance teardown via API.
  - Never solve or bypass CAPTCHAs or anti-bot gates.
  - Keep diffs surgical: do not reformat unrelated code, and commit in small,
    single-purpose increments.
