# Contributing to NeuTR Engine

Thank you for your interest in contributing to NeuTR Engine.

## Contributor License Agreement (CLA)

NeuTR Engine is dual-licensed: it is distributed publicly under the
**PolyForm Noncommercial License 1.0.0** and is also offered under separate
commercial licenses (see [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)).

To preserve the ability to offer both noncommercial and commercial licenses:

By submitting a pull request, patch, or other contribution to this repository,
you certify that:

1. Your contribution is your original work, or you have the legal right to
   submit it under these terms.
2. You grant **Nicholas (<nicholas@steav.io>)** a perpetual, worldwide,
   non-exclusive, irrevocable, royalty-free copyright and patent license to
   use, reproduce, modify, distribute, and sublicense your contribution under
   both the PolyForm Noncommercial License 1.0.0 and any commercial license
   terms offered for NeuTR Engine.

If you do not agree to these terms, please do not submit contributions.

## Development Guidelines

See [AGENTS.md](AGENTS.md) for the complete architecture, anti-regression, and
public-repo hygiene rules enforced in CI. Key requirements:

- **Glimmer CUDA kernels:** `0 B` stack frame and local memory spills enforced
  by `tools/audit_ptx_spills.py --strict` on `sm_86`, `sm_89`, `sm_120a`, and
  `sm_121a` (both default and `--superluminal` builds).
- **Qwen CUDA kernels:** zero spill regressions enforced by
  `tools/audit_ptx_spills.py --ratchet tools/spill_baselines/qwen_<arch>.json`
  with `STRATA_CABI_CHECK=strict` on `sm_86`, `sm_89`, `sm_120a`, and `sm_121a`.
- **AMD ROCm/HIP kernels:** keep `engines/qwen/hip/` compatible with `gfx1151`
  (Strix Halo / RDNA 3.5) and guarded behind `STRATA_HIP_AMD`.
- **Default-OFF toggles & env-var docs:** new optimization toggles default OFF
  until verified with an uncontended `0.000000 KL` A/B receipt; register and
  document new env vars in [docs/ENV_VARS.md](docs/ENV_VARS.md).
- **Local preflight gate:** run `make preflight` (hygiene, env-var/split-plan
  audits, all 17 host C++20 tests, Python tests, `zig build test`, `zig build`,
  and Lean 4 proofs) before opening a pull request.
- Include `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0` in new files.
