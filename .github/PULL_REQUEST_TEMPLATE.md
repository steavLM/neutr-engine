## Summary

- What changed and why:

## Verification

- [ ] `make preflight` passes (`hygiene`, `audit`, all 15 host C++20 tests, Python tests, `zig build test`, `zig build -Doptimize=ReleaseFast`, and Lean 4 certificates)
- [ ] Any new optimization toggle defaults OFF (`false`/`0`) until verified with an uncontended `0.000000 KL` A/B receipt; any new env var is documented in [docs/ENV_VARS.md](https://github.com/steavLM/neutr-engine/blob/main/docs/ENV_VARS.md)
- [ ] Modified CUDA builds pass strict C ABI export checks and spill gates across `sm_86`, `sm_89`, `sm_120a`, `sm_121a` (Glimmer: `--strict` 0 B spills; Qwen: `--ratchet` against `tools/spill_baselines/qwen_<arch>.json`)
- [ ] Real-world fixture regression tests added for any parser, CLI, or protocol fix

## Guidelines & Contributor License Agreement (Required)

- [ ] I have followed [AGENTS.md](https://github.com/steavLM/neutr-engine/blob/main/AGENTS.md) and read [CONTRIBUTING.md](https://github.com/steavLM/neutr-engine/blob/main/CONTRIBUTING.md), and agree to the dual-licensing Contributor License Agreement (PolyForm Noncommercial License 1.0.0 and commercial licensing).
