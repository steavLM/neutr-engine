# Security Policy

## Reporting a Vulnerability

Please do not open public GitHub issues for suspected security vulnerabilities
(including memory-safety bugs in CUDA/HIP kernels, Zig HTTP/SSE parsers,
safetensors loaders, or prompt/tool-grammar isolation issues).

Report security issues privately via
[GitHub Private Vulnerability Reporting](https://github.com/steavLM/neutr-engine/security/advisories/new)
or by email to **nicholas@steav.io** with:

- A minimal reproduction or proof-of-concept input
- Target hardware/toolchain (`sm_120a`, `sm_121a`, `sm_89`, `sm_86`, `gfx1151`, Zig/CUDA/ROCm version)
- Expected vs. observed behavior and impact assessment

We will acknowledge receipt within 72 hours and coordinate a fix before public
disclosure.

## Repository & CI Runner Security Model

- All untrusted pull requests run exclusively on ephemeral GitHub-hosted CPU
  runners with read-only repository tokens (`contents: read`) and SHA-pinned
  third-party actions.
- Self-hosted GPU hardware verification workflows never trigger on untrusted
  fork pull requests.
- `main` enforces branch protection across all maintainers (pull requests with
  all required CI checks green), release tags (`v*`) are protected against
  mutation or deletion, and GitHub secret scanning with push protection is
  enabled.
