<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Certified NeuTR Frozen Spline Tables

This directory contains the four frozen piecewise-polynomial spline archives (`.npz` NumPy ZIP bundles of little-endian float32 knot/value/inverse arrays) used by NeuTR Engine's deterministic activation and normalization kernels.

## Role in the Inference Pipeline

NeuTR replaces hardware-dependent transcendental calls (`rsqrt`, `exp`, `sigmoid`, `softplus`, `reciprocal`, and vision `gelu` / attention reciprocals) with certified spline table lookups verified at startup. Every loaded table is checked fail-closed against its full 64-character SHA-256 digest in [`zig/src/splines.zig`](../zig/src/splines.zig) and enforced in CI by [`tools/check_repo_hygiene.py`](../tools/check_repo_hygiene.py).

## Certified Table Inventory & SHA-256 Checksums

| Archive | Size (bytes) | Embedded Tables | SHA-256 Digest |
| :--- | ---: | :--- | :--- |
| `frozen_splines-003.npz` | 36,039 | `exp_neg`, `reciprocal_softmax`, `rsqrt_rms`, `silu` | `f9232f8e10739b63a675bb3b8db58fae0c83f0c1ed9a2b2d2049cbb5a93ac525` |
| `frozen_splines-hybrid.npz` | 25,558 | `exp_decay`, `sigmoid`, `softplus_residual` | `6264770ac0cbecc373fc05508036a21769e3f63f0cba93b32dfdebf855c9fe24` |
| `frozen_splines-hybrid27.npz` | 37,686 | `exp27`, `rsqrt27` | `681095adf9b75a87ab81c3e5d0f32b2be85556fe2998974781d9c4f2ee374aee` |
| `frozen_splines-vision.npz` | 22,798 | `gelu_erf_phi`, `gelu_tanh_phi`, `reciprocal_attn` | `4036dbe22a83af79e6f5b116691af571d628244b0b3048d9ed797c39f9cef3c3` |

## Table Layout & Packing

Each table inside an archive stores four `.npy` float32 arrays named `<table_name>__knots.npy`, `<table_name>__values.npy`, `<table_name>__left_inverse.npy`, and `<table_name>__right_inverse.npy`.

- **`frozen_splines-hybrid27.npz`**: Supplies `rsqrt27` and `exp27` for RMSNorm, GDN L2 normalization, and softmax exponentials.
- **`frozen_splines-hybrid.npz`**: Supplies `sigmoid` and `softplus_residual` for SiLU/gate projections and recurrent decay terms.
- **`frozen_splines-003.npz`**: Supplies `reciprocal_softmax` (plus legacy `rsqrt_rms`, `silu`, and `exp_neg` tables) for normalized attention denominators.
- **`frozen_splines-vision.npz`**: Supplies `gelu_erf_phi`, `gelu_tanh_phi`, and `reciprocal_attn` for multimodal vision encoder blocks.

## Installation & Discovery Order

At runtime, `findSplinesDir` in [`zig/src/splines.zig`](../zig/src/splines.zig) probes in strict priority order:

1. Explicit CLI/API directory override (or `NEUTR_SPLINES_DIR` in model discovery).
2. Executable-relative paths: `<exe_dir>/../share/neutr/splines` (standard installed layout) followed by source-tree relative `splines/` directories.
3. System install locations: `/usr/local/share/neutr/splines`, `/usr/share/neutr/splines`.
4. Current working directory fallbacks (`splines`, `../splines`, `../../splines`, `../../../splines`).

Do not modify or regenerate these files without updating both the SHA-256 allowlist in [`zig/src/splines.zig`](../zig/src/splines.zig) and [`tools/check_repo_hygiene.py`](../tools/check_repo_hygiene.py).
