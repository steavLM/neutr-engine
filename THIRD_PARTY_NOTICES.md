# Third-Party Notices and Attributions

NeuTR Engine is original software copyright (c) 2026 Nicholas (<nicholas@steav.io>)
and licensed under the PolyForm Noncommercial License 1.0.0, except for the
third-party components, system SDK interfaces, and algorithmic references
documented below.

---

## 1. Included Third-Party Source Files

### `engines/common/ggml_iq_tables.h` — MIT License (derived from `ggml-org/llama.cpp`)

`engines/common/ggml_iq_tables.h` contains integer quantization lookup tables
derived from `ggml-common.h` in `ggml-org/llama.cpp`. This file retains its
upstream `SPDX-License-Identifier: MIT` license:

> The MIT License
>
> Copyright (c) 2023-2026 The ggml authors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

---

## 2. External System & Toolchain Dependencies (Not Vendored)

The following toolchains and system libraries are installed separately by the
user and are not redistributed in this repository:

- **NVIDIA CUDA Toolkit 13.0+** (`nvcc`, `cuda_runtime.h`, `cublas_v2.h`,
  `cublasLt.h`, `libcuda`, `libcublas`, `libcublasLt`) — subject to the
  NVIDIA CUDA Toolkit End User License Agreement (EULA).
- **AMD ROCm / HIP / hipBLAS / hipBLASLt** (`hipcc`, `hip/hip_runtime.h`,
  `hipblas`, `hipblaslt`) — MIT License.
- **AMD ROCR-Runtime (`libhsa-runtime64`)** (`hsa/hsa.h`, `hsa/hsa_ext_amd.h`,
  `hsa/amd_hsa_queue.h`, `hsa/amd_hsa_signal.h`) — University of Illinois /
  NCSA License.
- **Zig Compiler & Standard Library (`std`)** — MIT License. Zero third-party
  Zig packages are vendored (`build.zig.zon` is not used).
- **Lean 4 Standard Library (`Init`)** — Apache-2.0 License (optional formal
  certificate verification; zero Mathlib dependency).
- **Linux OS UAPI & System Libraries** (`linux/io_uring.h`, `libc`, `libdl`,
  `libpthread`, `zlib`).

---

## 3. Clean-Room Algorithmic Acknowledgments

The following components are original clean-room implementations in NeuTR
Engine inspired by published research and public formats:

- **GGML Block Quantization Formats** (`engines/common/ggml_quant_kernels.cuh`) — clean-room
  CUDA/HIP kernels interoperable with public GGML/GGUF block formats.
- **Zero Entropy & Monotone Zero Entropy Speculative Verification**
  (`engines/glimmer/strata_glimmer_okc_spec.cuh`, `formal/lean/NeuTRGlimmerCert.lean`) —
  clean-room implementation inspired by ZE/MZE
  ([`arXiv:2612.25280`](https://arxiv.org/abs/2612.25280), Morris Yau, Chris Ré,
  Percy Liang) and tree-speculative verification techniques.
- **8D Gosset E8P Lattice Quantization** (`engines/common/mix1_e8p_primitives.cuh`,
  `engines/glimmer/strata_glimmer_mix1_e8p.cuh`,
  `engines/qwen/strata_mix1_e8p_kernels.cuh`) — clean-room CUDA kernels inspired
  by QuIP# and ExLlamaV3 lattice quantization formulations.
- **SafeTensors Binary Format** (`engines/common/safetensors_json.h`,
  `engines/glimmer/glimmer_safetensors.h`) — clean-room C/C++ parsers
  implementing the public HuggingFace SafeTensors specification.

---

## 4. External Model Weights (Not Redistributed)

NeuTR Engine does not bundle or redistribute any model checkpoints. Users
downloading Meta Muse Glimmer 1.5, Qwen 3.8, or Qwen 4 weights independently
are responsible for complying with the respective upstream model licenses.
