# Non-Evicting KV Rescue, Adaptive-Depth Halting, and Inference Calibration for MoE Serving (23 December 2026)

This research paper consolidates our inference-efficiency evaluations across
`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B-NVFP4`, and `Qwen3-VL-4B`:

- Non-evicting dual-precision `MXFP4+KIVI2` KV compression (`2.85 bpe`) and
  two-tier `MXFP4` + 2-bit key-sketch rescue (`2.12 bpe`).
- Single-layer live `KL(T=3)` diagonal Fisher rank allocation at exact `2.12 GB`
  sidecar byte parity on looped `Qwen4`.
- Weitzman optimal-search and hybrid `ΔKL + 0.5·1[top-1 flip]` unbiased Bellman
  adaptive-depth halting (`min_T = 3`, zero-spill CUDA conditional graphs).
- Token-0 CoT-decoding branching, frozen post-hoc inference calibration heads,
  and the complete ledger of pre-registered negative/tied inference controls.

In NeuTR Engine, the corresponding implementations live in
[`engines/glimmer/strata_glimmer_kivi2_kv.cuh`](../../../engines/glimmer/strata_glimmer_kivi2_kv.cuh),
[`engines/glimmer/strata_glimmer_kivi2_runtime.cuh`](../../../engines/glimmer/strata_glimmer_kivi2_runtime.cuh),
[`engines/qwen/strata_weitzman_halt_eps.h`](../../../engines/qwen/strata_weitzman_halt_eps.h),
[`engines/qwen/strata_loop_cond_graph.cuh`](../../../engines/qwen/strata_loop_cond_graph.cuh),
and [`tools/calibrate_weitzman_halt_eps.py`](../../../tools/calibrate_weitzman_halt_eps.py).

| File | What it is |
| --- | --- |
| [`non-evicting-kv-and-halting.pdf`](non-evicting-kv-and-halting.pdf) | The compiled paper (4 pages). This is the reference copy. |
| [`arxiv/`](arxiv/) | Self-contained arXiv source: `main.tex`, `references.bib`, prebuilt `main.bbl`, `00README.XXX`, and figures. |
| [`paper.md`](paper.md) | A Markdown rendering for reading on GitHub. |
| [`figures/`](figures/) | PNG figures used by `paper.md`. |

## Building

The PDF builds from `arxiv/` with Tectonic (`tectonic main.tex`) or with
`pdflatex main.tex` run twice, which uses the included `main.bbl`.

`../md-build/build-md.sh docs/papers/non-evicting-kv-and-halting` regenerates
`paper.md` (pandoc 3, Python 3), using the settings in `md-build.yaml`.

The PDF and PNG files are pinned by SHA-256 in `tools/check_repo_hygiene.py`.
After rebuilding or replacing any of them, update `CERTIFIED_PAPER_MEDIA_SHA256`
or CI fails.
