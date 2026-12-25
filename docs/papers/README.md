# NeuTR Engine Research Papers and Technical Reports

This directory collects the technical report describing the released engine, the
original NeuTR single-graph research paper, and the inference-systems research
whitepapers behind key NeuTR Engine subsystems. Each folder includes the
reference PDF, self-contained arXiv LaTeX sources (`arxiv/`), and a GitHub
Markdown rendering (`paper.md`).

| Paper | Date | Formats | Engine Mapping / Scope |
| --- | --- | --- | --- |
| **[NeuTR Engine: Device-Resident Speculative Decoding for MoE Serving](neutr-engine/)** | 24 Dec 2026 | [PDF](neutr-engine/NeuTR-Engine-report.pdf) · [MD](neutr-engine/paper.md) · [LaTeX](neutr-engine/arxiv/) | Technical report for the released Zig + CUDA/HIP engine, Lean 4 certificates, and receipt-checked benchmarks. |
| **[NeuTR: Single-Graph Neural Execution](neutr-single-graph/)** | 6 Dec 2026 | [PDF](neutr-single-graph/NeuTR-arxiv.pdf) · [MD](neutr-single-graph/paper.md) · [LaTeX](neutr-single-graph/arxiv/) | Original research paper describing the single-graph ONNX research predecessor (see `neutr-engine/` Appendix B for changes). |
| **[Deferred Partial-Report KV Eviction and Cold-Tier Re-Cueing](sperling-deferred-kv/)** | 23 Dec 2026 | [PDF](sperling-deferred-kv/sperling-deferred-kv.pdf) · [MD](sperling-deferred-kv/paper.md) · [LaTeX](sperling-deferred-kv/arxiv/) | Deferred partial-report KV ring (`engines/glimmer/strata_glimmer_sperling_ring.cuh`), centered-NVFP4 cold NVMe re-cueing, and `N=148` KV x draft sweep. |
| **[Breaking the Text-Only Provenance Ceiling with 22.5-39.0 KiB Attention Biases](provenance-attention/)** | 23 Dec 2026 | [PDF](provenance-attention/provenance-attention.pdf) · [MD](provenance-attention/paper.md) · [LaTeX](provenance-attention/arxiv/) | Out-of-band 3-bit token provenance attention logit bias (`NEUTRPRV` v1/v2) in `engines/glimmer/strata_glimmer_prov_bias.cuh` and `tools/calibrate_orb_prov_bias.py`. |
| **[Non-Evicting KV Rescue, Adaptive-Depth Halting, and Inference Calibration](non-evicting-kv-and-halting/)** | 23 Dec 2026 | [PDF](non-evicting-kv-and-halting/non-evicting-kv-and-halting.pdf) · [MD](non-evicting-kv-and-halting/paper.md) · [LaTeX](non-evicting-kv-and-halting/arxiv/) | Non-evicting `MXFP4+KIVI2` and 2-bit sketch rescue (`engines/glimmer/strata_glimmer_kivi2_*.cuh`), live `KL(T=3)` diagonal Fisher rank allocation, Weitzman hybrid Bellman halting (`engines/qwen/strata_weitzman_halt_eps.h`), token-0 branching, and calibration. |

## Rebuilding Markdown & Media Integrity

`docs/papers/md-build/build-md.sh docs/papers/<paper>` regenerates `paper.md`
from `<paper>/arxiv/main.tex` (requires pandoc 3.x and Python 3; poppler is also
used when converting vector PDF figures).

Every binary PDF and PNG under `docs/papers/` is strictly SHA-256 pinned in
`CERTIFIED_PAPER_MEDIA_SHA256` inside [`tools/check_repo_hygiene.py`](../../tools/check_repo_hygiene.py).
