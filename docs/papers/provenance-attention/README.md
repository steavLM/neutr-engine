# Breaking the Text-Only Provenance Ceiling with 22.5-39.0 KiB of Frozen-Base Attention Logit Biases (23 December 2026)

This research paper introduces the out-of-band 3-bit token provenance attention
logit bias (`NEUTRPRV` v1/v2) over 100% frozen model weights, evaluated on
`Qwen3-8B` BF16 (22.5-27.0 KiB) and `Muse-Glimmer-1.5-30B` BF16 (39.0 KiB).

In NeuTR Engine, the `NEUTRPRV` v2 runtime bias loader and calibration script
live in [`engines/glimmer/strata_glimmer_prov_bias.cuh`](../../../engines/glimmer/strata_glimmer_prov_bias.cuh)
and [`tools/calibrate_orb_prov_bias.py`](../../../tools/calibrate_orb_prov_bias.py).

| File | What it is |
| --- | --- |
| [`provenance-attention.pdf`](provenance-attention.pdf) | The compiled paper (3 pages). This is the reference copy. |
| [`arxiv/`](arxiv/) | Self-contained arXiv source: `main.tex`, `references.bib`, prebuilt `main.bbl`, `00README.XXX`, and `figures/fig1_provenance.png`. |
| [`paper.md`](paper.md) | A Markdown rendering for reading on GitHub. |
| [`figures/`](figures/) | PNG figure used by `paper.md`. |

## Building

The PDF builds from `arxiv/` with Tectonic (`tectonic main.tex`) or with
`pdflatex main.tex` run twice, which uses the included `main.bbl`.

`../md-build/build-md.sh docs/papers/provenance-attention` regenerates `paper.md`
(pandoc 3, Python 3), using the settings in `md-build.yaml`.

The PDF and PNG files are pinned by SHA-256 in `tools/check_repo_hygiene.py`.
After rebuilding or replacing any of them, update `CERTIFIED_PAPER_MEDIA_SHA256`
or CI fails.
