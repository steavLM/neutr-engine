# NeuTR: Single-Graph Neural Execution (original paper, 6 December 2026)

This is the original NeuTR research paper, kept as it was published internally on
6 December 2026. It describes the NeuTR research project that NeuTR Engine came
out of, not NeuTR Engine itself. Its experiments ran on research code (single ONNX
graphs, NVIDIA L4 and A100 GPUs, dense models up to 8B and a 27B hybrid model),
and most of that code is not in this repository. The report rewritten to describe
the released engine is in [`../neutr-engine/`](../neutr-engine/); its Appendix B
lists what changed.

| File | What it is |
| --- | --- |
| [`NeuTR-arxiv.pdf`](NeuTR-arxiv.pdf) | The paper as built on 6 December 2026 (26 pages). This is the reference copy. |
| [`arxiv/`](arxiv/) | The arXiv source: `main.tex`, `references.bib`, the prebuilt `main.bbl`, `00README.XXX` and the five figures. |
| [`paper.md`](paper.md) | A Markdown rendering for reading on GitHub. |
| [`figures/`](figures/) | PNG renders of the figures, used by `paper.md`. |

## Provenance

`NeuTR-arxiv.pdf` and every file in `arxiv/` are byte-for-byte copies of `paper/` at
tag `arxiv-v1` (commit `5af8079`) of the NeuTR research repository. They are not
edited here. The commit hashes, file paths and Lean files the paper cites refer to
that repository. The paper's statement that its code is GPL-3.0-only applies to
that research repository, which is not public. This repository is licensed under
PolyForm Noncommercial 1.0.0.

## Building

The PDF builds from `arxiv/` with Tectonic (`tectonic main.tex`) or with
`pdflatex main.tex` run twice, which uses the included `main.bbl`.

`../md-build/build-md.sh docs/papers/neutr-single-graph` regenerates `paper.md` and `figures/`
(pandoc 3, Python 3, poppler), using the settings in `md-build.yaml`. The
Markdown differs from the PDF in presentation only: citations are author-year
instead of numbered, reference page ranges are omitted, and math inside spanned
tables and figure captions is written as plain text.

The PDF and PNG files are pinned by SHA-256 in `tools/check_repo_hygiene.py`. After
regenerating or replacing any of them, update `CERTIFIED_PAPER_MEDIA_SHA256` or CI fails.
