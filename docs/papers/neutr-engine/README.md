# NeuTR Engine technical report (revision of 24 December 2026)

This report describes NeuTR Engine as released in this repository. It replaces,
for the engine, the original NeuTR research paper of 6 December 2026, which
described separate single-graph ONNX research code. This report describes the
Zig server, the Glimmer and Qwen desktop engines, what the Lean files in
`formal/lean` prove, and the measurements with the build each came from.
Appendix B lists every claim of the original paper that was removed, kept, or
changed.

| File | What it is |
| --- | --- |
| [`NeuTR-Engine-report.pdf`](NeuTR-Engine-report.pdf) | The report (9 pages). This is the reference copy. |
| [`arxiv/`](arxiv/) | The arXiv source: `main.tex`, `references.bib`, the prebuilt `main.bbl` and `00README.XXX`. |
| [`paper.md`](paper.md) | A Markdown rendering for reading on GitHub. |

## Sources of the numbers

The benchmark tables use the same receipt-checked values as the release post and
name the build behind each value (Appendix A). Every measured build predates the
released code. Raw receipts are archived but not yet published. Statements about
the code refer to this repository at the commit that adds this report.

## Building

The PDF builds from `arxiv/` with Tectonic (`tectonic main.tex`) or with
`pdflatex main.tex` run twice, which uses the included `main.bbl`.

`../md-build/build-md.sh docs/papers/neutr-engine` regenerates `paper.md`
(pandoc 3, Python 3, poppler), using the settings in `md-build.yaml`.

The PDF is pinned by SHA-256 in `tools/check_repo_hygiene.py`. After rebuilding it,
update `CERTIFIED_PAPER_MEDIA_SHA256` or CI fails.
