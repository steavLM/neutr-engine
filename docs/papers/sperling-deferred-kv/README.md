# Deferred Partial-Report KV Eviction and Cold-Tier Re-Cueing (23 December 2026)

This research paper evaluates deferred partial-report KV eviction (inspired by
Sperling's iconic-memory paradigm) and iterative centered-NVFP4 cold NVMe slab
re-cueing for long-context agentic workloads, alongside a controlled $N=148$
study of KV compression versus speculative draft acceptance.

In NeuTR Engine, the deferred partial-report ring implementation lives in
[`engines/glimmer/strata_glimmer_sperling_ring.cuh`](../../../engines/glimmer/strata_glimmer_sperling_ring.cuh).

| File | What it is |
| --- | --- |
| [`sperling-deferred-kv.pdf`](sperling-deferred-kv.pdf) | The compiled paper (3 pages). This is the reference copy. |
| [`arxiv/`](arxiv/) | Self-contained arXiv source: `main.tex`, `references.bib`, prebuilt `main.bbl`, `00README.XXX`, and `figures/fig1_sperling.png`. |
| [`paper.md`](paper.md) | A Markdown rendering for reading on GitHub. |
| [`figures/`](figures/) | PNG figure used by `paper.md`. |

## Building

The PDF builds from `arxiv/` with Tectonic (`tectonic main.tex`) or with
`pdflatex main.tex` run twice, which uses the included `main.bbl`.

`../md-build/build-md.sh docs/papers/sperling-deferred-kv` regenerates `paper.md`
(pandoc 3, Python 3), using the settings in `md-build.yaml`.

The PDF and PNG files are pinned by SHA-256 in `tools/check_repo_hygiene.py`.
After rebuilding or replacing any of them, update `CERTIFIED_PAPER_MEDIA_SHA256`
or CI fails.
