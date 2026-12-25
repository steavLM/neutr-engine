#!/usr/bin/env sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Regenerate <paper>/paper.md and <paper>/figures/*.png from <paper>/arxiv/.
# Usage: build-md.sh docs/papers/<paper>. Settings come from <paper>/md-build.yaml.
# Needs pandoc 3.x, python3 and pdftocairo (poppler).
set -eu
[ "$#" -eq 1 ] || { echo "usage: $0 docs/papers/<paper>" >&2; exit 2; }
tools=$(cd -- "$(dirname "$0")" && pwd)
paper=$(cd -- "$1" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 -I "$tools/prep.py" "$paper/arxiv/main.tex" "$tmp/prep.tex"
cd -- "$paper/arxiv"
pandoc "$tmp/prep.tex" -f latex -t gfm --wrap=none --citeproc --bibliography references.bib \
  --metadata-file "$paper/md-build.yaml" --lua-filter "$tools/paper.lua" -o "$paper/paper.md"
if [ -d figures ]; then
  mkdir -p "$paper/figures"
  for f in figures/*.pdf; do
    [ -f "$f" ] || continue
    pdftocairo -png -r 170 -singlefile "$f" "$paper/figures/$(basename "$f" .pdf)"
  done
fi
