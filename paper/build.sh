#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
texdir=$PWD
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
# Pin the PDF clock so rebuilding with the same TeX installation is reproducible.
export SOURCE_DATE_EPOCH=1796256000 FORCE_SOURCE_DATE=1
export TEXINPUTS="$texdir:"
export BIBINPUTS="$texdir:"
cd "$stage"
pdflatex -halt-on-error -interaction=batchmode "$texdir/main.tex"
bibtex main
pdflatex -halt-on-error -interaction=batchmode "$texdir/main.tex"
pdflatex -halt-on-error -interaction=batchmode "$texdir/main.tex"
if grep -E 'Warning|Overfull|Underfull' main.log; then exit 1; fi
cp main.pdf "$texdir/main.pdf"
