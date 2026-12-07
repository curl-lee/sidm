#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
cd "$base/reports/unified"
export BIBINPUTS=".:${BIBINPUTS:-}"
for tool in xelatex bibtex; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
xelatex -interaction=nonstopmode -halt-on-error -output-directory="$work" main.tex > "$work/pass1"
(cd "$work" && BIBINPUTS="$base/reports/unified:" bibtex main > bibtex.stdout)
xelatex -interaction=nonstopmode -halt-on-error -output-directory="$work" main.tex > "$work/pass2"
xelatex -interaction=nonstopmode -halt-on-error -output-directory="$work" main.tex > "$work/pass3"
if grep -E 'undefined references|Citation .* undefined|Reference .* undefined|Missing character:' "$work/main.log"; then exit 1; fi
if grep -E 'Overfull .hbox|Overfull .vbox' "$work/main.log"; then echo "Inspect layout warnings above." >&2; fi
cp "$work/main.pdf" "$base/reports/SIDM_unified_research.pdf"
