#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
for file in phase2/SIDM_collisional_evolution phase3/SIDM_long_term_evolution supplementary/SIDM_supplementary_notes; do
    stem=$(basename "$file")
    cd "$base/reports/$(dirname "$file")"
    for pass in 1 2; do
        xelatex -interaction=nonstopmode -halt-on-error -output-directory="$work" "$stem.tex" > "$work/pass" || { tail -40 "$work/pass"; exit 1; }
    done
    if grep -E 'undefined references|Citation .* undefined|Reference .* undefined|Missing character:|Overfull .[hv]box' "$work/$stem.log"; then
        exit 1
    fi
done
for file in phase2/SIDM_collisional_evolution phase3/SIDM_long_term_evolution supplementary/SIDM_supplementary_notes; do
    cp "$work/$(basename "$file").pdf" "$base/reports/$file.pdf"
done
