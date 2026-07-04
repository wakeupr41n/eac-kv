#!/bin/bash
# Build the EAC paper draft.
# Usage: bash build.sh [arxiv]
#   (no args) = submission mode (anonymous)
#   arxiv     = arxiv release (strip [submission], self-contained in _arxiv/)
set -euo pipefail

TARGET="${1:-submission}"

PAPER_DIR="$(cd "$(dirname "$0")" && pwd)"
PAPER_TEX="$PAPER_DIR/paper.tex"
PAPER_NAME="$(basename "$PAPER_TEX" .tex)"

# -----------------------------------------------------------
# Arxiv: create self-contained directory with stripped preamble
# -----------------------------------------------------------
if [ "$TARGET" = "arxiv" ]; then
    RELEASE_DIR="$PAPER_DIR/_arxiv"
    rm -rf "$RELEASE_DIR"
    mkdir -p "$RELEASE_DIR/figures"

    echo "=== Preparing arxiv release in $RELEASE_DIR ==="

    # Copy static assets
    cp "$PAPER_DIR"/aaai2026.bst "$RELEASE_DIR/"
    cp "$PAPER_DIR"/aaai2026.sty "$RELEASE_DIR/"
    cp "$PAPER_DIR"/paper.bib "$RELEASE_DIR/"

    # Copy ONLY the 7 paper figures (not legacy figures)
    for fig in fig_policy_gains fig_eac_heatmap fig3_calibration fig_calib_bars fig_ablation fig_bridge_scatter fig_bridge_bars; do
        if [ -f "$PAPER_DIR/figures/${fig}.pdf" ]; then
            cp "$PAPER_DIR/figures/${fig}.pdf" "$RELEASE_DIR/figures/"
        fi
    done

    # Strip [submission] and renchspacing
    sed -e "s/\\usepackage\\[submission\\]{aaai2026}/\\usepackage{aaai2026}/"         -e "s/\\frenchspacing//"         "$PAPER_TEX" > "$RELEASE_DIR/paper.tex"

    cd "$RELEASE_DIR"
    PAPER_TEX="$RELEASE_DIR/paper.tex"
else
    echo "=== Building submission draft (anonymous) ==="
    cd "$PAPER_DIR"
fi

echo "  pdflatex (1/3)..."
pdflatex -interaction=nonstopmode "$PAPER_TEX" > /dev/null

echo "  bibtex..."
bibtex "$PAPER_NAME" > /dev/null 2>&1 || true

echo "  pdflatex (2/3)..."
pdflatex -interaction=nonstopmode "$PAPER_TEX" > /dev/null

echo "  pdflatex (3/3)..."
pdflatex -interaction=nonstopmode "$PAPER_TEX" > /dev/null

echo ""
echo "=== Done: $PAPER_NAME.pdf ==="
ls -lh "$(dirname "$PAPER_TEX")/$PAPER_NAME.pdf"

if [ "$TARGET" = "arxiv" ]; then
    echo ""
    echo "Arxiv release ready in: $RELEASE_DIR"
    echo "  tar -czf paper_arxiv.tar.gz -C "$PAPER_DIR" _arxiv/"
fi
