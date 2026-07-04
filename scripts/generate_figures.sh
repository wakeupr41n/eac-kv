#!/bin/bash
# Generate all paper figures
#   Fig 1 (method diagram): Python matplotlib + scienceplots
#   Figs 2-4 (results):     R ggplot2 + patchwork + ggthemr
set -e
cd "$(dirname "$0")/.."
export RESULT_DIR="${RESULT_DIR:-results}"

echo "=== Fig 1: Method diagram (Python) ==="
python experiments/analysis/figures.py

echo "=== Figs 2-4: Results (R ggplot2) ==="
Rscript experiments/figures.R

echo "=== Done ==="
ls -lh figures/fig*.pdf
