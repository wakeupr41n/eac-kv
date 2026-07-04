#!/bin/bash
# A3: GQA Utilization vs Performance Analysis
# <1 min, no GPU required
set -e
cd "$(dirname "$0")/.."
export RESULT_DIR="${RESULT_DIR:-results}"
echo "=== A3: Post-hoc Analysis ==="
python experiments/pre_eac/gqa_analysis.py
echo "Done: $RESULT_DIR/a3_analysis.json"
