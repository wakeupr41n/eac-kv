#!/bin/bash
# D2: GQA Utilization Determinates Ablation
# Quick: ~10 GPU-min | Full: ~20 GPU-hours
set -e
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-/root/rivermind-data}"
export RESULT_DIR="${RESULT_DIR:-results}"
mkdir -p "$RESULT_DIR"
echo "=== D2: Ablation Study ==="
python experiments/pre_eac/ablation.py "$@"
echo "Done: $RESULT_DIR/d2_ablation.json"
