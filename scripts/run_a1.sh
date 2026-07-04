#!/bin/bash
# A1: Cross-Architecture SharedNoise Validation
# Quick: ~2 GPU-min | Full: ~3 GPU-hours
set -e
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-/root/rivermind-data}"
export RESULT_DIR="${RESULT_DIR:-results}"
mkdir -p "$RESULT_DIR"
echo "=== A1: Cross-Architecture Validation ==="
python experiments/pre_eac/arch_sweep.py "$@"
echo "Done: $RESULT_DIR/a1_arch_sweep.json"
