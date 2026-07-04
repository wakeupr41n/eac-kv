#!/bin/bash
# D1: Training Dynamics — GQA vs MHA from Scratch
# Quick: ~15 GPU-min | Full: ~15 GPU-hours
set -e
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-/root/rivermind-data}"
export RESULT_DIR="${RESULT_DIR:-results}"
mkdir -p "$RESULT_DIR"
echo "=== D1: Training Dynamics ==="
python experiments/pre_eac/training_dynamics.py "$@"
echo "Done: $RESULT_DIR/d1_training_dynamics.json"
