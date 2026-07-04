#!/bin/bash
# A2: Production Model GQA Utilization Diagnosis
# Full: ~4 GPU-hours
set -e
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-/root/rivermind-data}"
export RESULT_DIR="${RESULT_DIR:-results}"
mkdir -p "$RESULT_DIR"
echo "=== A2: Production Model GQA Diagnosis ==="
python experiments/pre_eac/gqa_diagnosis.py --models gpt2 qwen17 smollm3 qwen8b "$@"
echo "Done: $RESULT_DIR/a2_gqa_diagnosis.json"
