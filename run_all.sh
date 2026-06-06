#!/bin/bash
# SharedNoise: Reproduce All Paper Experiments
# =============================================
# This script reproduces all experiments from the SharedNoise paper.
# Expected total runtime: ~42 GPU-hours on an RTX 4090.
#
# Quick mode (--quick flag) runs smaller versions for verification (~1 GPU-hour).
#
# Prerequisites:
#   1. pip install -r requirements.txt
#   2. Set DATA_DIR to WikiText-2 tokenized .npy path
#   3. Set RESULT_DIR for output (default: ./results)
#
# Usage:
#   bash run_all.sh          # Full reproduction
#   bash run_all.sh --quick  # Quick verification

set -e

QUICK=""
if [ "${1}" = "--quick" ]; then
    QUICK="--quick"
    echo "=== QUICK VERIFICATION MODE ==="
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export DATA_DIR="${DATA_DIR:-./data}"
export RESULT_DIR="${RESULT_DIR:-$SCRIPT_DIR/results}"
mkdir -p "$RESULT_DIR"

echo "Data dir: $DATA_DIR"
echo "Result dir: $RESULT_DIR"

# ── Experiment A1: Cross-Architecture Validation ───────────
echo ""
echo "=== A1: Cross-Architecture SharedNoise Validation ==="
python experiments/a1_arch_sweep.py $QUICK
echo "A1 complete. Results: $RESULT_DIR/a1_arch_sweep.json"

# ── Experiment A2: Production Model GQA Diagnosis ──────────
echo ""
echo "=== A2: Production Model GQA Utilization Diagnosis ==="
# Test GPT-2 (MHA baseline) + Qwen3-1.7B + SmolLM3-3B + Qwen3-8B
python experiments/a2_gqa_diagnosis.py --models gpt2 qwen05 qwen17 smollm3 qwen8b
echo "A2 complete. Results: $RESULT_DIR/a2_gqa_diagnosis.json"

# ── Experiment A3: Post-hoc Analysis ──────────────────────
echo ""
echo "=== A3: GQA Utilization vs Performance Analysis ==="
python experiments/a3_analysis.py
echo "A3 complete. Results: $RESULT_DIR/a3_analysis.json"

# ── Experiment D1: Training Dynamics ──────────────────────
echo ""
echo "=== D1: GQA Coupling Emergence During Training ==="
python experiments/d1_training_dynamics.py $QUICK
echo "D1 complete. Results: $RESULT_DIR/d1_training_dynamics.json"

# ── Experiment D2: Ablation Study ─────────────────────────
echo ""
echo "=== D2: GQA Utilization Determinants Ablation ==="
python experiments/d2_ablation.py $QUICK
echo "D2 complete. Results: $RESULT_DIR/d2_ablation.json"

echo ""
echo "=== ALL EXPERIMENTS COMPLETE ==="
echo "Results saved to: $RESULT_DIR"
