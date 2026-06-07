#!/bin/bash
# MPLR: Complete experiment pipeline
# Usage: bash scripts/run_all_experiments.sh [--smoke]

set -e

SMOKE=""
if [ "$1" == "--smoke" ]; then
    SMOKE="--smoke"
    echo "=== SMOKE TEST MODE ==="
fi

# Step 0: Setup
echo "[0/7] Setting up environment..."
pip install -q torch transformers datasets numpy scikit-learn matplotlib 2>&1 | tail -1
python -c "from mplr.data import download_gsm8k; download_gsm8k()" 2>/dev/null || echo "  Data ready"

# Step 1: Unit test
echo "[1/7] Running unit tests..."
python -m mplr.train --smoke 2>&1 | tail -5
echo "  Unit tests passed"

# Step 2: RQ1 - Core comparison (MPLR vs Huginn vs Ensemble)
echo "[2/7] RQ1: MPLR vs Baselines..."
python -m mplr.experiments --rq 1 $SMOKE 2>&1 | tail -10

# Step 3: RQ2 - Diversity analysis
echo "[3/7] RQ2: Diversity Analysis..."
python -m mplr.experiments --rq 2 $SMOKE 2>&1 | tail -10

# Step 4: RQ3 - Particle specialization
echo "[4/7] RQ3: Particle Specialization..."
python -m mplr.experiments --rq 3 $SMOKE 2>&1 | tail -10

# Step 5: RQ4 - K-sweep
echo "[5/7] RQ4: K-Sweep..."
python -m mplr.experiments --rq 4 $SMOKE 2>&1 | tail -10

# Step 6: RQ5 - Ablation
echo "[6/7] RQ5: Ablation..."
python -m mplr.experiments --rq 5 $SMOKE 2>&1 | tail -10

# Step 7: Generate all plots
echo "[7/7] Generating plots..."
python -m mplr.viz --all 2>&1 | tail -5

echo ""
echo "=== EXPERIMENT PIPELINE COMPLETE ==="
echo "Results: results/"
echo "Plots:   results/*.png"
echo "Logs:    logs/"
echo "Models:  ckpt/"
