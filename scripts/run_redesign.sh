#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---quick}"
RESULT_DIR="${RESULT_DIR:-./results/redesign}"
PYTHON_BIN="${PYTHON:-python}"
mkdir -p "$RESULT_DIR"

if [[ "$MODE" != "--quick" && "$MODE" != "--full" ]]; then
  echo "Usage: bash scripts/run_redesign.sh [--quick|--full]" >&2
  exit 2
fi

QUICK_FLAG=""
if [[ "$MODE" == "--quick" ]]; then
  QUICK_FLAG="--quick"
fi

echo "Running redesigned SharedNoise experiments ($MODE)"
echo "RESULT_DIR=$RESULT_DIR"
echo "PYTHON=$PYTHON_BIN"

RESULT_DIR="$RESULT_DIR" "$PYTHON_BIN" experiments/pre_eac/metric_sanity.py $QUICK_FLAG --output "$RESULT_DIR/e0_metric_sanity.json"
RESULT_DIR="$RESULT_DIR" "$PYTHON_BIN" experiments/pre_eac/controlled.py $QUICK_FLAG --output "$RESULT_DIR/e1_controlled_validation.json"
RESULT_DIR="$RESULT_DIR" "$PYTHON_BIN" experiments/pre_eac/matched_causal.py $QUICK_FLAG --output "$RESULT_DIR/e2_matched_causal.json"
RESULT_DIR="$RESULT_DIR" "$PYTHON_BIN" experiments/pre_eac/production.py $QUICK_FLAG --output "$RESULT_DIR/e3_production_diagnosis.json"
RESULT_DIR="$RESULT_DIR" "$PYTHON_BIN" experiments/pre_eac/architecture.py $QUICK_FLAG --input "$RESULT_DIR/e3_production_diagnosis.json" --output "$RESULT_DIR/e4_architecture_decision.json"
RESULT_DIR="$RESULT_DIR" "$PYTHON_BIN" experiments/pre_eac/related_methods.py --output "$RESULT_DIR/e5_related_methods.json"
RESULT_DIR="$RESULT_DIR" "$PYTHON_BIN" experiments/pre_eac/robustness.py --result-dir "$RESULT_DIR" --output "$RESULT_DIR/e6_robustness_stats.json"

echo "Redesign run complete. Summary: $RESULT_DIR/e6_robustness_stats.json"
