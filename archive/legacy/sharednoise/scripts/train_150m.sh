#!/bin/bash
# Train 150M MPLR model on GSM8K + MATH.
# Usage: bash scripts/train_150m.sh

set -e

# --- Download data (first run only) ---
python -c "from mplr.data import download_gsm8k; download_gsm8k()" 2>/dev/null || echo "Data already exists, skipping download"

# --- Run training ---
python -m mplr.train

echo "Done. Checkpoints in ckpt/, logs in logs/"
