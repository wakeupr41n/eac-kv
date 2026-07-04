#!/bin/bash
# KVSculpt-style pilot compression difficulty diagnostic comparison
# EAC vs. KVSculpt-like perturbation on same models/settings
# AAAI Oral 2027 review: missing direct comparison with closest SOTA
set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com
export TRANSFORMERS_CACHE=/root/rivermind-data/hf_cache
export HF_HOME=/root/rivermind-data/hf_cache
source /etc/network_turbo >/dev/null 2>&1
cd /root/rivermind-data/late_reasoning

CAL=16
HELD=16
SEQ=512
TEXT_FILE="mistral_c4_40.txt"

mkdir -p logs results/kvsculpt_compare

for MODEL in qwen8b qwen17 smollm3; do
  LOG="logs/kvsculpt_${MODEL}.log"
  
  echo "=== [KVSculpt Pilot] ${MODEL} ===" | tee "${LOG}"
  
  CUDA_VISIBLE_DEVICES=0 \
  python3 -m experiments.cross_method.bridge \
    --model "${MODEL}" \
    --text-file "${TEXT_FILE}" \
    --max-examples "${CAL}" \
    --heldout-examples "${HELD}" \
    --max-length "${SEQ}" \
    --lr-rank 32 \
    --layers 0,4,8,12,16,20,24,28 \
    --output results/kvsculpt_compare/${MODEL}_lr32.json \
    2>&1 | tee -a "${LOG}"

  # Pure perturbation noise diagnostic (KVSculpt-style)
  echo "=== [SN-only] ${MODEL} ===" | tee -a "${LOG}"
  CUDA_VISIBLE_DEVICES=0 \
  python3 -m eac.measure \
    --model "${MODEL}" \
    --text-file "${TEXT_FILE}" \
    --max-examples "${CAL}" \
    --max-length "${SEQ}" \
    --layers all \
    --output results/kvsculpt_compare/${MODEL}_sn.json \
    2>&1 | tee -a "${LOG}"
done

echo "=== ALL KVSculpt comparisons DONE ==="
