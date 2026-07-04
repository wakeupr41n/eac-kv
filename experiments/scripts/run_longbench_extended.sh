#!/bin/bash
# LongBench extension: +2 tasks (TriviaQA, SAMSum) on +2 models (Qwen3-1.7B, SmolLM3-3B)
# EAC rank_convert, 12 cal / 12 held, 2048 tokens
# AAAI Oral 2027 review: currently only 4 tasks on Qwen3-8B
set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com
export TRANSFORMERS_CACHE=/root/rivermind-data/hf_cache
export HF_HOME=/root/rivermind-data/hf_cache
source /etc/network_turbo >/dev/null 2>&1
cd /root/rivermind-data/late_reasoning

CAL=12
HELD=12
SEQ=2048
BUDGET="25,50,75"

mkdir -p logs results/redesign_gpu/longbench_capacity_aligned

for MODEL in qwen17 smollm3; do
  for TASK in triviaqa samsum; do
    LOG="logs/longbench_${MODEL}_${TASK}_scan.log"
    echo "=== [SCAN] ${MODEL} / ${TASK} ===" | tee -a "${LOG}"
    CUDA_VISIBLE_DEVICES=0 \
    python3 -m experiments.capacity.scan_longbench \
      --model "${MODEL}" \
      --task "${TASK}" \
      --max-examples "${CAL}" \
      --max-length "${SEQ}" \
      --output-dir results/redesign_gpu/longbench_capacity_aligned \
      2>&1 | tee -a "${LOG}"

    echo "=== [POLICY] ${MODEL} / ${TASK} ===" | tee -a "${LOG}"
    CUDA_VISIBLE_DEVICES=0 \
    python3 -m experiments.capacity.eval_longbench \
      --model "${MODEL}" \
      --task "${TASK}" \
      --max-examples "${HELD}" \
      --max-length "${SEQ}" \
      --budget "${BUDGET}" \
      --output-dir results/redesign_gpu/longbench_capacity_aligned \
      2>&1 | tee -a "${LOG}"
  done
done

echo "=== ALL LONG BENCH EXTS DONE ==="
