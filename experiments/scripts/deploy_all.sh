#!/bin/bash
# EAC AAAI Oral 2027 — Consolidated experiment deploy
# Usage: ssh -p <port> root@<host> 'bash -s' < experiments/deploy_all.sh
set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com
export TRANSFORMERS_CACHE=/root/rivermind-data/hf_cache
export HF_HOME=/root/rivermind-data/hf_cache
source /etc/network_turbo >/dev/null 2>&1
cd /root/rivermind-data/late_reasoning

echo "=== [1/2] LongBench Extension ==="
CAL=12; HELD=12; SEQ=2048; BUDGET="25,50,75"
mkdir -p results/longbench_capacity_aligned logs

for MODEL in qwen17 smollm3; do
  for TASK in triviaqa samsum; do
    LOG="logs/lb_${MODEL}_${TASK}.log"
    echo "  >> SCAN ${MODEL}/${TASK}" | tee -a "${LOG}"
    CUDA_VISIBLE_DEVICES=0 python3 -m experiments.capacity.scan_longbench \
      --model "${MODEL}" --task "${TASK}" --max-examples "${CAL}" \
      --max-length "${SEQ}" --output-dir results/longbench_capacity_aligned \
      2>&1 | tee -a "${LOG}"
    echo "  >> POLICY ${MODEL}/${TASK}" | tee -a "${LOG}"
    CUDA_VISIBLE_DEVICES=0 python3 -m experiments.capacity.eval_longbench \
      --model "${MODEL}" --task "${TASK}" --max-examples "${HELD}" \
      --max-length "${SEQ}" --budget "${BUDGET}" \
      --output-dir results/longbench_capacity_aligned 2>&1 | tee -a "${LOG}"
  done
done
echo "  LongBench DONE"

echo "=== [2/2] KVSculpt Comparison ==="
CAL=16; HELD=16; SEQ=512; TEXT="mistral_c4_40.txt"
mkdir -p results/kvsculpt_compare
for MODEL in qwen8b qwen17 smollm3; do
  LOG="logs/kvsculpt_${MODEL}.log"
  echo "  >> ${MODEL}" | tee "${LOG}"
  CUDA_VISIBLE_DEVICES=0 python3 -m experiments.cross_method.bridge \
    --model "${MODEL}" --text-file "${TEXT}" --max-examples "${CAL}" \
    --heldout-examples "${HELD}" --max-length "${SEQ}" --lr-rank 32 \
    --layers 0,4,8,12,16,20,24,28 --output results/kvsculpt_compare/${MODEL}_lr32.json \
    2>&1 | tee -a "${LOG}"
done
echo "  KVSculpt DONE"

echo "=== ALL EXPERIMENTS COMPLETE ==="
