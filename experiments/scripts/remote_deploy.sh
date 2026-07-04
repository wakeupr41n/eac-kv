#!/bin/bash
# Remote deployment script for EAC project
# Usage: ssh -p <port> root@<host> 'bash -s' < remote_deploy.sh

set -e
echo "=== EAC Remote Deploy ==="

export HF_ENDPOINT=https://hf-mirror.com
source /etc/network_turbo 2>/dev/null || true

cd /root/rivermind-data/late_reasoning

# ============================================================
# Config
# ============================================================
CAL=16
HELD=16
SEQ=512
LR_RANK=64
TEXT_FILE="mistral_c4_40.txt"

mkdir -p logs results/sota_bridge

# ============================================================
# Step 1: SOTA Bridge v4 - CARE-style optimal LR (GPU required)
# Model: Mistral-7B (already cached)
# ============================================================
echo ">>> Step 1: SOTA Bridge v4 (Mistral-7B)"
for MODEL in mistral7b; do
    for LAYERS in "0,4,8,12,16,20,24,28"; do
        for LR_R in 32 64; do
            OUT="results/sota_bridge/mistral7b_lr${LR_R}.json"
            LOG="logs/mistral7b_sota_bridge_lr${LR_R}.log"
            echo "  Running: --lr-rank ${LR_R}"
            OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            CUDA_VISIBLE_DEVICES=0 \
            python3 -m experiments.cross_method.bridge \
                --model mistral7b \
                --text-file ${TEXT_FILE} \
                --max-examples ${CAL} \
                --heldout-examples ${HELD} \
                --max-length ${SEQ} \
                --lr-rank ${LR_R} \
                --layers ${LAYERS} \
                --output ${OUT} \
                2>&1 | tee ${LOG}
        done
    done
done

# ============================================================
# Step 2: SOTA Bridge v4 - additional model if cached
# ============================================================
echo ">>> Step 2: Check for Qwen2.5-14B and run SOTA bridge"
for MODEL in qwen25_14b qwen3_8b smollm3; do
    CACHE="/root/.cache/huggingface/hub"
    if ls ${CACHE} 2>/dev/null | grep -qi "${MODEL}"; then
        echo "  Found ${MODEL}, running SOTA bridge..."
        LAYERS="0,4,8,12,16,20,24,28,32,36,40,44"
        LR_R=64
        OUT="results/sota_bridge/${MODEL}_lr${LR_R}.json"
        LOG="logs/${MODEL}_sota_bridge_lr${LR_R}.log"
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        CUDA_VISIBLE_DEVICES=0 \
        python3 -m experiments.cross_method.bridge \
            --model ${MODEL} \
            --text-file c4_40.txt \
            --max-examples 8 \
            --heldout-examples 8 \
            --max-length 512 \
            --lr-rank ${LR_R} \
            --layers ${LAYERS} \
            --output ${OUT} \
            2>&1 | tee ${LOG}
    else
        echo "  ${MODEL} not cached, skipping"
    fi
done

# ============================================================
# Step 3: Run SOTA bridge v5 local analysis on GPU results
# ============================================================
echo ">>> Step 3: SOTA Bridge v5 analysis"
python3 -m experiments.cross_method.bridge \
    --scan-dir results/sota_bridge \
    --output results/sota_bridge/v5_analysis.json \
    2>&1 | tee logs/sota_bridge_v5.log

echo ""
echo "=== Deploy complete ==="
echo "Results in: results/sota_bridge/"
echo "Logs in: logs/"
