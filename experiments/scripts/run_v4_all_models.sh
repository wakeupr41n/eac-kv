#!/bin/bash
export TRANSFORMERS_CACHE=/root/rivermind-data/hf_cache
export HF_HOME=/root/rivermind-data/hf_cache
source /etc/network_turbo >/dev/null 2>&1
cd /root/rivermind-data/late_reasoning

# Check if Qwen3-8B and SmolLM3-3B C4 text files exist, if not create them
# We can share the same C4 text file
TEXT_FILE=mistral_c4_40.txt
RANKS="32 64 128"

# Qwen3-8B needs model name qwen3_8b
echo "=== Starting Qwen3-8B ==="
for rank in $RANKS; do
    echo "Run Qwen3-8B rank=$rank"
    python3 -m experiments.cross_method.bridge \
        --model qwen3_8b \
        --text-file $TEXT_FILE \
        --max-examples 16 \
        --heldout-examples 16 \
        --max-length 512 \
        --lr-rank $rank \
        --layers 0,4,8,12,16,20,24,28 \
        --output results/sota_bridge/qwen3_8b_lr${rank}.json
done

echo "=== Starting SmolLM3-3B ==="
for rank in $RANKS; do
    echo "Run SmolLM3-3B rank=$rank"
    python3 -m experiments.cross_method.bridge \
        --model smollm3_3b \
        --text-file $TEXT_FILE \
        --max-examples 16 \
        --heldout-examples 16 \
        --max-length 512 \
        --lr-rank $rank \
        --layers 0,4,8,12,16,20,24,28 \
        --output results/sota_bridge/smollm3_3b_lr${rank}.json
done

echo "=== ALL DONE ==="
