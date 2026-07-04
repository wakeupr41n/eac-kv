#!/bin/bash
export TRANSFORMERS_CACHE=/root/rivermind-data/hf_cache
export HF_HOME=/root/rivermind-data/hf_cache
source /etc/network_turbo >/dev/null 2>&1
cd /root/rivermind-data/late_reasoning

# Correct model names from registry: qwen8b, smollm3
TEXT_FILE=mistral_c4_40.txt

echo "=== Qwen3-8B (qwen8b) rank=32 ==="
python3 -m experiments.cross_method.bridge --model qwen8b --text-file $TEXT_FILE \
  --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 32 \
  --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/qwen8b_lr32.json

echo "=== Qwen3-8B rank=64 ==="
python3 -m experiments.cross_method.bridge --model qwen8b --text-file $TEXT_FILE \
  --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 64 \
  --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/qwen8b_lr64.json

echo "=== Qwen3-8B rank=128 ==="
python3 -m experiments.cross_method.bridge --model qwen8b --text-file $TEXT_FILE \
  --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 128 \
  --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/qwen8b_lr128.json

echo "=== SmolLM3-3B rank=32 ==="
python3 -m experiments.cross_method.bridge --model smollm3 --text-file $TEXT_FILE \
  --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 32 \
  --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/smollm3_lr32.json

echo "=== SmolLM3-3B rank=64 ==="
python3 -m experiments.cross_method.bridge --model smollm3 --text-file $TEXT_FILE \
  --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 64 \
  --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/smollm3_lr64.json

echo "=== SmolLM3-3B rank=128 ==="
python3 -m experiments.cross_method.bridge --model smollm3 --text-file $TEXT_FILE \
  --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 128 \
  --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/smollm3_lr128.json

echo "=== ALL DONE ==="
