#!/bin/bash
# Run SOTA bridge v4 across models and ranks
TRANSFORMERS_CACHE=/root/rivermind-data/hf_cache
HF_HOME=/root/rivermind-data/hf_cache
cd /root/rivermind-data/late_reasoning

# Mistral with various ranks
python3 -m experiments.cross_method.bridge --model mistral7b --text-file mistral_c4_40.txt --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 32 --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/mistral7b_lr32.json
python3 -m experiments.cross_method.bridge --model mistral7b --text-file mistral_c4_40.txt --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 128 --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/mistral7b_lr128.json
python3 -m experiments.cross_method.bridge --model mistral7b --text-file mistral_c4_40.txt --max-examples 16 --heldout-examples 16 --max-length 512 --lr-rank 256 --layers 0,4,8,12,16,20,24,28 --output results/sota_bridge/mistral7b_lr256.json
