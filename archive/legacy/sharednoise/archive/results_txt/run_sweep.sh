#!/bin/bash
# Run IPC bottleneck sweep across 4 GPUs in parallel.
# Each GPU runs a different bn_dim config, maximizing hardware utilization.
#
# Phase 1: bn sweep (7 values, 4 GPUs → 2 rounds)
# Phase 2: K sweep (4 values, 4 GPUs → 1 round)
#
# Usage: bash run_sweep.sh

source /etc/network_turbo
cd /root/late_reasoning
export PYTHONUNBUFFERED=1

OUT="/root/late_reasoning/results"
mkdir -p "$OUT"

PY="/root/miniconda3/bin/python -u"
SCRIPT="/root/late_reasoning/mplr/train_h100.py"

echo "============================================"
echo "IPC Bottleneck Sweep on 4x RTX PRO 6000"
echo "Started: $(date)"
echo "============================================"

# ---- Phase 1: Bottleneck dimension sweep ----
# Round 1: bn=8,16,32,64 on GPU 0,1,2,3
echo ""
echo "=== Phase 1 Round 1: bn ∈ {8,16,32,64}, K=5 ==="

$PY $SCRIPT --bn 8  --K 5 --gpu 0 > "$OUT/log_bn8.log"  2>&1 &
PID1=$!
$PY $SCRIPT --bn 16 --K 5 --gpu 1 > "$OUT/log_bn16.log" 2>&1 &
PID2=$!
$PY $SCRIPT --bn 32 --K 5 --gpu 2 > "$OUT/log_bn32.log" 2>&1 &
PID3=$!
$PY $SCRIPT --bn 64 --K 5 --gpu 3 > "$OUT/log_bn64.log" 2>&1 &
PID4=$!

echo "Launched: bn=8(PID $PID1) bn=16(PID $PID2) bn=32(PID $PID3) bn=64(PID $PID4)"
wait $PID1 $PID2 $PID3 $PID4
echo "Round 1 done at $(date)"

# Round 2: bn=128,256,5280(no_bn),K=1 on GPU 0,1,2,3
echo ""
echo "=== Phase 1 Round 2: bn ∈ {128,256,5280}, K=5 ==="

$PY $SCRIPT --bn 128 --K 5 --gpu 0 > "$OUT/log_bn128.log"  2>&1 &
PID1=$!
$PY $SCRIPT --bn 256 --K 5 --gpu 1 > "$OUT/log_bn256.log" 2>&1 &
PID2=$!
$PY $SCRIPT --bn 5280 --K 5 --gpu 2 > "$OUT/log_nobn.log" 2>&1 &
PID3=$!

echo "Launched: bn=128(PID $PID1) bn=256(PID $PID2) bn=5280/no_bn(PID $PID3)"
wait $PID1 $PID2 $PID3
echo "Round 2 done at $(date)"

# Collect Phase 1 results
echo ""
echo "=== Phase 1 Results ==="
for bn in 8 16 32 64 128 256 5280; do
    f="$OUT/result_bn${bn}_K5.json"
    if [ -f "$f" ]; then
        ppl=$(/root/miniconda3/bin/python -c "import json; d=json.load(open('$f')); print(f\"{d['val_ppl']:.2f}\")")
        echo "  bn=$bn: ppl=$ppl"
    fi
done

# Find best bn
best_bn="64"
best_ppl="999"
for bn in 8 16 32 64 128 256 5280; do
    f="$OUT/result_bn${bn}_K5.json"
    if [ -f "$f" ]; then
        ppl=$(/root/miniconda3/bin/python -c "import json; d=json.load(open('$f')); print(d['val_ppl'])")
        if [ "$(echo "$ppl < $best_ppl" | bc -l)" = "1" ]; then
            best_ppl="$ppl"
            best_bn="$bn"
        fi
    fi
done
echo "Best bn: $best_bn (ppl=$best_ppl)"

# ---- Phase 2: K sweep with best bn ----
echo ""
echo "=== Phase 2: K sweep with best_bn=$best_bn, K ∈ {1,3,5,7} ==="

$PY $SCRIPT --bn "$best_bn" --K 1 --gpu 0 > "$OUT/log_K1.log"  2>&1 &
PID1=$!
$PY $SCRIPT --bn "$best_bn" --K 3 --gpu 1 > "$OUT/log_K3.log" 2>&1 &
PID2=$!
$PY $SCRIPT --bn "$best_bn" --K 5 --gpu 2 > "$OUT/log_K5.log" 2>&1 &
PID3=$!
$PY $SCRIPT --bn "$best_bn" --K 7 --gpu 3 > "$OUT/log_K7.log" 2>&1 &
PID4=$!

echo "Launched: K=1(PID $PID1) K=3(PID $PID2) K=5(PID $PID3) K=7(PID $PID4)"
wait $PID1 $PID2 $PID3 $PID4
echo "Phase 2 done at $(date)"

# ---- Final results ----
echo ""
echo "============================================"
echo "FINAL RESULTS"
echo "============================================"
for f in "$OUT"/result_bn*_K*.json; do
    if [ -f "$f" ]; then
        /root/miniconda3/bin/python -c "
import json
d = json.load(open('$f'))
print(f\"  bn={d['bn_dim']:4d} K={d['K']}: ppl={d['val_ppl']:.2f} val_loss={d['val_loss']:.4f}\")
"
    fi
done

echo ""
echo "All done at $(date)"
