#!/bin/bash
# MATH IPC Bottleneck Sweep — 4 GPU parallel
source /etc/network_turbo
export PYTHONUNBUFFERED=1
cd /root/late_reasoning
OUT="/root/late_reasoning/results_math"
mkdir -p "$OUT" /root/late_reasoning/ckpt_math
PY="/root/miniconda3/bin/python -u"
S="/root/late_reasoning/mplr/train_math.py"

echo "=== MATH SWEEP $(date) ==="
echo "=== R1: bn=8,16,32,64 K=5 ==="
$PY $S --bn 8  --K 5 --gpu 0 > "$OUT/log_bn8.log"  2>&1 &
P1=$!
$PY $S --bn 16 --K 5 --gpu 1 > "$OUT/log_bn16.log" 2>&1 &
P2=$!
$PY $S --bn 32 --K 5 --gpu 2 > "$OUT/log_bn32.log" 2>&1 &
P3=$!
$PY $S --bn 64 --K 5 --gpu 3 > "$OUT/log_bn64.log" 2>&1 &
P4=$!
echo "PIDs: $P1(bn=8) $P2(bn=16) $P3(bn=32) $P4(bn=64)"
wait $P1 $P2 $P3 $P4
echo "R1 done $(date)"

sleep 5
echo "=== R2: bn=128,256,5280 K=5 ==="
$PY $S --bn 128  --K 5 --gpu 0 > "$OUT/log_bn128.log"  2>&1 &
P1=$!
$PY $S --bn 256  --K 5 --gpu 1 > "$OUT/log_bn256.log" 2>&1 &
P2=$!
$PY $S --bn 5280 --K 5 --gpu 2 > "$OUT/log_nobn.log" 2>&1 &
P3=$!
echo "PIDs: $P1(bn=128) $P2(bn=256) $P3(bn=5280)"
wait $P1 $P2 $P3
echo "R2 done $(date)"

BEST=64; BPPL=999
for bn in 8 16 32 64 128 256 5280; do
    f="$OUT/result_bn${bn}_K5.json"
    if [ -f "$f" ]; then
        ppl=$(/root/miniconda3/bin/python -c "import json;print(json.load(open('$f'))['val_ppl'])")
        echo "  bn=$bn: ppl=$ppl"
        if [ "$(echo "$ppl < $BPPL" | bc -l)" = "1" ]; then
            BPPL=$ppl; BEST=$bn
        fi
    fi
done
echo "Best bn=$BEST (ppl=$BPPL)"

echo "=== K sweep best_bn=$BEST ==="
$PY $S --bn $BEST --K 1 --gpu 0 > "$OUT/log_K1.log" 2>&1 &
P1=$!
$PY $S --bn $BEST --K 3 --gpu 1 > "$OUT/log_K3.log" 2>&1 &
P2=$!
$PY $S --bn $BEST --K 5 --gpu 2 > "$OUT/log_K5.log" 2>&1 &
P3=$!
$PY $S --bn $BEST --K 7 --gpu 3 > "$OUT/log_K7.log" 2>&1 &
P4=$!
echo "PIDs: $P1(K=1) $P2(K=3) $P3(K=5) $P4(K=7)"
wait $P1 $P2 $P3 $P4
echo "=== ALL DONE $(date) ==="

for f in "$OUT"/result_bn*_K*.json; do
    [ -f "$f" ] && /root/miniconda3/bin/python -c "
import json;d=json.load(open('$f'))
print(f\"  bn={d['bn_dim']:4d} K={d['K']}: ppl={d['val_ppl']:.2f} val_loss={d['val_loss']:.4f}\")"
done
