#!/bin/bash
# Run this when server is back up
# Moves results to /data (200+GB disk) and runs all experiments

SERVER="root@sh01-ssh.gpuhome.cc"
PORT="30450"

echo "=== Checking server ==="
ssh -o ConnectTimeout=10 -p $PORT $SERVER "echo ALIVE && nvidia-smi | head -8 && df -h /data"

echo ""
echo "=== Moving results to /data (200+GB data disk) ==="
ssh -p $PORT $SERVER "mkdir -p /data/results/multiparticle && cp -r /root/results/multiparticle/* /data/results/multiparticle/ 2>/dev/null; echo done"

echo ""
echo "=== Uploading latest scripts ==="
scp -P $PORT synthetic_collapse.py sn_particle_diagnosis.py train_gpt2_mp_v2.py $SERVER:/root/mplr/experiments/multiparticle/

echo ""
echo "=== Running GPT-2 training (saves to /data) ==="
ssh -p $PORT $SERVER "nohup python3 /root/mplr/experiments/multiparticle/train_gpt2_mp_v2.py > /data/results/multiparticle/gpt2_run.log 2>&1 & echo PID=\$!"

echo ""
echo "=== Running synthetic experiments ==="
ssh -p $PORT $SERVER "nohup python3 /root/mplr/experiments/multiparticle/synthetic_collapse.py > /data/results/multiparticle/synthetic_run.log 2>&1 & echo PID=\$!"

echo ""
echo "Done! Check progress:"
echo "  ssh -p $PORT $SERVER 'tail -f /data/results/multiparticle/gpt2_run.log'"
