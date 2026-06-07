#!/usr/bin/env python3
"""
Multi-Particle Collapse Experiment Suite
=========================================
Runs ALL experiments for the ICLR 2027 paper.

Sequence:
  1. Synthetic collapse experiments (A1-A6)
  2. GPT-2 multi-particle training (CT/NoCT/BN)
  3. SharedNoise particle diagnosis
  4. GSM8K reasoning evaluation
  5. Generate figures and summary
"""
import subprocess
import json
import os
import sys
import time
from datetime import datetime

OUTPUT_DIR = "/root/results/multiparticle"
EXPERIMENT_DIR = "/root/mplr/experiments"

def run_script(name, script_path, timeout_hours=12):
    """Run a Python script and capture output."""
    print(f"\n{'='*70}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Running: {name}")
    print(f"  Script: {script_path}")
    print(f"{'='*70}")

    t_start = time.time()
    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=True, text=True,
        timeout=timeout_hours * 3600,
        cwd=EXPERIMENT_DIR
    )
    elapsed = time.time() - t_start

    print(result.stdout)
    if result.stderr:
        print(f"STDERR:\n{result.stderr}")

    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {name} completed in {elapsed/3600:.1f}h")
    return result.returncode == 0


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log = {
        "started": datetime.now().isoformat(),
        "phases": {}
    }

    # ============================================================
    # Phase 1: Synthetic Collapse Experiments (CPU ~30min)
    # ============================================================
    synthetic_script = os.path.join(EXPERIMENT_DIR, "multiparticle", "synthetic_collapse.py")
    if os.path.exists(synthetic_script):
        ok = run_script("Phase 1: Synthetic Collapse", synthetic_script, timeout_hours=2)
        log["phases"]["synthetic"] = {"ok": ok, "completed": datetime.now().isoformat()}
    else:
        print(f"WARNING: synthetic_collapse.py not found at {synthetic_script}")
        log["phases"]["synthetic"] = {"ok": False, "error": "script not found"}

    # ============================================================
    # Phase 2: GPT-2 Multi-Particle Training (GPU ~2-3 days)
    # ============================================================
    gpt2_script = os.path.join(EXPERIMENT_DIR, "multiparticle", "gpt2_multiparticle.py")
    if os.path.exists(gpt2_script):
        ok = run_script("Phase 2: GPT-2 Multi-Particle", gpt2_script, timeout_hours=72)
        log["phases"]["gpt2_training"] = {"ok": ok, "completed": datetime.now().isoformat()}
    else:
        print(f"WARNING: gpt2_multiparticle.py not found at {gpt2_script}")

    # ============================================================
    # Phase 3: SharedNoise Diagnosis (GPU ~2h)
    # ============================================================
    sn_script = os.path.join(EXPERIMENT_DIR, "multiparticle", "sn_particle_diagnosis.py")
    if os.path.exists(sn_script):
        ok = run_script("Phase 3: SN Diagnosis", sn_script, timeout_hours=4)
        log["phases"]["sn_diagnosis"] = {"ok": ok, "completed": datetime.now().isoformat()}
    else:
        print(f"WARNING: sn_particle_diagnosis.py not found at {sn_script}")

    # ============================================================
    # Phase 4: GSM8K Evaluation (GPU ~1h)
    # ============================================================
    gsm8k_script = os.path.join(EXPERIMENT_DIR, "gsm8k", "eval_gsm8k.py")
    if os.path.exists(gsm8k_script):
        ok = run_script("Phase 4: GSM8K Evaluation", gsm8k_script, timeout_hours=4)
        log["phases"]["gsm8k"] = {"ok": ok, "completed": datetime.now().isoformat()}
    else:
        print(f"WARNING: eval_gsm8k.py not found at {gsm8k_script}")

    # ============================================================
    # Summary
    # ============================================================
    log["completed"] = datetime.now().isoformat()

    # Gather all results
    summary = {}
    for fname in os.listdir(OUTPUT_DIR):
        if fname.endswith(".json"):
            fpath = os.path.join(OUTPUT_DIR, fname)
            try:
                with open(fpath) as f:
                    data = json.load(f)
                # Extract key metrics
                if isinstance(data, list):
                    summary[fname] = f"{len(data)} results"
                elif isinstance(data, dict):
                    summary[fname] = list(data.keys())[:5]
            except:
                summary[fname] = "parse error"

    log["result_files"] = summary

    log_path = os.path.join(OUTPUT_DIR, "experiment_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    print(f"\n{'='*70}")
    print("EXPERIMENT SUITE COMPLETE")
    print(f"Log saved to {log_path}")
    print(f"{'='*70}")
    for phase, info in log["phases"].items():
        status = "✅" if info.get("ok") else "❌"
        print(f"  {status} {phase}")


if __name__ == "__main__":
    main()
