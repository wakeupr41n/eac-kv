#!/usr/bin/env python3
"""Generate GPU/CPU job manifests for the EAC AAAI replan track."""
from __future__ import annotations

import argparse
import json
import os


PROFILES = {
    "single_4090": {
        "min_vram_gb": 24,
        "recommended_gpus": "1x RTX 4090/5090 24GB",
        "scope": "CPU gates, EAC scans, policy smoke tests, and small production models",
    },
    "a100_80gb": {
        "min_vram_gb": 80,
        "recommended_gpus": "1-4x A100/H100 80GB",
        "scope": "Full EAC scans/policies through 8B with careful batching",
    },
    "oral_competition": {
        "min_vram_gb": 80,
        "recommended_gpus": "8x A100/H100 80GB",
        "scope": "Full EAC evidence package plus controlled matched-model validation",
    },
}


def _job(job_id: str, command: str, *, needs_gpu: bool, outputs: list[str], purpose: str) -> dict:
    return {
        "id": job_id,
        "purpose": purpose,
        "needs_gpu": needs_gpu,
        "command": command,
        "outputs": outputs,
    }


def build_manifest(*, profile: str, result_dir: str) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose one of {sorted(PROFILES)}")
    rd = result_dir.rstrip("/")
    jobs = [
        _job(
            "cpu_preflight",
            "python scripts/preflight_gpu.py --json-out {rd}/preflight_cpu.json".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/preflight_cpu.json"],
            purpose="Check Python packages, disk space, and repo state before spending GPU time.",
        ),
        _job(
            "e0_metric_sanity",
            "RESULT_DIR={rd} python experiments/e0_metric_sanity.py --output {rd}/e0_metric_sanity.json".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/e0_metric_sanity.json"],
            purpose="Validate energy-matched SN-sym null controls retained as a baseline, not the main claim.",
        ),
        _job(
            "kv_capacity_sanity",
            "RESULT_DIR={rd} python experiments/kv_capacity_sanity.py --output {rd}/kv_capacity_sanity.json".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/kv_capacity_sanity.json"],
            purpose="CPU-only EAC protocol sanity on synthetic capacity truth and misaligned SN control.",
        ),
        _job(
            "kv_capacity_scan_head_share",
            "RESULT_DIR={rd} python experiments/kv_capacity_scan_hf.py --model qwen05 --edit-family head-share --budgets 1.0,0.75,0.5,0.25 --layers all --output {rd}/kv_capacity_scan_hf.json".format(rd=rd),
            needs_gpu=True,
            outputs=[f"{rd}/kv_capacity_scan_hf.json"],
            purpose="Primary EAC scan: local layer/budget degradation curves for a real KV sharing edit endpoint.",
        ),
        _job(
            "kv_capacity_policy",
            "RESULT_DIR={rd} python experiments/kv_capacity_policy.py --scan-json {rd}/kv_capacity_scan_hf.json --target-savings 0.25,0.4,0.6 --output {rd}/kv_capacity_policy.json".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/kv_capacity_policy.json"],
            purpose="Build equal-saving EAC/uniform/random/SN/baseline allocation policies from scan rows.",
        ),
        _job(
            "kv_capacity_analysis",
            "RESULT_DIR={rd} python experiments/analyze_kv_capacity.py --scan-json {rd}/kv_capacity_scan_hf.json --policy-json {rd}/kv_capacity_policy.json --output {rd}/kv_capacity_analysis.json".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/kv_capacity_analysis.json"],
            purpose="Report EAC prediction and policy-gain acceptance gates.",
        ),
        _job(
            "e1_controlled_validation",
            "RESULT_DIR={rd} python experiments/e1_controlled_validation.py --output {rd}/e1_controlled_validation.json".format(rd=rd),
            needs_gpu=True,
            outputs=[f"{rd}/e1_controlled_validation.json"],
            purpose="Recover controlled sharing structure and compare baselines; replace simulated rows with trained-model measurements for paper claims.",
        ),
        _job(
            "e2_matched_causal",
            "RESULT_DIR={rd} python experiments/e2_matched_causal.py --output {rd}/e2_matched_causal.json".format(rd=rd),
            needs_gpu=True,
            outputs=[f"{rd}/e2_matched_causal.json"],
            purpose="Legacy SN matched causal validation retained as a negative/baseline track.",
        ),
        _job(
            "e3_production_diagnosis",
            "RESULT_DIR={rd} python experiments/e3_production_diagnosis.py --output {rd}/e3_production_diagnosis.json".format(rd=rd),
            needs_gpu=True,
            outputs=[f"{rd}/e3_production_diagnosis.json"],
            purpose="Legacy production SN rows retained for SN-sym baseline features and negative controls.",
        ),
        _job(
            "e4_architecture_decision",
            "RESULT_DIR={rd} python experiments/e4_architecture_decision.py --input {rd}/e3_production_diagnosis.json --output {rd}/e4_architecture_decision.json".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/e4_architecture_decision.json"],
            purpose="Legacy SN-guided architecture decision analysis; not the primary AAAI claim after failed HF scans.",
        ),
        _job(
            "e5_related_methods",
            "RESULT_DIR={rd} python experiments/e5_related_methods.py --output {rd}/e5_related_methods.json".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/e5_related_methods.json"],
            purpose="Position SN against Cost-Optimal GQA, QCQA, mixSGA, depth-wise sharing, and MLA/GQLA.",
        ),
        _job(
            "e6_robustness_stats",
            "RESULT_DIR={rd} python experiments/e6_robustness_stats.py --result-dir {rd} --output {rd}/e6_robustness_stats.json && python experiments/redesign_schema.py --result-dir {rd}".format(rd=rd),
            needs_gpu=False,
            outputs=[f"{rd}/e6_robustness_stats.json"],
            purpose="Summarize gates, bootstrap statistics, robustness grid, and schema validity for legacy and EAC tracks.",
        ),
    ]
    return {
        "profile": profile,
        "resources": PROFILES[profile],
        "result_dir": result_dir,
        "jobs": jobs,
        "notes": [
            "Run CPU jobs before renting GPU when possible.",
            "Primary AAAI evidence now comes from kv_capacity_scan_hf, kv_capacity_policy, and analyze_kv_capacity.",
            "Current E1-E4 scripts are legacy SN baselines/negative controls and must not revive the old main claim.",
            "Do not cite quick-mode outputs as production-model evidence.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="single_4090")
    parser.add_argument("--result-dir", default=os.environ.get("RESULT_DIR", "./results/redesign_gpu"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    manifest = build_manifest(profile=args.profile, result_dir=args.result_dir)
    output = args.output or os.path.join(args.result_dir, "job_manifest.json")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({"output": output, "jobs": [job["id"] for job in manifest["jobs"]]}, indent=2))


if __name__ == "__main__":
    main()
