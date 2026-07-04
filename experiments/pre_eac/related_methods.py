#!/usr/bin/env python3
"""E5: map SharedNoise diagnostics to recent KV-sharing method families."""
from __future__ import annotations

import argparse
import json
import os


RESULT_DIR = os.environ.get("RESULT_DIR", "./results")


RELATED_METHODS = [
    {
        "family": "Cost-Optimal GQA",
        "diagnostic_question": "Do layer-wise SN scores explain which GQA ratios lose quality at fixed cost?",
        "minimum_experiment": "Run E2 ratios {1:1,2:1,4:1,MQA}; correlate SN with ratio-induced degradation.",
        "paper_use": "Position SN as a diagnostic complement to loss/cost scaling recipes.",
    },
    {
        "family": "QCQA / quality-aware grouping",
        "diagnostic_question": "Can SN predict which query-head regroupings are harmful before fine-tuning?",
        "minimum_experiment": "Use E3 regroup interventions; compare SN against CKA/GCS/head-norm predictors.",
        "paper_use": "Argue SN is a cheap grouping-quality proxy, not a new grouping algorithm.",
    },
    {
        "family": "mixSGA / dynamic KV granularity",
        "diagnostic_question": "Are high-SN layers/tokens the ones that need finer KV granularity?",
        "minimum_experiment": "Bucket E3 reasoning prompts by SN and compare degradation under coarse KV edits.",
        "paper_use": "Connect layer-specific functional dependence to adaptive routing designs.",
    },
    {
        "family": "Stochastic KV Routing / YOCO / cross-layer sharing",
        "diagnostic_question": "Can SN identify layers safe for depth-wise cache sharing?",
        "minimum_experiment": "Use E4 protect-high/damage-high with depth-wise KV reuse rather than GQA regrouping.",
        "paper_use": "Generalize SharedNoise beyond GQA to KV-sharing diagnostics.",
    },
    {
        "family": "MLA / GQLA",
        "diagnostic_question": "Does latent KV sharing show functional dependence different from GQA?",
        "minimum_experiment": "If checkpoints are available, adapt SN-diff to latent KV channels; otherwise discuss as future work.",
        "paper_use": "Avoid claiming MLA coverage without measured latent-channel interventions.",
    },
]


def build_related_methods_report() -> dict:
    return {
        "experiment": "E5_related_methods",
        "note": "This is a preregistered positioning/report artifact; it does not claim empirical reproduction of all related methods.",
        "method_families": RELATED_METHODS,
        "minimum_claim_for_paper": "SharedNoise is a KV-sharing diagnostic only if at least one non-GQA sharing experiment passes E4-style protect-high vs random validation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(RESULT_DIR, "e5_related_methods.json"))
    args = parser.parse_args()
    report = build_related_methods_report()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"output": args.output, "families": len(RELATED_METHODS)}, indent=2))


if __name__ == "__main__":
    main()
