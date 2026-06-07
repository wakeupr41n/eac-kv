"""Audit: collect all experimental results for oral-level review."""
import json, os, numpy as np

RESULTS = "/root/results"

def load(fname):
    path = os.path.join(RESULTS, fname)
    if os.path.exists(path):
        return json.load(open(path))
    return None

print("=" * 70)
print("COMPREHENSIVE EXPERIMENT AUDIT FOR ORAL REVIEW")
print("=" * 70)

# 1. V5: Main controlled experiment (10 configs, 3 noise levels)
d5 = load("run_v5.json")
if d5:
    print("\n## 1. RUN V5: Controlled weight-sharing experiment")
    print(f"   Configs: {len(d5)}, d=768, nl=48, WikiText-2")
    print(f"   {'ng':>4s} {'PPL':>8s} {'ACC':>8s} {'dd_0.10':>12s} {'dd_0.25':>12s} {'dd_0.50':>12s}")
    for r in d5:
        dd = r["dd"]
        print(f"   {r['ng']:4d} {r['ppl']:8.4f} {r['cls_acc']:8.4f} "
              f"{dd['sigma_0.1']['raw_dd']:>+12.2e} {dd['sigma_0.25']['raw_dd']:>+12.2e} "
              f"{dd['sigma_0.5']['raw_dd']:>+12.2e}")

# 2. V6: Large noise experiment (7 configs, sigma=2.0, 5.0)
d6 = load("run_v6.json")
if d6:
    print("\n## 2. RUN V6: Large-noise experiment")
    print(f"   Configs: {len(d6)}, sigma in [2.0, 5.0]")
    print(f"   {'ng':>4s} {'PPL':>8s} {'dd_2.0':>12s} {'dd_5.0':>12s} {'bd_dissim':>10s}")
    for r in d6:
        dd = r["dd"]
        print(f"   {r['ng']:4d} {r['ppl']:8.4f} "
              f"{dd['s2.0']['raw_dd']:>+12.2e} {dd['s5.0']['raw_dd']:>+12.2e} "
              f"{dd['s5.0']['bd_dissim']:>10.6f}")

# 3. M18: Baseline comparison
d18 = load("m18_baselines.json")
if d18:
    print(f"\n## 3. M18 BASELINES: CKA/d_diff dissociation")
    print(f"   Dissociation: {d18.get('dissociation', '?')}")
    results = d18.get("results", [])
    if results:
        print(f"   Models evaluated: {len(results)}")

# 4. M20: Statistics
d20 = load("m20_statistics.json")
if d20:
    print(f"\n## 4. M20 STATISTICS: Bootstrap, Cohen d, power analysis")
    for k, v in list(d20.items())[:3]:
        print(f"   {k}: {v}")

# 5. M21: Architecture search
d21 = load("m21_arch_search.json")
if d21:
    print(f"\n## 5. M21 ARCH SEARCH: GQA sweep")
    print(f"   {json.dumps(d21, indent=2)[:300]}")

# 6. M24: Downstream
d24 = load("m24_final.json")
if d24:
    print(f"\n## 6. M24 DOWNSTREAM: PPL vs d_diff")
    print(f"   Data: {json.dumps(d24)[:500]}")

# 7. M25: Modern models (old eval)
d25 = load("m25_modern.json")
if d25:
    print(f"\n## 7. M25 MODERN: First modern eval")
    for r in d25:
        print(f"   {r.get('name','?')}: nl={r.get('nl','?')} d={r.get('d','?')} l_dd={r.get('l_dd','?')}")

# 8. M27: 2025 models
d27 = load("m27_2025_models.json")
if d27:
    print(f"\n## 8. M27 2025 MODELS: Frontier evaluation")
    for r in d27:
        ldd = r["layer_dd"].get("σ=0.5", {}).get("raw_dd", "?")
        hdd = r["head"].get("h_dd", {}).get("σ=0.50", "?")
        print(f"   {r['name']} (GQA {r['gqa_ratio']}): l_dd={ldd} h_dd={hdd}")

# 9. Repair
dr = load("run_repair.json")
if dr:
    print(f"\n## 9. RUN REPAIR: Diagnose->Fix->Verify loop")
    print(f"   Keys: {list(dr.keys())}")

# Summary stats
print(f"\n{'='*70}")
print("SUMMARY: What experiments exist")
print("=" * 70)
all_results = [f for f in os.listdir(RESULTS) if f.endswith('.json')]
print(f"Total result files: {len(all_results)}")
print("Key experiments: run_v5, run_v6, m18_baselines, m20_statistics,")
print("  m21_arch_search, m24_downstream, m25_modern, m27_2025_models, run_repair")
