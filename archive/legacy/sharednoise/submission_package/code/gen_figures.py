"""Generate paper figures data from experiment results."""
import json, numpy as np, os

results = {}

# PWCCA comparison
with open("/root/results/pwcca_comparison.json") as f:
    pwcca = json.load(f)
sn_drops = [pwcca[s]["sn_drop"] for s in pwcca]
cka_drops = [pwcca[s]["cka_drop"] for s in pwcca]
pwcca_drops = [pwcca[s]["pwcca_drop"] for s in pwcca]
print(f"PWCCA: SN={np.mean(sn_drops):.4f}+/-{np.std(sn_drops):.4f}")
print(f"PWCCA: CKA={np.mean(cka_drops):.4f}+/-{np.std(cka_drops):.4f}")
print(f"PWCCA: PWCCA={np.mean(pwcca_drops):.2e}+/-{np.std(pwcca_drops):.2e}")
results["pwcca"] = {"sn_mean": float(np.mean(sn_drops)), "sn_std": float(np.std(sn_drops)),
                     "cka_mean": float(np.mean(cka_drops)), "cka_std": float(np.std(cka_drops)),
                     "pwcca_mean": float(np.mean(pwcca_drops)), "pwcca_std": float(np.std(pwcca_drops))}

# SmolLM3 GQA
with open("/root/results/eval_smollm3_clean.json") as f:
    smol = json.load(f)
print(f"\nSmolLM3-3B (2025): AUC={smol['dd_auc']:.4f} p={smol['dd_p']:.2e}")
print(f"  within={smol['dd_within_mean']:.6f} across={smol['dd_across_mean']:.6f}")
print(f"  WikiText-2 PPL={smol['base_ppl']:.2f}")
results["smollm3"] = {"auc": smol["dd_auc"], "p": smol["dd_p"],
                       "within": smol["dd_within_mean"], "across": smol["dd_across_mean"],
                       "ppl": smol["base_ppl"]}

# Qwen2.5
with open("/root/results/eval_2024_models.json") as f:
    e24 = json.load(f)
for r in e24:
    print(f"\n{r['name']}: d_diff AUC={r.get('dd_auc','?')} CKA AUC={r.get('cka_auc','?')}")
    if 'Qwen' in r['name']:
        results["qwen25"] = {"auc": r.get("dd_auc"), "cka_auc": r.get("cka_auc")}

# Early-stage repair timing
with open("/root/results/repair_earlystage.json") as f:
    early = json.load(f)
print("\nRepair benefit by training stage:")
for step in ["250", "500", "1000", "2000"]:
    sn_d = [early[s][step]["SN-Boundary"]["delta"] for s in early]
    rd_d = [early[s][step]["Random"]["delta"] for s in early]
    bases = [early[s][step]["base_ppl"] for s in early]
    print(f"  Step {step}: base PPL={np.mean(bases):.1f} SN={np.mean(sn_d):+.4f} Random={np.mean(rd_d):+.4f}")
results["repair_timing"] = {
    step: {"base_ppl": float(np.mean([early[s][step]["base_ppl"] for s in early])),
           "sn_delta": float(np.mean([early[s][step]["SN-Boundary"]["delta"] for s in early])),
           "random_delta": float(np.mean([early[s][step]["Random"]["delta"] for s in early]))}
    for step in ["250", "500", "1000", "2000"]}

# Definitive repair at convergence
with open("/root/results/repair_definitive.json") as f:
    defr = json.load(f)
print("\nDefinitive repair (convergence, PPL~1.7):")
for name in ["SN-Boundary", "SN-Within", "CKA", "Random"]:
    deltas = [defr[s][name]["delta"] for s in defr]
    print(f"  {name}: delta={np.mean(deltas):+.4f}+/-{np.std(deltas):.4f}")

# Key numbers for paper
print("\n" + "="*50)
print("PAPER KEY NUMBERS")
print("="*50)
print(f"Boundary detection: SN {results['pwcca']['sn_mean']:.4f} vs PWCCA {results['pwcca']['pwcca_mean']:.2e}")
print(f"Stability: var(CKA)/var(SN) = {results['pwcca']['cka_std']**2 / results['pwcca']['sn_std']**2:.0f}x")
print(f"GQA SmolLM3: AUC={results['smollm3']['auc']:.4f} p={results['smollm3']['p']:.2e}")
print(f"GQA Qwen2.5: AUC={results['qwen25']['auc']:.4f}")
print(f"Repair range: step250/step2000 = {results['repair_timing']['250']['sn_delta']/max(results['repair_timing']['2000']['sn_delta'],1e-10):.0f}x")

with open("/root/results/figures/paper_data.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved.")
