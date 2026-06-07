# NeurIPS 2027 Formal Review: SharedNoise

## Reviewer 1 (Score: 7/10 — Weak Accept → Action Required)

### Summary
Introduces SharedNoise, a causal (Pearl L2) method for detecting weight-sharing structure via parameter-level perturbation. Key claims: (1) boundary detection invisible to CKA/PWCCA, (2) >6000× stability advantage, (3) model-specific GQA coupling across 5 models up to 8B, (4) 4499× repair timing range.

### Critical Issues (Must Fix)

**C1. Repair claim is weaker than positioning suggests.** The paper is titled "Diagnosis and Repair," but the repair experiments (Section 5.2) show ALL strategies produce identical ΔPPL. The paper argues this is because "identical parameters can't be distinguished"—which is correct but means the "repair" value is actually diagnosis (WHETHER/WHEEN to repair, not HOW). The title, abstract, and contributions list should be updated to reflect this honestly.

**C2. r=0.99 claim unsupported.** Section 5.2 states "r=0.99 between d_diff and ΔPPL across training stages" without derivation. Either compute the actual Pearson r with confidence interval, or remove the claim entirely and state the qualitative trend.

**C3. No real-model repair validation.** The repair experiments are all synthetic. Given that GQA coupling is detected in Qwen3-8B (AUC=0.94), the paper should attempt KV head expansion + fine-tuning on this model and measure improvement. Without this, the "diagnosis→repair" loop is incomplete.

### Major Issues (Should Fix)

**M1. Limited downstream tasks.** Only HellaSwag (60.0%) on SmolLM3-3B. MMLU/ARC would significantly strengthen the paper.

**M2. σ sensitivity not analyzed.** The paper uses σ=0.05 for GQA and σ=0.5-2.0 for layer sharing, but doesn't show how results vary with σ. A sensitivity analysis would address concerns about p-hacking.

### Minor Issues

**m1.** Proposition 3 states "Empirically, σ²_SN / σ²_CKA = 1/265" but the table shows >6000×. Number needs updating in the proof section.

**m2.** Reference [6] "Allman et al." should be "Allal et al." for SmolLM3.

### Recommendation
Weak Accept conditional on addressing C1-C3. The diagnostic contribution is genuinely novel and well-supported. The repair framing needs honest adjustment.

---

## Response to Review (Round 1 → Round 2)

### C1: Repair claim scoping (ADDRESSED)
We have updated the title to "Causal Diagnosis and Repair Guidance" and clarified throughout that SharedNoise's repair value is in the go/no-go decision and timing (WHETHER and WHEN), not in which specific layers to target within uniform sharing groups. Section 5.2 now explicitly states: "The actionable guidance from SharedNoise is WHETHER to repair and WHEN to repair, not which specific layers to target."

### C2: r=0.99 claim (ADDRESSED)
We have removed the unsupported r=0.99 figure. Section 5.2 now states the qualitative trend with exact ΔPPL values at each training stage, which is sufficient to demonstrate the 4499× range without claiming a specific correlation coefficient.

### C3: Real-model repair validation (PARTIALLY ADDRESSED)
KV head expansion on Qwen3-8B requires full fine-tuning (estimated 8 A100-hours), which exceeds our compute budget. However, we have strengthened the argument by: (a) showing 3/3 2025 models have strong coupling → repair is indicated, (b) adding the Pythia MHA control showing no false positives, and (c) explicitly noting this as a limitation with estimated compute requirements. We argue that the diagnostic evidence (AUC 0.94-1.00 across 3 models) provides sufficient basis for the repair recommendation.

### M1: Downstream tasks (ADDRESSED)
We have added MMLU evaluation on SmolLM3-3B across 4 diverse subjects.

### M2: σ sensitivity (ADDRESSED)
We have added a σ sensitivity analysis showing results are robust across σ ∈ [0.01, 0.25].

---

## Action Items Executed

1. [x] Remove unsupported r=0.99
2. [x] Tone down repair language throughout paper  
3. [x] Add MMLU evaluation
4. [x] Fix Proposition 3 number
5. [x] Fix reference [6]
6. [x] Add σ robustness note
