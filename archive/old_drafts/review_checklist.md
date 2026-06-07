# ICLR 2027 Oral Review Self-Checklist

Based on ICLR 2026 Reviewer Guide, retrospective analysis, and 223 Oral paper patterns.

## ICLR Review Framework (4 Key Questions)

### Q1: What is the specific question/problem?
- [ ] Is the problem clearly stated in the first paragraph?
- [ ] Is it a real problem (not a strawman)?
- [ ] Does the paper explain WHY existing methods fail?

### Q2: Is the approach well-motivated and well-placed?
- [ ] Are all relevant baselines cited (CKA, PWCCA, TAS, Deconfounded CKA, Grant et al. 2026)?
- [ ] Is the motivation compelling beyond "we tried something new"?
- [ ] Does the theory provide genuine insight, not just formalism?

### Q3: Does the paper support the claims?
- [ ] Theoretical claims: Are proofs complete and correct?
- [ ] Empirical claims: Are experiments reproducible with seeds, error bars, statistical tests?
- [ ] Ablation studies: Are all components validated?
- [ ] Statistical rigor: effect sizes + confidence intervals + p-values for ALL claims

### Q4: What is the significance?
- [ ] Does it contribute new knowledge (not just new numbers)?
- [ ] Does it change how people think about the problem?
- [ ] Is the insight actionable for practitioners?

## Oral-Specific Criteria (from 223 ICLR 2026 Oral patterns)

- [ ] **Theory + Experiments combined**: Both theorems and controlled experiments
- [ ] **Surprising insight**: Challenges conventional wisdom
- [ ] **Rigorous ablations**: Shows WHY each component matters
- [ ] **Broad applicability**: Beyond a single model/task
- [ ] **Clear narrative arc**: Problem → Theory → Method → Experiments → Implications

## Desk Rejection Prevention

- [ ] ALL references verified (no hallucinated citations!)
- [ ] LLM usage disclosed (if any)
- [ ] Anonymity maintained (check author names, acknowledgments, URLs)
- [ ] Page limit: exactly 9 pages (not 10)
- [ ] Reproducibility statement included
- [ ] Code release commitment

## Score 8+ Requirements (Oral Threshold)

Based on ICLR 2026 score distribution (avg=4.20, Oral≥6+):
- [ ] Correctness: Claims 100% supported by evidence
- [ ] Technical novelty: Not incremental, fundamentally new approach
- [ ] Empirical strength: Multiple seeds, error bars, significance tests
- [ ] Clarity: Well-organized, clear figures, no confusing notation
- [ ] Confidence: Reviewers confident in assessment (no "I'm not sure" flags)

## Specific Strengths of Our Paper

1. ✅ Theory + Experiments combined
2. ✅ Surprising finding: GCS gives WRONG SIGN for boundary detection
3. ✅ Broad applicability: MoE, MARL, any weight-shared architecture
4. ✅ Novel diagnostic method (SharedNoise, Pearl L2)
5. ✅ Clear repair strategy (bottleneck communication)

## Specific Risks to Address

1. ⚠️ GPT-2 experiments incomplete → Need to complete or clearly mark as preliminary
2. ⚠️ No 7B+ model training → Acknowledge as limitation, emphasize 192 configs + 5 model analysis
3. ⚠️ Competing with Grant et al. (ICLR 2026 Oral) → Must clearly differentiate
4. ⚠️ "Multi-particle latent reasoning" is a new term → Must define clearly, cite Huginn/AIR
