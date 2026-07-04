# EAC — Experiment Plan

## Status (as of 2026-07-04)
- Paper: 9 pages, 7 figures
- Code: ~50 Python files organized in structured subdirectories
- Core library: `src/eac/` (10 modules)
- Experiments: `experiments/{pre_eac,capacity,cross_method,analysis}/`
- Supplementary: 3 pages, statistics table

## Quick Start

```bash
make test          # Run tests
make scan          # Run EAC calibration scan
make policy        # Build EAC policy
make figures       # Generate paper figures
make paper         # Build paper PDF
```

## GPU Experiments (requires NVIDIA A100)

### Quick Deploy
```bash
rsync -avz --exclude='results/' --exclude='archive/' ~/Desktop/late_reasoning/ \
  75324@100.81.140.14:/root/rivermind-data/late_reasoning/
ssh 75324@100.81.140.14 \
  'bash /root/rivermind-data/late_reasoning/experiments/scripts/deploy_all.sh'
```

### Scripts (all in experiments/scripts/)
| Script | What it does | Est. time |
|--------|-------------|-----------|
| `deploy_all.sh` | LongBench ext. + KVSculpt in one run | 6–8h |
| `run_longbench_extended.sh` | +2 tasks (TriviaQA, SAMSum) on 2 models | 4–6h |
| `run_kvsculpt_compare.sh` | EAC vs. KVSculpt on 3 models | 3–4h |
| `run_v4_qwen_smollm.sh` | CARE bridge on Qwen/SmolLM | 2–3h |
| `run_v4_all_models.sh` | CARE bridge on all models | 4–6h |
| `remote_deploy.sh` | Full deploy template | — |

### After experiments complete
1. Run summarization: `python -m experiments.analysis.eac_runs`
2. Update paper.tex with new numbers
3. `cd paper && bash build.sh && bash build.sh arxiv`
