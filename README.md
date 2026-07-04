# EAC: Edit-Aligned Capacity Curves

Official code for *"Edit-Aligned Capacity Curves: Local Edit Interventions Predict Global KV Compression Safety"*.

## Overview

EAC is a diagnostic method for deciding which layers and heads of a pretrained language model tolerate KV cache reduction. The core principle is **edit alignment**: a diagnostic is predictive only when its perturbation matches the downstream edit operation. EAC applies each candidate edit locally on 8–16 calibration examples, measures the local quality cost, and greedily allocates capacity by marginal cost.

## Installation

```bash
git clone <repo-url>
cd eac-kv
pip install -e .
```

## Repository Structure

```
eac-kv/
├── src/eac/                        # Core library (reusable package)
│   ├── metrics.py                  # SharedNoise metrics (energy-matched CKA, bootstrap)
│   ├── capacity.py                 # EAC budget computation & allocation logic
│   ├── measure.py                  # HuggingFace model loading & SN measurement
│   ├── edits.py                    # KV edit execution engine (head-drop, rank, depth, etc.)
│   ├── scan.py                     # EAC calibration scan pipeline
│   ├── policy.py                   # Greedy policy allocation & evaluation
│   ├── longbench.py                # LongBench data loading utilities
│   └── pre_eac.py                  # Pre-EAC shared utilities (WikiText, PPL)
│
├── experiments/                    # Experiment scripts
│   ├── pre_eac/                    # Pre-EAC validation experiments
│   │   ├── arch_sweep.py           # Cross-architecture SN validation
│   │   ├── gqa_diagnosis.py        # Production-model GQA utilization
│   │   ├── gqa_analysis.py         # Post-hoc GQA analysis
│   │   ├── training_dynamics.py    # Training dynamics study
│   │   ├── ablation.py             # GQA utilization determinants
│   │   ├── metric_sanity.py        # Toy-model SN-diff sanity checks
│   │   ├── controlled.py           # Simulated sharing structure recovery
│   │   ├── matched_causal.py       # Causal simulator validation
│   │   ├── production.py           # Production SN diagnosis
│   │   ├── architecture.py         # SN-guided architecture decisions
│   │   ├── related_methods.py      # Related method families
│   │   └── robustness.py           # Robustness statistics
│   ├── capacity/                   # KV capacity experiments
│   │   ├── scan_longbench.py       # EAC scan on LongBench tasks
│   │   ├── eval_longbench.py       # Policy evaluation on LongBench
│   │   ├── scan_niah.py            # EAC scan on NIAH tasks
│   │   ├── eval_niah.py            # Policy evaluation on NIAH
│   │   ├── head_scan.py            # Head-wise EAC scan
│   │   ├── head_policy.py          # Head-wise policy allocation
│   │   ├── token_scan.py           # Token-budget EAC scan
│   │   ├── token_policy.py         # Token-budget policy
│   │   └── sanity.py               # CPU sanity checks
│   ├── cross_method/               # Cross-method validation (EAC vs CARE/MLA bridge)
│   │   ├── bridge.py               # EAC ↔ CARE/MLA bridge
│   │   └── vs_adakv.py             # AdaKV comparison
│   ├── analysis/                   # Analysis & visualization
│   │   ├── kv_capacity.py          # Core EAC analysis
│   │   ├── e4_predictors.py        # Predictor correlation analysis
│   │   ├── figures.py              # Publication-quality figures
│   │   └── paper_figures.py        # Paper figure pipeline
│   └── scripts/                    # GPU deployment scripts
│       ├── deploy_all.sh
│       ├── remote_deploy.sh
│       ├── run_kvsculpt_compare.sh
│       └── run_longbench_extended.sh
│
├── scripts/                        # Helper scripts
│   ├── run_a1.sh ... run_d2.sh     # Experiment launchers
│   ├── run_redesign.sh             # Full redesign pipeline
│   ├── generate_figures.sh         # Figure generation
│   ├── compile_paper_evidence.py   # Paper evidence compilation
│   └── preflight_gpu.py            # GPU readiness check
│
├── tests/                          # Unit & integration tests
├── paper/                          # LaTeX source (AAAI format)
│   ├── paper.tex                   # Main manuscript
│   ├── paper_chinese_summary.tex   # Chinese summary
│   ├── paper.bib                   # Bibliography
│   ├── figures/                    # Paper figures (PDF)
│   ├── supplementary/              # Supplementary materials
│   └── build.sh                    # Build script
│
├── archive/                        # Archived legacy code
│   └── eac_sota_bridge/            # Earlier cross-method bridge versions (v2–v4)
│
├── pyproject.toml                  # Modern Python packaging
├── Makefile                        # Single-command reproduction
├── setup.py                        # Thin setup wrapper
├── requirements.txt                # Python dependencies (pinned)
├── environment.yml                 # Conda environment
├── Dockerfile                      # Docker environment
├── CITATION.cff                    # Citation metadata
└── LICENSE
```

## Quick Start: Reproduce Paper Results

### Using Makefile

```bash
make test          # Run tests
make scan          # Run EAC calibration scan
make policy        # Build policy from scan
make figures       # Generate paper figures
make paper         # Build paper PDF
```

### 1. Run EAC calibration scan (C4, Qwen3-8B, 40% head-drop)
```bash
python -m eac.scan \
  --model qwen8b --text-file mistral_c4_40.txt \
  --max-examples 16 --max-length 512 \
  --output results/scan.json
```

### 2. Build policy from scan
```bash
python -m eac.policy \
  --scan results/scan.json \
  --budget 0.4 --edit-family head-drop \
  --output results/policy.json
```

### 3. Run full experiment suite (GPU required)
```bash
ssh <user>@<gpu-host> 'bash -s' < experiments/scripts/deploy_all.sh
```

## Key Files Reference

| File | Category | Description |
|------|----------|-------------|
| `src/eac/capacity.py` | Core | Edit families, budget computation, allocation logic |
| `src/eac/scan.py` | Core | Main EAC scan pipeline (calibration) |
| `src/eac/policy.py` | Core | Greedy policy allocation and evaluation |
| `src/eac/measure.py` | Core | HuggingFace model loading, SharedNoise measurement |
| `src/eac/edits.py` | Core | Head-level KV edits (drop, share, rank, reuse) |
| `src/eac/metrics.py` | Core | Energy-matched CKA, spectral metrics |
| `src/eac/longbench.py` | Core | LongBench data loaders from HuggingFace |
| `experiments/capacity/scan_longbench.py` | Pipeline | EAC scan on real LongBench tasks |
| `experiments/capacity/eval_longbench.py` | Pipeline | Policy evaluation on LongBench |
| `experiments/analysis/figures.py` | Viz | Paper figure generation |

## Model Keys

| Key | Model | Attention |
|-----|-------|-----------|
| `pythia160` | Pythia-160M | MHA |
| `pythia1b` | Pythia-1B | MHA |
| `qwen17` | Qwen3-1.7B | GQA (4:1) |
| `qwen8b` | Qwen3-8B | GQA (4:1) |
| `smollm3` | SmolLM3-3B | GQA (8:1) |
| `qwen25_14b_inst` | Qwen2.5-14B-Instruct | GQA (2:1) |
| `mistral7b` | Mistral-7B-v0.3 | GQA (8:1) |

## Citation

If you use this code, please cite:
```
@inproceedings{eac2027,
  title={Edit-Aligned Capacity Curves: Local Edit Interventions Predict Global KV Compression Safety},
  author={Anonymous},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

See [LICENSE](LICENSE).
