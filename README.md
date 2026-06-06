# SharedNoise: A Parameter-Level Causal Diagnostic for Weight-Sharing Utilization

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)]()
[![R 4.0+](https://img.shields.io/badge/R-4.0%2B-blueviolet.svg)]()
[![AAAI 2026](https://img.shields.io/badge/AAAI-2026-blue)]()

Official repository for **SharedNoise**, a Pearl L2 (interventional) causal diagnostic that measures weight-sharing utilization through parameter-level noise injection.

> **Paper**: [arXiv link TBD] | [中文版](paper_zh.pdf) | [代码](https://github.com/wakeupr41n/sharednoise)

## Overview

All major LLMs use weight sharing — Grouped-Query Attention (GQA), cross-layer sharing, embedding tying — but **no method exists to check whether models actually *use* their shared parameters**. SharedNoise fills this gap by injecting identical vs. independent Gaussian noise into shared weights and isolating the causal contribution of weight sharing at the **parameter level**.

### Key Results

1. **SharedNoise outperforms baselines**: Across 15 controlled architectures, SN detects weight-sharing structure with 2.7–6.0× higher sensitivity than GCS and 2.5–7.1× higher than linear CKA (100% of configurations, p < 10⁻⁴).

2. **GQA creates 3.36× stronger KV coupling than MHA** in production LLMs, a signal that CKA cannot distinguish (GQA 0.873 vs. MHA 0.825).

3. **SN and CKA are anti-correlated** at the per-layer level (ρ = −0.68 ± 0.24 across four GQA models): parameter-level intervention captures information invisible to representational similarity.

4. **GQA utilization is emergent at scale**: Small models (d ≤ 768, 10K steps) show no GQA advantage (0.99–1.11×), while production models (0.5–8B) show 3.36×. Functional weight-sharing is not an architectural inevitability.

## Quick Start

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install R dependencies (for figures)
Rscript -e 'install.packages(c("ggplot2","patchwork","dplyr","tidyr","jsonlite","scales","cowplot"), repos="https://cloud.r-project.org")'

# Quick A1 validation (~2 GPU-min)
python experiments/a1_arch_sweep.py --quick
```

## Reproducing Experiments

### 1. Prepare Data

```bash
python experiments/prepare_data.py   # Tokenize WikiText-2
export DATA_DIR=$(pwd)/data          # Set data path
```

Models are auto-downloaded from HuggingFace: GPT-2, Qwen2.5-0.5B, Qwen3-1.7B, SmolLM3-3B, Qwen3-8B.

### 2. Run Experiments

```bash
# Full reproduction (~42 GPU-hours on RTX 4090)
bash run_all.sh

# Quick verification (~1 GPU-hour)
bash run_all.sh --quick

# Or run individually:
python experiments/a1_arch_sweep.py                                    # A1 (~3h)
python experiments/a2_gqa_diagnosis.py --models gpt2 qwen05 qwen17 smollm3 qwen8b  # A2 (~4h)
python experiments/a3_analysis.py                                      # A3 (<1min)
python experiments/d1_training_dynamics.py                             # D1 (~15h)
python experiments/d2_ablation.py                                      # D2 (~20h)
```

### 3. Generate Figures

```bash
bash scripts/generate_figures.sh
# Fig 1: Python (matplotlib + scienceplots)
# Figs 2-4: R (ggplot2 + patchwork)
```

### 4. Compile Paper

```bash
cd paper
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex  # English
xelatex paper_zh.tex && xelatex paper_zh.tex                                      # Chinese
```

### Expected Results

| File | Key Metric | Value |
|------|-----------|-------|
| `a1_arch_sweep.json` | SN > GCS rate | 100% (15/15) |
| `a2_gqa_diagnosis.json` | GQA/MHA \|\ū_l\| ratio | 3.36× |
| `a3_analysis.json` | SN-CKA per-layer ρ | −0.68 ± 0.24 |
| `d1_training_dynamics.json` | GQA/MHA at small scale | 0.99–1.11× |
| `d2_ablation.json` | Top sensitivity factor | learning rate (69.8%) |

## Repository Structure

```
├── experiments/           # All experiment scripts (A1-D2)
│   ├── utils.py           # Shared: data, SN, CKA, PPL
│   ├── figures.py         # Fig 1 method diagram (Python)
│   ├── figures.R          # Figs 2-4 results (R ggplot2)
│   ├── a1_arch_sweep.py   # A1: Cross-architecture validation
│   ├── a2_gqa_diagnosis.py # A2: Production GQA diagnosis
│   ├── a3_analysis.py     # A3: Utilization analysis
│   ├── d1_training_dynamics.py # D1: Training dynamics
│   └── d2_ablation.py     # D2: Ablation study
├── paper/                 # LaTeX source + compiled PDFs
├── figures/               # Publication-quality figures (PDF)
├── results/               # Experiment outputs (JSON)
├── scripts/               # Helper scripts
├── archive/               # Legacy experiments (not part of submission)
├── run_all.sh             # One-command reproduction
├── requirements.txt       # Pinned Python dependencies
├── environment.yml        # Conda environment
├── Dockerfile             # Reproducible container
├── CITATION.cff           # Citation metadata
└── LICENSE                # MIT
```

## Reproducibility

| Parameter | Value |
|-----------|-------|
| Random seeds | 42, 123, 456 |
| Optimizer | AdamW (lr = 3×10⁻⁴) |
| SN noise σ | 0.05 (tested: 0.01, 0.05, 0.10) |
| Training steps (A1) | 3,000 |
| Training steps (D1) | 10,000 |
| Batch size | 16 |
| Sequence length | 128 |
| Head dimension | 64 |

### Computing Infrastructure

| Resource | Specification |
|----------|--------------|
| GPU | RTX 4090 (24GB) |
| CUDA | 12.4 |
| PyTorch | 2.4.0 |
| Python | 3.10 |
| R | 4.6.0 |

## Citation

```bibtex
@inproceedings{sharednoise2026,
  title     = {SharedNoise: A Parameter-Level Causal Diagnostic for Weight-Sharing Utilization},
  author    = {Anonymous},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2026},
}
```

## License

MIT — see [LICENSE](LICENSE). WikiText-2 is CC BY-SA 4.0. Models retain their original licenses.
