# MPLR: Multi-Particle Latent Reasoning

Official code for "The Symmetry Trap: Drift Alignment as the Mechanism of Collapse in Multi-Particle Systems" (2026).

## Quick Start

```bash
pip install torch numpy transformers
python definitive_suite.py  # ~5 min on GPU, reproduces all paper tables
```

## Paper Results (single command)

```bash
python definitive_suite.py | tee results.txt
```

Reproduces Tables 1-5 from the paper:
- **Table 1**: WikiText-2 character-level LM (all modes, 3 seeds)
- **Table 2**: Split-number comparison task (sorted? yes/no)
- **Table 3**: CT intervention dose-response
- **Table 4**: Multi-scale collapse across dimensions (d=64-512)
- **Table 5**: Computational efficiency (FLOPs, params, timing)

## File Descriptions

| File | Description | Runtime |
|------|-------------|---------|
| `definitive_suite.py` | Main experiment suite. All paper tables. | 5 min |
| `final_push.py` | 5-seed + stratified OOD + duplicate task. | 3 min |
| `push_v2.py` | 3 distributed tasks + GPT-2 adapter. | 3 min |
| `last_3_points.py` | Performer baseline + text classification. | 2 min |
| `formal_proof.md` | Formal mathematical analysis. | — |

## Key Results

| Task | MPLR-RingBPC | Standard TF | Large Model |
|------|-------------|-------------|-------------|
| Sorted? (acc) | **96.9%** | 51.9% | Phi-2: 53.3% |
| WikiText-2 (PPL) | 17.8 | 11.8 | GPT-2: 24.1 |
| FLOPs | 84M | 946M | 11.6x reduction |

## Citation

```bibtex
@article{mplr2026,
  title={The Symmetry Trap: Drift Alignment as the Mechanism of Collapse in Multi-Particle Systems},
  year={2026}
}
```

## License
MIT
