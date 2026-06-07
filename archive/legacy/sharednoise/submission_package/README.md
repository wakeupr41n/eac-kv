# SharedNoise — Submission Package

## 目录

```
submission_package/
├── paper/
│   ├── SHAREDNOISE_NEURIPS2027.md   # 完整论文（NeurIPS格式）
│   ├── NEURIPS_REVIEW.md             # 自审稿记录
│   ├── original_plan.md              # 原始实验计划
│   └── aaai_version/                 # AAAI 2027 LaTeX版本
│       ├── paper.tex                 # 正文（7页双栏）
│       ├── paper.pdf                 # 编译后PDF
│       ├── aaai2026.sty              # AAAI模板
│       └── references.bib            # 参考文献
├── code/
│   ├── boundary_test.py              # 边界检测实验（核心）
│   ├── layer_weight_level.py         # 参数级SN层共享检测
│   ├── pwcca_compare.py              # PWCCA对比（3 seeds）
│   ├── causal_validation.py          # 因果验证（GQA vs MHA）
│   ├── repair_earlystage.py          # 早期修复（4训练阶段）
│   ├── repair_definitive.py          # 收敛态修复（3 seeds）
│   └── *.py                          # 其他56个实验脚本
├── pip_package/
│   └── sharednoise/                  # pip包源码
│       ├── setup.py
│       └── sharednoise/
│           ├── diagnose.py           # 诊断API
│           └── repair.py             # 修复指导API
└── results/
    ├── pwcca_comparison.json         # PWCCA 3 seeds完整数据
    ├── repair_earlystage.json        # 早期修复12个测试
    ├── repair_definitive.json        # 收敛修复3 seeds
    ├── eval_smollm3_clean.json       # SmolLM3-3B GQA检测
    ├── eval_qwen3_8b.json            # Qwen3-8B GQA检测
    ├── eval_downstream_v2.json       # HellaSwag+Qwen3数据
    ├── eval_mmlu.json                # MMLU 4 subjects
    ├── eval_pythia_mha.json          # Pythia MHA控制
    ├── e2b_multi_model.json          # 12模型批量评估
    ├── layer_weight_level.json       # 层共享检测24/24
    └── *.json                        # 其他30个结果文件
```

## 核心实验结果

### 已证实的发现

| 发现 | 证据 | 文件 |
|------|------|------|
| 边界检测（SN独有） | 3/3 seeds, CKA/PWCCA盲区 | pwcca_comparison.json |
| 稳定性 >6000× CKA | σ² ratio | pwcca_comparison.json |
| 5模型GQA检测 | AUC 0.49-1.00 | eval_smollm3_clean.json, eval_qwen3_8b.json, eval_downstream_v2.json |
| 训练衰减2260× | 参数级vs表示级 | repair_earlystage.json |
| 修复时机4499× | Step 250 vs 2000 | repair_earlystage.json |
| 下游HellaSwag 60% | SmolLM3-3B | eval_downstream_v2.json |
| 下游MMLU 47.5% | 4 subjects | eval_mmlu.json |

### 未证实的声明

| 声明 | 测试次数 | 结果 |
|------|---------|------|
| SN-guided repair > CKA-guided | 14 (12+2) | 全部无显著差异 |
| SN-guided repair > Random | 14 | 全部无显著差异 |
| 真实模型KV expansion修复 | 2 | E4工程失败(NaN) |

## 论文状态

- **核心定位**: 因果(Pearl L2)诊断 + 修复决策(whether/when/which model)
- **诚实局限性**: 均匀共享组内选层不可区分(物理性质)，真实模型修复未闭环
- **建议投稿**: AAAI 2027 (离deadline ~14个月)
