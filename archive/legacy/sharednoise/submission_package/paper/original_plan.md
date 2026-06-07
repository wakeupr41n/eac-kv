# SharedNoise Oral-Level Experiment Design — 2027 NeurIPS Target

## Context

当前SharedNoise论文已完成E1a-d（合成ng参数扫描）、E2（9模型CKA vs d_diff）、E4（GQA修复原型）。核心发现：(1) d_diff与CKA高度相关(ρ=0.92)，不是"完全独立"而是"因果放大器"；(2) 训练同质化使d_diff下降2260x；(3) GQA修复gap ΔPPL=+1.03有意义。但距离NeurIPS Oral（77/21575=0.36%接受率）仍有显著差距。

---

## 一、2026 Oral级竞争预印本分析

### 1.1 直接相关领域竞争者

| 论文 | 方向 | 核心贡献 | Oral级别要素 |
|------|------|---------|------------|
| **Triangle of Similarity** (arXiv 2601.17093, Jan 2026) | 表示相似度 | 三视角框架(CKA+Procrustes+LMC+Pruning)，CKA在40%稀疏度下仍>0.8但精度崩溃 | 多指标交叉验证，揭示单一指标的欺骗性 |
| **Topological Alignment Spectra** (arXiv 2411.08687, Mar 2026更新) | CKA批判 | CKA压缩多尺度结构为单一标量，无法区分局部噪声vs全局重排 | 提出谱替代标量，多尺度诊断 |
| **Deconfounded CKA** (2025) | CKA改进 | 协变量调整回归修正数据分布混杂 | 因果思维修正观察指标 |
| **HAGD** (arXiv 2601.12879, Jan 2026) | 电路发现 | O(n²)电路提取，跨架构67%结构相似度，测试到Llama-70B | 规模化+跨架构+开源工具 |
| **GQA Circuits** (Venkatesh, arXiv 2605.08853, May 2026) | 架构分析 | GQA电路集中到1-2个头vs MHA分散到百个头，阶段转换 | 架构作为可解释性的一等变量 |
| **GQA-μP** (arXiv 2605.15290, May 2026) | GQA理论 | GQA的最大参数化更新缩放律推导 | 理论严谨+实用价值 |
| **Graph-based GQA** (Mar 2026) | GQA改进 | 基于图的查询聚类，40%参数减少+性能提升 | 实际改进了GQA架构 |

### 1.2 Oral论文共性特征

1. **理论+实验双强**：不仅有实证，还有数学推导（bound/proof/theorem）
2. **大规模验证**：至少到7B-70B参数，跨多个模型家族
3. **实用工具/库发布**：HAGD发布CLT-Forge库，Triangle发布诊断框架
4. **颠覆先前认知**：CKA欺骗性、GQA电路集中度、架构>规模
5. **多维度交叉验证**：不是单一实验，而是3+个独立维度互相印证
6. **诚实披露局限性**：明确说明什么能做、什么不能做

### 1.3 我们的位置 vs Oral标准

| 维度 | 当前水平 | Oral要求 | 差距 |
|------|---------|---------|------|
| 理论深度 | 直觉+Jacobian分析 | Theorem with bound/proof | 大 |
| 实验规模 | 85M-1.2B params | 7B-70B params | 大 |
| 模型年代 | BERT/GPT-2/Pythia/Qwen2.5 | 2025-2026最新模型(Llama-4, Qwen3, Gemma-3, DeepSeek-V3) | 中 |
| 下游任务 | 字符级PPL+10类分类 | MMLU/GSM8K/真实benchmark | 大 |
| 修复验证 | GQA 4:1字符级(ΔPPL=+1.03) | 真实模型+真实任务+统计显著 | 中 |
| 对比方法 | CKA/PWCCA/cosine | Deconfounded CKA, TAS, Triangle, CCA | 大 |
| 统计严谨性 | 部分CI, seed=3-5 | 全指标bootstrap+permutation test+power analysis | 中 |
| 开源工具 | 无 | pip install sharednoise | 大 |
| 论文叙述 | 两篇草稿(旧版/新版) | 统一7-part叙事 | 中 |

---

## 二、差距分析：为何当前实验不是Oral级

### GAP-1 (致命): 合成权重共享 vs 真实权重共享
当前E1使用`ng`参数模拟权重共享(ng个block循环使用nl/ng次)。这不是真实架构中的权重共享模式。真实权重共享是：
- **ALBERT**: 所有12层共享1组FFN+Attention参数
- **GQA**: K个KV头被H个Query头共享(H/K:1)
- **Embedding Tying**: 输入/输出embedding共享
- **Siamese Networks**: 两个encoder共享参数
- **Universal Transformers**: 所有层共享参数+深度循环

ng参数扫描只证明了"参数越少→d_diff越大"这一trivial结论，审稿人会直接攻击。

### GAP-2 (致命): CKA计算问题
E2中CKA值极低(0.0001-0.015)，甚至在字符级数据上出现Pythia NaN。健康的离线CKA应在0.3-0.95范围。这暗示CKA实现有bug或数据不适合。如果CKA不可靠，整个"d_diff vs CKA"比较就不成立。

### GAP-3 (严重): 缺少最新SOTA对比方法
Triangle of Similarity(Jan 2026), TAS(Mar 2026), Deconfounded CKA(2025)都是CKA的改进/替代。如果我们的论文只比较"CKA vs d_diff"而不提三角形/TAS/Deconfounded CKA，审稿人会认为文献调研不充分。

### GAP-4 (严重): 修复实验规模太小
GQA修复在d=768, nl=12, 字符级数据上运行。这距离"真实模型修复"还很远。需要在真实LLM(GQA 4:1或8:1)上展示修复效果。

### GAP-5 (严重): 没有理论bound
当前理论只有Jacobian耦合的直觉分析。需要formal bound：d_diff的下界与ng的关系、d_diff与CKA的数学关系、为什么d_diff是CKA的放大器。

### GAP-6 (中等): 训练同质化只在合成数据上
这个发现很重要(d_diff降2260x)，但只在合成ng参数+字符级数据上验证。需要在真实预训练模型上复制。

### GAP-7 (中等): 没有发布pip包
所有Oral竞争者都发布工具/库。SharedNoise需要`pip install sharednoise`。

### GAP-8 (中等): E2只有9个模型
14个target只有9个完成，且缺少2026年模型(如Llama-4, Qwen3-8B/32B, Gemma-3, DeepSeek-V3)。

---

## 三、第一性原理审视：什么是不可妥协的？

### 核心定位
SharedNoise = **唯一能指导修复的因果诊断工具**

所有竞争者(CKA, TAS, Triangle, Deconfounded CKA, PWCCA)的共同特征：
**它们只能观察"表示是否相似"，不能告诉我们"为什么相似"以及"如何修复"**

因为它们是L1(观察)，SharedNoise是L2(干预)。
因果→可以指导行动。观察→只能描述现象。

### 不可妥协的三条第一性原理
1. **因果(L2)不是可有可无的装饰，是核心差异** — 必须用实验证明L2给的信息L1给不了
2. **修复是最终验证，不是锦上添花** — 如果只诊断不修复，paper和竞争者没本质区别
3. **真实架构是唯一有意义的测试场** — 合成ng参数是internal validity，真实GQA/ALBERT是external validity。Oral两者都要

### 重平衡的实验体系

| 实验 | 占比 | 角色 |
|------|------|------|
| E1: 受控验证(因果vs观察) | 20% | 证明L2≠L1，建立理论基础 |
| E2: 大规模诊断(真实模型) | 20% | 跨架构证明工具普适性 |
| **E3+E4: 修复闭环(核心)** | **50%** | **唯一竞争者做不到的事** |
| E5: 开源工具 | 10% | 社区采用+复现 |

---

### E1: 受控因果验证 [4090, ~10h]
**目标**: 在4种真实权重共享模式下，证明d_diff(L2)捕获了CKA(L1)无法区分的信息

**E1a: 四种真实权重共享模式**
- Layer-Sharing: ng ∈ {1,2,3,4,6,12} (ALBERT模式)
- Head-Sharing: GQA n_kv ∈ {1,2,3,4,6,12} with nh=12
- Embedding-Tying: shared vs independent
- Siamese: shared vs independent branches

每个: d=768, nl=12, 5000 steps, 5 seeds, 6 noise levels
关键分析: 哪些配置下CKA≈0(声称无相似)但d_diff>0(实际有耦合)？
→ 这就是"L2捕获L1看不到的东西"的证据

**E1b: 理论**
- d_diff与GQA ratio的数学关系: d_diff ∝ (nh/n_kv - 1)
- 为什么d_diff是CKA的放大器: Jacobian耦合分析
- 训练同质化条件

### E2: 大规模诊断 — 证明普适性 [4090+A100, ~6h]
**目标**: 在15-20个真实模型上跑SharedNoise诊断，建立baseline

**E2a: 修复CKA计算** (已在fix_cka_v2.py)
- 使用模型自己的tokenizer(不是字符级)
- 500+真实文本样本
- Linear CKA + RBF CKA

**E2b: 模型列表(15+)**
```
Encoder(4): BERT-base, RoBERTa-base, ALBERT-base, ModernBERT-base
Decoder-MHA(4): GPT-2(124M,355M,774M), Pythia-1.4B  
Decoder-GQA(6): Qwen2.5-0.5B, Qwen3-1.7B, SmolLM3-3B, Phi-4-mini, Qwen3-8B, Llama-3.1-8B
MoE(1): DeepSeek-V2-Lite or Mixtral-8x7B
```
只做Linear CKA对比即可。6种方法对比是过度工程，1-2种足够证明差异。

**关键输出**: 一张图 — CKA vs d_diff scatter，颜色标记架构类型
如果同一个CKA值对应多个d_diff值(或反之)，就是dissociation的证据

### E3: 训练同质化 [A100, ~8h]
**目标**: 证明训练使表征共线化→掩盖权重共享效应
这是另一个"L1看不到的东西": CKA在训练前后变化不大(观察相似度)，但d_diff变化巨大(因果耦合被掩盖)

**E3a: Pythia checkpoints** (e3a_pythia_homogenization.py已写)
**E3b: 从头训练追踪** — GQA 4:1 vs MHA的d_diff衰减曲线

### E4: 修复闭环 — 论文核心[A100 80GB, ~36h]
**目标**: 完整展示"SN诊断→精准修复→性能恢复"闭环
**这是整个论文最重要的实验。没有之一。**

**E4a: 多模型修复**
不只一个模型! 至少2个:
1. SmolLM3-3B (GQA 4:1, 3B参数, 4090可跑) 
2. Qwen3-8B (GQA 8:1, 8B参数, 需要A100)

**E4b: 多层级修复**
不只head扩展! 两种修复策略:
1. **Head-Level**: SN识别最耦合的GQA head→扩展KV→测量下游任务提升
2. **Layer-Level**: SN识别最耦合的层→unshare那些层的参数→测量PPL提升

**E4c: 对比baselines**
- SN-guided (我们的方法)
- Random (随机选择同数量的head/layer)
- CKA-guided (用CKA选择最相似的head/layer — 关键对比! 如果CKA也能指导修复，那我们的因果性就没价值)
- Full (全部扩展/unshare, upper bound)

**E4d: 下游任务评估** (不再是字符级PPL)
- HellaSwag, ARC-Challenge, MMLU子集
- 展示SN-guided用更少参数达到接近Full的修复效果
- SN vs CKA-guided: 如果SN显著优于CKA-guided，证明因果>观察

**如果是Oral级别，这张图应该存在:**
```
修复效果(ΔAcc) vs 额外参数
  - Full ● (最佳,但最贵)
  - SN-guided ★ (接近Full,参数少)
  - Random ○ (有时好有时坏)
  - CKA-guided ▲ (和Random差不多...)  ← 这是核心story
```

### E5: 开源工具 [~3h]
- pip install sharednoise
- 三行代码诊断任何HF模型
- Colab demo

---

## 四、更新后的执行优先级

不是均匀推进，而是**修复优先**:

1. [NOW] 等当前E1b/v8完成后，立即启动E4修复实验(SmolLM3-3B可在4090跑)
2. [NOW] 写E4a修复脚本 + E4b layer级修复 (在等待期间)
3. [NEXT] E2诊断(跑fix_cka_v2.py) 
4. [NEXT] E3同质化(Pythia checkpoints)
5. [LAST] E1a真实共享模式(重要性高但优先修复)

---

## 四、论文7-Part叙事

### Part 1: The Weight-Sharing Tax
- 问题: 2025-2026每个LLM都使用权重共享(GQA, embedding tying)，但代价未知
- 动机: 需要量化"权重共享税"

### Part 2: SharedNoise — 因果诊断
- Pearl因果层级: L1(CKA)→L2(SharedNoise)→L3(Repair)
- 核心公式: d_diff = dissim(control_noise) - dissim(shared_noise)
- 为什么是因果的: do(θ→θ+δ) vs do(θ→θ+δ_k) 区分共享/独立效应

### Part 3: 理论分析
- Theorem 1: d_diff下界 ~ 1/ng (权重共享越强，d_diff越大)
- Theorem 2: d_diff/CKA > 1 (d_diff是CKA的因果放大器)
- Theorem 3: 训练同质化的条件与收敛率 bound

### Part 4: 大规模诊断
- 20+模型，跨架构，跨年代(2020-2026)
- 多层级: layer-level + head-level
- 6种对比方法
- 关键发现: (a) d_diff识别出CKA看不到的GQA耦合 (b) Encoder vs Decoder在d_diff上分离 (c) GQA ratio与d_diff高度相关

### Part 5: 训练同质化
- Pythia checkpoints + 从头预训练
- d_diff在训练中下降2260x
- LayerNorm+residual是高colinearity的机制原因
- 实际意义: 训练初期权重共享影响大，训练后表征高度对齐

### Part 6: 修复 — 闭合因果环
- SN诊断→识别最耦合的head/layer→扩展参数→性能恢复
- 在Qwen3-8B上的完整修复演示
- SN-guided选择vs随机选择的优势(统计显著)

### Part 7: 讨论与局限
- 权重共享的"安全区"(GQA 2:1几乎无损失)
- 设计建议: 如何选择GQA ratio
- 局限: 仅测试decoder-only模型, 未测试MoE, 修复仅验证3个任务

---

## 五、Figures & Tables (14 figures + 10 tables)

| # | 类型 | 内容 | 对应实验 |
|---|------|------|---------|
| F1 | Schematic | SharedNoise原理图 (noise injection + Pearl层级) | - |
| F2a | Line×4 | 4种权重共享模式的d_diff(σ)曲线 | E1a |
| F2b | Theory | d_diff vs 1/ng fitting + bound | E1b |
| F3a | Scatter | 20+模型: CKA vs d_diff (颜色:架构类型) | E2a,b |
| F3b | Heatmap | 20模型×L层: per-layer d_diff矩阵 | E2b |
| F3c | Radar | 多方法对比: d_diff/CKA/TAS/Deconfounded/PWCCA | E2c |
| F4a | Heatmap | Pythia checkpoints: d_diff演化 | E3a |
| F4b | Line | 从头预训练: d_diff vs steps (GQA vs MHA) | E3b |
| F5a | Heatmap | Qwen3-8B: per-head d_diff per layer | E4a |
| F5b | Bar | SN-guided vs Random vs Full MHA 修复效果 | E4b |
| F5c | Pareto | 额外参数 vs 性能提升: SN在Pareto前沿 | E4c |
| F6a | Scatter | d_diff vs 下游任务性能 (HellaSwag/ARC/MMLU) | E5a |
| F6b | Bar | d_diff vs CKA预测性能的R²对比 | E5b |
| F7 | Pipeline | 诊断→修复完整流程 (on Qwen3-8B) | E4 |

| # | 内容 |
|---|------|
| T1 | SharedNoise vs 6种方法的多维对比 |
| T2 | 20+模型详情 + l_dd + h_dd + CKA + GQA ratio |
| T3 | E1受控实验: 4种共享模式×5种子×6噪声 |
| T4 | 训练同质化: checkpoints统计 |
| T5 | GQA修复: SN vs Random vs Full统计检验 |
| T6 | 下游任务: d_diff→performance预测 |
| T7 | 与2025-2026竞争论文的系统对比 |
| T8 | 计算预算 + 碳足迹 |
| T9 | 完整的统计量: 所有claim的CI, effect size, corrected p |
| T10 | 局限性 + 失败案例分析 |

---

## 六、执行计划

### Phase 1: 基础设施 (Day 1-2)
1. 修复CKA计算并验证 -> `fix_cka_v2.py`
2. 下载新模型: Llama-3.1-8B, Qwen3-8B, Gemma-3-12B, DeepSeek-V2-Lite -> `download_new_models.py`
3. 创建pip包骨架 -> `sharednoise/`

### Phase 2: 受控实验 + 理论 (Day 2-4)
4. E1a: 4种真实权重共享模式 -> `e1a_real_sharing.py`
5. E1b: 理论bound验证 -> `e1b_theory_bounds.py`
6. 数学derivation (本地完成)

### Phase 3: 大规模诊断 (Day 4-7)
7. E2a: CKA修复 + 多方法实现 -> `e2a_methods_comparison.py`
8. E2b: 20+模型评估 -> `e2b_large_eval.py`
9. E3a: Pythia checkpoints -> `e3a_pythia_homogenization.py`
10. E3b: 从头预训练追踪 -> `e3b_train_tracking.py`

### Phase 4: 修复 + 下游任务 (Day 7-12)
11. E4: Qwen3-8B GQA修复 -> `e4_qwen_repair.py`
12. E5a: GQA配置+下游任务 -> `e5a_downstream_gqa.py`
13. E5b: 跨模型预测 -> `e5b_cross_model_prediction.py`

### Phase 5: 整合 (Day 12-14)
14. E6: pip包 + 文档 + Colab -> `sharednoise/`
15. 写论文 + 生成所有figures/tables
16. 内部oral审稿 + 修改

---

## 七、可能需要租用的GPU

| 任务 | GPU | 时长 | 估计费用 |
|------|-----|------|---------|
| E2b 20+模型评估 | RTX 4090 | 3h | 已有 |
| E3a Pythia checkpoints | RTX 4090 | 2h | 已有 |
| E3b 从头预训练 | A100 80GB | 8h | ¥80 |
| E4 Qwen3-8B修复 | A100 80GB | 16h | ¥160 |
| E5 GQA下游任务 | A100 80GB | 6h | ¥60 |
| **新增总计** | | | **~¥300** |

---

## 八、风险与备选方案

| 风险 | 概率 | 影响 | 备选 |
|------|------|------|------|
| Qwen3-8B修复效果不显著 | 40% | 高 | 降级到SmolLM3-3B(更小,修复gap更大) |
| CKA修复后仍有问题 | 20% | 中 | 使用PWCCA+RBF CKA组合,不依赖单一CKA |
| 理论bound推导困难 | 30% | 中 | 改为empirical law + conjecture,强调实验验证 |
| 新模型下载/加载失败 | 25% | 中 | 使用更小的替代模型(Qwen2.5-1.5B等) |
| GPU租用失败/排队 | 15% | 低 | 优先使用已有4090完成所有≤7B模型实验 |

---

## 九、与竞争论文的关键差异化

1. **因果vs观察**: 我们是唯一提供因果(Pearl L2)诊断的 — Triangle/TAS/Deconfounded CKA都是L1或L1+
2. **诊断+修复闭环**: 竞争者仅诊断，我们闭合因果环
3. **GQA时代相关性**: GQA是2025-2026所有模型的标配，我们是第一个专门分析GQA耦合的因果工具
4. **训练同质化**: 训练使表征高度共线→掩盖权重共享效应，这是新发现
5. **开源工具**: pip install即可用，降低使用门槛

---

## Verification

1. 每个实验完成后跑`pytest`验证数值合理性
2. CKA值应在0.1-0.95范围(健康检查)
3. d_diff(CKA > 0.5)应显著>0
4. 所有统计量报告: mean±std, 95% CI, Cohen's d, corrected p
5. 修复实验: SN > Random with p<0.05
6. pip包: `pip install -e . && python -c "import sharednoise; sharednoise.diagnose('gpt2')"`
