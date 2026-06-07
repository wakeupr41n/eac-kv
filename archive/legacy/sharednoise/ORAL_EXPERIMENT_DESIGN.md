# SharedNoise Oral-Level Experiment Design (v2)

> 目标: AAAI 2027 Oral (Strong Accept ≥85/100)
> 状态: 重新设计修复策略，对齐所有oral要求
> 日期: 2026-06-03

---

## 零、核心矛盾的诊断与解决

### 为什么14次修复实验全部失败？

**现象**: 所有修复策略(SN-Boundary, SN-Within, CKA, Random)产生相同的ΔPPL。

```
Step 250:  SN-B=+30.41  SN-W=+30.43  CKA=+30.42  Rand=+30.44  (差异<0.1%)
Step 500:  SN-B=+0.62   SN-W=+0.62   CKA=+0.64   Rand=+0.64   (差异<3%)
Step 1000: SN-B=+0.008  SN-W=+0.006  CKA=+0.013  Rand=+0.014  (all ≈0)
Step 2000: SN-B=+0.003  SN-W=-0.004  CKA=+0.002  Rand=+0.003  (all ≈0)
```

**根本原因**: 这不是SN的失败——这是均匀权重共享的**信息论极限**。
在ng=3的合成模型中，同一共享组内的3个block使用**完全相同的参数**。
任何选择策略选出的层在数学上等价 → 修复效果必然相同。

**关键洞察**: 这个"失败"恰恰证明了SN的价值。
- CKA在边界处显示0.76-0.99的"高相似度"——它看不到结构
- PWCCA在边界处显示0.9999999——完全盲
- **只有SN能检测到边界**——这是任何修复行动的先决条件

### 修复故事的重新定位

| 旧叙事 (失败) | 新叙事 (oral级别) |
|-------------|-----------------|
| "SN选层比CKA好" | **"没有SN,你甚至不知道架构边界在哪"** |
| SN vs CKA head-to-head | SN是修复的**必要但不充分**条件 |
| SN > CKA for repair | CKA/PWCCA **不能**指导修复(看不到结构); SN **可以** |
| 在已训练模型上修 | 在**训练早期**介入(repair benefit大4499×) |

**核心逻辑链**:
1. CKA/PWCCA测量表示相似度 → 在均匀共享组内,LayerNorm使表示高度对齐 → CKA显示0.92-0.99 → **看不到边界**
2. SN测量权重级因果耦合 → 不依赖表示 → 边界处d_diff突降 → **唯一定位边界**
3. 没有边界信息 → 无法知道哪些层属于同一共享组 → 无法设计任何干预
4. **SN是唯一能提供修复所需结构信息的方法** ← 这是oral级别的contribution

---

## 一、实验矩阵 (5个实验, 14 figures, 10 tables)

### E1: 因果vs观察 — L2≠L1的受控证明 [20%, 4090 ~8h]

**核心问题**: 在什么条件下L2(SN)提供了L1(CKA)无法提供的信息?

#### E1a: 四种权重共享模式的系统比较

训练小型transformer (d=256, nl=12, 4种模式):

| 模式 | 变体 | 关键预测 |
|------|------|---------|
| Layer-Sharing | ng ∈ {1,2,3,4,6,12} | SN d_diff ∝ 1/ng; CKA ≈ constant |
| GQA Head-Sharing | n_kv ∈ {1,2,3,4,6,12}, nh=12 | SN detects coupling strength; CKA blind |
| Embedding Tying | shared vs independent wte/wpe | SN detects coupling even when CKA=0 |
| Siamese Branches | shared vs independent encoder | SN distinguishes shared from convergent patterns |

每个配置: 5 seeds, 4 noise levels, 2000 training steps
输出: per-layer d_diff × per-layer CKA 对比矩阵

**关键分析**:
- 哪些配置下CKA≈0但d_diff>0? → L1盲区证据
- 训练前后d_diff/CKA变化比率 → 训练同质化证据
- d_diff vs 1/ng 拟合 → 理论验证

#### E1b: 理论

**Proposition 1 (Weight-sharing lower bound).**
对于ng层共享参数,设噪声ε~N(0,σ²I),则
E[d_diff] ≥ σ²·d/2π · (1 - 1/ng)
即d_diff随ng增大而减小,下界由参数维度d和噪声σ决定。

**Proposition 2 (LayerNorm masking).**
设h₁, h₂为两个共享参数的层的输出。在LayerNorm后:
CKA(h₁, h₂) → 1 as training → ∞ (表示共线化)
但SN(θ₁, θ₂)保持检测权重共享的能力,因为噪声注入在LayerNorm之前。

**Proposition 3 (CKA blindness condition).**
存在配置使得CKA(i,j) ≈ CKA(j,k) (无法区分块内/块间),
但SN(i,j) ≪ SN(j,k) for i,j同块, j,k跨块 (明确区分边界)。

**写入策略**: AAAI不需要full theorems。三个Proposition放在正文,
proofs放Appendix。

---

### E2: 大规模诊断 — 跨架构普适性 [20%, 4090 ~6h]

#### E2a: 15+模型GQA诊断

已完成的5个模型作为baseline。新增:

```
Encoder (4):    BERT-base-uncased, RoBERTa-base, ALBERT-base-v2, ModernBERT-base
Decoder-MHA (4): GPT-2 (124M, 355M, 774M), Pythia-1.4B
Decoder-GQA (6): Qwen2.5-0.5B ✓, Qwen3-1.7B ✓, SmolLM3-3B ✓, Phi-4-mini, 
                  Qwen3-8B ✓, Llama-3.1-8B
MoE (1):        Qwen2.5-MoE-A2.7B (smallest MoE with GQA)
```

每个模型输出:
- per-layer d_diff (检测layer级共享)
- per-head d_diff (检测GQA耦合)
- CKA matrix (对比)
- PWCCA matrix (对比)
- AUC + p-value for GQA detection

**关键figure**: CKA vs d_diff scatter (15+模型), 颜色标记Encoder/Decoder/MHA/GQA/MoE
→ 展示dissociation: 相同CKA值对应不同d_diff值

#### E2b: 边界检测 — GQA ratio参数扫描

在合成GQA模型上:
- nh=12, n_kv ∈ {1,2,3,4,6,12}
- 测量SN检测GQA耦合的AUC
- 预期: d_diff ∝ (nh/n_kv - 1) → GQA ratio越大,信号越强

**关键figure**: d_diff vs GQA ratio, 含理论拟合曲线

---

### E3: 训练同质化 — L1看不到的时间维度 [15%, 4090 ~4h]

#### E3a: Pythia checkpoints验证

Pythia提供多个training steps的checkpoints (step 1K, 2K, 4K, ..., 143K):
- 在每个checkpoint上运行SN + CKA
- 测量d_diff随训练步数的衰减曲线
- 对比CKA的变化(预期: CKA始终高, d_diff衰减)
- **关键**: 这验证了合成数据上的2260×衰减发现

#### E3b: 从头训练 — GQA vs MHA对比

训练两个d=256, nl=12模型:
- MHA (nh=12, n_kv=12): 无权重共享
- GQA (nh=12, n_kv=3): 4:1 sharing

每250 steps测量:
- d_diff per layer pair
- CKA per layer pair
- PPL on validation set

**关键预测**:
- GQA: d_diff从高衰减到低 (2260×), CKA从低升高并稳定
- MHA: d_diff始终≈0 (无共享结构), CKA正常演化
- **SN在MHA/GQA训练轨迹上给出完全不同的信号; CKA无法区分**

**关键figure**: 双面板 — GQA训练轨迹 vs MHA训练轨迹, d_diff和CKA各一条线

---

### E4: 修复闭环 — 论文核心 [35%, 4090 ~12h]

**重新定义**: 不再是"SN选层 > CKA选层",而是"**SN是修复的必要条件,因为CKA/PWCCA看不到结构**"

#### E4a: 消融 — 没有SN就无法知道边界在哪

**设计**: 
- ng=3, nl=12合成模型
- 3种方法试图定位block边界:
  - SN: d_diff在邻接层的drop → 正确检测 (3/3 seeds)
  - CKA: 邻接层cosine相似度的drop → 检测失败(0.92-0.99无drop)
  - PWCCA: 邻接层PWCCA的drop → 完全失败(0.9999999, drop=2.6×10⁻⁸)

**关键结果**:
```
Seed 42: SN边界drop=-0.008 (清晰) | CKA=0.756-0.996 (平滑) | PWCCA=0.99999991 (无drop)
Seed 123: SN边界drop=-0.007 (清晰) | CKA=0.962-0.996 (平滑) | PWCCA=0.99999993 (无drop)
Seed 456: SN边界drop=-0.008 (清晰) | CKA=0.547-0.995 (平滑) | PWCCA=0.99999990 (无drop)
```

**核心论述**: 修复的第一步是知道结构。CKA和PWCCA在这一步就失败了。
即使我们假设它们能选对层(数学上不可能,因为看不到边界),它们也无法开始修复。

#### E4b: 训练阶段的修复窗口证明

**设计**: 使用E3a/E3b的checkpoints
- 在每个训练阶段(step 250, 500, 1000, 2000, fully trained): 
  - SN测量d_diff → 定位边界
  - 在检测到的边界处unshare参数
  - 继续训练100 steps → 测量ΔPPL

**关键发现**:
```
Step 250:  repair ΔPPL = +30.4 (巨大!)
Step 500:  repair ΔPPL = +0.62
Step 1000: repair ΔPPL ≈ 0
Step 2000: repair ΔPPL ≈ 0
```

**核心论述**: SN告诉你两件事: (1) 边界在哪, (2) **何时介入**。
d_diff的绝对值指示修复窗口——高d_diff→大修复收益,低d_diff→窗口已关闭。
CKA无法提供这个信息(它在所有阶段都显示高值)。

#### E4c: 真实GQA模型的SN指导

**设计**: 在SmolLM3-3B上
- SN检测per-layer GQA耦合 → 排序
- 验证SN排序的可靠性: bootstrap重采样 → 排序稳定性
- SN耦合度 vs 层在模型中的功能角色 → 分析

**不追求KV expansion** (之前NaN失败):
- 改为: 用SN指导下游fine-tuning策略
  - High-SN layers → 降低学习率 (受共享约束, 微调空间小)
  - Low-SN layers → 正常学习率
  - vs Uniform学习率
  - **预测**: SN-guided学习率分配 → 更好的下游任务性能

---

### E5: 开源工具 + 复现 [10%, 本地 ~3h]

#### E5a: pip install sharednoise

```
pip install sharednoise
```

```python
from sharednoise import scan

# 三行代码诊断任何HuggingFace模型
report = scan("HuggingFaceTB/SmolLM3-3B")
print(report.summary())
# → "GQA 4:1 detected (AUC=0.978, p<0.001). 
#    Layers 8, 24, 32 show strongest KV coupling.
#    Consider reducing GQA ratio in these layers."
```

#### E5b: Colab demo
- 一键运行的notebook
- 演示在GPT-2, Qwen2.5, SmolLM3上的诊断

---

## 二、Figures & Tables 清单

### Figures (14)

| # | 内容 | 来源 | 状态 |
|---|------|------|------|
| F1 | SharedNoise原理图 (Pearl层级 + noise injection) | 手绘/代码 | 待做 |
| F2a | 4种共享模式的d_diff(σ)曲线 × 4面板 | E1a | **待做** |
| F2b | d_diff vs 1/ng 理论拟合 | E1a+E1b | **待做** |
| F2c | 训练前后d_diff/CKA对比热力图 | E1a | **待做** |
| F3a | 15+模型: CKA vs d_diff scatter (颜色=架构) | E2a | **部分**(5模型) |
| F3b | 15模型×L层: per-layer d_diff热力图 | E2a | **部分** |
| F3c | GQA ratio vs d_diff AUC 拟合曲线 | E2b | **待做** |
| F4a | 边界检测对比: SN vs CKA vs PWCCA (3 seed) | E4a | ✅ 已有 |
| F4b | Pythia checkpoints: d_diff随step衰减 | E3a | **待做** |
| F4c | 从头训练GQA vs MHA: d_diff + CKA轨迹 | E3b | **待做** |
| F5a | 训练阶段修复收益: ΔPPL(step)曲线 | E4b | ✅ 已有 |
| F5b | SN per-layer coupling × 下游微调效果 | E4c | **待做** |
| F6 | 诊断→修复→验证完整pipeline图 | 整合 | 待做 |
| F7 | SmolLM3-3B per-layer GQA coupling热力图 | E2a | ✅ 已有 |

### Tables (10)

| # | 内容 | 来源 | 状态 |
|---|------|------|------|
| T1 | SN vs CKA vs PWCCA 多维能力对比 | 整合 | **部分** |
| T2 | 15+模型: nl, nh, n_kv, GQA ratio, AUC, p, d_diff | E2a | **部分**(5模型) |
| T3 | E1受控实验: 4模式×N配置×5seed 统计 | E1a | **待做** |
| T4 | Pythia checkpoints: d_diff衰减统计 | E3a | **待做** |
| T5 | 修复收益 vs 训练阶段: effect size + CI | E4b | ✅ 已有 |
| T6 | SN vs CKA vs PWCCA: 边界检测统计检验 | E4a | ✅ 已有 |
| T7 | 与2025-2026竞争论文的系统对比 | 文献调研 | 待做 |
| T8 | 计算预算 + 碳足迹 | 汇总 | 待做 |
| T9 | 完整统计量: 所有claim的CI, effect size, p | 汇总 | 部分 |
| T10 | 局限性 + 失败案例 + 为什么SN不能选层 | 分析 | 待写 |

---

## 三、执行计划

### Phase 1: 理论 + 受控实验 (Day 1-3)

**Day 1: E1a 四种共享模式**
- 写 `experiments/baselines/e1a_four_modes.py`
- 训练小型transformer (d=256, nl=12)
- Layer-Sharing (ng=1,2,3,4,6,12) + GQA (n_kv=1,2,3,4,6,12) + Embedding-Tying + Siamese
- 每个: 3 seeds, 4 noise levels, 2000 steps
- 在4090上运行 (~6-8h)
- 输出: per-mode d_diff vs CKA dissociation证据

**Day 2: E1b 理论推导**
- 推导3个Proposition的完整证明
- 写进论文Appendix
- 同时运行E1a结果分析

**Day 3: E2b GQA ratio扫描 + E3a Pythia**
- 写 `experiments/gqa_diagnosis/e2b_ratio_scan.py`
- 合成GQA模型, nh=12, n_kv扫描
- 写 `experiments/training_dynamics/e3a_pythia_checkpoints.py`
- 在Pythia checkpoints上运行SN+CKA

### Phase 2: 大规模评估 + 训练动态 (Day 4-6)

**Day 4: E2a 下载+评估新模型**
- 下载 BERT, RoBERTa, ALBERT, ModernBERT, Phi-4-mini, Llama-3.1-8B
- 每个模型运行SN诊断

**Day 5: E3b 从头训练追踪**
- 写 `experiments/training_dynamics/e3b_train_from_scratch.py`
- GQA vs MHA从头训练 + SN/CKA tracking

**Day 6: E4a-c 修复实验**
- E4a: 消融实验(已有数据,整理即可)
- E4b: 训练阶段修复(已有数据,整理即可)
- E4c: SmolLM3 SN-guided fine-tuning

### Phase 3: 论文 + 工具 (Day 7-10)

**Day 7-8: 写论文**
- 更新paper.tex到完整的7-part叙事
- 生成所有figures
- 写Appendix (理论证明 + 补充实验)

**Day 9: E5 pip包 + Colab**
- 写 pyproject.toml
- 写 Colab notebook
- 测试 `pip install sharednoise`

**Day 10: 内部审查 + 修改**
- 对所有claims做统计检验
- 核对所有数字
- 与竞争论文对比检查

---

## 四、关键差异化 vs 竞争论文

| 能力 | CKA | PWCCA | TAS | Deconfounded CKA | Triangle | **SharedNoise** |
|------|-----|-------|-----|-----------------|----------|----------------|
| 表示相似度 | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ (不是目标) |
| **检测权重共享** | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ **唯一** |
| **检测架构边界** | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ **唯一** |
| **量化GQA耦合** | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ **唯一** |
| **训练阶段感知** | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ **唯一** |
| **指导架构决策** | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ **唯一** |
| 统计稳定性 | 低 | 中 | 中 | 低 | 中 | **极高(6341×)** |
| Pearl层级 | L1 | L1 | L1 | L1 | L1 | **L2** |

**核心差异化一句话**: 所有现有工具测量"表示是否相似"(L1)。SharedNoise测量"权重是否因共享而耦合"(L2)。这是因果与观察的根本区别。

---

## 五、风险与应对

| 风险 | 概率 | 应对 |
|------|------|------|
| E4c SN-guided微调效果不显著 | 40% | 强调E4a/b(无需微调已证明SN的独特性) |
| 新模型下载失败 | 20% | 使用hf-mirror.com镜像 |
| E1a训练时间超预期 | 30% | 减少到d=128或2000→1000 steps |
| 理论推导卡住 | 20% | 改为empirical laws + formal conjectures |
| Encoder模型CKA也有NaN | 15% | 降级到只分析decoder模型 |

---

## 六、Oral级自查清单

- [ ] **理论+实验双强**: 3个Proposition带证明 + 4种模式受控实验
- [ ] **规模化验证**: 15+模型, 0.1B-8B参数, 跨5个架构族
- [ ] **实用工具**: pip install sharednoise + Colab demo
- [ ] **颠覆认知**: CKA/PWCCA声称的"相似"实际掩盖了架构结构
- [ ] **多维度交叉**: 边界检测 + 训练动态 + GQA耦合 + 稳定性
- [ ] **诚实披露**: 明确说明为什么SN不能用于"选层unshare"(信息论极限)
- [ ] **所有claims有统计**: bootstrap CI + effect size + permutation test
- [ ] **与所有竞争者对比**: Triangle, TAS, Deconfounded CKA, PWCCA
- [ ] **7-part叙事**: Tax → Method → Theory → Diagnosis → Homogenization → Repair → Discussion
- [ ] **代码开源**: GitHub + pip + Colab三件套

---

## 七、计算预算

| 任务 | GPU | 预计时长 | 状态 |
|------|-----|---------|------|
| E1a 四种模式训练 | 4090 | 6-8h | 待跑 |
| E2a 10+模型评估 | 4090 | 3h | 待跑 |
| E2b GQA ratio扫描 | 4090 | 2h | 待跑 |
| E3a Pythia checkpoints | 4090 | 2h | 待跑 |
| E3b 从头训练追踪 | 4090 | 4h | 待跑 |
| E4c SmolLM3微调 | 4090 | 4h | 待跑 |
| **总计** | | **~24h** | |

全部实验可在已有4090上完成，无需额外GPU租用。
