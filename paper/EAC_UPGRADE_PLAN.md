# EAC Upgrade Plan: Diagnostic → Method

> 2026-07-04 领域调研 + 升级路线
> 给合作者的实验分工说明

---

## 1. 竞争格局 (2026 H1)

KV cache 压缩领域在 2026 上半年快速演进。以下六篇代表性工作全部在做**非均匀、自适应分配**：

### 1.1 CARE — ICLR 2026
- **全称**: Covariance-Aware and Rank-Enhanced Decomposition for MLA
- **链接**: arXiv 2603.17946
- **做法**: 将 GQA 转为 MLA，三步 pipeline：(i) activation-preserving SVD（在激活空间而非权重空间做 SVD），(ii) adjusted-rank allocation（不同层不同 rank），(iii) KV-parity mapping。需要 short healing fine-tune 恢复精度。
- **关键数字**: Qwen3-4B/30B + Llama-3.1-8B/70B；one-shot perplexity 降低 215x；healing 后完全恢复。
- **与 EAC 关系**: 已发表最强 baseline。EAC 的 cross_method bridge 就是和 CARE 做对比。CARE 的 rank allocation 是 uniform 的改进版，但本质上仍是用 activation PCA 做 proxy，不是直接用编辑本身。

### 1.2 KVSculpt — arXiv 2026.03
- **全称**: KV Cache Compression as Distillation
- **链接**: arXiv 2603.27819
- **做法**: 将 KV cache 压缩视为蒸馏——不选择/合并原始 KV pairs，而是优化一组无约束的新 KV pairs 来匹配原始注意力行为。Keys 用 L-BFGS 优化，values 闭式求解。**有 adaptive budget allocation**：pilot 压缩测量 per-layer/per-head 难度，据此重分配预算。
- **关键数字**: Qwen2.5-1.5B-Instruct, 2048-token; KL 降低 3.5-4.1x vs Select+Fit；adaptive allocation 额外 1.3x KL 降低。
- **与 EAC 关系**: KVSculpt 的 "pilot compression run to measure difficulty" 和 EAC 的 "local edit scan" 思路相近。但 KVSculpt 的 pilot 测的是优化难度（MSE），EAC 测的是编辑后的质量损失（NLL/KL）——后者更直接对应最终目标。

### 1.3 ReasonAlloc — arXiv 2026.06
- **全称**: Hierarchical Decoding-Time KV Cache Budget Allocation for Reasoning Models
- **链接**: arXiv 2606.11164
- **做法**: 两层分配——(i) 离线层级别 "Reasoning Wave" 预分配（发现推理模型的 KV 需求呈非线性波浪形），(ii) 在线 head 级别动态路由。即插即用，可包装任何 token eviction 策略。
- **关键数字**: MATH-500, AIME 2024; DeepSeek-R1-Distill-Llama-8B/Qwen-14B; 小 budget (128-512 tokens) 下收益最大。
- **与 EAC 关系**: ReasonAlloc 的离线层校准和 EAC 的 scan 是同类操作。但 ReasonAlloc 测的是 attention mass 的累积分布，EAC 测的是编辑后的 NLL delta——EAC 的信号更直接。

### 1.4 EntropyInfer — arXiv 2026.06
- **全称**: Entropy-Guided Adaptive Inference for Long-Context LLMs
- **链接**: arXiv 2606.09508
- **做法**: 根据注意力熵将 head 分为 Rigid（熵近零）和 Dynamic（熵波动大）两类，自适应分配 prefill 计算和 decoding KV cache。分类是 context-dependent 的。
- **关键数字**: Llama/Qwen/openPangu; 100K+ tokens 下 2.39x 端到端加速。
- **与 EAC 关系**: 注意力熵是 EAC 的 baseline 之一（$\rho=0.14$）。EntropyInfer 的成功说明熵在 token 级别有用，但在 head/layer 级别的编辑预测上弱。

### 1.5 STAR-KV — arXiv 2026.06
- **全称**: Low-Rank KV Cache Compression via Soft Thresholding for Adaptive Rank Control
- **链接**: arXiv 2606.08382
- **做法**: 可微分阈值机制做 per-head/per-block 的最优 rank 选择 + 混合低秩分解（K 和 V 用不同策略）+ 低秩感知混合精度量化。
- **关键数字**: 多模型多 benchmark; 最高 75% KV 压缩。
- **与 EAC 关系**: 纯低秩方向。和 CARE 类似，核心在分解策略而非分配策略。

### 1.6 GQLA — arXiv 2026.05
- **全称**: Group-Query Latent Attention for Hardware-Adaptive LLM Decoding
- **链接**: arXiv 2605.15250
- **做法**: MLA 的硬件自适应变体。权重同时支持 MQA-absorb（H100）和 GQA（H20）两条解码路径，无需 retrain。附带 TransGQLA 转换工具。
- **与 EAC 关系**: 硬件/架构协同设计方向。和 EAC 的分配问题互补。

---

## 2. EAC 的差异化定位

### 2.1 所有竞争者的共同模式

CARE、KVSculpt、ReasonAlloc、EntropyInfer、STAR-KV 都在用 **proxy** 来决定分配：

| 方法 | Proxy |
|------|-------|
| CARE | activation PCA reconstruction error |
| KVSculpt | pilot optimization MSE |
| ReasonAlloc | attention mass cumulative distribution |
| EntropyInfer | attention entropy |
| STAR-KV | differentiable threshold on rank |

Proxy 的问题是：**它测量的和你最终做的事不是同一个操作**。你说这一层需要更多 rank，但你分配 rank 的依据是重建误差，不是 rank 压缩后的质量损失。

### 2.2 EAC 的核心差异

EAC 不用 proxy。EAC 做的是：**直接应用候选编辑，测量局部质量损失，按边际成本分配**。

这就是 edit-alignment principle：诊断操作 = 最终编辑操作。

在概念层面，这比所有 proxy-based 方法强。但当前 paper 把它描述成 "diagnostic"——这是自降身价。

### 2.3 重新定位

**EAC 不应该叫 diagnostic framework。EAC 是一个 allocation method。**

更准确地说，EAC 是一个 **edit-aligned meta-allocator**：
- 给定任意 KV 编辑族（head-drop, rank-compress, depth-reuse, ...）
- 通过局部试编辑（scan）测量每个候选编辑的质量成本
- 贪心分配 KV 容量预算以最小化总质量损失
- 分配结果是一次性的，收益在所有后续推理中累积

**一句话**: "Apply the edit locally to decide where to apply it globally."

---

## 3. 从当前 paper 到 method paper 的升级路线

### 3.1 定性改动

| 当前 | 应改为 |
|------|--------|
| "diagnostic method" | "allocation method" |
| "diagnostic validity" | "allocation optimality" |
| "predict degradation" | "minimize degradation under budget" |
| SharedNoise 负样本专节讨论 | 砍掉，这是前一篇 paper 的内容 |
| token-budget 负结果 | 砍掉或移到 appendix |
| "This paper is not a new KV compression system" | **删除这句话** |
| 文章标题含 "Predict" | 应含 "Allocate" 或 "Optimize" |

### 3.2 定量改动 — 必做实验

#### P0: 下游任务评估
- **现状**: 仅 heldout NLL
- **目标**: LongBench（已有多任务脚本）+ NIAH（已有脚本）
- **验证点**: EAC 的 NLL 降低是否转化为 QA/摘要/NIAH 准确率提升
- **已有基础**: `experiments/capacity/scan_longbench.py`, `experiments/capacity/eval_longbench.py`, NIAH 对应脚本
- **工作量**: 跑实验 + 写结果（代码已完成）

#### P0: 正面对比 SOTA allocator
- **现状**: 主要 baseline 是 entropy/norm/covariance 等弱基线
- **目标**: 对比 KVSculpt 的 adaptive allocation、ReasonAlloc 的 Reasoning Wave、CARE 的 adjusted-rank
- **方式**: 在相同模型 + 相同编辑族 + 相同 budget 下比较
- **已有基础**: cross_method bridge 已证明 EAC 和 CARE 在 rank-compress 上相关
- **工作量**: 中（需要复现或调用对方方法）

#### P1: System-level 收益
- **现状**: 只有 NLL delta 数字
- **目标**: throughput (tokens/s)、latency (ms/token)、memory (GB) 的 wall-clock 测量
- **方式**: 在 A100/H100 上测 EAC 分配的推理效率 vs uniform vs SOTA allocator
- **已有基础**: 需要新建 benchmark 脚本
- **工作量**: 中

#### P1: LLaMA/MHA 大模型
- **现状**: MHA 控制仅有 Pythia-160M/1B
- **目标**: LLaMA-3-8B (GQA), LLaMA-2-7B (MHA) 级别
- **验证点**: 编辑对齐是否架构无关
- **工作量**: 低（`src/eac/measure.py` 已支持多模型加载）

### 3.3 建议砍掉的内容

| 内容 | 理由 |
|------|------|
| SharedNoise 作为负样本的大段讨论 | 这是前一篇 paper，分散注意力 |
| Token-budget 负结果 | 你自己说了是负的，别放进正文 |
| "diagnostic" 措辞 | 全部替换为 "allocation method" |
| Proposition 的 "future full version" | 要么补证明要么删引用 |
| $\rho<0.15$ 基线大段批评 | 审稿人知道这些弱，不需要花一页证明 |

### 3.4 建议强化的内容

| 内容 | 理由 |
|------|------|
| cross_method bridge (CARE 对比) | 这是最有力的外部验证，从 8 个点扩到全层 |
| Failure mode analysis | 当前的分析其实很好，保持 |
| 分配效率 vs 校准效率的区分 | 当前有提及但不够突出 |
| 为什么 proxy 必然不足（理论论证） | 可以写成简单的 proposition |

---

## 4. 建议的新标题

当前: *"Edit-Aligned Capacity Curves: Local Edit Interventions Predict Global KV Compression Safety"*

候选:
1. **"Edit-Aligned Allocation: Optimal KV Capacity Budgets via Local Edit Scanning"**
2. **"Scan Locally, Allocate Globally: Edit-Aligned Capacity Allocation for KV Cache Compression"**
3. **"Don't Guess, Edit: Local Interventions for Globally Optimal KV Capacity Allocation"**

推荐 2 或 1。

---

## 5. 实验分工建议

### 合作者 A（GPU 资源充足）
- [ ] P0: LongBench 多任务 EAC scan + eval（Qwen3-8B, Mistral-7B）
- [ ] P0: NIAH EAC scan + eval（同上）
- [ ] P1: System throughput/latency benchmark
- [ ] P1: LLaMA-3-8B 全实验

### 合作者 B（分析 + 写作）
- [ ] P0: 汇总 LongBench/NIAH 结果 + 画图
- [ ] P0: 复现 KVSculpt adaptive allocation 作为 baseline
- [ ] 重写 paper：diagnostic → method
- [ ] 更新所有 figures（加入下游任务结果）

### 你（架构 + 核心方法）
- [ ] cross_method bridge 扩展到全层 + 多 rank
- [ ] 理论分析：为什么 edit-aligned allocation 在 additive approximation 下是最优的
- [ ] 提供所有 baseline 的 scan JSON 给合作者

---

## 6. 目标会议与时间线

| 会议 | 截稿 | 可行性 |
|------|------|--------|
| NeurIPS 2026 | ~2026.05 (已过) | — |
| ICML 2027 | ~2027.01 | 时间充裕 |
| ICLR 2027 | ~2026.09 | 紧张但可行 |
| AAAI 2027 | ~2026.08 | 紧张但可行 |

建议以 ICLR 2027 或 ICML 2027 为目标。
