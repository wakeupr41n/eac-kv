# ICLR 2027 Oral Implementation Plan

> 论文: Causal Diagnosis and Topological Repair of Representational Collapse in Multi-Particle Latent Reasoning
> 目标: ICLR 2027 Oral (Acceptance ~1.2%)
> 日期: 2026-06-04

---

## 核心叙事线

```
诊断 (SharedNoise)  →  理解 (Theorem 1-2)  →  修复 (Bottleneck Topology)
```

1. **问题**: 多粒子隐推理系统中，对称通信导致表征坍缩——所有粒子收敛到相同表征
2. **诊断**: SharedNoise 的 L2 因果干预检测到现有方法(CKA/PWCCA/GCS)盲视的坍缩信号
3. **机制**: 对称通信→对称梯度→坍缩(Theorem 1)；非对称通信→保持多样性(Theorem 2)
4. **修复**: 用瓶颈通信替换对称 attention，SN 指导最优瓶颈维度选择
5. **验证**: GSM8K/PROSQA 推理任务上，瓶颈通信 > 无通信 > 对称通信

---

## 实验矩阵

### Phase 1: 合成受控实验 (本地/4090 ~1天)
- [ ] A1: 梯度对称性验证
- [ ] A2: 坍缩动力学 O(1/t) 
- [ ] A3: 瓶颈 U 型曲线
- [ ] A4: 非对称通信消融 (5种拓扑)
- [ ] A5: K 粒子数 scaling
- [ ] A6: CT 频率控制

### Phase 2: SN 粒子坍缩诊断 (4090 ~1天)
- [ ] 在多粒子模型训练各阶段注入 SN
- [ ] 测量粒子间 d_diff vs CKA
- [ ] 对比 CT/NoCT/Bottleneck 三种模式
- [ ] SN 坍缩信号 vs 表征分化度的相关性

### Phase 3: GPT-2 规模验证 (4090 ~3天)
- [ ] GPT-2-small (124M) + K=4 粒子
- [ ] CT / NoCT / Bottleneck(m=64) / Bottleneck(m=128)
- [ ] 每 500 steps: loss, dissimilarity, d_diff, linear probe
- [ ] 预期: Bottleneck 分化度 > NoCT > CT

### Phase 4: 推理任务评估 (4090 ~1天)
- [ ] GSM8K 子集 (200题)
- [ ] PROSQA (500题 DAG 规划)
- [ ] 对比: CT / NoCT / Bottleneck / SN-Repair
- [ ] 指标: accuracy, token efficiency

### Phase 5: 论文撰写 + 内部评审 (本地 ~3天)
- [ ] 生成所有 figures
- [ ] 写 paper.tex
- [ ] 独立 agent 模拟评审
- [ ] 根据反馈迭代修改

---

## 计算预算

| Phase | GPU | 时间 | 
|-------|-----|------|
| Phase 1-2 | CPU/4090 | 1.5天 |
| Phase 3 | 4090 | 2.5天 |
| Phase 4 | 4090 | 0.5天 |
| Phase 5 | 本地 | 3天 |
| **总计** | | **~7天** |

---

## 论文结构 (ICLR 格式, 9页正文)

1. Introduction (1页)
2. Related Work (0.5页)  
3. Preliminaries: Multi-Particle Latent Reasoning (0.5页)
4. Theory: Symmetry → Collapse (1页)
   - Theorem 1: Symmetric CT causes exponential collapse
   - Theorem 2: Asymmetric communication preserves diversity
   - Corollary: Optimal bottleneck dimension
5. Method: SharedNoise Diagnosis (1页)
   - Pearl L2 intervention
   - d_diff metric
   - SN protocol for particle systems
6. Experiments (3页)
   - §6.1 Synthetic: Collapse verification (A1-A6)
   - §6.2 SN Diagnosis: Detecting collapse signals
   - §6.3 GPT-2 Scale: Real model verification
   - §6.4 Downstream: GSM8K/PROSQA reasoning
7. Discussion & Conclusion (1页)

---

## 与现有 SharedNoise 实验的整合

已有的高质量结果可以直接用于论文：
- E5: SN vs CKA vs GCS 边界检测 (SN唯一正确)
- E3b: GQA 训练动态 (训练使耦合增加 3.3×)
- 真实模型 GQA 诊断 (5模型跨架构)
- E4 修复实验 (作为"修复窗口"的实证)

这些为论文提供了"SN 是可靠诊断工具"的独立验证。
