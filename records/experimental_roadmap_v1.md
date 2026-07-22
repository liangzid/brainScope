# 实验路线图 v1: MoE 认知脑区 — 发现、勘定、应用

> **Status**: Planning — 待团长确认后执行
> **Date**: 2026-07-20
> **Target venue**: Nature Communications
> **Paper narrative**: 发现 LLM 脑区 → 勘定 LLM 脑区 → 应用 LLM 脑区

---

## 0. 论文叙事弧线

```
Act 1: DISCOVERY ─── Qwen内部表征编码了与人类一致的认知维度
        │            (hidden state probing + expert attribution, 4 datasets)
        ▼
Act 2: CHARACTERIZATION ─── 大规模勘定：9388条叙事→脑区图谱
        │            (selectivity maps + co-occurrence + community detection + Sankey)
        ▼
Act 3: APPLICATION ─── 四个case study证明脑区分析的实用价值
        │            (steering, cross-model, safety, downstream tasks)
        ▼
      [Nature Communications, ~7 figures, ~4 tables]
```

---

## 1. Act 1: Discovery — Qwen内部表征编码人类认知维度

### 1.1 核心设计原则

- **不绕弯**: 直接用待研究的 MoE 模型 (Qwen3.6-35B-A3B) 在新数据集上提取内部信号，与人类标签做相关。DeepSeek-V4-Flash 仅用于 benchmark 构建 (Act 2)，不参与 Act 1。
- **双重信号互相印证**: hidden state probing (表征层面) + expert attribution (路由层面)
- **between-item 分析**: 每个 item → 一个聚合表征 → 一个 human label。大 N 弥补短文本噪声。

### 1.2 现状

| 已有 | 不足 |
|------|------|
| Miao2025: Qwen routing entropy/margin 与人类 ToM/social 评分在 within-narrative 层面显著相关 (max \|r\|=0.665, p=3.2×10⁻⁸) | n=72太小，仅 social/ToM 两维，单一数据集 |
| Miao2025: StdMoE 跨模型复现 (routing方向相反，效应同样显著) | 仅 routing-level 信号，未触及 hidden state 表征 |

### 1.3 新设计: Hidden State Probing + Expert Attribution

**三个候选数据集**:

| 数据集 | 文本粒度 | 人类标签 | N | 覆盖认知域 |
|--------|---------|---------|:--:|-----------|
| **Social Chemistry 101** | rule-of-thumb (~15词) | 6 moral dims (care, fairness, loyalty, authority, sanctity, purity) 连续评分 | ~292K | moral |
| **GoEmotions** | Reddit comment (~30词) | 28 emotion categories | 58K | emotion |
| **Moral Foundations Twitter Corpus** | tweet (~20词) | 5 moral foundations 类别标签 | 35K | moral |

**Step 1: Hidden State Probing**

对每个 item → Qwen forward pass → 提取每层 residual stream hidden state (last token 或 mean pool) → Ridge regression: hidden_state(L) → human_label → 5-fold CV, report per-layer probing r。

产出: Per-layer probing curve — 认知信息在哪一层进入表征？与 Experiment C 的 layer-wise selectivity 对比。

**Step 2: Expert Contribution Attribution**

对 probing r 最强的层 → 分解 MoE 输出: Δhidden = Σ_i (g_i × E_i(x)) → 每个 expert 的输出在 probing direction 上的投影 → 排名。

产出: Per-expert probing contribution 排名。

**Step 3: 与 Selectivity Maps 交叉验证**

Spearman rank correlation between: (A) Expert ranking by probing contribution (Step 2) vs (B) Expert ranking by selectivity Spearman r (Experiment A, benchmark线)。

高 rank correlation → 两套完全独立的分析路径收敛到同一批 experts。比单个 p-value 更强。

**Step 4: Miao2025 作为 within-narrative 对照**

Miao2025 保持原有 routing-level within-narrative 分析: between-item probing (粗粒度, 大N) + within-narrative routing (细粒度, 小N) = 互补。

### 1.4 Prong B: fMRI 神经编码

| 数据集 | 说明 | N | 模态 |
|--------|------|:---:|------|
| **Narratives fMRI (LeBel et al. 2023)** | OpenNeuro ds003020, 27 stories, 8 subjects × 5 sessions, 370 min naturalistic listening | 8 subjects | fMRI |

**方法1: Voxel-wise encoding model**

对每个 voxel → 训练 ridge regression: LLM layer-wise hidden states → BOLD response → 报告 per-voxel prediction r → 映射到脑区 → 检查 cognitive-dimension-selective experts 的 hidden state 是否预测对应人脑网络 (如 social → mPFC/TPJ, emotion → amygdala/insula)。

**方法2: Representational Similarity Analysis (RSA)**

计算 LLM hidden state 的 RDM (Representational Dissimilarity Matrix) vs fMRI 的 RDM → Mantel test / second-order correlation → 检查不同认知维度的表征相似性结构在 LLM 和人脑之间是否一致。

### 1.5 Act 1 交付物

| # | 物品 | 内容 |
|---|------|------|
| Fig 1a | Per-layer probing curves | 3 datasets, probing r per layer per cognitive domain |
| Fig 1b | Expert attribution vs selectivity | probing-contribution rank vs Spearman r rank scatter |
| Fig 1c | fMRI encoding | voxel-wise prediction map + RSA |
| Table 1 | Multi-dataset probing summary | 4 datasets × per cognitive domain, best-layer probing r |
| Supp Fig S1 | Per-dataset probing detail | 每个 dataset 的 full per-layer probing curves

---

## 2. Act 2: Characterization — 大规模脑区勘定

### 2.1 现状

| 已有 | 不足 |
|------|------|
| Selectivity maps (31 dims × 40 layers × 256 experts) | 仅 Spearman r，无因果性 |
| Co-occurrence + community detection + Sankey | 社区检测用的是 KMeans on selectivity profiles，非真正的图社区检测 |
| Token trajectory traces (4 dims) | 仅 qualitative |
| LLM annotation validation (Experiment D) | validate_annotations.py 已跑通但部分分析待确认 |

### 2.2 需要补充的分析

**因果验证 (Causality gap — 必须填)**:

| 分析 | 方法 | 优先级 |
|------|------|:--:|
| **Shuffle control** | 逐层随机打乱 expert ID → 重跑 selectivity maps + community detection → 原结构是否消失？ | **P0** |
| **Gradient-based validation** | 对 benchmark 样本用 linear probe: ∇(dim_score) / ∇(expert_activation) vs Spearman r 的 rank correlation | **P0** |
| **Ablation lite** | 对 top-3 selective experts per dimension 做 zero-ablation → 观察该维度 classification score 的变化 | **P1** |

**社区检测方法改进**:

当前 `communities.py` 用的是 category-first assignment + KMeans sub-clustering，不是真正的图社区检测。研究计划中提到的 overlapping community detection（OSLOM, BigClam, 或 fuzzy Louvain）应该实现至少一种，与当前方法做对比。

### 2.3 Act 2 交付物

| # | 物品 | 内容 | 状态 |
|---|------|------|:--:|
| Fig 2 | Main Sankey + selectivity summary | 全模型脑区图谱 (community-block Sankey) + top selective experts table | ✅ 已有草稿 |
| Fig 3 | Validation analyses | Shuffle control + gradient validation + ablation results (2-3 panels) | ❌ 需新建 |
| Supp Fig S2-S7 | 6 per-category detail Sankeys | 每个认知类别的子维度 detail Sankey | ✅ 已有 |

---

## 3. Act 3: Application — 四个 Case Study

### Case 1: Controlled Text Generation via Brain Region Steering

**核心问题**: 对识别出的脑区做 causal intervention，能否按预期方向改变生成文本的认知属性？

**实验设计**:
1. 选取 3-4 个认知维度 (social_presence, factual_density, tom_deception, joy)
2. 对每个维度，选取 top-10 selective experts 作为 intervention targets
3. **Activation patching**: 在生成过程中，将目标 experts 的激活值做 ±2σ shift
4. 生成 200 个文本 continuation (prompt: 50 个 neutral story openings)
5. 用 DeepSeek-V4-Flash 独立评分生成文本的各认知维度
6. 报告: intervention direction vs generated text score change (effect size + significance)

**预期产出**: Figure 4 — Steering results (bar chart: dimension score change under boost/suppress, with example generated texts)

**成功标准**: 至少 2/4 target dimensions 在正确的方向上显著变化 (p<0.01, d>0.5)

---

### Case 2: Cross-Architecture Brain Region Conservation

**核心问题**: 认知脑区是特定模型的 idiosyncrasy，还是 MoE 架构的普适现象？

**实验设计**:
1. 在 3 个额外 MoE 模型上跑完整 pipeline:
   - DeepSeek-V3 (或者能拿到的 DeepSeek MoE variant)
   - Mixtral 8×7B (或 8×22B)
   - DBRX (fine-grained MoE, 132B)
2. 每个模型: 对 benchmark 9388 条数据提取 routing → 计算 selectivity maps → community detection
3. 跨模型比较:
   - 脑区拓扑相似度 (层间共现模式的 cross-model correlation)
   - 同一认知维度的 selective experts 在层深度上的分布是否一致
   - 是否存在 "core conserved regions" (跨模型高一致性的脑区) vs "model-specific regions"

**预期产出**: Figure 5 — Cross-model comparison (conservation heatmap + per-dimension layer distribution overlay)

**注意**: 这个 case 的计算量很大 (4个模型 × 9388条 × routing extraction)。可以考虑:
- 先在 1000 条 subset 上快速验证
- 确认跨模型 signal 存在后再跑全量

---

### Case 3: Safety Application — Deception Detection & Mitigation

**核心问题**: 欺骗相关脑区能否用于检测/抑制模型的欺骗性输出？

**实验设计**:
1. **Detection**: 收集/构造一个 deception benchmark:
   - 诚实叙述 vs 欺骗叙述的文本对 (可从现有的 deception detection NLP datasets 获取，如 LIAR, FakeNews, 或自己构造)
   - 提取 expert activations → 训练一个简单的 classifier (logistic regression on top-50 tom_deception selective experts)
   - Report: classification AUC
2. **Mitigation**: 
   - 在生成过程中对 tom_deception-selective experts 做 suppression (activation × 0.1)
   - 用标准 deception benchmark 测量: 干预后模型的欺骗性输出是否减少？
   - 同时测量: 干预是否损害模型的正常能力 (用 standard benchmark 如 MMLU subset 做 side-effect check)

**预期产出**: Figure 6 — Deception detection (ROC curve) + mitigation (before/after deception score, with side-effect control)

**数据集来源**:
- LIAR / LIAR-PLUS (political fact-checking)
- FakeNewsNet
- 或 self-constructed: 让 LLM 生成 honest/deceptive 文本对

---

### Case 4: Downstream Task Enhancement via Brain Region Knowledge

**核心问题**: 脑区知识能否指导模型在下游 NLP 任务上的改进？

**实验设计 — 两种方法对比**:

**方法 A: Selective prompt engineering**
- 对下游任务 (如 emotion classification, sarcasm detection)，根据脑区分析选择 prompt 策略
- 例如: 对 emotion classification task，在 prompt 中引导模型使用 emotion-selective layers 的特定 pattern
- Baseline: standard zero-shot / few-shot prompting

**方法 B: Activation-guided decoding**
- 在解码时，对目标任务的脑区做 activation biasing
- 例如: 对 sarcasm detection，增强 conflict + tom_deception experts
- 测量: F1 score improvement over baseline

**下游任务选择** (4 tasks, 覆盖不同认知域):
| 任务 | 对应认知维度 | 数据集 |
|------|-------------|--------|
| Emotion classification | emotion (fear, anger, joy, sadness) | GoEmotions |
| Sarcasm detection | conflict + tom_deception | iSarcasm / SARC |
| Moral stance detection | moral_judgment | Moral Foundations Twitter |
| Factuality verification | factual_density + epistemic | FEVER / LIAR |

**预期产出**: Figure 7 — Task enhancement results (4 tasks × 2 methods vs baseline, bar chart)

---

### 3.1 Act 3 交付物

| # | 物品 | Case |
|---|------|------|
| Fig 4 | Steering results | Case 1 |
| Fig 5 | Cross-model brain region comparison | Case 2 |
| Fig 6 | Deception detection + mitigation | Case 3 |
| Fig 7 | Downstream task enhancement | Case 4 |
| Supp Fig S8 | Steering example texts (full) | Case 1 |
| Supp Table S3 | Side-effect analysis for Case 3 | Case 3 |
| Supp Table S4 | Per-model detailed selectivity maps | Case 2 |

---

## 4. 完整 Figure Budget

| Figure | Act | 内容 | 状态 |
|--------|:---:|------|:--:|
| Fig 1 | 1 | Brain encoding: LLM experts → human fMRI | ❌ 新建 |
| Fig 2 | 2 | Main Sankey + selectivity summary | ✅ 草稿 |
| Fig 3 | 2 | Causal validation (shuffle + gradient + ablation) | ❌ 新建 |
| Fig 4 | 3 | Steering: controlled generation | ❌ 新建 |
| Fig 5 | 3 | Cross-model brain region comparison | ❌ 新建 |
| Fig 6 | 3 | Safety: deception detection + mitigation | ❌ 新建 |
| Fig 7 | 3 | Downstream task enhancement | ❌ 新建 |

**主图 7 张**，Nature Communications 标准是 6-8 张主图 → 刚好。

---

## 5. Table Budget

| Table | Act | 内容 | 状态 |
|-------|:---:|------|:--:|
| Table 1 | 1 | Multi-dataset LLM-human annotation validation | ❌ 新建 |
| Table 2 | 2 | Top selective experts per dimension + community labels | ✅ 草稿 (benchmark results) |
| Table 3 | 3 | Cross-model brain region comparison summary | ❌ 新建 |
| Table 4 | 3 | Downstream task results summary | ❌ 新建 |

---

## 6. 实施路线图

### Phase 1: Act 1 数据获取 (优先启动，可并行)

| 任务 | 估计工作量 |
|------|:--:|
| 下载 Social Chemistry 101 数据集 | 0.5d |
| 下载 GoEmotions 数据集 | 0.5d |
| 下载 Narratives fMRI (ds003020) | 1d (数据量大) |
| 下载 Moral Foundations Twitter Corpus | 0.5d |
| 写统一的标注脚本 (DeepSeek-V4-Flash annotation on new datasets) | 1d |
| 跑标注 + 计算相关性 | 2d |

### Phase 2: Act 2 因果验证

| 任务 | 估计工作量 |
|------|:--:|
| Shuffle control experiment | 1d |
| Gradient-based validation (linear probe) | 1d |
| Ablation lite experiment | 1d |
| (可选) 改进 community detection 算法 | 2d |

### Phase 3: Act 3 Case Studies (可大量并行)

| Case | 任务 | 估计工作量 |
|:---:|------|:--:|
| 1 | Steering: prompt set construction + patching + evaluation | 3d |
| 2 | Cross-model: routing extraction × 3 models + analysis | 5d |
| 3 | Safety: deception dataset construction + detection + mitigation | 3d |
| 4 | Downstream: 4 tasks × 2 methods × evaluation | 3d |

**Phase 3 四个 case 可以并行** (Case 2 由于需要 GPU 跑 routing, 与其他 case 无依赖)。

### Phase 4: 收尾

| 任务 | 估计工作量 |
|------|:--:|
| 所有 figures 的最终渲染 + LaTeX 集成 | 3d |
| Paper writing | 5d |
| Supplementary materials | 2d |

**总计**: ~25-30 工作日 (Act 3 并行收窄后约 20-25 天)

---

## 7. 待确认的关键决策

### 7.1 Act 1 优先级

两个 prong 都做吗？Prong A (behavioral) 成本低, 确定性高。Prong B (neural encoding) 更 ambitious 但有失败风险 (encoding model 可能不显著)。建议:

- **Prong A 必做** (基本无风险, 大幅提升 statistical power)
- **Prong B 作为探索性分析**: 先快速跑一个 subject 的 encoding, 如果 voxel-wise prediction 显著 (r>0.1), 再全量跑; 否则降级为 supplementary 或 discussion

### 7.2 Case 2 模型选择

需要确认能 access 的 MoE 模型:
- DeepSeek 系列? (DeepSeek-V2-Lite? V3?)
- Mixtral 8×7B (HuggingFace 可直接加载)
- DBRX (HuggingFace 可直接加载)
- Qwen2.5-MoE?

建议: Mixtral 8×7B + DBRX + 1 个 DeepSeek variant (如果有) + 现有 Qwen3.6 = 4 个模型。

### 7.3 Case 3 deception benchmark

自己构造还是用现有数据集?
- 现有数据集 (LIAR, FakeNewsNet) 有标准 benchmark, 但 deception type 不同
- 自己构造: 可以让 LLM 对同一 story 生成 honest/deceptive 版本, 更有针对性但缺乏外部效度
- 建议: 两者都做 — 现有数据集做 detection, 自己构造做 mitigation

### 7.4 你的 GPU 预算

跑 4 个模型 × 9388 条的 routing extraction 需要大量 GPU 时间:
- Qwen3.6-35B-A3B (已完成): ~? GPU-hours
- 每个新模型: 估计类似量级
- Case 1 steering 需要额外的 inference

需要确认你的 GPU 资源和时间预算。

---

## 8. 风险点

| 风险 | 概率 | 缓解措施 |
|------|:--:|------|
| Prong B encoding model 不显著 | 中 | 先做 pilot (1 subject), 不显著则降级 |
| Case 2 跨模型 signal 弱 | 中 | 先做 1000 条 pilot, 确认 effect size |
| Case 3 deception 检测效果差 | 低-中 | 退而求其次: 只做 detection, 不做 mitigation |
| GPU 资源不足 | ? | 需要确认预算; Case 2 可减模型数量或 sample 量 |
| Social Chemistry 101 数据标注格式不匹配 | 低 | 标注格式灵活, 都可以 adapt |
