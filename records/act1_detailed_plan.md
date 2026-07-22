# Act 1: Discovery — Qwen内部表征编码人类认知维度

> **Status**: Planning — 详细实验设计与开发文档
> **Date**: 2026-07-20
> **Parent**: `experimental_roadmap_v1.md`
> **Model**: Qwen3.6-35B-A3B (40 layers, 256 experts, fine-grained MoE)

---

## 0. 概述

### 0.1 核心命题

> Qwen3.6-35B-A3B 的内部表征 (hidden states + expert routing) 编码了与人类一致的多个认知维度 (social, ToM, emotion, moral)，且这种编码在不同数据集、不同分析范式下稳健复现。

### 0.2 与 Miao2025 已有结果的关系

| | Miao2025 (已有) | Act 1 扩展 |
|---|---|---|
| 数据集 | 1个 (72 situations) | +3个 (Social Chemistry 101, GoEmotions, MFTC) → 共4个 |
| 认知维度 | social + ToM (2维) | +emotion + moral → 覆盖4大认知域 |
| 信号类型 | routing (entropy, margin) | +hidden state probing + expert attribution |
| 分析粒度 | within-narrative (细粒度, 小N) | +between-item (粗粒度, 大N) |
| 模型 | Qwen + StdMoE | Qwen (focused) |
| 神经验证 | 无 | fMRI encoding + RSA |

### 0.3 设计原则

1. **直接验证**: 用 Qwen 在新数据集上提取内部信号，与人类标签直接做相关。DeepSeek-V4-Flash 不参与 Act 1。
2. **多路径收敛**: hidden state probing (表征层) + expert attribution (路由层) + fMRI encoding (神经层) → 三套独立信号指向同一结论。
3. **大N between-item**: 每个 item → 一个聚合表征 → 一个 human label。大N弥补短文本噪声，与 Miao2025 的 within-narrative 细粒度分析互补。

---

## 1. 数据集

### 1.1 数据集总览

| # | 数据集 | 文本类型 | 文本长度 | 人类标签 | N | 覆盖认知域 |
|---|--------|---------|---------|---------|:--:|-----------|
| 0 | **Miao2025** (已有) | 叙事情景 | ~100-500词 | social_rating, tom_rating (逐时间点连续, 0-100) | 72 situations, ~5,772 timepoints | social, ToM |
| 1 | **Social Chemistry 101** | 日常行为规则 | ~15词 | 6 moral dims (连续, 0-1) + 12 social norm dims | ~292K rules-of-thumb | moral |
| 2 | **GoEmotions** | Reddit评论 | ~30词 | 28 emotion categories (多标签) | 58K | emotion |
| 3 | **Moral Foundations Twitter Corpus** | 推文 | ~20词 | 5 moral foundations (类别) | 35K | moral |

### 1.2 数据集详细说明

#### Dataset 0: Miao2025 (已有, 不重新处理)

- **来源**: Zenodo (`Zizhuang-Miao/Miao2025_social-tom`)
- **内容**: 8 narratives × 9 situations = 72 situations. 前4个narrative有direct text (36 situations). 已通过 `inspect-miao` 处理为 `inspection_full`.
- **人类标签**: 逐时间点 `social_ratings` / `tom_ratings` (0-100连续滑块评分), 以及 `social_included` / `tom_included` 标记.
- **已有分析**: within-narrative routing↔rating correlation (timepoint-level + situation-level + within-situation), cross-narrative CV expert-path, path similarity.
- **Act 1 中的角色**: within-narrative对照. 保持原有分析不变. 新增: 如果技术可行, 对其中的direct text situations做hidden state probing.

#### Dataset 1: Social Chemistry 101

- **来源**: [GitHub](https://github.com/mbforbes/social-chemistry-101) / [Paper](https://aclanthology.org/2020.emnlp-main.48/)
- **内容**: 292K rules-of-thumb (ROT), 如 "It's good to help a friend move." / "It's expected to tip at a restaurant."
- **人类标签** (ROT-level, 连续评分):
  - Moral foundations: `care`, `fairness`, `loyalty`, `authority`, `sanctity`, `purity` (0-1)
  - Social norm dimensions: `social_good`, `social_bad`, `moral_good`, `moral_bad`, `pressure`, `legality`, `hypothetical`, `explicit` 等12维
  - 总标注量: ~4.5M annotations
- **数据获取**: 下载 `social-chem-101.zip` → 解压后得到 JSON/TSV 文件. 每个 ROT 有多个 annotator 的评分 → 取均值.
- **文本格式**: 短句, 直接作为 Qwen 的输入 prompt.

#### Dataset 2: GoEmotions

- **来源**: [HuggingFace](https://huggingface.co/datasets/google-research-datasets/go_emotions) / [GitHub](https://github.com/google-research/google-research/tree/master/goemotions)
- **内容**: 58K Reddit comments, 由人工标注为 28 emotion categories (多标签: 每个 comment 可以有多个 emotion).
- **人类标签**:
  - 28 emotions: admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral
  - 多标签格式: 每个 comment 1-5个 emotion labels
- **标签转换** (用于 probing):
  - 选项A: 转为 28-dim binary vector, 逐维度做 logistic probing (二分类)
  - 选项B: 聚合到 valence/arousal 连续维度, 做 ridge regression
  - 选项C: 保留多标签, 用 multi-output ridge
  - **推荐**: 选项A (28 independent probes), 报告 mean AUC
- **数据获取**: `datasets.load_dataset("go_emotions", "raw")` → 注意过滤掉 "neutral" 样本以获得有信号的 emotion 数据.

#### Dataset 3: Moral Foundations Twitter Corpus (MFTC)

- **来源**: [MFT-NLP](https://www.mft-nlp.com/) / 相关 GitHub repos
- **内容**: 35K tweets, 人工标注为 5 moral foundations + non-moral.
- **人类标签**:
  - 类别: `care`, `fairness`, `loyalty`, `authority`, `sanctity`, `non-moral`
  - 有些版本有 per-foundation 的连续 relevance score
- **标签转换**:
  - 如果只有类别: 转为 binary per-foundation, logistic probing per foundation
  - 如果有 relevance score: ridge regression
- **注意**: 推文极短(~20词). Token-level routing 可能极不稳定. Hidden state probing (last token) 应比 routing 更可靠.

---

## 2. 实验管线

### 2.1 管线总览

```
Dataset X (texts + human labels)
  │
  ├──[Prong A]──────────────────────────────────────────────
  │   │
  │   ├── Step A1: Forward pass
  │   │   Qwen3.6-35B-A3B → hidden states (all 40 layers)
  │   │   + routing (gating weights, expert IDs)
  │   │
  │   ├── Step A2: Hidden state probing
  │   │   Ridge regression: h(L) → human_label
  │   │   CV per layer → per-layer probing r curve
  │   │
  │   ├── Step A3: Expert contribution attribution
  │   │   Decompose MoE output at best probing layer
  │   │   → per-expert probing contribution ranking
  │   │
  │   └── Step A4: Cross-validation with selectivity maps
  │       Rank correlation: probing-rank vs selectivity-rank
  │
  └──[Prong B]──────────────────────────────────────────────
      │
      ├── Step B1: Extract LLM features for Narratives stories
      │   Per-token hidden states (for temporal alignment with fMRI)
      │
      ├── Step B2: Voxel-wise encoding model
      │   Ridge: LLM features → BOLD (per voxel, per subject)
      │
      └── Step B3: RSA
          RDM(LLM) vs RDM(fMRI) → Mantel test
```

### 2.2 Step A1: Forward Pass — 统一数据提取

**输入**: 文本列表 + 人类标签 (per dataset)
**输出**: 每层 hidden states + routing metadata

```
函数签名:
  def extract_features(
      texts: list[str],
      model_id: str = "Qwen/Qwen3.6-35B-A3B",
      layers: list[int] | None = None,     # None → all 40
      pooling: str = "last",                # "last" | "mean"
      batch_size: int = 8,
      dtype: str = "bfloat16",
  ) -> Features:
      ...

class Features:
    hidden_states: np.ndarray   # (n_items, n_layers, hidden_dim)
    routing_entropy: np.ndarray # (n_items, n_layers)
    routing_margin: np.ndarray  # (n_items, n_layers)
    top_expert_ids: np.ndarray  # (n_items, n_layers, top_k)
    top_expert_probs: np.ndarray # (n_items, n_layers, top_k)
```

**实现要点**:

- 使用 `transformers` + PyTorch, 注册 forward hook 捕获每层 MoE 之后的 residual stream
- MoE gating weights 从模型的 `router` 或 `gate` 模块获取
- Pooling: 短文本 (Social Chem/MFTC) 用 `last` token; 长文本 (GoEmotions/Narratives) 可选 `mean`
- 短文本的 routing aggregation: 对极少 tokens 的情况 (1-3 tokens), `routing_entropy` 和 `routing_margin` 的 per-token 均值可能噪声极大. 考虑使用 gating weight distribution 而非标量统计量.

**存储**:

```
~/data_brainScope/act1/
  social_chem/
    features.npz        # hidden states (memmap for large datasets)
    routing.parquet     # routing metadata
    labels.parquet      # human labels
  goemotions/
    ...
  mftc/
    ...
```

### 2.3 Step A2: Hidden State Probing

**输入**: `Features.hidden_states` + human labels
**输出**: Per-layer probing score + per-layer probing weights

```
函数签名:
  def probe_layer(
      X: np.ndarray,            # (n_items, hidden_dim)
      y: np.ndarray,            # (n_items,) or (n_items, n_labels)
      cv: int = 5,
      alpha_grid: list[float] = [0.01, 0.1, 1.0, 10.0, 100.0],
      task: str = "regression", # "regression" | "classification"
  ) -> ProbeResult:
      ...

class ProbeResult:
    r: float                     # CV Pearson r (regression) or AUC (classification)
    r_per_fold: list[float]
    best_alpha: float
    weights: np.ndarray          # (hidden_dim,)  probing direction
```

**实现要点**:

- Ridge regression with inner CV for alpha selection (nested CV: outer 5-fold for evaluation, inner 3-fold for alpha)
- 对于多标签 (GoEmotions 28 emotions): 对每个 label 独立 probe, 报告 mean r/AUC
- 对于类别标签 (MFTC): 使用 RidgeClassifier
- Per-layer probing curve: 对 layer 0..39 分别 probe, 绘制 probing r vs layer

**预期结果格式**:

```
Dataset: Social Chemistry 101
  Layer  | care  | fairness | loyalty | authority | sanctity | purity
  -------|-------|----------|---------|-----------|----------|-------
  L00    | 0.12  | 0.09     | 0.08    | 0.11      | 0.07     | 0.10
  L05    | 0.18  | 0.14     | 0.13    | 0.16      | 0.11     | 0.15
  ...
  L39    | 0.15  | 0.12     | 0.10    | 0.14      | 0.09     | 0.13

  Best layer per dimension:
  care: L18 (r=0.24)   fairness: L15 (r=0.19)   ...
```

### 2.4 Step A3: Expert Contribution Attribution

**输入**: Best probing layer 的 hidden states + probing weights + MoE gating weights + expert outputs
**输出**: Per-expert contribution ranking

```
函数签名:
  def attribute_experts(
      hidden_states: np.ndarray,       # (n_items, hidden_dim) at probing-best layer
      probing_weights: np.ndarray,     # (hidden_dim,) probing direction
      gating_weights: np.ndarray,      # (n_items, n_experts) gating distribution
      expert_outputs: np.ndarray,      # (n_items, n_experts, expert_dim)
      expert_aggregation: str = "mean", # how to summarize per-item expert contrib
  ) -> ExpertAttr:
      ...

class ExpertAttr:
    contributions: np.ndarray       # (n_experts,) mean contribution to probing direction
    contributions_std: np.ndarray   # (n_experts,) std across items
    ranking: np.ndarray             # (n_experts,) indices sorted by |contribution| desc
```

**实现要点**:

- 对 MoE 层: `Δhidden = Σ_i (g_i × E_i(x))`, 其中 g_i 是 gating weight, E_i(x) 是 expert i 的输出
- 每个 expert 的贡献 = `(g_i × E_i(x)) · probing_weights` — 即 expert 输出在 probing direction 上的投影, 乘以 gating weight
- 跨 item 聚合: 对每个 expert, 计算所有 item 上的 mean contribution
- **关键问题**: expert 输出维度 (expert_dim) 通常等于 hidden_dim (Qwen fine-grained MoE: expert_dim 可能小于 hidden_dim). 需要确认 Qwen3.6-35B-A3B 的 expert 架构细节.
- 如果 expert_dim < hidden_dim, 需要先将 expert 输出映射到 hidden_dim (通常 MoE 内部有 projection)
- **备选方案**: 如果不能直接获取 expert 输出, 可以使用 gating weights 本身作为 proxy — 即 expert i 的"贡献"近似为其平均 gating weight × 该 expert 的 selectivity r (来自 Experiment A). 这是一种混合方法.

### 2.5 Step A4: 与 Selectivity Maps 交叉验证

**输入**: ExpertAttr.ranking (Step A3) + selectivity Spearman r per expert (Experiment A)
**输出**: Rank correlation + scatter plot

```
函数签名:
  def cross_validate_attribution(
      probing_ranking: np.ndarray,      # (n_experts,) indices sorted by probing contrib
      selectivity_ranking: np.ndarray,  # (n_experts,) indices sorted by |Spearman r|
      n_top: int = 50,                  # compare top-N overlap
  ) -> CrossValidation:
      ...

class CrossValidation:
    rank_corr: float                    # Spearman rank correlation (full 256 experts)
    top_n_overlap: int                  # overlap in top-N
    top_n_jaccard: float                # Jaccard index in top-N
    p_value: float                      # permutation test p-value
```

**实现要点**:

- 对 probing-best layer, 比较 probing 和 selectivity 的 expert ranking
- 如果 probing 和 selectivity 使用了不同层 (probing 可能在 L18, selectivity 可能在不同层都有 r), 需要决定比较策略:
  - 选项A: 只在 probing-best layer 比较该层的 selectivity r
  - 选项B: 对每层分别做 probing, 然后 pooled comparison
  - **推荐**: 选项A (最简单且可解释)
- 对于 human label 维度 (如 care) 和我们的 taxonomy 维度 (如 care_harm) 的对应关系, 需要建立映射表:
  - Social Chem `care` → benchmark `care_harm`
  - Social Chem `fairness` → benchmark `fairness`
  - 不在我们 taxonomy 中的维度 (如 `purity`) → 跳过或保留为 supplementary

---

## 3. Prong B: fMRI 神经编码

### 3.1 数据准备

**Narratives fMRI (LeBel et al. 2023)**:

- OpenNeuro ds003020
- 8 subjects (UTS01-UTS08), 每个 5 sessions
- 27 natural stories (~370 min total)
- 文本 transcripts 已提供, 有逐词时间戳 (word-level onset times)
- 预处理后的 fMRI 数据 (MNI space) 可用

**Miao2025 fMRI** (如果可用):

- Zenodo 上的 fMRI 数据
- 72 situations, social/ToM 任务
- 如果 voxel-wise GLM betas 可用, 可用于 RSA

### 3.2 Step B1: LLM Feature Extraction

对 Narratives 的 27 个故事, 逐词提取 Qwen 的 hidden states:

```
函数签名:
  def extract_narrative_features(
      story_texts: list[str],
      word_onsets: list[list[float]],  # per-story, per-word onset times
      model_id: str = "Qwen/Qwen3.6-35B-A3B",
      layers: list[int] | None = None,
  ) -> NarrativeFeatures:
      ...

class NarrativeFeatures:
    per_word_hidden: list[np.ndarray]   # per-story: (n_words, n_layers, hidden_dim)
    per_word_routing: list[dict]        # per-story routing metadata
```

**关键挑战**: 故事很长 (每个 ~15 min = ~2500 words). 需要将故事分段输入 Qwen, 但保持跨段上下文的连续性.

- 选项A: 逐段 forward (丧失长程上下文)
- 选项B: 滑动窗口, 每次移动 N 个词
- 选项C: 全量 forward (如果 GPU 内存够)
- **推荐**: 先用选项A (逐段), 因为 encoding model 通常只依赖局部上下文 (~8 words). 如果结果不理想, 再试选项B.

### 3.3 Step B2: Voxel-wise Encoding Model

**输入**: LLM hidden states (per word) + fMRI BOLD responses (per TR)
**输出**: Per-voxel prediction accuracy map

```
函数签名:
  def voxel_encoding(
      llm_features: np.ndarray,      # (n_timepoints, n_feature_dims)
      fmri_data: np.ndarray,         # (n_timepoints, n_voxels)
      subject_id: str,
      cv: int = 5,
      delay_trs: list[int] = [1, 2, 3, 4],  # HRF delay
  ) -> EncodingResult:
      ...
```

**实现要点**:

- 将 LLM per-word features 用 word onset → TR 映射到 fMRI 时间分辨率
- 使用 Finite Impulse Response (FIR) 模型或 HRF convolution 处理 BOLD 延迟
- 对每个 voxel 独立训练 ridge regression
- 报告 per-voxel CV prediction r
- 将 voxel r 映射到 brain atlas (Harvard-Oxford, or Glasser parcellation)
- 关键分析: cognitive-dimension-selective experts 的 hidden state 维度是否选择性预测特定脑区?
  - 方法: 取 social cognition top-10 experts 的 hidden state subspace → 用这个 subspace 做 encoding → 看是否选择性预测 mPFC/TPJ
  - vs 随机 expert subspace (shuffle control)

### 3.4 Step B3: Representational Similarity Analysis (RSA)

**输入**: LLM RDM + fMRI RDM
**输出**: Second-order correlation + significance

```
函数签名:
  def rsa_analysis(
      llm_rdm: np.ndarray,          # (n_stories, n_stories) dissimilarity matrix
      fmri_rdm: np.ndarray,         # (n_stories, n_stories) per ROI
      rois: list[str],
      n_permutations: int = 10000,
  ) -> RSAResult:
      ...

class RSAResult:
    per_roi_r: dict[str, float]      # second-order r per ROI
    per_roi_p: dict[str, float]      # permutation p-value
```

**实现要点**:

- RDM: 对每对故事, 计算余弦距离 (1 - cosine similarity)
- LLM RDM: 用全部层 hidden states 的 pooled representation
- fMRI RDM: per ROI (使用 anatomical atlas), 计算 voxel-wise pattern 的 pairwise 距离
- Per-ROI second-order Spearman correlation: LLM RDM vs fMRI RDM
- Permutation test: 随机打乱故事标签, 重算 RDM, 得到 null distribution

---

## 4. 代码结构

### 4.1 文件树

```
src/brainscope/
  act1/
    __init__.py
    config.py              # 全局常量: 路径, 模型id, 维度映射
    datasets.py            # 数据集加载 (4个dataset的标准化接口)
    features.py            # Qwen forward pass + feature extraction
    probing.py             # Ridge probing + CV
    attribution.py         # Expert contribution attribution
    cross_validate.py      # Probing vs selectivity cross-validation
    encoding.py            # fMRI voxel-wise encoding model
    rsa.py                 # Representational similarity analysis
    plotting.py            # 可视化
    cli.py                 # CLI entry points

scripts/
  act1_extract_features.py   # 批量特征提取 (4 datasets)
  act1_probe.py              # 跑probing
  act1_attribute.py          # 跑expert attribution
  act1_fmri_encode.py        # 跑fMRI encoding + RSA

tests/
  test_act1_datasets.py
  test_act1_probing.py
  test_act1_attribution.py
```

### 4.2 核心接口

```python
# datasets.py — 统一的数据集加载接口
class Dataset(Protocol):
    """每个数据集的标准化接口."""
    name: str
    texts: list[str]
    labels: dict[str, np.ndarray]   # dim_name → (n_items,) array
    label_types: dict[str, str]     # dim_name → "continuous" | "binary" | "multiclass"
    metadata: pd.DataFrame          # 额外的元数据 (source, narrative_id, etc.)

def load_miao2025() -> Dataset: ...
def load_social_chem(path: str | Path) -> Dataset: ...
def load_goemotions() -> Dataset: ...
def load_mftc(path: str | Path) -> Dataset: ...

# 维度映射: human label dim → our taxonomy dim
DIMENSION_MAP: dict[str, dict[str, str]] = {
    "social_chem": {
        "care": "care_harm",
        "fairness": "fairness",
        "loyalty": "loyalty",
        "authority": "authority",
        "sanctity": "sanctity",
        "purity": "sanctity",  # 映射到最近的维度
    },
    "goemotions": {
        "joy": "joy",
        "sadness": "sadness",
        "anger": "anger",
        "fear": "fear",
        "disgust": "disgust",
        "surprise": "surprise",
        # 不在我们taxonomy中的emotion标签 → 跳过probing vs selectivity cross-validation
        # 但保留probing结果作为发现
    },
    "mftc": {
        "care": "care_harm",
        "fairness": "fairness",
        "loyalty": "loyalty",
        "authority": "authority",
        "sanctity": "sanctity",
    },
}
```

### 4.3 Probing 核心实现

```python
# probing.py

@dataclass
class ProbeResult:
    r: float                     # CV Pearson r (regression) or mean AUC (classification)
    r_per_fold: list[float]
    best_alpha: float
    weights: np.ndarray          # probing direction (hidden_dim,)
    predictions: np.ndarray      # out-of-fold predictions (n_items,)

def probe_layer(
    X: np.ndarray,               # (n_items, hidden_dim)
    y: np.ndarray,               # (n_items,) for regression or (n_items,) for classification
    *, cv: int = 5,
    alpha_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
    scale: bool = True,          # StandardScaler before regression
) -> ProbeResult:
    """Ridge regression/classification with nested CV for alpha selection.

    Outer CV: K-fold for evaluation.
    Inner CV: 3-fold for alpha selection within each training set.
    """
    ...

def probe_all_layers(
    hidden_states: np.ndarray,   # (n_items, n_layers, hidden_dim)
    y: np.ndarray,
    **kwargs,
) -> list[ProbeResult]:          # length = n_layers
    """Run probing on each layer independently."""
    ...
```

### 4.4 Expert Attribution 核心实现

```python
# attribution.py

@dataclass
class ExpertAttr:
    contributions: np.ndarray       # (n_experts,) mean contribution
    contributions_std: np.ndarray   # (n_experts,) std
    ranking: np.ndarray             # sorted by abs(contribution) desc
    best_layer: int

def attribute_experts(
    hidden_states: np.ndarray,      # (n_items, hidden_dim)
    probing_weights: np.ndarray,    # (hidden_dim,)
    gating_weights: np.ndarray,     # (n_items, n_experts)
    expert_outputs: np.ndarray,     # (n_items, n_experts, expert_dim) or None
    *,
    use_gating_as_proxy: bool = False,  # fallback: use gating weights only
) -> ExpertAttr:
    """Attribute probing direction variance to individual experts.

    Method A (expert_outputs available):
      contrib_i = mean_over_items( (g_i × E_i(x)) · probing_weights )

    Method B (use_gating_as_proxy=True):
      contrib_i = mean_over_items( g_i ) × sign(corr(g_i, y))
    """
    ...
```

---

## 5. 成功标准

### 5.1 Prong A 成功标准

| 标准 | 门槛 | 优先级 |
|------|------|:--:|
| 至少 2/3 个新数据集的 best-layer probing r > 0.15 (显著超过 0) | **必须** | P0 |
| 至少 1 个数据的 probing vs selectivity rank correlation > 0.3 (p<0.01) | **必须** | P0 |
| Per-layer probing curve 显示 mid-to-late layer 峰值 (与 Experiment C 一致) | 加分 | P1 |
| 跨数据集的 probing curve shape 一致 (同一认知域在不同数据集中peak layer一致) | 加分 | P1 |

### 5.2 Prong B 成功标准

| 标准 | 门槛 | 优先级 |
|------|------|:--:|
| Group-level voxel-wise encoding: 显著预测 (r>0.05, p<0.001 FDR) 在 language network 脑区 | **必须** | P0 |
| Cognitive-dimension-selective subspace encoding 在对应脑区 (如 social → mPFC) 显著优于随机 subspace | 加分 | P1 |
| RSA: 至少 1 个 ROI 的 LLM-fMRI second-order r 显著 (p<0.05 FDR) | 加分 | P1 |

### 5.3 退出标准 (何时判定 Prong B 失败)

如果 group-level voxel-wise encoding 在 language network 都不显著 (r<0.03, p>0.05 FDR) → Prong B 降级为 supplementary exploratory analysis, 不在 main figure 中展示.

---

## 6. 实施步骤

### Phase 1: 基础设施 (1-2天)

| 步骤 | 内容 | 产出 |
|:--:|------|------|
| 1.1 | 创建 `src/brainscope/act1/` 包结构 | 文件骨架 |
| 1.2 | 实现 `datasets.py`: 3个新数据集的加载 + 标签解析 | 可导入的 Dataset 对象 |
| 1.3 | 实现 `config.py`: 路径, 维度映射表 | 配置常量 |
| 1.4 | 下载并验证 Social Chemistry 101 数据 | 本地数据 |
| 1.5 | 下载并验证 GoEmotions 数据 | 本地数据 |
| 1.6 | 下载并验证 MFTC 数据 | 本地数据 |

### Phase 2: 特征提取 (2-3天)

| 步骤 | 内容 | 产出 |
|:--:|------|------|
| 2.1 | 实现 `features.py`: Qwen forward pass + hidden state hook | Feature extractor |
| 2.2 | 实现 `scripts/act1_extract_features.py`: 批量提取 | 4个 dataset 的 features |
| 2.3 | 处理短文本 edge case: 1-3 token items 的 routing 聚合策略 | 决策文档 |

### Phase 3: Probing (1-2天)

| 步骤 | 内容 | 产出 |
|:--:|------|------|
| 3.1 | 实现 `probing.py` + tests | 可运行的 probing pipeline |
| 3.2 | 对 Social Chemistry 101 跑 probing (6 moral dims × 40 layers) | Per-layer probing curves |
| 3.3 | 对 GoEmotions 跑 probing (28 emotions × 40 layers) | Per-layer probing curves |
| 3.4 | 对 MFTC 跑 probing (5 foundations × 40 layers) | Per-layer probing curves |

### Phase 4: Attribution + Cross-Validation (1-2天)

| 步骤 | 内容 | 产出 |
|:--:|------|------|
| 4.1 | 实现 `attribution.py` | Attribution pipeline |
| 4.2 | 实现 `cross_validate.py` | Cross-validation with selectivity maps |
| 4.3 | 跑全部分析 | 最终表格 + 图 |

### Phase 5: fMRI (3-5天, 可与 Phase 2-4 并行)

| 步骤 | 内容 | 产出 |
|:--:|------|------|
| 5.1 | 下载 Narratives fMRI 数据 | 本地 fMRI 数据 |
| 5.2 | 实现 `scripts/act1_extract_features.py` 的 Narratives 模式 | LLM features per word |
| 5.3 | 实现 `encoding.py`: voxel-wise encoding | Encoding results |
| 5.4 | 实现 `rsa.py` | RSA results |

### Phase 6: 可视化 + 整理 (1-2天)

| 步骤 | 内容 | 产出 |
|:--:|------|------|
| 6.1 | 实现 `plotting.py`: probing curves, attribution scatter, encoding maps | 图 |
| 6.2 | 撰写 Act 1 results section | LaTeX |

---

## 7. 依赖与环境

### 7.1 Python 依赖

```
# 已在 pyproject.toml 中
numpy, pandas, scipy, scikit-learn, torch, transformers, matplotlib

# 可能需要新增
nilearn          # fMRI 数据处理
nibabel          # NIfTI 读写
huggingface_hub  # 下载 GoEmotions
```

### 7.2 外部数据

| 数据 | 大小 | 来源 |
|------|------|------|
| Social Chemistry 101 | ~500MB (标注), text为短句 | GitHub |
| GoEmotions | ~10MB (标注+文本) | HuggingFace datasets |
| MFTC | ~50MB | MFT-NLP 网站 |
| Narratives fMRI | ~200GB (每个 subject ~25GB) | OpenNeuro ds003020 |

### 7.3 GPU 需求

| 步骤 | GPU 内存 | 估计时间 |
|------|---------|:--:|
| Social Chem forward pass (292K items) | ~40GB | ~2-4h on 1×A100 |
| GoEmotions forward pass (58K items) | ~40GB | ~0.5-1h |
| MFTC forward pass (35K items) | ~40GB | ~0.5h |
| Narratives stories forward pass (27 stories) | ~40GB | ~1-2h |

---

## 8. 风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|------|:--:|------|------|
| 短文本 (Social Chem, MFTC) probing r 太低 | 中 | 高 | 切换到 mean-pool; 使用更多层; 试非线性的 kernel ridge |
| Expert attribution 因 Qwen 架构限制不可行 | 中 | 中 | 使用 gating-weights-as-proxy 备选方案 |
| GoEmotions 的 28 标签太稀疏 (每个 label 正例少) | 低 | 低 | 只 probe top-10 高频 emotions |
| Narratives fMRI encoding 不显著 | 中 | 高 | 降级 Prong B 到 supplementary |
| Social Chemistry 101 的 `purity` 维度在我们的 taxonomy 中无对应 | 低 | 低 | 作为发现性分析保留 |
| 数据集下载/访问问题 | 低 | 中 | 提前下载验证 |
