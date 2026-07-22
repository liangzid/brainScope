# Act 2: Characterization — 大规模 MoE 认知脑区勘定

> **Status**: Planning — 详细实验设计与开发文档
> **Date**: 2026-07-20
> **Parent**: `experimental_roadmap_v1.md`
> **Model**: Qwen3.6-35B-A3B (40 layers, 256 experts, fine-grained MoE)
> **Primary data**: Benchmark — 9,388 annotated narrative units

---

## 0. 概述

### 0.1 核心命题

> Qwen3.6-35B-A3B 的 10,240 个 expert instances (40 layers × 256 experts) 组织为可解释的"认知脑区"——即跨层协同激活、对特定认知维度具有选择性、且因果有效的 expert 子网络。

### 0.2 Act 2 在论文中的位置

```
Act 1: 验证模型编码了人类认知维度        (probing + fMRI — "what")
         │
         ▼
Act 2: 勘定这些编码在模型内部的位置和结构  (selectivity + co-occurrence + communities — "where & how")
         │
         ▼
Act 3: 证明这些脑区有实际应用价值        (steering + cross-model + safety + downstream)
```

Act 2 是论文的**核心实证贡献**——它产生脑区图谱和因果验证。

### 0.3 与 Act 1 的接口

Act 1 的 Step A4 将 probing-based expert ranking 与 selectivity-based expert ranking 做交叉验证。Act 2 假定该交叉验证已通过 (rank correlation > 0.3)，在此基础上展开全量分析。如果 Act 1 交叉验证失败，Act 2 的 selectivity maps 仍然独立有效，但"probing 和 selectivity 收敛"的叙事需要调整。

---

## 1. 现状盘点

### 1.1 已完成的资产

| 资产 | 文件/路径 | 内容 | 状态 |
|------|----------|------|:--:|
| Benchmark 数据 | `~/data_brainScope/benchmark_full/manifest_annotated.parquet` | 9,388 units × 29 LLM-annotated cognitive dims + metadata | ✅ |
| Per-unit routing | `~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full/{unit_id}.routing.parquet` | Per-token routing: top-8 experts, probs, entropy, margin | ✅ |
| Frequency cache | `~/data_brainScope/atlas/unit_freq_cache.npy` | float16 memmap (9388, 40, 256) — per-unit expert activation frequency | ✅ |
| Selectivity maps (16 dims) | `~/data_brainScope/atlas/selectivity_maps.npz` | 16 dims × 40 × 256 Spearman r | ✅ |
| Selectivity maps (31 dims) | `~/data_brainScope/atlas/selectivity_maps_full.npz` | 31 dims × 40 × 256 Spearman r | ✅ |
| Co-occurrence matrices | `~/data_brainScope/atlas/cooccurrence.npz` | Per-transition expert co-occurrence counts (global + per-dimension) | ✅ |
| Communities | `~/data_brainScope/atlas/communities.npz` + `.labels.json` | Category-first + KMeans community assignments | ✅ |
| Brain graph | `~/data_brainScope/atlas/brain_graph.json` | Node/edge data for visualization | ✅ |
| Main Sankey | `outputs/brain_regions_sankey.pdf` | Community-block Sankey diagram | ✅ |
| Supplementary Sankeys | `outputs/supplementary_*.pdf` | 6 per-category detail Sankeys | ✅ |
| Token trajectory traces | `run_trajectory_layers.py` 输出 | Top-unit per-token expert traces (4 dims) | ✅ |
| Layer-wise selectivity | `run_trajectory_layers.py` 输出 | Layer × category selectivity heatmap | ✅ |
| Annotation validation | `validate_annotations.py` | LLM vs human correlation on Miao2025 | ✅ |

### 1.2 已识别的问题与缺口

| 问题 | 严重度 | 原因 |
|------|:--:|------|
| 仅有相关性，无因果性 | **高** | Selectivity = Spearman r. 相关 ≠ 因果. |
| Community detection 非真正的图方法 | **中** | 当前: category-first assignment + KMeans. 非 co-occurrence graph 上的社区检测. |
| 无统计显著性检验 | **中** | Selectivity maps 有 r 值但无 p-value/CI (n=9388 所以 r 稍大就显著, 但未报告) |
| Token trajectory 仅为定性分析 | **低** | 4 dims × 1 unit = 4 examples. 无统计汇总. |
| Experiment D 的部分分析未确认完成 | **低** | D1c permutation test, D1d bootstrap CI, D2-D4 的某些输出 |

### 1.3 本计划的优先级

```
P0 (必须补): 因果验证 — shuffle control + gradient validation + ablation
P1 (强烈建议): Community detection 方法改进 + 统计检验
P2 (锦上添花): Token trajectory 定量化 + Experiment D 收尾
```

---

## 2. 核心分析管线

### 2.0 数据流

```
manifest_annotated.parquet (9388 units × 29 dim scores)
        │
        ├──→ Selectivity Maps (§2.1)
        │      per-dim Spearman r(activation_freq[l,e], dim_score)
        │      → 31 maps × (40 layers × 256 experts)
        │
        ├──→ Co-occurrence Graph (§2.2)
        │      per-unit per-token: if E_i at L and E_j at L+1 both in top-8
        │      → co-occurrence counts (global + per-dim-conditioned)
        │
        ├──→ Community Detection (§2.3)
        │      on co-occurrence graph (10,240 nodes, ~2.6M possible edges)
        │      → community assignments per node
        │
        └──→ Brain Region Characterization (§2.4)
               community × dimension selectivity profiles
               → labeled brain regions
```

### 2.1 Selectivity Maps — 精炼现有分析

#### 2.1.1 已有: `compute_selectivity.py` + `compute_selectivity_extended.py`

- 16 dims → 31 dims, 全部 40×256 Spearman r
- 使用 `unit_freq_cache.npy` (per-unit expert activation frequency)
- 输出: `selectivity_maps.npz` (16 dims) + `selectivity_maps_full.npz` (31 dims)

#### 2.1.2 需要补充

**统计显著性**:

当前只报告了 r 值, 没有 p-value. 对于 9,388 个样本, |r| > 0.02 就可能 p<0.05. 但需要:

1. **Per-cell FDR correction**: 31 dims × 10,240 cells = ~317K tests. Bonferroni 太保守, 用 Benjamini-Hochberg FDR.
2. **Permutation-based null**: 对每个维度, shuffle dim scores 1000 次, 得到 null distribution of max |r|. 实际 max |r| 的 empirical p-value.
3. **Spatial autocorrelation 检验**: 相邻 experts 的 selectivity 是否因共享参数/训练动态而相似? 用 Moran's I 检验.

**产出**:

| 物品 | 内容 |
|------|------|
| Table 2a | Per-dimension top-5 selective experts, with FDR-corrected p-values |
| Supp Table SX | Full 31×10,240 selectivity with p-values (or summary statistics) |
| Supp Fig SX | Permutation null distribution per dimension |

#### 2.1.3 实现规格

```python
# selectivity_refined.py

@dataclass
class SelectivityResult:
    r_map: np.ndarray              # (n_dims, n_layers, n_experts)
    p_map: np.ndarray              # (n_dims, n_layers, n_experts) uncorrected
    p_fdr_map: np.ndarray          # FDR-corrected
    empirical_p: np.ndarray         # (n_dims,) max|r| empirical p from permutation
    null_distributions: dict[str, np.ndarray]  # dim → null distribution of max|r|

def compute_selectivity_with_inference(
    freq: np.ndarray,              # (n_units, n_layers, n_experts)
    scores: np.ndarray,            # (n_units,)
    *,
    n_permutations: int = 1000,
    fdr_alpha: float = 0.05,
) -> SelectivityResult:
    """Compute Spearman r + p-values + FDR + permutation null."""
    ...
```

### 2.2 Co-occurrence Analysis — 精炼现有分析

#### 2.2.1 已有: `cooccurrence.py`

- 读取 9,388 个 `.routing.parquet` 文件
- 对每个 token: 如果 E_i(L) 和 E_j(L+1) 都在 top-8 → count++
- 输出: `cooccurrence.npz` — (39 transitions × 256 × 256) counts, global + per-dim-conditioned
- Dimension-conditioned: 只统计在目标维度 top-quartile 的样本中的 co-occurrence

#### 2.2.2 需要补充

**Co-occurrence 统计检验**:

当前是原始 counts, 没有回答 "这个 co-occurrence 显著高于随机吗?".

1. **Expected co-occurrence**: 在 marginal frequency 的 null model 下: E[count(E_i, E_j)] = (freq(E_i) × freq(E_j)) / N
2. **Residual / z-score**: (observed - expected) / sqrt(expected) 或类似标准化
3. **FDR across edges**: ~2.6M possible edges per transition × 39 = ~101M. 真正的显著的边可能远少于此数.

**Edge filtering for visualization**:

当前 Sankey 画了所有边 (thin lines for weak edges). 但如果要做图社区检测, 需要一个有意义 edge weight → 建议用 **standardized residual** 而非 raw count.

#### 2.2.3 实现规格

```python
# cooccurrence_refined.py

@dataclass
class CooccurrenceStats:
    observed: np.ndarray           # (n_transitions, n_experts, n_experts) raw count
    expected: np.ndarray           # null model expectation (marginal frequency product)
    residual: np.ndarray           # (observed - expected) / sqrt(expected + epsilon)
    z_score: np.ndarray            # Fisher-transformed or Poisson z-score
    p_value: np.ndarray            # p-value under Poisson null per edge

def compute_cooccurrence_stats(
    routing_dir: Path,
    freq_cache: np.ndarray,        # per-expert marginal activation frequency
    *,
    top_k: int = 8,
) -> CooccurrenceStats:
    """
    1. Stream-read routing parquet files → raw observed counts
    2. Compute expected counts from marginal frequencies
    3. Compute residual and z-score
    4. Optionally condition on cognitive dimension quartiles
    """
    ...
```

### 2.3 Community Detection — 关键设计选择

#### 2.3.1 当前方法: Category-First + KMeans

`communities.py` 当前逻辑:

```
Phase 1: 每个 expert-node → argmax(mean |r| over category's dims) → 分配给 6 个 category 之一
Phase 2: 每个 category 内 → KMeans on selectivity profile → 5 sub-communities per category → ~30 total
Phase 3: 重叠成员: 每个 node 到所有 cluster center 的距离 → soft assignment
```

**优点**: 可解释性强 — 每个脑区直接对应一个认知类别 + 子簇
**缺点**: 不是真正的图社区检测 — 忽略了 co-occurrence 拓扑结构

#### 2.3.2 备选方法: Graph-based Community Detection

在 co-occurrence graph 上直接跑社区检测:

| 算法 | 类型 | 重叠 | 适用性 | 实现 |
|------|------|:--:|--------|------|
| **Louvain** | 硬划分 | ❌ | 快速, 适合大图. 但 hub experts (L19/E068 对 9 个维度敏感) 会被强制分到一个社区 | `sklearn` 无内置, 需 `python-louvain` |
| **Leiden** | 硬划分 | ❌ | Louvain 改进版, 保证连通社区 | `leidenalg` |
| **Fuzzy/Soft Louvain** | 软划分 | ✅ | 允许重叠成员. 实现较复杂 | 需自实现或找库 |
| **BigClam** | 重叠 | ✅ | 专为重叠社区设计, 但在大图上可能慢 | `cdlib` |
| **OSLOM** | 重叠 | ✅ | 统计学驱动, 但 C++ 实现, Python wrapper 可能不可靠 | `oslom` |
| **Spectral + KMeans** | 硬划分 | ❌ | 用 graph Laplacian eigenmap → KMeans. 简单可靠 | `sklearn` |

#### 2.3.3 策略: 双轨 + 对比 ✓ [DECIDED]

**轨道 A (主图)**: Category-first + KMeans → 产出最终 Sankey 和脑区标注
**轨道 B (supplementary)**: Graph-based (Spectral on co-occurrence residual graph) → robustness comparison

具体选择轨道 B 的方法:

1. **第一步**: 用 Spectral clustering (graph Laplacian + KMeans) 在 co-occurrence graph 上跑硬划分. 实现简单 (sklearn), 结果稳定.
   - Graph construction: 无向加权图. Node = (layer, expert). Edge weight = standardized residual co-occurrence (thresholded at p<0.001 FDR).
   - 选择 n_components: 用 silhouette score 或 modularity 扫描 5-100 个社区.
2. **第二步**: 对每个硬划分社区, 检查是否需要 overlapping. 如果一个 node 到多个社区中心都很近 (距离 < threshold), 标记为重叠成员 (简单的 fuzzy extension).
3. **对比分析**: 比较轨道 A 和轨道 B 的社区结构:
   - Adjusted Mutual Information (AMI) between A and B assignments
   - Per-node: A 和 B 的 assignment 是否一致? 不一致的 nodes 是否集中在某些层/专家?
   - 哪个方法的社区内 co-occurrence density 更高? (method B should win by construction)

#### 2.3.4 实现规格

```python
# communities_graph.py — 轨道 B

@dataclass
class GraphCommunities:
    hard_labels: np.ndarray        # (n_nodes,) integer community ids
    soft_membership: np.ndarray    # (n_nodes, n_communities) or None
    n_communities: int
    modularity: float
    silhouette: float

def detect_graph_communities(
    cooc: CooccurrenceStats,
    *,
    method: str = "spectral",      # "spectral" | "louvain"
    n_components: int | None = None,  # auto-select if None
    fdr_threshold: float = 0.001,     # edge inclusion threshold
) -> GraphCommunities:
    """
    1. Build adjacency: residual[transition, i, j] → aggregate across transitions
       (sum or max residual across transitions for each expert pair)
    2. Filter edges: keep only FDR-significant positive residuals
    3. Spectral clustering on graph Laplacian
    4. Optional: soft membership via distance to cluster centers
    """
    ...

def compare_communities(
    cat_communities: np.ndarray,    # (n_nodes,) from category-first method
    graph_communities: GraphCommunities,
) -> CommunityComparison:
    """AMI, per-category consistency, density comparison."""
    ...
```

#### 2.3.5 脑区标注

无论用哪种方法, 每个社区需要标注其对应的认知维度:

```python
def label_communities(
    communities: np.ndarray,        # (n_nodes,) community ids
    selectivity: SelectivityResult,
    taxonomy: dict[str, list[str]],
) -> dict[int, CommunityLabel]:
    """For each community, compute mean |r| per cognitive dimension.
    Primary label = argmax mean |r|.
    Secondary labels = dimensions with mean |r| > 0.8 × primary.
    """

@dataclass
class CommunityLabel:
    community_id: int
    n_members: int
    primary_dim: str                # dominant cognitive dimension
    primary_mean_r: float
    secondary_dims: list[str]       # overlapping dimensions
    dim_profile: dict[str, float]   # mean |r| per dimension
    layer_distribution: np.ndarray  # (n_layers,) count per layer
```

### 2.4 Brain Region Characterization — 脑区特征分析

对每个标注的脑区, 报告其特征:

#### 2.4.1 层分布

某个脑区的 experts 是集中在少数层 (localized), 还是分散在所有层 (distributed)?

```
For each brain region (community):
  layer_dist = histogram of member experts across 40 layers
  layer_concentration = normalized entropy of layer_dist
    → 0 = single layer, 1 = uniform across all layers
```

预期: 不同认知维度的脑区可能有不同的层分布模式 (如 Experiment C 所示: ToM → early layers, Emotion → late layers).

#### 2.4.2 跨维度重叠

哪些脑区之间共享 experts (overlapping membership)?

```
Overlap matrix: Jaccard index between brain region memberships
Per-expert "promiscuity": in how many brain regions does this expert appear?
```

#### 2.4.3 Co-occurrence 密度

```
For each brain region:
  intra_density = mean co-occurrence weight between members within the same region
  inter_density = mean co-occurrence weight between members of different regions
  density_ratio = intra / inter
```

好的脑区应该有 density_ratio >> 1.

#### 2.4.4 实现规格

```python
@dataclass
class BrainRegion:
    id: int
    label: CommunityLabel
    members: list[tuple[int, int]]   # [(layer, expert_id), ...]
    n_members: int

    # Spatial properties
    layer_distribution: np.ndarray   # (40,) counts
    layer_concentration: float       # normalized entropy

    # Network properties
    intra_density: float
    inter_density: float
    density_ratio: float

    # Selectivity properties
    selectivity_profile: dict[str, float]  # dim → mean |r|
    dominant_dim: str
    secondary_dims: list[str]

def characterize_brain_regions(
    communities: np.ndarray,
    cooc: CooccurrenceStats,
    selectivity: SelectivityResult,
    labels: dict[int, CommunityLabel],
) -> list[BrainRegion]:
    """Full characterization of each brain region."""
    ...
```

---

## 3. 因果验证 — P0 必做

相关性不等于因果性. 以下三个实验从不同角度验证脑区的因果有效性.

### 3.1 Shuffle Control

**问题**: 观察到的 selectivity 和 community structure 是否只是统计噪声?

**方法**:

```
对每个 layer:
  随机打乱 expert ID (保持 marginal activation frequency 不变)
→ 重算 selectivity maps (Spearman r)
→ 重跑 community detection
→ 比较: 真实数据的 max |r| vs shuffle null distribution
```

**关键指标**:

1. **Selectivity**: 真实 max |r| 是否在 shuffle null distribution 的 95th percentile 以上?
2. **Community modularity**: 真实 modularity vs shuffle modularity 分布
3. **Co-occurrence density**: 真实 brain region 的 intra-density 是否显著高于 shuffle?

**实现**:

```python
def shuffle_control(
    freq: np.ndarray,              # (n_units, n_layers, n_experts)
    scores: np.ndarray,            # (n_units, n_dims)
    *,
    n_shuffles: int = 100,
) -> ShuffleResult:
    """
    For each shuffle:
      1. Permute expert indices independently per layer
      2. Compute selectivity r for all dims
      3. Record max|r| per dim
      4. (Optional) Run community detection on shuffled co-occurrence

    Returns null distributions + empirical p-values.
    """
    ...

@dataclass
class ShuffleResult:
    null_max_r: dict[str, np.ndarray]   # dim → (n_shuffles,) null max|r|
    empirical_p: dict[str, float]        # dim → p-value
    passes_fdr: dict[str, bool]          # dim → survives FDR?
    null_modularity: np.ndarray | None   # if community detection is re-run
    true_modularity: float
```

**预期**: 所有 31 个维度的真实 max |r| 应该远超 shuffle null (p < 0.01 for all). 如果有些维度通不过 → 这些维度的脑区可能是噪声.

**已有代码**: `test_shuffle_control.py` 存在, 检查其实现并扩展.

### 3.2 Gradient-based Validation

**问题**: Selectivity Spearman r 是基于 "expert 激活频率 vs LLM annotation score" 的相关. 如果用不同的方法 (gradient of score w.r.t. expert activation), ranking 是否一致?

**方法**:

```
对 benchmark 的每个 unit:
  1. 用 linear probe 预测 dim_score from expert activation frequency
     (或直接用 LLM annotation score, 但 linear probe 提供梯度)
  2. 计算 ∂(predicted_score) / ∂(expert_activation_freq) per expert
     → per-expert gradient magnitude
  3. 跨 unit 聚合: mean |gradient| per expert
  4. 比较: gradient-based expert ranking vs Spearman r ranking
```

**关键指标**: Spearman rank correlation between gradient ranking and selectivity ranking.

**为什么用 linear probe 而不是直接对 LLM score 求梯度?**

LLM annotation score 不是模型内部产出的——是 DeepSeek-V4-Flash 外部评分的. 不能对 Qwen 的参数求导. 解决方案:

- **方案 A**: 训练 linear probe: Qwen expert activation freq → DeepSeek score. 然后对 probe 求导. 梯度 = probe 权重.
- **方案 B**: 直接用 probe weights (ridge regression coefficients) 作为 "importance". Ridge 权重 ≈ gradient for linear model.
- **推荐**: 方案 B — ridge regression coefficient 就是 expected gradient, 不需要额外的 backward pass.

```python
def gradient_validation(
    freq: np.ndarray,              # (n_units, n_layers, n_experts)
    scores: np.ndarray,            # (n_units, n_dims)
    *,
    alpha: float = 1.0,            # ridge regularization
) -> GradientValidationResult:
    """
    For each dimension:
      1. Reshape freq to (n_units, n_layers * n_experts)
      2. Fit Ridge(alpha) to predict dim_score
      3. Reshape coef_ back to (n_layers, n_experts)
      4. Compare coef ranking with Spearman r ranking
    """
    ...

@dataclass
class GradientValidationResult:
    per_dim_rank_corr: dict[str, float]  # dim → Spearman rank corr
    mean_rank_corr: float                # mean across dims
    per_dim_probe_r: dict[str, float]    # dim → probe CV r (sanity check)
```

**预期**: mean rank correlation > 0.5. 如果某些维度 rank corr < 0.3, 需要检查原因 (可能是该维度的 selectivity pattern 主要是非线性的, 或噪声).

### 3.3 Ablation Experiments

**问题**: 如果移除 selectivity top experts, 模型对该认知维度的表征是否退化?

**方法**:

```
对每个 key dimension (select 4-6 代表性维度):
  1. Select top-k experts by |Spearman r| (k = 1, 3, 5, 10)
  2. Zero-ablation: 在 forward pass 中将这些 experts 的输出置零 (先试 zero-ablation; 如果 Qwen fine-grained MoE 架构不友好, fallback 到 activation patching: 对 expert 输出添加 perturbation vector)
  3. 对 benchmark 的 held-out subset (1000 units) 重新计算:
     a. LLM annotation score (用 DeepSeek 重新评分零烧后的文本?
        但文本不变, routing 变了, 不能重新评分文本...)
     b. Hidden state probing r for that dimension
     c. Linear probe prediction accuracy
```

**关键设计选择 — ablation 后测量什么?**

Ablation 改变的是 expert output → 改变 hidden state. 但 benchmark 的 LLM annotation score 是**输入文本的函数**, 不会因为模型内部 ablate 而改变 (输入的文本没变).

正确的测量:

1. **Hidden state probing r**: 对 ablated 模型的 hidden state 重新跑 probing (像 Act 1 那样). 如果 target experts 确实编码了该维度, probing r 应该下降.
2. **Linear probe prediction**: 用未 ablate 时训练的 linear probe, 在 ablated hidden state 上预测 dim_score → 预测值是否向均值方向偏移?
3. **Representational shift**: ablated hidden state vs original hidden state 的 cosine distance, 检查是否在该认知维度的子空间上偏移最大.

```python
@dataclass
class AblationResult:
    dim: str
    k: int                         # number of experts ablated
    ablated_experts: list[tuple[int, int]]

    # Probing
    original_probe_r: float
    ablated_probe_r: float
    probe_r_drop: float            # original - ablated

    # Linear probe prediction shift
    prediction_shift_mean: float   # mean shift in predicted score
    prediction_shift_std: float

    # Representational shift
    cosine_dist: float             # cos dist between original and ablated hidden states
    cosine_dist_control: float     # cos dist on random ablation (same k, random experts)

def run_ablation(
    model,
    texts: list[str],
    target_experts: list[tuple[int, int]],
    *,
    k_values: list[int] = [1, 3, 5, 10],
    n_control: int = 5,            # random ablation controls
) -> dict[int, AblationResult]:
    """
    For each k:
      1. Select top-k experts for this dimension
      2. Hook: zero out these experts' output in MoE layers
      3. Forward pass → extract ablated hidden states
      4. Run probing + linear probe + cosine distance
      5. Repeat with random experts (× n_control)
    """
    ...
```

**预期**: 对于高 selectivity 的维度 (如 social_presence, |r|=0.807), k=10 的 ablation 应该导致 probing r 显著下降 (>20% drop). 对于低 selectivity 的维度, drop 可能较小.

---

## 4. Experiment D 收尾

### 4.1 待确认完成的 D1 分析

| 分析 | 文件 | 状态 |
|------|------|:--:|
| D1a: 缺失维度相关性 (social_hierarchy, ingroup_outgroup) | `validate_annotations.py` | **待确认** |
| D1b: 多元回归 R² | 同上 | **待确认** |
| D1c: Permutation test (10K shuffles) | 同上 | **待确认** |
| D1d: Bootstrap 95% CI | 同上 | **待确认** |

### 4.2 需要做的: 确认 `validate_annotations.py` 的实际输出

检查 `~/data_brainScope/validation/` 目录下的输出文件是否完整. 如有缺失, 补充计算.

### 4.3 D2-D4 的补充输出

按照 `experiment_d_plan.md` 和 `experiment_d_code.md` 的规格, 生成所有 planned outputs. 如果 `validate_annotations.py` 已经处理了全部, 只需确认.

---

## 5. Visualization — 主图规格

### 5.1 Figure 2: Main Sankey + Selectivity Summary

**Panel A: Community-block Sankey**

- 所有 40 层 × 6 社区 → 社区级流图 (当前 `viz_sankey.py` 的输出)
- 颜色: 6 认知类别的 hue
- 标注: 关键脑区用 callout 标出 (如 "Social Presence Region: L08 E069 r=+0.807")
- 如果社区检测方法更新 → 重新渲染 Sankey

**Panel B: Per-dimension top selective experts**

- Heatmap: dimensions (rows) × top-5 experts (columns)
- Cell = Spearman r, color-coded by value and sign
- 标注 FDR significance

### 5.2 Figure 3: Causal Validation

**Panel A: Shuffle control**
- Histogram: null distribution of max |r| (from shuffle) + vertical line = true max |r|
- 每个 panel 一个维度, select 4 representative dims

**Panel B: Gradient validation**
- Scatter: per-expert Spearman r vs ridge coefficient
- One point per expert, colored by layer
- Annotate rank correlation

**Panel C: Ablation**
- Line plot: k (1, 3, 5, 10) → probing r drop
- 4-6 lines (one per dimension)
- Error bars from random ablation controls

### 5.3 Supp Figures

| 图 | 内容 |
|----|------|
| Supp Fig SX.1 | Full 31-dim selectivity heatmap (31 rows × top-20 experts) |
| Supp Fig SX.2 | Community comparison: category-first vs graph-based (if both done) |
| Supp Fig SX.3 | Per-brain-region layer distribution bar charts |
| Supp Fig SX.4 | Token trajectory traces for all 31 dims (extended from current 4) |

---

## 6. 代码结构

### 6.1 文件树

```
src/brainscope/
  act2/
    __init__.py
    config.py                # 常量: 路径, 维度列表, taxonomy
    selectivity.py           # Selectivity maps + 统计推断 (§2.1)
    cooccurrence.py          # Co-occurrence 统计检验 (§2.2)
    communities_graph.py     # Graph-based community detection (§2.3)
    communities_compare.py   # 社区检测方法对比
    brain_regions.py         # Brain region characterization (§2.4)
    causal.py                # Shuffle control + gradient + ablation (§3)
    plotting.py              # Act 2 专用可视化
    cli.py                   # CLI

  # 已有文件 (可能只需要修改)
  cooccurrence.py            # 现有 co-occurrence 计算 → act2/cooccurrence.py 扩展
  communities.py             # 现有 community detection → 可能需要 refactor
  viz_sankey.py              # 现有 Sankey → 可能需要更新
  viz_supplementary.py       # 现有 supplementary Sankeys

scripts/
  act2_selectivity.py        # 跑 selectivity with inference
  act2_cooccurrence_stats.py # 跑 co-occurrence stats
  act2_communities.py        # 跑 graph community detection
  act2_brain_regions.py      # 跑 brain region characterization
  act2_causal.py             # 跑全部 causal validation
  act2_visualize.py          # 生成全部 Act 2 图表

tests/
  test_act2_selectivity.py
  test_act2_cooccurrence.py
  test_act2_communities.py
  test_act2_causal.py
```

### 6.2 核心接口

```python
# brain_regions.py — 最终产出

@dataclass
class BrainAtlas:
    """完整的 MoE 认知脑区图谱."""
    n_layers: int
    n_experts: int
    n_regions: int

    # Per-node properties
    node_region: np.ndarray          # (n_layers * n_experts,) community id
    node_dominant_dim: list[str]     # per-node dominant cognitive dimension

    # Per-region properties
    regions: list[BrainRegion]

    # Cross-region properties
    region_overlap_matrix: np.ndarray  # (n_regions, n_regions) Jaccard
    region_cooccurrence_matrix: np.ndarray  # inter-region co-occurrence density

    # Validation
    shuffle_passed: bool
    gradient_rank_corr: float
    ablation_summary: dict[str, AblationResult]

def build_brain_atlas(
    selectivity: SelectivityResult,
    cooc: CooccurrenceStats,
    communities: GraphCommunities,
    labels: dict[int, CommunityLabel],
    causal_results: CausalResults,
) -> BrainAtlas:
    """Assemble the complete brain atlas."""
    ...
```

---

## 7. 成功标准

### 7.1 必须达到

| 标准 | 门槛 |
|------|------|
| All 31 dims' max \|r\| survive shuffle control (p < 0.01 FDR) | **必须** |
| Gradient rank correlation > 0.4 (mean across dims) | **必须** |
| For at least 3/6 tested dims: ablation k=10 causes probing r drop > 15% | **必须** |
| Community modularity > 0.3 (or similar threshold indicating non-random structure) | **必须** |

### 7.2 期望但非必须

| 标准 | 门槛 |
|------|------|
| Graph-based communities 与 category-first communities AMI > 0.5 | 期望 |
| Brain region intra/inter density ratio > 2.0 for top-5 regions | 期望 |
| Ablation effect specificity: target dim drop > control dim drop | 期望 |
| 31-dim selectivity 的 per-dim max \|r\| 分布与 Act 1 probing r 分布相关 | 期望 |

---

## 8. 实施阶段

### Phase 1: Selectivity 精炼 (0.5-1天)

| 步骤 | 内容 |
|:--:|------|
| 1.1 | 基于现有 `selectivity_maps_full.npz`, 计算 per-cell p-value + FDR |
| 1.2 | 实现 permutation null (shuffle dim scores 1000×) |
| 1.3 | 生成 Table 2a (per-dim top-5 with p-values) |

### Phase 2: Co-occurrence 精炼 (1天)

| 步骤 | 内容 |
|:--:|------|
| 2.1 | 基于现有 `cooccurrence.npz` 计算 expected / residual / z-score |
| 2.2 | FDR edge filtering |
| 2.3 | 生成 co-occurrence statistics summary |

### Phase 3: Community Detection (1-2天)

| 步骤 | 内容 |
|:--:|------|
| 3.1 | 实现 graph-based community detection (Spectral preferred) |
| 3.2 | Run + tune n_components |
| 3.3 | Compare with existing communities |
| 3.4 | 决定最终使用哪个方法 → 更新 Sankey 渲染 |

### Phase 4: Brain Region Characterization (0.5天)

| 步骤 | 内容 |
|:--:|------|
| 4.1 | 计算 per-region: layer distribution, dim profile, intra/inter density |
| 4.2 | 生成 brain region summary table |

### Phase 5: Causal Validation (2-3天)

| 步骤 | 内容 |
|:--:|------|
| 5.1 | Shuffle control: 100 shuffles × selectivity + community |
| 5.2 | Gradient validation: ridge regression per dim + rank correlation |
| 5.3 | Ablation: hook MoE layers (zero-ablation 优先; fallback activation patching), run probing on ablated model |

### Phase 6: Visualization + 收尾 (1-2天)

| 步骤 | 内容 |
|:--:|------|
| 6.1 | 更新 Sankey (如果需要) |
| 6.2 | 生成 causal validation 图表 |
| 6.3 | Experiment D 收尾确认 |

---

## 9. 风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|------|:--:|------|------|
| Shuffle control 显示某些 dims 不显著 | 低 | 中 | 去掉不显著的 dims; 报告哪些 dims 通过了. 31→可能剩 20+. |
| Gradient rank corr < 0.3 | 中 | 中 | 检查 probe r (如果 probe r 本身低, gradient 不可靠). 使用更复杂的 probe (kernel ridge). |
| Ablation 效应太小 (< 10% drop) | 中 | 高 | 增大 k (到 20-30); 或用 expert activation suppression (×0.5) 代替 zero-ablation. |
| Graph community detection 结果与 category-first 不一致 | 中 | 低 | 两种方法产生不同的有效视角. 报告不一致并讨论. 可能最终保留 category-first (更可解释). |
| Co-occurrence 统计检验后大量边不显著 | 中 | 低 | 使用更宽松的 threshold (p<0.05 vs p<0.001); 或报告 edge count reduction. 即使边少也可以做社区检测. |
| Ablation 实现复杂 (hook MoE 内部) | 中-高 | 高 | Qwen fine-grained MoE 的 expert 输出可能难以单独 zero-out. 备选: 用 activation patching (添加 perturbation vector) 代替 zero-ablation. |
