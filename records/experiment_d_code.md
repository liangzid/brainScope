# Experiment D: Code Implementation Plan

> **Status**: Planning
> **Target**: One script that produces all data needed for Figure 2, Table 1, and Supplementary Figures S1–S2.
> **Depends on**: `miao2025_annotated_v4.parquet` (already exists), `manifest_annotated.parquet` (already exists), `embeddings.npy` (already exists)

---

## 1. Background

Before using the benchmark corpus (9,388 LLM-annotated narrative units) for MoE selectivity analysis, we must validate that the LLM's cognitive annotations are trustworthy. The Miao2025 dataset (72 narrative situations with human social/ToM ratings) provides the only ground truth for this validation.

The LLM (DeepSeek-V4-Flash) scored both the Miao2025 situations and the benchmark units on the same 29 cognitive dimensions. On Miao2025, we can compare LLM scores against human ratings for the 5 social-cognition dimensions and 3 Theory-of-Mind dimensions. On the benchmark, where no human ratings exist, we validate the annotation structure through convergent/discriminant validity and classification coherence.

## 2. Target

Produce a single script `validate_annotations.py` at the project root that:

1. Loads `miao2025_annotated_v4.parquet` and `manifest_annotated.parquet`
2. Computes all statistics needed for Figure 2, Table 1, and Supplementary Figures/Tables
3. Writes structured output files to `~/data_brainScope/validation/`

## 3. Output Files

All outputs go to `~/data_brainScope/validation/`:

| File | Content | Used by |
|------|---------|---------|
| `miao_correlations.csv` | 8×5 table: raw r, partial r, meta r, CI, p | Table 1, Fig 2b |
| `miao_scatter_data.csv` | 72 rows: narrative, LLM score, human score, residual | Fig 2a |
| `per_narrative_rs.csv` | 8 rows × 2 targets: per-narrative r + CI | Fig 2b forest |
| `corr_matrix_29.csv` | 29×29 Pearson r matrix | Fig S1 |
| `block_corr_matrix_6.csv` | 6×6 block-averaged |r| matrix | Fig 2c |
| `dendrogram_order.json` | Dimension order from hierarchical clustering | Fig S1 |
| `regression_results.json` | R², β, SE, t, p for both models | Table 1 composites |
| `face_validity.csv` | Top-3 + bottom-3 excerpts per dimension | Table S1 |
| `cluster_coherence.csv` | Within/between similarity + silhouette per category | Table S2 |

## 4. Script Structure

```
validate_annotations.py
├── §0 — Config: paths, constants, dimension taxonomy
├── §1 — load_data() → miao_df, bench_df
├── §2 — miao_correlations() → all D1 statistics
│   ├── raw_correlations()
│   ├── partial_correlations()     # regress out narrative dummies
│   ├── per_narrative_meta()       # Fisher-z meta-analysis
│   ├── bootstrap_ci()             # per-narrative bootstrap CIs
│   └── multivariate_regression()  # R² for composite models
├── §3 — convergent_validity() → D2 statistics
│   ├── full_29x29_corr()
│   ├── hierarchical_cluster()
│   └── block_average_6x6()
├── §4 — face_validity() → top/bottom excerpts
├── §5 — cluster_coherence() → D3 statistics
│   ├── within_between_similarity()
│   └── silhouette_scores()
└── §6 — write_all()
```

## 5. Function Specifications

### 5.1 `raw_correlations(df) → pd.DataFrame`

```python
# For each (llm_dim, human_target) pair:
#   compute Pearson r, Spearman ρ, p-values
# Returns DataFrame with columns:
#   dimension, target, raw_r, raw_p, spearman_rho, spearman_p
```

**Dimensions tested**:
- `social_presence`, `social_hierarchy`, `conflict`, `cooperation`, `ingroup_outgroup` → `mean_social`
- `tom_overall`, `tom_emotion`, `tom_deception` → `mean_tom`

### 5.2 `partial_correlations(df) → pd.DataFrame`

```python
# For each pair, regress both LLM score and human score on
# narrative dummy variables (7 dummies for 8 narratives).
# Then correlate the residuals.
# Returns same columns as raw_correlations, plus partial_r, partial_p.
```

OLS via `np.linalg.solve(X.T @ X, X.T @ y)` — no statsmodels dependency.

### 5.3 `per_narrative_meta(df) → pd.DataFrame`

```python
# For each pair and each narrative (n=9 per narrative):
#   compute Pearson r
# Fisher-z transform: z = arctanh(r)
# Meta-analytic mean: mean_r = tanh(mean(z))
# One-sample t-test on z values: H0: mean(z) = 0
# Also: bootstrap 95% CI for each per-narrative r (10,000 resamples)
# Returns DataFrame with:
#   dimension, target, narrative, r, r_lower, r_upper,
#   meta_r, meta_z, meta_t, meta_p
```

**Rationale for Fisher-z**: Pearson r is not normally distributed but Fisher-z is. This allows valid t-testing and CI construction on the transformed values.

### 5.4 `bootstrap_ci(x, y, n_boot=10000) → (r, lower, upper)`

```python
# Bootstrap percentile CI for Pearson r.
# Resample (x, y) pairs with replacement, recompute r, take 2.5% and 97.5%.
```

### 5.5 `multivariate_regression(df) → dict`

```python
# Model 1: mean_social ~ social_presence + social_hierarchy +
#                    conflict + cooperation + ingroup_outgroup
# Model 2: mean_tom ~ tom_overall + tom_emotion + tom_deception
#
# Returns: {model_name: {R2, adj_R2, F, F_p, predictors: [{name, beta, se, t, p}]}}
```

### 5.6 `full_29x29_corr(bench_df) → pd.DataFrame`

```python
# Compute 29×29 Pearson correlation matrix from benchmark (n=9,388).
# Use only the 29 LLM dimension columns.
# Returns 29×29 DataFrame.
```

### 5.7 `hierarchical_cluster(corr_matrix) → list[str]`

```python
# Ward's method on 1 - |r| distance.
# Returns dimension names in dendrogram order.
```

### 5.8 `block_average_6x6(corr_matrix, taxonomy) → pd.DataFrame`

```python
# taxonomy = {
#   "Social": ["social_presence","social_hierarchy","conflict","cooperation","ingroup_outgroup"],
#   "ToM": ["tom_overall","tom_emotion","tom_deception"],
#   "Emotion": ["valence","arousal","fear","anger","joy","sadness","disgust","surprise"],
#   "Moral": ["care_harm","fairness","loyalty","authority","sanctity","liberty"],
#   "Narrative": ["narrative_complexity","temporal_structure","dialogue_ratio","character_density","causality"],
#   "Epistemic": ["factual_density","logical_reasoning","uncertainty","planning"],
# }
#
# For each pair of categories, compute mean |r| of all dimension pairs.
# Returns 6×6 DataFrame.
```

### 5.9 `face_validity(bench_df, n=3) → pd.DataFrame`

```python
# For each of the 29 dimensions:
#   top_n: n units with highest score, extract first 80 chars of text
#   bottom_n: n units with lowest score, extract first 80 chars
# Returns DataFrame with:
#   dimension, rank, score, excerpt, is_top
```

### 5.10 `within_between_similarity(bench_df, embeddings, taxonomy) → pd.DataFrame`

```python
# For each parent category:
#   dominant_dim = the dimension with highest score in that category
#   within = mean cosine similarity between units with same dominant_dim
#   between = mean cosine similarity to units with different dominant_dim
#   ratio = within / between
# Returns DataFrame with: category, within, between, ratio
```

The `embeddings` matrix (9,388 × n_dims) is loaded from `embeddings.npy` in the benchmark_full directory.

### 5.11 `silhouette_scores(bench_df, taxonomy) → pd.DataFrame`

```python
# For each parent category:
#   Use the 29-dim score vector as feature space
#   dominant_dim as cluster label
#   Compute silhouette score (sklearn.metrics.silhouette_score)
# Returns DataFrame with: category, silhouette
```

## 6. Dependencies

```python
# stdlib
import json
from pathlib import Path

# existing project deps (already in pyproject.toml)
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_1samp
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
```

No new dependencies beyond what's already in the project.

## 7. Edge Cases & Defensive Checks

| Issue | Handling |
|-------|----------|
| `mean_tom` restricted range (CV=0.16) | Print warning + report as limitation; don't block |
| LLM scores are discrete (multiples of 10) | Report Spearman ρ alongside Pearson r |
| Per-narrative n=9 (low power) | Use bootstrap CI rather than asymptotic; report CI width |
| Missing values in benchmark | `dropna()` per dimension before computing correlations |
| Empty `embeddings.npy` or wrong shape | Check shape matches `len(bench_df)`, raise clear error |

## 8. Execution

```bash
uv run python validate_annotations.py
```

Expected runtime: < 30 seconds on the existing parquet files.

## 9. Integration with Existing Codebase

The script is self-contained (no new library code in `src/brainscope/`). This is intentional:
- Validation is a one-off analysis, not a reusable pipeline step
- It reads existing parquet outputs, doesn't produce new parquet intermediates
- If needed later, the correlation functions can be extracted into `src/brainscope/validate.py`
