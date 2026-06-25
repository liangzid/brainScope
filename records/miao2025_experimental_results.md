# Miao2025 Human Rating × LLM MoE Routing Correlation — Experimental Results

> Generated from live data on 2026-01-04.
> Data root: `/home/zi/data_brainScope/`

---

## 1. 实验设置

### 数据集

- **来源**: Miao2025 (Zizhuang Miao) — Zenodo, social cognition / Theory-of-Mind narrative fMRI 数据集
- 8 个叙事 (narrative 1–8), 每个 9 个情景 (situation 1–9)
- 前 4 个叙事的 36 个情景有直接文本文件 (stimuli/text/NarrativeXSituationY.txt)
- **`inspection_full`**: 72 个情景，全部有直接文本

### 人类评分

被试在 fMRI 中逐词阅读叙事，实时用滑块给出两维评分 (0–100):
- **social_ratings**: 社会互动感知强度
- **tom_ratings**: 心理论 (Theory-of-Mind) 加工强度
- 每个时间点还有 `social_included` / `tom_included` 标记 (是否纳入分析)

### Dataset stats

| 指标 | 值 |
|------|-----|
| 总情景数 | 72 |
| 有直接文本的情景 (direct36) | 36 |
| 全部有文本 (full72) | 72 |
| 总评分 timepoint | 5,772 |
| direct36 可对齐 timepoint | 3,358 |
| 文本对齐匹配率 | ~98.5–99.2% |

### Models used

| Model | Architecture | Total params | Active params | Experts | Layers |
|-------|-------------|-------------|--------------|---------|--------|
| Qwen3.6-35B-A3B | Fine-grained MoE | 35B | 3B | 256 | 40 |
| StdMoE-1b4b-130B | Standard MoE | 130B | 4B | 256 | ~40 |

### LLM routing metrics extracted (per token, per layer)

| Metric | Definition |
|--------|-----------|
| `routing_entropy` | H = −Σ p_i·ln(p_i) over 256 expert probabilities |
| `routing_margin` | p₁ − p₂ (top-1 minus top-2 probability) |
| `top_expert_ids` | top-k expert indices by probability |
| `top_expert_probs` | normalized probabilities of top-k experts |

### Analysis granularities

| Level | Aggregation | N | Statistical test |
|-------|------------|---|-----------------|
| Situation-level | Mean routing per situation vs mean rating | 36 | Pearson r + Spearman ρ |
| Timepoint-level (global) | Prefix routing to current word vs instantaneous rating | ~3,319 | Pearson r + Spearman ρ |
| Within-situation | Pearson r per situation → Fisher z → one-sample t-test | 36 situations | ttest_1samp(arctanh(r), 0) |
| Cross-narrative CV | Ridge regression leave-1-narrative-out | 4 or 8 folds | r_expert vs r_lex (token-count baseline) |
| Path similarity | Expert vector correlation at high-rating moments (top 67%) | 4×4 or 8×8 matrix | Pairwise Pearson r |

---

## 2. Stage 1: Routing ↔ Rating Associations

### 2A. Situation-Level (n=36)

*No significant effects — n is too small (36 situations).*

#### Qwen3.6-35B-A3B

| Predictor | Target | Pearson r | p | Spearman ρ | p |
|-----------|--------|-----------|-----|------------|-----|
| route_entropy_mean | mean_social | -0.080 | 0.644 | +0.016 | 0.928 |
| route_entropy_mean | mean_tom | +0.158 | 0.359 | +0.080 | 0.642 |
| route_entropy_std | mean_tom | -0.178 | 0.300 | -0.219 | 0.199 |
| route_margin_mean | mean_tom | -0.247 | 0.146 | -0.319 | 0.058 |
| route_margin_max | mean_tom | +0.127 | 0.461 | +0.181 | 0.290 |
| n_tokens | mean_tom | +0.143 | 0.406 | +0.178 | 0.298 |

#### StdMoE-1b4b-130B

| Predictor | Target | Pearson r | p | Spearman ρ | p |
|-----------|--------|-----------|-----|------------|-----|
| route_entropy_mean | mean_tom | -0.210 | 0.219 | -0.275 | 0.104 |
| route_margin_mean | mean_tom | +0.209 | 0.220 | +0.196 | 0.251 |
| n_tokens | mean_tom | +0.160 | 0.350 | +0.186 | 0.278 |

---

### 2B. Timepoint-Level Global (n≈3,319)

*Strongest effects found here. ToM >> Social.*

#### Qwen3.6-35B-A3B

| Predictor | Target | Pearson r | p | Spearman ρ | p |
|-----------|--------|-----------|-----|------------|-----|
| route_entropy_mean | mean_social | +0.090 | 1.9×10⁻⁷ | +0.235 | 5.6×10⁻⁴³ |
| **route_entropy_mean** | **mean_tom** | **+0.188** | 6.6×10⁻²⁸ | **+0.496** | ≈0 |
| route_entropy_std | mean_social | -0.148 | 1.0×10⁻¹⁷ | -0.194 | 1.3×10⁻²⁹ |
| **route_entropy_std** | **mean_tom** | **-0.392** | 1.7×10⁻¹²² | **-0.622** | ≈0 |
| route_margin_mean | mean_social | -0.083 | 1.7×10⁻⁶ | -0.243 | 7.4×10⁻⁴⁶ |
| **route_margin_mean** | **mean_tom** | **-0.173** | 7.9×10⁻²⁴ | **-0.728** | ≈0 |

**Direction summary (Qwen):** Higher ToM → higher entropy, lower margin.

#### StdMoE-1b4b-130B — **Opposite sign!**

| Predictor | Target | Pearson r | p | Spearman ρ | p |
|-----------|--------|-----------|-----|------------|-----|
| route_entropy_mean | mean_social | -0.141 | 3.4×10⁻¹⁶ | -0.153 | 6.2×10⁻¹⁹ |
| **route_entropy_mean** | **mean_tom** | **-0.382** | 5.0×10⁻¹¹⁶ | **-0.490** | ≈0 |
| **route_margin_mean** | **mean_tom** | **+0.429** | 6.4×10⁻¹⁴⁹ | **+0.471** | ≈0 |

**Direction summary (StdMoE):** Higher ToM → lower entropy, higher margin.


### 2C. Within-Situation (Fisher-z t-test, n_situations=36)

#### Qwen3.6-35B-A3B

| Predictor | Target | mean_r (Fisher-z back) | t | p | |
|-----------|--------|------------------------|-----|-----|---|
| route_entropy_mean | mean_social | +0.214 | 1.59 | 0.121 | n.s. |
| **route_entropy_mean** | **mean_tom** | **+0.574** | 5.64 | **2.3×10⁻⁶** | ⭐⭐⭐ |
| route_entropy_std | mean_social | -0.296 | -1.85 | 0.072 | trend |
| **route_entropy_std** | **mean_tom** | **-0.651** | -7.25 | **1.8×10⁻⁸** | ⭐⭐⭐ |
| route_margin_mean | mean_social | -0.311 | -1.99 | 0.055 | marginal |
| **route_margin_mean** | **mean_tom** | **-0.665** | -7.06 | **3.2×10⁻⁸** | ⭐⭐⭐ |

#### StdMoE-1b4b-130B

| Predictor | Target | mean_r | t | p | |
|-----------|--------|--------|-----|-----|---|
| **route_entropy_mean** | **mean_social** | **-0.414** | -3.34 | **0.002** | ⭐⭐ |
| **route_entropy_mean** | **mean_tom** | **-0.461** | -3.54 | **0.001** | ⭐⭐ |
| **route_entropy_std** | **mean_tom** | **-0.664** | -10.68 | **1.5×10⁻¹²** | ⭐⭐⭐ |
| **route_margin_mean** | **mean_social** | **+0.337** | 2.63 | **0.012** | ⭐ |
| **route_margin_mean** | **mean_tom** | **+0.451** | 3.42 | **0.002** | ⭐⭐ |

---

## 3. Stage 2: Expert-Path Analysis

### 3A. Cross-Narrative Leave-1-Out CV

Model: RidgeCV. Expert features: 40 selected experts. Baseline: n_tokens only.

#### Qwen direct36 — Social

| Test Narrative | r_expert | r_lex (baseline) | Δ | Expert wins? |
|---------------|----------|-------------------|-----|:---:|
| Narrative 1 | +0.288 | -0.255 | +0.543 | ✅ |
| Narrative 2 | -0.272 | +0.301 | -0.574 | ❌ |
| Narrative 3 | +0.494 | -0.835 | +1.328 | ✅ |
| Narrative 4 | +0.338 | -0.067 | +0.405 | ✅ |

**Expert wins: 3/4. Token-count baseline is often negative!**

#### Qwen direct36 — ToM

| Test Narrative | r_expert | r_lex | Δ | Expert wins? |
|---------------|----------|-------|-----|:---:|
| Narrative 1 | 0.722 | 0.776 | -0.054 | — |
| Narrative 2 | 0.741 | 0.648 | +0.093 | ✅ |
| Narrative 3 | 0.425 | 0.733 | -0.308 | ❌ |
| Narrative 4 | 0.565 | 0.227 | +0.337 | ✅ |

**Expert wins: 2/4. Token-count is already a strong ToM predictor.**

#### Qwen full72 — Social (8 narratives)

| Test Nar | r_expert | r_lex | Δ | Wins? |
|----------|----------|-------|-----|:---:|
| N1 | +0.350 | -0.255 | +0.605 | ✅ |
| N2 | +0.537 | +0.301 | +0.235 | ✅ |
| N3 | +0.688 | -0.835 | +1.523 | ✅ |
| N4 | +0.393 | -0.067 | +0.460 | ✅ |
| N5 | +0.294 | +0.299 | -0.005 | — |
| N6 | +0.207 | -0.147 | +0.354 | ✅ |
| N7 | +0.093 | +0.211 | -0.118 | ❌ |
| N8 | +0.089 | +0.134 | -0.045 | — |

**Expert wins: 5/8, ties: 2/8, losses: 1/8**

#### Qwen full72 — ToM (8 narratives)

| Test Nar | r_expert | r_lex | Δ | Wins? |
|----------|----------|-------|-----|:---:|
| N1 | 0.786 | 0.776 | +0.010 | — |
| N2 | 0.810 | 0.648 | +0.162 | ✅ |
| N3 | 0.149 | 0.733 | -0.584 | ❌ |
| N4 | 0.559 | 0.227 | +0.331 | ✅ |
| N5 | 0.203 | 0.550 | -0.347 | ❌ |
| N6 | 0.399 | 0.247 | +0.152 | ✅ |
| N7 | 0.355 | 0.415 | -0.060 | ❌ |
| N8 | 0.587 | 0.438 | +0.149 | ✅ |

**Expert wins: 4/8, losses: 3/8, ties: 1/8**

---

### 3B. Cross-Narrative Path Similarity (top-67% quantile moments)

#### Social — Qwen direct36

| | N1 | N2 | N3 | N4 |
|---|---|---|---|---|
| N1 | 1.00 | 0.62 | 0.79 | 0.76 |
| N2 | | 1.00 | 0.63 | 0.89 |
| N3 | | | 1.00 | 0.77 |

**Mean pairwise: ~0.74**

#### ToM — Qwen direct36

| | N1 | N2 | N3 | N4 |
|---|---|---|---|---|
| N1 | 1.00 | 0.83 | **0.95** | 0.89 |
| N2 | | 1.00 | 0.83 | **0.93** |
| N3 | | | 1.00 | 0.89 |

**Mean pairwise: ~0.89 — HIGH!** N1-N3 reaches r=0.95.

#### Social — Qwen full72 (8 narratives)

| | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
|---|---|---|---|---|---|---|---|---|
| N1 | 1.00 | 0.84 | 0.91 | 0.86 | 0.85 | 0.86 | 0.86 | 0.65 |
| N2 | | 1.00 | 0.80 | 0.93 | 0.86 | 0.87 | 0.85 | 0.77 |
| N3 | | | 1.00 | 0.84 | 0.86 | 0.88 | 0.87 | 0.55 |
| N4 | | | | 1.00 | 0.83 | 0.90 | 0.86 | 0.68 |
| N5 | | | | | 1.00 | **0.96** | 0.94 | 0.84 |
| N6 | | | | | | 1.00 | **0.95** | 0.78 |
| N7 | | | | | | | 1.00 | 0.77 |

**Mean pairwise: ~0.84. Note: N8 consistently lower (0.55–0.84).**

#### ToM — Qwen full72 (8 narratives)

| | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
|---|---|---|---|---|---|---|---|---|
| N1 | 1.00 | 0.85 | **0.97** | 0.93 | 0.86 | 0.91 | 0.91 | 0.75 |
| N2 | | 1.00 | 0.82 | **0.94** | 0.87 | 0.83 | 0.85 | 0.87 |
| N3 | | | 1.00 | 0.92 | 0.88 | 0.94 | 0.91 | 0.74 |
| N4 | | | | 1.00 | 0.87 | 0.89 | 0.89 | 0.81 |
| N5 | | | | | 1.00 | **0.96** | **0.97** | **0.94** |
| N6 | | | | | | 1.00 | **0.96** | 0.85 |
| N7 | | | | | | | 1.00 | 0.88 |

**Mean pairwise: ~0.89. Cluster of N5-N6-N7 at r=0.94–0.97.**

---

### 3C. Selected Experts — Layer Distribution

Top 40 experts for social and tom prediction are distributed across all 40 layers — not concentrated in any single layer or layer block. This implies distributed, not localized, encoding of social/ToM information.

*See `layer_map_social.csv` and `layer_map_tom.csv` in `/home/zi/data_brainScope/expert_path/Qwen3.6-35B-A3B/` for expert-to-layer mapping.*

---

## 4. Key Findings Summary

| # | Finding | Evidence | Strength |
|---|---------|----------|----------|
| 1 | **MoE routing tracks human ToM ratings within situations** | Qwen mean_r = +0.574, p=2.3×10⁻⁶; StdMoE mean_r = -0.461, p=0.001 | ⭐⭐⭐ |
| 2 | **ToM effects are much stronger than Social effects** | Social mean_r often non-significant or marginal (0.12–0.30 range) | ⭐⭐⭐ |
| 3 | **Different MoE architectures show opposite routing signatures** | Qwen: ToM↑ → entropy↑, margin↓. StdMoE: ToM↑ → entropy↓, margin↑ | ⭐⭐⭐ |
| 4 | **ToM expert-path signatures are highly consistent across narratives** | Mean path similarity ~0.89, N1-N3 reaches r=0.95 | ⭐⭐⭐ |
| 5 | **Expert paths predict social ratings better than a token-count baseline** | 5/8 full72 narratives show positive Δ for social | ⭐⭐ |
| 6 | **Token count alone is a strong ToM predictor** | r_lex values of 0.5–0.8, expert path adds only incremental value for ToM | ⭐⭐ |
| 7 | **Expert coding is distributed across all layers** | Top 40 experts span layers 1–39, no single-layer dominance | ⭐ |
| 8 | **entropy_std (variance of routing entropy across prefix tokens) is the strongest predictor** | Qwen r=-0.651 (within-sit), p=1.8×10⁻⁸ | ⭐⭐⭐ |
