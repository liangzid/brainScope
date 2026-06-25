# Benchmark Experiments — Detailed Results Report

> Generated from live data on 2026-01-04.
> Data root: `/home/zi/data_brainScope/`
> Model: Qwen3.6-35B-A3B (40 layers, 256 experts)

---

## 1. Experiment Overview

Three experiments use the benchmark dataset (9,388 annotated narrative units):

| # | Experiment | Script | What it does |
|---|-----------|--------|--------------|
| A | **Selectivity Maps** | `compute_selectivity.py` | Per-dimension (layer, expert) Spearman r — which experts are "tuned" to each cognitive dimension? |
| B | **Token Trajectory Analysis** | `run_trajectory_layers.py` | Trace expert activation across tokens for top-scoring units |
| C | **Layer-wise Selectivity** | `run_trajectory_layers.py` | Which layers carry the most cognitive-dimension information? |

Additionally:
| D | **LLM Annotation Validation** | `miao2025_annotated_v4.parquet` | How well do DeepSeek-V4-Flash's 29-dim scores correlate with human ratings? |

---

## 2. Experiment A: Selectivity Maps

### Method

For each of 16 key cognitive dimensions, compute the Spearman correlation between:
- **X**: expert activation frequency in layer *l*, expert *e* across all 9,388 units
- **Y**: the LLM-assigned score (0–100) for that dimension

Result: a 40×256 matrix per dimension, where each cell is `r(layer, expert, dimension)`.

```python
# Core computation (compute_selectivity.py)
for l in range(40):
    for e in range(256):
        r, _ = spearmanr(activations[:, l, e], scores)
        r_map[l, e] = r
```

### 2A. Per-Dimension Max |r|

| Dimension | max\|r\| | Sign | Layer | Expert |
|-----------|----------|------|-------|--------|
| **social_presence** | **0.8073** | + | L08 | E069 |
| **factual_density** | **0.7820** | – | L24 | E181 |
| **tom_emotion** | **0.7593** | + | L17 | E050 |
| conflict | 0.7452 | + | L18 | E056 |
| fear | 0.7311 | + | L26 | E199 |
| anger | 0.7154 | + | L10 | E158 |
| tom_overall | 0.7023 | + | L17 | E050 |
| joy | 0.6839 | + | L25 | E018 |
| tom_deception | 0.6376 | + | L18 | E056 |
| cooperation | 0.6048 | + | L25 | E018 |
| causality | 0.5930 | + | L15 | E032 |
| uncertainty | 0.5910 | + | L16 | E211 |
| care_harm | 0.5839 | + | L17 | E056 |
| narrative_complexity | 0.5721 | + | L18 | E222 |
| sadness | 0.5684 | + | L19 | E068 |
| fairness | 0.5469 | + | L18 | E114 |

### Key Findings from Selectivity Maps

1. **social_presence has the strongest single-expert signal** (r=+0.807 at L08/E069). A single expert in a middle layer strongly tracks whether text involves social interactions.
2. **factual_density is the only dimension with NEGATIVE correlation** (r=-0.782 at L24/E181). Expert E181 in layer 24 is actively *suppressed* in high-factual-density text — and the same expert has positive r for ToM and emotion dimensions (it's a "narrative vs. factual" polarity indicator).
3. **All other 14 dimensions show positive correlation** — meaning expert activation *increases* with the cognitive dimension score.
4. **Effect sizes are large**: 0.55–0.81 Spearman r for the strongest expert per dimension.

### 2B. Top-5 (Layer, Expert) per Dimension

| Dimension | #1 | #2 | #3 | #4 | #5 |
|-----------|----|----|----|----|-----|
| tom_overall | L17/E050 +0.70 | L15/E207 +0.70 | L08/E069 +0.69 | L20/E069 +0.69 | L24/E181 +0.68 |
| tom_emotion | L17/E050 +0.76 | L07/E001 +0.76 | L24/E181 +0.74 | L12/E181 +0.72 | L17/E056 +0.71 |
| tom_deception | L18/E056 +0.64 | L19/E045 +0.63 | L17/E067 +0.60 | L19/E068 +0.55 | L11/E122 +0.54 |
| social_presence | L08/E069 +0.81 | L14/E061 +0.76 | L15/E088 +0.76 | L05/E024 +0.75 | L26/E061 +0.75 |
| conflict | L18/E056 +0.75 | L10/E158 +0.74 | L15/E032 +0.71 | L17/E067 +0.70 | L05/E035 +0.67 |
| fear | L26/E199 +0.73 | L14/E199 +0.72 | L18/E222 +0.71 | L24/E133 +0.70 | L12/E133 +0.68 |
| anger | L10/E158 +0.72 | L18/E056 +0.71 | L17/E067 +0.70 | L05/E035 +0.67 | L22/E158 +0.66 |
| sadness | L19/E068 +0.57 | L18/E222 +0.54 | L25/E156 +0.52 | L13/E156 +0.52 | L21/E145 +0.52 |
| joy | L25/E018 +0.68 | L13/E018 +0.65 | L27/E071 +0.55 | L22/E143 +0.54 | L19/E040 +0.52 |
| factual_density | L24/E181 **–0.78** | L12/E181 **–0.77** | L07/E001 **–0.76** | L13/E048 **–0.76** | L34/E171 **–0.76** |
| uncertainty | L16/E211 +0.59 | L24/E133 +0.55 | L28/E211 +0.52 | L25/E156 +0.52 | L12/E133 +0.52 |

### 2C. Cross-Dimension Expert Overlap (Top-20 per dimension)

**Most overlapping dimensions** (share the most experts among their top-20):

| Dim1 | Dim2 | Shared experts | Interpretation |
|------|------|:---:|------|
| conflict | anger | **19** | Nearly identical expert signatures |
| conflict | causality | **19** | Conflict ↔ causal chains share routing |
| conflict | narrative_complexity | **18** | Complex conflict scenes |
| anger | causality | **18** | Anger drives causal events |
| anger | narrative_complexity | **17** | |
| tom_deception | narrative_complexity | **15** | Deception → complex narrative structure |
| tom_deception | conflict | **14** | Deception involves interpersonal conflict |
| tom_deception | anger | **14** | |
| tom_deception | causality | **14** | |
| tom_overall | tom_emotion | **12** | Expected: ToM sub-dimensions overlap |

**Key clusters revealed**:
- **Conflict cluster**: {conflict, anger, causality, narrative_complexity, tom_deception, fairness} — these 6 dimensions share a largely common expert signature
- **ToM cluster**: {tom_overall, tom_emotion, care_harm} — 7 shared experts
- **Social cooperation cluster**: {social_presence, cooperation} — 10 shared experts
- **factual_density** is almost entirely orthogonal to all others (only overlaps with tom_emotion: 8 experts and tom_overall: 4)

### 2D. Most Multi-Dimensional Experts

The expert most "promiscuous" across dimensions:

| Rank | Expert | # Dims | Dimensions it appears in |
|------|--------|:------:|--------------------------|
| #1 | L19/E068 | 9 | tom_overall, tom_deception, conflict, fear, anger, sadness, causality, narrative_complexity, uncertainty |
| #2 | L24/E133 | 8 | tom_deception, conflict, fear, anger, sadness, causality, narrative_complexity, uncertainty |

Expert L19/E068 is a **"general arousal/conflict" hub** — it activates for almost any emotionally charged or structurally complex narrative, regardless of the specific cognitive flavor.

---

## 3. Experiment B: Token-Level Expert Trajectories

### Method

For each of 4 key dimensions (social_presence, tom_emotion, conflict, factual_density), find the unit with the **highest LLM score** for that dimension, then:
- Trace which expert is #1 at each token position across all 40 layers (every 2nd layer shown)
- Trace the most selective expert's binary activation (■=on, ·=off) across tokens

### Key observations (from `run_trajectory_layers.py` output)

1. **Same-layer consistency**: Within a given layer, the same expert tends to dominate many consecutive tokens — experts don't change at every token; they hold for semantic "passages."
2. **Cross-layer diversity**: Different layers activate different experts for the same token — the routing pattern is a rich 40×256 binary code for each token position.
3. **Selective expert patterns**: The most selective expert for a dimension shows a **burst-like** activation pattern — on for a block of tokens, off for others — rather than random scatter. This suggests the expert responds to specific semantic passages, not random noise.

---

## 4. Experiment C: Layer-Wise Selectivity for Causal Intervention

### Method

For each of the 4 key dimensions, compute mean |r| per layer (averaged across all 256 experts). Then rank layers by overall selectivity.

### Results: Category Peak Layers

| Cognitive Category | Peak Layer | Peak \|r\| |
|-------------------|------------|------------|
| Theory of Mind | **L00** | 0.206 |
| Social Cognition | **L00** | 0.176 |
| Emotion | **L26** | 0.130 |
| Moral | **L28** | 0.155 |
| Narrative Structure | **L14** | 0.101 |
| Epistemic | **L00** | 0.205 |

### Top-10 Most Selective Layers (mean |r| across all 16 dims)

| Rank | Layer | Mean \|r\| |
|------|-------|------------|
| #1 | L14 | 0.1562 |
| #2 | L00 | 0.1556 |
| #3 | L26 | 0.1546 |
| #4 | L28 | 0.1546 |
| #5 | L16 | 0.1529 |
| #6 | L05 | 0.1518 |
| #7 | L17 | 0.1505 |
| #8 | L18 | 0.1504 |
| #9 | L11 | 0.1500 |
| #10 | L06 | 0.1489 |

### Layer × Category Heatmap Highlights

| Layer | ToM | Social | Emotion | Moral | Narrative | Epistemic |
|-------|-----|--------|---------|-------|-----------|-----------|
| **L00** | **0.206** 🥇 | **0.176** 🥇 | 0.117 | 0.153 | 0.077 | **0.205** 🥇 |
| L14 | 0.193 | 0.168 | 0.130 | 0.153 | 0.101 🥇 | 0.193 |
| L26 | 0.191 | 0.166 | **0.130** 🥇 | 0.152 | 0.098 | 0.191 |
| L28 | 0.192 | 0.171 | 0.126 | **0.155** 🥇 | 0.091 | 0.192 |

**Striking patterns**:
- **Layer 0 dominates ToM, Social, and Epistemic** — the very first MoE layer is the most cognitive-dimension-aware
- **Emotion peaks later** (L26) — emotional content is processed later in the network
- **Narrative structure peaks at L14** — mid-network processing
- **Selectivity is surprisingly uniform**: all layers have mean |r| in [0.13, 0.16]. No "cognitive dead zone" layers. Information is distributed across the entire depth.

### Top-10 Most Selective (Layer, Expert, Dimension) Combinations Overall

| # | Dimension | Layer | Expert | r |
|---|-----------|-------|--------|------|
| 1 | social_presence | L08 | E069 | **+0.807** |
| 2 | factual_density | L24 | E181 | **–0.782** |
| 3 | factual_density | L12 | E181 | –0.768 |
| 4 | factual_density | L07 | E001 | –0.764 |
| 5 | factual_density | L13 | E048 | –0.762 |
| 6 | social_presence | L14 | E061 | +0.762 |
| 7 | tom_emotion | L17 | E050 | +0.759 |
| 8 | tom_emotion | L07 | E001 | +0.759 |
| 9 | social_presence | L15 | E088 | +0.757 |
| 10 | factual_density | L34 | E171 | –0.757 |

---

## 5. Experiment D: LLM Annotation Validation

### Method

The 72 Miao2025 situations were annotated by DeepSeek-V4-Flash on all 29 dimensions. Then the LLM-assigned scores were correlated with the **human** `mean_social` and `mean_tom` ratings at the situation level.

### Results (n=72 situations)

| LLM Dimension | Human Target | Pearson r | p | Spearman ρ | p |
|---------------|-------------|-----------|-----|------------|-----|
| **social_presence** | mean_social | **+0.607** | <0.001 | **+0.572** | <0.001 |
| tom_emotion | mean_tom | **+0.397** | <0.001 | **+0.404** | <0.001 |
| tom_overall | mean_tom | **+0.346** | 0.003 | **+0.303** | 0.010 |
| conflict | mean_social | +0.212 | 0.074 | +0.220 | 0.063 |
| cooperation | mean_social | +0.183 | 0.123 | +0.263 | 0.026 |
| tom_deception | mean_tom | +0.106 | 0.374 | +0.026 | 0.829 |

### Key Finding

**DeepSeek-V4-Flash can approximate human social cognition ratings** (r=+0.607 for social_presence vs mean_social at n=72). This is remarkably strong for a zero-shot LLM annotation. ToM annotation is moderate (r=+0.35–0.40) but significant. `tom_deception` shows no correlation — perhaps because the 72 situations don't contain enough deception variance, or the dimension is too subtle for LLM detection.

This validates that **LLM annotations are a reasonable proxy** for human ratings, especially for social presence detection.

---

## 6. Summary of All Benchmark Findings

| # | Finding | Evidence | Strength |
|---|---------|----------|----------|
| 1 | **Individual MoE experts are highly selective for specific cognitive dimensions** | social_presence r=+0.807 at L08/E069; factual_density r=-0.782 at L24/E181 | ⭐⭐⭐ |
| 2 | **factual_density is the only negatively-correlated dimension** — a single expert (E181) is suppressed in factual text but active in narrative/emotional text | Consistent negative r across multiple layers | ⭐⭐⭐ |
| 3 | **Semantic clusters emerge from expert overlap**: conflict/anger/causality share nearly identical expert signatures (19/20 overlap) | Cross-dimension Jaccard analysis | ⭐⭐⭐ |
| 4 | **Cognitive information is distributed across all 40 layers** — no single layer dominates, but L00 and L14 are slightly stronger | Layer-wise |r| range: 0.13–0.16 (no dead zones) | ⭐⭐ |
| 5 | **Different categories peak at different layers**: ToM/Social/Epistemic at L00, Narrative at L14, Emotion at L26, Moral at L28 | Layer×category heatmap | ⭐⭐ |
| 6 | **DeepSeek-V4-Flash social_presence annotations correlate r=+0.61 with human social ratings** | Validation on 72 Miao2025 situations | ⭐⭐⭐ |
| 7 | **LLM ToM annotations show moderate but significant human correlation** (r=+0.35–0.40) | tom_overall × mean_tom: r=+0.346, p=0.003 | ⭐⭐ |
| 8 | **A single "hub" expert (L19/E068) is selective for 9 of 16 dimensions** — a general arousal/conflict indicator | Multi-dimension expert counting | ⭐⭐ |
