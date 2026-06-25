# Experiment D: Output Plan (Nature Communications constrained)

> Key constraint: **at most 1 main figure + 1 main table + supplementary materials.**

---

## Main Figure (Figure 2: LLM Annotation Validation) — one 3-panel figure

### Panel A: Scatter — social_presence vs human mean_social

```
         human mean_social
         100│                  ●
            │            ●  ●      ●
          80│         ●     ● ●  ●
            │      ●    ●   ●  ● ●  ●
          60│   ●  ●    ● ● ●   ●
            │●    ●   ●    ●  ● ●
          40│  ●   ●  ●   ●
            │  ●  ●    ●  ●
          20│     ●
            │        ●
           0└────────────────────
             0  20  40  60  80 100
                LLM social_presence

   r_partial = +0.714***   (8 narratives, 8 colours)
   per-narrative meta r = +0.737**
```

- 72 points, coloured by 8 narratives
- Solid regression line, dashed identity line
- Suppress marginal histograms (too busy for Nat Comm) — just the scatter

### Panel B: Per-narrative forest plot

Same as before — 8 rows + meta diamond. Compact.

### Panel C: 29×29 correlation heatmap (miniature, no dendrogram)

No individual dimension labels (too dense). Instead: group by the 6 theoretical categories, show block-averaged correlations.

```
           So   ToM  Emo  Mor  Nar  Epi
Social    ████  ░░░  ░░░  ░░░  ░░░  ░░░
ToM       ░░░  ████  ░░░  ░░░  ░░░  ░░░
Emotion   ░░░  ░░░  ████  ░░░  ░░░  ░░░
Moral     ░░░  ░░░  ░░░  ████  ░░░  ░░░
Narrative ░░░  ░░░  ░░░  ░░░  ████  ░░░
Epistemic ░░░  ░░░  ░░░  ░░░  ░░░  ████

mean |r| within:  0.XX
mean |r| between: 0.XX
```

This is a 6×6 blocks heatmap, not 29×29. The full 29×29 goes to Supplementary.

**Caption** (max ~200 words for Nat Comm):

> "Validation of LLM-based cognitive annotations. **(a)** DeepSeek-V4-Flash social_presence scores against human mean social cognition ratings for 72 narrative situations spanning 8 narratives (coloured). Partial correlation controlling for narrative identity: r=+0.714, p<0.001. **(b)** Per-narrative Pearson correlations with 95% bootstrap confidence intervals. Meta-analytic mean (Fisher's z): r=+0.737, p<0.001. **(c)** Block-averaged inter-dimension correlations across the benchmark corpus (n=9,388), grouped by the six theoretical cognitive categories. Within-category correlations systematically exceed between-category correlations, confirming convergent and discriminant validity of the LLM's 29-dimension taxonomy."

---

## Main Table (Table 1: Annotation Quality Metrics)

A single compact table combining the key numbers from D1:

| Dimension | Target | Raw r | Partial r¹ | Meta r² | p (meta) | R² (multi)³ |
|-----------|:---:|------|------------|---------|----------|-------------|
| social_presence | social | +0.607 | **+0.714** | **+0.737** | <0.001 | — |
| social_hierarchy | social | +0.249 | +0.311 | +0.342 | 0.048 | — |
| ingroup_outgroup | social | +0.282 | +0.356 | +0.373 | 0.032 | — |
| conflict | social | +0.212 | +0.288 | +0.315 | 0.065 | — |
| cooperation | social | +0.183 | +0.204 | +0.220 | 0.141 | — |
| **Composite (5 dims)** | **social** | — | — | — | — | **0.XX** |
| tom_emotion | ToM | +0.397 | +0.352 | +0.456 | 0.027 | — |
| tom_overall | ToM | +0.346 | +0.355 | +0.372 | 0.015 | — |
| tom_deception | ToM | +0.106 | +0.092 | +0.115 | 0.412 | — |
| **Composite (3 dims)** | **ToM** | — | — | — | — | **0.XX** |

¹ After regressing out narrative identity.  ² Fisher-z meta-analytic mean across 8 narratives.  ³ Multivariate regression R².

**Caption**: "LLM-human annotation agreement on 72 Miao2025 narrative situations. Partial correlations control for between-narrative baseline differences. The meta-analytic mean provides the most robust effect-size estimate. See Supplementary Table S1 for face validity and Supplementary Figure S1 for the full 29×29 dimension correlation matrix."

---

## Supplementary Materials (unlimited in Nat Comm)

### Supplementary Figure S1
Full 29×29 dimension correlation heatmap with dendrogram (the one that was too dense for the main figure).

### Supplementary Figure S2
ToM version of main Figure 2a-b (tom_emotion vs mean_tom scatter + forest).

### Supplementary Table S1
Face validity: top-3 and bottom-3 units for each of the 6 parent categories (compact, one row per category, excerpt ≤80 chars).

### Supplementary Table S2
Cluster coherence: within-vs-between similarity ratios + silhouette scores per category.

### Supplementary Table S3
Multivariate regression full output (all β weights, SE, t, p, VIF).

---

## What we DROP from the main paper

| Dropped | Why |
|---------|-----|
| Bland-Altman plots | Not needed—we don't claim absolute equivalence |
| ICC / TOST | Same reason |
| Test-retest reliability | Not needed for temp=0 LLM; mention in text if needed |
| Individual silhouette scores per category | Too detailed; the 6×6 heatmap already shows structure |
| Face validity table in main | Goes to Supplementary Table S1 |
| Per-dimension cluster coherence bars | Goes to Supplementary Table S2 |

---

## Total main-paper budget for Experiment D

| Item | Count |
|------|:---:|
| Main figure | **1** (3 panels) |
| Main table | **1** (10 rows) |
| Supplementary figures | **2** (S1: 29×29 heatmap, S2: ToM scatter) |
| Supplementary tables | **3** (S1: face validity, S2: coherence, S3: regression) |

This is reasonable for a validation section in a 6–8 figure paper.
