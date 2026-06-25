# Research Plan: Feedforward Visualization of MoE Cognitive Brain Regions

> **Status**: Draft — Design Decisions Document  
> **Date**: 2026-01-04  
> **Model**: Qwen3.6-35B-A3B (40 layers, 256 experts, MoE)  
> **Dataset**: 9,388 annotated narrative units (Miao2025 benchmark)  
> **Goal**: Transform the black-box MoE model into a white-box by visualizing expert importance and cross-layer expert trajectories as interpretable "brain regions."

---

## 1. Motivation & Core Idea

### 1.1 What problem does this solve?

Existing MoE interpretability work (our Experiments A–D) produces tables of Spearman correlations between individual experts and cognitive dimensions. While informative, tables do not convey **how experts work together across layers** — the _circuitry_ of cognition in a MoE model.

This project visualizes **cross-layer expert chains** as a single, full-page Sankey diagram where:

- Every expert (40 layers × 256 experts = 10,240 nodes) is visible.
- Every significant co-firing relationship between consecutive layers is shown as a flow.
- Nodes are colored as **pie charts** reflecting their cognitive-dimension selectivity.
- **Brain regions** emerge as dense, colored clusters of inter-connected experts — revealed by community detection on the co-occurrence graph, not pre-defined by us.

### 1.2 What is new relative to Experiments A–D?

| Experiment | What it did | Limitation |
|---|---|---|
| A | Per-expert Spearman r with cognitive dimensions | Static, per-expert. No circuit structure. |
| B | Token-level expert trajectories for top-1 units | Flat listing. No cross-layer chain view. |
| C | Layer-wise selectivity ranking | Aggregated. No expert-to-expert connections. |
| D | LLM annotation validation | Validation only. |

**This project** adds: cross-layer co-occurrence → community detection → Sankey visualization of expert chains → interactive sample-playback animation. It moves from _descriptive correlation_ to _visual circuit discovery_.

---

## 2. Data Pipeline

### 2.1 What data already exists

| Data | Location | Format | Contents |
|---|---|---|---|
| Per-unit routing | `~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full/{unit_id}.routing.parquet` | Parquet × 9,388 | `layer`, `token_index`, `top_expert_ids` (top-8 per token), `top_expert_probs`, `routing_entropy`, `routing_margin` |
| Frequency cache | `~/data_brainScope/atlas/unit_freq_cache.npy` | float16 memmap (9388, 40, 256) | Per-unit expert activation frequencies (aggregated; loses token-level alignment) |
| Selectivity maps | `~/data_brainScope/atlas/selectivity_maps.npz` | npz | 40×256 Spearman r per cognitive dimension (16 key dims) |
| Annotated manifest | `~/data_brainScope/benchmark_full/manifest_annotated.parquet` | Parquet | 9,388 units × 29+ LLM-annotated cognitive dimension scores |

### 2.2 New computation needed

| Step | Input | Output | Method |
|---|---|---|---|
| **Co-occurrence matrix** | 9,388 `.routing.parquet` files | Per-dimension-conditioned cross-layer co-occurrence counts | Stream-read parquet, for each token: if expert E_i at layer L and E_j at layer L+1 are both in top-8, increment count(E_i, E_j). Filtered to samples in top quartile for each cognitive dimension. |
| **Community detection** | Co-occurrence graph (10,240 nodes, ~2.6M possible directed edges) | Overlapping community assignments per expert-node | Overlapping community detection algorithm (e.g., OSLOM, BigClam, or fuzzy Louvain variant). Run once on the _full_ graph (not per-dimension subgraphs). |
| **Dimension-to-community mapping** | Community assignments + Spearman r maps | Each community labeled by dominant cognitive dimension(s) | For each community, compute mean |r| per dimension across all member experts. Primary label = argmax. |
| **Graph export** | All of the above | Single JSON/Parquet file for Rust renderer | Nodes: `(layer, expert_id, pie_slice_proportions[29], community_id, top_dimension)`. Edges: `(from_node, to_node, cooccurrence_weight, dimension_conditioned_weight[29])`. |

### 2.3 Why we must re-read `.routing.parquet`

`unit_freq_cache.npy` is aggregated per unit — it stores _how often_ expert E fired in layer L across all tokens in that unit. It **does not** preserve token-level alignment: you cannot tell whether E069 at L08 and E142 at L09 fired on the _same token_. The co-occurrence graph requires same-token alignment, so we must stream-read the raw `.routing.parquet` files.

---

## 3. Main Visualization: The Big Sankey

### 3.1 Overall structure

```
[6 cognitive category labels] → [L00: 256 experts] → [L01: 256 experts] → ... → [L39: 256 experts] → [6 cognitive category labels]
  (source, no-weight)             (pie-chart nodes)      (pie-chart nodes)             (pie-chart nodes)        (sink, no-weight)
```

- **Left & right endpoints**: The 6 cognitive category labels are _annotations only_ — no flow weight from/to them. The Sankey's substance is entirely in the 40 expert layers.
- **40 layer columns**: Each column contains up to 256 expert nodes. All experts are shown (no pruning by default).
- **Flows between consecutive layers**: Direction = L → L+1. Edge width ∝ co-occurrence frequency (dimension-conditioned). All edges are drawn; strong edges are thick and prominent, weak edges are thin and function as background texture.

### 3.2 Node design: Pie charts

Each expert node is rendered as a **miniature pie chart**:

- **Number of slices**: 29 (one per cognitive dimension, or possibly reduced to the 6 cognitive category aggregates, with sub-dimension detail deferred to interactive mode — TBD pending visual testing).
- **Slice proportions**: Determined by the expert's Spearman |r| values across dimensions — a dimension with higher |r| gets a larger slice.
- **Slice color intensity (depth/shade)**: Also determined by |r| — stronger correlation = deeper, more saturated color within that dimension's hue family.
- **Dominant color**: The expert's overall visual identity is its "dominant" cognitive category (the one with the largest |r| slice). This determines the node's position within its layer column (via community-based sorting).
- **Negative correlation marking**: Experts with _negative_ r for a dimension (e.g., E181 for factual_density, r = −0.782) are marked with a **distinct border or subtle background tint** to differentiate them from positively-correlated experts. Their |r| contributes to pie slice size and intensity identically to positive correlations.

### 3.3 Color scheme

**6 cognitive categories = 6 primary hues**:

| # | Category | Sub-dimensions | Count |
|---|----------|----------------|:---:|
| 1 | **social_cognition** | social_presence, social_hierarchy, cooperation, conflict, ingroup_outgroup | 5 |
| 2 | **theory_of_mind** | tom_overall, tom_emotion, tom_deception | 3 |
| 3 | **emotion** | fear, anger, joy, sadness, disgust, surprise, valence, arousal | 8 |
| 4 | **moral_judgment** | care_harm, fairness, loyalty, authority, sanctity, liberty | 6 |
| 5 | **narrative_structure** | narrative_complexity, temporal_structure, dialogue_ratio, character_density, causality | 5 |
| 6 | **epistemic** | factual_density, logical_reasoning, uncertainty, planning | 4 |

**Within each category, sub-dimensions are distinguished by subtle hue-temperature variation** (e.g., within the "emotion" red family: anger = warmer orange-red, sadness = cooler blue-red, fear = purple-red, joy = bright warm-red). This is the **tentative default**; alternatives (dashed/solid/dotted stroke patterns, text labels) are held as fallbacks pending visual testing.

### 3.4 Node sorting within each layer column

Expert nodes within each layer column are **not** randomly ordered. Sorting strategy (in priority order):

1. **Primary: Community detection** — Run overlapping community detection on the full cross-layer co-occurrence graph. Experts belonging to the same community are grouped together within their layer column.
2. **Secondary: Color grouping** — Within a community, experts are further sorted by their dominant cognitive category color, so same-colored pie charts cluster together.
3. **Tertiary: Cascade alignment** — Layer L+1's expert ordering is influenced by L's ordering: experts that receive strong flows from expert E_i in layer L are positioned near E_i's vertical position in the next column. This minimizes flow-line crossing.

### 3.5 Edge / flow rendering

- **All edges are drawn** — no threshold pruning.
- Edge width = co-occurrence frequency (for the dimension-conditioned view).
- Edge color = interpolated between the source and target node's dominant colors.
- Strong flows (top percentile co-occurrences) are visually dominant; weak flows fade into thin background lines. The brain region structure emerges naturally from density.

### 3.6 Negative correlation handling

factual_density is the only dimension with **consistently negative** Spearman r (E181 at L24: r = −0.782). This is not a "weak" signal — it's a strong _suppressive_ signal. In the Sankey:

- **Intensity**: |r| is used for pie slice size and color depth, identical to positively-correlated dimensions.
- **Marking**: Negatively-correlated experts receive a distinct **border treatment** (e.g., dashed border, subtle halo, or different background tint — TBD) to visually distinguish them from positively-correlated experts.
- **Interpretation**: A "factual_density brain region" is composed of experts that are _suppressed_ when factual density is high (and thus active when it's low, i.e., in narrative/emotional text). This is noted in the figure caption and text.

---

## 4. Brain Region Definition

### 4.1 Formal definition

A **brain region** is an **overlapping community** detected in the full cross-layer expert co-occurrence graph.

- **Graph nodes**: 10,240 expert instances (layer, expert_id).
- **Graph edges**: Weighted by co-occurrence frequency P(E_j at L+1 | E_i at L), computed across all 9,388 samples (or dimension-conditioned subsets).
- **Algorithm**: Overlapping community detection (e.g., OSLOM, BigClam, or a fuzzy/soft Louvain variant). Hard-partition algorithms (standard Louvain, Leiden) are rejected because Experiment A shows hub experts (L19/E068) that are selective for 9/16 dimensions — they must be allowed to belong to multiple brain regions.
- **Labeling**: Each community is labeled by the cognitive dimension(s) with the highest mean |r| across its member experts.

### 4.2 Why overlapping?

The data shows that some experts are "promiscuous" — e.g., L19/E068 is selective for tom_overall, tom_deception, conflict, fear, anger, sadness, causality, narrative_complexity, and uncertainty (9 dimensions). Hard-partition would forcibly assign it to one brain region, losing the richness. Overlapping detection lets it belong to multiple regions simultaneously. The pie chart on the node independently conveys its multi-dimensional selectivity.

### 4.3 Why community detection from the co-occurrence graph?

Because the co-occurrence graph is built from dimension-conditioned samples, the topology already encodes semantic structure. A tight community in this graph means "these experts consistently fire together for tokens in high-D samples." This combines structural co-firing with semantic selectivity in one detection step. The concern that "topology and semantics might misalign" is largely moot: since the graph is built from dimension-filtered data, topological clusters _necessarily_ carry semantic coherence.

---

## 5. Supplementary Detail Figures

In addition to the main full-page Sankey (6 cognitive categories), we produce **one detail Sankey per cognitive category**:

- Each detail Sankey shows only that category's sub-dimensions (e.g., for emotion: fear, anger, joy, sadness, disgust, surprise, valence, arousal).
- Sub-dimensions are rendered in distinct hues within the category's primary color family.
- Experts with |r| < a low threshold for that category may be grayed out to focus on the relevant subgraph.
- These figures serve as supplementary material for readers who want dimension-level granularity.

---

## 6. Interactive Visualization Tool

### 6.1 Technology stack

```
Python (computation) → JSON/Parquet graph file → Rust (native rendering + interaction)
```

- **Python**: Co-occurrence computation, community detection, Spearman r, graph export.
- **Rust**: GPU-accelerated native rendering (wgpu or similar), interactive UI, animation loop. No browser dependency.

### 6.2 Core interactions (priority-ordered)

| Priority | Interaction | Description |
|:---:|---|---|
| **P1** | **Sample playback animation** | Select a sample → tokens flow through the Sankey as luminous "worms" traversing 40 layers. Multiple worms accumulate (old ones fade but don't disappear), building up the sample's footprint. 6 pre-loaded samples: one top-scoring sample per cognitive category. |
| **P2** | **Hover highlighting** | Mouse over any node or flow → all connected nodes/flows in the same community (brain region) are highlighted; the rest of the graph dims to gray. |
| **P3** | **Layer drill-down** | Click/double-click a layer column → the layer expands vertically, showing all 256 experts at readable size. Smooth zoom transition. Click elsewhere or press Esc to collapse back to the overview. |

### 6.3 Sample playback animation details

- **Single worm**: One token traverses L00 → L01 → ... → L39, with a glowing trail showing which experts (top-8) it activates at each layer. Speed: ~1–3 tokens per second, adjustable.
- **Multi-worm accumulation**: Each worm's trail persists as a thin, low-opacity line. After 20+ tokens, the accumulated trails reveal which expert chains are consistently used by this sample — forming a highlighted subgraph within the Sankey.
- **Pre-loaded samples**: 6 samples total (top-1 per cognitive category). Users can also input a custom `sample_id`.
- **Pause / step / replay** controls.

---

## 7. PDF Figure for Nature Communications

### 7.1 Requirements

- **One full-page figure** (Nature Communications format: ~180 mm wide, up to ~230 mm tall).
- **Vector format** (SVG/PDF native) as the starting point. May be converted to high-resolution raster (600 dpi) if PDF renderer performance is an issue — to be decided after prototyping.
- The figure must be self-contained: legend, color key, minimal text annotations.

### 7.2 Figure composition

| Element | Description |
|---|---|
| **Main Sankey** | Full 40-layer, 10,240-node Sankey with 6 cognitive category labels at both ends |
| **Color legend** | 6-category hue key + sub-dimension labels |
| **Annotation callouts** | 2–3 zoom-in callouts highlighting notable brain regions (e.g., the social_presence cluster, the factual_density suppression circuit) |
| **Scale bar / flow legend** | Visual reference for edge width → co-occurrence frequency mapping |

### 7.3 Generation pipeline

```
Rust renderer → export viewport as PDF/SVG → manual annotation overlay (if needed) → final PDF
```

---

## 8. Validation Strategy

### 8.1 Built-in self-validation

The visualization is inherently self-filtering:
- **Correlation strength** determines pie slice size, color depth, and edge prominence. Weak correlations naturally fade into the background.
- **Community detection** extracts structure from the co-occurrence graph; if no structure exists, no communities emerge — the Sankey remains a uniform flow.

### 8.2 Shuffle control (optional, low cost)

Scramble expert IDs within each layer and re-run community detection. If the original communities vanish into noise, the original structure is real. If similar communities emerge from shuffled data, the visualization is capturing noise. This can be done as a sanity check and reported in a supplementary note.

### 8.3 Gradient-based validation (auxiliary, TBD)

As a secondary validation: compute ∂(dimension_score)/∂(expert_activation) via a linear probe. Compare the ranking of experts by gradient magnitude vs. correlation magnitude. High rank correlation between the two rankings supports the correlation-based approach. The exact integration into the visualization (separate view mode? sidebar stats only? paper-only validation?) is **not yet decided**.

---

## 9. Open Decisions (Pending Prototyping)

| # | Question | Status |
|---|----------|--------|
| 1 | Sub-dimension distinction within a category: hue-temperature variation vs. stroke pattern vs. labels? | **Tentative: hue-temperature. Will test visually.** |
| 2 | Pruning strategy for Sankey readability (layer binning, edge threshold, cluster-first, or dimension-specific subset)? | **Deferred. Start with full view, prune only if unreadable.** |
| 3 | Vector vs. raster for final PDF? | **Start vector. Switch to 600 dpi raster if renderers choke.** |
| 4 | Which overlapping community detection algorithm? (OSLOM, BigClam, fuzzy Louvain?) | **Not yet decided. Depends on graph size and available implementations.** |
| 5 | 29 sub-dimensions vs. 6 category aggregates for pie slices? | **Start with 29. Reduce if nodes become unreadable.** |
| 6 | How exactly to integrate gradient-based validation? | **Not yet decided.** |

---

## 10. Deliverables

| # | Deliverable | Format | Audience |
|---|-------------|--------|----------|
| 1 | **Main figure** — full-page Sankey of MoE cognitive brain regions | PDF (vector, embedded in LaTeX) | Nature Communications readers |
| 2 | **Supplementary figures** — 6 detail Sankeys (one per cognitive category) | PDF (vector) | Supplementary materials |
| 3 | **Interactive visualization tool** | Rust native binary (+ optional WASM build) | Researchers, reviewers, demo |
| 4 | **Research paper** | LaTeX → Nature Communications | Scientific community |

---

## 11. Relationship to Prior Experiments

This project builds directly on the four completed experiments:

| Prior Experiment | How it feeds into this project |
|---|---|
| **A: Selectivity Maps** | Spearman r values become pie-chart slice proportions, node colors, and edge weights. |
| **B: Token Trajectories** | The same per-token routing data is re-used, but now connected into cross-layer chains rather than displayed as flat tables. |
| **C: Layer-wise Selectivity** | Informs which layers are most informative per cognitive category — may guide layer-binning if pruning is needed. |
| **D: LLM Annotation Validation** | Validates that the cognitive dimension scores (LLM annotations) are a reasonable proxy for human ratings, justifying their use as ground truth for correlation computation. |

---

*End of research plan. This document is self-contained and intended to be the single reference for implementation.*
