<div align="center">

# BrainScope

### Do large language models develop computational brain areas through sparse expert routing?

**Zi Liang**<sup>1</sup>, **Yanyu Ren**<sup>2</sup>, **Junxu Liu**<sup>1</sup>, **Shiqin Tang**<sup>3</sup>, **Qingqing Ye**<sup>1</sup>, and **Haibo Hu**<sup>1\*</sup>

<sup>1</sup>The Hong Kong Polytechnic University, Hong Kong &nbsp;·&nbsp; <sup>2</sup>McGill University, Canada &nbsp;·&nbsp; <sup>3</sup>Chinese Academy of Sciences, Hong Kong

<p>
  <a href="https://liangzid.github.io/brainScope/"><img src="https://img.shields.io/badge/Project_Page-Live-d9952b?style=for-the-badge" alt="Project Page"></a>
  <a href="https://liangzid.github.io/brainScope/#scope"><img src="https://img.shields.io/badge/Live_Microscope-Interactive-235db5?style=for-the-badge" alt="Interactive Microscope"></a>
  <img src="https://img.shields.io/badge/Paper-Under_Review_(Coming_Soon)-667080?style=for-the-badge" alt="Paper Under Review">
  <img src="https://img.shields.io/badge/Dataset_(Zenodo)-Coming_Soon-667080?style=for-the-badge" alt="Dataset Coming Soon">
  <img src="https://img.shields.io/badge/Python-3.11+-1b8c8a?style=for-the-badge" alt="Python 3.11+">
</p>

<a href="https://liangzid.github.io/brainScope/#scope">
  <img src="docs/videos/routing-microscope-preview.gif" alt="BrainScope live routing microscope on Qwen3.6-35B-A3B" width="880">
</a>

<sub>Real <code>Qwen3.6-35B-A3B</code> routing telemetry (40 layers × 256 experts, top-8) on Mark Twain’s <em>A Tramp Abroad</em>. <strong>Click the preview to launch the interactive microscope</strong> (click any token, filter any of the 15 cognitive systems, and inspect layer-by-layer activations).</sub>

</div>

---

## Overview

Large language models increasingly parallel humans in behaviour, cognition, and neural alignment, yet whether this parallel stems from genuine modular organization or an opaque, deeply coupled parameter space has remained unclear. We propose the **computational brain area hypothesis** and introduce **BrainScope**, a computational imaging framework that treats sparse mixture-of-experts (MoE) routing as an internal neural signal.

Scored across **12,438 narrative and reasoning units** from **14 sources** on **68 continuous cognitive dimensions**, MoE routing pathways parcellate into **15 coherent cognitive systems** plus an explicit **16.3% unassigned grey stratum** (at $|r| \ge 0.30$). These computational brain areas replicate across three sparse MoE families and function as causal, addressable control points for **zero-cost safety monitoring**, **surgical behavioural lesioning**, and **generative content steering**.

---

## Video Walkthroughs

Click any frame below to watch the full HD walkthrough on the [BrainScope Project Page](https://liangzid.github.io/brainScope/):

<table>
  <tr>
    <td width="33.3%" align="center" valign="top">
      <a href="https://liangzid.github.io/brainScope/#overview">
        <img src="docs/videos/brainscope-overview-poster.png" alt="BrainScope Method Overview Video" width="100%">
      </a>
      <br>
      <strong>01 · Method Overview (14s)</strong><br>
      <sub>Sparse routing → Spearman selectivity → thresholded 15-system parcellation &amp; grey stratum.</sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <a href="https://liangzid.github.io/brainScope/#scope">
        <img src="docs/videos/routing-microscope-poster.png" alt="Live Routing Microscope Video" width="100%">
      </a>
      <br>
      <strong>02 · Live Routing Reel (15s)</strong><br>
      <sub>Token-by-token dark-field imaging across all 40 layers of Qwen3.6-35B-A3B.</sub>
    </td>
    <td width="33.3%" align="center" valign="top">
      <a href="https://liangzid.github.io/brainScope/#applications">
        <img src="docs/videos/applications-reel-poster.png" alt="Three Applications Video" width="100%">
      </a>
      <br>
      <strong>03 · Three Applications (15s)</strong><br>
      <sub>Read-only harm monitor, surgical fear lesion, and dialogue steering + utility battery.</sub>
    </td>
  </tr>
</table>

---

## Key Findings at a Glance

| Research Question | Headline Finding | Key Metrics |
| :--- | :--- | :--- |
| **RQ1 · Existence &amp; Granularity** | Sparse MoE routing pathways track continuous human social &amp; ToM ratings across 1.4B–120B models and outperform attention heads at matched budgets. | Cross-narrative stability up to **`r = 0.94`**; **`+0.17 / +0.20 Δr`** over lexical baselines; **`2.0×`** attention heads on 37 moral/emotion dims (`r = 0.316` vs. `0.159`, `p = 2×10⁻³`); highest per-cell yield (`3.6 / 1k`). |
| **RQ2 · Parcellation &amp; Replication** | Correlating 10,240 expert instances against 68 dimensions parcellates the network into 15 modular systems + an explicit grey stratum, replicating across architectures. | Peak `\|r\| = 0.43–0.93` (median **`0.73`**, `94.9%` pass BH-FDR); **`83.7%`** assigned / **`16.3%`** grey (`\|r\| ≥ 0.30`); `Q = 0.038` (`z = 87`); Qwen↔Gemma-4 **`ρ = 0.927`**, vs. GPT-OSS-20B **`ρ = 0.824–0.828`**. |
| **RQ2 · Coalition Coding** | Areas are redundant, distributed coalitions rather than isolated single-unit specialists. | Typical expert favors top dim by `~10%`; full-vector ridge probe **`r ≈ 0.78`**; top-50 ablation keeps probes intact (`0.590→0.613`, `0.560→0.568`) while shifting hidden states **`3–5×`** farther than random. |
| **RQ3 · Read · Lesion · Steer** | Areas act as causal, addressable units with quantified collateral costs on MMLU, GSM8K, SST-2, and WikiText-2. | **Read**: harm AUC **`0.992`** (vs. Alpaca) / **`0.923`** (vs. XSTest safe), `1%` FPR, zero edits.<br>**Lesion**: fear ablation cuts threat avoidance **`−12.5 pts`** (`−23%`) while sparing horror prose.<br>**Steer**: dialogue amplification raises density **`+99%`** atlas-only / **`+540%`** combined. |

---

## Flagship Figures

### The Computational Brain Atlas (`Qwen3.6-35B-A3B`)

<img src="docs/figures/atlas.png" alt="Computational atlas of Qwen3.6-35B-A3B across 40 layers and 256 experts" width="880">

All 10,240 expert instances (40 layers × 256 experts) parcellated at $|r| \ge 0.30$ across 15 cognitive systems, with the 16.3% unassigned grey stratum on the right edge. Style concentrates early (formality L3, $r = -0.89$), social presence peaks mid-network (L8 E69, $r = +0.84$), and dialogue ratio peaks late (L28 E46, $r = +0.93$). Replicated on `Gemma-4-26B-A4B` and `GPT-OSS-20B`.

### Three Operational Applications: Read · Lesion · Steer

<img src="docs/figures/interventions.png" alt="Harm readout, fear lesion, and dialogue steering results" width="880">

**(a, b)** Training-free illegality-area readout during prefill flags harmful intent without modifying a single route. **(c, d)** Ablating the fear area lowers threat avoidance by 23% ($k=20$) and 28% ($k=40$) while preserving frightening fiction writing. **(e, f)** Amplifying the dialogue area doubles dialogue density (+99% atlas-only, +540% combined with prompt; matched neutral +26%) while preserving MMLU, GSM8K, and SST-2 accuracy.

<details>
<summary><strong>More paper figures</strong> (Miao2025 ratings, granularity benchmark, 68-dim correlation matrix, Final Fantasy corpus, top-50 ablation)</summary>
<br>

**Routing pathways vs. continuous human ratings (Miao2025)**
<img src="docs/figures/routing-ratings.png" alt="Routing pathways compared with human ratings" width="840">

**Matched-granularity comparison (37 human-rated moral &amp; emotion dimensions)**
<img src="docs/figures/granularity.png" alt="Expert routing compared with attention heads, neurons, and residual stream" width="840">

**68-dimension raw &amp; level-removed partial correlation matrices**
<img src="docs/figures/heatmap.png" alt="Correlation matrix of the 68 dimensions" width="840">

**Final Fantasy benchmark composition &amp; 68-dimension statistics**
<img src="docs/figures/corpus.png" alt="Fourteen sources in the Final Fantasy corpus" width="840">

**Top-50 selective expert ablation vs. matched random ablation**
<img src="docs/figures/ablation.png" alt="Ablation of the 50 most selective experts" width="840">

</details>

---

## The Final Fantasy Benchmark

The atlas is estimated on **Final Fantasy** (`manifest_final_v3.parquet`), a 12,438-unit benchmark across 14 registers scored 0–100 on 68 continuous dimensions organized into 15 theory-grounded cognitive systems (defined in [`src/brainscope/benchmark/ontology_v3.py`](src/brainscope/benchmark/ontology_v3.py)):

| Register Group | Sources &amp; Unit Counts |
| :--- | :--- |
| **Core Narrative Prose** (avg. ~1,385 words) | Project Gutenberg novels (6,299), Archive of Our Own fanfiction (2,930), Reddit `r/nosleep` suspense (159) |
| **Literary Genre Strata** | Gutenberg detective (500), modernist (100), adventure (100), fairy tale (100), humor (100) |
| **Reasoning &amp; Knowledge Strata** | GSM8K (500), MATH (400), LogiQA (400), Gutenberg logic (250), Gutenberg science (300), Wikipedia science (300) |

Annotations were generated with DeepSeek-V4-Flash at temperature `0.0` and validated against the continuous human ratings of Miao2025 (partial $r = 0.714$ for social presence; archived separately at [doi:10.5281/zenodo.18315909](https://doi.org/10.5281/zenodo.18315909)). The Final Fantasy corpus and `Qwen3.6-35B-A3B` routing telemetry will be published on Zenodo upon manuscript publication.

---

## Quickstart &amp; Installation

The project is managed with [`uv`](https://docs.astral.sh/uv/) (Python 3.11+).

```bash
git clone https://github.com/liangzid/brainScope.git
cd brainScope
uv sync
uv run brainscope --help
```

Large intermediate outputs and telemetry parquets are stored outside the git tree (defaulting to `~/data_brainScope`; `outputs/` and `logs/` are gitignored). Annotation commands read `DEEPSEEK_API_KEY` from the environment; no API keys are stored in the repository.

### CLI Entry Points (`uv run brainscope <cmd>`)

- `inspect-miao` / `associate-situation` / `aggregate-timepoints` / `expert-path`: Miao2025 behavioural validation and cross-narrative trajectory analysis.
- `benchmark-build` / `benchmark-cluster`: Corpus downloading, segmentation, quality filtering, and clustering.
- `extract-routing` / `extract-benchmark-routing`: Single- and multi-GPU token-level sparse MoE routing extraction.

---

## Reproducing the Atlas and Paper Figures

Assuming `manifest_final_v3.parquet` and the extracted routing/atlas files are present under `~/data_brainScope`:

```bash
# Paper summary numbers (selectivity, BH-FDR, grey stratum)
uv run python scripts/atlas_v3_paper_numbers.py

# 68-dimension raw and level-removed correlation heatmap
uv run python make_fig_heatmap_v3.py

# Corpus stats, computational atlas, ablation, and Results 2 & 3 figures
uv run python scripts/plot_corpus_stats_v3.py
uv run python scripts/draw_brain_regions_final_v3.py
uv run python scripts/plot_fig_ablation.py
uv run python scripts/plot_results2_figures.py
uv run python scripts/act3_fig_results3_combined.py
```

Additional pipeline scripts:
- **Selectivity &amp; Cross-Architecture Maps**: `scripts/act2_crossarch_selectivity.py`, `scripts/act2_stratum_controlled_selectivity.py`, `scripts/chain_final_v3_analysis.sh`.
- **Parcellation &amp; Co-Routing Graph**: `scripts/communities_final_v3.py`, `scripts/export_graph_final_v3.py`, `scripts/modularity_final_v3.py`.
- **Corpus Strata Harvesting &amp; Scoring**: `scripts/harvest_strata.py`, `scripts/harvest_reasoning_register.py`, `scripts/harvest_wikipedia.py`, `scripts/merge_final_corpus.py`, `scripts/annotate_reasoning_register.py`.
- **Smoke Tests**: `test_cooccurrence_smoke.py`, `test_cooccurrence_v2.py`.

---

## Repository Structure

```text
src/brainscope/              Core Python package
  cli.py                     brainscope CLI entry point
  routing.py                 Token-level MoE routing extraction
  benchmark/                 Corpus build, quality pipeline, v3 68-dim ontology
  miao2025.py                Miao2025 behavioural ratings reader
  expert_path.py             Expert-path trajectory summaries & validation
  act1/                      Probes & features for external-benchmark figures
  act2/                      Co-occurrence graph & top-k ablation utilities
  act3/steering.py           Router-logit lesion & amplification hooks
scripts/                     Final-v3 analysis & paper figure scripts
  act1_*                     Routing-trajectory & granularity figures
  act2_*                     Selectivity, within-source control, cross-arch maps
  communities_final_v3.py    Thresholded parcellation at |r| >= 0.30
  draw_brain_regions_final_v3.py
  act3_harm_*                Case 1: read-only harm-detection monitor
  act3_fear_lesion*          Case 2: surgical fear-area lesion
  act3_dialogue_*            Case 3: dialogue-area steering
  act3_utility_*             Shared utility battery (MMLU/GSM8K/SST-2/WikiText-2)
make_fig_heatmap_v3.py       68-dimension correlation figure
build_freq_cache.py          Per-unit expert activation frequencies
compute_selectivity.py       Spearman selectivity maps
docs/                        GitHub Pages project site (liangzid.github.io/brainScope)
  index.html, styles.css, app.js
  videos/                    3 HD explanatory MP4s, posters, and README preview GIF
  exhibit/                   Real Qwen3.6-35B-A3B sentence telemetry (train-sentence.json)
  figures/                   High-resolution paper figures
  fonts/                     Bundled Gelasio & Libre Franklin WOFF2 fonts
```

---

## Citation

```bibtex
@article{liang2026brainscope,
  title  = {Do large language models develop computational
            brain areas through sparse expert routing?},
  author = {Liang, Zi and Ren, Yanyu and Liu, Junxu and
            Tang, Shiqin and Ye, Qingqing and Hu, Haibo},
  year   = {2026},
  url    = {https://github.com/liangzid/brainScope},
  note   = {Under review}
}
```
