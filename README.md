# BrainScope

Large language models parallel humans in behaviour, cognition, and neural organization. BrainScope asks whether that parallel is a modular organization inside the model: computational brain areas, regions that form for particular cognitive work. Expert routing in sparse mixture-of-experts models is the imaging signal. On 12,438 narrative and reasoning units, scored on 68 dimensions in 15 systems, those pathways parcellate into areas, and the experts no dimension claims stay a grey stratum. Routing predicts human ratings at twice the level of attention heads. The areas can be read, removed, and steered: a harm monitor reaches AUC 0.923 on topic-matched prompts, removing the fear area cuts threat avoidance by 12.5 points, and amplifying the dialogue area doubles dialogue density, at a modest perplexity cost.

## Corpus and setup

<img src="docs/figures/corpus.png" alt="Fourteen sources in the final-v3 corpus" width="880">

Fourteen sources, 12,438 units. Gutenberg and fanfiction are the bulk. Reasoning items and reference text are the smaller slices.

![Census of the final-v3 manifest: 12,438 units, 68 dimensions, 14 sources](docs/demo/corpus-census.gif)

[corpus-census.mp4](docs/demo/corpus-census.mp4)

<img src="docs/figures/routing-ratings.png" alt="Routing pathways compared with human ratings" width="880">

Routing pathways track continuous human ratings of social cognition and theory of mind. Cross-narrative stability of those pathways reaches r = 0.94.

<img src="docs/figures/granularity.png" alt="Expert routing compared with attention heads and the residual stream" width="880">

At a compact budget, routing predicts those ratings at twice the level of attention heads (median r 0.316 versus 0.159) and matches the residual stream.

## Localization

![Atlas summary: 94.9% of expert-dimension pairs pass FDR, grey stratum 16.3% at |r| = 0.30](docs/demo/atlas-summary.gif)

[atlas-summary.mp4](docs/demo/atlas-summary.mp4)

Every dimension has a peak |r| between 0.43 and 0.93 (median 0.73). 94.9% of expert–dimension pairs pass FDR at q = 0.05. Inside each source the median peak is 0.57, against at most 0.04 under permutation.

## System structure

<img src="docs/figures/heatmap.png" alt="Correlation matrix of the 68 dimensions" width="880">

The 68 dimensions. Left, raw correlations. Right, level-removed partial correlations. Within-system correlations stay higher.

<img src="docs/figures/atlas.png" alt="Computational atlas coloured by cognitive system" width="880">

The atlas on Qwen3.6-35B-A3B: 40 layers by 256 experts, coloured by cognitive system. Grey is the 16.3% no dimension claims at |r| = 0.30. Dialogue ratio peaks at layer 28 (r = 0.93). Social presence peaks at layer 8 (r = 0.84). Gemma-4-26B-A4B and GPT-OSS-20B are the replications.

![Computational brain areas lighting as one Twain sentence is routed. On the token train, embodiment is the area lit most often.](docs/demo/areas.gif)

[areas.mp4](docs/demo/areas.mp4)

“We took the train next morning and returned to Baden-Baden through fearful fogs of dust.” Mark Twain, *A Tramp Abroad*. Each layer is sorted into the fifteen cognitive systems, in the same order as the atlas above. The bright marks are the experts that token kept. The recording is the Qwen3.6-35B-A3B router.

<img src="docs/figures/ablation.png" alt="Ablation of the 50 most selective experts" width="880">

Zeroing the 50 most selective experts for social presence or dialogue ratio leaves the probe intact and moves the hidden state more than a random ablation.

## Interventions

<img src="docs/figures/interventions.png" alt="Harm detection, fear lesion, and dialogue amplification" width="880">

Left, an illegality readout flags harmful prompts. Middle, the fear lesion lowers avoidance by 23% at 20 experts and 28% at 40. Right, dialogue density rises 99% from the area alone and 540% when the instruction and the area act together.

## Extras

![brainscope command-line help](docs/demo/pipeline-help.gif)

[pipeline-help.mp4](docs/demo/pipeline-help.mp4)

![One token, memory, routed at layers 0, 8, and 28. Each layer keeps 8 of 256 experts.](docs/demo/routing.gif)

[routing.mp4](docs/demo/routing.mp4)

## The final-v3 corpus

The atlas is estimated on one corpus, `manifest_final_v3.parquet`.

- 12,438 narrative and reasoning units
- 68 continuous dimensions, scored 0 to 100, grouped into 15 cognitive systems
- 14 sources

The three narrative sources are Project Gutenberg literary prose (6,299), Archive of Our Own fanfiction (2,930), and Reddit suspense posts (159). Narrative units average about 1,385 words. Eleven smaller strata keep the atlas from describing only one register: Gutenberg detective (500), modernist (100), adventure (100), fairy tale (100), and humor (100); GSM8K (500), MATH (400), and LogiQA (400); Gutenberg logic (250) and science (300); Wikipedia science (300).

The manifest is not in git. On the machine that produced the paper it is:

```text
~/data_brainScope/benchmark_full/manifest_final_v3.parquet
```

Columns are `unit_id`, `source`, `text`, `word_count`, `register`, and the 68 dimension scores. The dimension-to-system map used by the atlas is `~/data_brainScope/atlas/final_v3/dim_systems.json`. The taxonomy in code is `src/brainscope/benchmark/ontology_v3.py`.

Annotations were produced by DeepSeek-V4-Flash at temperature zero. The human check is the Miao2025 behavioural ratings, already archived at [doi:10.5281/zenodo.18315909](https://doi.org/10.5281/zenodo.18315909). This repository does not redistribute that dataset.

## Install

The package is managed with [uv](https://docs.astral.sh/uv/). Python 3.11 or newer.

```bash
uv sync
uv run brainscope --help
```

`uv sync` installs the library and the entry point `brainscope`. Large outputs are expected to be written under `~/data_brainScope`, not into the git tree. `outputs/` and `logs/` are gitignored.

The annotation commands read `DEEPSEEK_API_KEY` from the environment. No key is stored in the repository.

## Reproduce the atlas and the figures

These commands assume the final-v3 manifest and the Qwen atlas files are already on disk, which they are on the analysis machine. They do not re-extract routing.

Paper numbers for the selectivity atlas, the false-discovery rate, and the grey stratum:

```bash
uv run python scripts/atlas_v3_paper_numbers.py
```

Dimension correlation figure (raw Pearson, and the same matrix after the unit-level score is removed):

```bash
uv run python make_fig_heatmap_v3.py
```

Corpus composition figure, atlas drawing, ablation panel, and the Results 2 and Results 3 figures:

```bash
uv run python scripts/plot_corpus_stats_v3.py
uv run python scripts/draw_brain_regions_final_v3.py
uv run python scripts/plot_fig_ablation.py
uv run python scripts/plot_results2_figures.py
uv run python scripts/act3_fig_results3_combined.py
```

Figure scripts write PDFs under `~/paper_brainScope/paper/figures/` when that directory exists. The paper repository is separate from this one.

Rebuilding the selectivity maps from token-level routing is `scripts/act2_crossarch_selectivity.py`. The shell chain that waits for a finished extraction and then rebuilds the Qwen, Gemma, and gpt-oss-20b maps is `scripts/chain_final_v3_analysis.sh`. That chain needs the routing parquets. They are not in this repository.

Corpus construction, from raw text through the quality filter, is the `brainscope benchmark-build` command. The final-v3 strata added on top of the narrative base are harvested by `scripts/harvest_strata.py`, `scripts/harvest_reasoning_register.py`, `scripts/harvest_wikipedia.py`, and assembled by `scripts/merge_final_corpus.py`. Scoring a new stratum uses `scripts/annotate_reasoning_register.py` and `src/brainscope/benchmark/annotate_v3.py`.

The parcellation itself is `scripts/communities_final_v3.py`, the co-routing graph is `scripts/export_graph_final_v3.py`, and the modularity of that partition is `scripts/modularity_final_v3.py`. Within-source controls are `scripts/act2_stratum_controlled_selectivity.py`.

## Repository layout

```text
src/brainscope/            the library
  cli.py                   brainscope command line
  routing.py               token-level MoE routing extraction
  benchmark/               download, segment, filter, annotate, v3 ontology
  miao2025.py              read the Miao2025 ratings archive
  expert_path.py           expert-path summaries on those ratings
  act1/                    probes and features for the external-benchmark figures
  act2/                    co-occurrence and the ablation used by the supplement
  act3/steering.py         interventions used by the fear and dialogue experiments
scripts/                   final-v3 analysis and the paper figures
  act2_*final*             selectivity, stratum control, system summary
  communities_final_v3.py  parcellation at |r| >= 0.30
  draw_brain_regions_final_v3.py
  plot_corpus_stats_v3.py
  act1_*                   routing-trajectory and granularity figures
  act3_harm_*              read-only harm-detection monitor
  act3_fear_lesion*        fear-area lesion
  act3_dialogue_*          dialogue-area amplification
  act3_utility_*           shared utility battery
make_fig_heatmap_v3.py     68-dimension correlation figure
build_freq_cache.py        per-unit expert frequencies, an input to selectivity
compute_selectivity.py     Spearman maps from a frequency cache
docs/index.html            project page: claim, results, figures
docs/exhibit/              the sentence, its real routes, and a still of the atlas
docs/figures/              the paper figures shown above
docs/demo/                 recordings placed with the result they illustrate
scripts/render_area_exhibit.py   rebuilds the exhibit from the local routing and parcellation
```

Tests `test_cooccurrence_smoke.py` and `test_cooccurrence_v2.py` exercise `brainscope.cooccurrence`, which `scripts/build_cooccurrence_final_v3.py` calls.

## What is not in this repository

- Token-level routing telemetry. The Qwen run is one parquet per unit, about 66 GB, under `~/data_brainScope/routing/`. It was left out of git on purpose.
- The Zenodo upload directory and `zenodo_brainscope_upload.tar.gz`. That package is the benchmark table, the Qwen atlas files, and a snapshot of this code. It is assembled outside the repository and is not committed here.
- The manuscript, in the separate `paper_brainScope` repository.
- The Miao2025 ratings. Use the Zenodo record cited above.
- fMRI encoding, expert-pruning curves, and the exploratory steering studies that did not become paper figures. Those scripts were removed from this branch. The data files under `~/data_brainScope` were not deleted.
- Model weights.
