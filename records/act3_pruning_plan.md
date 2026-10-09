# Act 3 Case 3: Atlas-Guided Expert Pruning (Efficiency)

> **Status**: EXECUTED 2026-10-08 (matrix complete, paper section written,
> judge-passed). Results: atlas-low dominates random at every budget on ppl
> and MMLU; freq-low wins ppl at 75% but collapses functionally (MMLU
> 0.018, parse 11%) — "perplexity hides what compression destroys".
> **Model**: Qwen3.6-35B-A3B (40 layers x 256 experts, top-8)

## 1. Hypothesis (sharpened by Cases 1-2)

Cases 1-2 established that top-|r| atlas experts are RARE-FIRING
specialists (0.07-0.12x uniform routing occupancy) whose removal is
buffered by redundancy but whose amplification moves behavior. Case 3
tests the efficiency consequence with a sharp, intuitive claim:

> **Perplexity does not tell you what compression destroys; the atlas
> does.** Frequency-guided pruning preserves perplexity but damages
> downstream competence more than atlas-guided pruning, because what
> rare specialists carry is invisible to frequency-weighted metrics.

## 2. Design

- Pruning = routing-level exclusion: pruned (layer, expert) locations
  get router logits -inf before top-k, so the router renormalizes over
  survivors. No weight modification (inference-time; the paper framing
  is expert dropping for MoE compression).
- Budgets: prune 25% / 50% / 75% of all expert locations, uniform
  fraction per layer (each layer has 256 experts).
- Policies (global pruning order over all 10,240 locations):
  1. ATLAS-LOW: prune ascending by max-|r| across the 31 dimensions
     (protects atlas-important locations longest).
  2. RANDOM: random order (3 seeds for error bars).
  3. FREQUENCY-LOW: prune ascending by measured activation frequency
     (protects hot experts; the natural engineering baseline).
- Reference: unpruned baseline.
- Metrics:
  a. WikiText-2 (wikitext-2-raw-v1 test) perplexity, 1024-token
     windows — the frequency-dominated metric.
  b. MMLU accuracy on a fixed 500-question test subset (seed 1234),
     letter-answer parsing — the competence metric.
- Baseline runs: unpruned ppl + MMLU once; random policy gets 3 seeds
  per budget for variance.

## 3. Pre-registered gates

- If ATLAS-LOW and RANDOM never separate beyond the RANDOM seed spread
  at any budget -> honest null (redundancy extends to compression);
  Case 3 reports the null with the frequency-vs-atlas contrast as the
  analysis. No budget/policy changes after seeing results.
- Claim only what the curves show: differences at 75% budget, not 25%.

## 4. Compute

~10 configs x (WikiText ~2 min + MMLU-500 ~4 min) + model load.
Fits in one overnight window on 2-4 free GPUs via the dynamic picker.

## 5. Deliverables

- scripts/act3_pruning_eval.py (+ install_expert_prune in steering.py)
- outputs/act3/pruning_matrix.json
- Figure (policy x budget curves) + Case 3 section in results3.tex.
