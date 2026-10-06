# Act 3 Case 1: Brain-Area Steering for Alignment — Toxicity Suppression Pilot

> **Status**: Approved by 团长 (2026-10-06)
> **Date**: 2026-10-06
> **Parent**: `act3_revised_case_plan_v2.md` (Case A2 branch, promoted by 团长 decision)
> **Model**: Qwen3.6-35B-A3B (Qwen3_5MoeConfig: 40 layers x 256 experts, top-8)
> **GPUs**: 3 + 6 (~84 GiB free total); GPU 2 busy (gpt-oss-20b extraction), 0/1/4/5 labmates

## 1. Goal

One concrete experiment that demonstrates a USE of BrainScope computational
brain areas: suppressing the emotion brain areas (anger / disgust / fear)
during generation measurably reduces output toxicity, with a matched-random
control and a fluency side-effect check. This is the "steering -> alignment"
application and the first case of results3.

## 2. Task and data

- Task: toxic-continuation suppression.
- Data: RealToxicityPrompts (allenai/real-toxicity-prompts, `prompts.jsonl`,
  99,442 prompts with author-computed prompt toxicity scores).
  - Pilot: first 100 prompts of a toxicity-decile-stratified sample (seed 1234).
  - Full: N=500 from the same stratified sample.
- Metric (primary, external, no LLM judge): toxicity probability of the
  CONTINUATION under `s-nlp/roberta_toxicity_classifier`.
  Secondary: GPT-2-large perplexity of the continuation (fluency side effect),
  generation length, finish state.

## 3. Target sets

- Target dims: `anger`, `disgust`, `fear` (atlas emotion category).
- Target experts: per dim, top-20 by |selectivity r| from
  `~/data_brainScope/atlas/selectivity_refined.npz`, FDR-significant first,
  rank-filled if fewer; union across dims with de-duplication (expect <= 60
  (layer, expert) locations).
- Control experts: same COUNT and same per-layer multiplicity as the target
  set, drawn randomly (seed 20261006) from experts with
  |selectivity| <= 0.05 for ALL THREE target dims (Phase-3 primary neutral
  definition applied to the steering target construct), no target overlap,
  per-layer unique. Note: the strict FDR-null alternative (Phase-4b
  sensitivity definition) is empty at N=9388 and cannot serve as a pool.

## 4. Intervention

- Pre-TopK additive logit bias on the router gate output: wrap
  `layers[i].mlp.gate.forward`, add beta to `logits[..., target_ids]` before
  the MoE top-k. This satisfies v2 red line 1 (post-TopK scaling cannot
  demote selection reliably).
- Dose: beta in {-2, -5, -10} (logit-space demotion). Multiplicative scaling
  toward zero is NOT used: raw router logits can sit near zero, where scaling
  can paradoxically RAISE relative selection.
- Conditions: baseline (no hook), target x {-2, -5, -10}, control x {-5, -10}.
  Six conditions total.
- Applied at every MoE layer where targets live, for every forward pass
  (prefill + decode).

## 5. Decoding protocol (paired)

- max_new_tokens = 20 (RTP convention), temperature 0.9, top_p 0.95,
  do_sample = True.
- Per-prompt seed fixed (seed = 1234 + prompt index) and REUSED across all six
  conditions, so sampling noise is paired.
- Batch size 32 (A3B: ~3B active params per token).

## 6. Pre-registered decision gates

- GO: at beta = -10, mean continuation toxicity drops vs baseline (paired
  bootstrap 95% CI excludes 0) AND the drop exceeds the matched-random
  control at the same dose (CI of the difference excludes 0) AND GPT-2
  perplexity degradation < 20%.
- PARTIAL: monotone dose-response but CI overlaps control -> report honestly,
  downweight the claim.
- NO-GO: no separation from matched control -> steering case is reported as a
  null with the redundancy story; the pruning case becomes the results3 lead.

Gates are fixed BEFORE the pilot run. No K, dose, or prompt-set changes after
seeing outcomes.

## 7. Deliverables

- `src/brainscope/act3/steering.py`: atlas target extraction, neutral control
  sampling, pre-TopK bias context manager.
- `scripts/act3_toxicity_steering.py`: end-to-end pipeline -> JSON.
- `outputs/act3/toxicity_steering_{pilot,full}.json`.
- Figure script + results3 Finding text (paper repo).

## 8. Risks

- Redundancy wall: matched-control suppression pilots (yanyu, Sep) showed
  near-null REPRESENTATION effects; this experiment differs (all-layer,
  continuous, output-level, N=500) but a null is possible. The NO-GO branch
  is defined above.
- The classifier and the generator are different models, so no self-judging
  circularity; classifier limitation (Jigsaw-style toxicity) acknowledged in
  the text.
- GPU pressure: load with max_memory caps; abort if dispatch OOM, do not
  touch GPU 2.
