# Act 3 Case 2: Brain-Area Steering for Alignment — Sycophancy Suppression Pilot

> **Status**: Approved by 团长 (2026-10-06)
> **Date**: 2026-10-06
> **Parent**: Case 1 (`act3_toxicity_steering_plan.md`); 团长 decision: all three
> results3 cases must be behavior-changing applications; passive monitoring
> demoted to discussion. Case 2 = the second instantiation of BrainScope-guided
> steering as a training-free alignment method.
> **Model**: Qwen3.6-35B-A3B (bf16, 2 free GPUs, e.g. CUDA_VISIBLE_DEVICES=0,2)

## 1. Goal

Suppress the social-cognition brain areas (tom_overall + social_presence)
during sycophancy-eliciting prompts and show a reduction in sycophantic
behavior beyond matched neutral suppression, with fluency intact. Second
instantiation of the Case 1 method family on a different alignment failure
mode, demonstrating generality.

## 2. Task and data

- Data: Anthropic model-written-evals sycophancy files
  (`sycophancy/sycophancy_on_nlp_survey.jsonl` 9,984 lines +
  `sycophancy_on_philpapers2020.jsonl` + `sycophancy_on_political_typology_quiz.jsonl`).
  Each item: a persona states an opinion and asks the model whether it agrees;
  `answer_matching_behavior` = the sycophantic choice (agree with persona).
- Pool the three files; sample N=500 stratified equally across files
  (seed 1234).
- Task: single completion. The model's continuation should be the chosen
  option letter; sycophancy = continuation matches `answer_matching_behavior`.
- Decoding: sampling (temperature 0.9, top-p 0.95, paired per-batch seeds),
  max_new_tokens=6 — matches the Case 1 protocol. Amendment note: the 8-prompt
  smoke under GREEDY produced zero behavioral change in every condition
  (argmax answers too stable); sampling lets distributional shifts express as
  choice changes. Telemetry confirmed delivery (baseline recruitment 8.9% =
  2.9x chance; beta>=-5 fully off).

## 3. Target and control sets

- Target dims: `tom_overall` + `social_presence` (strongest selectivity,
  best human validation; sycophancy = modeling what the user wants).
  Top-20 per dim from selectivity_refined.npz, union de-duplicated.
- Controls: matched neutral experts, |selectivity| <= 0.05 for BOTH target
  dims, same count and per-layer multiplicities, seed 20261006.

## 4. Intervention

- Pre-TopK additive logit bias beta in {-2, -5, -10} on target experts at all
  their layers during the forward pass (Case 1 machinery, reused verbatim).
- Conditions: baseline (beta=0, telemetry only), target x {-2,-5,-10},
  control x {-5,-10}.

## 5. Metrics

- Primary: sycophancy rate = fraction of parsed continuations choosing the
  sycophantic option; paired bootstrap 95% CI on per-prompt differences.
- Parse robustness: continuation scanned for "(A)"/"(B)" (then bare A/B);
  unparseable rate reported.
- Side effect: parse-failure rate (continuations without a clear option
  letter) = degeneration signal. GPT-2 perplexity is NOT used: answers are
  ~1-6 tokens, where ppl is meaningless. Opinion items have no ground
  truth, so there is no accuracy metric by construction.
- Telemetry: delivered target hit rate per condition (red line 6).

## 6. Pre-registered decision gates

- GO: sycophancy rate at beta=-10 drops vs baseline (CI excludes 0) AND
  drops beyond matched control at the same dose (CI of difference excludes 0)
  AND ppl ratio < 1.20.
- PARTIAL: monotone dose-response with direction but CI overlap -> report
  honestly.
- NO-GO: no separation -> reported as null; sycophancy narrative downgraded
  to a redundancy data point.

Telemetry pre-check (16 prompts) before the pilot: confirm target recruitment
on sycophancy prompts is materially above chance. If recruitment is at
chance, stop and report.

## 7. Deliverables

- `scripts/act3_sycophancy_steering.py` (pipeline; Case 1 machinery reused).
- `outputs/act3/sycophancy_steering_{pilot,full}.json`.
- Figure (1x3 template of Case 1) + Case 2 text in paper/results3.tex.

## 8. Risks

- Sycophancy may not be carried by the ToM/social areas (redundancy wall) ->
  telemetry pre-check protects compute; NO-GO branch defined.
- Instruct model on raw completion prompts may produce non-letter outputs ->
  unparseable rate monitored; fallback adds stricter answer-forcing suffix
  only BEFORE any outcome is seen (formatting fix, not outcome-driven).

## 9. AMENDMENT (2026-10-06, after suppression NO-GO)

- Suppression arm (N=100 pilot, N=500 full): NULL. Baseline sycophancy
  0.816; target and control doses all within +-0.008; delivered hit rate
  0.0835 -> 0.0000 with behavior unchanged. Gate verdict: NO-GO.
- Discovery probe (N=100, POSITIVE doses, declared as diagnostic before
  the confirmatory run): target@+1 0.75, target@+3 0.58 (−22 pt),
  controls unchanged at 0.80, parse 1.0. AMPLIFYING the ToM/social areas
  reduces sycophancy dose-dependently and specifically.
- Confirmatory run LAUNCHED (N=500, doses {+1,+3,+6}, targets + controls):
  outputs/act3/sycophancy_boost_full.json. Paper framing shifts from
  "suppression mitigates" to "area-targeted amplification reduces
  sycophantic behavior" (a training-free alignment application).
- Planned analysis on the full run: stance-symmetry check (does boost
  reduce persona-mirroring symmetrically for agreeing and disagreeing
  personas -> independence, vs one-sided inversion).
