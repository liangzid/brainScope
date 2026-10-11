# BrainScope Act 3: Revised Case Study Plan

**Working draft for discussion.** This document proposes a revised structure for Act 3 based on the latest Act 1 and Act 2 results available on July 27, 2026. It is intended to complement, rather than replace, `act3_detailed_plan.md`.

The main principle is simple: establish causal evidence before moving to behavioral applications, and use explicit decision criteria before committing to expensive experiments.

## 1. Motivation

The latest results support several parts of the BrainScope hypothesis:

1. Routing trajectories have been evaluated on three external datasets and 37 dimensions. Twenty-eight of the 37 dimensions can be predicted significantly from the top 20 routing features.
2. Different cognitive dimensions are associated with selective experts, cross-layer co-routing pathways, and functional communities.
3. All 31 atlas dimensions exceed the shuffled null, and the overall Ridge probe reaches \(R=0.782\).
4. The current fMRI analysis covers eight participants and 25 stories. The manuscript reports a mean encoding correlation of \(r=0.241\), with significant RSA results in six of eight participants.
5. Initial \(k=50\) ablations for `social_presence` and `dialogue_ratio` produce larger hidden-state shifts when selective experts are removed than when the current random controls are removed.

Several methodological details still need to be checked before these findings are treated as firm premises:

- whether the top-20 experts in the Act 1 trajectory analysis were selected outside the outer cross-validation loop;
- whether the fMRI analysis used temporally blocked cross-validation and fitted PCA only on each training fold;
- whether the RSA was computed from independent measured fMRI patterns or from encoding-model predictions;
- whether the Act 2 random controls were matched for routing frequency and mean routing weight;
- how to interpret the weak agreement between selectivity and Ridge importance rankings, currently approximately \(r=0.10\).

The existing results therefore do not yet establish that selective experts are necessary causal units for a target dimension, that increasing their routing weights will steer model behavior in a predictable direction, or that experts can be aligned one-to-one across different MoE architectures. The current evidence for `tom_deception` is also not strong enough to support deception detection or mitigation as a primary application.

Act 3 should instead test three claims in sequence:

1. selective regions have dimension-specific causal effects under controlled intervention;
2. the functional organization of these regions is reproducible across MoE architectures;
3. a small set of atlas-defined routing signals can support useful prediction on independent data.

Behavioral steering or safety applications should follow only if the corresponding evidence supports them.

## 2. Proposed Structure

| Priority | Study | Main question | Initial scope |
|---|---|---|---|
| P0 | Stage 0: method audit | Are the external validation and fMRI results free of feature-selection leakage, temporal leakage, and circular analysis? | Start immediately; run alongside Case A |
| P0 | Case A: causal specificity | Does intervention on target experts produce a dimension-specific effect beyond carefully matched controls? | Begin with a small representation-level pilot |
| P1 | Case B: cross-model topology | Do different MoE models show similar cognitive organization over normalized depth and functional structure? | Start with a stratified feasibility sample |
| P1 | Case C: atlas-guided monitoring | Can experts fixed in advance by the atlas transfer to external datasets without using target labels for feature selection? | Begin after the relevant Stage 0 checks |
| Conditional | Case D: behavioral application | Can atlas information improve behavior, monitoring, or model preservation? | Select only after Cases A and C |

This structure gives the paper a clearer progression:

- **Causality:** controlled perturbations test whether identified regions have specific representational effects.
- **Generality:** cross-model analysis tests whether the organization extends beyond a single Qwen model.
- **Utility:** atlas-defined sparse routing features are evaluated as a low-cost and interpretable monitor.
- **Application:** the strongest validated result is developed into one behavioral demonstration.

---

## 3. Case A: Causal Specificity and Controlled Steering

### 3.1 Research Questions

When experts selective for one cognitive dimension are suppressed:

1. Does the frozen probe prediction for that dimension change systematically?
2. Is the hidden-state shift larger than the shift produced by matched random experts?
3. Is the effect stronger for the target dimension than for non-target dimensions?
4. Does the effect vary reproducibly with intervention strength?

### 3.2 Phase A1: Representation-Level Suppression

#### Target dimensions

The first pilot should use:

- `dialogue_ratio` as a positive control. It has the strongest current selectivity signal (\(r=0.906\)) and provides a direct test of the intervention pipeline.
- `social_presence` as the primary scientific dimension. It has strong selectivity (\(r=0.807\)), strong validation against human annotations (partial \(r=0.714\)), and an existing preliminary ablation result.

The second round can add:

- `tom_overall`, which remains the main theory-of-mind candidate but currently has weaker external validation (partial \(r=0.355\)) and no corresponding ablation result;
- `tom_deception` only if new independent evidence resolves its weak current meta-analytic result (\(p=0.412\)) and low prevalence among dominant ToM examples.

The final ranking of dimensions should consider:

- the number of FDR-significant experts;
- selectivity strength;
- baseline routing hit rate and routing-weight mass;
- external validation in Act 1;
- collinearity and likely confounds.

#### Expert sets

Construct the following sets separately for each dimension:

- positively selective experts;
- negatively selective experts;
- random experts matched by layer, routing frequency, mean routing weight, and per-layer count;
- experts selective for another dimension, used as a specificity control.

Positive and negative experts should not be pooled using \(|r|\), because their effects may have opposite directions.

#### Intervention

- Test \(K=5,10,20\).
- In the primary condition, intervene after Top-K selection by setting the routing weights of target experts to zero without renormalizing the remaining weights.
- In a sensitivity condition, apply the same suppression and then renormalize the remaining selected weights.
- Record the fraction of tokens affected, the number of target-expert hits, removed routing mass, layer-wise hit rates, and the number of tokens for which every selected sparse expert was suppressed.

Router-logit boosting and open-ended generation are outside the scope of A1.

#### Evaluation

- Extract baseline representations once.
- Train the probe only on baseline training representations.
- Freeze that probe and evaluate both baseline and intervened validation representations with the same estimator.
- Report Pearson \(r\), \(R^2\), paired prediction changes, and hidden-state cosine distance.
- Compare against a distribution of independently sampled matched-random expert sets.
- Use paired bootstrap confidence intervals and paired permutation tests.
- Compare the target-dimension effect with changes in non-target probes.
- Preserve per-example results and intervention diagnostics.

#### Decision criteria

Phase A2 should proceed only if:

1. the positive-control experiment produces a stable and detectable effect;
2. at least one cognitive dimension shows a target effect beyond the matched-random distribution;
3. the result cannot be explained by routing frequency or removed routing mass alone;
4. the intervention shows some dimension specificity rather than moving all probe outputs together.

If A1 does not meet these criteria, increasing \(K\) or pooling dimensions should not be used to force a positive result. A scientifically useful conclusion would still be possible: selective experts affect representation, but the relevant information is distributed or redundant, so selectivity does not imply local necessity.

### 3.3 Phase A2: Bidirectional Generation Steering

This phase is conditional on A1.

- Apply a controlled bias to router logits before Top-K selection.
- Test both enhancement and suppression.
- Use paired generations with identical prompts, decoding parameters, and random seeds.
- Evaluate the target dimension, non-target dimensions, and text quality together.
- Test several bias strengths to estimate a dose-response curve.
- Blind the experimental condition during evaluation.
- Include human review for a subset, an independent model evaluator, or an objective task metric. A single model should not both define the annotations and serve as the only judge of the intervention.

### 3.4 Expected Outputs

- A main comparison of target, matched-random, and other-dimension interventions.
- A dose-response analysis based on \(K\) and removed routing mass.
- Layer-wise hit rates, intervention diagnostics, and statistical tests.
- If A2 succeeds, paired generation results and a small set of representative examples.

---

## 4. Case B: Cross-Model Conservation of Functional Topology

### 4.1 Research Question

Do different sparse MoE models show similar cognitive organization at the level of:

- selectivity over normalized model depth;
- early-, middle-, and late-layer concentration by cognitive category;
- the proportion and concentration of selective experts;
- cross-layer pathway strength and community structure;
- the functional similarity structure among the 31 dimensions?

### 4.2 Unit of Comparison

Models with different numbers of layers and experts cannot be compared by flattening raw selectivity maps, matching expert IDs, or claiming that a specific expert is conserved across architectures.

The appropriate unit of comparison is normalized functional topology:

- relative layer depth;
- dimension-by-depth profiles;
- category-level depth profiles;
- selectivity concentration;
- pathway and community statistics.

### 4.3 Pilot Design

1. Audit model compatibility and memory requirements, then select one additional publicly available sparse MoE model that can be run reliably.
2. Draw a stratified sample of 500–1,000 benchmark examples, balancing cognitive scores and text length.
3. Estimate split-half or bootstrap reliability within each model before comparing models.
4. Normalize layer positions to \([0,1]\) and aggregate them into depth bins.
5. Compare dimension-by-depth profiles, category profiles, concentration measures, and pathway statistics.
6. Use repeated-sampling confidence intervals rather than a single prespecified correlation cutoff.

### 4.4 Decision Criteria

- **Proceed:** the additional model has adequate internal reliability, and at least a subset of dimensions or categories shows stable cross-model agreement.
- **Restricted claim:** category-level structure is reproducible but individual dimensions are not.
- **Stop:** the additional model is internally unstable. In this case, low cross-model similarity cannot be interpreted as model-specific organization.

### 4.5 Expected Outputs

- A joint plot of within-model reliability and cross-model similarity.
- Dimension-by-depth and category-by-depth heatmaps.
- A functional-topology similarity matrix.
- A cautious comparison of conserved and model-specific structure.

---

## 5. Case C: Atlas-Guided Cross-Dataset Monitoring

### 5.1 Research Question

Can a small set of experts fixed in advance by the 9,388-unit BrainScope atlas predict the corresponding cognitive attributes in independent data, without using target-dataset labels for feature selection, while approaching the performance of full-routing or hidden-state probes?

This would provide a practical use for the atlas:

- few features;
- low storage and computational overhead;
- a direct interpretation in terms of atlas dimensions;
- separation between feature definition and external evaluation;
- no dependence on successful generation steering.

### 5.2 Data and Task Selection

Initial tasks should come from external datasets with the clearest validated mappings, including:

- Social Chemistry 101;
- GoEmotions;
- MFTC;
- other datasets for which label mapping and data quality have already been checked.

`tom_deception` should not be prioritized unless its external validity and confounds are addressed.

The design must satisfy the following constraints:

- Do not use correlations with labels from the complete external dataset to select top experts.
- If any target-dataset-driven feature selection is included, perform it entirely within the training fold and report it separately from the atlas-only analysis.
- Freeze the atlas expert list, sign, and set size before inspecting external test labels.
- Prefer cross-source training and testing or leave-one-source-out evaluation over a random split from a single source.

### 5.3 Baselines

Use the same data partitions and comparable estimator capacity for:

1. atlas-preselected dimension-selective routing features;
2. layer-, frequency-, and weight-matched random experts;
3. the same number of high-frequency experts;
4. all routing features;
5. a full hidden-state probe as an upper reference;
6. simple surface-text features or a lightweight text baseline to identify dataset shortcuts.

If the data contain paired examples, repeated topics, or shared sources, use group- or source-based splits to prevent leakage.

### 5.4 Metrics

- For classification: AUROC, AUPRC, and Macro F1.
- For continuous labels: Pearson and Spearman correlations and \(R^2\).
- Multiple random seeds and bootstrap confidence intervals.
- Feature count, storage requirement, and inference overhead.
- Performance-cost trade-offs relative to matched-random and all-routing baselines.

### 5.5 Success Criteria

Atlas-selected features do not need to outperform a full hidden-state representation. The useful result is that they:

- significantly outperform strictly matched random features;
- retain meaningful predictive performance with substantially fewer features than all-routing models;
- preserve the direction of the result across independent sources or datasets;
- cannot be explained entirely by text length, topic, emotional intensity, or similar confounds.

### 5.6 Relation to Act 1

Act 1 already asks whether top-20 routing features can predict human-annotated dimensions on external datasets. Case C must address the stronger transfer question: whether a set of routing signals defined solely by the atlas, without access to the target labels, generalizes across data sources.

If the existing Act 1 top-20 experts were already selected exclusively from the atlas, Case C should use cross-source transfer, cross-dataset transfer, or a prospective holdout rather than repeat the same probing experiment.

---

## 6. Case D: Conditional Behavioral Application

Case D should be chosen from the results of Cases A and C rather than fixed in advance as deception mitigation or prompt engineering.

### D1. Targeted Generation or Safety Intervention

Use this path if:

- A2 demonstrates stable, bidirectional, dimension-specific steering;
- the target dimension has reliable external validity.

Select one behavioral task directly tied to the best-supported dimension and run a focused downstream study.

### D2. Cognitive Monitoring

Use this path if:

- Case C reliably outperforms matched-random controls on independent data;
- steering is weak or has substantial side effects.

In this setting, low-cost cognitive telemetry becomes the main application, without an unsupported mitigation claim.

### D3. Atlas-Guided Preservation or Pruning

Use this path if:

- A1 shows that some regions have reproducible representational effects;
- A2 does not provide reliable directional control of generation.

Under the same pruning or suppression budget, compare:

- preservation of target cognitive regions;
- random preservation;
- preservation of high-frequency experts.

Evaluate retention of both target cognitive probes and general language ability. This would test whether atlas information is useful for model compression without relying on steering.

---

## 7. Revision of the Original Cases

| Original proposal | Revised placement | Decision |
|---|---|---|
| Controlled generation steering | Case A2 | Retain, but only after A1 |
| Cross-model conservation | Case B | Retain as normalized functional topology |
| Deception detection and mitigation | Conditional Case D | Defer; LIAR labels should not be treated as direct measures of deceptive intent |
| Prompt engineering and activation-guided downstream tasks | Conditional Case D | Remove ordinary prompt engineering as a main contribution; activation-guided methods depend on A2 |
| Routing-based cognitive monitor | Case C | Reformulate as atlas-guided transfer with strict separation from target labels |

---

## 8. Methodological Requirements

1. **Distinguish intervention points.** Scaling routing weights after Top-K selection cannot recruit an unselected expert. Enhancement requires a pre-Top-K change to router logits.
2. **Keep positive and negative selectivity separate.** Pooling experts by \(|r|\) can mix opposing effects.
3. **Freeze the probe.** Retraining separate probes for baseline and intervention conditions tests whether information can be decoded again, not how the same readout changes after intervention.
4. **Match routing properties in the controls.** Random sets should match layer, routing frequency, mean routing weight, and per-layer count.
5. **Use paired generation experiments.** Prompts, seeds, and decoding parameters should be identical across conditions. Primary tests should be paired.
6. **Measure the delivered intervention.** \(K\) alone is not a sufficient dose measure; token hit rate and removed or added routing mass must be reported.
7. **Avoid a closed evaluation loop.** Blind the conditions and include an independent evaluator, a human subset, or an objective task metric.
8. **Establish internal reliability before cross-model interpretation.** An unstable selectivity map cannot support a meaningful cross-model comparison.

---

## 9. Execution Plan

### Stage 0: Focused Audit and Design Freeze

Stage 0 is limited to implementation details that could change the interpretation of existing evidence. It should not block development of the Case A pipeline.

1. Audit Act 1 trajectory feature selection:
   - determine whether experts were selected only from the BrainScope atlas or with labels from the complete external dataset;
   - if target labels were used, verify that selection was nested within each outer training fold.
2. Audit fMRI encoding:
   - verify story- or time-blocked cross-validation;
   - verify that scaling and PCA were fitted only on each training fold;
   - verify that overlapping windows or samples from the same story did not cross training and test partitions.
3. Audit RSA:
   - verify that the neural RDM was derived from independently measured fMRI patterns;
   - if encoding predictions were reused, revise the interpretation or rerun the analysis independently.
4. Summarize selectivity, FDR results, routing hits, external validation, collinearity, and current ablation evidence for all 31 dimensions.
5. Freeze `dialogue_ratio` and `social_presence` as the first Case A targets, with primary outcomes and exclusion rules specified in advance.
6. Confirm that a second MoE model can be loaded and instrumented reliably.

The audit should produce a one-page table with `PASS`, `NEEDS RE-RUN`, or `INTERPRETATION ONLY` for each item. Only the affected analysis should be rerun.

### Stage 1: Small Pilots

- **A1:** `dialogue_ratio` and `social_presence` across three values of \(K\), positive and negative expert sets, and matched controls.
- **B:** a 500–1,000-example cross-model topology pilot.
- **C:** after confirming label-independent feature selection, one external source and one high-reliability dimension for an atlas-guided transfer pilot.

### Stage 2: Review Against Decision Criteria

- A1 passes: implement pre-Top-K logit steering and proceed to A2.
- B is internally reliable and shows a cross-model signal: expand extraction.
- C outperforms matched-random controls: extend to additional independent tasks.
- Select Case D from the strongest result in A or C rather than committing to deception in advance.

### Stage 3: Full Experiments and Paper Integration

- Expand only the branches that meet their decision criteria.
- Keep unsuccessful branches as limitations or supplementary results without changing the criteria retrospectively.
- Build the main paper around one complete chain of evidence rather than several weak applications.

---

## 10. Minimum Publishable Combination

The preferred combination is:

1. controlled evidence for causal specificity from Case A1;
2. a reliable functional-topology comparison with at least one additional MoE model;
3. one atlas-guided cross-dataset monitor with no target-label feature selection;
4. one behavioral demonstration selected from A2 or Case D.

Even if generation steering is not successful, the paper can still support a coherent sequence:

> **encoding → localization → controlled perturbation → cross-model organization → interpretable monitoring**

This is a more defensible contribution than presenting steering, deception, prompt engineering, and several downstream tasks without equally strong evidence for each.

## 11. Immediate Next Steps

1. Review and agree on the revised case structure.
2. Conduct the focused audit of Act 1 trajectory feature selection and the fMRI cross-validation/RSA implementation.
3. Fix `dialogue_ratio` and `social_presence` as the first A1 targets, with `tom_overall` reserved for the second round.
4. Keep the revised experiment design in a separate record rather than overwriting `act3_detailed_plan.md`.
5. Implement and smoke-test the A1 suppression pipeline without starting an expensive full experiment.
6. Use the Stage 0 result to decide whether Case C should be an atlas-only replication, cross-source transfer, or prospective holdout.
7. Decide on A2, full Case B extraction, and Case D only after reviewing the pilot results.
