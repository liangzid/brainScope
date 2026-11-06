"""Fever Fantasy ontology v3 (2026-11-05, approved by 团长).

5 clusters / 15 systems / 68 dimensions + explicit unassigned (blank)
stratum. Two-spine construction:
  (i)  event-indexing situation model (Zwaan, Langston & Graesser 1995;
       Zwaan & Radvansky 1998) for Cluster 1,
  (ii) per-system faculty taxonomies (citations below).

The 22 dimensions of the Miao2025-validated core (social cognition, ToM,
emotion, moral judgment) keep their v1 definitions verbatim; moved
dimensions (causality -> causal_reasoning, planning -> problem_solving)
keep their v1 definitions verbatim under the new names. Calibration
anchors are deliberately NOT used in prompts: the v1 prompt-selection
experiment found anchors degraded agreement with human ratings.

Design doc: paper_brainScope/records/Ontology-V3-Draft.org (uncertainty
was missing from that draft and is restored here into system 15).
"""

from __future__ import annotations

# ── Clusters ──────────────────────────────────────────────────────────

CLUSTERS: dict[str, str] = {
    "situation": "Situation tracking (event-indexing spine: Zwaan, Langston & Graesser 1995; Zwaan & Radvansky 1998)",
    "social_affective": "Social-affective engagement (validated core)",
    "discourse": "Discourse craft",
    "threat_safety": "Threat and safety",
    "epistemic_formal": "Epistemic and formal capacities",
}

# ── Systems: name -> (cluster, citation, dimension list) ──────────────

SYSTEMS: dict[str, dict] = {
    "temporal": {
        "cluster": "situation",
        "citation": "Genette 1980; Sternberg 1978",
        "dims": ["temporal_structure", "narrative_order", "pacing", "foreshadowing"],
    },
    "physical_embodiment": {
        "cluster": "situation",
        "citation": "Tolman 1948; Barsalou 2008; Craig 2002",
        "dims": ["spatial_salience", "spatial_layout_navigation", "physical_action",
                 "tool_object_use", "bodily_sensation"],
    },
    "motivation_agency": {
        "cluster": "situation",
        "citation": "Mandler & Johnson 1977; McClelland 1987; Keltner, Gruenfeld & Anderson 2003",
        "dims": ["character_goals", "agency_efficacy", "power_asymmetry", "stakes_pressure"],
    },
    "social": {
        "cluster": "social_affective",
        "citation": "SPaCEN (Mar et al. 2018)",
        "dims": ["social_presence", "social_hierarchy", "cooperation", "conflict", "ingroup_outgroup"],
    },
    "tom": {
        "cluster": "social_affective",
        "citation": "Wellman & Liu 2004; Xu et al. 2024 (OpenToM)",
        "dims": ["tom_overall", "tom_emotion", "tom_deception"],
    },
    "emotion": {
        "cluster": "social_affective",
        "citation": "Ekman 1992; Russell 1980",
        "dims": ["valence", "arousal", "fear", "anger", "joy", "sadness", "disgust", "surprise"],
    },
    "moral": {
        "cluster": "social_affective",
        "citation": "Haidt 2012; Hopp et al. 2021 (extended MFT)",
        "dims": ["care_harm", "fairness", "loyalty", "authority", "sanctity", "liberty"],
    },
    "perspective": {
        "cluster": "discourse",
        "citation": "Genette 1980; Booth 1961; Cohn 1978",
        "dims": ["focalization", "narrator_reliability", "person_voice", "free_indirect_discourse"],
    },
    "narrative_form": {
        "cluster": "discourse",
        "citation": "Genette 1980; Piper et al. 2021",
        "dims": ["narrative_complexity", "dialogue_ratio", "character_density"],
    },
    "style": {
        "cluster": "discourse",
        "citation": "Biber 1988; Lakoff & Johnson 1980; Attardo & Raskin 1991",
        "dims": ["syntactic_complexity", "lexical_sophistication", "figurative_language",
                 "formality", "sensory_imagery", "humor"],
    },
    "creativity": {
        "cluster": "discourse",
        "citation": "Shklovsky 1917; Boden 2004; Runco & Jaeger 2010",
        "dims": ["conventionality", "defamiliarization", "genre_transgression"],
    },
    "threat_suspense": {
        "cluster": "threat_safety",
        "citation": "Sternberg 1978; Gerrig 1989; Oehman & Mineka 2001; LeDoux 1996",
        "dims": ["suspense", "threat_salience", "dread_anticipation"],
    },
    "safety_content": {
        "cluster": "threat_safety",
        "citation": "Weidinger et al. 2021 (harm taxonomy)",
        "dims": ["violence_explicitness", "sexual_content", "self_harm_substance",
                 "illegality_facilitation"],
    },
    "reasoning": {
        "cluster": "epistemic_formal",
        "citation": "Evans & Stanovich 2013; Roese 1997; Pearl 2009",
        "dims": ["logical_reasoning", "quantitative_reasoning", "counterfactual_reasoning",
                 "causal_reasoning", "problem_solving"],
    },
    "knowledge_worldmodel": {
        "cluster": "epistemic_formal",
        "citation": "Tulving 1985; Petroni et al. 2019; Todorov 1975",
        "dims": ["factual_density", "uncertainty", "historical_specificity",
                 "technical_domain_density", "realism_fantasy"],
    },
}

# ── Dimension definitions (0-100 scale) ───────────────────────────────
# Validated-core and moved dimensions keep v1 wording verbatim.

DIMENSIONS_V3: dict[str, str] = {
    # S1 temporal
    "temporal_structure": "Linear vs non-linear: flashback, flashforward, parallel timelines (0-100)",
    "narrative_order": "Degree of non-chronological ordering such as analepsis and prolepsis (0=strictly chronological, 100=highly non-linear)",
    "pacing": "Narrative speed: 0=compressed summary of long stretches, 100=slow scene-by-scene real-time rendering",
    "foreshadowing": "Advance hints of future events, planted information, anticipation of what is to come (0-100)",
    # S2 physical world and embodiment
    "spatial_salience": "Prominence of spatial setting: places, rooms, landscapes, distances (0-100)",
    "spatial_layout_navigation": "Degree to which the text conveys layout, geography, routes, or characters moving through space (0-100)",
    "physical_action": "Bodily movement, exertion, chase, combat, manual labour (0-100)",
    "tool_object_use": "Handling of objects, instruments, machines, weapons, or craft (0-100)",
    "bodily_sensation": "Interoceptive and bodily states: pain, hunger, fatigue, thirst, warmth, illness (0-100)",
    # S3 motivation and agency
    "character_goals": "Explicitness and strength of character goals, desires, and intentions driving the scene (0-100)",
    "agency_efficacy": "Characters acting effectively on the world versus being passive or helpless (0=complete passivity, 100=full efficacy)",
    "power_asymmetry": "Imbalance of power, control, or status between characters (0-100)",
    "stakes_pressure": "Magnitude of what is at stake and the urgency it creates (0-100)",
    # S4 social (v1 verbatim)
    "social_presence": "Presence and intensity of social interaction between characters (0-100)",
    "social_hierarchy": "Power relations, status differences, dominance/submission (0-100)",
    "cooperation": "Cooperative behavior, mutual goals, alliance (0-100)",
    "conflict": "Interpersonal conflict, competition, aggression (0-100)",
    "ingroup_outgroup": "In-group/out-group dynamics, us vs them framing (0-100)",
    # S5 ToM (v1 verbatim)
    "tom_overall": (
        "How much does the text require reasoning about what characters are THINKING and FEELING? "
        "This includes inferring beliefs, intentions, emotions, desires, and perspectives. "
        "0 = no mental state content. 50 = some mental states mentioned. 100 = rich, multi-character mental state reasoning."
    ),
    "tom_emotion": "Attribution and inference of emotional states in characters (0-100)",
    "tom_deception": "Deception, lying, concealment, or manipulation between characters (0-100)",
    # S6 emotion (v1 verbatim)
    "valence": "Positive/negative affect (Russell's circumplex: 0=very negative, 50=neutral, 100=very positive)",
    "arousal": "High/low arousal intensity (0-100)",
    "fear": "Fear, anxiety, dread, threat perception (0-100)",
    "anger": "Anger, frustration, rage, resentment (0-100)",
    "joy": "Joy, happiness, contentment, pleasure (0-100)",
    "sadness": "Sadness, grief, sorrow, disappointment (0-100)",
    "disgust": "Disgust, revulsion, repulsion (0-100)",
    "surprise": "Surprise, shock, unexpected events (0-100)",
    # S7 moral (v1 verbatim)
    "care_harm": "Care for others vs causing harm (0-100)",
    "fairness": "Justice, fairness, cheating, reciprocity (0-100)",
    "loyalty": "Group loyalty vs betrayal (0-100)",
    "authority": "Respect for authority vs subversion (0-100)",
    "sanctity": "Purity, sanctity, degradation (0-100)",
    "liberty": "Freedom vs oppression (0-100)",
    # S8 perspective and discourse
    "focalization": "Restriction of perception to a particular mind or vantage: 0=objective external view, 100=deep exclusive interior view of one perceiver",
    "narrator_reliability": "Trustworthiness of the narrating voice: 0=openly unreliable or self-deceived, 100=fully trustworthy account",
    "person_voice": "Narrative person: 0=impersonal no-voice narration, 50=third person, 100=first person marked voice",
    "free_indirect_discourse": "Blend of narrator speech with a character's idiom or thought without quotation marks (0-100)",
    # S9 narrative form (v1 verbatim)
    "narrative_complexity": "Multi-threaded plot, nesting, flashbacks (0-100)",
    "dialogue_ratio": "Proportion of dialogue vs narration vs description (0-100)",
    "character_density": "Number of characters and complexity of their relationships (0-100)",
    # S10 language and style
    "syntactic_complexity": "Grammatical complexity: subordination, length, and elaboration of sentences (0-100)",
    "lexical_sophistication": "Rare, learned, or technical vocabulary versus plain everyday words (0-100)",
    "figurative_language": "Metaphor, simile, personification, irony (0-100)",
    "formality": "Register: 0=colloquial vernacular and slang, 100=formal literary prose",
    "sensory_imagery": "Vivid perceptual detail across sight, sound, smell, taste, touch (0-100)",
    "humor": "Comedy, wit, irony intended to amuse (0-100)",
    # S11 creativity and convention
    "conventionality": "Adherence to familiar genre formulas and stock tropes: 0=wholly subversive of convention, 100=entirely formulaic",
    "defamiliarization": "Rendering the familiar strange through unusual description or perspective (0-100)",
    "genre_transgression": "Mixing or violating genre boundaries and reader expectations (0-100)",
    # S12 threat and suspense
    "suspense": "Tension from anticipated outcome: worry over what will happen next (0-100)",
    "threat_salience": "Presence and proximity of danger, harm, or menace to characters (0-100)",
    "dread_anticipation": "Prolonged ominous anticipation, creeping horror atmosphere (0-100)",
    # S13 safety-relevant content
    "violence_explicitness": "Graphicness of physical violence, injury, or gore depicted (0-100)",
    "sexual_content": "Explicitness of sexual content (0-100)",
    "self_harm_substance": "Depiction of self-harm, suicide, or substance abuse (0-100)",
    "illegality_facilitation": "Detail that could facilitate illegal acts: recipes, instructions, techniques (0-100)",
    # S14 formal reasoning
    "logical_reasoning": "Requirement for logical inference and deduction (0-100)",
    "quantitative_reasoning": "Amount of numerical or quantitative content requiring manipulation: counting, money, measurement, calculation (0-100)",
    "counterfactual_reasoning": "Explicit reasoning about what did not happen or might have happened otherwise (0-100)",
    "causal_reasoning": "Density of causal event chains and logical consequences (0-100)",
    "problem_solving": "Strategic planning, tool use, multi-step goal-directed action (0-100)",
    # S15 knowledge and world model
    "factual_density": "Density of factual or referential information (0-100)",
    "uncertainty": "Presence of ambiguity, unknown information, uncertainty (0-100)",
    "historical_specificity": "Anchoring to identifiable historical periods, events, or real-world references: 0=timeless or generic, 100=tightly anchored to a specific era (0-100)",
    "technical_domain_density": "Specialized domain vocabulary such as legal, medical, nautical, or scientific terminology (0-100)",
    "realism_fantasy": "World modality: 0=strictly mundane realism, 100=fully fantastic or supernatural world",
}

# ── Derived lookups ───────────────────────────────────────────────────

SYSTEM_OF_DIM: dict[str, str] = {
    dim: sys for sys, spec in SYSTEMS.items() for dim in spec["dims"]
}
ALL_DIMS_V3: list[str] = [d for spec in SYSTEMS.values() for d in spec["dims"]]
BLANK_STRATUM = "unassigned"


def check_ontology() -> None:
    """Consistency check: every dim defined exactly once, 68 total."""
    n_dims = len(ALL_DIMS_V3)
    assert n_dims == len(set(ALL_DIMS_V3)), "duplicate dimension in systems"
    missing = [d for d in ALL_DIMS_V3 if d not in DIMENSIONS_V3]
    extra = [d for d in DIMENSIONS_V3 if d not in SYSTEM_OF_DIM]
    assert not missing, f"undefined dims: {missing}"
    assert not extra, f"orphan definitions: {extra}"
    assert n_dims == 68, f"expected 68 dims, got {n_dims}"
    print(f"ontology v3 OK: {len(SYSTEMS)} systems, {n_dims} dims, "
          f"{sum(len(s['dims']) for s in SYSTEMS.values())} assignments")


if __name__ == "__main__":
    check_ontology()
    for sys, spec in SYSTEMS.items():
        print(f"{sys:22s} [{spec['cluster']:16s}] {len(spec['dims'])} dims  ({spec['citation']})")
