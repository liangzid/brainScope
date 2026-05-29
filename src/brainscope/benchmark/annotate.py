"""LLM-based cognitive dimension annotation for narrative units.

Scores each narrative unit on 29 cognitive dimensions across 6 categories.
LLM annotator TBD pending cost analysis.

Dimensions defined in: records/narrative-taxonomy.org
"""

from __future__ import annotations


# Dimension definitions (matching records/narrative-taxonomy.org)
DIMENSIONS = {
    # 1. Social Cognition
    "social_presence": "Presence and intensity of social interaction between characters (0-100)",
    "social_hierarchy": "Power relations, status differences, dominance/submission (0-100)",
    "cooperation": "Cooperative behavior, mutual goals, alliance (0-100)",
    "conflict": "Interpersonal conflict, competition, aggression (0-100)",
    "ingroup_outgroup": "In-group/out-group dynamics, us vs them framing (0-100)",
    # 2. Theory of Mind (simplified: composite + two key sub-dimensions)
    "tom_overall": (
        "How much does the text require reasoning about what characters are THINKING and FEELING? "
        "This includes inferring beliefs, intentions, emotions, desires, and perspectives. "
        "0 = no mental state content. 50 = some mental states mentioned. 100 = rich, multi-character mental state reasoning."
    ),
    "tom_emotion": "Attribution and inference of emotional states in characters (0-100)",
    "tom_deception": "Deception, lying, concealment, or manipulation between characters (0-100)",
    # 3. Emotion
    "valence": "Positive/negative affect (Russell's circumplex: 0=very negative, 50=neutral, 100=very positive)",
    "arousal": "High/low arousal intensity (0-100)",
    "fear": "Fear, anxiety, dread, threat perception (0-100)",
    "anger": "Anger, frustration, rage, resentment (0-100)",
    "joy": "Joy, happiness, contentment, pleasure (0-100)",
    "sadness": "Sadness, grief, sorrow, disappointment (0-100)",
    "disgust": "Disgust, revulsion, repulsion (0-100)",
    "surprise": "Surprise, shock, unexpected events (0-100)",
    # 4. Moral Judgment
    "care_harm": "Care for others vs causing harm (0-100)",
    "fairness": "Justice, fairness, cheating, reciprocity (0-100)",
    "loyalty": "Group loyalty vs betrayal (0-100)",
    "authority": "Respect for authority vs subversion (0-100)",
    "sanctity": "Purity, sanctity, degradation (0-100)",
    "liberty": "Freedom vs oppression (0-100)",
    # 5. Narrative Structure
    "narrative_complexity": "Multi-threaded plot, nesting, flashbacks (0-100)",
    "temporal_structure": "Linear vs non-linear: flashback, flashforward, parallel timelines (0-100)",
    "dialogue_ratio": "Proportion of dialogue vs narration vs description (0-100)",
    "character_density": "Number of characters and complexity of their relationships (0-100)",
    "causality": "Density of causal event chains and logical consequences (0-100)",
    # 6. Epistemic & Reasoning
    "factual_density": "Density of factual or referential information (0-100)",
    "logical_reasoning": "Requirement for logical inference and deduction (0-100)",
    "uncertainty": "Presence of ambiguity, unknown information, uncertainty (0-100)",
    "planning": "Strategic planning, tool use, multi-step goal-directed action (0-100)",
}


def build_prompt(text: str) -> str:
    """Build an annotation prompt for a single narrative unit.

    Asks the LLM to score the text on all 29 dimensions.
    """
    dim_list = "\n".join(f"- {name}: {desc}" for name, desc in DIMENSIONS.items())
    dim_names = "\n".join(DIMENSIONS.keys())

    prompt = f"""You are a cognitive science annotator. Read the following narrative fragment
and score it on each of the listed cognitive dimensions.

For each dimension, provide an integer score from 0 (not present at all)
to 100 (maximally present). Be precise and consistent.

Dimensions:
{dim_list}

Narrative fragment:
---
{text}
---

Return your scores in this exact JSON format:
{{
{",".join(f'  "{name}": <score>' for name in DIMENSIONS)}
}}

Only return the JSON object, no other text."""
    return prompt


def annotate_unit(text: str, llm_callable=None) -> dict[str, float] | None:
    """Annotate a single narrative unit.

    Args:
        text: narrative text (500-2000 words).
        llm_callable: function(text, prompt) -> str that calls an LLM API.

    Returns:
        dict of dimension_name -> score, or None on failure.
    """
    if llm_callable is None:
        raise NotImplementedError(
            "LLM annotation backend not configured. "
            "Call with llm_callable=(your_api_function)."
        )

    prompt = build_prompt(text)
    try:
        response = llm_callable(text, prompt)
        import json

        scores = json.loads(response)
        # Validate all dimensions are present
        for dim in DIMENSIONS:
            if dim not in scores:
                scores[dim] = None
        return scores
    except Exception as e:
        print(f"Annotation failed: {e}")
        return None
