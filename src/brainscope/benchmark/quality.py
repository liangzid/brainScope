"""Seven-layer quality pipeline for narrative units.

Filters out non-narrative, low-quality, or problematic units before
embedding clustering and LLM annotation.

Stages:
  1. Source-level dedup (MD5 hash)
  2. Structural cleaning (boilerplate markers)
  3. Language + encoding (fastText langdetect)
  4. Narrative integrity (word count, paragraph completeness, is_narrative)
  5. Content quality (coherence, writing quality)
  6. Content safety (NSFW, non-human-centric)
  7. Diversity stratification (topic × source balance)
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
from langdetect import detect, LangDetectException
from tqdm import tqdm


# ── Stage 1: Dedup ──────────────────────────────────────────────────────────

def dedup_by_hash(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate narrative units by MD5 hash of text content."""
    n_before = len(df)
    df = df.copy()
    df["text_hash"] = df["text"].apply(lambda t: hashlib.md5(t.encode()).hexdigest())
    df = df.drop_duplicates(subset="text_hash", keep="first")
    df = df.drop(columns=["text_hash"])
    n_removed = n_before - len(df)
    print(f"  [Stage 1] Dedup: {n_removed} duplicates removed, {len(df)} remaining")
    return df


# ── Stage 2: Structural cleaning ─────────────────────────────────────────────

# Patterns for non-narrative structural content.
_STRUCTURAL_PATTERNS = [
    re.compile(r"^\s*Author['’]?s?\s+[Nn]otes?\s*$", re.MULTILINE),
    re.compile(r"^\s*\[Author['’]?s?\s+[Nn]otes?\]", re.MULTILINE),
    re.compile(r"^\s*(?:A/N|A\.N\.|Author Note):", re.MULTILINE),
    re.compile(r"^\s*(?:Disclaimer|DISCLAIMER):", re.MULTILINE | re.IGNORECASE),
    re.compile(r"\[deleted\]|\[removed\]|\[ Removed by Reddit \]", re.IGNORECASE),
]


def _clean_text(text: str) -> str:
    """Remove structural boilerplate from a narrative unit."""
    for pat in _STRUCTURAL_PATTERNS:
        text = pat.sub("", text)
    # Collapse whitespace
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def clean_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Remove structural boilerplate from all units."""
    n_before = len(df)
    df = df.copy()
    df["text"] = df["text"].apply(_clean_text)
    # Remove units that became empty or too short after cleaning
    df["word_count"] = df["text"].apply(lambda t: len(re.findall(r"[A-Za-z0-9]+", t)))
    df = df[df["word_count"] >= 400].copy()  # slight tolerance below 500
    n_removed = n_before - len(df)
    print(f"  [Stage 2] Structural cleaning: {n_removed} emptied/shortened, {len(df)} remaining")
    return df


# ── Stage 3: Language + Encoding ─────────────────────────────────────────────

def _detect_lang(text: str) -> str | None:
    """Detect language of a text snippet using langdetect."""
    # Use first ~500 chars for speed
    sample = text[:500]
    if not sample.strip():
        return None
    try:
        return detect(sample)
    except LangDetectException:
        return None


def filter_language(df: pd.DataFrame, target_lang: str = "en", min_confidence_chars: int = 200) -> pd.DataFrame:
    """Filter to target language and remove encoding-corrupted units."""
    n_before = len(df)
    df = df.copy()

    # Language detection
    langs = []
    for text in tqdm(df["text"], desc="  langdetect"):
        langs.append(_detect_lang(text))
    df["lang"] = langs

    # Keep only target language and unknown (conservative: keep if can't detect)
    df = df[(df["lang"] == target_lang) | (df["lang"].isna())].copy()

    # Remove encoding-corrupted units (high ratio of replacement chars)
    def _encoding_ok(text: str) -> bool:
        bad_chars = text.count("\ufffd") + text.count("\x00")
        return bad_chars < 10

    df = df[df["text"].apply(_encoding_ok)].copy()

    df = df.drop(columns=["lang"])
    n_removed = n_before - len(df)
    print(f"  [Stage 3] Language + encoding: {n_removed} removed, {len(df)} remaining")
    return df


# ── Stage 4: Narrative integrity ─────────────────────────────────────────────

def _paragraph_integrity(text: str) -> bool:
    """Check that first paragraph starts with capital and last ends with punctuation."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return False
    first = paragraphs[0]
    last = paragraphs[-1]
    # First para should start with capital letter or quote
    first_ok = bool(re.match(r"^[\"'A-Z]", first))
    # Last para should end with sentence-ending punctuation
    last_ok = bool(re.search(r'[.!?"\']\s*$', last))
    return first_ok and last_ok


def filter_narrative_integrity(df: pd.DataFrame) -> pd.DataFrame:
    """Remove units that are not self-contained narrative fragments."""
    n_before = len(df)
    df = df.copy()

    # Word count filter (final enforcement)
    df["word_count"] = df["text"].apply(lambda t: len(re.findall(r"[A-Za-z0-9]+", t)))
    df = df[(df["word_count"] >= 500) & (df["word_count"] <= 2000)].copy()

    # Paragraph integrity
    df["_pi"] = df["text"].apply(_paragraph_integrity)
    df = df[df["_pi"]].copy()
    df = df.drop(columns=["_pi"])

    # Remove units that are mostly non-alpha (code, tables, pure numbers)
    def _alpha_ratio(text: str) -> float:
        alpha = sum(1 for c in text if c.isalpha() or c.isspace())
        return alpha / max(len(text), 1)

    df = df[df["text"].apply(_alpha_ratio) > 0.6].copy()

    # Remove units starting with common non-narrative markers
    _non_narrative_starts = [
        r"^\s*(?:Chapter|CHAPTER)\s+\d+\s*$",
        r"^\s*Table\s+of\s+Contents",
        r"^\s*(?:Index|INDEX)",
        r"^\s*(?:Preface|PREFACE|Foreword|FOREWORD)",
    ]
    _nn_pattern = re.compile("|".join(f"({p})" for p in _non_narrative_starts), re.IGNORECASE)

    df = df[~df["text"].str[:100].str.match(_nn_pattern)].copy()

    n_removed = n_before - len(df)
    print(f"  [Stage 4] Narrative integrity: {n_removed} removed, {len(df)} remaining")
    return df


# ── Stage 5: Content quality (placeholder for LLM-based scoring) ─────────────

def filter_content_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Placeholder for LLM-based coherence and writing quality filtering.

    Currently passes all units through. Will be implemented when the
    annotation LLM is selected.
    """
    print(f"  [Stage 5] Content quality: placeholder (0 removed), {len(df)} remaining")
    return df


# ── Stage 6: Content safety (placeholder for NSFW detection) ─────────────────

def filter_safety(df: pd.DataFrame) -> pd.DataFrame:
    """Placeholder for NSFW and non-human-centric content filtering.

    Currently passes all units through. Will be implemented with an
    NSFW classifier and character-detection heuristic.
    """
    print(f"  [Stage 6] Content safety: placeholder (0 removed), {len(df)} remaining")
    return df


# ── Stage 7: Diversity stratification ────────────────────────────────────────

def stratify_diversity(
    df: pd.DataFrame,
    cluster_col: str = "topic_cluster",
    min_per_cluster: int = 50,
    min_source_ratio: float = 0.15,
) -> pd.DataFrame:
    """Ensure diversity: each topic cluster has at least min_per_cluster units,
    and each source has at least min_source_ratio within each cluster.

    Note: this is applied AFTER clustering and annotation. It is included
    here for pipeline completeness.
    """
    print(f"  [Stage 7] Diversity stratification: {len(df)} units")
    if cluster_col not in df.columns:
        print("    Cluster column not found, skipping stratification.")
        return df

    # Report current distribution
    print(f"    Clusters: {df[cluster_col].nunique()}")
    for cluster in sorted(df[cluster_col].unique()):
        sub = df[df[cluster_col] == cluster]
        sources = sub["source"].value_counts()
        source_str = ", ".join(f"{s}={c}" for s, c in sources.items())
        print(f"    Cluster {cluster}: {len(sub)} units ({source_str})")

    # Downsample to enforce per-source minimum ratio within each cluster
    keep_mask = pd.Series(True, index=df.index)
    for cluster in df[cluster_col].unique():
        sub_idx = df[df[cluster_col] == cluster].index
        sub = df.loc[sub_idx]
        if len(sub) < min_per_cluster:
            keep_mask[sub_idx] = False
            continue
        for source in sub["source"].unique():
            source_count = (sub["source"] == source).sum()
            if source_count / len(sub) < min_source_ratio:
                keep_mask[sub_idx[sub["source"] == source]] = False

    df = df[keep_mask].copy()
    print(f"    After stratification: {len(df)} units")
    return df


# ── Full pipeline ────────────────────────────────────────────────────────────

def run_quality_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run all quality filtering stages on the narrative units DataFrame."""
    print(f"Quality pipeline starting: {len(df)} units")
    df = dedup_by_hash(df)
    df = clean_structure(df)
    df = filter_language(df)
    df = filter_narrative_integrity(df)
    df = filter_content_quality(df)
    df = filter_safety(df)
    # Stage 7 is run separately after clustering
    print(f"Quality pipeline complete: {len(df)} units")
    return df
