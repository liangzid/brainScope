"""Text segmentation for narrative units.

Splits raw source texts into narrative units of 500-2000 words suitable
for cognitive dimension annotation and MoE routing extraction.

Three segmentation layers:
  Layer 1: Natural boundaries (chapters, scene breaks, post boundaries)
  Layer 2: Length-based filtering (discard <500, split >2000)
  Layer 3: Semantic fallback (embedding similarity drop for boundary-free text)
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterator

import pandas as pd
from tqdm import tqdm


# ── Constants ────────────────────────────────────────────────────────────────

MIN_WORDS = 500
MAX_WORDS = 2000
SPLIT_TARGET = 1200  # target word count when splitting long units

# Regex patterns for natural boundaries.
CHAPTER_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:CHAPTER|Chapter|chapte?r?)\s+[IVXLCDM0-9]+",
    re.MULTILINE,
)
SCENE_BREAK_PATTERN = re.compile(
    r"\n\s*[\*\-–—]{3,}\s*\n|\n\s*[#~]{3,}\s*\n|\n{3,}",
)


def _count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def _split_at_paragraph(text: str, target: int = SPLIT_TARGET) -> list[str]:
    """Split text at paragraph boundaries, aiming for target word count."""
    paragraphs = re.split(r"\n\s*\n", text)
    if len(paragraphs) <= 1:
        # Single paragraph: try sentence splitting
        return _split_at_sentence(text, target)

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = _count_words(para)
        if current_words + para_words > target * 1.5 and current:
            chunks.append("\n\n".join(current))
            current = [para]
            current_words = para_words
        else:
            current.append(para)
            current_words += para_words

    if current:
        chunk = "\n\n".join(current)
        if _count_words(chunk) > MAX_WORDS:
            chunks.extend(_split_at_sentence(chunk, target))
        else:
            chunks.append(chunk)

    return chunks


def _split_at_sentence(text: str, target: int = SPLIT_TARGET) -> list[str]:
    """Split text at sentence boundaries when paragraph splitting fails."""
    sentences = re.split(r'(?<=[.!?"])\s+', text)
    chunks = []
    current = []
    current_words = 0
    for sent in sentences:
        sw = _count_words(sent)
        if current_words + sw > target * 1.2 and current:
            chunks.append(" ".join(current))
            current = [sent]
            current_words = sw
        else:
            current.append(sent)
            current_words += sw
    if current:
        chunks.append(" ".join(current))
    return chunks if chunks else [text]


def _split_into_paragraph_chunks(text: str) -> list[str]:
    """Split text into paragraph-level chunks at double-newline boundaries."""
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip() and _count_words(p) >= 10]


def _segment_by_scene(text: str) -> list[str]:
    """Segment text at scene breaks and chapter markers."""
    # First, find all scene break positions
    boundaries = [0]

    for match in SCENE_BREAK_PATTERN.finditer(text):
        boundaries.append(match.end())

    for match in CHAPTER_PATTERN.finditer(text):
        if match.start() > 0:
            boundaries.append(match.start())

    boundaries.append(len(text))
    boundaries = sorted(set(boundaries))

    # Extract segments between boundaries
    segments = []
    for i in range(len(boundaries) - 1):
        seg = text[boundaries[i] : boundaries[i + 1]].strip()
        if _count_words(seg) >= 10:
            segments.append(seg)

    return segments


def _segment_by_paragraph(text: str) -> list[str]:
    """Segment text at paragraph boundaries when no scene breaks exist."""
    paragraphs = _split_into_paragraph_chunks(text)
    if len(paragraphs) <= 1:
        return [text]

    # Group paragraphs into units of target size
    units: list[str] = []
    current: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = _count_words(para)
        current.append(para)
        current_words += para_words

        if current_words >= MIN_WORDS:
            units.append("\n\n".join(current))
            current = []
            current_words = 0

    # Handle remaining paragraphs
    if current and current_words >= MIN_WORDS:
        units.append("\n\n".join(current))
    elif current and units:
        units[-1] = units[-1] + "\n\n" + "\n\n".join(current)

    return units


def _apply_length_filter(segments: list[str]) -> list[str]:
    """Layer 2: filter and split segments to [MIN_WORDS, MAX_WORDS]."""
    result = []
    for seg in segments:
        words = _count_words(seg)
        if words < MIN_WORDS:
            continue  # discard too-short segments
        elif words <= MAX_WORDS:
            result.append(seg)
        else:
            # Split long segments at paragraph boundaries
            sub_units = _split_at_paragraph(seg, target=SPLIT_TARGET)
            for sub in sub_units:
                sub_words = _count_words(sub)
                if sub_words >= MIN_WORDS:
                    result.append(sub)
    return result


# ── Main segmentation ────────────────────────────────────────────────────────

def segment_file(
    text: str,
    source: str,
    file_id: str,
) -> Iterator[dict]:
    """Segment a single raw text file into narrative units.

    Yields dicts with: unit_id, source, file_id, text, word_count.
    """
    # Layer 1: natural boundaries
    if source == "reddit":
        # Reddit posts are already atomic; just check length
        segments = [text]
    else:
        # Try scene breaks first, fall back to paragraph grouping
        segments = _segment_by_scene(text)
        if len(segments) <= 1:
            segments = _segment_by_paragraph(text)

    # Layer 2: length filtering
    units = _apply_length_filter(segments)

    for i, unit_text in enumerate(units):
        unit_hash = hashlib.md5(unit_text.encode()).hexdigest()[:12]
        yield {
            "unit_id": f"{source}_{file_id}_{unit_hash}",
            "source": source,
            "file_id": file_id,
            "segment_index": i,
            "text": unit_text,
            "word_count": _count_words(unit_text),
        }


def segment_directory(
    input_dir: str | Path,
    source: str,
) -> pd.DataFrame:
    """Segment all text files in a source directory.

    Returns a DataFrame with columns: unit_id, source, file_id,
    segment_index, text, word_count.
    """
    input_dir = Path(input_dir)
    text_files = sorted(input_dir.glob("*.txt"))
    print(f"Segmenting {len(text_files)} files from {source}...")

    rows = []
    for fpath in tqdm(text_files, desc=f"segment/{source}"):
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        file_id = fpath.stem
        for unit in segment_file(text, source=source, file_id=file_id):
            rows.append(unit)

    df = pd.DataFrame(rows)
    print(f"  Produced {len(df)} narrative units ({df['word_count'].mean():.0f} words avg)")
    return df


def segment_all(
    data_dir: str | Path,
) -> pd.DataFrame:
    """Segment all downloaded sources and combine into a single DataFrame."""
    data_dir = Path(data_dir)
    sources = {
        "gutenberg": data_dir / "gutenberg",
        "reddit": data_dir / "reddit",
        "fanfiction": data_dir / "fanfiction",
    }

    frames = []
    for source, path in sources.items():
        if path.exists() and list(path.glob("*.txt")):
            df = segment_directory(path, source)
            frames.append(df)
        else:
            print(f"Source {source}: no text files found, skipping.")

    if not frames:
        raise FileNotFoundError(f"No source directories found in {data_dir}")

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal: {len(combined)} narrative units across {combined['source'].nunique()} sources")
    return combined
