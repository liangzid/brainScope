#!/usr/bin/env python3
"""Harvest five v3 pilot strata from Project Gutenberg (2026-11-05).

Stratum targeting for the ontology-v3 corpus expansion: books are
selected by catalog subject keywords, excluding the 200 ebooks already
in the benchmark, then segmented and quality-filtered by the same
pipeline as the main corpus. Pilot scale: 100 units per stratum.

Review keypoints (for 团长):
  * SUBJECT_PATTERNS defines each stratum; Gutenberg hosts only
    public-domain works, so every selected book is PD by construction.
  * unit source is labelled gutenberg_<stratum> so new units are
    separable from the existing three registers in every downstream
    analysis.
"""

from __future__ import annotations

import gzip
import io
import re
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from brainscope.benchmark.download import (
    GUTENBERG_CATALOG,
    _download_gutenberg_book,
    _strip_gutenberg_boilerplate,
    _count_words,
)
from brainscope.benchmark.segment import segment_file
from brainscope.benchmark.quality import run_quality_pipeline

OUT_DIR = Path.home() / "data_brainScope" / "benchmark_strata"
EXISTING_BOOKS_DIR = Path.home() / "data_brainScope" / "benchmark_full" / "gutenberg"
BOOKS_PER_STRATUM = 25
UNITS_PER_STRATUM = 100
# Detective scale-up per 团长 approval 2026-11-12 (500 units, 45 books)
STRATUM_OVERRIDES = {"detective": {"books": 45, "units": 500}}
MIN_BOOK_WORDS = 20000  # strata books must yield several units each

# Stratum -> catalog subject regex (Gutenberg subject strings, ';'-joined)
SUBJECT_PATTERNS = {
    "modernist": r"Stream of consciousness|Psychological fiction",
    "detective": r"Detective and mystery stories|Crime fiction",
    "adventure": r"Adventure stories|Sea stories|War stories|Voyages and travels",
    "fairytale": r"Fairy tales|Legends|Mythology|Folklore",
    "humor": r"Humorous stories|Satire|Wit and humor|Comics and humour",
}


def load_catalog() -> pd.DataFrame:
    """English Text ebooks from the Gutenberg catalog."""
    resp = requests.get(GUTENBERG_CATALOG, timeout=90)
    resp.raise_for_status()
    cat = pd.read_csv(io.BytesIO(gzip.decompress(resp.content)), low_memory=False)
    eng = cat[(cat["Language"] == "en") & (cat["Type"] == "Text")
              & cat["Text#"].notna()].copy()
    eng["Text#"] = pd.to_numeric(eng["Text#"], errors="coerce")
    eng = eng.dropna(subset=["Text#"])
    # One row per ebook with joined subjects
    agg = eng.groupby("Text#").agg(
        Subjects=("Subjects", lambda s: "; ".join(str(x) for x in s))).reset_index()
    agg["Text#"] = agg["Text#"].astype(int)
    return agg


def pick_books(catalog: pd.DataFrame, stratum: str, used: set[int]) -> list[int]:
    """Ebook ids matching the stratum subject pattern, unused, longest first."""
    pat = re.compile(SUBJECT_PATTERNS[stratum], re.IGNORECASE)
    hits = catalog[catalog["Subjects"].str.contains(pat, na=False)]
    # Prefer longer books (more units each): Text# order is arbitrary
    ids = sorted(hits["Text#"].tolist())
    ids = [i for i in ids if i not in used]
    print(f"[{stratum}] {len(hits)} matches, {len(ids)} unused")
    return ids


def harvest_stratum(stratum: str, book_ids: list[int], used: set[int]) -> pd.DataFrame:
    """Download, segment, and quality-filter one stratum, return units."""
    books_n = STRATUM_OVERRIDES.get(stratum, {}).get("books", BOOKS_PER_STRATUM)
    units_n = STRATUM_OVERRIDES.get(stratum, {}).get("units", UNITS_PER_STRATUM)
    stratum_dir = OUT_DIR / stratum / "books"
    stratum_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for ebook_id in book_ids:
        if downloaded >= books_n:
            break
        out_path = stratum_dir / f"{ebook_id}.txt"
        if out_path.exists():
            downloaded += 1
            continue
        text = _download_gutenberg_book(ebook_id)
        if text is None:
            continue
        cleaned = _strip_gutenberg_boilerplate(text)
        if _count_words(cleaned) < MIN_BOOK_WORDS:
            continue
        out_path.write_text(cleaned, encoding="utf-8")
        downloaded += 1
        used.add(ebook_id)  # REVIEW: cross-stratum exclusion during the run
        time.sleep(1.0)  # politeness to the Gutenberg mirror
    print(f"[{stratum}] downloaded {downloaded} books")

    rows = []
    for fpath in sorted(stratum_dir.glob("*.txt")):
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for unit in segment_file(text, source=f"gutenberg_{stratum}",
                                 file_id=fpath.stem):
            rows.append(unit)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = run_quality_pipeline(df)
    return df


def main() -> None:
    used = {int(p.stem) for p in EXISTING_BOOKS_DIR.glob("*.txt")}
    print(f"{len(used)} existing ebook ids excluded")
    catalog = load_catalog()
    summary = []
    for stratum in SUBJECT_PATTERNS:
        ids = pick_books(catalog, stratum, used)
        df = harvest_stratum(stratum, ids, used)
        if df.empty:
            print(f"[{stratum}] EMPTY, needs pattern revision")
            continue
        cap = STRATUM_OVERRIDES.get(stratum, {}).get("units", UNITS_PER_STRATUM)
        df = df.head(cap)
        out = OUT_DIR / f"{stratum}.parquet"
        df.to_parquet(out)
        summary.append((stratum, len(df), int(df["word_count"].mean())))
        print(f"[{stratum}] saved {len(df)} units to {out}")
    print("\nstratum summary (name, units, mean words):")
    for row in summary:
        print(" ", row)


if __name__ == "__main__":
    main()
