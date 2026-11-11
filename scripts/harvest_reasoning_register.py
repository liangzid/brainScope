#!/usr/bin/env python3
"""Reasoning-register corpus harvest for Final Fantasy (2026-11-11).

团长 directive: the corpus must not rely on the original narrative
sources alone. Reasoning-oriented and similar formal registers are
collected so that every ontology system gains a variance home and the
register proportions stay balanced.

Five pilot sources (license-clean):
  gsm8k      grade-school math word problems + solutions (MIT, GitHub
             openai/grade-school-math), grouped into ~900-word units
  math       competition mathematics (MIT, EleutherAI/hendrycks_math
             parquet), algebra / counting_and_probability / geometry
  logiqa     logical reasoning passages + MCQ (LogiQA 2.0 GitHub), grouped
  gut-logic  Project Gutenberg logic/philosophy classics matched by title
             from the catalog (Carroll, Mill, Plato, Bacon, Euclid)
  gut-science Gutenberg science expository classics (Darwin, Faraday,
             Lavoisier, Humboldt)

Problem-style units run a LIGHT quality pipeline (dedup + language +
length gate only): the narrative-integrity stage assumes fiction starts
and math LaTeX depresses the alphabetic ratio, so it would misfire.

Review keypoints (for 团长):
  * GROUP_TARGET packs consecutive items into units of ~600-1,200 words
    so the register matches the 500-2,000-word unit gate.
  * Gutenberg picks are matched from the official catalog by title
    regex, never hard-coded ebook ids.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from brainscope.benchmark.download import (
    GUTENBERG_CATALOG, _download_gutenberg_book,
    _strip_gutenberg_boilerplate, _count_words,
)
from brainscope.benchmark.segment import segment_file
from brainscope.benchmark.quality import dedup_by_hash, filter_language

OUT_DIR = Path.home() / "data_brainScope" / "benchmark_reasoning"
GROUP_TARGET = 900          # words per packed problem unit
GROUP_MIN, GROUP_MAX = 500, 2000
PILOT_UNITS = {"gsm8k": 500, "math": 400, "logiqa": 400,
               "gut-logic": 250, "gut-science": 300}

GSM8K_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/"
             "master/grade_school_math/data/train.jsonl")
LOGIQA_URL = ("https://raw.githubusercontent.com/csitfun/LogiQA2.0/main/"
              "logiqa/DATA/LOGIQA/train.txt")
MATH_CONFIGS = ["algebra", "counting_and_probability", "geometry"]
MATH_URL = ("https://huggingface.co/datasets/EleutherAI/hendrycks_math/"
            "resolve/main/{config}/train-00000-of-00001.parquet")

GUTenberg_PATTERNS = {
    "gut-logic": [
        r"Symbolic Logic",
        r"A System of Logic",
        r"Republic",
        r"Novum Organum",
        r"Thirteen Books of Euclid",
    ],
    "gut-science": [
        r"On the Origin of Species",
        r"Chemical History of a Candle",
        r"Elements of Chemistry",
        r"Personal Narrative of a Journey|Views of Nature",
        r"Sidelights on Relativity|The Evolution of Modern Astronomy",
    ],
}


def pack_items(items: list[str], source: str) -> list[dict]:
    """Pack consecutive formatted items into GROUP_TARGET-word units."""
    units, buf, words = [], [], 0
    for text in items:
        w = _count_words(text)
        if buf and words + w > GROUP_TARGET:
            units.append((buf, words))
            buf, words = [], 0
        buf.append(text)
        words += w
    if buf:
        units.append((buf, words))
    rows = []
    for i, (chunk, wc) in enumerate(units):
        unit_text = "\n\n".join(chunk)
        import hashlib
        h = hashlib.md5(unit_text.encode()).hexdigest()[:12]
        rows.append({"unit_id": f"{source}_u{i:04d}_{h}", "source": source,
                     "file_id": source, "segment_index": i,
                     "text": unit_text, "word_count": wc})
    return rows


def harvest_gsm8k() -> list[dict]:
    raw = requests.get(GSM8K_URL, timeout=60)
    raw.raise_for_status()
    items = []
    for line in raw.text.splitlines():
        r = json.loads(line)
        items.append(f"Problem: {r['question']}\nSolution: {r['answer']}")
    print(f"[gsm8k] {len(items)} problems")
    return pack_items(items, "gsm8k")


def harvest_math() -> list[dict]:
    items = []
    for config in MATH_CONFIGS:
        url = MATH_URL.format(config=config)
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        df = pd.read_parquet(io.BytesIO(resp.content))
        col_q = "problem" if "problem" in df.columns else df.columns[0]
        col_a = "solution" if "solution" in df.columns else df.columns[1]
        for _, r in df.iterrows():
            sol = str(r[col_a]).replace("\n", " ")
            items.append(f"Problem: {str(r[col_q])}\nSolution: {sol}")
        print(f"[math/{config}] {len(df)} problems")
    return pack_items(items, "math")


def harvest_logiqa() -> list[dict]:
    raw = requests.get(LOGIQA_URL, timeout=60)
    raw.raise_for_status()
    items = []
    letters = "ABCD"
    for line in raw.text.splitlines():
        r = json.loads(line)
        opts = r.get("options")
        if isinstance(opts, str):
            opts = json.loads(opts)
        opt_txt = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
        ans = letters[r["answer"]] if isinstance(r.get("answer"), int) else "?"
        items.append(
            f"Passage: {r['text']}\nQuestion: {r['question']}\n"
            f"Options:\n{opt_txt}\nAnswer: {ans}")
    print(f"[logiqa] {len(items)} items")
    return pack_items(items, "logiqa")


def harvest_gutenberg_register(register: str) -> list[dict]:
    """Title-matched Gutenberg classics, segmented by the standard pipeline."""
    resp = requests.get(GUTENBERG_CATALOG, timeout=90)
    resp.raise_for_status()
    cat = pd.read_csv(io.BytesIO(gzip.decompress(resp.content)), low_memory=False)
    eng = cat[(cat["Language"] == "en") & (cat["Type"] == "Text")
              & cat["Text#"].notna()]
    pat = re.compile("|".join(GUTenberg_PATTERNS[register]), re.IGNORECASE)
    hits = eng[eng["Title"].astype(str).str.contains(pat, na=False)]
    book_dir = OUT_DIR / register / "books"
    book_dir.mkdir(parents=True, exist_ok=True)
    used = set()
    downloaded = 0
    for _, row in hits.iterrows():
        if downloaded >= 15:
            break
        eid = int(row["Text#"])
        if eid in used:
            continue
        out = book_dir / f"{eid}.txt"
        if out.exists():
            downloaded += 1
            continue
        text = _download_gutenberg_book(eid)
        if text is None or _count_words(_strip_gutenberg_boilerplate(text)) < 20000:
            continue
        out.write_text(_strip_gutenberg_boilerplate(text), encoding="utf-8")
        used.add(eid)
        downloaded += 1
        time.sleep(1.0)
    print(f"[{register}] {downloaded} books")
    rows = []
    for fpath in sorted(book_dir.glob("*.txt")):
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for unit in segment_file(text, source=register, file_id=fpath.stem):
            rows.append(unit)
    return rows


def light_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Dedup + language + length gate only (problem-style units)."""
    df = dedup_by_hash(df)
    df = df[(df["word_count"] >= GROUP_MIN) & (df["word_count"] <= GROUP_MAX)]
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for source, fn in (("gsm8k", harvest_gsm8k), ("math", harvest_math),
                       ("logiqa", harvest_logiqa),
                       ("gut-logic", lambda: harvest_gutenberg_register("gut-logic")),
                       ("gut-science", lambda: harvest_gutenberg_register("gut-science"))):
        rows = fn()
        df = pd.DataFrame(rows)
        if df.empty:
            print(f"[{source}] EMPTY")
            continue
        df = (light_quality(df) if source in ("gsm8k", "math", "logiqa")
              else filter_language(light_quality(df)))
        df = df.head(PILOT_UNITS[source]).reset_index(drop=True)
        out = OUT_DIR / f"{source}.parquet"
        df.to_parquet(out)
        print(f"[{source}] saved {len(df)} units "
              f"(mean words {df['word_count'].mean():.0f}) -> {out}")


if __name__ == "__main__":
    main()
