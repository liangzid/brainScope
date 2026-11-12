#!/usr/bin/env python3
"""Wikipedia expository register harvest for Final Fantasy (2026-11-12).

One parquet shard of wikimedia/wikipedia 20231101.en (CC-BY-SA),
science/technical articles selected by title keywords, article bodies
stripped of wiki markup, segmented into 500-2,000-word units with the
light quality pipeline (expository text would misfire the narrative
integrity stage).

Serves knowledge_worldmodel (factual_density, technical_domain_density,
historical_specificity) and the reasoning register's expository pole at
full corpus scale per 团长-approved composition.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

from brainscope.benchmark.segment import _apply_length_filter
from brainscope.benchmark.quality import dedup_by_hash

OUT_DIR = Path.home() / "data_brainScope" / "benchmark_reasoning"
SHARD_URL = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
             "refs%2Fconvert%2Fparquet/20231101.en/train/0000.parquet")
TARGET_UNITS = 300
TITLE_KEYWORDS = re.compile(
    r"physics|chemistr|biology|geolog|astronom|mathematic|statistic|"
    r"medicine|anatomy|engineering|computer|algorithm|neuroscien|"
    r"psycholog|economic|geograph|ecolog|genetic|thermodynamic|optics|"
    r"evolution", re.IGNORECASE)


def strip_wikitext(text: str) -> str:
    """Remove the wiki markup that survives the dump's plain extraction."""
    text = re.sub(r"<[^>]+>", " ", text)                     # html remnants
    text = re.sub(r"\[\s*(File|Image):[^\]]*\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[[^]|]*\|", "[[ ", text)               # piped links
    text = text.replace("[[", " ").replace("]]", " ")
    text = re.sub(r"\{\{[^}]*\}\}", " ", text)                # templates
    text = re.sub(r"={2,}.*?={2,}", "\n\n", text)             # headings
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def segment_article(text: str, title: str) -> list[str]:
    """Split an article into paragraph-grouped chunks within the gate."""
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.split()) > 20]
    chunks, buf, words = [], [], 0
    for p in paragraphs:
        w = len(p.split())
        if buf and words + w > 1400:
            chunks.append("\n\n".join(buf))
            buf, words = [], 0
        buf.append(p)
        words += w
    if buf:
        chunks.append("\n\n".join(buf))
    return _apply_length_filter(chunks)


def main() -> None:
    print("downloading shard 0000.parquet ...")
    resp = requests.get(SHARD_URL, timeout=600)
    resp.raise_for_status()
    shard = pd.read_parquet(io.BytesIO(resp.content),
                            columns=["title", "text"])
    print(f"shard articles: {len(shard)}")
    science = shard[shard["title"].astype(str).str.contains(TITLE_KEYWORDS, na=False)]
    print(f"science-titled articles: {len(science)}")

    rows = []
    for _, r in science.iterrows():
        if len(rows) >= TARGET_UNITS * 3:      # over-collect before quality
            break
        clean = strip_wikitext(str(r["text"]))
        for i, chunk in enumerate(segment_article(clean, str(r["title"]))):
            import hashlib
            h = hashlib.md5(chunk.encode()).hexdigest()[:12]
            rows.append({"unit_id": f"wiki_{r['title'][:30]}_{i}_{h}",
                         "source": "wiki", "file_id": str(r["title"])[:40],
                         "segment_index": i, "text": chunk,
                         "word_count": len(chunk.split())})
    df = pd.DataFrame(rows)
    df = dedup_by_hash(df)
    df = df[(df["word_count"] >= 500) & (df["word_count"] <= 2000)]
    df = df.head(TARGET_UNITS).reset_index(drop=True)
    out = OUT_DIR / "wiki.parquet"
    df.to_parquet(out)
    print(f"[wiki] saved {len(df)} units (mean words "
          f"{df['word_count'].mean():.0f}) -> {out}")


if __name__ == "__main__":
    main()
