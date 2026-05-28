"""Text source downloaders for the BrainScope narrative benchmark.

Three sources: Project Gutenberg (classic literature), Reddit (modern short
fiction from r/WritingPrompts and r/nosleep), and Fanfiction (AO3).

Each downloader yields (source_label, metadata, raw_text) tuples.
Subsequent pipeline stages handle segmentation and quality filtering.
"""

from __future__ import annotations

import hashlib
import io
import re
import time
import zipfile
from pathlib import Path
from typing import Iterator

import requests
from tqdm import tqdm

# ── Gutenberg ──────────────────────────────────────────────────────────────

GUTENBERG_MIRROR = "https://www.gutenberg.org/cache/epub"
GUTENBERG_CATALOG = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz"

# Common boilerplate markers to strip from Gutenberg texts.
_START_MARKERS = [
    r"^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG",
    r"^\*\*\*START OF (?:THE|THIS) PROJECT GUTENBERG",
]
_END_MARKERS = [
    r"^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG",
    r"^\*\*\*END OF (?:THE|THIS) PROJECT GUTENBERG",
]

# Minimum word count for a book to be worth downloading.
_MIN_BOOK_WORDS = 3000


def _strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg header and footer boilerplate."""
    lines = text.split("\n")
    start_idx = 0
    end_idx = len(lines)

    for i, line in enumerate(lines):
        for marker in _START_MARKERS:
            if re.search(marker, line, re.IGNORECASE):
                start_idx = i + 1
                break
        if start_idx > 0:
            break

    for i in range(len(lines) - 1, -1, -1):
        for marker in _END_MARKERS:
            if re.search(marker, lines[i], re.IGNORECASE):
                end_idx = i
                break
        if end_idx < len(lines):
            break

    cleaned = "\n".join(lines[start_idx:end_idx]).strip()
    return cleaned


def _count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def _download_gutenberg_book(ebook_id: int, mirror: str = GUTENBERG_MIRROR) -> str | None:
    """Download a single Gutenberg book by ID as plain text."""
    for suffix in [f"/{ebook_id}/pg{ebook_id}.txt", f"/{ebook_id}/{ebook_id}.txt"]:
        url = f"{mirror}{suffix}"
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and len(resp.text) > 10000:
                return resp.text
        except Exception:
            continue
    return None


def download_gutenberg(
    output_dir: str | Path,
    book_limit: int = 500,
    min_words: int = _MIN_BOOK_WORDS,
) -> Path:
    """Download Project Gutenberg books as raw text files.

    Fetches the Gutenberg catalog, selects English-language books, and
    downloads up to `book_limit` books with at least `min_words` words.
    Books are saved to `output_dir/gutenberg/` as {ebook_id}.txt.
    """
    out = Path(output_dir) / "gutenberg"
    out.mkdir(parents=True, exist_ok=True)

    # Fetch catalog with retries
    print("Fetching Gutenberg catalog...")
    catalog_raw = None
    for attempt in range(3):
        try:
            resp = requests.get(GUTENBERG_CATALOG, timeout=60)
            if resp.status_code == 200:
                catalog_raw = resp.content
                break
        except Exception:
            pass
        time.sleep(5)

    if catalog_raw is None:
        raise RuntimeError("Failed to download Gutenberg catalog after 3 attempts.")

    import pandas as pd
    import gzip

    catalog = pd.read_csv(
        io.BytesIO(gzip.decompress(catalog_raw)),
        low_memory=False,
    )

    # Filter: English, text, reasonable length
    english = catalog[
        (catalog["Language"] == "en")
        & (catalog["Type"] == "Text")
        & (catalog["Text#"].notna())
    ].copy()
    english["Text#"] = pd.to_numeric(english["Text#"], errors="coerce")
    english = english.dropna(subset=["Text#"])
    english["Text#"] = english["Text#"].astype(int)

    ebook_ids = sorted(english["Text#"].unique())
    print(f"  {len(ebook_ids)} English text ebooks in catalog")

    downloaded = 0
    pbar = tqdm(total=book_limit, desc="gutenberg")
    for ebook_id in ebook_ids:
        if downloaded >= book_limit:
            break
        out_path = out / f"{ebook_id}.txt"
        if out_path.exists():
            downloaded += 1
            pbar.update(1)
            continue

        text = _download_gutenberg_book(ebook_id)
        if text is None:
            continue

        # Quick word count check before saving
        if _count_words(text) < min_words:
            continue

        cleaned = _strip_gutenberg_boilerplate(text)
        if _count_words(cleaned) < min_words:
            continue

        out_path.write_text(cleaned, encoding="utf-8")
        downloaded += 1
        pbar.update(1)

    pbar.close()
    print(f"Downloaded {downloaded} Gutenberg books to {out}")
    return out


# ── Reddit ──────────────────────────────────────────────────────────────────

def download_reddit(
    output_dir: str | Path,
    post_limit: int = 5000,
) -> Path:
    """Download Reddit posts via PullPush API (community Pushshift replacement).

    For r/nosleep: stories are in the post selftext.
    For r/WritingPrompts: stories are in top-level comments.
    """
    out = Path(output_dir) / "reddit"
    out.mkdir(parents=True, exist_ok=True)

    PULLPUSH_SUBMISSION = "https://api.pullpush.io/reddit/search/submission/"
    PULLPUSH_COMMENT = "https://api.pullpush.io/reddit/search/comment/"

    def _fetch_paginated(url: str, params: dict, max_results: int) -> list[dict]:
        """Fetch paginated results from PullPush API."""
        results = []
        before = int(time.time())
        while len(results) < max_results:
            params["before"] = before
            params["size"] = min(100, max_results - len(results))
            try:
                resp = requests.get(url, params=params, timeout=30)
                if resp.status_code != 200:
                    break
                data = resp.json().get("data", [])
                if not data:
                    break
                results.extend(data)
                before = data[-1].get("created_utc", before - 1)
                time.sleep(0.5)  # rate limit
            except Exception as e:
                print(f"    API error: {e}")
                break
        return results[:max_results]

    # ── nosleep: stories in selftext ──
    print("Fetching r/nosleep stories...")
    nosleep_out = out  # save directly to reddit/ not reddit/nosleep/

    submissions = _fetch_paginated(
        PULLPUSH_SUBMISSION,
        {"subreddit": "nosleep", "selftext:not": "[removed]", "score": ">5"},
        max_results=post_limit // 2,
    )

    nosleep_count = 0
    for post in submissions:
        text = post.get("selftext", "").strip()
        if not text or _count_words(text) < 300 or _count_words(text) > 3000:
            continue
        text_hash = hashlib.md5(text.encode()).hexdigest()[:12]
        out_path = nosleep_out / f"{text_hash}.txt"
        if out_path.exists():
            continue
        out_path.write_text(text, encoding="utf-8")
        nosleep_count += 1

    print(f"  nosleep: saved {nosleep_count} posts")
    print(f"  Total Reddit: {nosleep_count} units")
    return out


# ── Fanfiction (AO3) ────────────────────────────────────────────────────────

def download_fanfiction(
    output_dir: str | Path,
    work_limit: int = 1000,
) -> Path:
    """Download fanfiction works from AO3.

    Uses pre-curated AO3 datasets from HuggingFace or archives.
    Direct AO3 scraping is avoided due to rate limits and ToS.
    """
    out = Path(output_dir) / "fanfiction"
    out.mkdir(parents=True, exist_ok=True)

    print("Attempting to load AO3 fanfiction from HuggingFace datasets...")
    try:
        from datasets import load_dataset

        # Try multiple fanfiction datasets
        dataset_candidates = [
            ("Fu01978/ao3_chat", "train"),
            ("BleuHydr4nge4/bleu_rp_training", "train"),
        ]

        for ds_name, split in dataset_candidates:
            try:
                ds = load_dataset(ds_name, split=split, streaming=True)
                count = 0
                for item in tqdm(ds, desc=f"fanfiction", total=work_limit):
                    # Different datasets have different field names
                    text = (
                        item.get("answer")  # ao3_chat format
                        or item.get("text")
                        or item.get("body")
                        or item.get("content")
                        or ""
                    )
                    if not text or not isinstance(text, str):
                        continue
                    text = text.strip()
                    words = _count_words(text)
                    if words < 300:
                        continue

                    text_hash = hashlib.md5(text.encode()).hexdigest()[:12]
                    out_path = out / f"{text_hash}.txt"
                    if out_path.exists():
                        continue
                    out_path.write_text(text, encoding="utf-8")
                    count += 1
                    if count >= work_limit:
                        break

                print(f"  {ds_name}: saved {count} works")
                if count > 0:
                    return out

            except Exception as e:
                print(f"  {ds_name}: failed - {e}")
                continue

    except ImportError:
        print("  datasets library not available, skipping fanfiction download.")

    print("  No AO3 dataset available. Fanfiction source will be empty.")
    return out


# ── Master download ─────────────────────────────────────────────────────────

def download_all(
    output_dir: str | Path,
    gutenberg_books: int = 500,
    reddit_posts: int = 5000,
    fanfiction_works: int = 1000,
) -> dict[str, Path]:
    """Download all three text sources.

    Returns a dict mapping source name to output directory path.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    results["gutenberg"] = download_gutenberg(out, book_limit=gutenberg_books)
    results["reddit"] = download_reddit(out, post_limit=reddit_posts)
    results["fanfiction"] = download_fanfiction(out, work_limit=fanfiction_works)
    return results
