"""Parallel ranged downloader for single large Hugging Face weight files.

Some HF CDN connections throttle long-lived single connections. This tool
downloads one safetensors file with ``--workers`` concurrent Range requests
into a local directory, which is much faster when the bottleneck is per-connection.

Usage:
    uv run python scripts/download_parallel.py \
        --repo google/gemma-4-26B-A4B-it \
        --file model-00001-of-00002.safetensors \
        --out /home/zi/data_brainScope/models/Gemma-4-26B-A4B-it \
        --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path

import requests
from tqdm import tqdm


def _file_fully_written(path: Path, total: int) -> bool:
    """True only if the file is non-sparse and its size matches ``total``."""
    if not path.exists() or path.stat().st_size != total:
        return False
    stat = os.stat(path)
    # st_blocks is always counted in 512-byte units regardless of st_blksize.
    allocated = stat.st_blocks * 512
    return allocated >= int(total * 0.99)


def _resolve_url(repo: str, filename: str, endpoint: str) -> str:
    return f"{endpoint}/{repo}/resolve/main/{filename}"


def _content_length(url: str) -> int:
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    length = int(head.headers["Content-Length"])
    if length <= 0:
        raise ValueError(f"Bad Content-Length: {length}")
    return length


def _download_segment(url: str, out_path: Path, start: int, end: int) -> tuple[int, int]:
    """Download ``[start, end]`` inclusive and return (start, bytes_written)."""
    headers = {"Range": f"bytes={start}-{end}"}
    expected = end - start + 1
    for attempt in range(4):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(10, 60)) as resp:
                resp.raise_for_status()
                written = 0
                with open(out_path, "r+b") as fh:
                    fh.seek(start)
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        written += len(chunk)
            if written != expected:
                raise RuntimeError(f"segment {start}-{end}: wrote {written}/{expected} bytes")
            return start, written
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1} for {start}-{end}: {exc}", flush=True)
    raise RuntimeError("unreachable")


def download_file(repo: str, filename: str, out_dir: Path, workers: int = 8, endpoint: str = "https://huggingface.co") -> None:
    """Download one file with parallel Range requests into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    url = _resolve_url(repo, filename, endpoint)
    total = _content_length(url)
    print(f"{filename}: {total / 1e9:.1f} GB, {workers} workers")

    if _file_fully_written(out_path, total):
        print(f"{filename}: already complete, skipping")
        return
    if out_path.exists():
        out_path.unlink()
    with open(out_path, "wb") as fh:
        fh.truncate(total)

    step = total // workers
    segments = [(i * step, (i + 1) * step - 1 if i < workers - 1 else total - 1) for i in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_segment, url, out_path, s, e) for s, e in segments]
        progress = tqdm(total=total, unit="B", unit_scale=True, desc=filename)
        for future in as_completed(futures):
            _, written = future.result()
            progress.update(written)
        progress.close()

    if not _file_fully_written(out_path, total):
        raise RuntimeError(f"{filename}: incomplete file on disk")
    print(f"{filename}: done, {total / 1e9:.1f} GB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel ranged downloader for one HF weight file.")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    download_file(args.repo, args.file, args.out, args.workers, args.endpoint)


if __name__ == "__main__":
    main()
