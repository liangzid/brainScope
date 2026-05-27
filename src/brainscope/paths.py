from __future__ import annotations

from pathlib import Path


DEFAULT_WORK_DIR = Path("/data2/zi/brainScope")


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved
