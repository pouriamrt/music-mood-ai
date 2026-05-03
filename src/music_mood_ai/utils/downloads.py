"""Idempotent streaming downloader for cached model weights.

Centralised so each model module doesn't reinvent the ``.partial`` sidecar
+ atomic-rename dance. The pattern matters: a Ctrl-C mid-download must not
leave a half-written file at the target path, because ONNX/cv2 loaders
will happily open a truncated file and then crash on first inference (or
worse, return garbage). Streaming to ``foo.onnx.partial`` and only
renaming on success guarantees the target is either absent or complete.
"""

from __future__ import annotations

from pathlib import Path

import httpx


def download_to_cache(
    url: str, cache_dir: str | Path, subdir: str, filename: str, *, timeout_s: float = 120.0
) -> Path:
    """Download ``url`` to ``cache_dir/subdir/filename`` if not already present."""
    target = Path(cache_dir).expanduser() / subdir / filename
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout_s) as r:
        r.raise_for_status()
        with partial.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=65536):
                f.write(chunk)
    partial.replace(target)
    return target
