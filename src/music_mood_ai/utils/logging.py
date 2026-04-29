from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger


def configure_logging(level: str = "INFO", log_dir: str | Path | None = None) -> None:
    """Configure loguru: stderr + optional rotating file. Refuses to log raw frames/audio."""
    logger.remove()
    logger.add(sys.stderr, level=level, enqueue=True, backtrace=True, diagnose=False)
    if log_dir is not None:
        log_path = Path(log_dir).expanduser()
        log_path.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path / "app.log",
            level=level,
            rotation="10 MB",
            retention=5,
            enqueue=True,
        )


def assert_no_raw_media(value: Any) -> None:
    """Privacy guardrail. Call inside any helper that builds log payloads.

    Refuses to allow numpy arrays of suspicious shapes (image / audio buffers).
    """
    if isinstance(value, np.ndarray):
        if value.ndim == 3 and value.shape[2] in (3, 4):
            raise ValueError("Refusing to log a raw video frame")
        if value.ndim == 1 and value.size > 1000:
            raise ValueError("Refusing to log a raw audio buffer")


__all__ = ["assert_no_raw_media", "configure_logging", "logger"]
