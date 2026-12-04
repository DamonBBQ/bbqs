"""Logging setup with rotation.

The reference project wrote plain logs and had two duplicated logger helpers.
One configuration entry point is enough; file logs rotate so long demo runs do
not grow without bound.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    *,
    console: bool = True,
) -> logging.Logger:
    root = logging.getLogger()
    if getattr(root, "_obs_locker_configured", False):
        return root
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if console:
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(formatter)
        root.addHandler(stream)
    if log_file:
        path = Path(log_file)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                path, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except OSError as exc:
            root.warning("cannot open log file %s: %s", path, exc)
    root._obs_locker_configured = True  # type: ignore[attr-defined]
    return root
