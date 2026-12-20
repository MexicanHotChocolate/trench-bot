"""Per-process logging: rotating file per role under logs/, optional console output."""

from __future__ import annotations

import logging
import logging.handlers
import sys

from config import LOG_DIR

_FORMAT = "%(asctime)s %(processName)s %(name)s %(levelname)s %(message)s"


def setup_logging(role: str, level: str = "INFO", *, console: bool = False) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    file_handler = logging.handlers.RotatingFileHandler(LOG_DIR / f"{role}.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(file_handler)
    if console and sys.stdout is not None:  # pythonw (background run) has no console at all
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s", "%H:%M:%S"))
        root.addHandler(stream)
    for noisy in ("httpx", "httpcore", "websockets", "hpack", "aiosqlite", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
