"""Tiny atomic JSON status files (data/status/<name>.json) that the desktop app reads.

Each process writes its own file every few seconds; readers never block writers, and a crashed
writer simply leaves a stale ``ts`` that the app shows as such.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from config import DATA_DIR

STATUS_DIR = DATA_DIR / "status"
PAUSE_FLAG = DATA_DIR / "paused.flag"
STOP_FLAG = DATA_DIR / "stop.flag"
RUNTIME_FILE = DATA_DIR / "runtime.json"


def write_status(name: str, payload: dict[str, Any]) -> bool:
    """Best effort, never raises: a status file is a window into the bot, never a reason for it to crash.

    On Windows ``os.replace`` fails with access denied while a reader (the desktop app) has the
    target open, so retry briefly and otherwise skip this write; the next one lands a few seconds later.
    """
    try:
        STATUS_DIR.mkdir(parents=True, exist_ok=True)
        path = STATUS_DIR / f"{name}.json"
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({**payload, "ts": time.time()}, default=str), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        return False
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.02 * (attempt + 1))
        except OSError:
            break
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


def read_status(name: str) -> dict[str, Any] | None:
    path = STATUS_DIR / f"{name}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
