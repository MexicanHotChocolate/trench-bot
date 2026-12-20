"""Creators the librarian flags as worst devs (trainer/librarian.py, rebuilt hourly into data/arena/knowledge.json): their earlier coins kept
dumping or rugging. The Final Stretch strategy skips their new coins when the "Skip worst devs" switch is on (ipc/quick_settings.py).

Read through a small cache (the file is re-read at most once a minute, and only when it changed), so entry checks stay cheap.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from config import DATA_DIR

KNOWLEDGE_PATH = DATA_DIR / "arena" / "knowledge.json"
_cache: dict[str, object] = {"checked": 0.0, "mtime": None, "devs": frozenset()}


def worst_devs(path: Path | None = None, max_age_s: float = 60.0) -> frozenset[str]:
    """The creator addresses on the current worst-devs list (empty when the librarian has not written one yet)."""
    path = path or KNOWLEDGE_PATH
    now = time.time()
    if now - float(_cache["checked"]) < max_age_s and _cache.get("path") == str(path):
        return _cache["devs"]  # type: ignore[return-value]
    _cache["checked"], _cache["path"] = now, str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        _cache["devs"], _cache["mtime"] = frozenset(), None
        return frozenset()
    if mtime != _cache["mtime"]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            devs = frozenset(str(d.get("creator")) for d in (data.get("worst_devs") or []) if d.get("creator"))
        except (OSError, ValueError, AttributeError):
            devs = frozenset()
        _cache["devs"], _cache["mtime"] = devs, mtime
    return _cache["devs"]  # type: ignore[return-value]


def is_worst_dev(creator: str | None) -> bool:
    return bool(creator) and str(creator) in worst_devs()
