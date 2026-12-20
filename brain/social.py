"""Coin mentions collected from social feeds, shared through plain JSON-lines files in data/social/.

Writers: the DEX Screener promotions feed and the optional Telegram listener. Each line is one post: {"ts", "source", "author", "text"}. Mints are always extracted
here, never trusted from the page. The brain tails every file and keeps two hours of mentions per mint.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solders.pubkey import Pubkey

from config import DATA_DIR

SOCIAL_DIR = DATA_DIR / "social"
MINT_RE = re.compile(r"(?<![0-9A-Za-z])[1-9A-HJ-NP-Za-km-z]{32,44}(?![1-9A-HJ-NP-Za-km-z])")  # not glued to 0x... hex
KEEP_S = 2 * 3600
MAX_FILE_BYTES = 20_000_000


def extract_mints(text: str) -> list[str]:
    found = []
    for candidate in MINT_RE.findall(text or ""):
        try:
            Pubkey.from_string(candidate)
        except ValueError:
            continue
        if candidate not in found:
            found.append(candidate)
    return found[:5]


def append_posts(name: str, posts: list[dict[str, Any]]) -> int:
    """Append validated posts to data/social/<name>.jsonl (rotates at 20 MB). Returns how many were kept."""
    SOCIAL_DIR.mkdir(parents=True, exist_ok=True)
    path = SOCIAL_DIR / f"{name}.jsonl"
    if path.exists() and path.stat().st_size > MAX_FILE_BYTES:
        path.replace(path.with_suffix(".old"))
    kept = 0
    with path.open("a", encoding="utf-8") as handle:
        for post in posts[:100]:
            text = str(post.get("text") or "")[:600]
            if not extract_mints(text):
                continue
            handle.write(json.dumps({"ts": float(post.get("ts") or time.time()), "source": str(post.get("source") or name)[:40],
                                     "author": str(post.get("author") or "")[:60], "text": text}) + "\n")
            kept += 1
    return kept


@dataclass(slots=True)
class Mention:
    ts: float
    source: str
    author: str
    text: str


def source_key(site: str, author: str, text: str) -> str:
    from trainer.social_leads import source_key as _key

    return _key(site, author, text)


class MentionStore:
    def __init__(self, folder: Path = SOCIAL_DIR) -> None:
        self.folder = folder
        self._offsets: dict[Path, int] = {}
        self.by_mint: dict[str, deque[Mention]] = defaultdict(lambda: deque(maxlen=200))
        self.total = 0

    def poll(self) -> int:
        """Read whatever was appended to any feed file since the last poll."""
        if not self.folder.exists():
            return 0
        added = 0
        for path in self.folder.glob("*.jsonl"):
            size = path.stat().st_size
            offset = self._offsets.get(path)
            if offset is None:
                offset = max(0, size - 2_000_000)  # first look: only the recent tail
            if size < offset:
                offset = 0  # rotated
            if size == offset:
                self._offsets[path] = offset
                continue
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(offset)
                for line in handle:
                    try:
                        post = json.loads(line)
                    except ValueError:
                        continue
                    added += self.add(float(post.get("ts") or 0), str(post.get("source") or path.stem), str(post.get("author") or ""), str(post.get("text") or ""))
                self._offsets[path] = handle.tell()
        return added

    def add(self, ts: float, source: str, author: str, text: str) -> int:
        if time.time() - ts > KEEP_S:
            return 0
        mints = extract_mints(text)
        for mint in mints:
            bucket = self.by_mint[mint]
            if any(m.text == text and m.source == source for m in list(bucket)[-20:]):
                continue
            bucket.append(Mention(ts, source, author, text[:600]))
            self.total += 1
        return len(mints)

    def stats(self, mint: str, window_s: float = 1800.0) -> dict[str, Any]:
        now = time.time()
        recent = [m for m in self.by_mint.get(mint, ()) if now - m.ts <= window_s]
        return {
            "mentions": len(recent),
            "sources": len({m.source for m in recent}),
            "authors": len({m.author for m in recent if m.author}),
            "first_ts": min((m.ts for m in recent), default=None),
            "source_keys": sorted({source_key(m.source, m.author, m.text) for m in recent}),
            "texts": [m.text for m in sorted(recent, key=lambda m: m.ts, reverse=True)[:12]],
        }

    def prune(self) -> None:
        cutoff = time.time() - KEEP_S
        for mint in list(self.by_mint):
            bucket = self.by_mint[mint]
            while bucket and bucket[0].ts < cutoff:
                bucket.popleft()
            if not bucket:
                del self.by_mint[mint]
