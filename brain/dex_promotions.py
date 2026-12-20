"""DexScreener promotions as social leads: the newest paid boosts and token profiles for pump.fun coins.

Projects pay DexScreener to boost a coin or publish a profile, often while it is still on its bonding curve, which makes
these feeds an early signal that someone is pushing the coin. Like every social source, a promotion is a lead, never a
buy: each one is written to data/social/dexscreener.jsonl in the same format as the Telegram posts, so the
brain watches the coin closely and the trainer labels what it did next and scores the source ("dexscreener:@boost",
"dexscreener:@profile") on its track record. Public endpoints, no key, two requests a minute (the limit is 60).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx

from brain.social import SOCIAL_DIR, append_posts

logger = logging.getLogger("trench.brain.dex")

FEEDS = {"boost": "https://api.dexscreener.com/token-boosts/latest/v1", "profile": "https://api.dexscreener.com/token-profiles/latest/v1"}
SEEN_PATH = SOCIAL_DIR / "dexscreener_seen.json"
POLL_S = 60.0


def to_posts(kind: str, items: Any, seen: set[str], now: float) -> list[dict[str, Any]]:
    """New Solana pump.fun promotions as posts (``seen`` is updated)."""
    posts = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("chainId") != "solana":
            continue
        mint = str(item.get("tokenAddress") or "")
        if not mint.endswith("pump") or f"{kind}:{mint}" in seen:
            continue
        seen.add(f"{kind}:{mint}")
        amount = f" ({item.get('totalAmount') or item.get('amount')} boosts)" if kind == "boost" else ""
        description = " ".join(str(item.get("description") or "").split())[:200]
        posts.append({"ts": now, "source": "dexscreener", "author": kind, "text": f"DexScreener {kind}{amount}: {description} CA: {mint}"})
    return posts


def _load_seen() -> set[str]:
    try:
        return set(json.loads(SEEN_PATH.read_text(encoding="utf-8"))[-4000:])
    except (OSError, ValueError, TypeError):
        return set()


def _save_seen(seen: set[str]) -> None:
    try:
        SEEN_PATH.write_text(json.dumps(sorted(seen)[-4000:]), encoding="utf-8")
    except OSError:
        pass


async def run(client: httpx.AsyncClient) -> None:
    seen = _load_seen()
    await asyncio.sleep(20)
    while True:
        added = 0
        for kind, url in FEEDS.items():
            try:
                r = await client.get(url, headers={"Accept": "application/json", "User-Agent": "trench-bot/1.0"}, timeout=10.0)
                if r.status_code == 200:
                    posts = to_posts(kind, r.json(), seen, time.time())
                    if posts:
                        added += append_posts("dexscreener", posts)
                elif r.status_code == 429:
                    await asyncio.sleep(60)
            except (httpx.HTTPError, ValueError) as exc:
                logger.debug("DexScreener %s feed failed: %s", kind, exc)
        if added:
            _save_seen(seen)
            logger.info("DexScreener promotions: %d new pump.fun coins as leads", added)
        await asyncio.sleep(POLL_S)
