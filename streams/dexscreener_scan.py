"""Free coarse scanner over DEX Screener's public REST API (no key, no scraping).

``GET https://api.dexscreener.com/tokens/v1/solana/{up to 30 mints}`` returns bonding-curve coins as
``dexId: "pumpfun"`` and migrated coins as ``"pumpswap"`` (verified live 2026-11-16), with market
cap, 5-minute transaction counts, volume, price change and declared socials. The scanner cycles
through every young token in the registry at ~4 requests/s (limit: 300/min) and reports compact
snapshots, which the universe manager uses to decide which tokens deserve paid RPC attention.
It also derives the SOL/USD price from pump pairs (priceUsd / priceNative).
"""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import orjson

from net.retry import RetriesExhausted, RetryPolicy, TokenBucket, request_with_retry

logger = logging.getLogger("trench.dexscreener")

BASE_URL = "https://api.dexscreener.com/tokens/v1/solana/"
BATCH = 30


@dataclass(frozen=True, slots=True)
class DexSnapshot:
    mint: str
    dex_id: str
    pair_address: str
    market_cap_usd: float
    price_usd: float
    price_native: float
    buys_m5: int
    sells_m5: int
    buys_h1: int
    sells_h1: int
    volume_m5_usd: float
    volume_h1_usd: float
    change_m5_pct: float
    change_h1_pct: float
    liquidity_usd: float
    pair_created_ms: int
    boosts_active: int
    socials: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # (type, url)
    websites: tuple[str, ...] = field(default_factory=tuple)
    symbol: str = ""
    name: str = ""

    def as_message(self) -> dict[str, Any]:
        return {
            "mint": self.mint,
            "dex": self.dex_id,
            "pair": self.pair_address,
            "mcap_usd": self.market_cap_usd,
            "price_usd": self.price_usd,
            "price_native": self.price_native,
            "b5": self.buys_m5,
            "s5": self.sells_m5,
            "b60": self.buys_h1,
            "s60": self.sells_h1,
            "v5": self.volume_m5_usd,
            "v60": self.volume_h1_usd,
            "c5": self.change_m5_pct,
            "c60": self.change_h1_pct,
            "liq": self.liquidity_usd,
            "boosts": self.boosts_active,
            "pair_created_ms": self.pair_created_ms,
            "socials": [list(s) for s in self.socials][:4],
            "web": list(self.websites)[:2],
        }


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def parse_pairs(pairs: Sequence[dict[str, Any]]) -> dict[str, DexSnapshot]:
    """Best pair per base mint (prefers pumpswap > pumpfun > anything, then liquidity)."""
    best: dict[str, tuple[tuple[int, float], DexSnapshot]] = {}
    for pair in pairs:
        base = (pair.get("baseToken") or {}).get("address")
        if not base:
            continue
        dex_id = str(pair.get("dexId", ""))
        txns = pair.get("txns") or {}
        info = pair.get("info") or {}
        snap = DexSnapshot(
            mint=base,
            dex_id=dex_id,
            pair_address=str(pair.get("pairAddress", "")),
            market_cap_usd=_num(pair.get("marketCap") or pair.get("fdv")),
            price_usd=_num(pair.get("priceUsd")),
            price_native=_num(pair.get("priceNative")),
            buys_m5=int(_num((txns.get("m5") or {}).get("buys"))),
            sells_m5=int(_num((txns.get("m5") or {}).get("sells"))),
            buys_h1=int(_num((txns.get("h1") or {}).get("buys"))),
            sells_h1=int(_num((txns.get("h1") or {}).get("sells"))),
            volume_m5_usd=_num((pair.get("volume") or {}).get("m5")),
            volume_h1_usd=_num((pair.get("volume") or {}).get("h1")),
            change_m5_pct=_num((pair.get("priceChange") or {}).get("m5")),
            change_h1_pct=_num((pair.get("priceChange") or {}).get("h1")),
            liquidity_usd=_num((pair.get("liquidity") or {}).get("usd")),
            pair_created_ms=int(_num(pair.get("pairCreatedAt"))),
            boosts_active=int(_num((pair.get("boosts") or {}).get("active"))),
            socials=tuple((str(s.get("type", "")), str(s.get("url", ""))) for s in info.get("socials") or [] if s.get("url")),
            websites=tuple(str(w.get("url", "")) for w in info.get("websites") or [] if w.get("url")),
            symbol=str((pair.get("baseToken") or {}).get("symbol") or "")[:16],
            name=str((pair.get("baseToken") or {}).get("name") or "")[:40],
        )
        rank = ({"pumpswap": 2, "pumpfun": 1}.get(dex_id, 0), snap.liquidity_usd)
        if base not in best or rank > best[base][0]:
            best[base] = (rank, snap)
    return {mint: snap for mint, (_, snap) in best.items()}


class DexScreenerScanner:
    def __init__(
        self,
        *,
        on_snapshot: Callable[[DexSnapshot], Awaitable[None]],
        requests_per_minute: float = 240.0,
        min_rescan_s: float = 12.0,
    ) -> None:
        self._on_snapshot = on_snapshot
        self._bucket = TokenBucket(requests_per_minute / 60.0, capacity=2)
        self._policy = RetryPolicy(attempts=3, base_delay_s=1.0, max_delay_s=10.0, max_retry_after_s=60.0)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0), headers={"Accept": "application/json"})
        self._priority: deque[str] = deque()
        self._targets: list[str] = []
        self._cursor = 0
        self._last_scan: dict[str, float] = {}
        self.min_rescan_s = min_rescan_s
        self._sol_usd_samples: deque[float] = deque(maxlen=200)
        self.requests = 0

    @property
    def sol_usd(self) -> float | None:
        if len(self._sol_usd_samples) < 3:
            return None
        return statistics.median(self._sol_usd_samples)

    def set_targets(self, mints: Sequence[str]) -> None:
        self._targets = list(mints)
        self._cursor = 0 if self._cursor >= len(self._targets) else self._cursor
        keep = set(self._targets)
        if len(self._last_scan) > 2 * len(keep) + 100:
            self._last_scan = {m: t for m, t in self._last_scan.items() if m in keep}

    def scan_soon(self, mints: Sequence[str]) -> None:
        """Put specific mints at the front (e.g. a mint mentioned by a tracker webhook)."""
        for mint in mints:
            if mint not in self._priority:
                self._priority.append(mint)

    def _next_batch(self) -> list[str]:
        """Up to 30 mints: priority first, then targets not scanned within ``min_rescan_s``."""
        now = time.monotonic()
        batch: list[str] = []
        while self._priority and len(batch) < BATCH:
            mint = self._priority.popleft()
            if mint not in batch:
                batch.append(mint)
        total = len(self._targets)
        checked = 0
        while total and len(batch) < BATCH and checked < total:
            if self._cursor >= total:
                self._cursor = 0
            mint = self._targets[self._cursor]
            self._cursor += 1
            checked += 1
            if mint in batch or now - self._last_scan.get(mint, -1e9) < self.min_rescan_s:
                continue
            batch.append(mint)
        for mint in batch:
            self._last_scan[mint] = now
        return batch

    async def run(self) -> None:
        while True:
            batch = self._next_batch()
            if not batch:
                await asyncio.sleep(1.0)
                continue
            try:
                response = await request_with_retry(self._client, "GET", BASE_URL + ",".join(batch), policy=self._policy, bucket=self._bucket)
                self.requests += 1
                if response.status_code != 200:
                    logger.debug("DEX Screener HTTP %d", response.status_code)
                    continue
                pairs = orjson.loads(response.content)
                if not isinstance(pairs, list):
                    continue
                for pair in pairs:
                    quote = (pair.get("quoteToken") or {}).get("symbol", "")
                    price_usd, price_native = _num(pair.get("priceUsd")), _num(pair.get("priceNative"))
                    if quote == "SOL" and price_native > 0 and price_usd > 0 and pair.get("dexId") in ("pumpfun", "pumpswap"):
                        self._sol_usd_samples.append(price_usd / price_native)
                for snapshot in parse_pairs(pairs).values():
                    await self._on_snapshot(snapshot)
            except RetriesExhausted as exc:
                logger.warning("DEX Screener unavailable: %s", exc)
                await asyncio.sleep(10.0)
            except Exception:
                logger.exception("DEX Screener scan failed")
                await asyncio.sleep(5.0)

    async def aclose(self) -> None:
        await self._client.aclose()
