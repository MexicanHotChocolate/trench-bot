"""Lazy recent-blockhash cache.

A blockhash stays valid for ~150 slots (60-90 s). Refreshing every 2 s around the clock would
cost ~43k credits/day - more than the whole free Helius budget - so the cache refreshes only
while trading is possible (open positions or fresh signals) and immediately after a
``BlockhashNotFound`` error. ``confirmed`` commitment avoids hashes from skipped forks.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from solders.hash import Hash

from net.retry import RetriesExhausted
from rpc.budget import BudgetExceeded
from rpc.helius_client import RpcError, SolanaRpc

logger = logging.getLogger("trench.blockhash")


class BlockhashCache:
    def __init__(self, rpc: SolanaRpc, *, max_age_s: float) -> None:
        self._rpc = rpc
        self.max_age_s = max_age_s
        self._hash: Hash | None = None
        self._fetched = 0.0
        self.slot = 0
        self._lock = asyncio.Lock()

    @property
    def age_s(self) -> float:
        return time.monotonic() - self._fetched if self._hash is not None else float("inf")

    def invalidate(self) -> None:
        self._hash = None

    async def refresh(self) -> Hash:
        async with self._lock:
            if self._hash is not None and self.age_s < 1.0:
                return self._hash  # another task just refreshed it
            blockhash, _last_valid, slot = await self._rpc.latest_blockhash(commitment="confirmed")
            self._hash, self._fetched, self.slot = blockhash, time.monotonic(), slot
            return blockhash

    async def get(self) -> Hash:
        if self._hash is None or self.age_s > self.max_age_s:
            return await self.refresh()
        return self._hash

    async def keep_warm(self, active: Callable[[], bool]) -> None:
        """Background loop: keep the hash fresh only while ``active()`` says trades may happen."""
        while True:
            if active() and self.age_s > self.max_age_s * 0.8:
                try:
                    await self.refresh()
                except (RpcError, RetriesExhausted, BudgetExceeded) as exc:
                    logger.warning("Blockhash refresh failed: %s", exc)
            await asyncio.sleep(1.0)
