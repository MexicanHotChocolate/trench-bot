"""Adaptive ``getMultipleAccounts`` poller for the WARM tier (100 bonding curves per credit).

The interval stretches automatically so the 'poll' credit quota lasts the whole UTC day:
``interval = max(base, calls_per_cycle / (remaining_credits / seconds_left_today))``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable

from solders.pubkey import Pubkey

from chain.pump_state import BondingCurveAccount
from rpc.budget import BudgetExceeded
from rpc.helius_client import RpcError, SolanaRpc
from net.retry import RetriesExhausted

logger = logging.getLogger("trench.poller")

PolledHandler = Callable[[Pubkey, int, BondingCurveAccount, bytes, int], Awaitable[None]]
MissingHandler = Callable[[Pubkey], Awaitable[None]]


def seconds_left_in_utc_day(now: float | None = None) -> float:
    now = time.time() if now is None else now
    return max(60.0, 86_400 - (now % 86_400))


class CurvePoller:
    def __init__(
        self,
        rpc: SolanaRpc,
        *,
        on_curve: PolledHandler,
        on_missing: MissingHandler,
        base_interval_s: float = 8.0,
        max_interval_s: float = 120.0,
    ) -> None:
        self._rpc = rpc
        self._on_curve = on_curve
        self._on_missing = on_missing
        self.base_interval_s = base_interval_s
        self.max_interval_s = max_interval_s
        self._targets: dict[Pubkey, Pubkey] = {}  # mint -> curve
        self.current_interval_s = base_interval_s
        self.cycles = 0

    def set_targets(self, targets: dict[Pubkey, Pubkey]) -> None:
        self._targets = dict(targets)

    def _interval(self) -> float:
        if not self._targets:
            return self.base_interval_s
        calls = math.ceil(len(self._targets) / 100)
        remaining = self._rpc.budget.remaining("poll")
        if remaining <= calls:
            return self.max_interval_s
        affordable_rate = remaining / seconds_left_in_utc_day()  # calls per second we can sustain
        return min(self.max_interval_s, max(self.base_interval_s, calls / affordable_rate))

    async def run(self) -> None:
        while True:
            started = time.monotonic()
            targets = dict(self._targets)
            if targets:
                try:
                    mints = list(targets)
                    slot, accounts = await self._rpc.get_multiple_accounts([targets[m] for m in mints], subsystem="poll")
                    for mint, account in zip(mints, accounts, strict=True):
                        if account is None:
                            await self._on_missing(mint)
                            continue
                        decoded = BondingCurveAccount.decode(targets[mint], account.data)
                        await self._on_curve(mint, slot, decoded, account.data, account.lamports)
                    self.cycles += 1
                except BudgetExceeded as exc:
                    logger.warning("Curve poller paused: %s", exc)
                except (RpcError, RetriesExhausted) as exc:
                    logger.warning("Curve poll failed: %s", exc)
                except Exception:
                    logger.exception("Curve poller cycle crashed")
            self.current_interval_s = self._interval()
            await asyncio.sleep(max(0.5, self.current_interval_s - (time.monotonic() - started)))
