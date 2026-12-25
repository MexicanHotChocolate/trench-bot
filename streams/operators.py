"""Who launches coins that run? Learned from every launch the bot hears.

Whoever pumps coins for a living launches one after the other and puts the same amount in each time, to the cent. On the morning of
2026-12-23 somebody bought exactly 19.98 SOL of their own coin in 13 launches, and 7 of those coins went up more than fourfold within half a
minute. Others, who always used 9.00 or 14.81 SOL, lost every time. So the amount works like a fingerprint.

For each launch whose creator puts in ``MIN_SOL`` or more this notes what a ride would have made (in after the first blocks, out ``RIDE_S``
later, fees paid), whether a bot took it or not. The launch-ride bots can then follow only the fingerprints that have been paying
(strategies/launch_ride.py). `python -m tools.ride_report` shows the list.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from solders.pubkey import Pubkey

MIN_SOL = 3.0
IN_BLOCKS = 6  # a fast order is in about 1.3 s after the launch
IN_LATEST_S = 3.0  # nobody traded any more: then this long after we heard of it
RIDE_S = 30.0
FEES = 0.9875**2  # 1.25% each way
GRADUATED = 0.92  # what the exchange pays right after a graduation, against the last price on the curve
KEEP = 10  # only an operator's newest rides count: what worked last week says little
MEMORY_S = 7 * 86_400.0


@dataclass(slots=True)
class _Ride:
    sol: float
    in_after: int  # the block a buy would be in
    heard: float
    price: float
    paid: float = 0.0  # the price the ride started at, 0 while it has not
    out_at: float = 0.0


class Operators:
    def __init__(self) -> None:
        self.open: dict[Pubkey, _Ride] = {}
        self._rides: dict[float, deque[tuple[float, float]]] = {}  # amount -> (when, result in %), newest last

    def launched(self, mint: Pubkey, sol: float, slot: int, price: float, now: float) -> None:
        if sol >= MIN_SOL and price > 0 and mint not in self.open:
            self.open[mint] = _Ride(round(sol, 2), slot + IN_BLOCKS, now, price)

    def traded(self, mint: Pubkey, slot: int, price: float, now: float, *, complete: bool = False) -> float | None:
        """One trade of a coin that is being timed. Returns the ride's result when this trade ends it."""
        ride = self.open.get(mint)
        if ride is None:
            return None
        if not ride.paid and slot > ride.in_after:
            ride.paid, ride.out_at = ride.price, now + RIDE_S
        if ride.paid and now >= ride.out_at:
            return self._finish(mint, ride.price, now)
        ride.price = price
        if complete:  # somebody bought the whole curve: after we are in that is the best ride there is, before it there is none
            if ride.paid:
                return self._finish(mint, price * GRADUATED, now)
            del self.open[mint]
        return None

    def due(self, now: float) -> list[tuple[Pubkey, float, float]]:
        """The rides whose time is up although nobody trades any more: (coin, creator's amount, result in %)."""
        done = []
        for mint, ride in list(self.open.items()):
            if not ride.paid and now - ride.heard > IN_LATEST_S:
                ride.paid, ride.out_at = ride.price, now + RIDE_S
            if ride.paid and now >= ride.out_at + 1.0:
                done.append((mint, ride.sol, self._finish(mint, ride.price, now)))
        return done

    def _finish(self, mint: Pubkey, price: float, now: float) -> float:
        ride = self.open.pop(mint)
        pct = round(100.0 * (price / ride.paid * FEES - 1.0), 1)
        self.add(ride.sol, pct, now)
        return pct

    def add(self, sol: float, pct: float, ts: float) -> None:
        self._rides.setdefault(round(sol, 2), deque(maxlen=KEEP)).append((ts, pct))

    def record(self, sol: float, now: float) -> dict[str, Any] | None:
        """How this creator's amount did lately: rides, their average and how many made money. None for one never seen."""
        rides = [pct for ts, pct in self._rides.get(round(sol, 2), ()) if now - ts < MEMORY_S]
        return {"rides": len(rides), "mean": round(sum(rides) / len(rides), 1), "won": sum(p > 0 for p in rides)} if rides else None

    def restore(self, stored: Iterable[tuple[float, float, float]]) -> int:
        """(amount, result, when) of every ride on record, oldest first."""
        n = 0
        for sol, pct, ts in stored:
            self.add(float(sol), float(pct), float(ts))
            n += 1
        return n
