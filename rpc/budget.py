"""Helius credit budget shared by every process.

Helius bills (Nov 2026): standard RPC calls 1 credit, ``getProgramAccounts`` 10, DAS 10,
WebSocket traffic 2 credits per 0.1 MB, Sender 0. The free plan has 1M credits/month, so the
default daily budget is 30k. Each subsystem gets a quota so that, e.g., a burst of history
lookups can never starve the simulations a live trade needs. Usage is recorded in the shared
counters, so the budget is global across processes, and it resets at the UTC day boundary.
"""

from __future__ import annotations

from collections.abc import Mapping

from ipc.shm_counters import SharedCounters, utc_day

SUBSYSTEMS: tuple[str, ...] = ("blockhash", "poll", "simulate", "history", "audit", "ws", "send", "misc")

DEFAULT_QUOTAS: Mapping[str, float] = {
    # Measured live: one hot-coin trade costs ~5.4 KB of logs (~0.11 credits), so WebSocket data
    # gets the largest share. Blockhash refreshes are lazy (only while trades are possible).
    "blockhash": 0.08,
    "poll": 0.18,
    "simulate": 0.12,
    "history": 0.08,
    "audit": 0.08,
    "ws": 0.40,
    "send": 0.01,
    "misc": 0.05,
}
WS_CREDITS_PER_BYTE = 2.0 / 100_000


class BudgetExceeded(RuntimeError):
    """Raised when a subsystem has used its share of today's Helius credits."""


class CreditBudget:
    def __init__(
        self,
        daily_budget: float,
        *,
        role: str,
        counters: SharedCounters | None = None,
        quotas: Mapping[str, float] = DEFAULT_QUOTAS,
    ) -> None:
        if abs(sum(quotas.values()) - 1.0) > 1e-6:
            raise ValueError("quotas must sum to 1.0")
        self.daily_budget = float(daily_budget)
        self.role = role
        self.counters = counters
        self.quotas = dict(quotas)
        self._local: dict[str, float] = {s: 0.0 for s in SUBSYSTEMS}
        self._local_day = utc_day()

    def _used(self, subsystem: str) -> float:
        if self.counters is not None:
            return self.counters.total(f"credits_{subsystem}")
        if self._local_day != utc_day():
            self._local = {s: 0.0 for s in SUBSYSTEMS}
            self._local_day = utc_day()
        return self._local[subsystem]

    def used(self, subsystem: str) -> float:
        return self._used(subsystem)

    def cap(self, subsystem: str) -> float:
        return self.daily_budget * self.quotas[subsystem]

    def remaining(self, subsystem: str) -> float:
        return self.cap(subsystem) - self._used(subsystem)

    def remaining_fraction(self, subsystem: str) -> float:
        cap = self.cap(subsystem)
        return 0.0 if cap <= 0 else max(0.0, self.remaining(subsystem) / cap)

    def allowed(self, subsystem: str, credits: float = 1.0) -> bool:
        return self.remaining(subsystem) >= credits

    def require(self, subsystem: str, credits: float = 1.0) -> None:
        if not self.allowed(subsystem, credits):
            raise BudgetExceeded(f"Helius '{subsystem}' quota used up for today ({self.cap(subsystem):.0f} credits)")

    def spend(self, subsystem: str, credits: float = 1.0) -> None:
        if self.counters is not None:
            self.counters.add(self.role, f"credits_{subsystem}", credits)
        else:
            self._used(subsystem)
            self._local[subsystem] += credits

    def record_ws_bytes(self, n_bytes: int) -> None:
        if self.counters is not None:
            self.counters.add(self.role, "ws_bytes", float(n_bytes))
        self.spend("ws", n_bytes * WS_CREDITS_PER_BYTE)

    def used_total(self) -> float:
        return sum(self._used(s) for s in SUBSYSTEMS)

    def snapshot(self) -> dict[str, tuple[float, float]]:
        """subsystem -> (used, cap)."""
        return {s: (self._used(s), self.cap(s)) for s in SUBSYSTEMS}
