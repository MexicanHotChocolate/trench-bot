"""Shared per-process counters: Helius credits, WebSocket bytes, paid-API spend, heartbeats.

One row per process role; each process writes only its own row (single writer), and anyone can
sum the rows. Aligned 8-byte stores are atomic on x86-64, so no locking is needed for counters.
Rows reset themselves at the UTC day boundary, which is what the daily budgets are keyed on.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from multiprocessing import shared_memory

import numpy as np

COUNTER_COLUMNS: tuple[str, ...] = (
    "credits_blockhash",
    "credits_poll",
    "credits_simulate",
    "credits_history",
    "credits_audit",
    "credits_ws",
    "credits_send",
    "credits_misc",
    "ws_bytes",
    "pumpportal_msgs",
    "pumpportal_lamports",
    "xai_usd",
    "groq_usd",
    "events",
    "signals",
    "sims",
    "errors",
)
CREDIT_COLUMNS: tuple[str, ...] = tuple(c for c in COUNTER_COLUMNS if c.startswith("credits_"))
_COLUMN_INDEX = {name: i for i, name in enumerate(COUNTER_COLUMNS)}

ROW_DTYPE = np.dtype(
    [
        ("pid", "<u8"),
        ("heartbeat_ns", "<u8"),
        ("day", "<u4"),
        ("restarts", "<u4"),
        ("values", "<f8", (len(COUNTER_COLUMNS),)),
    ]
)
_MAGIC = 0x434E5452_00000001


def utc_day(now: float | None = None) -> int:
    return int((time.time() if now is None else now) // 86_400)


class SharedCounters:
    def __init__(self, name: str, roles: Sequence[str], *, create: bool = False) -> None:
        self.roles = tuple(roles)
        self._row = {role: i for i, role in enumerate(self.roles)}
        size = 16 + len(self.roles) * ROW_DTYPE.itemsize
        self._owner = create
        self._shm = shared_memory.SharedMemory(name=name, create=create, size=size if create else 0)
        self._header = np.ndarray((2,), dtype="<u8", buffer=self._shm.buf, offset=0)
        self._rows = np.ndarray((len(self.roles),), dtype=ROW_DTYPE, buffer=self._shm.buf, offset=16)
        if create:
            self._shm.buf[:size] = bytes(size)
            self._header[0] = _MAGIC
            self._header[1] = len(self.roles)
        elif int(self._header[0]) != _MAGIC or int(self._header[1]) != len(self.roles):
            raise RuntimeError("counter segment layout mismatch")

    # ---------------------------------------------------------------- writer side (own row only)

    def claim(self, role: str) -> None:
        """Called once by the process that owns ``role`` (counts restarts, stamps the pid)."""
        row = self._rows[self._row[role]]
        if int(row["pid"]) not in (0, os.getpid()):
            row["restarts"] = int(row["restarts"]) + 1
        row["pid"] = os.getpid()
        self.heartbeat(role)

    def heartbeat(self, role: str) -> None:
        self._rows[self._row[role]]["heartbeat_ns"] = time.time_ns()

    def add(self, role: str, column: str, amount: float) -> None:
        row = self._rows[self._row[role]]
        today = utc_day()
        if int(row["day"]) != today:
            row["values"] = 0.0
            row["day"] = today
        row["values"][_COLUMN_INDEX[column]] += amount

    # ---------------------------------------------------------------- reader side

    def total(self, column: str) -> float:
        today = utc_day()
        index = _COLUMN_INDEX[column]
        return float(sum(float(r["values"][index]) for r in self._rows if int(r["day"]) == today))

    def credits_today(self) -> float:
        return sum(self.total(c) for c in CREDIT_COLUMNS)

    def row(self, role: str) -> dict[str, float]:
        r = self._rows[self._row[role]]
        if int(r["day"]) != utc_day():
            return {name: 0.0 for name in COUNTER_COLUMNS}
        return {name: float(r["values"][i]) for i, name in enumerate(COUNTER_COLUMNS)}

    def heartbeats(self) -> dict[str, tuple[int, int, int]]:
        """role -> (pid, heartbeat_ns, restarts)."""
        return {role: (int(self._rows[i]["pid"]), int(self._rows[i]["heartbeat_ns"]), int(self._rows[i]["restarts"])) for role, i in self._row.items()}

    def close(self) -> None:
        del self._header, self._rows
        self._shm.close()
        if self._owner:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
