"""Training data the bot collects while it runs. A coin that is over (crashed, graduated or dead) becomes one more example for the crash radar.

The files look exactly like radar/coins.npz: wallets are just numbers inside their coin, no address and no coin name is kept. They stay on this PC in
data/radar, and python -m radar.grow learns from them.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from radar.train import FIRST
from radar.watch import MOST, Watch

PER_TRADE = ("wallet", "sol", "gap", "part", "progress", "app", "star")  # everything else is stored once per coin
logger = logging.getLogger("trench.radar")
PER_FILE = 150  # coins
FILE_S = 600.0  # a file is written at least this often, so little is lost when the bot stops
KEEP_FILES = 2000  # the newest ones: two weeks, about 300 MB


class Collector:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.coins: list[dict[str, Any]] = []
        self.known: Callable[[], frozenset[bytes]] = frozenset  # who the known traders are, and which wallets belong together (streams/traders.py)
        self.stars: frozenset[bytes] | None = None
        self.same: Callable[[bytes, bytes], bool] = lambda _a, _b: False
        self.since = time.time()

    def over(self, watch: Watch | None, crash_slot: int = 0) -> bool:
        """The coin is finished. ``crash_slot``: the block in which one person sold everything, 0 when it just ended."""
        if watch is None or watch.kept:
            return False
        watch.kept = bool(crash_slot)  # whatever happens now, a crash never comes back as a normal coin
        if not watch.whole or len(watch.rows) >= MOST:
            return False
        watch.settle()
        slots = np.array(watch.slots)
        before = int(np.searchsorted(slots, crash_slot)) if crash_slot else len(slots)
        if before < FIRST:
            return False
        watch.kept = True  # every coin once, whatever happens to it later
        end = int(np.searchsorted(slots, crash_slot, "right")) if crash_slot else len(slots)
        rows = np.array(watch.rows[:end])
        numbers: dict[bytes, int] = {watch.creator: 0}
        wallet = np.array([numbers.setdefault(w, len(numbers)) for w in watch.wallets[:end]], np.uint16)
        self.coins.append({
            "star": self._stars(watch.wallets[:end], slots[:end], rows[:, 0] > 0), "wallet": wallet, "sol": (np.where(rows[:, 0] > 0, 1, -1) * np.maximum(rows[:, 1], 1e-9)).astype(np.float32),
            "gap": rows[:, 2].clip(0, 65535).astype(np.uint16), "part": (rows[:, 4] * 1000).round().astype(np.uint16),
            "progress": (rows[:, 5] * 100).round().clip(0, 10000).astype(np.uint16), "app": rows[:, 9].astype(np.uint8), "trades": end, "before": before, "crash": bool(crash_slot), "from_birth": True,
            "crew": len(set(wallet[before:][rows[before:, 0] < 1].tolist())), "start": int(watch.started)})
        return True

    def _stars(self, wallets: list[bytes], slots: np.ndarray, buy: np.ndarray) -> np.ndarray:
        """1 where a known trader buys this coin for the first time, 2 if that was in one package with their own other wallets, 0 everywhere else. Only that
        mark is stored, not who it was (tools/ahead_report.py learns from it)."""
        if self.stars is None:
            self.stars = self.known()
        mark, seen = np.zeros(len(wallets), np.uint8), set()
        for i, w in enumerate(wallets):
            if w in self.stars and buy[i] and w not in seen:
                seen.add(w)
                near = {wallets[j] for j in range(max(0, i - 12), min(len(wallets), i + 13)) if j != i and buy[j] and abs(int(slots[j]) - int(slots[i])) <= 2} - {w}
                mark[i] = 2 if any(self.same(w, other) for other in near) else 1
        return mark

    def due(self) -> bool:
        return len(self.coins) >= PER_FILE or bool(self.coins) and time.time() - self.since > FILE_S

    def take(self) -> list[dict[str, Any]]:
        coins, self.coins, self.since, self.stars = self.coins, [], time.time(), None  # the list of known traders can have changed
        return coins

    def write(self, coins: list[dict[str, Any]]) -> Path | None:
        """Called in a thread, so the bot keeps listening meanwhile."""
        if not coins:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"coins_{time.strftime('%Y%m%d_%H%M%S')}.npz"
        part = path.with_suffix(".part")
        with part.open("wb") as f:
            np.savez_compressed(f, **pack(coins))
        part.replace(path)  # a half-written file must never look like a finished one
        for old in sorted(self.folder.glob("coins_*.npz"))[:-KEEP_FILES]:
            old.unlink()
        logger.info("crash radar: %d more coins to learn from (%d crashed)", len(coins), sum(c["crash"] for c in coins))
        return path


def pack(coins: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    kinds = {"trades": np.int32, "before": np.int32, "crash": bool, "from_birth": bool, "crew": np.int16, "start": np.int64}
    return {**{k: np.concatenate([c[k] for c in coins]) for k in PER_TRADE}, **{k: np.array([c[k] for c in coins], t) for k, t in kinds.items()}}


def read(paths: list[Path]) -> dict[str, np.ndarray]:
    """Several files as one. A damaged file is skipped, not fatal."""
    found = []
    for path in paths:
        try:
            with np.load(path) as z:
                found.append({k: z[k] for k in z.files})
                found[-1].setdefault("star", np.zeros(len(found[-1]["wallet"]), np.uint8))  # files from before the known traders were marked
        except Exception as exc:  # a file cut off by a power failure raises almost anything
            logger.warning("crash radar: %s cannot be read: %s", path.name, exc)
    return {k: np.concatenate([f[k] for f in found]) for k in found[0]} if found else {}
