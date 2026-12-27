"""The trained crash radar: a coin's trades in, the chance of a crash out.

    from radar.predict import Radar
    Radar.load().chance(raw)   # raw: radar.events.raw_trades(...) of every trade since the launch

What ships are two radars that both look at every coin. The first one only knows my recordings from December (weights.npz), the second one also a day in
October, when the people behind the crashes did the opposite (two_days.npz). The higher warning counts, because it's enough if one of them knows the recipe. Both are
equally loud with normal coins (LOUD in radar/train.py).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from radar.events import tokens
from radar.model import Shape, Transformer, sigmoid
from radar.train import CRASH, LENGTH, WALLET, facts, seen

OWN_WEIGHTS = "weights.npz"  # in data/radar: what the bot has learned itself (radar/grow.py)
SHIPPED, SECOND = (Path(__file__).parent / name for name in ("weights.npz", "two_days.npz"))


def shipped_stamp() -> str:
    """Which model came with the code."""
    return hashlib.sha256(SHIPPED.read_bytes() + SECOND.read_bytes()).hexdigest()[:16]


class Radar:
    def __init__(self, meta: dict[str, Any], nets: list[Transformer], second: Radar | None = None) -> None:
        self.meta, self.nets, self.alarm, self.first = meta, nets, float(meta["alarm"]), int(meta["first"])
        self.second = second  # looks at every coin as well, and the higher warning counts
        self.own = False  # trained by the bot itself, not the one that came with the code (or a copy of it)

    @classmethod
    def load(cls, path: Path = SHIPPED) -> Radar:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            nets = []
            for n in range(meta["nets"]):
                net = Transformer(Shape(tuple(meta["inputs"]), (), meta["length"], meta["width"], meta["heads"], meta["layers"], meta["questions"]))
                net.p = {k.split("_", 1)[1]: z[k].astype(np.float32) for k in z.files if k.startswith(f"{n}_")}
                nets.append(net)
        return cls(meta, nets, cls.load(SECOND) if meta.get("second") else None)

    @classmethod
    def newest(cls, folder: Path) -> Radar:
        """The model the bot trained itself, or the one that came with the code. A copy of the latter with a newer alarm level only counts until an update
        brings a better one."""
        own = folder / OWN_WEIGHTS
        if own.exists():
            radar = cls.load(own)
            if radar.meta.get("copied") in (None, shipped_stamp()):
                radar.own = "copied" not in radar.meta
                return radar
        return cls.load()

    @property
    def size(self) -> int:
        return sum(net.size for net in self.nets) + len(self.meta["linear"]) + (self.second.size if self.second else 0)

    def halves(self, raw: np.ndarray) -> tuple[float, float]:
        """What the four nets say and what the linear half says, before they are put together."""
        ids = tokens(raw)[seen(len(raw))][None]
        return float(np.mean([net.forward(ids)[1][0, -1, CRASH] for net in self.nets])), float(self.linear(raw, [len(raw)])[0])

    def linear(self, raw: np.ndarray, at: Sequence[int]) -> np.ndarray:
        """The linear half after each of these numbers of trades."""
        m = self.meta
        return np.clip((np.array([facts({"raw": raw}, int(n)) for n in at]) - m["mean"]) / m["size"], -3, 3) @ np.array(m["linear"][:-1]) + m["linear"][-1]

    def chance(self, raw: np.ndarray) -> float | None:
        """None while there are too few trades to say anything."""
        if len(raw) < self.first:
            return None
        own = float(self.together(*self.halves(raw)))
        return max(own, self.second.chance(raw) or 0.0) if self.second else own

    def together(self, deep: float | np.ndarray, wide: float | np.ndarray) -> np.ndarray:
        return sigmoid(np.asarray(self.meta["deep"] * deep + self.meta["wide"] * wide + self.meta["shift"], np.float64))

    def life(self, raw: np.ndarray, every: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """(trades seen, chance) over a coin's whole life: after every trade for the first 96, then after every ``every``-th. The model never looks
        ahead, so one pass gives all the early answers at once."""
        n = len(raw)
        if n < self.first:
            return np.zeros(0, int), np.zeros(0)
        ids, early = tokens(raw), np.arange(self.first, min(n, LENGTH) + 1)
        late = np.arange(LENGTH + every, n + 1, every)
        deep = np.zeros(len(early) + len(late))
        views = ids[np.array([seen(int(k)) for k in late], int).reshape(-1, LENGTH)]
        for net in self.nets:
            deep[:len(early)] += net.forward(ids[None, :LENGTH])[1][0, early - 1, CRASH]
            for a in range(0, len(late), 48):
                deep[len(early) + a:len(early) + a + 48] += net.forward(views[a:a + 48])[1][:, -1, CRASH]
        at = np.r_[early, late]
        own = self.together(deep / len(self.nets), self.linear(raw, at))
        return at, np.maximum(own, self.second.life(raw, every)[1]) if self.second else own

    def wallets(self, raw: np.ndarray, wallet: np.ndarray) -> dict[int, float]:
        """How much each wallet looks like one of a single person's many: the mean score of its trades, higher is more suspicious. If there are two radars,
        the one that's more worried about the coin says it."""
        if self.second and len(raw) >= self.first and (self.second.chance(raw) or 0.0) > float(self.together(*self.halves(raw))):
            return self.second.wallets(raw, wallet)
        ids, total, count = tokens(raw), np.zeros(len(raw)), np.zeros(len(raw))
        for end in [*range(LENGTH, len(raw), (LENGTH - self.meta["head"]) // 2), len(raw)]:
            view = seen(end)
            for net in self.nets:
                total[view] += net.forward(ids[view][None])[1][0, :, WALLET]
            count[view] += len(self.nets)
        score = total / np.maximum(1, count)
        return {int(w): float(score[wallet == w].mean()) for w in np.unique(wallet)}
