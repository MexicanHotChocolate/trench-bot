"""The trained crash radar: a coin's trades in, the chance of a crash out.

    from radar.predict import Radar
    Radar.load().chance(raw)   # raw: radar.events.raw_trades(...) of every trade since the launch
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from radar.events import tokens
from radar.model import Shape, Transformer, sigmoid
from radar.train import CRASH, LENGTH, WALLET, facts, seen

OWN_WEIGHTS = "weights.npz"  # in data/radar: what the bot has learned itself (radar/grow.py)



def shipped_stamp() -> str:
    """Which model came with the code."""
    return hashlib.sha256((Path(__file__).parent / "weights.npz").read_bytes()).hexdigest()[:16]


class Radar:
    def __init__(self, meta: dict[str, Any], nets: list[Transformer]) -> None:
        self.meta, self.nets, self.alarm, self.first = meta, nets, float(meta["alarm"]), int(meta["first"])

    @classmethod
    def load(cls, path: Path = Path(__file__).parent / "weights.npz") -> Radar:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            nets = []
            for n in range(meta["nets"]):
                net = Transformer(Shape(tuple(meta["inputs"]), (), meta["length"], meta["width"], meta["heads"], meta["layers"], meta["questions"]))
                net.p = {k.split("_", 1)[1]: z[k].astype(np.float32) for k in z.files if k.startswith(f"{n}_")}
                nets.append(net)
        return cls(meta, nets)

    @classmethod
    def newest(cls, folder: Path) -> Radar:
        """The model the bot trained itself, or the one that came with the code. A copy of the latter with a newer alarm level only counts until an update
        brings a better one."""
        own = folder / OWN_WEIGHTS
        if own.exists():
            radar = cls.load(own)
            if radar.meta.get("copied") in (None, shipped_stamp()):
                return radar
        return cls.load()

    @property
    def size(self) -> int:
        return sum(net.size for net in self.nets) + len(self.meta["linear"])

    def halves(self, raw: np.ndarray) -> tuple[float, float]:
        """What the four nets say and what the linear half says, before they are put together."""
        m = self.meta
        ids = tokens(raw)[seen(len(raw))][None]
        deep = float(np.mean([net.forward(ids)[1][0, -1, CRASH] for net in self.nets]))
        even = np.clip((facts({"raw": raw}, len(raw)) - m["mean"]) / m["size"], -3, 3)
        return deep, float(even @ np.array(m["linear"][:-1]) + m["linear"][-1])

    def chance(self, raw: np.ndarray) -> float | None:
        """None while there are too few trades to say anything."""
        if len(raw) < self.first:
            return None
        return float(self.together(*self.halves(raw)))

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
        views = ids[np.array([seen(int(k)) for k in late], int).reshape(-1, LENGTH)] if len(late) else None
        for net in self.nets:
            deep[:len(early)] += net.forward(ids[None, :LENGTH])[1][0, early - 1, CRASH]
            for a in range(0, len(late), 48):
                deep[len(early) + a:len(early) + a + 48] += net.forward(views[a:a + 48])[1][:, -1, CRASH]
        at = np.r_[early, late]
        even = np.clip((np.array([facts({"raw": raw}, int(k)) for k in at]) - self.meta["mean"]) / self.meta["size"], -3, 3)
        return at, self.together(deep / len(self.nets), even @ np.array(self.meta["linear"][:-1]) + self.meta["linear"][-1])

    def wallets(self, raw: np.ndarray, wallet: np.ndarray) -> dict[int, float]:
        """How much each wallet looks like one of a single person's many: the mean score of its trades, higher is more suspicious."""
        ids, total, count = tokens(raw), np.zeros(len(raw)), np.zeros(len(raw))
        for end in [*range(LENGTH, len(raw), (LENGTH - self.meta["head"]) // 2), len(raw)]:
            view = seen(min(end, len(raw)))
            for net in self.nets:
                total[view] += net.forward(ids[view][None])[1][0, :, WALLET]
            count[view] += len(self.nets)
        score = total / np.maximum(1, count)
        return {int(w): float(score[wallet == w].mean()) for w in np.unique(wallet)}
