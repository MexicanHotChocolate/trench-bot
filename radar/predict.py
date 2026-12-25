"""The trained crash radar: a coin's trades in, the chance of a crash out.

    from radar.predict import Radar
    Radar.load().chance(raw)   # raw: radar.events.raw_trades(...) of every trade since the launch
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from radar.events import tokens
from radar.model import Shape, Transformer, sigmoid
from radar.train import facts, view


class Radar:
    def __init__(self, meta: dict[str, Any], nets: list[Transformer]) -> None:
        self.meta, self.nets, self.alarm, self.first = meta, nets, float(meta["alarm"]), int(meta["first"])

    @classmethod
    def load(cls, path: Path = Path(__file__).parent / "weights.npz") -> Radar:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            nets = []
            for n in range(meta["nets"]):
                net = Transformer(Shape(tuple(meta["inputs"]), (), meta["length"], meta["width"], meta["heads"], meta["layers"]))
                net.p = {k.split("_", 1)[1]: z[k].astype(np.float32) for k in z.files if k.startswith(f"{n}_")}
                nets.append(net)
        return cls(meta, nets)

    @property
    def size(self) -> int:
        return sum(net.size for net in self.nets) + len(self.meta["linear"])

    def halves(self, raw: np.ndarray) -> tuple[float, float]:
        """What the four nets say and what the linear half says, before they are put together."""
        m = self.meta
        ids = view(tokens(raw))[None]
        deep = float(np.mean([net.forward(ids)[1][0, -1] for net in self.nets]))
        even = np.clip((facts({"raw": raw}, len(raw)) - m["mean"]) / m["size"], -3, 3)
        return deep, float(even @ np.array(m["linear"][:-1]) + m["linear"][-1])

    def chance(self, raw: np.ndarray) -> float | None:
        """None while there are too few trades to say anything."""
        if len(raw) < self.first:
            return None
        deep, wide = self.halves(raw)
        return float(sigmoid(np.float64(self.meta["deep"] * deep + self.meta["wide"] * wide + self.meta["shift"])))
