"""The trained pilot: a coin's trades in, out comes if buying now is worth it. Only NumPy, the trees are plain tables.

    from pilot.model import Pilot
    Pilot.load().edge(raw, opinions)   # above zero: buy
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pilot.look import numbers
from pilot.memory import NAMES as MEMORY

OWN = "pilot.npz"  # in data/radar: what the bot has learned itself (pilot/grow.py)
REALITY = "pilot_reality.json"  # how much worse its paper trades were than it had expected
TABLES = ("feature", "limit", "missing_left", "left", "right", "value", "root")


def twice(edges: np.ndarray) -> np.ndarray:
    """It has to want a coin two times in a row. One yes can be a hiccup, and waiting for the second one costs only half a second."""
    return np.minimum(edges, np.r_[-np.inf, edges[:-1]])


class Trees:
    """Many small decision trees at once. ``feature`` is -1 at a leaf."""

    def __init__(self, tables: dict[str, np.ndarray], start: float) -> None:
        self.t, self.start = {k: np.asarray(tables[k]) for k in TABLES}, float(start)

    @classmethod
    def of(cls, models: list[Any]) -> Trees:
        """From scikit-learn's gradient boosting, the average of several models."""
        parts: dict[str, list[np.ndarray]] = {k: [] for k in TABLES}
        nodes = 0
        for m in models:
            for (tree,) in m._predictors:
                x, leaf = tree.nodes, tree.nodes["is_leaf"].astype(bool)
                for name, column in (("feature", np.where(leaf, -1, x["feature_idx"]).astype(np.int16)), ("limit", x["num_threshold"].astype(np.float64)), ("missing_left", x["missing_go_to_left"].astype(bool)),
                                     ("left", (x["left"] + nodes).astype(np.int32)), ("right", (x["right"] + nodes).astype(np.int32)), ("value", (x["value"] / len(models)).astype(np.float32)), ("root", np.array([nodes], np.int32))):
                    parts[name].append(column)
                nodes += len(x)
        return cls({k: np.concatenate(v) for k, v in parts.items()}, sum(float(m._baseline_prediction.ravel()[0]) for m in models) / len(models))

    def snapped(self, edges: Sequence[np.ndarray]) -> Trees:
        """The trees learned from rounded numbers (pilot/train.py Steps) and cut somewhere between two steps. This puts every cut exactly on the lower one,
        so that a number that was never rounded goes the same way."""
        limit, feature = self.t["limit"].copy(), self.t["feature"]
        for j, steps in enumerate(edges):
            at = np.flatnonzero(feature == j)
            if len(at) and len(steps):
                limit[at] = steps[np.maximum(0, np.searchsorted(steps, limit[at], "right") - 1)]
        return Trees({**self.t, "limit": limit}, self.start)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        t, x = self.t, np.atleast_2d(np.asarray(x, np.float64))
        out = np.full(len(x), self.start)
        for a in range(0, len(x), 2000):
            part = x[a:a + 2000]
            rows, at = np.arange(len(part))[:, None], np.broadcast_to(t["root"], (len(part), len(t["root"]))).copy()
            while (inside := t["feature"][at] >= 0).any():
                v = part[rows, np.maximum(0, t["feature"][at])]
                left = np.where(np.isnan(v), t["missing_left"][at], v <= t["limit"][at])
                at = np.where(inside, np.where(left, t["left"][at], t["right"][at]), at)
            out[a:a + 2000] += t["value"][at].sum(1)
        return out


class Pilot:
    def __init__(self, meta: dict[str, Any], trees: Trees) -> None:
        self.meta, self.trees = meta, trees
        self.level, self.pickier = float(meta["level"]), 0.0
        self.columns = list(meta.get("columns", range(45)))  # which of the numbers it uses: the training picks them
        self.held_out: dict[str, list[float]] = {}  # what it bought in the test, right after training

    @classmethod
    def load(cls, path: Path = Path(__file__).parent / "weights.npz") -> Pilot:
        with np.load(path) as z:
            return cls(json.loads(str(z["meta"])), Trees({k: z[k] for k in TABLES}, float(z["start"])))

    @classmethod
    def newest(cls, folder: Path) -> Pilot:
        """What the bot trained itself, or what came with the code. And as much pickier as reality was worse than its promises."""
        pilot = cls.load(folder / OWN) if (folder / OWN).exists() else cls.load()
        if (folder / REALITY).exists():
            pilot.pickier = max(0.0, float(json.loads((folder / REALITY).read_text(encoding="utf-8")).get("pickier", 0.0)))
        return pilot

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with part.open("wb") as f:
            np.savez_compressed(f, meta=json.dumps(self.meta), start=self.trees.start, **self.trees.t)
        part.replace(path)  # the running bot must never read half a file

    @property
    def needs(self) -> float:
        """What a purchase has to promise."""
        return self.level + self.pickier

    def edges(self, x: np.ndarray) -> np.ndarray:
        """Expected growth in % of somebody who puts 30% of their money into the purchase, minus what it needs to be worth it. Above zero means buy."""
        return self.trees(np.atleast_2d(x)[:, self.columns]) - self.needs

    def edge(self, raw: np.ndarray, opinion: np.ndarray, remembered: np.ndarray | None = None) -> float:
        """For right now, after the last of these trades. ``opinion``: what the crash radar's nets say (pilot.look.opinions). ``remembered``: what is known
        about the people in it and about the market (pilot/memory.py)."""
        return float(self.edges(np.r_[numbers(raw, np.array([len(raw) - 1]))[0], opinion, np.full(len(MEMORY), np.nan) if remembered is None else remembered])[0])
