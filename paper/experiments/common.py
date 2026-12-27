"""Shared by the experiments. Run them from the main folder, like python -m paper.experiments.wallets"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from radar.events import SLOT_S  # noqa: F401 (the experiments get it from here)
from radar.train import BLOCKS, SPLIT, Coin, examples, facts, load

PAPER = Path(__file__).resolve().parents[1] / "frozen.npz"  # the radar the paper is about. The one in radar/ has learned more since then
RESULTS = Path(__file__).resolve().parents[1] / "results"


def coins() -> tuple[list[Coin], list[Coin]]:
    """(older coins with the block of time each belongs to, newer coins that were seen from birth)"""
    everything = load()
    old = [c for c in everything if c["start"] < SPLIT]
    marks = sorted(c["start"] for c in old if c["born"] and c["crash"])
    edges = np.array([marks[len(marks) * k // BLOCKS] for k in range(1, BLOCKS)])
    for c in old:
        c["block"] = int(np.searchsorted(edges, c["start"], "right"))
    return old, [c for c in everything if c["start"] >= SPLIT and c["born"]]


def rivals(old: list[Coin]) -> dict[str, Callable[[Coin, int], float]]:
    """Simpler methods, learned from the older coins at all five moments together, like the radar's own formula. Needs scikit-learn."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

    x, y = [], []
    for group, _, totals, truth in examples([c for c in old if c["born"]]):
        assert len(group) == len(truth)
        x.append(totals)
        y.append(truth)
    learn, label = np.concatenate(x), np.concatenate(y)
    forest = RandomForestClassifier(400, min_samples_leaf=4, max_features=0.4, random_state=0, n_jobs=4).fit(learn, label)
    forest.n_jobs = 1  # it answers about one coin at a time, where sharing the work only costs time
    boost = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=12, l2_regularization=5.0).fit(learn, label)
    return {"forest": lambda c, n: float(forest.predict_proba(facts(c, n)[None])[0, 1]), "boosting": lambda c, n: float(boost.predict_proba(facts(c, n)[None])[0, 1]),
            "creator": lambda c, n: float(facts(c, n)[4])}


def shuffled(coin: Coin, n: int, rng: np.random.Generator) -> Coin:
    """The coin's first ``n`` trades in a random order. What belongs to a trade moves with it, the place, age and totals stay. Nothing from later comes in."""
    ids = coin["ids"].copy()
    own = [0, 1, 2, 3, 6, 9]
    ids[:n, own] = ids[rng.permutation(n)][:, own]
    return {**coin, "ids": ids}


def keep(name: str, result: Any) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(f"saved paper/results/{name}.json")


def spread(values: list[float]) -> float:
    return float(np.std(values) / np.sqrt(len(values)))
