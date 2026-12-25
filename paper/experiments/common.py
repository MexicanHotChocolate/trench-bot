"""Shared by the experiments. Run them from the main folder, like python -m paper.experiments.wallets"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from radar.train import BLOCKS, SPLIT, Coin, load

RESULTS = Path(__file__).resolve().parents[1] / "results"
SLOT_S = 0.216  # length of a slot in seconds, measured in the recordings


def coins() -> tuple[list[Coin], list[Coin]]:
    """(older coins with the block of time each belongs to, newer coins that were seen from birth)"""
    everything = load()
    old = [c for c in everything if c["start"] < SPLIT]
    marks = sorted(c["start"] for c in old if c["born"] and c["crash"])
    edges = np.array([marks[len(marks) * k // BLOCKS] for k in range(1, BLOCKS)])
    for c in old:
        c["block"] = int(np.searchsorted(edges, c["start"], "right"))
    return old, [c for c in everything if c["start"] >= SPLIT and c["born"]]


def keep(name: str, result: Any) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(f"saved paper/results/{name}.json")


def spread(values: list[float]) -> float:
    return float(np.std(values) / np.sqrt(len(values)))
