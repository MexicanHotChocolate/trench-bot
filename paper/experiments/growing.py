"""Does the radar get better when it retrains itself on coins the bot collected? Played through with the recordings: it starts with what it learned from the
older coins, the newer ones arrive as if the bot had just collected them, and radar.grow decides. The crashes it is judged on are newer than everything
either model has seen.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from paper.experiments.common import keep
from radar.collect import read
from radar.grow import grow
from radar.train import HERE, SPLIT, load


def main() -> None:
    z = read([HERE / "coins.npz"])
    stops, late = np.cumsum(z["trades"]), np.flatnonzero(z["start"] >= SPLIT)
    per_trade = ("wallet", "sol", "gap", "part", "progress", "app")
    collected = {k: np.concatenate([v[stops[i] - z["trades"][i]:stops[i]] for i in late]) if k in per_trade else v[late] for k, v in z.items()}
    with tempfile.TemporaryDirectory() as folder:
        np.savez_compressed(Path(folder) / "coins_1.npz", **collected)
        result = grow(Path(folder), [c for c in load() if c["start"] < SPLIT], workers=4)
    keep("growing", result)


if __name__ == "__main__":
    main()
