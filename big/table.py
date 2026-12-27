"""The other pretrained model: one that has only ever seen tables of numbers.  python -m big.table  (about 15 minutes on a laptop)

TabICL v2 (https://github.com/soda-inria/tabicl, BSD license, 110 MB) was trained on millions of made-up tables. It doesn't get trained on my coins at all: it
reads a list of examples with their answers and then answers new ones, like somebody who looks at solved exercises. Here it plays against the kind of trees
that my pilot uses, always with the same examples and the same test coins from later that day.

It needs the day in data/past (tools/past_day.py), and:  pip install torch tabicl
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from pilot.look import SENSES
from pilot.train import Coin, prepare, unpack
from radar.collect import read

DAY = Path(__file__).resolve().parents[1] / "data" / "past" / "2026-10-15" / "coins"
OUT = Path(__file__).with_name("table.json")
EXAMPLES = {"trees": (1000, 3000, 10_000, 29_000), "pretrained": (1000, 3000, 10_000)}  # more is too much for a laptop with 8 GB
LEARN_SHARE, QUESTIONS = 0.7, 3000  # the first part of the day gives the examples, the rest the questions
PER_COIN = 4, 2  # moments of every coin


def moments(coins: list[Coin], many: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Some random moments of every coin: what the pilot sees, and what it should have said."""
    x, y = [], []
    for c in coins:
        at = np.sort(rng.choice(len(c["at"]), min(many, len(c["at"])), replace=False))
        x.append(c["x"][at][:, list(SENSES["the coin and its holders"])])
        y.append(c["target"][at])
    return np.concatenate(x), np.concatenate(y)


def trees(x: np.ndarray, y: np.ndarray, ask: np.ndarray) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor

    least = max(20, min(300, len(x) // 100))
    return np.mean([HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=least, l2_regularization=20, max_features=0.5, early_stopping=False, random_state=s).fit(x, y).predict(ask) for s in range(3)], 0)


def pretrained(x: np.ndarray, y: np.ndarray, ask: np.ndarray) -> np.ndarray:
    from tabicl import TabICLRegressor

    model = TabICLRegressor(n_estimators=2, batch_size=1, random_state=0).fit(x, y)
    return np.concatenate([model.predict(ask[a:a + 750]) for a in range(0, len(ask), 750)])


def knows(y: np.ndarray, said: np.ndarray) -> float:
    """How much of what happened it knew before, in %. Zero is somebody who always says the average."""
    return float(100 * (1 - ((y - said) ** 2).mean() / ((y - y.mean()) ** 2).mean()))


def duel(x: np.ndarray, y: np.ndarray, ask: np.ndarray, answer: np.ndarray, examples: dict[str, tuple[int, ...]], players: dict[str, Callable[..., np.ndarray]]) -> dict[str, dict[str, float]]:
    known = ~np.isnan(x).all(0)  # a number nobody ever wrote down helps nobody
    x, ask, out = x[:, known], ask[:, known], {}
    for name, player in players.items():
        out[name] = {}
        for n in examples[name]:
            some, began = np.random.default_rng(1).choice(len(x), min(n, len(x)), replace=False), time.time()
            out[name][str(n)] = round(knows(answer, player(x[some], y[some], ask)), 2)
            print(f"{name:11}{n:>7,} examples: knows {out[name][str(n)]:5.2f}% ({time.time() - began:.0f} s)", flush=True)
    return out


def main() -> int:
    files = sorted(DAY.glob("coins_*.npz"))
    if not files:
        print(__doc__)
        return 1
    coins, rng = prepare(unpack(read(files)), None), np.random.default_rng(0)
    cut = int(len(coins) * LEARN_SHARE)
    (x, y), (ask, answer) = moments(coins[:cut], PER_COIN[0], rng), moments(coins[cut:], PER_COIN[1], rng)
    some = np.sort(np.random.default_rng(7).choice(len(ask), QUESTIONS, replace=False))
    OUT.write_text(json.dumps(duel(x, y, ask[some], answer[some], EXAMPLES, {"trees": trees, "pretrained": pretrained})) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
