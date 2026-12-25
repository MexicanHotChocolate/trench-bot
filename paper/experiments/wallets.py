"""Which wallets belong to the person behind a crash? Judged in the last moment before it, when all of them still look like buyers.

The level is chosen on the older coins (each net only on the block of coins it never learned from) and tested on the newer ones.
"""

from __future__ import annotations

import numpy as np

from paper.experiments.common import coins, keep
from radar.predict import Radar
from radar.train import Coin, ranking

SURE_ENOUGH = 0.75  # this share of the marked wallets must have been right on the older coins


def table(radar: Radar, coin: Coin) -> tuple[np.ndarray, np.ndarray]:
    """(score, belongs to the crew) of every wallet that has not sold everything yet. Somebody who is out cannot crash anything."""
    left, crew = {}, {}
    for w, part, buy, mine in zip(coin["wallet"].tolist(), coin["raw"][:, 4], coin["raw"][:, 0], coin["crew"], strict=True):
        left[w], crew[w] = buy > 0 or part < 0.9, mine > 0
    scores = radar.wallets(coin["raw"], coin["wallet"])
    in_it = [w for w in left if left[w] and w != 0]
    return np.array([scores[w] for w in in_it]), np.array([crew[w] for w in in_it], bool)


def quality(tables: list[tuple[np.ndarray, np.ndarray]], level: float) -> dict[str, float]:
    s, y = np.concatenate([t[0] for t in tables]), np.concatenate([t[1] for t in tables])
    marked = s >= level
    return {"level": level, "marked": int(marked.sum()), "right": float(y[marked].mean()) if marked.any() else 0.0, "found": float(marked[y].mean()), "wallets": int(len(y)), "crew": int(y.sum())}


def main() -> None:
    old, new = coins()
    radar = Radar.load()
    single = [Radar(radar.meta, [net]) for net in radar.nets]
    learn = [table(single[c["block"]], c) for c in old if c["born"] and c["crash"]]
    s, y = np.concatenate([t[0] for t in learn]), np.concatenate([t[1] for t in learn])
    levels = np.quantile(s, np.linspace(0.02, 0.98, 97))
    level = float(next(v for v in levels if y[s >= v].mean() >= SURE_ENOUGH))
    test = [table(radar, c) for c in new if c["crash"]]
    normal = [table(radar, c) for c in new if not c["crash"] and len(c["ids"]) >= 30]
    inside = [ranking(t[1], t[0]) for t in test if 0 < t[1].sum() < len(t[1])]
    everyone, truth = np.concatenate([t[0] for t in test + normal]), np.concatenate([t[1] for t in test + normal])
    result = {"older": quality(learn, level), "newer": quality(test, level), "normal_coins_marked": float(np.mean(np.concatenate([t[0] for t in normal]) >= level)),
              "inside_one_coin": float(np.mean(inside)), "across_all_coins": ranking(truth, everyone), "base_rate": float(np.concatenate([t[1] for t in test]).mean())}
    keep("wallets", result)
    print(result)


if __name__ == "__main__":
    main()
