"""What does the radar rely on? Each kind of information is hidden from it in turn (the value every coin has most often is shown instead), without
training again. Newer coins, average over the five moments. Hiding one kind at a time tells what the finished model uses, not what could replace it.
"""

from __future__ import annotations

import numpy as np

from paper.experiments.common import coins, keep
from radar.events import INPUTS
from radar.predict import Radar
from radar.train import MOMENTS, Coin, moment, ranking, scores

KINDS = {"who trades (new, back, creator)": (0,), "how much": (1, 6), "how fast": (2, 5), "share sold": (3,), "how far the coin is": (4,), "how many wallets, how many sold": (7, 8), "trading app": (9,)}


def mean_score(radar: Radar, group: list[Coin]) -> float:
    out = []
    for _, trades, progress in MOMENTS:
        picked, at = moment(group, trades, progress)
        out.append(ranking(np.array([c["crash"] for c in picked]), scores(radar.nets, picked, at)))
    return float(np.mean(out))


def main() -> None:
    _, new = coins()
    radar = Radar.load()
    every = np.concatenate([c["ids"] for c in new])
    usual = [int(np.bincount(every[:, i], minlength=n).argmax()) for i, n in enumerate(INPUTS)]
    full = mean_score(radar, new)
    result = {"nothing hidden": full}
    for name, columns in KINDS.items():
        hidden = []
        for c in new:
            ids = c["ids"].copy()
            for i in columns:
                ids[:, i] = 0 if i == 9 else usual[i]
            hidden.append({**c, "ids": ids})
        result[name] = mean_score(radar, hidden)
        print(f"{name:36} {result[name]:.3f} ({result[name] - full:+.3f})")
    shuffled = []
    rng = np.random.default_rng(0)
    for c in new:  # the same trades in a random order, only place and running totals stay
        ids, order = c["ids"].copy(), rng.permutation(len(c["ids"]))
        ids[:, [0, 1, 2, 3, 6, 9]] = ids[order][:, [0, 1, 2, 3, 6, 9]]
        shuffled.append({**c, "ids": ids})
    result["the order of the trades"] = mean_score(radar, shuffled)
    print(f"{'the order of the trades':36} {result['the order of the trades']:.3f}; nothing hidden {full:.3f}")
    keep("senses", result)


if __name__ == "__main__":
    main()
