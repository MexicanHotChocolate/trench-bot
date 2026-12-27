"""Can anybody tell WHEN a crash comes? Only crash coins, only moments: is it within 10 seconds, or still more than 20 away?

Three ways to know who is who: not at all, by the radar's own guess about each wallet, and by the true answer (which nobody has in advance). Older coins:
learned on three blocks of time, judged on the fourth. Newer coins: learned on all the older ones. Needs scikit-learn.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from paper.experiments.common import PAPER, SLOT_S, coins, keep
from radar.model import sigmoid
from radar.predict import Radar
from radar.train import BLOCKS, Coin, ranking

SOON, FAR = 10.0, 20.0


def moments(coin: Coin, mine: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """What can be seen at some 60 moments of a coin's life, and the seconds left until its crash. ``mine``: how sure each trade is the person's own."""
    raw, t = coin["raw"], coin["raw"][:, 6] * SLOT_S
    sol = np.where(raw[:, 0] > 0, raw[:, 1], -raw[:, 1])
    rows, left = [], []
    for n in range(15, len(raw), max(3, len(raw) // 60)):
        now = t[n - 1]
        last5, last15 = t[:n] > now - 5, t[:n] > now - 15
        row = [now, raw[n - 1, 5], raw[n - 1, 7], last5.sum(), last15.sum(), sol[:n][last5].sum(), sol[:n][last15].sum(), raw[n - 1, 5] / raw[:n, 5].max(), (raw[:n][last5, 0] < 1).mean() if last5.any() else 0]
        if mine is not None:
            others, own = np.cumsum(sol[:n] * (1 - mine[:n])), np.cumsum(sol[:n] * mine[:n])
            row += [others[-1], own[-1], (sol[:n] * (1 - mine[:n]))[last5].sum(), (sol[:n] * (1 - mine[:n]))[last15].sum(), (sol[:n] * mine[:n])[last15].sum(), mine[:n][last5].mean() if last5.any() else 0,
                    others[-1] / max(0.1, others.max())]
        rows.append(row)
        left.append(t[-1] - now)
    return np.array(rows).reshape(len(rows), -1), np.array(left)


def guess(radar: Radar, coin: Coin) -> np.ndarray:
    scores = radar.wallets(coin["raw"], coin["wallet"])
    return sigmoid(np.array([scores[w] for w in coin["wallet"].tolist()]))


def main() -> None:
    old, new = coins()
    radar = Radar.load(PAPER)
    single = [Radar(radar.meta, [net]) for net in radar.nets]
    older, newer = [c for c in old if c["born"] and c["crash"]], [c for c in new if c["crash"]]
    ways = {"nothing about the wallets": lambda c, r: None, "the radar's guess": lambda c, r: guess(r, c), "the true answer": lambda c, r: np.maximum(c["crew"], (c["wallet"] == 0).astype(float))}
    result = {}
    for name, who in ways.items():
        a = [(*moments(c, who(c, single[c["block"]])), c["block"]) for c in older]
        b = [moments(c, who(c, radar)) for c in newer]
        x, left, block = np.concatenate([r[0] for r in a]), np.concatenate([r[1] for r in a]), np.concatenate([[r[2]] * len(r[1]) for r in a])
        z, late = np.concatenate([r[0] for r in b]), np.concatenate([r[1] for r in b])
        out = np.zeros(len(left))
        fresh = lambda: RandomForestClassifier(300, min_samples_leaf=15, max_features=0.4, random_state=0, n_jobs=4)  # noqa: E731
        clear, clear2 = (left <= SOON) | (left > FAR), (late <= SOON) | (late > FAR)
        for k in range(BLOCKS):
            use = (block != k) & clear
            out[block == k] = fresh().fit(x[use], left[use] <= SOON).predict_proba(x[block == k])[:, 1]
        test = fresh().fit(x[clear], left[clear] <= SOON).predict_proba(z)[:, 1]
        result[name] = {"older": ranking(left[clear] <= SOON, out[clear]), "newer": ranking(late[clear2] <= SOON, test[clear2])}
        print(f"{name:28} older {result[name]['older']:.3f}, newer {result[name]['newer']:.3f}", flush=True)
    keep("timing", result)


if __name__ == "__main__":
    main()
