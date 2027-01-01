"""The market changes all the time. Which older hours should the pilot still learn from?  python -m pilot.drift  (about two minutes, needs scikit-learn)

The idea is from DDG-DA (https://arxiv.org/abs/2201.04038), which is part of Microsoft's qlib (https://github.com/microsoft/qlib, MIT). The code is mine and
much smaller. Time is cut into parts of a few hundred coins. For the next part, every older one gets a weight from three things:

  how long ago it was
  how well somebody who only knows that part would have done in the newest one
  and in the three newest ones

How much each of the three counts is learned too: from all the earlier times when one had to guess the next part and now knows what came. That happens with
a simple linear model, because it can be solved in a blink for any weights. Only then the pilot's trees learn with those weights.

I wrote this down before I saw a single result. It helps if the trees know more
  1. than with every coin counting the same, on October 15, and the range (95%, over coins) is above zero
  2. than that in my own coins from December too
  3. than with the simple rule that newer coins count more, on both
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from big.forecast import more_known
from big.table import DAY
from pilot.look import SENSES
from pilot.train import SETTINGS, THREADS, Coin, load, prepare, unpack
from radar.collect import read

OUT = Path(__file__).with_name("drift.json")
PARTS = {"October": 500, "December": 160}  # coins in one part of time
PER_COIN, SEEDS = 4, 3
FIRST = 6  # so many parts have to be over before it guesses the next one
RIDGE = 30.0
HALF = 4.0  # parts: for the simple rule, one this old counts half
STEPS = (1.0, 0.5, 0.25)  # how far the search for the three numbers jumps, and it never goes beyond
FAR = 3.0


def moments(coins: list[Coin], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Some random moments of every coin: what the pilot sees, what it should have said, and which coin it is."""
    x, y, which = [], [], []
    for i, c in enumerate(prepare(coins, None)):
        k = np.sort(rng.choice(len(c["at"]), min(PER_COIN, len(c["at"])), replace=False))
        x.append(c["x"][k][:, list(SENSES["the coin and its holders"])])
        y.append(c["target"][k])
        which.append(np.full(len(k), i))
    return np.concatenate(x), np.concatenate(y), np.concatenate(which)


class Lines:
    """One linear model per part of time, kept as sums, so that a mix of parts is solved at once. Every number is replaced by its place among those of the
    first parts, otherwise a single huge one decides everything."""

    def __init__(self, x: np.ndarray, y: np.ndarray, part: np.ndarray) -> None:
        early = x[part < FIRST]
        places = []
        for have, all_ in zip(early.T, x.T, strict=True):
            known = np.sort(have[~np.isnan(have)])
            places.append(np.where(np.isnan(all_), 0.0, np.searchsorted(known, np.nan_to_num(all_)) / max(1, len(known)) - 0.5))
        z = np.c_[np.stack(places, 1), np.ones(len(x))]
        self.rows = [(z[part == p], y[part == p]) for p in range(int(part.max()) + 1)]
        self.a = np.stack([v.T @ v for v, _ in self.rows])
        self.b = np.stack([v.T @ t for v, t in self.rows])

    def miss(self, weights: np.ndarray, on: int) -> float:
        """How wrong somebody is in part ``on`` who learned from the first parts with these weights, compared to always saying the average."""
        n = len(weights)
        line = np.linalg.solve(np.tensordot(weights, self.a[:n], 1) + RIDGE * np.eye(self.a.shape[1]), weights @ self.b[:n])
        z, y = self.rows[on]
        return float(((y - z @ line) ** 2).mean() / y.var())


def likeness(lines: Lines, now: int) -> np.ndarray:
    """The three things it knows about every part before ``now``. Nothing of ``now`` itself is in there."""
    def alone(p: int, on: int) -> float:
        return lines.miss(np.eye(p + 1)[p], on)

    known = np.array([[alone(p, on) for on in range(max(0, now - 3), now)] for p in range(now)])
    for p in range(max(0, now - 3), now):
        known[p, p - max(0, now - 3)] = np.nan  # nobody is asked about what they just learned
    newest, lately = known[:, -1].copy(), np.nanmean(known, 1)
    newest[-1] = np.nanmin(newest) if now > 1 else 1.0  # the newest part is like itself
    out = np.stack((-np.log(np.arange(now, 0, -1)), -newest, -lately), 1)
    return (out - out.mean(0)) / (out.std(0) + 1e-9)


def weigh(like: np.ndarray, how: Sequence[float]) -> np.ndarray:
    w = np.exp(np.clip(like @ np.asarray(how, float), -FAR, FAR))
    return w / w.mean()


def learn_how(lines: Lines, likes: dict[int, np.ndarray], now: int) -> tuple[float, float, float]:
    """What would have been the best way to weigh, every time it had to guess a part that is over by now? Starts with all the same and only leaves it for something better."""
    def bad(how: tuple[float, ...]) -> float:
        return float(np.mean([lines.miss(weigh(likes[t], how), t) for t in range(3, now)])) + 0.002 * sum(h * h for h in how)

    best, how = bad((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0)
    for step in STEPS:
        better = True
        while better:
            better = False
            for k in range(3):
                for sign in (-1, 1):
                    other = tuple(h + sign * step * (i == k) for i, h in enumerate(how))
                    if max(map(abs, other)) <= FAR and (b := bad(other)) < best - 1e-6:
                        best, how, better = b, other, True  # type: ignore[assignment]
    return how


def trees(job: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    x, y, weight, ask = job
    known = ~np.isnan(x).all(0)  # scikit-learn stumbles over a number nobody ever wrote down
    x, ask = x[:, known], ask[:, known]
    with threadpool_limits(THREADS, user_api="openmp"):
        return np.mean([HistGradientBoostingRegressor(early_stopping=False, random_state=s, **SETTINGS).fit(x, y, sample_weight=weight).predict(ask) for s in range(SEEDS)], 0)


def walk(x: np.ndarray, y: np.ndarray, part: np.ndarray, first: int, workers: int = 4) -> tuple[np.ndarray, dict[str, np.ndarray], list[list[float]]]:
    """From part ``first`` on it always learns from everything before and guesses the next one, in three ways. Returns which moments were asked, and what they said."""
    lines, last = Lines(x, y, part), int(part.max()) + 1
    likes = {t: likeness(lines, t) for t in range(3, last)}
    jobs, hows = [], []
    for now in range(first, last):
        how = learn_how(lines, likes, now)
        hows.append([round(h, 2) for h in how])
        before = part < now
        for w in (np.ones(now), 0.5 ** (np.arange(now - 1, -1, -1) / HALF), weigh(likes[now], how)):
            jobs.append((x[before], y[before], w[part[before]] / w[part[before]].mean(), x[part == now]))
    with ProcessPoolExecutor(workers) as pool:
        said = list(pool.map(trees, jobs))
    return np.flatnonzero(part >= first), {name: np.concatenate(said[k::3]) for k, name in enumerate(("the same", "newer counts more", "learned"))}, hows


def verdict(r: dict[str, dict[str, dict[str, float]]]) -> bool:
    """The three rules from the top of this file."""
    return r["October"]["learned"]["low"] > 0 and r["December"]["learned"]["with"] > r["December"]["learned"]["without"] and all(day["learned"]["with"] > day["newer counts more"]["with"] for day in r.values())


def main() -> int:
    files = sorted(DAY.glob("coins_*.npz"))
    if not files:
        print(__doc__)
        return 1
    began, rng = time.time(), np.random.default_rng(0)
    x, y, coin = moments(unpack(read(files)), rng)
    x2, y2, coin2 = moments(load(), rng)
    part, part2 = coin // PARTS["October"], coin2 // PARTS["December"]
    print(f"{len(y) + len(y2):,} moments after {time.time() - began:.0f} s", flush=True)
    r: dict[str, dict[str, dict[str, float]]] = {}
    for day, (a, b, p, c, first) in {"October": (x, y, part, coin, FIRST), "December": (np.concatenate((x, x2)), np.concatenate((y, y2)), np.r_[part, part2 + part.max() + 1], np.r_[coin, coin2 + coin.max() + 1], int(part.max()) + 2)}.items():
        asked, said, hows = walk(a, b, p, first)
        r[day] = {name: more_known(b[asked], c[asked], said["the same"], s) for name, s in said.items() if name != "the same"}
        for name, v in r[day].items():
            print(f"{day:9}{name:18} knows {v['with']:5.2f}% instead of {v['without']:5.2f}% (range of the difference {v['low']:+.2f} to {v['high']:+.2f})", flush=True)
        print(f"{day:9}how much age, the newest and the three newest counted at the end: {hows[-1]}", flush=True)
    print("it helps" if verdict(r) else "it does not help", f"({time.time() - began:.0f} s)")
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    sys.exit(main())
