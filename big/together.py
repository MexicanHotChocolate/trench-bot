"""Do my trees and the pretrained table model know more together?  python -m big.together  (about 20 minutes, no graphics card needed)

In big/table.py each of them won about half of the duels. So they make different mistakes, and the average of two that are wrong in different ways can be
better than both. That's all this does: the plain average, nothing in it is tuned.

TabICL (https://github.com/soda-inria/tabicl, BSD license, 114 MB) reads 3,000 examples from everything before and then answers. It gets to do that three
times with other examples.

I wrote this down before I saw a single result. Both together are better if
  1. they know more than the trees alone on later coins of October 15, and the range (95%, over coins) is above zero
  2. they also know more on my own coins from December
What the moments they like most would have made is printed too, but it decides nothing. There are too few of them.

It needs the day in data/past (tools/past_day.py), and:  pip install torch tabicl
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from big.forecast import PARTS, more_known
from big.table import DAY, trees
from pilot.look import SENSES
from pilot.train import Coin, load, prepare, unpack
from radar.collect import read

OUT = Path(__file__).with_name("together.json")
KEPT = Path(__file__).resolve().parents[1] / "data" / "big" / "together.npz"
LEARN, ASK = 4, 2  # moments of every coin
EXAMPLES, TIMES = 3000, 3
BEST = (0.05, 0.1, 0.2)  # the share of the moments it would buy
Rows = dict[str, np.ndarray]


def moments(coins: list[Coin], rng: np.random.Generator, first: int = 0) -> Rows:
    """Some random moments of every coin, in the order of time. ``ask`` says which of them are questions when their part of the day comes."""
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("x", "y", "made", "coin", "ask")}
    for i, c in enumerate(prepare(coins, None)):
        k = rng.choice(len(c["at"]), min(LEARN, len(c["at"])), replace=False)
        ask = np.arange(len(k)) < ASK
        order = np.argsort(k)
        k = k[order]
        for name, v in (("x", c["x"][k][:, list(SENSES["the coin and its holders"])]), ("y", c["target"][k]), ("made", c["y"][k]), ("coin", np.full(len(k), first + i)), ("ask", ask[order])):
            out[name].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def parts(d: Rows, first: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Four times: everything before, and the questions from the next part. They're measured from coin ``first`` on, everything older is always known."""
    last = int(d["coin"].max()) + 1
    edges = [first + int((last - first) * p) for p in PARTS] + [last]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        yield np.flatnonzero(d["coin"] < a), np.flatnonzero((d["coin"] >= a) & (d["coin"] < b) & d["ask"])


def pretrained(x: np.ndarray, y: np.ndarray, ask: np.ndarray) -> np.ndarray:
    import os

    from tabicl import TabICLRegressor

    out = []
    for k in range(TIMES):
        some = np.random.default_rng(k).choice(len(x), min(EXAMPLES, len(x)), replace=False)
        model = TabICLRegressor(n_estimators=2, batch_size=1, device="cpu", random_state=k, n_jobs=max(1, (os.cpu_count() or 2) // 2)).fit(x[some], y[some])
        out.append(np.concatenate([model.predict(ask[a:a + 1000]) for a in range(0, len(ask), 1000)]))
    return np.mean(out, 0)


def walk(d: Rows, first: int, players: dict[str, Callable[..., np.ndarray]]) -> tuple[np.ndarray, Rows]:
    """Which moments were asked, and what everybody said about them."""
    asked, said = [], {name: [] for name in players}
    for before, now in parts(d, first):
        known = ~np.isnan(d["x"][before]).all(0)  # a number nobody ever wrote down helps nobody
        asked.append(now)
        for name, player in players.items():
            began = time.time()
            said[name].append(player(d["x"][before][:, known], d["y"][before], d["x"][now][:, known]))
            print(f"  {name}: {len(now):,} questions in {time.time() - began:.0f} s", flush=True)
    return np.concatenate(asked), {name: np.concatenate(v) for name, v in said.items()}


def best(made: np.ndarray, said: np.ndarray) -> dict[str, float]:
    """What the moments made that it promises most for, in %."""
    order = np.argsort(-said)
    return {f"{share:.0%}": round(float(made[order[:max(1, int(len(order) * share))]].mean()), 1) for share in BEST}


def verdict(r: dict) -> bool:
    """The two rules from the top of this file."""
    return r["October"]["together"]["low"] > 0 and r["December"]["together"]["with"] > r["December"]["together"]["without"]


def main() -> int:
    files = sorted(DAY.glob("coins_*.npz"))
    if not files:
        print(__doc__)
        return 1
    rng, r, kept = np.random.default_rng(0), {}, {}
    october = moments(unpack(read(files)), rng)
    gap = int(october["coin"].max()) + 1
    home = moments(load(), rng, gap)
    both = {k: np.concatenate((october[k], home[k])) for k in october}
    for day, d, first in (("October", october, 0), ("December", both, gap)):
        print(day, flush=True)
        asked, said = walk(d, first, {"trees": trees, "pretrained": pretrained})
        said["together"] = (said["trees"] + said["pretrained"]) / 2
        r[day] = {name: {**more_known(d["y"][asked], d["coin"][asked], said["trees"], s), "best": best(d["made"][asked], s)} for name, s in said.items()}
        r[day]["everybody"] = round(float(d["made"][asked].mean()), 1)
        kept |= {f"{day}_{k}": v for k, v in {**said, "y": d["y"][asked], "made": d["made"][asked], "coin": d["coin"][asked]}.items()}
        for name, v in r[day].items():
            if name != "everybody":
                print(f"{day:9}{name:11} knows {v['with']:5.2f}% (difference to the trees {v['low']:+.2f} to {v['high']:+.2f}), the best moments made {v['best']}, all of them {r[day]['everybody']}%", flush=True)
    print("together they're better" if verdict(r) else "together they aren't better")
    KEPT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(KEPT, **kept)
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
