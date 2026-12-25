"""How good is the radar on a recipe it has never seen?

The crashes follow a few recipes. They were sorted by hand after looking at all of them, by the creator's purchase and the typical purchase of the other
wallets: A (about 18 SOL and 0.2), B (22 and 0.15), C (17 and 0.014) and D (6 and 0.3, only in the newer coins). One recipe at a time is taken out of the
older coins, single nets learn from the rest, and are judged on crashes of exactly that recipe. For D nothing has to be taken out, so those nets also show
how well A, B and C work when they are in the training. Crashes not recorded from the launch are left out everywhere, because their recipe can't be told.

Two scores: on the older crashes of the recipe (against a fifth of the older normal coins, kept away from learning), and on the newer ones. Which way of
learning the radar uses was decided by the first score only.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paper.experiments.common import coins, keep
from paper.experiments.lab import Settings, teach
from radar.disguise import new_recipes, vaccine
from radar.model import Transformer
from radar.train import MOMENTS, Coin, moment, ranking, scores

NAMES = {"A": "about 18 SOL, others 0.2", "B": "about 22 SOL, others 0.15", "C": "about 17 SOL, others 0.014", "D": "about 6 SOL, others 0.3"}
WAYS = ("as it is", "disguises", "disguises and new recipes")


def recipe(c: Coin) -> str:
    raw = c["raw"][:30]
    creator = raw[(raw[:, 0] > 0) & (raw[:, 3] == 2), 1].sum()
    typical = np.median(c["raw"][(c["raw"][:, 0] > 0) & (c["raw"][:, 3] < 2), 1])
    return "D" if creator < 10 else "C" if typical < 0.05 else "B" if creator > 20.5 else "A"


def run(job: tuple[str, str, int]) -> tuple[str, str, float, dict[str, float]]:
    left_out, way, seed = job
    old, new = coins()
    rng = np.random.default_rng(seed)
    aside = {c["row"] for c in old if not c["crash"] and rng.random() < 0.2}
    learn = [c for c in old if c["row"] not in aside and not (c["crash"] and (not c["born"] or recipe(c) == left_out))]
    extra = [] if way == WAYS[0] else vaccine(learn, rng, copies=6 if way == WAYS[1] else 3)
    if way == WAYS[2]:
        extra += new_recipes(learn, rng)
    net = teach(learn + extra, seed, Settings())
    older = [c for c in old if c["born"] and (c["row"] in aside or c["crash"] and recipe(c) == left_out)]
    return left_out, way, judge(net, older), {k: judge(net, [c for c in new if not c["crash"] or recipe(c) == k]) for k in (NAMES if left_out == "D" else (left_out,))}


def judge(net: Transformer, test: list[Coin]) -> float:
    """Mean score after 15, 30 and 60 trades."""
    out = []
    for _, trades, progress in MOMENTS[:3]:
        group, at = moment(test, trades, progress)
        truth = np.array([c["crash"] for c in group])
        out.append(ranking(truth, scores([net], group, at)) if truth.any() else float("nan"))
    return float(np.mean(out))


def main() -> None:
    old, new = coins()
    count = {k: [sum(c["crash"] and c["born"] and recipe(c) == k for c in group) for group in (old, new)] for k in NAMES}
    print("crashes by recipe (older, newer):", count, flush=True)
    jobs = [(k, w, s) for s in (1, 2) for w in WAYS for k in NAMES]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(run, jobs))
    result = {"count": count, "left_out": {}}
    for w in WAYS:
        table = {k: [float(np.mean([f[2] for f in found if f[0] == k and f[1] == w])), float(np.mean([f[3][k] for f in found if f[0] == k and f[1] == w]))] for k in NAMES}
        result["left_out"][w] = table
        print(f"{w:26} older crashes of the unknown recipe " + ", ".join(f"{k} {table[k][0]:.3f}" for k in "ABC") + f" (mean {np.mean([table[k][0] for k in 'ABC']):.3f}) | newer " + ", ".join(f"{k} {v[1]:.3f}" for k, v in table.items()), flush=True)
    result["known"] = {k: float(np.mean([f[3][k] for f in found if f[0] == "D" and f[1] == WAYS[0]])) for k in "ABC"}
    print("newer crashes when their recipe was in the training: " + ", ".join(f"{k} {v:.3f}" for k, v in result["known"].items()))
    keep("recipes", result)


if __name__ == "__main__":
    sys.exit(main())
