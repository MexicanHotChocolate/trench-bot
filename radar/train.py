"""Trains the crash radar from radar/coins.npz and says honestly how good it is.  python -m radar.train  (about three minutes on a laptop, no GPU)

Learns only on coins born before 09:20 on 2026-12-23 and is judged on the coins after that. The settings below were chosen with the older coins alone.

Two halves: four small transformers that read the trades in order, and a linear one that only gets totals (wallets, sellers, SOL, speed). The older coins
are cut into four blocks of time. Each net learns on three of them and gives its opinion on the fourth, and how much each half counts is decided on
those opinions, so nothing is ever scored on coins it learned from.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # several nets learn side by side, one core each

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from radar.events import INPUTS, OUTPUTS, raw_trades, tokens
from radar.model import Adam, Shape, Transformer, sigmoid

HERE = Path(__file__).parent
SPLIT = 1_798_042_800  # 2026-12-23 09:20 in Denver
LENGTH, HEAD, WIDTH = 96, 16, 32  # it sees the first 16 trades of a coin and the last 80
FIRST = 8  # no opinion before this many trades
PRETRAIN, STEPS, DROP, DECAY, BLOCKS = 300, 200, 0.2, 0.1, 4
MOMENTS = (("after 15 trades", 15, 0), ("after 30 trades", 30, 0), ("after 60 trades", 60, 0), ("at 15% of the curve", 0, 15), ("at 25% of the curve", 0, 25))


def view(ids: np.ndarray) -> np.ndarray:
    """The part of a coin's trades the model sees: how it was launched, and what happens now."""
    return ids if len(ids) <= LENGTH else np.concatenate([ids[:HEAD], ids[len(ids) - LENGTH + HEAD:]])


def load(path: Path = HERE / "coins.npz") -> list[dict[str, Any]]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    coins, end = [], np.cumsum(d["trades"])
    for i, (stop, n) in enumerate(zip(end, d["trades"], strict=True)):
        a, b = stop - n, stop - n + d["before"][i]  # only what happened before the crash
        progress = d["progress"][a:b] / 100
        raw = raw_trades(d["wallet"][a:b], d["sol"][a:b], d["gap"][a:b], d["part"][a:b] / 1000, progress)
        coins.append({"raw": raw, "ids": tokens(raw), "progress": progress,
                      "crash": bool(d["crash"][i]), "born": bool(d["from_birth"][i]), "start": int(d["start"][i])})
    return [c for c in coins if len(c["ids"]) >= FIRST]


def batch(coins: list[dict[str, Any]], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids, real = np.zeros((len(coins), LENGTH, len(INPUTS)), int), np.zeros((len(coins), LENGTH), np.float32)
    weight = np.zeros_like(real)
    for row, coin in enumerate(coins):
        x = coin["ids"]
        x = x[:LENGTH] if len(x) <= LENGTH or rng.random() < 0.4 else view(x[:rng.integers(LENGTH, len(x) + 1)])
        ids[row, :len(x)], real[row, :len(x)] = x, 1
        weight[row, FIRST - 1:len(x)] = 1 / max(1, len(x) - FIRST + 1)
    return ids, real, np.array([c["crash"] for c in coins], np.float32), weight


def learn(job: tuple[int, list[dict[str, Any]], list[dict[str, Any]]]) -> dict[str, np.ndarray]:
    """First guess the next trade on every coin, then learn which coins crash."""
    seed, everything, labelled = job
    rng, net = np.random.default_rng(seed), Transformer(Shape(INPUTS, OUTPUTS, LENGTH, WIDTH), seed)
    opt = Adam(net.p, 3e-3)
    for i in range(PRETRAIN):
        *_, slopes = net.loss(*batch([everything[j] for j in rng.integers(0, len(everything), 24)], rng), drop=DROP, rng=rng, crash_share=0.0)
        opt.step(net.p, slopes, 3e-3 * min(1, (i + 1) / 50))
    crashed, fine = [c for c in labelled if c["crash"]], [c for c in labelled if not c["crash"]]
    opt = Adam(net.p, 1e-3, DECAY)
    for i in range(STEPS):
        picked = [crashed[j] for j in rng.integers(0, len(crashed), 8)] + [fine[j] for j in rng.integers(0, len(fine), 16)]
        *_, slopes = net.loss(*batch(picked, rng), drop=DROP, rng=rng, crash_share=1.0)
        opt.step(net.p, slopes, 1e-3 * min(1, (i + 1) / 30) * (1 - i / STEPS))
    return net.p


def scores(nets: list[Transformer], coins: list[dict[str, Any]], at: list[int]) -> np.ndarray:
    """The mean score of the nets for each coin after its first ``at`` trades."""
    out = np.zeros(len(coins))
    for a in range(0, len(coins), 48):
        group = [view(c["ids"][:n]) for c, n in zip(coins[a:a + 48], at[a:a + 48], strict=True)]
        ids = np.zeros((len(group), LENGTH, len(INPUTS)), int)
        for row, x in enumerate(group):
            ids[row, :len(x)] = x
        for net in nets:
            out[a:a + 48] += net.forward(ids)[1][np.arange(len(group)), [len(x) - 1 for x in group]] / len(nets)
    return out


def moment(coins: list[dict[str, Any]], trades: int, progress: float) -> tuple[list[dict[str, Any]], list[int]]:
    picked, at = [], []
    for c in coins:
        far = np.flatnonzero(c["progress"] >= progress)
        n = trades or (max(FIRST, int(far[0]) + 1) if len(far) else 0)
        if n and len(c["ids"]) >= n:
            picked.append(c)
            at.append(n)
    return picked, at


def ranking(crashed: np.ndarray, score: np.ndarray) -> float:
    """How often a coin that crashes scores higher than one that does not (0.5 = guessing, 1 = always)."""
    a, b = score[crashed], score[~crashed]
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


FACTS = ("progress", "age", "wallets", "share that sold", "creator bought", "creator's sales", "share of buys", "typical buy", "spread of buys", "same slot",
         "typical gap", "share of new wallets", "biggest trade", "share sold", "trades per wallet")
LOGS = np.array([1, 2, 4, 5, 7, 8, 10, 12, 14])  # facts that are read on a logarithmic scale


def facts(coin: dict[str, Any], n: int) -> np.ndarray:
    """What the linear half gets: totals after ``n`` trades, nothing about their order."""
    buy, sol, gap, who, part, progress, age, wallets, sellers = coin["raw"][:n].T
    bought, sold = sol[(buy > 0) & (who < 2)], part[buy < 1]
    x = np.array([progress[-1], age[-1], wallets[-1], sellers[-1] / wallets[-1], sol[(buy > 0) & (who == 2)].sum(), ((buy < 1) & (who == 2)).sum(), buy.mean(),
                  np.median(bought) if len(bought) else 0.0, bought.std() / max(1e-9, bought.mean()) if len(bought) else 0.0, (gap[1:] == 0).mean(),
                  np.median(gap[1:]), (who == 0).mean(), sol.max(), sold.mean() if len(sold) else 0.0, n / wallets[-1]], np.float64)
    x[LOGS] = np.log(x[LOGS] + 0.05)
    return x


def logistic(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Weights and, last, the constant (Newton's method)."""
    x, w = np.c_[x, np.ones(len(x))], np.zeros(x.shape[1] + 1)
    pull = np.r_[np.full(x.shape[1] - 1, ridge), 1e-9]
    for _ in range(30):
        p = sigmoid(x @ w)
        w = w - np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + np.diag(pull), x.T @ (p - y) + pull * w)
    return w


class Linear:
    def __init__(self, x: np.ndarray, y: np.ndarray, ridge: float = 3.0) -> None:
        self.mean, self.size = x.mean(0), x.std(0) + 1e-6
        self.w = logistic(self._even(x), y, ridge)

    def _even(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.size, -3, 3)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._even(x) @ self.w[:-1] + self.w[-1]


def examples(coins: list[dict[str, Any]]) -> list[tuple[list[dict[str, Any]], list[int], np.ndarray, np.ndarray]]:
    """(coins, trades seen, totals, crashed or not) for each of the moments."""
    out = []
    for _, trades, progress in MOMENTS:
        group, at = moment(coins, trades, progress)
        out.append((group, at, np.array([facts(c, n) for c, n in zip(group, at, strict=True)]), np.array([c["crash"] for c in group])))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", action="store_true", help="also score it on the newer coins, next to a random forest (needs scikit-learn)")
    judge, began = parser.parse_args().judge, time.time()
    coins = load()
    old = [c for c in coins if c["start"] < SPLIT]
    named = sorted((c for c in old if c["born"]), key=lambda c: c["start"])
    marks = [c["start"] for c in named if c["crash"]]
    edges = np.array([marks[len(marks) * k // BLOCKS] for k in range(1, BLOCKS)])
    for c in old:
        c["block"] = int(np.searchsorted(edges, c["start"], "right"))
    print(f"learning on {len(old)} coins, {len(marks)} of the {len(named)} seen from birth crash", flush=True)
    jobs = [(b, [c for c in old if c["block"] != b], [c for c in named if c["block"] != b]) for b in range(BLOCKS)]
    with ProcessPoolExecutor(BLOCKS) as pool:
        params = list(pool.map(learn, jobs))
    nets = []
    for p in params:
        nets.append(Transformer(Shape(INPUTS, OUTPUTS, LENGTH, WIDTH)))
        nets[-1].p = p

    groups, deep, wide, truth = examples(named), [], [], []
    for b in range(BLOCKS):
        x = np.concatenate([f[[c["block"] != b for c in g]] for g, _, f, _ in groups])
        y = np.concatenate([t[[c["block"] != b for c in g]] for g, _, _, t in groups])
        half = Linear(x, y)
        for g, at, f, t in groups:
            mine = [k for k, c in enumerate(g) if c["block"] == b]
            deep.append(scores([nets[b]], [g[k] for k in mine], [at[k] for k in mine]))
            wide.append(half(f[mine]))
            truth.append(t[mine])
    deep, wide, truth = np.concatenate(deep), np.concatenate(wide), np.concatenate(truth)
    mix = logistic(np.stack([deep, wide], -1), truth, 1.0)
    chance = sigmoid(np.stack([deep, wide], -1) @ mix[:2] + mix[2])
    levels = np.linspace(0.05, 0.9, 86)
    alarm = float(levels[np.argmax([(chance[truth] >= v).mean() - (chance[~truth] >= v).mean() for v in levels])])
    print(f"on held-out blocks of the older coins: nets {ranking(truth, deep):.3f}, linear {ranking(truth, wide):.3f}, both {ranking(truth, chance):.3f}; "
          f"alarm from {alarm:.0%}: catches {(chance[truth] >= alarm).mean():.0%} of the crashes, false on {(chance[~truth] >= alarm).mean():.0%} of the others")

    half = Linear(np.concatenate([f for _, _, f, _ in groups]), np.concatenate([t for *_, t in groups]))
    meta = {"nets": BLOCKS, "inputs": INPUTS, "outputs": OUTPUTS, "length": LENGTH, "head": HEAD, "width": WIDTH, "heads": 4, "layers": 2, "first": FIRST,
            "deep": float(mix[0]), "wide": float(mix[1]), "shift": float(mix[2]), "alarm": round(alarm, 2), "logs": LOGS.tolist(),
            "mean": half.mean.round(5).tolist(), "size": half.size.round(5).tolist(), "linear": half.w.round(5).tolist()}
    skip = tuple(f"out{i}" for i in range(len(OUTPUTS)))  # guessing the next trade was only needed to learn
    np.savez_compressed(HERE / "weights.npz", meta=json.dumps(meta), **{f"{n}_{k}": v.astype(np.float16) for n, net in enumerate(nets) for k, v in net.p.items() if not k.startswith(skip)})
    print(f"saved radar/weights.npz, {(HERE / 'weights.npz').stat().st_size / 1000:.0f} KB, after {time.time() - began:.0f} s")
    if judge:
        from radar.judge import report
        report(coins)


if __name__ == "__main__":
    main()
