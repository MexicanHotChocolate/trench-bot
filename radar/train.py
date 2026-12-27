"""Trains the crash radar and says honestly how good it is.  python -m radar.train  (a few minutes on a laptop, no GPU)

There are two radars. The first one learns only from my recordings (radar/coins.npz) before 09:20 on 2026-12-23. The second one also learns from October 15,
2026 (radar/october.npz, made from the free day of pumpdata.fun, CC BY 4.0, with tools/past_day.py) before 17:44 UTC. Both look at every coin, and the
higher warning counts (radar/predict.py). They're judged on what came later on both days. The settings below were chosen with the older coins alone.

Two halves: transformers that read the trades in order, and a linear one that only gets totals (wallets, sellers, SOL, speed). The coins to learn
from are cut into blocks of time. Each net learns on all blocks but one and gives its opinion on that one, and how much each half counts is decided
on those opinions, so nothing is ever scored on coins it learned from.

``fit`` does all of that for any set of coins. The bot uses it to retrain on the coins it collected itself (radar/grow.py).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # several nets learn side by side, one core each

import argparse
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from radar.disguise import new_recipes, vaccine
from radar.events import INPUTS, OUTPUTS, raw_trades, tokens
from radar.model import Adam, Shape, Transformer, sigmoid

HERE = Path(__file__).parent
SPLIT = 1_798_042_800  # 2026-12-23 09:20 in Denver
OCTOBER_SPLIT = 1_792_086_298  # 2026-10-15 17:44 UTC: two thirds of that day's crashes came before
LENGTH, HEAD, WIDTH, LAYERS = 96, 16, 64, 2  # it sees the first 16 trades of a coin and the last 80
FIRST = 8  # no opinion before this many trades
NO_APP = 255  # nobody wrote down which app these trades came from (tools/past_day.py)
PRETRAIN, STEPS, DROP, DECAY, BLOCKS = 600, 400, 0.2, 0.1, 4
CRASH, WALLET = 0, 1  # the questions: will this coin crash? does this trade's wallet belong to the person who will crash it?
APART_S = 6 * 3600.0  # nothing heard for so long: the next coin belongs to another day
LOUD = 0.05  # how loud a radar gets with normal coins: what only this share of them reaches on the newest day
EVEN = 1.0  # 1: every day counts the same, 0: every coin counts the same
SHARES = (1.0, 0.5)  # how much each question counts while learning
SUSPECT = 0.32  # a wallet with this score is marked as one of the person's many: 3 of 4 marks were right on the older coins (paper/experiments/wallets.py)
VACCINATED = False  # also learn from crashes in disguise: worth it once people start to hide (paper/experiments/vaccine.py), until then it costs a little
HIDE_APP = 0.3  # this often it has to do without the trading program, which older recordings do not have
MOMENTS = (("after 15 trades", 15, 0), ("after 30 trades", 30, 0), ("after 60 trades", 60, 0), ("at 15% of the curve", 0, 15), ("at 25% of the curve", 0, 25))
Coin = dict[str, Any]


def seen(trades: int) -> np.ndarray:
    """Which trades the model looks at: how the coin was launched, and what happens now."""
    return np.arange(trades) if trades <= LENGTH else np.r_[np.arange(HEAD), np.arange(trades - LENGTH + HEAD, trades)]


def load(path: Path = HERE / "coins.npz") -> list[Coin]:
    with np.load(path) as z:
        return unpack({k: z[k] for k in z.files})


def to_learn() -> list[Coin]:
    """The older part of both days."""
    return [c for c in load(HERE / "october.npz") if c["start"] < OCTOBER_SPLIT] + [c for c in load() if c["start"] < SPLIT]


def never_seen() -> dict[str, list[Coin]]:
    """The newer part of both days: nothing was ever chosen with these."""
    return {"my newer recordings": [c for c in load() if c["start"] >= SPLIT and c["born"]], "the end of October 15": [c for c in load(HERE / "october.npz") if c["start"] >= OCTOBER_SPLIT]}


def many_steps(crashes: int) -> int:
    """More examples are worth more practice."""
    return int(STEPS * min(2.5, max(1.0, crashes / 100)))


def unpack(d: dict[str, np.ndarray]) -> list[Coin]:
    """One entry per coin, with its trades before the crash and, for a coin that crashed, whose wallet made each of them."""
    coins, stops = [], np.cumsum(d["trades"])
    for i, (stop, n) in enumerate(zip(stops, d["trades"], strict=True)):
        a, b = stop - n, stop - n + d["before"][i]
        if b - a < FIRST:
            continue
        wallet, progress = d["wallet"][a:b], d["progress"][a:b] / 100
        app = d["app"][a:b]
        raw = raw_trades(wallet, d["sol"][a:b], d["gap"][a:b], d["part"][a:b] / 1000, progress, np.where(app == NO_APP, 0, app))
        crew = np.zeros(b - a, np.float32)
        if d["crash"][i]:
            later = np.flatnonzero(d["gap"][b + 1:stop] > 0)  # everybody who sold in the block of the crash
            end = b + 1 + int(later[0]) if len(later) else stop
            crew = np.isin(wallet, d["wallet"][b:end][d["sol"][b:end] < 0]).astype(np.float32)
        coins.append({"raw": raw, "ids": tokens(raw), "progress": progress, "wallet": wallet.astype(int), "crew": crew, "crash": bool(d["crash"][i]),
                      "born": bool(d["from_birth"][i]), "start": int(d["start"][i]), "row": i})
    return coins


def batch(coins: Sequence[Coin], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    views = []
    for coin in coins:
        n = len(coin["ids"])
        views.append(np.arange(min(n, LENGTH)) if n <= LENGTH or rng.random() < 0.4 else seen(int(rng.integers(LENGTH, n + 1))))
    size = (len(coins), max(len(v) for v in views))
    ids, real = np.zeros((*size, len(INPUTS)), int), np.zeros(size, np.float32)
    truth, weight = np.zeros((*size, len(SHARES)), np.float32), np.zeros((*size, len(SHARES)), np.float32)
    for row, (coin, view) in enumerate(zip(coins, views, strict=True)):
        k = len(view)
        ids[row, :k], real[row, :k] = coin["ids"][view], 1
        if rng.random() < HIDE_APP:
            ids[row, :k, -1] = 0
        truth[row, :k, CRASH], weight[row, FIRST - 1:k, CRASH] = coin["crash"], 1 / max(1, k - FIRST + 1)
        truth[row, :k, WALLET], weight[row, 1:k, WALLET] = coin["crew"][view], (1.0 if coin["crash"] else 0.3) / k
    return ids, real, truth, weight


def days_of(starts: Sequence[int]) -> np.ndarray:
    """Which day each coin belongs to, as a number. A new day begins where nothing was heard for some hours."""
    order = np.argsort(starts, kind="stable")
    out = np.empty(len(order), int)
    out[order] = np.cumsum(np.diff(np.asarray(starts)[order], prepend=np.min(starts)) > APART_S)
    return out


def cut(named: Sequence[Coin]) -> list[list[int]]:
    """The blocks of time: [first coin, the three edges in between] for every day. Every day gets cut by itself, otherwise there would be a net that has
    never seen anything of a day with few crashes."""
    crashes = [c for c in named if c["crash"]]
    day = days_of([c["start"] for c in named])
    out: list[list[int]] = []
    for d in range(int(day.max()) + 1):
        own = [c["start"] for c, k in zip(named, day, strict=True) if k == d]
        marks = [c["start"] for c in crashes if own[0] <= c["start"] <= own[-1]]
        if len(marks) >= BLOCKS or not out:
            out.append([own[0], *(marks[len(marks) * k // BLOCKS] for k in range(1, BLOCKS))])
    return out


def block_of(start: float, blocks: Sequence[Sequence[int]]) -> int:
    """The block a coin is in, so also the one net that didn't learn from it."""
    day = [b for b in blocks if b[0] <= start][-1:] or blocks[:1]
    return int(np.searchsorted(day[0][1:], start, "right"))


def even(coins: Sequence[Coin], power: float = EVEN) -> np.ndarray | None:
    """How much every coin counts, so that a day with ten times more crashes doesn't drown the others. None if it's all one day."""
    day = days_of([c["start"] for c in coins])
    if day.max(initial=0) == 0 or power == 0:
        return None
    w = np.bincount(day)[day] ** -power
    return w / w.mean()


def _draw(rng: np.random.Generator, coins: list[Coin], weight: np.ndarray | None, many: int) -> list[Coin]:
    return [coins[j] for j in (rng.integers(0, len(coins), many) if weight is None else rng.choice(len(coins), many, p=weight / weight.sum()))]


def learn(job: tuple[Any, ...]) -> Transformer:
    """First guess the next trade on every coin, then learn to answer the questions. ``job``: seed, coins, steps, invent (see ``fit``)."""
    seed, coins, steps, invent = job
    if invent:
        rng = np.random.default_rng(seed + 1000)
        coins = coins + vaccine(coins, rng, copies=3) + new_recipes(coins, rng)
    elif VACCINATED:
        coins = coins + vaccine(coins, np.random.default_rng(seed + 1000))
    rng, net = np.random.default_rng(seed), Transformer(Shape(INPUTS, OUTPUTS, LENGTH, WIDTH, layers=LAYERS, questions=len(SHARES)), seed)
    opt = Adam(net.p)
    for i in range(PRETRAIN):
        *_, slopes = net.loss(*batch([coins[j] for j in rng.integers(0, len(coins), 24)], rng), (0.0,) * len(SHARES), drop=DROP, rng=rng)
        opt.step(net.p, slopes, 3e-3 * min(1, (i + 1) / 50))
    crashed, fine = [c for c in coins if c["born"] and c["crash"]], [c for c in coins if c["born"] and not c["crash"]]
    much, usual = even(crashed), even(fine)
    opt = Adam(net.p, DECAY)
    for i in range(steps):
        picked = _draw(rng, crashed, much, 8) + _draw(rng, fine, usual, 16)
        *_, slopes = net.loss(*batch(picked, rng), SHARES, drop=DROP, rng=rng)
        opt.step(net.p, slopes, 1e-3 * min(1, (i + 1) / 30) * (1 - i / steps))
    return net


def scores(nets: Sequence[Transformer], coins: Sequence[Coin], at: Sequence[int], question: int = CRASH) -> np.ndarray:
    """The mean score of the nets for each coin after its first ``at`` trades."""
    out, order = np.zeros(len(coins)), np.argsort(at, kind="stable")
    for a in range(0, len(coins), 48):  # coins of similar length together
        group = order[a:a + 48]
        views = [seen(at[j]) for j in group]
        ids = np.zeros((len(group), max(len(v) for v in views), len(INPUTS)), int)
        for row, (j, view) in enumerate(zip(group, views, strict=True)):
            ids[row, :len(view)] = coins[j]["ids"][view]
        for net in nets:
            out[group] += net.forward(ids)[1][np.arange(len(group)), [len(v) - 1 for v in views], question] / len(nets)
    return out


def moment(coins: Sequence[Coin], trades: int, progress: float) -> tuple[list[Coin], list[int]]:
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


def facts(coin: Coin, n: int) -> np.ndarray:
    """What the linear half gets: totals after ``n`` trades, nothing about their order."""
    buy, sol, gap, who, part, progress, age, wallets, sellers, _app = coin["raw"][:n].T
    bought, sold = sol[(buy > 0) & (who < 2)], part[buy < 1]
    x = np.array([progress[-1], age[-1], wallets[-1], sellers[-1] / wallets[-1], sol[(buy > 0) & (who == 2)].sum(), ((buy < 1) & (who == 2)).sum(), buy.mean(),
                  np.median(bought) if len(bought) else 0.0, bought.std() / max(1e-9, bought.mean()) if len(bought) else 0.0, (gap[1:] == 0).mean(),
                  np.median(gap[1:]), (who == 0).mean(), sol.max(), sold.mean() if len(sold) else 0.0, n / wallets[-1]], np.float64)
    x[LOGS] = np.log(x[LOGS] + 0.05)
    return x


def logistic(x: np.ndarray, y: np.ndarray, ridge: float, counts: np.ndarray | None = None) -> np.ndarray:
    """Weights and, last, the constant (Newton's method). ``counts``: how much every row counts, all the same if nothing is given."""
    x, w = np.c_[x, np.ones(len(x))], np.zeros(x.shape[1] + 1)
    c = np.ones(len(x)) if counts is None else counts
    pull = np.r_[np.full(x.shape[1] - 1, ridge), 1e-9]
    for _ in range(30):
        p = sigmoid(x @ w)
        w = w - np.linalg.solve((x * (c * p * (1 - p))[:, None]).T @ x + np.diag(pull), x.T @ (c * (p - y)) + pull * w)
    return w


class Linear:
    def __init__(self, x: np.ndarray, y: np.ndarray, counts: np.ndarray | None = None, ridge: float = 3.0) -> None:
        self.mean, self.size = x.mean(0), x.std(0) + 1e-6
        self.w = logistic(self._even(x), y, ridge, counts)

    def _even(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.size, -3, 3)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._even(x) @ self.w[:-1] + self.w[-1]


def examples(coins: Sequence[Coin]) -> list[tuple[list[Coin], list[int], np.ndarray, np.ndarray]]:
    """(coins, trades seen, totals, crashed or not) for each of the moments."""
    out = []
    for _, trades, progress in MOMENTS:
        group, at = moment(coins, trades, progress)
        out.append((group, at, np.array([facts(c, n) for c, n in zip(group, at, strict=True)]), np.array([c["crash"] for c in group])))
    return out


def _totals(groups: list[tuple[list[Coin], list[int], np.ndarray, np.ndarray]], wanted: Callable[[Coin], bool]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    kept = [np.array([wanted(c) for c in g], bool) for g, *_ in groups]
    coins = [c for (g, *_), keep in zip(groups, kept, strict=True) for c, k in zip(g, keep, strict=True) if k]
    return np.concatenate([f[k] for (_, _, f, _), k in zip(groups, kept, strict=True)]), np.concatenate([t[k] for (*_, t), k in zip(groups, kept, strict=True)]), even(coins)


def fit(coins: list[Coin], say: Callable[[str], None] = print, workers: int = BLOCKS, steps: int = STEPS,
        invent: bool = False) -> tuple[dict[str, Any], list[Transformer]]:
    """A finished radar from any coins with enough crashes among them: its settings and its nets. ``invent``: the nets also learn from crashes with made-up
    recipes and disguises, which helps with recipes they have never seen (paper/experiments/recipes.py)."""
    named = sorted((c for c in coins if c["born"]), key=lambda c: c["start"])
    many, blocks = sum(c["crash"] for c in named), cut(named)
    for c in coins:
        c["block"] = block_of(c["start"], blocks)
    say(f"learning on {len(coins)} coins from {len(blocks)} day{'s' if len(blocks) > 1 else ''}, {many} of the {len(named)} seen from birth crash")
    jobs = [(b, [c for c in coins if c["block"] != b], steps, invent) for b in range(BLOCKS)]
    with ProcessPoolExecutor(workers) as pool:
        nets = list(pool.map(learn, jobs))

    groups, deep, wide, truth, whose = examples(named), [], [], [], []
    for b in range(BLOCKS):
        hidden = examples(vaccine([c for c in named if c["block"] != b], np.random.default_rng(b), copies=2)) if VACCINATED else []
        half = Linear(*_totals([*groups, *hidden], lambda c, b=b: c["block"] != b))
        for g, at, f, t in groups:
            mine = [k for k, c in enumerate(g) if c["block"] == b]
            if mine:
                deep.append(scores([nets[b]], [g[k] for k in mine], [at[k] for k in mine]))
                wide.append(half(f[mine]))
                truth.append(t[mine])
                whose += [g[k] for k in mine]
    deep, wide, truth = np.concatenate(deep), np.concatenate(wide), np.concatenate(truth)
    mix = logistic(np.stack([deep, wide], -1), truth, 1.0, even(whose))
    said = np.stack([deep, wide], -1) @ mix[:2] + mix[2]
    chance = sigmoid(said)
    levels = np.linspace(0.05, 0.9, 86)
    alarm = float(levels[np.argmax([(chance[truth] >= v).mean() - (chance[~truth] >= v).mean() for v in levels])])
    day = days_of([c["start"] for c in whose])
    calm = said[~truth & (day == day.max())]
    held_out = {name: float(np.mean([ranking(truth[day == d], score[day == d]) for d in range(day.max() + 1) if 0 < truth[day == d].sum() < (day == d).sum()])) for name, score in (("nets", deep), ("totals", wide), ("both", chance))}
    say(f"on held-out blocks: nets {held_out['nets']:.3f}, linear {held_out['totals']:.3f}, both {held_out['both']:.3f}; alarm from {alarm:.0%}: catches "
        f"{(chance[truth] >= alarm).mean():.0%} of the crashes, false on {(chance[~truth] >= alarm).mean():.0%} of the others")
    hidden = examples(vaccine(named, np.random.default_rng(BLOCKS), copies=2)) if VACCINATED else []
    half = Linear(*_totals([*groups, *hidden], lambda c: True))
    meta = {"nets": BLOCKS, "inputs": INPUTS, "outputs": OUTPUTS, "length": LENGTH, "head": HEAD, "width": WIDTH, "heads": nets[0].shape.heads, "layers": LAYERS, "questions": len(SHARES), "first": FIRST,
            "deep": float(mix[0]), "wide": float(mix[1]), "shift": float(mix[2]), "alarm": round(alarm, 2), "suspect": SUSPECT, "logs": LOGS.tolist(),
            "mean": half.mean.round(5).tolist(), "size": half.size.round(5).tolist(), "linear": half.w.round(5).tolist(),
            "blocks": blocks, "coins": len(named), "crashes": many, "until": max(c["start"] for c in coins), "held_out": round(held_out["both"], 4), "loud": round(float(np.quantile(calm, 1 - LOUD)), 4)}
    return meta, nets


def save(path: Path, meta: dict[str, Any], nets: Sequence[Transformer]) -> None:
    skip = tuple(f"out{i}" for i in range(len(OUTPUTS)))  # guessing the next trade was only needed to learn
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("wb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), **{f"{n}_{k}": v.astype(np.float16) for n, net in enumerate(nets) for k, v in net.p.items() if not k.startswith(skip)})
    part.replace(path)  # the running bot must never read half a file


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from radar.guarantee import set_alarm
    from radar.predict import SECOND, SHIPPED, Radar

    began, both = time.time(), to_learn()
    first = [c for c in both if c["start"] > OCTOBER_SPLIT]
    (meta, nets), (its_meta, its_nets) = fit(first), fit(both, steps=many_steps(sum(c["crash"] and c["born"] for c in both)))
    its_meta["quieter"] = its_meta["loud"] - meta["loud"]  # it learned from more crashes and is louder in general, but only the coin should decide who warns
    its_meta["shift"] -= its_meta["quieter"]
    save(SECOND, its_meta, its_nets)
    print(f"both have learned after {time.time() - began:.0f} s, now the alarm", flush=True)
    meta = set_alarm(Radar({**meta, "second": True}, nets, Radar.load(SECOND)), never_seen()["my newer recordings"], workers=BLOCKS)
    print(f"alarm from {meta['alarm']:.0%}: at most {meta['promise']:.0%} of the normal coins ever set it off, going by {meta['promised_on']} newer ones")
    del meta["recent"]  # the last normal coins were from a quiet evening. The bot starts with the level of all of them until it has heard its own
    save(SHIPPED, meta, nets)
    print(f"saved {SHIPPED.name} and {SECOND.name} after {time.time() - began:.0f} s. How good they are:  python -m radar.judge")


if __name__ == "__main__":
    main()
