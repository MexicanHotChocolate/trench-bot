"""Crashes the radar has never seen: disguised ones, and ones done after a new recipe. For experiments, and to vaccinate the radar if it's needed.

The recorded crashes follow only a few recipes (how much the creator buys, how much the other wallets buy, how fast), and a model that memorises those
numbers is blind to the next one. ``restyle`` invents new recipes: the person's purchases get larger or smaller, everything gets faster or slower, and the
curve is worked out again. Normal coins get the same treatment, so the change itself gives nothing away.

A share of their own trades gets the amount, pause and program of random trades from normal coins (purchases for purchases, sales for sales, about as
early). A radar that learns from such versions too can't lean on habits that are easy to change (paper/experiments/disguise.py and vaccine.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from radar.events import tokens

BUY, SOL, GAP, PROGRESS, AGE, APP = 0, 1, 2, 5, 6, 9  # columns of a raw trade
CURVE_SOL = 85.0  # what fills the curve
CREATOR_X, WALLETS_X, TEMPO_X = (0.25, 1.6), (0.2, 3.0), (0.4, 2.5)  # new recipes: how much larger or smaller the amounts and pauses get
COPIES, SHARES = 6, (0.1, 0.7)  # disguised versions of every crash to learn from, and how much of it is disguised
Pools = dict[tuple[bool, int], np.ndarray]


def _when(i: int) -> int:
    return min(5, int(np.log2(i + 1)) // 2)


def pools(normal: Sequence[dict[str, Any]]) -> Pools:
    """Amounts, pauses and programs of normal trades: purchases and sales apart, and by how early they came."""
    found: dict[tuple[bool, int], list[np.ndarray]] = {}
    for c in normal:
        for i, trade in enumerate(c["raw"]):
            found.setdefault((bool(trade[BUY]), _when(i)), []).append(trade[[SOL, GAP, APP]])
    return {k: np.array(v) for k, v in found.items()}


def disguise(coin: dict[str, Any], normal: Pools, share: float, rng: np.random.Generator) -> dict[str, Any]:
    """The same crash with about this share of the person's own trades (the creator's included) made to look normal."""
    raw = coin["raw"].copy()
    own = (coin["crew"] > 0) | (coin["wallet"] == 0)
    for i in np.flatnonzero(own & (rng.random(len(raw)) < share)):
        pool = normal.get((bool(raw[i, BUY]), _when(i)))
        if pool is not None:
            raw[i, [SOL, GAP, APP]] = pool[rng.integers(0, len(pool))]
    raw[0, GAP] = coin["raw"][0, GAP]  # nothing comes before the launch, so a pause there would give the disguise away
    raw[:, AGE] = np.cumsum(raw[:, GAP])
    return {**coin, "raw": raw, "ids": tokens(raw)}


def restyle(coin: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """The same coin after another recipe. In a crash coin only the person's own amounts change, in a normal coin everybody's."""

    def factor(limits: tuple[float, float]) -> float:
        return float(np.exp(rng.uniform(*np.log(limits))))

    raw, creator = coin["raw"].copy(), coin["wallet"] == 0
    own = (coin["crew"] > 0) & ~creator if coin["crash"] else ~creator
    amount = raw[:, SOL] * np.where(creator, factor(CREATOR_X), np.where(own, factor(WALLETS_X), 1.0))
    moved = np.cumsum((amount - raw[:, SOL]) * np.where(raw[:, BUY] > 0, 1.0, -1.0))
    raw[:, PROGRESS] = np.clip(raw[:, PROGRESS] + 100.0 * moved / CURVE_SOL, 0.0, 99.0)
    raw[:, SOL], raw[:, GAP] = amount, np.floor(raw[:, GAP] * factor(TEMPO_X) + rng.random(len(raw)))
    raw[:, AGE] = np.cumsum(raw[:, GAP])
    return {**coin, "raw": raw, "ids": tokens(raw), "progress": raw[:, PROGRESS]}


def new_recipes(coins: Sequence[dict[str, Any]], rng: np.random.Generator, copies: int = 6, normal_share: float = 0.5) -> list[dict[str, Any]]:
    """Every crash after a few made-up recipes, and part of the normal coins changed the same way."""
    born = [c for c in coins if c["born"]]
    return [restyle(c, rng) for c in born if c["crash"] for _ in range(copies)] + [restyle(c, rng) for c in born if not c["crash"] and rng.random() < normal_share]


def vaccine(coins: Sequence[dict[str, Any]], rng: np.random.Generator, copies: int = COPIES) -> list[dict[str, Any]]:
    """Disguised versions of the crashes among these coins."""
    normal = pools([c for c in coins if c["born"] and not c["crash"]])
    return [disguise(c, normal, float(rng.uniform(*SHARES)), rng) for c in coins if c["born"] and c["crash"] for _ in range(copies)]
