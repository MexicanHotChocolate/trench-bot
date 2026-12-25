"""One net with any settings, for the experiments on the older coins. radar/train.py is the same thing with the settings that won."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

import radar.train as train
from radar.events import INPUTS, OUTPUTS
from radar.model import Adam, Shape, Transformer
from radar.train import Coin


@dataclass(frozen=True, slots=True)
class Settings:
    width: int = 64
    layers: int = 2
    guessing: int = 600  # steps of guessing the next trade, without labels
    steps: int = 400  # steps of learning to answer
    wallet_share: float = 0.5  # how much the question about the wallets counts
    drop: float = 0.2
    attention: bool = True  # off: every earlier trade counts the same, the net only averages
    place: bool = True  # off: the net is not told which trade came first


def guess_trades(net: Transformer, coins: Sequence[Coin], steps: int, rng: np.random.Generator, drop: float = 0.1, fade: float = 0.0, place: bool = True) -> None:
    """Only the next trade, no labels."""
    opt = Adam(net.p, 3e-3)
    for i in range(steps):
        *_, slopes = net.loss(*train.batch([coins[j] for j in rng.integers(0, len(coins), 24)], rng), (0.0, 0.0), drop=drop, rng=rng)
        opt.step(net.p, slopes, 3e-3 * min(1, (i + 1) / 50) * (1 - fade * i / steps))
        if not place:
            net.p["place"][:] = 0


def new_net(width: int, layers: int, seed: int) -> Transformer:
    return Transformer(Shape(INPUTS, OUTPUTS, train.LENGTH, width, layers=layers, questions=2), seed)


def teach(coins: Sequence[Coin], seed: int, s: Settings) -> Transformer:
    rng, net = np.random.default_rng(seed), new_net(s.width, s.layers, seed)
    if not s.attention:  # with these at zero every score is the same, and so are their slopes: they stay at zero
        for n in range(s.layers):
            net.p[f"{n}q"][:] = net.p[f"{n}k"][:] = 0
    if not s.place:
        net.p["place"][:] = 0
    guess_trades(net, coins, s.guessing, rng, s.drop, place=s.place)
    crashed, fine = [c for c in coins if c["born"] and c["crash"]], [c for c in coins if c["born"] and not c["crash"]]
    opt = Adam(net.p, 1e-3, train.DECAY)
    for i in range(s.steps):
        picked = [crashed[j] for j in rng.integers(0, len(crashed), 8)] + [fine[j] for j in rng.integers(0, len(fine), 16)]
        *_, slopes = net.loss(*train.batch(picked, rng), (1.0, s.wallet_share), drop=s.drop, rng=rng)
        opt.step(net.p, slopes, 1e-3 * min(1, (i + 1) / 30) * (1 - i / s.steps))
        if not s.place:
            net.p["place"][:] = 0
    return net


def crash_score(net: Transformer, held: Sequence[Coin]) -> list[float]:
    """At each of the five moments, on coins the net did not learn from."""
    out = []
    for _, trades, progress in train.MOMENTS:
        group, at = train.moment([c for c in held if c["born"]], trades, progress)
        out.append(train.ranking(np.array([c["crash"] for c in group]), train.scores([net], group, at)))
    return out
