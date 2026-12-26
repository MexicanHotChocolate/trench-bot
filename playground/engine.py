"""Plays a rule through recorded coins, trade by trade. The rule only ever sees the past, pays all fees, and its orders arrive late like everybody else's."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
COINS = HERE.parent / "radar" / "coins.npz"
SLOT_S = 0.216  # a block
DELAY = 2  # blocks until an order is in
FEE, NETWORK = 0.0125, 0.0005  # share of every trade, and SOL for every transaction
BET = 0.1  # SOL
K, START_SOL, PER_PERCENT = 32_190.0, 30.0, 0.85005  # the curve: SOL times millions of tokens
FIRST = 8  # coins with fewer trades were not stored, so a rule must not act before: it would know that the coin lives on
NEWER = 1_798_042_800  # coins launched after this are the test
BETS, PROOF = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5), 100.0  # the gamblers, like in trainer/paper_ledger.py

Rule = Callable[["Coin"], Any]


class RuleError(Exception):
    """Said to the user as it is."""


@dataclass(frozen=True)
class Recent:
    buys: int
    sells: int
    sol: float  # what went in minus what came out


class Coin:
    """What your rule gets to see: everything about the coin up to this trade."""

    def __init__(self) -> None:
        self.trades = 0  # so far
        self.age = 0.0  # seconds since the launch
        self.progress = 0.0  # how full the curve is, in %. At 100 the coin graduates
        self.price = 1.0  # 1 = the price right after the creator's own purchase
        self.wallets = 0  # that ever traded it
        self.sellers = 0  # wallets that have ever sold
        self.came_back = 0  # wallets that bought a second time
        self.creator_sol = 0.0  # what the creator put in with the launch
        self.creator_sold = False
        self.last_sol = 0.0  # the trade that just happened, below zero for a sale
        self.chance = 0.0  # what the crash radar thinks now, 0 to 1
        self.highest = 0.0  # the most it ever thought about this coin
        self.holding = False
        self.held = 0.0  # seconds since you bought
        self.memory: dict[str, Any] = {}  # yours, for whatever you want to remember about this coin
        self._x, self._tokens, self._bought = START_SOL, 0.0, 0.0
        self._times: list[float] = []
        self._buys, self._sells, self._sol = [0], [0], [0.0]

    @property
    def profit(self) -> float:
        """In %, if you could sell right now, with all fees."""
        return _result(self._x, self._tokens) if self.holding else 0.0

    def recent(self, seconds: float) -> Recent:
        """What happened in the last seconds."""
        k = bisect_left(self._times, self.age - seconds)
        return Recent(self._buys[-1] - self._buys[k], self._sells[-1] - self._sells[k], self._sol[-1] - self._sol[k])


@dataclass(frozen=True)
class Trade:
    coin: int
    bought: float  # seconds after the launch
    sold: float
    result: float  # % of the bet, all fees paid
    crashed: bool  # it was still in when one person sold everything


def _buy(x: float) -> float:
    """Millions of tokens for one bet."""
    return K / x - K / (x + BET / (1 + FEE))


def _result(x: float, tokens: float) -> float:
    after = x + BET / (1 + FEE)  # our own SOL is still in the curve
    back = after - K / (K / after + tokens)
    return 100 * ((back * (1 - FEE) - NETWORK) / (BET + NETWORK) - 1)


@cache
def recordings(path: Path = COINS) -> list[dict[str, Any]]:
    """The coins that were recorded from their launch, oldest first."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    with np.load(HERE / "radar.npz") as z:
        stops, chances = np.cumsum(z["trades"]), z["chance"]
        said = {int(c): chances[stop - n:stop] / 10_000 for c, stop, n in zip(z["coin"], stops, z["trades"], strict=True)}
    out, stops = [], np.cumsum(d["trades"])
    for i in np.flatnonzero(d["from_birth"]):
        a = slice(int(stops[i] - d["trades"][i]), int(stops[i]))
        chance = said.get(int(i), np.zeros(0))
        n = int(d["trades"][i])
        out.append({"number": int(i), "start": int(d["start"][i]), "slot": np.cumsum(d["gap"][a].astype(np.int64)).tolist(), "wallet": d["wallet"][a].tolist(), "sol": d["sol"][a].astype(float).tolist(),
                    "progress": (d["progress"][a] / 100).tolist(), "chance": np.r_[chance, np.full(n - len(chance), chance[-1] if len(chance) else 0.0)].tolist(), "crash": int(d["before"][i]) if d["crash"][i] else None})
    return sorted(out, key=lambda c: c["start"])


def play(rule: Rule, record: dict[str, Any], delay: int = DELAY) -> Trade | None:
    """One coin, at most one trade in it."""
    coin, slots, first = Coin(), record["slot"], record["slot"][0]
    bought: dict[int, int] = {}
    sold: set[int] = set()
    seen: set[int] = set()
    waiting, due, entered, start = "", -1, 0.0, None
    last = len(slots) - 1

    def done(k: int) -> Trade:
        return Trade(record["number"], entered, (slots[k] - first) * SLOT_S, _result(START_SOL + PER_PERCENT * record["progress"][k], coin._tokens), record["crash"] is not None and k >= record["crash"])

    for k, (slot, wallet, sol, progress, chance) in enumerate(zip(slots, record["wallet"], record["sol"], record["progress"], record["chance"], strict=True)):
        x = START_SOL + PER_PERCENT * progress
        start = start or x
        coin.trades, coin.age, coin.progress, coin.price, coin.last_sol, coin._x = k + 1, (slot - first) * SLOT_S, progress, (x / start) ** 2, sol, x
        coin.chance, coin.highest = chance, max(coin.highest, chance)
        if sol > 0:
            bought[wallet] = bought.get(wallet, 0) + 1
            coin.came_back += bought[wallet] == 2
        elif wallet not in sold:
            sold.add(wallet)
            coin.sellers = len(sold)
            coin.creator_sold |= wallet == 0
        seen.add(wallet)
        coin.wallets = len(seen)
        if k == 0:
            coin.creator_sol = max(0.0, sol)
        coin._times.append(coin.age)
        coin._buys.append(coin._buys[-1] + (sol > 0))
        coin._sells.append(coin._sells[-1] + (sol <= 0))
        coin._sol.append(coin._sol[-1] + sol)
        if waiting:
            if k < due:
                continue
            if waiting == "sell":
                return done(k)
            coin.holding, coin._tokens, coin._bought, entered, waiting = True, _buy(x), coin.age, coin.age, ""
        coin.held = coin.age - coin._bought if coin.holding else 0.0
        if k + 1 < FIRST:
            continue
        said = rule(coin)
        if said not in (None, "buy", "sell"):
            raise RuleError(f'A rule returns "buy", "sell" or nothing, this one returned {said!r}.')
        if said == ("sell" if coin.holding else "buy"):
            due = bisect_right(slots, slot + delay) - 1  # everybody who trades in these blocks comes before us
            if due == k:  # nobody did
                if said == "sell":
                    return done(k)
                coin.holding, coin._tokens, coin._bought, entered = True, _buy(x), coin.age, coin.age
            else:
                waiting = said
    return done(last) if coin.holding else None  # still in at the end: sold at the last price anybody paid


def gamblers(results: Sequence[float]) -> float:
    """What gamblers have made of 1 by betting on this rule, trade after trade. Without a real edge they reach 100 at most once in 100 times, however often
    one looks (Ville's inequality)."""
    logs = [0.0] * len(BETS)
    for r in results:
        logs = [log + math.log(max(1e-9, 1.0 + bet * r / 100.0)) for log, bet in zip(logs, BETS, strict=True)]
    return sum(math.exp(min(log, 50.0)) for log in logs) / len(logs)


@dataclass(frozen=True)
class Score:
    coins: int
    trades: int
    won: float
    average: float
    typical: float
    total: float  # SOL
    low: float  # 95% range of the average
    high: float
    without_best: float
    crashed: int
    money: float  # what the gamblers have


def score(trades: list[Trade], coins: int) -> Score:
    r = np.array([t.result for t in trades])
    if not len(r):
        return Score(coins, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 1.0)
    draws = r[np.random.default_rng(0).integers(0, len(r), (2000, len(r)))].mean(1)
    return Score(coins, len(r), float((r > 0).mean()), float(r.mean()), float(np.median(r)), float(r.sum() / 100 * (BET + NETWORK)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)),
                 float(np.sort(r)[:-1].mean()) if len(r) > 1 else 0.0, sum(t.crashed for t in trades), gamblers(r.tolist()))


def test(rule: Rule, delay: int = DELAY) -> tuple[Score, Score, list[Trade]]:
    """(older coins, newer coins, all trades)"""
    old: list[Trade] = []
    new: list[Trade] = []
    counts = [0, 0]
    for record in recordings():
        newer = record["start"] >= NEWER
        counts[newer] += 1
        if (t := play(rule, record, delay)) is not None:
            (new if newer else old).append(t)
    return score(old, counts[0]), score(new, counts[1]), old + new
