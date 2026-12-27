"""Plays a rule through recorded coins, trade by trade. The rule only ever sees the past, pays all fees, and its orders arrive late like everybody else's."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from luck.engine import PROOF, follow  # noqa: F401 (the command gets PROOF from here)

HERE = Path(__file__).parent
COINS = HERE.parent / "radar" / "coins.npz"
SLOT_S = 0.216  # a block
DELAY = 2  # blocks until an order is in
FEE, NETWORK = 0.0125, 0.0005  # share of every trade, and SOL for every transaction
BET = 0.1  # SOL
K, START_SOL, PER_PERCENT = 32_190.0, 30.0, 0.85005  # the curve: SOL times millions of tokens
FIRST = 8  # coins with fewer trades were not stored, so a rule must not act before: it would know that the coin lives on
NEWER = 1_798_042_800  # coins launched after this are the test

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
    launch: int = 0  # when the coin was launched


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


class Player:
    """One launch, trade by trade: what a rule sees, and what its orders really get. Recorded launches (play) and live ones (road/live.py) both go through
    here, so a rule can't behave differently when it counts. At most one trade per coin."""

    def __init__(self, rule: Rule, delay: int = DELAY) -> None:
        self.rule, self.delay, self.coin = rule, delay, Coin()
        self.waiting = ""  # "buy" or "sell" while an order is on its way
        self.due = 0  # the last block that still comes before it
        self.entered = 0.0
        self.result: float | None = None  # in %, once it has sold
        self._first = self._slot = 0
        self._start = 0.0
        self._asked = 0  # trades there were when the order went out
        self._bought: dict[int, int] = {}
        self._sold: set[int] = set()
        self._seen: set[int] = set()

    def trade(self, slot: int, wallet: int, sol: float, progress: float, chance: float | Callable[[], float] = 0.0) -> bool:
        """Somebody traded. ``wallet``: 0 is the coin's creator. ``sol``: below zero for a sale. True when our own trade in this coin is over."""
        if self.until(slot):
            return True
        c, x = self.coin, START_SOL + PER_PERCENT * progress
        if not c.trades:
            self._first, self._start = slot, x
            c.creator_sol = max(0.0, sol)
        self._slot = slot
        c.trades, c.age, c.progress, c.price, c.last_sol, c._x = c.trades + 1, (slot - self._first) * SLOT_S, progress, (x / self._start) ** 2, sol, x
        if sol > 0:
            self._bought[wallet] = self._bought.get(wallet, 0) + 1
            c.came_back += self._bought[wallet] == 2
        elif wallet not in self._sold:
            self._sold.add(wallet)
            c.sellers = len(self._sold)
            c.creator_sold |= wallet == 0
        self._seen.add(wallet)
        c.wallets = len(self._seen)
        c._times.append(c.age)
        c._buys.append(c._buys[-1] + (sol > 0))
        c._sells.append(c._sells[-1] + (sol <= 0))
        c._sol.append(c._sol[-1] + sol)
        c.chance = chance() if callable(chance) else chance
        c.highest = max(c.highest, c.chance)
        if not self.waiting:
            self._ask()
        return False

    def until(self, slot: int) -> bool:
        """Block ``slot`` has come, so orders that were due before it are in. Everybody who traded until then came first. True when our trade is over."""
        while self.waiting and slot > self.due:
            c, order, self.waiting = self.coin, self.waiting, ""
            if order == "sell":
                self.result = _result(c._x, c._tokens)
                return True
            c.holding, c._tokens, c._bought, self.entered = True, _buy(c._x), c.age, c.age
            if c.trades > self._asked:  # something has happened since the order went out
                self._ask()
        return False

    def end(self) -> None:
        """Nobody trades this coin anymore. If we're still in, we get the last price anybody paid."""
        if not self.until(1 << 62) and self.coin.holding:
            self.result = _result(self.coin._x, self.coin._tokens)

    def _ask(self) -> None:
        c = self.coin
        c.held = c.age - c._bought if c.holding else 0.0
        if c.trades < FIRST:
            return
        said = self.rule(c)
        if said not in (None, "buy", "sell"):
            raise RuleError(f'A rule returns "buy", "sell" or nothing, this one returned {said!r}.')
        if said == ("sell" if c.holding else "buy"):
            self.waiting, self.due, self._asked = said, self._slot + self.delay, c.trades


def play(rule: Rule, record: dict[str, Any], delay: int = DELAY) -> Trade | None:
    """One recorded coin, at most one trade in it."""
    player = Player(rule, delay)
    for trade in zip(record["slot"], record["wallet"], record["sol"], record["progress"], record["chance"], strict=True):
        if player.trade(*trade):
            break
    else:
        player.end()
    if player.result is None:
        return None
    coin = player.coin
    return Trade(record["number"], player.entered, coin.age, player.result, record["crash"] is not None and coin.trades > record["crash"], record["start"])


def gamblers(trades: Sequence[Trade]) -> float:
    """What gamblers have made of 1 by betting on every trade, with money that isn't in another one. Without a real edge they reach 100 at most once in 100
    times, however often one looks (luck/engine.py)."""
    return follow([t.result for t in trades], [t.launch + t.bought for t in trades], [t.launch + t.sold for t in trades])[0]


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
                 float(np.sort(r)[:-1].mean()) if len(r) > 1 else 0.0, sum(t.crashed for t in trades), gamblers(trades))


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
