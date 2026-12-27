"""What the bot remembers about everybody: how each wallet did in the coins before, who comes from where together, what a creator launched before, how the
whole market is doing right now, and who holds a coin and how much profit they're sitting on (if everybody is up 80%, somebody will sell soon).

The pilot used to look at one coin at a time. But the same people show up in coin after coin, and the bot hears all of them. This is fed with every trade of
every normal coin, in order. What it says about a coin only uses what happened before that moment, and never what the same wallets did in this very coin.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Hashable
from pathlib import Path

import numpy as np

NAMES = ("buyers seen before", "coins they traded", "traded 30 coins or more", "their results", "their best three", "good traders among them", "good traders who sold again", "came from the same coin", "seconds since they last bought",
         "creator's coins before", "how far those got", "creator's last crashed", "minutes since the creator's last", "launches a minute", "trades a second", "market in 30 seconds", "share of coins rising", "money coming in",
         "held by the biggest", "held by the top five", "holders", "share of buyers still in", "holders' profit", "holders in profit", "big holders' profit", "creator still holds", "price swings", "below the last minute's peak")
PEOPLE = 18  # the first ones need a memory of other coins, the rest is about who holds this one
CREATOR = (9, 10, 11, 12)  # and these are about whoever made it
FORGET_S = 2 * 86_400.0  # wallets that were not heard of for this long
GOOD_COINS, MOST_WALLETS = 4, 400_000


class Wallet:
    __slots__ = ("closed", "coins", "last", "last_coin", "result", "won")

    def __init__(self) -> None:
        self.coins = self.closed = self.won = 0
        self.result = 0.0  # what its finished coins made, as the sum of log(got / paid)
        self.last, self.last_coin = -1e18, None

    @property
    def average(self) -> float:
        """Careful with few coins: the first ones count little."""
        return self.result / (self.closed + 3)

    @property
    def good(self) -> bool:
        return self.closed >= GOOD_COINS and self.won * 2 >= self.closed and self.result > 0


class Coin:
    __slots__ = ("asked", "born", "bots", "buyers", "came", "creator", "crash", "good", "good_out", "held", "highest", "known", "last", "many", "path", "price", "sums", "top", "worth")

    def __init__(self, creator: Hashable, born: float) -> None:
        self.creator, self.born, self.last = creator, born, born
        self.held: dict[Hashable, list[float]] = {}  # wallet -> [paid, got, tokens]
        self.buyers = self.known = self.many = self.good = self.good_out = 0
        self.sums = [0.0, 0.0, 0.0, 0.0]  # log coins, weighted result, weight, log seconds since the last purchase
        self.top: list[float] = []
        self.came: Counter[Hashable] = Counter()
        self.highest, self.crash = 0.0, False
        self.price: float | None = None
        self.asked = born
        self.worth = 0.0  # the price right now: lamports per smallest unit
        self.path: deque[tuple[float, float]] = deque()  # (when, log price) of the last minute


class Memory:
    def __init__(self) -> None:
        self.wallets: dict[Hashable, Wallet] = {}
        self.coins: dict[Hashable, Coin] = {}
        self.creators: dict[Hashable, list[float]] = {}  # creator -> [coins, sum of how far they got, last crashed, when, open coin]
        self.launches: deque[float] = deque()
        self.trades: deque[float] = deque()
        self.moves: deque[tuple[float, float]] = deque()  # (when, change of a coin's price in about 30 seconds)
        self.flows: deque[tuple[float, float]] = deque()
        self.flow = 0.0
        self.now = 0.0

    # ------------------------------------------------------------------ hearing

    def launched(self, coin: Hashable, creator: Hashable, now: float) -> None:
        if coin not in self.coins:
            self.coins[coin] = Coin(creator, now)
            self.launches.append(now)
        else:  # the chain knows better who made it than whoever announced it
            self.coins[coin].creator = creator

    def traded(self, coin: Hashable, wallet: Hashable, bought: bool, sol: float, tokens: float, price: float, progress: float, now: float) -> None:
        self.now = now
        self.trades.append(now)
        c = self.coins.get(coin)
        if c is None:
            return
        self.flow += sol if bought else -sol
        self.flows.append((now, sol if bought else -sol))
        c.last, c.highest, c.worth = now, max(c.highest, progress), price
        c.path.append((now, math.log(max(1e-12, price))))
        while c.path[0][0] < now - 60.0:
            c.path.popleft()
        if c.price is None:
            c.price, c.asked = price, now
        elif now - c.asked >= 30.0:
            self.moves.append((now, math.log(max(1e-12, price) / max(1e-12, c.price))))
            c.price, c.asked = price, now
        mine = c.held.get(wallet)
        if bought:
            if mine is None:
                mine = c.held[wallet] = [0.0, 0.0, 0.0]
                self._meets(c, wallet, coin, sol, now)
            mine[0] += sol
            mine[2] += tokens
        elif mine is not None:
            mine[1] += sol
            mine[2] -= tokens
            if mine[2] <= 0.02 * tokens and mine[0] > 0:  # (nearly) everything is sold: that coin is over for this wallet
                self._finished(c, wallet, mine)

    def _meets(self, c: Coin, wallet: Hashable, coin: Hashable, sol: float, now: float) -> None:
        w = self.wallets.get(wallet)
        if w is None:
            w = self.wallets[wallet] = Wallet()
        c.buyers += 1
        if w.coins:
            c.known += 1
            c.sums[3] += math.log(1.0 + max(0.0, now - w.last))
            if w.last_coin is not None:
                c.came[w.last_coin] += 1
        c.sums[0] += math.log(1.0 + w.coins)
        c.many += w.coins >= 30
        if w.closed >= 2:
            weight = math.sqrt(sol)
            c.sums[1] += weight * w.average
            c.sums[2] += weight
            c.top = sorted([*c.top, w.average], reverse=True)[:3]
        c.good += w.good and wallet != c.creator
        w.coins, w.last, w.last_coin = w.coins + 1, now, coin

    def _finished(self, c: Coin, wallet: Hashable, mine: list[float]) -> None:
        w = self.wallets.get(wallet)
        if w is not None:
            c.good_out += w.good and wallet != c.creator
            made = math.log(max(0.05, mine[1] / mine[0]))
            w.closed, w.won, w.result = w.closed + 1, w.won + (made > 0.03), w.result + min(2.0, made)
        mine[0] = mine[1] = mine[2] = 0.0  # if it buys again, that's a new trade in the same coin

    def crashed(self, coin: Hashable) -> None:
        if (c := self.coins.get(coin)) is not None:
            c.crash = True

    def over(self, coin: Hashable) -> None:
        """Nobody trades it anymore. Whoever still holds it has lost what isn't back."""
        c = self.coins.pop(coin, None)
        if c is None:
            return
        for wallet, mine in c.held.items():
            if mine[0] > 0:
                self._finished(c, wallet, mine)
        old = self.creators.setdefault(c.creator, [0.0, 0.0, 0.0, 0.0])
        old[0], old[1], old[2], old[3] = old[0] + 1, old[1] + c.highest, float(c.crash), max(old[3], c.last)

    def save(self, path: Path) -> None:
        """A restart must not cost it its memory. Can run in a thread while the bot goes on listening."""
        people, makers = list(self.wallets.items()), list(self.creators.items())
        part = path.with_suffix(".part")
        path.parent.mkdir(parents=True, exist_ok=True)
        with part.open("wb") as f:
            np.savez_compressed(f, now=self.now, wallet=np.array([k for k, _ in people], "S32"), numbers=np.array([(w.coins, w.closed, w.won, w.result, w.last) for _, w in people], np.float64).reshape(-1, 5),
                                creator=np.array([k for k, _ in makers], "S32"), made=np.array([v for _, v in makers], np.float64).reshape(-1, 4))
        part.replace(path)

    @classmethod
    def load(cls, path: Path) -> Memory:
        """What was saved, or an empty one. Bytes that end in zeros come back complete."""
        m = cls()
        if not path.exists():
            return m
        with np.load(path) as z:
            m.now = float(z["now"])
            for k, (coins, closed, won, result, last) in zip(z["wallet"].tolist(), z["numbers"].tolist(), strict=True):
                w = m.wallets[k.ljust(32, b"\0")] = Wallet()
                w.coins, w.closed, w.won, w.result, w.last = int(coins), int(closed), int(won), result, last
            m.creators = {k.ljust(32, b"\0"): v for k, v in zip(z["creator"].tolist(), z["made"].tolist(), strict=True)}
        return m

    def tidy(self) -> None:
        """Forgets who was not heard of for two days. Called now and then."""
        if len(self.wallets) > MOST_WALLETS:
            edge = self.now - FORGET_S
            self.wallets = {k: w for k, w in self.wallets.items() if w.last >= edge}
        if len(self.wallets) > MOST_WALLETS:
            keep = sorted(self.wallets.items(), key=lambda kv: kv[1].last)[-MOST_WALLETS // 2:]
            self.wallets = dict(keep)

    # ------------------------------------------------------------------ telling

    @staticmethod
    def _holders(c: Coin, now: float) -> list[float]:
        nan = math.nan
        held = np.array(list(c.held.values()), np.float64).reshape(-1, 3)
        held = held[(held[:, 2] > 0) & (held[:, 0] > 0)]
        path = [p for t, p in c.path if t >= now - 60.0]
        swings = float(np.mean(np.abs(np.diff(path)))) if len(path) > 2 else nan
        fallen = path[-1] - max(path) if path else nan
        if not len(held):
            return [nan] * 8 + [swings, fallen]
        tokens = held[:, 2] / held[:, 2].sum()
        order = np.argsort(-tokens)[:5]
        profit = np.log(np.clip((held[:, 1] + held[:, 2] * c.worth * 1e-9) / held[:, 0], 0.05, 20.0))
        own = c.held.get(c.creator)
        return [float(tokens[order[0]]), float(tokens[order].sum()), math.log(len(held)), len(held) / max(1, c.buyers), float((profit * tokens).sum()), float(tokens[profit > 0.05].sum()), float(np.average(profit[order], weights=tokens[order])),
                max(0.0, own[2]) / held[:, 2].sum() if own else 0.0, swings, fallen]

    def about(self, coin: Hashable, now: float) -> np.ndarray:
        """The numbers called NAMES, for right now."""
        c = self.coins.get(coin)
        if c is None:
            return np.full(len(NAMES), np.nan)
        for line, back in ((self.launches, 300.0), (self.trades, 60.0)):
            while line and line[0] < now - back:
                line.popleft()
        while self.moves and self.moves[0][0] < now - 600.0:
            self.moves.popleft()
        while self.flows and self.flows[0][0] < now - 300.0:
            self.flow -= self.flows.popleft()[1]
        n, before = max(1, c.buyers), self.creators.get(c.creator)
        moves = [m for _, m in self.moves] if len(self.moves) >= 10 else None
        nan = math.nan
        return np.array([c.known / n, c.sums[0] / n, c.many / n, c.sums[1] / c.sums[2] if c.sums[2] > 0 else nan, sum(c.top) / len(c.top) if c.top else nan, c.good, c.good_out,
                         c.came.most_common(1)[0][1] / n if c.came else 0.0, c.sums[3] / c.known if c.known else nan,
                         before[0] if before else 0.0, before[1] / before[0] if before else nan, before[2] if before else nan, math.log(1.0 + max(0.0, now - before[3]) / 60.0) if before else nan,
                         len(self.launches) / 5.0, len(self.trades) / 60.0, float(np.mean(np.clip(moves, -2, 2))) if moves else nan, float(np.mean(np.array(moves) > 0)) if moves else nan, self.flow, *self._holders(c, now)], np.float64)
