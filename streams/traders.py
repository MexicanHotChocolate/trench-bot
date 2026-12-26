"""The trader book: what every trader made in every coin the bot heard completely, how they trade, and what copying them would have brought.

A trader's result in a coin is what the sales brought minus what the purchases cost, with the fee of 1.25% each way; what is left counts with what selling
it would bring at the end. Coins in which somebody sold more than we saw them buy do not count. The copy puts in 0.1 SOL after the trader's first purchase
and sells the same share whenever the trader sells. "Directly behind" is the next place in the same block: nobody can be faster than that. A block takes
about 0.2 seconds, and nothing on the chain is finer than its order, so there are no milliseconds to win.

The race is another way to copy: be in right behind somebody whom many bots follow, and sell to the slower ones 0.4 seconds later. ``race`` is what the first,
second and third place in that line would have brought. Wallets that always buy in the same block belong together (``Teams``): they buy in one package, and
nobody gets in between.

The bot adds a coin when it lets go of it (streams/universe.py). tools/trader_report.py reads the book. It stays on this PC.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

from radar.watch import MOST, Watch

logger = logging.getLogger("trench.traders")
FEE, TX, BET = 0.0125, 0.0005, 0.1  # of every trade; SOL for every transaction of the copy; SOL the copy puts in
START, SPAN, CURVE = 30.0, 85.005359056, 32.19e24  # the curve in SOL: virtual at the start and what it takes to fill it; SOL times tokens in base units
SOON = 2  # blocks behind for the realistic copy, 0.4 s
FILE_S = 60.0
KEEP_DAYS = 60
COLUMNS = ("coins", "won", "paid", "got", "roi", "copy_behind", "copy_soon", "copy_won", "jump", "log_paid", "log_age", "log_held", "sold", "roi_sq", "copy_sq",
           "raced", "race1", "race1_sq", "raced2", "race2", "raced3", "race3")


def known_traders(folder: Path, database: Path) -> dict[str, str]:
    """Address and name of traders known elsewhere: ``known_traders.txt`` in the data folder, one "address name" per line, and the lists the bot imports."""
    names: dict[str, str] = {}
    if database.exists():
        db = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
        try:
            names.update(db.execute("SELECT wallet_address, label FROM tracked_wallets WHERE discovery_source = 'cabalspy'"))
        except sqlite3.OperationalError:
            pass
        db.close()
    file = folder / "known_traders.txt"
    if file.exists():
        for line in file.read_text(encoding="utf-8").splitlines():
            address, _, name = line.strip().partition(" ")
            if name and address != "#":
                try:
                    names[str(Pubkey.from_string(address))] = name.strip()
                except ValueError:
                    logger.warning("known_traders.txt: %s is no address", address[:50])
    return names


def sale(tokens: float, vs: float, vt: float) -> float:
    return tokens * vs / (vt + tokens) * (1 - FEE)


class Teams:
    """Which wallets buy a coin for the first time in the same block, coin after coin. That is no coincidence and no copy bot, they are one."""

    def __init__(self, limit: int = 300_000) -> None:
        self.pairs: OrderedDict[tuple[Any, Any], int] = OrderedDict()
        self.coins: OrderedDict[Any, int] = OrderedDict()
        self.limit = limit

    def add(self, slot: Sequence[int], wallets: Sequence[Any], buy: Sequence[bool]) -> None:
        blocks: dict[int, list[Any]] = {}
        seen = set()
        for s, w, b in zip(slot, wallets, buy, strict=True):
            if b and w not in seen:
                seen.add(w)
                blocks.setdefault(int(s), []).append(w)
                self._count(self.coins, w)
        for together in blocks.values():
            if 1 < len(together) <= 40:
                for k, a in enumerate(together):
                    for b in together[k + 1:]:
                        self._count(self.pairs, (a, b) if a < b else (b, a))

    def _count(self, where: OrderedDict[Any, int], key: Any) -> None:
        where[key] = where.get(key, 0) + 1
        where.move_to_end(key)
        if len(where) > self.limit:
            where.popitem(last=False)

    def same(self, a: Any, b: Any) -> bool:
        times = self.pairs.get((a, b) if a < b else (b, a), 0)
        return times >= 2 and 2 * times >= min(self.coins.get(a, times), self.coins.get(b, times))


def _bought(vs: float, vt: float) -> float:
    net = BET * 1e9 / (1 + FEE)
    return net * vt / (vs + net)


def visits(slot: np.ndarray, who: np.ndarray, buy: np.ndarray, sol: np.ndarray, tok: np.ndarray, vs: np.ndarray, vt: np.ndarray, delays: Sequence[int] = (0, SOON),
           teams: Callable[[int, int], bool] | None = None) -> Iterator[dict[str, Any]]:
    """Every trader's visit to one coin, its trades in the order of the chain. Amounts in lamports and base units, ``vs`` and ``vt`` after each trade."""
    order = np.argsort(who, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(who[order]) != 0, True])
    after = {w: np.searchsorted(slot, slot + w, "right") - 1 for w in {*delays, SOON}}  # the last trade within so many blocks
    for s, e in zip(starts, starts[1:], strict=False):
        i = order[s:e]
        mine = buy[i]
        if not mine[0]:
            continue  # sells what we did not see it buy
        have = np.cumsum(np.where(mine, tok[i], -tok[i]))
        if have.min() < -1e-3 * tok[i][mine].sum():
            continue
        paid = sol[i][mine].sum() * (1 + FEE) / 1e9
        if paid <= 0:
            continue
        got = (sol[i][~mine].sum() * (1 - FEE) + sale(max(0.0, float(have[-1])), vs[-1], vt[-1])) / 1e9
        sold, first = i[~mine], i[0]
        share = (tok[i] / np.maximum(1.0, have + tok[i]))[~mine]  # of what the trader held at that moment
        copies = []
        for wait in delays:
            at = first if wait == 0 else after[wait][first]
            hold, back = _bought(vs[at], vt[at]), 0.0
            for k, part in zip(sold, share, strict=True):
                z = k if wait == 0 else after[wait][k]
                back += sale(hold * part, vs[z], vt[z]) / 1e9 - TX
                hold *= 1 - part
            copies.append(100 * ((back + sale(hold, vs[-1], vt[-1]) / 1e9) / (BET + TX) - 1))
        race: list[float] = []
        if teams is not None and first > 0:
            out = after[SOON][first]
            near = [j for j in range(max(0, first - 12), out + 1) if buy[j] and who[j] != who[first] and (j > first or slot[j] == slot[first])]
            if not any(teams(int(who[first]), int(who[j])) for j in near):
                line = [first, *dict.fromkeys(j for j in near if j > first)][:3]
                race = [100 * ((sale(_bought(vs[j], vt[j]), vs[out], vt[out]) / 1e9 - TX) / (BET + TX) - 1) for j in line]
        yield {"race": race, "who": int(who[first]), "first": int(slot[first]), "last": int(slot[i[-1]]), "paid": paid, "got": got, "age": int(slot[first] - slot[0]),
               "held": int(slot[sold[0]] - slot[first]) if len(sold) else -1, "copies": copies, "jump": 100 * ((vs[after[SOON][first]] / vs[first]) ** 2 - 1), "creator": first == 0}


def entry(v: dict[str, Any]) -> tuple[float, ...]:
    """One visit as a row of the book, in the order of COLUMNS. ``copies`` must be for (0, SOON)."""
    roi, held, (behind, soon) = 100 * (v["got"] / v["paid"] - 1), v["held"], v["copies"]
    n, (one, two, three) = len(v["race"]), (*v["race"], 0.0, 0.0, 0.0)[:3]
    return (1, roi > 0, v["paid"], v["got"], roi, behind, soon, soon > 0, v["jump"], math.log(v["paid"]), math.log1p(v["age"]), math.log1p(held) if held >= 0 else 0.0, held >= 0,
            roi**2, soon**2, n > 0, one, one**2, n > 1, two, n > 2, three)


class TraderBook:
    def __init__(self, path: Path) -> None:
        self.path, self.coins, self.since = path, [], time.time()
        self.teams = Teams()
        self.late = [0, 0]  # blocks that this PC heard trades after they were made: sum and number

    def heard(self, newest: int, slot: int) -> None:
        """A trade of block ``slot`` arrives while the chain is already at ``newest``."""
        if 0 <= newest - slot < 200:
            self.late[0] += newest - slot
            self.late[1] += 1

    def over(self, watch: Watch | None) -> bool:
        """The bot lets go of this coin."""
        if watch is None or not watch.whole or not 2 <= len(watch.heard) < MOST:
            return False
        watch.settle()
        self.coins.append(list(watch.heard))
        return True

    def due(self) -> bool:
        return bool(self.coins) and time.time() - self.since > FILE_S

    def take(self) -> list[list[tuple[Any, ...]]]:
        coins, self.coins, self.since = self.coins, [], time.time()
        return coins

    def write(self, coins: list[list[tuple[Any, ...]]], now: float | None = None) -> int:
        """Called in a thread. Adds these coins to today's page of every trader in them."""
        today, sums = int((time.time() if now is None else now) // 86400), {}
        for heard in coins:
            wallets, buy, sol, tok, slot, progress, _ = zip(*heard, strict=True)
            numbers: dict[bytes, int] = {}
            who = np.array([numbers.setdefault(w, len(numbers)) for w in wallets])
            vs = (START + SPAN * np.array(progress) / 100) * 1e9
            names = list(numbers)
            self.teams.add(slot, wallets, buy)
            for v in visits(np.array(slot, np.int64), who, np.array(buy, bool), np.array(sol, float) * 1e9, np.array(tok, float), vs, CURVE / vs, teams=lambda a, b, n=names: self.teams.same(n[a], n[b])):
                if not v["creator"]:  # the launch itself is no trade that anybody could copy
                    sums[names[v["who"]]] = np.add(sums.get(names[v["who"]], 0.0), entry(v))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute(f"CREATE TABLE IF NOT EXISTS traders (wallet BLOB, day INTEGER, {', '.join(f'{c} REAL' for c in COLUMNS)}, PRIMARY KEY (wallet, day)) WITHOUT ROWID")
            db.execute("CREATE TABLE IF NOT EXISTS speed (day INTEGER PRIMARY KEY, blocks INTEGER, trades INTEGER)")
            late, self.late = self.late, [0, 0]
            db.execute("INSERT INTO speed VALUES (?, ?, ?) ON CONFLICT (day) DO UPDATE SET blocks = blocks + excluded.blocks, trades = trades + excluded.trades", (today, *late))
            new_day = db.execute("SELECT 1 FROM traders WHERE day = ? LIMIT 1", (today,)).fetchone() is None
            db.executemany(f"INSERT INTO traders VALUES (?, ?{', ?' * len(COLUMNS)}) ON CONFLICT (wallet, day) DO UPDATE SET {', '.join(f'{c} = {c} + excluded.{c}' for c in COLUMNS)}",
                           [(w, today, *map(float, s)) for w, s in sums.items()])
            if new_day:  # most wallets are seen once and never again
                db.execute("DELETE FROM traders WHERE day < ? OR (day < ? AND wallet NOT IN (SELECT wallet FROM traders GROUP BY wallet HAVING sum(coins) >= 3))", (today - KEEP_DAYS, today - 2))
            db.commit()
        finally:
            db.close()
        return len(sums)
