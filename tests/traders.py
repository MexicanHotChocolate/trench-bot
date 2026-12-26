"""The trader book (streams/traders.py) and its report. Called by tests/offline_checks.py."""

from __future__ import annotations

import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

K, X0 = 32.19e24, 30e9


class _Coin:
    """A coin on the real curve, trade by trade. Amounts in lamports and base units."""

    def __init__(self) -> None:
        self.x, self.rows, self.has = X0, [], {}

    def buy(self, slot: int, who: str, sol: float) -> None:
        before = K / self.x
        self.x += sol * 1e9
        got = before - K / self.x
        self.has[who] = self.has.get(who, 0.0) + got
        self.rows.append((slot, who, True, sol * 1e9, got, self.x, K / self.x))

    def sell(self, slot: int, who: str, share: float = 1.0) -> float:
        tokens, before = self.has[who] * share, self.x
        self.has[who] -= tokens
        self.x = K / (K / self.x + tokens)
        self.rows.append((slot, who, False, before - self.x, tokens, self.x, K / self.x))
        return (before - self.x) / 1e9

    def arrays(self) -> tuple[list[np.ndarray], list[str]]:
        names = list(dict.fromkeys(r[1] for r in self.rows))
        columns = list(zip(*[(r[0], names.index(r[1]), *r[2:]) for r in self.rows], strict=True))
        return [np.array(c, k) for c, k in zip(columns, (np.int64, int, bool, float, float, float, float), strict=True)], names


def check_traders(check: Callable[[str, bool], None]) -> None:
    from radar.watch import Watch
    from streams.traders import BET, COLUMNS, FEE, TX, Teams, TraderBook, _bought, sale, visits
    from tools.trader_report import from_book, report, speed

    c = _Coin()
    c.buy(100, "creator", 2.0)
    c.buy(110, "good", 1.0)
    x_behind = c.x
    c.buy(111, "fan", 3.0)  # somebody who follows at once
    x_soon = c.x
    c.buy(140, "late", 5.0)
    half = c.sell(150, "good", 0.5)
    x_half = c.x
    rest = c.sell(160, "good")
    x_rest = c.x
    c.has["stranger"] = 1e12  # has tokens that we never saw it buy
    c.sell(170, "stranger")
    arrays, names = c.arrays()
    seen = {names[v["who"]]: v for v in visits(*arrays)}
    good = seen["good"]

    def by_hand(x_in: float) -> float:
        net = BET * 1e9 / (1 + FEE)
        tokens = net * (K / x_in) / (x_in + net)
        back = sum((tokens / 2) * x / (K / x + tokens / 2) * (1 - FEE) / 1e9 - TX for x in (x_half, x_rest))
        return 100 * (back / (BET + TX) - 1)

    check("trader book: what somebody made in a coin is what the sales brought minus the purchases, with fees, and strangers with unseen tokens do not count",
          abs(good["paid"] - 1.0125) < 1e-9 and abs(good["got"] - (half + rest) * (1 - FEE)) < 1e-6 and good["held"] == 40 and good["age"] == 10 and "stranger" not in seen and seen["late"]["held"] == -1)
    check("trader book: the copy buys behind the trader and sells the same shares, and the one who comes 0.4 seconds later pays for the jump",
          np.allclose(good["copies"], [by_hand(x_behind), by_hand(x_soon)], atol=1e-6) and good["copies"][1] < good["copies"][0] and abs(good["jump"] - 100 * ((x_soon / x_behind) ** 2 - 1)) < 1e-6)

    # the race: "good" bought in block 110, "fan" behind it in 111, and 0.4 seconds later is the end of block 112
    ends = (c.rows[2][5], c.rows[2][6])
    place = lambda x: 100 * ((sale(_bought(x, K / x), *ends) / 1e9 - TX) / (BET + TX) - 1)  # noqa: E731
    raced = {names[v["who"]]: v["race"] for v in visits(*arrays, teams=lambda _a, _b: False)}
    in_one = {names[v["who"]]: v["race"] for v in visits(*arrays, teams=lambda a, b: {names[a], names[b]} == {"good", "fan"})}
    teams = Teams()
    for coin in range(3):
        teams.add([5, 5, 5, 9], ["a", "b", f"x{coin}", "c"], [True] * 4)
    check("trader book: the first places behind somebody pay what the curve says, and nobody races against a team that buys in one package",
          np.allclose(raced["good"], [place(x_behind), place(x_soon)]) and raced["good"][0] > 0 > raced["good"][1] and in_one["good"] == [] and raced["creator"] == []
          and teams.same("a", "b") and teams.same("b", "a") and not teams.same("a", "c") and not teams.same("a", "x1"))

    from paper.experiments.race import result as in_line

    slot, _, bought, sol, tok, vs, _ = arrays
    alone, pushed = in_line(vs, sol, tok, bought, 1, 1), in_line(vs, sol, tok, bought, 1, 2)
    net = BET * 1e9 / (1 + FEE)
    tokens = K / x_behind - K / (x_behind + net)
    x = x_behind + net + sol[2]  # "fan" buys for 3 SOL behind us, on the curve that we have moved
    check("first in line: whoever buys behind us trades on the curve we have moved, and without them only the fees are lost",
          np.isclose(alone, 100 * ((BET / (1 + FEE) * (1 - FEE) - TX) / (BET + TX) - 1)) and np.isclose(pushed, 100 * (((x - K / (K / x + tokens)) * (1 - FEE) / 1e9 - TX) / (BET + TX) - 1)))

    ids = {n: bytes([k + 1]) * 32 for k, n in enumerate(names)}
    watch = Watch(ids["creator"], 99)
    for slot, who, buy, sol, tok, x, _ in c.rows:
        watch.trade(ids[who], buy, sol / 1e9, round(tok), slot, 100 * (x - X0) / 85_005_359_056)
    with tempfile.TemporaryDirectory() as folder:
        book = TraderBook(Path(folder) / "traders.sqlite3")
        refused = not book.over(watch)  # nobody has checked yet if trades are missing
        watch.whole = True
        taken = book.over(watch)
        noon = 20_000 * 86_400 + 43_200.0
        for newest in (103, 105, 90, 9999):  # 3 and 5 blocks late; a clock that is behind and nonsense do not count
            book.heard(newest, 100)
        book.write(book.take(), noon)
        late = speed(book.path)
        watch_again = [list(watch.heard)]
        book.write(watch_again, noon + 60)
        page = from_book(book.path)[20_000]
        one = next(s for s in page.values() if abs(s[2] - 2 * 1.0125) < 1e-6)
        book.write(watch_again, noon + 5 * 86_400)
        db = sqlite3.connect(book.path)
        kept = {d for (d,) in db.execute("SELECT DISTINCT day FROM traders")}
        db.close()
    check("trader book: the bot writes the same numbers from the trades it heard, adds up a day, leaves out the creator's launch and forgets who came only now and then",
          refused and taken and len(page) == 3 and one[0] == 2 and late == 4.0 and np.isclose(one[4], 2 * 100 * (good["got"] / good["paid"] - 1), rtol=1e-4) and np.isclose(one[6], 2 * good["copies"][1], atol=2e-2)
          and kept == {20_000, 20_005})

    def made_up(edge: float) -> dict[int, dict[str, np.ndarray]]:
        rng, pages = np.random.default_rng(3), {}
        for day in (1, 2):
            for n in range(400):
                roi = rng.normal(edge if n == 0 else 0.0, 60.0, 40)
                pages.setdefault(day, {})[f"trader{n}"] = np.array([40, (roi > 0).sum(), 40.0, 40.0 + roi.sum() / 100, roi.sum(), roi.sum(), roi.sum(), (roi > 0).sum(), 0, 0, 40, 40, 40, (roi**2).sum(), (roi**2).sum()] + [0] * (len(COLUMNS) - 15), float)
        return pages

    nobody, somebody = report(made_up(0.0), {}), report(made_up(80.0), {"trader0": "Real one"})
    check("trader report: out of 400 traders without any skill it names nobody, and it finds the one who has some",
          "None of them is better than the luckiest of 400" in nobody and "1 of them is better" in somebody and "Real one" in somebody and "still empty" in report({}, {}))


def _coins(habit: bool, many: int = 420) -> list[dict[str, Any]]:
    """Made-up coins on the real curve. In some of them a known trader comes, and their followers push the price up right after. With a ``habit`` that is
    always two seconds after somebody has bought for 3.5 SOL. Without one it is at any time, and such purchases happen in all coins alike."""
    from streams.traders import CURVE

    rng, out = np.random.default_rng(5), []
    for n in range(many):
        length, x = 60, 38e9
        slot = np.cumsum(rng.integers(1, 6, length)) + 1000
        size, buy, star = rng.uniform(0.05, 0.6, length), rng.random(length) < 0.52, np.zeros(length, np.uint8)
        signal, visited = int(rng.integers(12, 40)), n % 2 == 1 if habit else rng.random() < 0.5
        if visited or not habit:
            size[signal], buy[signal] = 3.5, True
        if visited:
            comes = int(np.searchsorted(slot, slot[signal] + 9)) if habit else int(rng.integers(8, 54))
            star[comes], buy[comes:comes + 5], size[comes:comes + 5] = 1, True, 2.0 if habit else 0.5
            slot[comes + 1:] -= slot[comes + 1] - slot[comes]  # the first follower is in the same block
        vs = np.empty(length)
        for i in range(length):
            x = max(31e9, x + (size[i] if buy[i] else -size[i]) * 1e9)
            vs[i] = x
        out.append({"slot": slot, "buy": buy, "sol": size, "wallet": np.arange(length) % 40, "vs": vs, "vt": CURVE / vs, "star": star, "start": n})
    return out


def check_ahead(check: Callable[[str, bool], None]) -> None:
    from radar.collect import Collector, read
    from radar.watch import Watch
    from tools.ahead_report import coins_of, judge, moments, words

    ids = [bytes([k]) * 32 for k in range(1, 12)]
    with tempfile.TemporaryDirectory() as folder:
        c = Collector(Path(folder))
        c.known, c.same = lambda: frozenset({ids[3], ids[5]}), lambda a, b: {a, b} == {ids[5], ids[6]}
        w = Watch(ids[0], 99)
        for k, slot in enumerate((100, 101, 104, 110, 118, 125, 125, 130, 140)):  # the fourth is a known trader, the sixth one that buys with the seventh
            w.trade(ids[k], True, 0.5, 10**12, slot, 10.0 + k)
        w.trade(ids[3], True, 0.5, 10**12, 150, 21.0)  # comes back: not the first purchase
        w.whole = True
        c.over(w)
        path = c.write(c.take())
        stored = read([path])
        with np.load(path) as z:
            old = {k: z[k] for k in z.files if k != "star"}
        np.savez_compressed(Path(folder) / "coins_1.npz", **old)
        both = read([Path(folder) / "coins_1.npz", path])
    check("predictor: the first purchase of a known trader is marked, one inside a package apart, and files from before that still work",
          stored["star"].tolist() == [0, 0, 0, 1, 0, 2, 0, 0, 0, 0] and len(both["star"]) == 20 and both["star"][:10].sum() == 0 and len(coins_of(both)) == 2)

    coin = _coins(True, 2)[1]
    x, soon, _, slot = moments(coin)
    comes = int(np.flatnonzero(coin["star"] == 1)[0])
    later = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in coin.items()}
    cut = 30
    for k in ("sol", "vs", "vt"):
        later[k][cut + 1:] *= 1.7  # whatever happens afterwards must not change what is known now
    later["star"][cut + 1:] = 0
    check("predictor: what it looks at is known at that moment, and a purchase that we could not be ahead of any more does not count",
          np.allclose(x[:cut + 1 - 7], moments(later)[0][:cut + 1 - 7]) and all(2 < coin["slot"][comes] - s <= 25 for s in slot[soon]) and soon.any())

    found, nothing = judge(_coins(True)), judge(_coins(False))
    good = next(p for p in found["picks"] if p["share"] == 0.02)
    check("predictor: it finds a habit that is really there, on coins it has never seen, and says so", good["right"] > 0.8 and good["low"] > 0 and found["score"] > 0.8 and "3 purchases" in words(None, 3))
    check("predictor: without a habit it does not claim to have found one", all(p.get("low", -1.0) <= 0 and p.get("right", 0.0) < 0.4 for p in nothing["picks"]))
