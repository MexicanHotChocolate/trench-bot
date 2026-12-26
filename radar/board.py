"""The radar's screen in the app: every coin it listens to right now, and what became of its alarms.

The market process (streams/universe.py) calls ``look`` after every trade, ``crashed``, ``graduated`` and ``gone`` when a coin ends, and every two seconds
``think`` and ``status``. The app shows what ``status`` says (ui/desktop_api.py).

It keeps the score honestly:

* A warning only counts when it came in a block before the crash. A crash that is under way looks very suspicious, that is no art.
* A coin with a hole in its trades is not judged, and neither is one whose launch nobody heard. Their crashes are counted on their own.
* An alarm counts for the rest of the coin's life, also when the coin looks harmless again later. If it ends without a crash, the alarm was a false one.

It thinks for itself, in a thread, so the feeds never wait for it and what the bots hear does not change.
"""

from __future__ import annotations

import asyncio
import heapq
import statistics
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from radar.guarantee import LEAST, Steady
from radar.predict import Radar
from radar.train import SUSPECT
from radar.watch import AGAIN, Watch, radar
from streams.crowd import MISSED_MAX_PCT

HOUR = 3600.0
MOST_COINS = 40  # on the screen
ENDED_MOST = 12  # of them are over
KEEP_S = 600.0  # a coin that crashed or rang stays on the screen this long
KEEP_GRADUATED_S = 120.0
LOOKS = 4  # new opinions each time it thinks: an opinion takes 3 to 10 ms
SCORE_S = 6.0  # a coin's wallets are scored at most this often...
REST = 40.0  # ...and after scoring some it rests this many times as long as that took (100 ms for a coin with 500 trades)
PATH = 24  # points kept of how the chance went up and down
WATCHING, CRASHED, GRADUATED, GONE = "watching", "crashed", "graduated", "gone"


@dataclass(slots=True)
class Row:
    """One coin on the board."""

    rec: Any  # what the market process knows about it (streams/universe.py)
    watch: Watch | None  # its trades, let go when it ends: an hour of coins would fill the memory
    alarm: float | None  # the level it was born with. It never changes, the promise depends on that
    slot: int = 0  # the newest block with a trade in it, when that block was first heard, and what was known before it
    slot_at: float = 0.0
    before: tuple[float, float | None, float, bool] = (0.0, None, 0.0, False)
    progress: float = 0.0
    chance: float | None = None
    highest: float = 0.0
    holes: bool = False  # trades were missed, so it cannot be judged
    asked: int = 0  # trades at the last opinion
    path: list[tuple[int, int, int]] = field(default_factory=list)  # (seconds since the launch, chance in %, block)
    ringing: bool = False  # above the alarm level right now
    rang_at: float | None = None  # and the first time ever
    rang_slot: int = 0
    booked: bool = False  # the alarm counts as a false one until the coin crashes (radar/guarantee.py)
    suspects: frozenset[bytes] | None = None  # wallets that probably belong to the same person
    scored: int = 0  # trades, block and time when they were scored
    scored_slot: int = 0
    scored_at: float = 0.0
    state: str = WATCHING
    ended_at: float = 0.0
    warned_s: float | None = None  # the alarm came this long before the crash
    fell_to: float | None = None
    trades: int = 0  # when it ended
    wallets: int = 0
    sold: int = 0  # wallets that sold in the crash...
    right: int | None = None  # ...and how many of the suspects were among them

    @property
    def judged(self) -> bool:
        return self.rang_at is not None or (self.chance is not None and not self.holes)

    @property
    def normal(self) -> bool:
        """Counts for the promise about false alarms (radar/guarantee.py): over without a crash, and more than a handful of trades unless it rang."""
        return self.state in (GRADUATED, GONE) and (self.rang_at is not None or (self.judged and self.trades >= LEAST))

    def urgency(self) -> float:
        """Coins with many new trades first, dangerous ones before the others."""
        return (len(self.watch.rows) - self.asked) / (self.asked + 10) * (0.2 + (1.0 if self.chance is None else self.chance))


def suspected(model: Radar, rows: list[tuple[float, ...]], who: list[bytes]) -> frozenset[bytes]:
    numbers: dict[bytes, int] = {}
    wallet = np.array([numbers.setdefault(w, len(numbers)) for w in who])
    score, level = model.wallets(np.array(rows), wallet), model.meta.get("suspect", SUSPECT)
    return frozenset(w for w, n in numbers.items() if score[n] > level)


class Board:
    def __init__(self, clock: Callable[[], float] = time.time, kept: Path | None = None) -> None:
        self.clock, self.since = clock, clock()
        self.kept = kept  # the file that carries the alarm over a restart
        self._steady: tuple[Radar, Steady] | None = None
        self.rows: dict[Any, Row] = {}  # every coin the bot follows, also after it crashed or graduated
        self.ended: deque[Row] = deque()  # within the last hour
        self.unheard: deque[float] = deque()  # crashes of coins whose launch we never heard
        self._rest_until = 0.0

    @property
    def steady(self) -> Steady | None:
        """The alarm for coins that are born now."""
        model = radar()
        if model is not None and (self._steady is None or self._steady[0] is not model):
            new = Steady.carry_on(model, self.kept)
            if self._steady:
                new.share = self._steady[1].share  # the file may be older, when it could not be written
            self._steady = model, new
        return self._steady[1] if self._steady else None

    # ------------------------------------------------------------------ what happens to the coins

    def look(self, rec: Any, slot: int = 0) -> None:
        """Called after every trade (with its ``slot``) and whenever the bot may have asked the radar again."""
        row = self.rows.get(rec.mint)
        if row is None:
            if rec.radar is None or not rec.born_sig:
                return
            row = self.rows[rec.mint] = Row(rec, rec.radar, self.steady.level if self.steady else None)
        if row.state != WATCHING:
            return
        if slot > row.slot:
            row.slot, row.slot_at, row.before = slot, self.clock(), (row.progress, row.chance, row.highest, row.holes)
        row.progress = rec.progress
        if row.watch.asked > row.asked and row.watch.last is not None:
            self._hear(row, row.watch.asked, row.watch.last)

    def _hear(self, row: Row, asked: int, chance: float | None) -> None:
        """An opinion about the coin after its first ``asked`` trades."""
        if row.state != WATCHING or asked <= row.asked or chance is None:
            return
        row.asked, row.holes = asked, row.rec.crowd.missed_pct() > MISSED_MAX_PCT
        if row.holes:
            row.chance, row.ringing = None, False
            return
        now = self.clock()
        row.chance, row.highest = chance, max(row.highest, chance)
        if len(row.path) >= PATH:
            del row.path[1::2]  # thinner, so it always covers the whole life
        row.path.append((max(0, round(now - row.rec.created_ts)), round(100 * chance), row.slot))
        if row.alarm is None and self.steady:
            row.alarm = self.steady.level
        row.ringing = row.alarm is not None and chance > row.alarm
        if row.ringing and row.rang_at is None:
            row.rang_at, row.rang_slot = now, row.slot
            if self.steady and not row.booked:
                row.booked = True
                self.steady.rings()

    def crashed(self, rec: Any, wallets: Iterable[bytes], block: int) -> None:
        """One person sold with all these wallets in this block."""
        row = self.rows.get(rec.mint)
        if row is None:
            self.unheard.append(self.clock())
        elif row.state == WATCHING:
            at, sellers = self.clock(), frozenset(wallets)
            if row.slot == block:  # back to what was known before it
                at, row.fell_to = row.slot_at, row.progress
                row.progress, row.chance, row.highest, row.holes = row.before
            if row.rang_at is not None and row.rang_slot >= block:
                row.rang_at = None
            if row.scored_slot >= block:
                row.suspects = None
            row.path = [p for p in row.path if p[2] < block]
            row.warned_s = max(0.0, at - row.rang_at) if row.rang_at is not None else None
            row.sold, row.right = len(sellers), None if row.suspects is None else len(row.suspects & sellers)
            self._end(row, CRASHED)

    def highest(self, rec: Any) -> float | None:
        """The most it ever said about this coin. None if it had no opinion, or missed too many trades to have one."""
        row = self.rows.get(rec.mint)
        return row.highest if row is not None and row.asked and not row.holes else None

    def graduated(self, rec: Any) -> None:
        row = self.rows.get(rec.mint)
        if row is not None and row.state == WATCHING:
            row.progress = 100.0
            self._end(row, GRADUATED)

    def gone(self, rec: Any, heard: bool = True) -> None:
        """The bot stops following it: most coins just die. ``heard``: false when the feed was silent, then nobody knows how it ended."""
        row = self.rows.pop(rec.mint, None)
        if row is not None and row.state == WATCHING:
            row.holes = row.holes or not heard
            self._end(row, GONE)

    def _end(self, row: Row, state: str) -> None:
        row.state, row.ended_at, row.trades, row.wallets, row.watch = state, self.clock(), len(row.watch.rows), len(row.watch.tokens), None
        self.ended.append(row)
        if self.steady and state == CRASHED and row.booked:
            self.steady.crashed()
        elif self.steady and row.normal:
            self.steady.ended(row.highest, row.booked)

    # ------------------------------------------------------------------ thinking

    async def think(self) -> None:
        """New opinions where most has happened since the last one, and now and then a look at whose wallets they are."""
        model = radar()
        if model is None:
            return
        ready = [r for r in self.rows.values() if r.state == WATCHING and len(r.watch.rows) >= max(model.first, r.asked + AGAIN)]
        chosen = heapq.nlargest(LOOKS, ready, key=Row.urgency)
        for r in chosen:
            r.watch.settle()
        picked = [(r, list(r.watch.rows)) for r in chosen]
        if picked:
            said = await asyncio.to_thread(lambda: [model.chance(np.array(rows)) for _, rows in picked])
            for (row, rows), chance in zip(picked, said, strict=True):
                self._hear(row, len(rows), chance)
        now = self.clock()
        due = [r for r in self.rows.values() if r.state == WATCHING and r.ringing and now - r.scored_at >= SCORE_S and len(r.watch.rows) >= r.scored + AGAIN]
        if due and now >= self._rest_until:
            row = min(due, key=lambda r: r.scored_at)
            row.watch.settle()
            rows, slot, began = list(row.watch.rows), row.slot, time.perf_counter()
            found = await asyncio.to_thread(suspected, model, rows, list(row.watch.wallets))
            self._rest_until = self.clock() + REST * (time.perf_counter() - began)
            if row.state == WATCHING:
                row.suspects, row.scored, row.scored_slot, row.scored_at = found, len(rows), slot, self.clock()

    # ------------------------------------------------------------------ what the app shows

    def status(self) -> dict[str, Any]:
        now, model = self.clock(), radar()
        for old in [k for k, r in self.rows.items() if r.state == WATCHING and r.rec.radar is not r.watch]:
            del self.rows[old]  # the bot found out that it had missed the start
        while self.ended and self.ended[0].ended_at < now - HOUR:
            self.ended.popleft()
        while self.unheard and self.unheard[0] < now - HOUR:
            self.unheard.popleft()
        live = [r for r in self.rows.values() if r.state == WATCHING]
        crashes = [r for r in self.ended if r.state == CRASHED and r.judged]
        warned = [r.warned_s for r in crashes if r.warned_s is not None]
        normal = [r for r in self.ended if r.normal]
        return {
            "since": round(self.since), "watching": len(live), "ringing": sum(r.ringing for r in live),
            "alarm": round(100 * min(1.0, self.steady.level), 1) if self.steady else None, "promise": round(100 * model.meta.get("promise", 0), 1) if model else None,
            "hour": {
                "alarms": sum(r.rang_at is not None and r.rang_at >= now - HOUR for r in [*live, *self.ended]), "crashes": len(crashes), "warned": len(warned),
                "before_s": round(statistics.median(warned), 1) if warned else None, "normal": len(normal), "false": sum(r.rang_at is not None for r in normal),
                "blind": len(self.unheard) + sum(r.state == CRASHED and not r.judged for r in self.ended)},
            "coins": [self._coin(r, now) for r in self._shown(live, now)]}

    def _shown(self, live: list[Row], now: float) -> list[Row]:
        """The coins on the screen: those that ring, what has just ended, and then the most dangerous and the newest of the others."""
        over = [r for r in self.ended if now - r.ended_at < (KEEP_S if r.state == CRASHED or r.rang_at is not None else KEEP_GRADUATED_S if r.state == GRADUATED else 0.0)]
        over = sorted(over, key=lambda r: (r.state == CRASHED, r.ended_at), reverse=True)[:ENDED_MOST]
        live, room = sorted(live, key=lambda r: (r.ringing, r.chance or 0.0), reverse=True), MOST_COINS - len(over)
        ringing = min(room, sum(r.ringing for r in live))
        worst = live[:max(room // 2, ringing)]
        newest = sorted(live[len(worst):], key=lambda r: r.rec.created_ts, reverse=True)[:room - len(worst)]
        return [*worst[:ringing], *sorted(over, key=lambda r: r.ended_at, reverse=True), *worst[ringing:], *newest]

    @staticmethod
    def _coin(r: Row, now: float) -> dict[str, Any]:
        """Only what is known: the app takes everything else as empty."""
        until, trades, wallets = (now, len(r.watch.rows), len(r.watch.tokens)) if r.watch is not None else (r.ended_at, r.trades, r.wallets)
        coin = {
            "mint": str(r.rec.mint), "symbol": r.rec.symbol[:16], "name": r.rec.name[:32], "state": "alarm" if r.state == WATCHING and r.ringing else r.state,
            "age_s": round(max(0.0, until - r.rec.created_ts)), "progress": round(r.progress, 1), "trades": trades, "wallets": wallets,
            "chance": None if r.chance is None else round(100 * r.chance, 1), "highest": round(100 * r.highest, 1) if r.highest else None, "holes": r.holes or None,
            "alarm": None if r.alarm is None else round(100 * min(1.0, r.alarm), 1),
            "suspects": None if r.suspects is None else len(r.suspects), "rang_s": None if r.rang_at is None else round(now - r.rang_at),
            "path": [p[:2] for p in r.path] if r.rang_at is not None or r.state == CRASHED else None}
        if r.state != WATCHING:
            coin |= {"ended_s": round(now - r.ended_at), "warned_s": None if r.warned_s is None else round(r.warned_s, 1), "sold": r.sold or None, "right": r.right,
                     "fell_to": None if r.fell_to is None else round(r.fell_to, 1)}
        return {k: v for k, v in coin.items() if v is not None}
