"""The crash radar inside the bot: listens to one coin's trades as they arrive and gives its opinion when asked.

Its warning alone does not block any trade. On the newer recordings the coins it warned about did better for the bot than the others, because whoever
crashes a coin pushes its price up first. But together with everything else that is known about a coin its opinion is worth a lot, and that is what the
pilot does (pilot/): ``worth`` says if buying right now pays, and the pilot bots trade on it (strategies/pilot.py).
"""

from __future__ import annotations

import logging
import time

import numpy as np

from config import DATA_DIR
from pilot.look import opinion_now
from pilot.model import OWN as OWN_PILOT
from pilot.model import REALITY, Pilot
from radar.predict import OWN_WEIGHTS, Radar
from radar.train import FIRST

logger = logging.getLogger("trench.radar")
AGAIN = 5  # new trades before it thinks again: an opinion takes a few milliseconds and hardly changes in between
MOST = 3000  # trades kept per coin: more than enough for any coin that is still on its curve
HOME = DATA_DIR / "radar"  # what the bot collects and learns itself
LOOK_S = 60.0  # how often it checks for a newly trained model
_radar: Radar | None = None
_loaded: tuple[float, float] = (-1.0, 0.0)  # (when its own weights were written, when that was last checked)
_pilot: Pilot | None = None
_pilot_loaded: tuple[float, float] = (-1.0, 0.0)


def radar() -> Radar | None:
    """The newest model: the one the bot trained itself, if there is one, or the one it came with. A damaged file must not stop the bot."""
    global _radar, _loaded
    now = time.monotonic()
    if _loaded[1] and now - _loaded[1] < LOOK_S:
        return _radar
    own = HOME / OWN_WEIGHTS
    written = own.stat().st_mtime if own.exists() else 0.0
    if written != _loaded[0]:
        for load in (lambda: Radar.newest(HOME), Radar.load):
            try:
                _radar = load()
                break
            except Exception as exc:  # a file cut off by a power failure raises almost anything
                logger.warning("crash radar: its weights could not be read: %s", exc)
    _loaded = (written, now)
    return _radar


def pilot() -> Pilot | None:
    """The newest pilot, the same way."""
    global _pilot, _pilot_loaded
    now = time.monotonic()
    if _pilot_loaded[1] and now - _pilot_loaded[1] < LOOK_S:
        return _pilot
    written = sum(f.stat().st_mtime for f in (HOME / OWN_PILOT, HOME / REALITY) if f.exists())
    if written != _pilot_loaded[0]:
        for load in (lambda: Pilot.newest(HOME), Pilot.load):
            try:
                _pilot = load()
                break
            except Exception as exc:
                logger.warning("pilot: its weights could not be read: %s", exc)
    _pilot_loaded = (written, now)
    return _pilot


class Watch:
    """The trades of one coin since its launch."""

    __slots__ = ("answers", "asked", "before", "born", "creator", "heard", "highest", "kept", "last", "last_slot", "late", "promise", "rows", "slots", "sold", "started", "tokens", "wallets", "whole")

    def __init__(self, creator: bytes, born_slot: int = 0) -> None:
        self.creator, self.last_slot = creator, born_slot
        self.tokens: dict[bytes, int] = {}  # wallet -> what it holds
        self.sold: set[bytes] = set()
        self.rows: list[tuple[float, ...]] = []
        self.wallets: list[bytes] = []  # who made each trade, and in which block: only for collecting examples (radar/collect.py)
        self.slots: list[int] = []
        self.started = time.time()
        self.whole = False  # no trades were missed when it was last checked
        self.kept = False  # already an example
        self.heard: list[tuple[bytes, bool, float, int, int, float, int]] = []  # the trades as they came in
        self.born, self.late = 0, False  # late: one came in after a trade of a newer block
        self.asked = 0  # trades at the last opinion
        self.last: float | None = None
        self.highest = 0.0
        self.promise: float | None = None  # the growth the pilot expected when it was last asked
        self.before: float | None = None  # what the pilot said the time before: it has to want a coin twice in a row
        self.answers: list[tuple[int, float, float, np.ndarray | None]] = []  # (trades by then, what the nets answered, what was remembered) every time the pilot asked: it learns from them later

    def trade(self, wallet: bytes, is_buy: bool, sol: float, tokens: int, slot: int, progress: float, app: int = 0) -> None:
        if len(self.rows) >= MOST:
            return
        if not self.heard:
            self.born = self.last_slot
        self.heard.append((wallet, is_buy, sol, tokens, slot, progress, app))
        self.late |= slot < self.last_slot
        before, known = self.tokens.get(wallet, 0), wallet in self.tokens
        self.tokens[wallet] = before + (tokens if is_buy else -tokens)
        if not is_buy:
            self.sold.add(wallet)
        gap = max(0, slot - self.last_slot) if self.last_slot else 0
        self.last_slot = max(self.last_slot, slot)
        age = (self.rows[-1][6] if self.rows else 0) + gap
        part = 0.0 if is_buy else 1.0 if before <= 0 else min(1.0, tokens / before)
        who = 2 if wallet == self.creator else 1 if known else 0
        self.wallets.append(wallet)
        self.slots.append(self.last_slot)
        self.rows.append((float(is_buy), sol, gap, who, part, progress, age, len(self.tokens), len(self.sold), app))

    def settle(self) -> None:
        """Two servers are heard at once, and one can be some blocks behind. The model learned from trades in the order of the chain, so put them back."""
        if not self.late:
            return
        heard, self.heard, self.late = sorted(self.heard, key=lambda t: t[4]), [], False
        self.tokens, self.sold, self.rows, self.wallets, self.slots, self.last_slot = {}, set(), [], [], [], self.born
        self.answers = []  # they were about another order of trades
        for trade in heard:
            self.trade(*trade)

    def chance(self) -> float | None:
        """The chance that this coin ends in a crash, or None with too few trades to say."""
        self.settle()
        model = radar()
        if model is not None and len(self.rows) >= self.asked + (AGAIN if self.asked else 1):
            self.asked = len(self.rows)
            self.last = model.chance(np.array(self.rows))
            self.highest = max(self.highest, self.last or 0.0)
        return self.last

    def worth(self, remembered: np.ndarray | None = None) -> float | None:
        """Does buying right now pay? Above zero means yes. None with too few trades, the first time it's asked, with a hole in the trades, or after a crash."""
        self.settle()
        model, flies = radar(), pilot()
        if model is None or flies is None or not self.whole or self.kept or len(self.rows) < FIRST:
            return None
        raw = np.array(self.rows)
        said = opinion_now(model.nets, raw)
        self.answers.append((len(raw), float(said[0]), float(said[1]), remembered))
        now = flies.edge(raw, said, remembered)
        before, self.before = self.before, now
        if before is None:
            return None
        self.promise = min(before, now) + flies.needs
        return min(before, now)
