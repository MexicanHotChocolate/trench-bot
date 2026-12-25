"""The crash radar inside the bot: listens to one coin's trades as they arrive and gives its opinion when asked.

It only informs. On the newer recordings the coins it warned about did better for the bot than the others, because whoever crashes a coin pushes its
price up first. So it does not block any trade: its opinion is stored with every signal, and the results will show what it is worth.
"""

from __future__ import annotations

import logging

import numpy as np

from radar.predict import Radar

logger = logging.getLogger("trench.radar")
AGAIN = 5  # new trades before it thinks again: an opinion takes a few milliseconds and hardly changes in between
MOST = 3000  # trades kept per coin: more than enough for any coin that is still on its curve
_radar: Radar | None = None
_broken = False


def radar() -> Radar | None:
    """Loaded once, when the first coin needs it. A missing or damaged file must not stop the bot."""
    global _radar, _broken
    if _radar is None and not _broken:
        try:
            _radar = Radar.load()
        except (OSError, ValueError, KeyError) as exc:
            _broken = True
            logger.warning("the crash radar is off, its weights could not be read: %s", exc)
    return _radar


class Watch:
    """The trades of one coin since its launch."""

    __slots__ = ("asked", "creator", "highest", "last", "last_slot", "rows", "sold", "tokens")

    def __init__(self, creator: bytes, born_slot: int = 0) -> None:
        self.creator, self.last_slot = creator, born_slot
        self.tokens: dict[bytes, int] = {}  # wallet -> what it holds
        self.sold: set[bytes] = set()
        self.rows: list[tuple[float, ...]] = []
        self.asked = 0  # trades at the last opinion
        self.last: float | None = None
        self.highest = 0.0

    def trade(self, wallet: bytes, is_buy: bool, sol: float, tokens: int, slot: int, progress: float) -> None:
        if len(self.rows) >= MOST:
            return
        before, known = self.tokens.get(wallet, 0), wallet in self.tokens
        self.tokens[wallet] = before + (tokens if is_buy else -tokens)
        if not is_buy:
            self.sold.add(wallet)
        gap = max(0, slot - self.last_slot) if self.last_slot else 0
        self.last_slot = max(self.last_slot, slot)
        age = (self.rows[-1][6] if self.rows else 0) + gap
        part = 0.0 if is_buy else 1.0 if before <= 0 else min(1.0, tokens / before)
        who = 2 if wallet == self.creator else 1 if known else 0
        self.rows.append((float(is_buy), sol, gap, who, part, progress, age, len(self.tokens), len(self.sold)))

    def chance(self) -> float | None:
        """The chance that this coin ends in a crash, or None with too few trades to say."""
        model = radar()
        if model is not None and len(self.rows) >= self.asked + (AGAIN if self.asked else 1):
            self.asked = len(self.rows)
            self.last = model.chance(np.array(self.rows))
            self.highest = max(self.highest, self.last or 0.0)
        return self.last
