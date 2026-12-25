"""Is the internet fast enough for all this? Measured by how far the trades that arrive are behind the chain.

Listening to all of pump.fun takes 0.5 to 1 GB an hour. On a slow connection the messages queue up: on 2026-12-24 a holiday Wi-Fi went from half
a second to 30 seconds behind within minutes, and nobody else in the house could open a page. A bot that trades then buys at prices from half a
minute ago. So while the feed is behind nothing new is bought, and when it stays jammed the big feed rests for a while (streams/universe.py).
"""

from __future__ import annotations

from collections import deque
from statistics import median

SLOW_S = 5.0  # this far behind: no new trades
JAMMED_S = 12.0  # this far behind...
JAMMED_FOR_S = 30.0  # ...for this long: the connection cannot take it
REST_S = 600.0  # the big feed is off for this long, then tried again
REST_MAX_S = 7200.0  # every further jam doubles the rest, up to this
CALM_S = 1800.0  # after this long without a jam the next rest is a short one again
CLOCK_MAX_S = 10.0  # a PC clock may be this wrong; the chain's own time stamps are what we compare it with


class FeedLag:
    def __init__(self) -> None:
        self._recent: deque[float] = deque(maxlen=60)
        self._best: float | None = None  # what a healthy moment looks like on this PC: its clock's error and the usual delay
        self._last_heard: float | None = None
        self._jammed_since: float | None = None
        self._last_jam = 0.0
        self.rests = 0
        self.rest_until = 0.0

    def heard(self, chain_ts: float, now: float) -> None:
        self._recent.append(now - chain_ts)
        self._last_heard = now

    def behind(self, now: float, listening: bool = True) -> float:
        """Seconds behind the chain, the PC clock's error left out. ``listening`` to all of pump.fun there is a trade every moment, so silence
        counts as well."""
        silent = now - self._last_heard if listening and self._last_heard is not None else 0.0
        if len(self._recent) < 20:
            return silent if silent >= SLOW_S else 0.0
        typical = median(self._recent)
        self._best = typical if self._best is None else min(self._best, typical)
        return max(0.0, typical - min(self._best, CLOCK_MAX_S), silent)

    def resting(self, now: float) -> bool:
        return now < self.rest_until

    def should_rest(self, now: float, listening: bool = True) -> bool:
        """True once when the connection has been jammed long enough; from then on ``resting`` says how long."""
        if self.resting(now) or not listening:
            return False
        if self.behind(now) < JAMMED_S:
            self._jammed_since = None
            return False
        self._jammed_since = self._jammed_since if self._jammed_since is not None else now
        if now - self._jammed_since < JAMMED_FOR_S:
            return False
        self.rests = self.rests + 1 if now - self._last_jam < REST_MAX_S + CALM_S and self._last_jam else 1
        self.rest_until = now + min(REST_MAX_S, REST_S * 2 ** (self.rests - 1))
        self._last_jam, self._jammed_since = self.rest_until, None
        self._recent.clear()
        self._last_heard = None
        return True
