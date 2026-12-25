"""An alarm with a guarantee: at most this share of the normal coins ever sets it off, no matter how often the radar looks.

A usual alarm level is only right for one look. The radar looks after every trade, and a coin that is checked 300 times has 300 chances for a false alarm.
So the level is set on whole lives: take normal coins the model never learned from, note the highest chance each of them ever reached, and put the level
just above all but a few of them (split conformal prediction). If the next coin is like those, the promise holds exactly, whatever the model is worth. A
bad model only means that more crashes slip through. It is an average: with one given set of coins the real rate can be somewhat higher or lower.

"Like those" is the catch: when the market changes, the promise is as old as the coins it was made with. Set on a quiet evening and used on a busy morning,
5% became 16% on the recordings (paper/experiments/promise.py). That is why the running bot doesn't use a fixed level but one that moves (Steady).
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from radar.predict import Radar

PROMISE = 0.05  # false alarms among normal coins, over their whole lives
LEAST = 15  # coins with fewer trades than this do not count, neither here nor in the paper


def alarm_level(highest: np.ndarray, false_alarms: float) -> float:
    """The level that on average at most ``false_alarms`` of the normal coins like these will ever reach. ``highest``: each one's highest chance in its life."""
    ordered = np.sort(np.asarray(highest, float))
    place = math.ceil((len(ordered) + 1) * (1.0 - false_alarms))
    return float("inf") if place > len(ordered) else float(ordered[place - 1])  # too few coins for such a strict promise: no alarm at all


def set_alarm(radar: Radar, coins: Sequence[dict[str, Any]], promise: float = PROMISE) -> dict[str, Any]:
    """The radar's settings with an alarm level that keeps the promise for coins like these normal ones. The model must not have learned from them."""
    highest = np.array([radar.life(c["raw"])[1].max() for c in coins if c["born"] and not c["crash"] and len(c["raw"]) >= LEAST])
    level = alarm_level(highest, promise)
    if not math.isfinite(level):
        return radar.meta
    return {**radar.meta, "alarm": math.ceil(level * 10_000) / 10_000, "promise": promise, "promised_on": len(highest),
            "recent": highest[-Steady.WINDOW:].round(4).tolist()}


class Steady:
    """An alarm that keeps its promise while the market changes. A fixed level is right for coins like the ones it was set on, and nobody knows for how long
    that is. This one is set again after every normal coin that ends, so that ``share`` of the last WINDOW ones lie above it, and the share itself moves:
    down after a false alarm, up a little after a coin without one.

    Whatever the market does and however good the model is, among the first T normal coins fewer than PROMISE x T + PROMISE / STEP + D set off a false
    alarm, D being the most coins that were ever alive at once (proof in the paper). It only needs two things: a coin keeps the level it was born with,
    and with no share left nothing rings. WINDOW and STEP were chosen on made-up markets (paper/experiments/steady.py).
    """

    WINDOW, STEP = 150, 0.005

    def __init__(self, first: float, recent: Sequence[float] = (), share: float = PROMISE) -> None:
        self.first, self.share, self.recent = first, share, deque(recent, self.WINDOW)  # ``first``: the level until enough coins have ended
        self.path: Path | None = None
        self.model: list[Any] = []

    @classmethod
    def carry_on(cls, radar: Radar, path: Path | None = None) -> Steady:
        """For this model, going on where the bot stopped. A new model starts with the coins that judged it, but the share stays: the promise is about all
        coins, not about one model."""
        name = [radar.meta.get(k) for k in ("alarm", "coins", "crashes", "promised_on")]
        share, recent = PROMISE, radar.meta.get("recent", ())
        try:
            old = json.loads(path.read_text(encoding="utf-8")) if path else {}
            if -1.0 < old.get("share", PROMISE) < 10.0:
                share = float(old.get("share", PROMISE))
            if old.get("model") == name:
                recent = [float(x) for x in old["recent"] if 0.0 <= x <= 1.0]
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass  # not there yet, or cut off by a power failure
        alarm = cls(radar.alarm, recent, share)
        alarm.path, alarm.model = path, name
        return alarm

    @property
    def level(self) -> float:
        if self.share <= 0:
            return math.inf
        return alarm_level(np.array(self.recent), min(0.5, self.share)) if len(self.recent) >= self.WINDOW // 2 else self.first

    def ended(self, highest: float, rang: bool) -> None:
        """A normal coin is over: the highest chance in its life, and whether that was above the level it was born with."""
        self.recent.append(highest)
        self.share += self.STEP * (PROMISE - rang)
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                part = self.path.with_suffix(".part")
                part.write_text(json.dumps({"model": self.model, "share": round(self.share, 6), "recent": [round(x, 4) for x in self.recent]}), encoding="utf-8")
                part.replace(self.path)
            except OSError:
                pass  # the next coin tries again


def rings(highest: np.ndarray, level: float) -> np.ndarray:
    return np.asarray(highest, float) > level


def promise_kept(highest: np.ndarray, false_alarms: float, rounds: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Checks the promise on real coins: set the level on a random half, count the false alarms on the other. (mean, 95% of the rounds stay below)"""
    rng, rates = np.random.default_rng(seed), []
    for _ in range(rounds):
        order = rng.permutation(len(highest))
        half = len(highest) // 2
        rates.append(rings(highest[order[half:]], alarm_level(highest[order[:half]], false_alarms)).mean())
    return float(np.mean(rates)), float(np.quantile(rates, 0.95))
