"""An alarm with a guarantee: at most this share of the normal coins ever sets it off, no matter how often the radar looks.

A usual alarm level is only right for one look. The radar looks after every trade, and a coin that is checked 300 times has 300 chances for a false alarm.
So the level is set on whole lives: take normal coins the model never learned from, note the highest chance each of them ever reached, and put the level
just above all but a few of them (split conformal prediction). If the next coin is like those, the promise holds exactly, whatever the model is worth. A
bad model only means that more crashes slip through. It is an average: with one given set of coins the real rate can be somewhat higher or lower.

"Like those" is the catch: when the market changes, the promise is as old as the coins it was made with. Set on a quiet evening and used on a busy morning,
5% became 16% on the recordings (paper/experiments/promise.py). That is why the bot sets the level again every
time it learns (radar/grow.py).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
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
    return {**radar.meta, "alarm": math.ceil(level * 10_000) / 10_000, "promise": promise, "promised_on": len(highest)}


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
