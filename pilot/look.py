"""What the pilot looks at, and what a purchase would have made. Training and the live bot use the same functions, so both see the same numbers.

A coin is the list of its trades as radar/events.py describes them: buy, SOL, gap, who, share sold, curve progress, age in blocks, wallets, sellers, app.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pilot.memory import CREATOR, PEOPLE
from pilot.memory import NAMES as MEMORY
from playground.engine import PER_PERCENT, SLOT_S, START_SOL, _buy, _result
from radar.events import tokens
from radar.model import Transformer
from radar.train import CRASH, FIRST, LENGTH, WALLET, seen

EVERY_S = 0.5  # it looks at a coin at most this often
LATE = 5  # blocks until an order is in, about a second: what the bot's own paper trades needed
HOLD_S = 30.0  # a purchase is sold again after this long. Learned selling was worse for the good ones (docs/pilot.md)
WINDOWS_S = (2, 5, 10, 30, 60)
NAMES = ("progress", "age", "wallets", "share that sold", "share that came back", "trades", "creator's SOL", "launch buy", "share of sales", "biggest trade", "typical buy", "spread of buys", "share from apps",
         "same block", "below its peak", "above its start", *(f"{what}, {s} s" for s in WINDOWS_S for what in ("SOL in", "SOL out", "buys", "new wallets", "price change")), "since the last trade", "since ten trades ago",
         "radar: crash", "radar: one of a team", *MEMORY)
SEEN = len(NAMES) - len(MEMORY) - 2  # so many of them are about the coin itself
_COIN, _RADAR = tuple(range(SEEN)), (SEEN, SEEN + 1)
_PEOPLE, _HOLDERS = tuple(range(SEEN + 2, SEEN + 2 + PEOPLE)), tuple(range(SEEN + 2 + PEOPLE, len(NAMES)))
_MAKER = tuple(SEEN + 2 + k for k in CREATOR)
SENSES = {"the coin": _COIN, "the coin and the radar": _COIN + _RADAR, "the coin and its holders": _COIN + _HOLDERS, "the coin, the radar and the holders": _COIN + _RADAR + _HOLDERS,
          "the coin, its holders and its creator": _COIN + _HOLDERS + _MAKER, "the coin, the radar, the holders and the creator": _COIN + _RADAR + _HOLDERS + _MAKER, "everything": tuple(range(len(NAMES)))}


def moments(raw: np.ndarray) -> np.ndarray:
    """At which trades (0 is the first) it would have looked: the last one of a block, from the 8th on, not more often than every half second."""
    age = raw[:, 6]
    last = np.flatnonzero(np.r_[np.diff(age) > 0, True])
    picked, before = [], -np.inf
    for k in last[last >= FIRST - 1].tolist():
        if (now := age[k] * SLOT_S) - before >= EVERY_S:
            picked.append(k)
            before = now
    return np.array(picked, int)


def numbers(raw: np.ndarray, at: np.ndarray) -> np.ndarray:
    """What one could know right after each of these trades. Nothing from later comes in."""
    k = np.asarray(at, int)
    raw = raw[:int(k.max()) + 1]
    buy, sol, gap, who, _part, progress, age, wallets, sellers, app = raw.T
    buys, n, t = buy > 0, k + 1.0, age * SLOT_S
    now, x = t[k], START_SOL + PER_PERCENT * progress
    new = np.diff(wallets, prepend=0) > 0
    paid, got = np.cumsum(np.where(buys, sol, 0.0)), np.cumsum(np.where(buys, 0.0, sol))
    bought, came = np.cumsum(buys), np.cumsum(new)
    logs = np.where(buys, np.log(sol + 1e-3), 0.0)
    many = np.maximum(1, bought[k])
    typical = np.cumsum(logs)[k] / many
    out = [progress[k], np.log(now - t[0] + 1), np.log(wallets[k]), sellers[k] / wallets[k], np.cumsum(buys & ~new)[k] / wallets[k], np.log(n), np.cumsum(np.where(who == 2, np.where(buys, sol, -sol), 0.0))[k],
           np.full(len(k), sol[0] * buy[0]), 1 - bought[k] / n, np.maximum.accumulate(sol)[k], typical, np.sqrt(np.maximum(0, np.cumsum(logs**2)[k] / many - typical**2)), np.cumsum(app > 0)[k] / n,
           np.cumsum(np.r_[0, gap[1:] == 0])[k] / n, np.log(x[k] / np.maximum.accumulate(x)[k]), np.log(x[k] / x[0])]
    for s in WINDOWS_S:
        j = np.searchsorted(t, now - s, "right") - 1  # the last trade before the window, -1 if there is none
        old = np.maximum(j, 0)
        out += [total[k] - np.where(j >= 0, total[old], 0) for total in (paid, got, bought, came)]
        out.append(np.log(x[k] / x[old]))
    out += [np.minimum(60, now - t[np.maximum(k - 1, 0)]), np.minimum(60, now - t[np.maximum(k - 10, 0)])]
    return np.stack(out, 1)


def opinions(nets: Sequence[Transformer], ids: np.ndarray, at: np.ndarray) -> np.ndarray:
    """What the radar's nets answer right after each of these trades: will it crash, and is whoever traded last one of a team? (moments, 2)"""
    n, out = np.asarray(at, int) + 1, np.zeros((len(at), 2))
    early, late = np.flatnonzero(n <= LENGTH), np.flatnonzero(n > LENGTH)
    for net in nets:
        if len(early):
            out[early] += net.forward(ids[None, :min(LENGTH, int(n[early].max()))])[1][0, n[early] - 1][:, [CRASH, WALLET]]
        for a in range(0, len(late), 48):
            part = late[a:a + 48]
            out[part] += net.forward(np.stack([ids[seen(int(m))] for m in n[part]]))[1][:, -1, [CRASH, WALLET]]
    return out / len(nets)


def opinion_now(nets: Sequence[Transformer], raw: np.ndarray) -> np.ndarray:
    """The same for right now, after the last trade."""
    ids = tokens(raw[seen(len(raw))])[None]
    return np.mean([net.forward(ids)[1][0, -1, [CRASH, WALLET]] for net in nets], 0)


def results(raw: np.ndarray, at: np.ndarray, hold_s: float = HOLD_S) -> np.ndarray:
    """What buying after each of these trades and selling ``hold_s`` later made, in %: all fees, our own effect on the price, and both orders come in late.
    If nobody trades anymore, the last price anybody paid counts."""
    age, x, last = raw[:, 6], START_SOL + PER_PERCENT * raw[:, 5], len(raw) - 1

    def filled(wait: float) -> np.ndarray:
        return np.clip(np.searchsorted(age, age[at] + LATE + round(wait / SLOT_S), "right") - 1, at, last)

    return np.array([_result(x[out], _buy(x[into])) for into, out in zip(filled(0), filled(hold_s), strict=True)])
