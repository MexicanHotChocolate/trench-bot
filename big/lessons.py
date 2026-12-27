"""Turns coins into lessons for a big pretrained model (big/README.md). Needs only NumPy.

Every trade becomes one "word" out of ten small numbers, the same ten the crash radar reads (radar/events.py). After every word there can be three questions:
will this coin crash, does this wallet belong to the person who will crash it, and does buying right now pay (what the pilot learns)?
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pilot import train as pilot
from pilot.look import results
from radar import train as radar
from radar.collect import read
from radar.events import INPUTS, tokens

QUESTIONS = ("crash", "one of them", "pays")
CRASH, WALLET, PAYS = range(3)
LONGEST, HEAD = 256, 32  # it sees the first 32 trades of a coin and the newest 224
PAY_SCALE = 10.0  # the growth in % gets divided by this, so all three answers are about as big
FALSE_WALLETS = 0.3  # how much a wallet in a coin that doesn't crash counts


@dataclass
class Lesson:
    ids: np.ndarray  # (trades, 10 small numbers)
    truth: np.ndarray  # (trades, 3 questions)
    counts: np.ndarray  # (trades, 3): how much each answer counts, 0 where nobody asks
    start: int
    crash: bool
    born: bool


def lessons(d: dict[str, np.ndarray], pays: bool = True) -> list[Lesson]:
    """From the files of the bot, the recordings or a past day. ``pays``: also ask if buying pays, that needs the most time to prepare."""
    buys = {c["row"]: c for c in pilot.unpack(d)} if pays else {}
    out = []
    for c in radar.unpack(d):
        n = len(c["ids"])
        truth, counts = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
        truth[:, CRASH], counts[radar.FIRST - 1:, CRASH] = c["crash"], float(c["born"])
        truth[:, WALLET], counts[1:, WALLET] = c["crew"], 1.0 if c["crash"] else FALSE_WALLETS
        if (b := buys.get(c["row"])) is not None:
            at = b["at"][b["at"] < n]
            truth[at, PAYS] = np.mean([pilot.growth(results(b["raw"], at, s)) for s in pilot.TEACH_S], 0) / PAY_SCALE
            counts[at, PAYS] = 1.0
        out.append(Lesson(c["ids"].astype(np.uint8), truth, counts, c["start"], c["crash"], c["born"]))
    return sorted(out, key=lambda lesson: lesson.start)


def seen(trades: int) -> np.ndarray:
    """Which trades it looks at if so many have happened."""
    return np.arange(trades) if trades <= LONGEST else np.r_[np.arange(HEAD), np.arange(trades - LONGEST + HEAD, trades)]


def batch(picked: Sequence[Lesson], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(words, which of them are real, truth, counts). Of a long coin it gets a random moment. Every coin counts the same, however long it lived."""
    views = [seen(n if (n := len(x.ids)) <= LONGEST or rng.random() < 0.4 else int(rng.integers(LONGEST, n + 1))) for x in picked]
    size = (len(picked), max(len(v) for v in views))
    ids, real = np.zeros((*size, len(INPUTS)), np.int64), np.zeros(size, np.int64)
    truth, counts = np.zeros((*size, 3), np.float32), np.zeros((*size, 3), np.float32)
    for row, (x, view) in enumerate(zip(picked, views, strict=True)):
        k = len(view)
        ids[row, :k], real[row, :k], truth[row, :k] = x.ids[view], 1, x.truth[view]
        counts[row, :k] = x.counts[view] / np.maximum(1, (x.counts[view] > 0).sum(0))
        if rng.random() < radar.HIDE_APP:
            ids[row, :k, -1] = 0
    return ids, real, truth, counts


def words(raw: np.ndarray) -> np.ndarray:
    """The words of a coin right now, cut to what the model sees. For asking it about a live coin."""
    return tokens(raw)[seen(len(raw))]


def everything(past: Path, pays: bool = True) -> list[Lesson]:
    """My recordings and every past day in data/past. Without a past day it takes the 2,520 coins of October that come with the code."""
    with np.load(radar.HERE / "coins.npz") as z:
        out = lessons({k: z[k] for k in z.files}, pays)
    days = [d for d in sorted(past.glob("*/coins")) if any(d.glob("coins_*.npz"))]
    for day in days:
        out += lessons(read(sorted(day.glob("coins_*.npz"))), pays)
    if not days:
        with np.load(radar.HERE / "october.npz") as z:
            out += lessons({k: z[k] for k in z.files}, pays)
    return sorted(out, key=lambda lesson: lesson.start)
