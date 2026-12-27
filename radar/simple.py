"""The crash radar for your own code. Needs only NumPy.

    from radar.simple import crash_chance
    crash_chance([("creator", 18.0, 400_000_000, 1000), ("wallet 2", 0.2, 3_100_000, 1003), ...])

A trade is (wallet, SOL, tokens, slot), in the order of the chain, beginning with the creator's own purchase. SOL is what went into the curve, below zero
for a sale. Wallets can be any names. If you know the program a trade went through, add its number as a fifth value (radar/events.py), that helps a bit.

From the command line:  crash-radar trades.csv   (columns wallet, sol, tokens, slot)   or   crash-radar --example
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from radar.events import raw_trades
from radar.predict import Radar

EXAMPLE = Path(__file__).parent / "example.csv"
START_SOL, CURVE_SOL = 30.0, 85.005359056  # the curve starts with 30 virtual SOL, and is full after 85 real ones


@dataclass(frozen=True)
class Opinion:
    chance: float | None  # that one person is about to crash this coin. None with fewer than 8 trades
    alarm: bool
    level: float  # the alarm rings above this
    suspects: list[Hashable]  # wallets that probably belong to the same person
    trades: int


@cache
def _radar() -> Radar:
    return Radar.load()


def crash_chance(trades: Iterable[Sequence], *, suspects: bool = True) -> Opinion:
    """What the radar thinks after these trades. ``suspects=False`` is faster, when only the chance is needed."""
    radar, number, held = _radar(), {}, {}
    wallet, sol, gap, part, progress, app, inside, last = [], [], [], [], [], [], 0.0, None
    for who, amount, tokens, slot, *program in trades:
        n, before = number.setdefault(who, len(number)), held.get(who, 0.0)
        held[who] = before + tokens if amount > 0 else before - tokens
        inside += amount
        wallet.append(n)
        sol.append(amount)
        gap.append(0 if last is None else max(0, slot - last))
        part.append(0.0 if amount > 0 else 1.0 if before <= 0 else min(1.0, tokens / before))
        progress.append(100 * min(1.0, max(0.0, inside / CURVE_SOL)))
        app.append(program[0] if program else 0)
        last = slot if last is None else max(last, slot)
    if len(wallet) < radar.first:
        return Opinion(None, False, radar.alarm, [], len(wallet))
    raw = raw_trades(np.array(wallet), np.array(sol, float), np.array(gap), np.array(part), np.array(progress), np.array(app))
    chance = radar.chance(raw)
    found: list[Hashable] = []
    if suspects:
        names = list(number)
        found = [names[n] for n, score in sorted(radar.wallets(raw, np.array(wallet)).items()) if score > radar.meta["suspect"]]
    return Opinion(chance, chance is not None and chance > radar.alarm, radar.alarm, found, len(wallet))


def read_csv(path: Path) -> list[tuple]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [(r["wallet"], float(r["sol"]), float(r["tokens"]), int(r["slot"]), *([int(r["app"])] if r.get("app") else [])) for r in csv.DictReader(f)]


def main() -> int:
    given = sys.argv[1:]
    if len(given) != 1 or given[0] in ("-h", "--help"):
        print("crash-radar trades.csv     a file with the columns wallet, sol, tokens, slot (sol below zero for a sale)\ncrash-radar --example      a real coin that was crashed 21 seconds after its launch")
        return 0 if given else 2
    path = EXAMPLE if given[0] == "--example" else Path(given[0])
    if not path.is_file():
        print(f"There is no file {path}.")
        return 2
    try:
        trades = read_csv(path)
    except (KeyError, ValueError) as exc:
        print(f"This file cannot be read: it needs the columns wallet, sol, tokens, slot ({type(exc).__name__}: {exc}).")
        return 2
    for n in sorted({15, 30, 60, 120, len(trades)}):
        if n <= len(trades) and (said := crash_chance(trades[:n])).chance is not None:
            print(f"after {n:4} trades: {said.chance:6.1%} chance of a crash{'  ALARM' if said.alarm else ''}{f', {len(said.suspects)} of {len({t[0] for t in trades[:n]})} wallets look like one person' if said.suspects else ''}")
    if len(trades) < _radar().first:
        print(f"It needs at least {_radar().first} trades to say something, this file has {len(trades)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
