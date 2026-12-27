"""The pilot keeps learning from every coin the bot hears.  python -m pilot.grow

It doesn't need to buy a coin to learn from it. The recording says what every possible purchase in it would have made, so an hour of listening teaches as
much as thousands of trades. After ``MIN_NEW`` new coins it learns again. The newest quarter of the coins is kept away from the new pilot, then the old and
the new one both trade exactly those. The new one only takes over if an account grows faster with it, and not just by luck.

What a recording can't say is how the bot's own orders really end (pilot/reality.py). The bot starts this by itself (trainer/tournament.py).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from pilot.model import OWN, Pilot, twice
from pilot.train import (
    LEAST_TRADES,
    Coin,
    first_buys,
    fit,
    growth,
    load,
    prepare,
    unpack,
)
from radar.collect import read
from radar.grow import _end_with, _swap, trouble, watched
from radar.predict import Radar

MIN_NEW = 500  # coins since the last round: an hour or two of pump.fun
MOST = 20_000  # the newest ones: two or three days of listening
SMALL_PC_GB, MOST_THERE = 3.0, 6000  # with less free memory than that it learns from fewer
TEST_SHARE, LEAST_BUYS = 0.25, 30
SURE = 0.8  # the new pilot must be ahead in this share of re-drawn tests
HISTORY = "pilot_history.json"
TROUBLE = "pilot_trouble.txt"


def history(folder: Path) -> list[dict[str, Any]]:
    try:
        rounds = json.loads((folder / HISTORY).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return rounds if isinstance(rounds, list) else []


def new_coins(folder: Path) -> int:
    """Coins worth learning from since the last round."""
    since, many = max((r.get("until", 0) for r in history(folder)), default=0), 0
    for path in folder.glob("coins_*.npz"):
        if path.stat().st_mtime > since:
            d = read([path])
            many += int((d["from_birth"] & (d["trades"] >= LEAST_TRADES) & (d["start"] > since)).sum()) if "from_birth" in d else 0
    return many


def _most() -> int:
    import psutil

    return MOST if psutil.virtual_memory().available > SMALL_PC_GB * 1e9 else MOST_THERE


def collected(folder: Path, most: int = MOST) -> list[Coin]:
    coins: list[Coin] = []
    for path in sorted(folder.glob("coins_*.npz"), reverse=True):
        coins += unpack(d) if (d := read([path])) else []
        if len(coins) >= most:
            break
    return sorted(coins, key=lambda c: c["start"])[-most:]


def duel(old: Pilot, new: Pilot, coins: list[Coin]) -> dict[str, Any]:
    """Both trade the same coins. A coin without a purchase is a zero, so buying nothing beats losing."""
    made = [first_buys(coins, [twice(p.edges(c["x"])) for c in coins], 0.0) for p in (old, new)]
    grew = [np.where(np.isnan(m), 0.0, growth(np.nan_to_num(m))) for m in made]
    drawn = np.random.default_rng(0).integers(0, len(coins), (1000, len(coins)))
    ahead = float(((grew[1] - grew[0])[drawn].mean(1) > 0).mean())
    average = [round(float(np.nanmean(m)), 2) if (~np.isnan(m)).any() else 0.0 for m in made]
    return {"trades": [int((~np.isnan(m)).sum()) for m in made], "average": average, "growth": [round(float(g.sum()), 2) for g in grew], "sure": round(ahead, 2)}


def grow(folder: Path, base: list[Coin] | None = None, *, workers: int = 2, say: Callable[[str], None] = print) -> dict[str, Any] | None:
    """One round. None when there is not enough new to learn from."""
    fresh = new_coins(folder)
    if fresh < MIN_NEW:
        say(f"Not enough yet: {fresh} new coins, it takes {MIN_NEW}.")
        return None
    began = time.time()
    most = _most()
    coins = sorted((load() if base is None else base) + collected(folder, most), key=lambda c: c["start"])[-most:]
    try:
        radar = Radar.newest(folder)
    except Exception:  # its own weights are damaged: the ones it came with are always there
        radar = Radar.load()
    prepare(coins, radar, workers)
    cut = int(len(coins) * (1 - TEST_SHARE))
    try:
        old = Pilot.newest(folder)
    except Exception:
        old = Pilot.load()
    new = fit(coins[:cut], say)
    new.pickier = old.pickier  # reality counts for both
    result = duel(old, new, coins[cut:])
    won = result["growth"][1] > result["growth"][0] and result["sure"] >= SURE and result["trades"][1] >= LEAST_BUYS
    if won:
        trial = folder / "pilot_trial.npz"
        new.save(trial)
        won = _swap(trial, folder / OWN)
    entry = {"ts": int(time.time()), "senses": new.meta.get("senses", ""), "coins": cut, "tested_on": len(coins) - cut, **result, "used": won, "until": min(int(began), coins[-1]["start"]), "took_s": round(time.time() - began)}
    part = folder / (HISTORY + ".part")
    part.write_text(json.dumps([*history(folder), entry][-500:]), encoding="utf-8")
    part.replace(folder / HISTORY)
    say(tell(entry))
    return entry


def stumbled(folder: Path) -> str:
    return trouble(folder, TROUBLE)


def tell(r: dict[str, Any]) -> str:
    return (f"The AI pilot {'learned something new' if r['used'] else 'trained, but the old one stays'}: on the newest {r['tested_on']:,} coins the old one made {r['average'][0]:+.1f}% on {r['trades'][0]} purchases, "
            f"the new one {r['average'][1]:+.1f}% on {r['trades'][1]}")


def main() -> int:
    from radar.watch import HOME

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--parent", type=int, help="stop when this process ends")
    options = parser.parse_args()
    if options.parent:
        threading.Thread(target=_end_with, args=(options.parent,), daemon=True).start()
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)  # never slow down the bot
    return watched(HOME, TROUBLE, lambda: grow(HOME, workers=options.workers))


if __name__ == "__main__":
    sys.exit(main())
