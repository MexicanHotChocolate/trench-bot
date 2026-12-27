"""The pilot keeps learning from every coin the bot hears.  python -m pilot.grow

It doesn't need to buy a coin to learn from it. The recording says what every possible purchase in it would have made, so an hour of listening teaches as
much as thousands of trades. After ``MIN_NEW`` new coins it learns again. The newest coins are kept away from the new pilot, then the old and the new one
both say what happens in exactly those. The new one only takes over if it clearly knows more, and if an account doesn't clearly shrink with it.

It used to be about the money alone. But a good pilot buys in maybe 2 of 100 coins, so a test had a handful of purchases and luck decided. What it knows
gets measured at every moment of every coin.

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
from radar.grow import PAST, _end_with, _swap, trouble, watched
from radar.predict import Radar

MIN_NEW = 500  # coins since the last round: an hour or two of pump.fun
MOST = 20_000  # the newest ones: two or three days of listening
SMALL_PC_GB, MOST_THERE = 3.0, 6000  # with less free memory than that it learns from fewer
TEST_SHARE, LEAST_TEST = 0.25, 400  # the newest coins are the test: half of what the bot heard itself, at least so many, but never more than this share of all
FAIR = 100  # coins that neither of them has learned
SURE = 0.8  # the new pilot must know more in this share of re-drawn tests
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


def known(folder: Path = PAST) -> list[Coin]:
    """What it can learn from before the bot has heard anything itself: the recordings, and every past day somebody put there (tools/past_day.py). With the
    day in October it knew three times as much about people it had never seen."""
    coins = load()
    for day in sorted(folder.glob("*/coins")):
        coins += unpack(d) if (d := read(sorted(day.glob("coins_*.npz")))) else []
    return coins


def duel(old: Pilot, new: Pilot, coins: list[Coin]) -> dict[str, Any]:
    """Both look at the same coins. ``wiser``: how sure it is that the new one knows more about them. And both trade them: a coin without a purchase is a
    zero, so buying nothing beats losing. ``sure`` and ``poorer``: how sure it is that an account grows faster or slower with the new one."""
    said = [[p.edges(c["x"]) for c in coins] for p in (old, new)]
    usual = float(np.mean([c["target"].mean() for c in coins]))
    wrong = np.array([[float(((c["target"] - s - p.needs) ** 2).mean()) for c, s in zip(coins, own, strict=True)] for p, own in zip((old, new), said, strict=True)])
    clueless = float(np.mean([((c["target"] - usual) ** 2).mean() for c in coins]))
    made = [first_buys(coins, [twice(s) for s in own], 0.0) for own in said]
    grew = [np.where(np.isnan(m), 0.0, growth(np.nan_to_num(m))) for m in made]
    drawn = np.random.default_rng(0).integers(0, len(coins), (1000, len(coins)))
    richer, wiser = (grew[1] - grew[0])[drawn].mean(1), float(((wrong[0] - wrong[1])[drawn].mean(1) > 0).mean())
    average = [round(float(np.nanmean(m)), 2) if (~np.isnan(m)).any() else 0.0 for m in made]
    return {"trades": [int((~np.isnan(m)).sum()) for m in made], "average": average, "growth": [round(float(g.sum()), 2) for g in grew], "sure": round(float((richer > 0).mean()), 2),
            "poorer": round(float((richer < 0).mean()), 2), "knows": [round(100 * (1 - float(w.mean()) / max(1e-9, clueless)), 1) for w in wrong], "wiser": round(wiser, 2)}


def grow(folder: Path, base: list[Coin] | None = None, *, workers: int = 2, say: Callable[[str], None] = print) -> dict[str, Any] | None:
    """One round. None when there is not enough new to learn from."""
    fresh = new_coins(folder)
    if fresh < MIN_NEW:
        say(f"Not enough yet: {fresh} new coins, it takes {MIN_NEW}.")
        return None
    began = time.time()
    most = _most()
    heard = collected(folder, most)
    before = sorted(known() if base is None else base, key=lambda c: c["start"])
    coins = sorted(before[-max(1, most - len(heard)):] + heard, key=lambda c: c["start"])  # what the bot heard itself always counts, however old the rest is
    try:
        radar = Radar.newest(folder)
    except Exception:  # its own weights are damaged: the ones it came with are always there
        radar = Radar.load()
    try:
        old = Pilot.newest(folder)
    except Exception:
        old = Pilot.load()
    cut = len(coins) - min(int(len(coins) * TEST_SHARE), max(LEAST_TEST, len(heard) // 2))
    cut = max(cut, sum(c["start"] <= old.meta["until"] for c in coins))  # the old one would win every test about coins it has learned
    if len(coins) - cut < FAIR:
        say(f"Only {len(coins) - cut} coins are new for both, it takes {FAIR}.")
        return None
    prepare(coins, radar, workers)
    new = fit(coins[:cut], say)
    new.pickier = old.pickier  # reality counts for both
    result = duel(old, new, coins[cut:])
    won = result["wiser"] >= SURE and result["poorer"] < SURE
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
    knows = f"it knows {r['knows'][1]:.1f}% of what happens in the newest {r['tested_on']:,} coins, the old one {r['knows'][0]:.1f}%. " if "knows" in r else f"on the newest {r['tested_on']:,} coins: "
    return (f"The AI pilot {'learned something new' if r['used'] else 'trained, but the old one stays'}: {knows}The old one made {r['average'][0]:+.1f}% on {r['trades'][0]} purchases there, "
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
