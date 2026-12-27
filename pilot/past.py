"""Does it work on a completely different day?  python -m pilot.past FOLDER  (about 20 minutes)

FOLDER is a day that python -m tools.past_day has turned into coins. Everything the pilot learned so far came from a few hours in December, and most of its
profit there from a single person. A whole day has ten times more coins, so luck and single people matter a lot less. It asks three questions:

1. Does the version that ships make money on that day? It has never seen anything of it.
2. If it learned from that day, does it make money in my December recordings? Two months lie in between.
3. If it keeps learning during that day, like the running bot does, does it make money in the coins that come next? Once with everybody, and once without
   ever learning from the people it's asked about.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pilot.look import NAMES, SENSES
from pilot.model import Pilot, twice
from pilot.stress import ends_up
from pilot.train import (
    CAREFUL,
    SETTINGS,
    Coin,
    _learn,
    explained,
    first_buys,
    load,
    prepare,
    unpack,
    walk,
)
from radar.collect import read

OUT, OCTOBER = Path(__file__).parent / "october.json", "2026-10-15"  # the day the pages are about. Every other day gets its numbers into its own folder
LOOKS_AT = "the coin and its holders"  # what the training picks, see pilot/weights.npz
START, STEP = 2500, 500  # it begins to trade after so many coins (about five hours), and learns again after so many


def score(coins: Sequence[Coin], said: Sequence[np.ndarray], level: float = 0.0) -> dict[str, Any]:
    made = first_buys(coins, said, level)
    bought = ~np.isnan(made)
    r = made[bought]
    if len(r) < 2:
        return {"coins": len(coins), "trades": len(r)}
    half = 1.96 * float(r.std()) / len(r) ** 0.5
    return {"coins": len(coins), "trades": len(r), "won": round(float((r > 0).mean()), 2), "average": round(float(r.mean()), 1), "low": round(float(r.mean()) - half, 1), "high": round(float(r.mean()) + half, 1),
            "typical": round(float(np.median(r)), 1), "row_up": round(ends_up(r, [c["family"] for c, b in zip(coins, bought, strict=True) if b]), 2)}


def shipped(day: Sequence[Coin]) -> dict[str, Any]:
    """Also every single result, for pilot/account.py."""
    pilot = Pilot.load()
    said = [twice(pilot.edges(c["x"])) for c in day]
    return {**score(day, said), "results": [round(float(m), 2) for m in first_buys(day, said, 0.0) if not np.isnan(m)]}


def run(day: list[Coin], home: list[Coin], start: int = START, step: int = STEP) -> dict[str, Any]:
    columns, out = SENSES[LOOKS_AT], {}
    out["random"] = {"that day": round(float(np.mean([c["y"].mean() for c in day])), 1), "my recordings": round(float(np.mean([c["y"].mean() for c in home])), 1)}
    out["the version that ships"] = shipped(day)
    print(tell(out), flush=True)
    for name, settings in (("normal", SETTINGS), ("carefully", CAREFUL)):
        trees = _learn(day, columns, settings=settings)
        raw = [trees(c["x"][:, columns]) for c in home]
        out[f"learned from that day, trades my recordings, {name}"] = {"knows": round(explained(home, raw), 1), **score(home, [twice(s) for s in raw])}
        print(tell(out), flush=True)
        for strangers in (False, True):
            traded, said = walk(day, columns, settings, start=start, step=step, strangers=strangers)
            out[f"always learned from the past{', strangers only' if strangers else ''}, {name}"] = score(traded, said)
            print(tell(out), flush=True)
    return out


def tell(out: dict[str, Any]) -> str:
    """The newest result."""
    name, r = list(out.items())[-1]
    if "average" not in r:
        return f"{name}: {r.get('trades', 0)} purchases"
    return (f"{name}: {r['trades']} purchases in {r['coins']:,} coins, {r['average']:+.1f}% on average ({r['low']:+.1f} to {r['high']:+.1f}), {r['won']:.0%} won, 50 in a row end in profit in {r['row_up']:.0%}"
            + (f", knows {r['knows']:.1f}% of what happens" if "knows" in r else ""))


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    began = time.time()
    day = prepare(unpack(read(sorted((Path(sys.argv[1]) / "coins").glob("coins_*.npz")))), None)
    home = prepare(load(), None)
    for c in home:  # nobody knows it for the other day, so it can't be part of the question
        c["x"][:, NAMES.index("share from apps")] = np.nan
    print(f"{len(day):,} coins from that day, {len(home):,} from my recordings, after {time.time() - began:.0f} s", flush=True)
    out = {"day": time.strftime("%Y-%m-%d", time.gmtime(day[len(day) // 2]["start"])), "coins": len(day), "moments": sum(len(c["at"]) for c in day), **run(day, home)}
    file = OUT if out["day"] == OCTOBER else Path(sys.argv[1]) / "past.json"
    file.write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")
    print(f"saved {file} after {time.time() - began:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
