"""Does it make money? The honest answer, straight from the files the tests wrote.  python start.py numbers

Whoever explains this project, a person or an AI, should take the numbers from here and not from memory. Nothing in here is typed in by hand.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pilot import best_case, earn
from pilot.account import OCTOBER, PURCHASES, play

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "results" / "paper_trades.csv"  # what the 20 bots with rules did in November
START_SOL, SHARE = 0.33, 0.1  # about $20 in December 2026, and a tenth of it into every purchase


def facts() -> dict[str, Any]:
    october, recorded = (json.loads(p.read_text(encoding="utf-8")) for p in (OCTOBER, PURCHASES))
    unseen, live = october["the version that ships"], next(r for name, r in recorded.items() if name.startswith("Always learned"))
    with RULES.open(encoding="utf-8") as f:
        rules = [float(row["roi_pct"]) for row in csv.DictReader(f) if row["exit_reason"] != "entry_reverted"]  # an order that never went through lost nothing
    free = [way["no fees at all"]["average"] for way in json.loads(best_case.OUT.read_text(encoding="utf-8"))["orders"]["1 block"]["best 10%"].values() if isinstance(way, dict)]
    new = np.array(unseen["results"], float)
    return {"day": october["day"], "random": october["random"]["that day"], "unseen": unseen, "recorded": np.array(live["results"], float), "rules": rules, "free": (min(free), max(free)),
            "end": play(new, START_SOL, SHARE)["end"], "bets": int(earn.earned(new).sum()), "careful": play(new[earn.earned(new)], START_SOL, SHARE)["end"]}


def answer(f: dict[str, Any], yours: str) -> str:
    u, r = f["unseen"], f["recorded"]
    rows = [(f"The AI on a whole day it had never seen ({f['day']})", f"{u['average']:+.1f}%", f"{u['trades']} purchases, range {u['low']:+.0f}% to {u['high']:+.0f}%"),
            ("Buying at a random moment on that day", f"{f['random']:+.1f}%", ""),
            ("The AI in the recordings it was built on", f"{r.mean():+.1f}%", f"{len(r)} purchases. Most of that came from one single person"),
            ("The 20 bots with rules, in November", f"{np.mean(f['rules']):+.1f}%", f"{len(f['rules']):,} trades")]
    return "\n".join([
        "DOES IT MAKE MONEY? No, not yet. All of this is fake money, and nothing in here can send a real transaction.", "",
        "Average per trade, with all fees:", *(f"  {name:62}{value:>7}   {more}".rstrip() for name, value, more in rows), "",
        f"What about $20? {START_SOL} SOL would have become {f['end']:.2f} on the day it had never seen. With the rule that it has to earn its bets it",
        f"would still be {f['careful']:.2f}, because it bets {f['bets']} times then.", "",
        f"Is it the fees? No. With fast orders and no fees at all its favorite coins end up between {f['free'][0]:+.1f}% and {f['free'][1]:+.1f}%.", "",
        f"Your own bot: {yours}", "",
        "More: docs/pilot.md (the AI), docs/what-failed.md (everything that didn't work), paper/results.md (predictions, right and wrong)."])


def main() -> int:
    from config import get_settings
    from pilot.reality import since

    database = Path(get_settings().db_path)
    try:
        yours = earn.tell(earn.check(earn.coins(database, since()))) if database.exists() else "it hasn't run yet."
    except Exception as exc:  # an old or half-made database is no reason to keep the other numbers back
        yours = f"its database couldn't be read ({exc})."
    print(answer(facts(), yours))
    return 0


if __name__ == "__main__":
    sys.exit(main())
