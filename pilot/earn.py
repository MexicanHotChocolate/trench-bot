"""May the AI bet the normal size? Only while its last paper trades are up.  python -m pilot.earn

Its promises are worth nothing by themselves: on October 15, 2026 it promised a profit 185 times and lost 8.8% on average. But a bad day shows. So it always
trades small amounts on paper, and it has to earn everything else: the last 50 coins it bought have to be up, and that has to hold in 80% of 2,000 re-drawn
tries, so that one lucky trade isn't enough. The first 20 coins never count as enough.

That's a brake and no proof. An AI without any edge still gets through about one time in six. Proof is what the gamblers in luck/ do, and a bot needs both
(trainer/training.py).
"""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

LAST, LEAST, SURE, DRAWS = 50, 20, 0.8, 2000  # 27 mixes of 30 to 100, 10 to 30 and 70 to 90% all said the same about October (docs/pilot.md)
COINS = ("SELECT avg(net_realized_roi_pct) FROM positions_ledger WHERE strategy_type = 'pilot' AND closed_ts_ms > ? AND status != 'REVERTED_ENTRY' AND net_realized_roi_pct IS NOT NULL "
         "GROUP BY mint_or_symbol ORDER BY max(closed_ts_ms) DESC LIMIT ?")


def chance(results: Sequence[float]) -> float:
    """How sure it is that the last ``LAST`` of these results in % are up on average: the share of re-drawn tries that are."""
    r = np.asarray(results, float)[-LAST:]
    return float((r[np.random.default_rng(0).integers(0, len(r), (DRAWS, len(r)))].mean(1) > 0).mean()) if len(r) else 0.0


def may_bet(results: Sequence[float]) -> bool:
    return len(results) >= LEAST and chance(results) >= SURE


def earned(results: Sequence[float]) -> np.ndarray:
    """For each of these purchases: would it have been allowed to bet, knowing only the ones before it?"""
    return np.array([may_bet(results[:k]) for k in range(len(results))], bool)


def coins(database: Path, since_ms: int = 0) -> list[float]:
    """What the pilot bots made in each of the last coins, oldest first. Several bots in one coin are one result, they win and lose together."""
    db = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        return [float(r) for r, in db.execute(COINS, (since_ms, LAST))][::-1]
    finally:
        db.close()


def check(results: Sequence[float]) -> dict[str, Any]:
    last = list(results)[-LAST:]
    return {"coins": len(last), "needed": LEAST, "average": round(float(np.mean(last)), 2) if last else 0.0, "sure": round(chance(last), 2), "may_bet": may_bet(last)}


def tell(r: dict[str, Any]) -> str:
    if r["coins"] < r["needed"]:
        return f"It has to earn bigger bets: it takes {r['needed']} coins on paper, and it has {r['coins']}."
    return (f"In its last {r['coins']} coins it made {r['average']:+.1f}% on average. Drawn again and again they are up in {r['sure']:.0%} of the tries, and it takes {SURE:.0%}. "
            + ("So it has earned bigger bets, but it only gets them if its profit is proven too." if r["may_bet"] else "So it only gets small bets."))


def main() -> int:
    from config import get_settings
    from pilot.account import everything
    from pilot.reality import since

    print("What it would have changed, in the tests on coins the AI hadn't learned from. 1 bet means: everything that was put into one purchase.\n")
    for name, test in everything().items():
        r = np.array(test["results"], float)
        ok = earned(r)
        print(f"{name}\n  every purchase:      {len(r):3} bets, {r.sum() / 100:+6.1f} bets won or lost\n  only when earned:    {ok.sum():3} bets, {r[ok].sum() / 100:+6.1f}\n")
    database = Path(get_settings().db_path)
    print("Your bot: " + (tell(check(coins(database, since()))) if database.exists() else "there is no database yet. Start it first."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
