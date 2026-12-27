"""How close is each bot to proof, how long does proof take, and how often would luck pass for it?  python -m tools.proof_report

First your own bots: their trades with their current rules, and how many more it takes if they go on exactly like that. Then a general table from the
results of the 1,847 published paper trades (results/paper_trades.csv), shifted so that the average is the edge in question. A real edge could look
different, so the numbers of trades are only a rough guide. The guarantee against luck does not depend on them (trainer/paper_ledger.py).
"""

from __future__ import annotations

import csv
import functools
import math
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from config import PROJECT_ROOT, get_settings
from db.filters import CLOSED_TRADES, LAST_CHANGES
from trainer.paper_ledger import PROOF_BETS, PROOF_MONEY, proof

BOTS, TRADES = 20, (100, 300, 1000, 3000)


@functools.lru_cache
def published() -> np.ndarray:
    with (PROJECT_ROOT / "results" / "paper_trades.csv").open(encoding="utf-8") as f:
        return np.array([float(r["roi_pct"]) / 100 for r in csv.DictReader(f) if r["exit_reason"] != "entry_reverted"])


def _drawn(edge: float, bots: int, trades: int) -> np.ndarray:
    results = published()
    return np.random.default_rng(1).choice(results - results.mean() + edge, (bots, trades))


def money(x: np.ndarray) -> np.ndarray:
    """What the gamblers have after every trade of every bot, as in trainer/paper_ledger.py proof()."""
    return np.mean([np.exp(np.cumsum(np.log(np.maximum(1e-9, 1 + bet * x)), 1)) for bet in PROOF_BETS], 0)


def luck(trades: int, bots: int, edge: float) -> float:
    """The share of bots with this average result per trade that are proven at some point within so many trades."""
    return float((money(_drawn(edge, bots, trades)) >= PROOF_MONEY).any(1).mean())


def old_rule(trades: int, bots: int, edge: float) -> float:
    """The same for the first rule: 50 trades or more and a t-value of 2, looked at after every trade."""
    x, n = _drawn(edge, bots, trades), np.arange(1, trades + 1)
    mean = np.cumsum(x, 1) / n
    spread = np.sqrt(np.maximum(1e-12, (np.cumsum(x * x, 1) - n * mean * mean) / np.maximum(1, n - 1)) / n)
    return float((mean / spread >= 2)[:, 49:].any(1).mean())


def still_needed(rois: Sequence[float]) -> int | None:
    """How many more trades until proof if they go on like these (in %). None if they never get there that way."""
    logs = [[math.log(max(1e-9, 1 + bet * roi / 100)) for roi in rois] for bet in PROOF_BETS]
    goal = math.log(PROOF_MONEY * len(PROOF_BETS))  # one gambler alone must get everybody there
    left = [max(0.0, goal - sum(x)) / (sum(x) / len(x)) for x in logs if sum(x) > 1e-9]
    return math.ceil(min(left)) if left else None


def bots(database: Path) -> list[str]:
    """One line for every bot that has traded with its current rules."""
    if not database.exists():
        return []
    db = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        changed, names = dict(db.execute(LAST_CHANGES)), dict(db.execute("SELECT bot_id, strategy_type FROM bot_genomes WHERE is_alive = 1"))
        trades: dict[str, list[tuple[int, float, int]]] = {}
        for bot, entered, net, spent, closed in db.execute(CLOSED_TRADES, (0,)):
            if bot in names and int(entered or 0) >= int(changed.get(bot) or 0) and spent:
                trades.setdefault(bot, []).append((int(entered or 0), 100.0 * (net or 0) / spent, int(closed or 0)))
    except sqlite3.OperationalError:  # a database from before the bots kept a record of their rules
        return []
    finally:
        db.close()
    lines = []
    for bot, record in sorted(trades.items(), key=lambda t: -len(t[1])):
        rois = [roi for _, roi, _ in record]
        result, more = proof(rois, [(opened, closed) for opened, _, closed in record]), still_needed(rois)
        pace = len(rois) / max(1.0, (record[-1][0] - record[0][0]) / 3.6e6)
        if result["proven"]:
            say = "proven"
        elif len(rois) < 30:
            say = "too few trades to say anything"
        elif more is None:
            say = "not with these results"
        else:
            hours = more / pace
            say = "not within a year" if hours > 365 * 24 else f"about {more:,} more trades like these, " + ("an hour or so" if hours < 1.5 else f"{hours:,.0f} hours" if hours < 72 else f"{hours / 24:,.0f} days") + " at this pace"
        lines.append(f"{bot:12}{names[bot]:20}{len(rois):>7}{pace:>10.1f}{result['mean']:>+10.1f}%{result['money']:>10.2f}   {say}")
    return lines


def main() -> int:
    if mine := bots(Path(get_settings().db_path)):
        print(f"Your bots. The gamblers start with 1 and have to get to {PROOF_MONEY:.0f}:\n")
        print(f"{'bot':12}{'rules':20}{'trades':>7}{'an hour':>10}{'average':>11}{'now have':>10}   until proof")
        print("\n".join(mine) + "\n\nOne lucky trade can make this look much too short, so take it seriously only after a hundred or so.\n")
    r = published()
    print(f"{len(r):,} published trades: {100 * r.mean():+.1f}% on average, and a single one is typically {100 * r.std():.0f} points away from that.\n")
    print("How many bots would be called proven, by what they really make on each trade:\n")
    print(f"{'average per trade':20}" + "".join(f"{f'within {n:,} trades':>22}" for n in TRADES))
    for edge in (0.0, 0.05, 0.1, 0.2):
        print(f"{'nothing' if edge == 0 else f'+{edge:.0%}':20}" + "".join(f"{luck(n, 1000, edge):>22.0%}" for n in TRADES))
    one, before = luck(300, 4000, 0.0), old_rule(300, 4000, 0.0)
    print(f"\n{BOTS} bots without any edge, 300 trades each: at least one of them is called proven in {1 - (1 - one) ** BOTS:.0%} of the cases, with the first rule it was {1 - (1 - before) ** BOTS:.0%}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
