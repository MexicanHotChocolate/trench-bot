"""How long until a bot's profit is proven, and how often would luck pass as proof?  python -m tools.proof_report

Uses the results of the 1,847 published paper trades (results/paper_trades.csv), shifted so that the average is the edge in question. A real edge of a bot
could look different, so the numbers of trades are only a rough guide. The guarantee against luck does not depend on them (trainer/paper_ledger.py).
"""

from __future__ import annotations

import csv
import functools
import sys

import numpy as np

from config import PROJECT_ROOT
from trainer.paper_ledger import PROOF_BETS, PROOF_MONEY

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


def main() -> int:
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
