"""pump.fun's own buying after a graduation, measured in the recordings.  python -m paper.experiments.boost FOLDER

Since July 2026 pump.fun keeps 17.6 SOL of every graduate back and buys the coin with it ("BOOST"). How exactly isn't documented. In the recordings it is one
new wallet per coin that buys on a clock and never sells. My recorder misses some trades, so a pause of 22 or 33 seconds counts as one or two missed buys.
"""

from __future__ import annotations

import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from paper.experiments.common import keep
from tools.after_report import NORMAL_SOL

EVERY_S = 11.0
Trade = tuple[float, str, bool, float]  # seconds after graduation, wallet, bought?, SOL


def on_the_clock(trades: list[Trade]) -> list[tuple[float, float]] | None:
    """(second, SOL) of every buy by the wallet that only buys, about every 11 seconds, at least 8 times. None if there is no such wallet."""
    by: dict[str, list[Trade]] = defaultdict(list)
    for trade in trades:
        by[trade[1]].append(trade)
    found = []
    for own in by.values():
        if len(own) >= 8 and all(bought for _, _, bought, _ in own):
            gaps = np.diff([t for t, *_ in own])
            steps = np.round(gaps / EVERY_S)
            if np.mean((steps >= 1) & (np.abs(gaps - EVERY_S * steps) <= 2)) >= 0.8 and 0.25 < np.median([sol for *_, sol in own]) < 1.2:
                found.append([(t, sol) for t, _, _, sol in own])
    return max(found, key=len) if found else None


def recorded(folder: Path) -> list[tuple[list[Trade], float]]:
    """(trades, last second heard) of every normal pool that was heard from its graduation on for at least 6.5 minutes."""
    coins, start, first = defaultdict(list), {}, {}
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'pool_trades'").fetchone():
            start.update(db.execute("SELECT mint, ts FROM completed").fetchall())
            for mint, ts, who, bought, sol, pool in db.execute("SELECT mint, ts, user_address, is_buy, quote, pool_quote FROM pool_trades ORDER BY slot, rowid"):
                if mint in start:
                    first.setdefault(mint, (ts, pool / 1e9))
                    coins[mint].append((float(ts - first[mint][0]), who, bool(bought), sol / 1e9))
        db.close()
    return [(own, own[-1][0]) for mint, own in coins.items() if first[mint][1] >= NORMAL_SOL and first[mint][0] - start[mint] <= 60 and own[-1][0] >= 390]


def main() -> int:
    if len(sys.argv) != 2:
        print("python -m paper.experiments.boost FOLDER")
        return 2
    coins = [on_the_clock(own) for own, _ in recorded(Path(sys.argv[1]))]
    rows = []
    for own in filter(None, coins):
        t, sol = np.array(own).T
        gaps = np.diff(t)
        buys = 1 + int(np.round(gaps / EVERY_S).clip(1).sum())
        rows.append({"every": float(np.median(gaps[gaps < 16])), "heard": len(own), "buys": buys, "sol_heard": round(float(sol.sum()), 2), "sol": round(float(sol.mean() * buys), 2),
                     "last_minute": round(float(t[-1] / 60), 2)})
    middle = {k: round(float(np.median([r[k] for r in rows])), 2) for k in rows[0]}
    print(f"{len(rows)} of {len(coins)} graduates have such a wallet. In the middle: {middle}")
    print(f"last buy between minute {min(r['last_minute'] for r in rows)} and {max(r['last_minute'] for r in rows)}")
    keep("boost", {"graduates": len(coins), "with": len(rows), "middle": middle, "coins": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
