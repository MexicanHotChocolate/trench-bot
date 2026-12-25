"""Which creators' launches pay? Every launch the bot heard whose creator put in 3 SOL or more, by the exact amount.

    python -m tools.ride_report            amounts seen in 3+ launches
    python -m tools.ride_report --min 5    seen in 5+

Whoever pumps coins for a living uses the same amount every time (streams/operators.py). The numbers are what riding each launch would have
made: in about a second after it, out 30 seconds later, fees paid. One bot rides every launch with 17+ SOL, another only the amounts whose last
launches paid; the end of the report compares what both really made on paper.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from config import get_settings


def average(results: Sequence[float]) -> str:
    n = len(results)
    if not n:
        return "nothing yet"
    mean = sum(results) / n
    spread = math.sqrt(sum((r - mean) ** 2 for r in results) / n) / math.sqrt(n)
    return f"{mean:+6.1f}% each (±{spread:.1f}), {100 * sum(r > 0 for r in results) / n:3.0f}% won"


def by_amount(rides: Iterable[tuple[float, float, float]], least: int) -> list[tuple[float, list[float], float]]:
    """(amount, results oldest first, last seen), best average first."""
    seen: dict[float, list[float]] = defaultdict(list)
    last: dict[float, float] = {}
    for ts, sol, pct in rides:
        seen[round(sol, 2)].append(pct)
        last[round(sol, 2)] = ts
    return sorted(((sol, r, last[sol]) for sol, r in seen.items() if len(r) >= least), key=lambda x: -sum(x[1]) / len(x[1]))


def report(db_path: Path, least: int = 3) -> list[str]:
    if not db_path.exists():
        return ["No recordings yet. Let the bot run for a few hours first."]
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'launch_rides'").fetchone():
            return ["This database is from before the launch rides. Start the bot once."]
        rides = conn.execute("SELECT ts, sol, pct FROM launch_rides ORDER BY ts").fetchall()
        real = conn.execute("SELECT bot_id, net_realized_roi_pct FROM positions_ledger WHERE strategy_type = 'launch_ride' AND closed_ts_ms IS NOT NULL "
                            "AND status != 'REVERTED_ENTRY'").fetchall()
    finally:
        conn.close()
    if not rides:
        return ["No launch with 3+ SOL from its creator yet. Let the bot run for a few hours first."]
    lines = [f"{len(rides)} launches with 3+ SOL from their creator, riding all of them: {average([p for _t, _s, p in rides])}",
             f"with 17+ SOL ({sum(s >= 17 for _t, s, _p in rides)}): {average([p for _t, s, p in rides if s >= 17])}", "",
             "creator's buy   launches   last seen      riding every one of them"]
    for sol, results, last in by_amount(rides, least):
        lines.append(f"{sol:9.2f} SOL   {len(results):8}   {time.strftime('%m-%d %H:%M', time.localtime(last))}    {average(results)}")
    bots: dict[str, list[float]] = defaultdict(list)
    for bot, roi in real:
        bots[bot].append(float(roi or 0.0))
    lines += ["", "What the launch riders really made on paper:"] + ([f"  {bot}: {len(r)} rides, {average(r)}" for bot, r in sorted(bots.items())] or ["  no rides yet"])
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Which creators' launches pay?")
    parser.add_argument("--min", type=int, default=3, help="only amounts seen in at least this many launches")
    print("\n".join(report(get_settings().db_path, parser.parse_args().min)))


if __name__ == "__main__":
    main()
