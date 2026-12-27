"""Do the pilot's paper trades end like it had expected? If they end worse, it gets pickier by exactly that much.  python -m pilot.reality

In the recordings every order gets in after a second. In the bot an order can be late, fail, or land in a block where everybody sells. The bot plays that
as honestly as it can (execution/), so its paper trades are the closest thing to the truth. With few trades luck decides, so the correction starts small
and only counts fully after a few hundred. It never makes the pilot bolder than it was.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from pilot.model import REALITY, Pilot
from pilot.train import growth

LEAST, SLOWLY = 20, 100  # trades: before the first nothing happens, and with the second half of the difference counts
MOST = 5.0
TRADES = ("SELECT p.closed_ts_ms, p.net_realized_roi_pct, p.entry_holders_json FROM positions_ledger p WHERE p.strategy_type = 'pilot' AND p.closed_ts_ms > ? AND p.status != 'REVERTED_ENTRY' "
          "AND p.entry_holders_json IS NOT NULL ORDER BY p.closed_ts_ms")


def trades(database: Path, since_ms: int = 0) -> list[tuple[float, float]]:
    """(the growth it promised at the purchase, the result in %) of every closed trade of a pilot bot."""
    db = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        if "entry_holders_json" not in {r[1] for r in db.execute("PRAGMA table_info(positions_ledger)")}:
            return []
        rows = db.execute(TRADES, (since_ms,)).fetchall()
    finally:
        db.close()
    return [(float(said), float(roi)) for _, roi, held in rows if (said := json.loads(held).get("promise")) is not None]


def check(found: list[tuple[float, float]]) -> dict[str, Any]:
    """The promise is stored as it was made, so being pickier today doesn't change what was promised yesterday."""
    if not found:
        return {"trades": 0, "pickier": 0.0}
    said, roi = np.array(found).T
    expected, real = float(said.mean()), float(growth(roi).mean())
    gap = max(0.0, expected - real) * len(found) / (len(found) + SLOWLY)
    return {"trades": len(found), "expected": round(expected, 3), "real": round(real, 3), "average": round(float(roi.mean()), 2), "pickier": round(min(MOST, gap), 3) if len(found) >= LEAST else 0.0}


def update(database: Path, folder: Path) -> dict[str, Any]:
    """Compares and writes down how picky the pilot has to be now. A newly trained pilot starts with a clean record."""
    pilot = Pilot.newest(folder)
    result = {**check(trades(database, int(1000 * pilot.meta.get("made", 0)))), "ts": int(time.time())}
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / (REALITY + ".part")
    part.write_text(json.dumps(result), encoding="utf-8")
    part.replace(folder / REALITY)
    return result


def tell(r: dict[str, Any]) -> str:
    if not r.get("trades"):
        return "The AI pilot has no closed trades yet."
    more = f" It's pickier by {r['pickier']:.2f} because of that." if r["pickier"] > 0 else ""
    return f"The AI pilot made {r['trades']:,} paper trades, {r['average']:+.1f}% on average. It expected an account to grow by {r['expected']:+.2f}% per trade, really it was {r['real']:+.2f}%.{more}"


def main() -> int:
    from config import get_settings
    from radar.watch import HOME

    database = Path(get_settings().db_path)
    if not database.exists():
        print("There is no database yet. Start the bot first.")
        return 1
    pilot = Pilot.newest(HOME)
    print(tell(check(trades(database, int(1000 * pilot.meta.get("made", 0))))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
