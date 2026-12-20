"""The daily Overview rule: every 24 hours, if the Overview's current period is down any SOL, save the period to the
history and start the Overview from zero, exactly like Settings -> Clear (Revert still brings it back; nothing is deleted). A period that
is up is left alone and checked again 24 hours later. Runs in the trainer (trainer/tournament.py ``_overview_loop``), so it works whether
or not the desktop app is open. The Overview counts closed training trades; compete-match trades are kept apart, as in the app.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from config import PROJECT_ROOT
from db.filters import not_arena

OVERVIEW_VIEW_PATH = PROJECT_ROOT / "data" / "overview_view.json"
PERIOD_S = 24 * 3600
_CLOSED = ("CLOSED_TP", "CLOSED_SL", "CLOSED_TIME", "CLOSED_ANTIRUG", "CLOSED_MIRROR", "REVERTED_ENTRY")  # as the Overview counts


def read_view(path: Path = OVERVIEW_VIEW_PATH) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_view(view: dict[str, Any], path: Path = OVERVIEW_VIEW_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(view), encoding="utf-8")
    tmp.replace(path)


def period_result(conn: sqlite3.Connection, since_ms: int) -> dict[str, Any]:
    """What the Overview shows for a period: total SOL, closed trades (reverted buys count in the total, not as trades), win rate."""
    rows = conn.execute(f"SELECT net_realized_pnl_lamports, status, closed_ts_ms FROM positions_ledger WHERE status IN ({','.join('?' * len(_CLOSED))}) "
                        f"AND closed_ts_ms IS NOT NULL AND closed_ts_ms >= ? AND {not_arena()}", (*_CLOSED, since_ms)).fetchall()
    total = sum(int(net or 0) for net, _s, _t in rows)
    trades = [int(net or 0) for net, status, _t in rows if status != "REVERTED_ENTRY"]
    first = min((int(t) for _n, _s, t in rows), default=None)
    return {"total_lamports": total, "closed_trades": len(trades), "win_rate": (sum(1 for n in trades if n > 0) / len(trades)) if trades else None,
            "first_ms": first}


def daily_check(db_path: str | Path, *, now: float | None = None, path: Path = OVERVIEW_VIEW_PATH) -> str | None:
    """Apply the rule if 24 hours have passed since the period started or was last checked. Returns what happened, or None."""
    now_ms = int((time.time() if now is None else now) * 1000)
    view = read_view(path)
    since = int(view.get("since_ms") or 0)
    anchor = max(since, int(view.get("daily_check_ms") or 0))
    if anchor and now_ms - anchor < PERIOD_S * 1000:
        return None
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        result = period_result(conn, since)
    finally:
        conn.close()
    total_sol = round(result["total_lamports"] / 1e9, 6)
    view["daily_check_ms"] = now_ms
    if result["total_lamports"] >= 0:
        write_view(view, path)
        return f"Overview kept: it is up {total_sol:+.4f} SOL over {result['closed_trades']} trades, so it keeps counting (checked again in 24 h)"
    period = {"saved_ms": now_ms, "since_before_ms": since, "from_ms": int(result["first_ms"] or since or now_ms), "to_ms": now_ms,
              "total_sol": total_sol, "closed_trades": result["closed_trades"], "win_rate": result["win_rate"], "auto": True}
    view["history"] = (view.get("history") or []) + [period]
    view["since_ms"] = now_ms
    write_view(view, path)
    return (f"Overview reset automatically (daily rule): the period was down {total_sol:+.4f} SOL over {result['closed_trades']} trades; it is saved "
            "to the history in Settings, where Revert brings it back")
