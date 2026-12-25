"""Look around the app without any keys: opens it in your browser on the recorded paper trades.

    python -m tools.demo            then open http://127.0.0.1:8765/
    python -m tools.demo --no-open  do not open the browser

Builds data/demo.sqlite3 from results/ and serves the normal app on it, read-only. The Radar page plays recorded coins. Nothing is traded and your own
data is not touched.
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
import webbrowser
from collections import defaultdict
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db.schema import init_db  # noqa: E402
from trainer.genetic_optimizer import TradeRecord, compute_metrics  # noqa: E402

PORT = 8765
STATUS = {"stop_loss": "CLOSED_SL", "take_profit": "CLOSED_TP", "graduation": "CLOSED_TP", "held_past_graduation": "CLOSED_TP", "entry_reverted": "REVERTED_ENTRY",
          "whale_sold": "CLOSED_ANTIRUG", "creator_sold": "CLOSED_ANTIRUG", "rug_guard": "CLOSED_ANTIRUG", "smart_money_exit": "CLOSED_MIRROR"}
REASON = {"held_past_graduation": "migrated_hold", "graduation": "migrated", "creator_sold": "dev_sold", "whale_sold": "whale_dump", "ai_match": "arena_sell"}


def _ms(stamp: str) -> int:
    return int(datetime.fromisoformat(stamp).timestamp() * 1000)


def build(path: Path) -> int:
    """Create the demo database from the published trades. Returns how many trades it holds."""
    for leftover in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        leftover.unlink(missing_ok=True)
    init_db(path)
    record: dict[str, list[TradeRecord]] = defaultdict(list)
    conn = sqlite3.connect(path)
    try:
        with (ROOT / "results" / "paper_trades.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for i, r in enumerate(rows):
            spent, net = round(float(r["spent_sol"]) * 1e9), round(float(r["pnl_sol"]) * 1e9)
            status = STATUS.get(r["exit_reason"], "CLOSED_TIME")
            if status != "REVERTED_ENTRY":
                record[r["bot"]].append(TradeRecord(net, spent, _ms(r["closed_at"]), False))
            conn.execute(
                "INSERT INTO positions_ledger (position_id, bot_id, execution_mode, venue, strategy_type, mint_or_symbol, status, entry_signal_ts_ms, "
                "entry_spend_lamports, exit_proceeds_lamports, exit_reason, net_realized_pnl_lamports, net_realized_roi_pct, closed_ts_ms, entry_progress) "
                "VALUES (?, ?, 'PAPER_SIMULATE_TX', 'PUMPFUN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"demo{i:05d}", r["bot"], r["strategy"], r["coin"], status, _ms(r["opened_at"]), spent, max(0, spent + net),
                 REASON.get(r["exit_reason"], r["exit_reason"]), net, float(r["roi_pct"]), _ms(r["closed_at"]), float(r["curve_pct_at_entry"] or 0)),
            )
        for symbol in sorted({r["coin"] for r in rows}):
            conn.execute("INSERT INTO token_audit_cache (mint_address, symbol, name, last_updated_ts) VALUES (?, ?, ?, 0)",
                         (symbol, symbol.replace("_", " ").title(), symbol.replace("_", " ").title()))
        for b in json.loads((ROOT / "results" / "bots.json").read_text(encoding="utf-8")):
            m = compute_metrics(record[b["bot"]], 10**9)  # the same maths the trainer uses, from a 1 SOL start
            parents = [*b["parents"], None, None]
            conn.execute(
                "INSERT OR REPLACE INTO bot_genomes (bot_id, generation, parent_a, parent_b, strategy_type, params_json, total_trades, winning_trades, "
                "gross_profit_lamports, gross_loss_lamports, net_pnl_lamports, profit_factor, max_drawdown_pct, is_alive, updated_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (b["bot"], b["generation"], parents[0], parents[1], b["strategy"], json.dumps(b["rules"]), m.trades, m.wins,
                 m.gross_profit, m.gross_loss, m.net, m.profit_factor if m.gross_loss else 0.0, m.max_drawdown_pct, int(b["alive"])),
            )
        conn.commit()
        return len(rows)
    finally:
        conn.close()


def main() -> None:
    path = ROOT / "data" / "demo.sqlite3"
    count = build(path)
    os.environ["TRENCH_DB_PATH"] = str(path)  # must be set before the app reads its settings
    from tools.demo_radar import Player
    from tools.ui_preview import make_handler
    from ui.desktop_api import DesktopApi

    player = Player().start()
    while not player.screen:  # until there is something to see
        time.sleep(0.2)

    class DemoApi(DesktopApi):
        def radar(self) -> dict:
            return player.view(super().radar())

    server = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(DemoApi(), False))
    print(f"Demo with {count:,} recorded paper trades: http://127.0.0.1:{PORT}/  (Ctrl+C to stop)", flush=True)
    if "--no-open" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}/#radar")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
