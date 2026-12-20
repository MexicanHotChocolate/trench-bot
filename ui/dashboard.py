"""Rich terminal dashboard (read-only): processes, credits, tournament leaderboard, positions, hot coins.

Reads the shared counters and token table directly and the SQLite ledger through a read-only
connection, so it never slows the trading processes. Refreshes twice a second.
"""

from __future__ import annotations

import math
import sqlite3
import time
from typing import Any

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from solders.pubkey import Pubkey

from config import Settings
from db.schema import open_reader
from ipc.bus import Bus
from ipc.shm_counters import CREDIT_COLUMNS
from rpc.budget import DEFAULT_QUOTAS

_LAMPORTS = 1e9


def _fmt_sol(lamports: float) -> str:
    return f"{lamports / _LAMPORTS:+.4f}"


def _num(x: float, digits: int = 2) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


class Dashboard:
    def __init__(self, settings: Settings, bus: Bus) -> None:
        self.settings = settings
        self.bus = bus
        self._conn: sqlite3.Connection | None = None
        self.started = time.time()

    def _db(self) -> sqlite3.Connection | None:
        if self._conn is None and self.settings.db_path.exists():
            try:
                self._conn = open_reader(self.settings.db_path)
            except sqlite3.Error:
                return None
        return self._conn

    def _rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        conn = self._db()
        if conn is None:
            return []
        try:
            return conn.execute(sql, params).fetchall()
        except sqlite3.Error:
            return []

    def _processes(self) -> Table:
        table = Table(title="processes", expand=True)
        for column in ("role", "pid", "heartbeat", "restarts"):
            table.add_column(column)
        now_ns = time.time_ns()
        for role, (pid, beat, restarts) in self.bus.counters.heartbeats().items():
            age = (now_ns - beat) / 1e9 if beat else float("inf")
            style = "green" if age < 5 else "yellow" if age < 30 else "red"
            table.add_row(role, str(pid or "-"), Text("-" if age == float("inf") else f"{age:.1f}s ago", style=style), str(restarts))
        return table

    def _credits(self) -> Table:
        table = Table(title=f"Helius credits today (budget {self.settings.helius_daily_credit_budget:,})", expand=True)
        for column in ("subsystem", "used", "cap", "%"):
            table.add_column(column)
        for column in CREDIT_COLUMNS:
            name = column.removeprefix("credits_")
            used = self.bus.counters.total(column)
            cap = self.settings.helius_daily_credit_budget * DEFAULT_QUOTAS.get(name, 0.0)
            pct = 100 * used / cap if cap else 0
            table.add_row(name, f"{used:,.0f}", f"{cap:,.0f}", Text(f"{pct:.0f}%", style="red" if pct > 90 else "yellow" if pct > 60 else "green"))
        table.add_row("ws MB", f"{self.bus.counters.total('ws_bytes') / 1e6:,.1f}", "", "")
        table.add_row("signals / sims", f"{self.bus.counters.total('signals'):,.0f}", f"{self.bus.counters.total('sims'):,.0f}", "")
        return table

    def _leaderboard(self) -> Table:
        table = Table(title="tournament (alive genomes)", expand=True)
        for column in ("bot", "strategy", "gen", "trades", "win%", "PF", "net SOL", "DD%", "OOS", "live?"):
            table.add_column(column)
        rows = self._rows(
            "SELECT bot_id, strategy_type, generation, total_trades, winning_trades, profit_factor, net_pnl_lamports, max_drawdown_pct, "
            "oos_trades, eligible_for_live FROM bot_genomes WHERE is_alive = 1 ORDER BY net_pnl_lamports DESC"
        )
        for r in rows:
            trades = int(r["total_trades"] or 0)
            win = 100 * int(r["winning_trades"] or 0) / trades if trades else 0.0
            net = float(r["net_pnl_lamports"] or 0)
            table.add_row(
                r["bot_id"], r["strategy_type"], str(r["generation"]), str(trades), f"{win:.0f}", _num(float(r["profit_factor"] or 0)),
                Text(_fmt_sol(net), style="green" if net > 0 else "red" if net < 0 else ""), _num(float(r["max_drawdown_pct"] or 0), 1),
                str(r["oos_trades"] or 0), "YES" if r["eligible_for_live"] else "",
            )
        return table

    def _positions(self) -> Table:
        table = Table(title="open positions", expand=True)
        for column in ("bot", "mint", "status", "spend SOL", "entry %", "age", "mode"):
            table.add_column(column)
        now_ms = time.time() * 1000
        for r in self._rows(
            "SELECT bot_id, mint_or_symbol, status, entry_spend_lamports, entry_progress, entry_signal_ts_ms, sim_mode FROM positions_ledger "
            "WHERE status IN ('OPEN','PARTIAL','AWAITING_PUMPSWAP') ORDER BY entry_signal_ts_ms DESC LIMIT 12"
        ):
            table.add_row(r["bot_id"], r["mint_or_symbol"][:8], r["status"], f"{(r['entry_spend_lamports'] or 0) / _LAMPORTS:.4f}",
                          _num(float(r["entry_progress"] or 0), 1), f"{(now_ms - (r['entry_signal_ts_ms'] or now_ms)) / 1000:.0f}s", r["sim_mode"] or "")
        closed = self._rows(
            "SELECT bot_id, mint_or_symbol, status, exit_reason, net_realized_pnl_lamports FROM positions_ledger "
            "WHERE closed_ts_ms IS NOT NULL ORDER BY closed_ts_ms DESC LIMIT 6"
        )
        for r in closed:
            net = float(r["net_realized_pnl_lamports"] or 0)
            table.add_row(r["bot_id"], r["mint_or_symbol"][:8], r["status"], Text(_fmt_sol(net), style="green" if net > 0 else "red"),
                          r["exit_reason"] or "", "closed", "")
        return table

    def _hot(self) -> Table:
        table = Table(title="tracked coins (token table)", expand=True)
        for column in ("mint", "progress", "in30 SOL", "buyers60", "signers", "gini", "top10", "dev", "bundle", "trades"):
            table.add_column(column)
        records = sorted(self.bus.table.iter_live(), key=lambda r: float(r["progress_pct"]), reverse=True)[:12]
        for r in records:
            in30 = float(r["buy_sol"][1]) - float(r["sell_sol"][1])
            table.add_row(
                str(Pubkey.from_bytes(bytes(r["mint"])))[:8], _num(float(r["progress_pct"]), 1), _num(in30, 2), str(int(r["unique_buyers_60s"])),
                _num(float(r["signer_ratio"])), _num(float(r["trade_gini"])), _num(float(r["top10_pct"]), 1), _num(float(r["dev_pct"]), 1),
                _num(float(r["slot0_bundler_pct"]), 1), str(int(r["trades_seen"])),
            )
        return table

    def render(self) -> Group:
        uptime = time.time() - self.started
        header = Text(
            f"Solana Trench Bot | mode {self.settings.mode} | "
            f"uptime {uptime / 60:.1f} min",
            style="bold",
        )
        top = Table.grid(expand=True)
        top.add_row(self._processes(), self._credits())
        return Group(Panel(header), top, self._leaderboard(), self._positions(), self._hot())

    def run_blocking(self, stop_after_s: float | None = None) -> None:
        with Live(self.render(), refresh_per_second=2, screen=False) as live:
            while stop_after_s is None or time.time() - self.started < stop_after_s:
                time.sleep(0.5)
                live.update(self.render())
