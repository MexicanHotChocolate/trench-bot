"""Live end-to-end paper trade on a real coin (read-only; nothing is sent to the network).

Run:  .venv\\Scripts\\python.exe -m tests.engine_smoke [--seconds 180]

Starts trainer + market + engine on a private bus and a temporary database, pins an actively
traded SOL-paired coin, injects ONE entry signal for Bot_01 (with a short stagnation timer), and
lets the engine buy, mark, exit and settle it through the real code path. Verifies the ledger.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import httpx
import orjson

from config import load_settings
from execution.parity_executor import TradingEngine
from ipc.bus import Bus, MsgKind, create_layout, publish
from logging_setup import setup_logging
from math_engine.bonding_curve import progress_pct
from rpc.budget import CreditBudget
from rpc.helius_client import SolanaRpc
from streams.universe import MarketService
from tests.sim_checks import _find_target
from trainer.tournament import TrainerService


async def _wait_for(predicate, timeout: float, step: float = 0.5) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(step)
    return False


async def _run(seconds: float, db_path: Path) -> int:
    settings = load_settings({**os.environ, "TRENCH_DB_PATH": str(db_path)})
    bus = Bus.create(create_layout(1))
    market_rpc = SolanaRpc(settings.rpc_url, budget=CreditBudget(settings.helius_daily_credit_budget, role="market", counters=bus.counters), rps=4)
    engine_rpc = SolanaRpc(settings.rpc_url, budget=CreditBudget(settings.helius_daily_credit_budget, role="engine", counters=bus.counters), rps=3)
    trainer = TrainerService(settings, bus)
    market = MarketService(settings, bus, market_rpc)
    tasks = [asyncio.create_task(trainer.run()), asyncio.create_task(market.run())]
    engine: TradingEngine | None = None
    try:
        def population_ready() -> bool:
            if not db_path.exists():
                return False
            with contextlib.closing(sqlite3.connect(db_path, timeout=1)) as conn:
                return conn.execute("SELECT COUNT(*) FROM bot_genomes").fetchone()[0] == 20
        assert await _wait_for(population_ready, 30), "trainer did not create the population"
        def shorten_bot_01() -> bool:
            """Give Bot_01 short timers. False while the trainer, which lives in this same process, holds the write lock."""
            try:
                with contextlib.closing(sqlite3.connect(db_path, timeout=0.1)) as conn:
                    params = orjson.loads(conn.execute("SELECT params_json FROM bot_genomes WHERE bot_id='Bot_01'").fetchone()[0])
                    params.update({"stagnation_s": 40, "max_hold_s": 150, "position_size_pct": 5.0})
                    conn.execute("UPDATE bot_genomes SET params_json=? WHERE bot_id='Bot_01'", (orjson.dumps(params).decode(),))
                    conn.commit()
                return True
            except sqlite3.OperationalError:
                return False

        assert await _wait_for(shorten_bot_01, 60), "the trainer never released the database"

        def tracked_candidate():
            now = time.time()
            ready = [r for r in market.records.values()
                     if r.state is not None and r.state_exact and not r.is_mayhem and r.sol_paired and not r.state.complete
                     and 5.0 <= r.progress <= 95.0 and now - r.state_ts < 120]
            if ready:
                return max(ready, key=lambda r: r.progress)
            # Quiet market: any non-mayhem bonding-curve coin DEX Screener shows trading in the last 5 minutes.
            active = [r for r in market.records.values()
                      if not r.is_mayhem and r.sol_paired and r.dex and r.dex.get("dex") == "pumpfun" and int(r.dex.get("b5", 0)) >= 5]
            return max(active, key=lambda r: int(r.dex.get("b5", 0))) if active else None
        print("waiting for the market process to find a tradeable coin ...")
        if await _wait_for(lambda: tracked_candidate() is not None, 150, step=2.0):
            record = tracked_candidate()
            mint, progress = record.mint, record.progress
        else:
            with httpx.Client(timeout=20) as client:
                mint, curve, _ = await asyncio.to_thread(_find_target, client, settings.rpc_url)
            progress = progress_pct(curve.curve)
        print(f"target coin {mint} at {progress:.2f}% progress")
        publish(bus.commands["engine"], MsgKind.WATCH, {"mint": str(mint), "reason": "e2e"})
        engine = TradingEngine(settings, bus, engine_rpc)
        tasks.append(asyncio.create_task(engine.run()))
        assert await _wait_for(lambda: engine is not None and engine.paper is not None, 60), "engine did not start"
        if await _wait_for(lambda: str(mint) in engine.curve_states, 30):
            state = engine.curve_states[str(mint)][0]
        else:  # quiet coin: no stream ticks yet, so read the curve directly (the engine does the same)
            _, fetched = await engine.cache.curve(mint)
            assert fetched is not None and not fetched.curve.complete, "target curve missing or complete"
            state = fetched.curve
        publish(bus.signals[0], MsgKind.SIGNAL, {
            "mint": str(mint), "strategy": "final_stretch", "ts": time.time(), "venue": "PUMPFUN",
            "bots": [["Bot_01", 5.0, 500]], "progress": round(progress_pct(state), 3), "mcap_sol": 0.0, "p_rug": None,
            "score": 1.0, "reason": "e2e injected signal", "trigger_wallets": [], "ref_low": 0.0, "ref_high": 0.0, "dev_sold_pct": 0.0,
        })
        print("signal injected; waiting for entry and exit ...")

        def closed() -> bool:
            with contextlib.closing(sqlite3.connect(db_path, timeout=1)) as conn:
                row = conn.execute("SELECT status FROM positions_ledger").fetchone()
            return bool(row) and (row[0].startswith("CLOSED") or row[0] == "REVERTED_ENTRY")
        await _wait_for(closed, seconds, step=2.0)
        await asyncio.sleep(2.0)
    finally:
        for task in tasks:
            if task.done() and not task.cancelled() and task.exception() is not None:
                print("TASK CRASHED:", repr(task.exception()))
                logging.getLogger("engine_smoke").error("task crashed", exc_info=task.exception())
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await market.aclose()
        await trainer.aclose()
        await market_rpc.aclose()
        await engine_rpc.aclose()
        bus.close()
    with contextlib.closing(sqlite3.connect(db_path, timeout=1)) as conn:
        conn.row_factory = sqlite3.Row
        positions = conn.execute("SELECT * FROM positions_ledger").fetchall()
        fills = conn.execute("SELECT side, tokens, lamports, sim_mode, reverted, dropped, error, reason FROM position_fills ORDER BY ts_ms").fetchall()
        bot = conn.execute("SELECT total_trades, net_pnl_lamports FROM bot_genomes WHERE bot_id='Bot_01'").fetchone()
    print("\nfills:")
    for f in fills:
        print(f"  {f['side']:4} tokens={f['tokens']:>16} wallet_delta={f['lamports'] / 1e9:+.6f} SOL mode={f['sim_mode']} reverted={f['reverted']} dropped={f['dropped']} {f['error'] or ''} [{f['reason']}]")
    for p in positions:
        print(f"position {p['position_id']} {p['status']} reason={p['exit_reason']} spend={p['entry_spend_lamports'] / 1e9:.6f} "
              f"pnl={p['net_realized_pnl_lamports'] / 1e9:+.6f} SOL roi={p['net_realized_roi_pct']:.2f}% units={p['entry_sim_units']} landing={p['entry_landing_delay_ms']}ms")
    if bot:
        print(f"Bot_01 metrics: trades={bot['total_trades']} net={bot['net_pnl_lamports'] / 1e9:+.6f} SOL")
    entry_ok = any(f["side"] == "BUY" for f in fills)
    closed_ok = any((p["status"] or "").startswith("CLOSED") or p["status"] == "REVERTED_ENTRY" for p in positions)
    print("PASS: full paper trade executed and settled" if entry_ok and closed_ok else
          "PARTIAL: entry executed, position still open" if entry_ok else "FAIL: no entry fill")
    return 0 if entry_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=180.0)
    args = parser.parse_args()
    setup_logging("engine_smoke", "INFO", console=True)
    with tempfile.TemporaryDirectory() as tmp:
        return asyncio.run(_run(args.seconds, Path(tmp) / "e2e.sqlite3"))


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.INFO)
    sys.exit(main())
