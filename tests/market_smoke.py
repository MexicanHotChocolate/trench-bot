"""Live smoke test of the market process (read-only): discovery, tiers, feeds, audits.

Run:  .venv\\Scripts\\python.exe -m tests.market_smoke [--seconds 90]

Creates a private bus, runs MarketService against live PumpPortal (free streams), DEX Screener and
the configured RPC (public endpoint when no Helius key is set), then reports what flowed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys
import time
from collections import Counter

from config import get_settings
from ipc.bus import Bus, Cursor, MsgKind, create_layout, publish
from ipc.records import read_tick
from rpc.budget import CreditBudget
from rpc.helius_client import SolanaRpc
from streams.universe import MarketService, UniverseConfig


async def _run(seconds: float) -> int:
    settings = get_settings()
    layout = create_layout(1)
    bus = Bus.create(layout)
    budget = CreditBudget(settings.helius_daily_credit_budget, role="market", counters=bus.counters)
    rpc = SolanaRpc(settings.rpc_url, budget=budget, rps=min(settings.helius_rps, 4.0))
    # Lower thresholds so a short run exercises every tier transition.
    market = MarketService(settings, bus, rpc, config=UniverseConfig(warm_promote_est_pct=15.0, hot_promote_pct=35.0, max_hot=4))
    events = Cursor(bus.events)
    last_tick = 0
    kinds: Counter[str] = Counter()
    ticks = Counter[str]()
    # Pin one actively traded SOL-paired coin to exercise HOT: WS subscriptions, TradeEvents, audit.
    import httpx

    from tests.sim_checks import _find_target

    with httpx.Client(timeout=20) as client:
        active_mint, _, _ = await asyncio.to_thread(_find_target, client, settings.rpc_url)
    print(f"pinning active coin {active_mint} via a WATCH command")
    publish(bus.commands["engine"], MsgKind.WATCH, {"mint": str(active_mint), "reason": "smoke"})
    task = asyncio.create_task(market.run())
    started = time.time()
    try:
        while time.time() - started < seconds:
            await asyncio.sleep(1.0)
            for kind, _ts, body in events.poll():
                kinds[kind.name if isinstance(kind, MsgKind) else str(kind)] += 1
                if kind == MsgKind.AUDIT:
                    print(f"  AUDIT {body['mint'][:8]} prog={body.get('token_program', '')[:6]} revoked={body.get('authorities_revoked')} "
                          f"top10={body.get('top10_pct')} dev={body.get('dev_pct')} bundle={body.get('bundler_pct')} "
                          f"x={body.get('x_handle')!r} credits={body.get('credits_used')} errors={body.get('errors')}")
                elif kind == MsgKind.TIER and not body.get("refresh"):
                    print(f"  TIER  {body['mint'][:8]} {body['from']}->{body['tier']} progress={body['progress']}")
            last_tick, records, _ = bus.ticks.read_since(last_tick)
            for rec in records:
                tick = read_tick(rec)
                ticks["trade" if tick.is_trade else "state"] += 1
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        await market.aclose()
        await rpc.aclose()
    print("\nevents:", dict(kinds))
    print("ticks:", dict(ticks))
    print("tiers:", market.tier_counts())
    print(f"SOL/USD (DEX Screener): {market.scanner.sol_usd}")
    print(f"DEX Screener requests: {market.scanner.requests}, poller cycles: {market.poller.cycles}, "
          f"helius WS bytes: {market.helius.bytes_received:,}")
    print("credits used:", {k: round(v[0], 1) for k, v in budget.snapshot().items() if v[0]})
    bus.close()
    ok = kinds.get("NEW_TOKEN", 0) > 0 and market.scanner.requests > 0
    hot_ok = kinds.get("AUDIT", 0) > 0 and ticks.get("trade", 0) > 0
    print("PASS: discovery and scanning work" if ok else "FAIL: no discovery/scanning")
    print("PASS: HOT path (WS trades + audit) works" if hot_ok else "WARN: HOT path saw no trades/audit (quiet coin or WS limits)")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=90.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return asyncio.run(_run(args.seconds))


if __name__ == "__main__":
    sys.exit(main())
