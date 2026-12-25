"""Ask the radar about any coin.  python -m radar.check COIN_ADDRESS

Fetches the coin's first trades from the chain (free server, or your Helius key if there is one in .env), and says how likely one person was about to crash
it, as if it had watched from the launch. It only reads. On the free server 100 trades can take two minutes and a few megabytes, with a Helius key it's much faster.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

from chain.constants import DEFAULT_PUBKEY, bonding_curve_pda
from chain.pump_state import TradeTick, pump_codec
from math_engine.bonding_curve import progress_pct
from net.retry import RetriesExhausted
from radar.events import app_of
from radar.predict import Radar
from radar.watch import Watch
from rpc.budget import BudgetExceeded
from rpc.helius_client import RpcError
from streams.crowd import MASS_DUMP_FALL, MASS_DUMP_WALLETS

PAGE, PAGES = 1000, 8  # signatures come newest first, so the launch is on the last page
AT = (15, 30, 60, 100)
BATCH, READ_PER_TRADE = 40, 8  # around a new coin many transactions are no trades at all
SLOT_S = 0.216  # length of a slot in the recordings
Call = Callable[..., Awaitable[Any]]


class NotFound(Exception):
    """Said to the user as it is."""


@dataclass
class Verdict:
    trades: int
    wallets: int
    chances: list[tuple[int, float]] = field(default_factory=list)  # (after this many trades, chance)
    highest: float = 0.0
    rang_after: int | None = None  # trades at the first alarm
    suspected: int = 0
    came_back: int = 0  # wallets that bought a second time
    crashed: int = 0  # wallets that sold in the crash, if it already happened
    warned_s: float | None = None  # from the alarm to the crash


async def first_trades(mint: Pubkey, signatures: Call, transaction: Call, most: int, say: Callable[[str], None] = lambda text: None) -> tuple[bytes, int, list[tuple[int, TradeTick]]]:
    """(creator, slot of the launch, the first trades in the order of the chain)"""
    curve, before, pages = bonding_curve_pda(mint), None, []
    for _ in range(PAGES):
        page = await signatures(curve, limit=PAGE, before=before)
        pages.append(page)
        if len(page) < PAGE:
            break
        before = page[-1]["signature"]
    else:
        raise NotFound(f"This coin has more than {PAGE * PAGES:,} transactions. Its launch is too far back to fetch.")
    wanted = [e["signature"] for page in reversed(pages) for e in reversed(page) if not e.get("err")][:most * READ_PER_TRADE]
    if not wanted:
        raise NotFound("Nothing found. Is this the address of a pump.fun coin?")
    gate = asyncio.Semaphore(4)

    async def read(signature: str) -> tuple[int, list[tuple[str, dict[str, Any]]], int]:
        async with gate:
            tx = await transaction(signature)
        if not tx:
            raise NotFound("The server left out some of the trades, and the radar needs all of them. Try again in a minute.")
        logs = (tx.get("meta") or {}).get("logMessages") or []
        return int(tx.get("slot") or 0), pump_codec().decode_log_events(logs), app_of(logs)

    creator, launched, trades = b"", 0, []
    for start in range(0, len(wanted), BATCH):
        for slot, events, app in await asyncio.gather(*(read(s) for s in wanted[start:start + BATCH])):
            for name, body in events:
                if name == "CreateEvent" and body.get("mint") == mint:
                    if body.get("is_mayhem_mode") or body.get("quote_mint", DEFAULT_PUBKEY) != DEFAULT_PUBKEY:
                        raise NotFound("The radar only knows normal coins that are bought with SOL.")
                    creator, launched = bytes(body.get("creator") or body["user"]), slot
                elif name == "TradeEvent" and body.get("mint") == mint:
                    trades.append((slot, TradeTick.from_event(body, app=app)))
        if len(trades) >= most or not launched:
            break
        say(f"{len(trades)} trades so far")
    if not launched:
        raise NotFound("The launch of this coin was not among its first transactions, and without it the radar can't say anything.")
    return creator, launched, trades


def crash_in(trades: list[tuple[int, TradeTick]]) -> tuple[int, int] | None:
    """(trades before the crash, wallets that sold in it): many wallets selling in one block while the price collapses."""
    price = [t.after.virtual_sol_reserves / max(1, t.after.virtual_token_reserves) for _, t in trades]
    start = 0
    for i in range(1, len(trades) + 1):
        if i == len(trades) or trades[i][0] != trades[start][0]:
            sellers = {bytes(t.user) for _, t in trades[start:i] if not t.is_buy}
            if start and len(sellers) >= MASS_DUMP_WALLETS and price[i - 1] <= (1 - MASS_DUMP_FALL) * price[start - 1]:
                return start, len(sellers)
            start = i
    return None


def judge(creator: bytes, launched: int, trades: list[tuple[int, TradeTick]], radar: Radar) -> Verdict:
    crash, watch = crash_in(trades), Watch(creator, launched)
    for slot, t in trades[:crash[0]] if crash else trades:
        watch.trade(bytes(t.user), t.is_buy, t.sol_amount / 1e9, t.token_amount, slot, progress_pct(t.after), t.app)
    raw = np.array(watch.rows).reshape(len(watch.rows), -1)
    out = Verdict(len(raw), len(watch.tokens), crashed=crash[1] if crash else 0)
    if len(raw) < radar.first:
        return out
    at, chance = radar.life(raw, every=1)
    out.chances = [(n, float(chance[at == n][0])) for n in (*[a for a in AT if a < len(raw)], len(raw))]
    out.highest = float(chance.max())
    rang = np.flatnonzero(chance > radar.alarm)
    out.rang_after = int(at[rang[0]]) if len(rang) else None
    if crash and len(rang):
        out.warned_s = (trades[crash[0]][0] - trades[out.rang_after - 1][0]) * SLOT_S
    number = {w: i for i, w in enumerate(dict.fromkeys(watch.wallets))}
    wallet = np.array([number[w] for w in watch.wallets])
    out.suspected = sum(s >= radar.meta["suspect"] for s in radar.wallets(raw, wallet).values()) if len(rang) else 0
    out.came_back = len({w for w, row in zip(watch.wallets, raw, strict=True) if row[0] > 0 and row[3] == 1})
    return out


def words(v: Verdict, radar: Radar) -> str:
    if not v.chances:
        return f"Only {v.trades} trades so far. The radar needs at least {radar.first}."
    before = " before the crash" if v.crashed else ""
    lines = [f"{v.trades} trades{before} by {v.wallets} wallets", *(f"  after {n:4} trades: {c:4.0%} chance that one person crashes it" for n, c in v.chances)]
    if v.rang_after:
        lines.append(f"ALARM after {v.rang_after} trades. {v.suspected} of the {v.wallets} wallets look like the same person.")
    else:
        lines.append(f"No alarm. At most {radar.meta.get('promise', 0.05):.0%} of normal coins ever set it off, and it misses about 1 in 6 crashes.")
    if v.crashed:
        lines.append(f"This coin has crashed: {v.crashed} wallets sold in the same block" + (f", {v.warned_s:.0f} seconds after the alarm." if v.warned_s is not None else "."))
    lines.append(f"{v.came_back} wallets came back to buy again. In a real crowd that's normal, in a fake one it's rare.")
    return "\n".join([*lines, "It only knows behaviour, it can be wrong, and it says nothing about whether a coin goes up."])


async def ask(mint: Pubkey, most: int) -> str:
    from config import get_settings
    from rpc.budget import CreditBudget
    from rpc.helius_client import SolanaRpc

    settings = get_settings()
    rpc = SolanaRpc(settings.rpc_url, budget=CreditBudget(settings.helius_daily_credit_budget, role="check"), rps=min(4.0, settings.helius_rps))
    try:
        creator, launched, trades = await first_trades(mint, lambda curve, limit, before: rpc.signatures_for_address(curve, limit=limit, before=before, subsystem="history"),
                                                       lambda signature: rpc.get_transaction(signature, subsystem="history"), most, say=lambda text: print(text, flush=True))
    finally:
        await rpc.aclose()
    radar = Radar.load()
    return words(judge(creator, launched, trades, radar), radar)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("coin", help="the coin's address, the long one that often ends in pump")
    parser.add_argument("--trades", type=int, default=100, help="how many of its first trades to read")
    options = parser.parse_args()
    try:
        mint = Pubkey.from_string(options.coin)
    except ValueError:
        print("That doesn't look like a coin address.")
        return 2
    try:
        print(asyncio.run(ask(mint, max(8, options.trades))))
    except NotFound as sorry:
        print(sorry)
        return 1
    except (RetriesExhausted, RpcError, BudgetExceeded) as exc:
        print(f"The server didn't answer properly ({type(exc).__name__}). Try again in a minute.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
