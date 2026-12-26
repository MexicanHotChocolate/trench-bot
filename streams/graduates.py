"""What happens to a coin after it graduates: every pool for 20 minutes, all of them in one request.

One read of up to 100 accounts costs as much as a read of one. So instead of asking for every coin on its own, all open pools are read together every 30
seconds: 40 moments per coin for less than half of the requests that 5 moments used to cost. Of 136 graduates in December 2026,
48 were emptied within 15 minutes, most of them after minute 4 (paper/results.md, and tools/after_report.py checks it on what this collects).

The price is not SOL divided by tokens. Since July 2026 pump.fun keeps 17.6 of the 85 SOL back when a coin graduates ("BOOST") and counts them as virtual
SOL in the pool, so 67.4 real ones are priced like 85. With them it buys the coin every 11 seconds for about five minutes and burns what it gets. All of
that happens on the same curve, effective SOL times tokens, so the tokens that are left in a pool say what the price is.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from solders.pubkey import Pubkey

from chain.pump_amm import PUMP_AMM_PROGRAM_ID, AmmPool, canonical_pool

logger = logging.getLogger("trench.graduates")

EVERY_S = 30.0
WATCH_S = 1200.0
MOST_OPEN = 50  # two accounts each: that is one full request
NO_POOL_S = 180.0  # still no pool after this long: the coin trades against something else than SOL
HEADROOM = 1200.0  # poll credits always left for the curve poller
GONE, GONE_WITHIN_S = 0.6, 65.0  # emptied: this share of the pool's SOL is gone between two looks that are at most this far apart
WINDOW = (4.5, 8.0)  # minutes after graduation: the window I predicted. Don't change it, a test hangs on it (it's too narrow, see paper/results.md)
VIRTUAL_SOL = 17.6  # what a fresh pool is priced with on top of its real SOL. With it the price is within 2% of what people paid in the recordings
RANG = 0.276  # the radar's alarm level when the predictions about this were written (paper/predictions_second_crash.md)
NEW_S = 45.0  # while a coin is this young, the reads come twice as often: most bots sell 30 seconds after graduation


def effective(sol: float, tokens: float, later: float) -> float:
    """The SOL that a pool is priced with when ``later`` tokens are left in it, from its SOL and tokens right after graduation. The price is that divided by
    ``later``. Fees that wait in the pool make its real balance useless for this."""
    return (sol + VIRTUAL_SOL) * tokens / later


def token_amount(account: object | None) -> int | None:
    """An SPL token account's balance (u64 at byte 64; the same layout for Token-2022), None if missing or short."""
    data = getattr(account, "data", None)
    return int.from_bytes(data[64:72], "little") if data and len(data) >= 72 else None


def facts(rec: Any, highest: float | None, now: float) -> dict[str, Any] | None:
    """What is known about a coin when its curve is full, before anybody can trade in the pool. None if the bot has not followed it from its birth.
    ``highest``: the most the crash radar's board ever said about it (rec.radar has its own number, but that one is only looked up now and then)."""
    if rec.crowd is None or not rec.born_sig:
        return None
    crowd = rec.crowd.read()
    if not crowd["born"]:
        return None
    seen = {"wallets": crowd["traders"], "holders": crowd["holders"], "top_pct": crowd["top_pct"], "top10_pct": crowd["top10_pct"], "early_pct": crowd["early_pct"],
            "sellers_pct": crowd["sellers_pct"], "creator_pct": crowd["creator_pct"], "age_s": round(now - rec.created_ts)}
    if rec.radar is not None and rec.radar.rows:
        buys = [row[1] for row in rec.radar.rows if row[0]]
        seen |= {"trades": len(rec.radar.rows), "buy_sol": round(sum(buys) / max(1, len(buys)), 4)}
    return seen | {"radar_highest": None if highest is None else round(highest, 4)}


@dataclass(slots=True)
class _Graduate:
    since: float
    address: Pubkey
    symbol: str = ""
    name: str = ""
    highest: float | None = None  # the most the crash radar had said on the curve
    pool: AmmPool | None = None
    looked: float = 0.0
    sol: float = 0.0
    price: float = 0.0
    first: float = 0.0  # the price at the first look
    emptied: float | None = None  # when it was found emptied

    def saw(self, base: int, quote: int, now: float) -> None:
        sol, self.price = quote / 1e9, base**-2.0  # up to a factor that cancels out
        self.first = self.first or self.price
        if self.emptied is None and sol < (1 - GONE) * self.sol and now - self.looked <= GONE_WITHIN_S:
            self.emptied = now
        self.sol, self.looked = sol, now


class GraduateWatch:
    def __init__(self, rpc: Any, publish: Callable[[dict[str, Any]], None], clock: Callable[[], float] = time.time) -> None:
        self.rpc, self.publish, self.clock = rpc, publish, clock
        self.open: dict[Pubkey, _Graduate] = {}
        self.running = False

    def add(self, mint: Pubkey, since: float, symbol: str = "", name: str = "", highest: float | None = None) -> bool:
        if mint in self.open or len(self.open) >= MOST_OPEN or not 0 <= self.clock() - since + 5 < WATCH_S:
            return False
        self.open[mint] = _Graduate(since, canonical_pool(mint), symbol[:16], name[:32], highest)
        return True

    def screen(self) -> list[dict[str, Any]]:
        """For the app: the youngest first."""
        now = self.clock()
        return [{"mint": str(mint), "symbol": g.symbol, "name": g.name, "age_s": round(now - g.since), "sol": round(g.sol, 1), "change": round(100 * (g.price / g.first - 1), 1),
                 "radar": None if g.highest is None else round(100 * g.highest, 1), "rang": None if g.highest is None else g.highest > RANG,
                 "emptied_s": None if g.emptied is None else round(g.emptied - g.since)} for mint, g in sorted(self.open.items(), key=lambda x: -x[1].since) if g.looked]

    async def look(self) -> int:
        """One read for all pools. Returns how many reserves it published."""
        now = self.clock()
        for mint, g in list(self.open.items()):
            if now - g.since > (WATCH_S if g.pool else NO_POOL_S):
                del self.open[mint]
        if not self.open or not self.rpc.budget.allowed("poll", HEADROOM):
            return 0
        coins, ask = list(self.open.items()), []
        for _, g in coins:
            ask += [g.address] if g.pool is None else [g.pool.pool_base_token_account, g.pool.pool_quote_token_account]
        slot, accounts = await self.rpc.get_multiple_accounts(ask, subsystem="poll")
        answers, now, told = iter(accounts), self.clock(), 0
        for mint, g in coins:
            if g.pool is None:
                account = next(answers)
                if account is not None and account.owner == PUMP_AMM_PROGRAM_ID:  # before that the migration has not landed yet
                    try:
                        g.pool = AmmPool.decode(g.address, account.data)
                    except Exception as exc:  # one strange pool must not cost all the others their look
                        logger.debug("the pool of %s cannot be read: %s", mint, exc)
                continue
            base, quote = token_amount(next(answers)), token_amount(next(answers))
            if base and quote:
                told += 1
                g.saw(base, quote, now)
                self.publish({"mint": str(mint), "grad_ts": round(g.since, 3), "t_rel": int(now - g.since), "ts": round(now, 3), "slot": int(slot), "base": base, "quote": quote})
        return told

    async def run(self) -> None:
        """Until no pool is left. Started for every new graduate, but only one of them reads."""
        if self.running:
            return
        self.running = True
        try:
            while self.open:
                try:
                    await self.look()
                except Exception as exc:  # a missed read is only a gap in research data, the next one comes in 30 seconds
                    logger.debug("graduates could not be read: %s", exc)
                young = any(self.clock() - g.since < NEW_S for g in self.open.values())
                await asyncio.sleep(EVERY_S / 2 if young else EVERY_S)
        finally:
            self.running = False
