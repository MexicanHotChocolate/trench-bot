"""Your rule or AI trades live, with fake money.  python start.py live MY_BOT.py [--minutes 60]

This is the last gate of the exam, the only place where nobody can cheat. It hears every launch and every trade on pump.fun from the free Solana server, without
a key. Your bot sees exactly what it saw on the recorded launches, because both go through the same code (playground/engine.py Player). Its orders need five
blocks, about a second, and even longer if this computer falls behind. Every finished trade goes into my_bots/MY_BOT.live.csv. Start it as often as you want,
it goes on in the same file. After 14 different days:  python start.py exam my_bots/MY_BOT.live.csv --live

It uses about 0.8 GB of internet per hour. Nothing is ever sent, there's no code for that in here.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from playground.__main__ import load
from playground.engine import BET, NETWORK, Player, Rule, RuleError
from radar.predict import Radar
from radar.watch import Watch
from road.exam import LATE
from road.learn import as_rule, is_ai

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "paper" / "frozen.npz"  # the radar that also looked at the recorded launches. Another one would mean another number
QUIET_S, LONGEST_S = 300.0, 3600.0  # nobody trades it for this long, or it's this old: then it's over, like in the recordings
FULL = 99.99  # %: it graduates
MARGIN = 2  # blocks: transactions of one block don't all arrive at once
FIELDS = ("opened_at", "closed_at", "coin", "bot", "spent_sol", "pnl_sol", "roi_pct")


class LiveCoin:
    """One launch, from its first trade on."""

    def __init__(self, creator: bytes, slot: int, rule: Rule, radar: Radar | None) -> None:
        self.player, self.radar, self.watch = Player(rule, LATE), radar, Watch(creator, slot)
        self.numbers: dict[bytes, int] = {creator: 0}  # wallets are only numbers, and 0 is the creator
        self.sol = 0.0  # what the curve said after the last trade
        self.slot = slot
        self.began = 0  # seconds since 1970
        self.heard = time.monotonic()
        self.hole = False

    def trade(self, t: Any, slot: int, behind: int, progress: float) -> bool:
        """True when our own trade in it is over."""
        paid, now = t.sol_amount / 1e9 * (1 if t.is_buy else -1), t.after.virtual_sol_reserves / 1e9
        if self.sol and abs(self.sol + paid - now) > 0.002 + 0.001 * abs(paid):
            self.hole = True  # the free server has swallowed a trade. Your bot never learned to deal with that
        self.sol, self.slot, self.began, self.heard = now, max(slot, self.slot), self.began or t.timestamp, time.monotonic()
        who = bytes(t.user)
        if self.radar:
            self.watch.trade(who, t.is_buy, t.sol_amount / 1e9, t.token_amount, self.slot, progress, t.app)
        self.player.delay = LATE + behind
        return self.player.trade(self.slot, self.numbers.setdefault(who, len(self.numbers)), paid if t.is_buy else min(paid, -1e-9), progress, self._chance)

    def _chance(self) -> float:
        """Asked as often as for the recorded launches: after every trade for the first 96, then after every third."""
        n = len(self.watch.rows)
        if self.radar is None or n < self.radar.first or (n > 96 and n % 3):
            return self.player.coin.chance
        return round(self.radar.chance(np.array(self.watch.rows)) or 0.0, 4)


class Market:
    """All launches since it was started. Every one of them is one possible trade."""

    def __init__(self, rule: Rule, radar: Radar | None, done: Callable[[dict[str, Any]], None]) -> None:
        self.rule, self.radar, self.done = rule, radar, done
        self.coins: dict[bytes, LiveCoin] = {}
        self.newest = 0  # the newest block anybody has told us about, also if we haven't come to it yet
        self.trades = self.launches = self.holes = 0

    def hear(self, slot: int, events: Iterable[tuple[str, dict[str, Any]]], app: int = 0) -> None:
        """One transaction."""
        from solders.pubkey import Pubkey

        from chain.pump_state import TradeTick
        from math_engine.bonding_curve import progress_pct

        self.newest = max(self.newest, slot)
        for name, body in events:
            if name == "CreateEvent":
                if not body.get("is_mayhem_mode") and body.get("quote_mint", Pubkey.default()) == Pubkey.default():
                    self.launches += 1
                    self.coins.setdefault(bytes(body["mint"]), LiveCoin(bytes(body["creator"]), slot, self.rule, self.radar))
            elif name == "TradeEvent" and (coin := self.coins.get(mint := bytes(body["mint"]))) is not None:
                t = TradeTick.from_event(body, app=app)
                self.trades += 1
                progress = progress_pct(t.after)
                over = coin.trade(t, slot, self.newest - slot, progress)
                if progress >= FULL and not over:
                    coin.player.end()
                    over = True
                if over or coin.hole and not self._in(coin):
                    self.holes += coin.hole and not over
                    self._forget(mint)
        self._orders(slot - MARGIN)

    @staticmethod
    def _in(coin: LiveCoin) -> bool:
        return coin.player.coin.holding

    def _orders(self, slot: int) -> None:
        """Orders get in, also if nobody else trades that coin right now."""
        for mint in [m for m, c in self.coins.items() if c.player.waiting]:
            if self.coins[mint].player.until(slot):
                self._forget(mint)

    def tidy(self, everything: bool = False) -> None:
        """Coins that are over. ``everything``: we stop here, and what's still open is sold at the last price. Leaving it out would be a way to hide losses."""
        now = time.monotonic()
        for mint, c in list(self.coins.items()):
            if everything or now - c.heard > QUIET_S or c.player.coin.age > LONGEST_S:
                c.player.end()
                self._forget(mint)

    def _forget(self, mint: bytes) -> None:
        coin = self.coins.pop(mint)
        p = coin.player
        if p.result is None:
            return
        from solders.pubkey import Pubkey

        at = lambda s: datetime.fromtimestamp(coin.began + s, UTC).isoformat(timespec="seconds")  # noqa: E731
        self.done({"opened_at": at(p.entered), "closed_at": at(p.coin.age), "coin": str(Pubkey.from_bytes(mint)), "spent_sol": round(BET + NETWORK, 4), "pnl_sol": round(p.result / 100 * (BET + NETWORK), 6), "roi_pct": round(p.result, 2)})


def bot(path: Path) -> tuple[Rule, Radar | None]:
    """Your file as a rule, and the crash radar if it wants to know what that thinks."""
    rule = as_rule(path) if is_ai(path) else load(path)
    source = path.read_text(encoding="utf-8")
    return rule, Radar.load(FROZEN) if "chance" in source or "highest" in source else None


async def listen(market: Market, seconds: float, say: Callable[[str], None] = print) -> None:
    from chain.constants import PUMP_PROGRAM_ID
    from chain.pump_state import pump_codec
    from cookbook._listen import blocks
    from radar.events import app_of

    waiting: asyncio.Queue[tuple[int, list[str]] | None] = asyncio.Queue()

    async def read() -> None:
        async for slot, lines in blocks(str(PUMP_PROGRAM_ID), seconds):
            market.newest = max(market.newest, slot)  # so that nobody trades on an old price without knowing it
            waiting.put_nowait((slot, lines))
        waiting.put_nowait(None)

    reader, codec, told = asyncio.create_task(read()), pump_codec(), time.monotonic()
    try:
        while (heard := await waiting.get()) is not None:
            slot, lines = heard
            market.hear(slot, codec.decode_log_events(lines), app_of(lines))
            if time.monotonic() - told > 60:
                told = time.monotonic()
                market.tidy()
                say(f"{time.strftime('%H:%M')}  {market.launches:,} launches and {market.trades:,} trades heard, watching {len(market.coins)} coins, {waiting.qsize()} messages behind")
    finally:
        reader.cancel()
        market.tidy(everything=True)


def main(arguments: list[str] | None = None) -> int:
    ask = argparse.ArgumentParser(prog="python start.py live", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("file", type=Path)
    ask.add_argument("--minutes", type=float, default=60.0)
    a = ask.parse_args(arguments)
    try:
        rule, radar = bot(a.file)
    except RuleError as exc:
        print(exc)
        return 1
    out = ROOT / "my_bots" / f"{a.file.stem}.live.csv"
    out.parent.mkdir(exist_ok=True)
    results: list[float] = []

    def done(row: dict[str, Any]) -> None:
        new = not out.exists()
        with out.open("a", encoding="utf-8", newline="") as f:
            write = csv.DictWriter(f, FIELDS)
            if new:
                write.writeheader()
            write.writerow({**row, "bot": a.file.stem})
        results.append(row["roi_pct"])
        print(f"{time.strftime('%H:%M:%S')}  {row['coin'][:8]}  {row['roi_pct']:+.1f}%", flush=True)

    market = Market(rule, radar, done)
    print(f"{a.file.stem} trades live for {a.minutes:g} minutes, with fake money. Ctrl+C stops it.", flush=True)
    try:
        asyncio.run(listen(market, a.minutes * 60, lambda text: print(text, flush=True)))
    except KeyboardInterrupt:
        print("Stopped.")
    average = f", {np.mean(results):+.1f}% on average" if results else ""
    print(f"\n{market.launches:,} launches and {market.trades:,} trades heard, {market.holes} coins left out because trades were missing. {len(results)} trades{average}.")
    if out.exists():
        print(f"All of them are in {out.relative_to(ROOT).as_posix()}. How it's doing so far:  python start.py exam {out.relative_to(ROOT).as_posix()} --live")
    return 0


if __name__ == "__main__":
    sys.exit(main())
