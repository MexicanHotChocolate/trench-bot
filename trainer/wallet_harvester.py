"""Smart-wallet harvester: discover wallets worth following from our own recorded trades.

Uses the ``trades`` table (decoded TradeEvents of FOCUS coins) and the curve price path it
contains. For every wallet with enough round trips it measures what a *follower* would have
earned by copying 2 seconds after each buy and selling when the wallet sold:

* follower win rate / average ROI (copying lag and both legs' 1.25% fees included);
* median hold time - bait wallets that dump within ``bait_hold_s`` (45 s) are blacklisted;
* early-dump count; and a "5x" flag for wallets whose buys later reached 5x their entry price.

Only open-market behaviour we observed is used (the wallet actually bought on the curve with its
own SOL), which filters out insider hand-offs that inflate public PnL leaderboards.
"""

from __future__ import annotations

import sqlite3
import statistics
from array import array
from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

ROUND_TRIP_FEE = 0.025  # 1.25% per side


@dataclass(frozen=True, slots=True)
class TradeRow:
    mint: str
    ts: int  # seconds
    user: str
    is_buy: bool
    sol: int
    tokens: int
    v_sol: int
    v_tok: int


@dataclass(frozen=True, slots=True)
class WalletScore:
    wallet: str
    round_trips: int
    follower_win_rate: float
    follower_avg_roi_pct: float
    median_hold_s: float
    early_dumps: int
    five_x_hits: int
    blacklisted: bool
    reason: str


def _price(row: TradeRow) -> float:
    return row.v_sol / row.v_tok if row.v_tok > 0 else 0.0


@dataclass(slots=True)
class _Trips:
    """A wallet's round trips, packed: the whole market has hundreds of thousands of wallets."""

    rois: array = field(default_factory=lambda: array("d"))  # what a follower would have made
    holds: array = field(default_factory=lambda: array("d"))
    early: int = 0
    five_x: int = 0


def _one_coin(trades: list[TradeRow], trips: dict[str, _Trips], copy_lag_s: int, bait_hold_s: float) -> None:
    """Adds the round trips in one coin to the wallets that made them."""
    trades.sort(key=lambda r: r.ts)
    times, prices = [t.ts for t in trades], [_price(t) for t in trades]
    running, peaks = 0.0, [0.0] * len(prices)
    for i in range(len(prices) - 1, -1, -1):
        running = peaks[i] = max(running, prices[i])

    def price_at(ts: int) -> float | None:
        index = bisect_left(times, ts)
        return prices[index] if index < len(times) else None

    open_buys: dict[str, deque[TradeRow]] = defaultdict(deque)  # FIFO: each sell closes the oldest open buy
    for trade in trades:
        if trade.is_buy:
            open_buys[trade.user].append(trade)
            continue
        if not open_buys[trade.user]:
            continue
        buy = open_buys[trade.user].popleft()
        entry = price_at(buy.ts + copy_lag_s)
        exit_price = price_at(trade.ts + copy_lag_s) or _price(trade)
        if not entry or not exit_price:
            continue
        mine, hold = trips.setdefault(trade.user, _Trips()), float(trade.ts - buy.ts)
        mine.rois.append(exit_price / entry - 1.0 - ROUND_TRIP_FEE)
        mine.holds.append(hold)
        mine.early += hold < bait_hold_s
        mine.five_x += _price(buy) > 0 and peaks[bisect_left(times, buy.ts)] >= 5.0 * _price(buy)


def harvest(db_path: str, since: int) -> list[WalletScore]:
    """The same from the bot's database, one coin after the other: two days of the whole market are millions of trades and would not fit into the memory.
    Runs in a process of its own, because it takes a while."""
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        coins = (r[0] for r in conn.execute("SELECT DISTINCT mint FROM trades").fetchall())
        return score_wallets((TradeRow(r[0], int(r[1]), r[2], bool(r[3]), int(r[4]), int(r[5]), int(r[6]), int(r[7])) for r in conn.execute(
            "SELECT mint, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok FROM trades WHERE mint = ? AND ts >= ? ORDER BY ts, rowid", (mint, since))) for mint in coins)
    finally:
        conn.close()


def score_wallets(
    coins: Iterable[Iterable[TradeRow]],
    *,
    copy_lag_s: int = 2,
    min_round_trips: int = 4,
    bait_hold_s: float = 45.0,
    bait_share: float = 0.5,
) -> list[WalletScore]:
    """``coins``: the trades of one coin after the other."""
    trips: dict[str, _Trips] = {}
    for trades in coins:
        _one_coin(list(trades), trips, copy_lag_s, bait_hold_s)
    scores: list[WalletScore] = []
    for wallet, t in trips.items():
        n = len(t.rois)
        if n < min_round_trips:
            continue
        median_hold = statistics.median(t.holds)
        bait = median_hold < bait_hold_s or t.early / n >= bait_share
        scores.append(
            WalletScore(
                wallet=wallet,
                round_trips=n,
                follower_win_rate=sum(r > 0 for r in t.rois) / n,
                follower_avg_roi_pct=100.0 * sum(t.rois) / n,
                median_hold_s=median_hold,
                early_dumps=t.early,
                five_x_hits=t.five_x,
                blacklisted=bait,
                reason="bait_fast_dumper" if bait else "",
            )
        )
    scores.sort(key=lambda s: (s.blacklisted, -s.follower_avg_roi_pct))
    return scores
