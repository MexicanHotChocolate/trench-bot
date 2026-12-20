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

import statistics
from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass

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


def score_wallets(
    rows: Sequence[TradeRow],
    *,
    copy_lag_s: int = 2,
    min_round_trips: int = 4,
    bait_hold_s: float = 45.0,
    bait_share: float = 0.5,
) -> list[WalletScore]:
    by_mint: dict[str, list[TradeRow]] = defaultdict(list)
    for row in rows:
        by_mint[row.mint].append(row)
    timelines: dict[str, tuple[list[int], list[float]]] = {}
    peak_after: dict[str, list[float]] = {}
    for mint, trades in by_mint.items():
        trades.sort(key=lambda r: r.ts)
        times = [t.ts for t in trades]
        prices = [_price(t) for t in trades]
        timelines[mint] = (times, prices)
        running = 0.0
        peaks = [0.0] * len(prices)
        for i in range(len(prices) - 1, -1, -1):
            running = max(running, prices[i])
            peaks[i] = running
        peak_after[mint] = peaks

    def price_at(mint: str, ts: int) -> float | None:
        times, prices = timelines[mint]
        index = bisect_left(times, ts)
        if index >= len(times):
            return None
        return prices[index]

    trips: dict[str, list[tuple[float, float, bool, bool]]] = defaultdict(list)  # (follower_roi, hold_s, early_dump, five_x)
    open_buys: dict[tuple[str, str], deque[TradeRow]] = defaultdict(deque)  # FIFO: each sell closes the oldest open buy
    for mint, trades in by_mint.items():
        times, _ = timelines[mint]
        for trade in trades:
            key = (trade.user, mint)
            if trade.is_buy:
                open_buys[key].append(trade)
                continue
            if not open_buys[key]:
                continue
            buy = open_buys[key].popleft()
            entry = price_at(mint, buy.ts + copy_lag_s)
            exit_price = price_at(mint, trade.ts + copy_lag_s) or _price(trade)
            if not entry or not exit_price:
                continue
            roi = exit_price / entry - 1.0 - ROUND_TRIP_FEE
            hold = float(trade.ts - buy.ts)
            buy_index = bisect_left(times, buy.ts)
            five_x = peak_after[mint][buy_index] >= 5.0 * _price(buy) if buy_index < len(times) and _price(buy) > 0 else False
            trips[trade.user].append((roi, hold, hold < bait_hold_s, five_x))
    scores: list[WalletScore] = []
    for wallet, items in trips.items():
        if len(items) < min_round_trips:
            continue
        rois = [i[0] for i in items]
        holds = [i[1] for i in items]
        early = sum(i[2] for i in items)
        median_hold = statistics.median(holds)
        bait = median_hold < bait_hold_s or early / len(items) >= bait_share
        scores.append(
            WalletScore(
                wallet=wallet,
                round_trips=len(items),
                follower_win_rate=sum(r > 0 for r in rois) / len(rois),
                follower_avg_roi_pct=100.0 * sum(rois) / len(rois),
                median_hold_s=median_hold,
                early_dumps=early,
                five_x_hits=sum(i[3] for i in items),
                blacklisted=bait,
                reason="bait_fast_dumper" if bait else "",
            )
        )
    scores.sort(key=lambda s: (s.blacklisted, -s.follower_avg_roi_pct))
    return scores
