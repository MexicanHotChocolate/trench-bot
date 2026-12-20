"""Rolling per-token market features computed from the tick stream.

Trade ticks (decoded ``TradeEvent``s, only available while a coin is in the FOCUS tier) give exact
trader identity and sizes. State ticks (account updates / polls) give reserves and progress. Flows
are counted only from trade ticks so nothing is double counted; progress comes from both.

Features (names match the blueprint's gate where applicable):
* rolling buy/sell SOL and counts over 10 / 30 / 60 / 300 s, net inflow, buy/sell ratio;
* F5 ``signer_ratio_60``      unique signers / trades (wash loops reuse a few wallets);
* F6 ``trade_gini_60``        Gini of buy sizes (one whale + dust bots -> close to 1);
* F7 ``inter_arrival_cv_60``  CV of time gaps between buys (timer bots -> close to 0);
* F9 ``absorption``           share of a >= 2 SOL dump's price drop recovered within 30 s;
* progress velocity (%/s, least squares over 30 s) and acceleration; largest single sell as % of
  supply; cumulative creator (dev) selling; tracked smart-wallet buyers in the last 90 s.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from math_engine.bonding_curve import CurveState, progress_pct, spot_price_lamports_per_token

WINDOWS_S: tuple[float, ...] = (10.0, 30.0, 60.0, 300.0)
_BIG_DUMP_LAMPORTS = 2_000_000_000
_ABSORPTION_HORIZON_S = 30.0
LAMPORTS = 1_000_000_000


def gini(values: list[float]) -> float:
    """Gini coefficient of non-negative values (0 = equal, ->1 = concentrated)."""
    n = len(values)
    if n == 0:
        return float("nan")
    ordered = sorted(values)
    total = sum(ordered)
    if total <= 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(ordered))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def coefficient_of_variation(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return float("nan")
    mean = sum(values) / n
    if mean <= 0:
        return float("nan")
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(variance) / mean


def slope(points: list[tuple[float, float]]) -> float:
    """Least-squares slope dy/dt; 0 when fewer than 2 distinct times."""
    n = len(points)
    if n < 2:
        return 0.0
    mean_t = sum(t for t, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    denominator = sum((t - mean_t) ** 2 for t, _ in points)
    if denominator <= 0:
        return 0.0
    return sum((t - mean_t) * (y - mean_y) for t, y in points) / denominator


@dataclass(slots=True)
class _Trade:
    t: float
    trader: bytes
    is_buy: bool
    sol: int
    tokens: int


@dataclass(slots=True)
class FeatureSnapshot:
    progress: float = 0.0
    price_lamports: float = 0.0
    mcap_sol: float = 0.0
    real_sol: float = 0.0
    buy_sol: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    sell_sol: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    buys_30: int = 0
    sells_30: int = 0
    buys_60: int = 0
    sells_60: int = 0
    unique_buyers_60: int = 0
    unique_buyer_ratio_60: float = float("nan")
    signer_ratio_60: float = float("nan")
    trade_gini_60: float = float("nan")
    inter_arrival_cv_60: float = float("nan")
    net_inflow_30: float = 0.0
    buy_sell_ratio_30: float = 0.0
    velocity_pct_s: float = 0.0
    accel_pct_s2: float = 0.0
    max_sell_pct_60: float = 0.0
    dev_sold_pct: float = 0.0
    absorption: float = float("nan")
    tracked_buyers_90: int = 0
    observed_s: float = 0.0
    last_trade_t: float = 0.0
    trades_seen: int = 0


@dataclass(slots=True)
class TokenFeatures:
    """Rolling state for one mint. Feed ticks in time order; read :meth:`snapshot`."""

    creator: bytes = b""
    token_total_supply: int = 1_000_000_000_000_000
    trades: deque[_Trade] = field(default_factory=deque)
    progress_points: deque[tuple[float, float]] = field(default_factory=deque)
    tracked_buys: deque[tuple[float, bytes]] = field(default_factory=deque)
    state: CurveState | None = None
    first_trade_t: float = 0.0
    dev_sold_tokens: int = 0
    pending_dump: tuple[float, float, float] | None = None  # (t, price_before, price_after)
    absorption: float = float("nan")
    trades_seen: int = 0

    def on_state(self, t: float, state: CurveState) -> None:
        self.state = state
        self.progress_points.append((t, progress_pct(state)))
        while self.progress_points and t - self.progress_points[0][0] > 60.0:
            self.progress_points.popleft()
        self._resolve_dump(t)

    def on_trade(self, t: float, trader: bytes, is_buy: bool, sol: int, tokens: int, after: CurveState, *, tracked: bool) -> None:
        price_before = spot_price_lamports_per_token(self.state) if self.state is not None else 0.0
        self.trades.append(_Trade(t, trader, is_buy, sol, tokens))
        self.trades_seen += 1
        if self.first_trade_t == 0.0:
            self.first_trade_t = t
        while self.trades and t - self.trades[0].t > WINDOWS_S[-1]:
            self.trades.popleft()
        if not is_buy and self.creator and trader == self.creator:
            self.dev_sold_tokens += tokens
        if tracked and is_buy:
            self.tracked_buys.append((t, trader))
        while self.tracked_buys and t - self.tracked_buys[0][0] > 90.0:
            self.tracked_buys.popleft()
        self.on_state(t, after)
        if not is_buy and sol >= _BIG_DUMP_LAMPORTS and self.pending_dump is None and price_before > 0:
            self.pending_dump = (t, price_before, spot_price_lamports_per_token(after))

    def _resolve_dump(self, t: float) -> None:
        if self.pending_dump is None or self.state is None:
            return
        started, before, after = self.pending_dump
        if t - started < _ABSORPTION_HORIZON_S:
            return
        drop = before - after
        now_price = spot_price_lamports_per_token(self.state)
        self.absorption = max(-1.0, min(2.0, (now_price - after) / drop)) if drop > 0 else float("nan")
        self.pending_dump = None

    def snapshot(self, now: float) -> FeatureSnapshot:
        snap = FeatureSnapshot()
        state = self.state
        if state is not None:
            snap.progress = progress_pct(state)
            snap.price_lamports = spot_price_lamports_per_token(state)
            snap.mcap_sol = snap.price_lamports * state.token_total_supply / 1_000_000 / LAMPORTS
            snap.real_sol = state.real_sol_reserves / LAMPORTS
        buy_sol = [0.0, 0.0, 0.0, 0.0]
        sell_sol = [0.0, 0.0, 0.0, 0.0]
        buys_30 = sells_30 = buys_60 = sells_60 = 0
        traders_60: set[bytes] = set()
        buyers_60: set[bytes] = set()
        buy_sizes_60: list[float] = []
        buy_times_60: list[float] = []
        max_sell = 0
        for trade in self.trades:
            age = now - trade.t
            for i, window in enumerate(WINDOWS_S):
                if age <= window:
                    if trade.is_buy:
                        buy_sol[i] += trade.sol / LAMPORTS
                    else:
                        sell_sol[i] += trade.sol / LAMPORTS
            if age <= 30.0:
                buys_30 += trade.is_buy
                sells_30 += not trade.is_buy
            if age <= 60.0:
                traders_60.add(trade.trader)
                if trade.is_buy:
                    buys_60 += 1
                    buyers_60.add(trade.trader)
                    buy_sizes_60.append(trade.sol / LAMPORTS)
                    buy_times_60.append(trade.t)
                else:
                    sells_60 += 1
                    max_sell = max(max_sell, trade.tokens)
        trades_60 = buys_60 + sells_60
        snap.buy_sol = (buy_sol[0], buy_sol[1], buy_sol[2], buy_sol[3])
        snap.sell_sol = (sell_sol[0], sell_sol[1], sell_sol[2], sell_sol[3])
        snap.buys_30, snap.sells_30, snap.buys_60, snap.sells_60 = buys_30, sells_30, buys_60, sells_60
        snap.unique_buyers_60 = len(buyers_60)
        snap.unique_buyer_ratio_60 = len(buyers_60) / buys_60 if buys_60 else float("nan")
        snap.signer_ratio_60 = len(traders_60) / trades_60 if trades_60 else float("nan")
        snap.trade_gini_60 = gini(buy_sizes_60) if len(buy_sizes_60) >= 5 else float("nan")
        gaps = [b - a for a, b in zip(buy_times_60, buy_times_60[1:], strict=False)]
        snap.inter_arrival_cv_60 = coefficient_of_variation(gaps) if len(gaps) >= 4 else float("nan")
        snap.net_inflow_30 = buy_sol[1] - sell_sol[1]
        snap.buy_sell_ratio_30 = buys_30 / max(1, sells_30)
        recent = [p for p in self.progress_points if now - p[0] <= 30.0]
        snap.velocity_pct_s = slope(recent)
        first_half = [p for p in recent if now - p[0] > 15.0]
        second_half = [p for p in recent if now - p[0] <= 15.0]
        if len(first_half) >= 2 and len(second_half) >= 2:
            snap.accel_pct_s2 = (slope(second_half) - slope(first_half)) / 15.0
        supply = max(1, self.token_total_supply)
        snap.max_sell_pct_60 = 100.0 * max_sell / supply
        snap.dev_sold_pct = 100.0 * self.dev_sold_tokens / supply
        snap.absorption = self.absorption
        snap.tracked_buyers_90 = len({w for t, w in self.tracked_buys if now - t <= 90.0})
        snap.observed_s = now - self.first_trade_t if self.first_trade_t else 0.0
        snap.last_trade_t = self.trades[-1].t if self.trades else 0.0
        snap.trades_seen = self.trades_seen
        return snap
