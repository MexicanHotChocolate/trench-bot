"""Shared strategy interfaces: decision contexts, entry/exit decisions and the common exit rules."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from filters.anti_rug_ml import GateResult
from math_engine.features import FeatureSnapshot

TESTED_SALE_WAIT_S = 60.0  # how long a tested sale keeps a bot that reacts to them from buying the coin


@dataclass(frozen=True, slots=True)
class TokenContext:
    """Everything a strategy may look at for one token at one moment."""

    mint: str
    now: float
    snap: FeatureSnapshot
    audit: Mapping[str, Any] | None
    gate: GateResult
    ai_score: float | None = None
    is_mayhem: bool = False
    creator: str = ""
    tier: str = ""
    migrated: bool = False
    migrated_ts: float | None = None
    dex: Mapping[str, Any] | None = None
    dex_history: Sequence[Mapping[str, Any]] = field(default_factory=tuple)  # oldest first
    tracked_buys: Sequence[tuple[str, float]] = field(default_factory=tuple)  # (wallet, ts) within the window
    tracked_sells: Sequence[tuple[str, float]] = field(default_factory=tuple)  # (wallet, ts) - mirror exits
    wallet_stats: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    p_win: float | None = None  # the trusted entry model's win odds for this strategy, None while it is still learning
    social: Mapping[str, Any] | None = None  # brain's social counts for this coin: mentions, voices, sources, ts
    p_dump: float | None = None  # the trusted dump-risk model's odds of a coordinated dump (loss of 50%+), None while it is still learning
    market_roi: float | None = None  # the market reading: how coins that crossed 62% in the last 2 h fared (trainer/regime.py), None if unknown
    created_ts: float = 0.0  # when the coin launched (or was first seen, for coins found late); 0 = unknown
    crowd: Mapping[str, Any] | None = None  # who is behind the coin (streams/crowd.py), None when nobody counted
    launch_sol: float = 0.0  # what its creator paid for the first buy, in the launch itself
    operator: Mapping[str, Any] | None = None  # how earlier launches with exactly that amount did (streams/operators.py), None for a new one


@dataclass(frozen=True, slots=True)
class EntryDecision:
    reason: str
    score: float
    size_pct: float
    slippage_bps: int
    venue: str = "PUMPFUN"
    trigger_wallets: tuple[str, ...] = ()
    ref_low: float = 0.0
    ref_high: float = 0.0
    override: str = ""  # the one rule an override bent (strategies/overrides.py); "" for a normal entry


@dataclass(frozen=True, slots=True)
class PositionView:
    """What exit rules need to know about one open position (maintained by the engine)."""

    bot_id: str
    mint: str
    strategy: str
    opened_ts: float
    entry_progress: float
    cost_lamports: int  # everything spent to open (curve + fees + tx fees + tip), excl. refundable rent
    tokens_remaining: int
    tokens_initial: int
    realized_lamports: int  # proceeds already received from partial exits
    mark_value_lamports: int  # liquidation value of the remaining tokens right now (after exit fees)
    high_water_lamports: int  # best (realized + mark) seen so far
    partial_done: int  # number of scale-out steps completed
    migrated: bool = False
    entry_dev_sold_pct: float = 0.0  # creator selling already seen before entry (only new selling triggers exits)
    trigger_wallets: tuple[str, ...] = ()  # wallet-convergence entries: the wallets that triggered it
    ref_low: float = 0.0  # strategy reference levels (e.g. pullback low / prior peak market cap in SOL)
    ref_high: float = 0.0


@dataclass(frozen=True, slots=True)
class ExitDecision:
    fraction: float  # of the *remaining* tokens
    reason: str
    emergency: bool = False


class Strategy(Protocol):
    name: str

    def entry(self, ctx: TokenContext, params: Mapping[str, Any]) -> EntryDecision | None: ...

    def exit(self, pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None: ...


def total_value(pos: PositionView) -> int:
    return pos.realized_lamports + pos.mark_value_lamports


def pnl_pct(pos: PositionView) -> float:
    return 0.0 if pos.cost_lamports <= 0 else 100.0 * (total_value(pos) - pos.cost_lamports) / pos.cost_lamports


def in_quiet_hours(params: Mapping[str, Any], now: float | None = None) -> bool:
    """True inside a bot's quiet hours: ``quiet_hours`` hours from ``quiet_utc_from`` UTC (0 hours = off), when it opens no new trades."""
    hours = int(params.get("quiet_hours", 0) or 0)
    if hours <= 0:
        return False
    hour = time.gmtime(time.time() if now is None else now).tm_hour
    return (hour - int(params.get("quiet_utc_from", 7))) % 24 < hours


def panic_reason(params: Mapping[str, Any], by_creator: bool, pct: float) -> str | None:
    """Why a bot with these rules sells at once when somebody sells ``pct`` % of the supply, or None when it stays calm."""
    if by_creator and params.get("exit_on_dev_sell", True):
        return "reflex_dev_sell"
    return f"reflex_whale_sell_{pct:.1f}pct" if pct >= float(params.get("reflex_sell_pct_supply", 2.0)) else None


def common_exit(pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None:
    """Rules shared by every on-chain strategy, checked in priority order."""
    snap = ctx.snap
    if params.get("exit_on_dev_sell", True) and snap.dev_sold_pct - pos.entry_dev_sold_pct > 0.05:
        return ExitDecision(1.0, "dev_sold", emergency=True)
    # The 60 s window must lie entirely after entry; the engine's tick-level reflex covers the first minute.
    if ctx.now - pos.opened_ts >= 60.0 and snap.max_sell_pct_60 >= float(params.get("reflex_sell_pct_supply", 2.0)):
        return ExitDecision(1.0, "whale_dump", emergency=True)
    if pnl_pct(pos) <= -float(params.get("stop_loss_pct", 18.0)):
        return ExitDecision(1.0, "stop_loss")
    take_profit = float(params.get("take_profit_pct", 0.0) or 0.0)  # sell everything at this profit (0 = off)
    if take_profit > 0 and pnl_pct(pos) >= take_profit:
        return ExitDecision(1.0, "take_profit")
    high = pos.high_water_lamports
    if high > pos.cost_lamports and total_value(pos) <= high * (1.0 - float(params.get("trailing_stop_pct", 20.0)) / 100.0):
        return ExitDecision(1.0, "trailing_stop")
    if ctx.now - pos.opened_ts >= float(params.get("max_hold_s", 900)):
        return ExitDecision(1.0, "max_hold")
    return None
