"""Strategy 6 - "Launch ride": some launches are pumped by one crew. The creator buys a big part of the coin in the launch itself, the crew's
wallets buy it up for half a minute, then everybody sells in one block. This rides the half minute and is gone before the end.

Found on 2026-12-23 in a recording of every normal launch of three hours: when the creator bought 17+ SOL in the launch, buying about a second
later and selling 30 seconds after that made money on average (README.md has the numbers, on launches it had never seen). The average keeps
rising until about 30-45 seconds and falls after that. Smaller creator buys, waiting for graduation and tight stops all lost.

Most of that came from one operator who always put in the same amount. So a bot can also ask for a record (``min_operator_rides``): it then rides
only amounts it has seen before, whose last launches would have paid (streams/operators.py). That finds the next operator by itself, and does
nothing while nobody pays.

It is not a rug check, it is the opposite: these coins do crash, almost all of them. So the rug filter does not apply here, the only
protection is being out in time, and most rides still lose. The rare big ones pay for them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from strategies.base import EntryDecision, ExitDecision, PositionView, TokenContext, pnl_pct


FULL_PCT = 90.0  # a creator who buys (nearly) the whole curve leaves nothing to ride


def known_to_pay(ctx: TokenContext, params: Mapping[str, Any]) -> bool:
    """Has whoever launched this been worth following? True for a bot that does not ask."""
    need, seen = int(params.get("min_operator_rides", 0) or 0), ctx.operator or {}
    return need <= 0 or (int(seen.get("rides") or 0) >= need and float(seen.get("mean") or 0.0) >= float(params["min_operator_mean_pct"]))


class LaunchRide:
    name = "launch_ride"

    def entry(self, ctx: TokenContext, params: Mapping[str, Any]) -> EntryDecision | None:
        if ctx.migrated or ctx.is_mayhem or ctx.launch_sol < float(params["min_creator_buy_sol"]):
            return None
        if ctx.snap.progress >= FULL_PCT or not known_to_pay(ctx, params):
            return None
        if not 0.0 < ctx.created_ts or ctx.now - ctx.created_ts > float(params["max_launch_age_s"]):
            return None
        return EntryDecision(
            reason=f"launch ride: the creator bought {ctx.launch_sol:.2f} SOL in the launch" + (
                f" (the last {ctx.operator['rides']} like it: {ctx.operator['mean']:+.0f}%)" if ctx.operator else "") + f", out in {int(params['hold_s'])} s",
            score=ctx.launch_sol,
            size_pct=float(params["position_size_pct"]),
            slippage_bps=int(params["slippage_bps"]),
        )

    def exit(self, pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None:
        if ctx.migrated or ctx.snap.progress >= 100.0:
            return ExitDecision(1.0, "migrated")
        if ctx.now - pos.opened_ts >= float(params["hold_s"]):
            return ExitDecision(1.0, "ride_over")
        if pnl_pct(pos) <= -float(params["stop_loss_pct"]):
            return ExitDecision(1.0, "stop_loss")
        return None
