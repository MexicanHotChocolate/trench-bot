"""Strategy 7 - "Pilot": the AI decides. It buys when the pilot (pilot/) says that buying right now pays, and sells half a minute later.

The pilot looks at every coin on pump.fun from its 8th trade on, twice a second. It knows who trades how much and how fast, and it asks the crash radar's
network if one person is behind the coin. It learned from every moment of every recorded coin what buying there would have made, and it keeps learning
from all coins the bot hears (pilot/grow.py) and from how these paper trades really end (pilot/reality.py).

There are no other rules, on purpose. Most of its trades lose a little and a few win a lot, so there is no tight stop and no rug filter: the rug filter
knows less than the network, and in the recordings a stop threw winners away. What protects the money is that it bets small until it has proven itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from strategies.base import (
    EntryDecision,
    ExitDecision,
    PositionView,
    TokenContext,
    pnl_pct,
)

FRESH_S = 1.5  # an older opinion is about another price
FULL_PCT = 95.0


def opinion(crowd: Mapping[str, Any] | None, now: float) -> dict[str, float]:
    """What the pilot says right now: ``edge`` (above zero means buy) and the growth it promises. Empty if it said nothing lately."""
    said = crowd or {}
    if said.get("edge") is None or now - float(said.get("edge_ts") or 0.0) > FRESH_S:
        return {}
    return {"edge": float(said["edge"]), "promise": float(said.get("promise") or 0.0)}


def edge(ctx: TokenContext) -> float | None:
    return opinion(ctx.crowd, ctx.now).get("edge")


class PilotBot:
    name = "pilot"

    def entry(self, ctx: TokenContext, params: Mapping[str, Any]) -> EntryDecision | None:
        said = edge(ctx)
        if said is None or said <= float(params["extra_edge"]) or ctx.migrated or ctx.is_mayhem or not 0.0 < ctx.snap.progress < FULL_PCT:
            return None
        return EntryDecision(reason=f"pilot: worth it by {said:+.2f} at {ctx.snap.progress:.0f}% of the curve, out in {int(params['hold_s'])} s", score=said, size_pct=float(params["position_size_pct"]),
                             slippage_bps=int(params["slippage_bps"]))

    def exit(self, pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None:
        if ctx.migrated or ctx.snap.progress >= 100.0:
            return ExitDecision(1.0, "migrated")
        if ctx.now - pos.opened_ts >= float(params["hold_s"]):
            return ExitDecision(1.0, "ride_over")
        if pnl_pct(pos) <= -float(params["stop_loss_pct"]):
            return ExitDecision(1.0, "stop_loss")
        return None
