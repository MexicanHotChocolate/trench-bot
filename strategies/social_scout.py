"""Strategy 5 - "Social scout": a coin people are posting about on Telegram or DEX Screener, bought only when the chart agrees.

A mention is a lead, never a buy by itself: most called coins are shills or somebody's exit liquidity. The brain
counts mentions and distinct voices per coin from the social feeds (data/social/*.jsonl) and sends a hype score;
a mentioned coin is watched closely for 15 minutes. A scout buys only when all of these hold at once:
* recent mentions from enough distinct voices, and a hype score;
* real buying on the curve right now (net inflow, buy/sell ratio, distinct buyers) inside its curve window;
* the anti-rug gate and, once trusted, the learned dump risk.
Exits are Final Stretch's: the shared stops, a progress stop, stagnation, part profit before and a sale at graduation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from strategies.base import EntryDecision, ExitDecision, PositionView, TokenContext
from strategies.final_stretch import FinalStretch

_FS = FinalStretch()


def social_facts(ctx: TokenContext) -> tuple[int, int, float]:
    """(mentions, distinct voices, seconds since the brain last counted them) for this coin."""
    s = ctx.social or {}
    return int(s.get("mentions", 0) or 0), int(s.get("voices", 0) or 0), ctx.now - float(s.get("ts", 0.0) or 0.0)


class SocialScout:
    name = "social_scout"

    def entry(self, ctx: TokenContext, params: Mapping[str, Any]) -> EntryDecision | None:
        snap = ctx.snap
        if ctx.migrated or (ctx.is_mayhem and not params.get("allow_mayhem", False)):
            return None
        mentions, voices, age = social_facts(ctx)
        if mentions < int(params["min_mentions"]) or age > float(params["max_mention_age_s"]):
            return None
        if voices < int(params["min_voices"]):
            return None
        floor = float(params.get("min_source_score", 0.0))
        if floor > 0 and float((ctx.social or {}).get("source_score") or 0.0) < floor:
            return None
        min_hype = float(params.get("min_hype", 0.0))
        if min_hype > 0 and (ctx.ai_score is None or ctx.ai_score < min_hype):
            return None
        if not float(params["entry_progress_min"]) <= snap.progress <= float(params["entry_progress_max"]):
            return None
        if snap.dev_sold_pct > 1.0:
            return None
        if snap.net_inflow_30 < float(params["min_net_inflow_30s_sol"]):
            return None
        if snap.buy_sell_ratio_30 < float(params["min_buy_sell_ratio_30s"]):
            return None
        if snap.unique_buyers_60 < int(params["min_unique_buyers_60s"]):
            return None
        ceiling = float(params.get("max_p_dump", 1.0))
        if ceiling < 1.0 and (ctx.p_dump is None or ctx.p_dump > ceiling):  # relies on the dump-risk model: never buys blind
            return None
        if not ctx.gate.passed:
            return None
        score = (1.0 + min(5, voices)) * max(0.1, snap.net_inflow_30) * (1.0 - ctx.gate.p_rug)
        return EntryDecision(
            reason=f"social mentions={mentions} voices={voices} hype={ctx.ai_score if ctx.ai_score is not None else '-'} p={snap.progress:.1f}",
            score=score,
            size_pct=float(params["position_size_pct"]),
            slippage_bps=int(params["slippage_bps"]),
        )

    def exit(self, pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None:
        return _FS.exit(pos, ctx, params)
