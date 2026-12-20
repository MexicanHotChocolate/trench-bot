"""Strategy 3 - "second leg": buy the first deep pullback of a coin that already graduated.

Works on migrated (PumpSwap) coins using the free DEX Screener snapshots collected after
migration (market cap converted to SOL with the scanner's SOL/USD):

* graduated between ``grad_age_min_s`` and ``grad_age_max_s`` ago;
* post-migration peak market cap >= ``min_peak_mcap_sol`` (real demand existed);
* current market cap ``pullback_min_pct``..``pullback_max_pct`` below that peak;
* reversal: buy/sell count ratio over 5 minutes >= ``min_buy_sell_ratio_5m`` and, optionally,
  two consecutive higher per-minute lows.

Exits: shared rules, partial take-profit on a retest of the prior peak, and a hard stop
``stop_below_low_pct`` below the pullback low.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from strategies.base import EntryDecision, ExitDecision, PositionView, TokenContext, common_exit


def minute_lows(history: Sequence[Mapping[str, Any]], now: float, minutes: int = 3) -> list[float]:
    """Lowest market cap (SOL) in each of the last ``minutes`` whole minutes, oldest first."""
    buckets: dict[int, float] = {}
    for point in history:
        age_min = int((now - float(point["t"])) // 60)
        if 0 <= age_min < minutes:
            mcap = float(point["mcap_sol"])
            buckets[age_min] = min(buckets.get(age_min, mcap), mcap)
    return [buckets[m] for m in sorted(buckets, reverse=True)]


class SecondLeg:
    name = "second_leg"

    def entry(self, ctx: TokenContext, params: Mapping[str, Any]) -> EntryDecision | None:
        if not ctx.migrated or ctx.migrated_ts is None or not ctx.dex_history:
            return None
        age = ctx.now - ctx.migrated_ts
        if not float(params["grad_age_min_s"]) <= age <= float(params["grad_age_max_s"]):
            return None
        mcaps = [float(p["mcap_sol"]) for p in ctx.dex_history if float(p["t"]) >= ctx.migrated_ts]
        if len(mcaps) < 4:
            return None
        peak, current = max(mcaps), mcaps[-1]
        if peak < float(params["min_peak_mcap_sol"]) or current <= 0:
            return None
        pullback = 100.0 * (1.0 - current / peak)
        if not float(params["pullback_min_pct"]) <= pullback <= float(params["pullback_max_pct"]):
            return None
        latest = ctx.dex_history[-1]
        buys, sells = int(latest.get("b5", 0)), int(latest.get("s5", 0))
        if buys / max(1, sells) < float(params["min_buy_sell_ratio_5m"]):
            return None
        lows = minute_lows(ctx.dex_history, ctx.now)
        if params.get("require_higher_lows", True) and not (len(lows) == 3 and lows[0] < lows[1] < lows[2]):
            return None
        if not ctx.gate.passed:
            return None
        recent_low = min(mcaps[-6:])
        return EntryDecision(
            reason=f"sl pullback={pullback:.0f}% peak={peak:.0f}SOL b/s5={buys}/{sells}",
            score=pullback * buys / max(1, sells),
            size_pct=float(params["position_size_pct"]),
            slippage_bps=int(params["slippage_bps"]),
            venue="PUMPSWAP",
            ref_low=recent_low,
            ref_high=peak,
        )

    def exit(self, pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None:
        common = common_exit(pos, ctx, params)
        if common is not None:
            return common
        mcap = float((ctx.dex or {}).get("mcap_sol", 0.0)) or ctx.snap.mcap_sol
        if mcap <= 0:
            return None
        if pos.ref_low > 0 and mcap < pos.ref_low * (1.0 - float(params["stop_below_low_pct"]) / 100.0):
            return ExitDecision(1.0, "below_pullback_low")
        if pos.partial_done == 0 and pos.ref_high > 0 and mcap >= 0.98 * pos.ref_high:
            return ExitDecision(float(params["tp_retest_fraction"]), "peak_retest")
        return None
