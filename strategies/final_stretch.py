"""Strategy 1 - "Final Stretch": ride bonding-curve coins through the last part of the curve.

Entry (all must hold): progress inside [entry_progress_min, entry_progress_max]; at least
``min_observed_s`` of per-trade data; strong net inflow and buy/sell ratio over 30 s; enough
*distinct* buyers over 60 s; non-negative progress velocity; anti-rug gate passed; optional AI score.

Exits: shared rules (dev sell / whale dump reflex, stop loss, trailing, max hold), then
* "take initials": at ``tp_initials_at_pct`` profit sell just enough to get the stake back, the rest rides for free
  (0 = off; the trench habit, checked on the replay before a bot uses it);
* partial take-profit at ``partial_exit_progress`` (sell into the pre-graduation FOMO);
* progress stop if the curve falls ``stop_progress_drop`` points below the entry progress;
* stagnation stop if progress gained < ``stagnation_min_gain`` within ``stagnation_s``;
* on completion (migration) exit unless ``hold_through_migration``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from strategies import overrides
from strategies.worst_devs import is_worst_dev
from strategies.base import EntryDecision, ExitDecision, PositionView, TokenContext, common_exit, in_quiet_hours, pnl_pct


class FinalStretch:
    name = "final_stretch"

    def soft_failures(self, ctx: TokenContext, params: Mapping[str, Any]) -> list[str]:
        """The soft rules this coin fails right now (strategies/overrides.py may bend one of them)."""
        snap = ctx.snap
        failed = []
        if snap.observed_s < float(params["min_observed_s"]):
            failed.append("observed")
        if snap.net_inflow_30 < float(params["min_net_inflow_30s_sol"]):
            failed.append("in30")
        if snap.buy_sell_ratio_30 < float(params["min_buy_sell_ratio_30s"]):
            failed.append("bs30")
        if snap.unique_buyers_60 < int(params["min_unique_buyers_60s"]):
            failed.append("u60")
        ratio = snap.unique_buyer_ratio_60
        if ratio != ratio or ratio < float(params["min_unique_buyer_ratio_60s"]):  # NaN-safe
            failed.append("ur60")
        if snap.velocity_pct_s < float(params["min_velocity_pct_s"]):
            failed.append("vel")
        # learned upper bounds: spikes, crowds, stale coins and parabolic curves are where the losses came from
        if snap.net_inflow_30 > float(params.get("max_net_inflow_30s_sol", 40.0)):
            failed.append("in30_max")
        if snap.unique_buyers_60 > int(params.get("max_unique_buyers_60s", 250)):
            failed.append("u60_max")
        if snap.observed_s > float(params.get("max_observed_s", 7200)):
            failed.append("observed_max")
        if snap.velocity_pct_s > float(params.get("max_velocity_pct_s", 3.0)):
            failed.append("vel_max")
        if ctx.p_win is not None and ctx.p_win < float(params.get("min_p_win", 0.0)):
            failed.append("p_win")
        if not params.get("fresh_creator_ok", True) and int((ctx.audit or {}).get("creator_prior") or 0) < 1:
            failed.append("creator")  # a deployer wallet with no history: where coordinated dumps live
        min_ai = float(params.get("min_ai_score", 0.0))
        if min_ai > 0 and (ctx.ai_score is None or ctx.ai_score < min_ai):
            failed.append("ai")
        return failed

    def hard_ok(self, ctx: TokenContext, params: Mapping[str, Any]) -> bool:
        """Rules that never bend."""
        snap = ctx.snap
        if ctx.migrated or (ctx.is_mayhem and not params.get("allow_mayhem", False)):
            return False
        if not float(params["entry_progress_min"]) <= snap.progress <= float(params["entry_progress_max"]):
            return False
        if snap.dev_sold_pct > float(params.get("max_dev_sold_pct", 1.0)):  # creator already distributing into the run
            return False
        ceiling = float(params.get("max_p_dump", 1.0))
        if ceiling < 1.0 and (ctx.p_dump is None or ctx.p_dump > ceiling):
            return False  # a bot that relies on the dump-risk model never buys blind (2026-11-20: unknown risk used to pass)
        floor = float(params.get("min_market_roi", -100.0))
        if floor > -100.0 and ctx.market_roi is not None and ctx.market_roi < floor:
            return False  # cold market brake: the coins of the last 2 hours have been losing
        if in_quiet_hours(params, ctx.now):
            return False  # quiet hours: the weakest time of day for this bot's rules
        max_age = float(params.get("max_age_s", 0) or 0)
        if max_age > 0 and ctx.created_ts > 0 and ctx.now - ctx.created_ts > max_age:
            return False  # an old coin crawling into the final stretch: lost money live; fast movers won
        if params.get("skip_worst_devs") and is_worst_dev(ctx.creator):
            return False  # the creator's earlier coins kept dumping or rugging (librarian's worst-devs list)
        return bool(ctx.gate.passed)

    def entry(self, ctx: TokenContext, params: Mapping[str, Any]) -> EntryDecision | None:
        snap = ctx.snap
        if not self.hard_ok(ctx, params):
            return None
        failed = self.soft_failures(ctx, params)
        note = ""
        size = float(params["position_size_pct"])
        if failed:
            ok, signs = overrides.allowed(failed, ctx, params)
            if not ok:
                return None
            size *= float(params.get("override_size_factor", 0.7))
            note = f" override:{failed[0]} by {overrides.describe(signs)}"
        score = snap.net_inflow_30 * min(3.0, snap.buy_sell_ratio_30) * (1.0 - ctx.gate.p_rug)
        return EntryDecision(
            reason=f"fs p={snap.progress:.1f} in30={snap.net_inflow_30:.1f} b/s={snap.buy_sell_ratio_30:.1f} u60={snap.unique_buyers_60}{note}"[:160],
            score=score,
            size_pct=size,
            slippage_bps=int(params["slippage_bps"]),
            override=failed[0] if failed else "",
        )

    def exit(self, pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None:
        common = common_exit(pos, ctx, params)
        if common is not None:
            return common
        snap = ctx.snap
        if ctx.migrated or snap.progress >= 100.0:
            if not params.get("hold_through_migration", False):
                return ExitDecision(1.0, "migrated")
            return None
        tp_at = float(params.get("tp_initials_at_pct", 0.0) or 0.0)
        if pos.partial_done == 0 and tp_at > 0 and pos.mark_value_lamports > 0 and pnl_pct(pos) >= tp_at:
            return ExitDecision(min(1.0, pos.cost_lamports / pos.mark_value_lamports), "take_initials")
        if pos.partial_done == 0 and snap.progress >= float(params["partial_exit_progress"]):
            return ExitDecision(float(params["partial_exit_fraction"]), "pre_graduation_tp")
        if snap.progress < pos.entry_progress - float(params["stop_progress_drop"]):
            return ExitDecision(1.0, "progress_stop")
        held = ctx.now - pos.opened_ts
        if pos.partial_done == 0 and held >= float(params["stagnation_s"]) and snap.progress - pos.entry_progress < float(params["stagnation_min_gain"]):
            return ExitDecision(1.0, "stagnation")
        return None
