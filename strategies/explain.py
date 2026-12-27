"""Explain an entry decision: every condition a strategy checks, its live value, what it needs, pass or fail.

This is what the desktop app's Thinking view shows and what its Markdown export hands to whoever patches
the bot. It mirrors each strategy's ``entry()`` condition by condition; ``tests/offline_checks.py`` holds a
parity check (all conditions pass exactly when ``entry()`` fires) so the explanation can never drift from
the real logic unnoticed.

Each check is a tuple ``(key, value, need, ok)``. Keys are short (messages are capped at ~2 KB); the app
maps them to plain labels.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from strategies.base import TokenContext, in_quiet_hours
from strategies.worst_devs import is_worst_dev

Check = tuple[str, float | str | None, str, bool]


def _num(v: float) -> float | None:
    return None if v != v else round(float(v), 4)  # NaN -> None


def _common_pre(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    return [
        ("migrated", "graduated" if ctx.migrated else "on curve", "still on the bonding curve", not ctx.migrated),
        ("mayhem", "mayhem" if ctx.is_mayhem else "normal", "not a Mayhem coin", not (ctx.is_mayhem and not params.get("allow_mayhem", False))),
    ]


def _p_win(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    floor = float(params.get("min_p_win", 0.0))
    ok = ctx.p_win is None or ctx.p_win >= floor
    return ("p_win", "still learning" if ctx.p_win is None else round(ctx.p_win, 3), f"≥ {floor:.2f}", ok)


def _crowd(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    """Part of the rug filter, shown on its own because it is the reason most coins are skipped."""
    need = float(params.get("min_sellers_pct", 0.0) or 0.0)
    share = (ctx.crowd or {}).get("sellers_pct") if (ctx.crowd or {}).get("born") else None
    return ("crowd", "unknown" if share is None else round(float(share), 1), "not used" if need <= 0 else f"≥ {need:.0f}% of its wallets have sold before",
            not any("crowd" in r for r in ctx.gate.reasons))


def _crew(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    limit = float(params.get("max_crew_pct", 100.0))
    share = (ctx.crowd or {}).get("crew_pct")
    return ("crew", "unknown" if share is None else round(float(share), 1), "not used" if limit >= 100 else f"≤ {limit:.0f}% of its wallets",
            not any("crash crew" in r for r in ctx.gate.reasons))  # also while the bot is still learning them


def _gate_and_ai(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    checks: list[Check] = [_crew(ctx, params), _crowd(ctx, params), ("gate", round(ctx.gate.p_rug, 3), ", ".join(ctx.gate.reasons) or "rug filter passes", ctx.gate.passed)]
    min_ai = float(params.get("min_ai_score", 0.0))
    if min_ai > 0:
        checks.append(("ai", ctx.ai_score, f"≥ {min_ai:g}", ctx.ai_score is not None and ctx.ai_score >= min_ai))
    return checks


FS_SOFT = {"observed", "in30", "bs30", "u60", "ur60", "vel", "in30_max", "u60_max", "observed_max", "vel_max", "p_win", "creator", "ai"}


def _apply_override(checks: list[Check], ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    """One failing soft rule is bent when the coin shows enough strong signs (strategies/overrides.py), exactly as entry() does."""
    from strategies import overrides

    failed = [c for c in checks if c[0] in FS_SOFT and not c[3]]
    if len(failed) != 1 or any(not c[3] for c in checks if c[0] not in FS_SOFT):
        return checks
    ok, signs = overrides.allowed([failed[0][0]], ctx, params)
    if not ok:
        return checks
    return [(c[0], c[1], f"{c[2]} (overridden: {overrides.describe(signs)})", True) if c is failed[0] else c for c in checks]


def final_stretch(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    return _apply_override(_final_stretch_checks(ctx, params), ctx, params)


def _final_stretch_checks(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    s = ctx.snap
    lo, hi = float(params["entry_progress_min"]), float(params["entry_progress_max"])
    ratio = s.unique_buyer_ratio_60
    return [
        *_common_pre(ctx, params),
        ("progress", round(s.progress, 2), f"{lo:.1f}-{hi:.1f}%", lo <= s.progress <= hi),
        ("observed", round(s.observed_s, 1), f"≥ {float(params['min_observed_s']):.0f}s", s.observed_s >= float(params["min_observed_s"])),
        ("dev_sold", round(s.dev_sold_pct, 3), f"≤ {float(params.get('max_dev_sold_pct', 1.0)):g}% of supply",
         s.dev_sold_pct <= float(params.get("max_dev_sold_pct", 1.0))),
        ("in30", round(s.net_inflow_30, 3), f"≥ {float(params['min_net_inflow_30s_sol']):.2f} SOL", s.net_inflow_30 >= float(params["min_net_inflow_30s_sol"])),
        ("bs30", round(s.buy_sell_ratio_30, 3), f"≥ {float(params['min_buy_sell_ratio_30s']):.2f}", s.buy_sell_ratio_30 >= float(params["min_buy_sell_ratio_30s"])),
        ("u60", s.unique_buyers_60, f"≥ {int(params['min_unique_buyers_60s'])}", s.unique_buyers_60 >= int(params["min_unique_buyers_60s"])),
        ("ur60", _num(ratio), f"≥ {float(params['min_unique_buyer_ratio_60s']):.2f}", ratio == ratio and ratio >= float(params["min_unique_buyer_ratio_60s"])),
        ("vel", round(s.velocity_pct_s, 4), f"≥ {float(params['min_velocity_pct_s']):.3f} %/s", s.velocity_pct_s >= float(params["min_velocity_pct_s"])),
        ("in30_max", round(s.net_inflow_30, 3), f"≤ {float(params.get('max_net_inflow_30s_sol', 40.0)):.1f} SOL (no spike chasing)",
         s.net_inflow_30 <= float(params.get("max_net_inflow_30s_sol", 40.0))),
        ("u60_max", s.unique_buyers_60, f"≤ {int(params.get('max_unique_buyers_60s', 250))} (not too crowded)",
         s.unique_buyers_60 <= int(params.get("max_unique_buyers_60s", 250))),
        ("observed_max", round(s.observed_s, 1), f"≤ {float(params.get('max_observed_s', 7200)):.0f}s (not a stale coin)",
         s.observed_s <= float(params.get("max_observed_s", 7200))),
        ("vel_max", round(s.velocity_pct_s, 4), f"≤ {float(params.get('max_velocity_pct_s', 3.0)):.2f} %/s (not parabolic)",
         s.velocity_pct_s <= float(params.get("max_velocity_pct_s", 3.0))),
        _p_win(ctx, params),
        _p_dump(ctx, params),
        _market(ctx, params),
        _quiet(ctx, params),
        _dev_record(ctx, params),
        _age(ctx, params),
        ("creator", int((ctx.audit or {}).get("creator_prior") or 0), "any creator" if params.get("fresh_creator_ok", True) else "an earlier launch on record",
         bool(params.get("fresh_creator_ok", True)) or int((ctx.audit or {}).get("creator_prior") or 0) >= 1),
        *_gate_and_ai(ctx, params),
    ]


def _market(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    floor = float(params.get("min_market_roi", -100.0))
    ok = floor <= -100.0 or ctx.market_roi is None or ctx.market_roi >= floor
    return ("market", "no reading" if ctx.market_roi is None else round(ctx.market_roi, 1), "not used" if floor <= -100.0 else f"≥ {floor:+.0f}% (last 2 h)", ok)


def _age(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    limit = float(params.get("max_age_s", 0) or 0)
    age = ctx.now - ctx.created_ts if ctx.created_ts > 0 else None
    ok = limit <= 0 or age is None or age <= limit
    return ("age", "unknown" if age is None else round(age), "not used" if limit <= 0 else f"≤ {limit:.0f}s since launch", ok)


def _dev_record(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    used = bool(params.get("skip_worst_devs"))
    flagged = is_worst_dev(ctx.creator)
    return ("dev_record", "worst dev" if flagged else "ok", "not on the worst-devs list" if used else "not used", not (used and flagged))


def _quiet(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    hours = int(params.get("quiet_hours", 0) or 0)
    start = int(params.get("quiet_utc_from", 7))
    now_hour = time.gmtime(ctx.now).tm_hour
    rule = "not used" if hours <= 0 else f"no new trades {start:02d}-{(start + hours) % 24:02d} UTC"
    return ("quiet", f"{now_hour:02d}h UTC", rule, not in_quiet_hours(params, ctx.now))


def _p_dump(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    ceiling = float(params.get("max_p_dump", 1.0))
    ok = ceiling >= 1.0 or (ctx.p_dump is not None and ctx.p_dump <= ceiling)
    return ("p_dump", "unknown" if ctx.p_dump is None else round(ctx.p_dump, 3), "not used" if ceiling >= 1.0 else f"≤ {ceiling:.2f}", ok)


def wallet_convergence(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    from strategies.wallet_convergence import qualified_wallets

    wallets = qualified_wallets(ctx, params)
    mcap = ctx.snap.mcap_sol
    lo, hi = float(params["min_mcap_sol"]), float(params["max_mcap_sol"])
    return [
        *_common_pre(ctx, params),
        ("wallets", len(wallets), f"≥ {int(params['min_wallets'])} tracked wallets", len(wallets) >= int(params["min_wallets"])),
        ("mcap", round(mcap, 1), f"{lo:.0f}-{hi:.0f} SOL", lo <= mcap <= hi),
        ("in30", round(ctx.snap.net_inflow_30, 3), f"≥ {float(params.get('wc_min_inflow_30s_sol', 0.5)):.2f} SOL",
         ctx.snap.net_inflow_30 >= float(params.get("wc_min_inflow_30s_sol", 0.5))),
        _hype(ctx, params),
        _p_win(ctx, params),
        *_gate_and_ai(ctx, params),
    ]


def _hype(ctx: TokenContext, params: Mapping[str, Any]) -> Check:
    need = float(params.get("wc_min_hype", 0.0))
    ok = need <= 0 or (ctx.ai_score is not None and ctx.ai_score >= need)
    return ("hype", "no data" if ctx.ai_score is None else round(ctx.ai_score, 2), f"≥ {need:g} of 10", ok)


def not_built(reason: str) -> list[Check]:
    return [("venue", None, reason, False)]


def social_scout(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    from strategies.social_scout import social_facts

    s = ctx.snap
    mentions, voices, age = social_facts(ctx)
    lo, hi = float(params["entry_progress_min"]), float(params["entry_progress_max"])
    min_hype = float(params.get("min_hype", 0.0))
    ceiling = float(params.get("max_p_dump", 1.0))
    return [
        *_common_pre(ctx, params),
        ("mentions", mentions, f"≥ {int(params['min_mentions'])} posts, newer than {int(params['max_mention_age_s'])}s",
         mentions >= int(params["min_mentions"]) and age <= float(params["max_mention_age_s"])),
        ("voices", voices, f"≥ {int(params['min_voices'])} different authors", voices >= int(params["min_voices"])),
        ("source", round(float((ctx.social or {}).get("source_score") or 0.0), 3),
         "not used" if float(params.get("min_source_score", 0.0)) <= 0 else f"≥ {float(params['min_source_score']):.2f} track record",
         float(params.get("min_source_score", 0.0)) <= 0 or float((ctx.social or {}).get("source_score") or 0.0) >= float(params.get("min_source_score", 0.0))),
        ("hype", "no data" if ctx.ai_score is None else round(ctx.ai_score, 2), f"≥ {min_hype:g} of 10",
         min_hype <= 0 or (ctx.ai_score is not None and ctx.ai_score >= min_hype)),
        ("progress", round(s.progress, 2), f"{lo:.1f}-{hi:.1f}%", lo <= s.progress <= hi),
        ("dev_sold", round(s.dev_sold_pct, 3), "≤ 1% of supply", s.dev_sold_pct <= 1.0),
        ("in30", round(s.net_inflow_30, 3), f"≥ {float(params['min_net_inflow_30s_sol']):.2f} SOL", s.net_inflow_30 >= float(params["min_net_inflow_30s_sol"])),
        ("bs30", round(s.buy_sell_ratio_30, 3), f"≥ {float(params['min_buy_sell_ratio_30s']):.2f}", s.buy_sell_ratio_30 >= float(params["min_buy_sell_ratio_30s"])),
        ("u60", s.unique_buyers_60, f"≥ {int(params['min_unique_buyers_60s'])}", s.unique_buyers_60 >= int(params["min_unique_buyers_60s"])),
        ("p_dump", "unknown" if ctx.p_dump is None else round(ctx.p_dump, 3), "not used" if ceiling >= 1.0 else f"≤ {ceiling:.2f}",
         ceiling >= 1.0 or (ctx.p_dump is not None and ctx.p_dump <= ceiling)),
        _crew(ctx, params),
        _crowd(ctx, params),
        ("gate", round(ctx.gate.p_rug, 3), ", ".join(ctx.gate.reasons) or "rug filter passes", ctx.gate.passed),
    ]


def launch_ride(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    from strategies.launch_ride import FULL_PCT, known_to_pay

    seen, rides = ctx.operator, int(params.get("min_operator_rides", 0) or 0)
    age, need, limit = ctx.now - ctx.created_ts if ctx.created_ts > 0 else float("nan"), float(params["min_creator_buy_sol"]), float(params["max_launch_age_s"])
    return [
        ("migrated", "graduated" if ctx.migrated else "on curve", "still on the bonding curve", not ctx.migrated),
        ("mayhem", "mayhem" if ctx.is_mayhem else "normal", "not a Mayhem coin", not ctx.is_mayhem),
        ("progress", round(ctx.snap.progress, 2), f"under {FULL_PCT:.0f}%", ctx.snap.progress < FULL_PCT),
        ("creator_buy", round(ctx.launch_sol, 2), f"≥ {need:.0f} SOL by its creator in the launch", ctx.launch_sol >= need),
        ("operator", f"{seen['rides']} launches, {seen['mean']:+.0f}%" if seen else "never seen",
         "not used" if rides <= 0 else f"{rides}+ earlier launches with this amount, ≥ {float(params['min_operator_mean_pct']):.0f}% on average", known_to_pay(ctx, params)),
        ("launch_age", _num(age), f"≤ {limit:.0f} s old", age <= limit),
    ]


def pilot(ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    from strategies.pilot import FULL_PCT, edge

    said, need = edge(ctx), float(params["extra_edge"])
    return [
        ("migrated", "graduated" if ctx.migrated else "on curve", "still on the bonding curve", not ctx.migrated),
        ("mayhem", "mayhem" if ctx.is_mayhem else "normal", "not a Mayhem coin", not ctx.is_mayhem),
        ("progress", round(ctx.snap.progress, 2), f"under {FULL_PCT:.0f}%", 0.0 < ctx.snap.progress < FULL_PCT),
        ("edge", "no opinion" if said is None else round(said, 2), f"the AI says it's worth it (over {need:g})", said is not None and said > need),
    ]


EXPLAINERS = {"final_stretch": final_stretch, "wallet_convergence": wallet_convergence, "social_scout": social_scout, "launch_ride": launch_ride, "pilot": pilot}


def explain_entry(strategy: str, ctx: TokenContext, params: Mapping[str, Any]) -> list[Check]:
    fn = EXPLAINERS.get(strategy)
    if fn is None:
        return not_built("PumpSwap trading not built yet" if strategy == "second_leg" else "Alpaca service not built yet")
    return fn(ctx, params)


def summarize(checks: list[Check]) -> tuple[int, int, Check | None]:
    """(passed, total, first failing check)."""
    failed = next((c for c in checks if not c[3]), None)
    return sum(1 for c in checks if c[3]), len(checks), failed
