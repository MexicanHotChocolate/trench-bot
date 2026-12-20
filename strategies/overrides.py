"""Overrides: not every good memecoin ticks every box.

A sniper's entry rules are split in two:
* Hard rules never bend: the curve window, the rug filter, the creator already selling, the learned dump-risk limit,
  graduated or mayhem coins, and the learned limits on spikes, crowds, stale coins and parabolic curves (that is where
  the losses came from: in the replay, coins with heavy 30 s buying dumped twice as often, and crowds of 30+ buyers
  in a minute averaged -9%).
* "At least" rules (time watched, net buying, buy/sell ratio, buyer counts and share, curve speed, win odds, creator
  history, hype) may be bent one at a time, when the coin *nearly* passes that rule (``near``: never into net selling,
  more sells than buys or a falling curve), shows enough strong signs at once *and* the dump-risk model calls it very
  safe (an override never happens while that model is still learning).

Strong signs are the ones that held up on ~1,000 recorded coins, or come from proven track records: tracked smart
wallets buying, a caller with a good record posting it, a creator with a track record (an earlier graduate or 3+
earlier launches: inside 75-92% of the curve those coins won 64-66% of the time with no dumps), clean holders.
Not signs: heavy buying (a dump warning) and the hype score (measured before graduation it does not predict
graduation, AUC 0.55-0.60 on 3,168 coins; it only looked predictive when read after the coin had graduated).

It is instant (plain checks, no vote). An override buys at ``override_size_factor`` of the usual size and logs which
rule it bent and why. ``override_min_signs`` = 0 turns overrides off; training tests other values on the replay.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from strategies.base import TokenContext

BENDABLE = frozenset({"observed", "in30", "bs30", "u60", "ur60", "vel", "p_win", "creator", "ai"})
MAX_P_DUMP = 0.02  # an override needs the dump-risk model to call the coin very safe (1-2% of such coins dumped)

SIGN_LABELS = {
    "smart_wallets": "smart wallets buying", "proven_poster": "posted by a caller with a good record",
    "proven_creator": "creator with a track record", "clean_holders": "clean holders",
}


def _known(x: Any) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def strong_signs(ctx: TokenContext, params: Mapping[str, Any]) -> list[str]:
    """Independent reasons to believe in this coin right now."""
    a = ctx.audit or {}
    social = ctx.social or {}
    signs = []
    if len({w for w, ts in ctx.tracked_buys if ctx.now - ts <= 180}) >= 2:
        signs.append("smart_wallets")
    score = social.get("source_score")
    if score is not None and float(score) >= 0.35 and ctx.now - float(social.get("ts", 0.0) or 0.0) <= 1800:
        signs.append("proven_poster")
    if int(a.get("creator_grads") or 0) >= 1 or int(a.get("creator_prior") or 0) >= 3:
        signs.append("proven_creator")
    bundler, dev, top10 = a.get("bundler_pct"), a.get("dev_pct"), a.get("top10_pct")
    if all(_known(x) for x in (bundler, dev, top10)) and float(bundler) <= 12 and float(dev) <= 4 and float(top10) <= 30:
        signs.append("clean_holders")
    return signs


def near(rule: str, v: Any, t: Any) -> Any:
    """Is value ``v`` a near miss of the rule's threshold ``t``? Works on floats and on numpy arrays (the replay) alike."""
    if rule == "observed":
        return v >= 0.5 * t
    if rule == "in30":
        return (v > 0) & (v >= 0.5 * t)  # never buy into net selling
    if rule == "bs30":
        return (v >= 1.0) & (v >= 0.75 * t)  # never more sells than buys
    if rule == "u60":
        return v >= 0.6 * t
    if rule == "ur60":
        return (v == v) & (v >= t - 0.1)  # NaN (unknown) is not near
    if rule == "vel":
        return (v >= 0) & (v >= t - 0.02)  # never a falling curve
    if rule in ("p_win", "ai"):
        return v >= t - (0.05 if rule == "p_win" else 1.0)
    return True  # creator history: nothing in between


def _value_and_threshold(rule: str, ctx: TokenContext, params: Mapping[str, Any]) -> tuple[Any, float] | None:
    s = ctx.snap
    table = {
        "observed": (s.observed_s, "min_observed_s"), "in30": (s.net_inflow_30, "min_net_inflow_30s_sol"),
        "bs30": (s.buy_sell_ratio_30, "min_buy_sell_ratio_30s"), "u60": (s.unique_buyers_60, "min_unique_buyers_60s"),
        "ur60": (s.unique_buyer_ratio_60, "min_unique_buyer_ratio_60s"), "vel": (s.velocity_pct_s, "min_velocity_pct_s"),
        "p_win": (ctx.p_win, "min_p_win"), "ai": (ctx.ai_score, "min_ai_score"),
    }
    if rule not in table:
        return None
    value, key = table[rule]
    return value, float(params.get(key, 0.0) or 0.0)


def allowed(failed_soft: list[str], ctx: TokenContext, params: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """(override?, the strong signs) for a coin that nearly passes the one bendable rule it fails."""
    need = int(params.get("override_min_signs", 0) or 0)
    if need <= 0 or len(failed_soft) != 1 or failed_soft[0] not in BENDABLE:
        return False, []
    if ctx.p_dump is None or ctx.p_dump > MAX_P_DUMP:
        return False, []
    vt = _value_and_threshold(failed_soft[0], ctx, params)
    if vt is not None and (vt[0] is None or not bool(near(failed_soft[0], float(vt[0]), vt[1]))):
        return False, []
    signs = strong_signs(ctx, params)
    return len(signs) >= need, signs


def describe(signs: list[str]) -> str:
    return ", ".join(SIGN_LABELS.get(s, s) for s in signs)
