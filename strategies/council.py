"""Specialists: their read on every coin a sniper takes. Never a vote: a trench bot acts on hard rules, instantly.

The engine does not consult these reads. Each is recorded with the signal and judged later against what the coin did;
reads that prove right are what training turns into hard rules (as the dump-risk limit already is). The councilor code
below is kept only to score "what if" questions offline.

The team has jobs, with several bots per job so they can be compared while training:

* Snipers find entries. They are the trading bots (Final Stretch, early birds, wallet copiers, social scouts).
* Detectives ask "is this a trap?"
    detective_bundle    launch bundles, creator holding and top-10 holders from the on-chain audit
    detective_dump      the learned dump risk (trainer/dump_model.py)
    detective_forensics wash trading, timer bots, one-whale buying, the creator already selling, big recent sells
* Researchers ask "does anyone real care about it?"
    researcher_social   posts on Telegram / DEX Screener and the posters' track records (a post is a lead, never proof)
    researcher_hype     the hype score (market buzz, mentions and the AI's organic-vs-shill read)
    researcher_wallets  tracked smart wallets buying, or selling, in the last minutes
* Mathematicians ask "do the numbers pay?"
    math_curve          the expected result for this curve level from replaying every recorded coin
    math_momentum       real net buying, curve speed and distinct buyers right now
    math_odds           the learned win odds (entry model)
* Councilor rules (offline "what if" scoring only; since 2026-11-19 no bot has a councilor and nothing gates a trade):
    majority            approves unless vetoes outnumber approvals
    record              weighs each specialist by how often its reads were right on past coins
    cautious            any detective veto blocks; otherwise the majority

A read is +1 (likes it), -1 (warns) or 0 (no opinion). Every read is recorded with the coin (table ``council_votes``)
and labelled later by replaying what the coin did, so each specialist earns a track record (Team view, memory/Council.md).
The genome parameter ``councilor`` stays at 0 (kv ``council_off_v1``).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from config import DATA_DIR
from strategies.base import TokenContext

COUNCIL_DIR = DATA_DIR / "council"
SCORES_PATH = COUNCIL_DIR / "scores.json"
INSIGHTS_PATH = DATA_DIR / "training" / "insights.json"

JOBS: dict[str, dict[str, Any]] = {
    "detective": {"title": "Detectives", "question": "Is this a trap?", "agents": ("detective_bundle", "detective_dump", "detective_forensics")},
    "researcher": {"title": "Researchers", "question": "Does anyone real care about it?", "agents": ("researcher_social", "researcher_hype", "researcher_wallets")},
    "mathematician": {"title": "Mathematicians", "question": "Do the numbers pay?", "agents": ("math_curve", "math_momentum", "math_odds")},
}
AGENT_INFO: dict[str, str] = {
    "detective_bundle": "launch bundles, creator holding and top-10 holders from the on-chain audit",
    "detective_dump": "the learned dump risk",
    "detective_forensics": "wash trading, timer bots, one-whale buying, creator selling, big recent sells",
    "researcher_social": "posts on Telegram / DEX Screener and the posters' track records",
    "researcher_hype": "the hype score: market buzz, mentions and the AI's read",
    "researcher_wallets": "tracked smart wallets buying or selling in the last minutes",
    "math_curve": "expected result for this curve level from the replay of every recorded coin",
    "math_momentum": "real net buying, curve speed and distinct buyers right now",
    "math_odds": "the learned win odds",
}
COUNCILORS: dict[int, str] = {0: "none", 1: "majority", 2: "record", 3: "cautious"}
COUNCILOR_INFO: dict[str, str] = {
    "majority": "approves unless vetoes outnumber approvals",
    "record": "weighs each specialist by how often its votes were right",
    "cautious": "any detective veto blocks; otherwise the majority",
    "none": "no council: the control group",
}


def _known(x: Any) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


# --------------------------------------------------------------------------- the specialists


def detective_bundle(ctx: TokenContext) -> tuple[int, str]:
    a = ctx.audit or {}
    bundler, dev, top10 = a.get("bundler_pct"), a.get("dev_pct"), a.get("top10_pct")
    if not any(_known(x) for x in (bundler, dev, top10)):
        return 0, "no audit yet"
    if _known(bundler) and float(bundler) > 25:
        return -1, f"{float(bundler):.0f}% bundled at launch"
    if _known(dev) and float(dev) > 8:
        return -1, f"creator holds {float(dev):.0f}%"
    if _known(top10) and float(top10) > 45:
        return -1, f"top 10 hold {float(top10):.0f}%"
    if all(_known(x) for x in (bundler, dev, top10)) and float(bundler) <= 12 and float(dev) <= 4 and float(top10) <= 30:
        return 1, "clean holders"
    return 0, "holders look ordinary"


def detective_dump(ctx: TokenContext) -> tuple[int, str]:
    if ctx.p_dump is None:
        return 0, "dump model still learning"
    if ctx.p_dump >= 0.12:
        return -1, f"dump risk {ctx.p_dump:.0%}"
    if ctx.p_dump <= 0.04:
        return 1, f"dump risk only {ctx.p_dump:.0%}"
    return 0, f"dump risk {ctx.p_dump:.0%}"


def detective_forensics(ctx: TokenContext) -> tuple[int, str]:
    s = ctx.snap
    if s.dev_sold_pct > 0.5:
        return -1, "creator is selling"
    if s.max_sell_pct_60 >= 2.0:
        return -1, f"one sell of {s.max_sell_pct_60:.1f}% just now"
    if _known(s.signer_ratio_60) and s.signer_ratio_60 < 0.4:
        return -1, "few wallets trading in circles"
    if _known(s.inter_arrival_cv_60) and s.inter_arrival_cv_60 < 0.2:
        return -1, "buys on a timer (bots)"
    if _known(s.trade_gini_60) and s.trade_gini_60 > 0.88:
        return -1, "one whale doing the buying"
    if _known(s.signer_ratio_60) and s.signer_ratio_60 >= 0.6 and s.unique_buyers_60 >= 10:
        return 1, "organic-looking trading"
    return 0, "nothing suspicious"


def researcher_social(ctx: TokenContext) -> tuple[int, str]:
    social = ctx.social or {}
    mentions = int(social.get("mentions", 0) or 0)
    if not mentions or ctx.now - float(social.get("ts", 0.0) or 0.0) > 1800:
        return 0, "nobody is posting it"
    score = social.get("source_score")
    if score is not None and float(score) < 0.12:
        return -1, f"posted by {social.get('best_source') or 'a source'} with a poor track record"
    if score is not None and float(score) >= 0.35:
        return 1, f"posted by {social.get('best_source') or 'a source'} ({float(score):.0%} track record)"
    if mentions >= 3 and int(social.get("voices", 0) or 0) >= 2:
        return 1, f"{mentions} posts from {social.get('voices')} people"
    return 0, f"{mentions} post(s), no track record yet"


def researcher_hype(ctx: TokenContext) -> tuple[int, str]:
    if ctx.ai_score is None:
        return 0, "no hype read yet"
    if ctx.ai_score >= 4.0:
        return 1, f"hype {ctx.ai_score:.1f}/10"
    if ctx.ai_score < 0.5 and ctx.snap.progress >= 85:
        return -1, "no buzz at all this late"
    return 0, f"hype {ctx.ai_score:.1f}/10"


def researcher_wallets(ctx: TokenContext) -> tuple[int, str]:
    recent_buys = {w for w, ts in ctx.tracked_buys if ctx.now - ts <= 180}
    recent_sells = {w for w, ts in ctx.tracked_sells if ctx.now - ts <= 180}
    if len(recent_sells) >= 2 and len(recent_sells) > len(recent_buys):
        return -1, f"{len(recent_sells)} smart wallets selling"
    if len(recent_buys) >= 2:
        return 1, f"{len(recent_buys)} smart wallets buying"
    return 0, "no smart-wallet activity"


def math_curve(ctx: TokenContext) -> tuple[int, str]:
    levels = _insight_levels()
    if not levels:
        return 0, "replay table not ready"
    p = ctx.snap.progress
    row = max((r for r in levels if r["level"] <= p), key=lambda r: r["level"], default=None)
    if row is None:
        return 0, "earlier than any replayed level"
    clean = row.get("mean_without_dumps_pct")
    if clean is not None and clean < -2.0:
        return -1, f"from {row['level']}% the replay loses {clean:+.0f}% even without dumps"
    if row["mean_pct"] > 0:
        return 1, f"from {row['level']}% the replay averages {row['mean_pct']:+.0f}%"
    if clean is not None and clean > 3.0:
        return 0, f"pays {clean:+.0f}% only if it is not a dump"
    return 0, f"from {row['level']}% about break-even"


def math_momentum(ctx: TokenContext) -> tuple[int, str]:
    """Flow, read the way the trenching research and our coins agree (memory/Notes/Trenching research 2026-11-19.md):
    a one-sided spike is a dump warning, a steady coin that holds up under some selling is fine, a falling curve is not."""
    s = ctx.snap
    if s.velocity_pct_s < -0.02 or s.net_inflow_30 < -1.0:
        return -1, f"curve falling ({s.net_inflow_30:+.1f} SOL in 30 s)"
    if s.buy_sell_ratio_30 >= 4.0 and s.net_inflow_30 >= 10.0:
        return -1, f"one-sided spike ({s.net_inflow_30:+.1f} SOL, {s.buy_sell_ratio_30:.1f} buys per sell): dump warning"
    if s.observed_s >= 300 and s.velocity_pct_s > 0 and 0.8 <= s.buy_sell_ratio_30 <= 2.2:
        return 1, f"steady climb after {s.observed_s / 60:.0f} min, {s.buy_sell_ratio_30:.1f} buys per sell"
    return 0, "flow unclear"


def math_odds(ctx: TokenContext) -> tuple[int, str]:
    if ctx.p_win is None:
        return 0, "win odds still learning"
    if ctx.p_win >= 0.62:
        return 1, f"win odds {ctx.p_win:.0%}"
    if ctx.p_win < 0.45:
        return -1, f"win odds {ctx.p_win:.0%}"
    return 0, f"win odds {ctx.p_win:.0%}"


AGENTS = {
    "detective_bundle": detective_bundle, "detective_dump": detective_dump, "detective_forensics": detective_forensics,
    "researcher_social": researcher_social, "researcher_hype": researcher_hype, "researcher_wallets": researcher_wallets,
    "math_curve": math_curve, "math_momentum": math_momentum, "math_odds": math_odds,
}


def vote_all(ctx: TokenContext) -> dict[str, list[Any]]:
    """Every specialist's vote on this coin right now: {agent: [vote, reason]} (reasons kept short for the bus)."""
    out = {}
    for name, fn in AGENTS.items():
        try:
            vote, reason = fn(ctx)
        except Exception:  # a broken specialist abstains; it never blocks the pipeline
            vote, reason = 0, "error"
        out[name] = [int(vote), str(reason)[:48]]
    return out


# --------------------------------------------------------------------------- the councilors


def decide(councilor: int | str, votes: Mapping[str, Any] | None, scores: Mapping[str, Any] | None = None) -> tuple[bool, str]:
    """(approve, why) for one councilor. No votes, or no councilor, approves: the council can only stop trades."""
    name = COUNCILORS.get(int(councilor), "none") if not isinstance(councilor, str) else councilor
    if name == "none" or not votes:
        return True, ""
    vs = {a: int(v[0]) for a, v in votes.items() if isinstance(v, (list, tuple)) and v}
    vetoes = [a for a, v in vs.items() if v < 0]
    approvals = [a for a, v in vs.items() if v > 0]
    if name == "cautious":
        detective_vetoes = [a for a in vetoes if a.startswith("detective")]
        if detective_vetoes:
            return False, f"detective veto: {_reason(votes, detective_vetoes[0])}"
        name = "majority"
    if name == "majority":
        if len(vetoes) > len(approvals):
            return False, f"{len(vetoes)} vetoes vs {len(approvals)} approvals (e.g. {_reason(votes, vetoes[0])})"
        return True, f"{len(approvals)} approve, {len(vetoes)} veto"
    # track record: each specialist counts by how much better than a coin flip its labelled votes were
    weights = {a: agent_weight(a, scores) for a in vs}
    total = sum(weights[a] * vs[a] for a in vs)
    if total < 0:
        worst = min(vetoes, key=lambda a: -weights[a]) if vetoes else ""
        return False, f"weighted vote {total:+.2f} (strongest veto: {_reason(votes, worst)})"
    return True, f"weighted vote {total:+.2f}"


def agent_weight(agent: str, scores: Mapping[str, Any] | None) -> float:
    """0.5 until a specialist has 20 labelled votes; then twice its edge over a coin flip (0 for coin-flip or worse)."""
    entry = (scores or {}).get(agent) or {}
    if int(entry.get("labelled", 0) or 0) < 20:
        return 0.5
    return max(0.0, min(1.0, 2.0 * (float(entry.get("accuracy", 0.5)) - 0.5)))


def _reason(votes: Mapping[str, Any], agent: str) -> str:
    v = votes.get(agent) or [0, ""]
    return f"{agent.replace('_', ' ')}: {v[1]}" if len(v) > 1 else agent


def default_councilor(bot_id: str) -> int:
    """Bots 1, 5, 9, ... majority; 2, 6, ... track record; 3, 7, ... cautious; 4, 8, ... no council (the control group)."""
    try:
        n = int(bot_id.split("_")[1][:2])
    except (IndexError, ValueError):
        return 0
    return (1, 2, 3, 0)[(n - 1) % 4]


# --------------------------------------------------------------------------- shared files (cached by modification time)

_CACHE: dict[str, tuple[float, Any]] = {}


def _cached_json(path: Path) -> Any:
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    hit = _CACHE.get(str(path))
    if hit is None or hit[0] != stamp:
        try:
            hit = (stamp, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            hit = (stamp, None)
        _CACHE[str(path)] = hit
    return hit[1]


def _insight_levels() -> list[dict[str, Any]]:
    data = _cached_json(INSIGHTS_PATH) or {}
    return list(data.get("by_level") or [])


def load_scores() -> dict[str, Any]:
    return dict(_cached_json(SCORES_PATH) or {})


def now() -> float:
    return time.time()
