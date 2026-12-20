"""Strategy 2 - multi-wallet, non-bundled convergence.

Copying one public wallet is a losing game (insider hand-offs and wash loops dominate PnL
leaderboards). This strategy only acts when several *independent*, *quality* tracked wallets buy
the same coin within a short window:

* quality: harvester-measured follower win rate and median hold time above the genome's floor,
  not blacklisted (bait wallets with very short holds are blacklisted by the harvester);
* independence: wallets funded by the same parent count once, and wallets funded by the coin's
  creator (or the creator's funder) are ignored;
* market cap inside the genome's band, anti-rug gate passed.

Exits: shared rules, then a mirror exit when ``mirror_exit_wallets`` of the triggering wallets
sell, and a two-step take-profit ladder; the remainder rides the trailing stop.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from strategies.base import EntryDecision, ExitDecision, PositionView, TokenContext, common_exit, pnl_pct


def qualified_wallets(ctx: TokenContext, params: Mapping[str, Any]) -> tuple[str, ...]:
    window = float(params["window_s"])
    creator_funder = str((ctx.audit or {}).get("creator_funder", ""))
    seen_clusters: set[str] = set()
    chosen: list[str] = []
    for wallet, ts in sorted(ctx.tracked_buys, key=lambda item: item[1]):
        if ctx.now - ts > window or wallet in chosen:
            continue
        stats = ctx.wallet_stats.get(wallet)
        if not stats or stats.get("blacklisted"):
            continue
        if float(stats.get("win_rate", 0.0)) < float(params["min_wallet_win_rate"]):
            continue
        if float(stats.get("median_hold_s", 0.0)) < float(params["min_wallet_median_hold_s"]):
            continue
        funder = str(stats.get("funder", "")) or wallet
        if funder in (ctx.creator, creator_funder) and funder:
            continue  # funded by the deployer's cluster: an insider, not smart money
        if funder in seen_clusters:
            continue
        seen_clusters.add(funder)
        chosen.append(wallet)
    return tuple(chosen)


class WalletConvergence:
    name = "wallet_convergence"

    def entry(self, ctx: TokenContext, params: Mapping[str, Any]) -> EntryDecision | None:
        if ctx.migrated or (ctx.is_mayhem and not params.get("allow_mayhem", False)):
            return None
        wallets = qualified_wallets(ctx, params)
        if len(wallets) < int(params["min_wallets"]):
            return None
        mcap = ctx.snap.mcap_sol
        if not float(params["min_mcap_sol"]) <= mcap <= float(params["max_mcap_sol"]):
            return None
        if ctx.snap.net_inflow_30 < float(params.get("wc_min_inflow_30s_sol", 0.5)):
            return None
        min_hype = float(params.get("wc_min_hype", 0.0))
        if min_hype > 0 and (ctx.ai_score is None or ctx.ai_score < min_hype):
            return None
        if ctx.p_win is not None and ctx.p_win < float(params.get("min_p_win", 0.0)):
            return None
        if not ctx.gate.passed:
            return None
        min_ai = float(params.get("min_ai_score", 0.0))
        if min_ai > 0 and (ctx.ai_score is None or ctx.ai_score < min_ai):
            return None
        return EntryDecision(
            reason=f"wc wallets={len(wallets)} mcap={mcap:.0f}SOL",
            score=float(len(wallets)) * (1.0 - ctx.gate.p_rug),
            size_pct=float(params["position_size_pct"]),
            slippage_bps=int(params["slippage_bps"]),
            trigger_wallets=wallets,
        )

    def exit(self, pos: PositionView, ctx: TokenContext, params: Mapping[str, Any]) -> ExitDecision | None:
        common = common_exit(pos, ctx, params)
        if common is not None:
            return common
        if pos.trigger_wallets:
            sellers = {w for w, ts in ctx.tracked_sells if ts >= pos.opened_ts and w in pos.trigger_wallets}
            if len(sellers) >= int(params["mirror_exit_wallets"]):
                return ExitDecision(1.0, "smart_money_exit")
        gain = pnl_pct(pos)
        if pos.partial_done == 0 and gain >= float(params["tp1_pct"]):
            return ExitDecision(float(params["tp1_fraction"]), "tp1")
        if pos.partial_done == 1 and gain >= float(params["tp2_pct"]):
            remaining_share = max(1e-9, 1.0 - float(params["tp1_fraction"]))
            return ExitDecision(min(1.0, float(params["tp2_fraction"]) / remaining_share), "tp2")
        return None
