"""External smart-wallet lists: seed the tracked-wallet table with traders who are already proven elsewhere.

CabalSpy (free test key, 1,000 requests a month) ranks the KOL and smart-money wallets it tracks with
30-day realized PnL, win rate and average hold time. One leaderboard call per type returns the whole
ranking, so a daily refresh costs about 60 requests a month.

These wallets are a *prior*, not a verdict: the bot's own harvester keeps scoring every wallet it sees
trade (follower win rate, early dumps) and blacklists bait wallets whatever their external record says.
Wallet Convergence additionally needs the chart, holders, hype and learned odds to agree, so copying
stays rare.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
from solders.pubkey import Pubkey

logger = logging.getLogger("trench.wallet_sources")

CABALSPY_URL = "https://api.cabalspy.xyz/v1/wallets/leaderboard"


@dataclass(frozen=True, slots=True)
class ExternalWallet:
    wallet: str
    name: str
    wallet_type: str
    twitter: str
    pnl_sol: float
    win_rate: float  # 0..1
    closed: int
    avg_hold_s: float
    source: str = "cabalspy"


def parse_cabalspy(rows: list[dict]) -> list[ExternalWallet]:
    out: list[ExternalWallet] = []
    for w in rows:
        try:
            address = str(w["wallet"])
            Pubkey.from_string(address)
        except (KeyError, ValueError):
            continue
        stats = w.get("period_stats") or {}
        dist = w.get("period_win_rate_distribution") or {}
        profile = w.get("profile") or {}
        out.append(ExternalWallet(
            wallet=address, name=str(profile.get("name") or "")[:40], wallet_type=str(profile.get("wallet_type") or ""),
            twitter=str(profile.get("twitter") or "")[:120], pnl_sol=float(stats.get("realized_pnl") or 0.0),
            win_rate=float(dist.get("win_rate_percentage") or 0.0) / 100.0, closed=int(dist.get("closed_count") or 0),
            avg_hold_s=float(stats.get("avg_hold_time_minutes") or 0.0) * 60.0,
        ))
    return out


async def fetch_cabalspy(api_key: str, *, period: str = "30d", types: tuple[str, ...] = ("smart", "kol")) -> list[ExternalWallet]:
    wallets: list[ExternalWallet] = []
    async with httpx.AsyncClient(timeout=30.0, headers={"Authorization": f"Bearer {api_key}"}) as client:
        for kind in types:
            response = await client.get(CABALSPY_URL, params={"blockchain": "solana", "type": kind, "period": period})
            response.raise_for_status()
            body = response.json()
            if not body.get("success", True):
                raise RuntimeError(str(body.get("error"))[:200])
            wallets += parse_cabalspy((body.get("data") or {}).get("leaderboard") or [])
    return wallets


def worth_tracking(w: ExternalWallet) -> bool:
    """Profitable over the period, enough closed trades to mean something, and not a sub-minute flipper."""
    return w.pnl_sol > 0 and w.closed >= 20 and w.win_rate >= 0.30 and w.avg_hold_s >= 60
