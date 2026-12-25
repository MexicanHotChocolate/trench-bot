"""The brain process: a hype score (0-10) for every coin near a trade, built only from free sources.

Sources, each optional except the first:
1. Market buzz from DEX Screener snapshots the market process already collects: buys in 5 minutes, buy
   pressure, momentum, whether the coin has X / Telegram / website links, paid boosts.
2. Social mentions: posts that contain the coin's address, collected from the social
   feeds (DEX Screener promotions and the optional Telegram channel listener).
3. The local AI (Ollama) reads those posts and rates organic hype against shilling.
4. RugCheck's free summary: a "danger" flag costs the coin two points.

The score goes out as AI_RESULT on the ``ai`` ring. Math workers attach it to the coin (``ai_score``),
Wallet Convergence requires it (``wc_min_hype``), every strategy can require it (``min_ai_score``, tuned
by evolution), the trainer stores it in ``ai_calls`` and the entry model learns from it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from brain.llm import AIRouter
from brain.social import MentionStore
from brain.social import source_key
from trainer.social_leads import SCORES_PATH, is_spam, read_scores
from brain.telegram_feed import TelegramFeed, configured
from background import Jobs
from config import Settings
from ipc.bus import Bus, Cursor, MsgKind, publish
from ipc.status_file import write_status

logger = logging.getLogger("trench.brain")
ROLE = "brain"
SCORED_TIERS = ("FOCUS", "HOT", "WARM")
COIN_MEMORY_S = 2 * 3600.0  # coins that never got anywhere are forgotten after this long
RUGCHECK_URL = "https://api.rugcheck.xyz/v1/tokens/{mint}/report/summary"


@dataclass(slots=True)
class CoinView:
    mint: str
    symbol: str = ""
    name: str = ""
    tier: str = ""
    added: float = field(default_factory=time.time)
    dex: dict[str, Any] = field(default_factory=dict)
    last_scored: float = 0.0
    last_score: float | None = None
    last_published: float = 0.0
    llm: dict[str, Any] | None = None
    llm_ts: float = 0.0
    llm_mentions: int = 0
    rug: dict[str, Any] | None = None
    rug_ts: float = 0.0


def market_score(dex: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """0-10 from free DEX Screener fields; each part is capped so no single number dominates."""
    b5, s5 = float(dex.get("b5") or 0), float(dex.get("s5") or 0)
    socials = {str(s[0]).lower() for s in dex.get("socials") or [] if s}
    parts = {
        "activity": min(3.5, 3.5 * math.log1p(b5) / math.log1p(60)),
        "pressure": max(0.0, min(2.0, ((b5 / (b5 + s5)) - 0.5) * 4.0)) if b5 + s5 >= 5 else 0.0,
        "momentum": max(0.0, min(1.5, float(dex.get("c5") or 0) / 20.0)),
        "socials": min(2.0, (1.0 if "twitter" in socials or "x" in socials else 0.0) + (0.5 if "telegram" in socials else 0.0) + (0.5 if dex.get("web") else 0.0)),
        "boosted": 1.0 if int(dex.get("boosts") or 0) > 0 else 0.0,
    }
    return round(sum(parts.values()), 2), {k: round(v, 2) for k, v in parts.items()}


def social_score(stats: dict[str, Any]) -> float:
    if not stats["mentions"]:
        return 0.0
    voices = max(stats["authors"], stats["sources"])
    return round(min(10.0, 2.2 * math.log2(1 + stats["mentions"]) + 1.5 * math.log2(1 + voices)), 2)


def combine(market: float, social: float | None, llm: dict[str, Any] | None, rug_danger: bool) -> float:
    if social is None:
        score = market
    else:
        organic = (llm["organic"] - 0.5 * llm["shill_risk"]) if llm else social
        score = 0.4 * market + 0.35 * social + 0.25 * max(0.0, organic)
    if rug_danger:
        score -= 2.0
    return round(max(0.0, min(10.0, score)), 2)


class BrainService:
    def __init__(self, settings: Settings, bus: Bus) -> None:
        self.jobs = Jobs(logger)
        self.settings = settings
        self.bus = bus
        self._events = Cursor(bus.events)
        self.coins: dict[str, CoinView] = {}
        self.store = MentionStore()
        self.llm = AIRouter.from_settings(settings)
        if not self.llm.providers:
            self.llm = None
        self.telegram = TelegramFeed(settings, self.store) if configured(settings) else None
        self._http = httpx.AsyncClient(timeout=8.0)
        self._llm_inflight: set[str] = set()  # coins being read right now; up to 4 reads run in parallel
        self._leads: dict[str, float] = {}  # mint -> when it was last sent to the market as a social lead
        self.stats: dict[str, int] = {"scored": 0, "published": 0, "rugcheck_calls": 0, "llm_reads": 0}

    async def run(self) -> None:
        self.bus.counters.claim(ROLE)
        if self.llm is not None and not await self.llm.check():
            logger.warning("No AI provider is reachable (%s); hype runs on market and mention counts only", self.llm.status())
        jobs = [self._event_loop(), self._score_loop(), self._status_loop()]
        from brain import dex_promotions

        jobs.append(dex_promotions.run(self._http))  # paid DexScreener promotions as leads
        if self.telegram is not None:
            jobs.append(self.telegram.run())
        try:
            await asyncio.gather(*jobs)
        finally:
            await self._http.aclose()
            if self.llm is not None:
                await self.llm.aclose()

    async def _event_loop(self) -> None:
        while True:
            for kind, _ts, body in self._events.poll(2048):
                mint = body.get("mint")
                if not mint:
                    continue
                if kind in (MsgKind.TIER, MsgKind.NEW_TOKEN):
                    coin = self.coins.setdefault(mint, CoinView(mint))
                    coin.symbol = str(body.get("symbol") or coin.symbol)
                    coin.name = str(body.get("name") or coin.name)
                    coin.tier = str(body.get("tier") or coin.tier)
                    if coin.tier == "DEAD":
                        del self.coins[mint]
                elif kind == MsgKind.DEX_SNAPSHOT and mint in self.coins:
                    self.coins[mint].dex = body
                elif kind == MsgKind.MIGRATION and mint in self.coins:
                    self.coins[mint].tier = "MIGRATED"
            if self.store.poll():
                self._send_leads()
            self.bus.counters.heartbeat(ROLE)
            await asyncio.sleep(0.5)

    def _send_leads(self, *, max_active: int = 40, renew_s: float = 600.0) -> None:
        """A coin mentioned on Telegram or DEX Screener is a lead, not a buy: the market watches it closely for 15 minutes
        (free public stream) so every bot can judge it on its chart, holders and hype."""
        now = time.time()
        self._leads = {m: t for m, t in self._leads.items() if now - t < 1800}
        scores = self._source_scores()
        fresh = []
        for mint, bucket in self.store.by_mint.items():
            last = bucket[-1].ts if bucket else 0.0
            if now - last > 300 or now - self._leads.get(mint, 0.0) < renew_s:
                continue
            if not mint.endswith("pump") and mint not in self.coins:
                continue  # not a pump.fun coin the bots could trade (other chains' addresses, wallets, older tokens)
            keys = {source_key(m.source, m.author, m.text) for m in bucket}
            if keys and all(is_spam(scores.get(k)) for k in keys):
                continue  # only proven spam sources talk about it
            best = max((float((scores.get(k) or {}).get("score", 0.25)) for k in keys), default=0.25)
            fresh.append((best, last, mint))
        active = sum(1 for t in self._leads.values() if now - t < 900)
        for _best, _last, mint in sorted(fresh, reverse=True)[: max(0, max_active - active)]:  # best sources first
            self._leads[mint] = now
            publish(self.bus.commands["brain"], MsgKind.WATCH, {"mint": mint, "reason": "social", "tier": "HOT", "for_s": 900})
            self.stats["leads"] = self.stats.get("leads", 0) + 1
            coin = self.coins.get(mint)
            logger.info("Social lead %s: mentioned %d times on %s -> watched closely for 15 min", (coin.symbol if coin else "") or mint[:6],
                        len(self.store.by_mint.get(mint, ())), ", ".join(sorted({m.source for m in self.store.by_mint.get(mint, ())}))[:60])

    async def _rugcheck(self, coin: CoinView) -> None:
        if time.time() - coin.rug_ts < 1800:
            return
        coin.rug_ts = time.time()
        try:
            r = await self._http.get(RUGCHECK_URL.format(mint=coin.mint))
            self.stats["rugcheck_calls"] += 1
            if r.status_code == 200:
                data = r.json()
                risks = [{"name": str(x.get("name", ""))[:60], "level": str(x.get("level", ""))} for x in data.get("risks") or []][:6]
                coin.rug = {"score": data.get("score_normalised"), "danger": any(x["level"] == "danger" for x in risks), "risks": risks}
        except (httpx.HTTPError, ValueError):
            pass

    async def _llm_read(self, coin: CoinView, texts: list[str], mentions: int) -> None:
        self._llm_inflight.add(coin.mint)
        try:
            result = await self.llm.rate_hype(coin.symbol, coin.name, texts) if self.llm else None
            if result is not None:
                coin.llm, coin.llm_ts, coin.llm_mentions = result, time.time(), mentions
                self.stats["llm_reads"] += 1
                logger.info("AI %s read %d posts on %s in %d ms: organic %.0f/10, shill %.0f/10, \"%s\"", result.get("by", "?"), len(texts),
                            coin.symbol or coin.mint[:6], self.llm.last_latency_ms if self.llm else 0, result["organic"], result["shill_risk"],
                            result.get("narrative", ""))
            else:
                logger.info("AI read on %s failed on every provider", coin.symbol or coin.mint[:6])
        finally:
            self._llm_inflight.discard(coin.mint)

    async def _score_loop(self) -> None:
        while True:
            await asyncio.sleep(10)
            now = time.time()
            self.store.prune()
            self.coins = {m: c for m, c in self.coins.items() if c.tier in SCORED_TIERS or now - c.added < COIN_MEMORY_S}
            social_on = self.telegram is not None or bool(self.store.by_mint)
            due = [c for c in self.coins.values() if c.tier in SCORED_TIERS and now - c.last_scored >= (30 if c.tier == "FOCUS" else 90)]
            due.sort(key=lambda c: SCORED_TIERS.index(c.tier))
            for coin in due[:15]:
                await self._rugcheck(coin)
                stats = self.store.stats(coin.mint)
                market, parts = market_score(coin.dex)
                social = social_score(stats) if social_on else None
                if (self.llm is not None and self.llm.available and len(self._llm_inflight) < 4 and coin.mint not in self._llm_inflight and len(stats["texts"]) >= 2
                        and (now - coin.llm_ts > 600 or stats["mentions"] >= 2 * max(1, coin.llm_mentions))):
                    self.jobs.start(self._llm_read(coin, stats["texts"], stats["mentions"]))
                rug_danger = bool(coin.rug and coin.rug.get("danger"))
                score = combine(market, social, coin.llm, rug_danger)
                coin.last_scored = now
                self.stats["scored"] += 1
                if coin.last_score is not None and abs(score - coin.last_score) < 0.3 and now - coin.last_published < 300:
                    continue
                coin.last_score, coin.last_published = score, now
                logger.info("Hype %s %.1f/10 (market %.1f, social %s, AI %s%s) -> sent to the bots", coin.symbol or coin.mint[:6], score, market,
                            "-" if social is None else f"{social:.1f}", "-" if not coin.llm else f"{coin.llm['organic']:.0f}",
                            ", RugCheck DANGER" if rug_danger else "")
                publish(self.bus.ai, MsgKind.AI_RESULT, {
                    "mint": coin.mint, "score": score, "tier": "hype", "model": self.llm.model if coin.llm and self.llm else "rules",
                    "latency_ms": self.llm.last_latency_ms if coin.llm and self.llm else 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "ok": True,
                    "result": {"market": market, "market_parts": parts, "social": social, "mentions": stats["mentions"], "voices": stats["authors"],
                               "source_score": self._best_source_score(stats), "best_source": self._best_source(stats),
                               "sources": stats["sources"], "llm": coin.llm, "rugcheck": coin.rug, "narrative_category": (coin.llm or {}).get("narrative")},
                })
                self.stats["published"] += 1

    def _source_scores(self) -> dict[str, dict[str, Any]]:
        """Track records written by the trainer (data/social/source_scores.json), re-read when the file changes."""
        try:
            stamp = SCORES_PATH.stat().st_mtime
        except OSError:
            return {}
        if getattr(self, "_scores_stamp", None) != stamp:
            self._scores_stamp, self._scores = stamp, read_scores()
        return self._scores

    def _best_source(self, stats: dict[str, Any]) -> str:
        scores = self._source_scores()
        keys = stats.get("source_keys") or []
        return max(keys, key=lambda k: float((scores.get(k) or {}).get("score", 0.25)), default="")

    def _best_source_score(self, stats: dict[str, Any]) -> float | None:
        keys = stats.get("source_keys") or []
        if not keys:
            return None
        scores = self._source_scores()
        return round(max(float((scores.get(k) or {}).get("score", 0.25)) for k in keys), 3)

    async def _status_loop(self) -> None:
        while True:
            await asyncio.sleep(5)
            hour = time.time() - 3600
            write_status(ROLE, {
                "llm_model": self.llm.model if self.llm else None, "llm_available": bool(self.llm and self.llm.available),
                "llm_calls": self.llm.calls if self.llm else 0, "llm_failures": self.llm.failures if self.llm else 0,
                "llm_latency_ms": self.llm.last_latency_ms if self.llm else 0, "llm_providers": self.llm.status() if self.llm else [],
                "telegram": {"configured": self.telegram is not None, "connected": bool(self.telegram and self.telegram.connected),
                             "messages": self.telegram.messages if self.telegram else 0, "problem": self.telegram.problem if self.telegram else ""},
                "mentions_total": self.store.total, "mentions_last_hour": sum(1 for b in self.store.by_mint.values() for m in b if m.ts > hour),
                "mints_mentioned": len(self.store.by_mint), "coins_tracked": sum(1 for c in self.coins.values() if c.tier in SCORED_TIERS),
                "stats": dict(self.stats),
            })
