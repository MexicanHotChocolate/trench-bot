"""Math worker process: ticks -> rolling features -> anti-rug gate -> per-genome entry signals.

Each worker owns the mints with ``table.owner_of(mint) == index`` (hash partition), so every
token-state slot has exactly one writer. For every owned token that changed, at most four times
a second, the worker:

1. refreshes its :class:`TokenFeatures` snapshot and writes it to the shared token table;
2. evaluates the gate per genome (thresholds are genome parameters) and each genome's strategy;
3. groups the genomes that want to enter into one SIGNAL message per (mint, strategy).

Genomes, tracked-wallet stats and the rug model are read from SQLite (read-only) and reloaded
on a GENOMES_UPDATED command or every five minutes.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import contextlib
import orjson
from solders.pubkey import Pubkey

from config import DATA_DIR, Settings
from db.schema import open_reader
from strategies import council
from strategies.explain import explain_entry, summarize
from strategies.pilot import opinion as pilot_opinion
from trainer.learning import EntryModel
from trainer import creators
from trainer.dump_model import DumpModel, live_features as dump_live_features
from filters.anti_rug_ml import GateThresholds, RugModel, evaluate_gate, risk_vector
from ipc.bus import Bus, Cursor, MsgKind, MultiCursor, publish
from ipc.records import read_tick
from ipc import quick_settings as quick
from ipc.status_file import PAUSE_FLAG, read_status
from ipc.shm_ring import (
    STATE_AUDITED,
    STATE_AUTH_OK,
    STATE_CRITICAL_EXT,
    STATE_MAYHEM,
    STATE_MIGRATED,
    STATE_SIGNALLED,
    STATE_TRADE_DATA,
    TICK_HISTORY,
    TICK_IS_BUY,
    TICK_MIGRATION,
    TICK_STATE_ONLY,
    TICK_TRACKED_WALLET,
    TOKEN_STATE_DTYPE,
)
from math_engine.features import FeatureSnapshot, TokenFeatures
from strategies.base import EntryDecision, TokenContext
from strategies.registry import strategy as strategy_for

logger = logging.getLogger("trench.math")

RUG_MODEL_PATH = DATA_DIR / "models" / "rug_model.json"
_FIRE_COOLDOWN_S = 1800.0
_EXPLAIN_MIN_PROGRESS = 50.0  # coins below this are nowhere near any entry rule; not worth a log line
_EXPLAIN_EVERY_S = 30.0  # re-log a coin at least this often while it stays interesting
_EVAL_INTERVAL_S = 0.25


@dataclass(frozen=True, slots=True)
class Genome:
    bot_id: str
    strategy: str
    params: dict[str, Any]
    thresholds: GateThresholds


@dataclass(slots=True)
class TokenInfo:
    mint: str
    features: TokenFeatures = field(default_factory=TokenFeatures)
    created_ts: float = 0.0
    creator: str = ""
    is_mayhem: bool = False
    launch_sol: float = 0.0  # what its creator paid for the first buy, in the launch itself
    operator: dict[str, Any] | None = None  # how earlier launches with that amount did
    tier: str = ""
    audit: dict[str, Any] | None = None
    crowd: dict[str, Any] | None = None  # who is behind it (streams/crowd.py)
    ai_score: float | None = None
    social: dict[str, Any] | None = None
    migrated_ts: float | None = None
    dex: dict[str, Any] | None = None
    dex_history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=720))
    tracked_buys: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=64))
    tracked_sells: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=64))
    dirty: bool = False
    last_seen: float = 0.0
    slot: int = 0  # of the newest trade or state


def load_genomes(db_path: Path) -> list[Genome]:
    if not db_path.exists():
        return []
    conn = open_reader(db_path)
    try:
        rows = conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 ORDER BY bot_id").fetchall()
    finally:
        conn.close()
    genomes = []
    for row in rows:
        params = orjson.loads(row["params_json"])
        genomes.append(Genome(row["bot_id"], row["strategy_type"], params, GateThresholds.from_params(params)))
    return genomes


def load_wallet_stats(db_path: Path) -> dict[str, dict[str, Any]]:
    if not db_path.exists():
        return {}
    conn = open_reader(db_path)
    try:
        rows = conn.execute(
            "SELECT wallet_address, follower_2s_win_rate, median_hold_seconds, is_blacklisted, funding_parent_address FROM tracked_wallets"
        ).fetchall()
    finally:
        conn.close()
    return {
        r["wallet_address"]: {
            "win_rate": float(r["follower_2s_win_rate"] or 0.0),
            "median_hold_s": float(r["median_hold_seconds"] or 0.0),
            "blacklisted": bool(r["is_blacklisted"]),
            "funder": r["funding_parent_address"] or "",
        }
        for r in rows
    }


def _nz(x: float | None) -> float:
    return -1.0 if x is None or x != x else float(x)


def _f(x: float) -> float:
    return x if isinstance(x, float) and not math.isnan(x) else float("nan")


class MathWorker:
    def __init__(self, settings: Settings, bus: Bus, index: int) -> None:
        self.settings = settings
        self.bus = bus
        self.index = index
        self.role = f"math{index}"
        self.tokens: dict[bytes, TokenInfo] = {}
        self.genomes: list[Genome] = []
        self.wallet_stats: dict[str, dict[str, Any]] = {}
        self.model = RugModel()
        self.fired: dict[tuple[str, bytes], float] = {}
        self.snapshotted: set[bytes] = set()
        self._explained: dict[str, tuple[float, tuple[Any, ...]]] = {}
        self.entry_models: dict[str, EntryModel] = {}
        self.dump_model: DumpModel | None = None
        self._creators: dict[str, Any] = {}
        self._creators_loaded = 0.0
        self._p_dump_cache: dict[str, tuple[float, float | None]] = {}
        self._p_win_cache: dict[tuple[str, str], tuple[float, float | None]] = {}
        self.paused = PAUSE_FLAG.exists()
        self._tick_last = bus.ticks.head
        self._events = Cursor(bus.events, from_start=True)  # rebuild token identities after a restart
        self._ai = Cursor(bus.ai, from_start=True)
        self._commands = MultiCursor(bus.commands.values())
        self._signals = bus.signals[index]
        self._last_reload = 0.0
        self._hurry = False
        self._slow, self._slow_checked = False, 0.0
        self.stats: dict[str, int] = defaultdict(int)

    def owns(self, mint: bytes) -> bool:
        return self.bus.table.owner_of(mint) == self.index

    def _token(self, mint: bytes) -> TokenInfo:
        info = self.tokens.get(mint)
        if info is None:
            info = TokenInfo(mint=str(Pubkey.from_bytes(mint)), last_seen=time.time())  # without a time it would never be forgotten
            self.tokens[mint] = info
        return info

    def reload(self) -> None:
        self.genomes = load_genomes(self.settings.db_path)
        self.wallet_stats = load_wallet_stats(self.settings.db_path)
        self.entry_models = {s: m for s in ("final_stretch", "wallet_convergence") if (m := EntryModel.load(s)) is not None}
        dump = DumpModel.load()
        self.dump_model = dump if dump is not None and dump.trusted and dump.estimator is not None else None
        self._p_dump_cache.clear()
        self.model = RugModel.load(RUG_MODEL_PATH)
        self._last_reload = time.time()
        logger.info("%s loaded %d genomes, %d tracked wallets, rug model %s", self.role, len(self.genomes), len(self.wallet_stats), self.model.source)

    # ------------------------------------------------------------------ main loop

    async def run(self) -> None:
        self.bus.counters.claim(self.role)
        self.reload()
        last_eval = 0.0
        while True:
            now = time.time()
            self._consume_ticks(now)
            self._consume_events()
            self._consume_ai()
            self._consume_commands()
            if now - self._last_reload >= 300:
                self.reload()
            if now - last_eval >= _EVAL_INTERVAL_S or self._hurry:
                last_eval, self._hurry = now, False
                self._evaluate(now)
                self.bus.counters.heartbeat(self.role)
                self._evict(now)
            await asyncio.sleep(0.002)

    # ------------------------------------------------------------------ inputs

    def _consume_ticks(self, now: float) -> None:
        self._tick_last, records, lost = self.bus.ticks.read_since(self._tick_last, max_records=8192)
        if lost:
            self.stats["ticks_lost"] += lost
        for rec in records:
            mint = bytes(rec["mint"])
            if not self.owns(mint):
                continue
            tick = read_tick(rec)
            if tick.flags & TICK_HISTORY:
                continue
            info = self._token(mint)
            info.last_seen = now
            info.is_mayhem = info.is_mayhem or tick.state.is_mayhem_mode
            t, state = tick.ts_ns / 1e9, tick.state
            if tick.slot >= info.slot or info.features.state is None:
                info.slot = tick.slot
            else:  # two feeds, one a few seconds behind: an old trade counts, but it does not turn the price back
                state = info.features.state
            if tick.flags & TICK_MIGRATION:
                info.migrated_ts = info.migrated_ts or now
            if tick.flags & TICK_STATE_ONLY or tick.token_amount == 0:
                info.features.on_state(t, state)
            else:
                tracked = bool(tick.flags & TICK_TRACKED_WALLET)
                info.features.on_trade(t, tick.trader, bool(tick.flags & TICK_IS_BUY), tick.sol_amount, tick.token_amount, state, tracked=tracked)
                if tracked:
                    wallet = str(Pubkey.from_bytes(tick.trader))
                    (info.tracked_buys if tick.flags & TICK_IS_BUY else info.tracked_sells).append((wallet, t))
            info.dirty = True
            self.stats["ticks"] += 1

    def _consume_events(self) -> None:
        for kind, _ts, body in self._events.poll(1024):
            mint_str = body.get("mint")
            if not mint_str:
                continue
            mint = bytes(Pubkey.from_string(mint_str))
            if not self.owns(mint):
                continue
            info = self._token(mint)
            if kind in (MsgKind.NEW_TOKEN, MsgKind.TIER):
                info.created_ts = float(body.get("created_ts") or info.created_ts or time.time())
                info.creator = str(body.get("creator") or info.creator)
                info.is_mayhem = info.is_mayhem or bool(body.get("mayhem"))
                info.tier = str(body.get("tier", info.tier or "COLD"))
                if kind == MsgKind.NEW_TOKEN and float(body.get("launch_sol") or 0.0) > 0.0:
                    info.launch_sol, info.operator = float(body["launch_sol"]), body.get("operator")
                    info.dirty = self._hurry = True  # a launch ride has seconds: do not wait for the next round
                if info.creator and not info.features.creator:
                    info.features.creator = bytes(Pubkey.from_string(info.creator))
                if info.tier == "MIGRATED":
                    info.migrated_ts = info.migrated_ts or time.time()
            elif kind == MsgKind.AUDIT:
                info.audit = {**body, **self._creator_facts(info, body)}
                info.dirty = True
            elif kind == MsgKind.CROWD:
                info.crowd = body
                info.dirty = True
                self._hurry |= float(body.get("edge") or 0.0) > 0  # the pilot wants this one now
            elif kind == MsgKind.MIGRATION:
                info.migrated_ts = info.migrated_ts or time.time()
                info.dirty = True
            elif kind == MsgKind.DEX_SNAPSHOT:
                info.dex = body
                sol_usd = float(body.get("sol_usd") or 0.0)
                if sol_usd > 0:
                    point = {"t": time.time(), "mcap_sol": float(body.get("mcap_usd", 0.0)) / sol_usd, "b5": int(body.get("b5", 0)), "s5": int(body.get("s5", 0))}
                    info.dex = {**body, "mcap_sol": point["mcap_sol"]}
                    info.dex_history.append(point)
                info.dirty = True
            elif kind == MsgKind.WALLET_TRADE:
                side = str(body.get("side", ""))
                entry = (str(body.get("wallet", "")), float(body.get("ts") or time.time()))
                (info.tracked_buys if side == "buy" else info.tracked_sells).append(entry)
                info.dirty = True

    def _consume_ai(self) -> None:
        for kind, _ts, body in self._ai.poll():
            if kind != MsgKind.AI_RESULT or not body.get("mint"):
                continue
            mint = bytes(Pubkey.from_string(body["mint"]))
            if self.owns(mint) and body.get("score") is not None:
                info = self._token(mint)
                info.ai_score = float(body["score"])
                result = body.get("result") or {}
                if int(result.get("mentions") or 0) > 0:
                    info.social = {"mentions": int(result.get("mentions") or 0), "voices": int(result.get("voices") or 0),
                                   "sources": int(result.get("sources") or 0), "ts": time.time(),
                                   "source_score": result.get("source_score"), "best_source": result.get("best_source") or ""}
                info.dirty = True

    def _consume_commands(self) -> None:
        for kind, _ts, _body in self._commands.poll():
            if kind == MsgKind.GENOMES_UPDATED:
                self.reload()
            elif kind == MsgKind.PAUSE:
                self.paused = True
            elif kind == MsgKind.RESUME:
                self.paused = False

    # ------------------------------------------------------------------ evaluation

    def _p_win(self, strategy: str, info: TokenInfo, snap: FeatureSnapshot, p_rug: float, now: float) -> float | None:
        model = self.entry_models.get(strategy)
        if model is None or not model.trusted:
            return None
        cached = self._p_win_cache.get((strategy, info.mint))
        if cached is not None and cached[0] == now:
            return cached[1]
        feats = {
            "progress": snap.progress, "in30": snap.net_inflow_30, "bs30": snap.buy_sell_ratio_30, "u60": float(snap.unique_buyers_60),
            "ur60": snap.unique_buyer_ratio_60, "sr60": snap.signer_ratio_60, "gini": snap.trade_gini_60, "cv": snap.inter_arrival_cv_60,
            "vel": snap.velocity_pct_s, "p_rug": p_rug, "obs": snap.observed_s, "hype": info.ai_score if info.ai_score is not None else float("nan"),
        }
        value = model.probability(feats)
        if len(self._p_win_cache) > 20_000:
            self._p_win_cache.clear()
        self._p_win_cache[(strategy, info.mint)] = (now, value)
        return value

    def _creator_facts(self, info: TokenInfo, audit: dict[str, Any]) -> dict[str, Any]:
        """The deployer check: earlier launches by this creator on record, how many graduated, and its first buy."""
        if time.time() - self._creators_loaded > 600:
            self._creators_loaded = time.time()
            with contextlib.suppress(Exception):
                self._creators = creators.load(self.settings.db_path)
        creator = str(audit.get("creator") or info.creator or "")
        prior, grads = creators.history_at(self._creators.get(creator), info.mint, float(info.created_ts or time.time()), time.time())
        return {"creator_prior": prior, "creator_grads": grads, "dev_buy_pct": creators.dev_buy_pct(audit.get("dev_buy"))}

    def _p_dump(self, info: TokenInfo, snap: FeatureSnapshot, p_rug: float, now: float) -> float | None:
        """Odds of a coordinated dump if a bot bought now (trusted model only); one prediction per coin per second."""
        if self.dump_model is None or snap.progress < 55.0:
            return None
        cached = self._p_dump_cache.get(info.mint)
        if cached is not None and now - cached[0] < 1.0:
            return cached[1]
        try:
            value = self.dump_model.probability(dump_live_features(snap, info.audit, p_rug, info.crowd))
        except Exception:  # a broken model must never stop the signal path
            logger.debug("dump model failed", exc_info=True)
            value = None
        if len(self._p_dump_cache) > 20_000:
            self._p_dump_cache.clear()
        self._p_dump_cache[info.mint] = (now, value)
        return value

    def _market_roi(self, now: float) -> float | None:
        """The trainer's market reading (data/status/regime.json, trainer/regime.py); None when missing or older than 10 minutes."""
        cached = getattr(self, "_market_cache", None)
        if cached is None or now - cached[0] > 15.0:
            status = read_status("regime") or {}
            fresh = time.time() - float(status.get("ts") or 0.0) < 600.0
            value = status.get("roi") if fresh else None
            cached = (now, float(value) if value is not None else None)
            self._market_cache = cached
        return cached[1]

    def _feed_is_slow(self, now: float) -> bool:
        """The market process says what it hears is seconds old (streams/feed_lag.py): prices to buy at do not exist any more."""
        if now - self._slow_checked > 2.0:
            self._slow_checked, status = now, read_status("market") or {}
            self._slow = bool(status.get("slow")) and time.time() - float(status.get("ts") or 0.0) < 60.0
        return self._slow

    def _context(self, info: TokenInfo, snap: FeatureSnapshot, now: float, genome: Genome) -> TokenContext:
        qs, limits = quick.load(), genome.thresholds
        if qs["fake_crowd_guard"] or not qs["crash_crew_guard"]:
            limits = replace(limits, min_sellers_pct=max(limits.min_sellers_pct, quick.REAL_CROWD_PCT if qs["fake_crowd_guard"] else 0.0),
                             max_crew_pct=limits.max_crew_pct if qs["crash_crew_guard"] else 100.0)
        gate = evaluate_gate(info.audit, snap, limits, self.model, info.crowd, float(qs["max_holder_pct"]))
        return TokenContext(
            mint=info.mint,
            now=now,
            snap=snap,
            audit=info.audit,
            gate=gate,
            p_win=self._p_win(genome.strategy, info, snap, gate.p_rug, now),
            p_dump=self._p_dump(info, snap, gate.p_rug, now),
            market_roi=self._market_roi(now),
            created_ts=float(info.created_ts or 0.0),
            crowd=info.crowd,
            launch_sol=info.launch_sol,
            operator=info.operator,
            ai_score=info.ai_score,
            social=info.social,
            is_mayhem=info.is_mayhem,
            creator=info.creator,
            tier=info.tier,
            migrated=info.migrated_ts is not None,
            migrated_ts=info.migrated_ts,
            dex=info.dex,
            dex_history=tuple(info.dex_history),
            tracked_buys=tuple(info.tracked_buys),
            tracked_sells=tuple(info.tracked_sells),
            wallet_stats=self.wallet_stats,
        )

    def _evaluate(self, now: float) -> None:
        for mint, info in self.tokens.items():
            if not info.dirty:
                continue
            info.dirty = False
            snap = info.features.snapshot(now)
            fired = self._signals_for(mint, info, snap, now) if not self.paused and self.genomes and not self._feed_is_slow(now) else 0
            self._write_state(mint, info, snap, fired > 0)
            self._maybe_snapshot(mint, info, snap, now)
            if self.genomes and (fired or (snap.progress >= _EXPLAIN_MIN_PROGRESS and info.migrated_ts is None and not info.is_mayhem)):
                self._explain(info, snap, now, fired > 0)

    def _explain(self, info: TokenInfo, snap: FeatureSnapshot, now: float, fired: bool) -> None:
        """Log every bot's verdict on this coin: how many entry checks pass and the first one that fails.

        Throttled per coin: logged when the verdicts change or every 30 s, so the Thinking view shows
        the bot's reasoning without flooding the ledger.
        """
        verdicts = []
        best: tuple[int, str, list[Any]] | None = None
        for genome in self.genomes:
            checks = explain_entry(genome.strategy, self._context(info, snap, now, genome), quick.apply_to_params(genome.params))
            passed, total, failed = summarize(checks)
            verdicts.append([genome.bot_id.removeprefix("Bot_"), passed, total, failed[0] if failed else "", failed[1] if failed else None, failed[2] if failed else ""])
            if best is None or passed / max(1, total) > best[0] / 100:
                best = (int(100 * passed / max(1, total)), genome.bot_id, checks)
        signature = tuple((v[0], v[1], v[3]) for v in verdicts)
        last = self._explained.get(info.mint)
        if not fired and last is not None and last[1] == signature and now - last[0] < _EXPLAIN_EVERY_S:
            return
        self._explained[info.mint] = (now, signature)
        closest = max(verdicts, key=lambda v: v[1] / max(1, v[2]))
        payload = {
            "mint": info.mint, "ts": now, "kind": "signal" if fired else "check", "tier": info.tier,
            "progress": round(snap.progress, 2), "mcap": round(snap.mcap_sol, 1), "in30": round(snap.net_inflow_30, 2),
            "u60": snap.unique_buyers_60, "trades": snap.trades_seen, "obs": round(snap.observed_s, 0),
            # full entry features, so the trainer can learn from every checked coin (shadow trades), not only the traded ones
            "f": [round(_nz(v), 4) for v in (snap.buy_sell_ratio_30, snap.unique_buyer_ratio_60, snap.signer_ratio_60, snap.trade_gini_60,
                                              snap.inter_arrival_cv_60, snap.velocity_pct_s,
                                              self.model.probability(risk_vector(info.audit, snap)), info.ai_score if info.ai_score is not None else -1.0)],
            "bots": verdicts,
            "best": {"bot": best[1], "checks": [[c[0], c[1], c[2], c[3]] for c in best[2]]} if best else None,
            "title": f"{'Signal' if fired else 'Checked'} at {snap.progress:.1f}%: closest Bot_{closest[0]} {closest[1]}/{closest[2]}",
        }
        raw = orjson.dumps(payload)
        while len(raw) > 1900 and payload["bots"]:  # stay inside one ring message
            payload["bots"] = sorted(payload["bots"], key=lambda v: v[1] / max(1, v[2]), reverse=True)[: len(payload["bots"]) - 4]
            raw = orjson.dumps(payload)
        publish(self._signals, MsgKind.DECISION, payload)

    def _maybe_snapshot(self, mint: bytes, info: TokenInfo, snap: FeatureSnapshot, now: float) -> None:
        """Record each coin once, when it first has real trade data, as training data for the rug model.

        Taken whether or not any bot trades it, so the model learns from rejected coins too (no
        survivorship bias). The trainer labels it hours later from what actually happened.
        """
        if mint in self.snapshotted or info.is_mayhem or info.migrated_ts is not None:
            return
        if snap.observed_s < 30.0 or snap.trades_seen < 10 or snap.progress < 40.0 or snap.price_lamports <= 0:
            return
        self.snapshotted.add(mint)
        risks = risk_vector(info.audit, snap)
        publish(self._signals, MsgKind.FEATURE_SNAPSHOT, {
            "mint": info.mint, "ts": now, "progress": round(snap.progress, 3), "price": snap.price_lamports,
            "p_rug": round(self.model.probability(risks), 5), "audited": info.audit is not None,
            "risks": {k: round(v, 4) for k, v in risks.items()},
        })

    def _signals_for(self, mint: bytes, info: TokenInfo, snap: FeatureSnapshot, now: float) -> int:
        groups: dict[str, list[tuple[Genome, EntryDecision]]] = defaultdict(list)
        p_rug_seen = float("nan")
        for genome in self.genomes:
            impl = strategy_for(genome.strategy)
            if impl is None:
                continue
            last = self.fired.get((genome.bot_id, mint))
            if last is not None and now - last < _FIRE_COOLDOWN_S:
                continue
            ctx = self._context(info, snap, now, genome)
            p_rug_seen = ctx.gate.p_rug
            decision = impl.entry(ctx, quick.apply_to_params(genome.params))
            if decision is not None:
                groups[genome.strategy].append((genome, decision))
        for strategy_name, entries in groups.items():
            for genome, _ in entries:
                self.fired[(genome.bot_id, mint)] = now
            best_genome, best = max(entries, key=lambda item: item[1].score)
            votes = council.vote_all(self._context(info, snap, now, best_genome))
            payload = {
                "mint": info.mint,
                "strategy": strategy_name,
                "ts": now,
                "venue": best.venue,
                "bots": [[g.bot_id, round(d.size_pct, 3), d.slippage_bps, *([f"ovr:{d.override}"] if d.override else [])] for g, d in entries],
                "progress": round(snap.progress, 3),
                "mcap_sol": round(snap.mcap_sol, 3),
                "p_rug": round(p_rug_seen, 4) if p_rug_seen == p_rug_seen else None,
                "score": round(best.score, 4),
                "reason": best.reason[:160],
                "trigger_wallets": list(best.trigger_wallets)[:8],
                "ref_low": best.ref_low,
                "ref_high": best.ref_high,
                "dev_sold_pct": round(snap.dev_sold_pct, 4),
                "detail": {
                    "in30": round(snap.net_inflow_30, 3),
                    "bs30": round(snap.buy_sell_ratio_30, 3),
                    "u60": snap.unique_buyers_60,
                    "ur60": None if snap.unique_buyer_ratio_60 != snap.unique_buyer_ratio_60 else round(snap.unique_buyer_ratio_60, 3),
                    "sr60": None if snap.signer_ratio_60 != snap.signer_ratio_60 else round(snap.signer_ratio_60, 3),
                    "gini": None if snap.trade_gini_60 != snap.trade_gini_60 else round(snap.trade_gini_60, 3),
                    "cv": None if snap.inter_arrival_cv_60 != snap.inter_arrival_cv_60 else round(snap.inter_arrival_cv_60, 3),
                    "vel": round(snap.velocity_pct_s, 4),
                    "obs": round(snap.observed_s, 1),
                    "ai": info.ai_score,
                    "mkt": self._market_roi(now),
                    **pilot_opinion(info.crowd, now),  # with every bot's trade: what the pilot thought and promised at this very moment
                    # who is behind the coin at this moment, so the results can be judged by it later
                    "crowd": [info.crowd.get(k) for k in ("sellers_pct", "traders", "top_pct", "early_pct", "crew_pct", "radar_pct", "radar_top_pct")] if info.crowd is not None and info.crowd.get("born") else None,
                },
                "council": votes,
            }
            if len(orjson.dumps(payload)) > 1950:  # one ring message: shorten the specialists' reasons, keep their votes
                payload["council"] = {a: [v[0], v[1][:18]] if v[0] else [0] for a, v in votes.items()}
            publish(self._signals, MsgKind.SIGNAL, payload)
            self.bus.counters.add(self.role, "signals", 1)
            self.stats["signals"] += 1
            logger.info("SIGNAL %s %s bots=%s %s", strategy_name, info.mint[:8], [g.bot_id for g, _ in entries], best.reason)
        return sum(len(v) for v in groups.values())

    def _write_state(self, mint: bytes, info: TokenInfo, snap: FeatureSnapshot, signalled: bool) -> None:
        rec = np.zeros((), dtype=TOKEN_STATE_DTYPE)
        state = info.features.state
        rec["mint"] = mint
        rec["updated_ns"] = time.time_ns()
        rec["created_ts"] = int(info.created_ts)
        if state is not None:
            rec["v_sol"] = state.virtual_sol_reserves
            rec["v_tok"] = state.virtual_token_reserves
            rec["real_sol"] = state.real_sol_reserves
            rec["real_tok"] = state.real_token_reserves
        rec["progress_pct"] = snap.progress
        rec["mcap_sol"] = snap.mcap_sol
        rec["buy_sol"] = snap.buy_sol
        rec["sell_sol"] = snap.sell_sol
        rec["buys_60s"] = snap.buys_60
        rec["sells_60s"] = snap.sells_60
        rec["unique_buyers_60s"] = snap.unique_buyers_60
        audit: Mapping[str, Any] = info.audit or {}
        flags = 0
        if info.audit is not None:
            flags |= STATE_AUDITED
            if audit.get("authorities_revoked"):
                flags |= STATE_AUTH_OK
            if audit.get("critical_extensions"):
                flags |= STATE_CRITICAL_EXT
        if snap.trades_seen:
            flags |= STATE_TRADE_DATA
        if info.migrated_ts is not None:
            flags |= STATE_MIGRATED
        if info.is_mayhem:
            flags |= STATE_MAYHEM
        if signalled:
            flags |= STATE_SIGNALLED
        rec["flags"] = flags
        rec["signer_ratio"] = _f(snap.signer_ratio_60)
        rec["trade_gini"] = _f(snap.trade_gini_60)
        rec["inter_arrival_cv"] = _f(snap.inter_arrival_cv_60)
        for key, field_name in (("bundler_pct", "slot0_bundler_pct"), ("top10_pct", "top10_pct"), ("dev_pct", "dev_pct")):
            value = audit.get(key)
            rec[field_name] = float(value) if value is not None else float("nan")
        rec["p_rug"] = float("nan")
        rec["ai_score"] = info.ai_score if info.ai_score is not None else float("nan")
        rec["velocity_sol_s"] = snap.velocity_pct_s
        rec["accel_sol_s2"] = snap.accel_pct_s2
        rec["observed_s"] = snap.observed_s
        rec["max_sell_pct_60"] = snap.max_sell_pct_60
        rec["absorption"] = _f(snap.absorption)
        rec["dev_sold_pct"] = snap.dev_sold_pct
        rec["unique_buyer_ratio_60"] = _f(snap.unique_buyer_ratio_60)
        rec["tracked_buyers_90"] = snap.tracked_buyers_90
        rec["trades_seen"] = snap.trades_seen
        rec["last_trade_ns"] = int(snap.last_trade_t * 1e9)
        try:
            self.bus.table.upsert(mint, rec)
        except RuntimeError:
            self.stats["table_full"] += 1

    def _evict(self, now: float) -> None:
        """Forget tokens with no data for 30 minutes (keeps memory and the table bounded)."""
        stale = [m for m, info in self.tokens.items() if info.last_seen and now - info.last_seen > 1800 and info.tier not in ("FOCUS", "HOT", "MIGRATED")]
        for mint in stale:
            self._explained.pop(self.tokens[mint].mint, None)
            del self.tokens[mint]
            self.bus.table.evict(mint)
        if len(self.fired) > 20_000:
            self.fired = {k: v for k, v in self.fired.items() if now - v < _FIRE_COOLDOWN_S}
