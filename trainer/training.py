"""Training sessions: a bot that used up its share of the paper wallet stops, studies why, retrains, then trades again.

When sessions start
* A bot spent its wallet portion (the engine sends ACTION train_bot): a deep session for that bot; afterwards its
  portion resets to a full BOT_PORTION_SOL.
* The shared paper wallet fell below WALLET_RESET_BELOW_PCT of its start (ACTION train_all): a deep session for every
  bot, then a new wallet epoch at PAPER_POOL_SOL (paper only; every trade stays in the ledger for good).
* One trade lost BIG_LOSS_PCT or more: a deep session for that bot (it pauses meanwhile; its portion is not reset).
* Every hour: a routine session while the bots keep trading (lessons, the replay check, the rule search, the models).
* The app's buttons: "Train now" (deep, all bots, no reset) and "Reset paper wallet" (deep, all bots, new epoch).

A deep session, step by step (each step shows live on the Training screen via data/status/training.json, and the
full report lands in memory/Training/ for people and AI to read):
  1. Gather the record     the bot's trades since its last reset and in total, by exit rule
  2. Write lessons         every new losing trade compared with the winners
  3. Update the replay     add every newly recorded coin to the replay corpus (trainer/replay.py)
  4. Study the losses      replay its real trades under other exit rules: which rule cost the money
  5. Search better rules   cross-validated search on the replay; only gains on coins the search never saw count
  6. Apply                 accepted rules go into the bot's genome; the old ones are kept in rule_changes
  7. Refit models          the entry models (win odds) on real and shadow outcomes
  8. Smart wallets         harvest wallets for the wallet-convergence bots (wallet sessions)
  9. Write it down         training report, bot notes, journal
 10. Resume                reset the portion / start the new wallet epoch, tell the engine to trade again

The CPU-heavy steps (replay corpus, rule search, counterfactuals) run in a small process pool on the second CPU
cluster at below-normal priority, several bots in parallel, so the ledger writer never stalls.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import orjson

from background import Jobs
from config import DATA_DIR
from db.filters import CLOSED_TRADES, LAST_CHANGES, OPEN_TRADES
from ipc.bus import MsgKind, publish
from ipc.status_file import STATUS_DIR, write_status
from strategies.council import SCORES_PATH as COUNCIL_SCORES
from trainer import replay as rp
from trainer.memory_vault import VAULT, write_council_note, write_vault
from trainer.paper_ledger import read_paper_ledger, reset_bot_portion, set_benched, set_training_flag, start_wallet_epoch

if TYPE_CHECKING:
    from trainer.tournament import TrainerService

logger = logging.getLogger("trench.training")

TRAINING_DIR = DATA_DIR / "training"
INSIGHTS_PATH = TRAINING_DIR / "insights.json"  # what the replay has learned, shown on the Training screen
HISTORY_PATH = TRAINING_DIR / "history.json"
REPORT_DIR = VAULT / "Training"
BIG_LOSS_PCT = 35.0  # one trade losing this share of its cost starts a deep session for that bot
ROUTINE_EVERY_S = 3600.0
BIG_LOSS_COOLDOWN_S = 1800.0
TRIAL_SETTLE_S = 24 * 3600.0  # a live trial's rules get a full day before an automatic session may replace them
RULES_SETTLE_S = 6 * 3600.0  # new rules get this long on live coins before an automatic session may replace them (stops churn)
REQUESTS = ("train_bot", "train_all", "train_now", "reset_wallet")
PRIORITY = {"wallet": 0, "manual": 1, "bot": 2, "big_loss": 3, "idle": 4, "routine": 5}
IDLE_AFTER_S = 24 * 3600.0  # a Final Stretch bot without a trade for this long trains to find broader rules
RECENT_HOURS = 24.0  # the bench replays a bot's rules on the coins first seen in the newest day of the corpus
BENCH_MIN_TRADES = 3  # fewer replayed trades than this is no evidence either way


def bench_verdict(score: Mapping[str, Any] | None) -> str | None:
    """'bench' when a bot's rules lose on the newest coins, 'clear' when they win there, None without enough evidence.

    A bot that used up its portion (or a whole wallet round) only gets fresh money if its rules - new or old - make money
    on the newest day of coins in the replay (the replay matches live trades to within a few percent). Otherwise it sits
    out and every later session checks again: the market turns, or training finds rules that work."""
    if not score or int(score.get("trades", 0) or 0) < BENCH_MIN_TRADES:
        return None
    net = float(score.get("net_sol", 0.0) or 0.0)
    return "bench" if net < 0 else "clear" if net > 0 else None
KIND_LABEL = {"wallet": "Wallet used up", "manual": "Train now (from the app)", "bot": "Portion used up", "big_loss": "Big loss",
              "idle": "Idle for a day", "routine": "Hourly training"}
STEP_TITLES = {
    "gather": "Gather the record", "lessons": "Write lessons", "corpus": "Update the replay", "study": "Study the losses",
    "search": "Search better rules", "dump": "Train the dump-risk model", "council": "Score the council", "apply": "Apply what was learned", "models": "Refit the models", "wallets": "Refresh smart wallets",
    "write": "Write it down", "resume": "Resume trading",
}
STEPS = {
    "bot": ("gather", "lessons", "corpus", "dump", "council", "study", "search", "apply", "models", "write", "resume"),
    "big_loss": ("gather", "lessons", "corpus", "dump", "council", "study", "search", "apply", "models", "write", "resume"),
    "idle": ("gather", "corpus", "dump", "council", "search", "apply", "write", "resume"),
    "wallet": ("gather", "lessons", "corpus", "dump", "council", "study", "search", "apply", "models", "wallets", "write", "resume"),
    "manual": ("gather", "lessons", "corpus", "dump", "council", "study", "search", "apply", "models", "wallets", "write", "resume"),
    "routine": ("lessons", "corpus", "dump", "council", "search", "apply", "models", "write"),
}
SEARCH_BUDGET = {"bot": 700, "big_loss": 600, "idle": 600, "wallet": 700, "manual": 700, "routine": 350}


# --------------------------------------------------------------------------- process-pool jobs (module level so they pickle)

_CACHE: dict[str, Any] = {}


def _pool_init() -> None:
    """Pool workers run on the second CPU cluster at below-normal priority: market, math and engine keep their cores."""
    with contextlib.suppress(Exception):
        import psutil

        from ipc.cpu_topology import l3_groups

        proc = psutil.Process()
        groups = l3_groups()
        proc.cpu_affinity(groups[-1])
        if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            proc.nice(10)
    _exit_with_parent()


def _exit_with_parent(poll_s: float = 5.0) -> None:
    """A pool worker must not outlive the trainer. Windows does not end children with their parent, and an idle worker
    can hold a copy of the replay corpus (six were left behind at one restart). A daemon thread exits once the parent is gone."""
    import threading

    parent = os.getppid()

    def watch() -> None:
        import psutil

        while True:
            time.sleep(poll_s)
            try:
                alive = psutil.pid_exists(parent) and psutil.Process(parent).is_running()
            except Exception:
                alive = False
            if not alive:
                os._exit(0)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()


TRAIN_DAYS = 14.0  # rules are searched on the newest two weeks: the market changes, and the search stays fast on long runs


def recent_tapes(days: float = TRAIN_DAYS) -> list[rp.Tape]:
    tapes = list(rp.load_corpus().values())
    newest = max((t.first_ts for t in tapes), default=0.0)
    return [t for t in tapes if t.first_ts >= newest - days * 86_400]


def _corpus() -> rp.Corpus:
    from trainer import calibration
    from trainer import dump_model as dm

    calibration.ensure_applied()  # the replay values measured on the real trades (trainer/calibration.py)

    stamp = (rp.CORPUS_PATH.stat().st_mtime if rp.CORPUS_PATH.exists() else 0.0, dm.OOF_PATH.stat().st_mtime if dm.OOF_PATH.exists() else 0.0)
    if _CACHE.get("stamp") != stamp:
        model = dm.DumpModel.load()
        oof = dm.load_oof() if model is not None and model.trusted else None  # untrusted: the live bots ignore it, so must the replay
        tapes = recent_tapes()
        with contextlib.suppress(Exception):
            rp.add_creator_history(tapes, Path(_CACHE.get("db_path") or DATA_DIR / "trench.sqlite3"))
        corpus = rp.Corpus.build(tapes, oof=oof)
        with contextlib.suppress(Exception):
            from trainer import regime

            corpus = rp.Corpus.build(tapes, oof=oof, market=regime.per_mint(corpus))
        _CACHE["corpus"] = corpus
        _CACHE["stamp"] = stamp
    return _CACHE["corpus"]


def job_recent_scores(params_by_bot: dict[str, dict[str, Any]], hours: float = RECENT_HOURS) -> dict[str, dict[str, Any]]:
    """Each bot's rules replayed on the coins first seen in the newest ``hours`` of the corpus."""
    corpus = _corpus()
    newest = max((t.first_ts for t in corpus.tapes), default=0.0)
    recent = corpus.subset(lambda t: t.first_ts >= newest - hours * 3600)
    return {b: rp.score(rp.replay_bot(recent, rp.with_bounds(p))).as_dict() for b, p in params_by_bot.items()}


def job_dump_model() -> dict[str, Any]:
    """Fit the dump-risk model on the replay corpus and write out-of-fold risks for the rule search."""
    from trainer import calibration
    from trainer import dump_model as dm

    calibration.ensure_applied()
    tapes = recent_tapes()
    with contextlib.suppress(Exception):
        rp.add_creator_history(tapes, DATA_DIR / "trench.sqlite3")
    corpus = rp.Corpus.build(tapes)
    data = dm.samples(corpus)
    old = dm.DumpModel.load()
    model = dm.fit(corpus, data, old=old)
    kept = dm.keep_old(model, old)
    if kept and old is not None:
        # the refit would make things worse: the current model and its out-of-fold risks stay as they are
        return {"summary": f"refit rejected: {kept}. {old.summary()}", "trusted": old.trusted, "auc": round(old.auc, 3), "trained_on": old.trained_on,
                "dumps": old.dumps, "lift": old.lift, "drivers": old.drivers, "kept_old": True, "refit_auc": round(model.auc, 3)}
    model.save()
    if model.trusted:
        dm.save_oof(dm.out_of_fold(corpus, data))
    else:
        dm.OOF_PATH.unlink(missing_ok=True)
    with contextlib.suppress(Exception):
        from trainer import insights

        found = insights.compute(corpus)
        found["dump_model"] = {"summary": model.summary(), "auc": round(model.auc, 3), "lift": model.lift,
                               "drivers": [[dm.LABELS.get(n, n), v] for n, v in model.drivers]}
        INSIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = INSIGHTS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(found), encoding="utf-8")
        tmp.replace(INSIGHTS_PATH)
    return {"summary": model.summary(), "trusted": model.trusted, "auc": round(model.auc, 3), "trained_on": model.trained_on, "dumps": model.dumps,
            "lift": model.lift, "drivers": model.drivers}


def job_update_corpus(db_path: str, rug_model_path: str) -> dict[str, Any]:
    from filters.anti_rug_ml import RugModel

    before = len(rp.load_corpus())
    tapes = rp.update_corpus(Path(db_path), model=RugModel.load(Path(rug_model_path)))
    graduated = sum(1 for t in tapes.values() if not math.isnan(t.complete_t) or not math.isnan(t.graduated_ts))
    firsts = [t.first_ts for t in tapes.values()]
    return {"coins": len(tapes), "new": len(tapes) - before, "graduated": graduated,
            "days": round((max(firsts) - min(firsts)) / 86_400, 1) if firsts else 0.0}


def job_label_council(db_path: str) -> list[tuple[int, str, float | None]]:
    """Label council votes older than 45 min: replay the neutral hold-for-graduation trade from the moment of the vote."""
    import sqlite3

    from trainer.dump_model import NEUTRAL_EXITS

    c = _corpus()
    index = {m: k for k, m in enumerate(c.mints)}
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        rows = conn.execute("SELECT vote_id, ts, mint FROM council_votes WHERE outcome IS NULL AND ts < ? ORDER BY ts LIMIT 5000",
                            (time.time() - 2700,)).fetchall()
    finally:
        conn.close()
    labels: list[tuple[int, str, float | None]] = []
    for vote_id, ts, mint in rows:
        coin = index.get(mint)
        old = time.time() - float(ts) > 6 * 3600
        if coin is None:
            if old:
                labels.append((int(vote_id), "unknown", None))
            continue
        lo, hi = int(c.offsets[coin]), int(c.offsets[coin + 1])
        tape = c.tapes[coin]
        if not tape.settled and tape.last_ts < float(ts) + 1800:
            continue  # the coin's story is not over yet
        i = lo + int(np.searchsorted(c.m[lo:hi, 0], float(ts), side="right")) - 1
        if i < lo or float(ts) - c.m[i, 0] > 60:
            if old:
                labels.append((int(vote_id), "unknown", None))
            continue
        sim = rp.simulate_position(c, coin, i, NEUTRAL_EXITS, 0.09e9)
        if sim is None:
            labels.append((int(vote_id), "unknown", None))
            continue
        roi = 100.0 * sim.net / sim.cost
        labels.append((int(vote_id), "good" if roi >= 5 else "bad" if roi <= -5 else "flat", round(roi, 2)))
    return labels


def job_tune(bot_id: str, params: dict[str, Any], budget: int, seed: int, live_idle: bool = False, live_losing: bool = False) -> dict[str, Any]:
    result = rp.tune_bot(bot_id, params, _corpus(), budget=budget, seed=seed, live_idle=live_idle, live_losing=live_losing)
    out = asdict(result)
    out["changes_text"] = rp.describe_changes(result.changed)
    return out


def job_counterfactuals(positions: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
    return rp.counterfactuals(_corpus(), positions, rp.with_bounds(params))


def job_replay_scores(bots: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Each bot's current rules on the whole corpus and on the last 24 h of coins."""
    c = _corpus()
    newest = max((t.first_ts for t in c.tapes), default=0.0)
    recent = c.subset(lambda t: t.first_ts >= newest - 86_400)
    out = {}
    for bot_id, params in bots.items():
        p = rp.with_bounds(params)
        out[bot_id] = {"all": rp.score(rp.replay_bot(c, p)).as_dict(), "day": rp.score(rp.replay_bot(recent, p)).as_dict()}
    return out


# --------------------------------------------------------------------------- sessions


def is_star(bot_id: str | None) -> bool:
    """A bot whose live record since its last rule change earned the star stake (trainer/paper_ledger.py stake_tier)."""
    if not bot_id:
        return False
    try:
        return (read_paper_ledger()["bots"].get(bot_id) or {}).get("tier") == "star"
    except Exception:
        return False


@dataclass(slots=True)
class Step:
    key: str
    title: str
    status: str = "pending"  # pending | running | done | skipped | failed
    detail: str = ""
    started: float = 0.0
    finished: float = 0.0


@dataclass(slots=True)
class Session:
    id: str
    kind: str  # wallet | manual | bot | big_loss | routine
    bot_id: str | None
    reason: str
    requested: float
    started: float = 0.0
    finished: float = 0.0
    status: str = "queued"  # queued | running | done | failed
    steps: list[Step] = field(default_factory=list)
    summary: str = ""
    report: str = ""
    results: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return KIND_LABEL.get(self.kind, self.kind) + (f": {self.bot_id}" if self.bot_id else "")

    def public(self, *, full: bool = False) -> dict[str, Any]:
        out = {"id": self.id, "kind": self.kind, "label": self.label, "bot_id": self.bot_id, "reason": self.reason, "requested": self.requested,
               "started": self.started, "finished": self.finished, "status": self.status, "summary": self.summary, "report": self.report,
               "steps": [asdict(s) for s in self.steps]}
        if full:
            out["results"] = self.results
        return out


def _sol(lamports: Any) -> float:
    return round(int(lamports or 0) / 1e9, 4)


class TrainingCoordinator:
    """Queue and runner for training sessions inside the trainer process (one session at a time)."""

    def __init__(self, svc: TrainerService) -> None:
        self.jobs = Jobs(logger)
        self.svc = svc
        self.queue: list[Session] = []
        self.active: Session | None = None
        self.history: list[dict[str, Any]] = self._load_history()
        self.last_routine = 0.0
        self._last_done: dict[tuple[str, str | None], float] = {}
        self._pool: ProcessPoolExecutor | None = None
        self._dirty = True

    # ------------------------------------------------------------------ requests

    def on_action(self, body: dict[str, Any]) -> None:
        action = str(body.get("action"))
        reason = str(body.get("reason") or "")
        if action == "train_bot" and body.get("bot_id"):
            self.request("bot", str(body["bot_id"]), reason or "used up its wallet portion", ts=float(body.get("ts") or time.time()))
        elif action == "train_all":
            self.request("wallet", None, reason or "the paper wallet is used up", ts=float(body.get("ts") or time.time()))
        elif action == "train_now":
            self.request("manual", None, "you asked for a training session from the app")
        elif action == "reset_wallet":
            self.request("wallet", None, "you asked for a wallet reset from the app")

    def request(self, kind: str, bot_id: str | None, reason: str, *, ts: float | None = None) -> Session | None:
        """Queue a session unless an equivalent one is queued or running (or finished after this request was made)."""
        ts = ts or time.time()
        arena = getattr(self.svc, "arena", None)
        if arena is not None and arena.active:
            logger.info("Training request ignored during a compete match: %s %s (%s)", kind, bot_id or "", reason)
            return None
        if self._last_done.get((kind, bot_id), 0.0) > ts:
            return None  # a replayed request: that session already ran
        for s in ([self.active] if self.active else []) + self.queue:
            if s.kind == kind and s.bot_id == bot_id:
                return None
            if s.kind == "wallet" and kind in ("bot", "big_loss", "manual", "routine"):
                return None  # the wallet session trains every bot anyway
        if kind == "wallet":  # absorbs pending per-bot sessions
            self.queue = [s for s in self.queue if s.kind not in ("bot", "big_loss", "manual", "routine")]
        session = Session(uuid.uuid4().hex[:10], kind, bot_id, reason[:240], ts,
                          steps=[Step(k, STEP_TITLES[k]) for k in STEPS[kind]])
        self.queue.append(session)
        self.queue.sort(key=lambda s: (PRIORITY.get(s.kind, 9), s.requested))
        if kind in ("bot", "big_loss", "idle"):
            set_training_flag(bot_id, True)
            self._reload_engine()
        elif kind in ("wallet", "manual"):
            set_training_flag(None, True)
            self._reload_engine()
        self._decision(bot_id, f"Training queued for {bot_id or 'every bot'}: {reason}. "
                               + ("It pauses until the session ends." if kind != "routine" else "Bots keep trading meanwhile."),
                       {"session": session.id, "kind": kind, "step": "queued"})
        logger.warning("Training session queued: %s (%s)", session.label, reason)
        self._dirty = True
        return session

    def on_closed_trade(self, bot_id: str, net: int, spend: int, strategy: str = "") -> None:
        """A single trade that lost BIG_LOSS_PCT or more of its cost sends the bot to training."""
        if spend <= 0 or 100.0 * net / spend > -BIG_LOSS_PCT:
            return
        if time.time() - self._last_done.get(("big_loss", bot_id), 0.0) < BIG_LOSS_COOLDOWN_S:
            return
        if strategy in ("launch_ride", "pilot"):  # most rides lose, half of those more than this; its rules are not trained on recorded coins anyway
            return
        if is_star(bot_id):  # 2026-11-20: Bot_06_g3 makes its money riding graduations and loses ~1 trade in 4 to an instant dump; pausing
            return  # and retraining it after each dump cost it trades (its skipped signals replayed +52%) and risked its proven rules
        self.request("big_loss", bot_id, f"one trade lost {100.0 * -net / spend:.0f}% ({net / 1e9:+.3f} SOL)")

    # ------------------------------------------------------------------ loop

    async def _heartbeat(self) -> None:
        """Keep data/status/training.json fresh while a long step (the rule search) runs."""
        while True:
            await asyncio.sleep(3.0)
            with contextlib.suppress(Exception):
                self._write_status()

    async def run(self) -> None:
        await self._restore()
        heartbeat = asyncio.create_task(self._heartbeat())
        self._tasks = {heartbeat}  # keep a reference so it is not garbage-collected
        last_check = 0.0
        while True:
            try:
                now = time.time()
                arena = getattr(self.svc, "arena", None)
                if arena is not None and arena.active:
                    self._write_status()
                    await asyncio.sleep(5.0)
                    continue  # compete mode: training pauses until the match ends
                if now - last_check >= 20.0:
                    last_check = now
                    await self._reconcile()
                    if now - self.last_routine >= ROUTINE_EVERY_S and not self.queue and self.active is None:
                        self.last_routine = now
                        await self.svc._kv_set("training_last_routine", str(int(now)))
                        await self.svc.conn.commit()
                        self.request("routine", None, "hourly training")
                if self.queue and self.active is None:
                    session = self.queue.pop(0)
                    await self._execute(session)
                self._write_status()
            except Exception:
                logger.exception("Training loop error")
            await asyncio.sleep(2.0)

    async def _restore(self) -> None:
        """After a restart: sessions that were interrupted are queued again (their bots are still flagged in the ledger)."""
        stamp = await self.svc._kv_get("training_last_routine")
        # the first routine runs ~10 minutes after a start, so a restart loop never turns into a training loop
        self.last_routine = float(stamp) if stamp else time.time() - ROUTINE_EVERY_S + 600
        self.last_routine = max(self.last_routine, time.time() - ROUTINE_EVERY_S + 600)
        ledger = read_paper_ledger()
        if ledger["wallet"].get("training"):
            self.request("wallet", None, "a wallet training session was interrupted by a restart")
        for bot_id, entry in ledger["bots"].items():
            if entry.get("training"):
                self.request("bot", bot_id, "a training session was interrupted by a restart")

    async def _reconcile(self) -> None:
        """Catch what a lost message would miss: the engine's view of the wallet and the portions is the truth."""
        engine = _read_status("engine")
        if not engine or time.time() - float(engine.get("ts") or 0) > 60:
            return
        pool = engine.get("pool") or {}
        start = int(pool.get("start") or 0)
        settings = self.svc.settings
        last_wallet = self._last_done.get(("wallet", None), 0.0)
        if float(engine.get("ts") or 0) < last_wallet + 10 or time.time() - last_wallet < 120:
            return  # the engine has not picked up the new wallet round yet
        if start > 0 and int(pool.get("equity") or 0) < start * settings.wallet_reset_below_pct / 100.0:
            self.request("wallet", None, f"the paper wallet is down to {int(pool['equity']) / 1e9:.3f} of {start / 1e9:.2f} SOL")
            return
        await self._idle_check()
        min_size = int(settings.min_position_sol * 1e9)
        from ipc import quick_settings as quick

        benched = {b for b, e in read_paper_ledger()["bots"].items() if e.get("benched")} if quick.load()["bench_enabled"] else set()
        for bot_id, portion in (engine.get("portions") or {}).items():
            spent = int(portion.get("balance") or 0) < min_size
            if bot_id in benched:
                continue  # sitting out: its portion stays spent until a session clears the bench
            if (portion.get("training") or spent) and not self._busy(bot_id):
                if time.time() - max((t for (_kind, b), t in self._last_done.items() if b == bot_id), default=0.0) < 120:
                    continue  # it just finished a session, of any kind: the engine has not reloaded its portion yet
                self.request("bot", bot_id, f"used up its {int(portion.get('size') or 0) / 1e9:.2f} SOL portion "
                                            f"({int(portion.get('balance') or 0) / 1e9:+.3f} SOL left)")

    async def _idle_check(self) -> None:
        if time.time() - getattr(self, "_last_idle_check", 0.0) < 1800:
            return
        self._last_idle_check = time.time()
        now_ms = int(time.time() * 1000)
        async with self.svc.conn.execute(
            "SELECT g.bot_id, g.updated_ts, MAX(p.entry_signal_ts_ms) FROM bot_genomes g LEFT JOIN positions_ledger p ON p.bot_id = g.bot_id "
            "WHERE g.is_alive = 1 AND g.strategy_type = 'final_stretch' GROUP BY g.bot_id"
        ) as cur:
            rows = await cur.fetchall()
        async with self.svc.conn.execute(LAST_CHANGES) as cur:
            changed = {b: int(t or 0) for b, t in await cur.fetchall()}
        for bot_id, _updated, last_entry in rows:
            quiet_since = max(int(last_entry or 0), changed.get(bot_id, 0), self.svc._started_ms)  # a day of running, not of being switched off
            if now_ms - quiet_since < IDLE_AFTER_S * 1000 or self._busy(bot_id):
                continue
            if time.time() - self._last_done.get(("idle", bot_id), 0.0) < IDLE_AFTER_S:
                continue
            self.request("idle", bot_id, "no trade for a day: looking for broader rules that still hold up on unseen coins")

    def _busy(self, bot_id: str) -> bool:
        return any(s.bot_id == bot_id or s.kind == "wallet" for s in ([self.active] if self.active else []) + self.queue)

    # ------------------------------------------------------------------ one session

    async def _execute(self, s: Session) -> None:
        self.active = s
        s.status, s.started = "running", time.time()
        self._decision(s.bot_id, f"Training started for {s.bot_id or 'every bot'} ({KIND_LABEL.get(s.kind, s.kind).lower()}): {s.reason}",
                       {"session": s.id, "kind": s.kind, "step": "started"})
        bots = await self._scope(s)
        failed = False
        for step in s.steps:
            step.status, step.started = "running", time.time()
            self._write_status()
            try:
                detail = await getattr(self, f"_step_{step.key}")(s, bots)
                step.status = "skipped" if detail is None else "done"
                step.detail = detail or step.detail or "not needed this time"
            except Exception as exc:  # one failing step never leaves a bot paused: the next steps (and resume) still run
                logger.exception("Training step %s failed", step.key)
                step.status, step.detail, failed = "failed", f"{type(exc).__name__}: {str(exc)[:200]}", True
            step.finished = time.time()
            self._write_status()
        s.finished = time.time()
        s.status = "failed" if failed and not any(x.status == "done" for x in s.steps) else "done"
        if s.kind != "routine" or any(x.key == "apply" and "new rules" in x.detail for x in s.steps):
            with contextlib.suppress(Exception):
                path = _write_report(s, bots)
                s.report = str(path.relative_to(VAULT.parent)) if path else s.report
        s.summary = self._summary(s)
        self._decision(s.bot_id, f"Training finished for {s.bot_id or 'every bot'}: {s.summary}", {"session": s.id, "kind": s.kind, "step": "finished",
                                                                                                     "minutes": round((s.finished - s.started) / 60, 1)})
        logger.warning("Training session done: %s - %s", s.label, s.summary)
        self._last_done[(s.kind, s.bot_id)] = s.finished
        self._save(s)
        self.active = None
        self._shutdown_pool()
        self._write_status()

    async def _scope(self, s: Session) -> dict[str, dict[str, Any]]:
        async with self.svc.conn.execute("SELECT bot_id, strategy_type, params_json, generation FROM bot_genomes WHERE is_alive = 1 ORDER BY bot_id") as cur:
            rows = await cur.fetchall()
        bots = {r[0]: {"strategy": r[1], "params": orjson.loads(r[2]), "generation": int(r[3])} for r in rows}
        if s.bot_id:
            return {s.bot_id: bots[s.bot_id]} if s.bot_id in bots else {}
        return bots

    # ------------------------------------------------------------------ steps (each returns a one-line result, or None to skip)

    async def _step_gather(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        ledger = read_paper_ledger()
        epoch_since = int(ledger["wallet"].get("since_ms", 0))
        record: dict[str, Any] = {}
        lines = []
        for bot_id in bots:
            since = max(epoch_since, int((ledger["bots"].get(bot_id) or {}).get("since_ms", 0)))
            async with self.svc.conn.execute(
                "SELECT exit_reason, net_realized_pnl_lamports, closed_ts_ms FROM positions_ledger WHERE bot_id = ? AND closed_ts_ms IS NOT NULL "
                "AND status != 'REVERTED_ENTRY' AND execution_mode = 'PAPER_SIMULATE_TX'", (bot_id,)
            ) as cur:
                rows = await cur.fetchall()
            recent = [r for r in rows if int(r[2] or 0) >= since]
            by_exit: dict[str, list[float]] = {}
            for reason, net, _closed in recent:
                key = "reflex_whale" if str(reason or "").startswith("reflex_whale") else str(reason or "?")
                by_exit.setdefault(key, []).append(_sol(net))
            rec = {"trades": len(recent), "won": sum(1 for r in recent if int(r[1] or 0) > 0), "net": round(sum(_sol(r[1]) for r in recent), 4),
                   "all_trades": len(rows), "all_net": round(sum(_sol(r[1]) for r in rows), 4),
                   "by_exit": {k: {"n": len(v), "net": round(sum(v), 4)} for k, v in sorted(by_exit.items(), key=lambda kv: sum(kv[1]))}}
            record[bot_id] = rec
            if rec["trades"]:
                worst = next(iter(rec["by_exit"].items()), None)
                lines.append(f"{bot_id}: {rec['trades']} trades, {rec['won']} won, {rec['net']:+.3f} SOL"
                             + (f" (worst: {_exit_name(worst[0])} {worst[1]['net']:+.3f})" if worst and worst[1]["net"] < 0 else ""))
        s.results["record"] = record
        total = sum(r["net"] for r in record.values())
        n = sum(r["trades"] for r in record.values())
        head = f"{n} trades since the last reset, net {total:+.3f} SOL" if len(record) > 1 else (lines[0] if lines else "no trades since the last reset")
        return head + (". " + "; ".join(lines[:4]) if len(record) > 1 and lines else "")

    async def _step_lessons(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        written = await self.svc.write_lessons()
        return f"wrote {written} new lesson{'s' if written != 1 else ''} from losing trades" if written else "every losing trade already has its lesson"

    async def _step_corpus(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        from math_engine.worker import RUG_MODEL_PATH

        from trainer import calibration

        info = await self._in_pool(job_update_corpus, str(self.svc.settings.db_path), str(RUG_MODEL_PATH))
        s.results["corpus"] = info
        text = f"{info['coins']} coins to replay ({info['new']} new), {info['graduated']} of them graduated, {info['days']} days of data"
        try:  # the replay must never be kinder than reality: measure it again on every real trade
            cal = await self._in_pool(calibration.job_calibrate, str(self.svc.settings.db_path))
            s.results["calibration"] = cal
            text += "; " + calibration.describe(cal)
        except Exception as exc:
            logger.exception("Replay calibration failed")
            text += f"; calibration failed ({type(exc).__name__}), the last values stay"
        return text

    async def _step_dump(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        info = await self._in_pool(job_dump_model)
        s.results["dump_model"] = info
        if info.get("trusted") and not info.get("kept_old"):
            self.svc._announce_genomes("dump-risk model refitted")  # math workers reload it
        lift = info.get("lift") or {}
        extra = (f"; on the newest coins its safest fifth dumped {100 * lift.get('dump_rate_safest_20pct', 0):.1f}% of the time vs "
                 f"{100 * lift.get('dump_rate_all', 0):.1f}% overall") if lift else ""
        self._model_decision(f"Dump-risk {info['summary']}{extra}", info)
        return info["summary"] + extra

    async def _step_council(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        labels = await self._in_pool(job_label_council, str(self.svc.settings.db_path))
        now = time.time()
        for vote_id, outcome, roi in labels:
            await self.svc.conn.execute("UPDATE council_votes SET outcome = ?, best_gain = ?, labelled_ts = ? WHERE vote_id = ?", (outcome, roi, now, vote_id))
        await self.svc.conn.commit()
        scores = await self.svc.council_scores()
        COUNCIL_SCORES.parent.mkdir(parents=True, exist_ok=True)
        tmp = COUNCIL_SCORES.with_suffix(".tmp")
        tmp.write_text(json.dumps(scores), encoding="utf-8")
        tmp.replace(COUNCIL_SCORES)
        with contextlib.suppress(Exception):
            write_council_note(scores)
        s.results["council"] = scores
        base = scores.get("_base") or {}
        ranked = sorted(((k, v) for k, v in scores.items() if not k.startswith("_") and v.get("labelled", 0) >= 10), key=lambda kv: -kv[1]["accuracy"])
        best = f"; most accurate so far: {ranked[0][0].replace('_', ' ')} ({ranked[0][1]['accuracy']:.0%} of {ranked[0][1]['labelled']} votes)" if ranked else ""
        return f"labelled {len(labels)} council votes; {base.get('labelled', 0)} judged so far{best}"

    def _model_decision(self, title: str, body: dict[str, Any]) -> None:
        async def write() -> None:
            await self.svc.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "model", None, None, title[:300], orjson.dumps(body, default=str).decode()),
            )
            await self.svc.conn.commit()

        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop()  # nothing to write to without one
            self.jobs.start(write())

    async def _step_study(self, s: Session, bots: dict[str, dict[str, Any]]) -> str | None:
        fs = {b: v for b, v in bots.items() if v["strategy"] == "final_stretch"}
        if not fs:
            return None
        jobs = {}
        for bot_id, info in fs.items():
            async with self.svc.conn.execute(
                "SELECT mint_or_symbol, entry_signal_ts_ms, entry_spend_lamports, net_realized_pnl_lamports, exit_reason FROM positions_ledger "
                "WHERE bot_id = ? AND closed_ts_ms IS NOT NULL AND status != 'REVERTED_ENTRY' ORDER BY closed_ts_ms DESC LIMIT 400", (bot_id,)
            ) as cur:
                positions = [{"mint": r[0], "signal_ts_ms": r[1], "spend": r[2], "net": _sol(r[3]), "exit": r[4]} for r in await cur.fetchall()]
            if positions:
                jobs[bot_id] = asyncio.ensure_future(self._in_pool(job_counterfactuals, positions, info["params"]))
        study: dict[str, Any] = {}
        lines = []
        for bot_id, fut in jobs.items():
            cf = await fut
            study[bot_id] = cf
            line = _study_line(bot_id, cf)
            if line:
                lines.append(line)
        s.results["study"] = study
        if not study:
            return "no real trades to study yet"
        return " ".join(lines[:3]) if lines else "the replay could not match these trades to recorded coins"

    async def _step_search(self, s: Session, bots: dict[str, dict[str, Any]]) -> str | None:
        fs = {b: v for b, v in bots.items() if v["strategy"] == "final_stretch"}
        if not fs:
            return None
        budget = SEARCH_BUDGET.get(s.kind, 400)
        seed = int(time.time()) // 60
        tiers = await self._live_tiers()
        losing = {b for b, (tier, _rec) in tiers.items() if tier in ("weak", "drainer")}
        futs = {bot_id: asyncio.ensure_future(self._in_pool(job_tune, bot_id, info["params"], budget, seed + i, s.kind == "idle", bot_id in losing))
                for i, (bot_id, info) in enumerate(sorted(fs.items()))}
        results = {}
        for bot_id, fut in futs.items():
            results[bot_id] = await fut
            done = sum(1 for f in futs.values() if f.done())
            next(x for x in s.steps if x.key == "search").detail = f"{done} of {len(futs)} bots searched"
            self._write_status()
        s.results["search"] = results
        accepted = [b for b, r in results.items() if r["accepted"]]
        tried = sum(int(r["tried"]) for r in results.values())
        if len(results) == 1:
            r = next(iter(results.values()))
            return f"tried {tried} rule sets: {r['verdict']}"
        return (f"tried {tried} rule sets for {len(results)} bots; {len(accepted)} found rules that also win on coins they never saw"
                + (f" ({', '.join(accepted)})" if accepted else ""))

    async def _step_apply(self, s: Session, bots: dict[str, dict[str, Any]]) -> str | None:
        results = s.results.get("search") or {}
        applied, waiting, stars = [], [], []
        recent: dict[str, int] = {}
        earned: set[str] = set()
        automatic = s.kind in ("routine", "bot", "big_loss", "idle")  # only a full retrain you ask for (or a wallet round) may override it
        if automatic:
            async with self.svc.conn.execute(
                "SELECT bot_id, MAX(ts_ms + CASE WHEN source LIKE 'trial:%' THEN ? ELSE 0 END) FROM rule_changes GROUP BY bot_id",
                (int((TRIAL_SETTLE_S - RULES_SETTLE_S) * 1000),)
            ) as cur:
                recent = {b: int(t or 0) for b, t in await cur.fetchall()}  # a trial's rules are locked longer (TRIAL_SETTLE_S)
            # the star tier in the ledger is written at the END of a session, so a bot that earned it since the last review was not protected
            # (2026-11-20 15:42: Bot_01's star rules, +0.105 SOL over 10 live trades, were replaced): judge the live record as it is now
            try:
                earned = {b for b, (tier, _record) in (await self._live_tiers()).items() if tier == "star"}
            except Exception:
                logger.exception("live tiers for the apply step failed")
                earned = set()
        for bot_id, r in results.items():
            if not r.get("accepted"):
                continue
            if automatic and time.time() * 1000 - recent.get(bot_id, 0) < RULES_SETTLE_S * 1000:
                waiting.append(bot_id)  # its last rules need time on live coins before an automatic session may replace them
                continue
            if automatic and (is_star(bot_id) or bot_id in earned):
                stars.append(bot_id)  # making money live since its last rule change: only a retrain you start (or a wallet round) changes it
                continue
            old = bots[bot_id]["params"]
            new = rp.clamp_for_genome("final_stretch", {**old, **r["params"]})
            if new == old:
                continue
            await self.svc.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?",
                                        (orjson.dumps(new).decode(), int(time.time()), bot_id))
            await self.svc.conn.execute(
                "INSERT INTO rule_changes (ts_ms, bot_id, source, session_id, old_json, new_json, evidence_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), bot_id, f"training:{s.kind}", s.id, orjson.dumps(old).decode(), orjson.dumps(new).decode(),
                 orjson.dumps({"verdict": r["verdict"], "before": r["before"], "after": r["after"], "changes": r.get("changes_text", [])}).decode()),
            )
            self._decision(bot_id, f"{bot_id} adopted new rules after training: {r['verdict']}",
                           {"session": s.id, "kind": s.kind, "step": "apply", "changes": r.get("changes_text", [])[:12]})
            bots[bot_id]["params"] = new
            applied.append(bot_id)
        note = f" ({', '.join(waiting)} changed rules less than 6 h ago and keep them for now)" if waiting else ""
        if stars:
            note += f" ({', '.join(stars)} {'is a star' if len(stars) == 1 else 'are stars'}: making money live on {'its' if len(stars) == 1 else 'their'} rules, so {'it keeps them' if len(stars) == 1 else 'they keep them'})"
        if applied:
            await self.svc.conn.commit()
            self.svc._announce_genomes(f"training session {s.id}: new rules for {', '.join(applied)}")
            return f"new rules live for {', '.join(applied)}; math workers and the engine reloaded them{note}"
        if waiting or stars:
            return "no rule changes applied" + note
        return "no rule changes passed the unseen-coins test, so every bot keeps its rules" if results else None

    async def _step_models(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        report = await self.svc.refit_entry_models()
        fs = report.get("final_stretch") or {}
        if fs.get("status") == "refitted":
            return (f"Final Stretch win-odds model refit on {fs.get('trades', 0)} trades and {fs.get('shadow', 0)} shadow outcomes, held-out AUC "
                    f"{fs.get('auc') or 0:.2f}, {'gating entries' if fs.get('trusted') else 'observing only'}")
        return "entry models: " + ", ".join(f"{k.replace('_', ' ')} {v.get('status')}" for k, v in report.items())

    async def _step_wallets(self, s: Session, bots: dict[str, dict[str, Any]]) -> str | None:
        if not any(v["strategy"] == "wallet_convergence" for v in bots.values()):
            return None
        scored = await self.svc.harvest_now()
        return f"scored {scored} wallets seen trading; the best are tracked by the wallet-convergence bots"

    async def _step_write(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        if s.kind != "routine":
            with contextlib.suppress(Exception):
                scores = await self._in_pool(job_replay_scores, {b: v["params"] for b, v in bots.items() if v["strategy"] == "final_stretch"})
                s.results["replay_scores"] = scores
        changed = any(x.key == "apply" and "new rules" in x.detail for x in s.steps)
        if s.kind != "routine" or changed:  # quiet hourly sessions leave no report: memory/Training stays readable
            path = _write_report(s, bots)
            s.report = str(path.relative_to(VAULT.parent)) if path else ""
        with contextlib.suppress(Exception):
            await write_vault(self.svc.conn)
        return f"report saved to {s.report}" if s.report else "notes updated (nothing changed, so no report)"

    async def _step_resume(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        settings = self.svc.settings
        fs = sorted(b for b, v in bots.items() if v["strategy"] == "final_stretch")
        if s.kind == "bot" and s.bot_id:
            benched, cleared = await self._bench_review(s, bots, check=[s.bot_id])
            if s.bot_id in benched:
                msg = f"{s.bot_id} sits out: {(read_paper_ledger()['bots'].get(s.bot_id) or {}).get('benched', {}).get('reason', '')}; it comes back when they win there again"
            else:
                reset_bot_portion(s.bot_id, s.reason)
                msg = f"{s.bot_id} has a fresh {settings.bot_portion_sol:.2f} SOL portion and trades again"
        elif s.kind in ("big_loss", "idle") and s.bot_id:
            set_training_flag(s.bot_id, False, count=True)
            benched, cleared = await self._bench_review(s, bots, check=[])
            msg = f"{s.bot_id} trades again" if not (read_paper_ledger()["bots"].get(s.bot_id) or {}).get("benched") else f"{s.bot_id} still sits out"
        elif s.kind == "wallet":
            ledger = start_wallet_epoch(settings.paper_pool_sol, s.reason, bots=list(bots))
            benched, cleared = await self._bench_review(s, bots, check=fs)
            msg = f"new paper wallet (epoch {ledger['wallet']['epoch']}) with {settings.paper_pool_sol:.2f} SOL; every bot has a fresh portion"
            if benched:
                msg += f"; {', '.join(benched)} sit out (their rules lose on the newest coins)"
        else:
            set_training_flag(None, False)
            benched, cleared = await self._bench_review(s, bots, check=[])
            msg = "every bot trades again"
        if cleared:
            msg += f"; back in (rules win on the newest coins again): {', '.join(cleared)}"
        try:
            stakes = await self._stake_review(s, bots)
            if stakes:
                msg += "; " + stakes
        except Exception:
            logger.exception("stake review failed")
        self._reload_engine()
        return msg

    async def _live_trades(self, hours: float) -> dict[str, list[tuple[float, float, int, int]]]:
        """Each bot's training trades with its CURRENT rules (since the last change, compete-match trades excluded), oldest first: (net SOL, ROI %, opened, closed).
        A small bet (paper_ledger.py UNPROVEN_SHARE) counts as if it had the normal size, so the tiers mean the same for every bot."""
        normal = self.svc.settings.min_position_sol
        since = int((time.time() - hours * 3600) * 1000)
        async with self.svc.conn.execute(LAST_CHANGES) as cur:
            changed = {b: int(t or 0) for b, t in await cur.fetchall()}  # the record judges the CURRENT rules: trades since the last change
        async with self.svc.conn.execute(CLOSED_TRADES, (since,)) as cur:
            rows = await cur.fetchall()
        out: dict[str, list[tuple[float, float, int, int]]] = {}
        for bot_id, entered, net, spent, closed in rows:
            if int(entered or 0) < changed.get(bot_id, 0):
                continue
            bet = int(spent or 0) / 1e9
            roi = int(net or 0) / 1e9 / bet if bet > 0 else 0.0
            out.setdefault(bot_id, []).append((roi * max(bet, normal), 100.0 * roi, int(entered or 0), int(closed or 0)))
        return out

    async def _live_tiers(self) -> dict[str, tuple[str, dict[str, Any]]]:
        """Each bot's tier and live record of training trades over the last RECORD_HOURS."""
        from trainer.paper_ledger import RECORD_HOURS, stake_tier

        out = {}
        for bot_id, record in (await self._live_trades(RECORD_HOURS)).items():
            trades, net = len(record), sum(n for n, *_ in record)
            won, lost = sum(n for n, *_ in record if n > 0), -sum(n for n, *_ in record if n <= 0)
            pf = (won / lost) if lost > 0 else None
            out[bot_id] = (stake_tier(int(trades), net, pf), {"trades": int(trades), "net_sol": round(net, 4),
                                                              "profit_factor": round(pf, 2) if pf is not None else None, "hours": RECORD_HOURS})
        return out

    async def _stake_review(self, s: Session, bots: dict[str, dict[str, Any]]) -> str:
        """Money follows results: each bot's share of the paper wallet from its live record of training trades over the last
        RECORD_HOURS (star 0.40, normal 0.25, weak 0.15 SOL); a drainer sits out until it is replaced at the next evolution. And only a
        bot whose record is proof bets the normal size (paper_ledger.py). The AI pilots also have to be up in their last trades (pilot/earn.py)."""
        from pilot.earn import may_bet
        from trainer.paper_ledger import PROOF_HOURS, RECORD_HOURS, TIER_STAKES, proof, set_proof, set_stake

        tiers = await self._live_tiers()
        long_record = await self._live_trades(PROOF_HOURS)
        async with self.svc.conn.execute(OPEN_TRADES) as cur:
            still_open = await cur.fetchall()
        ledger = read_paper_ledger()
        changes, drained, proved = [], [], []
        for bot_id in bots:
            own = [(roi, (opened, closed)) for _net, roi, opened, closed in long_record.get(bot_id, ())] + [(0.0, (int(opened or 0), math.inf)) for b, opened in still_open if b == bot_id]
            result = proof([roi for roi, _ in own], [when for _, when in own])
            if result["proven"] and bots[bot_id].get("strategy") == "pilot":
                result["proven"] = may_bet([roi for roi, (_, closed) in own if closed < math.inf])
            set_proof(bot_id, result)
            if result["proven"] != bool((ledger["bots"].get(bot_id) or {}).get("proven")):
                proved.append(f"{bot_id} {'proved itself and bets the normal size' if result['proven'] else 'bets small again'}")
            tier, record = tiers.get(bot_id) or ("normal", {"trades": 0, "net_sol": 0.0, "profit_factor": None, "hours": RECORD_HOURS})
            trades, net, pf = record["trades"], record["net_sol"], record["profit_factor"]
            entry = ledger["bots"].get(bot_id) or {}
            if tier == "drainer":
                if not entry.get("benched"):
                    set_benched(bot_id, f"drained the wallet live: {net:+.3f} SOL over {trades} trades in {RECORD_HOURS:.0f} h (profit factor "
                                        f"{pf if pf is not None else 0:.2f}); it is replaced at the next evolution", kind="drainer")
                    drained.append(bot_id)
                    self._decision(bot_id, f"{bot_id} sits out: it drained the wallet ({net:+.3f} SOL over {trades} trades); evolution replaces it",
                                   {"session": s.id, "record": record})
                set_stake(bot_id, tier, TIER_STAKES["weak"], record)
            else:
                set_stake(bot_id, tier, TIER_STAKES.get(tier), record)
            if entry.get("tier") != tier:
                changes.append(f"{bot_id} {tier}")
        parts = []
        if changes:
            parts.append("stakes by live record: " + ", ".join(changes))
        if proved:
            parts.append("; ".join(proved))
        if drained:
            parts.append(f"{', '.join(drained)} sit out (drained the wallet) until evolution replaces them")
        return "; ".join(parts)

    async def _bench_review(self, s: Session, bots: dict[str, dict[str, Any]], *, check: list[str]) -> tuple[list[str], list[str]]:
        """Bench the Final Stretch bots in ``check`` whose rules lose on the newest coins; clear benched bots whose rules
        win there again (they get a fresh portion). Returns (newly benched, cleared)."""
        from ipc import quick_settings as quick

        if not quick.load()["bench_enabled"]:
            check = []  # switched off in the app: nobody new sits out (benched bots still get cleared when they win again)
        ledger = read_paper_ledger()
        on_bench = {b for b, e in ledger["bots"].items() if e.get("benched")}
        fs = {b for b, v in bots.items() if v["strategy"] == "final_stretch"}
        targets = sorted((set(check) | on_bench) & fs)
        if not targets:
            return [], []
        try:
            scores = await self._in_pool(job_recent_scores, {b: bots[b]["params"] for b in targets})
        except Exception:
            logger.exception("bench review failed")
            return [], []
        benched, cleared = [], []
        drainers = {b for b, e in ledger["bots"].items() if (e.get("benched") or {}).get("kind") == "drainer"}
        for bot_id in targets:
            score = scores.get(bot_id) or {}
            verdict = bench_verdict(score)
            if bot_id in drainers and s.kind not in ("manual", "wallet"):
                continue  # it lost on new coins: the replay alone cannot bring it back (replacement or a full retrain you start can)
            if bot_id in on_bench and verdict == "clear":
                reset_bot_portion(bot_id, f"back in: its rules made {float(score['net_sol']):+.3f} SOL over {int(score['trades'])} replayed trades "
                                          "on the newest day of coins")
                cleared.append(bot_id)
                self._decision(bot_id, f"{bot_id} is back in: its rules make money on the newest coins again", {"session": s.id, "score": score})
            elif bot_id not in on_bench and bot_id in check and verdict == "bench":
                set_benched(bot_id, f"its rules lost {float(score['net_sol']):+.3f} SOL over {int(score['trades'])} replayed trades on the newest day of coins")
                benched.append(bot_id)
                self._decision(bot_id, f"{bot_id} sits out: its rules lose on the newest coins", {"session": s.id, "score": score})
        s.results["bench"] = {"scores": scores, "benched": benched, "cleared": cleared}
        return benched, cleared

    # ------------------------------------------------------------------ helpers

    async def _in_pool(self, fn: Any, *args: Any) -> Any:
        if self._pool is None:
            workers = max(2, min(6, (os.cpu_count() or 4) // 4))
            self._pool = ProcessPoolExecutor(max_workers=workers, initializer=_pool_init)
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    def _shutdown_pool(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def _reload_engine(self) -> None:
        publish(self.svc.bus.commands["trainer"], MsgKind.ACTION, {"action": "portions_reload", "ts": time.time()})

    def _decision(self, bot_id: str | None, title: str, body: dict[str, Any]) -> None:
        """Training events go to the decision log (Thinking view, bot chatter) through the trainer's own writer."""
        async def write() -> None:
            await self.svc.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "training", None, bot_id, title[:300], orjson.dumps(body).decode()),
            )
            await self.svc.conn.commit()

        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop()  # nothing to write to without one
            self.jobs.start(write())

    def _summary(self, s: Session) -> str:
        parts = []
        apply = next((x for x in s.steps if x.key == "apply"), None)
        if apply and apply.status == "done":
            parts.append(apply.detail)
        resume = next((x for x in s.steps if x.key == "resume"), None)
        if resume and resume.status == "done":
            parts.append(resume.detail)
        failed = [x.title for x in s.steps if x.status == "failed"]
        if failed:
            parts.append("failed steps: " + ", ".join(failed))
        return "; ".join(parts) or "done"

    def _save(self, s: Session) -> None:
        TRAINING_DIR.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError, TypeError):
            (TRAINING_DIR / f"{s.id}.json").write_text(json.dumps(s.public(full=True), default=str, indent=1), encoding="utf-8")
        self.history.insert(0, s.public())
        del self.history[60:]
        with contextlib.suppress(OSError, TypeError):
            tmp = HISTORY_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.history, default=str), encoding="utf-8")
            tmp.replace(HISTORY_PATH)
        for old in sorted(TRAINING_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)[:-80]:
            if old.name != HISTORY_PATH.name:
                old.unlink(missing_ok=True)

    @staticmethod
    def _load_history() -> list[dict[str, Any]]:
        try:
            return list(json.loads(HISTORY_PATH.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return []

    def _write_status(self) -> None:
        ledger = read_paper_ledger()
        write_status("training", {
            "active": self.active.public() if self.active else None,
            "queue": [q.public() for q in self.queue],
            "history": self.history[:30],
            "next_routine_ts": self.last_routine + ROUTINE_EVERY_S,
            "wallet": ledger["wallet"],
            "bots": ledger["bots"],
        })


# --------------------------------------------------------------------------- plain-language results

EXIT_NAMES = {
    "reflex_whale": "panic exits on one big sell", "reflex_dev_sell": "exits when the creator sold", "stop_loss": "stop losses",
    "stagnation": "stalled-coin exits", "progress_stop": "curve-fell exits", "trailing_stop": "trailing stops", "max_hold": "held-too-long exits", "ride_over": "rides sold on the clock",
    "migrated": "graduations", "pre_graduation_tp": "profit taken before graduation", "migrated_hold": "sales a few minutes after graduation", "take_initials": "stake taken back at a profit", "dev_sold": "creator-selling exits",
}


def _exit_name(key: str) -> str:
    return EXIT_NAMES.get(key, key.replace("_", " "))


def _study_line(bot_id: str, cf: dict[str, Any]) -> str:
    totals = cf.get("totals") or {}
    if not cf.get("matched"):
        return ""
    actual = float(totals.get("as traded", 0.0))
    alternatives = {k: float(v) for k, v in totals.items() if k != "as traded"}
    best_name, best_value = max(alternatives.items(), key=lambda kv: kv[1]) if alternatives else ("", actual)
    line = f"{bot_id}: its {cf['matched']} trades replay to {actual:+.3f} SOL"
    if best_value > actual + 0.01:
        line += f"; with '{best_name}' they would have made {best_value:+.3f}."
    else:
        line += "; no simple exit change would have saved them, so the entries are the problem."
    return line


def _write_report(s: Session, bots: dict[str, dict[str, Any]]) -> Path | None:
    """The session as a Markdown note in memory/Training/ (Obsidian-friendly, linked from the bot notes)."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H%M", time.localtime(s.started or time.time()))
    path = REPORT_DIR / f"{stamp} {s.bot_id or s.kind}.md"
    lines = [f"# Training: {s.label}", "", f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(s.started))}, "
             f"{max(0.0, (time.time() - s.started) / 60):.1f} min. Why: {s.reason}.", "", "## Steps", ""]
    for step in s.steps:
        mark = {"done": "x", "skipped": "-", "failed": "!"}.get(step.status, " ")
        lines.append(f"- [{mark}] **{step.title}**: {step.detail}")
    record = s.results.get("record") or {}
    if record:
        lines += ["", "## Record since the last reset", "", "| Bot | Trades | Won | Net SOL | Biggest leak |", "|---|---|---|---|---|"]
        for bot_id, rec in record.items():
            leak = next(iter(rec["by_exit"].items()), None)
            leak_text = f"{_exit_name(leak[0])} ({leak[1]['n']}x, {leak[1]['net']:+.3f})" if leak and leak[1]["net"] < 0 else "none"
            lines.append(f"| [[{bot_id}]] | {rec['trades']} | {rec['won']} | {rec['net']:+.4f} | {leak_text} |")
    study = s.results.get("study") or {}
    if study:
        lines += ["", "## Why it lost: the same trades replayed with other exits", "",
                  "Same coin, same entry second; only the exit rules change. Numbers are SOL after fees.", ""]
        for bot_id, cf in study.items():
            if not cf.get("matched"):
                continue
            lines.append(f"### [[{bot_id}]] ({cf['matched']} trades)")
            lines += [f"- {name}: {value:+.4f}" for name, value in (cf.get("totals") or {}).items()]
            by_exit = cf.get("by_exit") or {}
            if by_exit:
                lines += ["", "| Real exit | Trades | Real result | Replayed | If held for graduation |", "|---|---|---|---|---|"]
                for key, b in sorted(by_exit.items(), key=lambda kv: kv[1].get("real", 0.0)):
                    lines.append(f"| {_exit_name(key)} | {b['n']} | {b['real']:+.4f} | {b.get('as traded', 0.0):+.4f} | "
                                 f"{b.get('hold for graduation (only max hold and progress stop)', 0.0):+.4f} |")
            lines.append("")
    search = s.results.get("search") or {}
    if search:
        lines += ["## Rule search", "", "Each search proves itself first: rules found without seeing a block of coins must win on that block.", ""]
        for bot_id, r in search.items():
            lines.append(f"### [[{bot_id}]]: {'new rules' if r['accepted'] else 'rules kept'}")
            lines.append(f"{r['verdict']}. {r['tried']} rule sets tried in {r['seconds']} s.")
            before, after = r.get("before") or {}, r.get("after") or {}
            if before.get("all") and after.get("held_out"):
                b, h = before["all"], after["held_out"]
                lines.append(f"- old rules on every coin: {b['trades']} trades, {b['net_sol']:+.4f} SOL, {b['win_rate']:.0%} won")
                lines.append(f"- searched rules on unseen coins: {h['trades']} trades, {h['net_sol']:+.4f} SOL, {h['win_rate']:.0%} won")
            for change in r.get("changes_text") or []:
                lines.append(f"- {change}")
            lines.append("")
    scores = s.results.get("replay_scores") or {}
    if scores:
        lines += ["## Current rules on the replay", "", "| Bot | All coins: trades | net SOL | Last 24 h: trades | net SOL |", "|---|---|---|---|---|"]
        for bot_id, sc in scores.items():
            lines.append(f"| [[{bot_id}]] | {sc['all']['trades']} | {sc['all']['net_sol']:+.4f} | {sc['day']['trades']} | {sc['day']['net_sol']:+.4f} |")
    lines += ["", "Replay caveats: the learned win-odds gate, hype scores, other bots on the same coin and the wallet caps are not replayed."]
    try:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        return None
    return path


def _read_status(name: str) -> dict[str, Any] | None:
    try:
        return json.loads((STATUS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
