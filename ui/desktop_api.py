"""Data and controls for the desktop app, exposed to the window's JavaScript via pywebview's js_api.

Read-only by design: the SQLite ledger is opened read-only and the bot's shared memory is only
read, except for the app's own command ring (pause/resume). Opening, closing or crashing the
window never affects trading. Every public method returns plain JSON-able data and never raises.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
import psutil
from solders.pubkey import Pubkey

from config import LOG_DIR, PROJECT_ROOT, get_settings
from db.schema import init_db, open_reader
from db.filters import not_arena, only_arena
from ipc.bus import Bus, MsgKind, layout_from_dict, publish
from ipc.shm_counters import CREDIT_COLUMNS
from ipc.shm_ring import STATE_AUDITED, STATE_MIGRATED, STATE_TRADE_DATA
from ipc.status_file import PAUSE_FLAG, RUNTIME_FILE, STOP_FLAG, read_json, read_status
from rpc.budget import DEFAULT_QUOTAS
from trainer.genetic_optimizer import GateConfig

LAMPORTS = 1_000_000_000
GATE = GateConfig()
RADAR_OLD_S = 20.0  # the radar's screen is written every two seconds: older than this, something is wrong
USER_STOPPED_FLAG = PROJECT_ROOT / "data" / "stopped_by_user.flag"  # opening the app does not restart a bot you stopped
EXPORT_DIR = PROJECT_ROOT / "exports"
CHECK_LABELS = {
    "migrated": "Still on the bonding curve", "mayhem": "Not a Mayhem coin", "progress": "Curve progress (%)",
    "observed": "Watched long enough (s)", "dev_sold": "Creator sold (% of supply)", "in30": "Net buying, last 30 s (SOL)",
    "bs30": "Buy/sell ratio, 30 s", "u60": "Unique buyers, 60 s", "ur60": "Unique-buyer ratio, 60 s", "vel": "Curve speed (%/s)",
    "crowd": "Real crowd (% of wallets that ever sold)", "crew": "Known crash crew (% of its wallets)", "creator_buy": "Creator's buy in the launch (SOL)", "launch_age": "Seconds since launch", "operator": "Earlier launches by the same creator amount", "gate": "Rug filter (risk)", "ai": "AI hype score", "wallets": "Tracked smart wallets buying", "mcap": "Market cap (SOL)", "mentions": "Social posts (Telegram / DEX Screener)", "voices": "Different authors", "source": "Track record of who posted it",
    "venue": "Venue supported", "in30_max": "No spike chasing (SOL in 30 s)", "u60_max": "Not too crowded (buyers in 60 s)",
    "observed_max": "Not a stale coin (s watched)", "vel_max": "Not parabolic (%/s)", "p_win": "Learned win odds", "hype": "Hype score (0-10)", "p_dump": "Dump risk (learned)", "market": "Market, last 2 h (avg result %)", "quiet": "Quiet hours (UTC)", "dev_record": "Dev's record (worst devs)", "age": "Coin age (s since launch)", "creator": "Creator's earlier launches",
}
BOT_CONTROLS = PROJECT_ROOT / "data" / "bot_controls.json"
ANALYSIS_DIR = PROJECT_ROOT / "data" / "analysis"
TRAINER_ACTIONS = {
    "evolve": "Evolution runs now: the weakest bots are replaced by mutations of the strongest.",
    "refit": "Refitting the entry models on every closed paper trade.",
    "lessons": "Writing lessons for any new losing trades.",
    "import_wallets": "Importing smart wallets from CabalSpy (needs CABALSPY_API_KEY in .env).",
    "harvest": "Scoring every wallet seen trading for the tracked-wallet list.",
    "write_memory": "Rewriting the shared memory notes in memory/.",
    "review": "The AI is reviewing the bot's numbers and rewriting memory/Playbook.md.",
    "train_now": "Deep training for every bot starts now: they pause, replay every recorded coin, search better rules, refit the models, then trade again.",
    "retrain_models": "Retraining the shared models now (dump risk, win odds, market reading). Bots keep trading and use the new models within seconds.",
    "reset_wallet": "Deep training for every bot, then a fresh paper wallet. Every trade stays in the history.",
}
ANALYSIS_PROMPT = """You are reviewing one paper-trading bot in a Solana pump.fun trading system. Be concrete and brief.

Bot: {bot_id} ({strategy}), generation {generation}. Record: {trades} trades, {wins} won, net {net:+.4f} SOL, profit factor {pf:.2f}, max drawdown {dd:.1f}%.
Entry and exit rules (current values; the allowed range is in brackets):
{rules}

Lessons the system wrote after its losses (newest first):
{lessons}

Recent trades (newest first): opened, coin, result, net SOL, return:
{trades_table}

Entry-model drivers for this strategy (what predicted wins on held-out trades): {drivers}

Write Markdown with exactly these sections:
## What is working
## What is failing
## Rule changes to test
(3 bullet points, each naming one rule from the list above, a new value inside its allowed range, and the evidence)
## Risk
(one line)
If there are fewer than 5 trades, say the sample is too small and keep each section to one line."""
SKIP_LABELS = {
    "skip_holding": "already holds this coin", "skip_concurrency": "too many open positions", "skip_daily_loss": "daily loss limit reached",
    "skip_size": "position would be too small", "skip_paused": "entries are paused", "skip_safe_mode": "safe mode is on",
    "skip_starting": "engine still starting", "skip_venue": "venue not supported yet",
    "skip_cooloff": "cooling off after a losing streak", "skip_bot_paused": "bot paused from the app",
    "skip_benched": "sitting out: its rules lose on the newest coins",
    "skip_match": "paused: a compete match is running",
    "skip_coin_crowded": "enough bots already hold this coin", "skip_pool_full": "the shared wallet is already at its deployment cap", "skip_bot_share": "this bot already uses its share of the wallet",
    "skip_training": "the bot is in a training session", "skip_twin": "a bot with the same strategy took this coin at the same moment", "skip_whale_holder": "rug guard: one wallet holds too much of the supply",
    "skip_holder_group": "rug guard: a group of big wallets could crash the price together", "skip_tested_sale": "rug guard: a big wallet was just testing its sale", "skip_council": "its councilor vetoed the trade", "skip_portion_spent": "the bot used up its wallet portion and goes to training",
}
_CLOSED = ("CLOSED_TP", "CLOSED_SL", "CLOSED_TIME", "CLOSED_ANTIRUG", "CLOSED_MIRROR", "REVERTED_ENTRY")
_OPEN = ("OPEN", "PARTIAL", "AWAITING_PUMPSWAP")
STRATEGY_NAMES = {
    "final_stretch": "Final stretch",
    "wallet_convergence": "Wallet convergence",
    "second_leg": "Second leg",
    "cex_momentum": "CEX momentum",
    "social_scout": "Social scout",
    "launch_ride": "Launch ride",
    "pilot": "AI pilot",
}
EXIT_REASONS = {
    "pre_graduation_tp": "Took profit before graduation",
    "take_initials": "Took the stake back, rest rides",
    "take_profit": "Took profit", "user_stop": "Sold when you stopped the bot", "bot_retired": "Sold: its bot was replaced by evolution",
    "arena_sell": "Sold by its AI (compete mode)",
    "trailing_stop": "Trailing stop",
    "stop_loss": "Stop loss",
    "progress_stop": "Curve fell below entry",
    "stagnation": "Stalled, no progress",
    "max_hold": "Held too long",
    "ride_over": "Ride over, sold on the clock",
    "migrated": "Coin graduated",
    "migrated_hold": "Sold a few minutes after graduation",
    "migrated_late": "Sold late after graduation (engine restart)",
    "dev_sold": "Creator sold",
    "reflex_tested_sale": "A big wallet tested its sale (instant exit)",
    "whale_dump": "Large holder dumped",
    "smart_money_exit": "Tracked wallets sold",
    "tp1": "First take-profit",
    "tp2": "Second take-profit",
    "peak_retest": "Retested prior peak",
    "below_pullback_low": "Broke pullback low",
    "slippage_at_landing": "Price moved past slippage limit",
}


def _finite(value: Any) -> Any:
    """JSON has no Infinity/NaN (a profit factor with no losses is inf): send null instead."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _safe(method: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(method)
    def wrapper(self: DesktopApi, *args: Any, **kwargs: Any) -> Any:
        try:
            return _finite(method(self, *args, **kwargs))
        except Exception as exc:  # the window must never break on one bad read
            return {"error": f"{type(exc).__name__}: {exc}"}

    return wrapper


def isNum_py(value: Any) -> bool:
    return isinstance(value, (int, float)) and value == value


def _fmt_sol(value: Any) -> str:
    try:
        return f"{float(value):+.4f} SOL"
    except (TypeError, ValueError):
        return "0 SOL"


def _sol(lamports: float | int | None) -> float:
    return round(float(lamports or 0) / LAMPORTS, 6)


def _short(mint: str) -> str:
    return f"{mint[:4]}…{mint[-4:]}" if len(mint) > 10 else mint


def _downsample(points: list[list[float]], limit: int) -> list[list[float]]:
    if len(points) <= limit:
        return points
    step = len(points) / limit
    picked = [points[int(i * step)] for i in range(limit - 1)]
    picked.append(points[-1])
    return picked


def _exit_label(reason: str | None) -> str:
    if not reason:
        return ""
    if reason.startswith("reflex_dev_sell"):
        return "Creator sold (instant exit)"
    if reason.startswith("reflex_whale_sell"):
        return "Large sell detected (instant exit)"
    if reason.startswith("reflex_holder"):
        return "Rug guard: one wallet gathered the supply (instant exit)"
    return EXIT_REASONS.get(reason, reason.replace("_", " ").capitalize())


ARENA_DEFAULTS_PATH = PROJECT_ROOT / "data" / "arena" / "defaults.json"  # the compete settings the Start buttons use
OVERVIEW_VIEW_PATH = PROJECT_ROOT / "data" / "overview_view.json"
# how a closed trade ended, grouped for the per-bot breakdown on the Overview (first matching prefix wins)
EXIT_GROUPS = (("Graduated", ("migrated", "pre_graduation_tp", "take_initials")), ("Stop loss", ("stop_loss",)),
               ("Panic sell on one big sell", ("reflex_whale", "whale_dump")), ("Creator sold", ("reflex_dev_sell", "dev_sold")),
               ("A big wallet tested its sale", ("reflex_tested_sale",)),
               ("Stalled", ("stagnation",)), ("Curve fell", ("progress_stop",)), ("Trailing stop", ("trailing_stop",)), ("Time limit", ("max_hold", "ride_over")))


def _exit_group(reason: str | None) -> str:
    r = str(reason or "")
    return next((label for label, keys in EXIT_GROUPS if any(r.startswith(k) for k in keys)), "Other")  # where the Overview starts counting, and the saved earlier periods

class DesktopApi:
    def __init__(self) -> None:
        self._settings = get_settings()
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._bus: Bus | None = None
        self._bus_key: tuple[int, float] | None = None
        self._radar_files: list[Any] = []  # the crash radar's files when they were last read...
        self._radar_facts: dict[str, Any] = {}  # ...and what they said
        self._pilot_files: list[Any] = []  # the same for the AI pilot
        self._pilot_facts: dict[str, Any] = {}

    # ------------------------------------------------------------------ plumbing

    def _db(self) -> sqlite3.Connection | None:
        path = self._settings.db_path
        if self._conn is None:
            if not path.exists():
                init_db(path)  # first launch before the bot ever ran: an empty, valid ledger
            self._conn = open_reader(path)
        return self._conn

    def _q(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._db()
            if conn is None:
                return []
            try:
                return [dict(r) for r in conn.execute(sql, params).fetchall()]
            except sqlite3.OperationalError:
                self._conn = None  # schema changed underneath (migration): reopen next time
                return []

    def _runtime(self) -> dict[str, Any] | None:
        runtime = read_json(RUNTIME_FILE)
        if not runtime:
            return None
        pid = int(runtime.get("pid", 0))
        try:
            if pid and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower():
                return runtime
        except psutil.Error:
            return None
        return None

    def _attached(self) -> Bus | None:
        runtime = self._runtime()
        with self._lock:
            key = (int(runtime["pid"]), float(runtime["started"])) if runtime else None
            if key != self._bus_key:
                if self._bus is not None:
                    try:
                        self._bus.close()
                    except Exception:
                        pass
                self._bus, self._bus_key = None, None
                if runtime is not None:
                    try:
                        self._bus = Bus.attach(layout_from_dict(runtime["layout"]))
                        self._bus_key = key
                    except (FileNotFoundError, OSError, KeyError, RuntimeError):
                        self._bus = None
            return self._bus

    def _symbols(self, mints: list[str]) -> dict[str, dict[str, str]]:
        if not mints:
            return {}
        out: dict[str, dict[str, str]] = {}
        for start in range(0, len(mints), 500):
            chunk = mints[start : start + 500]
            rows = self._q(f"SELECT mint_address, symbol, name FROM token_audit_cache WHERE mint_address IN ({','.join('?' * len(chunk))})", tuple(chunk))
            out.update({r["mint_address"]: {"symbol": r["symbol"] or "", "name": r["name"] or ""} for r in rows})
        return out

    # ------------------------------------------------------------------ status & controls

    @_safe
    def status(self) -> dict[str, Any]:
        runtime = self._runtime()
        bus = self._attached()
        engine = read_status("engine") or {}
        open_count = self._q(f"SELECT COUNT(*) AS n FROM positions_ledger WHERE status IN ({','.join('?' * len(_OPEN))})", _OPEN)
        alerts = self._q("SELECT COUNT(*) AS n FROM alerts WHERE ts_ms > ?", (int((time.time() - 86400) * 1000),))
        bots = self._q("SELECT COUNT(*) AS n FROM bot_genomes WHERE is_alive = 1")
        coins = sum(1 for _ in bus.table.iter_live()) if bus is not None else 0
        radar = self._this_run("radar", runtime)
        processes_ok = 0
        processes_total = 0
        if bus is not None:
            now_ns = time.time_ns()
            for role, (pid, beat, _restarts) in bus.counters.heartbeats().items():
                if pid:
                    processes_total += 1
                    processes_ok += int(beat > 0 and (now_ns - beat) / 1e9 < 30)
        return {
            "running": runtime is not None,
            "pid": runtime.get("pid") if runtime else None,
            "uptime_s": time.time() - float(runtime["started"]) if runtime else 0,
            "paused": PAUSE_FLAG.exists(),
            "safe_mode": bool(engine.get("safe_mode")) and runtime is not None,
            "safe_reason": engine.get("safe_reason", ""),
            "mode": self._settings.mode,
            "sol_usd": (read_status("market") or {}).get("sol_usd") if runtime is not None else None,
            "market": self._market_reading() if runtime is not None else None,
            "evolve_hour_utc": 7,
            "compete": self._compete_summary() if runtime is not None else None,
            "processes_ok": processes_ok,
            "processes_total": processes_total,
            "counts": {
                "bots": bots[0]["n"] if bots else 0,
                "trades": open_count[0]["n"] if open_count else 0,
                "coins": coins,
                "radar": radar.get("ringing", 0) if radar.get("age_s", 0) < RADAR_OLD_S else 0,
                "alerts": alerts[0]["n"] if alerts else 0,
            },
        }

    @_safe
    def control(self, action: str) -> dict[str, Any]:
        if action == "start":
            if self._runtime() is not None:
                return {"ok": True, "message": "Already running."}
            STOP_FLAG.unlink(missing_ok=True)
            USER_STOPPED_FLAG.unlink(missing_ok=True)
            pythonw = Path(sys.executable).with_name("pythonw.exe")
            executable = str(pythonw if pythonw.exists() else Path(sys.executable))
            flags = 0
            if os.name == "nt":
                flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            subprocess.Popen(
                [executable, str(PROJECT_ROOT / "main.py"), "--no-ui"], cwd=str(PROJECT_ROOT), creationflags=flags, close_fds=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return {"ok": True, "message": "Starting. Processes come up within a few seconds."}
        if action == "stop":
            if self._runtime() is None:
                return {"ok": True, "message": "Not running."}
            bus = self._attached()
            if bus is not None:  # the engine sells the open paper trades, then stops the bot itself
                publish(bus.commands["ui"], MsgKind.ACTION, {"action": "close_all_then_stop", "ts": time.time()})

                def fallback() -> None:  # if the engine cannot (hung, crashed), stop anyway after a minute
                    time.sleep(60)
                    if self._runtime() is not None:
                        USER_STOPPED_FLAG.touch()
                        STOP_FLAG.touch()

                threading.Thread(target=fallback, name="stop-fallback", daemon=True).start()
                return {"ok": True, "message": "Selling open trades, then stopping (within a minute)."}
            STOP_FLAG.touch()
            USER_STOPPED_FLAG.touch()
            return {"ok": True, "message": "Stopping."}
        if action in ("pause", "resume"):
            if action == "pause":
                PAUSE_FLAG.touch()
            else:
                PAUSE_FLAG.unlink(missing_ok=True)
            bus = self._attached()
            if bus is not None:
                publish(bus.commands["ui"], MsgKind.PAUSE if action == "pause" else MsgKind.RESUME, {"ts": time.time(), "source": "desktop app"})
            return {"ok": True, "message": "New entries paused. Open positions are still managed." if action == "pause" else "New entries resumed."}
        return {"ok": False, "message": f"Unknown action {action}"}

    @_safe
    def open_link(self, kind: str, mint: str) -> dict[str, Any]:
        """Open a coin on a known explorer in the default browser (only fixed URL patterns, only valid mints)."""
        import webbrowser

        Pubkey.from_string(mint)  # raises on anything that is not a public key
        urls = {"pumpfun": f"https://pump.fun/coin/{mint}", "solscan": f"https://solscan.io/token/{mint}",
                "dexscreener": f"https://dexscreener.com/solana/{mint}"}
        if kind not in urls:
            return {"ok": False}
        webbrowser.open(urls[kind])
        return {"ok": True}

    @_safe
    def open_folder(self, which: str) -> dict[str, Any]:
        folders = {"logs": LOG_DIR, "data": PROJECT_ROOT / "data", "backups": PROJECT_ROOT / "data" / "backups", "memory": PROJECT_ROOT / "memory",
                   "training": PROJECT_ROOT / "memory" / "Training"}
        folder = folders.get(which)
        if folder is None:
            return {"ok": False}
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)  # type: ignore[attr-defined]  # Windows only, like the app
        return {"ok": True}

    # ------------------------------------------------------------------ actions & bot controls

    @_safe
    def arena(self, light: bool = False) -> dict[str, Any]:
        """The Compete view: the running (or last) match, every competitor's full reasoning, rewards and penalties, history.
        ``light``: only what the compete banner and the start controls need (Overview and Bots refresh every few seconds)."""
        status = read_status("arena") or {}
        match_id = status.get("match_id")
        if not match_id:
            last = self._q("SELECT match_id FROM arena_matches ORDER BY started_ts DESC LIMIT 1")
            match_id = last[0]["match_id"] if last else None
        thoughts = []
        if match_id and not light:
            for r in self._q("SELECT bot_id, ts, model, thinking, actions_json, context_json FROM arena_thoughts WHERE match_id = ? ORDER BY ts DESC LIMIT 80", (match_id,)):
                acts = orjson.loads(r["actions_json"] or "{}")
                thoughts.append({"bot_id": r["bot_id"], "ts": r["ts"], "model": r["model"], "thinking": r["thinking"], "orders": acts.get("orders") or [],
                                 "refused": acts.get("refused") or [], "context": orjson.loads(r["context_json"] or "{}")})
        history = []
        for r in self._q("SELECT match_id, started_ts, ends_ts, ended_ts, status, config_json, result_json FROM arena_matches ORDER BY started_ts DESC LIMIT ?",
                         (1 if light else 12,)):
            result = orjson.loads(r["result_json"] or "{}")
            ranking = result.get("ranking") or []
            history.append({"match_id": r["match_id"], "started": r["started_ts"], "ended": r["ended_ts"], "status": r["status"],
                            "winner": ranking[0]["bot_id"] if ranking and r["status"] == "finished" else "", "ranking": ranking,
                            "config": orjson.loads(r["config_json"] or "{}")})
        bots = []
        for r in self._q("""SELECT g.bot_id, COUNT(p.position_id) AS trades, COALESCE(SUM(p.net_realized_pnl_lamports), 0) AS net,
                                   SUM(p.net_realized_pnl_lamports > 0) AS won
                            FROM bot_genomes g LEFT JOIN positions_ledger p ON p.bot_id = g.bot_id AND p.closed_ts_ms >= ? AND p.status != 'REVERTED_ENTRY'
                            WHERE g.is_alive = 1 AND g.strategy_type = 'final_stretch' GROUP BY g.bot_id ORDER BY net DESC""", (int((time.time() - 86400) * 1000),)):
            bots.append({"bot_id": r["bot_id"], "trades": int(r["trades"] or 0), "won": int(r["won"] or 0), "net_sol": _sol(r["net"])})
        shared = {}
        try:
            shared = orjson.loads((PROJECT_ROOT / "data" / "arena" / "shared_memory.json").read_bytes())
        except (OSError, ValueError):
            shared = {}
        ai_ready = bool(self._settings.groq_api_key.get_secret_value() or self._settings.gemini_api_key.get_secret_value()
                        or self._settings.anthropic_api_key.get_secret_value() or self._settings.hype_llm_enabled)
        age = time.time() - float(status.get("ts") or 0)
        if status.get("active") and age > 30:  # the bot stopped mid-match: the status file is stale, nothing is running
            status = {**status, "active": False}
        return {"running": self._runtime() is not None, "status": status, "match_id": match_id, "thoughts": thoughts, "history": history, "bots": bots,
                "shared": shared, "ai_ready": ai_ready, "status_age_s": age, "defaults": self._arena_defaults(bots)}

    def _compete_summary(self) -> dict[str, Any] | None:
        """The running match in a few fields (None when no match runs or its status is stale)."""
        st = read_status("arena") or {}
        if not st.get("active") or time.time() - float(st.get("ts") or 0) > 30:
            return None
        board = st.get("leaderboard") or []
        leader = board[0] if board else {}
        return {"active": True, "match_id": st.get("match_id"), "ends": st.get("ends"), "bots": (st.get("config") or {}).get("bots") or [],
                "leader": leader.get("bot_id"), "leader_score": leader.get("score"), "deep": (st.get("config") or {}).get("deep", True)}

    @staticmethod
    def _clean_arena_config(config: Any) -> tuple[dict[str, Any], str]:
        """Match settings from the app, checked (the trainer clamps them again)."""
        if not isinstance(config, dict):
            return {}, "Nothing to start."
        bots = list(dict.fromkeys(str(b) for b in (config.get("bots") or []) if str(b).startswith("Bot_")))[:4]
        if len(bots) < 2:
            return {}, "Pick 2 to 4 bots to compete."
        clean: dict[str, Any] = {"bots": bots}
        for key, lo, hi in (("duration_h", 0.05, 24.0), ("stake_sol", 0.2, 5.0), ("max_trade_sol", 0.08, 0.25), ("think_every_s", 20.0, 600.0)):
            try:
                value = float(config.get(key))
            except (TypeError, ValueError):
                continue
            if value == value:
                clean[key] = min(max(value, lo), hi)
        clean["deep"] = bool(config.get("deep", True))
        return clean, ""

    def _arena_defaults(self, bots: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """The saved match settings (the last ones used or saved), else the three best bots of the last 24 h for 30 minutes."""
        try:
            saved = orjson.loads(ARENA_DEFAULTS_PATH.read_bytes())
        except (OSError, ValueError):
            saved = {}
        clean, _ = self._clean_arena_config(saved) if saved else ({}, "")
        best = [b["bot_id"] for b in (bots or [])][:3]
        if clean and bots is not None:  # evolution retires bots: keep the saved picks that still exist, fill up with the best
            alive = {b["bot_id"] for b in bots}
            picks = [b for b in clean["bots"] if b in alive]
            clean["bots"] = (picks + [b for b in best if b not in picks])[: max(2, len(picks))] if len(picks) < 2 else picks
        if clean and len(clean.get("bots") or []) >= 2:
            return {"duration_h": 0.5, "stake_sol": 0.5, "max_trade_sol": 0.1, "think_every_s": 45.0, **clean}
        return {"bots": best, "duration_h": 0.5, "stake_sol": 0.5, "max_trade_sol": 0.1, "think_every_s": 45.0, "deep": True}

    @staticmethod
    def _overview_view() -> dict[str, Any]:
        try:
            data = orjson.loads(OVERVIEW_VIEW_PATH.read_bytes())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _overview_since(self) -> int:
        return int(self._overview_view().get("since_ms") or 0)

    @_safe
    def overview_periods(self) -> dict[str, Any]:
        """The Settings view: where the Overview starts counting and every earlier period saved by a clear."""
        view = self._overview_view()
        return {"since_ms": int(view.get("since_ms") or 0), "history": list(reversed(view.get("history") or []))}

    @_safe
    def overview_clear(self) -> dict[str, Any]:
        """Start the Overview from zero. Nothing is deleted: the period so far is saved to the history, and Revert brings it back.
        Trades, bots, training and the paper wallet are untouched; only what the Overview counts changes."""
        view = self._overview_view()
        before = int(view.get("since_ms") or 0)
        ov = self.overview()
        if "error" in ov:
            return {"ok": False, "message": ov["error"]}
        now_ms = int(time.time() * 1000)
        first = self._q("SELECT MIN(closed_ts_ms) AS t FROM positions_ledger WHERE closed_ts_ms IS NOT NULL AND closed_ts_ms >= ?", (before,))
        period = {"saved_ms": now_ms, "since_before_ms": before, "from_ms": int((first[0]["t"] if first else None) or before or now_ms), "to_ms": now_ms,
                  "total_sol": ov.get("total_sol"), "closed_trades": ov.get("closed_trades"), "win_rate": ov.get("win_rate")}
        view["history"] = (view.get("history") or []) + [period]
        view["since_ms"] = now_ms
        OVERVIEW_VIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
        OVERVIEW_VIEW_PATH.write_bytes(orjson.dumps(view))
        return {"ok": True, "message": f"Overview cleared: {_fmt_sol(period['total_sol'])} over {period['closed_trades']} trades saved to the history. "
                                       "Revert brings it back."}

    @_safe
    def overview_revert(self) -> dict[str, Any]:
        """Undo the last clear: the Overview counts from where it did before."""
        view = self._overview_view()
        history = view.get("history") or []
        if not history:
            return {"ok": False, "message": "Nothing to revert: the Overview was never cleared."}
        last = history.pop()
        view["history"] = history
        view["since_ms"] = int(last.get("since_before_ms") or 0)
        OVERVIEW_VIEW_PATH.write_bytes(orjson.dumps(view))
        return {"ok": True, "message": "Last clear reverted: the Overview counts from where it did before."}

    @_safe
    def set_arena_defaults(self, config: dict[str, Any]) -> dict[str, Any]:
        """Save the compete settings the Start buttons use (Bots and Overview)."""
        clean, problem = self._clean_arena_config(config)
        if problem:
            return {"ok": False, "message": problem}
        ARENA_DEFAULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARENA_DEFAULTS_PATH.write_bytes(orjson.dumps(clean))
        return {"ok": True, "message": "Compete settings saved.", "defaults": clean}

    @_safe
    def arena_start(self, config: dict[str, Any]) -> dict[str, Any]:
        """Start a compete match (the trainer checks everything again before it begins). The settings become the saved defaults."""
        bus = self._attached()
        if bus is None:
            return {"ok": False, "message": "Start the bot first; matches run inside it."}
        clean, problem = self._clean_arena_config(config)
        if problem:
            return {"ok": False, "message": problem}
        with contextlib.suppress(OSError):
            ARENA_DEFAULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            ARENA_DEFAULTS_PATH.write_bytes(orjson.dumps(clean))
        publish(bus.commands["ui"], MsgKind.ACTION, {"action": "arena_start", "config": clean, "ts": time.time()})
        return {"ok": True, "message": "Starting the match: training and the helpers pause, and the competitors start thinking within a minute."}

    @_safe
    def arena_stop(self) -> dict[str, Any]:
        bus = self._attached()
        if bus is None:
            return {"ok": False, "message": "The bot is not running."}
        publish(bus.commands["ui"], MsgKind.ACTION, {"action": "arena_stop", "ts": time.time()})
        return {"ok": True, "message": "Stopping the match: no winner is crowned, training and the helpers resume."}

    @_safe
    def quick_settings(self) -> dict[str, Any]:
        """The Settings view: every quick switch with its explanation and current value."""
        from ipc import quick_settings as quick

        return {"settings": quick.describe(), "running": self._runtime() is not None}

    @_safe
    def set_quick_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        """Save from the Settings view. Values are range-checked; the running bot picks them up within seconds."""
        from ipc import quick_settings as quick

        if not isinstance(values, dict):
            return {"ok": False, "message": "Nothing to save."}
        saved = quick.save(values)
        return {"ok": True, "message": "Saved. The running bot uses the new settings within a few seconds.", "values": saved}

    @_safe
    def action(self, name: str) -> dict[str, Any]:
        """A button: ask the trainer to do something now. The result lands in the Thinking log."""
        if name not in TRAINER_ACTIONS:
            return {"ok": False, "message": f"Unknown action {name}"}
        bus = self._attached()
        if bus is None:
            return {"ok": False, "message": "Start the bot first; the trainer runs inside it."}
        publish(bus.commands["ui"], MsgKind.ACTION, {"action": name, "ts": time.time()})
        return {"ok": True, "message": TRAINER_ACTIONS[name] + " The result shows up in Thinking."}

    @staticmethod
    def _bot_controls() -> dict[str, Any]:
        try:
            return orjson.loads(BOT_CONTROLS.read_bytes())
        except (OSError, ValueError):
            return {}

    @_safe
    def bot_control(self, bot_id: str, pause: bool) -> dict[str, Any]:
        controls = self._bot_controls()
        controls[bot_id] = {"paused": bool(pause), "ts": time.time()}
        BOT_CONTROLS.parent.mkdir(parents=True, exist_ok=True)
        BOT_CONTROLS.write_bytes(orjson.dumps(controls, option=orjson.OPT_INDENT_2))
        bus = self._attached()
        if bus is not None:
            publish(bus.commands["ui"], MsgKind.ACTION, {"action": "bot_pause" if pause else "bot_resume", "bot_id": bot_id, "ts": time.time()})
        return {"ok": True, "message": f"{bot_id} paused: it takes no new entries and still manages open positions." if pause
                else f"{bot_id} resumed."}

    @_safe
    def analyze_bot(self, bot_id: str) -> dict[str, Any]:
        """Ask the smartest configured AI (Claude, then Gemini, then Groq) to review one bot. Takes 5-60 s."""
        import asyncio

        from brain.llm import AIRouter
        from strategies.params import specs
        from trainer.learning import EntryModel

        rows = self._q("SELECT * FROM bot_genomes WHERE bot_id = ?", (bot_id,))
        if not rows:
            return {"error": "unknown bot"}
        r = rows[0]
        params = orjson.loads(r["params_json"])
        space = specs(r["strategy_type"]) if r["strategy_type"] in ("final_stretch", "wallet_convergence", "second_leg", "cex_momentum", "launch_ride", "pilot") else {}
        rules = "\n".join(f"- {k} = {v}" + (f" [{space[k].low}..{space[k].high}]" if k in space and space[k].kind != "bool" else "") for k, v in params.items())
        lessons = [x["title"] for x in self._q("SELECT title FROM decisions WHERE kind = 'lesson' AND bot_id = ? ORDER BY ts_ms DESC LIMIT 10", (bot_id,))]
        trades = self._trade_rows("WHERE p.bot_id = ?", (bot_id,), 20)
        table = "\n".join(f"- {time.strftime('%m-%d %H:%M', time.localtime(t['opened'] / 1000))} {t['symbol']} {t['exit_reason'] or t['status']} "
                          f"{(t['net_sol'] or 0):+.4f} {(t['roi'] or 0):+.1f}%" for t in trades) or "- none yet"
        model = EntryModel.load(r["strategy_type"])
        drivers = ", ".join(f"{k} ({'helps' if w > 0 else 'hurts'})" for k, w in model.top_drivers(4)) if model else "not trained yet"
        prompt = ANALYSIS_PROMPT.format(bot_id=bot_id, strategy=STRATEGY_NAMES.get(r["strategy_type"], r["strategy_type"]), generation=r["generation"],
                                        trades=r["total_trades"], wins=r["winning_trades"], net=_sol(r["net_pnl_lamports"]), pf=float(r["profit_factor"] or 0),
                                        dd=float(r["max_drawdown_pct"] or 0), rules=rules, lessons="\n".join(f"- {x}" for x in lessons) or "- none yet",
                                        trades_table=table, drivers=drivers)

        async def run() -> tuple[str | None, str]:
            router = AIRouter.from_settings(self._settings)
            try:
                text = await router.generate(prompt, want_json=False, max_tokens=1500, smart=True)
                return text, router.model
            finally:
                await router.aclose()

        text, used = asyncio.run(run())
        if not text:
            return {"error": "no AI provider answered (check the keys in .env and Health > AI)"}
        ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
        stamped = f"_{time.strftime('%Y-%m-%d %H:%M')} · {used}_\n\n{text.strip()}"
        (ANALYSIS_DIR / f"{bot_id}.md").write_text(stamped, encoding="utf-8")
        return {"ok": True, "text": text.strip(), "model": used, "ts": time.time()}

    # ------------------------------------------------------------------ terminal: every process and AI, live

    _LOG_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3}) (\S+) (\S+) (\w+) (.*)$")

    @staticmethod
    def _category(proc: str, level: str, text: str) -> str:
        if level in ("WARNING", "ERROR", "CRITICAL"):
            return "problem"
        if text.startswith(("AI ", "Hype ")):
            return "ai"
        if text.startswith(("ENTRY", "CLOSE", "SIGNAL")) or "Discovered" in text:
            return "trade"
        return "system"

    @_safe
    def terminal(self, reset: bool = False) -> dict[str, Any]:
        """New lines since the last call: every process log (feeds, signal workers, engine, trainer, brain/AI) plus the bot's
        decisions. The first call returns the recent tail."""
        state = self.__dict__.setdefault("_term", {"offsets": {}, "last_decision": None})
        if reset:
            state["offsets"], state["last_decision"] = {}, None
        lines: list[dict[str, Any]] = []
        for path in sorted(LOG_DIR.glob("*.log")):
            if path.stem == "desktop":
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            offset = state["offsets"].get(str(path))
            if offset is None or offset > size:
                offset = max(0, size - 6000)
            if size > offset:
                with path.open("rb") as handle:
                    handle.seek(offset)
                    chunk = handle.read(min(size - offset, 400_000)).decode("utf-8", errors="replace")
                    state["offsets"][str(path)] = offset + len(chunk.encode("utf-8", errors="replace"))
                for raw in chunk.splitlines():
                    m = self._LOG_LINE.match(raw)
                    if not m:
                        continue
                    day, ms, proc, _logger, level, text = m.groups()
                    t = time.mktime(time.strptime(day, "%Y-%m-%d %H:%M:%S")) * 1000 + int(ms)
                    lines.append({"t": t, "src": proc, "level": level, "cat": self._category(proc, level, text), "text": text[:400]})
            else:
                state["offsets"][str(path)] = offset
        if state["last_decision"] is None:
            last = self._q("SELECT MAX(decision_id) AS m FROM decisions")
            state["last_decision"] = max(0, int((last[0]["m"] if last else 0) or 0) - 40)
        rows = self._q("SELECT decision_id, ts_ms, source, kind, mint, bot_id, title, body_json FROM decisions WHERE decision_id > ? ORDER BY decision_id LIMIT 300",
                       (state["last_decision"],))
        if rows:
            state["last_decision"] = rows[-1]["decision_id"]
            names = self._symbols(list({r["mint"] for r in rows if r["mint"]}))
            strategies = self._bot_strategies()
            for r in rows:
                e = self._decision_event(r, names, strategies)
                cat = {"check": "check", "signal": "trade", "skip": "check", "lesson": "ai", "model": "ai", "cooloff": "trade", "action": "system",
                       "training": "ai"}.get(r["kind"], "system")
                text = e.get("title", "") + (f". {e['detail']}" if e.get("detail") else "")
                lines.append({"t": r["ts_ms"], "src": r["source"], "level": "INFO", "cat": cat, "text": text[:400]})
        lines.sort(key=lambda x: x["t"])
        return {"lines": lines[-500:]}

    # ------------------------------------------------------------------ wallet: the shared paper money

    @_safe
    def wallet(self) -> dict[str, Any]:
        engine = read_status("engine") or {}
        pool = engine.get("pool") or {}
        start = float(self._settings.paper_pool_sol)
        if not pool:
            closed = self._q("SELECT COALESCE(SUM(net_realized_pnl_lamports), 0) AS net FROM positions_ledger WHERE closed_ts_ms IS NOT NULL")
            equity = int(start * 1e9) + int(closed[0]["net"] if closed else 0)
            pool = {"equity": equity, "committed": 0, "available": equity, "cap": int(equity * self._settings.pool_max_exposure_pct / 100)}
        positions = engine.get("positions") or []
        params = {r["bot_id"]: orjson.loads(r["params_json"]) for r in self._q("SELECT bot_id, params_json FROM bot_genomes")}
        names = self._symbols([x["mint"] for x in positions])
        rows, unrealized = [], 0
        for x in positions:
            prm = params.get(x["bot"], {})
            cost, mark, realized, high = int(x["cost"]), int(x.get("mark") or 0), int(x.get("realized") or 0), int(x.get("high_water") or 0)
            pnl = realized + mark - cost
            unrealized += pnl
            sl, trail = float(prm.get("stop_loss_pct", 0) or 0), float(prm.get("trailing_stop_pct", 0) or 0)
            take = (f"sell {float(prm['partial_exit_fraction']) * 100:.0f}% at {float(prm['partial_exit_progress']):.1f}% curve" if "partial_exit_progress" in prm
                    else f"+{float(prm['tp1_pct']):.0f}%" if "tp1_pct" in prm else "")
            rows.append({
                "id": x["id"], "bot_id": x["bot"], "mint": x["mint"], "symbol": names.get(x["mint"], {}).get("symbol") or _short(x["mint"]),
                "cost_sol": _sol(cost), "value_sol": _sol(realized + mark), "pnl_sol": _sol(pnl), "pnl_pct": (100.0 * pnl / cost) if cost else None,
                "stop_sol": _sol(cost * (1 - sl / 100.0)) if sl else None, "stop_pct": sl or None,
                "trail_sol": _sol(high * (1 - trail / 100.0)) if trail and high else None, "trail_pct": trail or None,
                "take": take, "held_s": time.time() - float(x.get("opened") or time.time()), "status": x.get("status"), "migrated": bool(x.get("migrated")),
                "entry_progress": x.get("entry_progress"),
            })
        rows.sort(key=lambda r: r["held_s"])
        per_bot: dict[str, float] = {}
        for r in rows:
            per_bot[r["bot_id"]] = per_bot.get(r["bot_id"], 0.0) + r["cost_sol"]
        equity = int(pool.get("equity", 0))
        ledger = read_status("training") or {}
        epoch = (engine.get("pool") or {}).get("epoch") or (ledger.get("wallet") or {}).get("epoch") or 1
        start = _sol(pool.get("start")) if pool.get("start") else start
        portions = []
        for bot_id, x in sorted((engine.get("portions") or {}).items()):
            if not x.get("committed") and int(x.get("balance") or 0) == int(x.get("size") or 0) and not x.get("training") and not x.get("benched"):
                continue  # untouched portion: nothing to show
            portions.append({"bot_id": bot_id, "size_sol": _sol(x.get("size")), "balance_sol": _sol(x.get("balance")), "free_sol": _sol(x.get("free")),
                             "committed_sol": _sol(x.get("committed")), "training": bool(x.get("training")), "benched": bool(x.get("benched"))})
        return {
            "epoch": epoch, "wallet_training": bool(engine.get("wallet_training")), "portions": portions,
            "portion_sol": self._settings.bot_portion_sol, "reset_below_pct": self._settings.wallet_reset_below_pct,
            "start_sol": start, "equity_sol": _sol(equity), "committed_sol": _sol(pool.get("committed")), "available_sol": _sol(pool.get("available")),
            "cap_sol": _sol(pool.get("cap")), "unrealized_sol": _sol(unrealized), "exposure_pct": (100.0 * int(pool.get("committed", 0)) / equity) if equity else 0.0,
            "rules": {"min_trade": self._settings.min_position_sol, "max_trade": self._settings.max_position_sol,
                      "pool_cap_pct": self._settings.pool_max_exposure_pct, "bot_cap_pct": self._settings.bot_max_exposure_pct,
                      "portion_sol": self._settings.bot_portion_sol, "max_bots_per_coin": self._settings.max_bots_per_coin,
                      "daily_loss_sol": self._settings.daily_loss_limit_sol, "max_open_per_bot": self._settings.max_concurrent_positions},
            "positions": rows, "per_bot": sorted(per_bot.items(), key=lambda kv: kv[1], reverse=True), "running": self._runtime() is not None,
        }

    # ------------------------------------------------------------------ the team: every job, who does it, how they are doing

    @_safe
    def team(self) -> dict[str, Any]:
        from strategies import council

        scores = council.load_scores()
        engine = read_status("engine") or {}
        social = (read_status("social") or {}).get("sites") or {}
        training = read_status("training") or {}
        ledger_round = int(((engine.get("pool") or {}).get("epoch")) or 1)
        round_since = int(((training.get("wallet") or {}).get("since_ms")) or 0)
        bots = self._q("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 ORDER BY bot_id")
        results = {r["bot_id"]: r for r in self._q(
            "SELECT bot_id, COUNT(*) AS n, SUM(net_realized_pnl_lamports > 0) AS won, SUM(net_realized_pnl_lamports) AS net FROM positions_ledger "
            "WHERE closed_ts_ms >= ? AND status != 'REVERTED_ENTRY' GROUP BY bot_id", (round_since,))}
        styles = {"final_stretch": "Late snipers (Final stretch)", "wallet_convergence": "Wallet copiers", "social_scout": "Social snipers", "launch_ride": "Launch riders", "pilot": "AI pilots"}
        snipers: dict[str, list[dict[str, Any]]] = {}
        for b in bots:
            params = orjson.loads(b["params_json"])
            style = styles.get(b["strategy_type"], "Not built")
            if b["strategy_type"] == "final_stretch" and float(params.get("entry_progress_min", 99)) < 70:
                style = "Early snipers (early birds)"
            r = results.get(b["bot_id"])
            snipers.setdefault(style, []).append({"bot_id": b["bot_id"], "councilor": council.COUNCILORS.get(int(params.get("councilor", 0) or 0), "none"),
                                                  "trades": int(r["n"]) if r else 0, "won": int(r["won"] or 0) if r else 0,
                                                  "net_sol": _sol(r["net"]) if r else 0.0})
        def agent_row(agent: str, info: str) -> dict[str, Any]:
            s = scores.get(agent) or {}
            return {"agent": agent, "info": info, "judged": int(s.get("labelled", 0) or 0), "accuracy": s.get("accuracy"),
                    "approve": int(s.get("approve", 0) or 0), "veto": int(s.get("veto", 0) or 0)}

        specialists = [{"job": key, "title": job["title"], "question": job["question"],
                        "agents": [agent_row(a, council.AGENT_INFO.get(a, "")) for a in job["agents"]]} for key, job in council.JOBS.items()]
        councilors = []
        for code, name in council.COUNCILORS.items():
            members = [s["bot_id"] for group in snipers.values() for s in group if s["councilor"] == name]
            row = agent_row(f"councilor_{name}", council.COUNCILOR_INFO.get(name, "")) if code else {"agent": "none", "info": council.COUNCILOR_INFO["none"]}
            councilors.append({**row, "name": name, "bots": members})
        recent = []
        try:
            rows = self._q("SELECT ts, mint, progress, votes_json, decisions_json, outcome FROM council_votes ORDER BY ts DESC LIMIT 8")
        except Exception:
            rows = []
        names = self._symbols([r["mint"] for r in rows])
        for r in rows:
            votes = orjson.loads(r["votes_json"] or "{}")
            recent.append({"ts": r["ts"] * 1000, "symbol": names.get(r["mint"], {}).get("symbol") or _short(r["mint"]), "progress": r["progress"],
                           "approve": [a for a, v in votes.items() if v and v[0] > 0], "veto": [[a, v[1] if len(v) > 1 else ""] for a, v in votes.items() if v and v[0] < 0],
                           "decisions": orjson.loads(r["decisions_json"] or "{}"), "outcome": r["outcome"]})
        stats = engine.get("stats") or {}
        exits = self._q("SELECT exit_reason, COUNT(*) AS n FROM positions_ledger WHERE closed_ts_ms >= ? GROUP BY exit_reason ORDER BY n DESC LIMIT 5",
                        (int((time.time() - 86_400) * 1000),))
        sessions_today = [h for h in training.get("history") or [] if float(h.get("started") or 0) >= time.time() - 86_400]
        vault = PROJECT_ROOT / "memory"
        notes = sorted(vault.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True) if vault.exists() else []
        wallets = (read_status("market") or {}).get("tracked_wallets")
        brain = read_status("brain") or {}
        arena_status = read_status("arena") or {}
        in_match = bool(arena_status.get("active"))
        regime = read_status("regime") or {}
        try:
            shared_mem = orjson.loads((PROJECT_ROOT / "data" / "arena" / "shared_memory.json").read_bytes())
        except (OSError, ValueError):
            shared_mem = {}
        from trainer.replay import RESEARCH_SEEDS

        paused = "paused: a compete match is running"
        regime_text = (f"{regime.get('label')} market: coins of the last 2 h averaged {regime.get('roi'):+.1f}% ({regime.get('coins')} coins)"
                       if isNum_py(regime.get("roi")) and time.time() - float(regime.get("ts") or 0) < 900 else "no fresh reading")
        champions = shared_mem.get("champions") or []
        other = [
            {"job": "Market analyst", "what": "reads how the coins of the last 2 hours fared (hot or cold) for the cold-market brake",
             "status": paused if in_match else regime_text},
            {"job": "Researcher", "what": "turns research into lessons that every training session tries first; they stay only if they win on unseen coins",
             "status": f"{len(RESEARCH_SEEDS)} lessons, {len(shared_mem.get('methods') or [])} methods proven in matches"},
            {"job": "Referee", "what": "runs compete matches: the clock, scores, rewards and penalties, and the gate to the shared memory",
             "status": (f"match {arena_status.get('match_id')} running" if in_match else
                        f"last champion: {champions[-1]['bot_id']} (match {champions[-1]['match']})" if champions else "no match finished yet")},
            {"job": "Scouts", "what": "read your Telegram channels and DEX Screener in the background; every coin posted becomes a lead (never a buy)",
             "status": paused if in_match else ", ".join(f"{site}: {int(v.get('posts', 0))} posts" for site, v in social.items()) or "feeds off"},
            {"job": "Whale watcher", "what": "scores every wallet seen trading and keeps the smart ones on the watch list",
             "status": paused if in_match else f"{wallets} smart wallets watched" if wallets is not None else "starting"},
            {"job": "Brain", "what": "reads market buzz, mentions and RugCheck, asks the AI whether posts look organic or shilled",
             "status": f"{int((brain.get('stats') or {}).get('scored', 0))} coins scored, {int((brain.get('stats') or {}).get('leads', 0))} leads sent"},
            {"job": "Sentinels", "what": "watch every open position each tick: panic sells on big dumps, stops, trailing stops, stalled coins, graduation",
             "status": ", ".join(f"{_exit_label(e['exit_reason'])}: {e['n']}" for e in exits) or "no exits in 24 h"},
            {"job": "Treasurer", "what": "keeps the shared paper wallet: shares per bot, deploy cap, wallet rounds",
             "status": f"round {ledger_round}: {_sol((engine.get('pool') or {}).get('equity')):.3f} of {_sol((engine.get('pool') or {}).get('start')):.2f} SOL"},
            {"job": "Coach", "what": "runs training sessions: replays every coin, searches rules, refits the models, scores the council",
             "status": paused if in_match else f"{len(sessions_today)} sessions in 24 h" + (f", training now: {training['active']['label']}" if training.get("active") else "")},
            {"job": "Librarian", "what": "writes the shared memory notes in memory/ (Obsidian-friendly) for people and AI",
             "status": f"latest: {notes[0].stem} at {time.strftime('%H:%M', time.localtime(notes[0].stat().st_mtime))}" if notes else "no notes yet"},
            {"job": "Gatekeeper", "what": "council vetoes and skips this run: twins, crowding, shares, training pauses",
             "status": ", ".join(f"{k.replace('skip_', '').replace('_', ' ')} {v}" for k, v in sorted(stats.items(), key=lambda kv: -kv[1]) if k.startswith("skip_"))[:160] or "nothing skipped"},
        ]
        knowledge = {}
        with contextlib.suppress(Exception):
            from trainer import librarian

            k = librarian.load() or {}
            knowledge = {key: k.get(key) for key in ("built_ts", "coins", "days", "playbook", "bands", "repeat_dumpers", "worst_devs_total")}
            knowledge.update({"best_coins": (k.get("best_coins") or [])[:6], "worst_devs": (k.get("worst_devs") or [])[:8],
                              "best_traders": (k.get("best_traders") or [])[:8], "research": k.get("research") or []})
        shared = {
            "knowledge": knowledge,
            "market": regime_text,
            "methods": [f"{m['name']} ({m['by']}): {m.get('description') or ''} - {m['trades']} trades, {m['net_sol']:+.4f} SOL" for m in (shared_mem.get("methods") or [])[-6:]],
            "lessons": [label for label, _fn in RESEARCH_SEEDS],
            "wallets": wallets,
            "champions": [f"{c['bot_id']} won match {c['match']} ({c['net_sol']:+.4f} SOL)" for c in champions[-3:]],
        }
        return {"snipers": [{"style": k, "bots": v} for k, v in sorted(snipers.items())], "specialists": specialists, "councilors": councilors,
                "recent": recent, "other": other, "base": scores.get("_base") or {}, "round": ledger_round, "shared": shared, "in_match": in_match}

    # ------------------------------------------------------------------ training sessions

    @_safe
    def _market_reading(self) -> dict[str, Any] | None:
        """The cold-market reading (trainer/regime.py) if it is fresh: how coins that crossed 62% in the last 2 h fared."""
        r = read_status("regime") or {}
        if time.time() - float(r.get("ts") or 0) > 600:
            return None
        return {"roi": r.get("roi"), "label": r.get("label"), "coins": r.get("coins")}

    def training(self) -> dict[str, Any]:
        status = read_status("training") or {}
        engine = read_status("engine") or {}
        portions = engine.get("portions") or {}
        ledger_bots = status.get("bots") or {}
        strategies = self._bot_strategies()
        bots = []
        for bot_id, strategy in sorted(strategies.items()):
            x = portions.get(bot_id) or {}
            led = ledger_bots.get(bot_id) or {}
            bots.append({"bot_id": bot_id, "strategy": STRATEGY_NAMES.get(strategy, strategy), "size_sol": _sol(x.get("size")),
                         "balance_sol": _sol(x.get("balance")), "free_sol": _sol(x.get("free")), "committed_sol": _sol(x.get("committed")),
                         "training": bool(x.get("training") or led.get("training")), "resets": int(led.get("resets", 0) or 0),
                         "trainings": int(led.get("trainings", led.get("resets", 0)) or 0), "built": strategy in (STRATEGY_NAMES["final_stretch"], STRATEGY_NAMES["wallet_convergence"], STRATEGY_NAMES["social_scout"], STRATEGY_NAMES["launch_ride"], STRATEGY_NAMES["pilot"]),
                         "last_reset_ms": led.get("since_ms") or None, "known": bool(x),
                         "benched": ((led.get("benched") or {}).get("reason") or "") if (led.get("benched") or x.get("benched")) else ""})
        try:
            changes = self._q("SELECT ts_ms, bot_id, source, evidence_json FROM rule_changes ORDER BY ts_ms DESC LIMIT 8")
        except Exception:
            changes = []
        change_rows = []
        for c in changes:
            ev = orjson.loads(c["evidence_json"] or "{}")
            change_rows.append({"ts": c["ts_ms"], "bot_id": c["bot_id"], "source": c["source"], "verdict": ev.get("verdict", ""),
                                "changes": ev.get("changes") or []})
        pool = engine.get("pool") or {}
        try:
            insights = orjson.loads((PROJECT_ROOT / "data" / "training" / "insights.json").read_bytes())
        except (OSError, ValueError):
            insights = None
        return {
            "insights": insights,
            "active": status.get("active"), "queue": status.get("queue") or [], "history": status.get("history") or [],
            "next_routine_ts": status.get("next_routine_ts"), "wallet": status.get("wallet") or {}, "wallet_training": bool(engine.get("wallet_training")),
            "pool": {"start_sol": _sol(pool.get("start")), "equity_sol": _sol(pool.get("equity")), "epoch": pool.get("epoch")},
            "bots": bots, "changes": change_rows, "running": self._runtime() is not None, "status_age_s": time.time() - float(status.get("ts") or 0),
            "settings": {"portion_sol": self._settings.bot_portion_sol, "reset_below_pct": self._settings.wallet_reset_below_pct,
                         "pool_sol": self._settings.paper_pool_sol},
        }

    @_safe
    def training_session(self, session_id: str) -> dict[str, Any]:
        safe = "".join(ch for ch in str(session_id) if ch.isalnum())[:16]
        path = PROJECT_ROOT / "data" / "training" / f"{safe}.json"
        try:
            data = orjson.loads(path.read_bytes())
        except (OSError, ValueError):
            status = read_status("training") or {}
            active = status.get("active") or {}
            if active.get("id") == safe:
                return {"session": active, "report_text": ""}
            return {"error": "That session's details are no longer kept."}
        text = ""
        if data.get("report"):
            report = PROJECT_ROOT / str(data["report"])
            if report.exists():
                text = report.read_text(encoding="utf-8")[:60_000]
        return {"session": data, "report_text": text}

    # ------------------------------------------------------------------ bot chatter: the bots' own running commentary

    _CHAT_TONE = {"check": "think", "signal": "want", "skip": "skip", "lesson": "learn", "model": "learn", "cooloff": "skip", "action": "system",
                  "training": "train"}

    @_safe
    def chatter(self, reset: bool = False) -> dict[str, Any]:
        """New lines since the last call, written as the bots talking: what they check, want, buy, sell and learn."""
        st = self.__dict__.setdefault("_chat", {"decision": None, "trade_ms": None, "ai_ms": None, "said": {}})
        now_ms = int(time.time() * 1000)
        if reset or st["decision"] is None:
            last = self._q("SELECT MAX(decision_id) AS m FROM decisions")
            st["decision"] = max(0, int((last[0]["m"] if last else 0) or 0) - 60)
            st["trade_ms"] = now_ms - 30 * 60_000
            st["ai_ms"] = now_ms - 10 * 60_000
        lines: list[dict[str, Any]] = []
        rows = self._q("SELECT decision_id, ts_ms, source, kind, mint, bot_id, title, body_json FROM decisions WHERE decision_id > ? "
                       "ORDER BY decision_id LIMIT 400", (st["decision"],))
        strategies = self._bot_strategies()
        if rows:
            st["decision"] = rows[-1]["decision_id"]
            names = self._symbols(list({r["mint"] for r in rows if r["mint"]}))
            per_coin_checks: dict[str, int] = {}
            for r in reversed(rows):  # newest first, so a busy coin keeps only its latest few checks
                if r["kind"] == "check":
                    per_coin_checks[r["mint"]] = per_coin_checks.get(r["mint"], 0) + 1
                    if per_coin_checks[r["mint"]] > 2:
                        continue
                line = self._chat_line(r, names, strategies)
                if not line:
                    continue
                if r["kind"] == "check":  # the same bot saying the same thing about the same coin within 90 s adds nothing
                    key = f"{line['who']}|{r['mint']}|{line.get('gist', '')}"
                    if r["ts_ms"] - st["said"].get(key, 0) < 90_000:
                        continue
                    st["said"][key] = r["ts_ms"]
                    if len(st["said"]) > 5000:
                        st["said"] = {k: v for k, v in st["said"].items() if r["ts_ms"] - v < 600_000}
                lines.append(line)
        trades = self._q("SELECT position_id, bot_id, mint_or_symbol AS mint, status, entry_signal_ts_ms, closed_ts_ms, exit_reason, entry_progress, "
                         "net_realized_pnl_lamports AS net, entry_spend_lamports AS spend, net_realized_roi_pct AS roi FROM positions_ledger "
                         "WHERE entry_signal_ts_ms > ? OR closed_ts_ms > ? ORDER BY COALESCE(closed_ts_ms, entry_signal_ts_ms) LIMIT 200",
                         (st["trade_ms"], st["trade_ms"]))
        if trades:
            names = self._symbols(list({t["mint"] for t in trades}))
            for t in trades:
                sym = names.get(t["mint"], {}).get("symbol") or _short(t["mint"])
                if int(t["entry_signal_ts_ms"] or 0) > st["trade_ms"] and t["status"] != "REVERTED_ENTRY":
                    at = f" at {float(t['entry_progress']):.1f}%" if t["entry_progress"] else ""
                    lines.append({"id": f"b{t['position_id']}", "t": t["entry_signal_ts_ms"], "who": t["bot_id"], "tone": "buy",
                                  "text": f"bought {sym}{at} for {_sol(t['spend']):.3f} SOL."})
                if t["closed_ts_ms"] and int(t["closed_ts_ms"]) > st["trade_ms"]:
                    net = _sol(t["net"])
                    if t["status"] == "REVERTED_ENTRY":
                        text = f"my buy of {sym} failed on landing; it cost {net:+.4f} SOL in fees."
                    else:
                        text = f"sold {sym}: {_exit_label(t['exit_reason']).lower()}, {net:+.4f} SOL ({float(t['roi'] or 0):+.0f}%)."
                    lines.append({"id": f"s{t['position_id']}", "t": t["closed_ts_ms"], "who": t["bot_id"], "tone": "win" if net > 0 else "loss",
                                  "text": text})
            st["trade_ms"] = max([st["trade_ms"]] + [int(t["closed_ts_ms"] or 0) for t in trades] + [int(t["entry_signal_ts_ms"] or 0) for t in trades])
        ai_rows = self._q("SELECT ts_ms, model, mint, result_json, ok FROM ai_calls WHERE ts_ms > ? ORDER BY ts_ms LIMIT 60", (st["ai_ms"],))
        if ai_rows:
            names = self._symbols(list({a["mint"] for a in ai_rows if a["mint"]}))
            for a in ai_rows:
                res = orjson.loads(a["result_json"] or "{}")
                sym = names.get(a["mint"] or "", {}).get("symbol") or (_short(a["mint"]) if a["mint"] else "the market")
                score = res.get("score", res.get("hype"))
                why = str(res.get("reason") or res.get("summary") or "")[:120]
                text = (f"{sym} hype {float(score):.1f}/10" if isinstance(score, (int, float)) else f"read the buzz on {sym}") + (f": {why}" if why else ".")
                lines.append({"id": f"a{a['ts_ms']}{a['mint'] or ''}", "t": a["ts_ms"], "who": "Brain", "tone": "ai",
                              "text": text + (f" ({a['model']})" if a["model"] else "")})
            st["ai_ms"] = max(int(a["ts_ms"]) for a in ai_rows)
        lines.sort(key=lambda x: x["t"])
        return {"lines": lines[-150:]}

    def _chat_line(self, r: dict[str, Any], names: dict[str, dict[str, str]], strategies: dict[str, str]) -> dict[str, Any] | None:
        body = orjson.loads(r["body_json"] or "{}")
        mint = r["mint"] or ""
        sym = names.get(mint, {}).get("symbol") or (_short(mint) if mint else "")
        kind = r["kind"]
        who = r["bot_id"] or ("Trainer" if r["source"] == "trainer" else "Engine")
        progress = body.get("progress")
        at = f" at {float(progress):.1f}%" if isinstance(progress, (int, float)) else ""
        if kind in ("check", "signal"):
            verdicts = self._verdicts(body, strategies)
            able = [v for v in verdicts if v["key"] not in ("wallets", "venue")] or verdicts
            if not able:
                return None
            top = able[0]
            who = top["bot_id"]
            if kind == "signal":
                buyers = [v["bot_id"] for v in verdicts if v["ok"]]
                others = f" {', '.join(b for b in buyers if b != who)[:60]} agree." if len(buyers) > 1 else ""
                text = f"{sym}{at} passes all {top['total']} of my checks. I want in.{others}"
            elif top["key"]:
                text = f"hmm, {sym}{at}. {top['passed']} of {top['total']} checks pass, but {top['label'].lower()} is {top['value']} and I need {top['need']}."
                return {"id": f"d{r['decision_id']}", "t": r["ts_ms"], "who": who, "tone": "think", "text": text[:300], "gist": f"{top['key']}:{top['passed']}"}
            else:
                text = f"{sym}{at} looks right on every check."
        elif kind == "skip":
            key = str(body.get("key", ""))
            text = f"wanted {sym} but skipped it: {SKIP_LABELS.get(key, key.replace('_', ' '))}."
            if key == "skip_council":
                text = f"wanted {sym}, but my councilor ({body.get('councilor', '?')}) said no: {body.get('why', '')}"
        elif kind == "lesson":
            text = f"lesson from {sym}: {r['title']}"
        elif kind == "cooloff":
            text = f"that was a losing streak. Cooling off for {body.get('minutes', '?')} minutes."
        elif kind == "training":
            text = r["title"]
            if body.get("step") == "queued" and r["bot_id"] and "portion" in r["title"]:
                text = f"I used up my share of the wallet, so I'm pausing to study what went wrong. ({r['title']})"
        else:
            text = r["title"]
        return {"id": f"d{r['decision_id']}", "t": r["ts_ms"], "who": who, "tone": self._CHAT_TONE.get(kind, "system"), "text": text[:300]}

    # ------------------------------------------------------------------ overview

    @_safe
    def overview(self) -> dict[str, Any]:
        since = self._overview_since()
        closed = self._q(
            f"SELECT closed_ts_ms, net_realized_pnl_lamports AS net, status FROM positions_ledger "
            f"WHERE status IN ({','.join('?' * len(_CLOSED))}) AND closed_ts_ms IS NOT NULL AND closed_ts_ms >= ? AND {not_arena()} ORDER BY closed_ts_ms",
            (*_CLOSED, since),
        )
        compete = self._q(f"SELECT COUNT(*) AS n, COALESCE(SUM(net_realized_pnl_lamports), 0) AS net FROM positions_ledger "
                          f"WHERE closed_ts_ms IS NOT NULL AND closed_ts_ms >= ? AND status != 'REVERTED_ENTRY' AND {only_arena()}", (since,))
        total = 0
        series: list[list[float]] = []
        for row in closed:
            total += int(row["net"] or 0)
            series.append([row["closed_ts_ms"], _sol(total)])
        day_start_ms = int(time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1)) * 1000)
        today = sum(int(r["net"] or 0) for r in closed if r["closed_ts_ms"] >= day_start_ms)
        trades = [r for r in closed if r["status"] != "REVERTED_ENTRY"]
        wins = sum(1 for r in trades if int(r["net"] or 0) > 0)
        reverted = sum(1 for r in closed if r["status"] == "REVERTED_ENTRY")
        open_rows = self._q(f"SELECT COUNT(*) AS n FROM positions_ledger WHERE status IN ({','.join('?' * len(_OPEN))})", _OPEN)
        bus = self._attached()
        credits = sum(bus.counters.total(c) for c in CREDIT_COLUMNS) if bus is not None else None
        return {
            "total_sol": _sol(total),
            "today_sol": _sol(today),
            "series": _downsample(series, 400),
            "closed_trades": len(trades),
            "reverted": reverted,
            "win_rate": (wins / len(trades)) if trades else None,
            "open_positions": open_rows[0]["n"] if open_rows else 0,
            "credits_today": credits,
            "credit_budget": self._settings.helius_daily_credit_budget,
            "since_ms": since,
            "bots_detail": self._bots_detail(since),
            "compete": {"trades": compete[0]["n"] if compete else 0, "net_sol": _sol(compete[0]["net"]) if compete else 0.0},
            "leaders": self._leaders(since),
            "activity": self._activity(40),
            "live": self._live(),
            "wallet_round": self._wallet_round(),
        }

    def _bots_detail(self, since_ms: int) -> list[dict[str, Any]]:
        """Every bot that closed a training trade in the Overview's period: its cumulative result, the numbers behind it and where
        its money came from or went, by how its trades ended (compete-match trades excluded)."""
        rows = self._q(
            "SELECT bot_id, closed_ts_ms, net_realized_pnl_lamports AS net, exit_reason, entry_progress FROM positions_ledger "
            f"WHERE closed_ts_ms IS NOT NULL AND closed_ts_ms >= ? AND status != 'REVERTED_ENTRY' AND {not_arena()} ORDER BY closed_ts_ms", (since_ms,))
        info = {r["bot_id"]: r for r in self._q("SELECT bot_id, strategy_type, is_alive FROM bot_genomes")}
        day_ago = int((time.time() - 86_400) * 1000)
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            b = out.setdefault(r["bot_id"], {"bot_id": r["bot_id"], "net": 0, "trades": 0, "wins": 0, "won": 0, "lost": 0, "best": None, "worst": None,
                                             "peak": 0, "max_dd": 0, "day": 0, "series": [], "exits": {}, "progress": []})
            net = int(r["net"] or 0)
            b["net"] += net
            b["trades"] += 1
            b["wins"] += net > 0
            if net > 0:
                b["won"] += net
            else:
                b["lost"] += -net
            b["best"] = net if b["best"] is None else max(b["best"], net)
            b["worst"] = net if b["worst"] is None else min(b["worst"], net)
            b["peak"] = max(b["peak"], b["net"])
            b["max_dd"] = max(b["max_dd"], b["peak"] - b["net"])
            if r["closed_ts_ms"] >= day_ago:
                b["day"] += net
            b["series"].append([r["closed_ts_ms"], _sol(b["net"]), b["trades"]])
            g = b["exits"].setdefault(_exit_group(r["exit_reason"]), [0, 0])
            g[0] += 1
            g[1] += net
            if r["entry_progress"] is not None:
                b["progress"].append(float(r["entry_progress"]))
        result = []
        ledger_bots = {}
        with contextlib.suppress(Exception):
            from trainer.paper_ledger import read_paper_ledger

            ledger_bots = read_paper_ledger()["bots"]
        for b in out.values():
            meta = info.get(b["bot_id"])
            lb = ledger_bots.get(b["bot_id"]) or {}
            losses = b["trades"] - b["wins"]
            result.append({
                "bot_id": b["bot_id"], "strategy": STRATEGY_NAMES.get(meta["strategy_type"], meta["strategy_type"]) if meta else "",
                "alive": bool(meta["is_alive"]) if meta else False, "net_sol": _sol(b["net"]), "trades": b["trades"], "wins": b["wins"],
                "win_rate": b["wins"] / b["trades"] if b["trades"] else None,
                "avg_win_sol": _sol(b["won"] / b["wins"]) if b["wins"] else None, "avg_loss_sol": _sol(-b["lost"] / losses) if losses else None,
                "profit_factor": round(b["won"] / b["lost"], 2) if b["lost"] else None, "best_sol": _sol(b["best"]), "worst_sol": _sol(b["worst"]),
                "max_dd_sol": _sol(b["max_dd"]), "day_sol": _sol(b["day"]),
                "avg_entry": round(sum(b["progress"]) / len(b["progress"]), 1) if b["progress"] else None,
                "series": [[since_ms or b["series"][0][0] - 1, 0.0, 0]] + _downsample(b["series"], 80) if b["series"] else [],
                "exits": sorted(({"group": g, "trades": n, "net_sol": _sol(v)} for g, (n, v) in b["exits"].items()), key=lambda e: e["net_sol"], reverse=True),
                "tier": lb.get("tier") or "normal", "stake_sol": lb.get("portion_sol"),
                "benched": (lb.get("benched") or {}).get("reason") or "",
            })
        return sorted(result, key=lambda x: x["net_sol"], reverse=True)

    def _wallet_round(self) -> dict[str, Any] | None:
        """The current paper wallet round (it restarts at 1 SOL after a wallet training session)."""
        pool = (read_status("engine") or {}).get("pool") or {}
        if not pool.get("start"):
            return None
        return {"epoch": pool.get("epoch"), "start_sol": _sol(pool.get("start")), "equity_sol": _sol(pool.get("equity")),
                "change_sol": _sol(int(pool.get("equity") or 0) - int(pool.get("start") or 0))}

    def _live(self) -> dict[str, Any]:
        """What the bot is doing this minute: coins near an entry window and how close each bot is."""
        now_ms = int(time.time() * 1000)
        strategies = self._bot_strategies()
        latest = self._q(
            "SELECT d.decision_id, d.ts_ms, d.source, d.kind, d.mint, d.bot_id, d.title, d.body_json FROM decisions d "
            "JOIN (SELECT mint, MAX(ts_ms) AS m FROM decisions WHERE kind IN ('check', 'signal') AND ts_ms > ? GROUP BY mint) x "
            "ON d.mint = x.mint AND d.ts_ms = x.m", (now_ms - 120_000,))
        names = self._symbols([r["mint"] for r in latest if r["mint"]])
        watching = []
        for row in latest:
            event = self._decision_event(row, names, strategies)
            body = orjson.loads(row["body_json"] or "{}")
            verdicts = self._verdicts(body, strategies)
            able = [v for v in verdicts if v["key"] not in ("wallets", "venue")]  # bots that could actually trade it right now
            top = (able or verdicts or [{}])[0]
            blocker = f"{top['label'].lower()}: {top['value']}, needs {top['need']}" if top.get("key") else ("every rule passes" if top else "")
            watching.append({"id": event["id"], "mint": event["mint"], "symbol": event["symbol"], "progress": body.get("progress"),
                             "tier": body.get("tier"), "bot_id": top.get("bot_id", ""), "passed": top.get("passed", 0), "total": top.get("total", 0),
                             "blocker": blocker, "signal": row["kind"] == "signal", "ts": row["ts_ms"]})
        watching.sort(key=lambda w: (w["signal"], (w["passed"] / max(1, w["total"])), w["progress"] or 0), reverse=True)
        counts = {r["kind"]: r["n"] for r in self._q("SELECT kind, COUNT(*) AS n FROM decisions WHERE ts_ms > ? GROUP BY kind", (now_ms - 3_600_000,))}
        last_signal = self._q("SELECT MAX(ts_ms) AS t FROM signals")
        last_entry = self._q("SELECT MAX(entry_signal_ts_ms) AS t FROM positions_ledger")
        market = read_status("market") or {}
        return {"watching": watching[:8], "checks_hour": counts.get("check", 0) + counts.get("signal", 0), "signals_hour": counts.get("signal", 0),
                "skips_hour": counts.get("skip", 0), "last_signal_ts": last_signal[0]["t"] if last_signal else None,
                "last_entry_ts": last_entry[0]["t"] if last_entry else None, "tiers": market.get("tiers") or {},
                "discovered": market.get("discovered")}

    def _bot_series(self) -> dict[str, list[list[float]]]:
        rows = self._q(
            f"SELECT bot_id, closed_ts_ms, net_realized_pnl_lamports AS net FROM positions_ledger "
            f"WHERE status IN ({','.join('?' * len(_CLOSED))}) AND closed_ts_ms IS NOT NULL AND {not_arena()} ORDER BY closed_ts_ms",
            _CLOSED,
        )
        running: dict[str, int] = {}
        series: dict[str, list[list[float]]] = {}
        for r in rows:
            running[r["bot_id"]] = running.get(r["bot_id"], 0) + int(r["net"] or 0)
            series.setdefault(r["bot_id"], [[r["closed_ts_ms"] - 1, 0.0]]).append([r["closed_ts_ms"], _sol(running[r["bot_id"]])])
        return {k: _downsample(v, 60) for k, v in series.items()}

    def _leaders(self, since_ms: int = 0) -> list[dict[str, Any]]:
        if since_ms:  # the Overview was cleared: lead by what each bot made since then
            names = {r["bot_id"]: r["strategy_type"] for r in self._q("SELECT bot_id, strategy_type FROM bot_genomes")}
            rows = self._q("SELECT bot_id, COUNT(*) AS n, SUM(net_realized_pnl_lamports) AS net FROM positions_ledger WHERE closed_ts_ms >= ? "
                           f"AND status != 'REVERTED_ENTRY' AND closed_ts_ms IS NOT NULL AND {not_arena()} GROUP BY bot_id ORDER BY net DESC LIMIT 5", (since_ms,))
            out = []
            for r in rows:
                pts = [p for p in self._bot_series().get(r["bot_id"], []) if p[0] >= since_ms]
                base = pts[0][1] if pts else 0.0
                out.append({"bot_id": r["bot_id"], "strategy": STRATEGY_NAMES.get(names.get(r["bot_id"], ""), names.get(r["bot_id"], "")), "trades": r["n"],
                            "net_sol": _sol(r["net"]), "series": [[since_ms, 0.0]] + [[t, round(v - base, 6)] for t, v in pts]})
            return out
        rows = self._q(
            "SELECT bot_id, strategy_type, total_trades, net_pnl_lamports FROM bot_genomes WHERE is_alive = 1 "
            "ORDER BY total_trades > 0 DESC, net_pnl_lamports DESC, total_trades DESC LIMIT 5"
        )
        series = self._bot_series()
        return [
            {"bot_id": r["bot_id"], "strategy": STRATEGY_NAMES.get(r["strategy_type"], r["strategy_type"]), "trades": r["total_trades"],
             "net_sol": _sol(r["net_pnl_lamports"]), "series": series.get(r["bot_id"], [])}
            for r in rows
        ]

    def _activity(self, limit: int) -> list[dict[str, Any]]:
        rows = self._q(
            "SELECT position_id, bot_id, mint_or_symbol AS mint, status, entry_signal_ts_ms, closed_ts_ms, exit_reason, "
            "net_realized_pnl_lamports AS net, entry_spend_lamports AS spend, net_realized_roi_pct AS roi "
            "FROM positions_ledger ORDER BY COALESCE(closed_ts_ms, entry_signal_ts_ms) DESC LIMIT ?",
            (limit,),
        )
        names = self._symbols([r["mint"] for r in rows])
        events: list[dict[str, Any]] = []
        for r in rows:
            symbol = names.get(r["mint"], {}).get("symbol") or _short(r["mint"])
            if r["status"] == "REVERTED_ENTRY":
                events.append({"ts": r["closed_ts_ms"] or r["entry_signal_ts_ms"], "kind": "revert", "title": f"Entry reverted · {symbol}",
                               "detail": f"{r['bot_id']} · {_exit_label(r['exit_reason'])}", "sol": _sol(r["net"]), "position_id": r["position_id"]})
            elif r["closed_ts_ms"]:
                events.append({"ts": r["closed_ts_ms"], "kind": "sell", "title": f"Sold {symbol}", "detail": f"{r['bot_id']} · {_exit_label(r['exit_reason'])}",
                               "sol": _sol(r["net"]), "pct": r["roi"], "position_id": r["position_id"]})
            else:
                events.append({"ts": r["entry_signal_ts_ms"], "kind": "buy", "title": f"Bought {symbol}", "detail": f"{r['bot_id']} · {_sol(r['spend']):.3f} SOL",
                               "sol": None, "position_id": r["position_id"]})
        for a in self._q("SELECT ts_ms, title, detail FROM alerts ORDER BY ts_ms DESC LIMIT 10"):
            events.append({"ts": a["ts_ms"], "kind": "alert", "title": a["title"], "detail": "", "sol": None})
        strategies = self._bot_strategies()
        decision_rows = self._q("SELECT decision_id, ts_ms, source, kind, mint, bot_id, title, body_json FROM decisions "
                                "WHERE kind IN ('signal', 'skip', 'lesson', 'cooloff', 'model', 'action', 'training') ORDER BY ts_ms DESC LIMIT 25")
        dnames = self._symbols([r["mint"] for r in decision_rows if r["mint"]])
        for r in decision_rows:
            e = self._decision_event(r, dnames, strategies)
            events.append({"ts": e["ts"], "kind": e["kind"], "title": e.get("title", ""), "detail": e.get("detail", ""), "sol": e.get("sol"),
                           "decision_id": e["id"]})
        events.sort(key=lambda e: e["ts"] or 0, reverse=True)
        return events[:limit]

    # ------------------------------------------------------------------ bots

    @staticmethod
    def _style(strategy: str, p: dict[str, Any]) -> str:
        try:
            if strategy == "final_stretch":
                return (f"Enters at {p['entry_progress_min']:.0f}–{p['entry_progress_max']:.0f}% of the curve with {p['min_net_inflow_30s_sol']:.0f}+ SOL "
                        f"net buying in 30 s; stop {p['stop_loss_pct']:.0f}%, trail {p['trailing_stop_pct']:.0f}%")
            if strategy == "wallet_convergence":
                return (f"Follows {p['min_wallets']}+ independent smart wallets buying within {p['window_s']} s; "
                        f"first take-profit +{p['tp1_pct']:.0f}%, stop {p['stop_loss_pct']:.0f}%")
            if strategy == "social_scout":
                return (f"Buys coins with {p['min_mentions']}+ social posts from {p['min_voices']}+ voices at {p['entry_progress_min']:.0f}–"
                        f"{p['entry_progress_max']:.0f}% of the curve when buying is real; stop {p['stop_loss_pct']:.0f}%")
            if strategy == "launch_ride":
                who = f" and the same amount paid in {p['min_operator_rides']:.0f}+ earlier launches" if p.get("min_operator_rides") else ""
                return f"Rides launches whose creator buys {p['min_creator_buy_sol']:.0f}+ SOL at once{who}: in within {p['max_launch_age_s']:.0f} s, out {p['hold_s']:.0f} s later"
            if strategy == "pilot":
                extra = f" by {p['extra_edge']:g} more than needed" if p.get("extra_edge") else ""
                return f"The AI decides: buys when it says that buying right now pays{extra}, sells {p['hold_s']:.0f} s later"
            if strategy == "second_leg":
                return f"Buys {p['pullback_min_pct']:.0f}–{p['pullback_max_pct']:.0f}% pullbacks after graduation; stop {p['stop_loss_pct']:.0f}%"
            if strategy == "cex_momentum":
                return f"Volume breakouts ({p['volume_mult']:.1f}× average) on major coins; ATR stop ×{p['atr_mult']:.1f}"
        except (KeyError, TypeError, ValueError):
            pass
        return ""

    def _readiness(self, strategy: str) -> tuple[str, str]:
        if strategy == "final_stretch":
            return "trading", "Trading on paper"
        if strategy == "wallet_convergence":
            tracked = self._q("SELECT COUNT(*) AS n FROM tracked_wallets WHERE is_blacklisted = 0")
            n = tracked[0]["n"] if tracked else 0
            return ("trading", f"Trading on paper · {n} tracked wallets") if n else ("waiting", "Waiting for the wallet harvester to find wallets")
        if strategy == "social_scout":
            return "trading", "Trading on paper · buys coins posted on Telegram / DEX Screener when the chart agrees"
        if strategy == "launch_ride":
            return "trading", "Trading on paper · rides launches with a big creator buy for half a minute"
        if strategy == "pilot":
            return "trading", "Trading on paper · the AI picks the moment, and learns from every coin the bot hears"
        if strategy == "second_leg":
            return "blocked", "Needs PumpSwap trading (not built yet)"
        return "blocked", "Needs the Alpaca service (not built yet)"

    def _gate(self, row: dict[str, Any]) -> dict[str, Any]:
        frozen = row.get("frozen_at_ts")
        if frozen is None:
            return {"selected": False, "met": 0, "total": 7, "checks": []}
        hours = (time.time() - float(frozen)) / 3600.0
        avg = self._q(
            f"SELECT AVG(net_realized_roi_pct) AS roi FROM positions_ledger WHERE bot_id = ? AND closed_ts_ms >= ? "
            f"AND status IN ({','.join('?' * len(_CLOSED))})",
            (row["bot_id"], int(frozen) * 1000, *_CLOSED),
        )
        expectancy = float(avg[0]["roi"] or 0.0) if avg else 0.0
        checks = [
            {"label": "Paper hours", "value": hours, "target": GATE.min_oos_hours, "fmt": "h", "ok": hours >= GATE.min_oos_hours},
            {"label": "Out-of-sample trades", "value": row["oos_trades"], "target": GATE.min_oos_trades, "fmt": "n", "ok": row["oos_trades"] >= GATE.min_oos_trades},
            {"label": "Profit factor", "value": row["oos_profit_factor"], "target": GATE.min_profit_factor, "fmt": "x", "ok": row["oos_profit_factor"] >= GATE.min_profit_factor},
            {"label": "Profit factor, worst case (95%)", "value": row["oos_pf_lower_95"], "target": GATE.min_pf_lower_bound, "fmt": "x", "ok": row["oos_pf_lower_95"] > GATE.min_pf_lower_bound},
            {"label": "Revert rate", "value": row["oos_revert_rate"] * 100, "target": GATE.max_revert_rate * 100, "fmt": "pct_max", "ok": row["oos_revert_rate"] <= GATE.max_revert_rate},
            {"label": "Max drawdown", "value": row["oos_max_drawdown_pct"], "target": GATE.max_drawdown_pct, "fmt": "pct_max", "ok": row["oos_max_drawdown_pct"] <= GATE.max_drawdown_pct},
            {"label": "Average return per trade", "value": expectancy, "target": GATE.min_expectancy_roi_pct, "fmt": "pct", "ok": expectancy >= GATE.min_expectancy_roi_pct},
        ]
        return {"selected": True, "since": frozen, "met": sum(c["ok"] for c in checks), "total": len(checks), "checks": checks, "eligible": bool(row["eligible_for_live"])}

    @_safe
    def bots(self) -> dict[str, Any]:
        rows = self._q("SELECT * FROM bot_genomes WHERE is_alive = 1 ORDER BY net_pnl_lamports DESC, total_trades DESC, bot_id")
        series = self._bot_series()
        last_entry = {r["bot_id"]: r["t"] for r in self._q("SELECT bot_id, MAX(entry_signal_ts_ms) AS t FROM positions_ledger GROUP BY bot_id")}
        open_by_bot = {r["bot_id"]: r["n"] for r in self._q(
            f"SELECT bot_id, COUNT(*) AS n FROM positions_ledger WHERE status IN ({','.join('?' * len(_OPEN))}) GROUP BY bot_id", _OPEN)}
        from ipc import quick_settings as quick
        from trainer.paper_ledger import PROOF_MONEY, read_paper_ledger

        ledger_bots: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            ledger_bots = read_paper_ledger()["bots"]
        bots = []
        for rank, r in enumerate(rows, start=1):
            lb = ledger_bots.get(r["bot_id"]) or {}
            trades = int(r["total_trades"] or 0)
            state, state_label = self._readiness(r["strategy_type"])
            entered = last_entry.get(r["bot_id"])
            if state == "trading" and not (entered and time.time() * 1000 - entered < 2 * 3600 * 1000):
                state, state_label = "watching", "Watching for a coin that fits its entry rules" + (
                    f"; last entry {int((time.time() * 1000 - entered) / 60000)} min ago" if entered else "; no entries yet")
            bots.append({
                "rank": rank, "bot_id": r["bot_id"], "strategy": STRATEGY_NAMES.get(r["strategy_type"], r["strategy_type"]),
                "generation": r["generation"], "trades": trades, "open": open_by_bot.get(r["bot_id"], 0),
                "win_rate": (int(r["winning_trades"] or 0) / trades) if trades else None, "profit_factor": r["profit_factor"] if trades else None,
                "net_sol": _sol(r["net_pnl_lamports"]), "max_dd": r["max_drawdown_pct"] if trades else None,
                "reverts": r["reverted_simulations"], "series": series.get(r["bot_id"], []), "gate": self._gate(r),
                "state": state, "state_label": state_label,
                "tier": lb.get("tier") or "normal", "stake_sol": lb.get("portion_sol"), "record": lb.get("record") or {},
                "small_bets": bool(quick.load()["prove_first"]) and not lb.get("proven"), "proof_trades": int((lb.get("proof") or {}).get("trades") or 0),
                "proof_money": float((lb.get("proof") or {}).get("money") or 1.0), "proof_needs": PROOF_MONEY,
                "benched": (lb.get("benched") or {}).get("reason") or "",
            })
        return {"bots": bots}

    @_safe
    def bot(self, bot_id: str) -> dict[str, Any]:
        rows = self._q("SELECT * FROM bot_genomes WHERE bot_id = ?", (bot_id,))
        if not rows:
            return {"error": "unknown bot"}
        r = rows[0]
        params = orjson.loads(r["params_json"])
        state, state_label = self._readiness(r["strategy_type"])
        trades = self._trade_rows("WHERE p.bot_id = ?", (bot_id,), 50)
        analysis_path = ANALYSIS_DIR / f"{bot_id}.md"
        lessons = self._q("SELECT ts_ms, title FROM decisions WHERE kind = 'lesson' AND bot_id = ? ORDER BY ts_ms DESC LIMIT 8", (bot_id,))
        return {
            "paused": bool((self._bot_controls().get(bot_id) or {}).get("paused")),
            "lessons": lessons,
            "analysis": analysis_path.read_text(encoding="utf-8") if analysis_path.exists() else "",
            "bot_id": bot_id, "strategy": STRATEGY_NAMES.get(r["strategy_type"], r["strategy_type"]), "generation": r["generation"],
            "parents": [p for p in (r["parent_a"], r["parent_b"]) if p], "style": self._style(r["strategy_type"], params),
            "state": state, "state_label": state_label, "gate": self._gate(r), "params": params, "trades": trades,
            "net_sol": _sol(r["net_pnl_lamports"]), "total_trades": r["total_trades"], "sharpe": r["sharpe_ratio"],
        }

    # ------------------------------------------------------------------ trades

    def _trade_rows(self, where: str, params: tuple[Any, ...], limit: int) -> list[dict[str, Any]]:
        rows = self._q(
            "SELECT p.*, (SELECT reason FROM position_fills f WHERE f.position_id = p.position_id AND f.side = 'BUY' ORDER BY ts_ms LIMIT 1) AS entry_reason "
            f"FROM positions_ledger p {where} ORDER BY COALESCE(p.closed_ts_ms, p.entry_signal_ts_ms) DESC LIMIT ?",
            (*params, limit),
        )
        names = self._symbols([r["mint_or_symbol"] for r in rows])
        out = []
        for r in rows:
            closed = r["closed_ts_ms"] is not None
            curve_fees = sum(int(r[k] or 0) for k in ("entry_protocol_fee", "entry_creator_fee", "exit_protocol_fee", "exit_creator_fee"))
            network = sum(int(r[k] or 0) for k in ("entry_tx_fee_lamports", "exit_tx_fee_lamports"))
            tips = sum(int(r[k] or 0) for k in ("entry_tip_lamports", "exit_tip_lamports"))
            meta = names.get(r["mint_or_symbol"], {})
            out.append({
                "position_id": r["position_id"], "bot_id": r["bot_id"], "strategy": STRATEGY_NAMES.get(r["strategy_type"], r["strategy_type"]),
                "mint": r["mint_or_symbol"], "symbol": meta.get("symbol") or _short(r["mint_or_symbol"]), "name": meta.get("name", ""),
                "status": r["status"], "opened": r["entry_signal_ts_ms"], "closed": r["closed_ts_ms"],
                "hold_s": ((r["closed_ts_ms"] or time.time() * 1000) - r["entry_signal_ts_ms"]) / 1000.0,
                "spend_sol": _sol(r["entry_spend_lamports"]), "net_sol": _sol(r["net_realized_pnl_lamports"]) if closed else None,
                "roi": r["net_realized_roi_pct"] if closed else None, "entry_reason": r["entry_reason"] or "",
                "entry_progress": r["entry_progress"], "exit_reason": _exit_label(r["exit_reason"]), "exit_code": r["exit_reason"] or "",
                "curve_fees_sol": _sol(curve_fees), "network_fees_sol": _sol(network), "tips_sol": _sol(tips),
                "units": r["entry_sim_units"], "landing_ms": r["entry_landing_delay_ms"], "sim_mode": r["sim_mode"] or "",
                "mode": r["execution_mode"],
                "holders": orjson.loads(r.get("entry_holders_json") or "null"),  # the big wallets at the buy; none on trades from before it was saved
            })
        return out

    @_safe
    def trades(self, kind: str = "all") -> dict[str, Any]:
        where, params = "", ()
        if kind == "open":
            where, params = f"WHERE p.status IN ({','.join('?' * len(_OPEN))})", _OPEN
        elif kind == "closed":
            where, params = f"WHERE p.status IN ({','.join('?' * (len(_CLOSED) - 1))})", _CLOSED[:-1]
        elif kind == "reverted":
            where, params = "WHERE p.status = ?", ("REVERTED_ENTRY",)
        return {"trades": self._trade_rows(where, params, 300)}

    @_safe
    def trade(self, position_id: str) -> dict[str, Any]:
        rows = self._trade_rows("WHERE p.position_id = ?", (position_id,), 1)
        if not rows:
            return {"error": "unknown trade"}
        trade = rows[0]
        fills = self._q(
            "SELECT ts_ms, side, tokens, lamports, reason, sim_mode, reverted, dropped, error FROM position_fills WHERE position_id = ? ORDER BY ts_ms",
            (position_id,),
        )
        signal = self._q(
            "SELECT ts_ms, reason, score, features_json FROM signals WHERE mint = ? AND ts_ms <= ? ORDER BY ts_ms DESC LIMIT 1",
            (trade["mint"], int(trade["opened"]) + 2000),
        )
        audit = self._q(
            "SELECT top10_holder_pct, dev_holder_pct, slot0_bundler_pct, mint_auth_revoked, dangerous_extensions, twitter_url FROM token_audit_cache WHERE mint_address = ?",
            (trade["mint"],),
        )
        features = orjson.loads(signal[0]["features_json"]) if signal and signal[0]["features_json"] else {}
        return {
            "trade": trade,
            "fills": [{**f, "sol": _sol(f["lamports"])} for f in fills],
            "signal": {"reason": signal[0]["reason"], "score": signal[0]["score"], "p_rug": features.get("p_rug"), "detail": features.get("detail") or {}} if signal else None,
            "audit": audit[0] if audit else None,
        }

    # ------------------------------------------------------------------ thinking (decision log)

    def _bot_strategies(self) -> dict[str, str]:
        return {r["bot_id"]: STRATEGY_NAMES.get(r["strategy_type"], r["strategy_type"]) for r in self._q("SELECT bot_id, strategy_type FROM bot_genomes")}

    @staticmethod
    def _fmt_value(key: str, value: Any) -> str:
        if value is None:
            return "none yet"
        if isinstance(value, float):
            return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 100 else f"{value:.1f}"
        return str(value)

    def _verdicts(self, body: dict[str, Any], strategies: dict[str, str]) -> list[dict[str, Any]]:
        out = []
        for v in body.get("bots") or []:
            bot_id = f"Bot_{v[0]}" if not str(v[0]).startswith("Bot_") else str(v[0])
            passed, total, key, value, need = int(v[1]), int(v[2]), str(v[3] or ""), v[4], str(v[5] or "")
            out.append({"bot_id": bot_id, "strategy": strategies.get(bot_id, ""), "passed": passed, "total": total, "key": key,
                        "label": CHECK_LABELS.get(key, key), "value": self._fmt_value(key, value), "need": need, "ok": not key})
        out.sort(key=lambda r: (r["passed"] / max(1, r["total"]), r["passed"]), reverse=True)
        return out

    def _decision_event(self, row: dict[str, Any], names: dict[str, dict[str, str]], strategies: dict[str, str]) -> dict[str, Any]:
        body = orjson.loads(row["body_json"] or "{}")
        mint = row["mint"] or ""
        symbol = names.get(mint, {}).get("symbol") or (_short(mint) if mint else "")
        event: dict[str, Any] = {"id": f"d{row['decision_id']}", "ts": row["ts_ms"], "kind": row["kind"], "mint": mint, "symbol": symbol,
                                 "bot_id": row["bot_id"] or ""}
        if row["kind"] in ("check", "signal"):
            verdicts = self._verdicts(body, strategies)
            top = verdicts[0] if verdicts else None
            event["progress"] = body.get("progress")
            if row["kind"] == "signal":
                buyers = [v["bot_id"] for v in verdicts if v["ok"]]
                event["title"] = f"Buy signal on {symbol} at {body.get('progress', 0):.1f}%"
                event["detail"] = f"{', '.join(buyers[:6]) or 'bots'} want in" + (f" (+{len(buyers) - 6} more)" if len(buyers) > 6 else "")
            elif top is not None:
                event["title"] = f"{symbol} at {body.get('progress', 0):.1f}%: {top['bot_id']} passes {top['passed']} of {top['total']}"
                event["detail"] = f"Blocked by {top['label'].lower()}: {top['value']}, needs {top['need']}" if top["key"] else "Every check passes"
            else:
                event["title"], event["detail"] = f"{symbol} checked", ""
            event["closeness"] = (top["passed"] / max(1, top["total"])) if top else 0.0
        elif row["kind"] in ("lesson", "model", "action"):
            event["title"] = (f"{row['bot_id']} lesson on {symbol}" if row["kind"] == "lesson" else row["title"][:120])
            event["detail"] = row["title"] if row["kind"] == "lesson" else ""
            event["sol"] = body.get("net") if row["kind"] == "lesson" else None
        elif row["kind"] == "training":
            event["title"] = row["title"][:140]
            event["detail"] = ", ".join(body.get("changes") or [])[:300]
        elif row["kind"] == "cooloff":
            event["title"] = f"{row['bot_id']} is cooling off for {body.get('minutes', '?')} min"
            event["detail"] = f"After {body.get('minutes', '?') and 'a losing streak'}; equity {body.get('equity', '?')} SOL of {body.get('start', '?')} SOL start"
        else:  # engine skip
            key = str(body.get("key", ""))
            who = row["bot_id"] or ", ".join(body.get("bots", [])[:4]) or "bots"
            event["title"] = f"{who} skipped {symbol}"
            event["detail"] = SKIP_LABELS.get(key, key.replace("_", " "))
        return event

    @_safe
    def thinking(self, kind: str = "all") -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        strategies = self._bot_strategies()
        where, params = "WHERE ts_ms > ?", [now_ms - 48 * 3600 * 1000]
        if kind in ("check", "signal", "skip", "lesson"):
            where += " AND kind = ?"
            params.append(kind)
        elif kind == "learning":
            where += " AND kind IN ('lesson', 'model', 'cooloff', 'action', 'training')"
        events: list[dict[str, Any]] = []
        rows = [] if kind == "trades" else self._q(
            f"SELECT decision_id, ts_ms, source, kind, mint, bot_id, title, body_json FROM decisions {where} ORDER BY ts_ms DESC LIMIT 300", tuple(params))
        latest = self._q(
            "SELECT d.decision_id, d.ts_ms, d.source, d.kind, d.mint, d.bot_id, d.title, d.body_json FROM decisions d "
            "JOIN (SELECT mint, MAX(ts_ms) AS m FROM decisions WHERE kind IN ('check', 'signal') AND ts_ms > ? GROUP BY mint) x "
            "ON d.mint = x.mint AND d.ts_ms = x.m", (now_ms - 180_000,))
        names = self._symbols(list({r["mint"] for r in rows + latest if r["mint"]}))
        events = [self._decision_event(r, names, strategies) for r in rows]
        if kind in ("all", "trades"):
            for t in self._trade_rows("", (), 100):
                if t["closed"]:
                    events.append({"id": f"p{t['position_id']}", "ts": t["closed"], "kind": "exit", "mint": t["mint"], "symbol": t["symbol"],
                                   "bot_id": t["bot_id"], "title": f"{t['bot_id']} sold {t['symbol']}", "detail": t["exit_reason"] or STRATEGY_NAMES.get("", ""),
                                   "sol": t["net_sol"], "position_id": t["position_id"]})
                events.append({"id": f"o{t['position_id']}", "ts": t["opened"], "kind": "enter", "mint": t["mint"], "symbol": t["symbol"],
                               "bot_id": t["bot_id"], "title": f"{t['bot_id']} bought {t['symbol']}", "detail": t["entry_reason"],
                               "position_id": t["position_id"]})
        events.sort(key=lambda e: e["ts"] or 0, reverse=True)
        closest = sorted((self._decision_event(r, names, strategies) for r in latest), key=lambda e: e.get("closeness", 0), reverse=True)
        hour = now_ms - 3600_000
        counts = {r["kind"]: r["n"] for r in self._q("SELECT kind, COUNT(*) AS n FROM decisions WHERE ts_ms > ? GROUP BY kind", (hour,))}
        counts["enter"] = (self._q("SELECT COUNT(*) AS n FROM positions_ledger WHERE entry_signal_ts_ms > ?", (hour,)) or [{"n": 0}])[0]["n"]
        return {"events": events[:300], "closest": closest[:12], "counts": counts}

    @_safe
    def decision(self, decision_id: str) -> dict[str, Any]:
        rows = self._q("SELECT decision_id, ts_ms, source, kind, mint, bot_id, title, body_json FROM decisions WHERE decision_id = ?", (int(decision_id.lstrip("d")),))
        if not rows:
            return {"error": "unknown decision"}
        row = rows[0]
        strategies = self._bot_strategies()
        names = self._symbols([row["mint"]] if row["mint"] else [])
        body = orjson.loads(row["body_json"] or "{}")
        event = self._decision_event(row, names, strategies)
        best = body.get("best") or {}
        checklist = [{"label": CHECK_LABELS.get(c[0], c[0]), "key": c[0], "value": self._fmt_value(c[0], c[1]), "need": c[2], "ok": bool(c[3])}
                     for c in best.get("checks", [])]
        coin = {k: body.get(k) for k in ("progress", "mcap", "in30", "u60", "trades", "obs", "tier")}
        return {"event": event, "verdicts": self._verdicts(body, strategies), "best_bot": best.get("bot"), "checklist": checklist,
                "coin": coin, "skip": body if row["kind"] == "skip" else None, "name": names.get(row["mint"] or "", {}).get("name", "")}

    @_safe
    def export_thinking(self, hours: float = 2.0) -> dict[str, Any]:
        """Write a Markdown snapshot of the bot's reasoning to exports/ (drop it into a chat to get a patch)."""
        now = time.time()
        since_ms = int((now - hours * 3600) * 1000)
        status = self.status()
        health = self.health()
        think = self.thinking("all")
        strategies = self._bot_strategies()
        lines = [
            "# Trench Bot: thinking export", "",
            f"Exported {time.strftime('%Y-%m-%d %H:%M:%S')} local. Window: last {hours:g} h. "
            f"Bot {'running' if status.get('running') else 'stopped'}, mode {status.get('mode')}.", "",
            "Paste or attach this file when asking for a change. It holds the live entry rules per bot, the closest calls, "
            "why signals were skipped, recent trades and the bot's health, so a fix can be targeted at the exact rule.", "",
            "## Health", "",
        ]
        market, engine, trainer = health.get("market") or {}, health.get("engine") or {}, health.get("trainer") or {}
        lines += [
            f"- Processes: {', '.join(f'{p['role']} ({'ok' if p['ok'] else 'NOT RESPONDING'}, {p['restarts']} restarts)' for p in health.get('processes', [])) or 'not running'}",
            f"- Feeds: PumpPortal {'up' if market.get('pumpportal_connected') else 'down'}, "
            f"Helius {'not used (no key)' if market.get('has_key') is False else 'up' if market.get('helius_connected') else 'down'}, "
            f"all of pump.fun {'up' if market.get('public_logs_connected') else 'down'} ({market.get('discovered', 0)} older coins discovered), "
            f"new coins followed from birth {market.get('followed', 0)}",
            f"- Tiers: {market.get('tiers', {})}",
            f"- Engine counters: {engine.get('stats', {})}",
            f"- Safe mode: {engine.get('safe_mode')} {engine.get('safe_reason', '')}; paused: {engine.get('paused')}",
            f"- Rug model: {trainer.get('model')}; last refit: {trainer.get('last_refit', 'not yet')}; labelled outcomes: {trainer.get('snapshots', {})}",
            "", "## Closest to a trade (latest check per coin, last 3 minutes)", "",
            "| Coin | Mint | Progress | Closest bot | Checks passed | Blocked by | Value | Needs |", "|---|---|---|---|---|---|---|---|",
        ]
        for e in think.get("closest", []):
            d = self.decision(e["id"])
            top = (d.get("verdicts") or [{}])[0]
            lines.append(f"| {e['symbol']} | `{e['mint']}` | {e.get('progress')}% | {top.get('bot_id', '')} | {top.get('passed', 0)}/{top.get('total', 0)} "
                         f"| {top.get('label', '') if top.get('key') else 'nothing (would buy)'} | {top.get('value', '')} | {top.get('need', '')} |")
        lines += ["", "## Entry rules per bot (live parameters)", ""]
        for r in self._q("SELECT bot_id, strategy_type, generation, params_json, total_trades, net_pnl_lamports FROM bot_genomes WHERE is_alive = 1 ORDER BY bot_id"):
            params = orjson.loads(r["params_json"])
            lines.append(f"- **{r['bot_id']}** ({strategies.get(r['bot_id'], r['strategy_type'])}, gen {r['generation']}, {r['total_trades']} trades, "
                         f"net {_sol(r['net_pnl_lamports']):+.4f} SOL): " + ", ".join(f"{k}={v}" for k, v in params.items()))
        lines += ["", f"## Decision log (newest first, last {hours:g} h)", ""]
        for e in [e for e in think.get("events", []) if (e["ts"] or 0) >= since_ms][:250]:
            stamp = time.strftime("%H:%M:%S", time.localtime((e["ts"] or 0) / 1000))
            lines.append(f"- {stamp} [{e['kind']}] {e['title']}. {e.get('detail', '')} (`{e.get('mint', '')}`)")
        lines += ["", "## Trades in the window", "", "| Opened | Bot | Coin | Status | Why it bought | Why it sold | Net SOL | Return |", "|---|---|---|---|---|---|---|---|"]
        for t in self._trade_rows("WHERE p.entry_signal_ts_ms >= ?", (since_ms,), 200):
            lines.append(f"| {time.strftime('%H:%M:%S', time.localtime(t['opened'] / 1000))} | {t['bot_id']} | {t['symbol']} | {t['status']} | {t['entry_reason']} "
                         f"| {t['exit_reason']} | {'' if t['net_sol'] is None else f'{t['net_sol']:+.5f}'} | {'' if t['roi'] is None else f'{t['roi']:+.1f}%'} |")
        lines += ["", "## Recent errors", ""] + [f"- {e['time']} {e['text']}" for e in health.get("errors", [])] or ["- none"]
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        path = EXPORT_DIR / f"thinking-{time.strftime('%Y%m%d-%H%M%S')}.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(path)])  # noqa: S603,S607  # show the file, ready to drag into a chat
        return {"ok": True, "path": str(path), "lines": len(lines)}

    # ------------------------------------------------------------------ coins

    @_safe
    def coins(self) -> dict[str, Any]:
        bus = self._attached()
        if bus is None:
            return {"running": False, "coins": []}
        records = sorted(bus.table.iter_live(), key=lambda r: float(r["progress_pct"]), reverse=True)[:150]
        mints = [str(Pubkey.from_bytes(bytes(r["mint"]))) for r in records]
        names = self._symbols(mints)

        def num(value: Any) -> float | None:
            v = float(value)
            return None if v != v else round(v, 4)

        coins = []
        for mint, r in zip(mints, records, strict=True):
            flags = int(r["flags"])
            coins.append({
                "mint": mint, "symbol": names.get(mint, {}).get("symbol") or _short(mint), "name": names.get(mint, {}).get("name", ""),
                "progress": round(float(r["progress_pct"]), 2), "mcap_sol": round(float(r["mcap_sol"]), 1),
                "inflow_30s": round(float(r["buy_sol"][1]) - float(r["sell_sol"][1]), 3), "buyers_60s": int(r["unique_buyers_60s"]),
                "signer_ratio": num(r["signer_ratio"]), "gini": num(r["trade_gini"]), "top10": num(r["top10_pct"]), "dev": num(r["dev_pct"]),
                "bundled": num(r["slot0_bundler_pct"]), "trades_seen": int(r["trades_seen"]), "observed_s": round(float(r["observed_s"]), 0),
                "audited": bool(flags & STATE_AUDITED), "trade_data": bool(flags & STATE_TRADE_DATA), "migrated": bool(flags & STATE_MIGRATED),
            })
        return {"running": True, "coins": coins, "market": read_status("market") or {}}

    # ------------------------------------------------------------------ crash radar

    @staticmethod
    def _this_run(name: str, runtime: dict[str, Any] | None) -> dict[str, Any]:
        """A status file, with its age. Empty when the bot is off or has not written it since it started."""
        status = (read_status(name) or {}) if runtime else {}
        written = float(status.get("ts") or 0)
        return {**status, "age_s": round(max(0.0, time.time() - written), 1)} if runtime and written >= float(runtime["started"]) else {}

    def _radar_learned(self) -> dict[str, Any]:
        """What the model in use has learned from, its last rounds of training, and how many new crashes wait. Read again only when a file changed."""
        from radar.grow import HISTORY, MIN_NEW, history, new_crashes
        from radar.predict import OWN_WEIGHTS, Radar
        from radar.watch import HOME

        files = [p.stat().st_mtime if p.exists() else 0.0 for p in (HOME / OWN_WEIGHTS, HOME / HISTORY)] + [max((p.name for p in HOME.glob("coins_*.npz")), default="")]
        if files != self._radar_files:
            model, rounds = Radar.newest(HOME), history(HOME)
            meta, most = model.meta, (model.second or model).meta  # the second radar has also learned everything the first one knows
            self._radar_facts = {"own": model.own, "coins": most["coins"], "crashes": most["crashes"], "alarm": round(100 * meta["alarm"], 1),
                                 "promise": round(100 * meta.get("promise", 0), 1), "promised_on": meta.get("promised_on"), "waiting": self._radar_facts.get("waiting"), "needed": MIN_NEW,
                                 "rounds": len(rounds), "won": sum(bool(r.get("used")) for r in rounds), "last": rounds[-6:][::-1]}
            self._radar_files = files
            # Two weeks of collected coins take half a minute to count, so the page does not wait for it
            threading.Thread(target=lambda facts=self._radar_facts: facts.update(waiting=new_crashes(HOME)), daemon=True).start()
        return self._radar_facts

    def _pilot_learned(self) -> dict[str, Any]:
        """The same for the AI pilot, and how its paper trades end compared with what it promised."""
        from pilot import grow
        from pilot.model import OWN, REALITY, Pilot
        from radar.watch import HOME

        files = [p.stat().st_mtime if p.exists() else 0.0 for p in (HOME / OWN, HOME / grow.HISTORY, HOME / REALITY, HOME / grow.TROUBLE)] + [max((p.name for p in HOME.glob("coins_*.npz")), default="")]
        if files != self._pilot_files:
            pilot, rounds = Pilot.newest(HOME), grow.history(HOME)
            self._pilot_facts = {"coins": pilot.meta["coins"], "senses": pilot.meta.get("senses", ""), "own": files[0] > 0, "rounds": len(rounds), "last": rounds[-1] if rounds else None, "stumbled": grow.stumbled(HOME), "needed": grow.MIN_NEW, "waiting": self._pilot_facts.get("waiting"),
                                 "reality": orjson.loads((HOME / REALITY).read_bytes()) if files[2] else None}
            self._pilot_files = files
            threading.Thread(target=lambda facts=self._pilot_facts: facts.update(waiting=grow.new_coins(HOME)), daemon=True).start()
        return self._pilot_facts

    @_safe
    def radar(self) -> dict[str, Any]:
        """The Radar view: what the crash radar hears right now (written by radar/board.py) and what it has learned so far."""
        from ipc import quick_settings as quick

        runtime = self._runtime()
        screen, market, settings = self._this_run("radar", runtime), self._this_run("market", runtime), quick.load()
        for coin in screen.get("coins", []):
            coin["symbol"] = coin.get("symbol") or _short(coin["mint"])
        try:
            learned = self._radar_learned()
        except Exception as exc:  # a file is damaged or just being replaced: the live part still works
            learned = {"error": str(exc)}
        try:
            pilot = self._pilot_learned()
        except Exception as exc:
            pilot = {"error": str(exc)}
        return {"pilot": pilot, "running": runtime is not None, "up_s": round(time.time() - float(runtime["started"])) if runtime else 0, "screen": screen, "old": screen.get("age_s", 0) > RADAR_OLD_S,
                "learned": learned, "learns": settings["radar_learns"], "whole_market": settings["whole_market"], "behind_s": market.get("behind_s"),
                "slow": bool(market.get("slow")), "resting": bool(market.get("market_rests")), "connected": market.get("public_logs_connected")}

    # ------------------------------------------------------------------ health & costs

    @staticmethod
    def _log_errors(limit: int = 15) -> list[dict[str, str]]:
        lines: list[str] = []
        for path in LOG_DIR.glob("*.log"):
            try:
                with path.open("rb") as handle:
                    handle.seek(max(0, path.stat().st_size - 65536))
                    tail = handle.read().decode("utf-8", errors="replace").splitlines()
            except OSError:
                continue
            lines += [line for line in tail if " ERROR " in line or " CRITICAL " in line]
        lines.sort()
        return [{"time": line[:19], "text": line[24:300]} for line in lines[-limit:]][::-1]

    def _social_sources(self) -> dict[str, Any]:
        """Who calls coins on Telegram and DEX Screener, and what those coins did after the post (trainer/social_leads.py)."""
        try:
            rows = self._q(
                """SELECT source_key, COUNT(*) AS leads, SUM(outcome IS NOT NULL AND outcome != 'unknown') AS labelled,
                          SUM(outcome = 'graduated') AS graduated, SUM(outcome = 'pumped') AS pumped, SUM(outcome = 'dumped') AS dumped,
                          SUM(outcome = 'late') AS late FROM social_leads GROUP BY source_key""")
            recent = self._q("SELECT l.ts, l.source_key, l.mint, l.outcome, l.progress_at FROM social_leads l ORDER BY l.ts DESC LIMIT 12")
        except Exception:
            return {"sources": [], "recent": []}
        sources = []
        for r in rows:
            labelled = int(r["labelled"] or 0)
            hits = int(r["graduated"] or 0) + int(r["pumped"] or 0)
            sources.append({"source": r["source_key"], "leads": int(r["leads"]), "labelled": labelled, "hits": hits, "dumped": int(r["dumped"] or 0),
                            "late": int(r["late"] or 0), "score": (hits + 1.0) / (labelled + 4.0)})
        sources.sort(key=lambda x: (-x["labelled"], -x["score"]))
        names = self._symbols([r["mint"] for r in recent])
        return {"sources": sources[:15], "total": len(sources),
                "recent": [{"ts": r["ts"] * 1000, "source": r["source_key"], "mint": r["mint"],
                            "symbol": names.get(r["mint"], {}).get("symbol") or _short(r["mint"]), "outcome": r["outcome"] or "waiting",
                            "progress": r["progress_at"]} for r in recent]}

    @_safe
    def health(self) -> dict[str, Any]:
        bus = self._attached()
        processes = []
        credits = []
        if bus is not None:
            now_ns = time.time_ns()
            for role, (pid, beat, restarts) in bus.counters.heartbeats().items():
                if not pid:
                    continue
                age = (now_ns - beat) / 1e9 if beat else None
                processes.append({"role": role, "pid": pid, "age_s": age, "restarts": restarts, "ok": age is not None and age < 30})
            for column in CREDIT_COLUMNS:
                name = column.removeprefix("credits_")
                credits.append({"name": name, "used": round(bus.counters.total(column), 1),
                                "cap": round(self._settings.helius_daily_credit_budget * DEFAULT_QUOTAS.get(name, 0.0))})
        genomes = self._q("SELECT MAX(generation) AS gen, COUNT(*) AS alive FROM bot_genomes WHERE is_alive = 1")
        wallets = self._q("SELECT COUNT(*) AS n, SUM(is_blacklisted) AS bait FROM tracked_wallets")
        return {
            "running": bus is not None,
            "processes": processes,
            "credits": credits,
            "ws_mb": round(bus.counters.total("ws_bytes") / 1e6, 1) if bus is not None else None,
            "engine": read_status("engine") or {},
            "market": read_status("market") or {},
            "trainer": read_status("trainer") or {},
            "brain": read_status("brain") or {},
            "social_sources": self._social_sources(),
            "generation": genomes[0]["gen"] if genomes else None,
            "wallets": wallets[0] if wallets else {},
            "alerts": self._q("SELECT ts_ms, source, title, detail FROM alerts ORDER BY ts_ms DESC LIMIT 20"),
            "errors": self._log_errors(),
        }

    @_safe
    def costs(self) -> dict[str, Any]:
        totals = self._q(
            "SELECT COUNT(*) AS n, SUM(entry_spend_lamports) AS volume, "
            "SUM(entry_protocol_fee + entry_creator_fee + exit_protocol_fee + exit_creator_fee) AS curve_fees, "
            "SUM(entry_tx_fee_lamports + exit_tx_fee_lamports) AS network_fees, SUM(entry_tip_lamports + exit_tip_lamports) AS tips, "
            "SUM(net_realized_pnl_lamports) AS net "
            f"FROM positions_ledger WHERE status IN ({','.join('?' * len(_CLOSED))})",
            _CLOSED,
        )
        t = totals[0] if totals else {}
        n = int(t.get("n") or 0)
        days = self._q("SELECT day, SUM(credits) AS credits FROM credit_ledger WHERE subsystem != 'ws_bytes' GROUP BY day ORDER BY day DESC LIMIT 14")
        spend = self._q("SELECT day, service, usd, sol_lamports, units FROM spend_ledger ORDER BY day DESC LIMIT 30")
        curve, network, tips = int(t.get("curve_fees") or 0), int(t.get("network_fees") or 0), int(t.get("tips") or 0)
        volume = int(t.get("volume") or 0)
        return {
            "trades": n,
            "curve_fees_sol": _sol(curve), "network_fees_sol": _sol(network), "tips_sol": _sol(tips),
            "total_costs_sol": _sol(curve + network + tips), "volume_sol": _sol(volume), "net_sol": _sol(t.get("net")),
            "cost_per_trade_sol": _sol((curve + network + tips) / n) if n else None,
            "cost_pct_of_volume": (100.0 * (curve + network + tips) / volume) if volume else None,
            "credit_days": list(reversed(days)), "credit_budget": self._settings.helius_daily_credit_budget,
            "spend": [{**s, "sol": _sol(s["sol_lamports"])} for s in spend],
        }
