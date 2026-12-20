"""Live calibration: the replay must never be kinder than reality.

Every real training trade (compete-match trades excluded) is replayed from its real entry second with the exact rules the bot had
at that moment (the ``rule_changes`` history). Where the replay exits the same way as the real trade, the proceeds are compared
per exit type, like for like:

- graduation sales without a hold: the share of the completion price a sale really gets (``MIGRATED_HAIRCUT``);
- graduation sales after a post-graduation hold: what the hold really added (``POST_GRAD_HOLD_GAIN``);
- forced sells into a falling market (stop loss, panic sells, creator sells, progress stop, stalls, trailing stop): the extra
  slippage beyond the curve math (``EXIT_SLIPPAGE``).

On 2026-11-19 (387 trades) the replay was 0.96 SOL kinder than reality: graduation sales -0.45 SOL (some pools crash right after
migration), stop losses -0.20 SOL (live stops fill below the once-a-second replay price), panic sells -0.09. Every training session
measures again; values need 15+ like-for-like trades and stay inside sane bounds. ``apply`` sets them in the replay module; the
training jobs re-apply them whenever the file changes, so every process replays with the same calibration.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from config import DATA_DIR

CAL_PATH = DATA_DIR / "replay" / "calibration.json"
MIN_N = 10
BOUNDS = {"haircut": (0.80, 0.97), "hold_gain": (1.0, 1.40), "slip": (0.0, 0.12)}
SLIP_KEYS = ("stop_loss", "reflex", "dev_sold", "stagnation", "progress_stop", "trailing_stop")
_applied: dict[str, Any] = {"mtime": None}


def category(reason: str) -> str:
    """Group exit reasons the way the replay applies slippage."""
    reason = str(reason or "")
    if reason.startswith("reflex") or reason in ("whale_dump",):
        return "reflex"
    if reason in ("migrated", "migrated_hold"):
        return "migrated"
    return reason.split(":")[0]


def params_at(changes: list[tuple[int, dict[str, Any], dict[str, Any]]], current: dict[str, Any], ts_ms: int) -> dict[str, Any]:
    """A bot's rules at ``ts_ms``: the newest change before it, else the old rules of the first change after it, else today's."""
    before = [new for t, _old, new in changes if t <= ts_ms]
    if before:
        return before[-1]
    after = [old for t, old, _new in changes if t > ts_ms]
    return after[0] if after else current


def training_trades(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Closed Final Stretch trades the bots' own rules made (compete-match trades are the AI's, not the rules')."""
    windows = [(float(s), float(e or en) + 120.0, set(json.loads(cfg).get("bots") or []))
               for s, e, en, cfg in conn.execute("SELECT started_ts, ended_ts, ends_ts, config_json FROM arena_matches")]
    out = []
    for bot, mint, ts, spend, net, ex in conn.execute(
            "SELECT bot_id, mint_or_symbol, entry_signal_ts_ms, entry_spend_lamports, net_realized_pnl_lamports, exit_reason FROM positions_ledger "
            "WHERE strategy_type = 'final_stretch' AND closed_ts_ms IS NOT NULL AND status != 'REVERTED_ENTRY' AND exit_reason NOT LIKE 'arena%' "
            "AND exit_reason != 'migrated_late'"):
        if any(bot in bots and s <= ts / 1000.0 <= e for s, e, bots in windows):
            continue
        out.append({"bot": bot, "mint": mint, "ts": int(ts), "spend": float(spend or 0), "net": float(net or 0), "exit": str(ex or "")})
    return out


def _neutral(rp: Any) -> tuple[float, float, dict[str, float]]:
    saved = (rp.MIGRATED_HAIRCUT, rp.POST_GRAD_HOLD_GAIN, dict(rp.EXIT_SLIPPAGE))
    rp.MIGRATED_HAIRCUT, rp.POST_GRAD_HOLD_GAIN, rp.EXIT_SLIPPAGE = 1.0, 1.0, {}
    return saved


def measure(db_path: Path, corpus: Any = None) -> dict[str, Any]:
    """Measure every factor on the real trades (seconds)."""
    from trainer import replay as rp
    from trainer.training import recent_tapes

    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        current = {b: json.loads(p) for b, p in conn.execute("SELECT bot_id, params_json FROM bot_genomes")}
        changes: dict[str, list[tuple[int, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for bot, ts, old, new in conn.execute("SELECT bot_id, ts_ms, old_json, new_json FROM rule_changes ORDER BY ts_ms"):
            changes[bot].append((int(ts), json.loads(old), json.loads(new)))
        trades = training_trades(conn)
    finally:
        conn.close()
    if corpus is None:
        tapes = recent_tapes(days=14)
        with contextlib.suppress(Exception):
            rp.add_creator_history(tapes, Path(db_path))
        corpus = rp.Corpus.build(tapes)
    index = {m: k for k, m in enumerate(corpus.mints)}
    before = (rp.MIGRATED_HAIRCUT, rp.POST_GRAD_HOLD_GAIN, dict(rp.EXIT_SLIPPAGE))
    sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])  # group -> [real proceeds, neutral replay proceeds, n]
    sims: list[tuple[dict[str, Any], dict[str, Any], int, int]] = []
    saved = _neutral(rp)
    try:
        for tr in trades:
            k = index.get(tr["mint"])
            if k is None or tr["bot"] not in current:
                continue
            lo, hi = int(corpus.offsets[k]), int(corpus.offsets[k + 1])
            t_sig = tr["ts"] / 1000.0
            i = lo + int(np.searchsorted(corpus.m[lo:hi, 0], t_sig, side="right")) - 1
            if i < lo or t_sig - corpus.m[i, 0] > 30:
                continue
            p = rp.with_bounds(params_at(changes[tr["bot"]], current[tr["bot"]], tr["ts"]))
            sim = rp.simulate_position(corpus, k, i, p, tr["spend"])
            if sim is None:
                continue
            sims.append((tr, p, k, i))
            real_cat, sim_cat = category(tr["exit"]), category(sim.exit_reason)
            if real_cat != sim_cat:
                continue
            group = real_cat
            if real_cat == "migrated":
                group = "migrated_hold" if tr["exit"] == "migrated_hold" else "migrated"
            sums[group][0] += tr["net"] + sim.cost
            sums[group][1] += sim.net + sim.cost
            sums[group][2] += 1
    finally:
        rp.MIGRATED_HAIRCUT, rp.POST_GRAD_HOLD_GAIN, rp.EXIT_SLIPPAGE = saved

    def factor(group: str) -> tuple[float | None, int]:
        real, sim, n = sums.get(group, [0.0, 0.0, 0])
        return (real / sim if n >= MIN_N and sim > 0 else None), int(n)

    cal: dict[str, Any] = {"measured_ts": time.time(), "trades": len(sims), "n": {}, "slippage": {}}
    haircut, n_mig = factor("migrated")
    cal["n"]["migrated"] = n_mig
    if haircut is not None:
        cal["migrated_haircut"] = round(min(max(haircut, BOUNDS["haircut"][0]), BOUNDS["haircut"][1]), 4)
    held, n_hold = factor("migrated_hold")
    cal["n"]["migrated_hold"] = n_hold
    if held is not None:
        base = cal.get("migrated_haircut", before[0])
        cal["post_grad_hold_gain"] = round(min(max(held / base, BOUNDS["hold_gain"][0]), BOUNDS["hold_gain"][1]), 4)
    for key in SLIP_KEYS:
        f, n = factor(key)
        cal["n"][key] = n
        if f is not None:
            cal["slippage"][key] = round(min(max(1.0 - f, BOUNDS["slip"][0]), BOUNDS["slip"][1]), 4)
    # how far the replay is from reality on every matched trade, before and after
    real_total = sum(tr["net"] for tr, _p, _k, _i in sims) / 1e9

    def replay_total() -> float:
        total = 0.0
        for tr, p, k, i in sims:
            sim = rp.simulate_position(corpus, k, i, p, tr["spend"])
            total += (sim.net if sim is not None else 0.0) / 1e9
        return total

    cal["real_sol"] = round(real_total, 4)
    cal["replay_before_sol"] = round(replay_total(), 4)
    apply(cal, rp)
    cal["replay_after_sol"] = round(replay_total(), 4)
    rp.MIGRATED_HAIRCUT, rp.POST_GRAD_HOLD_GAIN, rp.EXIT_SLIPPAGE = before[0], before[1], before[2]
    return cal


def apply(cal: dict[str, Any] | None, rp: Any = None) -> None:
    """Set the measured values in the replay module (missing ones keep the module defaults)."""
    if not cal:
        return
    if rp is None:
        from trainer import replay as rp
    if isinstance(cal.get("migrated_haircut"), (int, float)) and math.isfinite(cal["migrated_haircut"]):
        rp.MIGRATED_HAIRCUT = float(cal["migrated_haircut"])
    if isinstance(cal.get("post_grad_hold_gain"), (int, float)) and math.isfinite(cal["post_grad_hold_gain"]):
        rp.POST_GRAD_HOLD_GAIN = float(cal["post_grad_hold_gain"])
    slip = dict(rp.EXIT_SLIPPAGE)
    for key, value in (cal.get("slippage") or {}).items():
        if key in SLIP_KEYS and isinstance(value, (int, float)):
            slip[key] = float(value)
    rp.EXIT_SLIPPAGE = slip


def load(path: Path = CAL_PATH) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save(cal: dict[str, Any], path: Path = CAL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cal, indent=1), encoding="utf-8")
    tmp.replace(path)


def ensure_applied(path: Path = CAL_PATH) -> None:
    """Apply the saved calibration in this process once per file change (cheap: one stat call)."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return
    if _applied.get("mtime") != mtime:
        apply(load(path))
        _applied["mtime"] = mtime


def job_calibrate(db_path: str) -> dict[str, Any]:
    """Process-pool job: measure on the real trades, save and apply."""
    cal = measure(Path(db_path))
    save(cal)
    ensure_applied()
    return cal


def describe(cal: dict[str, Any]) -> str:
    slip = ", ".join(f"{k.replace('_', ' ')} {100 * v:.1f}%" for k, v in (cal.get("slippage") or {}).items())
    return (f"replay calibrated on {cal.get('trades')} real trades: graduation sales x{cal.get('migrated_haircut', '?')}, after a hold "
            f"x{cal.get('post_grad_hold_gain', '?')}; exit slippage {slip or 'unchanged'}. Replay of those trades {cal.get('replay_before_sol'):+.3f} -> "
            f"{cal.get('replay_after_sol'):+.3f} SOL vs real {cal.get('real_sol'):+.3f}")
