"""Market regime: is the trench hot or cold right now? (the "cold market brake")

Hot and cold stretches persist for an hour or two. Measured on ~1,000 recorded coins with only results that were already
known at the moment of entry: after the coins of the last 2 hours averaged worse than -5%, the next coins averaged -10.4%;
after a warm 2 hours (better than +5%) they averaged +7.1% (cold below warm on each of the 3 days). Live Final Stretch
trades agreed: the 89 trades made in a cold market lost 0.687 SOL, the other 161 lost 0.135. The pattern fades after
about 3 hours, and the clock time of day showed no stable effect, so this reading is what a bot checks instead.

The reading: every coin that crossed 62% of its curve in the last 2 hours is "bought" there with neutral exits (sell on
a single 3% sell, -60% stop, 1 h at most, graduation); the reading is the average result of those whose outcome is already
known. A coin whose recorded trades simply stop is counted only after it has been quiet for 10 minutes.

The same code computes it live (``job_live``: the trainer every 2 minutes, from the recorded trades, into
data/status/regime.json, read by the math workers) and on the replay (``per_mint``: every corpus row, so the rule
search can test a ``min_market_roi`` brake on coins it never saw).
"""

from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from trainer import replay as rp

CROSS_PROGRESS = 62.0
LOOKBACK_S = 2 * 3600.0
MIN_COINS = 8  # fewer known results than this: no reading
QUIET_S = 600.0  # a coin with no trade for this long has finished; its open neutral position is valued where it stopped
SPEND = 0.09e9
NEUTRAL = {"reflex_sell_pct_supply": 3.0, "exit_on_dev_sell": True, "stop_loss_pct": 60.0, "trailing_stop_pct": 90.0, "max_hold_s": 3600,
           "partial_exit_progress": 100.5, "partial_exit_fraction": 1.0, "stop_progress_drop": 30.0, "stagnation_s": 10**7,
           "stagnation_min_gain": 0.0}
_REAL_TOK0 = 793_100_000_000_000


def outcomes(c: rp.Corpus) -> np.ndarray:
    """(crossed 62% at, result known at, ROI %) for every coin of the corpus that crossed 62%."""
    out = []
    for k in range(c.coins):
        lo, hi = int(c.offsets[k]), int(c.offsets[k + 1])
        idx = np.flatnonzero(c.m[lo:hi, 1] >= CROSS_PROGRESS)
        if not len(idx):
            continue
        i = lo + int(idx[0])
        sim = rp.simulate_position(c, k, i, NEUTRAL, SPEND, landing=False)  # the brake's levels were set on this scale
        if sim is None:
            continue
        known = float(sim.t_exit) + (QUIET_S if sim.exit_reason == "tape_end" else 0.0)
        out.append((float(c.m[i, 0]), known, 100.0 * float(sim.net) / float(sim.cost)))
    return np.array(out, dtype=float).reshape(-1, 3)


def reading(ev: np.ndarray, t: float) -> tuple[float | None, int]:
    """(average result of the coins that crossed 62% in the 2 hours before ``t`` and whose outcome was known by ``t``, count)."""
    if not len(ev):
        return None, 0
    sel = (ev[:, 0] >= t - LOOKBACK_S) & (ev[:, 0] <= t) & (ev[:, 1] <= t)
    n = int(sel.sum())
    return (round(float(ev[sel, 2].mean()), 2) if n >= MIN_COINS else None), n


def per_mint(c: rp.Corpus) -> dict[str, np.ndarray]:
    """The reading at every corpus row (NaN without enough known results), keyed by coin like the out-of-fold risks."""
    ev = outcomes(c)
    if not len(ev) or not len(c.m):
        return {}
    minute = np.floor(c.m[:, 0] / 60.0).astype(np.int64)
    values = np.full(len(c.m), np.nan)
    for mm in np.unique(minute):
        value, _n = reading(ev, float(mm) * 60.0 + 59.0)
        if value is not None:
            values[minute == mm] = value
    return {c.mints[k]: values[int(c.offsets[k]):int(c.offsets[k + 1])] for k in range(c.coins)}


def label(value: float | None) -> str:
    if value is None:
        return "no reading"
    return "cold" if value < -5.0 else "warm" if value > 5.0 else "normal"


def job_live(db_path: str, now: float | None = None) -> dict[str, Any]:
    """The live reading from the recorded trades (process pool job): rebuild the recently crossing coins with the replay's
    own tape code and simulator, so live and replay readings agree."""
    from filters.anti_rug_ml import RugModel

    now = time.time() if now is None else now
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    threshold = int((1.0 - CROSS_PROGRESS / 100.0) * _REAL_TOK0)
    tapes = []
    try:
        mints = [r[0] for r in conn.execute("SELECT DISTINCT mint FROM trades WHERE real_tok <= ? AND ts >= ?", (threshold, int(now - LOOKBACK_S)))]
        model = RugModel()
        for mint in mints:
            first = conn.execute("SELECT MIN(ts) FROM trades WHERE mint = ? AND real_tok <= ?", (mint, threshold)).fetchone()[0]
            if first is None or float(first) < now - LOOKBACK_S - 60:
                continue  # crossed before the window
            trades = conn.execute("SELECT ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok FROM trades "
                                  "WHERE mint = ? ORDER BY ts, rowid", (mint,)).fetchall()
            audit_row = conn.execute("SELECT * FROM token_audit_cache WHERE mint_address = ?", (mint,)).fetchone()
            if trades:
                tape = rp._tape_from_trades(mint, [tuple(r) for r in trades], audit_row, model, now)  # the reading does not look at the crowd
                if len(tape.rows):
                    tapes.append(tape)
    finally:
        conn.close()
    ev = outcomes(rp.Corpus.build(tapes)) if tapes else np.zeros((0, 3))
    value, n = reading(ev, now)
    crossing = int(np.sum((ev[:, 0] >= now - LOOKBACK_S))) if len(ev) else 0
    return {"roi": value, "coins": n, "crossing": crossing, "label": label(value), "lookback_h": LOOKBACK_S / 3600.0,
            "computed": round(now, 1), "ok": not (value is not None and math.isnan(value))}
