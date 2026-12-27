"""Trade-by-trade replay of recorded coins: what would a bot's rules have done? (the core of deep training)

Every coin the bot watched is in the ``trades`` table: each trade with the bonding-curve state right after it. The
replay feeds those trades through the same :class:`TokenFeatures` the live math workers use, checks the Final
Stretch entry rules (and the anti-rug gate) on the same snapshot fields, and exits with the engine's rules: the
tick reflex on big or creator sells, stop loss, trailing stop, max hold, partial take-profit, progress stop,
stagnation and graduation. Fills use the exact curve formulas with the fees measured on the bot's own fills
(0.95% protocol + 0.30% creator per side), network fees plus tip, and about one second of landing delay on the way in
and on the way out: a buy fails when the price ran away meanwhile, and a sale gets the worse of the two prices, as in
the engine. A coin that graduates while held is sold at its own pool's recorded price, or at what the bots' 460
published sales after a graduation got on average.

Until 2026-12-23 sales landed at the very price that triggered them and a graduation paid 5% more than it really did.
Checked slot by slot on recorded coins that made the replay 2-3 points a trade too kind, while the bots were losing
3.8% a trade: rules that lose money passed as winners.

Not modelled, so read the numbers as "the rules on their own": the learned win-odds gate (it was fitted on these
same coins and would flatter itself), hype scores, other bots crowding a coin, and the shared wallet's caps.

The feature pass is the slow part, so each coin is computed once and kept in ``data/replay/corpus.pkl``. The corpus
outlives the 7-day ``trades`` retention: training keeps learning from older coins after the raw trades are pruned.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
import random
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

from config import DATA_DIR
from filters.anti_rug_ml import RugModel, risk_vector
from ipc import quick_settings as quick
from math_engine.bonding_curve import CurveState
from math_engine.features import TokenFeatures
from strategies.overrides import MAX_P_DUMP as OVERRIDE_MAX_P_DUMP
from strategies.overrides import near as override_near
from strategies.params import clamp_params, specs
from streams.crowd import CREW_MEMORY_S, CrewHistory, Crowd, unpack
from streams.graduates import effective

logger = logging.getLogger("trench.replay")

CORPUS_PATH = DATA_DIR / "replay" / "corpus.pkl"
CORPUS_VERSION = 3  # 3: who is behind the coin (sellers, wallets, crew) and pool prices after graduation; older corpora are upgraded, not thrown away
SUPPLY = 1_000_000_000_000_000
FEE_BPS = 125  # protocol 0.95% + creator 0.30% per side, measured on the bot's own fills
TX_COSTS = 30_000  # network fee + priority fee + tip per transaction (lamports), measured
# A bot that rides the buying after graduation (post_grad_hold_s > 0) sold at x1.017 of the completion price on average, after fees: 460
# published trades (results/paper_trades.csv, median x1.00, a quarter of them under x0.76). It was 1.15 before, from the first 15 trades.
POST_GRAD_HOLD_GAIN = 1.017 / 0.93
AMM_FEE = 0.0125  # selling on PumpSwap
LAND_S = 1.0  # a sale reaches the chain about this long after the price that caused it
SLIPPAGE_BPS = 300  # a buy fails when it would get this much less than at the signal (a bot's slippage_bps overrides it)
MIGRATED_HAIRCUT = 0.93  # value of a held coin's tokens right after graduation, as a share of the completion price
# (2026-11-19, 49 paper sales within 10 min of graduation, with the token account's rent refund (~0.002 SOL) taken out of the
# fill: median 0.949, mean 0.922; sales worth 0.03 SOL+ mean 0.935. A short-lived 0.98 had counted the rent refund as
# proceeds, which made the replay overvalue graduations by ~12 points of ROI against live trades (tools/research/exp_exit_calibration.py).)
# Extra cost of an exit beyond the curve math, as a share of the proceeds, calibrated on the bot's 215 real trades when the replay still
# sold at the triggering price. Only for readings that were calibrated that way (``landing=False``, trainer/regime.py).
EXIT_SLIPPAGE = {"reflex": 0.027, "dev_sold": 0.027, "stagnation": 0.007}
FIRE_COOLDOWN_S = 1800.0  # a math worker fires a bot at most once per coin per 30 minutes
MIN_PROGRESS = 50.0  # eval points start once a coin first reaches this progress
SETTLED_AFTER_S = 3600.0  # a coin whose last trade is older than this will not change any more
GRADUATION_GRACE_S = 900.0  # a graduation this soon after the tape ends counts as "graduated while held"

# column order of the eval-point matrix (float64): one row per second with trades, once the coin reached MIN_PROGRESS
COLS = ("t", "progress", "in30", "bs30", "u60", "ur60", "sr60", "gini", "cv", "vel", "obs", "dev_sold", "max_sell60", "p_rug", "vs", "vt", "sellers", "wallets", "crew",
        "top1")
_C = {name: i for i, name in enumerate(COLS)}


@dataclass(slots=True)
class Tape:
    """One coin, ready to replay."""

    mint: str
    n_trades: int
    first_ts: float
    last_ts: float
    rows: np.ndarray  # (n, len(COLS)) float64
    sell_t: np.ndarray  # every sell after the coin reached MIN_PROGRESS: second, % of supply, by the creator
    sell_pct: np.ndarray
    sell_dev: np.ndarray
    complete_t: float  # second the curve completed inside the tape, nan if it did not
    completion_price: float  # lamports per base unit at completion (from the last state), for graduation exits
    graduated_ts: float  # from the audit cache (nan if unknown)
    audit: dict[str, Any] | None
    settled: bool
    pool: tuple[tuple[float, float], ...] = ()  # (seconds after graduation, pool price in lamports per base unit), from grad_samples


@dataclass(slots=True)
class Corpus:
    """All tapes concatenated so entry rules are checked for every coin with a few numpy operations."""

    mints: list[str]
    tapes: list[Tape]
    offsets: np.ndarray  # coin c owns rows offsets[c]:offsets[c+1]
    m: np.ndarray  # concatenated rows
    coin_of_row: np.ndarray
    audit_cols: np.ndarray  # (coins, 9): audited, auth_ok, top10, dev, bundler, launches, creator prior, prior graduates, dev buy %
    copycat: np.ndarray  # (coins,) bool
    p_dump: np.ndarray | None = None  # out-of-fold dump risk per row (trainer/dump_model.py), NaN where unknown
    oof: dict[str, np.ndarray] | None = None
    market_roi: np.ndarray | None = None  # the market reading per row (trainer/regime.py), NaN where there is none
    market: dict[str, np.ndarray] | None = None

    @property
    def coins(self) -> int:
        return len(self.tapes)

    def col(self, name: str) -> np.ndarray:
        return self.m[:, _C[name]]

    def subset(self, keep: Callable[[Tape], bool]) -> Corpus:
        return Corpus.build([t for t in self.tapes if keep(t)], oof=self.oof, market=self.market)

    @staticmethod
    def build(tapes: Sequence[Tape], oof: Mapping[str, np.ndarray] | None = None, market: Mapping[str, np.ndarray] | None = None) -> Corpus:
        tapes = [t for t in tapes if len(t.rows)]
        sizes = np.array([len(t.rows) for t in tapes], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        m = np.concatenate([t.rows for t in tapes]) if tapes else np.zeros((0, len(COLS)))
        audit_cols = np.full((len(tapes), 9), np.nan)
        copycat = np.zeros(len(tapes), dtype=bool)
        for i, t in enumerate(tapes):
            a = t.audit
            if a is None:
                audit_cols[i, 0] = 0.0
                continue
            audit_cols[i, 0] = 1.0
            audit_cols[i, 1] = 0.0 if a.get("authorities_revoked") is False or a.get("critical_extensions") else 1.0
            for j, key in ((2, "top10_pct"), (3, "dev_pct"), (4, "bundler_pct"), (5, "creator_launches_72h"), (6, "creator_prior"),
                           (7, "creator_grads"), (8, "dev_buy_pct")):
                value = a.get(key)
                audit_cols[i, j] = float(value) if value is not None else np.nan
            copycat[i] = int(a.get("image_reuse", 0) or 0) + int(a.get("handle_reuse", 0) or 0) > 0
        p_dump = None
        if oof:
            p_dump = np.full(len(m), np.nan)
            for i, t in enumerate(tapes):
                values = oof.get(t.mint)
                if values is not None and len(values) == offsets[i + 1] - offsets[i]:
                    p_dump[offsets[i]:offsets[i + 1]] = values
        market_roi = None
        if market:
            market_roi = np.full(len(m), np.nan)
            for i, t in enumerate(tapes):
                values = market.get(t.mint)
                if values is not None and len(values) == offsets[i + 1] - offsets[i]:
                    market_roi[offsets[i]:offsets[i + 1]] = values
        return Corpus([t.mint for t in tapes], list(tapes), offsets, m, np.repeat(np.arange(len(tapes)), sizes), audit_cols, copycat,
                      p_dump, dict(oof) if oof else None, market_roi, dict(market) if market else None)


# --------------------------------------------------------------------------- building the corpus


def _audit_for(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None or (row["top10_holder_pct"] is None and row["mint_auth_revoked"] is None):
        return None  # never audited: the gate rejects it as "unaudited"
    revoked = None if row["mint_auth_revoked"] is None else bool(row["mint_auth_revoked"]) and bool(row["freeze_auth_revoked"])
    return {"authorities_revoked": revoked, "critical_extensions": [], "top10_pct": row["top10_holder_pct"], "dev_pct": row["dev_holder_pct"],
            "bundler_pct": row["slot0_bundler_pct"], "creator_launches_72h": row["deployer_rugs_72h"]}


def add_creator_history(tapes: Sequence[Tape], db_path: Path) -> None:
    """Fill each tape's audit with the creator's history as it stood when we first saw the coin (no look-ahead)."""
    from trainer import creators

    history = creators.load(db_path)
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        info = {m: (c, ct, d) for m, c, ct, d in conn.execute(
            "SELECT mint_address, creator_address, creation_ts, dev_initial_buy_tokens FROM token_audit_cache WHERE creator_address IS NOT NULL")}
    finally:
        conn.close()
    for t in tapes:
        if t.audit is None or t.mint not in info:
            continue
        creator, created, dev_buy = info[t.mint]
        prior, grads = creators.history_at(history.get(creator), t.mint, float(created or t.first_ts), t.first_ts)
        t.audit["creator_prior"], t.audit["creator_grads"] = prior, grads
        t.audit["dev_buy_pct"] = creators.dev_buy_pct(dev_buy)


def pool_prices(conn: sqlite3.Connection, mint: str) -> tuple[tuple[float, float], ...]:
    """(seconds after graduation, lamports per base unit) from the coin's own PumpSwap pool, as the market process read it. Until 2026-12-26 this ignored the
    17.6 virtual SOL of a pool, so the bots learned that graduated coins are worth 21% less than they are."""
    looks = [(float(t), float(base), float(quote)) for t, base, quote in conn.execute(
        "SELECT t_rel, base_reserve, quote_reserve FROM grad_samples WHERE mint = ? AND base_reserve > 0 AND quote_reserve > 0 ORDER BY t_rel", (mint,))]
    return tuple((t, 1e9 * effective(looks[0][2] / 1e9, looks[0][1], base) / base) for t, base, _ in looks)


BIRTH_TRADES = 60  # the creator's own first buy, when it was recorded, is among the first trades
FROM_BIRTH_S = 5.0  # a recording that starts this soon after the launch has the coin's whole life


def _column(row: Any, name: str) -> Any:
    """A column that may be missing (coins without an audit row, databases from before it existed)."""
    return row[name] if row is not None and name in row.keys() else None


def crew_history(conn: sqlite3.Connection, mints: Iterable[str]) -> CrewHistory:
    """What the bot could know about crash crews when it met these coins: the mass dumps from two days before the first of them on."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'mass_dumps'").fetchone():
        return CrewHistory(())  # the bot has not been started since it learned to recognise crews
    firsts = [ts for m in mints if (ts := conn.execute("SELECT MIN(ts) FROM trades WHERE mint = ?", (m,)).fetchone()[0]) is not None]
    since = min(firsts, default=0) - CREW_MEMORY_S
    return CrewHistory((float(ts), str(Pubkey.from_bytes(wallet)).encode(), coins)
                       for ts, part in conn.execute("SELECT ts, wallets FROM mass_dumps WHERE ts >= ?", (since,)) for wallet, coins in unpack(part))


def _tape_from_trades(mint: str, trades: Sequence[tuple[Any, ...]], audit_row: sqlite3.Row | None, model: RugModel, now: float,
                      crews: CrewHistory | None = None) -> Tape:
    """Feed one coin's trades through the live feature code; snapshot once per second (after that second's trades)."""
    creator = (audit_row["creator_address"] if audit_row is not None else None) or ""
    audit = _audit_for(audit_row)
    feats = TokenFeatures(creator=creator.encode() if creator else b"")
    # the live ledger of who is behind the coin, from the same code; it says nothing about a coin the bot found halfway up the curve
    born = _column(audit_row, "creation_ts")
    crowd = Crowd(from_birth=bool(trades) and born is not None and float(trades[0][0]) - float(born) <= FROM_BIRTH_S)
    announced = int(_column(audit_row, "dev_initial_buy_tokens") or 0)
    if any(str(t[1]) == creator and t[2] and abs(int(t[4]) - announced) <= 1_000_000 for t in trades[:BIRTH_TRADES]):
        announced = 0  # the creator's first buy is among the recorded trades: do not count it twice
    crowd.created(creator.encode(), announced)
    rows: list[list[float]] = []
    sells: list[tuple[float, float, bool]] = []
    started = False
    complete_t = math.nan
    last_state: CurveState | None = None
    n = len(trades)
    for idx, (ts, user, is_buy, sol, tokens, v_sol, v_tok, real_sol, real_tok) in enumerate(trades):
        t = float(ts)
        state = CurveState(int(v_tok), int(v_sol), int(real_tok), int(real_sol), SUPPLY, complete=int(real_tok) <= 0)
        last_state = state
        trader = str(user).encode()
        feats.on_trade(t, trader, bool(is_buy), int(sol), int(tokens), state, tracked=False)
        if crews is not None:
            crews.now = t
        crowd.on_trade(trader, bool(is_buy), int(tokens), int(real_tok), crews=crews)
        if started and not is_buy:
            sells.append((t, 100.0 * int(tokens) / SUPPLY, bool(creator) and trader == feats.creator))
        if state.complete and math.isnan(complete_t):
            complete_t = t
        if idx + 1 < n and int(trades[idx + 1][0]) == int(ts):
            continue  # more trades in this second: snapshot after the last one
        snap = feats.snapshot(t)
        if not started:
            if snap.progress < MIN_PROGRESS:
                continue
            started = True
        p_rug = model.probability(risk_vector(audit, snap))
        rows.append([t, snap.progress, snap.net_inflow_30, snap.buy_sell_ratio_30, float(snap.unique_buyers_60), snap.unique_buyer_ratio_60,
                     snap.signer_ratio_60, snap.trade_gini_60, snap.inter_arrival_cv_60, snap.velocity_pct_s, snap.observed_s, snap.dev_sold_pct,
                     snap.max_sell_pct_60, p_rug, float(state.virtual_sol_reserves), float(state.virtual_token_reserves),
                     100.0 * len(crowd.sellers) / max(1, len(crowd.net)) if crowd.from_birth else math.nan,
                     float(len(crowd.net)) if crowd.from_birth else math.nan,
                     100.0 * len(crowd.crew) / max(1, len(crowd.net)) if crowd.from_birth and crews is not None else math.nan,
                     100.0 * max(0, *crowd.net.values()) / SUPPLY if crowd.from_birth else math.nan])
        if state.complete:
            break  # nothing trades on the curve after completion
    completion_price = math.nan
    if last_state is not None and last_state.virtual_token_reserves > last_state.real_token_reserves:
        # price once every remaining real token is bought: Vs * Vt / (Vt - Rt)^2 at the end of the curve
        vt_end = last_state.virtual_token_reserves - last_state.real_token_reserves
        vs_end = last_state.virtual_sol_reserves * last_state.virtual_token_reserves / vt_end
        completion_price = vs_end / vt_end
    grad = float(audit_row["graduation_ts"]) if audit_row is not None and audit_row["graduation_ts"] else math.nan
    last_ts = float(trades[-1][0]) if trades else 0.0
    sell_arr = np.array(sells, dtype=np.float64).reshape(-1, 3)
    return Tape(
        mint=mint, n_trades=n, first_ts=float(trades[0][0]) if trades else 0.0, last_ts=last_ts,
        rows=np.array(rows, dtype=np.float64).reshape(-1, len(COLS)),
        sell_t=sell_arr[:, 0].copy(), sell_pct=sell_arr[:, 1].copy(), sell_dev=sell_arr[:, 2].astype(bool),
        complete_t=complete_t, completion_price=completion_price, graduated_ts=grad, audit=audit,
        settled=not math.isnan(complete_t) or now - last_ts > SETTLED_AFTER_S,
    )


def load_corpus(path: Path = CORPUS_PATH) -> dict[str, Tape]:
    try:
        with path.open("rb") as fh:
            data = pickle.load(fh)
        if data.get("version") in (2, CORPUS_VERSION):
            return {mint: _upgraded(tape) for mint, tape in data["tapes"].items()}
    except (OSError, ValueError, pickle.UnpicklingError, EOFError, AttributeError, KeyError):
        pass
    return {}


def _upgraded(tape: Tape) -> Tape:
    """A tape from before the sellers column: that is unknown for it (NaN), everything else still counts for training."""
    if tape.rows.shape[1] < len(COLS):
        tape.rows = np.hstack([tape.rows, np.full((len(tape.rows), len(COLS) - tape.rows.shape[1]), np.nan)])
    if not hasattr(tape, "pool"):
        tape.pool = ()
    return tape


MOST_COINS = 12_000  # in the archive, the newest ones: about 300 MB, a week of a busy market


def save_corpus(tapes: Mapping[str, Tape], path: Path = CORPUS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump({"version": CORPUS_VERSION, "tapes": dict(tapes)}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def update_corpus(db_path: Path, *, model: RugModel | None = None, path: Path = CORPUS_PATH, progress: Callable[[str], None] | None = None) -> dict[str, Tape]:
    """Add every coin that reached MIN_PROGRESS and is not settled in the corpus yet. Returns all tapes."""
    model = model or RugModel()
    tapes = load_corpus(path)
    now = time.time()
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        candidates = conn.execute(
            "SELECT mint, COUNT(*) AS n, MAX(real_sol) AS top FROM trades GROUP BY mint HAVING MAX(real_sol) >= ?", (int(MIN_PROGRESS / 100 * 85e9),)
        ).fetchall()
        todo = [(r["mint"], int(r["n"])) for r in candidates if not (r["mint"] in tapes and (tapes[r["mint"]].settled or tapes[r["mint"]].n_trades == int(r["n"])))]
        crews = crew_history(conn, (mint for mint, _n in todo))
        for done, (mint, _n) in enumerate(todo):
            trades = conn.execute(
                "SELECT ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok FROM trades WHERE mint = ? ORDER BY ts, rowid",
                (mint,),
            ).fetchall()
            audit_row = conn.execute("SELECT * FROM token_audit_cache WHERE mint_address = ?", (mint,)).fetchone()
            if trades:
                tapes[mint] = _tape_from_trades(mint, [tuple(r) for r in trades], audit_row, model, now, crews)
            if progress is not None and done % 50 == 0:
                progress(f"replay corpus: {done}/{len(todo)} new coins")
        # graduation times arrive after the tape ends: refresh them for coins that are still open
        for mint, tape in tapes.items():
            if math.isnan(tape.graduated_ts):
                row = conn.execute("SELECT graduation_ts FROM token_audit_cache WHERE mint_address = ? AND graduated_to_dex = 1", (mint,)).fetchone()
                if row is not None and row[0]:
                    tape.graduated_ts = float(row[0])
        for mint, tape in tapes.items():  # what the coin's own pool paid after graduation
            if not tape.pool and not (math.isnan(tape.complete_t) and math.isnan(tape.graduated_ts)):
                tape.pool = pool_prices(conn, mint)
    finally:
        conn.close()
    if len(tapes) > MOST_COINS:  # every training process loads all of it, and what coins did months ago says little
        tapes = dict(sorted(tapes.items(), key=lambda t: t[1].first_ts)[-MOST_COINS:])
    save_corpus(tapes, path)
    return tapes


# --------------------------------------------------------------------------- one simulated position


def _buy_tokens(spend: float, vs: float, vt: float) -> float:
    net = spend * 10_000 / (10_000 + FEE_BPS)
    return max(0.0, (net - 1) * vt / (vs + net - 1))


def _sell_net(tokens: Any, vs: Any, vt: Any) -> Any:
    gross = tokens * vs / (vt + tokens)
    return np.maximum(0.0, gross * (1 - FEE_BPS / 10_000) - TX_COSTS)


@dataclass(slots=True)
class SimTrade:
    mint: str
    t_signal: float
    t_exit: float
    entry_progress: float
    exit_reason: str
    net: float  # lamports, after every fee
    cost: float
    peak_roi: float  # best unrealised result while held, % of cost
    features: dict[str, float] = field(default_factory=dict)

    @property
    def roi(self) -> float:
        return 100.0 * self.net / self.cost if self.cost else 0.0


_NEVER = math.inf


def buy_misses(c: Corpus, coin: int, i: int, p: Mapping[str, Any]) -> bool:
    """The price ran away while the order was on its way, so the buy fails on arrival, as it does live."""
    f = i + 1
    if f >= int(c.offsets[coin + 1]) or c.m[f, 0] - c.m[i, 0] > 1.5:
        return False
    before, after = (c.m[k, _C["vs"]] / c.m[k, _C["vt"]] for k in (i, f))
    return after * (1.0 - float(p.get("slippage_bps", SLIPPAGE_BPS)) / 10_000) > before


def _pool_value(tape: Tape, hold_s: float) -> float | None:
    """What the coin's own pool paid per token after fees when a sale landed ``hold_s`` after graduation; None when nobody recorded it."""
    later = [price for t, price in tape.pool if t >= hold_s]
    return (later[0] if later else tape.pool[-1][1]) * (1.0 - AMM_FEE) if tape.pool and hold_s > 0 else None


def simulate_position(c: Corpus, coin: int, i: int, p: Mapping[str, Any], spend: float, *, landing: bool = True) -> SimTrade | None:
    """Open at eval row ``i`` (absolute) of ``coin`` and exit by the engine's rules. None if the buy cannot fill. ``landing=False`` sells at
    the triggering price as the replay did at first; only for numbers whose scale was set that way (trainer/regime.py).

    Triggers are found as the earliest time any rule fires (ties go by the engine's rule order). A partial
    take-profit sells part of the bag and the search continues from there with the remaining tokens.
    """
    hi = int(c.offsets[coin + 1])
    tape = c.tapes[coin]
    m = c.m
    t_sig = float(m[i, 0])
    entry_progress = float(m[i, 1])
    if entry_progress >= 99.5:
        return None  # the buy would empty the curve; the live quote refuses it
    f = i + 1 if i + 1 < hi and m[i + 1, 0] - t_sig <= 1.5 else i  # landing: about one second later
    tokens = _buy_tokens(spend, m[f, _C["vs"]], m[f, _C["vt"]])
    if tokens <= 0:
        return None
    cost = spend + TX_COSTS
    t_open = t_sig + 0.5
    entry_dev = m[i, _C["dev_sold"]]
    reflex_pct = float(p.get("reflex_sell_pct_supply", 2.0))
    dev_exit = bool(p.get("exit_on_dev_sell", True))
    stop_loss = float(p.get("stop_loss_pct", 18.0))
    take_profit = float(p.get("take_profit_pct", 0.0) or 0.0)
    trailing = float(p.get("trailing_stop_pct", 20.0))
    max_hold = float(p.get("max_hold_s", 900))
    tp_at = float(p.get("tp_initials_at_pct", 0.0) or 0.0)
    partial_at = float(p.get("partial_exit_progress", 97.5))
    partial_frac = float(p.get("partial_exit_fraction", 0.6))
    drop = float(p.get("stop_progress_drop", 10.0))
    stag_s = float(p.get("stagnation_s", 90))
    stag_gain = float(p.get("stagnation_min_gain", 3.0))
    graduated_later = math.isnan(tape.complete_t) and not math.isnan(tape.graduated_ts) and tape.graduated_ts - tape.last_ts <= GRADUATION_GRACE_S
    realized = 0.0
    remaining = tokens
    high = cost  # the engine starts the high-water mark at the cost
    peak = cost
    start = f + 1
    partial_done = False
    t_from = float(m[f, 0])  # sells after this second can trigger the reflex
    while True:
        seg = m[start:hi]
        T = seg[:, 0]
        P = seg[:, 1]
        value = realized + _sell_net(remaining, seg[:, _C["vs"]], seg[:, _C["vt"]])
        hw = np.maximum.accumulate(np.maximum(value, high)) if len(seg) else value
        best_t, best_prio, best_row, best_reason = _NEVER, 99, -1, ""

        def consider(when: float, prio: int, row: int, reason: str) -> None:
            nonlocal best_t, best_prio, best_row, best_reason
            if (when, prio) < (best_t, best_prio):
                best_t, best_prio, best_row, best_reason = when, prio, row, reason

        # 0. tick reflex: one sell above the threshold, or any creator sell, after we are in
        hits = (tape.sell_t > t_from) & ((tape.sell_pct >= reflex_pct) | (tape.sell_dev & dev_exit))
        if hits.any():
            k = int(np.argmax(hits))
            when = float(tape.sell_t[k])
            row = int(np.searchsorted(T, when, side="right")) - 1
            consider(when, 0, row, "reflex_dev_sell" if tape.sell_dev[k] and dev_exit else f"reflex_whale_sell_{tape.sell_pct[k]:.1f}pct")
        if len(seg):
            if dev_exit:  # 1. creator selling seen in the snapshot (the reflex normally fires first)
                rows = np.flatnonzero(seg[:, _C["dev_sold"]] - entry_dev > 0.05)
                if len(rows):
                    consider(T[rows[0]], 1, int(rows[0]), "dev_sold")
            rows = np.flatnonzero(100.0 * (value - cost) / cost <= -stop_loss)  # 3. stop loss
            if len(rows):
                consider(T[rows[0]], 3, int(rows[0]), "stop_loss")
            if take_profit > 0:  # 3b. take profit: sell everything at this gain (the engine checks it right after the stop loss)
                rows = np.flatnonzero(100.0 * (value - cost) / cost >= take_profit)
                if len(rows):
                    consider(T[rows[0]], 3, int(rows[0]), "take_profit")
            rows = np.flatnonzero((hw > cost) & (value <= hw * (1.0 - trailing / 100.0)))  # 4. trailing stop
            if len(rows):
                consider(T[rows[0]], 4, int(rows[0]), "trailing_stop")
            rows = np.flatnonzero(P >= 100.0)  # 6. graduation (the engine sells migrated coins on PumpSwap)
            if len(rows):
                consider(T[rows[0]], 6, int(rows[0]), "migrated")
            if not partial_done and tp_at > 0:  # 7. take the stake back at a profit (checked before the progress partial)
                rows = np.flatnonzero(100.0 * (value - cost) / cost >= tp_at)
                if len(rows):
                    consider(T[rows[0]], 7, int(rows[0]), "take_initials")
            if not partial_done:  # 7. part profit before graduation
                rows = np.flatnonzero(P >= partial_at)
                if len(rows):
                    consider(T[rows[0]], 7, int(rows[0]), "pre_graduation_tp")
            rows = np.flatnonzero(P < entry_progress - drop)  # 8. progress stop
            if len(rows):
                consider(T[rows[0]], 8, int(rows[0]), "progress_stop")
        # 5. max hold: time based, the state at the deadline is the last one before it
        deadline = t_open + max_hold
        consider(deadline, 5, int(np.searchsorted(T, deadline, side="right")) - 1, "max_hold")
        if not partial_done:  # 9. stagnation: time based, only before any partial exit
            s_deadline = t_open + stag_s
            row = int(np.searchsorted(T, s_deadline, side="right")) - 1
            if (P[row] if row >= 0 else m[f, 1]) - entry_progress < stag_gain:
                consider(s_deadline, 9, row, "stagnation")
            else:
                later = np.flatnonzero((T > s_deadline) & (P - entry_progress < stag_gain))
                if len(later):
                    consider(T[later[0]], 9, int(later[0]), "stagnation")
        tape_end = float(T[-1]) if len(T) else t_from
        if best_t > tape_end + 1.0 and graduated_later and tape.graduated_ts <= best_t:
            # the tape stopped before the coin graduated and no rule fired first: it graduated while held
            best_t, best_row, best_reason = tape.graduated_ts, len(T) - 1, "migrated"
        elif best_t == _NEVER:
            best_t, best_row, best_reason = tape_end, len(T) - 1, "tape_end"
        if best_row >= 0 and len(seg):
            peak = max(peak, float(hw[min(best_row, len(hw) - 1)]))
        if best_reason == "migrated":
            price = tape.completion_price if not math.isnan(tape.completion_price) else m[hi - 1, _C["vs"]] / m[hi - 1, _C["vt"]]
            hold_s = float(p.get("post_grad_hold_s", 0) or 0)
            paid = _pool_value(tape, hold_s)
            if paid is None:
                paid = price * MIGRATED_HAIRCUT * (POST_GRAD_HOLD_GAIN if hold_s > 0 else 1.0)
            realized += max(0.0, remaining * paid - TX_COSTS)
            return SimTrade(tape.mint, t_sig, float(best_t), entry_progress, "migrated", realized - cost, cost, 100.0 * (max(peak, realized) - cost) / cost)
        exit_row = seg[best_row] if best_row >= 0 else m[f]
        if landing and len(seg) and best_reason != "tape_end":  # the sale lands about a second later, at the worse of the two prices
            landed = seg[max(best_row, int(np.searchsorted(T, best_t + LAND_S, side="right")) - 1)]
            if landed[1] < 100.0 and landed[_C["vs"]] / landed[_C["vt"]] < exit_row[_C["vs"]] / exit_row[_C["vt"]]:
                exit_row = landed
        frac = partial_frac
        if best_reason == "take_initials":
            mark = float(_sell_net(remaining, exit_row[_C["vs"]], exit_row[_C["vt"]]))
            frac = min(1.0, cost / mark) if mark > 0 else 1.0
        if best_reason in ("pre_graduation_tp", "take_initials") and frac < 0.999:
            sold = remaining * frac
            realized += float(_sell_net(sold, exit_row[_C["vs"]], exit_row[_C["vt"]]))
            remaining -= sold
            partial_done = True
            high = float(hw[best_row])
            start += best_row + 1
            t_from = float(best_t)
            if start >= hi and not graduated_later:
                realized += float(_sell_net(remaining, exit_row[_C["vs"]], exit_row[_C["vt"]]))
                return SimTrade(tape.mint, t_sig, float(best_t), entry_progress, "tape_end", realized - cost, cost, 100.0 * (peak - cost) / cost)
            continue
        slip = 0.0 if landing else EXIT_SLIPPAGE.get("reflex" if best_reason.startswith("reflex") else best_reason, 0.0)
        realized += float(_sell_net(remaining, exit_row[_C["vs"]], exit_row[_C["vt"]])) * (1.0 - slip)
        return SimTrade(tape.mint, t_sig, float(best_t), entry_progress, best_reason, realized - cost, cost, 100.0 * (peak - cost) / cost)


# --------------------------------------------------------------------------- a bot's rules over the whole corpus

# Final Stretch rules the replay can check (min_p_win and min_ai_score are not replayed, see the module doc)
FS_ENTRY_KEYS = ("entry_progress_min", "entry_progress_max", "min_observed_s", "min_net_inflow_30s_sol", "min_buy_sell_ratio_30s",
                 "min_unique_buyers_60s", "min_unique_buyer_ratio_60s", "min_velocity_pct_s", "max_p_rug", "max_net_inflow_30s_sol",
                 "max_unique_buyers_60s", "max_observed_s", "max_velocity_pct_s", "max_p_dump", "fresh_creator_ok", "override_min_signs",
                 "min_market_roi", "quiet_hours", "quiet_utc_from", "max_age_s", "min_sellers_pct", "max_crew_pct")
FS_EXIT_KEYS = ("stop_loss_pct", "take_profit_pct", "trailing_stop_pct", "max_hold_s", "reflex_sell_pct_supply", "partial_exit_progress", "partial_exit_fraction",
                "stop_progress_drop", "stagnation_s", "stagnation_min_gain", "tp_initials_at_pct")  # the engine sells every graduated Final Stretch coin


def quiet_mask(ts: np.ndarray, start_hour: int, hours: int) -> np.ndarray:
    """True for seconds that fall in the quiet window: ``hours`` hours from ``start_hour`` UTC (wrapping past midnight)."""
    hour = np.floor(ts / 3600.0) % 24
    return ((hour - start_hour) % 24) < hours


def entry_mask(c: Corpus, p: Mapping[str, Any]) -> np.ndarray:
    """Rows where a Final Stretch bot with these rules would fire (gate included), with the same one-rule override as live.

    Strong signs the replay can see: a creator with a track record, clean holders (an override also needs a very low
    out-of-fold dump risk). Smart wallets, callers' track records and hype are not in the recorded tapes, so the replay
    overrides a little less often than the live bots do."""
    m = c.m
    prog = m[:, 1]
    mask = (prog >= float(p["entry_progress_min"])) & (prog <= float(p["entry_progress_max"]))
    mask &= m[:, _C["dev_sold"]] <= float(p.get("max_dev_sold_pct", 1.0))
    for key, col in (("max_net_inflow_30s_sol", "in30"), ("max_unique_buyers_60s", "u60"), ("max_observed_s", "obs"), ("max_velocity_pct_s", "vel")):
        if key in p:  # spikes, crowds, stale coins, parabolic curves: never bent
            mask &= m[:, _C[col]] <= float(p[key])
    a = c.audit_cols
    soft: list[np.ndarray] = []
    near_miss = np.zeros(len(m), dtype=bool)  # the failing rule is nearly passed (strategies/overrides.near)
    with np.errstate(invalid="ignore"):
        for rule, col, key in (("observed", "obs", "min_observed_s"), ("in30", "in30", "min_net_inflow_30s_sol"),
                               ("bs30", "bs30", "min_buy_sell_ratio_30s"), ("u60", "u60", "min_unique_buyers_60s"),
                               ("ur60", "ur60", "min_unique_buyer_ratio_60s"), ("vel", "vel", "min_velocity_pct_s")):
            v, t = m[:, _C[col]], float(p[key])
            ok = v >= t  # NaN fails, as live
            soft.append(ok)
            near_miss |= ~ok & override_near(rule, v, t)
    if not p.get("fresh_creator_ok", True):
        ok = (a[:, 6] >= 1)[c.coin_of_row]  # skip creators with no earlier launch on record
        soft.append(ok)
        near_miss |= ~ok
    failures = np.sum([~x for x in soft], axis=0) if soft else np.zeros(len(m), dtype=int)
    need = int(p.get("override_min_signs", 0) or 0)
    if need > 0 and c.p_dump is not None:
        signs = ((a[:, 7] >= 1) | (a[:, 6] >= 3)).astype(int) + ((a[:, 4] <= 12) & (a[:, 3] <= 4) & (a[:, 2] <= 30)).astype(int)
        bend = (failures == 1) & near_miss & (signs[c.coin_of_row] >= need) & (c.p_dump <= OVERRIDE_MAX_P_DUMP)  # NaN risk: no override, as live
        mask &= (failures == 0) | bend
    else:
        mask &= failures == 0
    # anti-rug gate: snapshot parts (unknown values pass, as live) ...
    mask &= ~(m[:, _C["sr60"]] < float(p.get("min_signer_ratio", 0.45)))
    mask &= ~(m[:, _C["gini"]] > float(p.get("max_trade_gini", 0.82)))
    mask &= ~(m[:, _C["cv"]] < float(p.get("min_inter_arrival_cv", 0.25)))
    mask &= m[:, _C["p_rug"]] <= float(p.get("max_p_rug", 0.25))
    ceiling = float(p.get("max_p_dump", 1.0))
    if ceiling < 1.0:  # a bot that relies on the dump-risk model never buys blind: unknown risk (NaN, or no trusted model) fails, as live
        mask &= (c.p_dump <= ceiling) if c.p_dump is not None else np.zeros_like(mask)
    floor = float(p.get("min_market_roi", -100.0))
    if floor > -100.0 and c.market_roi is not None:
        mask &= ~(c.market_roi < floor)  # cold market brake (trainer/regime.py); no reading passes, as live
    need_sold = float(p.get("min_sellers_pct", 0.0) or 0.0)
    if need_sold > 0:  # fake crowds (filters/anti_rug_ml.fake_crowd); coins recorded before the bot counted from birth pass here, live they do not
        with np.errstate(invalid="ignore"):
            mask &= ~(m[:, _C["sellers"]] < need_sold)
    whale = float(p.get("max_holder_pct", quick.load()["max_holder_pct"]))
    if whale < 100:  # the engine's rug guard, for every bot: without it the replay learned from trades the bot never makes
        with np.errstate(invalid="ignore"):
            mask &= ~(m[:, _C["top1"]] >= whale)
    crew_limit = float(p.get("max_crew_pct", 100.0))
    if crew_limit < 100:
        with np.errstate(invalid="ignore"):
            mask &= ~(m[:, _C["crew"]] > crew_limit)
    max_age = float(p.get("max_age_s", 0) or 0)
    if max_age > 0:  # coin age at entry, measured from the first recorded trade as live measures it from launch (or first sight)
        first = np.array([t.first_ts for t in c.tapes])[c.coin_of_row]
        mask &= (m[:, 0] - first) <= max_age
    quiet = int(p.get("quiet_hours", 0) or 0)
    if quiet > 0:  # quiet hours (UTC), as live
        mask &= ~(quiet_mask(m[:, 0], int(p.get("quiet_utc_from", 7)), quiet))
    # ... and the coin's audit
    a = c.audit_cols
    coin_ok = (a[:, 0] == 1.0) & (a[:, 1] == 1.0)
    coin_ok &= ~(a[:, 2] > float(p.get("max_top10_pct", 40.0)))
    coin_ok &= ~(a[:, 3] > float(p.get("max_dev_pct", 10.0)))
    coin_ok &= ~(a[:, 4] > float(p.get("max_bundler_pct", 20.0)))
    coin_ok &= ~(a[:, 5] > float(p.get("max_creator_launches_72h", 3)))
    if not p.get("allow_metadata_reuse", False):
        coin_ok &= ~c.copycat
    return mask & coin_ok[c.coin_of_row]


def trade_size(p: Mapping[str, Any], pool_start_sol: float = 1.0) -> float:
    """Same sizing as the engine: % of the wallet epoch's start, clamped to 0.08-0.10 SOL."""
    return min(max(pool_start_sol * float(p.get("position_size_pct", 10.0)) / 100.0, 0.08), 0.10) * 1e9


def _features_at(c: Corpus, i: int) -> dict[str, float]:
    row = c.m[i]
    return {name: float(row[_C[name]]) for name in ("progress", "in30", "bs30", "u60", "ur60", "sr60", "gini", "cv", "vel", "obs", "p_rug")}


def replay_bot(c: Corpus, p: Mapping[str, Any], *, max_concurrent: int = 3, with_features: bool = False) -> list[SimTrade]:
    """Every trade a Final Stretch bot with rules ``p`` would have made on the corpus, in time order."""
    mask = entry_mask(c, p)
    rows = np.flatnonzero(mask)
    if not len(rows):
        return []
    spend = trade_size(p)
    coins = c.coin_of_row[rows]
    trades: list[SimTrade] = []
    starts = np.searchsorted(coins, np.arange(c.coins), side="left")
    ends = np.searchsorted(coins, np.arange(c.coins), side="right")
    for coin in np.flatnonzero(ends > starts):
        candidates = rows[starts[coin]:ends[coin]]
        next_allowed = -_NEVER
        for i in candidates:
            t = c.m[i, 0]
            if t < next_allowed:
                continue
            if buy_misses(c, int(coin), int(i), p):
                next_allowed = t + FIRE_COOLDOWN_S  # live, the bot does not try this coin again for 30 minutes
                continue
            trade = simulate_position(c, int(coin), int(i), p, spend)
            if trade is None:
                continue
            if with_features:
                trade.features = _features_at(c, int(i))
            trades.append(trade)
            next_allowed = max(trade.t_exit, t + FIRE_COOLDOWN_S)
    trades.sort(key=lambda tr: tr.t_signal)
    # the engine holds at most max_concurrent positions per bot
    kept: list[SimTrade] = []
    open_until: list[float] = []
    for tr in trades:
        open_until = [x for x in open_until if x > tr.t_signal]
        if len(open_until) >= max_concurrent:
            continue
        kept.append(tr)
        open_until.append(tr.t_exit)
    return kept


@dataclass(slots=True)
class Score:
    trades: int
    net_sol: float
    win_rate: float
    avg_roi: float
    profit_factor: float
    worst_sol: float
    sd_sol: float  # spread of single-trade results
    exits: dict[str, int]

    @property
    def lcb(self) -> float:
        """Pessimistic total: net minus one standard error of the total. Few or erratic trades cannot look good."""
        return self.net_sol - self.sd_sol * math.sqrt(self.trades)

    def as_dict(self) -> dict[str, Any]:
        return {"trades": self.trades, "net_sol": round(float(self.net_sol), 4), "win_rate": round(float(self.win_rate), 3),
                "avg_roi": round(float(self.avg_roi), 2), "profit_factor": round(float(self.profit_factor), 2),
                "worst_sol": round(float(self.worst_sol), 4), "lcb": round(float(self.lcb), 4), "exits": self.exits}


def score(trades: Sequence[SimTrade]) -> Score:
    if not trades:
        return Score(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})
    nets = [float(t.net) / 1e9 for t in trades]
    wins = [x for x in nets if x > 0]
    losses = [-x for x in nets if x <= 0]
    exits: dict[str, int] = {}
    for t in trades:
        key = "reflex_whale" if t.exit_reason.startswith("reflex_whale") else t.exit_reason
        exits[key] = exits.get(key, 0) + 1
    pf = sum(wins) / sum(losses) if losses and sum(losses) > 0 else (99.0 if wins else 0.0)
    sd = float(np.std(nets, ddof=1)) if len(nets) > 1 else abs(nets[0])
    return Score(len(trades), float(sum(nets)), len(wins) / len(nets), float(sum(t.roi for t in trades) / len(trades)), float(min(pf, 99.0)),
                 float(min(nets)), sd, exits)


# --------------------------------------------------------------------------- tuning a bot's rules

TUNE_SPACE: dict[str, tuple[float, float, str]] = {
    # key: (low, high, kind) - the replay-checkable Final Stretch rules
    "entry_progress_min": (73.0, 92.0, "float"),  # live: below 65% -2.09 SOL; 67-73% -4.66 SOL out of sample (strategies/params.py)
    "max_age_s": (60, 300, "int"),  # coins younger than 5 min won live; the search may only tighten it
    "entry_progress_max": (75.0, 97.0, "float"),
    "min_observed_s": (0.0, 1800.0, "int"),  # up to 30 min: slow, steady coins did better (memory/Notes/Trenching research)
    "max_observed_s": (60.0, 7200.0, "int"),
    "min_net_inflow_30s_sol": (-2.0, 20.0, "float"),
    "max_net_inflow_30s_sol": (1.0, 40.0, "float"),
    "min_buy_sell_ratio_30s": (0.5, 5.0, "float"),
    "min_unique_buyers_60s": (2, 50, "int"),
    "max_unique_buyers_60s": (8, 250, "int"),
    "min_unique_buyer_ratio_60s": (0.2, 0.95, "float"),
    "min_velocity_pct_s": (-0.1, 0.5, "float"),
    "max_velocity_pct_s": (0.05, 3.0, "float"),
    # the upper ends below mean "not checked" (strategies/params.py): the old ones kept every bot out of half the coins that graduate
    "max_p_rug": (0.05, 1.0, "float"),
    "max_p_dump": (0.02, 1.0, "float"),
    "max_bundler_pct": (3.0, 100.0, "float"),
    "max_dev_pct": (2.0, 100.0, "float"),
    "max_top10_pct": (15.0, 100.0, "float"),
    "max_dev_sold_pct": (0.0, 100.0, "float"),
    "fresh_creator_ok": (0, 1, "int"),
    "min_sellers_pct": (0.0, 60.0, "float"),
    "max_crew_pct": (0.0, 100.0, "float"),
    # override_min_signs is NOT searched: the replay sees only 2 of the 4 strong signs (no smart wallets or callers in the tapes),
    # so it cannot judge overrides; the live trial does (trainer/tournament.py OVERRIDE_TRIAL)
    # -5% at the loosest (2026-11-20): live, riders buying when the last 2 h of coins averaged below -5% lost -0.58 SOL over 70 trades and
    # made +0.75 over 100 at -5% or better; the replay undervalues the brake, so the search may only tighten it, never switch it off
    "min_market_roi": (-5.0, 10.0, "float"),
    "stop_loss_pct": (6.0, 70.0, "float"),
    "take_profit_pct": (0.0, 300.0, "float"),
    "trailing_stop_pct": (5.0, 100.0, "float"),
    "max_hold_s": (120, 7200, "int"),
    "reflex_sell_pct_supply": (0.5, 25.0, "float"),
    "partial_exit_progress": (90.0, 99.8, "float"),
    "partial_exit_fraction": (0.2, 1.0, "float"),
    "tp_initials_at_pct": (0.0, 300.0, "float"),
    "stop_progress_drop": (2.0, 60.0, "float"),
    "stagnation_s": (30, 3600, "int"),
    "stagnation_min_gain": (0.0, 12.0, "float"),
}


def _clamp_tune(key: str, value: float) -> float | int:
    low, high, kind = TUNE_SPACE[key]
    value = min(high, max(low, value))
    return int(round(value)) if kind == "int" else round(float(value), 4)


def mutate(p: Mapping[str, Any], rng: random.Random, scale: float, keys: Sequence[str] | None = None) -> dict[str, Any]:
    """A nearby rule set: a few rules moved by a fraction of their range (multiplicative for wide ranges)."""
    out = dict(p)
    keys = list(keys or TUNE_SPACE)
    for key in rng.sample(keys, k=max(1, min(len(keys), int(rng.expovariate(1 / 3)) + 1))):
        low, high, _kind = TUNE_SPACE[key]
        current = float(out.get(key, (low + high) / 2))
        if key == "fresh_creator_ok":
            out[key] = not bool(out.get(key, True)) if rng.random() < 0.5 else bool(out.get(key, True))
            continue
        if key in ("max_hold_s", "stagnation_s", "max_observed_s", "min_observed_s", "max_unique_buyers_60s", "max_net_inflow_30s_sol", "max_p_dump") and current > 0:
            value = current * math.exp(rng.gauss(0.0, (1.2 if key == "max_p_dump" else 0.5) * scale))  # wide ranges move on a log scale
        else:
            value = current + rng.gauss(0.0, 0.2 * scale * (high - low))
        out[key] = _clamp_tune(key, value)
    if out["entry_progress_min"] > out["entry_progress_max"]:
        out["entry_progress_min"], out["entry_progress_max"] = out["entry_progress_max"], out["entry_progress_min"]
    return out


def objective(s: Score, min_trades: int) -> float:
    """The pessimistic total (net minus one standard error): rewards rules that win often and steadily, not one lucky coin."""
    if s.trades < min_trades:
        return -1.0 + s.trades * 0.001
    return s.lcb


@dataclass(slots=True)
class TuneResult:
    bot_id: str
    before: dict[str, Any]
    after: dict[str, Any]
    params: dict[str, Any]
    changed: dict[str, tuple[Any, Any]]
    accepted: bool
    verdict: str
    tried: int
    seconds: float
    train_coins: int
    valid_coins: int


def with_bounds(p: Mapping[str, Any]) -> dict[str, Any]:
    """Old genomes have no upper bounds yet: open bounds keep their behaviour unchanged."""
    out = dict(p)
    out.setdefault("max_net_inflow_30s_sol", 40.0)
    out.setdefault("max_unique_buyers_60s", 250)
    out.setdefault("max_observed_s", 7200)
    out.setdefault("max_velocity_pct_s", 3.0)
    return out


def _min_trades(c: Corpus) -> int:
    """At least ~4 trades a day of data: an idle bot learns nothing, and a handful of trades proves nothing."""
    if not c.coins:
        return 6
    firsts = [t.first_ts for t in c.tapes]
    days = max(0.25, (max(firsts) - min(firsts)) / 86_400)
    return max(6, int(round(4 * days)))


# Lessons from the trenching research (memory/Notes/Trenching research 2026-11-19.md), each checked on our coins first. Every
# rule search tries them (alone and in pairs) on the bot's current rules before its random search, and they face the same
# held-out test as any other candidate: the research teaches the bots what to try, the unseen coins decide what they keep.
# Whole strategies found by tools/research/exp_winrate_frontier.py and exp_strategy_b_grid.py (2026-11-20, calibrated replay, full bot
# rules incl. the anti-rug gate, made money on EVERY one of 4 days): buy early (65-75% of the curve) only when the out-of-fold dump risk
# is very low, take profit at +10/15/20%, a -60% catastrophe stop, sell after an hour at most. B1: 385 trades, 77.9% won, +4.2% a
# trade; B2: 73.0%, +5.4%; B3: 70.8%, +7.0%. The other entry filters are neutral, as in the research.
_OPEN_FILTERS = {"min_net_inflow_30s_sol": -2.0, "min_buy_sell_ratio_30s": 0.5, "min_unique_buyers_60s": 2, "min_unique_buyer_ratio_60s": 0.2,
                 "min_velocity_pct_s": -0.1, "max_net_inflow_30s_sol": 40.0, "max_unique_buyers_60s": 250, "max_observed_s": 7200,
                 "max_velocity_pct_s": 3.0, "max_p_rug": 0.6, "fresh_creator_ok": True, "min_observed_s": 0}
_TP_EXITS = {"stop_loss_pct": 60.0, "trailing_stop_pct": 100.0, "reflex_sell_pct_supply": 25.0, "stop_progress_drop": 60.0, "stagnation_s": 3600,
             "stagnation_min_gain": 0.0, "max_hold_s": 3600, "partial_exit_progress": 99.8, "partial_exit_fraction": 0.2, "tp_initials_at_pct": 0.0}
# 2026-11-29: entry windows moved from 65-75% to 73-80% with the 73% floor (67-73% entries lost -4.66 SOL out of sample)
STRATEGY_PACKAGES: dict[str, dict[str, Any]] = {
    "B1": {**_OPEN_FILTERS, **_TP_EXITS, "entry_progress_min": 73.0, "entry_progress_max": 80.0, "max_p_dump": 0.03, "take_profit_pct": 10.0},
    "B2": {**_OPEN_FILTERS, **_TP_EXITS, "entry_progress_min": 73.0, "entry_progress_max": 80.0, "max_p_dump": 0.03, "take_profit_pct": 15.0},
    "B3": {**_OPEN_FILTERS, **_TP_EXITS, "entry_progress_min": 73.0, "entry_progress_max": 80.0, "max_p_dump": 0.03, "take_profit_pct": 20.0},
    # B1+ (tools/research/exp_b1_filters.py): holders' top 10 at most 40% and take profit +7%: 395 trades, 81.5% won, +4.0% a trade,
    # every day positive (79-83% won per day). Take profit +5% reached 83.3% but only +2.8% a trade: too thin for live slippage.
    "B1P": {**_OPEN_FILTERS, **_TP_EXITS, "entry_progress_min": 73.0, "entry_progress_max": 80.0, "max_p_dump": 0.03, "take_profit_pct": 7.0,
            "max_top10_pct": 40.0},
    # B4 (tools/research/deep_hold.py, 2026-11-20): the same entries with a +30% target: 325 trades, 63.1% won, +8.0% a trade and the
    # steadiest of all targets (worst day +5.5% a trade vs +1.0% for +10%). Fewer wins, more money: the win rate is not the goal.
    "B4": {**_OPEN_FILTERS, **_TP_EXITS, "entry_progress_min": 73.0, "entry_progress_max": 80.0, "max_p_dump": 0.03, "take_profit_pct": 30.0},
}

# 2026-12-23: all of pump.fun recorded from birth, every buy replayed slot by slot with real delays. Coins that crash in one block (32 an hour) are run
# by one person with a hundred or more wallets, so who is behind a coin decides, and the older guesses about it step back. What is left either goes
# straight up to graduation or fades slowly, and winners almost never dip after 65% of the curve: on the same coins a -15% stop beat a -50% stop by
# 8 points a trade at 73% (+-4) and 16 at 65% (+-5). The recipe was frozen before the coins it is judged on were born: on those it
# broke even, like the older rules did. Its fourth part (25% of a coin's wallets must have sold before) is gone: on newer coins it skipped the better ones.
REAL_CROWD: dict[str, Any] = {
    **_OPEN_FILTERS, "min_sellers_pct": 0.0, "max_crew_pct": 10.0, "max_top10_pct": 100.0, "max_dev_pct": 100.0, "max_bundler_pct": 100.0, "max_p_rug": 1.0,
    "min_signer_ratio": 0.0, "max_trade_gini": 1.0, "min_inter_arrival_cv": 0.0, "max_creator_launches_72h": 1000, "allow_metadata_reuse": True,
    "max_dev_sold_pct": 100.0, "max_age_s": 7200, "min_net_inflow_30s_sol": -200.0, "min_buy_sell_ratio_30s": 0.0, "min_unique_buyers_60s": 0,
    "min_unique_buyer_ratio_60s": 0.0, "min_velocity_pct_s": -100.0, "max_net_inflow_30s_sol": 200.0, "max_unique_buyers_60s": 5000, "max_velocity_pct_s": 100.0,
    "min_p_win": 0.0, "min_ai_score": 0.0, "max_p_dump": 1.0, "override_min_signs": 0, "entry_progress_min": 73.0, "entry_progress_max": 88.0,
    **_TP_EXITS, "take_profit_pct": 0.0, "stop_loss_pct": 15.0, "max_hold_s": 900, "exit_on_dev_sell": False, "post_grad_hold_s": 30, "slippage_bps": 1000}
STRATEGY_PACKAGES.update({
    "C1": REAL_CROWD,  # exactly as tested
    "C2": {**REAL_CROWD, "stop_loss_pct": 20.0},
    "C3": {**REAL_CROWD, "stop_loss_pct": 12.0},
    "C4": {**REAL_CROWD, "post_grad_hold_s": 60},
})

RESEARCH_SEEDS: tuple[tuple[str, Callable[[Mapping[str, Any]], dict[str, Any]]], ...] = (
    ("no known crew, -15% stop", lambda p: dict(STRATEGY_PACKAGES["C1"])),
    ("cut losses at -15%", lambda p: {"stop_loss_pct": 15.0}),
    ("strategy B1: early, low dump risk, take profit +10%", lambda p: dict(STRATEGY_PACKAGES["B1"])),
    ("strategy B2: early, low dump risk, take profit +15%", lambda p: dict(STRATEGY_PACKAGES["B2"])),
    ("strategy B3: early, low dump risk, take profit +20%", lambda p: dict(STRATEGY_PACKAGES["B3"])),
    ("strategy B1+: early, low dump risk, spread-out holders, take profit +7%", lambda p: dict(STRATEGY_PACKAGES["B1P"])),
    ("strategy B4: early, low dump risk, take profit +30%", lambda p: dict(STRATEGY_PACKAGES["B4"])),
    # 2026-11-20 (tools/research/deep_quick_sell.py): every quick-sell rule made less money on the best rules; sell at a target, never mid-way
    ("own entries, sell everything at +30% (catastrophe stop 60%)", lambda p: {**_TP_EXITS, "take_profit_pct": 30.0}),
    # consolidation beats chasing: entries with buy/sell under 1.3 averaged +15% vs about +4% (each of 3 days)
    ("accept consolidation", lambda p: {"min_buy_sell_ratio_30s": min(float(p.get("min_buy_sell_ratio_30s", 2.0)), 0.8)}),
    ("accept any buy/sell balance", lambda p: {"min_buy_sell_ratio_30s": 0.5}),
    # slow, steady coins: watched 5-15 min before entry +14% vs +4% under 5 min; at 85% of the curve 87% vs 69% graduated
    ("wait for a steady coin (5 min)", lambda p: {"min_observed_s": max(int(p.get("min_observed_s", 0) or 0), 300)}),
    ("wait for a steady coin (10 min)", lambda p: {"min_observed_s": max(int(p.get("min_observed_s", 0) or 0), 600)}),
    # heavy one-sided buying is a dump warning (10% dumps vs 5.5%)
    ("skip one-sided spikes", lambda p: {"max_net_inflow_30s_sol": min(float(p.get("max_net_inflow_30s_sol", 40.0)), 12.0)}),
    # hot and cold stretches last 1-2 h (trainer/regime.py)
    ("sit out cold markets", lambda p: {"min_market_roi": max(float(p.get("min_market_roi", -100.0)), -5.0)}),
    # the trench habit: take the stake back, let the rest ride
    ("take the stake back at +50%", lambda p: {} if float(p.get("tp_initials_at_pct", 0.0) or 0.0) > 0 else {"tp_initials_at_pct": 50.0}),
    # 2026-11-19: the bots' real entries replayed (calibrated) under other exits: their rules +0.04 SOL, wide exits +1.03, holding for
    # graduation with a -60% catastrophe stop +2.31; the money is made at graduation and lost on early stops and panic sells
    ("hold for graduation (catastrophe stop 60%)", lambda p: {"stop_loss_pct": 60.0, "trailing_stop_pct": 100.0, "reflex_sell_pct_supply": 25.0,
                                                             "stop_progress_drop": 60.0, "stagnation_s": 3600, "max_hold_s": max(int(p.get("max_hold_s", 900)), 3600),
                                                             "partial_exit_progress": 99.8, "partial_exit_fraction": 0.2}),
    ("wide exits (stop 35%, panic only on 5% sells)", lambda p: {"stop_loss_pct": 35.0, "reflex_sell_pct_supply": 5.0, "stagnation_s": 3600,
                                                                "stop_progress_drop": 60.0, "trailing_stop_pct": 60.0}),
    ("no stall exit", lambda p: {"stagnation_s": 3600}),
    ("panic sell only on 5%+ sells", lambda p: {"reflex_sell_pct_supply": max(float(p.get("reflex_sell_pct_supply", 2.0)), 5.0)}),
    # the librarian's strongest entry contrasts on 1,373 coins (trainer/librarian.py): launch bundle under 1% +4.2% (0% dumped) vs -6.1%
    # (16% dumped) at 15%+; top-10 holders 40%+ -10.8%; coins watched 15+ min 1% dumped vs 16% under 2 min; 30+ buyers a minute -8.7%
    # 2026-12-23 (all of pump.fun recorded from birth): no coin with 25%+ of its wallets having sold crashed inside one block
    ("real crowds only (25% have sold before)", lambda p: {"min_sellers_pct": max(float(p.get("min_sellers_pct", 0.0) or 0.0), 25.0)}),
    ("very active crowds only (40% have sold before)", lambda p: {"min_sellers_pct": 40.0}),
    ("skip heavy launch bundles", lambda p: {"max_bundler_pct": min(float(p.get("max_bundler_pct", 20.0)), 10.0)}),
    ("skip concentrated holders", lambda p: {"max_top10_pct": min(float(p.get("max_top10_pct", 40.0)), 35.0)}),
    ("skip crowds", lambda p: {"max_unique_buyers_60s": min(int(p.get("max_unique_buyers_60s", 250)), 30)}),
    ("wait for a steady coin (15 min)", lambda p: {"min_observed_s": max(int(p.get("min_observed_s", 0) or 0), 900)}),
)


def champion_lessons(path: Path | None = None) -> list[dict[str, Any]]:
    """Exit settings of recent compete-mode champions (trainer/arena.py writes data/arena/seeds.json at each match end)."""
    path = path or DATA_DIR / "arena" / "seeds.json"
    try:
        seeds = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for seed in seeds[-3:] if isinstance(seeds, list) else []:
        exits = {k: v for k, v in (seed.get("exits") or {}).items() if k in TUNE_SPACE and isinstance(v, (int, float))}
        if exits:
            out.append(exits)
    return out


def research_candidates(start: Mapping[str, Any], champions: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The research lessons (and the recent champions' exit settings) applied to ``start``, alone and in pairs."""
    singles = []
    lessons = [lesson(start) for _label, lesson in RESEARCH_SEEDS] + list(champion_lessons() if champions is None else champions)
    for raw in lessons:
        change = {k: (_clamp_tune(k, v) if k in TUNE_SPACE else v) for k, v in raw.items()}
        change = {k: v for k, v in change.items() if start.get(k) != v}
        if change and change not in singles:
            singles.append(change)
    pairs = [{**a, **b} for i, a in enumerate(singles) for b in singles[i + 1:] if not set(a) & set(b)]
    return [{**start, **change} for change in singles + pairs]


def search_rules(c: Corpus, start: Mapping[str, Any], rng: random.Random, *, budget: int, max_concurrent: int = 3,
                 progress: Callable[[str], None] | None = None, label: str = "") -> tuple[dict[str, Any], Score, int]:
    """Random local search from ``start``; returns the best rules by the pessimistic total, their score and how many were tried."""
    need = _min_trades(c)
    start = dict(start)
    base = score(replay_bot(c, start, max_concurrent=max_concurrent))
    pool: list[tuple[float, dict[str, Any], Score]] = [(objective(base, need), start, base)]
    seen = {repr(sorted(start.items()))}
    for cand in research_candidates(start):  # the research's lessons first (RESEARCH_SEEDS)
        key = repr(sorted(cand.items()))
        if key not in seen:
            seen.add(key)
            s = score(replay_bot(c, cand, max_concurrent=max_concurrent))
            pool.append((objective(s, need), cand, s))
    for n in range(budget):
        scale = 1.6 if n < budget * 0.35 else 0.8 if n < budget * 0.75 else 0.4
        parent = start if rng.random() < 0.3 else rng.choice(sorted(pool, key=lambda x: -x[0])[:8])[1]
        cand = mutate(parent, rng, scale)
        key = repr(sorted(cand.items()))
        if key in seen:
            continue
        seen.add(key)
        s = score(replay_bot(c, cand, max_concurrent=max_concurrent))
        pool.append((objective(s, need), cand, s))
        if progress is not None and n % 150 == 0:
            top = max(pool, key=lambda x: x[0])
            progress(f"{label}tried {n}/{budget} rule sets; best so far {top[2].net_sol:+.3f} SOL over {top[2].trades} trades")
    top = max(x[0] for x in pool)
    tolerance = max(0.01, 0.1 * abs(top))
    near = [x for x in pool if x[0] >= top - tolerance and x[2].trades >= need]
    _obj, best, best_score = max(near, key=lambda x: (x[2].trades, x[0])) if near else max(pool, key=lambda x: x[0])
    return best, best_score, len(seen)


def tune_bot(bot_id: str, params: Mapping[str, Any], corpus: Corpus, *, budget: int = 500, folds: int = 3, seed: int | None = None,
             max_concurrent: int = 3, progress: Callable[[str], None] | None = None, live_idle: bool = False,
             live_losing: bool = False) -> TuneResult:
    """Search better Final Stretch rules for one bot, and prove the search itself works before trusting it.

    Walk-forward (2026-11-19; it replaced a cross-validation that also tuned on coins newer than the ones it judged, and rated
    searched rules at several SOL a day while the same bots lost live): the coins are cut into ``folds + 1`` blocks in time order.
    For each later block, rules are searched only on the blocks before it and then traded on it, the way a bot trades coins that
    arrive after its last training. Only if those held-out trades make money AND beat the bot's current rules on the same coins by
    a safe margin does the bot take the rules searched on all coins; otherwise the gain was luck, not skill, and the old rules stay.
    """
    started = time.time()
    rng = random.Random(seed if seed is not None else hash((bot_id, int(started // 3600))))
    current = with_bounds(params)
    order = sorted(corpus.tapes, key=lambda t: t.first_ts)
    blocks = [set(t.mint for t in chunk) for chunk in np.array_split(np.array(order, dtype=object), folds + 1)] if order else []
    held_out: list[SimTrade] = []
    old_held_out: list[SimTrade] = []
    tried = 0
    for k in range(1, len(blocks)):
        past = set().union(*blocks[:k])
        train = corpus.subset(lambda t, b=past: t.mint in b)
        test = corpus.subset(lambda t, b=blocks[k]: t.mint in b)
        rules, _s, n = search_rules(train, current, rng, budget=budget, max_concurrent=max_concurrent, progress=progress,
                                    label=f"{bot_id} check {k}/{len(blocks) - 1}: ")
        tried += n
        held_out += replay_bot(test, rules, max_concurrent=max_concurrent)
        old_held_out += replay_bot(test, current, max_concurrent=max_concurrent)
    cv = score(held_out)
    base_ho = score(old_held_out)  # the current rules on exactly the coins the searched rules were judged on
    base = score(replay_bot(corpus, current, max_concurrent=max_concurrent))
    final, final_score, n = search_rules(corpus, current, rng, budget=budget, max_concurrent=max_concurrent, progress=progress,
                                         label=f"{bot_id} final search: ")
    tried += n
    margin = max(0.02, 0.25 * base_ho.sd_sol * math.sqrt(max(1, base_ho.trades)))  # a quarter of the old total's standard error
    accepted = (final is not current and final != current and cv.net_sol > 0 and cv.net_sol > base_ho.net_sol + margin and cv.lcb > base_ho.lcb
                and final_score.lcb > base.lcb)
    # A bot that barely trades learns nothing. If the search proves at least break-even on coins that came after its training,
    # it takes the searched rules to explore (paper money, and its next training sessions judge the results).
    idle = base.trades < _min_trades(corpus) or live_idle  # idle on the replay, or on live coins for a day
    explore = (not accepted and idle and final != current and cv.trades >= 8 and cv.net_sol >= 0
               and final_score.trades >= _min_trades(corpus) and final_score.lcb > base.lcb)
    # The old rules were tuned on these same coins, so the replay flatters them; a bot that loses on new coins (its tier says so)
    # is judged by reality instead: searched rules that make money on coins newer than their training replace them.
    rescue = (not accepted and not explore and live_losing and final != current and cv.trades >= 20 and cv.net_sol > 0.02 and cv.avg_roi > 0.5)
    changed = {k: (current.get(k), final.get(k)) for k in sorted(set(final) | set(current)) if final.get(k) != current.get(k)}
    if rescue:
        accepted = True
        verdict = (f"new rules accepted: the old rules lose on new coins, and searched rules made {cv.net_sol:+.3f} SOL over {cv.trades} trades "
                   f"({cv.avg_roi:+.1f}% a trade) on coins that came after their training (walk-forward)")
    elif explore:
        accepted = True
        verdict = (f"was nearly idle ({base.trades} trades on {corpus.coins} coins), so it takes the searched rules to trade and learn: on coins that "
                   f"came after their training they made {cv.net_sol:+.3f} SOL over {cv.trades} trades ({cv.avg_roi:+.1f}% a trade)")
    elif accepted:
        verdict = (f"new rules accepted: on coins that came after their training (walk-forward), searched rules made {cv.net_sol:+.3f} SOL over "
                   f"{cv.trades} trades vs {base_ho.net_sol:+.3f} over {base_ho.trades} for the old rules on the same coins")
    elif cv.net_sol > base_ho.net_sol and cv.net_sol <= 0:
        verdict = (f"kept the old rules: searched rules lost less on coins that came after their training ({cv.net_sol:+.3f} vs "
                   f"{base_ho.net_sol:+.3f} SOL) but still lost, so there is nothing worth switching to")
    elif cv.net_sol > base_ho.net_sol:
        verdict = (f"kept the old rules: searched rules did better on coins that came after their training ({cv.net_sol:+.3f} vs "
                   f"{base_ho.net_sol:+.3f} SOL) but not by the safe margin of {margin:.3f} SOL")
    else:
        verdict = (f"kept the old rules: searched rules did worse on coins that came after their training ({cv.net_sol:+.3f} vs "
                   f"{base_ho.net_sol:+.3f} SOL), so any gain on known coins would have been luck, not skill")
    chosen = dict(final) if accepted else dict(current)
    # The dump-risk ceiling is checked on its own: the model's risks for every coin come from a model that never saw that
    # coin, so this one-number change is judged honestly even when the rules themselves were fitted on the same coins.
    ceiling, ceiling_note = tune_dump_ceiling(chosen, corpus, max_concurrent=max_concurrent)
    if ceiling is not None and ceiling != float(chosen.get("max_p_dump", 1.0)):
        chosen["max_p_dump"] = ceiling
        accepted = True
        verdict = f"{verdict}; {ceiling_note}"
    quiet, quiet_note = tune_quiet_hours(chosen, corpus, max_concurrent=max_concurrent)
    if quiet is not None:
        chosen.update(quiet)
        accepted = True
        verdict = f"{verdict}; {quiet_note}"
    changed = {k: (current.get(k), chosen.get(k)) for k in sorted(set(chosen) | set(current)) if chosen.get(k) != current.get(k)}
    accepted = accepted and bool(changed)
    return TuneResult(bot_id, {"all": base.as_dict(), "held_out": base_ho.as_dict()}, {"held_out": cv.as_dict(), "all": final_score.as_dict()},
                      chosen, changed if accepted else {}, accepted, verdict, tried, round(time.time() - started, 1), corpus.coins, corpus.coins)


QUIET_WINDOW = (7, 4)  # 07-11 UTC: the weakest window for every rule set tested, every day (tools/research/deep_regime.py, 2026-11-20)


def tune_quiet_hours(params: Mapping[str, Any], corpus: Corpus, *, max_concurrent: int = 3) -> tuple[dict[str, int] | None, str]:
    """Quiet hours on (the one researched window, never a searched one) or off, judged like the dump ceiling: the switch must lift
    the pessimistic total by a safe margin and make more in at least 3 of 4 time blocks, so one bad night cannot decide it."""
    current = (int(params.get("quiet_utc_from", QUIET_WINDOW[0])), int(params.get("quiet_hours", 0) or 0))
    options = {(QUIET_WINDOW[0], 0), QUIET_WINDOW, current}
    with_window = lambda o: {**params, "quiet_utc_from": o[0], "quiet_hours": o[1]}  # noqa: E731
    scores = {o: score(replay_bot(corpus, with_window(o), max_concurrent=max_concurrent)) for o in options}
    base = scores[current]
    best_o, best = max(scores.items(), key=lambda kv: (kv[1].lcb, kv[0] == current))
    margin = max(0.03, 0.25 * base.sd_sol * math.sqrt(max(1, base.trades)))
    if best_o == current or (best_o[1] == 0 and current[1] == 0) or best.lcb < base.lcb + margin or best.net_sol < base.net_sol + 0.02:
        return None, ""
    order = sorted(corpus.tapes, key=lambda t: t.first_ts)
    wins = 0
    for chunk in np.array_split(np.array(order, dtype=object), 4):
        names = {t.mint for t in chunk}
        part = corpus.subset(lambda t, n=names: t.mint in n)
        wins += score(replay_bot(part, with_window(best_o), max_concurrent=max_concurrent)).net_sol >             score(replay_bot(part, with_window(current), max_concurrent=max_concurrent)).net_sol
    if wins < 3:
        return None, ""
    what = f"no new trades {best_o[0]:02d}-{(best_o[0] + best_o[1]) % 24:02d} UTC" if best_o[1] else "quiet hours off"
    return ({"quiet_utc_from": best_o[0], "quiet_hours": best_o[1]},
            f"{what}: {best.net_sol:+.3f} vs {base.net_sol:+.3f} SOL on every coin, more in {wins} of 4 time blocks")


DUMP_CEILINGS = (1.0, 0.3, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03)


def tune_dump_ceiling(params: Mapping[str, Any], corpus: Corpus, *, max_concurrent: int = 3) -> tuple[float | None, str]:
    """Pick the dump-risk ceiling that gives these rules the best pessimistic total on every coin (out-of-fold risks)."""
    if corpus.p_dump is None or not np.isfinite(corpus.p_dump).any():
        return None, ""
    need = _min_trades(corpus)
    current = float(params.get("max_p_dump", 1.0))
    scores = {x: score(replay_bot(corpus, {**params, "max_p_dump": x}, max_concurrent=max_concurrent)) for x in DUMP_CEILINGS}
    base = scores.get(current) or score(replay_bot(corpus, params, max_concurrent=max_concurrent))
    best_x, best = max(((x, s) for x, s in scores.items() if s.trades >= max(need // 2, 4) or x == 1.0), key=lambda kv: kv[1].lcb)
    margin = max(0.03, 0.25 * base.sd_sol * math.sqrt(max(1, base.trades)))
    if best_x == current or best.lcb < base.lcb + margin or best.net_sol < base.net_sol + 0.02:
        return None, ""
    # ... and only if it helps in at least two of the three time blocks
    order = sorted(corpus.tapes, key=lambda t: t.first_ts)
    wins = 0
    for chunk in np.array_split(np.array(order, dtype=object), 3):
        names = {t.mint for t in chunk}
        part = corpus.subset(lambda t, n=names: t.mint in n)
        new = score(replay_bot(part, {**params, "max_p_dump": best_x}, max_concurrent=max_concurrent)).net_sol
        old = score(replay_bot(part, {**params, "max_p_dump": current}, max_concurrent=max_concurrent)).net_sol
        wins += new > old
    if wins < 2:
        return None, ""
    return best_x, (f"dump-risk ceiling {best_x:g}: {base.trades} -> {best.trades} trades, {base.net_sol:+.3f} -> {best.net_sol:+.3f} SOL, "
                    f"dumps avoided {base.exits.get('reflex_dev_sell', 0) + base.exits.get('reflex_whale', 0) - best.exits.get('reflex_dev_sell', 0) - best.exits.get('reflex_whale', 0)}")


# --------------------------------------------------------------------------- why a bot lost: counterfactuals on its real trades

VARIANTS: dict[str, dict[str, Any]] = {
    "as traded": {},
    "ignore single big sells (reflex off)": {"reflex_sell_pct_supply": 100.0},
    "no stagnation exit": {"stagnation_s": 10**7},
    "no stop loss": {"stop_loss_pct": 100.0},
    "hold for graduation (only max hold and progress stop)": {"reflex_sell_pct_supply": 100.0, "stagnation_s": 10**7, "stop_loss_pct": 100.0,
                                                               "trailing_stop_pct": 100.0, "partial_exit_progress": 100.5},
}


def counterfactuals(c: Corpus, positions: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) -> dict[str, Any]:
    """Replay each real trade's exit under the bot's rules and simple alternatives (same coin, same entry second)."""
    index = {m: k for k, m in enumerate(c.mints)}
    results: dict[str, list[float]] = {name: [] for name in VARIANTS}
    matched = 0
    per_exit: dict[str, dict[str, float]] = {}
    for pos in positions:
        coin = index.get(str(pos["mint"]))
        if coin is None:
            continue
        lo, hi = int(c.offsets[coin]), int(c.offsets[coin + 1])
        t_sig = float(pos["signal_ts_ms"]) / 1000.0
        i = lo + int(np.searchsorted(c.m[lo:hi, 0], t_sig, side="right")) - 1
        if i < lo or t_sig - c.m[i, 0] > 30:
            continue
        spend = float(pos.get("spend") or trade_size(params))
        outcomes = {}
        for name, override in VARIANTS.items():
            sim = simulate_position(c, coin, i, {**params, **override}, spend)
            outcomes[name] = sim.net / 1e9 if sim is not None else float("nan")
        if any(math.isnan(v) for v in outcomes.values()):
            continue
        matched += 1
        for name, value in outcomes.items():
            results[name].append(value)
        key = str(pos.get("exit") or "?")
        key = "reflex_whale" if key.startswith("reflex_whale") else key
        bucket = per_exit.setdefault(key, {"n": 0, "real": 0.0, **{name: 0.0 for name in VARIANTS}})
        bucket["n"] += 1
        bucket["real"] += float(pos.get("net") or 0.0)
        for name, value in outcomes.items():
            bucket[name] += value
    return {"matched": matched, "totals": {name: round(sum(v), 4) for name, v in results.items()},
            "by_exit": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in b.items()} for k, b in per_exit.items()}}


def describe_changes(changed: Mapping[str, tuple[Any, Any]]) -> list[str]:
    labels = {
        "entry_progress_min": "earliest entry (% of curve)", "entry_progress_max": "latest entry (% of curve)",
        "min_observed_s": "must watch a coin for at least (s)", "max_observed_s": "skip coins watched longer than (s)",
        "min_net_inflow_30s_sol": "net buying in 30 s at least (SOL)", "max_net_inflow_30s_sol": "skip spikes above (SOL in 30 s)",
        "min_buy_sell_ratio_30s": "buys per sell at least", "min_unique_buyers_60s": "distinct buyers in 60 s at least",
        "max_unique_buyers_60s": "skip crowds above (buyers in 60 s)", "min_unique_buyer_ratio_60s": "distinct-buyer share at least",
        "min_velocity_pct_s": "curve speed at least (%/s)", "max_velocity_pct_s": "skip curve speed above (%/s)", "max_p_rug": "max rug risk",
        "stop_loss_pct": "stop loss (%)", "take_profit_pct": "sell everything at a profit of (%; 0 = off)", "trailing_stop_pct": "trailing stop (%)",
        "max_hold_s": "max hold (s)",
        "reflex_sell_pct_supply": "panic-sell only on single sells above (% of supply)", "partial_exit_progress": "take part profit at (% of curve)",
        "partial_exit_fraction": "part sold there", "stop_progress_drop": "exit if the curve falls (points below entry)",
        "stagnation_s": "stalled-coin check after (s)", "stagnation_min_gain": "stalled means gained less than (points)",
        "hold_through_migration": "hold through graduation", "max_p_dump": "max dump risk", "min_sellers_pct": "wallets that must have sold before (%)",
        "max_crew_pct": "wallets known from earlier crashes, at most (%)",
        "max_dev_sold_pct": "skip when the creator sold more than (% of supply)",
        "fresh_creator_ok": "buy coins from brand-new creators", "override_min_signs": "strong signs needed to bend one rule (0 = never)",
        "tp_initials_at_pct": "take the stake back at (% profit)",
        "min_market_roi": "sit out while the last 2 h of coins averaged below (%)",
        "quiet_hours": "no new trades for (hours) from the quiet start", "quiet_utc_from": "quiet hours start (UTC hour)",
    }
    out = []
    for key, (old, new) in changed.items():
        out.append(f"{labels.get(key, key)}: {_fmt(old)} -> {_fmt(new)}")
    return out


def _fmt(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, float):
        return f"{value:g}" if abs(value) >= 100 else f"{value:.3g}"
    return str(value)


def clamp_for_genome(strategy: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Tuned values go back through the genome bounds (new upper-bound rules are kept as they are)."""
    known = specs(strategy)
    out = clamp_params(strategy, {k: v for k, v in params.items() if k in known})
    for key in ("max_net_inflow_30s_sol", "max_unique_buyers_60s", "max_observed_s", "max_velocity_pct_s"):
        if key in params and key not in known:
            out[key] = params[key]
    return out
