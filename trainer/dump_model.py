"""Dump-risk model: how likely is a coordinated dump (a loss of 50% or more) if a bot buys this coin right now?

Why this model: replaying every recorded coin showed that most Final Stretch losses are not ordinary misses but
dumps, where a bundle of wallets sells 2-3% of the supply each in the same second and the price falls ~90% before any
exit can land. Avoid those and early entries (60-80% of the curve) turn from losing to roughly break-even or better.
A gradient-boosted model on entry-time features spots them on coins it never saw (held-out AUC ~0.76 on the first
2.3 days of data; the bundler share, rug risk and creator holding drive it).

Training data: the replay corpus (trainer/replay.py). Candidate entries every 10 s from 58% to 96% of the curve; each
is replayed with a neutral hold-for-graduation exit, and labelled 1 when it lost 50% or more.

Honesty: the live model is fitted on every coin. For the rule search, every corpus row instead gets an out-of-fold
prediction from a model that never saw that coin's time block, so tuning ``max_p_dump`` cannot flatter itself.
"""

from __future__ import annotations

import logging
import contextlib
import math
import pickle
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from config import DATA_DIR

logger = logging.getLogger("trench.dump_model")

MODEL_PATH = DATA_DIR / "models" / "dump_model.pkl"
OOF_PATH = DATA_DIR / "replay" / "p_dump_oof.pkl"
DUMP_ROI_PCT = -50.0
MIN_AUC = 0.65
MIN_DUMPS = 30
SNAP_FEATURES = ("progress", "in30", "bs30", "u60", "ur60", "sr60", "gini", "cv", "vel", "obs", "dev_sold", "max_sell60", "p_rug")
OLD_FEATURES = (*SNAP_FEATURES, "top10", "dev_pct", "bundler", "launches", "speed", "creator_prior", "creator_grads", "dev_buy_pct")
CROWD_FEATURES = ("sellers", "wallets", "crew", "top1")  # who is behind the coin (streams/crowd.py), since 2026-12-23
FEATURES = (*OLD_FEATURES, *CROWD_FEATURES)
LABELS = {"progress": "curve progress", "in30": "net buying 30 s", "bs30": "buy/sell ratio", "u60": "buyers 60 s", "ur60": "distinct-buyer share",
          "sr60": "wallet variety", "gini": "buy-size concentration", "cv": "buy rhythm", "vel": "curve speed", "obs": "time watched",
          "dev_sold": "creator sold", "max_sell60": "largest recent sell", "p_rug": "rug risk", "top10": "top-10 holders", "dev_pct": "creator holding",
          "bundler": "bundled at launch", "launches": "creator's other launches", "speed": "climb speed", "creator_prior": "creator's earlier coins",
          "creator_grads": "creator's earlier graduates", "dev_buy_pct": "creator's first buy",
          "sellers": "wallets that ever sold", "wallets": "wallets in the coin", "crew": "known crash wallets", "top1": "biggest wallet"}
NEUTRAL_EXITS = {"reflex_sell_pct_supply": 3.0, "exit_on_dev_sell": True, "stop_loss_pct": 40.0, "trailing_stop_pct": 60.0, "max_hold_s": 1800,
                 "partial_exit_progress": 100.5, "partial_exit_fraction": 1.0, "stop_progress_drop": 12.0, "stagnation_s": 10**7,
                 "stagnation_min_gain": 0.0}


def feature_row(values: Mapping[str, Any], names: tuple[str, ...] = FEATURES) -> list[float]:
    """The model's inputs in a fixed order; unknown values are NaN (the model handles missing values)."""
    out = []
    for name in names:
        try:
            v = float(values.get(name))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            v = math.nan
        out.append(v if math.isfinite(v) else math.nan)
    return out


def live_features(snap: Any, audit: Mapping[str, Any] | None, p_rug: float, crowd: Mapping[str, Any] | None = None) -> dict[str, float]:
    """The same inputs from a live FeatureSnapshot, the coin's audit and its crowd (math workers)."""
    a = audit or {}
    who = crowd if crowd is not None and crowd.get("born") else {}
    obs = float(snap.observed_s or 0.0)
    return {"progress": snap.progress, "in30": snap.net_inflow_30, "bs30": snap.buy_sell_ratio_30, "u60": float(snap.unique_buyers_60),
            "ur60": snap.unique_buyer_ratio_60, "sr60": snap.signer_ratio_60, "gini": snap.trade_gini_60, "cv": snap.inter_arrival_cv_60,
            "vel": snap.velocity_pct_s, "obs": obs, "dev_sold": snap.dev_sold_pct, "max_sell60": snap.max_sell_pct_60, "p_rug": p_rug,
            "top10": a.get("top10_pct"), "dev_pct": a.get("dev_pct"), "bundler": a.get("bundler_pct"), "launches": a.get("creator_launches_72h"),
            "speed": snap.progress / max(obs, 1.0) * 60.0, "creator_prior": a.get("creator_prior"), "creator_grads": a.get("creator_grads"),
            "dev_buy_pct": a.get("dev_buy_pct"), "sellers": who.get("sellers_pct"), "wallets": who.get("traders"), "crew": who.get("crew_pct"),
            "top1": who.get("top_pct")}


@dataclass(slots=True)
class DumpModel:
    estimator: Any = None
    trained_on: int = 0
    dumps: int = 0
    base_rate: float = 0.0
    auc: float = 0.5
    trusted: bool = False
    fitted_ts: float = 0.0
    drivers: list[tuple[str, float]] = field(default_factory=list)
    lift: dict[str, float] = field(default_factory=dict)  # held-out: dump rate among the safest 20% vs everyone
    features: tuple[str, ...] = FEATURES

    def columns(self) -> list[int]:
        """Which of today's inputs this model was trained on: one saved before the crowd columns keeps working until its next refit."""
        return [FEATURES.index(name) for name in getattr(self, "features", OLD_FEATURES)]

    def probability(self, values: Mapping[str, Any]) -> float | None:
        if self.estimator is None:
            return None
        x = np.array([feature_row(values)], dtype=np.float64)[:, self.columns()]
        return float(self.estimator.predict_proba(x)[0, 1])

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    @staticmethod
    def load(path: Path = MODEL_PATH) -> DumpModel | None:
        try:
            with path.open("rb") as fh:
                model = pickle.load(fh)
            return model if isinstance(model, DumpModel) else None
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError):
            return None

    def summary(self) -> str:
        if self.estimator is None:
            return "not trained yet"
        top = ", ".join(LABELS.get(n, n) for n, _ in self.drivers[:3])
        return (f"dump-risk model on {self.trained_on} replayed entries ({self.dumps} dumps): held-out AUC {self.auc:.2f}, "
                f"{'gating entries' if self.trusted else 'observing only'}; strongest signs: {top}")


# --------------------------------------------------------------------------- training data from the replay corpus


def samples(corpus: Any, *, every_s: float = 10.0, lo: float = 58.0, hi: float = 96.0) -> dict[str, np.ndarray]:
    """Candidate entries from the corpus, their features, replayed outcome and coin."""
    from trainer.replay import simulate_position

    rows, coins = [], []
    for coin in range(corpus.coins):
        a, b = int(corpus.offsets[coin]), int(corpus.offsets[coin + 1])
        last = -math.inf
        for i in range(a, b):
            p = corpus.m[i, 1]
            if lo <= p <= hi and corpus.m[i, 0] - last >= every_s:
                rows.append(i)
                coins.append(coin)
                last = corpus.m[i, 0]
    rows_a = np.array(rows, dtype=np.int64)
    coins_a = np.array(coins, dtype=np.int64)
    roi = np.full(len(rows_a), np.nan)
    for j, (i, coin) in enumerate(zip(rows_a, coins_a, strict=True)):
        sim = simulate_position(corpus, int(coin), int(i), NEUTRAL_EXITS, 0.09e9)
        if sim is not None:
            roi[j] = 100.0 * sim.net / sim.cost
    return {"rows": rows_a, "coins": coins_a, "X": matrix(corpus, rows_a, coins_a), "roi": roi,
            "first_ts": np.array([corpus.tapes[k].first_ts for k in coins_a]) if len(coins_a) else np.zeros(0)}


def matrix(corpus: Any, rows: np.ndarray, coins: np.ndarray) -> np.ndarray:
    from trainer.replay import _C

    if not len(rows):
        return np.zeros((0, len(FEATURES)))
    a = corpus.audit_cols[coins]
    obs = corpus.m[rows, _C["obs"]]
    snap = [corpus.m[rows, _C[name]] for name in SNAP_FEATURES]
    speed = corpus.m[rows, 1] / np.maximum(obs, 1.0) * 60.0
    who = [corpus.m[rows, _C[name]] for name in CROWD_FEATURES]
    return np.column_stack([*snap, a[:, 2], a[:, 3], a[:, 4], a[:, 5], speed, a[:, 6], a[:, 7], a[:, 8], *who]).astype(np.float64)


def _fill_blank_columns(X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Columns with no value at all in the training rows become 0 (constant, so never split on). The model handles missing values,
    but a column that is ENTIRELY missing breaks scikit-learn's binning (1.9: "window shape cannot be larger than input array shape")."""
    blank = np.isnan(X[rows]).all(axis=0) if len(X) else np.zeros(X.shape[1], dtype=bool)
    if not blank.any():
        return X
    X = X.copy()
    X[:, blank] = 0.0
    return X


def _estimator(seed: int = 7) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.15, random_state=seed)


AUC_TOLERANCE = 0.03  # a refit's held-out AUC may be this much lower before the current model is kept (sampling noise)
UNSEEN_MIN_ENTRIES, UNSEEN_MIN_DUMPS, UNSEEN_MAX_DROP = 200, 15, 0.05


def keep_old(new: DumpModel, old: DumpModel | None) -> str:
    """Why the current model should stay instead of the refit ('' = adopt the refit). Training must never make the model worse:
    - a trusted model is never replaced by an untrusted one;
    - nor by one whose held-out AUC (same procedure: fit on the older 65% of coins, judge on the newest 35%) is clearly lower;
    - nor by one that ranks dumps much worse on enough entries of coins neither model had seen (``fit(..., old=)`` measures this;
      the current model learned from more recent coins than the refit's probe, so only a big drop counts)."""
    if old is None or old.estimator is None or not old.trusted:
        return ""
    if not new.trusted:
        return f"the refit is not trusted (held-out AUC {new.auc:.3f}), so the current model (AUC {old.auc:.3f}) stays"
    if new.auc < old.auc - AUC_TOLERANCE:
        return f"the refit ranks dumps worse on the newest coins (held-out AUC {new.auc:.3f} vs {old.auc:.3f}), so the current model stays"
    n, d = new.lift.get("unseen_entries") or 0, new.lift.get("unseen_dumps") or 0
    u_new, u_old = new.lift.get("new_auc_unseen"), new.lift.get("old_auc_unseen")
    if n >= UNSEEN_MIN_ENTRIES and d >= UNSEEN_MIN_DUMPS and u_new is not None and u_old is not None and u_new < u_old - UNSEEN_MAX_DROP:
        return (f"on {int(n)} entries neither model had seen the refit ranks dumps much worse (AUC {u_new:.3f} vs {u_old:.3f}), "
                "so the current model stays")
    return ""


def fit(corpus: Any, data: dict[str, np.ndarray] | None = None, old: DumpModel | None = None) -> DumpModel:
    """Fit on the older 65% of coins to measure; trust it only if it ranks dumps well on the newest 35%; then refit on all.
    With ``old`` (the current model), both are also scored on the held-out entries of coins first seen after ``old`` was fitted."""
    from sklearn.metrics import roc_auc_score

    data = data or samples(corpus)
    ok = ~np.isnan(data["roi"])
    X, y, firsts = data["X"][ok], (data["roi"][ok] <= DUMP_ROI_PCT).astype(int), data["first_ts"][ok]
    model = DumpModel(trained_on=int(len(y)), dumps=int(y.sum()), base_rate=float(y.mean()) if len(y) else 0.0, fitted_ts=time.time())
    if len(y) < 500 or y.sum() < MIN_DUMPS or y.sum() == len(y):
        return model
    cut = float(np.quantile(firsts, 0.65))
    tr, te = firsts < cut, firsts >= cut
    if y[te].sum() < 5 or y[tr].sum() < 10:
        return model
    X = _fill_blank_columns(X, tr)
    probe = _estimator().fit(X[tr], y[tr])
    p = probe.predict_proba(X[te])[:, 1]
    model.auc = float(roc_auc_score(y[te], p))
    if old is not None and old.estimator is not None and old.fitted_ts > 0:
        unseen = firsts[te] > old.fitted_ts
        yu = y[te][unseen]
        if yu.sum() >= 5 and len(yu) - yu.sum() >= 5:
            with contextlib.suppress(Exception):
                old_p = old.estimator.predict_proba(X[te][unseen][:, old.columns()])[:, 1]
                model.lift = {"unseen_entries": float(len(yu)), "unseen_dumps": float(yu.sum()),
                              "new_auc_unseen": round(float(roc_auc_score(yu, p[unseen])), 4),
                              "old_auc_unseen": round(float(roc_auc_score(yu, old_p)), 4)}
    safest = np.argsort(p)[: max(1, int(0.2 * len(p)))]
    model.lift = {**model.lift, "dump_rate_all": round(float(y[te].mean()), 4), "dump_rate_safest_20pct": round(float(y[te][safest].mean()), 4)}
    model.trusted = model.auc >= MIN_AUC and model.lift["dump_rate_safest_20pct"] < 0.6 * model.lift["dump_rate_all"]
    model.estimator = _estimator().fit(X, y)
    corr = np.nan_to_num(np.array([abs(np.corrcoef(np.nan_to_num(X[:, j]), y)[0, 1]) if np.nanstd(X[:, j]) > 0 else 0.0 for j in range(X.shape[1])]))
    model.drivers = sorted(((FEATURES[j], round(float(corr[j]), 3)) for j in range(len(FEATURES))), key=lambda kv: -kv[1])[:6]
    return model


def out_of_fold(corpus: Any, data: dict[str, np.ndarray] | None = None, folds: int = 3) -> dict[str, np.ndarray]:
    """For every corpus row: the dump risk from a model that never saw that coin's time block (for honest rule tuning)."""
    data = data or samples(corpus)
    ok = ~np.isnan(data["roi"])
    y = (data["roi"] <= DUMP_ROI_PCT).astype(int)
    order = sorted(range(corpus.coins), key=lambda k: corpus.tapes[k].first_ts)
    blocks = [set(int(k) for k in chunk) for chunk in np.array_split(np.array(order, dtype=np.int64), folds)] if order else []
    out: dict[str, np.ndarray] = {}
    for block in blocks:
        in_block = np.isin(data["coins"], list(block))
        train = ok & ~in_block
        if train.sum() < 300 or y[train].sum() < 10:
            continue
        est = _estimator(seed=11).fit(_fill_blank_columns(data["X"], train)[train], y[train])
        for coin in block:
            a, b = int(corpus.offsets[coin]), int(corpus.offsets[coin + 1])
            rows = np.arange(a, b)
            if not len(rows):
                continue
            Xc = matrix(corpus, rows, np.full(len(rows), coin))
            out[corpus.mints[coin]] = est.predict_proba(Xc)[:, 1].astype(np.float32)
    return out


def save_oof(oof: Mapping[str, np.ndarray], path: Path = OOF_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(dict(oof), fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def load_oof(path: Path = OOF_PATH) -> dict[str, np.ndarray]:
    try:
        with path.open("rb") as fh:
            data = pickle.load(fh)
        return dict(data) if isinstance(data, dict) else {}
    except (OSError, pickle.UnpicklingError, EOFError, ValueError):
        return {}
