"""Learning from the bot's own paper trades: an entry-outcome model per strategy and a written lesson per loss.

Entry model
    Logistic regression (plain numpy, L2, standardized inputs) on the features each trade entered with
    (from its signal: curve progress, 30 s inflow, buy/sell ratio, buyers, buyer ratio, signer ratio,
    trade-size Gini, arrival rhythm, curve speed, rug risk, time watched, hype). Label: the trade made
    money after every fee. It only gates entries once it is *trusted*: enough trades, and on held-out
    trades it beats both chance (AUC) and the plain base rate (log loss). Until then it observes.

Loss lessons
    For each losing trade, compare its entry features with the same bot's winners (or the strategy's,
    if the bot has too few) and name the features where this entry sat furthest outside the winners'
    typical range. That sentence is stored in the decision log and shown in the app, and the same
    signal is what the entry model learns from numerically.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from config import DATA_DIR

MODEL_DIR = DATA_DIR / "models"
ENTRY_FEATURES: tuple[str, ...] = ("progress", "in30", "bs30", "u60", "ur60", "sr60", "gini", "cv", "vel", "p_rug", "obs", "hype")
FEATURE_LABELS = {
    "progress": "curve progress at entry (%)", "in30": "net buying in the last 30 s (SOL)", "bs30": "buy/sell ratio over 30 s",
    "u60": "unique buyers in 60 s", "ur60": "unique-buyer ratio", "sr60": "signer ratio (wallet variety)", "gini": "trade-size concentration",
    "cv": "buy timing irregularity", "vel": "curve speed (%/s)", "p_rug": "rug risk", "obs": "seconds watched before entry", "hype": "hype score",
}
MIN_TRADES_TO_FIT = 60
MIN_AUC = 0.60


def entry_features(signal_features: Mapping[str, Any] | None) -> dict[str, float]:
    """Flatten a stored signal (signals.features_json) into the model's inputs; missing values stay NaN."""
    s = dict(signal_features or {})
    detail = dict(s.get("detail") or {})

    def num(v: Any) -> float:
        try:
            x = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return x if math.isfinite(x) else float("nan")

    return {
        "progress": num(s.get("progress")), "in30": num(detail.get("in30")), "bs30": num(detail.get("bs30")), "u60": num(detail.get("u60")),
        "ur60": num(detail.get("ur60")), "sr60": num(detail.get("sr60")), "gini": num(detail.get("gini")), "cv": num(detail.get("cv")),
        "vel": num(detail.get("vel")), "p_rug": num(s.get("p_rug")), "obs": num(detail.get("obs")), "hype": num(detail.get("ai")),
    }


@dataclass(slots=True)
class EntryModel:
    strategy: str
    weights: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    trained_on: int = 0
    base_rate: float = 0.0
    auc: float = 0.5
    logloss: float = 0.0
    base_logloss: float = 0.0
    trusted: bool = False
    fitted_ts: float = 0.0

    def probability(self, feats: Mapping[str, float]) -> float:
        z = self.bias
        for name, w in self.weights.items():
            v = feats.get(name, float("nan"))
            x = 0.0 if v != v else (v - self.means.get(name, 0.0)) / (self.stds.get(name, 1.0) or 1.0)  # missing -> mean
            z += w * max(-5.0, min(5.0, x))
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))

    def top_drivers(self, n: int = 3) -> list[tuple[str, float]]:
        return sorted(self.weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]

    def save(self, path: Path | None = None) -> Path:
        path = path or model_path(self.strategy)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, strategy: str) -> EntryModel | None:
        try:
            data = json.loads(model_path(strategy).read_text(encoding="utf-8"))
            return cls(**data)
        except (OSError, ValueError, TypeError):
            return None


def model_path(strategy: str) -> Path:
    return MODEL_DIR / f"entry_{strategy}.json"


def _auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _logloss(ps: Sequence[float], labels: Sequence[int]) -> float:
    eps = 1e-6
    return -sum(y * math.log(max(eps, p)) + (1 - y) * math.log(max(eps, 1 - p)) for p, y in zip(ps, labels, strict=True)) / max(1, len(labels))


def fit_entry_model(strategy: str, rows: Sequence[Mapping[str, float]], labels: Sequence[int], *, l2: float = 2.0, seed: int = 7) -> EntryModel:
    """Fit on 80% of trades, judge on the held-out 20%; ``trusted`` only if it beats chance and the base rate there."""
    data = list(zip(rows, labels, strict=True))
    random.Random(seed).shuffle(data)
    split = max(1, int(len(data) * 0.8))
    train, test = data[:split], data[split:]
    feats = [f for f in ENTRY_FEATURES if sum(1 for r, _ in train if r.get(f, float("nan")) == r.get(f, float("nan"))) >= max(5, len(train) // 3)]
    means = {f: float(np.nanmean([r.get(f, np.nan) for r, _ in train])) for f in feats}
    stds = {f: float(np.nanstd([r.get(f, np.nan) for r, _ in train])) or 1.0 for f in feats}

    def matrix(part: Sequence[tuple[Mapping[str, float], int]]) -> np.ndarray:
        out = np.zeros((len(part), len(feats)))
        for i, (r, _) in enumerate(part):
            for j, f in enumerate(feats):
                v = r.get(f, float("nan"))
                out[i, j] = 0.0 if v != v else max(-5.0, min(5.0, (v - means[f]) / stds[f]))
        return out

    x, y = matrix(train), np.array([lab for _, lab in train], dtype=float)
    w, b = np.zeros(len(feats)), 0.0
    base = float(y.mean()) if len(y) else 0.5
    b = math.log(max(1e-3, base) / max(1e-3, 1 - base))
    for _ in range(3000):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -40, 40)))
        w -= 0.1 * (x.T @ (p - y) / len(y) + l2 * w / len(y))
        b -= 0.1 * float(np.mean(p - y))
    model = EntryModel(strategy=strategy, weights={f: float(v) for f, v in zip(feats, w, strict=True)}, bias=float(b), means=means, stds=stds,
                       trained_on=len(data), base_rate=round(base, 4), fitted_ts=time.time())
    if test:
        ps = [model.probability(r) for r, _ in test]
        ys = [lab for _, lab in test]
        model.auc = round(_auc(ps, ys), 4)
        model.logloss = round(_logloss(ps, ys), 4)
        model.base_logloss = round(_logloss([base] * len(ys), ys), 4)
        model.trusted = len(data) >= MIN_TRADES_TO_FIT and model.auc >= MIN_AUC and model.logloss < model.base_logloss
    return model


def keep_old_entry(new: EntryModel, old: EntryModel | None, tolerance: float = 0.03) -> str:
    """Why the current entry model should stay instead of the refit ('' = adopt it): a trusted model is never replaced by an
    untrusted one or by one that scores worse on its held-out trades (beyond sampling noise)."""
    if old is None or not old.trusted:
        return ""
    if not new.trusted:
        return f"the refit is not trusted (held-out AUC {new.auc:.2f}), so the current model (AUC {old.auc:.2f}) stays"
    if new.auc < old.auc - tolerance:
        return f"the refit scores worse on held-out trades (AUC {new.auc:.2f} vs {old.auc:.2f}), so the current model stays"
    return ""


SHADOW_UP, SHADOW_DOWN, SHADOW_HORIZON_S = 6.0, 6.0, 900.0


def shadow_samples(checks: Sequence[tuple[int, str, Mapping[str, Any]]], graduated_at: Mapping[str, float]) -> tuple[list[dict[str, float]], list[int]]:
    """Label every coin the bot *checked* in the entry zone by what happened next, as if it had bought ("shadow trades").

    A check at progress p wins if the coin graduated within 30 minutes or climbed ``SHADOW_UP`` points before falling
    ``SHADOW_DOWN``; it loses on the opposite; flat paths are skipped. One sample per coin per two minutes. This gives the
    entry model hundreds of outcomes an hour instead of a handful of real trades, at no cost.
    """
    by_mint: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    for ts, mint, body in checks:
        by_mint.setdefault(mint, []).append((ts, body))
    rows: list[dict[str, float]] = []
    labels: list[int] = []
    for mint, seq in by_mint.items():
        seq.sort(key=lambda x: x[0])
        last_sample = -1e18
        grad = graduated_at.get(mint)
        for i, (ts, body) in enumerate(seq):
            p = body.get("progress")
            if p is None or not 65.0 <= float(p) <= 96.0 or not body.get("trades") or ts - last_sample < 120_000:
                continue
            p = float(p)
            label = None
            if grad is not None and 0 <= grad * 1000 - ts <= 1_800_000:
                label = 1
            else:
                for ts2, b2 in seq[i + 1:]:
                    if ts2 - ts > SHADOW_HORIZON_S * 1000:
                        break
                    q = float(b2.get("progress") or p)
                    if q >= p + SHADOW_UP:
                        label = 1
                        break
                    if q <= p - SHADOW_DOWN:
                        label = 0
                        break
            if label is None:
                continue
            f = list(body.get("f") or []) + [-1.0] * 8
            def v(x: Any) -> float:
                return float("nan") if x is None or x == -1.0 else float(x)
            rows.append({"progress": p, "in30": v(body.get("in30")), "u60": v(body.get("u60")), "obs": v(body.get("obs")),
                         "bs30": v(f[0]), "ur60": v(f[1]), "sr60": v(f[2]), "gini": v(f[3]), "cv": v(f[4]), "vel": v(f[5]), "p_rug": v(f[6]), "hype": v(f[7])})
            labels.append(label)
            last_sample = ts
    return rows, labels


def loss_lesson(loser: Mapping[str, float], winners: Sequence[Mapping[str, float]], *, net_sol: float, exit_reason: str) -> tuple[str, list[dict[str, Any]]]:
    """One sentence on what was different about this losing entry, plus the per-feature evidence behind it."""
    evidence: list[dict[str, Any]] = []
    for f in ENTRY_FEATURES:
        v = loser.get(f, float("nan"))
        vals = sorted(x for x in (w.get(f, float("nan")) for w in winners) if x == x)
        if v != v or len(vals) < 4:
            continue
        lo, med, hi = vals[len(vals) // 4], vals[len(vals) // 2], vals[(3 * len(vals)) // 4]
        spread = max(hi - lo, abs(med) * 0.1, 1e-9)
        distance = (lo - v) / spread if v < lo else (v - hi) / spread if v > hi else 0.0
        if distance > 0:
            evidence.append({"feature": f, "label": FEATURE_LABELS[f], "value": round(v, 4), "winners_low": round(lo, 4), "winners_median": round(med, 4),
                             "winners_high": round(hi, 4), "distance": round(distance, 3), "direction": "low" if v < lo else "high"})
    evidence.sort(key=lambda e: e["distance"], reverse=True)
    outcome = f"Lost {abs(net_sol):.4f} SOL ({exit_reason.replace('_', ' ') or 'exit'})."
    if not winners:
        return f"{outcome} No winning trades to compare with yet; the entry model learns from this loss once enough trades exist.", []
    if not evidence:
        return f"{outcome} The entry looked like this bot's winners on every signal; likely bad luck or a late dump, not a rule problem.", []
    parts = [f"{e['label']} was {_fmt(e['value'])}, winners entered at {_fmt(e['winners_low'])}-{_fmt(e['winners_high'])}" for e in evidence[:2]]
    return f"{outcome} Different from the winners: " + "; ".join(parts) + ".", evidence[:4]


def _fmt(v: float) -> str:
    return f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"
