"""Rug-probability gate: hard kills + a logistic model over the ten anti-rug features.

Features (each mapped to a 0..1 "risk" before the model):
    F1 authority_risk     mint/freeze authority alive or honeypot-capable Token-2022 extension
    F2 top10_pct          top-10 holders excl. curve/pools
    F3 dev_pct            creator holding
    F4 bundler_pct        supply bought in the creation slot and the next
    F5 signer_ratio       unique signers / trades over 60 s (low = wash loop)
    F6 trade_gini         buy-size concentration over 60 s
    F7 inter_arrival_cv   regularity of buy timing (low = timer bots)
    F8 creator_launches   coins launched by the same creator in 72 h (serial launcher)
    F9 sell_absorption    recovery after a >= 2 SOL dump (low = no real demand)
    F10 metadata_reuse    image CID or X handle already used by another coin

Two more hard kills need no model (both from streams/crowd.py): a crowd in which almost nobody has ever sold is not a crowd
(``min_sellers_pct``), and wallets known from earlier mass dumps are here to do it again (``max_crew_pct``).

The default weights are a documented *prior* (the thresholds in the source blueprint were
heuristics, not results from the cited papers). ``fit_logistic`` refits them from labelled
``feature_snapshots`` once the bot has observed enough outcomes; the trainer stores the result
in ``data/models/rug_model.json``, which this module loads when present.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from math_engine.features import FeatureSnapshot

FEATURES: tuple[str, ...] = (
    "authority_risk",
    "top10_pct",
    "dev_pct",
    "bundler_pct",
    "signer_ratio",
    "trade_gini",
    "inter_arrival_cv",
    "creator_launches",
    "sell_absorption",
    "metadata_reuse",
)
_UNKNOWN_RISK = 0.5


def _clip01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _known(x: Any) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def risk_vector(audit: Mapping[str, Any] | None, snap: FeatureSnapshot) -> dict[str, float]:
    """Map raw evidence to per-feature risks in [0, 1] (unknown evidence -> 0.5)."""
    a = audit or {}
    risks: dict[str, float] = {}
    if a.get("authorities_revoked") is None:
        risks["authority_risk"] = _UNKNOWN_RISK
    else:
        risks["authority_risk"] = 0.0 if a.get("authorities_revoked") and not a.get("critical_extensions") else 1.0
    top10 = a.get("top10_pct")
    risks["top10_pct"] = _clip01((float(top10) - 15.0) / 45.0) if _known(top10) else _UNKNOWN_RISK
    dev = a.get("dev_pct")
    risks["dev_pct"] = _clip01(float(dev) / 15.0) if _known(dev) else _UNKNOWN_RISK
    bundler = a.get("bundler_pct")
    risks["bundler_pct"] = _clip01(float(bundler) / 30.0) if _known(bundler) else _UNKNOWN_RISK
    risks["signer_ratio"] = _clip01((0.75 - snap.signer_ratio_60) / 0.45) if _known(snap.signer_ratio_60) else _UNKNOWN_RISK
    risks["trade_gini"] = _clip01((snap.trade_gini_60 - 0.5) / 0.45) if _known(snap.trade_gini_60) else _UNKNOWN_RISK
    risks["inter_arrival_cv"] = _clip01((0.8 - snap.inter_arrival_cv_60) / 0.7) if _known(snap.inter_arrival_cv_60) else _UNKNOWN_RISK
    launches = a.get("creator_launches_72h")
    risks["creator_launches"] = _clip01((float(launches) - 1.0) / 4.0) if _known(launches) else _UNKNOWN_RISK
    risks["sell_absorption"] = _clip01((0.5 - snap.absorption) / 1.0) if _known(snap.absorption) else 0.25
    reuse = int(a.get("image_reuse", 0) or 0) + int(a.get("handle_reuse", 0) or 0)
    risks["metadata_reuse"] = 1.0 if reuse > 0 else (0.0 if a else _UNKNOWN_RISK)
    return risks


@dataclass(slots=True)
class RugModel:
    bias: float = -3.0
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "authority_risk": 6.0,
            "top10_pct": 1.6,
            "dev_pct": 1.4,
            "bundler_pct": 1.4,
            "signer_ratio": 1.2,
            "trade_gini": 0.8,
            "inter_arrival_cv": 0.8,
            "creator_launches": 1.5,
            "sell_absorption": 0.6,
            "metadata_reuse": 1.2,
        }
    )
    source: str = "prior"

    def probability(self, risks: Mapping[str, float]) -> float:
        z = self.bias + sum(self.weights.get(name, 0.0) * risks.get(name, _UNKNOWN_RISK) for name in FEATURES)
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"bias": self.bias, "weights": self.weights, "source": self.source}, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> RugModel:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls()
        model.bias = float(data.get("bias", model.bias))
        model.weights.update({k: float(v) for k, v in (data.get("weights") or {}).items() if k in FEATURES})
        model.source = str(data.get("source", "file"))
        return model


@dataclass(frozen=True, slots=True)
class GateThresholds:
    max_top10_pct: float = 40.0
    max_dev_pct: float = 10.0
    max_bundler_pct: float = 20.0
    min_signer_ratio: float = 0.45
    max_trade_gini: float = 0.82
    min_inter_arrival_cv: float = 0.25
    max_creator_launches_72h: int = 3
    allow_metadata_reuse: bool = False
    max_p_rug: float = 0.25
    min_sellers_pct: float = 0.0  # share of a coin's wallets that must have sold at least once (0 = not checked)
    max_crew_pct: float = 100.0  # share of its wallets that may be known from earlier mass dumps (100 = not checked)
    require_audit: bool = True

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> GateThresholds:
        defaults = cls()
        return cls(**{name: type(getattr(defaults, name))(params[name]) for name in cls.__dataclass_fields__ if name in params})


@dataclass(frozen=True, slots=True)
class GateResult:
    passed: bool
    p_rug: float
    reasons: tuple[str, ...]
    risks: Mapping[str, float]


def fake_crowd(crowd: Mapping[str, Any] | None, need_pct: float) -> str | None:
    """Why this coin's crowd cannot be trusted, or None. A coin the bot did not follow from birth cannot be judged, and is not bought blind."""
    if need_pct <= 0:
        return None
    if crowd is None or not crowd.get("born"):
        return "crowd unknown (not seen from birth)"
    share = float(crowd.get("sellers_pct") or 0.0)
    return f"fake crowd (only {share:.0f}% ever sold)" if share < need_pct else None


def known_crew(crowd: Mapping[str, Any] | None, limit_pct: float) -> str | None:
    """A crash crew is in this coin: why it must not be bought, or None."""
    if limit_pct >= 100:
        return None
    share = float((crowd or {}).get("crew_pct") or 0.0)
    if share > limit_pct:
        return f"crash crew ({share:.0f}% of its wallets)"
    if crowd is None or not crowd.get("born"):
        return "crash crew unknown (its first trades were not heard)"  # no buying blind
    return "still learning today's crash crews" if crowd.get("crews_known") is False else None


def evaluate_gate(audit: Mapping[str, Any] | None, snap: FeatureSnapshot, thresholds: GateThresholds, model: RugModel,
                  crowd: Mapping[str, Any] | None = None, whale_limit_pct: float = 100.0) -> GateResult:
    """``whale_limit_pct``: the engine's biggest-holder limit. The engine reads the holders on-chain right before it buys, but a bot whose
    signal it refuses does not look at that coin again for 30 minutes; checked here too, the bot simply waits until the whale is gone."""
    reasons: list[str] = []
    whale = float((crowd or {}).get("top_pct") or 0.0)
    if whale_limit_pct < 100 and whale >= whale_limit_pct:
        reasons.append(f"whale ({whale:.0f}% in one wallet)")
    doubt = fake_crowd(crowd, thresholds.min_sellers_pct)
    if doubt:
        reasons.append(doubt)
    crew = known_crew(crowd, thresholds.max_crew_pct)
    if crew:
        reasons.append(crew)
    if audit is None:
        if thresholds.require_audit:
            reasons.append("unaudited")
    else:
        if audit.get("authorities_revoked") is False:
            reasons.append("authority_alive")
        if audit.get("critical_extensions"):
            reasons.append("honeypot_extension:" + ",".join(audit["critical_extensions"]))
        for key, limit, label in (
            ("top10_pct", thresholds.max_top10_pct, "top10"),
            ("dev_pct", thresholds.max_dev_pct, "dev"),
            ("bundler_pct", thresholds.max_bundler_pct, "bundler"),
        ):
            value = audit.get(key)
            if _known(value) and float(value) > limit:
                reasons.append(f"{label}>{limit:g}")
        launches = audit.get("creator_launches_72h")
        if _known(launches) and int(launches) > thresholds.max_creator_launches_72h:
            reasons.append("serial_creator")
        if not thresholds.allow_metadata_reuse and (int(audit.get("image_reuse", 0) or 0) + int(audit.get("handle_reuse", 0) or 0)) > 0:
            reasons.append("copycat_metadata")
    if _known(snap.signer_ratio_60) and snap.signer_ratio_60 < thresholds.min_signer_ratio:
        reasons.append("wash_signers")
    if _known(snap.trade_gini_60) and snap.trade_gini_60 > thresholds.max_trade_gini:
        reasons.append("whale_concentration")
    if _known(snap.inter_arrival_cv_60) and snap.inter_arrival_cv_60 < thresholds.min_inter_arrival_cv:
        reasons.append("timer_bots")
    risks = risk_vector(audit, snap)
    p_rug = model.probability(risks)
    if p_rug > thresholds.max_p_rug:
        reasons.append(f"p_rug={p_rug:.2f}")
    return GateResult(passed=not reasons, p_rug=p_rug, reasons=tuple(reasons), risks=risks)


def fit_logistic(rows: Sequence[Mapping[str, float]], labels: Sequence[int], *, l2: float = 1.0, iterations: int = 2_000, learning_rate: float = 0.1) -> RugModel:
    """Refit the model on labelled risk vectors (label 1 = rugged/dumped). Plain numpy gradient descent."""
    if len(rows) != len(labels) or len(rows) < 20:
        raise ValueError("need at least 20 labelled examples")
    x = np.array([[row.get(name, _UNKNOWN_RISK) for name in FEATURES] for row in rows], dtype=np.float64)
    y = np.array(labels, dtype=np.float64)
    w = np.zeros(x.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(iterations):
        z = np.clip(x @ w + b, -40, 40)
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = x.T @ (p - y) / n + l2 * w / n
        grad_b = float(np.mean(p - y))
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b
    model = RugModel(bias=float(b), weights={name: float(v) for name, v in zip(FEATURES, w, strict=True)}, source=f"fitted:{n}")
    return model
