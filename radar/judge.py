"""How good is the crash radar on coins it never saw?  python -m radar.judge

The weights and how the halves are mixed were fixed with the coins born before 09:20 on 2026-12-23. These are the ones after that. Only the alarm level
comes from the newer coins themselves (from the ones that did not crash), so the last column is no test of the promise. That is paper/experiments/promise.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from radar.predict import Radar
from radar.train import MOMENTS, SPLIT, examples, facts, load, moment, ranking


def spread(crashed: np.ndarray, score: np.ndarray, rounds: int = 300) -> float:
    """How much the ranking score would move with other coins of the same kind."""
    rng, n, out = np.random.default_rng(0), len(crashed), []
    for _ in range(rounds):
        i = rng.integers(0, n, n)
        if 0 < crashed[i].sum() < n:
            out.append(ranking(crashed[i], score[i]))
    return float(np.std(out))


def report(coins: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    named = [c for c in (coins or load()) if c["born"]]
    old, new, radar = [c for c in named if c["start"] < SPLIT], [c for c in named if c["start"] >= SPLIT], Radar.load()
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        RandomForestClassifier = None
    print(f"\n{len(new)} newer coins, {sum(c['crash'] for c in new)} of them crash. Score: 0.5 = guessing, 1 = perfect\n")
    print(f"{'':22}{'coins':>6}{'crash':>6}   {'radar':<14}{'its nets':<10}{'its totals':<12}{'forest':<9}{'creator SOL':<13}alarm: caught / false")
    forest = None
    if RandomForestClassifier is not None:  # it learns from all moments together, like the radar's formula
        past = examples(old)
        forest = RandomForestClassifier(400, min_samples_leaf=4, max_features=0.4, random_state=0, n_jobs=4)
        forest.fit(np.concatenate([p[2] for p in past]), np.concatenate([p[3] for p in past]))
    rows = []
    for name, trades, progress in MOMENTS:
        group, at = moment(new, trades, progress)
        truth = np.array([c["crash"] for c in group])
        both = np.array([radar.halves(c["raw"][:n]) for c, n in zip(group, at, strict=True)])
        score = radar.together(both[:, 0], both[:, 1])
        x = np.array([facts(c, n) for c, n in zip(group, at, strict=True)])
        trees = float("nan") if forest is None else ranking(truth, forest.predict_proba(x)[:, 1])
        alarm = score > radar.alarm
        row = {"moment": name, "coins": len(group), "crash": int(truth.sum()), "radar": ranking(truth, score), "spread": spread(truth, score), "nets": ranking(truth, both[:, 0]),
               "totals": ranking(truth, both[:, 1]), "forest": trees, "creator": ranking(truth, x[:, 4]), "caught": float(alarm[truth].mean()), "false": float(alarm[~truth].mean())}
        rows.append(row)
        print(f"{name:22}{row['coins']:>6}{row['crash']:>6}   {row['radar']:.3f} ±{row['spread']:.3f}  {row['nets']:<10.3f}{row['totals']:<12.3f}{row['forest']:<9.3f}{row['creator']:<13.3f}"
              f"{row['caught']:.0%} / {row['false']:.0%}")
    return rows


if __name__ == "__main__":
    report()
