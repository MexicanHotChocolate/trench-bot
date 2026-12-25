"""How good is the crash radar on coins it never saw?  python -m radar.judge

Everything (weights, how the halves are mixed, the alarm level) was fixed with the coins born before 09:20 on 2026-12-23. These are the ones after that.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from radar.predict import Radar
from radar.train import MOMENTS, SPLIT, facts, load, moment, ranking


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
    rows = []
    for name, trades, progress in MOMENTS:
        group, at = moment(new, trades, progress)
        truth = np.array([c["crash"] for c in group])
        both = np.array([radar.halves(c["raw"][:n]) for c, n in zip(group, at, strict=True)])
        score = both @ [radar.meta["deep"], radar.meta["wide"]] + radar.meta["shift"]
        x = np.array([facts(c, n) for c, n in zip(group, at, strict=True)])
        forest = float("nan")
        if RandomForestClassifier is not None:
            past, then = moment(old, trades, progress)
            model = RandomForestClassifier(400, min_samples_leaf=4, max_features=0.4, random_state=0, n_jobs=4)
            model.fit(np.array([facts(c, n) for c, n in zip(past, then, strict=True)]), [c["crash"] for c in past])
            forest = ranking(truth, model.predict_proba(x)[:, 1])
        alarm = 1 / (1 + np.exp(-score)) >= radar.alarm
        row = {"moment": name, "coins": len(group), "crash": int(truth.sum()), "radar": ranking(truth, score), "spread": spread(truth, score), "nets": ranking(truth, both[:, 0]),
               "totals": ranking(truth, both[:, 1]), "forest": forest, "creator": ranking(truth, x[:, 4]), "caught": float(alarm[truth].mean()), "false": float(alarm[~truth].mean())}
        rows.append(row)
        print(f"{name:22}{row['coins']:>6}{row['crash']:>6}   {row['radar']:.3f} ±{row['spread']:.3f}  {row['nets']:<10.3f}{row['totals']:<12.3f}{row['forest']:<9.3f}{row['creator']:<13.3f}"
              f"{row['caught']:.0%} / {row['false']:.0%}")
    return rows


if __name__ == "__main__":
    report()
