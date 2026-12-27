"""How good is the crash radar on coins it never saw?  python -m radar.judge

It learned from the older part of my recordings. The first table has the newer part. Only the alarm level comes from these coins themselves (from the ones
that did not crash), so the last column is no test of the promise there. That is paper/experiments/promise.py. The second table is another day, two months
earlier.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from radar.predict import Radar
from radar.train import (
    FACTS,
    MOMENTS,
    OCTOBER_SPLIT,
    Coin,
    examples,
    never_seen,
    ranking,
    to_learn,
)


def spread(crashed: np.ndarray, score: np.ndarray, rounds: int = 300) -> float:
    """How much the ranking score would move with other coins of the same kind."""
    rng, n, out = np.random.default_rng(0), len(crashed), []
    for _ in range(rounds):
        i = rng.integers(0, n, n)
        if 0 < crashed[i].sum() < n:
            out.append(ranking(crashed[i], score[i]))
    return float(np.std(out))


def forest_of(old: list[Coin]) -> Any:
    """Something simpler to compare with. None without scikit-learn."""
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        return None
    past = examples(old)  # it learns from all moments together, like the radar's formula
    return RandomForestClassifier(400, min_samples_leaf=4, max_features=0.4, random_state=0, n_jobs=4).fit(np.concatenate([p[2] for p in past]), np.concatenate([p[3] for p in past]))


def report(name: str, new: list[Coin], radar: Radar, forest: Any = None) -> list[dict[str, Any]]:
    """``new``: coins the radar and the forest didn't learn from."""
    print(f"\n{name}: {len(new)} coins, {sum(c['crash'] for c in new)} of them crash. Score: 0.5 = guessing, 1 = perfect\n")
    print(f"{'':22}{'coins':>6}{'crash':>6}   {'radar':<14}{'its nets':<10}{'its totals':<12}{'forest':<9}{'creator SOL':<13}alarm: caught / false")
    rows = []
    for (moment, *_), (group, at, x, truth) in zip(MOMENTS, examples(new), strict=True):
        both = np.array([radar.halves(c["raw"][:n]) for c, n in zip(group, at, strict=True)])
        score = radar.together(both[:, 0], both[:, 1])
        trees = float("nan") if forest is None else ranking(truth, forest.predict_proba(x)[:, 1])
        alarm = score > radar.alarm
        row = {"moment": moment, "coins": len(group), "crash": int(truth.sum()), "radar": ranking(truth, score), "spread": spread(truth, score), "nets": ranking(truth, both[:, 0]),
               "totals": ranking(truth, both[:, 1]), "forest": trees, "creator": ranking(truth, x[:, FACTS.index("creator bought")]), "caught": float(alarm[truth].mean()), "false": float(alarm[~truth].mean())}
        rows.append(row)
        print(f"{moment:22}{row['coins']:>6}{row['crash']:>6}   {row['radar']:.3f} ±{row['spread']:.3f}  {row['nets']:<10.3f}{row['totals']:<12.3f}{row['forest']:<9.3f}{row['creator']:<13.3f}"
              f"{row['caught']:.0%} / {row['false']:.0%}")
    return rows


def main() -> None:
    radar = Radar.load()
    forest = forest_of([c for c in to_learn() if c["born"] and c["start"] > OCTOBER_SPLIT])
    for name, coins in never_seen().items():
        report(name, coins, radar, forest)


if __name__ == "__main__":
    main()
