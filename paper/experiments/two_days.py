"""Is it better if a radar knows two days?  python -m paper.experiments.two_days

Two tries, and the rules for both were written down before (paper/predictions_radar_2.md and _3.md): the average score after 15, 30 and 60 trades, on the
later part of both days, which none of them learned from. The old radar is the one the paper is about (paper/frozen.npz), the other one learned both days
(paper/two_days.npz, from python -m radar.train --both FILE). First try: the new one alone. Second try: both look, and the higher warning counts.
"""

from __future__ import annotations

import numpy as np

from paper.experiments.common import PAPER, keep
from radar.predict import Radar
from radar.train import MOMENTS, Coin, examples, never_seen, ranking, scores

BETTER, WORSE = 0.05, 0.02
ROUNDS = 1000


def said(radars: tuple[Radar, ...], coins: list[Coin], at: list[int], facts: np.ndarray) -> np.ndarray:
    """The highest warning of all of them."""
    return np.max([_one(r, coins, at, facts) for r in radars], 0)


def _one(radar: Radar, coins: list[Coin], at: list[int], facts: np.ndarray) -> np.ndarray:
    m = radar.meta
    wide = np.clip((facts - m["mean"]) / m["size"], -3, 3) @ np.array(m["linear"][:-1]) + m["linear"][-1]
    return radar.together(scores(radar.nets, coins, at), wide)


def compare(old: tuple[Radar, ...], new: tuple[Radar, ...], coins: list[Coin]) -> dict[str, dict[str, float]]:
    out = {}
    for (name, *_), (group, at, facts, truth) in zip(MOMENTS, examples(coins), strict=True):
        a, b = said(old, group, at, facts), said(new, group, at, facts)
        rng, yes, no, gaps = np.random.default_rng(0), np.flatnonzero(truth), np.flatnonzero(~truth), []
        for _ in range(ROUNDS):
            i = np.r_[rng.choice(yes, len(yes)), rng.choice(no, len(no))]
            gaps.append(ranking(truth[i], b[i]) - ranking(truth[i], a[i]))
        out[name] = {"crashes": int(truth.sum()), "others": int((~truth).sum()), "old": round(ranking(truth, a), 3), "new": round(ranking(truth, b), 3), "gap_low": round(float(np.quantile(gaps, 0.025)), 3), "gap_high": round(float(np.quantile(gaps, 0.975)), 3)}
        print(f"  {name:22} {out[name]}", flush=True)
    return out


def attempt(old: tuple[Radar, ...], new: tuple[Radar, ...]) -> dict[str, object]:
    result, gap = {}, []
    for day, coins in never_seen().items():
        print(f" {day}:")
        rows = compare(old, new, coins)
        after = [r for name, r in rows.items() if name.startswith("after")]
        mean = {who: round(float(np.mean([r[who] for r in after])), 3) for who in ("old", "new")}
        gap.append(mean["new"] - mean["old"])
        result[day] = {"moments": rows, "mean": mean}
        print(f"  on average {mean['old']:.3f} for the old one, {mean['new']:.3f} for the new one")
    mine, october = gap
    passed = bool(round(october, 3) >= BETTER and round(mine, 3) >= -WORSE)
    print(" passed" if passed else " failed", flush=True)
    return {**result, "passed": passed}


def main() -> int:
    old, new = Radar.load(PAPER), Radar.load(PAPER.parent / "two_days.npz")
    print("First try, the radar that learned both days alone:")
    alone = attempt((old,), (new,))
    print("Second try, both together:")
    keep("two_days", {"alone": alone, "together": attempt((old,), (old, new))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
