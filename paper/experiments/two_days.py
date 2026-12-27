"""Is it better if a radar knows two days?  python -m paper.experiments.two_days

Three tries, and the rules for them were written down before (paper/predictions_radar_2.md, _3.md and _4.md): the average score after 15, 30 and 60 trades, on the
later part of both days, which none of them learned from. The old radar is the one the paper is about (paper/frozen.npz), the other one learned both days
(radar/two_days.npz). First try: the new one alone. Second try: both look, and the higher warning counts. Third try: the same, but both are equally loud with normal coins.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many processes side by side, one core each

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paper.experiments.common import PAPER, keep
from paper.experiments.wallets import quality, table
from radar.events import SLOT_S
from radar.guarantee import LEAST, PROMISE, alarm_level
from radar.judge import alone
from radar.predict import SECOND, SHIPPED, Radar
from radar.train import MOMENTS, SUSPECT, Coin, examples, never_seen, ranking

BETTER, WORSE = 0.05, 0.02
ROUNDS = 1000


def said(radars: tuple[Radar, ...], coins: list[Coin], at: list[int], facts: np.ndarray) -> np.ndarray:
    """The highest warning of all of them."""
    return np.max([alone(r, coins, at, facts) for r in radars], 0)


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


def _lives(job: tuple[bool, list[np.ndarray]]) -> list[tuple[list[int], list[float]]]:
    """For each coin when a radar was more worried than ever before, and how much."""
    both, raws = job
    radar, out = Radar.load(SHIPPED if both else PAPER), []
    for raw in raws:
        at, chance = radar.life(raw)
        new = np.flatnonzero(chance > np.maximum.accumulate(np.r_[0.0, chance])[:-1])
        out.append((at[new].tolist(), chance[new].tolist()))
    return out


def alarms(both: bool, workers: int = 12) -> dict[str, object]:
    """How the alarm would have done, set like it ships: 5% of my newer normal coins may ring. The second day has to live with the same level."""
    out: dict[str, object] = {}
    level = 0.0
    for day, coins in never_seen().items():
        coins = [c for c in coins if len(c["raw"]) >= LEAST]
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_lives, [(both, [c["raw"] for c in coins[k::workers]]) for k in range(workers)]))
        life = [parts[i % workers][i // workers] for i in range(len(coins))]
        highest, crash = np.array([max(p, default=0.0) for _, p in life]), np.array([c["crash"] for c in coins])
        level = level or alarm_level(highest[~crash], PROMISE)
        early = [(c["raw"][-1, 6] - c["raw"][next(n for n, p in zip(at, chance, strict=True) if p > level) - 1, 6]) * SLOT_S for c, (at, chance), top in zip(coins, life, highest, strict=True) if c["crash"] and top > level]
        out[day] = {"crashes": int(crash.sum()), "caught": len(early), "others": int((~crash).sum()), "false": int((highest[~crash] > level).sum()), "seconds": round(float(np.median(early)), 0) if early else None}
        print(f"  {day}: {out[day]}", flush=True)
    return {"level": round(level, 4), **out}


def _tables(job: tuple[bool, list[Coin]]) -> list[tuple[np.ndarray, np.ndarray]]:
    both, coins = job
    radar = Radar.load(SHIPPED if both else PAPER)
    return [table(radar, c) for c in coins]


def wallets(both: bool, workers: int = 12) -> dict[str, object]:
    """Of the wallets it marks right before a crash, how many really sell in it, and how many of those does it find?"""
    out = {}
    for day, coins in never_seen().items():
        crashed = [c for c in coins if c["crash"]]
        with ProcessPoolExecutor(workers) as pool:
            tables = [t for part in pool.map(_tables, [(both, crashed[k::workers]) for k in range(workers)]) for t in part]
        q = quality(tables, SUSPECT)
        out[day] = {"right": round(q["right"], 3), "found": round(q["found"], 3), "marked": q["marked"], "everybody": round(q["crew"] / q["wallets"], 3)}
        print(f"  {day}: {out[day]}", flush=True)
    return out


def main() -> int:
    old, new, louder = Radar.load(PAPER), Radar.load(SECOND), Radar.load(SECOND)
    louder.meta["shift"] += louder.meta["quieter"]  # as it was in the second try
    print("First try, the radar that learned both days alone:")
    alone = attempt((old,), (new,))
    print("Second try, both together:")
    together = attempt((old,), (old, louder))
    print("Third try, both together and equally loud:")
    equal = attempt((old,), (old, new))
    print("The alarm and the marked wallets, the old one alone and both together:")
    keep("two_days", {"alone": alone, "together": together, "equally_loud": equal, "alarm": {"old": alarms(False), "together": alarms(True)}, "wallets": {"old": wallets(False), "together": wallets(True)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
