"""The crash radar keeps learning from the coins the bot has watched.  python -m radar.grow

A new model has to earn its place. The newest crashes are kept away from it, then the old and the new one are both judged on exactly those coins. Only a
clear winner is used, so a bad round can never make the radar worse. The bot starts this by itself when it has collected enough (trainer/tournament.py).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from radar.collect import read
from radar.guarantee import set_alarm
from radar.predict import OWN_WEIGHTS, Radar
from radar.train import BLOCKS, MOMENTS, STEPS, Coin, examples, fit, load, ranking, save, unpack

MIN_NEW = 40  # crashes since the last round: an hour or two of pump.fun
TEST_SHARE, MIN_TEST = 0.25, 15  # the newest crashes, which only judge
NORMAL_PER_CRASH = 12  # nearly all coins just die, more of them teach nothing new
MOST_CRASHES = 1500  # the newest ones: these people change their tricks, and old ones make the model slow to follow
SURE = 0.8  # the new model must win in this share of re-drawn tests
HISTORY = "history.json"


def history(folder: Path) -> list[dict[str, Any]]:
    try:
        rounds = json.loads((folder / HISTORY).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return rounds if isinstance(rounds, list) else []


def new_crashes(folder: Path) -> int:
    """Crashes collected since the last round. Reads only the small columns, so the bot can ask often."""
    since, count = max((r.get("until", 0) for r in history(folder)), default=0), 0
    for path in folder.glob("coins_*.npz"):
        try:
            with np.load(path) as z:
                count += int((z["crash"] & (z["start"] > since)).sum())
        except (OSError, ValueError, KeyError):
            continue
    return count


def choose(coins: list[Coin]) -> list[Coin]:
    """The newest crashes and enough normal coins from the same time, oldest first."""
    crashed = sorted((c for c in coins if c["crash"]), key=lambda c: c["start"])[-MOST_CRASHES:]
    normal = [c for c in coins if not c["crash"] and crashed and c["start"] >= crashed[0]["start"] - 3600]
    if len(normal) > NORMAL_PER_CRASH * len(crashed):
        normal = [normal[i] for i in np.random.default_rng(0).choice(len(normal), NORMAL_PER_CRASH * len(crashed), replace=False)]
    return sorted(crashed + normal, key=lambda c: c["start"])


def duel(old: Radar, new: Radar, coins: list[Coin]) -> tuple[float, float, float]:
    """Mean score of both over the moments in a coin's life, and how often the new one stays ahead when the coins are drawn again."""
    tests = []
    for group, at, _, truth in examples([c for c in coins if c["born"]]):
        if truth.sum() >= 5 and (~truth).sum() >= 5:
            tests.append((truth, *(np.array([radar.chance(c["raw"][:n]) for c, n in zip(group, at, strict=True)]) for radar in (old, new))))
    if not tests:
        return 0.0, 0.0, 0.0
    rng, ahead, rounds = np.random.default_rng(0), 0, 300
    for _ in range(rounds):
        gap = 0.0
        for truth, a, b in tests:
            yes, no = np.flatnonzero(truth), np.flatnonzero(~truth)
            i = np.r_[rng.choice(yes, len(yes)), rng.choice(no, len(no))]
            gap += ranking(truth[i], b[i]) - ranking(truth[i], a[i])
        ahead += gap > 0
    return float(np.mean([ranking(t, a) for t, a, _ in tests])), float(np.mean([ranking(t, b) for t, _, b in tests])), ahead / rounds


def grow(folder: Path, base: list[Coin] | None = None, *, workers: int = 2, steps: int | None = None, say: Callable[[str], None] = print) -> dict[str, Any] | None:
    """One round. None when there is not enough to learn from yet."""
    fresh = new_crashes(folder)
    if fresh < MIN_NEW:
        say(f"Not enough yet: {fresh} new crashes, it takes {MIN_NEW}.")
        return None
    began = time.time()
    coins = choose((load() if base is None else base) + unpack(read(sorted(folder.glob("coins_*.npz")))))
    marks = [c["start"] for c in coins if c["crash"] and c["born"]]
    test = max(MIN_TEST, int(len(marks) * TEST_SHARE))
    if len(marks) - test < 2 * BLOCKS:
        say("Not enough older crashes to learn from yet.")
        return None
    learn_on, judge_on = [c for c in coins if c["start"] < marks[-test]], [c for c in coins if c["start"] >= marks[-test]]
    many = sum(c["crash"] for c in learn_on)
    meta, nets = fit(learn_on, say, workers, steps or int(STEPS * min(2.5, max(1.0, many / 100))))
    path = folder / OWN_WEIGHTS
    old = Radar.load(path) if path.exists() else Radar.load()
    trial = folder / "trial.npz"
    save(trial, meta, nets)
    before, after, sure = duel(old, Radar.load(trial), judge_on)
    save(trial, set_alarm(Radar.load(trial), judge_on), nets)  # the promise about false alarms is renewed with the newest coins
    won = after > before and sure >= SURE
    if won:
        trial.replace(path)
    entry = {"ts": int(time.time()), "coins": len(learn_on), "crashes": many, "tested_on": test, "old": round(before, 4), "new": round(after, 4), "sure": round(sure, 2), "used": won,
             "until": max(c["start"] for c in coins), "took_s": round(time.time() - began)}
    part = folder / (HISTORY + ".part")
    part.write_text(json.dumps([*history(folder), entry][-500:]), encoding="utf-8")
    part.replace(folder / HISTORY)
    say(f"On the newest {test} crashes: old {before:.3f}, new {after:.3f}. " + ("The new model takes over." if won else "The old model stays."))
    return entry


def main() -> int:
    from radar.watch import HOME

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2)
    workers = parser.parse_args().workers
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)  # never slow down the bot
    grow(HOME, workers=workers)
    print(f"Moments it is judged at: {', '.join(m[0] for m in MOMENTS)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
