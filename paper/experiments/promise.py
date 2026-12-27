"""Does the alarm keep its promise over whole lives, and how many crashes does it still catch?

Every newer coin with at least 15 trades, the radar looking after every trade (every third one after the 96th). Normal coins are split at random: one half
sets the level, the other half counts the false alarms, 2,000 times. Then the harder test, a real change of time, in every direction the recordings allow.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from paper.experiments.common import PAPER, SLOT_S, coins, keep
from radar.guarantee import alarm_level, promise_kept, rings
from radar.predict import Radar
from radar.train import Coin

PROMISES = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2)
EVENING = 1_798_150_000  # the evening recording starts after this


def lives(part: list[Coin]) -> list[tuple[np.ndarray, np.ndarray]]:
    radar = Radar.load(PAPER)
    return [radar.life(c["raw"]) for c in part]


def records(c: Coin, at: np.ndarray, chance: np.ndarray) -> list[tuple[float, float]]:
    higher = np.flatnonzero(chance > np.maximum.accumulate(np.r_[-1.0, chance[:-1]]))
    return [(round(float(c["raw"][at[k] - 1, 6]) * SLOT_S, 1), round(float(chance[k]), 5)) for k in higher]


def main() -> None:
    _, new = coins()
    new = [c for c in new if len(c["ids"]) >= 15]
    workers = 5
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(lives, [new[i::workers] for i in range(workers)]))
    life: list[Any] = [None] * len(new)
    for i, part in enumerate(parts):
        life[i::workers] = part
    crash, start = np.array([c["crash"] for c in new]), np.array([c["start"] for c in new])
    top = np.array([chance.max() for _, chance in life])
    keep("lives", {"what": "every newer coin with 15 trades or more, for steady.py: when its chance was higher than ever before, in seconds since the launch", "crash": crash.tolist(),
                   "start": start.tolist(), "seconds": [round(float(c["raw"][-1, 6]) * SLOT_S, 1) for c in new], "records": [records(c, *found) for c, found in zip(new, life, strict=True)]})
    rows = []
    for promise in PROMISES:
        kept, worst = promise_kept(top[~crash], promise)
        level = alarm_level(top[~crash], promise)
        early = []
        for c, (at, chance), bad in zip(new, life, crash, strict=True):
            if bad and (chance > level).any():
                first = int(at[np.argmax(chance > level)])
                early.append(float((c["raw"][-1, 6] - c["raw"][first - 1, 6]) * SLOT_S))
        rng, caught = np.random.default_rng(1), []
        for _ in range(500):
            half = rng.permutation(np.flatnonzero(~crash))[:(~crash).sum() // 2]
            caught.append(rings(top[crash], alarm_level(top[half], promise)).mean())
        rows.append({"promise": promise, "kept": kept, "kept_95": worst, "caught": float(np.mean(caught)), "level": level, "seconds_before": [float(x) for x in np.percentile(early, [10, 50, 90])] if early else None})
        print(rows[-1])
    # random halves are alike by construction, so the numbers above only check the arithmetic. A change of time is the real test
    morning = start < EVENING
    middle = np.median(start[morning & ~crash])
    parts = {"morning": morning, "evening": ~morning, "first half of the morning": morning & (start < middle), "second half of the morning": morning & (start >= middle)}
    shift = []
    for a, b in (("morning", "evening"), ("evening", "morning"), ("first half of the morning", "second half of the morning"), ("second half of the morning", "first half of the morning")):
        for promise in PROMISES:
            level = alarm_level(top[parts[a] & ~crash], promise)
            tested = parts[b] & crash
            shift.append({"from": a, "to": b, "promise": promise, "false_alarms": float(rings(top[parts[b] & ~crash], level).mean()), "caught": float(rings(top[tested], level).mean()) if tested.sum() >= 5 else None, "level": level})
        print(f"level from the {a}, used in the {b}: " + ", ".join(f"{s['promise']:.0%} promised, {s['false_alarms']:.1%} kept" for s in shift[-len(PROMISES):] if s["promise"] in (0.05, 0.1)) + f"; crashes caught at 5%: {next(s['caught'] for s in shift[-len(PROMISES):] if s['promise'] == 0.05)}")
    alarm, own_level = Radar.load(PAPER).alarm, alarm_level(top[morning & ~crash], 0.05)
    by_part = {"false_morning": float(rings(top[morning & ~crash], alarm).mean()), "false_evening": float(rings(top[~morning & ~crash], alarm).mean()),
               "caught_level_of_morning": float(rings(top[crash], own_level).mean())}
    print(f"the radar's alarm: {by_part['false_morning']:.1%} false in the morning, {by_part['false_evening']:.1%} in the evening; a level from the morning alone catches {by_part['caught_level_of_morning']:.0%}")
    keep("promise", {"normal": int((~crash).sum()), "crashes": int(crash.sum()), "rows": rows, "shift": shift, "parts": {k: [int((v & ~crash).sum()), int((v & crash).sum())] for k, v in parts.items()},
                     "alarm": {"level": alarm, "caught": float(rings(top[crash], alarm).mean()), "false": float(rings(top[~crash], alarm).mean()), **by_part}})


if __name__ == "__main__":
    sys.exit(main())
