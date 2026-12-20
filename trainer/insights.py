"""What the replay has learned, in plain numbers for the Training screen (refreshed by training sessions).

* By entry level: if a bot bought every recorded coin the first time it crossed a curve level and held for graduation
  (the neutral exits of the dump-risk model), how often did the coin graduate, what was the average result, and how
  often did a coordinated dump take 50% or more.
* By hour (UTC; the app shows local time): the same neutral trade at 62% of the curve, grouped by the hour it was made.
  Thin per hour on a few days of data, so the app shows the count with every number.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from trainer.dump_model import NEUTRAL_EXITS
from trainer.replay import Corpus, simulate_position

LEVELS = (60, 65, 70, 75, 80, 85, 88, 90, 92, 94, 96)


def _first_crossing(c: Corpus, coin: int, level: float) -> int | None:
    lo, hi = int(c.offsets[coin]), int(c.offsets[coin + 1])
    idx = np.flatnonzero(c.m[lo:hi, 1] >= level)
    if not len(idx) or c.m[lo + int(idx[0]), 1] > level + 3:
        return None  # the coin jumped past this level: no clean entry there
    return lo + int(idx[0])


def compute(c: Corpus, spend: float = 0.09e9) -> dict[str, Any]:
    levels = []
    for level in LEVELS:
        rois, grads = [], []
        for coin in range(c.coins):
            i = _first_crossing(c, coin, level)
            if i is None:
                continue
            sim = simulate_position(c, coin, i, NEUTRAL_EXITS, spend)
            if sim is None:
                continue
            rois.append(100.0 * sim.net / sim.cost)
            grads.append(sim.exit_reason == "migrated")
        if rois:
            r = np.array(rois)
            levels.append({"level": level, "coins": len(r), "graduated_pct": round(100 * float(np.mean(grads)), 1),
                           "mean_pct": round(float(r.mean()), 1), "median_pct": round(float(np.median(r)), 1),
                           "dump_pct": round(100 * float(np.mean(r <= -50)), 1),
                           "mean_without_dumps_pct": round(float(r[r > -50].mean()), 1) if (r > -50).any() else None})
    hours: dict[int, list[tuple[float, bool]]] = {}
    for coin in range(c.coins):
        i = _first_crossing(c, coin, 62)
        if i is None:
            continue
        sim = simulate_position(c, coin, i, NEUTRAL_EXITS, spend)
        if sim is None:
            continue
        hours.setdefault(time.gmtime(c.m[i, 0]).tm_hour, []).append((100.0 * sim.net / sim.cost, sim.exit_reason == "migrated"))
    by_hour = [{"utc_hour": h, "coins": len(v), "graduated_pct": round(100 * float(np.mean([g for _, g in v])), 1),
                "mean_pct": round(float(np.mean([r for r, _ in v])), 1)} for h, v in sorted(hours.items())]
    firsts = [t.first_ts for t in c.tapes]
    return {"ts": time.time(), "coins": c.coins, "days": round((max(firsts) - min(firsts)) / 86_400, 1) if firsts else 0.0,
            "by_level": levels, "by_hour": by_hour,
            "policy": "bought at the first crossing of each level, held for graduation (3% panic sell, 40% stop, 12-point curve stop, 30 min max)"}
