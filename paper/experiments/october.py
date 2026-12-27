"""Does the crash radar work on another day?  python -m paper.experiments.october FOLDER

FOLDER is a day from python -m tools.past_day. The first radar learned from December 23, 2026, and this is October 15. Nobody wrote down which app the
October trades came from, so the test also runs on my own newer recordings without that number. Otherwise nobody could tell if a lower score comes from the
day or from the missing number.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from paper.experiments.common import PAPER, keep
from radar.collect import read
from radar.events import raw_trades
from radar.predict import Radar
from radar.train import HERE, NO_APP, SPLIT, ranking

AFTER = (8, 15, 30, 60)
OTHERS = 4000  # normal coins are enough at so many


def scored(d: dict[str, np.ndarray], which: np.ndarray, app: bool) -> dict[str, dict[str, float]]:
    radar, ends, out = Radar.load(PAPER), np.cumsum(d["trades"]), {}
    for n in AFTER:
        rng, coins = np.random.default_rng(0), which[d["before"][which] >= n]
        crash = d["crash"][coins].astype(bool)
        other = coins[~crash]
        coins = np.r_[coins[crash], rng.permutation(other)[:OTHERS]]
        chance, launch = [], []
        for i in coins:
            own = slice(int(ends[i] - d["trades"][i]), int(ends[i] - d["trades"][i]) + n)
            apps = d["app"][own] if app else np.zeros(n)
            raw = raw_trades(d["wallet"][own], d["sol"][own], d["gap"][own], d["part"][own] / 1000, d["progress"][own] / 100, np.where(apps == NO_APP, 0, apps))
            chance.append(radar.chance(raw))
            launch.append(raw[0, 1])
        y, p = d["crash"][coins].astype(bool), np.array(chance)
        a, b = np.flatnonzero(y), np.flatnonzero(~y)
        drawn = [ranking(np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)], np.r_[p[rng.choice(a, len(a))], p[rng.choice(b, len(b))]]) for _ in range(200)]
        out[str(n)] = {"crashes": len(a), "others": len(b), "score": round(ranking(y, p), 3), "low": round(float(np.quantile(drawn, 0.025)), 3), "high": round(float(np.quantile(drawn, 0.975)), 3), "launch_buy_alone": round(ranking(y, np.array(launch)), 3)}
        print(f"  after {n:2} trades: {out[str(n)]}", flush=True)
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    with np.load(HERE / "coins.npz") as z:
        mine = {k: z[k] for k in z.files}
    newer = np.flatnonzero(mine["from_birth"] & (mine["start"] >= SPLIT))
    out = {}
    print("my newer recordings:")
    out["december"] = scored(mine, newer, True)
    print("the same without the app:")
    out["december_no_app"] = scored(mine, newer, False)
    print("October 15:")
    day = read(sorted((Path(sys.argv[1]) / "coins").glob("coins_*.npz")))
    out["october"] = {**scored(day, np.arange(len(day["trades"])), False), "coins": len(day["trades"]), "all_crashes": int(day["crash"].sum())}
    keep("october", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
