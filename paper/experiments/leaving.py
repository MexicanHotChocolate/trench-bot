"""What was the alarm worth to somebody who already held the coin? In after 15 trades, 0.0125 fees each way, at most two minutes.

Leaving at the alarm means at the price one second after it rang. The price follows from how much SOL is in the curve.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from paper.experiments.common import PAPER, SLOT_S, coins, keep, spread
from radar.predict import Radar
from radar.train import HERE, Coin

IN_AT, LATE_S, LONGEST_S = 15, 1.0, 120.0


def price(progress: np.ndarray) -> np.ndarray:
    return (30 + 0.85 * progress) ** 2


def follow(part: list[Coin]) -> list[dict[str, Any]]:
    radar, out = Radar.load(PAPER), []
    with np.load(HERE / "coins.npz") as f:
        z = {k: f[k] for k in ("trades", "progress", "gap", "before")}
    stops = np.cumsum(z["trades"])
    for c in part:
        i = c["row"]
        a, cut = stops[i] - z["trades"][i], int(z["before"][i])
        worth, t = price(z["progress"][a:stops[i]] / 100), np.cumsum(z["gap"][a:stops[i]].astype(float)) * SLOT_S
        t -= t[IN_AT - 1]
        end = cut
        while c["crash"] and end + 1 < z["trades"][i] and z["gap"][a + end + 1] == 0:
            end += 1  # the last trade in the block of the crash
        last = end if c["crash"] else cut - 1
        stay = min(last, int(np.searchsorted(t, LONGEST_S, "right")) - 1)
        at, chance = radar.life(c["raw"])
        ring = np.flatnonzero((chance > radar.alarm) & (at >= IN_AT))
        leave = stay
        if len(ring):
            leave = min(stay, max(int(at[ring[0]]) - 1, int(np.searchsorted(t, t[at[ring[0]] - 1] + LATE_S, "right")) - 1))
        gain = lambda n, w=worth: float(100 * (w[n] / w[IN_AT - 1] * 0.9875**2 - 1))  # noqa: E731
        out.append({"crash": c["crash"], "rang": bool(len(ring)), "leave": gain(leave), "stay": gain(stay), "before_s": float(t[last] - t[at[ring[0]] - 1]) if len(ring) else None})
    return out


def main() -> None:
    _, new = coins()
    new = [c for c in new if len(c["ids"]) > IN_AT]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(follow, [new[i::4] for i in range(4)]) for r in part]
    result = {}
    for name, group in {"crashes with an alarm": [r for r in rows if r["crash"] and r["rang"]], "all crashes": [r for r in rows if r["crash"]], "all other coins": [r for r in rows if not r["crash"]], "all coins": rows}.items():
        result[name] = {"coins": len(group), "alarms": sum(r["rang"] for r in group), **{k: {"mean": float(np.mean([r[k] for r in group])), "spread": spread([r[k] for r in group])} for k in ("leave", "stay")}}
        if name == "crashes with an alarm":
            result[name]["seconds"] = [float(v) for v in np.percentile([r["before_s"] for r in group], [10, 50, 90])]
        print(name, result[name])
    keep("leaving", result)


if __name__ == "__main__":
    main()
