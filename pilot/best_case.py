"""What if everything went perfectly?  python -m pilot.best_case FOLDER  (about 6 minutes)

The pilot loses money on a day it hasn't seen. Is that because of the fees, because its orders are slow, or because it always sells after 30 seconds? This
takes all three away, one after the other: orders that are in after a single block, a second AI that decides when to sell, and no fees at all. If it still
doesn't win, then what it sees isn't enough, and neither a faster computer nor cheaper trades would save it.

FOLDER is a day that python -m tools.past_day has turned into coins. Both AIs always learn from everything before, in four parts of the day.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pilot.look import HOLD_S, SENSES
from pilot.model import twice
from pilot.past import LOOKS_AT, OCTOBER, START
from pilot.train import TEACH_S, Coin, _learn, growth, prepare, unpack
from playground.engine import (
    BET,
    FEE,
    NETWORK,
    PER_PERCENT,
    SLOT_S,
    START_SOL,
    K,
)
from radar.collect import read

OUT = Path(__file__).parent / "best_case.json"
ORDERS = {"1 block": 1, "5 blocks": 5}  # 0.2 and 1.1 seconds
COSTS = {"all fees": (FEE, NETWORK), "the network almost for free": (FEE, 0.0001), "no fees at all": (0.0, 0.0)}
WAYS: dict[str, tuple[float | None, float]] = {"after 30 s": (None, HOLD_S), "the AI sells below -2%": (-2.0, 60.0), "the AI sells below -1%": (-1.0, 60.0), "the AI sells below 0%": (0.0, 180.0)}  # (what the next seconds must promise, longest hold)
SHARES = (0.01, 0.03, 0.1)  # it buys once in this share of the coins, the ones it promises most for
AHEAD_S = (5, 10, 20)  # the second AI learns how the price goes on
PARTS, SEEDS = 4, 2


def path_of(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(age in blocks, SOL in the curve) after every trade."""
    return raw[:, 6].astype(float), START_SOL + PER_PERCENT * raw[:, 5].astype(float)


def after(path: tuple[np.ndarray, np.ndarray], at: np.ndarray, blocks: float) -> np.ndarray:
    """The curve so many blocks after each of these trades."""
    age, x = path
    return x[np.clip(np.searchsorted(age, age[at] + blocks, "right") - 1, at, len(x) - 1)]


def net(bought: Any, sold: Any, fee: float = FEE, network: float = NETWORK) -> Any:
    """The result in % of buying at one state of the curve and selling at another, with our own effect on the price."""
    tokens, end = K / bought - K / (bought + BET / (1 + fee)), sold + BET / (1 + fee)
    return 100 * (((end - K / (K / end + tokens)) * (1 - fee) - network) / (BET + network) - 1)


def ride(coin: Coin, k: int, go: np.ndarray, late: int, floor: float | None, longest: float) -> tuple[float, float]:
    """Buys at its ``k``-th look. Sells when the next seconds promise less than ``floor`` %, at the latest after ``longest`` seconds. Orders need ``late`` blocks,
    and it can't sell what it doesn't have yet. Returns the curve at both trades."""
    path, at = coin["path"], coin["at"]
    here = at[k:k + 1]
    now, wait = path[0][here[0]], late + round(longest / SLOT_S)
    if floor is not None:
        for j in range(k + 1, len(at)):
            passed = path[0][at[j]] - now
            if passed + late >= wait:
                break
            if passed > late and go[j] < floor:
                wait = passed + late
                break
    return float(after(path, here, late)[0]), float(after(path, here, wait)[0])


def _always_from_the_past(day: list[Coin], start: int) -> list[np.ndarray]:
    columns, edges, said = SENSES[LOOKS_AT], np.linspace(start, len(day), PARTS + 1).astype(int), []
    for a, b in zip(edges, edges[1:], strict=False):
        trees = _learn(day[:a], columns, seeds=SEEDS)
        said += [trees(c["x"][:, columns]) for c in day[a:b]]
    return said


def run(day: list[Coin], late: int, start: int = START) -> dict[str, Any]:
    def moves(c: Coin, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        return after(c["path"], c["at"], late), after(c["path"], c["at"], late + round(seconds / SLOT_S))

    for c in day:
        c["target"] = np.mean([growth(net(*moves(c, s))) for s in TEACH_S], 0)
    promised = [twice(s) for s in _always_from_the_past(day, start)]
    for c in day:
        c["target"] = np.clip(np.mean([200 * np.log(b / a) for a, b in (moves(c, s) for s in AHEAD_S)], 0), -60, 60)
    goes_on = _always_from_the_past(day, start)
    best, out = np.array([s.max() for s in promised]), {}
    for share in SHARES:
        level = np.quantile(best, 1 - share)
        bought = [(c, int(good[0]), go) for c, s, go in zip(day[start:], promised, goes_on, strict=True) if len(good := np.flatnonzero(s >= level))]
        out[f"best {share:.0%}"] = {"trades": len(bought), **{way: score([ride(c, k, go, late, *how) for c, k, go in bought]) for way, how in WAYS.items()}}
    return out


def score(rides: Sequence[tuple[float, float]]) -> dict[str, Any]:
    bought, sold = np.array(rides).T
    results = {name: net(bought, sold, *cost) for name, cost in COSTS.items()}
    return {name: {"average": round(float(r.mean()), 1), "range": round(1.96 * float(r.std()) / len(r) ** 0.5, 1), "won": round(float((r > 0).mean()), 2)} for name, r in results.items()}


def tell(orders: str, out: dict[str, Any]) -> str:
    lines = [f"\nOrders need {orders}. Average per purchase:"]
    for share, r in out.items():
        lines += [f"  {share}, {r['trades']} purchases, {way:24}" + "   ".join(f"{cost}: {r[way][cost]['average']:+5.1f}% (±{r[way][cost]['range']})" for cost in COSTS) for way in WAYS]
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    began, folder = time.time(), Path(sys.argv[1])
    day = unpack(read(sorted((folder / "coins").glob("coins_*.npz"))))
    for c in day:
        c["path"] = path_of(c["raw"])
    prepare(day, None)
    out: dict[str, Any] = {"day": time.strftime("%Y-%m-%d", time.gmtime(day[len(day) // 2]["start"])), "coins": len(day) - START, "orders": {}}
    for name, late in ORDERS.items():
        out["orders"][name] = run(day, late)
        print(tell(name, out["orders"][name]), flush=True)
    file = OUT if out["day"] == OCTOBER else folder / "best_case.json"
    file.write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")
    print(f"\nsaved {file} after {time.time() - began:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
