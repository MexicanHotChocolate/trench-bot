"""pilot/best_case.py: the same prices as in every other test, it can't sell what it doesn't have yet, and the docs say what came out. Called by tests/offline_checks.py."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from pilot import best_case
from pilot.look import HOLD_S, LATE, results
from pilot.train import load
from playground.engine import SLOT_S

ROOT = Path(__file__).resolve().parent.parent


def check_best_case(check: Callable[[str, bool], None]) -> None:
    coins = load()[:60]
    same = [np.abs(best_case.net(best_case.after(best_case.path_of(c["raw"]), c["at"], LATE), best_case.after(best_case.path_of(c["raw"]), c["at"], LATE + round(HOLD_S / SLOT_S))) - results(c["raw"], c["at"])).max() for c in coins]
    check("best case: with the usual orders and fees it's exactly the usual result", max(same) < 1e-9)

    age, price = np.arange(0, 400, 4.0), 40 + np.arange(100.0)  # a trade every 4 blocks, and each one is 1 SOL higher
    coin = {"path": (age, price), "at": np.arange(10, 90)}
    never, always = np.full(80, 9.0), np.full(80, -9.0)
    bought, held = best_case.ride(coin, 0, always, 5, None, 30.0)
    check("best case: without the second AI it holds for the whole time", (bought, held) == (51.0, 40 + (40 + 5 + round(30 / SLOT_S)) // 4) and best_case.ride(coin, 0, never, 5, 0.0, 30.0) == (bought, held))
    quick = best_case.ride(coin, 0, always, 5, 0.0, 30.0)
    check("best case: it can't sell before its purchase is in, and the sale needs time too", quick == (51.0, 40 + (48 + 5) // 4))
    later = np.where(np.arange(80) < 12, 9.0, -9.0)
    other = later.copy()
    other[13:] = 50.0
    check("best case: it sells at the first bad look, whatever comes after it", best_case.ride(coin, 0, later, 5, 0.0, 60.0) == best_case.ride(coin, 0, other, 5, 0.0, 60.0) == (51.0, 40 + (88 + 5) // 4))
    a, b = np.array([45.0]), np.array([47.0])
    costs = [float(best_case.net(a, b, *c)[0]) for c in best_case.COSTS.values()]
    check("best case: without fees only our own effect on the price is left", costs[0] < costs[1] < costs[2] and abs(float(best_case.net(a, a, 0.0, 0.0)[0])) < 1e-9)

    page, out = (ROOT / "docs" / "pilot.md").read_text(encoding="utf-8"), json.loads(best_case.OUT.read_text(encoding="utf-8"))
    rows = [f"| {'0.2 s' if orders == '1 block' else '1.1 s'} | {say} | " + " | ".join(f"{r[way][cost]['average']:+.1f}% (±{r[way][cost]['range']})" for cost in best_case.COSTS) + " |"
            for orders in best_case.ORDERS for r in [out["orders"][orders]["best 10%"]] for way, say in (("after 30 s", "after 30 s"), ("the AI sells below 0%", "when the AI says so"))]
    check("best case: the docs say what came out", all(row in page for row in rows))
