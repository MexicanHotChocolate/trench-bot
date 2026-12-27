"""What if it goes worse than in the test, and who paid for the profit?  python -m pilot.stress

The test in pilot/train.py gets every order in after a second, at the price of that moment. Real orders come later, get a worse price, and fail exactly when a
coin shoots up. This makes the same purchases again under worse conditions.

Then the meaner question. A few people launch coin after coin. They take a new wallet every time, but they put in the exact same amount of SOL, so one can
still tell their coins belong together. If the whole profit comes from one of them, it ends on the day that person stops.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pilot.account import PURCHASES
from pilot.look import HOLD_S, LATE
from pilot.train import family, load
from playground.engine import BET, FEE, NETWORK, PER_PERCENT, SLOT_S, START_SOL, K, _buy

ROW = 50  # trades in a row that should end in profit
DRAWS = 4000
USUAL = 0.0001  # SOL for one order. On October 15, 2026 half of all purchases that went through paid 0.00009 or less, with the tip. The tests assume five times as much
FULL = 99.5  # % of the curve: from here on nobody can sell there anymore
HARDER: dict[str, dict[str, float]] = {
    "as in the test (orders need 1 s)": {}, "orders need 2 s": {"late": 9}, "orders need 3 s": {"late": 14}, "orders need 5 s": {"late": 23}, "every price 2% worse": {"worse": 2}, "every price 5% worse": {"worse": 5},
    "a buy fails if the price ran 5%": {"most": 5}, "2 s, 2% worse, fails after 15%": {"late": 9, "worse": 2, "most": 15}, "nothing back from a full curve": {"full": 0}, "easier: the usual network fee": {"network": USUAL}}


def again(raw: np.ndarray, at: int, late: int = LATE, worse: float = 0.0, most: float | None = None, full: float | None = None, network: float = NETWORK) -> float | None:
    """The result in % of buying after this trade and selling 30 seconds later. ``late``: blocks until an order is in. ``worse``: % lost on both prices.
    ``most``: the buy fails if the price ran more % than this until then. ``full``: the share that comes back if the curve is full by the time it wants to sell. ``network``: SOL for every order."""
    age, x, last = raw[:, 6], START_SOL + PER_PERCENT * raw[:, 5], len(raw) - 1
    into, out = (int(np.clip(np.searchsorted(age, age[at] + late + wait, "right") - 1, at, last)) for wait in (0, round(HOLD_S / SLOT_S)))
    if most is not None and (x[into] / x[at]) ** 2 > 1 + most / 100:
        return None
    tokens, after = _buy(x[into]) * (1 - worse / 100), x[out] + BET / (1 + FEE)
    back = (after - K / (K / after + tokens)) * (1 - worse / 100)
    if full is not None and raw[out, 5] >= FULL:
        back *= full
    return float(100 * ((back * (1 - FEE) - network) / (BET + network) - 1))


def cheaper(results: Sequence[float], network: float = USUAL) -> np.ndarray:
    """The same results with another network fee."""
    back = (np.asarray(results, float) / 100 + 1) * (BET + NETWORK) + NETWORK
    return 100 * ((back - network) / (BET + network) - 1)


def ends_up(results: Sequence[float], groups: Sequence[Any] | None = None, row: int = ROW, draws: int = DRAWS) -> float:
    """How often ``row`` trades in a row end in profit. The recorded purchases were only one draw of luck themselves, so they get drawn again first: one by one,
    or whole ``groups``, if it's luck who shows up and not only which coin."""
    r, rng, up = np.asarray(results, float), np.random.default_rng(0), 0
    _, group = np.unique(np.arange(len(r)) if groups is None else np.asarray(groups), return_inverse=True)
    many = int(group.max()) + 1
    for _ in range(draws):
        chance = np.bincount(rng.integers(0, many, many), minlength=many)[group].astype(float)
        up += r[rng.choice(len(r), row, p=chance / chance.sum())].mean() > 0
    return up / draws


def replay(purchases: Sequence[Sequence[int]], raws: Mapping[int, np.ndarray], conditions: Mapping[str, float]) -> list[float]:
    """``purchases``: (which coin, after which of its trades)."""
    made = (again(raws[coin], at, **conditions) for coin, at in purchases)  # type: ignore[arg-type]
    return [m for m in made if m is not None]


def best_payer(results: Sequence[float], people: Sequence[float]) -> tuple[float, np.ndarray]:
    """(the launch amount that brought the most, which purchases were in its coins)"""
    r, f = np.asarray(results, float), np.asarray(people, float)
    top = max(set(f.tolist()), key=lambda one: r[f == one].sum())
    return top, f == top


def tell(purchases: Sequence[Sequence[int]], raws: Mapping[int, np.ndarray]) -> str:
    lines = [f"{'':36}{'average':>9}{'won':>6}   {ROW} in a row end in profit"]
    for name, conditions in HARDER.items():
        r = np.array(replay(purchases, raws, conditions))
        lines.append(f"{name:36}{r.mean():+8.1f}%{np.mean(r > 0):6.0%}   {ends_up(r):.0%}")
    r, people = np.array(replay(purchases, raws, {})), [family(raws[coin][0, 1]) for coin, _ in purchases]
    top, own = best_payer(r, people)
    lines += ["", f"Who paid for it? The {len(r)} coins have {len(set(people))} different launch amounts. The best one is {top:g} SOL: {own.sum()} purchases, {r[own].mean():+.1f}% on average.",
              f"Without that one: {(~own).sum()} purchases, {r[~own].mean():+.1f}%, and {ROW} in a row end in profit in {ends_up(r[~own]):.0%}.",
              f"If it's also luck who shows up, {ROW} in a row end in profit in {ends_up(r, people):.0%}."]
    return "\n".join(lines)


def main() -> int:
    where = json.loads(PURCHASES.read_text(encoding="utf-8"))["Always learned from the past and traded what came next, like the bot"]["bought"]
    raws = {c["row"]: c["raw"] for c in load()}
    for least in ("0", "1"):
        print(f"\n{len(where[least])} purchases that promised at least {least}\n\n{tell(where[least], raws)}")
    print("\nAll of this is the past, with fake money. If nobody who launches coins like that is around tomorrow, there is nothing to win.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
