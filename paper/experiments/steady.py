"""An alarm that keeps its promise while the market changes (radar/guarantee.py, Steady). Section 8 of the paper. Needs lives.json from promise.py.

First its settings, on made-up markets only: 24 runs of 3,600 coins whose highest chances jump or drift to other values every few hundred coins, with 100
coins alive at once like on the recordings, and crashes that come in waves and are half easy and half hard to see. All settings count that keep the false
alarms under 6% in every one of the markets and catch at most one point less than the best. Steps from 0.001 to 0.005 are among them, and the middle one is
used. Then the real recordings, in the order of time, coins overlapping and alarms ringing as they really did.

The recordings are no clean test any more. The first version counted the coins above the level, booked an alarm only when its coin had ended, took larger
steps and was chosen on markets without crashes. On the recordings it warned too rarely, and that is how I found out what was missing in the made-up markets.
It is in the results too, as "first version".
"""

from __future__ import annotations

import heapq
import json
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from paper.experiments.common import RESULTS, keep
from paper.experiments.promise import EVENING
from radar.guarantee import PROMISE, Steady, alarm_level

WINDOWS, STEPS = (100, 150, 250), (0.001, 0.002, 0.005, 0.01)
MARKETS, COINS, FIRST, ALIVE = 24, 4000, 400, 100
QUIET_S = 300.0  # the bot lets go of a coin that nobody has traded for this long


class Counting(Steady):
    """The level that exactly the share of the last coins lie above."""

    @property
    def level(self) -> float:
        return math.inf if self.share <= 0 else alarm_level(np.array(self.recent), min(0.5, self.share))


class Late:
    """Books an alarm only when the coin has ended."""

    def rings(self) -> None: ...
    def crashed(self) -> None: ...
    def ended(self, highest: float, rang: bool) -> None:
        self.recent.append(highest)  # type: ignore[attr-defined]
        self.share += self.STEP * (PROMISE - rang)  # type: ignore[attr-defined]


class LateCounting(Late, Counting):
    pass


class LateExtreme(Late, Steady):
    pass


WAYS: dict[str, type[Steady]] = {"extreme values": Steady, "counting": Counting, "extreme values, booked late": LateExtreme, "counting, booked late": LateCounting}


def market(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The highest chance of one normal coin after the other in a market that changes, and of crashes at the same moments."""
    rng = np.random.default_rng(seed)
    center, width, t = np.zeros(COINS), np.zeros(COINS), 0
    now = rng.normal(-3.5, 1), rng.uniform(1.0, 2.2)
    while t < COINS:
        long, then = int(rng.integers(120, 900)), (rng.normal(-3.5, 1), rng.uniform(1.0, 2.2))
        way = np.ones(long) if rng.random() < 0.5 else np.linspace(0, 1, long)  # a jump or a drift
        stop = min(COINS, t + long)
        center[t:stop], width[t:stop] = ((a + (b - a) * way)[:stop - t] for a, b in zip(now, then, strict=True))
        now, t = then, stop
    normal = center + width * rng.standard_normal(COINS)
    crashes = np.where(rng.random(COINS) < 0.5, rng.normal(1.6, 0.9, COINS), rng.normal(-0.6, 1.0, COINS))
    return 1 / (1 + np.exp(-normal)), 1 / (1 + np.exp(-crashes))


def play(birth: np.ndarray, end: np.ndarray, crash: np.ndarray, records: list[list[tuple[float, float]]], alarm: Steady | float) -> np.ndarray:
    """Lets the coins live side by side. ``records``: when each one's chance was higher than ever before. Returns which ones rang."""
    steady, rang = isinstance(alarm, Steady), np.zeros(len(birth), bool)
    todo = [(t, 0, i) for i, t in enumerate(birth.tolist())]
    heapq.heapify(todo)
    while todo:
        t, what, i = heapq.heappop(todo)
        if what == 0:
            level = alarm.level if steady else alarm  # and it keeps that one
            heapq.heappush(todo, (end[i], 2, i))
            first = next((after for after, chance in records[i] if chance > level), None)
            if first is not None:
                rang[i] = True
                heapq.heappush(todo, (t + first, 1, i))
        elif steady and what == 1:
            alarm.rings()
        elif steady and crash[i] and rang[i]:
            alarm.crashed()
        elif steady and not crash[i]:
            alarm.ended(records[i][-1][1], bool(rang[i]))
    return rang


def waves(rng: np.random.Generator, n: int) -> np.ndarray:
    """Which coins crash: none for a while, then up to every fifth."""
    chance, t = np.zeros(n), 0
    while t < n:
        long = int(rng.integers(150, 700))
        chance[t:t + long] = rng.choice([0, 1 / 60, 1 / 15, 1 / 8, 1 / 5])
        t += long
    return rng.random(n) < chance


def made_up(job: tuple[str, int, float]) -> dict[str, Any]:
    """One way to set the alarm, on all markets."""
    how, window, step = job
    rate, worst, caught = [], [], []
    for seed in range(MARKETS):
        top, bad = market(seed)
        rng, n = np.random.default_rng(seed + 7000), COINS - FIRST
        crash, birth = waves(rng, n), np.arange(n, dtype=float)
        life = ALIVE * rng.uniform(0.6, 1.4, n) * np.where(crash, 0.15, 1.0)
        highest = np.where(crash, bad[FIRST:], top[FIRST:])
        records = [[(float(a), float(h))] for a, h in zip(life * rng.uniform(0.02, 0.6, n) * np.where(crash, 1.0, 0.25), highest, strict=True)]
        alarm = alarm_level(top[:FIRST], PROMISE) if how == "fixed" else type("Tried", (WAYS[how],), {"WINDOW": window, "STEP": step})(0.5, top[:FIRST].tolist())
        rang = play(birth, birth + life, crash, records, alarm)
        false = rang[~crash]
        rate.append(false.mean())
        caught += rang[crash].tolist()
        worst.append(np.convolve(false, np.ones(300) / 300, "valid").max())
    return {"how": how, "window": window, "step": step, "false": float(np.mean(rate)), "worst_market": float(np.max(rate)), "worst_300": float(np.mean(worst)), "caught": float(np.mean(caught))}


def recorded() -> dict[str, Any]:
    lives = json.loads((RESULTS / "lives.json").read_text(encoding="utf-8"))
    order = np.argsort(lives["start"], kind="stable")
    crash, birth, seconds = (np.array(lives[k])[order] for k in ("crash", "start", "seconds"))
    records = [lives["records"][i] for i in order]
    top = np.array([r[-1][1] for r in records])
    end, morning = birth + seconds + np.where(crash, 0.0, QUIET_S), birth < EVENING
    alive = max(int(((birth <= t) & (end >= t)).sum()) for t in birth)
    middle = np.median(birth[morning & ~crash])
    first, second = morning & (birth < middle), morning & (birth >= middle)
    rows: list[dict[str, Any]] = []
    for name, a, b in (("evening to morning", ~morning, morning), ("morning to evening", morning, ~morning), ("first to second half of the morning", first, second),
                       ("second to first half of the morning", second, first), ("first half of the morning to everything after it", first, ~first)):
        known = top[a & ~crash]
        level, normal, bad = alarm_level(known, PROMISE), ~crash[b], crash[b]
        for how, alarm in (("fixed", level), ("steady", Steady(level, known.tolist())), ("first version", type("Early", (LateCounting,), {"STEP": 0.005})(level, known.tolist()))):
            rang = play(birth[b], end[b], bad, [records[i] for i in np.flatnonzero(b)], alarm)
            best = np.sort(top[b][normal])[::-1][int(rang[normal].sum())]  # the fixed level with as many false alarms, which nobody can know before
            rows.append({"change": name, "alarm": how, "normal": int(normal.sum()), "crashes": int(bad.sum()), "false": float(rang[normal].mean()),
                         **({"caught": float(rang[bad].mean()), "best": float((top[b][bad] > best).mean())} if bad.sum() >= 5 else {"caught": None, "best": None})})
            print(f"{name:50} {how:14} {rows[-1]['false']:6.1%} false alarms" + (f", catches {rows[-1]['caught']:.0%}, the best fixed level with as many {rows[-1]['best']:.0%}" if bad.sum() >= 5 else ""))
    print("most coins alive at once:", alive)
    return {"rows": rows, "alive": alive, "normal_per_hour": round(float((~crash & morning).sum() / (np.ptp(birth[morning]) / 3600)))}


def main() -> None:
    jobs = [("fixed", 0, 0.0), *((h, w, s) for h in ("extreme values", "counting") for w in WINDOWS for s in STEPS), ("extreme values, booked late", 150, 0.002), ("counting, booked late", 150, 0.005)]
    with ProcessPoolExecutor(5) as pool:
        tried = list(pool.map(made_up, jobs))
    for t in tried:
        print(f"{t['how']:28} window {t['window']:3}, step {t['step']:.3f}: {t['false']:.1%} false alarms, worst market {t['worst_market']:.1%}, worst 300 in a row {t['worst_300']:.1%}, catches {t['caught']:.1%}")
    allowed = [t for t in tried if t["worst_market"] < 0.06]
    good = [t for t in allowed if t["caught"] >= max(t["caught"] for t in allowed) - 0.01]
    print("nearly the same:", [(t["how"], t["window"], t["step"]) for t in good])
    chosen = next(t for t in good if (t["how"], t["window"], t["step"]) == ("extreme values", Steady.WINDOW, Steady.STEP))
    keep("steady", {"promise": PROMISE, "window": Steady.WINDOW, "step": Steady.STEP, "markets": MARKETS, "made_up": tried, "chosen": chosen, **recorded()})


if __name__ == "__main__":
    main()
