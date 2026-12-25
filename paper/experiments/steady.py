"""An alarm that keeps its promise while the market changes (radar/guarantee.py, Steady). Section 8 of the paper.

First the choice of its two settings, on made-up markets only: 60 runs of 4,000 coins, in which the highest chances of normal coins jump or drift to other
values every few hundred coins. Then the real recordings, in the order of time, coins overlapping as they really did.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from paper.experiments.common import SLOT_S, coins, keep
from paper.experiments.promise import EVENING, lives
from radar.guarantee import PROMISE, Steady, alarm_level

WINDOWS, STEPS = (60, 100, 150, 200, 250, 400), (0.0, 0.002, 0.005, 0.01, 0.02, 0.05)
MARKETS, COINS, FIRST, ALIVE = 60, 4000, 150, 15
QUIET_S = 90.0  # a coin counts as over when nobody has traded it for this long


def market(seed: int) -> np.ndarray:
    """The highest chance of one normal coin after the other, in a market that changes."""
    rng = np.random.default_rng(seed)
    center, width, t = np.zeros(COINS), np.zeros(COINS), 0
    now = rng.normal(-3.5, 1), rng.uniform(1.0, 2.2)
    while t < COINS:
        long, then = int(rng.integers(120, 900)), (rng.normal(-3.5, 1), rng.uniform(1.0, 2.2))
        way = np.ones(long) if rng.random() < 0.5 else np.linspace(0, 1, long)  # a jump or a drift
        stop = min(COINS, t + long)
        center[t:stop], width[t:stop] = ((a + (b - a) * way)[:stop - t] for a, b in zip(now, then, strict=True))
        now, t = then, stop
    return 1 / (1 + np.exp(-(center + width * rng.standard_normal(COINS))))


def made_up(job: tuple[int, float]) -> dict[str, float]:
    """One pair of settings on all markets. Window 0 is the fixed alarm."""
    window, step = job
    rate, worst = [], []
    for seed in range(MARKETS):
        top = market(seed)
        if window:
            alarm, open_, rang = type("Tried", (Steady,), {"WINDOW": window, "STEP": step})(0.5, top[:FIRST]), [], []
            for x in top[FIRST:].tolist():
                rang.append(x > alarm.level)
                open_.append((x, rang[-1]))
                if len(open_) > ALIVE:
                    alarm.ended(*open_.pop(0))
        else:
            rang = top[FIRST:] > alarm_level(top[:FIRST], PROMISE)
        rate.append(np.mean(rang))
        worst.append(np.convolve(rang, np.ones(300) / 300, "valid").max())
    return {"window": window, "step": step, "false": float(np.mean(rate)), "worst_market": float(np.max(rate)), "worst_300": float(np.mean(worst))}


def play(birth: np.ndarray, end: np.ndarray, top: np.ndarray, crash: np.ndarray, alarm: Steady | float) -> np.ndarray:
    """Which coins set off the alarm, every coin with the level it was born with."""
    rang = np.zeros(len(top), bool)
    for _, born, i in sorted([(t, 1, i) for i, t in enumerate(birth)] + [(t, 0, i) for i, t in enumerate(end)]):
        if born:
            rang[i] = top[i] > (alarm.level if isinstance(alarm, Steady) else alarm)
        elif isinstance(alarm, Steady) and not crash[i]:
            alarm.ended(float(top[i]), bool(rang[i]))
    return rang


def recorded() -> list[dict[str, Any]]:
    _, new = coins()
    new = sorted((c for c in new if len(c["ids"]) >= 15), key=lambda c: c["start"])
    with ProcessPoolExecutor(5) as pool:
        found = list(pool.map(lives, [new[i::5] for i in range(5)]))
    top = np.zeros(len(new))
    for i, part in enumerate(found):
        top[i::5] = [chance.max() for _, chance in part]
    crash, birth = np.array([c["crash"] for c in new]), np.array([c["start"] for c in new], float)
    end = birth + np.array([c["raw"][-1, 6] for c in new]) * SLOT_S + QUIET_S
    morning = birth < EVENING
    middle = np.median(birth[morning & ~crash])
    first, second = morning & (birth < middle), morning & (birth >= middle)
    rows: list[dict[str, Any]] = []
    for name, a, b in (("evening to morning", ~morning, morning), ("morning to evening", morning, ~morning), ("first to second half of the morning", first, second),
                       ("second to first half of the morning", second, first), ("first half of the morning to everything after it", first, ~first)):
        known = top[a & ~crash]
        level, normal, bad = alarm_level(known, PROMISE), ~crash[b], crash[b]
        for how, alarm in (("fixed", level), ("steady", Steady(level, known))):
            rang = play(birth[b], end[b], top[b], crash[b], alarm)
            rows.append({"change": name, "alarm": how, "normal": int(normal.sum()), "crashes": int(bad.sum()), "false": float(rang[normal].mean()), "caught": float(rang[bad].mean()) if bad.sum() >= 5 else None})
            print(f"{name:50} {how:7} {rows[-1]['false']:6.1%} false alarms" + (f", catches {rows[-1]['caught']:.0%}" if bad.sum() >= 5 else ""))
    return rows


def main() -> None:
    with ProcessPoolExecutor(5) as pool:
        tried = list(pool.map(made_up, [(0, 0.0), *((w, s) for w in WINDOWS for s in STEPS)]))
    for t in tried:
        print(f"window {t['window']:3}, step {t['step']:.3f}: {t['false']:.1%} false alarms, in the worst market {t['worst_market']:.1%}, in the worst 300 coins in a row {t['worst_300']:.1%}")
    keep("steady", {"promise": PROMISE, "window": Steady.WINDOW, "step": Steady.STEP, "made_up": tried, "recorded": recorded()})


if __name__ == "__main__":
    main()
