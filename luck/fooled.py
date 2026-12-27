"""How often is each way of testing fooled by a record without any edge?  python -m luck.fooled

Every record here is made up so that nobody can win on average. A test that promises 5% (or 1%) may call at most that many of them good.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np

from luck.engine import BETS, PROOF, gamblers

RECORDS, TRADES = 1000, 300
Draw = Callable[[int], np.ndarray]


def mine() -> np.ndarray:
    """The results of my own bots' paper trades, moved so that the average is exactly zero."""
    with (Path(__file__).resolve().parent.parent / "results" / "paper_trades.csv").open(encoding="utf-8") as f:
        x = np.array([float(r["roi_pct"]) for r in csv.DictReader(f) if r["exit_reason"] != "entry_reverted"])
    return x - x.mean()


def shapes(rng: np.random.Generator) -> dict[str, Draw]:
    real = mine()
    return {"results of my bots, moved to zero": lambda n: rng.choice(real, n), "coin flip, +50% or -50%": lambda n: rng.choice([-50.0, 50.0], n),
            "many small wins, 1 in 20 loses all": lambda n: np.where(rng.random(n) < 0.05, -100.0, 100 / 19), "lottery, 1 in 20 makes +1900%": lambda n: np.where(rng.random(n) < 0.05, 1900.0, -100.0)}


def t_test(x: np.ndarray) -> np.ndarray:
    """Is the average above zero, at 5%? For every row."""
    return x.mean(1) / np.maximum(1e-9, x.std(1, ddof=1)) * x.shape[1] ** 0.5 > 1.645


def looked_at(x: np.ndarray) -> np.ndarray:
    """The same, but looking after every trade from the 30th on and stopping when it's good."""
    n = np.arange(1, x.shape[1] + 1)
    mean = np.cumsum(x, 1) / n
    spread = np.sqrt(np.maximum(1e-9, (np.cumsum(x * x, 1) / n - mean**2) * n / np.maximum(1, n - 1)))
    return (mean / spread * np.sqrt(n) > 1.645)[:, 29:].any(1)


def ever(x: np.ndarray) -> np.ndarray:
    """The gamblers at 1%, also looked at after every trade."""
    return (np.mean([np.exp(np.cumsum(np.log(np.maximum(1e-9, 1 + bet * x / 100)), 1)) for bet in BETS], 0) >= PROOF).any(1)


def together(rng: np.random.Generator, records: int, coins: int = 30, bots: int = 20) -> tuple[float, float]:
    """20 bots buy the same 30 coins at nearly the same time: (fooled t-test, fooled gamblers)."""
    x = np.repeat(rng.choice([-50.0, 50.0], (records, coins)), bots, 1) + rng.uniform(-9, 9, (records, coins * bots))
    opened = np.repeat(100.0 * np.arange(coins), bots) + np.tile(np.arange(bots) / bots, coins)
    return float(t_test(x).mean()), float(np.mean([gamblers(r, opened, opened + 60) >= PROOF for r in x]))


def main() -> None:
    rng = np.random.default_rng(3)
    print(f"{RECORDS:,} records without any edge each, called good by mistake:\n\n{'':38}{'t-test (5%)':>13}{'looked at (5%)':>16}{'gamblers (1%)':>15}")
    for name, draw in shapes(rng).items():
        x = np.array([draw(TRADES) for _ in range(RECORDS)])
        print(f"{name:38}{t_test(x).mean():>13.1%}{looked_at(x).mean():>16.1%}{ever(x).mean():>15.1%}")
    a, b = together(rng, RECORDS)
    print(f"{'20 bots in the same 30 coins':38}{a:>13.1%}{'':16}{b:>15.1%}")
    print("\nAnd with a real edge, how often do the gamblers get their proof?\n")
    real = mine()
    for name, draw, edge, most in (("my bots' results +5% per trade", lambda n: rng.choice(real, n), 5.0, 100), ("my bots' results +10% per trade", lambda n: rng.choice(real, n), 10.0, 100),
                                   ("stocks, +0.2% per trade", lambda n: rng.normal(0, 1, n), 0.2, 100), ("the same with a stop at 5%", lambda n: rng.normal(0, 1, n), 0.2, 5)):
        print(f"{name:38}" + "".join(f"{ever(np.maximum(-most, np.array([draw(n) for _ in range(RECORDS // 2)]) + edge) * 100 / most).mean():>8.0%} after {n:,} trades" for n in (300, 1000)))


if __name__ == "__main__":
    main()
