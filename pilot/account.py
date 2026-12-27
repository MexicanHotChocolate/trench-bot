"""What would a small account have become?  python -m pilot.account [SOL] [--share 10]

A result in percent hides what kills small accounts. The network takes the same fee for a small bet as for a big one, every open coin locks 0.002 SOL until
it is sold, and after some bad luck there isn't enough left for the next bet. This plays the pilot's purchases one after the other with a real balance, in
coins it hadn't learned from, and then draws the same purchases again 5,000 times, because the order of luck decides a lot with 20 dollars.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from luck.engine import gamblers
from pilot.earn import earned

PURCHASES = Path(__file__).parent / "purchases.json"  # written by pilot/train.py: the held-out purchases of the version that ships
OCTOBER = Path(__file__).parent / "october.json"  # written by pilot/past.py: the same version on a day it had never seen
NETWORK = 0.00005  # SOL for one purchase and its sale, as the bot pays it: fee, priority and tip
LOCKED = 0.00207  # SOL that every open coin locks until it is sold
LEAST_BET = 0.01  # SOL


def outcome(result: np.ndarray, bet: float) -> np.ndarray:
    """What a bet of this size brings back in SOL. The results in % were worked out for 0.1 SOL, where the network costs less in comparison."""
    before = (np.asarray(result) / 100 + 1) * 0.1005 + 0.0005  # what came back before the network took its part of the sale
    return bet * before / 0.1 - NETWORK


def play(results: np.ndarray, start: float, share: float) -> dict[str, Any]:
    """One account through these purchases, in this order. Bets a share of what it has."""
    money, low, played = start, start, 0
    for r in results:
        bet = max(LEAST_BET, share * money)
        if money < bet + LOCKED + NETWORK:
            break
        money += float(outcome(r, bet)) - bet
        low, played = min(low, money), played + 1
    return {"end": money, "low": low, "played": played, "broke": played < len(results)}


def many(results: np.ndarray, start: float, share: float, draws: int = 5000, trades: int | None = None) -> dict[str, float]:
    """The same purchases drawn again and again: how it usually ends, and how often it goes wrong."""
    rng, n = np.random.default_rng(0), trades or len(results)
    ends = np.full(draws, float(start))
    alive = np.ones(draws, bool)
    low = ends.copy()
    for drawn in np.asarray(results)[rng.integers(0, len(results), (n, draws))]:
        bet = np.maximum(LEAST_BET, share * ends)
        alive &= ends >= bet + LOCKED + NETWORK
        ends = np.where(alive, ends + outcome(drawn, bet) - bet, ends)
        low = np.minimum(low, ends)
    return {"typical": float(np.median(ends)), "bad": float(np.quantile(ends, 0.1)), "good": float(np.quantile(ends, 0.9)), "up": float((ends > start).mean()), "halved": float((low <= start / 2).mean()), "broke": float((~alive).mean())}


def report(purchases: dict[str, Any], start: float, share: float) -> str:
    lines = [f"{start:g} SOL, {share:.0%} of it into every purchase (at least {LEAST_BET:g} SOL).", ""]
    for name, r in purchases.items():
        x = np.array(r["results"], float)
        if not len(x):
            continue
        one, drawn = play(x, start, share), many(x, start, share)
        at, ok = np.arange(len(x), dtype=float), earned(x)
        careful = play(x[ok], start, share)
        lines += [f"{name}: {len(x)} purchases, {x.mean():+.1f}% on average, {np.mean(x > 0):.0%} won",
                  f"  in the order it happened:  {start:g} SOL became {one['end']:.3f}" + (f" and had to stop after {one['played']}" if one["broke"] else "") + f", at its lowest {one['low']:.3f}",
                  f"  if it has to earn it:      {start:g} SOL became {careful['end']:.3f} with {ok.sum()} bets (pilot/earn.py)",
                  f"  drawn again 5,000 times:   usually {drawn['typical']:.3f}, 1 in 10 worse than {drawn['bad']:.3f}, 1 in 10 better than {drawn['good']:.3f}",
                  f"  it ended higher in {drawn['up']:.0%} of them, was cut in half on the way in {drawn['halved']:.0%}, and couldn't go on in {drawn['broke']:.0%}",
                  f"  real or luck? A gambler who started with 1 has {gamblers(x, at, at):.1f}, and 100 would be proof", ""]
    return "\n".join([*lines, "This is a test on recordings and with fake money. It says nothing about tomorrow, and it's no advice to try it with real money."])


def everything() -> dict[str, Any]:
    """The hardest test first."""
    october = json.loads(OCTOBER.read_text(encoding="utf-8"))["the version that ships"]
    return {"A whole day in October it had never seen": {"results": october["results"]}, **json.loads(PURCHASES.read_text(encoding="utf-8"))}


def main() -> int:
    ask = argparse.ArgumentParser(prog="python -m pilot.account", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("sol", type=float, nargs="?", default=0.2)
    ask.add_argument("--share", type=float, default=10.0, help="how much of the account goes into every purchase, in %%")
    a = ask.parse_args()
    print(report(everything(), a.sol, a.share / 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
