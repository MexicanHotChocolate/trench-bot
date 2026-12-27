"""Can one beat pump.fun's own trading agent?  python -m paper.experiments.mayhem FOLDER

In "Mayhem mode" an agent of pump.fun trades a new coin by itself. A purchase of 0.01 SOL by it can move the price by 20%, and it does that every second or
so. If it followed any pattern, one could trade against it. So this looks at every one of its trades in the recordings: does it prefer a side, does it
remember what it did before, does it push the price back to somewhere, and is the price higher or lower after its trade on average? And because all of
that only matters if one gets paid, it also buys at every moment and sells again some seconds later, with all fees, late orders, and never more SOL than
there really is in the pool.
"""

from __future__ import annotations

import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from paper.experiments.common import keep

LEVELS = (0.0, 4.0, 12.0, 30.0, 80.0, 1e9)  # SOL in the curve, as far as the price is concerned
HOLDS = (5, 15, 30, 60)  # seconds
BET, FEE, NETWORK, LATE, SLOT_S = 0.02, 0.0125, 0.00005, 5, 0.216  # SOL, share, SOL, blocks, seconds
Row = tuple[int, float, str, bool, float, float, float, float]  # block, when it was heard, wallet, bought?, price, SOL and tokens that make the price, real SOL


def coins(folder: Path) -> list[list[Row]]:
    """All trades of every Mayhem coin whose launch was recorded, in order."""
    launched: set[str] = set()
    found: dict[str, dict[tuple[str, int], Row]] = defaultdict(dict)
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        if "mayhem" in [r[1] for r in db.execute("PRAGMA table_info(trades)")]:
            launched |= {m for m, in db.execute("SELECT mint FROM created")}
            for mint, signature, ix, slot, rx, who, bought, sol, tokens, real in db.execute("SELECT mint, signature, ix, slot, rx, user_address, is_buy, v_sol, v_tok, real_sol FROM trades WHERE mayhem = 1 AND signature != ?", ("1" * 64,)):
                found[mint][signature, ix] = (slot, rx, who, bool(bought), sol / tokens, sol / 1e9, tokens / 1e6, real / 1e9)
        db.close()
    return [sorted(t.values(), key=lambda r: (r[0], r[1])) for m, t in found.items() if m in launched and len(t) >= 8]


def study(trades: list[list[Row]], agent: str) -> dict[str, Any]:
    side, before, factor, level, share = [], [], [], [], []
    for coin in trades:
        share.append(np.mean([r[2] == agent for r in coin]))
        previous = None
        for k, (_, _, who, bought, price, *_) in enumerate(coin):
            if who != agent:
                continue
            if previous is not None:
                side.append(bought)
                before.append(previous)
                factor.append(price / coin[k - 1][4])
                level.append(coin[k - 1][4])
            previous = bought
    s, p, f, at = np.array(side), np.array(before), np.array(factor), np.array(level)
    curve = at * 1.073e15 / 1e9  # the price, as the SOL in a curve that has sold nothing yet (a launch is at 30)
    error = 0.5 / len(s) ** 0.5
    return {"coins": len(trades), "agent": len(s), "share": round(float(np.mean(share)), 3), "buys": round(float(s.mean()), 4), "same_side": round(float((s == p).mean()), 4), "error": round(error, 5), "factor": round(float(f.mean()), 4),
            "up": round(float(np.median(f[s])), 3), "down": round(float(np.median(f[~s])), 3), "levels": [{"from": a, "to": b, "trades": int(q.sum()), "buys": round(float(s[q].mean()), 3), "factor": round(float(f[q].mean()), 3)}
                                                                                                               for a, b in zip(LEVELS, LEVELS[1:], strict=False) if (q := (curve >= a) & (curve < b)).sum() > 100]}


def buying(trades: list[list[Row]], hold_s: float) -> dict[str, float]:
    """The average result in % of buying at any moment, every coin counting once."""
    made = []
    for coin in trades:
        slot, sol, tokens, real = (np.array([r[i] for r in coin], float) for i in (0, 5, 6, 7))
        k = np.arange(7, len(coin) - 1)
        if not len(k):
            continue
        into, out = (np.clip(np.searchsorted(slot, slot[k] + LATE + round(wait / SLOT_S), "right") - 1, k, len(coin) - 1) for wait in (0, hold_s))
        paid = BET / (1 + FEE)
        got = tokens[into] * paid / (sol[into] + paid)
        back = np.minimum(got * sol[out] / (tokens[out] + got), np.maximum(0, real[out]) + paid)  # nobody gets more SOL out than there is
        made.append(float((100 * ((back * (1 - FEE) - NETWORK) / (BET + NETWORK) - 1)).mean()))
    r = np.array(made)
    return {"hold": hold_s, "average": round(float(r.mean()), 1), "error": round(1.96 * float(r.std()) / len(r) ** 0.5, 1), "typical": round(float(np.median(r)), 1)}


def main() -> int:
    if len(sys.argv) != 2:
        print("python -m paper.experiments.mayhem FOLDER")
        return 2
    trades = coins(Path(sys.argv[1]))
    seen: Counter[str] = Counter()
    for coin in trades:
        seen.update({r[2] for r in coin})
    r = study(trades, seen.most_common(1)[0][0])  # the agent is the wallet that is in nearly all of them
    print(f"{r['agent']:,} trades of the agent in {r['coins']:,} coins. It makes {r['share']:.0%} of a coin's trades and buys in {r['buys']:.1%} of the cases (a coin flip: 50% ± {200 * r['error']:.1f})")
    print(f"the same side as last time: {r['same_side']:.1%}, and after its trade the price is {r['factor']:.3f} times what it was, on average")
    for v in r["levels"]:
        print(f"  price like {v['from']:g} to {v['to']:g} SOL in the curve: {v['trades']:>7,} trades, {v['buys']:.1%} buys, price times {v['factor']:.3f}")
    r["buying"] = [buying(trades, h) for h in HOLDS]
    for v in r["buying"]:
        print(f"  buying at any moment and selling {v['hold']:g} s later: {v['average']:+.1f}% on average (± {v['error']:.1f})")
    keep("mayhem", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
