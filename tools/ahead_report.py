"""Can the bot know that a known trader is about to buy, and be in first?  python -m tools.ahead_report [FOLDER]

Whoever copies a known trader comes after them and pays for the jump that all their followers make together. Whoever is in 0.4 seconds before them gets paid
by that jump. Nobody can see a purchase before it is made, but traders have habits, and what they look at is public: so this learns from the coins the bot has
collected (radar/collect.py marks the purchases of known traders, without saying who) what a coin looks like right before one of them buys.

It learns on the older coins, picks its limits there too, and is judged once, on the newest ones. A trade buys 0.4 seconds after the moment it chose, for
0.1 SOL with all fees, and sells 0.4 seconds after the known trader's purchase, or after 5.4 seconds if nobody came. Nothing here trades.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from radar.collect import read
from streams.traders import BET, CURVE, FEE, SPAN, START, TX

WAIT, HOLD = 2, 25  # blocks until our purchase is in, and how long it waits for the trader
FIRST = 7  # trades a coin must have before anything is said about it
NEWEST = 0.3  # this share of the known traders' purchases, the newest ones, only judge
LEAST = 200  # purchases to learn from before a verdict means anything
WINDOWS = (5, 20, 60, 200)  # blocks
SURE = (0.02, 0.005, 0.001)  # the share of all moments it may choose


def coins_of(d: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """The collected coins with their curve after every trade."""
    out, stops = [], np.cumsum(d["trades"])
    for i, (stop, n) in enumerate(zip(stops, d["trades"], strict=True)):
        if not d["from_birth"][i] or n < FIRST + 2:
            continue
        a = slice(stop - n, stop)
        vs = (START + SPAN * d["progress"][a].astype(float) / 1e4) * 1e9
        out.append({"slot": np.cumsum(d["gap"][a].astype(np.int64)), "buy": d["sol"][a] > 0, "sol": np.abs(d["sol"][a]).astype(float), "wallet": d["wallet"][a], "vs": vs, "vt": CURVE / vs,
                    "star": d["star"][a], "start": int(d["start"][i])})
    return sorted(out, key=lambda c: c["start"])


def moments(c: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For every moment after a trade: what is known then, is a known trader about to buy, what the trade would bring (%), and the block."""
    s, n, buy, vs, vt, star = c["slot"], len(c["slot"]), c["buy"], c["vs"], c["vt"], c["star"]
    i = np.arange(FIRST, n - 1)
    price, sol = 2 * np.log(vs), c["sol"]
    new = np.zeros(n)
    new[np.unique(c["wallet"], return_index=True)[1]] = 1
    buys, sells, paid, got, people, stars = (np.r_[0, np.cumsum(v)] for v in (buy, ~buy, np.where(buy, sol, 0), np.where(buy, 0, sol), new, star == 1))
    seen = [s[i] - s[0], (vs[i] / 1e9 - START) / SPAN, s[i] - s[i - 1], np.where(buy[i], sol[i], -sol[i]), people[i + 1], buys[i + 1] / (i + 1), paid[i + 1], got[i + 1], np.full(len(i), sol[0]), stars[i + 1],
            price[i] - np.maximum.accumulate(price)[i]]
    for w in WINDOWS:
        a = np.searchsorted(s, s[i] - w, "right")
        seen += [buys[i + 1] - buys[a], sells[i + 1] - sells[a], paid[i + 1] - paid[a], got[i + 1] - got[a], people[i + 1] - people[a], price[i] - price[np.maximum(0, a - 1)]]
    theirs = s[star == 1]  # only purchases that we could still be ahead of count
    k = np.searchsorted(theirs, s[i] + WAIT, "right")
    when = np.r_[theirs, 1 << 60][k]
    soon = when <= s[i] + HOLD
    at = np.searchsorted(s, s[i] + WAIT, "right") - 1
    out = np.searchsorted(s, np.where(soon, when, s[i] + HOLD) + WAIT, "right") - 1
    net = BET * 1e9 / (1 + FEE)
    tokens = net * vt[at] / (vs[at] + net)
    result = 100 * ((tokens * vs[out] / (vt[out] + tokens) * (1 - FEE) / 1e9 - TX) / (BET + TX) - 1)
    return np.stack(seen, 1), soon, result, s[i]


def one_at_a_time(chosen: np.ndarray, coin: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """No second trade in a coin while the first is still open."""
    free: dict[int, int] = {}
    keep = []
    for j in np.flatnonzero(chosen):
        if slot[j] >= free.get(int(coin[j]), -1):
            free[int(coin[j])] = int(slot[j]) + HOLD + 2 * WAIT
            keep.append(j)
    return np.array(keep, int)


def judge(coins: list[dict[str, Any]], seed: int = 0) -> dict[str, Any] | None:
    """Learns on the older coins and tries itself on the newest. None without enough purchases."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    each = np.array([(c["star"] == 1).sum() for c in coins])
    total = int(each.sum())
    if total < 10:
        return None
    cut = int(np.searchsorted(np.cumsum(each), (1 - NEWEST) * total)) + 1  # coins, oldest first
    tables = [moments(c) for c in coins]
    join = lambda part, k: np.concatenate([t[k] for t in part])  # noqa: E731
    old, new, rng = tables[:cut], tables[cut:], np.random.default_rng(seed)
    if not new or not join(new, 1).any() or not join(old, 1).any():
        return None
    x, y = join(old, 0), join(old, 1)
    quiet = np.flatnonzero(~y)
    use = np.r_[np.flatnonzero(y), rng.choice(quiet, min(len(quiet), 60_000), replace=False)]
    # the limits come from a model that has not seen the coins they are set on
    half = np.repeat(np.arange(len(old)) % 2, [len(t[1]) for t in old])
    make = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=5.0, random_state=seed)  # noqa: E731
    known = np.zeros(len(y))
    for h in (0, 1):
        part = use[half[use] != h]
        known[half == h] = make().fit(x[part], y[part]).predict_proba(x[half == h])[:, 1] if 0 < y[part].sum() < len(part) else 0.0
    model = make().fit(x[use], y[use])
    p, truth, result, slot = model.predict_proba(join(new, 0))[:, 1], join(new, 1), join(new, 2), join(new, 3)
    coin = np.repeat(np.arange(len(new)), [len(t[1]) for t in new])
    order = np.argsort(np.argsort(p))
    yes, no = truth.sum(), (~truth).sum()
    picks = []
    for share in SURE:
        j = one_at_a_time(p >= np.quantile(known, 1 - share), coin, slot)
        if len(j) < 5:
            picks.append({"share": share, "trades": len(j)})
            continue
        _, group = np.unique(coin[j], return_inverse=True)
        draws = [np.bincount(rng.integers(0, group.max() + 1, group.max() + 1), minlength=group.max() + 1)[group] for _ in range(500)]
        middle = [float((result[j] * w).sum() / max(1, w.sum())) for w in draws]
        hit = truth[j]
        picks.append({"share": share, "trades": len(j), "right": float(hit.mean()), "result": float(result[j].mean()), "low": float(np.percentile(middle, 2.5)), "high": float(np.percentile(middle, 97.5)),
                      "when_right": float(result[j][hit].mean()) if hit.any() else None, "when_wrong": float(result[j][~hit].mean()) if (~hit).any() else None})
    return {"purchases": total, "packages": int(sum((c["star"] == 2).sum() for c in coins)), "learned": int(each[:cut].sum()), "judged": int(each[cut:].sum()), "base": float(truth.mean()),
            "score": float((order[truth].sum() - yes * (yes - 1) / 2) / (yes * no)), "any": float(result.mean()), "perfect": float(result[truth].mean()), "nobody": float(result[~truth].mean()), "picks": picks}


def words(r: dict[str, Any] | None, purchases: int) -> str:
    if r is None:
        return f"{purchases} purchases by known traders so far. It takes at least a few dozen to try, and {LEAST} to mean something. Known traders go into data/known_traders.txt."
    lines = [f"{r['purchases']:,} purchases by known traders in the collected coins ({r['packages']:,} more were made in one package with their other wallets and are left out).",
             f"It learned from the {r['learned']:,} older ones and was judged on the {r['judged']:,} newest.", "",
             f"Right before one of them buys: {r['base']:.2%} of all moments. Prediction score {r['score']:.2f} (0.5 is guessing, 1 is perfect).",
             f"Being in first pays {r['perfect']:+.1f}%, being in when nobody comes {r['nobody']:+.1f}%." +
             (f" So it has to be right in about {-r['nobody'] / (r['perfect'] - r['nobody']):.0%} of its trades." if r["perfect"] > 0 > r["nobody"] else ""), "",
             f"  {'its surest moments':22}{'trades':>8}{'right':>8}{'result':>10}   95% range"]
    for p in r["picks"]:
        name = f"{p['share']:.1%}"
        lines.append(f"  {name:22}{p['trades']:>8}" + (f"{p['right']:>8.0%}{p['result']:>+9.1f}%   {p['low']:+.1f} to {p['high']:+.1f}" if "right" in p else "   too few to say"))
    good = [p for p in r["picks"] if "right" in p and p["low"] > 0]
    lines += ["", f"Only {r['learned']} purchases to learn from. At least {LEAST} are needed before this means anything." if r["learned"] < LEAST else
              "At least one line is surely above zero on coins it had never seen. Let it collect more and look again before believing it." if good else "Not good enough: no line is surely above zero."]
    return "\n".join(lines)


def main() -> int:
    from radar.watch import HOME

    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME
    stored = read(sorted(folder.glob("coins_*.npz")))
    coins = coins_of(stored) if stored else []
    print(words(judge(coins) if coins else None, int(sum((c["star"] == 1).sum() for c in coins))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
