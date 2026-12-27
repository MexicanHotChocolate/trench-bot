"""If the order of trades means nothing, the best detector is a sum of votes: every trade adds the logarithm of how much more often trades like it occur in
crash coins than in others (Neyman and Pearson). How far does the simplest such formula get? Each trade votes with its ten numbers, one weight for each
possible value, and the votes are averaged. Older coins, learned on three blocks of time, judged on the fourth.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np

from paper.experiments.common import PAPER, RESULTS, coins, keep
from radar.events import INPUTS
from radar.predict import Radar
from radar.train import BLOCKS, MOMENTS, Coin, logistic, moment, ranking


def votes(coin: Coin, n: int, columns: tuple[int, ...]) -> np.ndarray:
    """How often each possible value of each number occurred among the first ``n`` trades."""
    ids = coin["ids"][:n]
    return np.concatenate([np.bincount(ids[:, i], minlength=INPUTS[i]) / n for i in columns])


def score(old: list[Coin], columns: tuple[int, ...], pull: float) -> np.ndarray:
    named = [c for c in old if c["born"]]
    table = []
    for _, trades, progress in MOMENTS:
        group, at = moment(named, trades, progress)
        table.append((np.array([votes(c, n, columns) for c, n in zip(group, at, strict=True)]), np.array([c["crash"] for c in group]), np.array([c["block"] for c in group])))
    out = np.zeros((BLOCKS, len(MOMENTS)))
    for b in range(BLOCKS):
        x, y = np.concatenate([t[0][t[2] != b] for t in table]), np.concatenate([t[1][t[2] != b] for t in table])
        mean = x.mean(0)
        w = logistic((x - mean) * 10, y.astype(float), pull)
        for k, (z, truth, block) in enumerate(table):
            out[b, k] = ranking(truth[block == b], np.c_[(z[block == b] - mean) * 10, np.ones((block == b).sum())] @ w)
    return out


def learned(old: list[Coin], pull: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(average, spread, weights) of the votes, learned from all older coins."""
    every, named, x, y = tuple(range(len(INPUTS))), [c for c in old if c["born"]], [], []
    for _, trades, progress in MOMENTS:
        group, at = moment(named, trades, progress)
        x += [votes(c, n, every) for c, n in zip(group, at, strict=True)]
        y += [float(c["crash"]) for c in group]
    mean = np.mean(x, 0)
    return mean, np.std(x, 0) * 10, logistic((np.array(x) - mean) * 10, np.array(y), pull)


def formula(old: list[Coin]) -> Callable[[Coin, int], float]:
    every, (mean, _, w) = tuple(range(len(INPUTS))), learned(old)
    return lambda c, n: float(((votes(c, n, every) - mean) * 10) @ w[:-1] + w[-1])


def strongest(old: list[Coin]) -> list[dict[str, float]]:
    """Which votes move the answer most: the weight times how much that number differs between coins."""
    _, spread, w = learned(old)
    pull, places = w[:-1] * spread, [(i, v) for i, size in enumerate(INPUTS) for v in range(size)]
    out = [{"number": places[k][0], "value": places[k][1], "pull": float(pull[k])} for k in np.argsort(-np.abs(pull))]
    for rank, o in enumerate(out[:14], 1):
        print(f"{rank:3}. number {o['number']}, value {o['value']}: {o['pull']:+.2f}")
    return out


def on_newer(old: list[Coin], new: list[Coin]) -> list[dict[str, float]]:
    """The formula against the finished radar. Groups of crashes are drawn again as a whole, like in strangers.py."""
    of = {int(k): v for k, v in json.loads((RESULTS / "groups.json").read_text(encoding="utf-8")).items()}
    vote, radar, rng, rows = formula(old), Radar.load(PAPER), np.random.default_rng(0), []
    for name, trades, progress in MOMENTS:
        group, at = moment(new, trades, progress)
        truth = np.array([c["crash"] for c in group])
        a, b = (np.array([f(c, n) for c, n in zip(group, at, strict=True)]) for f in (vote, lambda c, n: radar.chance(c["raw"][:n])))
        people: dict[int, list[int]] = {}
        for i in np.flatnonzero(truth):
            people.setdefault(of[group[i]["row"]], []).append(int(i))
        members, normal, lead = list(people.values()), np.flatnonzero(~truth), []
        for _ in range(2000):
            i = np.r_[np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]), rng.choice(normal, len(normal))]
            lead.append(ranking(truth[i], b[i]) - ranking(truth[i], a[i]))
        rows.append({"moment": name, "votes": ranking(truth, a), "radar": ranking(truth, b), "radar_ahead": float(np.mean(np.array(lead) > 0)), "lead_range": np.percentile(lead, [2.5, 97.5]).tolist()})
        print(f"{name:20} votes {rows[-1]['votes']:.3f}, radar {rows[-1]['radar']:.3f}, ahead in {rows[-1]['radar_ahead']:.0%} of the draws ({lead_text(rows[-1]['lead_range'])})")
    return rows


def lead_text(r: list[float]) -> str:
    return f"{r[0]:+.3f} to {r[1]:+.3f}"


def coming_back(coins_: list[Coin]) -> list[dict[str, float]]:
    """The rule for people: in a real crowd somebody buys a second time."""
    out = []
    for n in (15, 30, 60, 100):
        group, _ = moment(coins_, n, 0)
        truth = np.array([c["crash"] for c in group])
        back = np.array([len({w for w, r in zip(c["wallet"][:n].tolist(), c["raw"][:n], strict=True) if r[0] > 0 and r[3] == 1}) for c in group])
        out.append({"trades": n, "crashes": int(truth.sum()), "others": int((~truth).sum()), "two_back_crash": float((back[truth] >= 2).mean()), "two_back_other": float((back[~truth] >= 2).mean()), "score": ranking(truth, -back.astype(float))})
        print(f"after {n:3} trades: two wallets or more came back to buy in {out[-1]['two_back_other']:.0%} of the other coins and {out[-1]['two_back_crash']:.0%} of the crash coins; score of this rule alone {out[-1]['score']:.3f}")
    return out


def main() -> None:
    old, new = coins()
    every = tuple(range(len(INPUTS)))
    older = {}
    for name, columns in {"all ten numbers": every, "only what a single trade shows": (0, 1, 2, 3, 6, 9), "without the trading program": tuple(range(9))}.items():
        s = score(old, columns, 3.0)
        older[name] = float(s.mean())
        print(f"older coins, {name}: {s.mean():.3f}   by moment " + " ".join(f"{v:.3f}" for v in s.mean(0)), flush=True)
    print("\nnewer coins")
    keep("votes", {"weights": sum(INPUTS), "older": older, "newer": on_newer(old, new), "coming_back": coming_back(new), "coming_back_older": coming_back([c for c in old if c["born"]]), "strongest": strongest(old)})


if __name__ == "__main__":
    main()
