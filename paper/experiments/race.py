"""First in line: what the place behind a known trader is worth. The second paper.  python -m paper.experiments.race FOLDER KNOWN

FOLDER are the original recordings (they have wallet addresses, so they are not in the repository), KNOWN is a text file with one "address name" per line: 50
traders from a public leaderboard, taken one day after the recordings. The stored result has no address and no name in it.

Every purchase is played through again with our own order in the line: everybody behind us trades on the curve that we have moved, with the same SOL when they
buy and the same tokens when they sell. Ranges come from drawing whole traders again, because one trader's purchases resemble each other.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from paper.experiments.common import keep
from streams.traders import BET, CURVE, FEE, SOON, TX, Teams, visits
from tools.trader_report import trades_of

PLACES, EARLY, LATE, BETS = 7, (25, 10, 5, 2), (0, 1, 2, 5, 10, 25), (0.1, 0.5, 1.0, 2.0)
AROUND = range(-25, 26)  # blocks around the purchase
FIRST_SESSION = 1_798_042_800  # coins before this time choose the traders with followers, the later ones judge them


def result(vs: np.ndarray, sol: np.ndarray, tok: np.ndarray, buy: np.ndarray, start: int, end: int, bet: float = BET) -> float:
    """In right after trade ``start``, out right after trade ``end``, in % of the bet with all fees. No tip for the place."""
    net, x = bet * 1e9 / (1 + FEE), vs[start]
    x += net
    tokens = CURVE / (x - net) - CURVE / x
    for k in range(start + 1, end + 1):
        x = x + sol[k] if buy[k] else CURVE / (CURVE / x + tok[k])
    back = x - CURVE / (CURVE / x + tokens)
    return 100 * ((back * (1 - FEE) / 1e9 - TX) / (bet + TX) - 1)


def spread(values: Sequence[float], traders: Sequence[int]) -> dict[str, Any]:
    v, (_, group) = np.array(values, float), np.unique(traders, return_inverse=True)
    rng, draws = np.random.default_rng(0), []
    for _ in range(4000):
        times = np.bincount(rng.integers(0, group.max() + 1, group.max() + 1), minlength=group.max() + 1)[group]
        if times.sum():
            draws.append(float((v * times).sum() / times.sum()))
    return {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v)), "paid_off": float((v > 0).mean()), "range": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


def with_followers(coins: list[dict[str, Any]]) -> set[str]:
    """Traders behind whom others buy, judged by the first session only: at least 4 purchases, followed by a jump of more than 10% on average and 4% in the middle."""
    jumps: dict[str, list[float]] = {}
    for c in coins:
        if c["ts"] >= FIRST_SESSION:
            continue
        numbers: dict[str, int] = {}
        who = np.array([numbers.setdefault(w, len(numbers)) for w in c["who"]])
        names = list(numbers)
        for v in visits(c["slot"], who, c["buy"], c["sol"], c["tok"], c["vs"], c["vt"]):
            if not v["creator"] and v["age"] > 10:
                jumps.setdefault(names[v["who"]], []).append(min(60, v["jump"]))
    return {w for w, j in jumps.items() if len(j) >= 4 and np.mean(j) > 10 and np.median(j) > 4}


def main() -> None:
    known = {line.split()[0] for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if line.strip() and line[0] != "#"}
    coins, teams = trades_of(Path(sys.argv[1])), Teams()
    for c in coins:
        teams.add(c["slot"].tolist(), c["who"], c["buy"].tolist())
    chosen = with_followers(coins)
    events, others, inside, followed = [], [], [], []
    for c in coins:
        seen: set[str] = set()
        slot, who, buy = c["slot"], c["who"], c["buy"]
        for i in np.flatnonzero(buy).tolist():
            if who[i] in seen:
                continue
            seen.add(who[i])
            if i < 1:
                continue
            out = int(np.searchsorted(slot, slot[i] + SOON, "right")) - 1
            row = {"c": c, "i": i, "out": out, "who": who[i], "sol": c["sol"][i] / 1e9, "age": int(slot[i] - slot[0]), "progress": (c["vs"][i] / 1e9 - 30) / 0.85}
            later = who[i] in chosen and c["ts"] >= FIRST_SESSION
            if who[i] in known or later:
                line = [j for j in range(max(0, i - 12), out + 1) if buy[j] and who[j] != who[i] and (j > i or slot[j] == slot[i])]
                if any(teams.same(who[i], who[j]) for j in line):
                    inside += [row] if who[i] in known else []
                else:
                    row["line"] = [j for j in line if j > i]
                    events += [row] if who[i] in known else []
                    followed += [row] if later else []
            if who[i] not in known and 0.3 < row["sol"] < 8 and row["age"] > 3:
                others.append(row)
    number = {w: n for n, w in enumerate(dict.fromkeys(e["who"] for e in events))}
    ids = [number[e["who"]] for e in events]
    play = lambda e, start, end, bet=BET: result(e["c"]["vs"], e["c"]["sol"], e["c"]["tok"], e["c"]["buy"], start, end, bet)  # noqa: E731
    at = lambda e, blocks: int(np.searchsorted(e["c"]["slot"], e["c"]["slot"][e["i"]] + blocks, "right")) - 1  # noqa: E731

    places = []
    for place in range(PLACES):
        rows = [(play(e, e["i"] if place == 0 else e["line"][place - 1], e["out"]), n) for e, n in zip(events, ids, strict=True) if len(e["line"]) >= place]
        if len(rows) >= 10:
            places.append({"place": place + 1, **spread(*zip(*rows, strict=True))})
            print(f"place {place + 1}: {places[-1]['mean']:+.1f}% ({places[-1]['range'][0]:+.1f} to {places[-1]['range'][1]:+.1f}), {places[-1]['n']} times")
    early = [{"blocks": k, **spread(*zip(*[(play(e, at(e, -k), e["out"]), n) for e, n in zip(events, ids, strict=True) if at(e, -k) >= 1], strict=True))} for k in EARLY]
    late = [{"blocks": k, **spread([play(e, e["i"] if k == 0 else at(e, k), max(at(e, k + SOON), e["out"])) for e in events], ids)} for k in LATE]
    for name, rows in (("early", early), ("late", late)):
        print(name, [(r["blocks"], round(r["mean"], 1), [round(x, 1) for x in r["range"]]) for r in rows])

    # other traders with about the same purchase, at about the same age and place on the curve: every known purchase counts once, against the average of all its matches
    like, share, unmatched = [], [], 0
    table = np.array([(np.log(o["sol"]), np.log(o["age"] + 5), o["progress"]) for o in others])
    for e in events:
        near = np.flatnonzero((np.abs(table[:, 0] - np.log(e["sol"])) < 0.3) & (np.abs(table[:, 1] - np.log(e["age"] + 5)) < 0.7) & (np.abs(table[:, 2] - e["progress"]) < 8))
        unmatched += not len(near)
        like += [others[k] for k in near]
        share += [1 / max(1, len(near))] * len(near)

    def path(e: dict[str, Any]) -> list[float]:
        """The price in %, against the one right after the purchase."""
        vs = e["c"]["vs"]
        return [100 * ((vs[max(0, at(e, k) if k else e["i"])] / vs[e["i"]]) ** 2 - 1) for k in AROUND]

    paths = {"known": np.array([path(e) for e in events]), "others": np.array([path(e) for e in like])}
    share = np.array(share) / sum(share)
    by_trader = [np.flatnonzero(np.array(ids) == n) for n in range(len(number))]
    rng = np.random.default_rng(0)
    draws = np.array([paths["known"][np.concatenate([by_trader[k] for k in rng.integers(0, len(by_trader), len(by_trader))])].mean(0) for _ in range(2000)])
    buyers = lambda e: len({e["c"]["who"][j] for j in range(e["i"] + 1, e["out"] + 1) if e["c"]["buy"][j]} - {e["who"]})  # noqa: E731
    jump = AROUND.index(SOON)
    each = sorted(({"n": len(g), "mean": float(np.mean([play(events[k], events[k]["i"], events[k]["out"]) for k in g]))} for g in by_trader), key=lambda t: -t["n"])
    first = np.array([play(e, e["i"], e["out"]) for e in events])
    names = [e["who"] for e in followed]
    keep("race", {
        "with_packages": float(np.mean([play(e, e["i"], e["out"]) for e in events + inside])), "followed": {"traders": len(set(names)), "also_known": len(set(names) & known), **spread([play(e, e["i"], e["out"]) for e in followed], names)},
        "purchases": len(events), "traders": len(number), "coins": len({id(e["c"]) for e in events}), "packages": len(inside), "places": places, "early": early, "late": late, "each": each,
        "bets": [{"bet": b, "mean": float(np.mean([play(e, e["i"], e["out"], b) for e in events]))} for b in BETS], "without_best": float(min(first[np.array(ids) != n].mean() for n in range(len(number)))),
        "path": {"blocks": list(AROUND), "known": paths["known"].mean(0).tolist(), "low": np.percentile(draws, 2.5, 0).tolist(), "high": np.percentile(draws, 97.5, 0).tolist(), "others": (share @ paths["others"]).tolist()},
        "jump": {"known": float(paths["known"][:, jump].mean()), "others": float(share @ paths["others"][:, jump]), "others_n": len({(id(o["c"]), o["i"]) for o in like}), "unmatched": unmatched},
        "buyers": {"known": float(np.mean([buyers(e) for e in events])), "others": float(share @ np.array([buyers(e) for e in like])), "same_block": float(np.mean([sum(e["c"]["slot"][j] == e["c"]["slot"][e["i"]] for j in e["line"]) for e in events]))}})
    print(len(events), "purchases by", len(number), "traders,", len(inside), "inside a package left out; jump", round(paths["known"][:, jump].mean(), 1), "against", round(float(share @ paths["others"][:, jump]), 1))


if __name__ == "__main__":
    main()
