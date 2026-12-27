"""Teaches the pilot when buying pays.  python -m pilot.train  (about three minutes on a laptop; needs scikit-learn)

Every moment in every recorded coin is a trade that could have been made. So one coin teaches hundreds of answers, and nothing has to be bought to find out:
what one could know at that moment (pilot/look.py), what the crash radar's AI thought of it, and what buying there and selling 30 seconds later made, with
all fees and late orders. Trees learn to predict that from the first two.

They don't learn the plain result but how much an account grows that puts 30% into it. A plain average loves one trade that makes 900%, somebody with
real money doesn't. On the older coins that was better, and so was asking the radar (docs/pilot.md has the numbers).

And they learn from three hold times at once, although the bot always holds for 30 seconds. If a coin crashes after 31 seconds, a purchase looks great that was
only lucky. The average of 20, 30 and 45 seconds has less luck in it.

It must never be scored with an opinion of the radar on a coin the radar learned from. Each of its nets skipped one block of time, so that one is asked.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from pilot.look import HOLD_S, NAMES, SEEN, SENSES, moments, numbers, opinions, results
from pilot.memory import NAMES as MEMORY
from pilot.model import Pilot, Trees, twice
from radar.events import raw_trades, tokens
from radar.predict import Radar
from radar.train import BLOCKS, FIRST, SPLIT

HERE = Path(__file__).parent
COINS = HERE.parent / "radar" / "coins.npz"
REMEMBERED = HERE / "remembered.npz"  # what the bot would have remembered at every moment in them (paper/experiments/remember.py)
STAKE = 0.3  # the share of the account in the growth it learns
TEACH_S = (20.0, HOLD_S, 45.0)
SHARE = 0.2  # of all coins it buys at most: chosen on the older coins
PICKIER = (0.06, 0.03)  # what a pickier bot would have made, for whoever sets one up (trainer/tournament.py)
SEEDS, LEAST_TRADES = 3, 12
PICK = 3000  # the newest coins, they decide what it looks at
NO_APP = 255  # nobody wrote down which app the trades came from (tools/past_day.py)
SOMEBODY = 3.0  # SOL: below that, far too many people launch with the same amount
THREADS = min(4, os.cpu_count() or 1)  # more only get in each other's way
Coin = dict[str, Any]


def unpack(d: dict[str, np.ndarray]) -> list[Coin]:
    """Every coin that was heard from its first trade on, oldest first. ``raw`` has all its trades, also the crash, and ``at`` the moments before that."""
    coins, stops = [], np.cumsum(d["trades"])
    told = d.get("answers", np.zeros(len(stops), int))
    ends = np.cumsum(told)
    for i in np.flatnonzero(d["from_birth"]):
        a, b = int(stops[i] - d["trades"][i]), int(stops[i])
        if b - a < LEAST_TRADES:
            continue
        app = d["app"][a:b]
        raw = raw_trades(d["wallet"][a:b], d["sol"][a:b], d["gap"][a:b], d["part"][a:b] / 1000, d["progress"][a:b] / 100, np.where(app == NO_APP, 0, app))
        coin = {"raw": raw, "no_app": app[0] == NO_APP, "row": int(i), "start": int(d["start"][i]), "crash": bool(d["crash"][i]), "trades": int(d["before"][i])}
        if told[i]:  # the bot asked the radar while the coin was alive: exactly these moments, and nobody knew yet how it would end
            own = slice(int(ends[i] - told[i]), int(ends[i]))
            coin |= {"at": d["asked_at"][own].astype(int) - 1, "said": np.stack([d["said_crash"][own], d["said_team"][own]], 1).astype(float), "memory": d["remembered"][own]}
        else:
            at = moments(raw)
            coin["at"] = at[at < d["before"][i]]
        if len(coin["at"]):
            coins.append(coin)
    return sorted(coins, key=lambda c: c["start"])


def load(path: Path = COINS) -> list[Coin]:
    with np.load(path) as z:
        coins = unpack({k: z[k] for k in z.files})
    if path == COINS and REMEMBERED.exists():
        with np.load(REMEMBERED) as z:
            rows = z["rows"].astype(np.float32)
        if len(rows) == sum(len(c["at"]) for c in coins):
            for c, part in zip(coins, np.split(rows, np.cumsum([len(c["at"]) for c in coins])[:-1]), strict=True):
                c["memory"] = part
    return coins


def _blocks(starts: np.ndarray, marks: Sequence[int], blocks: int) -> np.ndarray:
    return np.searchsorted([marks[len(marks) * k // blocks] for k in range(1, blocks)], starts, "right")


def _marks(until: float) -> list[int]:
    """When the crashes were that the radar learned from. Its blocks of time come from these, so they must not depend on which coins are left over today."""
    with np.load(COINS) as z:
        return sorted(z["start"][z["from_birth"].astype(bool) & z["crash"].astype(bool) & (z["before"] >= FIRST) & (z["start"] <= until)].tolist())


def _ask(job: tuple[list[Any], list[Coin]]) -> list[np.ndarray]:
    nets, coins = job
    return [opinions(nets, tokens(c["raw"][:c["trades"]]), c["at"]) for c in coins]


def _jobs(coins: list[Coin], radar: Radar, workers: int) -> list[tuple[list[Any], list[Coin]]]:
    """Which nets of the radar can be asked about which coins without having learned them."""
    older = [c for c in coins if c["start"] <= radar.meta["until"]]
    fair = not radar.own and radar.meta["until"] < SPLIT  # the one that came with the code: which net skipped which coins is known
    jobs: list[tuple[list[Any], list[Coin]]] = []
    if fair and older:
        block = _blocks(np.array([c["start"] for c in older]), _marks(radar.meta["until"]), BLOCKS)
        jobs += [([radar.nets[b]], [c for c, own in zip(older, block, strict=True) if own == b]) for b in range(BLOCKS)]
    fresh = [c for c in coins if c["start"] > radar.meta["until"]]
    return jobs + [(radar.nets, fresh[k::workers]) for k in range(workers) if fresh[k::workers]]


def prepare(coins: list[Coin], radar: Radar | None, workers: int = 4) -> list[Coin]:
    """Adds what the pilot sees (``x``), what came out (``y``) and what it learns (``target``). The radar's opinion is left out where it could have learned the
    coin itself, and everywhere if there is no ``radar``."""
    open_ones = [c for c in coins if "said" not in c]
    jobs = _jobs(open_ones, radar, workers) if radar is not None else []
    for c in coins:
        c["x"] = np.c_[numbers(c["raw"], c["at"]), c.get("said", np.full((len(c["at"]), 2), np.nan)), c.get("memory", np.full((len(c["at"]), len(MEMORY)), np.nan))].astype(np.float32)
        if c.get("no_app"):
            c["x"][:, NAMES.index("share from apps")] = np.nan
        c["y"] = results(c["raw"], c["at"])
        c["family"] = family(c["raw"][0, 1])
        c["target"] = np.mean([growth(results(c["raw"], c["at"], s)) for s in TEACH_S], 0)
        if "said" in c:
            del c["raw"]  # 20,000 coins would not fit into the memory otherwise
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            for (_, group), said in zip(jobs, pool.map(_ask, jobs), strict=True):
                for c, o in zip(group, said, strict=True):
                    c["x"][:, SEEN:SEEN + 2] = o
    for c in open_ones:
        del c["raw"]  # not earlier, the radar just needed it
    return coins


def family(launch_buy: float) -> float:
    """People who launch coin after coin take a new wallet every time, but they put in the exact same amount. So this tells which coins belong together."""
    return round(float(launch_buy), 2)


def growth(result: np.ndarray, stake: float = STAKE) -> np.ndarray:
    return 100 * np.log1p(stake * np.clip(result, -100, 1000) / 100)


def _weights(coins: Sequence[Coin]) -> np.ndarray:
    """Every coin counts the same, however long it lived."""
    w = np.concatenate([np.full(len(c["at"]), 1 / len(c["at"])) for c in coins])
    return w / w.mean()


class Steps:
    """Rounds every column to 250 steps, with the same number of moments in each. scikit-learn does that by itself, but with weights it needs 8 seconds for
    it, for every single model. This takes a third of a second."""

    def __init__(self, x: np.ndarray, many: int = 250) -> None:
        self.edges = []
        for v in x.T:
            known = v[~np.isnan(v)]
            self.edges.append(np.unique(np.quantile(known, np.linspace(0, 1, many + 1)[1:-1])) if len(known) else np.zeros(0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(x.shape)
        for j, edges in enumerate(self.edges):
            if not len(edges):  # nobody ever knew this number, and scikit-learn stumbles over a column of nothing
                out[:, j] = 0.0
                continue
            above = edges[-1] + abs(edges[-1]) + 1
            out[:, j] = np.where(np.isnan(x[:, j]), np.nan, np.r_[edges, above][np.searchsorted(edges, np.nan_to_num(x[:, j]))])
        return out


SETTINGS = {"max_iter": 150, "learning_rate": 0.05, "max_leaf_nodes": 12, "min_samples_leaf": 300, "l2_regularization": 20, "max_features": 0.5}
CAREFUL = {**SETTINGS, "max_leaf_nodes": 8, "min_samples_leaf": 600, "l2_regularization": 400}  # believes a pattern only if many moments show it


def _learn(coins: Sequence[Coin], columns: Sequence[int], seeds: int = SEEDS, settings: Mapping[str, Any] = SETTINGS) -> Trees:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    x, y, weight = np.concatenate([c["x"][:, columns] for c in coins]).astype(np.float64), np.concatenate([c["target"] for c in coins]), _weights(coins)
    steps = Steps(x)
    rounded = steps(x)
    with threadpool_limits(THREADS, user_api="openmp"):
        models = [HistGradientBoostingRegressor(early_stopping=False, random_state=s, **settings).fit(rounded, y, sample_weight=weight) for s in range(seeds)]
    return Trees.of(models).snapped(steps.edges)


def held_out(coins: list[Coin], columns: Sequence[int], seeds: int = SEEDS, settings: Mapping[str, Any] = SETTINGS) -> list[np.ndarray]:
    """What it says about every coin after learning only from the other blocks of time."""
    block = np.arange(len(coins)) * BLOCKS // len(coins)
    said: list[np.ndarray] = [np.zeros(0)] * len(coins)
    for b in range(BLOCKS):
        trees = _learn([c for c, own in zip(coins, block, strict=True) if own != b], columns, seeds, settings)
        for i in np.flatnonzero(block == b):
            said[i] = trees(coins[i]["x"][:, columns])
    return said


def explained(coins: Sequence[Coin], said: Sequence[np.ndarray]) -> float:
    """How much of what happened it knew before, in %. Zero is somebody who always says the average. This tells good from bad with far fewer coins than the
    purchases do, because every moment of every coin counts and not just the few it would have bought."""
    y, s, w = np.concatenate([c["target"] for c in coins]), np.concatenate(said), _weights(coins)
    return float(100 * (1 - np.average((y - s) ** 2, weights=w) / np.average((y - np.average(y, weights=w)) ** 2, weights=w)))


def pick_senses(coins: list[Coin], say: Callable[[str], None] = print) -> tuple[str, list[np.ndarray], dict[str, float]]:
    """Tries different sets of what it may look at, each in a normal and a careful version, and takes the one that knows most about coins it didn't learn from. More isn't always better: with few
    coins it learns things by heart that were only true for an hour."""
    tried: dict[str, float] = {}
    best: tuple[str, list[np.ndarray]] = ("", [])
    missing = {part: np.mean([np.isnan(c["x"][:, part]).all() for c in coins]) > 0.5 for part in (SEEN, SEEN + 2)}  # was the radar asked, and was there a memory?
    for name, columns in SENSES.items():
        if any(gone and part in columns or gone and part == SEEN + 2 and max(columns) > part for part, gone in missing.items()):
            continue  # most of these coins are from before the bot wrote that down
        for how, settings in (("", SETTINGS), (", carefully", CAREFUL)):
            said = held_out(coins, columns, settings=settings)
            tried[name + how] = round(explained(coins, said), 2)
            say(f"  looking at {name}{how}: knows {tried[name + how]:.2f}% of what happens")
            if tried[name + how] == max(tried.values()):
                best = (name + how, said)
    return *best, tried


def first_buys(coins: Sequence[Coin], said: Sequence[np.ndarray], level: float) -> np.ndarray:
    """The result of each coin's first moment that is worth it, NaN for a coin that never had one."""
    out = np.full(len(coins), np.nan)
    for i, (c, s) in enumerate(zip(coins, said, strict=True)):
        good = np.flatnonzero(s >= level)
        if len(good):
            out[i] = c["y"][good[0]]
    return out


def fit(coins: list[Coin], say: Callable[[str], None] = print) -> Pilot:
    """A finished pilot from prepared coins. What it looks at and how picky it is gets decided on blocks of time it did not learn from. With a lot of coins
    the newest ones decide that, otherwise it would take hours."""
    everything, coins = coins, coins[-PICK:]
    block = np.arange(len(coins)) * BLOCKS // len(coins)
    senses, said, tried = pick_senses(coins, say)
    said = [twice(s) for s in said]
    name = senses.removesuffix(", carefully")
    columns, settings = SENSES[name], SETTINGS if name == senses else CAREFUL
    level = max(0.0, float(np.quantile([s.max() for s in said], 1 - SHARE)))  # and never something it expects to lose on
    pickier = {}
    for share in PICKIER:
        above = max(0.0, float(np.quantile([s.max() for s in said], 1 - share)) - level)
        some = first_buys(coins, said, level + above)
        some = some[~np.isnan(some)]
        pickier[f"{share:.0%}"] = {"extra": round(above, 2), "trades": len(some), "average": round(float(some.mean()), 2) if len(some) else 0.0, "growth": round(float(growth(some).mean()), 3) if len(some) else 0.0}
        say(f"  only the best {share:.0%} of the coins ({above:.2f} above the limit): {len(some)} purchases, {pickier[f'{share:.0%}']['average']:+.1f}% on average")
    made = first_buys(coins, said, level)
    r = made[~np.isnan(made)]
    if not len(r):
        r = np.zeros(1)  # it would never have bought anything, and that makes nothing
    always = float(np.mean([c["y"].mean() for c in coins]))
    say(f"held out: {len(r)} purchases in {len(coins)} coins, {r.mean():+.1f}% on average (range {r.mean() - 1.96 * r.std() / len(r) ** 0.5:+.1f} to {r.mean() + 1.96 * r.std() / len(r) ** 0.5:+.1f}), "
        f"at a random moment it would be {always:+.1f}%")
    meta = {"level": round(level, 5), "made": int(time.time()), "coins": len(everything), "since": everything[0]["start"], "until": coins[-1]["start"], "names": NAMES, "senses": senses, "columns": columns, "tried": tried, "pickier": pickier, "held_out": {"trades": int((~np.isnan(made)).sum()), "average": round(float(r.mean()), 3),
            "growth": round(float(growth(r).mean()), 3), "random": round(always, 2), "blocks": [round(float(np.nanmean(made[block == b])), 1) if (~np.isnan(made[block == b])).any() else None for b in range(BLOCKS)]}}
    pilot = Pilot(meta, _learn(everything, columns, settings=settings))
    pilot.held_out = _listed(coins, made)
    return pilot


def _listed(coins: Sequence[Coin], made: np.ndarray) -> dict[str, list[float]]:
    """The purchases in the order they happened, for pilot/account.py."""
    return {"start": [c["start"] for c, m in zip(coins, made, strict=True) if not np.isnan(m)], "results": [round(float(m), 2) for m in made if not np.isnan(m)]}


def write_purchases(pilot: Pilot, strict: dict[str, list[float]], walked: list[dict[str, Any]]) -> None:
    (HERE / "purchases.json").write_text(json.dumps({"Learned from the older coins, traded the newer ones": strict, "Always learned from the past and traded what came next, like the bot": {"results": walked[0]["results"], "bought": {str(r["promise"]): r["bought"] for r in walked}},
                                                     "Every coin held out once (easier, it also learned from later coins)": pilot.held_out}), encoding="utf-8", newline="\n")


def bought(pilot: Pilot, coins: Sequence[Coin]) -> dict[str, list[float]]:
    return _listed(coins, first_buys(coins, [twice(pilot.edges(c["x"])) for c in coins], 0.0))


def judge(pilot: Pilot, coins: Sequence[Coin]) -> dict[str, Any]:
    """Its purchases in coins it has never seen."""
    made = first_buys(coins, [twice(pilot.edges(c["x"])) for c in coins], 0.0)
    r = made[~np.isnan(made)]
    if not len(r):
        return {"coins": len(coins), "trades": 0}
    half = 1.96 * float(r.std()) / len(r) ** 0.5
    return {"coins": len(coins), "trades": len(r), "won": round(float((r > 0).mean()), 3), "average": round(float(r.mean()), 2), "low": round(float(r.mean()) - half, 2), "high": round(float(r.mean()) + half, 2),
            "typical": round(float(np.median(r)), 2), "without_best": round(float(np.sort(r)[:-1].mean()), 2) if len(r) > 1 else 0.0, "growth": round(float(growth(r).mean()), 3), "random": round(float(np.mean([c["y"].mean() for c in coins])), 2)}


def walk(coins: list[Coin], columns: Sequence[int], settings: Mapping[str, Any], start: int = 320, step: int = 80, strangers: bool = False) -> tuple[list[Coin], list[np.ndarray]]:
    """Like in real life: it learns from everything so far, trades the next ``step`` coins, learns again, and never sees anything from later.
    ``strangers``: it also never learns from the people behind those next coins, so it can't have learned them by heart."""
    said: list[np.ndarray] = []
    for a in range(start, len(coins), step):
        now = coins[a:a + step]
        known = {c["family"] for c in now if c["family"] >= SOMEBODY} if strangers else set()
        trees = _learn([c for c in coins[:a] if not known or c["family"] not in known], columns, settings=settings)
        said += [twice(trees(c["x"][:, columns])) for c in now]
    return coins[start:], said


def _walked(coins: list[Coin], senses: str, strangers: bool = False) -> list[dict[str, Any]]:
    name = senses.removesuffix(", carefully")
    traded, said = walk(coins, SENSES[name], SETTINGS if name == senses else CAREFUL, strangers=strangers)
    rows = []
    for promise in (0, 1, 2):
        made = first_buys(traded, said, promise)
        r = np.sort(made[~np.isnan(made)])
        if len(r) > 5:
            rows.append({"promise": promise, "trades": len(r), "average": round(float(r.mean()), 1), "range": round(1.96 * float(r.std()) / len(r) ** 0.5, 1), "won": round(float((r > 0).mean()), 2), "without_best_3": round(float(r[:-3].mean()), 1),
                         "without_best_5": round(float(r[:-5].mean()), 1), "results": [round(float(m), 2) for m in made if not np.isnan(m)], "bought": _where(traded, said, promise)})
    return rows


def _where(coins: Sequence[Coin], said: Sequence[np.ndarray], level: float) -> list[list[int]]:
    """Which coins it bought (the row in radar/coins.npz) and after which trade, for pilot/stress.py."""
    return [[c["row"], int(c["at"][good[0]])] for c, s in zip(coins, said, strict=True) if len(good := np.flatnonzero(s >= level))]


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", action="store_true", help="only learn on the older coins and score it on the newer ones, without saving")
    only_judge, began = parser.parse_args().judge, time.time()
    coins = prepare(load(), Radar.load())
    print(f"{len(coins):,} coins, {sum(len(c['at']) for c in coins):,} moments, ready after {time.time() - began:.0f} s", flush=True)
    newer = [c for c in coins if c["start"] >= SPLIT]
    strict = fit([c for c in coins if c["start"] < SPLIT])
    result = judge(strict, newer)
    print(json.dumps({"older coins, held out": strict.meta["held_out"], "newer coins, never seen": result}, indent=1), flush=True)
    if only_judge:
        return
    pilot = fit(coins)
    pilot.meta["newer"] = result
    walked = _walked(coins, pilot.meta["senses"])
    pilot.meta["walk"] = [{k: v for k, v in row.items() if k not in ("results", "bought")} for row in walked]
    for row in pilot.meta["walk"]:
        print("always learning from the past:", json.dumps(row), flush=True)
    pilot.save(HERE / "weights.npz")
    write_purchases(pilot, bought(strict, newer), walked)
    print(f"saved pilot/weights.npz, {(HERE / 'weights.npz').stat().st_size / 1000:.0f} KB, and pilot/purchases.json after {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
