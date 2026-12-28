"""Train your own AI on real launches.  python start.py train [MY_AI.py] [--more]

You decide what it looks at, in one small function (road/bots/first_ai.py is an example). The rest happens by itself: it plays through the older launches,
works out what buying at every single moment would have made, with all fees and late orders, and learns 150 small decision trees from that. How picky it has
to be gets decided on launches it didn't learn from. The newer launches stay locked away for the exam.

With --more it also learns from a whole day in October, 10,537 launches with other people and other recipes (road/more.py). That's one download, and it takes a
few minutes instead of a few seconds.

It's a small version of how my own AI learns (pilot/train.py), and it takes less than a minute.
"""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import sys
import time
from bisect import bisect_right
from collections.abc import Callable, Iterable
from itertools import chain
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from playground import engine
from playground.engine import (
    DELAY,
    NEWER,
    PER_PERCENT,
    SLOT_S,
    START_SOL,
    Coin,
    RuleError,
    Trade,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = Path(__file__).parent / "bots" / "first_ai.py"
OWN = ROOT / "my_bots" / "my_ai.py"  # not in Git
EVERY_S, HOLD_S = 0.5, 30.0  # it looks at most this often, and holds this long if the file doesn't say HOLD
BLOCKS = 3  # the older launches in three parts of the day: what it says about each comes from the other two
SHARES = (0.06, 0.08, 0.1, 0.15, 0.2, 0.3)  # it buys in this share of the launches. With less than 6% it would never get enough trades for the exam
SETTINGS = {"max_iter": 150, "learning_rate": 0.05, "max_leaf_nodes": 8, "min_samples_leaf": 150, "l2_regularization": 50, "max_features": 0.5}
SEEDS = 2


def module(path: Path) -> ModuleType:
    if not path.is_file():
        raise RuleError(f"There is no file {path}.")
    spec = importlib.util.spec_from_file_location("your_ai", path)
    assert spec and spec.loader
    found = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(found)
    except Exception as exc:
        raise RuleError(f"{path.name} cannot be loaded: {type(exc).__name__}: {exc}") from exc
    return found


def is_ai(path: Path) -> bool:
    """An AI has a function look(coin), a rule has rule(coin)."""
    return path.is_file() and callable(getattr(module(path), "look", None))


def trained(path: Path) -> Path:
    return path.with_suffix(".trained.npz")


def _mark(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def moments(look: Callable[[Coin], Any], record: dict[str, Any], name: str = "your AI") -> tuple[np.ndarray, np.ndarray]:
    """(after which trades it looked, what it saw). It gets the same coin as a rule in the playground, so it can't see anything that comes later."""
    at: list[int] = []
    rows: list[list[float]] = []
    last = [-1e9]

    def spy(coin: Coin) -> None:
        if coin.age - last[0] < EVERY_S:
            return
        last[0] = coin.age
        try:
            row = [float(v) for v in look(coin)]
        except Exception as exc:
            raise RuleError(f"look(coin) in {name} stopped with {type(exc).__name__}: {exc}") from exc
        if rows and len(row) != len(rows[0]):
            raise RuleError(f"look(coin) in {name} has to return the same amount of numbers every time. It was {len(rows[0])}, now it's {len(row)}.")
        at.append(coin.trades - 1)
        rows.append(row)

    engine.play(spy, record)
    return np.array(at, int), np.array(rows, float).reshape(len(rows), -1)


def outcome(record: dict[str, Any], k: int, hold_s: float, delay: int = DELAY) -> Trade:
    """What happens if one wants to buy after trade ``k`` and to sell ``hold_s`` later. The same orders as in the playground: late, and behind everybody else."""
    slots = record["slot"]
    last, first = len(slots) - 1, slots[0]
    due = lambda j: bisect_right(slots, slots[j] + delay) - 1  # noqa: E731
    bought = due(k)
    want = next((j for j in range(bought + 1, last + 1) if (slots[j] - slots[bought]) * SLOT_S > hold_s), None)
    sold = last if want is None else due(want)
    x = [START_SOL + PER_PERCENT * record["progress"][j] for j in (bought, sold)]
    return Trade(record["number"], (slots[bought] - first) * SLOT_S, (slots[sold] - first) * SLOT_S, engine._result(x[1], engine._buy(x[0])), record["crash"] is not None and sold >= record["crash"], record["start"])


def _twice(said: np.ndarray) -> np.ndarray:
    return np.minimum(said, np.r_[-np.inf, said[:-1]])


def train(path: Path, say: Callable[[str], None] = print, extra: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    """``extra``: more launches than the older ones that are in here (road/more.py)."""
    from pilot.train import _learn, growth

    began, own = time.time(), module(path)
    look, hold = getattr(own, "look", None), float(getattr(own, "HOLD", HOLD_S))
    if not callable(look):
        raise RuleError(f"{path.name} needs a function called look(coin) that returns a list of numbers. {EXAMPLE.relative_to(ROOT)} is an example.")
    coins, inside = [], len(engine.recordings())
    for record in chain(extra, (c for c in engine.recordings() if c["start"] < NEWER)):
        at, x = moments(look, record, path.name)
        if len(at):
            y = np.array([outcome(record, int(k), hold).result for k in at])
            coins.append({"at": at, "x": x.astype(np.float32), "y": y, "target": growth(y), "start": record["start"]})
            if len(coins) % 2000 == 0:
                say(f"  {len(coins):,} launches played ...")
    coins.sort(key=lambda c: c["start"])
    columns = tuple(range(coins[0]["x"].shape[1]))
    say(f"{path.name} looks at {len(columns)} numbers. It learns from {sum(len(c['at']) for c in coins):,} moments in {len(coins):,} older launches, and always sells after {hold:.0f} s ...")
    block = np.arange(len(coins)) * BLOCKS // len(coins)
    said: list[np.ndarray] = [np.zeros(0)] * len(coins)
    for b in range(BLOCKS):  # what it says about launches it hasn't learned from decides how picky it has to be
        trees = _learn([c for c, own_block in zip(coins, block, strict=True) if own_block != b], columns, SEEDS, SETTINGS)
        for i in np.flatnonzero(block == b):
            said[i] = _twice(trees(coins[i]["x"]))
    best = np.array([s.max() for s in said])
    choices = []
    for share in SHARES:
        level = float(np.quantile(best, 1 - share))
        made = np.array([c["y"][good[0]] for c, s in zip(coins, said, strict=True) if len(good := np.flatnonzero(s >= level))])
        choices.append((float(growth(made).mean()), level, len(made), float(made.mean())))
    _, level, bought, average = max(choices)
    trees = _learn(coins, columns, SEEDS, SETTINGS)
    with trained(path).open("wb") as f:
        np.savez_compressed(f, level=level, hold=hold, mark=_mark(path), more=len(coins) > inside, start=trees.start, **trees.t)
    return {"moments": sum(len(c["at"]) for c in coins), "coins": len(coins), "numbers": len(columns), "bought": bought, "average": average, "took": time.time() - began}


def _brain(path: Path) -> tuple[Callable[[Coin], Any], Any, float, float]:
    """(what it looks at, its trees, how much it has to promise, how long it holds)"""
    from pilot.model import TABLES, Trees

    file, look = trained(path), module(path).look
    if not file.exists():
        raise RuleError(f"{path.name} hasn't learned anything yet. First:  python start.py train {path}")
    with np.load(file) as z:
        trees, level, hold, mark = Trees({k: z[k] for k in TABLES}, float(z["start"])), float(z["level"]), float(z["hold"]), str(z["mark"])
    if mark != _mark(path):
        raise RuleError(f"{path.name} has changed since it was trained. Train it again:  python start.py train {path}")
    return look, trees, level, hold


def learned_more(path: Path) -> bool:
    """Has it learned the extra day? Then that day can't be its exam."""
    with np.load(trained(path)) as z:
        return "more" in z.files and bool(z["more"])


def as_rule(path: Path) -> engine.Rule:
    """The trained AI as a rule for the playground and for live trading. It has to want a coin two times in a row, then it holds for its time."""
    look, trees, level, hold = _brain(path)

    def rule(coin: Coin) -> str | None:
        if coin.holding:
            return "sell" if coin.held > hold else None
        own = coin.memory.setdefault("your AI", [-1e9, -np.inf])  # when it looked last, and what it said then
        if coin.age - own[0] < EVERY_S:
            return None
        own[0], before = coin.age, own[1]
        own[1] = float(trees(np.array([look(coin)], float))[0])
        return "buy" if min(before, own[1]) >= level else None

    return rule


def player(path: Path) -> Callable[[dict[str, Any], int], Trade | None]:
    """The same for a lot of recorded launches, 20 times faster: it asks about all moments of a launch at once."""
    look, trees, level, hold = _brain(path)
    asked: dict[int, int | None] = {}

    def play(record: dict[str, Any], delay: int) -> Trade | None:
        if record["number"] not in asked:
            at, x = moments(look, record, path.name)
            good = np.flatnonzero(_twice(trees(x)) >= level) if len(at) else []
            asked[record["number"]] = int(at[good[0]]) if len(good) else None
        k = asked[record["number"]]
        return None if k is None else outcome(record, k, hold, delay)

    return play


def main(arguments: list[str] | None = None) -> int:
    given = sys.argv[1:] if arguments is None else arguments
    more, given = "--more" in given, [a for a in given if a != "--more"]
    if any(a.startswith("-") for a in given) or len(given) > 1:
        print(__doc__)
        return 2
    path = Path(given[0]) if given else OWN
    if not given and not path.exists():
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(EXAMPLE, path)
        print(f"I made you a first AI: {path.relative_to(ROOT)}. Open it, change what it looks at, and train it again.\n")
    try:
        extra: Iterable[dict[str, Any]] = ()
        if more:
            from road import more as october

            if not october.ask():
                return 0
            extra = october.launches()
        r = train(path, extra=extra)
    except RuleError as exc:
        print(exc)
        return 1
    except (OSError, EOFError) as exc:
        print(f"I couldn't get the extra day: {exc or 'nobody answered'}")
        return 1
    print(f"Done after {r['took']:.0f} s. On older launches it hadn't learned from it bought {r['bought']} times and made {r['average']:+.1f}% per trade, with all fees."
          + ("\nThat's no profit, so expect it to fail. Most first tries do, mine too." if r["average"] <= 0 else "\nDon't celebrate yet, I picked the best of a few settings for that number.")
          + f"\n\nNow the exam, on launches it has never seen:  python start.py exam {path if given else path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
