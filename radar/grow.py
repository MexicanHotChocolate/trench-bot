"""The crash radar keeps learning from the coins the bot has watched.  python -m radar.grow

A new model has to earn its place. The newest crashes are kept away from it, then the old and the new one are both judged on exactly those coins. Only a
clear winner that also warns at least as often is used, so a bad round rarely makes the radar worse (a new model that is just as good still wins about one time in four). The bot starts this by itself when it has collected enough (trainer/tournament.py).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import functools
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from radar.collect import read
from radar.guarantee import rings, set_alarm
from radar.predict import OWN_WEIGHTS, Radar, shipped_stamp
from radar.train import (
    BLOCKS,
    HERE,
    Coin,
    examples,
    fit,
    load,
    many_steps,
    ranking,
    save,
    unpack,
)

MIN_NEW = 40  # crashes since the last round: an hour or two of pump.fun
TEST_SHARE, MIN_TEST = 0.25, 15  # the newest crashes only judge: half of the new ones, at least so many, but never more than this share of all
NORMAL_PER_CRASH = 12  # nearly all coins just die, more of them teach nothing new
MOST_CRASHES = 1500  # the newest ones: these people change their tricks, and old ones make the model slow to follow
SURE = 0.8  # the new model must win in this share of re-drawn tests
HISTORY = "history.json"
TROUBLE = "trouble.txt"
PAST = Path(__file__).resolve().parents[1] / "data" / "past"


def history(folder: Path) -> list[dict[str, Any]]:
    try:
        rounds = json.loads((folder / HISTORY).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return rounds if isinstance(rounds, list) else []


@functools.lru_cache(maxsize=4096)
def _read_crash_times(path: Path) -> tuple[int, ...]:
    """When the crashed coins in this file were launched. A finished file never changes, so each one is opened only once (errors are not remembered)."""
    with np.load(path) as z:
        return tuple(z["start"][z["crash"]].tolist())


def _crash_times(path: Path) -> tuple[int, ...]:
    try:
        return _read_crash_times(path)
    except Exception:  # a file cut off by a power failure raises almost anything
        return ()


def new_crashes(folder: Path) -> int:
    """Crashes collected since the last round."""
    now = time.time()  # what comes from the future was saved while the clock was wrong
    since = max((until for r in history(folder) if (until := r.get("until", 0)) <= now), default=0)
    return sum(since < t <= now for path in folder.glob("coins_*.npz") for t in _crash_times(path))


def choose(coins: list[Coin]) -> list[Coin]:
    """The newest crashes and enough normal coins from the same time, oldest first."""
    crashed = sorted((c for c in coins if c["crash"]), key=lambda c: c["start"])[-MOST_CRASHES:]
    normal = [c for c in coins if not c["crash"] and crashed and c["start"] >= crashed[0]["start"] - 3600]
    if len(normal) > NORMAL_PER_CRASH * len(crashed):
        normal = [normal[i] for i in np.random.default_rng(0).choice(len(normal), NORMAL_PER_CRASH * len(crashed), replace=False)]
    return sorted(crashed + normal, key=lambda c: c["start"])


def collected(folder: Path) -> list[Coin]:
    """What the bot has saved, newest files first and only as much as a round can use: all of two weeks would not fit into the memory of a laptop."""
    coins, crashes, rng = [], 0, np.random.default_rng(0)
    for path in sorted(folder.glob("coins_*.npz"), reverse=True):
        stored = read([path])
        part = unpack(stored) if stored else []
        crashed, normal = [c for c in part if c["crash"]], [c for c in part if not c["crash"]]
        some = rng.choice(len(normal), min(len(normal), NORMAL_PER_CRASH * max(1, len(crashed))), replace=False)
        coins += crashed + [normal[i] for i in some]
        crashes += len(crashed)
        if crashes >= MOST_CRASHES:
            break
    return coins


def known(folder: Path = PAST) -> list[Coin]:
    """What it can learn from before the bot has heard anything itself: my recordings, the day in October that comes with the code, and every other past day
    somebody put into data/past (tools/past_day.py). The recipes change, so every other day helps."""
    coins = [c for day in sorted(folder.glob("*/coins")) for c in collected(day)]
    october = load(HERE / "october.npz")
    if not any(october[0]["start"] <= c["start"] <= october[-1]["start"] for c in coins):
        coins += october
    return load() + coins


def _load(folder: Path) -> Radar:
    """The model in use."""
    try:
        return Radar.newest(folder)
    except Exception:  # its own weights are damaged: the ones it came with are always there
        return Radar.load()


def _swap(new: Path, old: Path) -> bool:
    """Windows refuses while somebody has the old file open. The bot only reads it for a moment."""
    for _ in range(20):
        try:
            new.replace(old)
            return True
        except PermissionError:
            time.sleep(0.5)
    return False


def duel(old: Radar, new: Radar, coins: list[Coin]) -> tuple[float, float, float]:
    """Mean score of both over the moments in a coin's life, and how often the new one stays ahead when the coins are drawn again."""
    tests = []
    for group, at, _, truth in examples([c for c in coins if c["born"]]):
        if truth.sum() >= 5 and (~truth).sum() >= 5:
            tests.append((truth, *(np.array([radar.chance(c["raw"][:n]) for c, n in zip(group, at, strict=True)]) for radar in (old, new))))
    if not tests:
        return 0.0, 0.0, 0.0
    rng, ahead, rounds = np.random.default_rng(0), 0, 300
    for _ in range(rounds):
        gap = 0.0
        for truth, a, b in tests:
            yes, no = np.flatnonzero(truth), np.flatnonzero(~truth)
            i = np.r_[rng.choice(yes, len(yes)), rng.choice(no, len(no))]
            gap += ranking(truth[i], b[i]) - ranking(truth[i], a[i])
        ahead += gap > 0
    return float(np.mean([ranking(t, a) for t, a, _ in tests])), float(np.mean([ranking(t, b) for t, _, b in tests])), ahead / rounds


def caught(radar: Radar, coins: list[Coin]) -> float:
    """In which share of the crashes its alarm rings before they happen."""
    return float(rings([radar.life(c["raw"])[1].max(initial=0.0) for c in coins if c["born"] and c["crash"]], radar.alarm).mean())


def grow(folder: Path, base: list[Coin] | None = None, *, workers: int = 2, steps: int | None = None, say: Callable[[str], None] = print) -> dict[str, Any] | None:
    """One round. None when there is not enough to learn from yet."""
    fresh = new_crashes(folder)
    if fresh < MIN_NEW:
        say(f"Not enough yet: {fresh} new crashes, it takes {MIN_NEW}.")
        return None
    began = time.time()
    coins = choose((known() if base is None else base) + collected(folder))
    marks = [c["start"] for c in coins if c["crash"] and c["born"]]
    test = max(MIN_TEST, min(int(len(marks) * TEST_SHARE), fresh // 2))
    if len(marks) - test < 2 * BLOCKS:
        say("Not enough older crashes to learn from yet.")
        return None
    learn_on, judge_on = [c for c in coins if c["start"] < marks[-test]], [c for c in coins if c["start"] >= marks[-test]]
    many = sum(c["crash"] for c in learn_on)
    meta, nets = fit(learn_on, say, workers, steps or many_steps(many), invent=True)
    path = folder / OWN_WEIGHTS
    in_use, trial = _load(folder), folder / "trial.npz"
    save(trial, meta, nets)
    # Whoever wins, the promise about false alarms is renewed with the newest coins. With the same promise both can be asked who warns more often: a model
    # can sort coins better and still ring less, and then it must not take over
    old, new = (Radar(dict(set_alarm(r, judge_on, workers=workers)), r.nets, r.second) for r in (in_use, Radar.load(trial)))
    before, after, sure = duel(old, new, judge_on)
    warned = [round(caught(r, judge_on), 3) for r in (old, new)]
    won = after > before and sure >= SURE and warned[1] >= warned[0]
    winner = new if won else old
    if not won and not in_use.own:
        winner.meta["copied"] = shipped_stamp()
    save(trial, winner.meta, winner.nets)
    won = _swap(trial, path) and won
    entry = {"ts": int(time.time()), "coins": len(learn_on), "crashes": many, "tested_on": test, "old": round(before, 4), "new": round(after, 4), "sure": round(sure, 2), "caught": warned, "used": won,
             "until": min(int(began), max(c["start"] for c in coins)), "took_s": round(time.time() - began)}
    part = folder / (HISTORY + ".part")
    part.write_text(json.dumps([*history(folder), entry][-500:]), encoding="utf-8")
    part.replace(folder / HISTORY)
    say(f"On the newest {test} crashes: old {before:.3f}, new {after:.3f}; the alarm catches {warned[0]:.0%} and {warned[1]:.0%}. " + ("The new model takes over." if won else "The old model stays."))
    return entry


def _end_with(parent: int) -> None:
    """Training must not run on when the bot has been closed."""
    import psutil

    while psutil.pid_exists(parent):
        time.sleep(3)
    for child in psutil.Process().children(recursive=True):
        child.kill()
    os._exit(1)


def watched(folder: Path, name: str, work: Callable[[], Any]) -> int:
    """Training runs in its own process and nobody sees its screen. If it stumbles, this file says why, and it's empty again after the next good round."""
    path = folder / name
    try:
        work()
    except Exception:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{time.strftime('%Y-%m-%d %H:%M')}\n{traceback.format_exc()}", encoding="utf-8")
        raise
    if path.exists():
        path.write_text("", encoding="utf-8")
    return 0


def trouble(folder: Path, name: str = TROUBLE) -> str:
    """Why the last training stumbled, in one line. Empty if it didn't."""
    try:
        lines = (folder / name).read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return ""
    return f"{lines[-1].strip()} ({lines[0]})" if lines else ""


def main() -> int:
    from radar.watch import HOME

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--parent", type=int, help="stop when this process ends")
    options = parser.parse_args()
    if options.parent:
        threading.Thread(target=_end_with, args=(options.parent,), daemon=True).start()
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)  # never slow down the bot
    return watched(HOME, TROUBLE, lambda: grow(HOME, workers=options.workers))


if __name__ == "__main__":
    sys.exit(main())
