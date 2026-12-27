"""The second crash: how many graduated coins are emptied, when, and what holding through it costs.  python -m tools.after_report [FILE or FOLDER]

In the recordings of December 23, 2026, 16 of 61 graduates lost most of their pool, 15 of them within one block, mostly 5 to 8 minutes after graduation.
I found that window by looking at those coins, nearly all from one morning, so it only counts once new coins show it too. This reads the pools that the bot
has kept since then (streams/graduates.py). With paper/graduates.json it shows the 61 coins from the recordings, with
paper/graduates_history.json 75 random ones from eleven other days (what came out: paper/results.md). Nothing here trades.

The bot also stores what every coin looked like when it graduated. That tests two things I wrote down before there was new data
(paper/predictions_second_crash.md): the crash radar rings on the curve for coins that get emptied later, and they look healthier than the others.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from streams.graduates import GONE, GONE_WITHIN_S, RANG, WATCH_S, WINDOW, effective

NORMAL_SOL = 40.0  # a pool that starts with less is no normal graduation (those start with 67 SOL or more)
FEE, TX, BET = 0.012, 0.0005, 0.1
LEAST = 200  # graduates before a verdict means anything
LEAST_RIDES = 100  # and so many that the radar had rung for
SINCE = 1_798_268_400  # December 26, 2026, midnight in Mountain Time: only coins that graduated after the predictions were written count
LEAVE = 4.0  # minutes after graduation, before the window opens
MINUTES = 15
LONG_ENOUGH = 12.0  # minutes a coin must have been watched to count as not emptied
SIGNS = (("radar_highest", 1, "the radar's highest chance on the curve"), ("wallets", 1, "how many wallets traded it"), ("top10_pct", -1, "how little the ten largest holders own"),
         ("buy_sol", -1, "how small the purchases are"))  # +1: more of it means danger

Pool = dict[str, Any]


def pools(rows: list[tuple[str, float, float, float]]) -> list[Pool]:
    """(coin, seconds after graduation, base, quote) of every look, as one path per coin with a normal pool that was seen from the start."""
    seen: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for mint, t, base, quote in rows:
        if base > 0 and quote > 0:
            seen[mint].append((float(t), float(base) / 1e6, float(quote) / 1e9))
    out = []
    for mint, path in seen.items():
        t, base, quote = np.array(sorted(path)).T
        if t[0] > 90 or quote[0] < NORMAL_SOL:
            continue
        lost = np.flatnonzero((quote[1:] < (1 - GONE) * quote[:-1]) & (np.diff(t) <= GONE_WITHIN_S))
        out.append({"mint": mint, "t": t, "base": base, "quote": quote, "gone": float(t[lost[0] + 1]) / 60 if len(lost) else None, "until": float(t[-1]) / 60})
    return out


def from_database(path: Path) -> list[Pool]:
    """Only coins whose 20 minutes are over. One that is still being watched could change a verdict that has already been given."""
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        last = db.execute("SELECT max(ts) FROM grad_samples").fetchone()[0] or 0.0
        coins = pools(db.execute("SELECT mint, t_rel, base_reserve, quote_reserve FROM grad_samples WHERE grad_ts BETWEEN ? AND ? ORDER BY grad_ts, mint, t_rel", (SINCE, last - WATCH_S)).fetchall())
        known = dict(db.execute("SELECT mint, facts FROM grad_facts").fetchall()) if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'grad_facts'").fetchone() else {}
        for p in coins:
            p["facts"] = json.loads(known[p["mint"]]) if p["mint"] in known else {}
        return coins
    except sqlite3.OperationalError:
        return []  # an old database without the table
    finally:
        db.close()


def from_file(path: Path) -> list[Pool]:
    """The graduates of the recordings, as they are in the repository: numbered, without addresses."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    coins = pools([(f"{k:03}", t, base * 1e6, quote * 1e9) for k, c in enumerate(stored) for t, base, quote in c["looks"]])
    for p in coins:
        highest = stored[int(p["mint"])]["radar_highest"]
        p["facts"] = {} if highest is None else {"radar_highest": highest}
    return coins


def from_recordings(folder: Path, every: float = 30.0) -> list[Pool]:
    """The recordings have every trade of a pool. Looked at only every 30 seconds, like the bot does."""
    trades: dict[str, dict[float, tuple[float, float]]] = defaultdict(dict)
    start: dict[str, float] = {}
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'pool_trades'").fetchone():
            start.update(db.execute("SELECT mint, ts FROM completed").fetchall())
            for mint, ts, base, quote in db.execute("SELECT mint, ts, pool_base, pool_quote FROM pool_trades ORDER BY slot, rowid"):
                if mint in start and ts - start[mint] >= -5:
                    trades[mint][max(0.0, ts - start[mint])] = (base, quote)
        db.close()
    rows = []
    for mint, path_ in trades.items():
        times = np.array(sorted(path_))
        for at in np.arange(times[0], times[-1] + every, every):
            rows.append((mint, float(at), *path_[times[np.searchsorted(times, at, "right") - 1]]))
    return pools(rows)


def hold(p: Pool, start: float, end: float) -> float | None:
    """The result in % of buying at minute ``start`` and selling at minute ``end``, with all fees."""
    if p["until"] < end - 0.6:
        return None
    i, j = (int(np.searchsorted(p["t"], 60 * m, "right")) - 1 for m in (start, end))
    if i < 0:
        return None
    net, (then, now) = BET * (1 - FEE), (effective(p["quote"][0], p["base"][0], p["base"][k]) for k in (i, j))
    tokens = net * p["base"][i] / (then + net)
    back = min(tokens * (now + net) / p["base"][j], p["quote"][j])  # our own SOL is still in the pool, so an unchanged price gives it back
    return float(100 * ((back * (1 - FEE) - TX) / (BET + TX) - 1))


def rides(coins: list[Pool]) -> dict[str, Any]:
    """Buying at the first look after graduation and leaving before the window opens: coins the radar had rung for, and all others. Only the first ones, so
    nobody can wait for a better day."""
    out: dict[str, Any] = {}
    for name, rang in (("rang", True), ("silent", False)):
        mine = [p for p in coins if p.get("facts", {}).get("radar_highest") is not None and (p["facts"]["radar_highest"] > RANG) == rang and p["t"][0] < 60]
        values = [r for p in mine if (r := hold(p, p["t"][0] / 60, LEAVE)) is not None]
        values = values[:LEAST_RIDES]
        if len(values) >= 5:
            out[name] = {**average(values), "median": float(np.median(values)), "won": float(np.mean(np.array(values) > 0)), "without_best": float(np.sort(values)[:-1].mean())}
    return out


def average(values: list[float]) -> dict[str, float]:
    x, rng = np.array(values), np.random.default_rng(0)
    means = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return {"n": len(x), "mean": float(x.mean()), "low": float(np.percentile(means, 2.5)), "high": float(np.percentile(means, 97.5))}


def score(danger: np.ndarray, emptied: np.ndarray) -> float:
    """The chance that a coin that gets emptied has more of it than one that does not (0.5 is guessing)."""
    a, b = danger[emptied], danger[~emptied]
    return float(((a[:, None] > b).mean() + (a[:, None] >= b).mean()) / 2)


def signs(coins: list[Pool]) -> dict[str, Any]:
    """Could one have known at graduation? Only coins whose end is known (emptied, or watched long enough), and only those with a life before it: more than
    half of all graduates never had one, because their creator bought the whole curve at once."""
    out: dict[str, Any] = {}
    ended = [p for p in coins if p.get("facts", {}).get("radar_highest") is not None and ((p["gone"] or 99) <= MINUTES or (p["gone"] is None and p["until"] >= LONG_ENOUGH))]
    for name, side, _ in SIGNS:
        have = [p for p in ended if p["facts"].get(name) is not None]
        emptied = np.array([p["gone"] is not None for p in have])
        if emptied.sum() < 5 or (~emptied).sum() < 5:
            continue
        danger, rng = side * np.array([p["facts"][name] for p in have], float), np.random.default_rng(0)
        real = score(danger, emptied)
        luck = float(np.mean([score(danger, rng.permutation(emptied)) >= real for _ in range(2000)]))
        out[name] = {"score": real, "luck": luck, "coins": len(have), "emptied": int(emptied.sum())}
        if name == "radar_highest":
            out[name] |= {"rang_emptied": int((emptied & (danger > RANG)).sum()), "rang_other": int((~emptied & (danger > RANG)).sum())}
    return out


def judge(everything: list[Pool], most: int = LEAST) -> dict[str, Any] | None:
    """About the first ``most`` coins, in the order in which they graduated."""
    if len(everything) < 20:
        return None
    coins = everything[:most]
    end = np.array([p["gone"] if p["gone"] is not None else p["until"] for p in coins])
    gone = np.array([p["gone"] if p["gone"] is not None else np.inf for p in coins])
    # a coin counts in every minute that it was still being watched and not yet empty
    minutes = [{"minute": m, "watched": int((end > m).sum()), "emptied": int(((gone > m) & (gone <= m + 1)).sum())} for m in range(MINUTES)]
    time_in = float((np.clip(end, *WINDOW) - WINDOW[0]).sum())
    time_out = float(np.minimum(end, MINUTES).sum()) - time_in
    n_in, n_out = int(((gone > WINDOW[0]) & (gone <= WINDOW[1])).sum()), int(((gone <= WINDOW[0]) | ((gone > WINDOW[1]) & (gone <= MINUTES))).sum())
    from scipy.stats import binomtest

    share = time_in / (time_in + time_out)  # if every minute was equally dangerous, this share of the crashes would fall into the window
    result = {"coins": len(coins), "emptied": n_in + n_out, "minutes": minutes, "in": n_in, "out": n_out, "expected": share,
              "luck": float(binomtest(n_in, n_in + n_out, share, alternative="greater").pvalue) if n_in + n_out else 1.0}
    for name, a, b in (("before", 0.5, 4.0), ("through", 3.0, 9.0)):
        values = [r for p in coins if (r := hold(p, a, b)) is not None]
        if len(values) >= 10:
            result[name] = {**average(values), "without_best": float(np.sort(values)[:-1].mean())}
    return result | {"signs": signs(coins), "rides": rides(everything), "later": len(everything) - len(coins)}


def words(r: dict[str, Any] | None, coins: int = 0) -> str:
    if r is None:
        return f"{coins} graduated coins with a normal pool so far. It takes 20 to say anything and {LEAST} to mean something."
    lines = [f"{'The first ' if r.get('later') else ''}{r['coins']} graduated coins with a normal pool, {r['emptied']} of them emptied within {MINUTES} minutes ({r['emptied'] / r['coins']:.0%}).", "",
             "  minutes after graduation   coins watched   emptied"]
    for m in r["minutes"]:
        if m["watched"]:
            lines.append(f"  {m['minute']:>10} to {m['minute'] + 1:<13}{m['watched']:>13}{m['emptied']:>10}  {'#' * m['emptied']}")
    lines += ["", f"The window from the recordings, minute {WINDOW[0]:g} to {WINDOW[1]:g}: {r['in']} of {r['in'] + r['out']} crashes. If every minute was equally dangerous it would be {r['expected']:.0%} of them. Luck puts that many there in {r['luck']:.1%} of all cases."]
    for name, text in (("before", "Buying after 30 seconds and leaving at minute 4"), ("through", "Holding from minute 3 to minute 9")):
        if name in r:
            lines.append(f"{text}: {r[name]['mean']:+.1f}% on average (95% range {r[name]['low']:+.0f} to {r[name]['high']:+.0f}, {r[name]['n']} coins, all fees), {r[name]['without_best']:+.1f}% without the best coin.")
    if r.get("signs"):
        lines += ["", "Could one have known when it graduated? (0.5 is guessing, 1 is perfect)"]
        lines += [f"  {r['signs'][name]['score']:.2f}  {text} ({r['signs'][name]['coins']} coins, luck gets that far in {r['signs'][name]['luck']:.1%} of all cases)" for name, _, text in SIGNS if name in r["signs"]]
        if (radar := r["signs"].get("radar_highest")) is not None:
            lines.append(f"  The radar had rung for {radar['rang_emptied']} of {radar['emptied']} coins that were emptied and {radar['rang_other']} of {radar['coins'] - radar['emptied']} others.")
    if r.get("rides"):
        lines += ["", f"Buying right after graduation and leaving at minute {LEAVE:g}, all fees:"]
        for name, text in (("rang", "coins the radar had rung for"), ("silent", "all others")):
            if name in r["rides"]:
                x = r["rides"][name]
                lines.append(f"  {text:30}{x['n']:>5}: {x['mean']:+6.1f}% on average (95% range {x['low']:+.0f} to {x['high']:+.0f}), median {x['median']:+.1f}%, won {x['won']:.0%}, {x['without_best']:+.1f}% without the best")
        if (x := r["rides"].get("rang")) is not None:
            lines.append("  " + (f"Too early: {x['n']} of {LEAST_RIDES} rides." if x["n"] < LEAST_RIDES else "This one pays on new coins too, at least on paper." if x["low"] > 0 and x["without_best"] > 0 else
                                 "It does not surely pay. The ten coins it came from were luck."))
    if r["coins"] < LEAST:
        verdict = f"Too early: {r['coins']} of {LEAST} coins."
    elif r["luck"] < 0.01:
        verdict = "The window is real on these coins: that many crashes in it would be luck in less than 1 of 100 cases."
    else:
        verdict = "The window from the recordings does not show up here. It was probably one group on one morning."
    return "\n".join([*lines, "", verdict])


def main() -> int:
    if len(sys.argv) > 1:
        given = Path(sys.argv[1])
        coins = from_recordings(given) if given.is_dir() else from_file(given)
        if given.is_dir() or given.name == "graduates.json":
            print("The coins of the recordings. Everything was found in them, so they can't prove it.\n")
        else:  # a finished group that nobody is adding to, so there's no reason to stop at the first ones
            print(words(judge(coins, len(coins)), len(coins)))
            return 0
    else:
        from config import get_settings

        path = Path(get_settings().db_path)
        coins = from_database(path) if path.exists() else []
    print(words(judge(coins), len(coins)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
