"""Two models that have seen millions of charts guess where a coin goes next.  python -m big.forecast  (about ten minutes with a graphics card)

Chronos-3 (https://github.com/amazon-science/chronos-forecasting, Apache 2.0, 311 MB) learned from all kinds of number series, Kronos (big/kronos.py, MIT,
115 MB) from the candles of 45 stock exchanges. Neither gets trained on my coins. They only see the chart up to a moment, and what they guess for the next
30 seconds becomes a few more numbers for the kind of trees that my pilot uses. Do the trees know more with them than without?

I wrote this down before I saw a single result. A model helps if
  1. the trees know more with it on later coins of October 15, and the range (95%, over coins) is above zero
  2. they also know more with it on my own coins from December
  3. the same guesses dealt to the wrong moments don't do that
Otherwise it goes on the list of what didn't work.

It needs the day in data/past (tools/past_day.py), and what is in requirements-big.txt.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from big.table import DAY, trees
from pilot.look import LATE, SENSES
from pilot.train import Coin, load, prepare, unpack
from playground.engine import PER_PERCENT, SLOT_S, START_SOL
from radar.collect import read

OUT = Path(__file__).with_name("forecast.json")
KEPT = Path(__file__).resolve().parents[1] / "data" / "big" / "forecasts.npz"  # the guesses, so that the trees can be tried again without the models
CHRONOS = "amazon/chronos-3-small"
PER_COIN = 4  # moments
SECONDS = 256  # of the past, for Chronos: one price a second
CANDLE_S, MOST, LEAST = 5, 120, 6  # for Kronos: seconds per candle, and how many of them it gets to see
ROOM = (15, 30, 60, MOST)  # coins of about the same age are asked together
HOLD = 30 + round(LATE * SLOT_S)  # seconds until the pilot would have sold again, and its order is late too
FUTURES = 10  # that Kronos draws for every moment
PARTS = (0.4, 0.55, 0.7, 0.85)  # of the day: it learns from everything before and is asked about the next 15%
NAMES = {"chronos": ("bad", "typical", "good", "average"), "kronos": ("average", "typical", "worst", "share that pays")}


def line(raw: np.ndarray, at: int, step: float, many: int) -> tuple[np.ndarray, np.ndarray]:
    """Which trade was the last one at each of ``many`` points, ``step`` seconds apart and the last one right now (-1 is before the launch), and the logs of all
    prices up to now. Nothing from later comes in."""
    age = raw[:at + 1, 6] * SLOT_S
    return np.searchsorted(age, age[at] - step * np.arange(many - 1, -1, -1), "right") - 1, 2 * np.log(START_SOL + PER_PERCENT * raw[:at + 1, 5])


def seconds(raw: np.ndarray, at: int) -> np.ndarray:
    """The price of every second compared to now, NaN before the launch."""
    last, price = line(raw, at, 1.0, SECONDS)
    return np.where(last >= 0, price[last] - price[at], np.nan).astype(np.float32)


def candles(raw: np.ndarray, at: int) -> np.ndarray:
    """Open, high, low, close, volume and SOL of every five seconds. Now has the price 1. If nobody traded, it stays where it was."""
    last, price = line(raw, at, CANDLE_S, MOST + 1)
    born = int(np.argmax(last >= 0))
    last = last[max(0, born - 1):]
    level, sol = np.exp(price - price[at]), raw[:at + 1, 1]
    out = []
    for a, b in zip(last[:-1], last[1:], strict=True):
        part = level[max(a, 0):b + 1]  # the last price before it is where it opens
        out.append((part[0], part.max(), part.min(), part[-1], (sol[a + 1:b + 1] / level[a + 1:b + 1]).sum(), sol[a + 1:b + 1].sum()))
    return np.array(out, np.float32).reshape(-1, 6)


def clock(start: int, many: int) -> np.ndarray:
    """Kronos wants to know the time, but it only knows minutes. So five seconds count as five minutes, and the last candle has the real time."""
    times = [datetime.fromtimestamp(start + 300 * k, UTC) for k in range(1 - many, 1 + -(-HOLD // CANDLE_S))]
    return np.array([(t.minute, t.hour, t.weekday(), t.day, t.month) for t in times])


def batches(alike: np.ndarray, size: int) -> Iterator[np.ndarray]:
    """Which ones to ask together: never two that aren't ``alike``, and always ``size`` of them. A graphics card needs seconds to get used to a new size, so a
    batch that isn't full gets its first one again and again."""
    for kind in np.unique(alike):
        same = np.flatnonzero(alike == kind)
        for some in np.split(same, range(size, len(same), size)):
            yield np.r_[some, np.full(size - len(some), some[0])]


def ask_chronos(charts: np.ndarray, device: str, at_once: int = 256) -> np.ndarray:
    """What it thinks the price does until the sale, in %: a bad, a typical and a good case, and the average."""
    import torch
    from chronos import Chronos3Pipeline

    model, out = Chronos3Pipeline.from_pretrained(CHRONOS, device_map=device), np.empty((len(charts), 4), np.float32)
    levels = [0.1, 0.5, 0.9, *(round(0.05 * k, 2) for k in range(1, 20))]
    for some in batches(np.zeros(len(charts)), at_once):
        # cross_learning would let the coins of a batch learn from each other, also an early one from a later one
        said, _ = model.predict_quantiles(torch.tensor(charts[some][:, None]), prediction_length=HOLD, quantile_levels=levels, batch_size=at_once, cross_learning=False, clip_nonnegative=False, snap_integers=False)
        q = 100 * np.expm1(torch.stack([s[0, -1] for s in said]).float().cpu().numpy().clip(-5, 3))
        out[some] = np.c_[q[:, :3], q[:, 3:].mean(1)]
    return out


def ask_kronos(rows: Sequence[np.ndarray], times: Sequence[np.ndarray], device: str, at_once: int = 128) -> np.ndarray:
    """It draws ten futures: how they end on average and typically, the worst one, and how many end high enough to pay the fees. In %, NaN for a coin that is too young."""
    import torch

    from big import kronos

    nets, dice, ahead = kronos.load(device), torch.Generator(device).manual_seed(0), -(-HOLD // CANDLE_S)
    out, long = np.full((len(rows), 4), np.nan, np.float32), np.array([len(r) for r in rows])
    room = np.array(ROOM)[np.searchsorted(ROOM, long)]
    for some in batches(np.where(long < LEAST, 0, room), at_once):
        if long[some[0]] >= LEAST:
            have, when = (np.zeros((len(some), room[some[0]] + ahead, n), kind) for n, kind in ((6, np.float32), (5, int)))
            for k, i in enumerate(some):
                have[k, :long[i]], when[k, :long[i] + ahead] = rows[i], times[i]
            with torch.autocast(device, torch.bfloat16, enabled=device != "cpu"):  # twice as fast, and it changes less than another throw of the dice
                said = kronos.guess(nets, *(torch.tensor(v, device=device) for v in (have, long[some], when)), ahead, FUTURES, dice=dice)
            end = 100 * (said[:, :, -1, 3].float().cpu().numpy().clip(0.01, 20) - 1)
            out[some] = np.stack((end.mean(1), np.median(end, 1), end.min(1), (end > 3).mean(1)), 1)
    return out


def moments(coins: list[Coin], rng: np.random.Generator) -> dict[str, Any]:
    """Some random moments of every coin: what the pilot sees, what it should have said, and the charts up to then."""
    raws = [c["raw"] for c in coins]  # prepare() throws them away
    out: dict[str, list[Any]] = {k: [] for k in ("x", "y", "coin", "chart", "candles", "clock")}
    for i, (c, raw) in enumerate(zip(prepare(coins, None), raws, strict=True)):
        k = np.sort(rng.choice(len(c["at"]), min(PER_COIN, len(c["at"])), replace=False))
        out["x"].append(c["x"][k][:, list(SENSES["the coin and its holders"])])
        out["y"].append(c["target"][k])
        out["coin"].append(np.full(len(k), i))
        for at in c["at"][k]:
            rows = candles(raw, int(at))
            out["chart"].append(seconds(raw, int(at)))
            out["candles"].append(rows)
            out["clock"].append(clock(c["start"] + int(raw[at, 6] * SLOT_S), len(rows)))
    return {k: np.stack(v) if k == "chart" else np.concatenate(v) if k in ("x", "y", "coin") else v for k, v in out.items()}


def dealt_wrong(more: np.ndarray, coin: np.ndarray) -> np.ndarray:
    """The same guesses, but everybody gets those of some other moment from about the same time."""
    rng, out = np.random.default_rng(5), more.copy()
    for k in np.array_split(np.arange(len(more)), max(1, len(more) // 2000)):
        out[k] = more[rng.permutation(k)]
    return out


def walk(x: np.ndarray, y: np.ndarray, coin: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
    """Learns from everything before and answers the next part, four times. The parts are measured from coin ``first`` on, everything older is always known.
    Returns which moments were asked and what the trees said."""
    last, asked, said = int(coin.max()) + 1, [], []
    for part in PARTS:
        a = first + int((last - first) * part)
        test = np.flatnonzero((coin >= a) & (coin < first + int((last - first) * (part + 0.15 if part < PARTS[-1] else 1))))
        asked.append(test)
        known = ~np.isnan(x[coin < a]).all(0)  # a number nobody ever wrote down helps nobody
        said.append(trees(x[coin < a][:, known], y[coin < a], x[test][:, known]))
    return np.concatenate(asked), np.concatenate(said)


def more_known(y: np.ndarray, coin: np.ndarray, without: np.ndarray, with_it: np.ndarray, times: int = 2000) -> dict[str, float]:
    """How many percentage points more it knows with the guesses, and the range over coins."""
    _, which = np.unique(coin, return_inverse=True)
    parts = [np.bincount(which, v) for v in ((y - without) ** 2, (y - with_it) ** 2, (y - y.mean()) ** 2)]
    some = np.random.default_rng(0).integers(0, len(parts[0]), (times, len(parts[0])))
    a, b, all_ = (p[some].sum(1) for p in parts)
    low, high = np.percentile(100 * (a - b) / all_, [2.5, 97.5])
    return {"without": round(100 * (1 - parts[0].sum() / parts[2].sum()), 2), "with": round(100 * (1 - parts[1].sum() / parts[2].sum()), 2), "low": round(float(low), 2), "high": round(float(high), 2)}


def verdict(r: dict[str, dict[str, dict[str, float]]], name: str) -> bool:
    """The three rules from the top of this file."""
    october, december = (r[day][name] for day in ("October", "December"))
    return october["low"] > 0 and december["with"] > december["without"] and r["October"][name + ", dealt wrong"]["low"] <= 0


def guesses(device: str) -> dict[str, np.ndarray]:
    import torch

    days = {"o": unpack(read(sorted(DAY.glob("coins_*.npz")))), "d": load()}
    out: dict[str, np.ndarray] = {}
    for day, coins in days.items():
        began = time.time()
        m = moments(coins, np.random.default_rng(0))
        print(f"{len(m['y']):,} moments in {len(coins):,} coins, charts ready after {time.time() - began:.0f} s", flush=True)
        for name, ask in (("chronos", lambda m=m: ask_chronos(m["chart"], device)), ("kronos", lambda m=m: ask_kronos(m["candles"], m["clock"], device))):
            began = time.time()
            out[f"{day}_{name}"] = ask()
            if device != "cpu":
                getattr(torch, device).empty_cache()  # otherwise the next model has no room on the card
            print(f"  {name} answered after {time.time() - began:.0f} s", flush=True)
        out |= {f"{day}_{k}": m[k] for k in ("x", "y", "coin")}
    KEPT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(KEPT, **out)
    return out


def duel(d: dict[str, np.ndarray]) -> dict[str, dict[str, dict[str, float]]]:
    """Both days: on October 15 it learns from earlier that day, in December from all of October and everything before."""
    gap = int(d["o_coin"].max()) + 1
    sets = {"October": (*(d["o_" + k] for k in ("x", "y", "coin")), {n: d["o_" + n] for n in NAMES}, 0),
            "December": (*(np.concatenate([d["o_" + k], d["d_" + k] + (gap if k == "coin" else 0)]) for k in ("x", "y", "coin")), {n: np.concatenate([d["o_" + n], d["d_" + n]]) for n in NAMES}, gap)}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for day, (x, y, coin, said, first) in sets.items():
        asked, without = walk(x, y, coin, first)
        out[day] = {}
        for name, more in {**said, "both": np.concatenate(list(said.values()), 1)}.items():
            for how, numbers in ((name, more), (name + ", dealt wrong", dealt_wrong(more, coin))):
                out[day][how] = r = more_known(y[asked], coin[asked], without, walk(np.c_[x, numbers], y, coin, first)[1])
                print(f"{day:9}{how:22} knows {r['with']:5.2f}% instead of {r['without']:5.2f}% (range of the difference {r['low']:+.2f} to {r['high']:+.2f})", flush=True)
    return out


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--again", action="store_true", help="use the guesses from last time, only the trees learn again")
    again = parser.parse_args(arguments).again
    if again and not KEPT.exists() or not again and not any(DAY.glob("coins_*.npz")):
        print(f"There is no {KEPT if again else DAY}. Start it once without --again." if again else __doc__)
        return 1
    if again:
        with np.load(KEPT) as z:
            d = {k: z[k] for k in z.files}
    else:
        import torch

        d = guesses("xpu" if torch.xpu.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    r = duel(d)
    for name in NAMES:
        print(f"{name}: {'it helps' if verdict(r, name) else 'it does not help'}")
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
