"""Did the predictions come true?  python -m paper.experiments.future

paper/predictions.md was written before any of the coins it is about existed. This script checks it on what the bot has collected since then (data/radar and
the bot's own database), with the model frozen on that day (paper/frozen.npz). The verdict is about the first 100 crashes, and there is none before that.

Don't touch frozen.npz or predictions.md or all hell breaks loose. They only prove something because they are older than the coins.
"""

from __future__ import annotations

import hashlib
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

from paper.experiments.common import shuffled
from radar.collect import read
from radar.predict import Radar
from radar.train import MOMENTS, Coin, moment, ranking, scores, unpack

HERE = Path(__file__).resolve().parents[1]
FROZEN = HERE / "frozen.npz"
SINCE = 1_798_225_200  # 2026-12-25 12:00 in Denver: only coins launched after this
ENOUGH = 100  # crashes
WAIT_S = 6 * 3600  # after the launch of the last one


def order_does_not_matter(radar: Radar, coins: list[Coin]) -> tuple[float, float]:
    """Mean score of the nets over the five moments, with the trades in their order and shuffled."""
    rng, out = np.random.default_rng(0), []
    for mixed in (False, True):
        values = []
        for _, trades, progress in MOMENTS:
            picked, at = moment(coins, trades, progress)
            truth = np.array([c["crash"] for c in picked])
            if 0 < truth.sum() < len(truth):
                values.append(ranking(truth, scores(radar.nets, [shuffled(c, n, rng) for c, n in zip(picked, at, strict=True)] if mixed else picked, at)))
        out.append(float(np.mean(values)))
    return out[0], out[1]


def wallets_in_common(database: Path, until: float) -> tuple[float, int] | None:
    """Average share of wallets two crashes have in common when they are 30 minutes to 24 hours apart, from the bot's own list of crashes."""
    from streams.crowd import unpack as wallets

    if not database.exists():
        return None
    db = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT mint, ts, wallets FROM mass_dumps WHERE ts > ? AND ts <= ?", (SINCE, until)).fetchall()
    except sqlite3.OperationalError:
        return None
    finally:
        db.close()
    crash: dict[str, tuple[float, set[bytes]]] = {}
    for mint, ts, part in rows:
        crash.setdefault(mint, (float(ts), set()))[1].update(w for w, _ in wallets(part))
    found = sorted(crash.values(), key=lambda c: c[0])
    shares = [len(a[1] & b[1]) / min(len(a[1]), len(b[1])) for i, a in enumerate(found) for b in found[:i] if 1800 < a[0] - b[0] < 86400]
    return (float(np.mean(shares)), len(shares)) if shares else None


def main() -> int:
    from config import get_settings
    from radar.watch import HOME

    print(f"frozen model {hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16]}, see paper/predictions.md")
    stored = read(sorted(HOME.glob("coins_*.npz")))
    coins = [c for c in unpack(stored) if c["start"] > SINCE] if stored else []
    ends = sorted(c["start"] for c in coins if c["crash"])
    if len(ends) < ENOUGH:
        print(f"{len(ends)} of {ENOUGH} crashes so far. No verdict before that.")
        return 0
    last = ends[ENOUGH - 1]
    if time.time() < last + WAIT_S:
        print("The 100th crash is here. The verdict comes 6 hours after its launch, when the coins of that time are over.")
        return 0
    coins = [c for c in coins if c["start"] <= last]  # exactly the first 100 crashes, so nobody can wait for a better day
    crashed, normal = [c for c in coins if c["crash"]], [c for c in coins if not c["crash"] and len(c["raw"]) >= 15]
    print(f"{len(crashed)} crashes and {len(normal)} other coins with 15 trades or more")
    radar, verdicts = Radar.load(FROZEN), []
    first = []
    for name, trades, progress in MOMENTS[:3]:
        group, at = moment(coins, trades, progress)
        truth = np.array([c["crash"] for c in group])
        first.append(ranking(truth, np.array([radar.chance(c["raw"][:n]) for c, n in zip(group, at, strict=True)])))
        print(f"   {name}: {first[-1]:.3f}")
    verdicts.append(("1. The score after 15, 30 and 60 trades is at least 0.90", min(first) >= 0.90, f"lowest {min(first):.3f}"))
    top = {bad: np.array([radar.life(c["raw"])[1].max() for c in group]) for bad, group in ((True, [c for c in crashed if len(c["raw"]) >= 15]), (False, normal))}
    false = float((top[False] > radar.alarm).mean())
    verdicts.append(("2. At most 10% of the other coins ever set off the alarm", false <= 0.10, f"{false:.1%} (the alarm itself promises {radar.meta['promise']:.0%})"))
    caught = float((top[True] > radar.alarm).mean())
    verdicts.append(("3. At least 65% of the crashes set it off in time", caught >= 0.65, f"{caught:.0%}"))
    straight, mixed = order_does_not_matter(radar, coins)
    verdicts.append(("4. Shuffling the trades costs the nets less than 0.02", straight - mixed < 0.02, f"{straight:.3f} in order, {mixed:.3f} shuffled"))
    shared = wallets_in_common(get_settings().db_path, last + WAIT_S)
    if shared:
        verdicts.append(("5. Crashes 30 minutes to a day apart share less than 1% of their wallets", shared[0] < 0.01, f"{shared[0]:.2%} over {shared[1]} pairs"))
    for claim, right, seen in verdicts:
        print(f"{'came true' if right else 'WRONG    '}  {claim}: {seen}")
    if not shared:
        print("can't be checked: 5, the bot has no list of crashes from that time")
    print(f"Proven wrong for good? Score below 0.80: {'YES' if min(first) < 0.80 else 'no'}. More than 20% false alarms: {'YES' if false > 0.20 else 'no'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
