"""The crash radar learns from more than one day. Called by tests/offline_checks.py."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from radar import grow, train
from radar.guarantee import set_alarm
from radar.page import PAPER
from radar.predict import Radar

Check = Callable[[str, bool], None]
DAY = 86_400


def _coins(day: int, crashes: int, normal: int) -> list[train.Coin]:
    """Over five hours, a crash in between now and then."""
    many = crashes + normal
    crash = np.zeros(many, bool)
    crash[np.linspace(0, many - 1, crashes).astype(int)] = True
    return [{"start": 1_700_000_000 + day * DAY + 18_000 * i // many, "crash": bool(c), "born": True} for i, c in enumerate(crash)]


def check_days(check: Check) -> None:
    big, small = _coins(0, 200, 1000), _coins(3, 20, 100)
    both = [*big, *small]
    blocks = train.cut(both)
    of = {id(c): train.block_of(c["start"], blocks) for c in both}
    share = [[np.mean([of[id(c)] == b for c in day if c["crash"]]) for b in range(train.BLOCKS)] for day in (big, small)]
    alone = [b[1:] for b in train.cut(small)]
    marks = [c["start"] for c in small if c["crash"]]
    check("radar, two days: every net leaves out a quarter of each day, so no day is ever new to a net that should know it", len(blocks) == 2 and np.allclose(share, 0.25, atol=0.03))
    check("radar, two days: a single day is cut like before, and a day with too few crashes doesn't get its own cut", alone == [[marks[len(marks) * k // 4] for k in range(1, 4)]] and len(train.cut([*small, *_coins(6, 2, 30)])) == 1)
    w = train.even([c for c in both if c["crash"]])
    rng = np.random.default_rng(0)
    crashes = [c for c in both if c["crash"]]
    drawn = train._draw(rng, crashes, w, 4000)
    check("radar, two days: a day with ten times more crashes doesn't drown the other one, and one day alone counts like before",
          w is not None and abs(np.mean([c["start"] >= small[0]["start"] for c in drawn]) - 0.5) < 0.04 and train.even(big) is None)
    x, y = rng.normal(size=(300, 2)), rng.random(300) < 0.4
    twice = np.r_[x, x[:100]], np.r_[y, y[:100]]
    check("radar, two days: a coin that counts double is the same as having it twice", np.allclose(train.logistic(*twice, 1.0), train.logistic(x, y, 1.0, np.r_[np.full(100, 2.0), np.ones(200)]), atol=1e-6))

    learned, new = train.to_learn(), train.never_seen()
    older = {(c["start"], len(c["raw"])) for c in learned}
    check("radar, two days: it's judged on the later part of both days, and nothing of that was in the training",
          list(new) == ["my newer recordings", "the end of October 15"] and [sum(c["crash"] for c in v) for v in new.values()] == [44, 140] and not any((c["start"], len(c["raw"])) in older for v in new.values() for c in v)
          and sum(c["crash"] and c["born"] for c in learned) == 323)
    radar, first = Radar.load(), Radar.load(PAPER)
    second = radar.second
    assert second is not None
    meta, two = radar.meta, second.meta
    some = [c for v in new.values() for c in v if 40 <= len(c["raw"]) < 250][::20]
    said = [[r.chance(c["raw"]) or 0.0 for c in some] for r in (first, second, radar)]
    check("radar, two days: both look at every coin and the higher warning counts, also over a whole life", np.allclose(np.max(said[:2], 0), said[2], atol=1e-6) and 0 < sum(a > b for a, b in zip(*said[:2], strict=True)) < len(some)
          and all(np.allclose(np.maximum(first.life(c["raw"])[1], second.life(c["raw"])[1]), radar.life(c["raw"])[1], atol=1e-6) for c in some[:3]) and radar.chance(some[0]["raw"][:5]) is None)
    calm = [c for c in new["my newer recordings"] if not c["crash"] and 15 <= len(c["raw"]) < 60][:24]
    check("radar, two days: the alarm is the same if three processes share the work", set_alarm(radar, calm, 0.2) == set_alarm(radar, calm, 0.2, workers=3))
    louder = [first if a > b else second for a, b in zip(*said[:2], strict=True)]
    check("radar, two days: the one that warns louder also says which wallets it means", all(radar.wallets(c["raw"], c["wallet"]) == r.wallets(c["raw"], c["wallet"]) for c, r in zip(some[:6], louder, strict=False)))
    check("radar, two days: the first one knows only December, the second one both, and they say which net skipped what", (meta["crashes"], two["crashes"]) == (43, 323)
          and two["blocks"] == train.cut(sorted((c for c in learned if c["born"]), key=lambda c: c["start"])) and meta["blocks"] == two["blocks"][1:])


def check_round(check: Check) -> None:
    """The bot's own training has to learn from every day it has. Once the test took a quarter of all crashes, and that was all of December."""
    with np.load(train.HERE / "coins.npz") as z:
        d = {k: z[k] for k in z.files}
    ends, new = np.cumsum(d["trades"]), np.flatnonzero(d["start"] >= train.SPLIT)
    part = {k: np.concatenate([v[ends[i] - d["trades"][i]:ends[i]] for i in new]) if len(v) == ends[-1] else v[new] for k, v in d.items()}
    learned: list[list[train.Coin]] = []

    def stop(coins: list[train.Coin], *_: Any, **__: Any) -> None:
        learned.append(coins)
        raise InterruptedError

    real, grow.fit = grow.fit, stop
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        np.savez(folder / "coins_1.npz", **part)
        fresh = grow.new_crashes(folder)
        try:
            grow.grow(folder, [c for c in grow.known(folder / "nowhere") if c["start"] < train.SPLIT], say=lambda _t: None)
        except InterruptedError:
            pass
        finally:
            grow.fit = real
    crashes = [c["start"] for c in learned[0] if c["crash"] and c["born"]]
    check("radar, two days: the bot's own training learns October, December and half of the new crashes, the other half is the test", fresh == 48 and sum(s < train.OCTOBER_SPLIT + DAY for s in crashes) == 420
          and sum(train.OCTOBER_SPLIT + DAY < s < train.SPLIT for s in crashes) == 43 and sum(s >= train.SPLIT for s in crashes) == 44 - 24)


def check_words(check: Check) -> None:
    """What the pages say about the two radars is what the test said."""
    home = Path(__file__).resolve().parents[1]
    r = json.loads((home / "paper" / "results" / "two_days.json").read_text(encoding="utf-8"))
    text, readme, page = ((home / n).read_text(encoding="utf-8") for n in ("paper/results.md", "docs/findings.md", "radar/README.md"))
    days, tries = ("my newer recordings", "the end of October 15"), ("alone", "together", "equally_loud")
    rows = [f"| {n} | " + " | ".join(f"{x:.3f}" for d in days for x in (r["alone"][d]["moments"][n]["old"], r["alone"][d]["moments"][n]["new"], r["equally_loud"][d]["moments"][n]["new"])) + " |" for n in r["alone"][days[0]]["moments"]]
    worse = [r[k][days[0]]["mean"]["old"] - r[k][days[0]]["mean"]["new"] for k in tries]
    kept = [r[k]["passed"] == (r[k][days[1]]["mean"]["new"] - r[k][days[1]]["mean"]["old"] >= 0.0499 and w < 0.0201) for k, w in zip(tries, worse, strict=True)]
    check("radar, two days: the pages say how all three tries ended", all(kept) and all(row in text and row in page for row in rows) and f"it's {worse[0]:.3f} worse, and I had only allowed 0.020" in text and f"That was {worse[1]:.3f} worse" in text
          and f"It's {abs(worse[2]):.3f} {'worse' if worse[2] >= 0 else 'better'} on my recordings" in text and ("equally loud [passed]" in text) == r["equally_loud"]["passed"] and not r["alone"]["passed"] and not r["together"]["passed"])
    alarm, marked = r["alarm"], r["wallets"]
    lines = ["| crashes it warned of | " + " | ".join(f"{alarm[w][d]['caught']} of {alarm[w][d]['crashes']}" for d in days for w in ("old", "together")) + " |",
             "| false alarms | " + " | ".join(f"{alarm[w][d]['false'] / alarm[w][d]['others']:.0%}" for d in days for w in ("old", "together")) + " |",
             "| marked wallets that really sold | " + " | ".join(f"{marked[w][d]['right']:.0%}" if marked[w][d]["marked"] else "it marked none" for d in days for w in ("old", "together")) + " |"]
    check("radar, two days: and how the alarm and the marked wallets do", all(line in text and line in page for line in lines) and abs(alarm["together"]["level"] - Radar.load().alarm) < 0.002)
    mine, october = (r["equally_loud"][d]["moments"]["after 15 trades"] for d in days)
    check("radar, two days: so does the main README", f"they get {october['new']:.2f} together instead of {october['old']:.2f}, and on my recordings {mine['new']:.2f} instead of {mine['old']:.2f}" in readme and f"Their alarm rings in {alarm['together'][days[1]]['caught']} of the {alarm['together'][days[1]]['crashes']} crashes there, the first one alone in {alarm['old'][days[1]]['caught']}. On my recordings it's {alarm['together'][days[0]]['caught']} of 44 instead of {alarm['old'][days[0]]['caught']}" in readme)
