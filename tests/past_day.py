"""tools/past_day.py: a day from the blockchain becomes the same coins the bot would have heard itself. Called by tests/offline_checks.py."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from pilot import grow
from pilot.look import NAMES, SEEN
from pilot.memory import NAMES as MEMORY
from pilot.train import prepare, unpack
from radar import grow as radar_grow
from radar.collect import pack, read
from tools import past_day as pd

Check = Callable[[str, bool], None]
STEP = 5  # blocks between two trades


def _trades(coins: list[list[tuple[int, bool, float]]], starts: list[int], units: list[float]) -> pd.Trades:
    """Every coin is a list of (wallet, buys?, SOL, blocks until it). The curve is calculated like the program does it."""
    rows = []
    for coin, (deals, start, power) in enumerate(zip(coins, starts, units, strict=True)):
        v_sol, slot, held = pd.START, 1000 + round(start / pd.SLOT_S), {}
        for n, (who, buy, sol, *wait) in enumerate(deals):
            slot += (wait[0] if wait else STEP) if n else 0
            before = pd.CURVE / v_sol
            if buy:
                v_sol += sol * 1e9
                amount = before - pd.CURVE / v_sol
                held[who] = held.get(who, 0) + amount
            else:
                amount = held[who] * sol  # here it's the share that gets sold
                held[who] -= amount
                after = pd.CURVE / (before + amount)
                sol, v_sol = (v_sol - after) / 1e9, after
            rows.append((1_000_000 + int((slot - 1000) * pd.SLOT_S), slot, coin, who, buy, sol * 1e9, amount, v_sol, pd.CURVE / v_sol, v_sol - pd.START, power if n == 0 else 80_000))
    rows.sort(key=lambda r: r[1])
    return pd.Trades(*(np.array(c) for c in zip(*rows, strict=True)))


def check_past_day(check: Check) -> None:
    crowd = [(100 + i, True, 0.5) for i in range(20)]
    normal = [(1, True, 2.0), *crowd, (1, False, 1.0), (100, False, 0.5), (100, True, 0.2)]
    crowded = [(2, True, 10.0), *[(200 + i, True, 1.0) for i in range(35)], *[(200 + i, False, 1.0, STEP if i == 0 else 0) for i in range(35)], (3, True, 1.0)]
    asleep = [(4, True, 1.0), *crowd, (5, True, 1.0, 3000), (6, True, 1.0)]
    t = _trades([normal, crowded, asleep, normal[:5]], [0, 40, 80, 90], [200_000, 200_000, 60_000, 200_000])
    found = {int(t.coin[own[0]]): (own, c) for own, c in pd.coins_of(t)}
    a, b, c = (found[k][1] for k in range(3))
    check("past day: too few trades are no coin, and a coin nobody touched for five minutes was over", set(found) == {0, 1, 2} and (a["trades"], b["trades"], c["trades"]) == (24, 71, 21))
    check("past day: the first buyer is the creator if that transaction was a launch, otherwise nobody is", a["wallet"][0] == 0 and a["creator"] == 1 and c["creator"] is None and c["wallet"][0] == 1 and (a["wallet"][21], a["part"][21], a["sol"][21] < 0) == (0, 1000, True))
    check("past day: 35 wallets that sell in one block are a crash, and nobody looks at the coin after that", b["crash"] and (b["before"], b["crew"]) == (36, 35) and b["asked_at"].max() <= 36 and not a["crash"])
    far = 100 * 12e9 / (12e9 + (pd.CURVE / 42e9 - pd.SET_ASIDE) * 42e9 / pd.SET_ASIDE)
    check("past day: the curve is as full as the bot would say", abs(a["progress"][20] / 100 - pd.progress(np.array([42e9]), np.array([pd.CURVE / 42e9]), np.array([12e9]))[0]) < 0.02 and abs(a["progress"][20] / 100 - far) < 0.02)
    told = _trades([normal, asleep], [0, 80], [200_000, 60_000])
    told.made = {0: (100, 997), 1: (4, int(told.slot[told.coin == 1][0]))}  # somebody else launched the first one, three blocks before
    d, e = (c for _, c in pd.coins_of(told))
    check("past day: if the files say who launched a coin, nobody has to guess", (d["creator"], d["wallet"][0], d["wallet"][1], d["gap"][0]) == (100, 1, 0, 3) and (e["creator"], e["wallet"][0], e["gap"][0]) == (4, 0, 0))
    old = _trades([normal], [0], [200_000])
    old.v_sol += 5e9
    check("past day: a coin from the day before is left out", not list(pd.coins_of(old)))

    path = pd.looks(np.array([0, 10, 40, 41, 100]), np.array([9.0, 8, 7, 6, 5]), np.array([80.0, 81, 82, 83, 84]))
    check("past day: a pool gets looked at every 30 seconds, and the next trade says what was in it then", path == [[0, 9, 80.0], [30, 7, 82.0], [60, 5, 84.0], [90, 5, 84.0]])

    coins = [found[k] for k in range(3)]
    pd.remember(t, coins)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        file = Path(tmp) / "2026-10-15" / "coins" / "coins_000.npz"
        file.parent.mkdir(parents=True)
        np.savez_compressed(file, **pack([c for _, c in coins]))
        ready = prepare(unpack(read([file])), None)
        mine, more = len(grow.known(Path(tmp) / "nothing")), len(grow.known(Path(tmp)))
        learned = radar_grow.known(Path(tmp))
    check("past day: the bot learns from it too, as soon as it's there", more == mine + 3)
    late = [c for c in learned if c["start"] < 2_000_000]
    check("past day: the radar as well, and it doesn't stumble over the missing app", len(late) == 3 and sum(c["crash"] for c in late) == 1 and all((c["ids"][:, 9] == 0).all() for c in late) and max(c["crew"].sum() for c in late) == 35)
    home = Path(__file__).resolve().parents[1]
    r = json.loads((home / "paper" / "results" / "october.json").read_text(encoding="utf-8"))
    text, readme = ((home / n).read_text(encoding="utf-8") for n in ("paper/results.md", "docs/findings.md"))
    lines = [f"| {n} trades | {r['december'][n]['score']:.2f} | {r['december_no_app'][n]['score']:.2f} | {r['october'][n]['score']:.2f} | {r['october'][n]['launch_buy_alone']:.2f} |" for n in ("8", "15", "30", "60")]
    check("past day: the pages say what the radar really got in October", all(line in text for line in lines) and f"with {r['october']['all_crashes']} crashes, and there the 0.95 was **only {r['october']['15']['score']:.2f}**" in readme and f"in {r['october']['coins']:,} coins" in text)
    x = np.concatenate([c["x"] for c in ready])
    held = x[:, NAMES.index("creator still holds")]
    check("past day: the pilot can learn from it, and what nobody wrote down stays unknown", len(ready) == 3 and np.isnan(x[:, NAMES.index("share from apps")]).all() and np.isnan(x[:, SEEN:SEEN + 2]).all() and np.isfinite(x[:, :5]).all() and x.shape[1] == SEEN + 2 + len(MEMORY))
    first = ready[0]
    check("past day: the memory only knows what was true at that moment", held[0] > 0.1 and first["x"][-1, NAMES.index("creator still holds")] == 0.0 and len(first["at"]) == len(coins[0][1]["asked_at"]))
