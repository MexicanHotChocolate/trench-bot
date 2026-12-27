"""The AI has to earn bigger bets (pilot/earn.py): it never looks ahead, one lucky coin isn't enough, and what the docs say about it is what comes out. Called by tests/offline_checks.py."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from pilot import earn, reality
from pilot.account import everything, play
from pilot.model import OWN, Pilot

ROOT = Path(__file__).resolve().parent.parent
TABLE = "CREATE TABLE positions_ledger (strategy_type TEXT, mint_or_symbol TEXT, closed_ts_ms INTEGER, status TEXT, net_realized_roi_pct REAL, entry_holders_json TEXT)"


def check_earn(check: Callable[[str, bool], None]) -> None:
    good, bad = [20.0, 15.0, -10.0] * 20, [-10.0, -4.0, 6.0] * 20
    check("earn: a good record is enough, a bad one isn't, and neither are 19 coins", earn.may_bet(good) and not earn.may_bet(bad) and not earn.may_bet([50.0] * 19) and earn.may_bet([50.0] * 20) and not earn.may_bet([]))
    check("earn: one lucky coin isn't enough", np.mean([-10.0] * 29 + [600.0]) > 10 and not earn.may_bet([-10.0] * 29 + [600.0]))
    check("earn: it loses the right again when the last 50 go wrong, however good it was before", earn.may_bet(good * 5) and not earn.may_bet(good * 5 + bad))
    rng = np.random.default_rng(1)
    r = rng.normal(3, 20, 90)
    other = np.r_[r[:60], rng.normal(-40, 5, 30)]
    before, after = earn.earned(r), earn.earned(other)
    check("earn: every purchase only knows the ones before it", before[:61].tolist() == after[:61].tolist() and before.tolist() != after.tolist() and not before[:earn.LEAST].any())
    page = (ROOT / "docs" / "pilot.md").read_text(encoding="utf-8")
    lucky = float(np.mean([earn.may_bet(rng.choice([-10.0, -10.0, -10.0, 30.0], 50)) for _ in range(400)]))
    check("earn: it's a brake and no proof, and the docs say how often an AI without any edge gets through", 0.1 < lucky < 0.27 and "about one time in six" in page)

    tests = {name: np.array(t["results"], float) for name, t in everything().items()}
    allowed = {name: earn.earned(x) for name, x in tests.items()}
    rows = [f"| {len(x)} bets, {x.sum() / 100:+.1f} | {ok.sum()} bets, {x[ok].sum() / 100:+.1f} |" for (x, ok) in zip(list(tests.values())[:3], list(allowed.values())[:3], strict=True)]
    check("earn: what it would have changed is what the docs say", all(row in page for row in rows))
    october, walked = list(tests)[0], list(tests)[2]
    ends = [play(tests[n][allowed[n]], 0.33, 0.1)["end"] for n in (october, walked)]
    check("earn: ...and what it does to $20 as well", ends[0] == 0.33 and f"0.33 SOL would have become {ends[1]:.2f} instead of {play(tests[walked], 0.33, 0.1)['end']:.2f}" in page)
    _in_the_database(check)


def _in_the_database(check: Callable[[str, bool], None]) -> None:
    new = reality.since() + 5000
    said = json.dumps({"promise": 1.0})
    rows = [("pilot", f"coin{k}", new + 10 * k + bot, "CLOSED_TIME", 10.0 * bot + k, said) for k in range(60) for bot in range(3)]
    rows += [("pilot", "old", new - 9000, "CLOSED_TIME", -99.0, said), ("pilot", "never", new + 5, "REVERTED_ENTRY", -99.0, said), ("pilot", "open", None, "OPEN", 0.0, said), ("launch_ride", "coin59", new + 900, "CLOSED_SL", -99.0, said)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder, database = Path(tmp), Path(tmp) / "bot.sqlite3"
        db = sqlite3.connect(database)
        db.execute(TABLE)
        db.executemany("INSERT INTO positions_ledger VALUES (?, ?, ?, ?, ?, ?)", rows)
        db.commit()
        db.close()
        found = earn.coins(database, reality.since())
        check("earn: three bots in one coin are one result, and only the pilot's own finished trades count, oldest first", found == [10.0 + k for k in range(10, 60)])
        first = reality.update(database, folder)
        later = Pilot.load()
        later.meta["made"] = int(time.time()) + 10**6
        later.save(folder / OWN)
        again = reality.update(database, folder)
        check("pilot: what the bot trained itself doesn't start with a clean record, so the brake can work at all", first["trades"] == again["trades"] == 180 and first["earned"] == again["earned"] and again["earned"]["may_bet"])
        db = sqlite3.connect(database)
        db.executemany("INSERT INTO positions_ledger VALUES (?, ?, ?, ?, ?, ?)", [("pilot", f"late{k}", new + 10**4 + k, "CLOSED_TIME", -20.0, said) for k in range(reality.RECENT)])
        db.commit()
        db.close()
        worse = reality.update(database, folder)
        check("pilot: only the last 200 trades count, so it notices when things change", worse["trades"] == reality.RECENT and worse["average"] == -20.0 and worse["pickier"] > 0 and not worse["earned"]["may_bet"]
              and "only gets small bets" in earn.tell(worse["earned"]) and "it has 3" in earn.tell(earn.check([1.0, 2.0, 3.0])))
