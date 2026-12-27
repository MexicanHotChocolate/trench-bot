"""tools/new_day.py: it judges a day exactly by what was written down before. Called by tests/offline_checks.py."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

import numpy as np

from radar.predict import Radar
from radar.train import never_seen
from tools import new_day as nd

Check = Callable[[str, bool], None]


def check_new_day(check: Check) -> None:
    good = {"day": "2026-12-26", "radar": {"coins": 9000, "crashes": 300, "old": {"mean": 0.9, "caught": 0.7, "false": 0.05}, "both": {"mean": 0.88, "caught": 0.65, "false": 0.1}},
            "second crash": {"graduates": 400, "emptied": 60, "through": {"mean": -5.0, "low": -9.0, "high": -1.0}, "clock": {"in": 30, "of": 60, "expected": 0.24, "luck": 0.001}, "clock_first_200": {"in": 9, "of": 28, "luck": 0.2}},
            "pilot": {"random": -13.0, "ships": {"average": -14.9, "low": -20.0, "high": -9.0, "trades": 100, "results": [-14.9] * 100}, "during": {"average": 3.0, "low": -2.0, "high": 8.0, "trades": 90}}}
    bad = copy.deepcopy(good)
    bad["radar"]["both"] |= {"mean": 0.849, "false": 0.11}
    bad["radar"]["old"]["mean"] = 0.87
    bad["second crash"] |= {"emptied": 59, "through": {"mean": -4.9, "low": -9.0, "high": 1.0}}
    bad["pilot"] = {"random": -7.9, "ships": {"average": 0.1, "low": -9.0, "high": 9.0, "trades": 50, "results": [30.0] * 25 + [-29.8] * 25}, "during": {"average": 3.1, "low": -9.0, "high": 9.0, "trades": 50}}
    few = copy.deepcopy(good) | {"second crash": {"graduates": 12}}
    few["pilot"] = {"random": -9.0, "ships": {"trades": 1}}
    said = [[right for _, right, _ in nd.verdicts(r)] for r in (good, bad, few)]
    check("new day: right at the limit is still right, a bit behind it is wrong, and with too few coins there's no verdict", said == [[True] * 9, [False] * 9, [True, True, True, None, None, None, None, True, None]])
    paper = Path(__file__).resolve().parents[1] / "paper"
    page, more = ((paper / f"predictions_december_26{name}.md").read_text(encoding="utf-8") for name in ("", "_more"))
    check("new day: the limits are the ones that were written down before", all(t in page for t in ("at least 0.85", "at most 0.02 worse", "at least 65% of the crashes, and in at most 10%", "Between 15% and 45%", "loses at least 5%", "below 0%, but above -15%", "between -8% and +3%", "between 8% and 13%")) and "at most one in five of its purchases, and loses at most 2 bets" in more)
    check("new day: the answer is said in words", nd.tell(good).count("RIGHT") == 9 and nd.tell(bad).count("WRONG") == 9 and "15% of 400" in nd.tell(good) and "Careful" not in nd.tell(good) and "too few" in nd.tell(few))

    coins = [c for c in never_seen()["the end of October 15"] if 60 <= len(c["raw"]) < 200]
    some = [c for c in coins if c["crash"]][:4] + [c for c in coins if not c["crash"]][:4]
    rows = nd._look([(c["raw"], True) for c in some])
    radar, crash = Radar.load(), np.array([c["crash"] for c in some])
    first = [radar.life(c["raw"], nd.AGAIN) for c in some]
    seconds = [None if not (chance > radar.alarm).any() else (c["raw"][-1, 6] - c["raw"][at[np.argmax(chance > radar.alarm)] - 1, 6]) * nd.SLOT_S for c, (at, chance) in zip(some, first, strict=True)]
    r = nd._radar("both", rows, crash)
    check("new day: it asks the radars like the bot does, and counts the time from the first alarm to the crash", all(row["both"] == [radar.chance(c["raw"][:n]) for n in nd.AFTER] for row, c in zip(rows, some, strict=True))
          and [row["both rang"] for row in rows] == seconds and r["caught"] == sum(s is not None for s in seconds[:4]) / 4 and r["false"] == sum(s is not None for s in seconds[4:]) / 4)
