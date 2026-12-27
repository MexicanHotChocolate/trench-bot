"""Tests everything on a day nobody has looked at.  python -m tools.new_day FOLDER  (10 to 15 minutes)

FOLDER is one day from pumpdata.fun, unzipped as it came (tools/past_day.py says where to get one). It checks the eight predictions from
paper/predictions_december_26.md and number 9 from predictions_december_26_more.md: the two crash radars, the second crash after graduation, and the AI pilot.
Nothing gets trained or chosen here, all of it is used as it is in the repository. Only the pilot also shows what it would do if it could learn during that day, like in the running bot.

The numbers go into FOLDER/result.json. The trades themselves stay where they are, because the archive's license doesn't allow to publish them.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many processes side by side, one core each

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from pilot.earn import earned
from pilot.look import SENSES
from pilot.past import LOOKS_AT, START, STEP, score, shipped
from pilot.train import SETTINGS, prepare, unpack, walk
from radar.collect import read
from radar.events import SLOT_S
from radar.guarantee import LEAST
from radar.page import PAPER
from radar.predict import Radar
from radar.train import ranking
from radar.train import unpack as radar_coins
from radar.watch import AGAIN
from tools import past_day
from tools.after_report import from_file, judge

AFTER = (15, 30, 60)
OTHERS, LIVES = 4000, 600  # so many normal coins are enough for the score, and for the alarm, which has to look at them all their lives
WORKERS = max(2, min(12, (os.cpu_count() or 4) - 2))
Row = dict[str, Any]


def convert(folder: Path) -> None:
    """The two slow steps at the same time, each only if it hasn't been done."""
    jobs = [w for w, done in (("coins", any((folder / "coins").glob("coins_*.npz"))), ("graduates", (folder / "graduates.json").exists())) if not done]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(_convert, [(str(folder), w) for w in jobs]))


def _convert(job: tuple[str, str]) -> None:
    folder, what = job
    if what == "coins":
        past_day.save_coins(Path(folder))
    else:
        past_day.save_graduates(Path(folder), Path(folder) / "graduates.json")


def _look(job: list[tuple[np.ndarray, bool]]) -> list[Row]:
    """What the old radar and both together say about some coins: after a few trades, and if the coin should be watched all its life, when the alarm rings."""
    old, both, out = Radar.load(PAPER), Radar.load(), []
    for raw, whole in job:
        row: Row = {name: [radar.chance(raw[:n]) if len(raw) >= n else None for n in AFTER] for name, radar in (("old", old), ("both", both))}
        for name, radar in (("old", old), ("both", both)) if whole and len(raw) >= LEAST else ():
            at, chance = radar.life(raw, AGAIN)
            rang = np.flatnonzero(chance > radar.alarm)
            row[f"{name} rang"] = float(raw[-1, 6] - raw[at[rang[0]] - 1, 6]) * SLOT_S if len(rang) else None
        out.append(row)
    return out


def radar_part(folder: Path) -> Row:
    coins, rng = radar_coins(read(sorted((folder / "coins").glob("coins_*.npz")))), np.random.default_rng(0)
    crashed, normal = [c for c in coins if c["crash"]], [c for c in coins if not c["crash"] and len(c["raw"]) >= LEAST]
    normal = [normal[i] for i in rng.permutation(len(normal))[:OTHERS]]
    chosen = [(c["raw"], True) for c in crashed] + [(c["raw"], k < LIVES) for k, c in enumerate(normal)]
    order = np.argsort([-len(raw) * whole for raw, whole in chosen], kind="stable")
    rows: list[Row] = [{}] * len(chosen)
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, part in enumerate(pool.map(_look, [[chosen[i] for i in order[k::WORKERS]] for k in range(WORKERS)])):
            for i, row in zip(order[k::WORKERS], part, strict=True):
                rows[i] = row
    crash = np.r_[np.ones(len(crashed), bool), np.zeros(len(normal), bool)]
    return {"crashes": len(crashed), "coins": len(coins), **{name: _radar(name, rows, crash) for name in ("old", "both")}}


def _radar(name: str, rows: list[Row], crash: np.ndarray) -> Row:
    scores = {}
    for j, n in enumerate(AFTER):
        have = np.array([r[name][j] is not None for r in rows])
        scores[str(n)] = round(ranking(crash[have], np.array([r[name][j] for r, h in zip(rows, have, strict=True) if h])), 3)
    rang = [(bool(c), r[f"{name} rang"]) for c, r in zip(crash, rows, strict=True) if f"{name} rang" in r]
    early, false = [s for c, s in rang if c and s is not None], [s is not None for c, s in rang if not c]
    return {"after": scores, "mean": round(float(np.mean(list(scores.values()))), 3), "caught": round(len(early) / max(1, sum(c for c, _ in rang)), 3), "seconds": round(float(np.median(early)), 0) if early else None,
            "false": round(float(np.mean(false)), 3)}


def second_crash_part(folder: Path) -> Row:
    coins = from_file(folder / "graduates.json")
    whole, first = judge(coins, len(coins)), judge(coins)
    if whole is None or first is None:
        return {"graduates": len(coins)}
    return {"graduates": len(coins), "emptied": whole["emptied"], "through": {k: round(whole["through"][k], 1) for k in ("mean", "low", "high")},
            "clock": {"in": whole["in"], "of": whole["emptied"], "expected": round(whole["expected"], 3), "luck": whole["luck"]}, "clock_first_200": {"in": first["in"], "of": first["emptied"], "luck": first["luck"]}}


def pilot_part(folder: Path) -> Row:
    day = prepare(unpack(read(sorted((folder / "coins").glob("coins_*.npz")))), None)
    out: Row = {"coins": len(day), "random": round(float(np.mean([c["y"].mean() for c in day])), 1), "ships": shipped(day)}
    if len(day) > START + STEP:
        out["during"] = score(*walk(day, SENSES[LOOKS_AT], SETTINGS, start=START, step=STEP))
    return out


def verdicts(r: Row) -> list[tuple[str, bool | None, str]]:
    """(what I predicted, was it right, what came out). None if there was too little to tell."""
    old, both, crash, ai = r["radar"]["old"], r["radar"]["both"], r["second crash"], r["pilot"]
    share = crash["emptied"] / crash["graduates"] if "emptied" in crash else None
    ships, during = ai["ships"].get("average"), ai.get("during", {}).get("average")
    results = np.array(ai["ships"].get("results", []), float)
    bets = results[earned(results)] if len(results) else results
    return [
        ("1. Both radars together get at least 0.85", both["mean"] >= 0.85, f"{both['mean']:.3f}"),
        ("2. They're at most 0.02 worse than the old one alone", round(old["mean"] - both["mean"], 3) <= 0.02, f"{both['mean']:.3f}, the old one {old['mean']:.3f}"),
        ("3. The alarm rings in 65% of the crashes or more, and in 10% of the others or less", both["caught"] >= 0.65 and both["false"] <= 0.10, f"{both['caught']:.0%} and {both['false']:.0%} (the old one {old['caught']:.0%} and {old['false']:.0%})"),
        ("4. 15% to 45% of the graduates get emptied within 15 minutes", None if share is None else 0.15 <= share <= 0.45, "too few" if share is None else f"{share:.0%} of {crash['graduates']}"),
        ("5. Holding from minute 3 to 9 loses at least 5%", None if share is None else crash["through"]["mean"] <= -5, "too few" if share is None else f"{crash['through']['mean']:+.1f}% ({crash['through']['low']:+.0f} to {crash['through']['high']:+.0f})"),
        ("6. The AI that ships loses money, but less than 15%", None if ships is None else -15 < ships < 0, "too few" if ships is None else f"{ships:+.1f}% ({ai['ships']['low']:+.0f} to {ai['ships']['high']:+.0f}, {ai['ships']['trades']} purchases)"),
        ("7. If it learns during that day it's between -8% and +3%", None if during is None else -8 <= during <= 3, "too few" if during is None else f"{during:+.1f}% ({ai['during']['low']:+.0f} to {ai['during']['high']:+.0f}, {ai['during']['trades']} purchases)"),
        ("8. A random moment loses 8% to 13%", -13 <= ai["random"] <= -8, f"{ai['random']:+.1f}%"),
        ("9. If the AI has to earn its bets, it bets on 1 in 5 purchases or less and loses at most 2 bets", None if len(results) < 2 else len(bets) <= len(results) / 5 and bets.sum() >= -200, "too few" if len(results) < 2 else f"{len(bets)} of {len(results)}, {bets.sum() / 100:+.1f} bets")]


def tell(r: Row) -> str:
    lines = [f"{r['day']}: {r['radar']['coins']:,} coins, {r['radar']['crashes']} of them crashed, {r['second crash']['graduates']} graduated", ""]
    lines += [f"{'  -     ' if right is None else 'RIGHT   ' if right else 'WRONG   '}{claim}: {seen}" for claim, right, seen in verdicts(r)]
    if "clock" in r["second crash"]:
        whole, first = r["second crash"]["clock"], r["second crash"]["clock_first_200"]
        lines += ["", f"The clock (minute 4.5 to 8): {whole['in']} of {whole['of']} crashes, {whole['expected']:.0%} would be chance (luck {whole['luck']:.2%}). Only the first 200 coins: {first['in']} of {first['of']} (luck {first['luck']:.1%})."]
    if r["day"] == "2026-10-15":
        lines += ["", "Careful: the second radar has learned most of this day, so 1 to 3 mean nothing here."]
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    folder, began = Path(sys.argv[1]), time.time()
    convert(folder)
    first = radar_coins(read(sorted((folder / "coins").glob("coins_*.npz"))[:1]))[0]["start"]
    print(f"the coins are ready after {time.time() - began:.0f} s, now the tests", flush=True)
    with ProcessPoolExecutor(2) as pool:
        pilot, crash = pool.submit(pilot_part, folder), pool.submit(second_crash_part, folder)
        result: Row = {"day": time.strftime("%Y-%m-%d", time.gmtime(first + 43_200)), "radar": radar_part(folder)}
        print(f"the radars are done after {time.time() - began:.0f} s, the AI pilot is still learning", flush=True)
        result |= {"second crash": crash.result(), "pilot": pilot.result()}
    (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{tell(result)}\n\nafter {time.time() - began:.0f} s, saved in {folder / 'result.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
