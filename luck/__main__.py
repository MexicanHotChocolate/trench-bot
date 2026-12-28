"""python -m luck TRADES.csv                is it real or luck?
python -m luck TRADES.csv --tried 30     you tried 30 versions before you had this one
python -m luck TRADES.csv --most 5       a stop makes sure that no trade can lose more than 5%
python -m luck TRADES.csv --stake 100    your file only has the profit, and 100 went into every trade"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from luck.engine import CantRead, judge, read, words


def report(j: dict[str, Any]) -> str:
    what, why = words(j)
    lines = [what.upper(), why, "", f"{j['trades']:,} trades" + (f" ({j['decisions']:,} {'decision' if j['decisions'] == 1 else 'decisions'})" if j["decisions"] < j["trades"] else "") + (f" in {j['things']:,} different coins or markets" if j["things"] > 1 else "") + f", {j['won']:.0%} of them won",
             f"  on average        {j['average']:+8.1f}%   (95% range {j['low']:+.1f} to {j['high']:+.1f})", f"  a typical one     {j['typical']:+8.1f}%", f"  without the best  {j['without_best']:+8.1f}%   (the best one made {j['best']:+,.0f}%)",
             f"  first half        {j['first_half']:+8.1f}%", f"  second half       {j['second_half']:+8.1f}%", f"  the gamblers' 1   {j['money']:8.2f}    (proof is {j['goal']:,.0f})"]
    if j["few"]:
        lines += ["", f"All of the profit comes from {j['few']} trade{'s' if j['few'] > 1 else ''}. Without {'them' if j['few'] > 1 else 'it'} there's none left."]
    if j["odd"]:
        lines += ["", "This looks off:", *(f"  - {o}" for o in j["odd"])]
    if j["trades"] >= 20:
        lines += ["", f"If the next {min(j['trades'], 1000):,} trades are like these, and every trade gets this share of the account:", f"  {'share':>6}{'typical end':>14}{'cut in half on the way':>26}"]
        lines += [f"  {f['share']:>6.0%}{f['typical']:>+13,.0f}%{f['halved']:>26.0%}" for f in j["futures"]]
    if len(j["who"]) > 1:
        need = j["goal"] * len(j["who"])
        lines += ["", f"By bot, the best ones first. With {len(j['who'])} bots one of them always looks good, so each needs {need:,.0f}:", f"  {'':20}{'trades':>8}{'average':>10}{'gamblers':>10}"]
        lines += [f"  {e['name'][:20]:20}{e['trades']:>8,}{e['average']:>+9.1f}%{e['money']:>10.2f}{'   proven' if e['money'] >= need and e['trades'] >= 20 and e['average'] > 0 else ''}" for e in j["who"][:10]]
    return "\n".join([*lines, "", "How I read the file: " + "; ".join(j["notes"])])


def main(arguments: list[str] | None = None) -> int:
    ask = argparse.ArgumentParser(prog="python -m luck", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("file", type=Path)
    ask.add_argument("--tried", type=int, default=1, help="how many versions of the strategy you tried, this one included")
    ask.add_argument("--most", type=float, default=100.0, help="what one trade can lose at most, in %% of its stake")
    ask.add_argument("--stake", type=float, help="what went into every trade, if the file doesn't say it")
    a = ask.parse_args(arguments)
    try:
        print(report(judge(read(a.file.read_text(encoding="utf-8-sig"), a.stake), a.tried, a.most)))
    except (CantRead, OSError, UnicodeDecodeError) as exc:
        print(exc if isinstance(exc, CantRead) else f"I can't open {a.file}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
