"""Everything about the last days in one go: did the bot run without trouble, what did the radar see, is any bot close to proof, and how far are the
predictions?  python -m tools.home_report

It only reads. The text is also saved as data/home_report.txt, has no wallet address and no key in it, and can be sent to somebody as it is.
"""

from __future__ import annotations

import collections
import datetime
import json
import re
import sqlite3
import sys
from pathlib import Path

from config import DATA_DIR, LOG_DIR, get_settings
from tools.proof_report import bots

LINE = re.compile(r"^\S+ \S+ \S+ [\w.]+ (WARNING|ERROR|CRITICAL) (.*)")  # logging_setup.py
SECRET = re.compile(r"[1-9A-HJ-NP-Za-km-z]{32,}|(?<==)[\w-]{16,}|[A-Za-z]:\\Users\\[^\\\s]+")  # addresses, signatures, keys and your name in a path


def running(db: sqlite3.Connection) -> list[str]:
    """Hours in which the bot stored something, out of the hours since it began."""
    hours = [h for (h,) in db.execute("SELECT DISTINCT ts_ms / 3600000 FROM decisions ORDER BY 1")]
    if not hours:
        return ["The bot has not stored anything yet."]
    span = hours[-1] - hours[0] + 1
    when = datetime.datetime.fromtimestamp(hours[-1] * 3600 + 3599)
    return [f"In the last {span} hour{'s' if span > 1 else ''} it was at work in {len(hours)}. Last sign of life: {when:%B %d, %H}:xx."]


def trouble(folder: Path = LOG_DIR) -> list[str]:
    seen: dict[str, collections.Counter[str]] = {"errors": collections.Counter(), "warnings": collections.Counter()}
    for path in sorted(folder.glob("*.log*")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if m := LINE.match(line):
                seen["warnings" if m.group(1) == "WARNING" else "errors"][f"{path.name.split('.')[0]}: {re.sub(r'[0-9]+', '#', SECRET.sub('...', m.group(2)))[:140]}"] += 1
    if not seen["errors"] and not seen["warnings"]:
        return ["Nothing in the logs."]
    lines = [f"{sum(seen['errors'].values()):,} errors and {sum(seen['warnings'].values()):,} warnings in the logs. The most frequent ones:"]
    return lines + [f"{n:6} x {text}" for kind, most in (("errors", 10), ("warnings", 5)) for text, n in seen[kind].most_common(most)]


def radar() -> list[str]:
    from radar.collect import read
    from radar.grow import history, trouble
    from radar.watch import HOME

    files = sorted(HOME.glob("coins_*.npz"))
    coins = read(files[-400:]) if files else {}
    lines = [f"Coins collected: {len(coins['trades']):,}, {int(coins['crash'].sum()):,} of them crashed." if coins else "No coins collected yet."]
    try:
        alarm = json.loads((HOME / "alarm.json").read_text(encoding="utf-8"))
        lines.append(f"The alarm has {100 * float(alarm['share']):.1f}% to give away (it starts with 5%, below 0% it stays silent).")
    except (OSError, ValueError, KeyError):
        pass
    if why := trouble(HOME):
        lines.append(f"The last training stumbled: {why}")
    rounds = history(HOME)
    lines += [f"Training on {datetime.datetime.fromtimestamp(r['ts']):%B %d, %H:%M}: score {r['old']:.3f} to {r['new']:.3f}"
              + (f", warns of {r['caught'][1]:.0%} instead of {r['caught'][0]:.0%}" if "caught" in r else "") + (", the new model took over." if r["used"] else ", the old one stays.") for r in rounds[-5:]]
    return lines


def pilot(database: Path) -> list[str]:
    from pilot import earn, grow, reality
    from pilot.model import Pilot
    from radar.watch import HOME

    flies = Pilot.newest(HOME)
    lines = [f"It learned from {flies.meta['coins']:,} coins{' that the bot heard itself' if (HOME / 'pilot.npz').exists() else ' (the ones it came with)'}, and {grow.new_coins(HOME):,} new ones wait for the next round (it takes {grow.MIN_NEW}). It looks at {flies.meta.get('senses', 'the coin and the radar')}."]
    if database.exists():
        lines += [reality.tell(reality.check(reality.trades(database, reality.since()))), earn.tell(earn.check(earn.coins(database, reality.since())))]
    if why := grow.stumbled(HOME):
        lines.append(f"The last training stumbled: {why}")
    return lines + [f"Training on {datetime.datetime.fromtimestamp(r['ts']):%B %d, %H:%M}: {grow.tell(r)}" for r in grow.history(HOME)[-5:]]


def traders() -> list[str]:
    path = DATA_DIR / "traders.sqlite3"
    if not path.exists():
        return ["The trader book is still empty."]
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        many, days = db.execute("SELECT count(DISTINCT wallet), count(DISTINCT day) FROM traders").fetchone()
        good = db.execute("SELECT count(*) FROM (SELECT 1 FROM traders GROUP BY wallet HAVING sum(got) > sum(paid))").fetchone()[0]
    finally:
        db.close()
    return [f"{many:,} traders on {days} day{'s' if days != 1 else ''}, {good:,} of them in profit. Who they are and if copying pays: python -m tools.trader_report"]


def graduates(database: Path) -> list[str]:
    from tools.after_report import from_database, judge, words

    coins = from_database(database) if database.exists() else []
    return words(judge(coins), len(coins)).splitlines()


def predictions() -> list[str]:
    from paper.experiments.future import ENOUGH, SINCE
    from radar.collect import read
    from radar.watch import HOME

    coins = read(sorted(HOME.glob("coins_*.npz")))
    crashes = int((coins["crash"] & coins["from_birth"] & (coins["start"] > SINCE)).sum()) if coins else 0
    return [f"{crashes} of {ENOUGH} crashes since December 25, noon." + (" Enough for a verdict: python -m paper.experiments.future" if crashes >= ENOUGH else "")]


def disk() -> list[str]:
    size = lambda folder: sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e9  # noqa: E731
    return [f"The bot's data takes {size(DATA_DIR):.1f} GB."]


def report(database: Path) -> str:
    def part(title: str, lines: list[str]) -> str:
        return title.upper() + "\n" + "\n".join("  " + line for line in lines)

    parts = [f"Report of {datetime.datetime.now():%B %d, %Y, %H:%M}"]
    if database.exists():
        db = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
        try:
            parts.append(part("Did it run?", running(db)))
        finally:
            db.close()
        head = f"{'bot':12}{'rules':20}{'trades':>7}{'an hour':>10}{'average':>11}{'now have':>10}   until proof (needs 100)"
        parts.append(part("Is any bot close to proof?", [head, *bots(database)] if bots(database) else ["No trades with the current rules yet."]))
    else:
        parts.append("There is no database yet. Start the bot first.")
    parts += [part("Trouble", trouble()), part("Radar", radar()), part("AI pilot", pilot(database)), part("Traders", traders()), part("After graduation", graduates(database)), part("Predictions", predictions()), part("Disk", disk())]
    return "\n\n".join(parts) + "\n"


def main() -> int:
    text = report(Path(get_settings().db_path))
    print(text)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "home_report.txt").write_text(text, encoding="utf-8")
    print("Saved as data/home_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
