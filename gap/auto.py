"""python start.py gap [FOLDER]: finds Freqtrade on this computer, takes the database and the right backtest, and opens the page with the answer.

It only reads your files. The database is copied the way SQLite wants it, so the bot can keep running. If there's no backtest of the days that the bot was
live, it asks if it may run one with your Freqtrade. Only then it writes a file into your folder, a small config with the coins that the bot has traded.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import webbrowser
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
PAGE = HOME / "gap" / "index.html"
REPORT = HOME / "data" / "gap-report.html"
SKIP = {"node_modules", "venv", "data", "plot", "models", "logs", "hyperopt_results", "AppData", "Library", "Windows", "__pycache__", "site-packages"}
CONFIG = "fixed_coins.json"


@dataclass
class Bot:
    file: Path
    data: bytes
    strategy: str
    minutes: int
    first: datetime
    last: datetime
    pairs: list[str]
    trades: int

    @property
    def root(self) -> Path:
        """The folder that Freqtrade gets started from."""
        return self.file.parent.parent if self.file.parent.name == "user_data" else self.file.parent


def files(folder: Path, pattern: str, deep: int = 4) -> Iterator[Path]:
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return
    for e in entries:
        if e.is_file() and e.match(pattern):
            yield e
        elif deep and e.is_dir() and not e.is_symlink() and e.name not in SKIP and not e.name.startswith((".", "$")):
            yield from files(e, pattern, deep - 1)


def places() -> list[Path]:
    me = Path.home()
    return [p for p in dict.fromkeys([Path.cwd(), HOME.parent, me / "freqtrade", me / "ft_userdata", me / "Desktop", me / "Documents", me]) if p.is_dir()]


def snapshot(file: Path) -> bytes:
    """A complete copy, also with the trades that are still in the -wal file, while the bot keeps writing."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp) / "copy.sqlite"
        source, target = sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True, timeout=10), sqlite3.connect(copy)
        try:
            source.backup(target)
            target.execute("PRAGMA journal_mode=delete")
        finally:
            source.close()
            target.close()
        return copy.read_bytes()


def _minutes(raw: object) -> int:
    if isinstance(raw, (int, float)) and raw > 0:
        return int(raw)
    m = re.fullmatch(r"(\d+)([mhdw])", str(raw or "").strip())
    return int(m[1]) * {"m": 1, "h": 60, "d": 1440, "w": 10080}[m[2]] if m else 5


def look(file: Path) -> Bot | None:
    """What this bot did. None if it isn't a database of Freqtrade, or if it has no trades."""
    try:
        data = snapshot(file)
        db = sqlite3.connect(":memory:")
        db.deserialize(data)
        cols = {r[1] for r in db.execute("PRAGMA table_info(trades)").fetchall()}
        if not {"pair", "open_date", "close_date"} <= cols:
            db.close()
            return None
        strat = "strategy" if "strategy" in cols else "NULL"
        tf = "timeframe" if "timeframe" in cols else ("ticker_interval" if "ticker_interval" in cols else "NULL")
        coin = "stake_currency" if "stake_currency" in cols else "NULL"
        rows = db.execute(f"SELECT {strat}, {tf}, open_date, close_date, pair, {coin} FROM trades").fetchall()
        db.close()
    except (sqlite3.Error, OSError):
        return None
    if not rows:
        return None
    latest: dict[str, datetime] = {}
    for r in rows:
        if r[0]:
            t = max(datetime.fromisoformat(d).replace(tzinfo=UTC) for d in (r[2], r[3]) if d)
            if r[0] not in latest or t > latest[r[0]]:
                latest[r[0]] = t
    name = max(latest, key=lambda k: latest[k], default="YourStrategy")
    scoped = [r for r in rows if r[0] == name] if latest else rows
    when = [datetime.fromisoformat(d).replace(tzinfo=UTC) for r in scoped for d in (r[2], r[3]) if d]
    coins = {r[5] for r in scoped if r[5]}
    if len(coins) > 1:
        newest_coin = max((r for r in scoped if r[5]), key=lambda r: max(d for d in (r[2], r[3]) if d))[5]
        pairs = sorted({r[4] for r in scoped if r[5] == newest_coin})
    else:
        pairs = sorted({r[4] for r in scoped})
    return Bot(file, data, name, _minutes(next((r[1] for r in scoped if r[1]), 5)), min(when), max(when), pairs, len(scoped))


def find(folder: Path | None = None) -> Bot | None:
    """The bot that traded last."""
    if folder is not None and folder.is_file():
        return look(folder)
    seen: dict[Path, Bot] = {}
    for place in [folder] if folder is not None else places():
        for file in files(place, "tradesv3*.sqlite", 4 if folder is not None else 3):
            if file.resolve() not in seen and (bot := look(file)) is not None:
                seen[file.resolve()] = bot
        if seen:
            break
    return max(seen.values(), key=lambda b: b.last, default=None)


def read(file: Path) -> str:
    if file.suffix != ".zip":
        return file.read_text(encoding="utf-8")
    with zipfile.ZipFile(file) as z:
        jsons = sorted((n for n in z.namelist() if n.endswith(".json")), key=len)
        for n in jsons:
            text = z.read(n).decode("utf-8")
            try:
                if isinstance(json.loads(text).get("strategy"), dict):
                    return text
            except (ValueError, AttributeError):
                continue
        return z.read(jsons[0]).decode("utf-8")


def backtest(bot: Bot, least: float = 0.8) -> tuple[Path, str] | None:
    """The newest backtest of the same strategy that covers these days."""
    found = [f for f in files(bot.root, "backtest-result*") if f.suffix in (".zip", ".json") and not f.name.endswith(".meta.json")]
    for file in sorted(found, key=lambda f: f.stat().st_mtime, reverse=True)[:60]:
        try:
            text = read(file)
            s = json.loads(text)["strategy"][bot.strategy]
            start, end = (datetime.fromtimestamp(s[k] / 1000, UTC) for k in ("backtest_start_ts", "backtest_end_ts"))
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
            continue
        if (min(end, bot.last) - max(start, bot.first)).total_seconds() >= least * (bot.last - bot.first).total_seconds():
            return file, text
    return None


def freqtrade(root: Path) -> list[str] | None:
    """How to start it: installed, in a .venv next to the bot, or in Docker."""
    for exe in (shutil.which("freqtrade"), root / ".venv" / "bin" / "freqtrade", root / ".venv" / "Scripts" / "freqtrade.exe"):
        if exe and Path(exe).exists():
            return [str(exe)]
    if shutil.which("docker") and any((root / n).exists() for n in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")):
        return ["docker", "compose", "run", "--rm", "freqtrade"]
    return None


def commands(bot: Bot, start: list[str]) -> list[list[str]]:
    frame = f"{bot.minutes // 10080}w" if bot.minutes % 10080 == 0 else f"{bot.minutes // 1440}d" if bot.minutes % 1440 == 0 else f"{bot.minutes // 60}h" if bot.minutes % 60 == 0 else f"{bot.minutes}m"
    day, end = "%Y%m%d", bot.last + timedelta(days=1)
    warm = bot.first - timedelta(days=math.ceil(500 * bot.minutes / 1440) + 1)  # indicators need candles from before the first trade
    config = next((c for c in ("user_data/config.json", "config.json") if (bot.root / c).exists()), "user_data/config.json")
    both = ["--config", config, "--config", f"user_data/{CONFIG}"]
    return [[*start, "download-data", *both, "--timeframes", frame, "--timerange", f"{warm:{day}}-{end:{day}}"],
            [*start, "backtesting", *both, "--strategy", bot.strategy, "--timerange", f"{bot.first:{day}}-{end:{day}}"]]


def run_it(bot: Bot, ask: Callable[[str], str]) -> bool:
    start = freqtrade(bot.root)
    steps = commands(bot, start or ["freqtrade"])
    coins = json.dumps({"exchange": {"pair_whitelist": bot.pairs}, "pairlists": [{"method": "StaticPairList"}]}, indent=2)
    print("\n".join(["", *(f"  {shlex.join(s)}" for s in steps), ""]))
    if start is None:
        print(f"I can't find the program Freqtrade here. Run these two in {bot.root} yourself, with this in user_data/{CONFIG}:\n\n{coins}\n\nThen come back.")
        return False
    print(f"That runs in {bot.root}. It downloads the prices of {len(bot.pairs)} coins, and it writes user_data/{CONFIG}, a small config with the coins that your bot has traded. Your own config stays as it is.")
    try:
        if not ask("Run it? [y/n] ").strip().lower().startswith("y"):
            return False
    except EOFError:  # nobody is here to answer
        print("\nNobody said yes, so I'm not running it.")
        return False
    (bot.root / "user_data").mkdir(exist_ok=True)
    (bot.root / "user_data" / CONFIG).write_text(coins + "\n", encoding="utf-8")
    return all(subprocess.run(s, cwd=bot.root, check=False).returncode == 0 for s in steps)


def report(bot: Bot, test: tuple[Path, str] | None) -> Path:
    """The same page as on the website, with your files already in it. It stays in data/, which never gets uploaded."""
    mine = json.dumps({"db": base64.b64encode(bot.data).decode(), "dbname": bot.file.name, "json": test[1] if test else None, "jsonname": f"{test[0].stem}.json" if test else None}).replace("</", "<\\/")
    page = PAGE.read_text(encoding="utf-8")
    assert page.count("/*MINE*/") == 1
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(page.replace("/*MINE*/", mine), encoding="utf-8")
    return REPORT


def main(rest: list[str], ask: Callable[[str], str] = input) -> int:
    folder = Path(rest[0].strip().strip('"')).expanduser() if rest else None
    if folder is not None and not folder.exists():
        print(f"There's no {folder}.")
        return 1
    print("Looking for Freqtrade ...", flush=True)
    bot = find(folder)
    if bot is None:
        print("I can't find a database of Freqtrade with trades in it. Tell me where it is:  python start.py gap FOLDER\nI'm opening the page, so you can drop your files in there.")
        webbrowser.open(PAGE.as_uri())
        return 0
    print(f"Found {bot.file}\n  {bot.trades} trades of {bot.strategy}, from {bot.first:%B %d} to {bot.last:%B %d}")
    test = backtest(bot)
    if test is None:
        print("There's no backtest of these days yet. This is how to make one:")
        test = backtest(bot) if run_it(bot, ask) else None
    if test is not None:
        print(f"The backtest: {test[0].name}")
    page = report(bot, test)
    print(f"Opening {page}")
    webbrowser.open(page.as_uri())
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    sys.exit(main(sys.argv[1:]))
