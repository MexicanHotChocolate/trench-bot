"""python start.py gap [FOLDER]: finds Freqtrade on this computer, takes the database and the right backtest, and opens the page with the answer.

It only reads your files. The database is copied the way SQLite wants it, so the bot can keep running. If there's no backtest of the days that the bot was
live, it asks if it may run one with your Freqtrade. Only then it writes a file into your folder, a small config with the coins that the bot has traded.
"""

from __future__ import annotations

import base64
import json
import math
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import webbrowser
import zipfile
from collections import Counter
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


def look(file: Path) -> Bot | None:
    """What this bot did. None if it isn't a database of Freqtrade, or if it has no trades."""
    try:
        data = snapshot(file)
        db = sqlite3.connect(":memory:")
        db.deserialize(data)
        rows = db.execute("SELECT strategy, timeframe, open_date, close_date, pair FROM trades").fetchall()
        db.close()
    except (sqlite3.Error, OSError):
        return None
    if not rows:
        return None
    when = [datetime.fromisoformat(d).replace(tzinfo=UTC) for r in rows for d in (r[2], r[3]) if d]
    return Bot(file, data, Counter(r[0] for r in rows).most_common(1)[0][0] or "YourStrategy", next((r[1] for r in rows if r[1]), 5), min(when), max(when), sorted({r[4] for r in rows}), len(rows))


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
        return z.read(min((n for n in z.namelist() if n.endswith(".json")), key=len)).decode("utf-8")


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
