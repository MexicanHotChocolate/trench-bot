"""Why does my live bot make less than its backtest (gap/): it reads the real files, finds what I've hidden in made-up bots, and every cent of the gap has a reason. Called by tests/offline_checks.py."""

from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gap.page import START, build, made_up

HOME = Path(__file__).resolve().parents[1]
# The first columns of the table as Freqtrade makes it (persistence/trade_model.py), with everything that isn't needed left empty
TABLE = """CREATE TABLE trades (id INTEGER NOT NULL, exchange VARCHAR(25) NOT NULL, pair VARCHAR(25) NOT NULL, base_currency VARCHAR(25), stake_currency VARCHAR(25), is_open BOOLEAN NOT NULL, fee_open FLOAT NOT NULL, fee_open_cost FLOAT,
 fee_close FLOAT NOT NULL, open_rate FLOAT NOT NULL, close_rate FLOAT, close_profit FLOAT, close_profit_abs FLOAT, stake_amount FLOAT NOT NULL, amount FLOAT NOT NULL, open_date DATETIME NOT NULL, close_date DATETIME, exit_reason VARCHAR(255),
 strategy VARCHAR(100), enter_tag VARCHAR(255), timeframe INTEGER, trading_mode VARCHAR(7), leverage FLOAT, is_short BOOLEAN NOT NULL, funding_fees NUMERIC(10, 5), PRIMARY KEY (id), CONSTRAINT x CHECK (id > 0))"""


def _database(file: Path, live: list[dict[str, Any]], *before: str) -> sqlite3.Connection:
    db = sqlite3.connect(file)
    for line in before:
        db.execute(line)
    db.execute("CREATE TABLE orders (id INTEGER NOT NULL, PRIMARY KEY (id))")
    db.execute(TABLE)
    db.execute("CREATE INDEX ix_trades_pair ON trades (pair)")
    columns = list(live[0])
    db.executemany(f"INSERT INTO trades ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})", [tuple(t[c] for c in columns) for t in live])
    db.commit()
    return db


def _zip(file: Path, back: dict[str, Any]) -> None:
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{file.stem}_config.json", "{}")
        z.writestr(f"{file.stem}_MyStrategy.json", '{"strategy_name": "MyStrategy"}')
        z.writestr(f"{file.stem}.json", json.dumps(back))


def check_gap(check: Callable[[str, bool], None]) -> None:
    check("gap: index.html is built from the newest files", (HOME / "gap" / "index.html").read_text(encoding="utf-8") == build())
    if not shutil.which("node"):
        return
    hidden: dict[str, dict[str, Any]] = {"nothing": {}, "price": {"worse": 0.002}, "missed": {"lost": 0.3}, "extra": {"alone": 0.4}, "moment": {"late": 0.7}, "fees": {"fee": 0.002}, "shorts": {"short": 0.5, "leverage": 3.0, "worse": 0.001}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder, cases, bots = Path(tmp), [], {}
        for name, what in hidden.items():
            bots[name] = back, live = made_up(**what)
            _database(folder / f"{name}.sqlite", live).close()
            _zip(folder / f"backtest-result-{name}.zip", back)
            cases.append({"db": str(folder / f"{name}.sqlite"), "back": str(folder / f"backtest-result-{name}.zip")})
        back, live = bots["price"]

        # the reader against Python's own sqlite, with small and big pages, thousands of rows, empty fields, negative numbers and a text that needs several pages
        many = [{**t, "id": k + 1, "enter_tag": "x\u00e4" * (4000 if k % 700 == 0 else k % 5), "timeframe": -(3 ** (k % 34)), "close_profit": None if k % 9 == 0 else t["close_profit"]} for k, t in enumerate(live * 20)]
        truth = []
        for size in (512, 4096, 65536):
            db = _database(folder / f"many{size}.sqlite", many, f"PRAGMA page_size={size}")
            db.row_factory = sqlite3.Row
            truth.append([dict(r) for r in db.execute("SELECT * FROM trades ORDER BY id")])
            db.close()
            cases.append({"db": str(folder / f"many{size}.sqlite"), "rows": "trades"})
        # a bot that runs right now: the newest trades are only in the -wal file
        running = _database(folder / "running.sqlite", live[:100], "PRAGMA journal_mode=wal", "PRAGMA wal_autocheckpoint=0")
        running.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        columns = list(live[0])
        running.executemany(f"INSERT INTO trades ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})", [tuple(t[c] for c in columns) for t in live[100:]])
        running.commit()
        for file in ("running.sqlite", "running.sqlite-wal"):
            shutil.copy(folder / file, folder / f"copy-{file}")
        running.close()
        cases += [{"db": str(folder / "copy-running.sqlite"), "rows": "trades"}, {"db": str(folder / "copy-running.sqlite"), "wal": str(folder / "copy-running.sqlite-wal"), "rows": "trades"}]
        # and what goes wrong with real people
        other = json.loads(json.dumps(back))
        other["strategy"]["MyStrategy"] |= {"backtest_start_ts": 1.6e12, "backtest_end_ts": 1.61e12}
        (folder / "old.json").write_text(json.dumps(other), encoding="utf-8")
        (folder / "wrong.json").write_text('{"trades": []}', encoding="utf-8")
        sqlite3.connect(folder / "empty.sqlite").executescript("CREATE TABLE a (b)").connection.close()
        _database(folder / "open.sqlite", [{**t, "is_open": 1, "close_date": None, "close_rate": None, "close_profit": None} if k % 4 == 0 else t for k, t in enumerate(live)]).close()
        good = cases[1]
        cases += [{**good, "back": str(folder / "old.json")}, {**good, "back": str(folder / "wrong.json")}, {**good, "db": str(folder / "empty.sqlite")}, {**good, "db": str(folder / "open.sqlite")}]
        (folder / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
        ran = subprocess.run(["node", str(HOME / "tests" / "gap_in_node.js"), str(folder / "cases.json")], capture_output=True, text=True, encoding="utf-8", check=False)
        check("gap: the engine runs without an error", ran.returncode == 0)
        out = json.loads(ran.stdout or "[]")
    if len(out) != len(cases):
        print(ran.stderr[-800:])
        return
    found = dict(zip(hidden, out, strict=False))
    check("gap: it finds what I've hidden in each bot", [found[n]["biggest"] for n in hidden] == [None, "price", "missed", "extra", "moment", "fees", "price"] and not found["nothing"]["advice"] and all(found[n]["advice"] for n in list(hidden)[1:]))
    check("gap: every cent of the difference has a reason, also with shorts and leverage", all(math.isclose(sum(p["money"] for p in r["parts"].values()), r["gap"], abs_tol=1e-6) for r in found.values())
          and all(math.isclose(found[n]["before"], 100 * sum(t["profit_ratio"] for t in bots[n][0]["strategy"]["MyStrategy"]["trades"]), abs_tol=1e-6) and math.isclose(found[n]["after"], 100 * sum(t["close_profit"] for t in bots[n][1]), abs_tol=1e-6) for n in ("nothing", "price", "fees", "shorts")))
    check("gap: it measures how much worse the orders are, and the fee in its advice has that in it", abs(found["price"]["slip"] - 0.002) < 1e-4 and "--fee 0.0030" in found["price"]["advice"][0]["run"] and "--fee 0.0020" in found["fees"]["advice"][0]["run"])
    read = out[len(hidden):]
    check("gap: it reads a database like Python does, whatever the size of its pages", all(a == b for a, b in zip(read[:3], truth, strict=True)) and len(truth[0]) > 3000)
    check("gap: while the bot runs, the newest trades come from the -wal file", len(read[3]) == 100 and [r["open_rate"] for r in read[4]] == [t["open_rate"] for t in live])
    old, wrong, empty, still = read[5:]
    check("gap: if the days don't fit it says which backtest to run, and other files get a clear answer", re.search(r"freqtrade backtesting --strategy MyStrategy --timerange 20261101-202611\d\d$", old["error"]) is not None and "backtest_results" in wrong["error"] and "tradesv3.sqlite" in empty["error"])
    check("gap: trades that are still open are nobody's loss", still["both"] == len(live) - math.ceil(len(live) / 4) and not still["parts"]["missed"]["count"] and START < still["to"] / 1000)
