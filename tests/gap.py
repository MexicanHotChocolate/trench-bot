"""Why does my live bot make less than its backtest (gap/): it reads the real files, finds what I've hidden in made-up bots, and every cent of the gap has a reason. Called by tests/offline_checks.py."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gap import auto
from gap.page import START, build, made_up, text as gap_text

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


def _zip(file: Path, back: dict[str, Any], extra: dict[str, str] | None = None) -> None:
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as z:
        for name, body in (extra or {}).items():
            z.writestr(name, body)
        z.writestr(f"{file.stem}_config.json", "{}")
        z.writestr(f"{file.stem}_MyStrategy.json", '{"strategy_name": "MyStrategy"}')
        z.writestr(f"{file.stem}.json", json.dumps(back))


FAKE = """
import json, sys, zipfile
from pathlib import Path
said, configs = sys.argv[1:], [sys.argv[k + 1] for k, a in enumerate(sys.argv) if a == "--config"]
fixed = json.loads(Path(configs[1]).read_text(encoding="utf-8"))  # Freqtrade merges them, and the last one wins
assert Path(configs[0]).exists() and fixed["pairlists"] == [{"method": "StaticPairList"}] and len(fixed["exchange"]["pair_whitelist"]) > 3
with Path("ran.txt").open("a") as f:
    f.write(" ".join(said) + chr(10))
if said[0] == "backtesting":
    out = Path("user_data/backtest_results/backtest-result-2026-11-09_10-00-00.zip")
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("backtest-result-2026-11-09_10-00-00_config.json", "{}")
        z.writestr("backtest-result-2026-11-09_10-00-00.json", Path("answer.json").read_text())
"""


def _finds_it(check: Callable[[str, bool], None]) -> None:
    """python start.py gap, with a Freqtrade that isn't real but gets started the same way."""
    back, live = made_up(worse=0.002)
    opened: list[str] = []
    real = auto.places, auto.freqtrade, auto.webbrowser.open, auto.REPORT
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()) as said:
        top = Path(tmp)
        root = top / "stuff" / "ft_userdata"
        (root / "user_data").mkdir(parents=True)
        (root / "user_data" / "config.json").write_text("{}", encoding="utf-8")
        (root / "fake.py").write_text(FAKE, encoding="utf-8")
        (root / "answer.json").write_text(json.dumps(back), encoding="utf-8")
        _database(top / "tradesv3.dryrun.sqlite", [{**t, "open_date": "2025-01-01 00:00:00.000000", "close_date": "2025-01-02 00:00:00.000000", "strategy": "Old"} for t in live[:5]]).close()
        (top / "tradesv3.broken.sqlite").write_bytes(b"this is no database")
        running = _database(root / "user_data" / "tradesv3.sqlite", live, "PRAGMA journal_mode=wal", "PRAGMA wal_autocheckpoint=0")
        before = {p: p.read_bytes() for p in (root / "user_data").glob("tradesv3*") if not p.name.endswith("-shm")}
        try:
            auto.places, auto.freqtrade, auto.REPORT = (lambda: [top]), (lambda _: [sys.executable, "fake.py"]), top / "report.html"
            auto.webbrowser.open = lambda page: opened.append(page) or True
            no = auto.main([], lambda _: "n")
            nothing = not (root / "ran.txt").exists() and not (root / "user_data" / auto.CONFIG).exists()
            yes = auto.main([], lambda _: "y")
            ran = (root / "ran.txt").read_text(encoding="utf-8").splitlines()
            page = (top / "report.html").read_text(encoding="utf-8")
            again = auto.main([str(root)], lambda _: (_ for _ in ()).throw(AssertionError("it asked although there's a backtest")))
            auto.places = lambda: [top / "stuff" / "ft_userdata" / "user_data" / "backtest_results"]
            lost = auto.main([], lambda _: "n")
        finally:
            auto.places, auto.freqtrade, auto.webbrowser.open, auto.REPORT = real
        same = all(p.read_bytes() == b for p, b in before.items())
        running.close()
    mine = json.loads(re.search(r'<script id="mine" type="application/json">(.*?)</script>', page, re.DOTALL)[1])  # type: ignore[index]
    db = sqlite3.connect(":memory:")
    db.deserialize(base64.b64decode(mine["db"]))
    check("gap: start.py finds the bot that traded last, also while it runs, and doesn't touch its database", same and yes == no == again == 0 and db.execute("SELECT count(*) FROM trades").fetchone()[0] == len(live) and "Found" in said.getvalue() and "MyStrategy" in said.getvalue())
    check("gap: it runs a backtest only after a yes, for the right days, with candles to warm up", nothing and len(ran) == 2 and ran[0].startswith("download-data") and "--timerange 20261029-202611" in ran[0] and ran[1].startswith("backtesting") and "--strategy MyStrategy --timerange 20261101-202611" in ran[1] and json.loads(mine["json"]) == back and mine["jsonname"].endswith(".json") and mine["dbname"].endswith(".sqlite"))
    check("gap: without a bot it still opens the page for your own files", lost == 0 and opened[-1] == auto.PAGE.as_uri() and opened[0].endswith("report.html"))


def check_gap(check: Callable[[str, bool], None]) -> None:
    check("gap: index.html is built from the newest files", (HOME / "gap" / "index.html").read_text(encoding="utf-8") == build())
    _finds_it(check)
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
        days = 86400_000
        tests = [{"name": name, "at": at, "json": {"strategy": {strategy: {**back["strategy"]["MyStrategy"], "backtest_start_ts": START * 1000 + shift, "backtest_end_ts": START * 1000 + shift + 9 * days}}}}
                 for name, at, strategy, shift in (("good", 1, "MyStrategy", -days), ("newer but other days", 9, "MyStrategy", 3 * days), ("newer but another strategy", 8, "Other", -days), ("older", 0, "MyStrategy", -days))]
        cases.append({"db": str(folder / "price.sqlite"), "tests": tests})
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
    old, wrong, empty, still, many_tests = read[5:]
    check("gap: out of many backtests it takes the one of the same strategy and the same days, and the newer one of two", many_tests["name"] == "good")
    fixed = json.loads(many_tests["command"]["fixed"])
    check("gap: for bots with a VolumePairList there's a config with the coins they've traded", fixed["pairlists"] == [{"method": "StaticPairList"}] and fixed["exchange"]["pair_whitelist"] == sorted({t["pair"] for t in live}) and "--config user_data/fixed_coins.json" in many_tests["command"]["both"])
    check("gap: the live trades go through the same exam as everybody, and it counts the days", many_tests["exam"]["gates"][0]["seen"].startswith(f"{len(live)} ") and many_tests["exam"]["gates"][5]["seen"].startswith("on ") and many_tests["exam"]["gates"][5]["passed"] is False)
    lines = many_tests["text"].splitlines()
    check("gap: the text to share says the same as the page and leads back to it", "worse prices" in lines[0] and lines[-1].endswith("/trench-bot/gap/") and f"{found['price']['after']:+.0f}" in next(x for x in lines if x.startswith("Live")))
    check("gap: if the days don't fit it says which backtest to run, and other files get a clear answer", re.search(r"freqtrade backtesting --strategy MyStrategy --timerange 20261101-202611\d\d$", old["error"]) is not None and "backtest_results" in wrong["error"] and "tradesv3.sqlite" in empty["error"])
    check("gap: trades that are still open are nobody's loss", still["both"] == len(live) - math.ceil(len(live) / 4) and not still["parts"]["missed"]["count"] and START < still["to"] / 1000)

    # Real-world Freqtrade cases (1-10)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp2:
        f2, c2 = Path(tmp2), []
        # 1. Futures: BTC/USDT:USDT, shorts, leverage, funding fees only in rest
        fut_b, fut_l = made_up(seed=11, trades=40, short=0.5, leverage=4.0, worse=0.0)
        for x in fut_b["strategy"]["MyStrategy"]["trades"]:
            x["pair"] = "BTC/USDT:USDT"
            x["funding_fees"] = 0.0
        for y in fut_l:
            y["pair"] = "BTC/USDT:USDT"
            y["trading_mode"] = "futures"
            y["funding_fees"] = -3.0
            y["close_profit"] -= 0.03
            y["close_profit_abs"] -= 3.0
        _database(f2 / "fut.sqlite", fut_l).close()
        _zip(f2 / "fut.zip", fut_b)
        c2.append({"db": str(f2 / "fut.sqlite"), "back": str(f2 / "fut.zip")})

        # 2. DCA & partial exits (with orders table + interleaved DCA/partial + without orders)
        dca_b, dca_l = made_up(seed=12, trades=20)
        bt0 = dca_b["strategy"]["MyStrategy"]["trades"][0]
        bt0.update({"open_rate": 100.0, "close_rate": 80.0, "fee_open": 0.0, "fee_close": 0.0, "profit_ratio": 0.0, "profit_abs": 0.0, "max_stake_amount": 100.0, "exit_reason": "exit_signal",
                    "orders": [{"amount": 1.0, "safe_price": 100.0, "ft_order_side": "buy", "ft_is_entry": True, "order_filled_timestamp": bt0["open_timestamp"]},
                               {"amount": 0.5, "safe_price": 120.0, "ft_order_side": "sell", "ft_is_entry": False, "order_filled_timestamp": bt0["open_timestamp"] + 30_000},
                               {"amount": 0.5, "safe_price": 80.0, "ft_order_side": "sell", "ft_is_entry": False, "order_filled_timestamp": bt0["close_timestamp"]}]})
        bt1 = dca_b["strategy"]["MyStrategy"]["trades"][1]
        bt1.update({"open_rate": 90.0, "close_rate": 99.0, "fee_open": 0.0, "fee_close": 0.0, "profit_ratio": 0.1, "profit_abs": 20.0, "stake_amount": 200.0, "max_stake_amount": 200.0,
                    "orders": [{"amount": 1.0, "safe_price": 100.0, "ft_order_side": "buy", "ft_is_entry": True, "order_filled_timestamp": bt1["open_timestamp"]},
                               {"amount": 1.0, "safe_price": 80.0, "ft_order_side": "buy", "ft_is_entry": True, "order_filled_timestamp": bt1["open_timestamp"] + 30_000},
                               {"amount": 2.0, "safe_price": 99.0, "ft_order_side": "sell", "ft_is_entry": False, "order_filled_timestamp": bt1["close_timestamp"]}]})
        bt2 = dca_b["strategy"]["MyStrategy"]["trades"][2]
        bt2.update({"open_rate": 90.0, "close_rate": 90.0, "fee_open": 0.0, "fee_close": 0.0, "profit_ratio": 0.12, "profit_abs": 21.6, "stake_amount": 180.0, "max_stake_amount": 180.0,
                    "orders": [{"amount": 1.0, "safe_price": 100.0, "ft_order_side": "buy", "ft_is_entry": True, "order_filled_timestamp": bt2["open_timestamp"]},
                               {"amount": 0.5, "safe_price": 120.0, "ft_order_side": "sell", "ft_is_entry": False, "order_filled_timestamp": bt2["open_timestamp"] + 20_000},
                               {"amount": 1.0, "safe_price": 80.0, "ft_order_side": "buy", "ft_is_entry": True, "order_filled_timestamp": bt2["open_timestamp"] + 40_000},
                               {"amount": 1.5, "safe_price": 90.0, "ft_order_side": "sell", "ft_is_entry": False, "order_filled_timestamp": bt2["close_timestamp"]}]})
        dca_l[0].update({"open_rate": 100.0, "close_rate": 76.0, "fee_open": 0.0, "fee_close": 0.0, "close_profit": -0.02, "close_profit_abs": -2.0, "exit_reason": "exit_signal"})
        dca_l[1].update({"open_rate": 90.0, "close_rate": 99.0, "fee_open": 0.0, "fee_close": 0.0, "close_profit": 0.1, "close_profit_abs": 20.0, "stake_amount": 200.0})
        dca_l[2].update({"open_rate": 90.0, "close_rate": 90.0, "fee_open": 0.0, "fee_close": 0.0, "close_profit": 0.10, "close_profit_abs": 18.0, "stake_amount": 180.0})
        db_dca = _database(f2 / "dca.sqlite", dca_l)
        db_dca.execute("DROP TABLE orders")
        db_dca.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, ft_trade_id INTEGER, ft_order_side TEXT, ft_is_open INTEGER, filled REAL, amount REAL, average REAL, price REAL, ft_fee_base REAL, status TEXT)")
        db_dca.executemany("INSERT INTO orders (ft_trade_id, ft_order_side, ft_is_open, filled, amount, average, price, ft_fee_base, status) VALUES (?,?,?,?,?,?,?,?,?)",
                           [(1, "buy", 0, 1.0, 1.0, 100.0, 100.0, 0.0, "closed"), (1, "sell", 0, 0.5, 0.5, 120.0, 120.0, 0.0, "closed"), (1, "sell", 0, 0.5, 0.5, 76.0, 76.0, 0.0, "closed"),
                            (2, "buy", 0, 1.0, 1.0, 100.0, 100.0, 0.0, "closed"), (2, "buy", 0, 1.0, 1.0, 80.0, 80.0, 0.0, "closed"), (2, "sell", 0, 2.0, 2.0, 99.0, 99.0, 0.0, "closed"),
                            (3, "buy", 0, 1.0, 1.0, 100.0, 100.0, 0.0, "closed"), (3, "sell", 0, 0.5, 0.5, 120.0, 120.0, 0.0, "closed"), (3, "buy", 0, 1.0, 1.0, 80.0, 80.0, 0.0, "closed"), (3, "sell", 0, 1.5, 1.5, 90.0, 90.0, 0.0, "closed")])
        db_dca.commit()
        db_dca.close()
        _zip(f2 / "dca.zip", dca_b)
        c2.append({"db": str(f2 / "dca.sqlite"), "back": str(f2 / "dca.zip")})

        bt0_no = {**bt0, "nr_of_successful_exits": 2}
        del bt0_no["orders"]
        dca_no_b = {**dca_b, "strategy": {"MyStrategy": {**dca_b["strategy"]["MyStrategy"], "trades": [bt0_no, *dca_b["strategy"]["MyStrategy"]["trades"][1:]]}}}
        _database(f2 / "dca_no.sqlite", dca_l).close()
        _zip(f2 / "dca_no.zip", dca_no_b)
        c2.append({"db": str(f2 / "dca_no.sqlite"), "back": str(f2 / "dca_no.zip")})

        # 3 & 4. Two strategies in one DB + several strategies in one backtest zip (with a shorter dummy json in the zip)
        s1_b, s1_l = made_up(seed=13, trades=25, worse=0.002)
        s2_b, s2_l = made_up(seed=14, trades=15)
        for y in s1_l:
            y["strategy"] = "OldStrat"
        for idx, y in enumerate(s2_l):
            y["id"] = len(s1_l) + idx + 1
            y["strategy"] = "NewStrat"
            y["open_date"] = gap_text(START + 25 * 86400 + idx * 600)
            y["close_date"] = gap_text(START + 25 * 86400 + idx * 600 + 300)
            x = s2_b["strategy"]["MyStrategy"]["trades"][idx]
            x["pair"], x["is_short"] = y["pair"], bool(y["is_short"])
            x["open_rate"], x["close_rate"] = y["open_rate"], y["close_rate"]
            x["profit_ratio"], x["profit_abs"] = y["close_profit"], y["close_profit_abs"]
            t_s = START + 25 * 86400 + idx * 600 - 3
            x["open_timestamp"], x["close_timestamp"] = t_s * 1000, (t_s + 300) * 1000
            x["open_date"], x["close_date"] = gap_text(t_s)[:19] + "+00:00", gap_text(t_s + 300)[:19] + "+00:00"
        s2_b["strategy"]["MyStrategy"]["backtest_start_ts"] = (START + 24 * 86400) * 1000
        s2_b["strategy"]["MyStrategy"]["backtest_end_ts"] = (START + 30 * 86400) * 1000
        _database(f2 / "two.sqlite", [*s1_l, *s2_l]).close()
        multi_back = {"strategy": {"OldStrat": s1_b["strategy"]["MyStrategy"], "NewStrat": s2_b["strategy"]["MyStrategy"]}}
        _zip(f2 / "multi.zip", multi_back, extra={"a.json": '{"not_a_backtest": true}'})
        looked_two = auto.look(f2 / "two.sqlite")
        auto_multi = json.loads(auto.read(f2 / "multi.zip"))
        c2.append({"db": str(f2 / "two.sqlite"), "back": str(f2 / "multi.zip")})

        # 5. Timeframes: 1m slow fill (68s), and 1h/4h/1d adjacent candles (1 candle apart must NOT pair)
        b1m, l1m = made_up(seed=15, trades=5, minutes=1)
        b1m_one = {**b1m, "strategy": {"MyStrategy": {**b1m["strategy"]["MyStrategy"], "trades": [b1m["strategy"]["MyStrategy"]["trades"][0]], "backtest_end_ts": b1m["strategy"]["MyStrategy"]["trades"][0]["close_timestamp"] + 300_000}}}
        t1m_o, t1m_c = b1m_one["strategy"]["MyStrategy"]["trades"][0]["open_timestamp"] / 1000, b1m_one["strategy"]["MyStrategy"]["trades"][0]["close_timestamp"] / 1000
        _database(f2 / "tf1m.sqlite", [{**l1m[0], "timeframe": 1, "open_date": gap_text(t1m_o + 68), "close_date": gap_text(t1m_c + 68)}]).close()
        _zip(f2 / "tf1m.zip", b1m_one)
        c2.append({"db": str(f2 / "tf1m.sqlite"), "back": str(f2 / "tf1m.zip")})

        for tf_m, tag_tf in ((60, "1h"), (240, "4h"), (1440, "1d")):
            btf, ltf = made_up(seed=16 + tf_m, trades=3, minutes=tf_m)
            t_b, t_b2 = btf["strategy"]["MyStrategy"]["trades"][0], btf["strategy"]["MyStrategy"]["trades"][1]
            step_s = tf_m * 60
            bt0_tf = {**t_b, "open_timestamp": START * 1000, "close_timestamp": (START + 600) * 1000, "open_date": gap_text(START)[:19] + "+00:00", "close_date": gap_text(START + 600)[:19] + "+00:00"}
            bt1_tf = {**t_b2, "open_timestamp": (START + step_s) * 1000, "close_timestamp": (START + step_s + 600) * 1000, "open_date": gap_text(START + step_s)[:19] + "+00:00", "close_date": gap_text(START + step_s + 600)[:19] + "+00:00"}
            bt2_tf = {**t_b, "open_timestamp": (START + 4 * step_s) * 1000, "close_timestamp": (START + 4 * step_s + 600) * 1000, "open_date": gap_text(START + 4 * step_s)[:19] + "+00:00", "close_date": gap_text(START + 4 * step_s + 600)[:19] + "+00:00"}
            btf_pair = {**btf, "strategy": {"MyStrategy": {**btf["strategy"]["MyStrategy"], "trades": [bt0_tf, bt1_tf, bt2_tf], "backtest_start_ts": (START - 86400) * 1000, "backtest_end_ts": (START + 5 * step_s) * 1000}}}
            lt0_tf = {**ltf[0], "id": 1, "pair": bt0_tf["pair"], "is_short": int(bt0_tf["is_short"]), "timeframe": tf_m, "open_date": gap_text(START + 5), "close_date": gap_text(START + 605)}
            lt1_tf = {**ltf[1], "id": 2, "pair": bt1_tf["pair"], "is_short": int(bt1_tf["is_short"]), "timeframe": tf_m, "open_date": gap_text(START + 2 * step_s - 5), "close_date": gap_text(START + 2 * step_s + 595)}
            lt2_tf = {**ltf[0], "id": 3, "pair": bt2_tf["pair"], "is_short": int(bt2_tf["is_short"]), "timeframe": tf_m, "open_date": gap_text(START + 4 * step_s + 5), "close_date": gap_text(START + 4 * step_s + 605)}
            _database(f2 / f"tf{tag_tf}.sqlite", [lt0_tf, lt1_tf, lt2_tf]).close()
            _zip(f2 / f"tf{tag_tf}.zip", btf_pair)
            c2.append({"db": str(f2 / f"tf{tag_tf}.sqlite"), "back": str(f2 / f"tf{tag_tf}.zip")})

        # 6. Old DB with sell_reason/custom_sell, ticker_interval="1h", no strategy/timeframe
        old_db = f2 / "old_ft.sqlite"
        oc = sqlite3.connect(old_db)
        oc.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, exchange TEXT, pair TEXT, is_open INTEGER, fee_open REAL, fee_close REAL, open_rate REAL, close_rate REAL, close_profit REAL, stake_amount REAL, amount REAL, open_date TEXT, close_date TEXT, sell_reason TEXT, ticker_interval TEXT)")
        oc.execute("INSERT INTO trades VALUES (1,'binance','BTC/USDT',0,0.001,0.001,100,102,0.01796,100,1,'2026-11-01 01:00:05','2026-11-01 02:00:05','custom_sell','1h')")
        oc.commit()
        oc.close()
        looked_old = auto.look(old_db)
        old_b = {"strategy": {"OldBot": {"trades": [{"pair": "BTC/USDT", "stake_amount": 100.0, "open_date": "2026-11-01 01:00:00+00:00", "close_date": "2026-11-01 02:00:00+00:00", "open_timestamp": (START + 3600) * 1000, "close_timestamp": (START + 7200) * 1000, "open_rate": 100.0, "close_rate": 102.0, "fee_open": 0.001, "fee_close": 0.001, "profit_ratio": 0.01796, "profit_abs": 1.796, "exit_reason": "custom_exit", "is_short": False, "leverage": 1.0}], "backtest_start_ts": START * 1000, "backtest_end_ts": (START + 86400) * 1000, "timeframe": "1h", "max_open_trades": 3, "pairlist": ["BTC/USDT"], "stake_currency": "USDT"}}}
        _zip(f2 / "old_ft.zip", old_b)
        c2.append({"db": str(old_db), "back": str(f2 / "old_ft.zip")})

        # 7 & 10. Bot that changed stake currency + backtest covering only half the days
        mix_b, mix_l = made_up(seed=17, trades=40, minutes=240)
        for k, y in enumerate(mix_l):
            if k >= 10:
                y["stake_currency"] = "USDC"
                y["pair"] = y["pair"].replace("/USDT", "/USDC")
        half_end = int((mix_b["strategy"]["MyStrategy"]["backtest_start_ts"] + mix_b["strategy"]["MyStrategy"]["backtest_end_ts"]) / 2)
        half_b = {**mix_b, "strategy": {"MyStrategy": {**mix_b["strategy"]["MyStrategy"], "backtest_end_ts": half_end, "trades": [t for t in mix_b["strategy"]["MyStrategy"]["trades"] if t["open_timestamp"] <= half_end]}}}
        _database(f2 / "mix.sqlite", mix_l).close()
        _zip(f2 / "half.zip", half_b)
        c2.append({"db": str(f2 / "mix.sqlite"), "back": str(f2 / "half.zip")})

        # 8. 20,000 trades benchmark
        b20, l20 = made_up(seed=18, trades=20000, worse=0.001)
        _database(f2 / "big20k.sqlite", l20).close()
        _zip(f2 / "big20k.zip", b20)
        c2.append({"db": str(f2 / "big20k.sqlite"), "back": str(f2 / "big20k.zip"), "bench": True})

        # 9. VolumePairList (extra config in advice)
        _database(f2 / "vol.sqlite", bots["price"][1]).close()
        c2.append({"db": str(f2 / "vol.sqlite"), "tests": [{"name": "t", "at": 1, "json": back}]})

        # 10. All-open database with 1w timeframe (clean CantRead + --timeframes 1w in JS and Python)
        open_1w = [{**bots["price"][1][0], "is_open": 1, "close_date": None, "close_rate": None, "close_profit": None, "timeframe": "1w"}]
        _database(f2 / "open1w.sqlite", open_1w).close()
        looked_1w = auto.look(f2 / "open1w.sqlite")
        auto_1w = auto.commands(looked_1w, ["freqtrade"]) if looked_1w else []
        _zip(f2 / "open1w.zip", back)
        c2.append({"db": str(f2 / "open1w.sqlite"), "back": str(f2 / "open1w.zip")})
        c2.append({"db": str(f2 / "open1w.sqlite"), "cmd": True})
        _database(f2 / "bad_dates.sqlite", [{**bots["price"][1][0], "open_date": "", "close_date": None}]).close()
        c2.append({"db": str(f2 / "bad_dates.sqlite"), "back": str(f2 / "open1w.zip")})
        ddl_db = f2 / "ddl_comments.sqlite"
        con_ddl = sqlite3.connect(ddl_db)
        con_ddl.execute("CREATE TABLE trades (-- leading comment\nid INTEGER PRIMARY KEY, pair TEXT DEFAULT 'a,b' /* inline */, open_date TEXT, close_date TEXT, open_rate REAL, close_rate REAL, close_profit REAL, exit_reason TEXT, strategy TEXT, timeframe INT, is_open INT, is_short INT, leverage REAL, fee_open REAL, fee_close REAL, stake_currency TEXT, CONSTRAINT chk_id CHECK (id > 0))")
        con_ddl.execute("INSERT INTO trades (id, pair, open_date, close_date, open_rate, close_rate, close_profit, exit_reason, strategy, timeframe, is_open, is_short, leverage, fee_open, fee_close, stake_currency) VALUES (1, 'BTC/USDT', '2026-11-01 01:00:00', '2026-11-01 02:00:00', 100, 102, 0.02, 'roi', 'CommentBot', 5, 0, 0, 1.0, 0, 0, 'USDT')")
        con_ddl.commit()
        con_ddl.close()
        c2.append({"db": str(ddl_db), "cmd": True})

        (f2 / "c2.json").write_text(json.dumps(c2), encoding="utf-8")
        ran2 = subprocess.run(["node", str(HOME / "tests" / "gap_in_node.js"), str(f2 / "c2.json")], capture_output=True, text=True, encoding="utf-8", check=True)
        o_fut, o_dca, o_dca_no, o_two, o_1m, o_1h, o_4h, o_1d, o_old, o_half, o_20k, o_vol, o_open1w, o_cmd1w, o_baddate, o_ddl = json.loads(ran2.stdout)
    check("gap: futures shorts with leverage put funding only in rest and keep the sum exact",
          o_fut["biggest"] == "rest" and math.isclose(o_fut["parts"]["rest"]["money"], -120.0, abs_tol=1e-6) and all(math.isclose(o_fut["parts"][k]["money"], 0.0, abs_tol=1e-6) for k in ("missed", "extra", "entry", "exit", "moment", "fees")) and math.isclose(sum(p["money"] for p in o_fut["parts"].values()), o_fut["gap"], abs_tol=1e-6))
    check("gap: partial exits and multiple entries average orders and say when it can't be exact",
          math.isclose(o_dca["parts"]["exit"]["money"], -2.0, abs_tol=1e-4) and any("price split is approximate" in n for n in o_dca["notes"])
          and any("without full order details" in n for n in o_dca_no["notes"]) and math.isclose(sum(p["money"] for p in o_dca["parts"].values()), o_dca["gap"], abs_tol=1e-6))
    check("gap: two strategies in one database and several strategies in one zip pick the newest match",
          looked_two is not None and looked_two.strategy == "NewStrat" and looked_two.trades == 15 and "NewStrat" in auto_multi["strategy"]
          and o_two["name"] == "NewStrat" and o_two["both"] == 15 and any("OldStrat" in n for n in o_two["notes"]) and any("2 strategies" in n for n in o_two["notes"]))
    check("gap: 1m pairs a 68s fill while 1h, 4h and 1d refuse to pair trades a candle apart",
          o_1m["both"] == 1 and o_1m["parts"]["missed"]["count"] == 0 and o_1m["parts"]["extra"]["count"] == 0
          and all(o["both"] == 2 and o["parts"]["missed"]["count"] == 1 and o["parts"]["extra"]["count"] == 1 for o in (o_1h, o_4h, o_1d)))
    check("gap: old databases with sell_reason and without strategy or timeframe still work",
          looked_old is not None and looked_old.minutes == 60 and looked_old.strategy == "YourStrategy"
          and o_old["both"] == 1 and math.isclose(o_old["gap"], 0.0, abs_tol=1e-6) and "--timeframes 1h" in o_old["dataCmd"])
    check("gap: changed stake currency and half-covered backtest say what gets compared",
          o_half["coin"] == "" and any("stake currency" in n for n in o_half["notes"]) and any("left out" in n for n in o_half["notes"]) and re.search(r"2026-11-\d\d to 2026-11-\d\d", o_half["words"]["text"]) is not None
          and o_half["command"]["pairs"] == sorted({y["pair"] for y in mix_l[10:]}))
    check(f"gap: 20,000 trades run fast ({o_20k['seconds']:.2f} s) and add up",
          o_20k["both"] == 20000 and o_20k["seconds"] < 5.0 and math.isclose(sum(p["money"] for p in o_20k["parts"].values()), o_20k["gap"], abs_tol=1e-4))
    check("gap: VolumePairList advice includes the fixed coins config",
          bool(o_vol["adviceVol"]) and all("--config user_data/config.json --config user_data/fixed_coins.json" in f["run"] for f in o_vol["adviceVol"] if f["run"]))
    check("gap: all-open db, bad dates, and 1w timeframe give clean messages",
          "closed a single trade" in o_open1w.get("error", "") and "dates I can read" in o_baddate.get("error", "")
          and bool(auto_1w) and "1w" in auto_1w[0] and "--timeframes 1w" in o_cmd1w["data"])
    check("gap: sqlite tables with SQL comments and commas in defaults parse cleanly",
          o_ddl.get("name") == "CommentBot" and o_ddl.get("pairs") == ["BTC/USDT"])
