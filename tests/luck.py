"""Real or luck (luck/): it reads what other programs write, keeps its promise, and the browser says the same. Called by tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
import functools
import io
import json
import math
import random
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from db.schema import init_db
from luck import __main__ as command
from luck import fooled
from luck.engine import (
    PROOF,
    CantRead,
    _moment,
    _number,
    follow,
    gamblers,
    judge,
    noise,
    read,
    words,
)
from luck.page import build, example
from road import exam as road_exam

HOME = Path(__file__).resolve().parents[1]
FREQTRADE = json.dumps({"strategy": {"Mine": {"trades": [
    {"pair": f"C{k % 25}/USDT", "stake_amount": 50.0, "profit_abs": [2.0, -1.0, 0.5][k % 3], "profit_ratio": [0.04, -0.02, 0.01][k % 3], "open_date": f"2026-03-{k // 24 + 1:02} {k % 24:02}:00:00+00:00", "close_date": f"2026-03-{k // 24 + 1:02} {k % 24:02}:59:00+00:00", "enter_tag": "a" if k % 2 else "b"}
    for k in range(90)]}}})
TRADINGVIEW = "\ufeffTrade #,Type,Signal,Date/Time,Price USD,Net P&L USD,Net P&L %,Cumulative P&L USD\n" + "\n".join(
    f'{k},Exit long,Close,2026-0{k % 9 + 1}-05 16:00,"1,{k:03}.50",{(-1) ** k * 12.5},{(-1) ** k * 1.25},0\n{k},Entry long,Long,2026-0{k % 9 + 1}-05 09:30,"1,000.00",{(-1) ** k * 12.5},{(-1) ** k * 1.25},0' for k in range(1, 31))
BACKTESTING = "Size,EntryBar,ExitBar,EntryPrice,ExitPrice,PnL,ReturnPct,EntryTime,ExitTime\n10,1,3,100,103,30,0.03,2026-01-02,2026-01-05\n10,4,6,103,101,-20,-0.0194,2026-01-06,2026-01-09\n"
GERMAN = "Coin;Profit;Einsatz;Stake\nA;1.234,50;x;10.000,00\nB;-3,5;x;100\nC;;x;100\n"


def _refuses(text: str, **options: Any) -> str:
    try:
        judge(read(text, options.get("stake")), 1, options.get("most", 100.0))
    except CantRead as exc:
        return str(exc)
    return ""


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a))
    return a == b


def check_luck(check: Callable[[str, bool], None]) -> None:
    f, t, b, g = read(FREQTRADE), read(TRADINGVIEW), read(BACKTESTING), read(GERMAN)
    check("luck: it reads the lists of Freqtrade, TradingView, backtesting.py and one with commas for points",
          len(f.result) == 90 and np.allclose(f.result[:3], [4, -2, 1]) and set(f.who) == {"a", "b"} and f.closed[0] - f.opened[0] == 3540 and len(t.result) == 30 and set(t.result) == {1.25, -1.25} and all(t.closed - t.opened == 6.5 * 3600)
          and np.allclose(b.result, [3, -1.94]) and b.closed[0] - b.opened[0] == 3 * 86400 and np.allclose(g.result, [12.345, -3.5]) and "1 rows without a result are left out" in g.notes and not g.timed)
    check("luck: numbers and times as programs write them",
          [_number(x) for x in ("1,234.5", "$-3.20", "(12%)", "\u22124", "1.234.567,8", "1,234", "3,5", "1e-3", 7)] == [1234.5, -3.2, -12.0, -4.0, 1234567.8, 1234.0, 3.5, 0.001, 7.0] and math.isnan(_number("n/a"))
          and _moment("2026-12-26T01:00:00+02:00") == _moment("2026-12-25 23:00") == _moment("1798239600") == _moment(1798239600000) and math.isnan(_moment("26.12.2026")) and math.isnan(_moment("2026-02-30")))
    said = [_refuses(""), _refuses("a,b\n1,2"), _refuses("coin,profit\nA,3"), _refuses("[1, 2]"), _refuses("{broken"), _refuses("roi_pct\nx"), _refuses("roi_pct\n5\n-140"), _refuses("roi_pct\n5\n-6", most=5), _refuses("roi_pct")]
    check("luck: what it can't read or judge it says in plain words", all(said) and "stake" in said[2] and "140.0%" in said[6] and "more than 5%" in said[7]
          and not _refuses("coin,profit\nA,3", stake=100) and not _refuses("roi_pct\n5\n-140", most=300))

    r, one = [10.0, -20.0, 30.0], np.arange(3.0)
    by_hand = np.mean([(1 + 0.1 * b) * (1 - 0.2 * b) * (1 + 0.3 * b) for b in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5)])
    both = np.mean([1 - b - b * (1 - b) + b * 1.1 + b * (1 - b) * 0.8 for b in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5)])
    waiting = follow([0.0, 50.0], [0.0, 1.0], [math.inf, 2.0])
    check("luck: the gamblers bet only free money, so trades that are open together are not one win after the other",
          abs(gamblers(r, one, one) - by_hand) < 1e-12 and abs(gamblers(r[:2], [0, 1], [5, 6]) - both) < 1e-12 and abs(gamblers(r[:2], [0, 0], [0, 0]) - both) < 1e-12
          and waiting[0] < waiting[2] and abs(waiting[2] - np.mean([1 + 0.5 * b * (1 - b) for b in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5)])) < 1e-12)

    rng = np.random.default_rng(8)
    wrong = {name: float(fooled.ever(np.array([draw(300) for _ in range(500)])).mean()) for name, draw in fooled.shapes(rng).items()}
    usual, ours = fooled.together(rng, 300)
    check("luck: records without any edge pass at most once in a hundred, also with 20 bots in the same coins, where a t-test is fooled all the time", max(wrong.values()) <= 0.012 and ours <= 0.01 and usual > 0.2)
    small = rng.normal(0.2, 1, 1000).clip(-5)
    lists = [f"roi_pct\n{chr(10).join(map(repr, x.tolist()))}" for x in (small, rng.choice([-50.0, 50.0], 200), np.full(60, 3.0), np.r_[np.full(19, -1.0), 900.0, np.full(40, -1.0)])]
    limit, free = judge(read(lists[0]), 1, 5.0), judge(read(lists[0]))
    check("luck: with a stop at 5% a small edge can be proven, without it that takes far longer, and it says so",
          limit["verdict"] == "real" and free["verdict"] == "luck" and free["needed"] > 5000 and "real limit" in words(free)[1] and judge(read(lists[0]), 10**9, 5.0)["verdict"] != "real")
    once, often = judge(read(lists[0]), 1, 5.0), judge(read(lists[0]), 10**9, 5.0)
    flips = read("roi_pct\n" + "50\n" * 30 + "-50\n" * 20)
    check("luck: every try is another chance, so the words and the forecast count them", once["needed"] == 0 and often["needed"] > 100 and "With 50 tries one gets this far anyway" in words(judge(flips, 50))[1]
          and "once in" in words(judge(flips))[1] and judge(flips, 50)["needed"] > judge(flips)["needed"])
    lucky = judge(read(lists[3]))
    check("luck: a profit that is one lucky trade, and a list without losses, are pointed out", lucky["few"] == 1 and lucky["verdict"] == "luck" and lucky["without_best"] == -1.0 and "Not a single trade lost" in judge(read(lists[2]))["odd"][0])

    # Issue 11: one time per trade groups decisions within an hour
    flips_fn = lambda s: (lambda q: [q.choice((20.0, -20.0)) for _ in range(30)])(random.Random(s))  # noqa: E731
    best_run = flips_fn(max(range(20), key=lambda s: sum(flips_fn(s))))
    q_ten, t0 = random.Random(1), datetime(2026, 11, 1, tzinfo=UTC)
    ten_rows = [((t0 + timedelta(days=k, seconds=j)).isoformat(), f"c{k}_{j}", f"{r + q_ten.uniform(-1, 1):.2f}") for k, r in enumerate(best_run) for j in range(10)]
    ten_one = "time,coin,roi_pct\n" + "\n".join(f"{o},{c},{v}" for o, c, v in ten_rows)
    ten_seq = "opened_at,closed_at,coin,roi_pct\n" + "\n".join(f"{o},{(datetime.fromisoformat(o) + timedelta(seconds=0.5)).isoformat()},{c},{v}" for o, c, v in ten_rows)
    ten_over = "opened_at,closed_at,coin,roi_pct\n" + "\n".join(f"{o},{(datetime.fromisoformat(o) + timedelta(minutes=5)).isoformat()},{c},{v}" for o, c, v in ten_rows)
    t_one, t_seq, t_over = read(ten_one), read(ten_seq), read(ten_over)
    j_one, j_seq, j_over = judge(t_one), judge(t_seq), judge(t_over)
    e_one, e_seq = road_exam.of_trades("ten", t_one, live=True), road_exam.of_trades("ten", t_seq, live=True)
    check("luck: ten coins opened together with only one time count as 30 decisions out of 300 trades, failing gate 1 and gate 5",
          t_one.one_time and "30 decisions out of 300 trades" in t_one.notes[-1] and j_one["decisions"] == 30 and j_one["verdict"] == "luck" and j_one["needed"] > 0
          and e_one.gates[0].passed is False and "30 decisions out of 300 trades" in e_one.gates[0].seen and e_one.gates[4].passed is False and e_one.passed == 4)
    check("luck: files with both opening and closing times stay unchanged to the last digit",
          not t_seq.one_time and not t_over.one_time and j_seq["money"] == gamblers(t_seq.result, t_seq.opened, t_seq.closed) and j_over["money"] == gamblers(t_over.result, t_over.opened, t_over.closed)
          and e_seq.ready and e_seq.gates[0].seen == "300 (it takes 50)")
    daily_loss = "time,roi_pct\n" + "\n".join(f"{(t0 + timedelta(days=k)).isoformat()},{r}" for k, r in enumerate(rng.choice([-20.0, 20.0], 300)))
    t_daily = read(daily_loss)
    daily_edge = "time,roi_pct\n" + "\n".join(f"{(t0 + timedelta(days=k)).isoformat()},{r}" for k, r in enumerate([12.0, 9.0, -6.0, 15.0, -4.0] * 60))
    t_edge = read(daily_edge)
    e_edge = road_exam.of_trades("edge", t_edge, live=True)
    few_groups = "time,roi_pct\n" + "\n".join(f"{(t0 + timedelta(days=k // 10, seconds=k % 10)).isoformat()},15.0" for k in range(50))
    multi_one = "time,bot,roi_pct\n" + "\n".join(f"{(t0 + timedelta(days=k, seconds=j)).isoformat()},{'A' if j % 2 else 'B'},{r}" for k, r in enumerate(best_run) for j in range(10))
    check("luck: 300 independent one-per-day trades lose no proof, and a real daily edge still passes gate 5",
          judge(t_daily)["decisions"] == 300 and judge(t_daily)["money"] == gamblers(t_daily.result, t_daily.opened, t_daily.closed)
          and judge(t_edge)["verdict"] == "real" and e_edge.gates[0].passed is True and e_edge.gates[0].seen == "300 (it takes 50)" and e_edge.gates[4].passed is True and e_edge.ready
          and judge(read(few_groups))["verdict"] == "few" and "5 decisions out of 50 trades" in words(judge(read(few_groups)))[1]
          and abs(judge(read(multi_one))["who"][0]["money"] - j_one["money"]) < 5.0)

    mine = judge(read(example()))
    page = (HOME / "luck" / "README.md").read_text(encoding="utf-8")
    top = mine["who"][0]
    check("luck: my own bots don't pass, and the README says what comes out",
          mine["verdict"] == "loses" and mine["trades"] == 1847 and f"lost {-mine['average']:.1f}% on average, and the best bot had {top['money']:.2f} where I want {PROOF * len(mine['who']):,.0f} (there are {len(mine['who'])} of them)" in page)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fooled.main()
    table = [tuple(re.findall(r"[\d.]+%", line[38:])) for line in out.getvalue().splitlines() if re.search(r"\d%\s*$", line)]
    written = [tuple(re.findall(r"(?<=\| )[\d.]+%(?= \|)", line)) for line in page.splitlines() if re.search(r"^\| [A-Z\d].*\d\.\d% \|$", line)]
    later = re.findall(r"(\d+)% after ([\d,]+) trades", out.getvalue())
    check("luck: the table in its README is what python -m luck.fooled prints", len(table) >= 5 and table[:5] == written and f"in {later[2][0]}% of the cases, and after 1,000 in {later[3][0]}%" in page and later[5][0] == "0" and int(later[7][0]) >= 99)
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "x.csv"
        file.write_text(example(), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as text:
            codes = command.main([str(file)]), command.main([str(file) + ".missing"])
        check("luck: the command prints a report, and a missing file is no crash", codes == (0, 1) and "IT LOSES MONEY" in text.getvalue() and "Bot_10_g4" in text.getvalue() and "can't open" in text.getvalue())
        check("luck: index.html is built from the newest files", (HOME / "luck" / "index.html").read_text(encoding="utf-8") == build())
        if shutil.which("node"):
            cases = [(example(), 1, 100), (FREQTRADE, 3, 100), (TRADINGVIEW, 1, 5), (BACKTESTING, 1, 100), (GERMAN, 1, 100), (ten_one, 1, 100), (daily_edge, 1, 100), (few_groups, 1, 100), (multi_one, 1, 100), *((x, 2, 100) for x in lists)]
            here = []
            for text_, tried, most in cases:
                j = judge(read(text_), tried, float(most))
                here.append([j, list(words(j))])
            file.write_text(json.dumps(cases), encoding="utf-8")
            script = 'const e = require("./luck/engine.js"); console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")).map(([t, n, m]) => { const j = e.judge(e.read(t), n, m); return [j, e.words(j)]; })))'
            there = json.loads(subprocess.run(["node", "-e", script, str(file)], capture_output=True, text=True, encoding="utf-8", cwd=HOME, check=True).stdout)
            check("luck: the browser says exactly the same as Python", _same(here, there))
            tie_csv = "\n".join(["opened_at,closed_at,roi_pct", "2026-01-01T00:00:00Z,2026-01-01T01:00:00Z,5.5", "2026-01-01T02:00:00Z,2026-01-01T03:00:00Z,-2.0", "2026-01-02T00:00:00Z,2026-01-02T01:00:00Z,-12.25", "2026-01-03T00:00:00Z,2026-01-03T01:00:00Z,12.25"])
            e_tie = road_exam.of_trades("tie", read(tie_csv), 1, True)
            tie_file = Path(folder) / "tie.csv"
            tie_file.write_text(tie_csv, encoding="utf-8")
            ex_tie = json.loads(subprocess.run(["node", "-e", 'const e = require("./luck/engine.js"), t = e.read(require("fs").readFileSync(process.argv[1], "utf8")); console.log(JSON.stringify({ gates: e.exam(t, 1, true).gates, words: e.words(e.judge(t)) }))', str(tie_file)], capture_output=True, text=True, encoding="utf-8", cwd=HOME, check=True).stdout)
            check("luck: half-to-even rounding matches Python in exam gates and summary words",
                  [(g.name, g.passed, g.seen) for g in e_tie.gates] == [(g["name"], g["passed"], g["seen"]) for g in ex_tie["gates"]] and list(words(judge(read(tie_csv)))) == ex_tie["words"])
            ex_file = Path(folder) / "ten.csv"
            ex_file.write_text(ten_one, encoding="utf-8")
            ex_js = json.loads(subprocess.run(["node", "-e", 'const e = require("./luck/engine.js"), t = e.read(require("fs").readFileSync(process.argv[1], "utf8")); console.log(JSON.stringify(e.exam(t, 1, true)))', str(ex_file)], capture_output=True, text=True, encoding="utf-8", cwd=HOME, check=True).stdout)
            check("luck: ten_at_once fails gate 1 and gate 5 in the browser with the same words as Python",
                  [(g.name, g.passed, g.seen) for g in e_one.gates] == [(g["name"], g["passed"], g["seen"]) for g in ex_js["gates"]] and e_one.passed == ex_js["passed"] == 4 and not ex_js["ready"])
    check("luck: the made-up futures are spread evenly", abs(float(noise(200_000).mean()) - 0.5) < 0.003 and abs(float((noise(200_000) < 0.1).mean()) - 0.1) < 0.003)
    _bots(check, rng)


def _bots(check: Callable[[str, bool], None], rng: np.random.Generator) -> None:
    """The bot's own "Prove it first" uses the same gamblers."""
    from db.filters import OPEN_TRADES
    from trainer.paper_ledger import PAPER_LEDGER, proof

    before = after = 0
    for _ in range(300):
        r = (np.repeat(rng.choice([-30.0, 30.0], 60), 5) + rng.normal(0, 20, 300)).clip(-100).tolist()
        times = [(100.0 * (k // 5) + k % 5, 100.0 * (k // 5) + 80) for k in range(300)]
        before, after = before + proof(r)["proven"], after + proof(r, times)["proven"]
    good = [40.0, 40.0, -30.0] * 60
    each = [(float(k), k + 0.5) for k in range(180)]
    held = proof([*good, 0.0, 0.0], [*each, (200.0, math.inf), (201.0, math.inf)])
    check("prove it first: coins that are open together and move together don't count as separate wins", before > 3 and after <= 3)
    check("prove it first: a trade that is still open is no result, and doesn't take a proof away", held["proven"] and held["trades"] == 180 and held["money"] == proof(good, each)["money"])
    db = sqlite3.connect(":memory:")
    db.executescript("CREATE TABLE positions_ledger (bot_id TEXT, entry_signal_ts_ms INTEGER, status TEXT); CREATE TABLE arena_matches (started_ts REAL, ended_ts REAL, ends_ts REAL, config_json TEXT);"
                     "INSERT INTO positions_ledger VALUES ('A', 5, 'OPEN'), ('A', 6, 'CLOSED_TP'), ('B', 7, 'PARTIAL')")
    check("prove it first: the open trades are found", db.execute(OPEN_TRADES).fetchall() == [("A", 5), ("B", 7)])
    db.close()
    was = PAPER_LEDGER.read_bytes() if PAPER_LEDGER.exists() else None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        bots, said = asyncio.run(_review(Path(folder)))
    check("prove it first: in the trainer the same results are a proof one after the other, and none when 60 trades were open at once",
          bots["Bot_01"]["proven"] is True and bots["Bot_02"]["proven"] is False and bots["Bot_01"]["proof"]["trades"] == bots["Bot_02"]["proof"]["trades"] == 180 and "Bot_01 proved itself" in said)
    check("prove it first: an AI pilot with a proof bets small again when its last 50 trades went wrong, long before the proof itself is gone",
          bots["Bot_04"]["proven"] is True and bots["Bot_03"]["proven"] is False and bots["Bot_03"]["proof"]["money"] == bots["Bot_04"]["proof"]["money"] >= 100)
    check("prove it first: this test leaves the real paper ledger alone", was == (PAPER_LEDGER.read_bytes() if PAPER_LEDGER.exists() else None))


async def _review(folder: Path) -> tuple[dict[str, Any], str]:
    """The trainer's own review of the stakes, with a ledger and a database that are thrown away."""
    import aiosqlite

    from trainer import paper_ledger, training

    path, now = folder / "ledger.json", int(time.time() * 1000)
    real = {(m, n): getattr(m, n) for m, n in ((paper_ledger, "set_proof"), (paper_ledger, "set_stake"), (training, "set_benched"), (training, "read_paper_ledger"))}
    for (module, name), function in real.items():
        setattr(module, name, functools.partial(function, path=path))
    try:
        init_db(folder / "bot.sqlite3")
        async with aiosqlite.connect(folder / "bot.sqlite3") as db:
            columns = await (await db.execute("PRAGMA table_info(positions_ledger)")).fetchall()
            trades = [("Bot_01", (400 - k) * 60_000, 30_000, k, "CLOSED_TP") for k in range(180)] + [("Bot_02", (400 - k // 60) * 60_000, 40_000, k, "CLOSED_TP") for k in range(180)] + [("Bot_01", 1000, None, 0, "OPEN")]
            trades += [(bot, (400 - k) * 60_000, 30_000, k, "CLOSED_TP") for bot in ("Bot_03", "Bot_04") for k in range(180)] + [(bot, (200 - k) * 60_000, 30_000, -1, "CLOSED_SL") for bot in ("Bot_03", "Bot_04") for k in range(50)]
            for n, (bot, ago, held, k, status) in enumerate(trades):
                row = {"position_id": f"p{n}", "bot_id": bot, "entry_signal_ts_ms": now - ago, "closed_ts_ms": now - ago + held if held else None, "net_realized_pnl_lamports": ((40, 40, -30)[k % 3] if k >= 0 else -1) * 10**6, "entry_spend_lamports": 10**8,
                       "status": status, "strategy_type": "final_stretch", "venue": "PUMPFUN", "execution_mode": "PAPER_SIMULATE_TX"}
                row.update({c[1]: "x" if "TEXT" in c[2].upper() else 0 for c in columns if c[3] and c[4] is None and c[1] not in row and not c[5]})
                await db.execute(f"INSERT INTO positions_ledger ({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
            coach = object.__new__(training.TrainingCoordinator)
            coach.svc = SimpleNamespace(conn=db, settings=SimpleNamespace(min_position_sol=0.08))
            coach._reload_engine = lambda *_a: None
            said = await coach._stake_review(SimpleNamespace(notes=[], log=lambda *_a: None), {"Bot_01": {}, "Bot_02": {}, "Bot_03": {"strategy": "pilot"}, "Bot_04": {"strategy": "final_stretch"}})
        return paper_ledger.read_paper_ledger(path)["bots"], said
    finally:
        for (module, name), function in real.items():
            setattr(module, name, function)
