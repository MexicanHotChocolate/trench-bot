"""road/: everybody takes the same exam, nobody can pass it by luck or by looking ahead, and an AI you train plays exactly like a rule. Called by tests/offline_checks.py."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from luck.engine import Trades, read
from playground import engine
from road import exam, learn
from road import page as page_of
from tools import honest, make_icon, make_invite

Check = Callable[[str, bool], None]
ROOT = Path(__file__).resolve().parents[1]


def _record(sol: list[float], gaps: list[int]) -> dict:
    x = np.cumsum(sol)
    return {"number": 7, "start": 0, "slot": np.cumsum([0, *gaps]).tolist(), "wallet": list(range(len(sol))), "sol": sol, "progress": (100 * x / 85.005).tolist(), "chance": [0.0] * len(sol), "crash": None}


def _trades(r: list[float], day_s: float = 86_400 / 10) -> Trades:
    at = np.arange(len(r)) * day_s
    return Trades(np.array(r, float), at, at + 60, [str(k) for k in range(len(r))], ["all"] * len(r))


def _said(main: Callable[[list[str]], int], *arguments: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return main(list(arguments)), out.getvalue()


def _in_the_browser(check: Check) -> None:
    """luck/engine.js gives the same answers as road/exam.py, gate by gate and word by word."""
    if not shutil.which("node"):
        return
    rng, cases = np.random.default_rng(4), []
    for k in range(120):
        n, start = int(rng.integers(1, 400)), 1_760_000_000 + int(rng.integers(0, 10**6))
        r = np.round(rng.normal(rng.choice([-3, 0, 2, 6, 15]), rng.choice([2, 10, 40]), n).clip(-100, 900), 2)
        r[rng.integers(0, n, int(rng.integers(0, 4)))] = 700
        opened = start + np.sort(rng.integers(0, 86_400 * int(rng.choice([2, 13, 40])), n))
        lines = [f"{datetime.fromtimestamp(int(o), UTC).isoformat()},{datetime.fromtimestamp(int(o) + 60, UTC).isoformat()},{x}" for o, x in zip(opened, r, strict=True)]
        one = [f"{datetime.fromtimestamp(int(o), UTC).isoformat()},{x}" for o, x in zip(opened, r, strict=True)]
        text = "\n".join(["time,roi_pct", *one] if k % 5 == 1 else ["opened_at,closed_at,roi_pct", *lines] if k % 5 else ["roi_pct", *map(str, r)])
        cases.append((text, int(rng.choice([1, 1, 30])), bool(k % 2), float(rng.choice([100, 100, 250]))))
    here = [exam.of_trades("x", read(text), tried, live, most) for text, tried, live, most in cases]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        file = Path(tmp) / "cases.json"
        file.write_text(json.dumps(cases), encoding="utf-8")
        script = 'const e = require("./luck/engine.js"); console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")).map(([t, n, l, m]) => e.exam(e.read(t), n, l, m))))'
        there = json.loads(subprocess.run(["node", "-e", script, str(file)], capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True).stdout)
    wrong = [(k, a, b) for k, (x, y) in enumerate(zip(here, there, strict=True)) for a, b in zip([(g.name, g.passed, g.seen) for g in x.gates], [(g["name"], g["passed"], g["seen"]) for g in y["gates"]], strict=True) if a != b]
    for line in wrong[:5]:
        print("   ", line)
    many = {x.passed for x in here}
    check("exam: the website says exactly the same as Python, for 120 made-up traders", not wrong and all(x.passed == y["passed"] and x.ready == y["ready"] for x, y in zip(here, there, strict=True)) and len(many) >= 5)


def check_road(check: Check) -> None:
    good = [12.0, 9.0, -6.0, 15.0, -4.0] * 60  # 300 trades in 30 days, +5.2% on average
    live, test = exam.of_trades("x", _trades(good), live=True), exam.of_trades("x", _trades(good))
    check("exam: somebody who's really good passes all six gates, but only if it was live", live.ready and test.passed == 5 and test.gates[5].passed is None and not test.ready)
    check("exam: 30 tries make the proof 30 times harder", exam.of_trades("x", _trades(good), tried=30).gates[4].seen.endswith("(it takes 3,000)"))
    lucky = exam.of_trades("x", _trades([-5.0] * 97 + [900.0, 800.0, 700.0]), live=True)
    check("exam: three lucky trades don't get anybody through", lucky.average > 15 and lucky.gates[2].passed is False and lucky.gates[4].passed is False and not lucky.ready)
    faded = exam.of_trades("x", _trades([30.0] * 60 + [-5.0] * 60), live=True)
    check("exam: who only won in the first half fails the second gate", faded.average > 0 and faded.gates[1].passed is False)
    short, thin = exam.of_trades("x", _trades(good, 600), live=True), exam.of_trades("x", _trades(good[:20], 86_400), live=True)
    check("exam: two days aren't live enough, and 20 trades aren't enough for anything", short.gates[5].passed is False and thin.gates[0].passed is False and thin.gates[5].passed is False)
    empty = exam.grade("x", [], [], 1.0)
    check("exam: a bot that never buys passes nothing", empty.passed == 0 and "NOT READY" in exam.tell(empty))

    # an AI's purchases have to cost the same as a rule's, also with late orders and at the end of a coin
    coins, same = engine.recordings()[::23], True
    for record in coins:
        for k in (7, 20, 45, len(record["slot"]) - 1):
            if 7 <= k < len(record["slot"]):
                for delay in (engine.DELAY, exam.LATE):
                    rule = lambda c, k=k: "buy" if c.trades == k + 1 else "sell" if c.holding and c.held > 30 else None  # noqa: E731
                    same &= engine.play(rule, record, delay) == learn.outcome(record, k, 30.0, delay)
    check("train: what it learns from is exactly what a rule would have made", same)
    grows = _record([5.0] + [0.5] * 60, [3] * 60)
    changed = {**grows, "sol": grows["sol"][:30] + [-0.1] * 31, "progress": grows["progress"][:30] + [1.0] * 31}
    look = learn.module(learn.EXAMPLE).look
    (at, x), (at2, x2) = learn.moments(look, grows), learn.moments(look, changed)
    early = at < 30
    check("train: what an AI sees never depends on what comes later", early.sum() > 5 and np.array_equal(at, at2) and np.array_equal(x[early], x2[early]) and not np.array_equal(x[~early], x2[~early]))

    _in_the_browser(check)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        own = Path(tmp) / "own.py"
        shutil.copyfile(learn.EXAMPLE, own)
        untrained = _said(exam.main, str(own))
        shutil.copyfile(learn.trained(learn.EXAMPLE), learn.trained(own))
        copied = exam.of_rule(own)
        own.write_text(own.read_text(encoding="utf-8").replace("coin.trades,", "coin.trades * 2,"), encoding="utf-8")
        stale = _said(exam.main, str(own))
        own.write_text("def look(coin):\n    return [1] * (1 + coin.trades % 2)\n", encoding="utf-8")
        uneven = _said(learn.main, str(own))
        own.write_text("def look(coin):\n    return [coin.nothing]\n", encoding="utf-8")
        broken = _said(learn.main, str(own))
        own.write_text("HOLD = 10\n\n\ndef look(coin):\n    return [coin.price, coin.wallets, coin.recent(5).sol]\n", encoding="utf-8")
        done = _said(learn.main, str(own))
        after = _said(exam.main, str(own), "--tried", "3")
        gone = [_said(exam.main, str(Path(tmp) / name)) for name in ("nofile.csv", "nofile.py")]
    check("exam: a file that isn't there is said in words", all(code == 1 and "There is no file" in text and "Errno" not in text for code, text in gone))
    check("train: without training, or changed since then, it says what to do", untrained[0] == stale[0] == 1 and "hasn't learned anything yet" in untrained[1] and "has changed since it was trained" in stale[1])
    check("train: a mistake in the file is said in words", uneven[0] == broken[0] == 1 and "same amount of numbers" in uneven[1] and "AttributeError" in broken[1])
    check("train: a new AI learns in one go and can take the exam", done[0] == 0 and "looks at 3 numbers" in done[1] and "always sells after 10 s" in done[1] and after[0] == 0 and "of 6" in after[1] and "(it takes 300)" in after[1])

    newer = [c for c in engine.recordings() if c["start"] >= engine.NEWER][:200]
    falls = [{**c, "sol": [c["sol"][0]] + [-0.01] * (len(c["sol"]) - 1), "progress": [c["progress"][0] * 0.9 ** k for k in range(len(c["sol"]))]} for c in newer]
    alone, twice = exam.of_rule(learn.EXAMPLE, 1), exam.of_rule(learn.EXAMPLE, 1, [*newer, *falls])
    buyer = exam.of_rule(ROOT / "playground" / "rules" / "buy_everything.py", 1, falls)
    check("exam: with a second day, winning on one of them isn't enough", alone.gates[1].passed is True and "on another day" in buyer.gates[1].seen and buyer.gates[1].passed is False and twice.average == alone.average and twice.gates[2:] == alone.gates[2:])
    check("exam: an AI that has learned the second day can't be tested on it", learn.learned_more(exam.BOTS / "more_ai.py") and not learn.learned_more(learn.EXAMPLE))

    board = exam.everybody()
    page = (ROOT / "README.md").read_text(encoding="utf-8")
    first = next(c for c in board if c.who == "first_ai")
    check("exam: the table in the README is what comes out", exam.table(board) in page)
    front = (ROOT / "index.html").read_text(encoding="utf-8")
    seen = first.gates[1].seen
    typed = [f"{first.average:+.0f}% per trade. And it still fails", f"traded {seen.split(' on ')[1]} that it had never seen", f"{sum(c['start'] < engine.NEWER for c in engine.recordings())} real launches", f"{honest.facts()['recorded'].mean():+.1f}% per trade", f"it lost {-exam.of_mine().average:.1f}%"]
    check("front page: it shows what comes out of the exam, also in the text", page_of.build(board) == front and all(t in front for t in typed))
    everywhere = [(ROOT / folder / "index.html").read_text(encoding="utf-8") for folder in ("luck", "playground", "radar")]
    check("front page: every page has the same logo and leads back to it", all(make_icon.PATH in p and '<a class="mark" href="https://mexicanhotchocolate.github.io/trench-bot/">' in p or '<nav><a href="https://mexicanhotchocolate.github.io/trench-bot/">' in p for p in everywhere) and make_icon.PATH in front
          and make_icon.PATH in (ROOT / "ui" / "desktop" / "index.html").read_text(encoding="utf-8") and (ROOT / "images" / "road.svg").read_text(encoding="utf-8") == make_icon.road())
    check("front page: the invitation to the Discord is the same one everywhere, and people who don't want animations get none", (ROOT / "images" / "discord.svg").read_text(encoding="utf-8") == make_invite.banner() and make_invite.DISCORD in front
          and all(set(re.findall(r"https://discord\.gg/\w+", text)) == {make_invite.LINK} for text in (front, page, (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8"))) and all("prefers-reduced-motion:reduce" in text for text in (front, make_invite.banner())))
    check("exam: copying an example doesn't change its result", copied.gates == first.gates and first.average > 10 and first.gates[2].passed is False)
    check("exam: nobody has passed so far, and the README says so", not any(c.ready for c in board) and "Nobody has passed it yet" in page)
