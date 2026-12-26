"""The playground must not lie: no look into the future, all fees, late orders. Called by tests/offline_checks.py."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import playground.__main__ as command
from playground import engine


def _record(sol: list[float], gaps: list[int], wallets: list[int] | None = None, crash: int | None = None) -> dict[str, Any]:
    x = np.cumsum(sol)
    return {"number": 7, "start": 0, "slot": np.cumsum([0, *gaps]).tolist(), "wallet": wallets or list(range(len(sol))), "sol": sol, "progress": (100 * x / 85.005).tolist(), "chance": [k / 100 for k in range(len(sol))], "crash": crash}


def _said(*arguments: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = command.main(list(arguments))
    return code, out.getvalue()


def check_playground(check: Callable[[str, bool], None]) -> None:
    from trainer.paper_ledger import proof

    flat = _record([10.0] + [0.0001] * 40, [5] * 40)
    buy_and_hold = lambda c: "buy" if c.trades == 10 else "sell" if c.held > 10 else None  # noqa: E731
    same = engine.play(buy_and_hold, flat)
    fees = 100 * ((0.1 / 1.0125 * 0.9875 - 0.0005) / 0.1005 - 1)
    check("playground: when the price stands still you lose exactly the fees", same is not None and abs(same.result - fees) < 0.05)

    # the price doubles in the two blocks after the signal: whoever is late pays it
    jump = _record([10.0] + [0.1] * 9 + [20.0] + [0.0001] * 40, [5] * 9 + [1] + [5] * 40)
    late, instant = engine.play(buy_and_hold, jump), engine.play(buy_and_hold, jump, delay=0)
    check("playground: an order is late, so a jump right after the signal is paid and not won", late.result < 0 < 50 < instant.result)
    dump = _record([10.0] + [0.5] * 30 + [-24.0] + [0.0001] * 5, [5] * 30 + [1] + [5] * 5, crash=31)
    out = engine.play(lambda c: "buy" if c.trades == 10 else "sell" if c.holding and c.trades == 31 else None, dump)
    check("playground: selling one block before the crash is too late, and that is counted", out.crashed and out.result < -40)

    seen: list[tuple] = []

    def spy(c: engine.Coin) -> None:
        r = c.recent(20)
        seen.append((c.trades, c.wallets, c.sellers, c.came_back, round(c.age, 3), r.buys, r.sells, round(r.sol, 3), c.creator_sol, c.creator_sold, c.last_sol))

    mixed = _record([5.0, 1.0, 1.0, -0.5, 1.0, 1.0, -2.0, 1.0, 0.7, 1.0], [10] * 9, [0, 1, 2, 1, 3, 1, 0, 2, 4, 1])
    engine.play(spy, mixed)
    check("playground: rules start at trade 8, and what they see is only the past",
          [s[0] for s in seen] == [8, 9, 10] and seen[0][1:4] == (4, 2, 2) and seen[1][1:4] == (5, 2, 2) and seen[0][5:8] == (8 - 2, 2, 7.5) and seen[0][8:] == (5.0, True, 1.0)
          and abs(seen[2][4] - 90 * engine.SLOT_S) < 1e-6)
    public = {n for n in vars(engine.Coin()) if not n.startswith("_")}
    check("playground: nothing a rule can read says how the coin ends", not public & {"crash", "crashed", "end", "result", "future", "number"})

    rng = np.random.default_rng(1)
    trades = lambda results: [engine.Trade(k, 0.0, 50.0, r, False, 100 * k) for k, r in enumerate(results)]  # noqa: E731
    results = rng.normal(2, 30, 60).tolist()
    check("playground: the gamblers are the same as in the bot", abs(engine.gamblers(trades(results)) - proof(results)["money"]) < 0.01)
    reached = sum(max(engine.gamblers(trades(r[:k])) for k in range(10, 201, 10)) >= 100 for r in rng.choice([-50.0, 50.0], (300, 200)).tolist())
    check("playground: a rule without an edge gets a proof in at most 1 of 100 cases", reached <= 8)

    old, new, trades = engine.test(command.load(command.RULES / "buy_everything.py"))
    check("playground: the recorded coins are split by time, and buying everything loses", old.coins + new.coins == 1483 and new.coins == 871 and new.high < 0 and len(trades) == old.trades + new.trades)
    page = (command.RULES.parent / "README.md").read_text(encoding="utf-8")
    table = {m[1]: m.groups()[1:] for m in re.finditer(r"^\| `(\w+)`: [^|]+\| (\d+) \| (\d+)% \| (\S+)% \| (\S+)% \|$", page, re.M)}
    real_scores = {p.stem: engine.test(command.load(p))[1] for p in command.RULES.glob("*.py")}
    check("playground: the table in its README says what the rules really make",
          table == {n: (str(s.trades), f"{s.won:.0%}"[:-1], f"{s.average:+.1f}", f"{s.typical:+.1f}") for n, s in real_scores.items()} and len(table) >= 7)
    from playground.page import build, packed

    packed_coins = Path(tempfile.gettempdir()) / "trench_playground.bin"
    packed_coins.write_bytes(packed())
    script = """const fs = require("fs"), e = require("./playground/engine.js"), { RULES } = require("./playground/rules.js"), b = fs.readFileSync(process.argv[1]), out = {};
const d = e.unpack(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
for (const [name, code] of Object.entries(RULES)) { const r = e.test(new Function(code + "; return rule;")(), d); out[name.toLowerCase().replaceAll(" ", "_")] = [r.fresh, r.old].flatMap((s) => [s.trades, s.average, s.typical, s.crashed, s.money]); }
console.log(JSON.stringify(out));"""
    if shutil.which("node"):
        there = json.loads(subprocess.run(["node", "-e", script, str(packed_coins)], capture_output=True, text=True, cwd=Path(__file__).parents[1], check=True).stdout)
        here = {p.stem: [v for s in (new, old) for v in (s.trades, s.average, s.typical, s.crashed, s.money)] for p in command.RULES.glob("*.py") for old, new, _ in [engine.test(command.load(p))]}
        check("playground: the browser makes exactly the same trades as Python", there.keys() == here.keys() and all(np.allclose(there[n], here[n], atol=1e-9) for n in here))
    page_now = (command.RULES.parent / "index.html").read_text(encoding="utf-8")
    strip = lambda page: re.sub(r'(<script id="data"[^>]*>)[^<]*', r"\1", page)  # noqa: E731 (the same data can be squeezed differently on another system)
    check("playground: its page is built from the current files", strip(page_now) == strip(build()))
    needs = subprocess.run([sys.executable, "-c", "import sys, playground.__main__, playground.engine as e; e.recordings(); print(sorted({m.split('.')[0] for m in sys.modules} & {'solders', 'streams', 'chain', 'config', 'pydantic', 'sklearn', 'scipy', 'orjson', 'tools', 'trainer'}))"],
                           capture_output=True, text=True, cwd=Path(__file__).parents[1], check=False)
    check("playground: it needs nothing but NumPy", needs.stdout.strip() == "[]")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        real, command.TRIED = command.TRIED, Path(folder) / "tried.json"
        try:
            mine = Path(folder) / "mine.py"
            example = (command.RULES / "buy_everything.py").read_text(encoding="utf-8")
            mine.write_text(example, encoding="utf-8")
            _said(str(mine))  # an example does not count
            mine.write_text(example.replace("> 15", "> 25"), encoding="utf-8")
            first, again = _said(str(mine)), _said(str(mine))
            mine.write_text(example.replace("> 15", "> 20"), encoding="utf-8")
            second = _said(str(mine))
            mine.write_text("def rule(coin):\n    return coin.nothing\n", encoding="utf-8")
            broken = _said(str(mine))
            mine.write_text("def rule(coin):\n    return True\n", encoding="utf-8")
            wrong = _said(str(mine))
            mine.write_text("x = 1\n", encoding="utf-8")
            empty = _said(str(mine))
        finally:
            command.TRIED = real
    check("playground: it counts how many different rules have seen the test, and running one again does not count twice",
          first[0] == 0 and "You have tried" not in first[1] + again[1] and "You have tried 2 rules" in second[1])
    check("playground: a mistake in a rule is explained in one line, with the place", broken[0] == 1 and "line 2" in broken[1] and "AttributeError" in broken[1] and '"buy", "sell" or nothing' in wrong[1] and "needs a function called rule" in empty[1])
    lucky = engine.Score(871, 50, 0.6, 9.0, 2.0, 0.5, 1.0, 20.0, 4.0, 0, 150.0)
    check("playground: the more rules were tried, the more proof it takes", command.verdict(lucky, 1).startswith("PROVEN") and "proof takes 300" in command.verdict(lucky, 3))
