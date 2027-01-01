"""start.py: every number in the menu leads somewhere, and nothing big happens without asking. Called by tests/offline_checks.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import start
from tests.stranger import hears

Check = Callable[[str, bool], None]


def check_start(check: Check) -> None:
    ran: list[tuple[str, ...]] = []
    answers: list[str] = []
    real = start.run, start.set_up, start.PAST
    said = io.StringIO()

    def ask(question: str) -> str:
        said.write(question)
        return answers.pop(0)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(said):
        try:
            start.run, start.set_up, start.PAST = (lambda *a: (ran.append(a), 0)[1]), (lambda: None), Path(tmp)
            answers = ["1", "2", "3", '"my trades.csv"', "3", "", "4", "", "y", "5", "y", "5", "n", "6", "8", "nonsense", "q"]
            start.main([], ask)
            menu, ran = ran, []
            before = said.getvalue()
            only = start.main(["setup"], ask)
            quiet = not ran and only == 0
            missing = start.main(["past"], ask)
            (Path(tmp) / "2026-10-15" / "coins").mkdir(parents=True)
            (Path(tmp) / "2026-10-15" / "one.parquet").touch()
            told = said.getvalue()[len(before):]
            answers = ["n"]
            start.main(["past"], ask)  # without pyarrow it asks first, with it it begins
        finally:
            start.run, start.set_up, start.PAST = real
    def nobody(_question: str) -> str:
        raise EOFError

    def menu_then_nobody(question: str) -> str:
        return "3" if question.startswith("What") else nobody(question)

    ran, alone = [], io.StringIO()
    try:
        start.run, start.set_up = (lambda *a: (ran.append(a), 0)[1]), (lambda: None)
        with contextlib.redirect_stdout(alone):
            ends = [start.main([what], nobody) for what in ("live", "bot", "luck")] + [start.main([], nobody), start.main([], menu_then_nobody)]
    finally:
        start.run, start.set_up = real[:2]
    check("start: if nobody can answer it starts nothing and doesn't crash", ends == [0] * 5 and not ran and alone.getvalue().count("Nobody is here") == 4)
    check("start: the test on fresh computers knows 10 launches from none", hears("10 launches and 98 trades heard") and hears("1,200 launches and 5 trades heard") and not hears("0 launches and 0 trades heard") and not hears(""))
    went: list[str] = []
    real_why, installs = start.why, start.set_up
    start.why, start.set_up = (lambda rest, _: (went.append(f"gap {rest}"), 0)[1]), (lambda: went.append("set up"))
    try:
        start.main(["gap", "folder"], ask)
    finally:
        start.why, start.set_up = real_why, installs
    check("start: gap needs nothing to be installed, and takes a folder", went == ["gap ['folder']"] and "gap" in start.MENU)
    modules = [a[1] for a in menu if a[0] == "-m"]
    check("start: every number in the menu starts something that exists", len(menu) == 8 and all(importlib.util.find_spec(m) for m in modules) and menu[2:5] == [("-m", "road.exam", "my trades.csv"), ("-m", "road.exam"), ("-m", "road.live", "my_bots/my_ai.py")] and menu[-1] == ("-m", "tools.honest") and importlib.util.find_spec("tools.new_day") is not None)
    check("start: setup only installs and starts nothing", quiet)
    taken = {p.stem for folder in ("tools", "road", "tests") for p in (Path(start.HOME) / folder).glob("*.py")} & set(sys.stdlib_module_names)
    check("start: no file has the name of a part of Python, or everything next to it stops working", not taken)
    check("start: the bot only runs after a yes, and it says how much internet that takes", "0.8 GB" in before and sum(a in (("-m", "ui.desktop_app"), ("main.py",)) for a in menu) == 1)
    check("start: without a past day it says where to get one", missing == 1 and "huggingface.co/datasets/pumpdatafun" in told and "1.5 GB" in told and "pumpdata.fun/pump-fun-bulk-data/free-day" in told)
