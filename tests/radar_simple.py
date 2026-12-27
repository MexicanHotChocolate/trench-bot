"""The radar as a package (radar/simple.py). Called by tests/offline_checks.py."""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from radar.predict import Radar
from radar.simple import CURVE_SOL, EXAMPLE, START_SOL, crash_chance, main, read_csv
from radar.watch import Watch


def _said(*arguments: str) -> tuple[int, str]:
    out, real = io.StringIO(), sys.argv
    sys.argv = ["crash-radar", *arguments]
    try:
        with contextlib.redirect_stdout(out):
            return main(), out.getvalue()
    finally:
        sys.argv = real


def check_simple(check: Callable[[str, bool], None]) -> None:
    rng, k = np.random.default_rng(4), 32_190.0
    worst = 0.0
    for _ in range(6):  # coins on the real curve: people buy, some sell a part or everything
        x, slot, held, trades, watch = START_SOL, 1000, {}, [], Watch(b"w0", 1000)
        for n in range(70):
            who = f"w{n}" if n == 0 or rng.random() < 0.7 else f"w{rng.integers(0, n)}"
            slot += int(rng.integers(0, 6)) if n else 0
            sells = held.get(who, 0) > 0 and rng.random() < 0.6
            before = x
            if sells:
                tokens = held[who] * (1.0 if rng.random() < 0.7 else 0.5)
                x = k / (k / x + tokens / 1e6)
            else:
                x += 15.0 if n == 0 else float(rng.exponential(0.4))
                tokens = (k / before - k / x) * 1e6
            held[who] = held.get(who, 0) + (-tokens if sells else tokens)
            trades.append((who, x - before, tokens, slot))
            watch.trade(who.encode(), not sells, abs(x - before), tokens, slot, 100 * (x - START_SOL) / CURVE_SOL)
        worst = max(worst, abs(crash_chance(trades, suspects=False).chance - Radar.load().chance(np.array(watch.rows))))
    check("simple radar: plain trades give the same chance as the way the bot listens", worst < 1e-6)
    trades = read_csv(EXAMPLE)
    early, late = crash_chance(trades[:60]), crash_chance(trades[:5])
    check("simple radar: the example rings, names wallets of the file, and with five trades it has no opinion",
          early.alarm and early.chance > 0.7 and len(early.suspects) > 25 and set(early.suspects) <= {t[0] for t in trades} and late.chance is None and not late.alarm)
    renamed = [(hash(t[0]), *t[1:]) for t in trades[:60]]
    check("simple radar: the names of the wallets do not matter", crash_chance(renamed).chance == early.chance)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        bad = Path(folder) / "bad.csv"
        bad.write_text("wallet,sol\na,1\n", encoding="utf-8")
        code, text = _said(str(bad))
        lost, missing = _said(str(Path(folder) / "nothing.csv"))
    ok, shown = _said("--example")
    check("simple radar: the command shows the example, and says plainly when a file is missing or wrong", ok == 0 and shown.count("ALARM") == 5 and code == 2 and "needs the columns" in text and lost == 2 and "no file" in missing)
    needs = subprocess.run([sys.executable, "-c", "import sys, radar.simple; print(sorted({m.split('.')[0] for m in sys.modules} & {'solders', 'streams', 'chain', 'config', 'pydantic', 'sklearn', 'scipy', 'orjson', 'tools'}))"],
                           capture_output=True, text=True, cwd=Path(__file__).parents[1], check=False)
    check("simple radar: it needs nothing but NumPy, so it can be installed alone", needs.stdout.strip() == "[]")
