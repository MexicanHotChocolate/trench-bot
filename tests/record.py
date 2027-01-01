"""tools/record.py: it stops nicely, never uses more internet than it may, and knows if a trade is missing. Called by tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from tools import record as r

Check = Callable[[str, bool], None]
TOKENS = 1_073_000_000_000_000


def _coin(deals: list[int]) -> list[tuple[int, int, int, int, int]]:
    """SOL of every trade in lamports, below zero for a sale."""
    sol, out = r.START, []
    for paid in deals:
        before = r.START * TOKENS // sol
        sol += paid
        after = r.START * TOKENS // sol
        out.append((int(paid > 0), abs(paid), abs(after - before), sol, after))
    return out


def _quiet(call: Callable[[], object]) -> tuple[object, str]:
    with contextlib.redirect_stdout(io.StringIO()) as said:
        return call(), said.getvalue()


def check_record(check: Check, logs: list[str]) -> None:
    coin = _coin([10**9, 3 * 10**8, -2 * 10**8, 5 * 10**8, -10**8, 7 * 10**8, 10**8, 2 * 10**8, 10**9])
    check("record: a coin is complete if every trade begins where another one ended, in any order", r.chain(coin) and r.chain(coin[::-1]))
    check("record: one missing trade is enough to notice, also the very first one", not r.chain(coin[:4] + coin[5:]) and not r.chain(coin[1:]))

    def message(sign: str, err: object = None) -> dict[str, object]:
        return {"context": {"slot": 7}, "value": {"signature": sign, "err": err, "logs": logs}}

    async def ear(tape: r.Tape) -> None:
        for sign, err in (("a", None), ("a", None), ("b", {"InstructionError": 1}), (r.PRETEND, None)):
            tape.hear(message(sign, err))
        tape.bytes += 3_000_000
        await asyncio.sleep(60)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        check("record: stopping when nothing runs does no harm", _quiet(lambda: r.stop(home))[0] == 0 and not (home / "stop").exists())
        kept: list[object] = []
        running = threading.Thread(target=lambda: kept.append(asyncio.run(r.record(r.Tape(home / "x.sqlite3"), home, 1, 1, ear))))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            running.start()
            while r.running(home) is None:
                time.sleep(0.05)
            began = time.time()
            stopped = r.stop(home)
            running.join(10)
        check("record: the off switch works within seconds, says that everything is saved and leaves nothing running", stopped == 0 and kept == ["you stopped it"] and time.time() - began < 5 and "everything is saved" in said.getvalue() and r.running(home) is None and not (home / "stop").exists())
        db = sqlite3.connect(home / "x.sqlite3")
        signs, made = {s for (s,) in db.execute("SELECT signature FROM trades")}, db.execute("SELECT count(*) FROM created").fetchone()[0]
        db.close()
        check("record: the last trades are in the file, each one once, without failed and pretended ones", signs == {"a"} and made == 1)
        why, _ = _quiet(lambda: asyncio.run(r.record(r.Tape(home / "y.sqlite3"), home, 1, 0.002, ear)))
        late, _ = _quiet(lambda: asyncio.run(r.record(r.Tape(home / "z.sqlite3"), home, 0, 1, ear)))
        check("record: it stops by itself when the internet or the time is used up", "internet" in str(why) and "hours" in str(late) and json.loads((home / "now.json").read_text(encoding="utf-8"))["ended"] == late)
