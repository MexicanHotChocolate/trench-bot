"""Records every trade on pump.fun, so that the AI gets more days to learn from.  python -m tools.record [--hours 24] [--gb 20]

It only listens to the free Solana server, without a key. It stops by itself after so many hours or so much internet, whatever comes first. To stop it
earlier, double-click stop_recording.bat (or  python -m tools.record --stop, or Ctrl+C in its window). Then it writes down the last trades, closes the file and says
how much it heard. Even if the PC goes off, only the last five seconds are gone.

  --status   is it running, and how much internet has it used?
  --check    how many coins did it hear completely? The free server loses trades, and a coin with a hole is no use for training

It takes 1.5 to 1.8 GB an hour (measured on January 1, 2027), so 20 GB are about 12 hours. The files are in data/recordings/days. They're full of wallet addresses, so they stay on this PC (Git ignores data/).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import psutil
import websockets
from websockets.asyncio.client import ClientConnection

from cookbook._listen import SERVER

HOME = Path(__file__).resolve().parents[1] / "data" / "recordings" / "days"
HOURS, GB = 24.0, 20.0
SAVE_S, TELL_S, QUIET_S = 5.0, 600.0, 30.0  # write it down, say something, and call again if nobody said anything for so long
PRETEND = "1" * 64  # somebody only tried a transaction, it never happened
LEAST, START, CLOSE = 8, 30_000_000_000, 5_000_000  # trades, and the lamports a new curve starts with
STARTED = re.compile(r"^Program (\w+) invoke \[1\]")
TABLES = """PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS trades(signature TEXT, mint TEXT, slot INTEGER, ts INTEGER, user_address TEXT, is_buy INTEGER, sol_amount INTEGER, token_amount INTEGER, v_sol INTEGER, v_tok INTEGER, real_sol INTEGER, real_tok INTEGER, rx REAL, route TEXT, mayhem INTEGER);
CREATE TABLE IF NOT EXISTS created(mint TEXT PRIMARY KEY, creator TEXT, slot INTEGER, ts REAL, normal INTEGER);
CREATE TABLE IF NOT EXISTS gaps(at REAL, until REAL, why TEXT);"""


class Tape:
    """One recording."""

    def __init__(self, file: Path) -> None:
        from chain.pump_state import pump_codec

        file.parent.mkdir(parents=True, exist_ok=True)
        self.file, self.db, self.codec = file, sqlite3.connect(file), pump_codec()
        self.db.executescript(TABLES)
        self.rows: list[tuple[Any, ...]] = []
        self.seen: OrderedDict[str, None] = OrderedDict()
        self.trades = self.launches = self.gaps = self.bytes = 0
        self.lost_at: float | None = None

    def hear(self, result: dict[str, Any]) -> None:
        """One transaction, as the server sends it."""
        from solders.pubkey import Pubkey

        from chain.pump_state import TradeTick

        value, slot, now = result["value"], result["context"]["slot"], time.time()
        sign = value["signature"]
        if value["err"] is not None or sign == PRETEND or sign in self.seen:
            return
        self.seen[sign] = None
        if len(self.seen) > 50_000:
            self.seen.popitem(last=False)
        logs = value["logs"] or []
        for name, body in self.codec.decode_log_events(logs):
            if name == "CreateEvent":
                normal = not body.get("is_mayhem_mode") and body.get("quote_mint", Pubkey.default()) == Pubkey.default()
                self.launches += 1
                self.db.execute("INSERT OR IGNORE INTO created VALUES(?,?,?,?,?)", (str(body["mint"]), str(body["creator"]), slot, now, int(normal)))
            elif name == "TradeEvent" and (t := TradeTick.from_event(body)).is_sol_paired:
                route = next((m.group(1) for line in logs if (m := STARTED.match(line)) and not m.group(1).startswith(("ComputeBudget", "1111", "AToken", "Token"))), "?")
                a = t.after
                row = (sign, str(t.mint), slot, t.timestamp, str(t.user), int(t.is_buy), t.sol_amount, t.token_amount, a.virtual_sol_reserves, a.virtual_token_reserves, a.real_sol_reserves, a.real_token_reserves, now, route, int(t.mayhem_mode))
                if max(x for x in row if isinstance(x, int)) < 2**63:  # more doesn't fit, and isn't real
                    self.rows.append(row)
                    self.trades += 1

    def lost(self) -> None:
        if self.lost_at is None:
            self.lost_at = time.time()
            self.gaps += 1

    def back(self, why: str) -> None:
        if self.lost_at is not None:
            self.db.execute("INSERT INTO gaps VALUES(?,?,?)", (self.lost_at, time.time(), why))
            self.lost_at = None

    def save(self) -> None:
        self.db.executemany(f"INSERT INTO trades VALUES({','.join('?' * 15)})", self.rows)
        self.rows.clear()
        self.db.commit()

    def close(self) -> None:
        self.back("stopped")
        self.save()
        self.db.close()


def counting(tape: Tape) -> type[ClientConnection]:
    """A connection that counts what really comes through the line, still compressed."""

    class Counting(ClientConnection):
        def data_received(self, data: bytes) -> None:
            tape.bytes += len(data)
            super().data_received(data)

    return Counting


async def listen(tape: Tape) -> None:
    """The free server hangs up every half a minute or so. So a second line is always open and quiet, and takes over right away."""
    from chain.constants import PUMP_PROGRAM_ID

    ask = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "logsSubscribe", "params": [{"mentions": [str(PUMP_PROGRAM_ID)]}, {"commitment": "confirmed"}]})

    async def call() -> ClientConnection:
        return await websockets.connect(SERVER, max_size=None, max_queue=None, create_connection=counting(tape))

    wait, why, spare = 1.0, "", asyncio.create_task(call())
    try:
        while True:
            heard, mine = False, spare
            try:
                line = await mine
                spare = asyncio.create_task(call())
                try:
                    await line.send(ask)
                    while True:
                        said = json.loads(await asyncio.wait_for(line.recv(), QUIET_S))
                        if "error" in said:
                            raise OSError(str(said["error"]))
                        if result := said.get("params", {}).get("result"):
                            tape.back(why)
                            heard, wait = True, 1.0
                            tape.hear(result)
                finally:
                    await line.close()
            except (OSError, TimeoutError, websockets.WebSocketException) as exc:
                tape.lost()
                why = type(exc).__name__
                if not heard:  # it doesn't want us right now, so don't be a pest
                    await asyncio.sleep(wait)
                    wait = min(60.0, wait * 2)
                if spare is mine:
                    spare = asyncio.create_task(call())
    finally:
        spare.cancel()
        if spare.done() and not spare.cancelled() and spare.exception() is None:
            await spare.result().close()


def tell(home: Path, tape: Tape, began: float, ended: str = "") -> dict[str, Any]:
    """Leaves a note for --status and --stop."""
    note = {"pid": os.getpid(), "file": tape.file.name, "began": began, "now": time.time(), "gb": round(tape.bytes / 1e9, 3), "trades": tape.trades, "launches": tape.launches, "gaps": tape.gaps, "ended": ended}
    part = home / "now.part"
    part.write_text(json.dumps(note), encoding="utf-8")
    try:
        part.replace(home / "now.json")
    except PermissionError:  # somebody is reading it right now. The next one comes in five seconds
        pass
    return note


def words(note: dict[str, Any]) -> str:
    return f"{(note['now'] - note['began']) / 3600:.1f} hours, {note['gb']:.2f} GB of internet, {note['launches']:,} launches, {note['trades']:,} trades, lost the connection {note['gaps']} times"


def running(home: Path) -> dict[str, Any] | None:
    """The note of the recording that is going on right now."""
    try:
        note = json.loads((home / "now.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return note if not note["ended"] and psutil.pid_exists(note["pid"]) and time.time() - note["now"] < 60 else None


async def record(tape: Tape, home: Path, hours: float, gb: float, ear: Any = listen) -> str:
    """Until somebody stops it or a limit is reached. Returns why it stopped."""
    began, told, saved, stop = time.time(), time.time(), time.time(), home / "stop"
    stop.unlink(missing_ok=True)
    tell(home, tape, began)
    ears, why = asyncio.create_task(ear(tape)), ""
    try:
        while not why:
            await asyncio.sleep(0.5)
            now = time.time()
            if now - saved > SAVE_S:
                tape.save()
                note, saved = tell(home, tape, began), now
                if now - told > TELL_S:
                    told = now
                    print(f"{time.strftime('%H:%M')}  {words(note)}", flush=True)
            if stop.exists():
                why = "you stopped it"
            elif now - began >= hours * 3600:
                why = f"{hours:g} hours are over"
            elif tape.bytes >= gb * 1e9:
                why = f"{gb:g} GB of internet are used up"
            elif ears.done():
                ears.result()  # says what went wrong
                why = "nobody is listening anymore"
    except asyncio.CancelledError:
        why = "you stopped it"
    finally:
        ears.cancel()
        tape.close()
        stop.unlink(missing_ok=True)
        print(f"Stopped, {why or 'something went wrong'}. {words(tell(home, tape, began, why or 'an error'))}.\nEverything is saved in {tape.file}", flush=True)
    return why


def chain(trades: list[tuple[int, int, int, int, int]]) -> bool:
    """(buy?, SOL, tokens, SOL in the curve afterwards, tokens in the curve afterwards). True if not a single trade is missing since the launch: then every trade
    begins exactly where another one ended. The order doesn't matter, trades of one block arrive mixed up."""
    after = {tok for *_, tok in trades}
    first = [(v_sol - sol if buy else v_sol + sol) for buy, sol, tokens, v_sol, tok in trades if (tok + tokens if buy else tok - tokens) not in after]
    return len(first) == 1 and abs(first[0] - START) < CLOSE


def complete(file: Path) -> tuple[int, int]:
    """(normal coins with enough trades that were launched during the recording, how many of them have no hole)"""
    db = sqlite3.connect(f"file:{file.as_posix()}?mode=ro", uri=True)
    coins: dict[str, list[Any]] = {}
    for mint, *trade in db.execute("SELECT mint, is_buy, sol_amount, token_amount, v_sol, v_tok FROM trades WHERE mint IN (SELECT mint FROM created WHERE normal)"):
        coins.setdefault(mint, []).append(tuple(trade))
    db.close()
    enough = [c for c in coins.values() if len(c) >= LEAST]
    return len(enough), sum(map(chain, enough))


def stop(home: Path, patience: float = 30.0) -> int:
    if running(home) is None:
        print("Nothing is recording right now, so it isn't using any internet.")
        return 0
    (home / "stop").touch()
    print("Stopping ...", flush=True)
    end = time.time() + patience
    while time.time() < end:
        time.sleep(0.5)
        if running(home) is None:
            note = json.loads((home / "now.json").read_text(encoding="utf-8"))
            print(f"It's off, and everything is saved. {words(note)}.")
            return 0
    print("It doesn't answer. Close its window, then it's off for sure. At most the last five seconds are gone.")
    return 1


def main(arguments: list[str] | None = None, home: Path = HOME) -> int:
    ask = argparse.ArgumentParser(prog="python -m tools.record", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--hours", type=float, default=HOURS)
    ask.add_argument("--gb", type=float, default=GB)
    for name in ("stop", "status", "check"):
        ask.add_argument(f"--{name}", action="store_true")
    a = ask.parse_args(arguments)
    if a.stop:
        return stop(home)
    note = running(home)
    if a.status:
        print(f"It's recording: {words(note)}." if note else "Nothing is recording right now.")
        return 0
    if a.check:
        for file in sorted(home.glob("*.sqlite3")):
            many, whole = complete(file)
            print(f"{file.stem}: {whole:,} of {many:,} coins are complete ({whole / max(1, many):.0%})")
        return 0
    if note:
        print(f"It's already recording: {words(note)}.")
        return 1
    tape = Tape(home / f"{time.strftime('%Y-%m-%d_%H%M')}.sqlite3")
    print(f"Recording for {a.hours:g} hours or {a.gb:g} GB of internet, whatever comes first. To stop it: stop_recording.bat", flush=True)
    try:
        asyncio.run(record(tape, home, a.hours, a.gb))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
