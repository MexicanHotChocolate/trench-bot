"""What a run of many days needs: a backup that works and stays small, jobs that don't fill the memory, and a PC that slept. Called by
tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace


def check_backup(check: Callable[[str, bool], None]) -> None:
    import trainer.tournament as tournament
    from db.schema import open_writer

    async def night(home: Path) -> tuple[dict[str, str], int]:
        path = home / "bot.sqlite3"
        service = object.__new__(tournament.TrainerService)
        service.settings, service.status, service.db = SimpleNamespace(db_path=path), {}, await open_writer(path)
        try:
            await service.db.executemany("INSERT INTO kv_state (key, value) VALUES (?, 'x')", [(f"k{n}",) for n in range(500)])
            await service.db.executemany("INSERT INTO trades (mint, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok) VALUES "
                                         "('m', ?, 'u', 1, 1, 1, 1, 1, 1, 1)", [(n,) for n in range(3000)])
            await service.db.commit()
            folder = home / "backups"
            folder.mkdir()
            (folder / f"trench-{tournament._utc_date()}.part").write_bytes(b"the PC was switched off here")
            thrown = await service._throw_away("trades", 2000, 300)
            assert thrown == 2000 and (await (await service.db.execute("SELECT min(ts) FROM trades")).fetchone())[0] == 2000, "old trades are still there"
            async with service.db.execute("SELECT key FROM kv_state") as busy:
                await busy.fetchone()  # somebody else is still reading
                await service.backup_db()
        finally:
            await service.db.close()
        copy = sqlite3.connect(folder / service.status["last_backup"])
        try:
            whole = sqlite3.connect(path)
            same = [set(db.execute("SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")) for db in (whole, copy)]
            whole.close()
            assert same[0] == same[1] and copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "the copy has other tables or indexes"
            return service.status, copy.execute("SELECT (SELECT count(*) FROM kv_state WHERE key LIKE 'k%') + 10000 * (SELECT count(*) FROM trades)").fetchone()[0]
        finally:
            copy.close()

    with tempfile.TemporaryDirectory() as folder:
        real, tournament.DATA_DIR = tournament.DATA_DIR, Path(folder)
        try:
            status, rows = asyncio.run(night(Path(folder)))
        finally:
            tournament.DATA_DIR = real
        left = [p.name for p in (Path(folder) / "backups").iterdir()]
    check("nightly backup: it works while another query is open, has everything but the raw trades and thoughts, and a copy cut off by a power failure never counts as one",
          rows == 500 and left == [status["last_backup"]])


def check_long_runs(check: Callable[[str, bool], None]) -> None:
    import main
    from trainer.wallet_harvester import TradeRow, harvest, score_wallets

    # wallets that follow each other in two coins, read coin by coin from the database
    rows = [TradeRow(coin, 1000 + 60 * n + 7 * w, f"w{w}", n % 2 == 0, 10**9, 10**12, 40 * 10**9 + 10**8 * n * (w + 1), 10**15) for coin in ("a", "b") for n in range(20) for w in range(3)]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bot.sqlite3"
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE trades (mint, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok)")
        db.executemany("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?)", [(r.mint, r.ts, r.user, r.is_buy, r.sol, r.tokens, r.v_sol, r.v_tok) for r in rows])
        db.execute("INSERT INTO trades SELECT 'old', ts - 5000, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok FROM trades WHERE mint = 'a'")
        db.commit()
        db.close()
        found = harvest(str(path), 1000)
    by_hand = score_wallets([[r for r in rows if r.mint == c] for c in ("a", "b")])
    check("long runs: the wallet search reads the trades coin by coin and only the last two days of them", len(found) == 3 and found == by_hand and all(s.round_trips == 20 for s in found))

    killed: list[str] = []
    clock = [1000.0]
    process = SimpleNamespace(is_alive=lambda: True, terminate=lambda: killed.append("x"), join=lambda timeout: None, exitcode=0)
    boss = object.__new__(main.Supervisor)
    boss.managed = [main._Managed("trainer", 0, [], process)]
    boss._checked, boss._woke, boss._awake = 0.0, 0.0, None
    boss._start = lambda _item: None
    beat = [1000.0]
    boss.bus = SimpleNamespace(counters=SimpleNamespace(heartbeats=lambda: {"trainer": (0, int(beat[0] * 1e9), 0)}))
    asked: list[bool] = []
    real = main.time, main.stay_awake, main.wants_awake
    main.time, main.stay_awake, main.wants_awake = SimpleNamespace(time=lambda: clock[0]), asked.append, lambda: True
    try:
        boss.check()
        clock[0] += 8 * 3600  # the PC slept all night
        boss.check()
        clock[0] += 5
        boss.check()
        after_the_night = len(killed)
        for _ in range(100):  # it really hangs now
            clock[0] += 1
            boss.check()
    finally:
        main.time, main.stay_awake, main.wants_awake = real
    check("long runs: after a night of sleep nothing is killed for its silence, but what still says nothing 90 seconds later is", after_the_night == 0 and len(killed) >= 1)
    check("long runs: the PC is asked once to stay awake, not every second", asked == [True])

    from tools.home_report import report, trouble

    address, key = "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU", "0a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9"
    with tempfile.TemporaryDirectory() as folder:
        lines = [f"2026-12-26 10:00:0{n},123 market trench.rpc ERROR https://x.test/?api-key={key} failed for {address} in C:\\Users\\somebody\\bot\\a.py" for n in range(3)]
        (Path(folder) / "market.log").write_text("\n".join([*lines, "2026-12-26 10:00:09,123 market trench.rpc INFO all is well", "no log line"]), encoding="utf-8")
        text = "\n".join(trouble(Path(folder)))
        empty = report(Path(folder) / "nothing.sqlite3")
    check("home report: it counts the same error once, and has no address, no key and no name in it",
          "3 errors and 0 warnings" in text and "3 x market" in text and address not in text and key not in text and key[:8] not in text and "somebody" not in text and "well" not in text)
    check("home report: it also works before the bot has ever run", "Start the bot first" in empty and "PREDICTIONS" in empty)
