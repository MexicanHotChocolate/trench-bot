"""The nightly backup must work while the trainer is in the middle of other queries. Called by tests/offline_checks.py."""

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
            await service.db.commit()
            folder = home / "backups"
            folder.mkdir()
            (folder / f"trench-{tournament._utc_date()}.part").write_bytes(b"the PC was switched off here")
            async with service.db.execute("SELECT key FROM kv_state") as busy:
                await busy.fetchone()  # somebody else is still reading
                await service.backup_db()
        finally:
            await service.db.close()
        copy = sqlite3.connect(folder / service.status["last_backup"])
        try:
            return service.status, copy.execute("SELECT count(*) FROM kv_state WHERE key LIKE 'k%'").fetchone()[0]
        finally:
            copy.close()

    with tempfile.TemporaryDirectory() as folder:
        real, tournament.DATA_DIR = tournament.DATA_DIR, Path(folder)
        try:
            status, rows = asyncio.run(night(Path(folder)))
        finally:
            tournament.DATA_DIR = real
        left = [p.name for p in (Path(folder) / "backups").iterdir()]
    check("nightly backup: it works while another query is open, and a copy cut off by a power failure never counts as one", rows == 500 and left == [status["last_backup"]])
