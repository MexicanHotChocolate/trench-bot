"""Creator history: the deployer checklist trench traders run by hand, from the bot's own records of ~28k launches.

Before buying, traders look up the deployer: how many coins has this wallet launched, and did any of them graduate?
In our replay a creator we had never seen before is where coordinated dumps live (rug teams use a fresh wallet per
launch): bought at 62% of the curve, coins from first-time creators dumped 21% of the time, repeat creators about 3%,
and creators with an earlier graduate averaged +13%. The creator's own first buy (as % of supply) is recorded too.

``history_at`` never looks ahead: only coins created before this one, and graduations that happened before ``as_of``.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

SUPPLY_TOKENS = 1_000_000_000 * 1_000_000
# not real creators: coins whose creator we did not parse are stored blank, and creator-less curves carry the default key. Pooling
# them would make every unknown creator look like one wallet with thousands of launches (a fake "proven creator").
NOT_A_CREATOR = frozenset({"", "11111111111111111111111111111111"})


def load(db_path: Path) -> dict[str, list[tuple[float, float | None, str]]]:
    """creator -> [(created_ts, graduation_ts or None, mint)] sorted by creation time."""
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        rows = conn.execute("SELECT creator_address, creation_ts, graduation_ts, graduated_to_dex, mint_address FROM token_audit_cache "
                            "WHERE creator_address IS NOT NULL").fetchall()
    finally:
        conn.close()
    out: dict[str, list[tuple[float, float | None, str]]] = defaultdict(list)
    for creator, created, grad_ts, graduated, mint in rows:
        if str(creator).strip() in NOT_A_CREATOR:
            continue
        out[str(creator)].append((float(created or 0.0), float(grad_ts) if graduated and grad_ts else None, str(mint)))
    for v in out.values():
        v.sort(key=lambda c: (c[0], c[2]))  # by creation time, then mint: never compares a graduation time with None
    return dict(out)


def history_at(coins: list[tuple[float, float | None, str]] | None, mint: str, created: float, as_of: float) -> tuple[int, int]:
    """(earlier coins by this creator, how many of them had graduated by ``as_of``)."""
    if not coins:
        return 0, 0
    prior = [c for c in coins if c[2] != mint and c[0] < created]
    return len(prior), sum(1 for c in prior if c[1] is not None and c[1] <= as_of)


def dev_buy_pct(tokens: Any) -> float | None:
    try:
        return 100.0 * float(tokens) / SUPPLY_TOKENS if tokens is not None else None
    except (TypeError, ValueError):
        return None
