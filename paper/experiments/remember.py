"""What the bot would have remembered in the recordings, for the coins the pilot comes with.  python -m paper.experiments.remember FOLDER

The recorded coins in radar/coins.npz have no wallet addresses, so nobody can tell from them who showed up in the coin before. This goes through the original
recordings with the same memory the live bot has (pilot/memory.py), trade by trade, and writes down what it would have said at every moment the pilot looks.
Only numbers get stored, no addresses.
"""

from __future__ import annotations

import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from paper.experiments.dataset import DRY_RUN, build
from pilot.memory import NAMES, Memory
from pilot.train import REMEMBERED, load

QUIET_S, PAUSE_S = 300.0, 1800.0  # a coin without a trade for this long is over; a break this long is another recording


def heard(folder: Path) -> tuple[list[tuple], dict[str, str]]:
    """(every trade of the normal coins in the order of the chain, who launched each coin)"""
    trades, made = [], {}
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        mayhem = "mayhem" if "mayhem" in [r[1] for r in db.execute("PRAGMA table_info(trades)")] else "0"
        for mint, creator in db.execute("SELECT mint, creator FROM created"):
            made.setdefault(mint, creator)
        trades += db.execute(f"SELECT ts, slot, rowid, mint, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok FROM trades WHERE signature != ? AND {mayhem} = 0", (DRY_RUN,)).fetchall()
        db.close()
    return sorted(trades, key=lambda r: (r[1], r[2])), made


def remember(folder: Path) -> np.ndarray:
    """One row for every moment of every coin in pilot/train.py load(), in that order. Empty where the coin had been given up already."""
    _, coins, _ = build(folder)
    ours = load()
    mint_of, crash_at = {i: c["mint"] for i, c in enumerate(coins)}, {c["mint"]: c["before"] for c in coins if c["crash"]}
    wanted = {mint_of[c["row"]]: {int(k): None for k in c["at"]} for c in ours}
    trades, made = heard(folder)
    memory, count, last, seen, before = Memory(), defaultdict(int), {}, set(), 0
    for ts, slot, _, mint, who, bought, sol, tokens, v_sol, v_tok, real_sol, real_tok in trades:
        if (key := (mint, slot, v_sol, v_tok, who)) in seen:  # the recordings overlap
            continue
        seen.add(key)
        if before and ts - before > PAUSE_S:
            for coin in list(memory.coins):
                memory.over(coin)
        before = ts
        if mint in made and mint not in memory.coins and count[mint] == 0:
            memory.launched(mint, made[mint], ts)
        need = real_tok * v_sol / max(1.0, v_tok - real_tok)
        memory.traded(mint, who, bool(bought), sol / 1e9, tokens, v_sol / v_tok, 100 * real_sol / max(1.0, real_sol + need), ts)
        n, last[mint] = count[mint], ts
        count[mint] += 1
        if crash_at.get(mint) == n:
            memory.crashed(mint)
        if n in wanted.get(mint, ()):
            wanted[mint][n] = memory.about(mint, ts)
        if len(seen) % 2000 == 0:
            for coin in [c for c, t in last.items() if ts - t > QUIET_S]:
                memory.over(coin)
                del last[coin]
    print(f"{len(seen):,} trades, {len(memory.wallets):,} wallets")
    nothing = np.full(len(NAMES), np.nan)
    return np.array([nothing if v is None else v for c in ours for v in wanted[mint_of[c["row"]]].values()], np.float32)


def main() -> int:
    if len(sys.argv) != 2:
        print("python -m paper.experiments.remember FOLDER")
        return 2
    rows = remember(Path(sys.argv[1]))
    np.savez_compressed(REMEMBERED, rows=rows.astype(np.float16))
    print(f"{len(rows):,} moments, {np.isnan(rows[:, 0]).mean():.0%} of them without a memory; saved {REMEMBERED.name}, {REMEMBERED.stat().st_size / 1000:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
