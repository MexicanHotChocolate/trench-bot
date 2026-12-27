"""Turns a whole past day of pump.fun into coins the pilot can learn from.  python -m tools.past_day FOLDER [--graduates FILE | --radar FILE]

Listening for a day takes a day and about 19 GB of internet. But every trade is still on the blockchain, and pumpdata.fun gives away one complete day of it
(October 15, 2026, CC BY 4.0): https://huggingface.co/datasets/pumpdatafun/pump-fun-trades-sample, the four files in data/, 1.5 GB. Put them into FOLDER.

It plays that day through the same memory the bot has (pilot/memory.py), trade by trade, and writes the coins into FOLDER/coins in the format the bot uses
for the ones it heard itself. No address is kept. Afterwards:  python -m pilot.past FOLDER
With --graduates it only writes down the pools of all coins that graduated on that day, for python -m tools.after_report FILE. With --radar it only picks the
coins for the crash radar: every crash and five normal coins for each of them, drawn from the whole day (that's radar/october.npz).

Other days come from https://pumpdata.fun/pump-fun-bulk-data/free-day (one is free). Unzip them into FOLDER as they are, it finds the right files itself. Their
license doesn't allow to publish the rows, so they stay in data/, which Git ignores.

Nobody wrote down which app a trade came from, so the pilot has to do without that number. Who launched a coin stands in launches/. Without that file it has
to guess: in my recordings it was the first buyer in 87% of the coins, and a transaction that launches a coin and buys it takes more computing power than a
normal buy. So the first buyer is the creator if theirs was that expensive, otherwise nobody is.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pilot.look import HOLD_S, moments
from pilot.memory import NAMES, Memory
from playground.engine import SLOT_S
from radar.collect import pack, read
from radar.train import FIRST, NO_APP
from radar.watch import MOST

WSOL = "So11111111111111111111111111111111111111112"
COLUMNS = ["ts", "slot", "mint", "wallet", "side", "sol_lamports", "token_amount", "r1", "r2", "r3", "compute_units"]
FILTER = ["venue", "failed", "mayhem", "quote_mint"]
CURVE, SET_ASIDE, START = 32.19e24, 279.9e12, 30e9  # virtual SOL times virtual tokens, the tokens nobody can buy on the curve, and the lamports it starts with
LAUNCH_UNITS = 100_000  # computing power: a launch with a purchase needs at least that much
SELLERS, FALL = 30, 0.4  # a crash: this many sellers in one block, and this much of the price gone
QUIET_S, LONGEST_S = 300.0, 3600.0  # nobody trades it for this long, or it's this old: then the bot stops following it as well
PER_FILE = 2000
LOOK_S = 30.0
POOL_TOKENS, POOL_SOL = (150e6, 260e6), (60.0, 110.0)  # a fresh pool: 206.9 million tokens, and 67 to 85 SOL


@dataclass
class Trades:
    """All trades of normal coins on that day, in the order of the chain. ``coin`` and ``wallet`` are numbers."""
    ts: np.ndarray
    slot: np.ndarray
    coin: np.ndarray
    wallet: np.ndarray
    buy: np.ndarray
    sol: np.ndarray
    tokens: np.ndarray
    v_sol: np.ndarray
    v_tok: np.ndarray
    real: np.ndarray
    units: np.ndarray
    made: dict[int, tuple[int, int]] = field(default_factory=dict)  # coin: (who launched it, in which block), if the files say it

    def __len__(self) -> int:
        return len(self.ts)


def files_with(folder: Path, *columns: str) -> list[Path]:
    """All Parquet files in there that have these columns, wherever they are. A delivery has a folder for every table."""
    import pyarrow.parquet as pq

    return [p for p in sorted(folder.rglob("*.parquet")) if set(columns) <= set(pq.read_schema(p).names)]


def day(folder: Path) -> Trades:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    parts = []
    for path in files_with(folder, *COLUMNS, *FILTER):
        file = pq.ParquetFile(path)
        for k in range(file.num_row_groups):
            t = file.read_row_group(k, columns=COLUMNS + FILTER)
            keep = pc.and_(pc.and_(pc.equal(t["venue"], "curve"), pc.invert(t["failed"])), pc.and_(pc.equal(t["mayhem"], False), pc.equal(t["quote_mint"], WSOL)))
            parts.append(t.filter(keep).select(COLUMNS))
    if not parts:
        raise FileNotFoundError(f"There are no .parquet files with trades in {folder}")
    t = pa.concat_tables(parts).combine_chunks()

    coin, wallet = (t[name].combine_chunks().dictionary_encode() for name in ("mint", "wallet"))
    coins, wallets = ({name: k for k, name in enumerate(column.dictionary.to_pylist())} for column in (coin, wallet))
    made = {}
    for path in files_with(folder, "mint", "creator", "payer", "slot"):
        for mint, creator, slot in zip(*(c.to_pylist() for c in pq.read_table(path, columns=["mint", "creator", "slot"]).columns), strict=True):
            if mint in coins and creator is not None:
                made[coins[mint]] = wallets.setdefault(creator, len(wallets)), slot
    plain = {c: t[c].to_numpy(zero_copy_only=False) for c in COLUMNS if c not in ("mint", "wallet", "side")}
    return Trades(plain["ts"], plain["slot"], coin.indices.to_numpy(zero_copy_only=False), wallet.indices.to_numpy(zero_copy_only=False), pc.equal(t["side"], "buy").to_numpy(zero_copy_only=False), plain["sol_lamports"].astype(float), plain["token_amount"].astype(float),
                  plain["r1"], plain["r2"], plain["r3"], np.nan_to_num(plain["compute_units"].astype(float)), made)


def progress(v_sol: np.ndarray, v_tok: np.ndarray, real: np.ndarray) -> np.ndarray:
    """How full the curve is, in %, as the bot works it out (streams/universe.py)."""
    need = (v_tok - SET_ASIDE) * v_sol / SET_ASIDE
    return 100 * real / np.maximum(1.0, real + need)


def crash_in(slot: np.ndarray, wallet: np.ndarray, buy: np.ndarray, price: np.ndarray) -> tuple[int, int, int] | None:
    """(first trade of the block in which one person sold everything, the end of that block, how many sold)"""
    if len(slot) < SELLERS:
        return None
    ends = np.flatnonzero(np.r_[np.diff(slot) > 0, True])
    for j in np.flatnonzero((price[ends[1:]] < (1 - FALL) * price[ends[:-1]]) & (np.diff(ends) >= SELLERS)):
        a, b = int(ends[j]) + 1, int(ends[j + 1]) + 1
        if (many := len(set(wallet[a:b][~buy[a:b]].tolist()))) >= SELLERS:
            return a, b, many
    return None


def coins_of(t: Trades) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
    """Every coin launched on that day: (which trades are its own, the coin as the bot would have stored it, still without the memory)."""
    order = np.argsort(t.coin, kind="stable")
    for own in np.split(order, np.flatnonzero(np.diff(t.coin[order])) + 1):
        k = own[0]
        if len(own) < FIRST or not t.buy[k] or abs(t.v_sol[k] - t.sol[k] - START) > 5e6 or abs(t.v_sol[k] * t.v_tok[k] / CURVE - 1) > 0.005:
            continue  # launched the day before, or another kind of curve
        ts = t.ts[own]
        end = min(len(own), MOST)
        for stop in (np.flatnonzero(np.diff(ts) > QUIET_S) + 1, np.flatnonzero(ts > ts[0] + LONGEST_S)):
            end = min(end, int(stop[0])) if len(stop) else end
        silent = end == len(own) or ts[end] - ts[end - 1] > QUIET_S
        own = own[:end]
        slot, buy, wallet, price = t.slot[own], t.buy[own], t.wallet[own], t.v_sol[own] / t.v_tok[own]
        crash = crash_in(slot, wallet, buy, price)
        if crash is not None:
            own, slot, buy, wallet = own[:crash[1]], slot[:crash[1]], buy[:crash[1]], wallet[:crash[1]]
        before = len(own) if crash is None else crash[0]
        if before < FIRST:
            continue
        creator, born = t.made.get(int(t.coin[k]), (int(wallet[0]) if t.units[k] >= LAUNCH_UNITS else None, int(slot[0])))
        number, held = {creator: 0}, {}
        part = np.zeros(len(own))
        for i, (w, b, amount) in enumerate(zip(wallet.tolist(), buy.tolist(), t.tokens[own].tolist(), strict=True)):
            number.setdefault(w, len(number))
            had = held.get(w, 0.0)
            held[w] = had + (amount if b else -amount)
            part[i] = 0.0 if b else 1.0 if had <= 0 else min(1.0, amount / had)
        full, gap = progress(t.v_sol[own], t.v_tok[own], t.real[own]), np.r_[max(0, slot[0] - born), np.diff(slot)]
        raw = np.zeros((before, 10))
        raw[:, 6] = np.cumsum(gap[:before])
        at = moments(raw)
        if not silent and crash is None:  # we stopped listening, so nobody knows how a purchase near the end went
            at = at[raw[at, 6] * SLOT_S < raw[-1, 6] * SLOT_S - HOLD_S * 1.5 - 5]
        yield own, {"wallet": np.array([number[w] for w in wallet.tolist()], np.uint16), "sol": (np.where(buy, 1, -1) * np.maximum(t.sol[own] / 1e9, 1e-9)).astype(np.float32), "gap": gap.clip(0, 65535).astype(np.uint16),
                    "part": (part * 1000).round().astype(np.uint16), "progress": (full * 100).round().clip(0, 10000).astype(np.uint16), "app": np.full(len(own), NO_APP, np.uint8), "star": np.zeros(len(own), np.uint8),
                    "trades": len(own), "before": before, "crash": crash is not None, "from_birth": True, "crew": crash[2] if crash else 0, "start": int(ts[0]), "asked_at": (at + 1).astype(np.uint16), "creator": creator}


def remember(t: Trades, coins: list[tuple[np.ndarray, dict[str, Any]]]) -> None:
    """What the bot would have remembered at every one of those moments. Adds it to the coins."""
    memory, last = Memory(), {}
    ask, launch, fell = np.zeros(len(t), bool), {}, set()
    for own, c in coins:
        ask[own[c["asked_at"].astype(int) - 1]] = True
        launch[int(own[0])] = c["creator"]
        if c["crash"]:
            fell.add(int(own[c["before"]]))
    price, full = t.v_sol / t.v_tok, progress(t.v_sol, t.v_tok, t.real)
    said: dict[int, np.ndarray] = {}
    columns = (t.ts, t.coin, t.wallet, t.buy, t.sol / 1e9, t.tokens, price, full, ask)
    for n, (ts, coin, wallet, buy, sol, tokens, at, far, wanted) in enumerate(zip(*(c.tolist() for c in columns), strict=True)):
        if n in launch:
            memory.launched(coin, launch[n] if launch[n] is not None else -coin - 1, ts)
        if coin in memory.coins:
            last[coin] = ts
        memory.traded(coin, wallet, buy, sol, tokens, at, far, ts)
        if n in fell:
            memory.crashed(coin)
        if wanted:
            said[n] = memory.about(coin, ts)
        if n % 2000 == 0:
            for quiet in [c for c, heard in last.items() if ts - heard > QUIET_S]:
                memory.over(quiet)
                del last[quiet]
    for own, c in coins:
        rows = [said[int(n)] for n in own[c["asked_at"].astype(int) - 1]]
        c["remembered"] = np.array(rows, np.float32).reshape(-1, len(NAMES))
        c["answers"] = len(rows)
        c["said_crash"] = c["said_team"] = np.full(len(rows), np.nan, np.float32)  # asking the radar about a whole day takes an hour


def looks(ts: np.ndarray, base: np.ndarray, quote: np.ndarray, every: float = LOOK_S, last: float = 20 * 60) -> list[list[float]]:
    """What was in a pool every 30 seconds, like the bot looks at it. The files say what was in it before each trade, so the next trade tells."""
    t = ts - ts[0]
    out = [[0, round(float(base[0])), round(float(quote[0]), 2)]]
    for at in np.arange(every, last + 1, every):
        k = int(np.searchsorted(t, at, "right"))
        if k >= len(t):
            break
        out.append([int(at), round(float(base[k])), round(float(quote[k]), 2)])
    return out


def graduates(folder: Path) -> list[dict[str, Any]]:
    """The own pool of every normal coin that graduated on that day, and could be watched for 20 minutes."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    parts, names = [], ["ts", "mint", "r1", "r2"]
    for path in files_with(folder, *names, "failed", "mayhem", "migration_pool", "quote_mint"):
        file = pq.ParquetFile(path)
        for k in range(file.num_row_groups):
            t = file.read_row_group(k, columns=[*names, "failed", "mayhem", "migration_pool", "quote_mint"])
            parts.append(t.filter(pc.and_(pc.and_(pc.fill_null(t["migration_pool"], False), pc.invert(t["failed"])), pc.and_(pc.equal(t["mayhem"], False), pc.equal(t["quote_mint"], WSOL)))).select(names))
    t = pa.concat_tables(parts).combine_chunks()
    ts, base, quote = t["ts"].to_numpy(), t["r1"].to_numpy() / 1e6, t["r2"].to_numpy() / 1e9
    coin = t["mint"].combine_chunks().dictionary_encode().indices.to_numpy(zero_copy_only=False)
    order, out = np.argsort(coin, kind="stable"), []
    for own in np.split(order, np.flatnonzero(np.diff(coin[order])) + 1):
        first = own[0]
        fresh = POOL_TOKENS[0] < base[first] < POOL_TOKENS[1] and POOL_SOL[0] < quote[first] < POOL_SOL[1]  # an old pool has other numbers by now
        if fresh and ts[0] + 600 < ts[first] < ts[-1] - 21 * 60:
            out.append((int(ts[first]), {"day": time.strftime("%Y-%m-%d", time.gmtime(int(ts[first]))), "looks": looks(ts[own], base[own], quote[own]), "radar_highest": None}))
    return [g for _, g in sorted(out, key=lambda g: g[0])]


def for_radar(d: dict[str, np.ndarray], normal: int = 5) -> dict[str, np.ndarray]:
    """Every crash and some normal coins, only with what the radar learns from."""
    crash = np.flatnonzero(d["crash"])
    other = np.random.default_rng(0).permutation(np.flatnonzero(~d["crash"].astype(bool)))[:normal * len(crash)]
    wanted, ends = np.sort(np.r_[crash, other]), np.cumsum(d["trades"])
    trades = np.concatenate([np.arange(ends[i] - d["trades"][i], ends[i]) for i in wanted])
    return {**{k: d[k][trades] for k in ("wallet", "sol", "gap", "part", "progress", "app")}, **{k: d[k][wanted] for k in ("trades", "before", "crash", "from_birth", "crew", "start")}}


def save_graduates(folder: Path, file: Path) -> int:
    found = graduates(folder)
    file.write_text("[" + ",\n".join(json.dumps(g, separators=(",", ":")) for g in found) + "]\n", encoding="utf-8", newline="\n")
    return len(found)


def save_coins(folder: Path) -> None:
    began = time.time()
    t = day(folder)
    print(f"{len(t):,} trades of normal coins, {len(np.unique(t.wallet)):,} wallets, after {time.time() - began:.0f} s", flush=True)
    coins = list(coins_of(t))
    print(f"{len(coins):,} coins launched on that day with {FIRST} trades or more, {sum(c['crash'] for _, c in coins):,} of them crashed, after {time.time() - began:.0f} s", flush=True)
    remember(t, coins)
    found = sorted((c for _, c in coins), key=lambda c: c["start"])
    (folder / "coins").mkdir(exist_ok=True)
    for k in range(0, len(found), PER_FILE):
        np.savez_compressed(folder / "coins" / f"coins_{k // PER_FILE:03}.npz", **pack(found[k:k + PER_FILE]))
    print(f"{sum(c['answers'] for c in found):,} moments to learn from, saved in {folder / 'coins'} after {time.time() - began:.0f} s", flush=True)


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[2] == "--radar":
        d = for_radar(read(sorted((Path(sys.argv[1]) / "coins").glob("coins_*.npz"))))
        np.savez_compressed(sys.argv[3], **d)
        print(f"{len(d['trades']):,} coins, {int(d['crash'].sum())} of them crashed, saved in {sys.argv[3]}, {Path(sys.argv[3]).stat().st_size / 1e6:.1f} MB")
    elif len(sys.argv) == 4 and sys.argv[2] == "--graduates":
        print(f"{save_graduates(Path(sys.argv[1]), Path(sys.argv[3]))} coins graduated on that day. What happened to them:  python -m tools.after_report {sys.argv[3]}")
    elif len(sys.argv) == 2:
        save_coins(Path(sys.argv[1]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
