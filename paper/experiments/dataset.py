"""Builds radar/coins.npz from the original recordings, and says how complete they are.  python -m paper.experiments.dataset FOLDER [--write]

Without --write it only compares with the file in the repository. Wallets become numbers in the order in which they appear in a coin (the creator is 0), so
no address gets into the file. Also stored: which group is behind each crash, what a list of known crash wallets would have said about each coin, and the example of the introduction.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from paper.experiments.common import RESULTS, SLOT_S, keep
from paper.experiments.people import DRY_RUN, FALL, LEAST_WALLETS, NORMAL_CURVE, groups
from paper.experiments.people import read as read_crews
from radar.events import APPS, OTHER_APP
from radar.page import SCENES
from radar.train import HERE, MOMENTS, SPLIT

LEAST_TRADES = 8
JAM = time.mktime((2026, 12, 24, 22, 18, 0, 0, 0, -1))  # after this the connection was too slow to hear everything
OLDEST = 1_700_000_000  # one damaged row has a time from another century


def build(folder: Path) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, float]]:
    trades: dict[str, list[tuple]] = {}
    created: dict[str, tuple[str, int]] = {}
    spans = []
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        route = "route" if "route" in [r[1] for r in db.execute("PRAGMA table_info(trades)")] else "NULL"
        for mint, creator, slot in db.execute("SELECT mint, creator, slot FROM created"):
            created.setdefault(mint, (creator, slot))
        spans.append(db.execute("SELECT min(slot), max(slot) FROM trades WHERE signature != ?", (DRY_RUN,)).fetchone())
        for mint, *r in db.execute(f"SELECT mint, slot, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok, {route} FROM trades WHERE signature != ? ORDER BY slot, rowid", (DRY_RUN,)):
            trades.setdefault(mint, []).append(tuple(r))
        db.close()
    spans.sort()
    holes, end = [], spans[0][1]
    for low, high in spans[1:]:
        if low > end + 5:
            holes.append((end, low))
        end = max(end, high)
    known, columns = {a: i + 1 for i, a in enumerate(APPS)}, {k: [] for k in ("wallet", "sol", "gap", "part", "progress", "app")}
    coins, steps, jumps = [], 0, 0
    for mint, heard in trades.items():
        seen, rows = set(), []
        for r in heard:  # overlapping recordings
            if (key := (r[0], r[6], r[7], r[2])) not in seen:
                seen.add(key)
                rows.append(r)
        rows.sort(key=lambda r: r[0])
        if not 0.995 < rows[-1][6] * rows[-1][7] / NORMAL_CURVE < 1.005:
            continue
        slot, vs, vt = np.array([r[0] for r in rows], np.int64), np.array([r[6] for r in rows], float), np.array([r[7] for r in rows], float)
        net = np.array([r[4] if r[3] else -r[4] for r in rows], float)
        ends = np.flatnonzero(np.r_[np.diff(slot) > 0, True])
        steps += len(ends) - 1
        jumps += int((np.abs(np.diff(vs[ends]) - np.diff(np.cumsum(net)[ends])) > 5e6).sum())
        if len(rows) < LEAST_TRADES:
            continue
        creator, born = created.get(mint, (None, None))
        crash, sellers = None, 0
        if len(rows) >= LEAST_WALLETS:
            for a, b in zip(ends, ends[1:], strict=False):
                who = {r[2] for r in rows[a + 1:b + 1] if not r[3]}
                if vs[b] / vt[b] < (1 - FALL) * vs[a] / vt[a] and len(who) >= LEAST_WALLETS:
                    crash, sellers = int(a) + 1, len(who)
                    break
        first = born if born is not None else int(slot[0])
        order: dict[str, int] = {}
        held: dict[str, float] = {}
        numbered = 1
        for i, (at, _ts, user, buy, sol, tok, *_curve, real_sol, real_tok, program) in enumerate(rows):
            if user not in order:
                if user == creator:
                    order[user] = 0
                else:
                    order[user], numbered = numbered, numbered + 1
            before = held.get(user, 0.0)
            held[user] = before + (tok if buy else -tok)
            need = real_tok * vs[i] / max(1.0, vt[i] - real_tok)
            columns["wallet"].append(order[user])
            columns["sol"].append((1 if buy else -1) * max(float(np.float32(sol / 1e9)), 1e-9))
            columns["gap"].append(min(65535, max(0, at - (rows[i - 1][0] if i else first))))
            columns["part"].append(0.0 if buy else 1.0 if before <= 0 else min(1.0, tok / before))
            columns["progress"].append(100 * real_sol / max(1.0, real_sol + need))
            columns["app"].append(0 if program in (None, "?") else known.get(program, OTHER_APP))
        whole = creator is not None and not any(slot[0] < h1 and slot[-1] > h0 for h0, h1 in holes) and slot[0] <= first + 3 and rows[0][1] < JAM
        coins.append({"mint": mint, "trades": len(rows), "before": len(rows) if crash is None else crash, "crash": crash is not None, "from_birth": whole, "crew": sellers, "start": rows[0][1], "rows": rows})
    out = {"trades": np.array([c["trades"] for c in coins], np.int32), "wallet": np.array(columns["wallet"], np.uint16), "sol": np.array(columns["sol"], np.float32), "gap": np.array(columns["gap"], np.uint16),
           "part": (np.array(columns["part"], np.float32) * 1000).round().astype(np.uint16), "progress": (np.array(columns["progress"], np.float32) * 100).round().clip(0, 10000).astype(np.uint16),
           "before": np.array([c["before"] for c in coins], np.int32), "crash": np.array([c["crash"] for c in coins]), "from_birth": np.array([c["from_birth"] for c in coins]),
           "crew": np.array([c["crew"] for c in coins], np.int16), "start": np.array([c["start"] for c in coins], np.int64), "app": np.array(columns["app"], np.uint8)}
    heard = [r for rows in trades.values() for r in rows]
    unique = len({(r[0], r[6], r[7], r[2]) for r in heard})
    return out, coins, {"trades_heard": unique, "blocks_with_a_hole": jumps / max(1, steps)}


def wallet_list(coins: list[dict[str, Any]], crashes: list[Any]) -> list[dict[str, Any]]:
    """What the bot's list of wallets from earlier crashes says at the five moments: a coin is suspicious when more than 10% of its wallets are on it."""
    first: dict[str, int] = {}
    for c in crashes:
        for w in c.sellers:
            first.setdefault(w, c.slot)
    out = []
    for name, need, progress in MOMENTS:
        caught, wrong = [], []
        for c in coins:
            rows = c["rows"][:c["before"]]
            if not c["from_birth"] or c["start"] < SPLIT:
                continue
            far = [i for i, r in enumerate(rows) if 100 * (r[6] - 30e9) / 85e9 >= progress] if progress else []
            n = need or (max(LEAST_TRADES, far[0] + 1) if far else 0)
            if not n or len(rows) < n:
                continue
            wallets = {r[2] for r in rows[:n]}
            hit = sum(first.get(w, 1 << 60) < rows[n - 1][0] for w in wallets) > 0.1 * len(wallets)
            (caught if c["crash"] else wrong).append(hit)
        out.append({"moment": name, "list_caught": float(np.mean(caught)), "list_false": float(np.mean(wrong))})
        print(f"list of known wallets, {name}: catches {out[-1]['list_caught']:.0%}, wrong on {out[-1]['list_false']:.0%}")
    return out


def example(coin: dict[str, Any], sellers: set[str]) -> dict[str, float]:
    """The coin in the picture and in the paper's first paragraph."""
    rows, before = coin["rows"], coin["before"]
    crash = [r for r in rows if r[0] == rows[before][0]]
    inside = {r[2] for r in rows[:before]}
    return {"sold": len(sellers), "in_before": len(inside), "sold_of_those": len(sellers & inside), "seconds": round((crash[0][0] - rows[0][0]) * SLOT_S),
            "price_gone": 1 - crash[-1][6] / crash[-1][7] / (rows[before - 1][6] / rows[before - 1][7])}


def main() -> int:
    folder = Path(sys.argv[1])
    data, coins, quality = build(folder)
    print(f"{quality['trades_heard']:,} trades; in {quality['blocks_with_a_hole']:.1%} of the blocks the curve moved more than the recorded trades explain")
    with np.load(HERE / "coins.npz") as stored:
        same = {k: bool(np.array_equal(stored[k], v)) for k, v in data.items()}
    print(f"{len(data['trades'])} coins, the same as in the repository: {'yes, every number' if all(same.values()) else [k for k, v in same.items() if not v]}")
    crashes, traded = read_crews(folder)
    member = groups([c.crew for c in crashes], len(traded))[0]
    sizes = sorted(set(member), key=lambda g: (-member.count(g), member.index(g)))
    of = {c.mint: sizes.index(g) for c, g in zip(crashes, member, strict=True)}
    behind = {str(i): of[c["mint"]] for i, c in enumerate(coins) if c["crash"]}
    listed = wallet_list(coins, crashes)
    shown = example(coins[SCENES[0]], next(c.sellers for c in crashes if c.mint == coins[SCENES[0]]["mint"]))
    print("the coin in the picture:", shown)
    if "--write" in sys.argv:
        keep("example", shown)
        if not all(same.values()):
            np.savez_compressed(HERE / "coins.npz", **data)
        (RESULTS / "groups.json").write_text(json.dumps(behind), encoding="utf-8")
        (RESULTS / "wallet_list.json").write_text(json.dumps({"rows": listed, **quality}, indent=1), encoding="utf-8")
    return 0 if all(same.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
