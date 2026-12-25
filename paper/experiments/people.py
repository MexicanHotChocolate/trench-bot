"""Who is behind the crashes? Section 3 of the paper, from the original recordings.  python -m paper.experiments.people FOLDER

Needs wallet addresses, so the recordings (SQLite files, one table ``trades`` per file) are not in the repository. data/recordings/record.py makes new ones.
The stored result has no addresses in it, only group numbers.
"""

from __future__ import annotations

import collections
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import hypergeom

from paper.experiments.common import SLOT_S, keep

LEAST_WALLETS, FALL = 30, 0.4  # what counts as a crash: this many sellers in one block, and this much of the price gone
SHARED, SHARED_LEAST, BY_CHANCE = 0.1, 5, 1e-9  # when two crashes belong together
FEE = 0.0125
EDGES = [0, 2, 5, 10, 20, 40, 80, 160]  # minutes between two coins
NORMAL_CURVE = 32.19e24  # virtual SOL times virtual tokens of a normal coin
DRY_RUN = "1" * 64  # signature of transactions that were only tried out


@dataclass
class Crash:
    slot: int
    hour: float
    sellers: set[str]
    mint: str = ""  # never stored
    result: float = 0.0
    crew: set[str] = field(default_factory=set)  # those that spend at least half of their coins on crashes


def read(folder: Path) -> tuple[list[Crash], collections.Counter[str]]:
    trades: dict[str, dict[tuple, tuple]] = {}
    creator: dict[str, str] = {}
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        creator.update(db.execute("SELECT mint, creator FROM created"))
        for mint, slot, ts, user, buy, sol, vs, vt in db.execute("SELECT mint, slot, ts, user_address, is_buy, sol_amount, v_sol, v_tok FROM trades WHERE signature != ? ORDER BY slot, rowid", (DRY_RUN,)):
            trades.setdefault(mint, {}).setdefault((slot, vs, vt, user), (slot, ts, user, buy, sol, vs, vt))  # overlapping recordings
        db.close()
    traded: collections.Counter[str] = collections.Counter()
    found = []
    for mint, by_key in trades.items():
        rows = sorted(by_key.values(), key=lambda r: r[0])
        if not 0.995 < rows[-1][5] * rows[-1][6] / NORMAL_CURVE < 1.005:
            continue
        traded.update({r[2] for r in rows})
        blocks = [list(g) for _, g in _by_slot(rows)]
        for before, block in zip(blocks, blocks[1:], strict=False):
            sellers = {r[2] for r in block if not r[3]}
            if len(rows) >= LEAST_WALLETS and len(sellers) >= LEAST_WALLETS and block[-1][5] / block[-1][6] < (1 - FALL) * before[-1][5] / before[-1][6]:
                t = time.localtime(rows[0][1])
                crash = Crash(block[0][0], t.tm_hour + t.tm_min / 60 + t.tm_sec / 3600 + 24 * (t.tm_mday - 23), sellers, mint)
                own = sellers | {creator.get(mint, "")}
                crash.result = sum((-1 if r[3] else 1) * r[4] / 1e9 - FEE * r[4] / 1e9 for r in rows if r[2] in own)
                found.append(crash)
                break
    found.sort(key=lambda c: c.slot)
    hits = collections.Counter(w for c in found for w in c.sellers)
    for c in found:
        c.crew = {w for w in c.sellers if hits[w] >= 0.5 * traded[w]}
    return found, traded


def ordinary(folder: Path, crash_wallets: set[str], least: int = 60) -> dict[str, Any]:
    """The control: do wallets of ordinary coins disappear just as fast? Coins with at least ``least`` wallets and no crash, and who came back a day later."""
    coin: dict[str, tuple[int, set[str]]] = {}
    day: dict[int, set[str]] = {23: set(), 24: set()}
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        for mint, slot, ts, user in db.execute("SELECT mint, slot, ts, user_address FROM trades WHERE signature != ? AND ts > 1700000000 ORDER BY slot, rowid", (DRY_RUN,)):
            coin.setdefault(mint, (slot, set()))[1].add(user)
            day[time.localtime(ts).tm_mday].add(user)
        db.close()
    normal = sorted(((s, w) for s, w in coin.values() if len(w) >= least and not len(w & crash_wallets) > 0.2 * len(w)), key=lambda c: c[0])
    total, pairs = collections.Counter(), collections.Counter()
    for i, (s, w) in enumerate(normal):
        for t, v in normal[:i]:
            k = int(np.searchsorted(EDGES, (s - t) * SLOT_S / 60))
            pairs[k] += 1
            total[k] += len(w & v) / min(len(w), len(v))
    others = day[23] - crash_wallets
    return {"coins": len(normal), "shared_by_age": [{"minutes": [EDGES[k - 1], EDGES[k] if k < len(EDGES) else None], "shared": total[k] / pairs[k], "pairs": pairs[k]} for k in sorted(pairs) if k],
            "next_evening": {"crash_wallets": [len(crash_wallets & day[23] & day[24]), len(crash_wallets & day[23])], "others": [len(others & day[24]), len(others)]}}


def _by_slot(rows: list[tuple]) -> list[tuple[int, list[tuple]]]:
    out: list[tuple[int, list[tuple]]] = []
    for r in rows:
        if not out or out[-1][0] != r[0]:
            out.append((r[0], []))
        out[-1][1].append(r)
    return out


def groups(crews: list[set], active: int, shared: float = SHARED) -> tuple[list[int], int]:
    """(group of every crash, number of links)"""
    leader, links = list(range(len(crews))), 0

    def find(a: int) -> int:
        while leader[a] != a:
            a = leader[a]
        return a

    for a in range(len(crews)):
        for b in range(a):
            small, both = min(len(crews[a]), len(crews[b])), len(crews[a] & crews[b])
            if small >= 10 and both >= max(SHARED_LEAST, shared * small) and hypergeom.sf(both - 1, active, len(crews[a]), len(crews[b])) < BY_CHANCE:
                leader[find(a)] = find(b)
                links += 1
    return [find(i) for i in range(len(crews))], links


def main() -> None:
    crashes, traded = read(Path(sys.argv[1]))
    crews, rng = [c.crew for c in crashes], np.random.default_rng(0)
    group, links = groups(crews, len(traded))
    pool = np.array(sorted(set().union(*crews)))
    chance = [groups([set(rng.choice(pool, len(c), replace=False).tolist()) for c in crews], len(traded))[1] for _ in range(5)]
    sizes = collections.Counter(group)
    stricter = {share: len(set(groups(crews, len(traded), share)[0])) for share in (0.05, 0.2)}
    print(f"{len(crashes)} crashes, {len(set().union(*(c.sellers for c in crashes)))} wallets, {len(pool)} of them mostly in crashes; {links} links (by chance {chance}), {len(sizes)} groups, "
          f"{sum(n == 1 for n in sizes.values())} alone; with other limits {stricter}")

    morning: dict[int, list[float]] = collections.defaultdict(list)
    for c, g in zip(crashes, group, strict=True):
        if c.hour < 12:
            morning[g].append(c.hour * 60)
    large = [v for v in morning.values() if len(v) >= 3]
    every = np.array([t for v in morning.values() for t in v])
    span, dealt = np.array([max(v) - min(v) for v in large]), [np.median([np.ptp(rng.choice(every, len(v), replace=False)) for v in large]) for _ in range(2000)]
    print(f"minutes from a group's first to its last crash: median {np.median(span):.1f}, most {span.max():.1f}; dealt out at random {np.mean(dealt):.0f}, never below {np.min(dealt):.0f}")

    seen: dict[str, list[float]] = collections.defaultdict(list)
    for c in crashes:
        for w in c.sellers:
            seen[w].append(c.slot * SLOT_S / 60)
    end = crashes[-2].slot * SLOT_S / 60  # the last crash of the morning
    career = [max(v) - min(v) for v in seen.values() if len(v) > 1 and min(v) < end - 60]
    print(f"minutes a wallet is in use: median {np.median(career):.1f}, 90% {np.percentile(career, 90):.1f} ({len(career)} wallets in more than one crash)")
    total, pairs = collections.Counter(), collections.Counter()
    for i, a in enumerate(crashes[:-1]):
        for b in crashes[:i]:
            k = int(np.searchsorted(EDGES, (a.slot - b.slot) * SLOT_S / 60))
            pairs[k] += 1
            total[k] += len(a.sellers & b.sellers) / min(len(a.sellers), len(b.sellers))
    by_age = [{"minutes": [EDGES[k - 1], EDGES[k] if k < len(EDGES) else None], "shared": total[k] / pairs[k], "pairs": pairs[k]} for k in sorted(pairs)]
    control = ordinary(Path(sys.argv[1]), set(pool.tolist()))
    back = control["next_evening"]
    print(f"the same for {control['coins']} ordinary coins:", [(r["minutes"], round(r["shared"], 3)) for r in control["shared_by_age"]])
    print(f"seen again the next evening: {back['crash_wallets'][0]} of {back['crash_wallets'][1]} crash wallets, {back['others'][0]} of {back['others'][1]} others")
    print("wallets in common by minutes between two crashes:", [(r["minutes"], round(r["shared"], 4)) for r in by_age])

    result = np.array([c.result for c in crashes])
    of_group = collections.Counter()
    for c, g in zip(crashes, group, strict=True):
        of_group[g] += c.result
    print(f"result of a crash: median {np.median(result):+.2f} SOL, won {np.mean(result > 0):.0%}, all together {result.sum():+.0f}; best five groups {[round(v) for _, v in of_group.most_common(5)]}")
    number = {g: n for n, (g, _) in enumerate(sizes.most_common())}
    keep("people", {"crashes": [{"hour": round(c.hour, 3), "group": number[g], "wallets": len(c.crew), "result": round(c.result, 2)} for c, g in zip(crashes, group, strict=True)],
                    "links": links, "links_by_chance": chance, "groups": len(sizes), "span_minutes": float(np.median(span)), "career_minutes": float(np.median(career)), "shared_by_age": by_age, "ordinary": control,
                    "median_result": float(np.median(result)), "total_result": float(result.sum()), "won": float(np.mean(result > 0)), "turns": turns(morning)})


def turns(morning: dict[int, list[float]], rounds: int = 3000) -> dict[str, dict[str, float]]:
    """How much of the time two or more groups are at work, against groups put at random times."""
    every = np.sort(np.concatenate(list(morning.values())))
    pause = int(np.diff(every).argmax())  # nothing was recorded here
    windows = [(every[0], every[pause]), (every[pause + 1], every[-1])]
    clock = np.concatenate([np.arange(a, b, 0.1) for a, b in windows])
    rng, out = np.random.default_rng(0), {}

    def together(spans: list[tuple[float, float]]) -> float:
        return float((sum(((clock >= a) & (clock <= b)).astype(int) for a, b in spans) >= 2).mean())

    for least in (2, 3):
        spans, chance = [(min(v), max(v)) for v in morning.values() if len(v) >= least], []
        for _ in range(rounds):
            drawn = []
            for a, b in spans:
                start = rng.choice(clock)
                while not any(lo <= start and start + b - a <= hi for lo, hi in windows):
                    start = rng.choice(clock)
                drawn.append((start, start + b - a))
            chance.append(together(drawn))
        real = together(spans)
        out[f"groups with {least} or more"] = {"both": real, "chance": float(np.mean(chance)), "p": (sum(c <= real for c in chance) + 1) / (rounds + 1)}
    print("two or more groups at the same time:", out)
    return out


if __name__ == "__main__":
    main()
