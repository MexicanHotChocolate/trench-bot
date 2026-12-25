"""What does a crash earn, and when? Section 4 of the paper.  python -m paper.experiments.theory FOLDER   (original recordings, like people.py)

The curve is a constant product: virtual SOL x times virtual tokens y stays K. Its price does not depend on the path, only on what is in it. Let the
person own H tokens and have paid in P (net), and let the others own Q and have paid in O. Then x = X0 + P + O and y = K / X0 - H - Q. Selling all H
at once brings x - K / (y + H), and y + H = K / X0 - Q, so what is left is exactly what the others' tokens are worth when nobody else holds any:
B(Q) = K / (K / X0 - Q) - X0. The person's result before fees is therefore

    (x - K / (y + H)) - P  =  O - B(Q)

Everything they did with their own wallets has cancelled out. Only its fees remain: f (V + P + S) for a volume V before the sale and a surplus S.

This is conservation of money, so it holds for any set of wallets. That it fits says that the wallets counted as the person's sold everything at once. It
does not prove that they are the right ones, so the result is also given for two other ways to count.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

from paper.experiments.common import SLOT_S, keep
from paper.experiments.people import DRY_RUN, FALL, LEAST_WALLETS, NORMAL_CURVE, groups
from paper.experiments.people import read as read_crews

X0, FEE, CREATOR_FEE = 30e9, 0.0125, 0.003  # virtual SOL at the start (in lamports), fee of every trade, and the part of it that goes to the coin's creator
Y0 = NORMAL_CURVE / X0


def crashes(folder: Path) -> list[dict[str, Any]]:
    """Every crash of a coin recorded from its launch, block by block until the crash."""
    found, traded = read_crews(folder)
    member = groups([c.crew for c in found], len(traded))[0]
    crew = {c.mint: c.crew for c in found}
    group = {c.mint: g for c, g in zip(found, member, strict=True)}
    whole_group: dict[int, set[str]] = {}
    for c, g in zip(found, member, strict=True):
        whole_group.setdefault(g, set()).update(c.crew)
    trades: dict[str, dict[tuple, tuple]] = {}
    created: dict[str, tuple[str, int]] = {}
    spans = []
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        created.update({m: (c, s) for m, c, s in db.execute("SELECT mint, creator, slot FROM created")})
        for mint, *r in db.execute("SELECT mint, slot, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok FROM trades WHERE signature != ? ORDER BY slot, rowid", (DRY_RUN,)):
            trades.setdefault(mint, {}).setdefault((r[0], r[5], r[6], r[1]), tuple(r))
        spans.append(db.execute("SELECT min(slot), max(slot) FROM trades WHERE signature != ?", (DRY_RUN,)).fetchone())
        db.close()
    spans.sort()
    holes, end = [], spans[0][1]
    for low, high in spans[1:]:
        if low > end + 5:
            holes.append((end, low))
        end = max(end, high)
    out = []
    for mint, by_key in trades.items():
        rows = sorted(by_key.values(), key=lambda r: r[0])
        slot = np.array([r[0] for r in rows], np.int64)
        user = np.array([r[1] for r in rows])
        buy = np.array([r[2] for r in rows], bool)
        sol, tok, x, y = (np.array([r[k] for r in rows], float) for k in (3, 4, 5, 6))
        if len(rows) < LEAST_WALLETS or not 0.995 < x[-1] * y[-1] / NORMAL_CURVE < 1.005:
            continue
        ends = np.flatnonzero(np.r_[np.diff(slot) > 0, True])
        crash = next(((a, b) for a, b in zip(ends, ends[1:], strict=False) if x[b] / y[b] < (1 - FALL) * x[a] / y[a] and len(set(user[a + 1:b + 1][~buy[a + 1:b + 1]])) >= LEAST_WALLETS), None)
        if crash is None or mint not in created or slot[0] > created[mint][1] + 3 or any(slot[0] < h1 and slot[-1] > h0 for h0, h1 in holes):
            continue
        before, last = crash
        sellers = set(user[before + 1:last + 1][~buy[before + 1:last + 1]])
        own, sign = np.isin(user, [*sellers, created[mint][0]]), np.where(buy, 1.0, -1.0)
        paid, held, volume = (np.cumsum(np.where(own, v, 0)) for v in (sign * sol, sign * tok, sol))
        others_paid, others_hold = (x - X0) - paid, (Y0 - y) - held
        cash_out = (x - NORMAL_CURVE / (y + held)) * (1 - FEE) - paid - FEE * volume
        left = NORMAL_CURVE / (Y0 - others_hold) - X0
        at = ends[ends <= before]
        creator = created[mint][0]

        def ends_with(wallets: set[str], user: np.ndarray = user, sign: np.ndarray = sign, sol: np.ndarray = sol, tok: np.ndarray = tok, x: np.ndarray = x, y: np.ndarray = y) -> float:
            """What these wallets had made at the end of the recording, tokens they still held counted at what a sale would bring."""
            theirs = np.isin(user, list(wallets))
            left = max(0.0, float((sign * tok)[theirs].sum()))
            return float((x[-1] - NORMAL_CURVE / (y[-1] + left)) * (1 - FEE) - (sign * sol)[theirs].sum() - FEE * sol[theirs].sum()) / 1e9

        out.append({"group": group[mint], "ways": [ends_with(sellers | {creator}), ends_with(crew[mint] | {creator}), ends_with(sellers | whole_group[group[mint]] | {creator})], "creator_fee": CREATOR_FEE * float(sol[:last + 1].sum()) / 1e9, "slot": int(slot[last]), "real": (-paid[last] - FEE * volume[last]) / 1e9, "surplus": float(others_paid[before] - left[before]) / 1e9, "volume": float(volume[last]) / 1e9,
                    "time": (slot[at] - created[mint][1]) * SLOT_S, "life": float(slot[last] - created[mint][1]) * SLOT_S, "cash_out": cash_out[at] / 1e9})
    return sorted(out, key=lambda c: c["slot"])


def after(c: dict[str, Any], seconds: float) -> float:
    """What selling everything after a fixed time would have brought."""
    return float(c["cash_out"][max(0, int(np.searchsorted(c["time"], seconds, "right")) - 1)])


def bought_first(first: float, others: float = 10.0) -> float:
    """What a person who buys for ``first`` SOL before the others put in ``others`` SOL gains from them, before fees."""
    x0, k = X0 / 1e9, NORMAL_CURVE / 1e18
    theirs = k / (x0 + first) - k / (x0 + first + others)
    return others - (k / (k / x0 - theirs) - x0)


def main() -> None:
    found = crashes(Path(sys.argv[1]))
    group = np.array([c["group"] for c in found])
    real, best, now = np.array([c["real"] for c in found]), np.array([c["cash_out"].max() for c in found]), np.array([c["cash_out"][-1] for c in found])
    surplus, volume, life = np.array([c["surplus"] for c in found]), np.array([c["volume"] for c in found]), np.array([c["life"] for c in found])
    few = surplus < 2
    print(f"{len(found)} crashes of {len(set(group.tolist()))} groups: formula one moment before the crash against reality, correlation {np.corrcoef(real, now)[0, 1]:.3f}, typical difference {np.median(np.abs(real - now)):.3f} SOL")
    print(f"surplus of the others under 2 SOL: {few.mean():.0%} of the crashes, median result {np.median(real[few]):+.2f}; above: {np.median(real[~few]):+.2f}, won {np.mean(real[~few] > 0):.0%}")
    ways = {}
    for name, v in {"who sold in the crash": real, "the same, and the creator's fee goes to them": real + np.array([c["creator_fee"] for c in found]), "the same wallets until the end of the recording": np.array([c["ways"][0] for c in found]),
                    "only wallets that are mostly in crashes": np.array([c["ways"][1] for c in found]), "all wallets of the group": np.array([c["ways"][2] for c in found])}.items():
        ways[name] = {"total": float(v.sum()), "median": float(np.median(v)), "won": float(np.mean(v > 0))}
        print(f"   {name:48} {v.sum():+5.0f} SOL together, median {np.median(v):+.2f}, won {np.mean(v > 0):.0%}")
    rng, names = np.random.default_rng(0), sorted(set(group.tolist()))
    members = [np.flatnonzero(group == g) for g in names]
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(2000)]
    share, fee = [real[i].sum() / best[i].sum() for i in draws], [surplus[i].sum() / volume[i].sum() for i in draws]
    clock = {}
    for s in (15, 30, 45, 60, 90):  # only coins that had not crashed yet: before that the clock would just repeat their own decision
        alive = np.flatnonzero(life > s)
        gain = real[alive] - np.array([after(found[k], s) for k in alive])
        lead = [sum(gain[np.flatnonzero(alive == k)[0]] for k in i if life[k] > s) for i in draws[:500]]
        clock[s] = {"coins": len(alive), "theirs": float(real[alive].sum()), "clock": float(real[alive].sum() - gain.sum()), "range": np.percentile(lead, [2.5, 97.5]).tolist()}
        print(f"   still alive after {s:2} s: {len(alive):2} coins, they got {clock[s]['theirs']:.0f} SOL, selling right then {clock[s]['clock']:.0f}; difference 95% {clock[s]['range'][0]:+.0f} to {clock[s]['range'][1]:+.0f}")
    killer = float(surplus.sum() / volume.sum())
    print(f"all together {real.sum():.0f} SOL, at the best moments {best.sum():.0f}: {real.sum() / best.sum():.0%}, 95% {np.percentile(share, [2.5, 97.5]).round(2)}")
    print(f"a fee of {killer:.1%} (95% {np.percentile(fee, 2.5):.1%} to {np.percentile(fee, 97.5):.1%}) instead of {FEE:.2%} would have taken all of the profit, if nobody had changed anything")

    by_group: dict[int, list[list[int]]] = {g: [[0, 0], [0, 0]] for g in names}  # windows of 5 seconds, crashes in them
    for c, g in zip(found, group.tolist(), strict=True):
        for t in np.arange(5.0, c["life"], 5.0):
            v = [c["cash_out"][max(0, int(np.searchsorted(c["time"], t - s, "right")) - 1)] for s in (0, 10)]
            k = 0 if v[0] < v[1] - 0.1 else 1
            by_group[g][k][0] += 1
            by_group[g][k][1] += c["life"] <= t + 5
    table = np.array([by_group[g] for g in names], float)
    falling, steady = table.sum(0)
    ratios = [(d[0, 1] / d[0, 0]) / (d[1, 1] / d[1, 0]) for d in (table[rng.integers(0, len(names), len(names))].sum(0) for _ in range(2000))]
    print(f"crash within 5 s: {falling[1] / falling[0]:.1%} when their profit has just fallen, {steady[1] / steady[0]:.1%} otherwise; {(falling[1] / falling[0]) / (steady[1] / steady[0]):.1f} times as likely, 95% {np.percentile(ratios, [2.5, 97.5]).round(1)}")
    keep("theory", {"crashes": [{"real": round(float(r), 3), "formula": round(float(n), 3), "best": round(float(b), 3), "surplus": round(float(q), 3), "volume": round(float(v), 2)} for r, n, b, q, v in zip(real, now, best, surplus, volume, strict=True)],
                    "groups": len(names), "ways": ways, "clock": clock, "killer_fee": [killer, *np.percentile(fee, [2.5, 97.5]).tolist()], "share_of_best": [float(real.sum() / best.sum()), *np.percentile(share, [2.5, 97.5]).tolist()],
                    "bought_first": {str(p): bought_first(p) for p in (0, 5, 18)}, "falling": [*falling.tolist(), *steady.tolist(), *np.percentile(ratios, [2.5, 97.5]).tolist()]})


if __name__ == "__main__":
    main()
