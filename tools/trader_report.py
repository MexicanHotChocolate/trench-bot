"""Who makes money, do they keep making it, and what would copying them bring?  python -m tools.trader_report [FOLDER]

Reads the trader book the bot writes while it hears the whole market (streams/traders.py explains what is counted), or, with a FOLDER, the recordings in it
(*.sqlite3 with a table ``trades``). Known traders get their name from data/known_traders.txt, one "address name" per line, and from the lists the bot imports.

The test that counts: everybody is chosen by the days before the last one, and judged on the last one only.
"""

from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

from config import DATA_DIR, get_settings
from streams.traders import COLUMNS, CURVE, SOON, Teams, entry, visits

SLOT_S = 0.216
AT = {name: k for k, name in enumerate(COLUMNS)}
Pages = dict[int, dict[str, np.ndarray]]  # day -> trader -> sums


def from_book(path: Path) -> Pages:
    from solders.pubkey import Pubkey

    pages: Pages = {}
    if path.exists():
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        for wallet, day, *sums in db.execute("SELECT * FROM traders"):
            pages.setdefault(day, {})[str(Pubkey.from_bytes(wallet))] = np.array(sums, float)
        db.close()
    return pages


def from_recordings(folder: Path) -> Pages:
    """Every trade once, coin by coin in the order of the chain. Only coins with the normal curve, like the bot."""
    rows: list[tuple] = []
    for path in sorted(folder.glob("*.sqlite3")):
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        rows += db.execute("SELECT mint, slot, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, ts FROM trades WHERE ts > 1700000000 AND v_tok > 0 AND signature != ? "
                           "ORDER BY slot, rowid", ("1" * 64,)).fetchall()
        db.close()
    coins: dict[str, dict[tuple, tuple]] = {}
    for r in rows:
        if abs(r[6] * r[7] / CURVE - 1) < 0.005:
            coins.setdefault(r[0], {}).setdefault((r[1], r[2], r[6], r[7]), r)  # recordings overlap
    pages: Pages = {}
    in_order, teams = [sorted(trades.values(), key=lambda r: r[1]) for trades in coins.values()], Teams()
    for t in in_order:
        teams.add([r[1] for r in t], [r[2] for r in t], [bool(r[3]) for r in t])
    for t in in_order:
        numbers: dict[str, int] = {}
        who = np.array([numbers.setdefault(r[2], len(numbers)) for r in t])
        slot, buy, sol, tok, vs, vt = (np.array([r[k] for r in t], kind) for k, kind in ((1, np.int64), (3, bool), (4, float), (5, float), (6, float), (7, float)))
        names, day = list(numbers), t[0][8] // 86400
        for v in visits(slot, who, buy, sol, tok, vs, vt, teams=lambda a, b, n=names: teams.same(n[a], n[b])):
            if not v["creator"]:
                page = pages.setdefault(day, {})
                page[names[v["who"]]] = page.get(names[v["who"]], 0.0) + np.array(entry(v), float)
    return pages


def add_up(pages: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for page in pages:
        for wallet, sums in page.items():
            out[wallet] = out[wallet] + sums if wallet in out else sums
    return out


def mean(s: np.ndarray, column: str) -> float:
    return float(s[AT[column]] / s[0])


def sure(s: np.ndarray, column: str, square: str) -> float:
    """How many standard errors the average is above zero."""
    n, m = s[0], mean(s, column)
    spread = math.sqrt(max(1e-9, s[AT[square]] / n - m * m))
    return float(m / (spread / math.sqrt(n)))


def known_names() -> dict[str, str]:
    names: dict[str, str] = {}
    path = Path(get_settings().db_path)
    if path.exists():
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            names.update(db.execute("SELECT wallet_address, label FROM tracked_wallets WHERE discovery_source = 'cabalspy'"))
        except sqlite3.OperationalError:
            pass
        db.close()
    file = DATA_DIR / "known_traders.txt"
    if file.exists():
        names.update(line.split(None, 1) for line in file.read_text(encoding="utf-8").splitlines() if len(line.split()) >= 2 and line[0] != "#")
    return names


def group(label: str, chosen: list[str], after: dict[str, np.ndarray]) -> str:
    """How the chosen traders did on the last day. The range comes from drawing the traders again."""
    back = [after[w] for w in chosen if w in after]
    if sum(s[0] for s in back) < 20:
        return f"  {label:44}{len(chosen):>8}{len(back):>8}   too few to say"
    s, rng = np.array(back), np.random.default_rng(0)
    draws = [x[:, AT["copy_soon"]].sum() / x[:, 0].sum() for x in (s[rng.integers(0, len(s), len(s))] for _ in range(1000))]
    total = s.sum(0)
    low, high = np.percentile(draws, [2.5, 97.5])
    return (f"  {label:44}{len(chosen):>8,}{len(back):>8,}{total[0]:>9,.0f}{(s[:, AT['got']] > s[:, AT['paid']]).mean():>9.0%}{mean(total, 'roi'):>+9.1f}%{mean(total, 'copy_behind'):>+9.1f}%{mean(total, 'copy_soon'):>+9.1f}%"
            f"   {low:+.1f} to {high:+.1f}")


def style(s: np.ndarray) -> str:
    """How somebody trades, in words."""
    paid, age = math.exp(mean(s, "log_paid")), math.expm1(mean(s, "log_age")) * SLOT_S
    held = math.expm1(s[AT["log_held"]] / s[AT["sold"]]) * SLOT_S if s[AT["sold"]] else math.nan
    in_words = lambda t: f"{t:.1f} s" if t < 10 else f"{t:.0f} s" if t < 90 else f"{t / 60:.0f} min"  # noqa: E731
    return f"{paid:5.2f} SOL, in after {in_words(age):>6}, " + ("never sold" if math.isnan(held) else f"first sale after {in_words(held):>6}")


def person(name: str, s: np.ndarray) -> str:
    return (f"  {name[:18]:18}{s[0]:>6.0f}{s[AT['won']] / s[0]:>6.0%}{mean(s, 'roi'):>+8.1f}%{mean(s, 'copy_behind'):>+8.1f}%{mean(s, 'copy_soon'):>+8.1f}%{mean(s, 'jump'):>+8.1f}%   {style(s)}")


def speed(path: Path) -> float | None:
    """How many blocks after its own a trade is heard on this PC, on average."""
    if not path.exists():
        return None
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        blocks, trades = db.execute("SELECT sum(blocks), sum(trades) FROM speed").fetchone()
    except sqlite3.OperationalError:
        return None
    finally:
        db.close()
    return blocks / trades if trades else None


def the_race(everybody: dict[str, np.ndarray], names: dict[str, str], late: float | None) -> list[str]:
    """Right behind somebody whom many follow, and out again 0.4 seconds later: what each place in the line pays."""
    n, one, square = AT["raced"], AT["race1"], AT["race1_sq"]
    out = ["", f"The race: buy right behind them, sell {SOON * SLOT_S:.1f} seconds later to those who came later (0.1 SOL, all fees, but no tip for the place):", "",
           f"  {'':30}{'times':>7}{'1st place':>11}{'95% range':>20}{'2nd':>9}{'3rd':>9}"]

    def line(label: str, some: list[np.ndarray]) -> str:
        s = np.array(some).sum(0) if some else np.zeros(len(COLUMNS))
        if s[n] < 10:
            return f"  {label:30}{s[n]:>7,.0f}   too few to say"
        m = s[one] / s[n]
        error = 1.96 * math.sqrt(max(0.0, s[square] / s[n] - m * m) / s[n])
        later = "".join(f"{s[AT[v]] / s[AT[k]]:>+8.1f}%" if s[AT[k]] >= 10 else f"{'-':>9}" for k, v in (("raced2", "race2"), ("raced3", "race3")))
        return f"  {label:30}{s[n]:>7,.0f}{m:>+10.1f}%{f'{m - error:+.1f} to {m + error:+.1f}':>20}{later}"

    out += [line("known traders", [s for w, s in everybody.items() if w in names]), line("everybody else, 0.5+ SOL", [s for w, s in everybody.items() if w not in names and s[AT["log_paid"]] / s[0] > math.log(0.5)])]
    tried = [(w, s) for w, s in everybody.items() if s[n] >= 10]
    if tried:
        certain = lambda s: s[one] / s[n] / math.sqrt(max(1e-9, s[square] / s[n] - (s[one] / s[n]) ** 2) / s[n])  # noqa: E731
        needed = NormalDist().inv_cdf(1 - 0.05 / len(tried))
        best = [(w, s) for w, s in sorted(tried, key=lambda t: -certain(t[1])) if certain(s) > needed]
        out += [line(names.get(w, w[:6] + "..."), [s]) for w, s in best[:12]]
        out += ["", f"{len(best)} of {len(tried):,} traders have followers that surely pay for the first place." if best else f"No single one of {len(tried):,} traders has followers that surely pay for the first place."]
    if late is not None:
        out += ["", f"This PC hears a trade {late:.1f} blocks ({late * SLOT_S:.1f} seconds) after it was made. The first place is in the same block, so " +
                ("this connection cannot win the race. It takes a paid feed straight from the validators and a server next to them." if late >= 1 else "it is not out of reach.")]
    return out


def report(pages: Pages, names: dict[str, str], late: float | None = None) -> str:
    if not pages:
        return "The trader book is still empty. The bot fills it while it hears the whole market."
    everybody = add_up(list(pages.values()))
    rows = np.array(list(everybody.values()))
    profit = rows[:, AT["got"]] > rows[:, AT["paid"]]
    out = [f"{len(rows):,} traders made {rows[:, 0].sum():,.0f} visits to coins on {len(pages)} days. {profit.sum():,} of them ({profit.mean():.0%}) are in profit."]
    for least in (5, 20):
        some = rows[:, 0] >= least
        if some.any():
            out.append(f"  With {least} coins or more: {some.sum():,} traders, {profit[some].sum():,} in profit ({profit[some].mean():.0%}).")
    days = sorted(pages)
    if len(days) > 1:
        before, after = add_up([pages[d] for d in days[:-1]]), pages[days[-1]]
        good = {w: s for w, s in before.items() if s[AT["got"]] > s[AT["paid"]]}
        out += ["", "Chosen by the days before, judged on the last day only. Results are averages per coin:", "",
                f"  {'':44}{'chosen':>8}{'back':>8}{'visits':>9}{'profit':>9}{'own':>10}{'behind':>10}{'copy':>10}   copy, 95% range",
                group("everybody", list(before), after), group("lost before", [w for w in before if w not in good], after)]
        for least in (1, 5, 10):
            out.append(group(f"in profit before, {least}+ coins", [w for w, s in good.items() if s[0] >= least], after))
        out += [group("  ... and won 60% or more, 5+ coins", [w for w, s in good.items() if s[0] >= 5 and s[AT["won"]] >= 0.6 * s[0]], after),
                group("copying them had paid, 5+ coins", [w for w, s in before.items() if s[0] >= 5 and s[AT["copy_soon"]] > 0], after),
                group("  ... and nobody follows them (no jump)", [w for w, s in before.items() if s[0] >= 5 and s[AT["copy_soon"]] > 0 and mean(s, "jump") < 2], after),
                group("known traders", [w for w in before if w in names], after), "",
                f'"behind" is a copy directly after the trader in the same block, "copy" one {SOON * SLOT_S:.1f} seconds later, both with 0.1 SOL and all fees.']
    head = f"  {'':18}{'coins':>6}{'won':>6}{'own':>9}{'behind':>9}{'copy':>9}{'jump':>9}   how they trade"
    famous = sorted(((names[w], s) for w, s in everybody.items() if w in names), key=lambda t: -t[1][0])
    if famous:
        total, others = sum(s for _, s in famous), rows[(rows[:, AT["log_paid"]] / rows[:, 0] > math.log(0.5))].sum(0)
        out += ["", "Known traders:", "", head, *(person(n, s) for n, s in famous[:25]), "", person("all of them", total), person("others, 0.5+ SOL", others), "",
                '"jump" is how far the price moves in the 0.4 seconds after their first purchase. That is what their followers pay.']
    out += the_race(everybody, names, late)
    tried = [(w, s) for w, s in everybody.items() if s[0] >= 10]
    if tried:
        needed = NormalDist().inv_cdf(1 - 0.05 / len(tried))
        best = sorted(tried, key=lambda t: -sure(t[1], "copy_soon", "copy_sq"))
        proven = [w for w, s in best if sure(s, "copy_soon", "copy_sq") > needed]
        out += ["", f"The best to copy, out of {len(tried):,} traders with 10 coins or more:", "", head, *(person(names.get(w, w[:6] + "..."), s) for w, s in best[:10]), "",
                f"{len(proven)} of them {'is' if len(proven) == 1 else 'are'} better than the luckiest of {len(tried):,} would look by chance." if proven else
                f"None of them is better than the luckiest of {len(tried):,} would look by chance."]
    return "\n".join(out)


def main() -> int:
    book = DATA_DIR / "traders.sqlite3"
    pages = from_recordings(Path(sys.argv[1])) if len(sys.argv) > 1 else from_book(book)
    print(report(pages, known_names(), None if len(sys.argv) > 1 else speed(book)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
