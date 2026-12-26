"""Which group dump limit would have helped, and do tested sales really warn of a crash? Judged on what the bot itself recorded.

    python -m tools.holder_report

Since the bot saves what the big wallets held with every buy (filters/holder_groups.py), this shows how trades ended at each level and
what the "group dump limit" setting would have changed.

The bot loses money overall, so skipping any trades at all "saves" some. A limit is therefore only suggested when the coins it skips did
clearly worse than the coins it keeps: it is picked on the older half of the coins and has to hold up on the newer half, by more than luck
explains.

A tested sale is one somebody tried out without sending it (streams/universe.py). The price crashes much more often after one, but it also
shoots up at times, so what counts is the bots' own trades: what would they have made with "react to tested sales" on? Read-only, no internet
needed.
"""

from __future__ import annotations

import json
import math
import sys
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db.filters import not_arena  # noqa: E402
from db.schema import open_reader  # noqa: E402
from strategies.base import TESTED_SALE_WAIT_S, panic_reason  # noqa: E402

LEVELS = (0, 30, 40, 50, 60, 70, 80, 101)  # the table's rows: price fall if the big wallets sell together, in %
LIMITS = tuple(range(30, 96, 5))
MIN_COINS = 100  # fewer different coins than this say nothing yet
MIN_SIDE = 10  # a limit must have skipped, and kept, at least this many coins in each half
TESTED_PCT = 2.0  # tested sales of at least this much of the supply: what a bot panics on until training changes its limit
CRASH_S = 60  # a crash: the price at least halves within this many seconds
SELL_DELAY_S = 2  # a sale lands about this long after the bot decides
MIN_REACTIONS = 20  # fewer coins than this where reacting would have changed a trade say nothing yet
MAX_COINS = 1500  # the newest coins only, so the report stays quick on a big database
MIN_EDGE = 1.65  # how clear the difference must be on the newer half, in standard errors: luck alone gets there about 1 time in 20


@dataclass(frozen=True, slots=True)
class HeldTrade:
    closed_ms: int
    coin: str
    drop_pct: float
    net_sol: float
    roi_pct: float
    stopped: bool


def load(path: Path) -> list[HeldTrade]:
    """Every closed trade that has a reading, oldest first. Compete matches are left out: the guard does not run in them."""
    conn = open_reader(path)
    try:
        if "entry_holders_json" not in {r[1] for r in conn.execute("PRAGMA table_info(positions_ledger)")}:
            return []  # the bot has not been started since it learned to save readings
        rows = conn.execute(
            "SELECT closed_ts_ms, mint_or_symbol, entry_holders_json, net_realized_pnl_lamports, net_realized_roi_pct, exit_reason FROM positions_ledger "
            f"WHERE closed_ts_ms IS NOT NULL AND status != 'REVERTED_ENTRY' AND entry_holders_json IS NOT NULL AND {not_arena()} ORDER BY closed_ts_ms"
        ).fetchall()
    finally:
        conn.close()
    out = []
    for closed, coin, held, net, roi, reason in rows:
        drop = json.loads(held).get("group_drop_pct")
        if drop is not None:
            out.append(HeldTrade(int(closed), coin, float(drop), int(net) / 1e9, float(roi), reason == "stop_loss"))
    return out


def by_coin(trades: Sequence[HeldTrade]) -> list[HeldTrade]:
    """One row per coin, oldest first. Two bots in the same coin win or lose together, so counting them twice would fake certainty."""
    coins: dict[str, list[HeldTrade]] = {}
    for t in trades:
        coins.setdefault(t.coin, []).append(t)
    return [HeldTrade(ts[0].closed_ms, coin, ts[0].drop_pct, sum(t.net_sol for t in ts), sum(t.roi_pct for t in ts) / len(ts), any(t.stopped for t in ts))
            for coin, ts in coins.items()]


def mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """The average and the square of its standard error."""
    mean = sum(values) / len(values)
    return mean, sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values)


def edge(coins: Sequence[HeldTrade], limit: float) -> float | None:
    """How much worse the coins at or above ``limit`` did than the rest, in standard errors. None when either side is too small."""
    skipped = [c.roi_pct for c in coins if c.drop_pct >= limit]
    kept = [c.roi_pct for c in coins if c.drop_pct < limit]
    if min(len(skipped), len(kept)) < MIN_SIDE:
        return None
    (low, low_err), (high, high_err) = mean_and_error(skipped), mean_and_error(kept)
    return (high - low) / math.sqrt(low_err + high_err) if low_err + high_err > 0 else 0.0


def suggest(trades: Sequence[HeldTrade]) -> int | None:
    """The limit whose skipped coins did worst on the older half, if they also did clearly worse on the newer half and lost money there."""
    coins = by_coin(trades)
    if len(coins) < MIN_COINS:
        return None
    half = len(coins) // 2
    older, newer = coins[:half], coins[half:]
    found = [(e, limit) for limit in LIMITS if (e := edge(older, limit)) is not None and e > 0]
    if not found:
        return None
    best = max(found)[1]
    again = edge(newer, best)
    return best if again is not None and again >= MIN_EDGE and sum(c.net_sol for c in newer if c.drop_pct >= best) < 0 else None


def lines(trades: Sequence[HeldTrade]) -> list[str]:
    coins = len({t.coin for t in trades})
    out = [f"{len(trades)} closed trades on {coins} coins have a reading", ""]
    if not trades:
        return [*out, "Nothing to judge yet. The reading is saved with every new trade while a rug guard limit is on."]
    out.append(f"{'price fall if they sell':<24}{'trades':>7}{'avg result':>12}{'stop losses':>13}{'SOL':>9}")
    for low, high in zip(LEVELS, LEVELS[1:]):
        rows = [t for t in trades if low <= t.drop_pct < high]
        if rows:
            label = f"{low}% or more" if high > 100 else f"{low}-{high}%"
            out.append(f"{label:<24}{len(rows):>7}{sum(t.roi_pct for t in rows) / len(rows):>11.1f}%"
                       f"{100 * sum(t.stopped for t in rows) / len(rows):>12.0f}%{sum(t.net_sol for t in rows):>+9.2f}")
    out += ["", f"{'limit':<24}{'coins skipped':>14}{'their result':>14}{'the rest':>11}{'SOL saved':>11}"]
    rows = by_coin(trades)
    for limit in LIMITS:
        skipped, kept = [c for c in rows if c.drop_pct >= limit], [c for c in rows if c.drop_pct < limit]
        if skipped and kept:
            out.append(f"{limit:<24}{len(skipped):>14}{sum(c.roi_pct for c in skipped) / len(skipped):>13.1f}%{sum(c.roi_pct for c in kept) / len(kept):>10.1f}%"
                       f"{-sum(c.net_sol for c in skipped):>+11.2f}")
    best = suggest(trades)
    out.append("")
    if best is not None:
        out.append(f"Suggested limit: {best}. The coins it skips did clearly worse than the rest, in the older half and again in the newer half.")
    elif coins < MIN_COINS:
        out.append(f"Too early to pick a limit: {coins} coins so far, it needs {MIN_COINS}.")
    else:
        out.append("No limit tells bad coins from good ones better than luck would, so leave it off (100).")
    return out


def crashes(times: Sequence[int], prices: Sequence[float], at: float) -> bool:
    """Does the price at least halve within CRASH_S after ``at``?"""
    now = bisect_right(times, at) - 1
    return min(prices[now:bisect_right(times, at + CRASH_S)]) <= prices[now] / 2


def tested_sales(path: Path) -> tuple[int, int, int, int]:
    """(coins with a tested sale, crashes right after the first one, ordinary minutes on all recorded coins, crashes in those)."""
    conn = open_reader(path)
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'tested_sales'").fetchone():
            return 0, 0, 0, 0  # the bot has not been started since it learned to notice them
        first = dict(conn.execute("SELECT mint, MIN(ts) FROM tested_sales WHERE pct >= ? GROUP BY mint", (TESTED_PCT,)).fetchall())
        end = conn.execute("SELECT MAX(ts) FROM trades").fetchone()[0] or 0
        tested = crashed = minutes = minutes_crashed = 0
        for (mint,) in conn.execute("SELECT mint FROM trades GROUP BY mint ORDER BY MAX(ts) DESC LIMIT ?", (MAX_COINS,)).fetchall():
            rows = conn.execute("SELECT ts, CAST(v_sol AS REAL) / v_tok FROM trades WHERE mint = ? AND v_tok > 0 ORDER BY ts, rowid", (mint,)).fetchall()
            times, prices = [r[0] for r in rows], [r[1] for r in rows]
            if mint in first and rows and times[0] <= first[mint] <= end - CRASH_S:
                tested += 1
                crashed += crashes(times, prices, first[mint])
            after = 0.0
            for ts in times:
                if after <= ts <= end - CRASH_S:
                    minutes += 1
                    minutes_crashed += crashes(times, prices, ts)
                    after = ts + CRASH_S
        return tested, crashed, minutes, minutes_crashed
    finally:
        conn.close()


def reactions(path: Path) -> list[tuple[str, float, float]]:
    """Every finished trade that reacting to tested sales would have changed, going by its bot's own panic limits: (coin, SOL it made, SOL it
    would have made). The last one is 0 when the bot would not have bought. Trades that did end that way have nothing to compare with."""
    conn = open_reader(path)
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'tested_sales'").fetchone():
            return []
        trades = conn.execute(
            "SELECT p.position_id, p.mint_or_symbol, p.entry_signal_ts_ms / 1000.0, COALESCE(p.exit_signal_ts_ms, p.closed_ts_ms) / 1000.0, "
            "p.entry_spend_lamports, p.entry_tokens, p.entry_protocol_fee + p.entry_creator_fee, p.entry_tx_fee_lamports + p.entry_tip_lamports, "
            "p.net_realized_pnl_lamports, g.params_json, a.creator_address FROM positions_ledger p LEFT JOIN bot_genomes g ON g.bot_id = p.bot_id "
            "LEFT JOIN token_audit_cache a ON a.mint_address = p.mint_or_symbol WHERE p.closed_ts_ms IS NOT NULL AND p.status != 'REVERTED_ENTRY' "
            f"AND COALESCE(p.exit_reason, '') != 'reflex_tested_sale' AND p.mint_or_symbol IN (SELECT mint FROM tested_sales) AND {not_arena('p')} "
            "ORDER BY p.closed_ts_ms").fetchall()
        out = []
        for position, coin, bought, ended, cost, tokens, fees, fixed, net, params, creator in trades:
            rules = json.loads(params or "{}")
            tests = conn.execute("SELECT ts, user_address, pct FROM tested_sales WHERE mint = ? AND ts > ? AND ts < ? ORDER BY ts",
                                 (coin, bought - TESTED_SALE_WAIT_S, ended)).fetchall()
            warned = next((ts for ts, wallet, pct in tests if panic_reason(rules, wallet == creator, pct)), None)
            if warned is None:
                continue
            if warned <= bought:
                out.append((coin, net / 1e9, 0.0))
                continue
            sold, got = conn.execute("SELECT COALESCE(SUM(tokens), 0), COALESCE(SUM(lamports), 0) FROM position_fills WHERE position_id = ? AND side = 'SELL' "
                                     "AND reverted = 0 AND dropped = 0 AND ts_ms <= ?", (position, warned * 1000)).fetchone()
            curve = conn.execute("SELECT v_sol, v_tok FROM trades WHERE mint = ? AND ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
                                 (coin, warned + SELL_DELAY_S)).fetchone()
            if curve is not None and cost > 0:
                held = tokens - sold
                gross = held * curve[0] // (curve[1] + held)
                out.append((coin, net / 1e9, (got + gross - gross * fees // cost - fixed - cost) / 1e9))
        return out
    finally:
        conn.close()


def tested_lines(counts: tuple[int, int, int, int], changed: Sequence[tuple[str, float, float]]) -> list[str]:
    tested, crashed, minutes, minutes_crashed = counts
    if not tested or not minutes:
        return ["No big tested sale recorded yet."]
    out = [f"On {tested} coins somebody tested a sale of {TESTED_PCT:.0f}% of the supply or more. Within a minute the price halved on {crashed} of them "
           f"({100 * crashed / tested:.0f}%); in an ordinary minute that happens {100 * minutes_crashed / minutes:.1f}% of the time."]
    gain: dict[str, float] = {}
    for coin, made, would in changed:
        gain[coin] = gain.get(coin, 0.0) + would - made
    if changed:
        out.append(f"{len(changed)} of the bots' trades on {len(gain)} coins had a warning. They made {sum(c[1] for c in changed):+.3f} SOL; "
                   f'with "react to tested sales" on it would have been {sum(c[2] for c in changed):+.3f} SOL.')
    if len(gain) < MIN_REACTIONS:
        return [*out, f"Too early to decide on that switch: it needs {MIN_REACTIONS} such coins, there are {len(gain)}."]
    mean, error = mean_and_error(list(gain.values()))
    clear = mean > 0 and mean >= MIN_EDGE * math.sqrt(error)
    return [*out, 'Turn "react to tested sales" on: that is more than luck.' if clear else 'Leave "react to tested sales" off: reacting did not clearly pay.']


def main() -> None:
    from config import get_settings

    path = get_settings().db_path
    if not path.exists():
        print("No trades yet: the bot has not run on this computer.")
        return
    print("\n".join([*lines(load(path)), "", *tested_lines(tested_sales(path), reactions(path))]))


if __name__ == "__main__":
    main()
