"""Does skipping fake crowds pay? Judged on every coin the bot recorded from birth, bought or not.

    python -m tools.crowd_report            the rule as it is: 25% of a coin's wallets must have sold before
    python -m tools.crowd_report --need 35  another limit

The rule is off by default: on the coins recorded after it was found it skipped the better ones. The market changes, so check it on yours. This buys every recorded coin once in
the replay (trainer/replay.py), at the first moment it reaches 73% of the curve, the earliest a bot buys, with the same simple exits for
all: hold for graduation, get out at -60% or after 15 minutes. Then it compares the coins the rule lets through with the ones it skips.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import get_settings
from filters.anti_rug_ml import RugModel
from trainer import replay as rp

BUY_AT = 73.0
EXITS = {"stop_loss_pct": 60.0, "trailing_stop_pct": 100.0, "take_profit_pct": 0.0, "max_hold_s": 900, "reflex_sell_pct_supply": 100.0, "exit_on_dev_sell": False,
         "partial_exit_progress": 100.5, "stop_progress_drop": 100.0, "stagnation_s": 10**7, "post_grad_hold_s": 30, "slippage_bps": 1000}
SPEND = 0.1e9
MIN_COINS = 25  # on each side before it says anything about the rule
SURE = 2.0  # standard errors


@dataclass(frozen=True, slots=True)
class Outcome:
    coin: str
    sellers_pct: float
    roi_pct: float
    graduated: bool


def from_birth(db_path: Path) -> list[rp.Tape]:
    """Every coin in the database that reached BUY_AT and was recorded from birth."""
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    tapes, model = [], RugModel()
    try:
        coins = conn.execute("SELECT t.mint FROM trades t JOIN token_audit_cache a ON a.mint_address = t.mint GROUP BY t.mint "
                             "HAVING MAX(t.real_sol) >= ? AND MIN(t.ts) - a.creation_ts <= ?", (int(BUY_AT / 100 * 85e9), rp.FROM_BIRTH_S)).fetchall()
        crews = rp.crew_history(conn, (mint for (mint,) in coins))
        for (mint,) in coins:
            trades = conn.execute("SELECT ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok FROM trades "
                                  "WHERE mint = ? ORDER BY slot, rowid", (mint,)).fetchall()
            audit = conn.execute("SELECT * FROM token_audit_cache WHERE mint_address = ?", (mint,)).fetchone()
            tape = rp._tape_from_trades(mint, [tuple(t) for t in trades], audit, model, float("inf"), crews)
            tape.pool = rp.pool_prices(conn, mint)
            tapes.append(tape)
    finally:
        conn.close()
    return tapes


def outcomes(tapes: Iterable[rp.Tape]) -> list[Outcome]:
    """One simple trade per coin. Buys that fail because the price ran away are left out, as they cost nothing."""
    corpus, out = rp.Corpus.build(list(tapes)), []
    sellers = rp.COLS.index("sellers")
    for coin, tape in enumerate(corpus.tapes):
        first = np.flatnonzero(tape.rows[:, 1] >= BUY_AT)
        if not len(first) or math.isnan(tape.rows[first[0], sellers]):
            continue
        i = int(corpus.offsets[coin]) + int(first[0])
        if rp.buy_misses(corpus, coin, i, EXITS):
            continue
        trade = rp.simulate_position(corpus, coin, i, EXITS, SPEND)
        if trade is not None:
            out.append(Outcome(tape.mint, float(tape.rows[first[0], sellers]), float(trade.roi), trade.exit_reason == "migrated"))
    return out


def _side(name: str, group: Sequence[Outcome]) -> str:
    if not group:
        return f"  {name:28} no coins yet"
    roi = np.array([o.roi_pct for o in group])
    crashed = 100.0 * float(np.mean(roi <= -50.0))
    error = float(roi.std(ddof=1)) / math.sqrt(len(roi)) if len(roi) > 1 else float("nan")
    return (f"  {name:28} {len(group):4} coins, {float(roi.mean()):+6.1f}% a trade (±{error:.1f}), {100 * np.mean([o.graduated for o in group]):3.0f}% graduated, "
            f"{crashed:3.0f}% lost half or more")


def verdict(passed: Sequence[Outcome], skipped: Sequence[Outcome]) -> str:
    if min(len(passed), len(skipped)) < MIN_COINS:
        return f"Too early to judge: it needs {MIN_COINS} coins on each side, there are {len(passed)} and {len(skipped)}."
    good, bad = (np.array([o.roi_pct for o in group]) for group in (passed, skipped))
    gap = float(good.mean() - bad.mean())
    error = math.sqrt(good.var(ddof=1) / len(good) + bad.var(ddof=1) / len(bad))
    if gap >= SURE * error:
        better = f"The rule works on your coins: the ones it lets through did {gap:.0f} points better a trade (±{error:.0f}). Switch it on in Settings."
        return better + (" They made money after all costs." if good.mean() > 0 else " They still lost money, so the rule alone is not enough right now.")
    if gap <= -SURE * error:
        return f"The rule hurts on your coins: it skips the better ones ({-gap:.0f} points a trade, ±{error:.0f}). Keep it off in Settings."
    return f"No clear difference yet: {gap:+.0f} points a trade, but that could be luck (±{error:.0f}). Leave it as it is and look again in a few days."


def report(results: Sequence[Outcome], need_pct: float) -> str:
    passed, skipped = [o for o in results if o.sellers_pct >= need_pct], [o for o in results if o.sellers_pct < need_pct]
    return "\n".join([f"{len(results)} coins recorded from birth reached {BUY_AT:.0f}% of the curve. Bought once each, with every fee and delay:", "",
                      _side(f"{need_pct:.0f}% or more had sold", passed), _side("fewer (skipped when the rule is on)", skipped), "", verdict(passed, skipped)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--need", type=float, default=25.0, help="share of a coin's wallets that must have sold, in percent")
    args = parser.parse_args()
    path = get_settings().db_path
    if not path.exists():
        print("No coins yet: the bot has not run on this computer.")
        return 0
    print(report(outcomes(from_birth(path)), args.need))
    return 0


if __name__ == "__main__":
    sys.exit(main())
