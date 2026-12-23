"""Which group dump limit would have helped? Judged on the bot's own paper trades.

    python -m tools.holder_report

Since the bot saves what the big wallets held with every buy (filters/holder_groups.py), this shows how trades ended at each level and
what the "group dump limit" setting would have changed.

The bot loses money overall, so skipping any trades at all "saves" some. A limit is therefore only suggested when the coins it skips did
clearly worse than the coins it keeps: it is picked on the older half of the coins and has to hold up on the newer half, by more than luck
explains. Read-only, no internet needed.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from db.filters import not_arena  # noqa: E402
from db.schema import open_reader  # noqa: E402

LEVELS = (0, 30, 40, 50, 60, 70, 80, 101)  # the table's rows: price fall if the big wallets sell together, in %
LIMITS = tuple(range(30, 96, 5))
MIN_COINS = 100  # fewer different coins than this say nothing yet
MIN_SIDE = 10  # a limit must have skipped, and kept, at least this many coins in each half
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


def edge(coins: Sequence[HeldTrade], limit: float) -> float | None:
    """How much worse the coins at or above ``limit`` did than the rest, in standard errors. None when either side is too small."""
    skipped = [c.roi_pct for c in coins if c.drop_pct >= limit]
    kept = [c.roi_pct for c in coins if c.drop_pct < limit]
    if min(len(skipped), len(kept)) < MIN_SIDE:
        return None

    def mean_and_error(values: list[float]) -> tuple[float, float]:
        mean = sum(values) / len(values)
        return mean, sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values)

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


def main() -> None:
    from config import get_settings

    path = get_settings().db_path
    if not path.exists():
        print("No trades yet: the bot has not run on this computer.")
        return
    print("\n".join(lines(load(path))))


if __name__ == "__main__":
    main()
