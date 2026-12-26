"""Do the crash radar's warnings mean anything for the bots' own trades?

    python -m tools.radar_report

The radar (radar/README.md) only informs. The bot stores its opinion with every buy, and this compares the coins it had warned about with the rest.
On the recordings the warned coins did better, because whoever crashes a coin pushes it up first. One row per coin, read-only, no internet needed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import get_settings  # noqa: E402
from db.filters import not_arena  # noqa: E402
from db.schema import open_reader  # noqa: E402
from radar.predict import Radar  # noqa: E402

MIN_SIDE = 30  # fewer coins than this on either side say nothing yet


def load(path: Path) -> dict[str, tuple[float, list[float]]]:
    """Coin -> (the radar's highest chance before the first buy in %, results of all trades in it in %)."""
    conn = open_reader(path)
    try:
        if "entry_holders_json" not in {r[1] for r in conn.execute("PRAGMA table_info(positions_ledger)")}:
            return {}
        rows = conn.execute("SELECT mint_or_symbol, entry_holders_json, net_realized_roi_pct FROM positions_ledger WHERE closed_ts_ms IS NOT NULL AND status != 'REVERTED_ENTRY' "
                            f"AND entry_holders_json IS NOT NULL AND {not_arena()} ORDER BY closed_ts_ms").fetchall()
    finally:
        conn.close()
    coins: dict[str, tuple[float, list[float]]] = {}
    for coin, held, roi in rows:
        highest = json.loads(held).get("radar_top_pct")
        if highest is not None:
            coins.setdefault(coin, (float(highest), []))[1].append(float(roi))
    return coins


def side(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1) / len(values))


def verdict(coins: dict[str, tuple[float, list[float]]], alarm_pct: float) -> str:
    groups = {name: [sum(r) / len(r) for top, r in coins.values() if (top >= alarm_pct) == warned] for name, warned in (("warned", True), ("quiet", False))}
    lines = [f"{'':8}{'coins':>6}{'average trade':>16}"]
    for name, values in groups.items():
        mean, error = side(values) if values else (0.0, 0.0)
        lines.append(f"{name:8}{len(values):>6}" + (f"{mean:>+9.1f}% ±{error:.1f}" if values else f"{'-':>16}"))
    if min(len(v) for v in groups.values()) < MIN_SIDE:
        return "\n".join([*lines, "", f"Too early to say: it takes at least {MIN_SIDE} coins on each side."])
    (warned, e1), (quiet, e2) = side(groups["warned"]), side(groups["quiet"])
    gap, error = warned - quiet, math.sqrt(e1**2 + e2**2)
    if abs(gap) < 2 * error:
        return "\n".join([*lines, "", f"No clear difference ({gap:+.0f} points, ±{error:.0f})."])
    return "\n".join([*lines, "", f"The coins it warned about did clearly {'better' if gap > 0 else 'worse'} ({gap:+.0f} points a trade, ±{error:.0f})."])


def main() -> None:
    path = get_settings().db_path
    if not path.exists():
        print("No trades yet: run the bot first.")
        return
    coins = load(path)
    print(verdict(coins, 100 * Radar.load().alarm) if coins else "No trade has a radar reading yet. The bot stores one with every buy from now on.")


if __name__ == "__main__":
    main()
