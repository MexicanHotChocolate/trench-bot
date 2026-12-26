"""Rebuild every number and the chart in the README from the raw paper trades.

    python -m tools.report                 print the numbers
    python -m tools.report --chart         also draw results/results.png (needs matplotlib)

Input: results/paper_trades.csv, every closed paper trade the bot made from 2026-11-17 to 2026-11-30 (UTC). Nothing is left out:
losing trades, reverted entries and the matches between AI traders are all in there.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOL_USD = 70.5  # median SOL price during the test, from the bot's own DEX Screener samples (range 69 to 73)


@dataclass(frozen=True, slots=True)
class Trade:
    closed: datetime
    coin: str
    bot: str
    curve_pct: float | None
    spent: float
    pnl: float
    reason: str


def load(path: Path = RESULTS / "paper_trades.csv") -> list[Trade]:
    """Every closed trade, oldest first."""
    with path.open(encoding="utf-8") as f:
        return [
            Trade(datetime.fromisoformat(r["closed_at"]), r["coin"], r["bot"], float(r["curve_pct_at_entry"]) if r["curve_pct_at_entry"] else None,
                  float(r["spent_sol"]), float(r["pnl_sol"]), r["exit_reason"])
            for r in csv.DictReader(f)
        ]


def equity(trades: list[Trade]) -> list[float]:
    """Running profit after each trade."""
    out, total = [], 0.0
    for t in trades:
        total += t.pnl
        out.append(total)
    return out


def best_stretch(curve: list[float]) -> tuple[int, int, float]:
    """(first trade, last trade, profit) of the biggest rise from a low to a later high."""
    low, low_i, best = 0.0, -1, (0, -1, 0.0)
    for i, value in enumerate(curve):
        if value < low:
            low, low_i = value, i
        elif value - low > best[2]:
            best = (low_i + 1, i, value - low)
    return best


def summarize(trades: list[Trade]) -> dict[str, object]:
    curve = equity(trades)
    first, last, gain = best_stretch(curve)
    stretch = trades[first : last + 1]
    by_coin: dict[str, float] = defaultdict(float)
    for t in stretch:
        by_coin[t.coin] += t.pnl
    by_reason: dict[str, list[float]] = defaultdict(list)
    for t in trades:
        by_reason[t.reason].append(t.pnl)
    filled = [t for t in trades if t.reason != "entry_reverted"]
    return {
        "trades": len(filled), "coins": len({t.coin for t in filled}), "bots": len({t.bot for t in filled}),
        "win_rate": sum(t.pnl > 0 for t in filled) / len(filled), "avg_trade_sol": sum(t.spent for t in filled) / len(filled),
        "total_sol": curve[-1], "stretch": (first, last), "stretch_sol": gain, "stretch_trades": sum(t.reason != "entry_reverted" for t in stretch),
        "stretch_hours": (trades[last].closed - trades[first].closed).total_seconds() / 3600, "stretch_best_coin_sol": max(by_coin.values()),
        "by_reason": {k: (len(v), sum(v)) for k, v in by_reason.items()},
    }


def usd(sol: float) -> str:
    return f"{'-' if sol < 0 else '+'}${abs(sol) * SOL_USD:,.0f}"


def print_report(trades: list[Trade], s: dict) -> None:
    print(f"{s['trades']:,} paper trades on {s['coins']:,} coins by {s['bots']} bots, {s['win_rate']:.0%} won, about ${s['avg_trade_sol'] * SOL_USD:.2f} each")
    print(f"Best stretch  {s['stretch_sol']:+.2f} SOL ({usd(s['stretch_sol'])}) in {s['stretch_hours']:.0f} hours over {s['stretch_trades']} trades")
    print(f"  one coin made {s['stretch_best_coin_sol']:+.2f} of that; without it: {s['stretch_sol'] - s['stretch_best_coin_sol']:+.2f} SOL")
    print(f"Whole test    {s['total_sol']:+.2f} SOL ({usd(s['total_sol'])})\n")
    print(f"{'how it sold':<24}{'trades':>7}{'SOL':>9}")
    for reason, (n, total) in sorted(s["by_reason"].items(), key=lambda kv: -kv[1][1]):
        print(f"{reason:<24}{n:>7}{total:>+9.2f}")


def draw(trades: list[Trade], s: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    bg, ink, muted, grid, line, gain, loss = "#0f1113", "#e8eaed", "#a0a7af", "#24282d", "#3987e5", "#3fbf7f", "#e5544b"
    plt.rcParams.update({"font.family": next((f for f in ("Segoe UI", "Arial") if f in installed), "DejaVu Sans"), "text.color": ink,
                         "axes.facecolor": bg, "figure.facecolor": bg, "xtick.color": muted, "ytick.color": muted})
    fig = plt.figure(figsize=(16, 9), dpi=100)
    top = fig.add_axes((0.06, 0.45, 0.91, 0.36))
    bars = fig.add_axes((0.17, 0.085, 0.80, 0.24))
    times, curve = [t.closed for t in trades], equity(trades)
    first, last = s["stretch"]
    top.axvspan(times[first], times[last], color=gain, alpha=0.10, lw=0)
    top.axhline(0, color=muted, lw=1)
    top.step(times, curve, where="post", color=line, lw=2)
    for i, color, text, dy, ha in ((last, gain, f"best stretch: {s['stretch_sol']:+.2f} SOL ({usd(s['stretch_sol'])}) in {s['stretch_hours']:.0f} hours", 0.45, "left"),
                                   (len(curve) - 1, loss, f"end: {s['total_sol']:+.2f} SOL ({usd(s['total_sol'])})", 0.75, "right")):
        top.scatter([times[i]], [curve[i]], s=70, color=color, edgecolors=bg, linewidths=2, zorder=4)
        top.text(times[i], dy if color == gain else curve[i] + dy, text, color=ink, fontsize=14, weight="bold", ha=ha)
    star = max(range(first, last + 1), key=lambda i: trades[i].pnl)  # the coin that carried the best stretch
    top.text(times[star], (curve[star] + curve[first]) / 2, f"one coin: {s['stretch_best_coin_sol']:+.2f} SOL  ", fontsize=12.5, color=ink, ha="right", va="center")
    top.set_ylim(-7.4, 1.1)
    top.yaxis.set_major_formatter(lambda v, _pos: f"{v:+.0f} SOL" if v else "0")
    top.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    top.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    top.grid(axis="y", color=grid)
    groups = {"Held past graduation": ("held_past_graduation", "graduation"), "Take profit": ("take_profit",), "Stop loss": ("stop_loss",),
              "Stalled or timed out": ("stagnation", "max_hold", "progress_stop", "ride_over"), "Trailing stop": ("trailing_stop",)}
    grouped = {name: sum(s["by_reason"].get(k, (0, 0.0))[1] for k in keys) for name, keys in groups.items()}
    grouped["Everything else"] = s["total_sol"] - sum(grouped.values())
    items = sorted(grouped.items(), key=lambda kv: -kv[1])
    bars.barh(range(len(items)), [v for _, v in items], height=0.56, color=[gain if v > 0 else loss for _, v in items])
    for i, (_, v) in enumerate(items):
        bars.text(v + (0.4 if v > 0 else -0.4), i, f"{v:+.1f}", va="center", ha="left" if v > 0 else "right", fontsize=13, weight="bold")
    bars.set_yticks(range(len(items)), [n for n, _ in items], fontsize=13, color=ink)
    bars.invert_yaxis()
    bars.axvline(0, color=muted, lw=1)
    bars.set_xlim(-27, 32)
    bars.set_xticks([])
    for ax in (top, bars):
        ax.tick_params(length=0, labelsize=13)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.text(0.03, 0.925, "Trench Bot: two weeks of paper trading", fontsize=25, weight="bold")
    fig.text(0.03, 0.88, f"{s['trades']:,} simulated trades on {s['coins']:,} coins, about ${s['avg_trade_sol'] * SOL_USD:.0f} each. No real money.", fontsize=15, color=muted)
    fig.text(0.03, 0.83, "Running profit, after fees", fontsize=15, weight="bold")
    fig.text(0.03, 0.355, "Profit by how the trade ended (SOL)", fontsize=15, weight="bold")
    fig.text(0.03, 0.028, f"USD at ${SOL_USD} per SOL, the median price during the test. Data: results/paper_trades.csv", fontsize=11.5, color=muted)
    fig.savefig(path, facecolor=bg)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the paper-trading results from the raw trades.")
    parser.add_argument("--chart", action="store_true", help="also draw results/results.png")
    args = parser.parse_args()
    trades = load()
    stats = summarize(trades)
    print_report(trades, stats)
    if args.chart:
        draw(trades, stats, RESULTS / "results.png")
        print(f"\nSaved {RESULTS / 'results.png'}")


if __name__ == "__main__":
    main()
