"""Draws the figures of the paper from paper/results.  python -m paper.figures"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
INK, SOFT, GRID, RADAR, OTHER, PALE = "#111", "#333", "#dcdcdc", "#a32020", "#27507f", "#8a8a8a"
FONT = 'font-family="Palatino Linotype,Palatino,Book Antiqua,serif"'


def result(name: str) -> Any:
    return json.loads((HERE / "results" / f"{name}.json").read_text(encoding="utf-8"))


class Plot:
    """A small chart: numbers in, SVG out."""

    def __init__(self, width: int, height: int, x: tuple[float, float], y: tuple[float, float], *, left: int = 52, bottom: int = 44, top: int = 14, right: int = 14, log_x: bool = False) -> None:
        self.w, self.h, self.lx, self.parts = width, height, log_x, []
        self.x0, self.x1, self.y0, self.y1 = left, width - right, height - bottom, top
        self.xr, self.yr = tuple(math.log10(v) for v in x) if log_x else x, y

    def px(self, v: float) -> float:
        v = math.log10(v) if self.lx else v
        return self.x0 + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * (self.x1 - self.x0)

    def py(self, v: float) -> float:
        return self.y0 + (v - self.yr[0]) / (self.yr[1] - self.yr[0]) * (self.y1 - self.y0)

    def text(self, x: float, y: float, words: str, *, size: float = 12, colour: str = INK, anchor: str = "start", weight: int = 400, turn: bool = False) -> None:
        rotate = f' transform="rotate(-90 {x:.1f} {y:.1f})"' if turn else ""
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" {FONT} font-size="{size}" font-weight="{weight}" fill="{colour}" text-anchor="{anchor}"{rotate}>{words}</text>')

    def line(self, points: Sequence[tuple[float, float]], colour: str = INK, width: float = 2, dash: str = "") -> None:
        path = " ".join(f"{'L' if i else 'M'}{x:.1f} {y:.1f}" for i, (x, y) in enumerate(points))
        self.parts.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')

    def dot(self, x: float, y: float, colour: str = INK, r: float = 4.5, fill: str | None = None) -> None:
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill or colour}" stroke="{colour if fill else "#fff"}" stroke-width="1.5"/>')

    def bar(self, x: float, y: float, width: float, height: float, colour: str) -> None:
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.5, width):.1f}" height="{height:.1f}" rx="2" fill="{colour}"/>')

    def grid_y(self, values: Sequence[float], label: Callable[[float], str], title: str = "") -> None:
        self.line([(self.x0, self.y1), (self.x0, self.y0)], INK, 0.8)
        for v in values:
            self.line([(self.x0, self.py(v)), (self.x0 + 4, self.py(v))], INK, 0.8)
            self.text(self.x0 - 7, self.py(v) + 4, label(v), colour=SOFT, anchor="end")
        if title:
            self.text(13, (self.y0 + self.y1) / 2, title, colour=SOFT, anchor="middle", turn=True)

    def ticks_x(self, values: Sequence[float], label: Callable[[float], str], title: str = "") -> None:
        self.line([(self.x0, self.y0), (self.x1, self.y0)], INK, 0.8)
        for v in values:
            self.line([(self.px(v), self.y0), (self.px(v), self.y0 - 4)], INK, 0.8)
            self.text(self.px(v), self.y0 + 17, label(v), colour=SOFT, anchor="middle")
        if title:
            self.text((self.x0 + self.x1) / 2, self.h - 6, title, colour=SOFT, anchor="middle")

    def svg(self) -> str:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}">{"".join(self.parts)}</svg>\n'


def short(n: float) -> str:
    return f"{n / 1000:.0f}k" if n >= 1000 else f"{n:.0f}"


def scores() -> str:
    """The radar next to simpler methods at five moments, with ranges from drawing whole groups again."""
    rows, ranges = result("test")["rows"], result("strangers")["rows"]
    kinds = (("creator", "creator's purchase alone", PALE), ("boosting", "boosted trees", OTHER), ("radar", "radar", RADAR))
    p = Plot(700, 262, (0, len(rows)), (0.76, 1.0), right=10, bottom=58)
    p.grid_y([0.8, 0.85, 0.9, 0.95, 1.0], lambda v: f"{v:.2f}", "score on newer coins")
    p.line([(p.x0, p.y0), (p.x1, p.y0)], INK, 0.8)
    for i, (r, q) in enumerate(zip(rows, ranges, strict=True)):
        for dx, (key, _, colour) in zip((-36, 0, 36), kinds, strict=True):
            x, y = p.px(i + 0.5) + dx, p.py(r[key])
            low, high = q["range"][key]
            p.line([(x, p.py(high)), (x, p.py(max(0.76, low)))], colour, 1.6)
            p.dot(x, y, colour, 6)
            p.text(x + 9, y + 4, f"{r[key]:.2f}"[1:], size=11, weight=700 if key == "radar" else 400)
        p.text(p.px(i + 0.5), p.y0 + 17, r["moment"].replace(" of the curve", " of curve"), colour=SOFT, anchor="middle")
    for i, (_, name, colour) in enumerate(kinds):
        p.dot(p.x0 + 150 + i * 175, p.h - 10, colour, 6)
        p.text(p.x0 + 161 + i * 175, p.h - 6, name)
    return p.svg()


def scaling() -> str:
    """Left: bigger models guess the next trade better. Middle: so do models with more coins. Right: the crash score stops growing."""
    s = result("scaling")
    out = []
    size, data = sorted(s["size"], key=lambda r: r["numbers"]), sorted(s["data"], key=lambda r: r["trades"])
    low, high = min(r["loss"] for r in size + data) - 0.05, max(r["loss"] for r in size + data) + 0.05
    for rows, key, title in ((size, "numbers", "numbers in the model"), (data, "trades", "trades to learn from")):
        values = [r[key] for r in rows]
        p = Plot(300, 250, (min(values) * 0.75, max(values) * 1.35), (low, high), log_x=True, left=46)
        p.grid_y(np.arange(math.ceil(low * 5) / 5, high, 0.2), lambda v: f"{v:.1f}", "loss on new coins (nats a trade)")
        p.ticks_x(values if len(values) < 5 else values[::2], short, title)
        for width in sorted({r["width"] for r in rows}) if key == "trades" else [0]:
            line = [r for r in rows if key != "trades" or r["width"] == width]
            colour = RADAR if width in (0, 64) else OTHER
            p.line([(p.px(r[key]), p.py(r["loss"])) for r in line], colour)
            for r in line:
                p.dot(p.px(r[key]), p.py(r["loss"]), colour)
            if key == "trades":
                big = line[0]["numbers"] > 20000
                p.text(p.px(line[-1][key]) + (4 if not big else -8), p.py(line[-1]["loss"]) + (-10 if not big else 4), f"{short(line[0]['numbers'])} numbers", size=11.5, anchor="end")
        out.append(p.svg())
    crash = sorted(s["crash"], key=lambda r: r["numbers"])
    p = Plot(300, 250, (crash[0]["numbers"] * 0.75, crash[-1]["numbers"] * 1.35), (0.92, 0.96), log_x=True, left=50)
    p.grid_y([0.92, 0.93, 0.94, 0.95, 0.96], lambda v: f"{v:.2f}", "crash score, held-out coins")
    p.ticks_x([r["numbers"] for r in crash], short, "numbers in one net")
    p.line([(p.px(r["numbers"]), p.py(r["score"])) for r in crash], RADAR)
    for r in crash:
        p.dot(p.px(r["numbers"]), p.py(r["score"]), RADAR)
    out.append(p.svg())
    return "\n".join(out)


def probe() -> str:
    """How well a straight line through the model's thoughts separates fake wallets, by what the thoughts come from."""
    r = result("probe")
    names = (("inputs", "the bare numbers"), ("untrained", "a model that learned nothing"), ("trained", "a model that only learned to guess trades"))
    p = Plot(700, 214, (0.5, 1.0), (0, 1), left=262, bottom=40, top=6, right=30)
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        p.line([(p.px(v), p.y1), (p.px(v), p.y0)], GRID, 1)
    p.ticks_x((0.5, 0.6, 0.7, 0.8, 0.9, 1.0), lambda v: f"{v:.1f}", "score of the straight line (0.5 = guessing)")
    for row, (key, name) in enumerate(names):
        y = p.y1 + 14 + row * 52
        p.text(p.x0 - 12, y + 19, name, anchor="end", weight=700 if key == "trained" else 400)
        for i, question in enumerate(("inside", "wallet")):
            v, colour = r[key][question], (RADAR, OTHER)[i]
            p.bar(p.x0, y + i * 17, p.px(v["mean"]) - p.x0, 14, colour)
            p.line([(p.px(v["mean"] - v["spread"]), y + i * 17 + 7), (p.px(min(1, v["mean"] + v["spread"])), y + i * 17 + 7)], INK, 1.5)
            p.text(p.px(v["mean"] + v["spread"]) + 6, y + i * 17 + 11, f"{v['mean']:.2f}", size=11.5)
    return p.svg()


def people() -> str:
    """Every crash in three hours of the morning, one row per group of wallets."""
    d = result("people")
    crashes = [c for c in d["crashes"] if c["hour"] < 12]
    count = {g: sum(c["group"] == g for c in crashes) for g in {c["group"] for c in crashes}}
    rows = sorted((g for g in count if count[g] > 1), key=lambda g: (-count[g], g)) + [None]
    p = Plot(700, 36 + 17 * len(rows) + 34, (7.2, 10.55), (0, 1), left=120, bottom=34, top=26, right=96)
    for hour in (7.5, 8, 8.5, 9, 9.5, 10, 10.5):
        p.line([(p.px(hour), p.y1), (p.px(hour), p.y0)], GRID, 1)
        p.text(p.px(hour), p.y0 + 17, f"{int(hour)}:{'30' if hour % 1 else '00'}", colour=SOFT, anchor="middle")
    p.text(p.x1 + 12, 14, "result, SOL", colour=SOFT)
    for x, colour, words in ((p.x0, RADAR, "crash that paid off"), (p.x0 + 150, INK, "crash at a loss (bigger dot = more SOL)")):
        p.dot(x + 6, 10, colour, 5)
        p.text(x + 16, 14, words, colour=SOFT)
    for i, g in enumerate(rows):
        y = p.y1 + 9 + i * 17
        mine = sorted((c for c in crashes if (count[c["group"]] == 1 if g is None else c["group"] == g)), key=lambda c: c["hour"])
        p.text(p.x0 - 12, y + 4, f"group {i + 1}" if g is not None else f"{len(mine)} loners", size=11.5, anchor="end")
        if g is not None:
            p.line([(p.px(mine[0]["hour"]), y), (p.px(mine[-1]["hour"]), y)], "#b9bec6", 1.2)
        for c in mine:
            p.dot(p.px(c["hour"]), y, RADAR if c["result"] > 0 else INK, min(8.0, 2.6 + 0.8 * math.sqrt(abs(c["result"]))))
        p.text(p.x1 + 12, y + 4, f"{sum(c['result'] for c in mine):+.0f}".replace("-0", "0").replace("+0", "0").replace("-", "−"), size=11.5)
    return p.svg()


def promise() -> str:
    """Promised and kept shares of false alarms when the level is used at another time, and the crashes caught."""
    d = result("promise")
    p = Plot(340, 280, (0, 0.21), (0, 0.4), left=52)
    p.grid_y([0, 0.1, 0.2, 0.3, 0.4], lambda v: f"{v:.0%}", "false alarms, whole life")
    p.ticks_x([0, 0.05, 0.1, 0.15, 0.2], lambda v: f"{v:.0%}", "promised at most")
    p.line([(p.px(0), p.py(0)), (p.px(0.2), p.py(0.2))], INK, 1.5, "4 4")
    for k, (start, end, colour, words) in enumerate((("evening", "morning", RADAR, "set in the evening, used in the morning"), ("first half of the morning", "second half of the morning", PALE, "used half an hour later"),
                                                     ("morning", "evening", OTHER, "set in the morning, used in the evening"))):
        rows = [r for r in d["shift"] if r["from"] == start and r["to"] == end]
        p.line([(p.px(r["promise"]), p.py(min(0.4, r["false_alarms"]))) for r in rows], colour)
        for r in rows:
            p.dot(p.px(r["promise"]), p.py(min(0.4, r["false_alarms"])), colour, 4)
        p.line([(p.x0 + 12, p.y1 + 6 + 16 * k), (p.x0 + 30, p.y1 + 6 + 16 * k)], colour)
        p.text(p.x0 + 36, p.y1 + 10 + 16 * k, words, size=11)
    q = Plot(340, 280, (0, 0.21), (0, 1.0), left=52)
    q.grid_y([0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.0%}", "crashes with an alarm")
    q.ticks_x([0, 0.05, 0.1, 0.15, 0.2], lambda v: f"{v:.0%}", "promised at most")
    q.line([(q.px(r["promise"]), q.py(r["caught"])) for r in d["rows"]], RADAR)
    for r in d["rows"]:
        q.dot(q.px(r["promise"]), q.py(r["caught"]), RADAR)
        q.text(q.px(r["promise"]) + (6 if r["promise"] < 0.15 else 0), q.py(r["caught"]) + 18, f"{r['caught']:.0%}", size=11.5, anchor="start" if r["promise"] < 0.15 else "middle")
    return p.svg() + q.svg()


def shared() -> str:
    """How many wallets two coins have in common, by the time between them: crashes, and ordinary coins as a control."""
    d = result("people")
    crash, normal = d["shared_by_age"][:7], d["ordinary"]["shared_by_age"][:7]
    p = Plot(700, 230, (0, len(crash)), (0, 0.2), left=62, right=10, bottom=58)
    p.grid_y([0, 0.05, 0.1, 0.15, 0.2], lambda v: f"{v:.0%}", "wallets in common")
    p.line([(p.x0, p.y0), (p.x1, p.y0)], INK, 0.8)
    for i, (a, b) in enumerate(zip(crash, normal, strict=True)):
        for dx, r, colour in ((-19, a, RADAR), (19, b, "#b4b4b4")):
            x, share = p.px(i + 0.5) + dx, r["shared"]
            p.bar(x - 17, p.py(share), 34, max(1.5, p.y0 - p.py(share)), colour)
            p.text(x, p.py(share) - 5, f"{share:.0%}" if share >= 0.01 else f"{share:.1%}" if share >= 0.0005 else "0%", size=11, anchor="middle")
        p.text(p.px(i + 0.5), p.y0 + 17, f"{a['minutes'][0]} to {a['minutes'][1]}", colour=SOFT, anchor="middle")
    p.text(p.x0 + 4, p.h - 6, "minutes between two coins", colour=SOFT)
    for k, (colour, words) in enumerate(((RADAR, "two crashes"), ("#b4b4b4", "two ordinary coins with 60 wallets or more"))):
        p.bar(p.x0 + 220 + k * 120, p.h - 16, 12, 12, colour)
        p.text(p.x0 + 238 + k * 120, p.h - 6, words)
    return p.svg()


def _root(v: float) -> float:
    """A scale on which a loss of 1 SOL and a profit of 50 both can be seen."""
    return math.copysign(math.sqrt(abs(v)), v)


def theory() -> str:
    """Left: what the formula says and what the crash really brought. Right: selling by the clock, among the coins that were still alive then."""
    d = result("theory")
    p = Plot(340, 280, (_root(-12), _root(70)), (_root(-12), _root(70)), left=52)
    marks = (-10, -3, 0, 3, 10, 25, 50)
    for v in marks:
        p.line([(p.px(_root(v)), p.y0), (p.px(_root(v)), p.y1)], GRID, 1)
    p.grid_y([_root(v) for v in marks], lambda r: f"{math.copysign(r * r, r):.0f}".replace("-", "−"), "what the crash brought, SOL")
    p.ticks_x([_root(v) for v in marks], lambda r: f"{math.copysign(r * r, r):.0f}".replace("-", "−"), "surplus of the others minus fees, SOL")
    p.line([(p.x0, p.y0), (p.x1, p.y1)], INK, 1.2, "4 4")
    for c in d["crashes"]:
        p.dot(p.px(_root(c["formula"])), p.py(_root(c["real"])), RADAR if c["real"] > 0 else INK, 3.6)
    clock = {int(k): v for k, v in d["clock"].items()}
    q = Plot(340, 280, (5, 100), (0, 420), left=52, right=16)
    q.grid_y([0, 100, 200, 300, 400], lambda v: f"{v:.0f}", "all coins still alive together, SOL")
    q.ticks_x(list(clock), lambda v: f"{v:.0f}", "sold after this many seconds")
    for key, colour in (("clock", OTHER), ("theirs", RADAR)):
        q.line([(q.px(k), q.py(v[key])) for k, v in clock.items()], colour)
        for k, v in clock.items():
            q.dot(q.px(k), q.py(v[key]), colour)
    for k, v in clock.items():
        q.text(q.px(k), q.y0 - 6, f"{v['coins']} coins" if k == 15 else f"{v['coins']}", size=10.5, colour=SOFT, anchor="middle")
    q.text(q.px(22), q.py(clock[15]["theirs"]) - 9, "what they really got", size=11.5)
    q.text(q.px(33), q.py(clock[30]["clock"]) + 14, "selling by the clock", size=11.5)
    return p.svg() + q.svg()


def disguise() -> str:
    """Crashes caught when a share of the person's own trades looks like normal ones."""
    d = result("disguise")
    p = Plot(700, 214, (0, 1.0), (0, 1.0), left=62, right=20)
    p.grid_y([0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.0%}", "crashes caught")
    p.ticks_x([0, 0.1, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.0%}", "share of the person's own trades that are disguised")
    for key, colour, words in (("rows", OTHER, "the radar"), ("vaccinated", RADAR, "after the vaccination")):
        rows = d.get(key)
        if not rows:
            continue
        p.line([(p.px(r["share"]), p.py(r["caught"])) for r in rows], colour)
        for r in rows:
            p.line([(p.px(r["share"]), p.py(r["low"])), (p.px(r["share"]), p.py(r["high"]))], colour, 1.5)
            p.dot(p.px(r["share"]), p.py(r["caught"]), colour)
        p.text(p.px(0.5) + 10, p.py(rows[3]["caught"]) - 8, words)
    return p.svg()


def strangers() -> str:
    """Rows of the table with whole groups drawn again."""
    out = []
    for r in result("strangers")["rows"]:
        span = lambda v, plus="": f"{v[0]:{plus}.3f} to {v[1]:{plus}.3f}".replace("-", "\u2212")  # noqa: E731
        out.append(f"<tr><td>{r['moment']}</td><td>{r['groups']}</td><td>{r['score']['radar']:.3f}</td><td>{span(r['range']['radar'])}</td><td>{span(r['lead_range']['boosting'], '+')}</td>"
                   f"<td>{span(r['lead_range']['creator'], '+')}</td></tr>")
    return "".join(out)


def steady() -> str:
    """Rows of the table with the fixed and the moving alarm."""
    out, rows = [], result("steady")["rows"]
    for fixed, moving, _ in zip(rows[::3], rows[1::3], rows[2::3], strict=True):
        assert fixed["change"] == moving["change"] and (fixed["alarm"], moving["alarm"]) == ("fixed", "steady")
        cells = "".join(f"<td>{r['false']:.1%}</td><td>{'too few' if r['caught'] is None else format(r['caught'], '.0%')}</td>" for r in (fixed, moving))
        out.append(f"<tr><td>{fixed['change']}</td><td>{fixed['normal']}</td>{cells}</tr>")
    return "".join(out)


def around() -> str:
    """The price around a purchase by a known trader, and around similar purchases by other ones."""
    d = result("race")["path"]
    t = [b * 0.216 for b in d["blocks"]]
    p = Plot(700, 236, (-5.5, 5.5), (-16, 24), left=56, bottom=42)
    p.grid_y([-10, 0, 10, 20], lambda v: f"{v:+.0f}".replace("-", "\u2212").replace("+0", "0"), "price change (%)")
    p.ticks_x(range(-5, 6), lambda v: f"{v:.0f}".replace("-", "\u2212"), "seconds from the purchase")
    edge = [(p.px(a), p.py(min(24, b))) for a, b in zip(t, d["high"], strict=True)] + [(p.px(a), p.py(max(-16, b))) for a, b in zip(t[::-1], d["low"][::-1], strict=True)]
    p.parts.append(f'<path d="M{" L".join(f"{x:.1f} {y:.1f}" for x, y in edge)}Z" fill="{INK}" opacity="0.10"/>')
    p.line([(p.x0, p.py(0)), (p.x1, p.py(0))], SOFT, 0.6, "2 3")
    p.line([(p.px(0), p.y0), (p.px(0), p.y1)], SOFT, 0.6, "2 3")
    p.line([(p.px(a), p.py(b)) for a, b in zip(t, d["others"], strict=True)], INK, 1.3, "5 3")
    p.line([(p.px(a), p.py(b)) for a, b in zip(t, d["known"], strict=True)], INK, 1.8)
    for k, (dash, words) in enumerate((("", "known traders"), ("5 3", "matched purchases by others"))):
        p.line([(p.x0 + 18, p.y1 + 12 + 18 * k), (p.x0 + 46, p.y1 + 12 + 18 * k)], INK, 1.3 if dash else 1.8, dash)
        p.text(p.x0 + 53, p.y1 + 16 + 18 * k, words)
    return p.svg()


def line_up() -> str:
    """What each position behind the trader returns, and an order at another time."""
    d = result("race")
    p = Plot(340, 236, (0.4, 7.6), (-8, 17), left=50, bottom=42)
    p.grid_y([-5, 0, 5, 10, 15], lambda v: f"{v:+.0f}".replace("-", "\u2212").replace("+0", "0"), "mean return (%)")
    p.ticks_x(range(1, 8), lambda v: f"{v:.0f}", "position behind the trader")
    q = Plot(340, 236, (-5.8, 5.8), (-8, 34), left=50, bottom=42)
    q.grid_y([0, 10, 20, 30], lambda v: f"{v:+.0f}".replace("+0", "0"))
    q.ticks_x(range(-5, 6), lambda v: f"{v:.0f}".replace("-", "\u2212"), "seconds from the trader's purchase")
    times = [(-r["blocks"] * 0.216, r) for r in d["early"]] + [(r["blocks"] * 0.216, r) for r in d["late"]]
    for plot, points in ((p, [(r["place"], r) for r in d["places"]]), (q, times)):
        plot.line([(plot.x0, plot.py(0)), (plot.x1, plot.py(0))], SOFT, 0.6, "2 3")
        for x, r in points:
            plot.line([(plot.px(x), plot.py(v)) for v in r["range"]], INK, 1)
            plot.dot(plot.px(x), plot.py(r["mean"]), INK, 3.8, None if r["range"][0] > 0 else "#fff")
    return p.svg() + q.svg()


def positions() -> str:
    """Rows of the table with the return of every position."""
    minus = lambda v: f"{v:.1f}".replace("-", "\u2212")  # noqa: E731
    return "".join(f"<tr><td>{r['place']}</td><td>{r['n']}</td><td>{minus(r['mean'])}</td><td>{minus(r['range'][0])} to {minus(r['range'][1])}</td><td>{minus(r['median'])}</td><td>{r['paid_off']:.0%}</td></tr>"
                   for r in result("race")["places"])


FIGURES: dict[str, Callable[[], str]] = {"scores": scores, "scaling": scaling, "probe": probe, "people": people, "shared": shared, "promise": promise, "theory": theory, "disguise": disguise, "strangers": strangers, "steady": steady, "around": around, "line": line_up, "positions": positions}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        try:
            print(name, len(draw()))
        except FileNotFoundError as exc:
            print(name, "waits for", Path(str(exc.filename)).name)
