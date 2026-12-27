"""Builds radar/index.html (the crash game) and the pictures in the README (radar/crash.svg, radar/after.svg) from the data and the trained model.  python -m radar.page"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
PAPER = HERE.parent / "paper" / "frozen.npz"  # the game shows the radar from the paper, and its coins are from the same days


def model_file() -> dict[str, Any]:
    """The weights as 16-bit numbers in one string, the way radar.js reads them."""
    with np.load(PAPER) as z:
        meta = json.loads(str(z["meta"]))
        names = [k for k in z.files if k.startswith("0_")]
        data = b"".join(z[f"{n}_{k[2:]}"].astype("<f2").tobytes() for n in range(meta["nets"]) for k in names)
        params = [[k[2:], *z[k].shape] for k in names]
    return {**meta, "params": params, "data": base64.b64encode(data).decode()}


def scene(z: dict[str, np.ndarray], i: int) -> dict[str, Any]:
    """One coin for the page: [wallet, SOL (minus = sold), slots since the last trade, share sold, progress %, app] per trade before the crash."""
    a = int(z["trades"][:i].sum())
    cut, stop = a + int(z["before"][i]), a + int(z["trades"][i])
    trades = [[int(w), float(f"{s:.4g}"), int(g), round(p / 1000, 3), round(q / 100, 2), int(app)] for w, s, g, p, q, app in
              zip(z["wallet"][a:cut], z["sol"][a:cut], z["gap"][a:cut], z["part"][a:cut], z["progress"][a:cut], z["app"][a:cut], strict=True)]
    trades[0][2] = min(trades[0][2], 5)
    out = {"ev": trades, "crash": bool(z["crash"][i]), "wallets": len({t[0] for t in trades}), "crew": [], "after": None}
    if out["crash"]:
        later = np.flatnonzero(z["gap"][cut + 1:stop] > 0)
        end = cut + 1 + int(later[0]) if len(later) else stop  # every trade in the block of the crash
        out["crew"] = sorted({int(w) for w, s in zip(z["wallet"][cut:end], z["sol"][cut:end], strict=True) if s < 0})
        out["after"] = round(float(z["progress"][end - 1]) / 100, 2)
    return out


def after() -> str:
    """The graduates of the recordings and of the random days: a dot for every pool that was emptied, at its minute."""
    from tools.after_report import MINUTES, from_file

    coins = [p for name in ("graduates.json", "graduates_history.json") for p in from_file(HERE.parent / "paper" / name)]
    x = lambda minute: 20 + 36 * minute  # noqa: E731
    dots, stacked = [], [0] * MINUTES
    for gone in sorted(p["gone"] for p in coins if p["gone"] is not None and p["gone"] <= MINUTES):
        column = math.ceil(gone) - 1  # from minute 7 to 8 is the eighth column
        dots.append(f'<circle cx="{x(column + 0.5):.0f}" cy="{228 - 24 * stacked[column]}" r="11" fill="var(--red)"/>')
        stacked[column] += 1
    ticks = "".join(f'<text x="{x(m)}" y="268" text-anchor="middle">{m}</text>' for m in range(0, MINUTES + 1, 3))
    return (f'<svg viewBox="0 0 580 300" role="img" aria-label="{len(dots)} of {len(coins)} pools were emptied, most of them after minute 4" style="width:100%;height:auto;display:block" fill="currentColor" '
            f'font-family="Inter,system-ui,sans-serif" font-size="15"><rect x="{x(0)}" y="10" width="{x(5) - x(0)}" height="230" opacity=".12"/><text x="{x(2.5):.0f}" y="32" text-anchor="middle">pump.fun buys it</text>'
            f'<path d="M{x(0)} 242H{x(MINUTES)}" stroke="currentColor" stroke-width="2"/>{"".join(dots)}{ticks}<text x="{x(MINUTES / 2):.0f}" y="292" text-anchor="middle">minutes after graduation</text></svg>')


def build(scenes: list[int], story: str) -> str:
    with np.load(HERE / "coins.npz") as f:
        z = {k: f[k] for k in f.files}
    model = model_file()
    data = {"model": model, "alarm": model.pop("alarm"), "suspect": model.pop("suspect"), "scenes": [scene(z, i) for i in scenes]}
    page = (HERE / "page.html").read_text(encoding="utf-8")
    for mark, text in (("<!--STORY-->", story), ("<!--AFTER-->", after()), ("/*DATA*/", json.dumps(data, separators=(",", ":"))), ("/*RADAR*/", (HERE / "radar.js").read_text(encoding="utf-8"))):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, text)
    return page


SCENES = [1862, 2002, 1411, 1986, 1457, 2012, 1490, 1860, 1628, 1981]  # picked by hand from the coins it never saw: one crash it misses, one false alarm



def picture(coin: dict[str, Any]) -> str:
    """The same coin as a short animation that loops: its wallets come in one by one, then most of them turn out to be one person."""
    size: dict[int, float] = {}
    first: dict[int, int] = {}
    for n, (wallet, sol, *_rest) in enumerate(coin["ev"]):
        first.setdefault(wallet, n)
        size[wallet] = size.get(wallet, 0.0) + max(0.0, sol)
    crew, dots, total = set(coin["crew"]), [], len(coin["ev"])
    for i, wallet in enumerate(first):
        a, d = i * 2.39996, math.sqrt((i + 0.5) / len(first))
        x, y, r = 640 + 560 * d * math.cos(a), 236 + 178 * d * math.sin(a), min(15.0, 3 + 4 * math.sqrt(size[wallet]))
        come = 1 + 40 * first[wallet] // total  # it shows up at this percent of the loop
        name = f'class="c" style="--n:n{come};--x:{640 - x:.0f}px;--y:{236 - y:.0f}px"' if wallet in crew else f'class="o" style="--n:n{come}"'
        dots.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.1f}" {name}/>')
    steps = "".join(f"@keyframes n{n}{{0%,{n}%{{opacity:0}}{n + 1}%,100%{{opacity:1}}}}" for n in range(1, 42))
    share = f"{len(crew & set(first))} of these {len(first)} wallets"  # (a few more came in with the crash itself)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 520" role="img" aria-label="{share} sold at once, most likely one person">
<style>
text{{font-family:"Space Grotesk",Inter,"Segoe UI",Helvetica,Arial,sans-serif;font-weight:700;fill:#0b0b0b}}
circle{{fill:#0b0b0b}}
.o{{animation:var(--n) 10s infinite both}}.c{{animation:var(--n) 10s infinite both,pull 10s infinite both}}
.one{{transform-origin:640px 236px;animation:one 10s infinite both}}.a{{animation:a 10s infinite both}}.b{{animation:b 10s infinite both}}
{steps}
@keyframes pull{{0%,56%{{transform:none;fill:#0b0b0b}}58%{{transform:none;fill:#e0230f}}66%,100%{{transform:translate(var(--x),var(--y));fill:#e0230f}}}}
@keyframes one{{0%,61%{{transform:scale(0)}}67%,100%{{transform:none}}}}
@keyframes a{{0%,57%{{opacity:1}}58%,100%{{opacity:0}}}}
@keyframes b{{0%,66%{{opacity:0}}67%,100%{{opacity:1}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}.a{{opacity:0}}.c{{opacity:0}}}}
</style>
<rect width="1280" height="520" fill="#b8f5d0"/>
{"".join(dots)}
<g class="one"><circle cx="640" cy="236" r="104" style="fill:#e0230f"/><text x="640" y="240" text-anchor="middle" font-size="42" style="fill:#fff">1 person</text><text x="640" y="272" text-anchor="middle" font-size="21" style="fill:#fff">{len(crew & set(first))} wallets</text></g>
<text class="a" x="640" y="484" text-anchor="middle" font-size="34">{len(first)} wallets buy a brand new coin.</text>
<text class="b" x="640" y="484" text-anchor="middle" font-size="34">{share} sold at once. Most likely one person.</text>
</svg>
"""


def main() -> None:
    page = build(SCENES, (HERE / "story.html").read_text(encoding="utf-8"))
    (HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")
    with np.load(HERE / "coins.npz") as f:
        svg = picture(scene({k: f[k] for k in f.files}, SCENES[0]))
    (HERE / "crash.svg").write_text(svg, encoding="utf-8", newline="\n")
    # GitHub shows it on white and on black, so the grey has to work on both
    dots = after().replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1).replace("currentColor", "#7d8590").replace("var(--red)", "#e0230f")
    (HERE / "after.svg").write_text(dots + "\n", encoding="utf-8", newline="\n")
    print(f"radar/index.html, {len(page) / 1000:.0f} KB, and radar/crash.svg, {len(svg) / 1000:.0f} KB")


if __name__ == "__main__":
    main()
