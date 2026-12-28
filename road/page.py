"""Builds index.html, the front page of https://mexicanhotchocolate.github.io/trench-bot/.  python -m road.page

Everything about results comes from the exam itself, so the page can't say something else than  python start.py exam.
"""

from __future__ import annotations

import re
from html import escape
from pathlib import Path

from road.exam import BOTS, GATES, Card, everybody

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "index.html"


def card(c: Card) -> str:
    rows = "".join(f'<li{" class=no" if g.passed is False else ""}><b>{"pass" if g.passed else "-" if g.passed is None else "FAIL"}</b><div><b>{n}. {escape(g.name)}</b><span>{escape(g.seen)}</span></div></li>' for n, g in enumerate(c.gates, 1))
    return f'<ol class="gates">{rows}</ol><p class="said">{"Ready" if c.ready else "Not ready"}: {c.passed} of {len(GATES)}</p>'


def board(cards: list[Card]) -> str:
    rows = "".join(f"<tr><td>{escape(c.who)}</td><td>{c.passed} of {len(GATES)}</td><td>{c.average:+.1f}%</td><td>{c.trades:,}</td></tr>" for c in sorted(cards, key=lambda c: (-c.passed, -c.average)))
    return f"<table><thead><tr><th>Who</th><th>Gates</th><th>Per trade</th><th>Trades</th></tr></thead><tbody>{rows}</tbody></table>"


def build(cards: list[Card]) -> str:
    from tools.make_icon import mark
    from tools.make_invite import DISCORD, MOVES, scene

    page, first = (HERE / "page.html").read_text(encoding="utf-8"), next(c for c in cards if c.who == next(BOTS.glob("first*.py")).stem)
    icon = re.search(r'<link rel="icon" href="[^"]*">', (HERE.parent / "luck" / "page.html").read_text(encoding="utf-8"))
    assert icon is not None
    for place, text in (("<!--ICON-->", icon[0]), ("<!--MARK-->", f'<svg viewBox="0 0 20 20" aria-hidden="true">{mark("currentColor", "var(--red)")}</svg>'), ("<!--CARD-->", card(first)), ("<!--MOVES-->", MOVES), ("<!--DIG-->", scene("currentColor", "var(--red)")), ("<!--DISCORD-->", f'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="{DISCORD}" fill="currentColor"/></svg>'), ("<!--BOARD-->", board(cards))):
        assert page.count(place) == 1, place
        page = page.replace(place, text)
    return page


def main() -> None:
    page = build(everybody())
    OUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"index.html, {len(page) / 1000:.0f} KB")


if __name__ == "__main__":
    main()
