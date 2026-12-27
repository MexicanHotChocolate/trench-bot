"""Builds luck/index.html, the same thing without Python.  python -m luck.page"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def example() -> str:
    """My own bots' 1,847 paper trades. Orders that never went through are left out, like in the README."""
    with (HERE.parent / "results" / "paper_trades.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["exit_reason"] != "entry_reverted"]
    return "\n".join(["opened_at,closed_at,coin,bot,roi_pct", *(",".join([r["opened_at"], r["closed_at"], r["coin"].removeprefix("coin_"), r["bot"], r["roi_pct"]]) for r in rows)])


def build() -> str:
    page = (HERE / "page.html").read_text(encoding="utf-8")
    for mark, text in (("/*ENGINE*/", (HERE / "engine.js").read_text(encoding="utf-8")), ("/*EXAMPLE*/", example())):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, text)
    return page


def main() -> None:
    page = build()
    (HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"luck/index.html, {len(page) / 1000:.0f} KB")


if __name__ == "__main__":
    main()
