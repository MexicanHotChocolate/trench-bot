"""Puts the figures into both papers and prints them as PDFs, with my name through every page.  python -m paper.build  (needs Edge or Chrome, and pypdfium2)"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from paper import stamp
from paper.figures import FIGURES, result

HERE = Path(__file__).parent
PAPERS = {"paper.html": ("a_crowd_of_one.pdf", "A Crowd of One", "Coordinated crashes on a memecoin launchpad"), "race.html": ("first_in_line.pdf", "First in Line", "The value of queue position in memecoin copy trading")}
BROWSERS = ("msedge", "chrome", "google-chrome", "chromium", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe")


class Results:
    """paper/results/*.json as r.name, so the text can say {{r.theory["groups"]}} and never shows a number that is not in a result."""

    def __getattr__(self, name: str) -> Any:
        return result(name)


def fill(html: str) -> str:
    """Replaces every {{expression}} and {{expression|format}} in the text. The paper is our own file, so it may calculate."""
    names = {"r": Results(), "sum": sum, "len": len, "min": min, "max": max, "round": round, "sorted": sorted, "abs": abs, "np": np}

    def value(m: re.Match[str]) -> str:
        expression, _, form = m.group(1).partition("|")
        try:
            found = eval(expression, {"__builtins__": {}, **names})  # noqa: S307
        except Exception as exc:
            raise SystemExit(f"The paper asks for a number that no result has: {expression} ({exc})") from exc
        return format(found, form.strip()).replace("-", "\u2212") if form else str(found)

    return re.sub(r"\{\{(.+?)\}\}", value, html)


def typeset(html: str) -> str:
    """Curly quotes and apostrophes in the text, but not in tags, styles or code."""
    parts = re.split(r"(<style>.*?</style>|<svg.*?</svg>|<code>.*?</code>|<[^>]+>)", html, flags=re.S)
    parts[::2] = [re.sub(r"'", "\u2019", re.sub(r'"([^"]+)"', "\u201c\\1\u201d", text)) for text in parts[::2]]
    return "".join(parts)


def page(name: str = "paper.html") -> str:
    html = (HERE / name).read_text(encoding="utf-8")
    if "<!--STYLE-->" in html:  # both papers look the same
        html = html.replace("<!--STYLE-->", re.search(r"<style>.*?</style>", (HERE / "paper.html").read_text(encoding="utf-8"), re.S).group(0))
    html = fill(html)
    for figure, draw in FIGURES.items():
        mark = f"<!--{figure}-->"
        if mark in html:
            html = html.replace(mark, draw(), 1)
    html = typeset(html)
    left = re.findall(r"<!--\w+-->|\{\{", html)
    assert not left, f"{name} has places nobody filled: {left}"
    return html


def _print(browser: str, html: str, folder: str, name: str) -> Path:
    source, printed = Path(folder) / f"{name}.html", Path(folder) / f"{name}.pdf"
    source.write_text(html, encoding="utf-8")
    subprocess.run([browser, "--headless", "--disable-gpu", f"--user-data-dir={folder}/browser", "--no-pdf-header-footer", f"--print-to-pdf={printed}", source.as_uri()], check=True, capture_output=True, timeout=90)
    return printed


def main() -> None:
    browser = next((b for b in BROWSERS if shutil.which(b) or Path(b).is_file()), None)
    if browser is None:
        raise SystemExit("No Edge or Chrome found, so there is nothing to print the PDFs with.")
    for name, (pdf, title, subject) in PAPERS.items():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            printed = _print(browser, page(name), folder, "paper")
            pages = stamp.burn(printed, _print(browser, stamp.sheet(*stamp.size(printed)), folder, "stamp"), HERE / pdf, title, subject)
        print(f"paper/{pdf}, {pages} pages, {(HERE / pdf).stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
