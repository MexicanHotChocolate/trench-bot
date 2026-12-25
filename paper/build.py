"""Puts the figures into the paper and prints it as a PDF.  python -m paper.build  (needs Edge or Chrome for the PDF)"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from paper.figures import FIGURES

HERE = Path(__file__).parent
BROWSERS = ("msedge", "chrome", "google-chrome", "chromium", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def page() -> str:
    html = (HERE / "paper.html").read_text(encoding="utf-8")
    for name, draw in FIGURES.items():
        mark = f"<!--{name}-->"
        assert html.count(mark) == 1, mark
        html = html.replace(mark, draw())
    return html


def main() -> None:
    browser = next((b for b in BROWSERS if shutil.which(b) or Path(b).is_file()), None)
    if browser is None:
        raise SystemExit("No Edge or Chrome found, so there is nothing to print the PDF with.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        whole = Path(folder) / "paper.html"
        whole.write_text(page(), encoding="utf-8")
        subprocess.run([browser, "--headless", "--disable-gpu", f"--user-data-dir={folder}/browser", "--no-pdf-header-footer", f"--print-to-pdf={HERE / 'a_crowd_of_one.pdf'}", whole.as_uri()],
                       check=True, capture_output=True, timeout=90)
    print(f"paper/a_crowd_of_one.pdf, {(HERE / 'a_crowd_of_one.pdf').stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
