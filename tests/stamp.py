"""The papers: my name is burned into every page and into the data of the file, and they aren't part of a release. Called by tests/offline_checks.py."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from paper import stamp

PAPER = Path(__file__).resolve().parents[1] / "paper"
Check = Callable[[str, bool], None]


def check_stamp(check: Check) -> None:
    rules = (PAPER.parent / ".gitattributes").read_text(encoding="utf-8")
    check("papers: they stay out of every release", all(f"paper/{name} export-ignore" in rules for name in ("*.pdf", "paper.html", "race.html")))
    papers = [p.read_bytes() for p in sorted(PAPER.glob("*.pdf"))]  # a release has none, and there's nothing to check then
    pages = [len(re.findall(rb"/Type /Page ", p)) for p in papers]
    check("papers: every page is one picture, so there's no watermark layer that one could switch off", all(n >= 4 and len(re.findall(rb"/Subtype /Image", p)) == n for n, p in zip(pages, papers, strict=True)))
    owner = b"\xfe\xff" + stamp.OWNER.encode("utf-16-be")
    check("papers: the file itself says whose it is, twice", all(owner.hex().encode() in p and b"<xmpRights:Owner><rdf:Bag><rdf:li>" + stamp.OWNER.encode() in p for p in papers))
    info, xmp = stamp.about("A & B", "C")
    check("papers: a title can't break that part", b"A &amp; B" in xmp and stamp.HOME.encode("utf-16-be").hex().encode() in info and stamp._string("a (b) \\") == b"(a \\(b\\) \\\\)")
