"""Draws the Discord logo that floats up and down and twirls, for the front page and the README.  python tools/make_invite.py

Without any animation (or if somebody has turned them off) it's just the logo.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.make_icon import logo

OUT = ROOT / "images" / "discord.svg"
LINK = "https://discord.gg/tcXUMtk5aD"
ALT = "Join the Trench Bot Discord"
# fmt: off
DISCORD = "M20.317 4.37a19.791 19.791 0 0 0-4.885-1.515.074.074 0 0 0-.079.037c-.21.375-.444.864-.608 1.25a18.27 18.27 0 0 0-5.487 0 12.64 12.64 0 0 0-.617-1.25.077.077 0 0 0-.079-.037A19.736 19.736 0 0 0 3.677 4.37a.07.07 0 0 0-.032.027C.533 9.046-.32 13.58.099 18.057a.082.082 0 0 0 .031.057 19.9 19.9 0 0 0 5.993 3.03.078.078 0 0 0 .084-.028c.462-.63.874-1.295 1.226-1.994a.076.076 0 0 0-.041-.106 13.107 13.107 0 0 1-1.872-.892.077.077 0 0 1-.008-.128 10.2 10.2 0 0 0 .372-.292.074.074 0 0 1 .077-.01c3.928 1.793 8.18 1.793 12.062 0a.074.074 0 0 1 .078.01c.12.098.246.198.373.292a.077.077 0 0 1-.006.127 12.299 12.299 0 0 1-1.873.892.077.077 0 0 0-.041.107c.36.698.772 1.362 1.225 1.993a.076.076 0 0 0 .084.028 19.839 19.839 0 0 0 6.002-3.03.077.077 0 0 0 .032-.054c.5-5.177-.838-9.674-3.549-13.66a.061.061 0 0 0-.031-.03zM8.02 15.33c-1.183 0-2.157-1.085-2.157-2.419 0-1.333.956-2.419 2.157-2.419 1.21 0 2.176 1.096 2.157 2.42 0 1.333-.956 2.418-2.157 2.418zm7.975 0c-1.183 0-2.157-1.085-2.157-2.419 0-1.333.955-2.419 2.157-2.419 1.21 0 2.176 1.096 2.157 2.42 0 1.333-.946 2.418-2.157 2.418z"
# fmt: on

MOVES = """
.hop-up{animation:hop-up 3s ease-in-out infinite}
.hop-spin{transform-box:fill-box;transform-origin:center;animation:hop-spin 6s ease-in-out infinite}
.hop-low{transform-box:fill-box;transform-origin:center;animation:hop-low 3s ease-in-out infinite}
@keyframes hop-up{50%{transform:translateY(-14px)}}
@keyframes hop-spin{0%,100%{transform:rotate(-5deg)}30%{transform:rotate(5deg)}55%{transform:none;animation-timing-function:ease-in}65%{transform:scaleX(0);animation-timing-function:ease-out}75%{transform:scaleX(-1);animation-timing-function:ease-in}85%{transform:scaleX(0);animation-timing-function:ease-out}95%{transform:none}}
@keyframes hop-low{50%{transform:scaleX(.72)}}
@media(prefers-reduced-motion:reduce){[class^=hop-]{animation:none!important}}
""".replace("\n", "")


def floating(ink: str) -> str:
    """The logo and its shadow, 200 wide and 200 high."""
    return f'<g class="hop-up"><g class="hop-spin"><path transform="translate(28 28) scale(6)" d="{DISCORD}" fill="{ink}"/></g></g><ellipse class="hop-low" cx="100" cy="188" rx="52" ry="5" fill="{ink}" opacity=".3"/>'


def banner(high: int = 260) -> str:
    """For the README. 640 high it's the one to post somewhere (images/discord.png), so it also has the name and the link on it."""
    field, ink, red = "#10281b", "#b8f5d0", "#ff5a45"
    if high > 400:
        inside = (f'<g transform="translate(454 58) scale(.54)">{logo(ink, red)}</g><g transform="translate(470 146) scale(1.3)">{floating(ink)}</g>'
                  f'<text x="600" y="492" font-size="64" letter-spacing="-1.5" text-anchor="middle" fill="{ink}">Join the Discord</text><text x="600" y="554" font-size="28" text-anchor="middle" fill="{ink}">{LINK.removeprefix("https://")}</text>')
    else:
        inside = f'<g transform="translate(236 30)">{floating(ink)}</g><text x="474" y="134" font-size="60" letter-spacing="-1.5" fill="{ink}">Join the Discord</text><text x="476" y="176" font-size="24" fill="{ink}">Get the updates, or apply to build it with me</text>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {high}" role="img" aria-label="{ALT}"><style>text{{font-family:"Space Grotesk",Inter,"Segoe UI",Helvetica,Arial,sans-serif;font-weight:700}}{MOVES}</style>'
            f'<rect width="1200" height="{high}" fill="{field}"/>{inside}</svg>\n')


def main() -> None:
    OUT.write_text(banner(), encoding="utf-8", newline="\n")
    print(f"{OUT.name}, {OUT.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
