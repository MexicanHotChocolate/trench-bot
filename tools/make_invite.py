"""Draws the digger in the trench, the invitation to the Discord on the front page and in the README.  python tools/make_invite.py

One person is digging already, and the dashed one next to them is still free. Without any animation (or if somebody has turned them off) it's just a
picture, so every part stands where it belongs before it moves.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.make_icon import logo

OUT = ROOT / "images" / "discord.svg"
LINK = "https://discord.gg/tcXUMtk5aD"
ALT = "Come dig with me. Somebody is digging a trench, and the spot next to them is still free. Join the Trench Bot Discord"
TRENCH = "M8 104H136L172 268H432L492 120 556 52"
# fmt: off
DISCORD = "M20.317 4.37a19.791 19.791 0 0 0-4.885-1.515.074.074 0 0 0-.079.037c-.21.375-.444.864-.608 1.25a18.27 18.27 0 0 0-5.487 0 12.64 12.64 0 0 0-.617-1.25.077.077 0 0 0-.079-.037A19.736 19.736 0 0 0 3.677 4.37a.07.07 0 0 0-.032.027C.533 9.046-.32 13.58.099 18.057a.082.082 0 0 0 .031.057 19.9 19.9 0 0 0 5.993 3.03.078.078 0 0 0 .084-.028c.462-.63.874-1.295 1.226-1.994a.076.076 0 0 0-.041-.106 13.107 13.107 0 0 1-1.872-.892.077.077 0 0 1-.008-.128 10.2 10.2 0 0 0 .372-.292.074.074 0 0 1 .077-.01c3.928 1.793 8.18 1.793 12.062 0a.074.074 0 0 1 .078.01c.12.098.246.198.373.292a.077.077 0 0 1-.006.127 12.299 12.299 0 0 1-1.873.892.077.077 0 0 0-.041.107c.36.698.772 1.362 1.225 1.993a.076.076 0 0 0 .084.028 19.839 19.839 0 0 0 6.002-3.03.077.077 0 0 0 .032-.054c.5-5.177-.838-9.674-3.549-13.66a.061.061 0 0 0-.031-.03zM8.02 15.33c-1.183 0-2.157-1.085-2.157-2.419 0-1.333.956-2.419 2.157-2.419 1.21 0 2.176 1.096 2.157 2.42 0 1.333-.956 2.418-2.157 2.418zm7.975 0c-1.183 0-2.157-1.085-2.157-2.419 0-1.333.955-2.419 2.157-2.419 1.21 0 2.176 1.096 2.157 2.42 0 1.333-.946 2.418-2.157 2.418z"
# fmt: on

MOVES = """
.dig-way{stroke-dasharray:1;animation:dig-way 1.5s cubic-bezier(.6,0,.2,1) both}
.dig-dot{transform-box:fill-box;transform-origin:center;animation:dig-pop .5s 1.35s cubic-bezier(.3,0,.1,1) both,dig-beat 3s 2s ease-in-out infinite}
.dig-arm{transform-origin:262px 200px;animation:dig-arm 1.8s ease-in-out infinite}
.dig-back{transform-origin:256px 236px;animation:dig-back 1.8s ease-in-out infinite}
.dig-x{animation:dig-x 1.8s linear infinite both}.dig-y{animation:dig-y 1.8s infinite both}
.dig-b{animation-delay:.05s}.dig-c{animation-delay:.1s}
.dig-you{stroke-dasharray:7 8;animation:dig-march 1.2s linear infinite}
.dig-ask{animation:dig-hop 1.8s ease-in-out infinite}
@keyframes dig-way{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
@keyframes dig-pop{from{transform:scale(0)}to{transform:none}}
@keyframes dig-beat{50%{transform:scale(1.14)}}
@keyframes dig-arm{0%,100%{transform:rotate(12deg)}30%{transform:rotate(16deg)}52%{transform:rotate(-38deg)}70%{transform:rotate(-30deg)}}
@keyframes dig-back{0%,100%{transform:rotate(5deg)}30%{transform:rotate(8deg)}52%{transform:rotate(-7deg)}}
@keyframes dig-x{0%,44%{transform:none}100%{transform:translateX(-178px)}}
@keyframes dig-y{0%,44%{transform:translateY(30px);opacity:0;animation-timing-function:cubic-bezier(.1,.6,.4,1)}46%{opacity:1}70%{transform:translateY(-104px);animation-timing-function:cubic-bezier(.6,0,.9,.5)}96%{opacity:1}100%{transform:translateY(-62px);opacity:0}}
@keyframes dig-march{to{stroke-dashoffset:-15}}
@keyframes dig-hop{50%{transform:translateY(-6px)}}
@media(prefers-reduced-motion:reduce){[class^=dig-]{animation:none!important}}
""".replace("\n", "")


def scene(ink: str, red: str) -> str:
    """The trench, 564 wide and 300 high. It climbs out on the right and ends in the same red dot as the logo."""
    limb = f'fill="none" stroke="{ink}" stroke-linecap="round" stroke-linejoin="round"'
    dirt = "".join(f'<g class="dig-x{late}"><circle class="dig-y{late}" cx="{x}" cy="{y}" r="{r}" fill="{ink}"/></g>' for x, y, r, late in ((322, 184, 5, ""), (334, 192, 3.5, " dig-b"), (313, 194, 4, " dig-c")))
    return (f'<path class="dig-way" pathLength="1" d="{TRENCH}" {limb} stroke-width="9"/><path d="M50 99Q84 62 118 99Z" fill="{ink}"/><circle class="dig-dot" cx="556" cy="52" r="20" fill="{red}"/>'
            f'<g transform="translate(-98 -78.9) scale(1.3)"><g {limb} stroke-width="7"><path d="M256 232 240 263M256 232 274 263"/><g class="dig-back"><path d="M256 232 260 196"/><circle cx="263" cy="170" r="15" fill="{ink}" stroke="none"/>'
            f'<g class="dig-arm"><path d="M262 200 288 216" stroke-width="7"/><path d="M270 196 316 236" stroke-width="5"/><path d="M311 231 328 230 334 246 322 250 312 246Z" fill="{ink}" stroke-width="3"/></g></g></g>{dirt}</g>'
            f'<g transform="translate(-110 -78.6) scale(1.3)"><g class="dig-you" {limb} stroke-width="3.5"><circle cx="384" cy="170" r="16"/><path d="M384 192V232L370 262M384 232 398 262M366 218 384 202 402 218"/></g>'
            f'<text class="dig-ask" x="384" y="142" font-size="24" text-anchor="middle" fill="{ink}">you?</text></g>')


def banner(high: int = 400) -> str:
    """For the README, where only a picture may move. 640 high it's the one to post somewhere (images/discord.png), so it also has the name and the link on it."""
    field, ink, red = "#10281b", "#b8f5d0", "#ff5a45"
    up = (high - 400) / 2
    more = f'<g transform="translate(62 64) scale(.6)">{logo(ink, red)}</g><text x="64" y="{high - 62}" font-size="24" fill="{ink}">{LINK.removeprefix("https://")}</text>' if high > 400 else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {high}" role="img" aria-label="{ALT}"><style>text{{font-family:"Space Grotesk",Inter,"Segoe UI",Helvetica,Arial,sans-serif;font-weight:700}}{MOVES}</style>'
            f'<rect width="1200" height="{high}" fill="{field}"/>{more}<g transform="translate(0 {up:g})"><text x="64" y="128" font-size="66" letter-spacing="-1.5" fill="{ink}">Come dig</text><text x="64" y="196" font-size="66" letter-spacing="-1.5" fill="{ink}">with me</text>'
            f'<text x="66" y="244" font-size="22" fill="{ink}">Updates, your bots, and a crew that builds it</text>'
            f'<rect x="64" y="280" width="330" height="64" fill="{ink}"/><svg x="86" y="296" width="32" height="32" viewBox="0 0 24 24"><path d="{DISCORD}" fill="{field}"/></svg><text x="134" y="321" font-size="25" fill="{field}">Join the Discord</text>'
            f'<g transform="translate(566 38) scale(1.06)">{scene(ink, red)}</g></g></svg>\n')


def main() -> None:
    OUT.write_text(banner(), encoding="utf-8", newline="\n")
    print(f"{OUT.name}, {OUT.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
