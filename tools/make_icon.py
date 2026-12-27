"""Draws the logo everywhere at once: the app icon, the logo in the README and the picture of the road.  python tools/make_icon.py

The line is the road, and the red dot at its end is the final bot, the one that passes the exam. In the name the same dot is the O of BOT.
Everything is drawn right here from a few lines and circles, with plain Python and without any font or image library. The app (ui/desktop/index.html,
`.brand .mark`) and the browser pages have the same mark, and a test checks that.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "trench.ico"
SIZES = (16, 24, 32, 48, 64, 128, 256)
TILE = (0x15, 0x18, 0x1B)
INK = (0xE8, 0xEA, 0xED)
RED = (0xFF, 0x5A, 0x45)
MARK = [(2.0, 15.5), (7.0, 9.0), (10.5, 12.5), (15.0, 7.2)]
DOT = (17.0, 4.8, 2.4)  # where, and how big
PATH = "M2 15.5 7 9l3.5 3.5L15 7.2"
LETTERS = {  # one line each, 14 high: how wide it is, and the way of the pen
    "T": (11, "M0 0H11M5.5 0V14"), "R": (10, "M0 14V0H5.6a4 4 0 0 1 0 8H0M5.4 8 10 14"), "E": (8.6, "M8.6 0H0V14H8.6M0 7H7.4"), "N": (10.4, "M0 14V0L10.4 14V0"), "C": (12.2, "M12.2 2.6A7 7 0 1 0 12.2 11.4"),
    "H": (10, "M0 0V14M10 0V14M0 7H10"), "B": (9.6, "M0 7H5.6a3.5 3.5 0 0 0 0-7H0V14H6a3.5 3.5 0 0 0 0-7"), "O": (14, "")}


def _seg_dist(px: float, py: float, a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _render(size: int) -> bytes:
    ss = 4 if size <= 64 else 3
    radius = size * 0.22
    pad = size * 0.17  # mark area inset inside the tile
    scale = (size - 2 * pad) / 20.0
    pts = [(pad + x * scale, pad + y * scale + size * 0.01) for x, y in MARK]
    half_stroke = max(1.1, 2.0 * scale * 0.55)
    dot = (pad + DOT[0] * scale, pad + DOT[1] * scale + size * 0.01, max(1.7, DOT[2] * scale))
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # PNG filter type: none
        for x in range(size):
            tile_hits = ink_hits = red_hits = 0
            for sy in range(ss):
                for sx in range(ss):
                    px = x + (sx + 0.5) / ss
                    py = y + (sy + 0.5) / ss
                    cx = min(max(px, radius), size - radius)
                    cy = min(max(py, radius), size - radius)
                    if math.hypot(px - cx, py - cy) <= radius:
                        tile_hits += 1
                        if math.hypot(px - dot[0], py - dot[1]) <= dot[2]:
                            red_hits += 1
                        elif min(_seg_dist(px, py, pts[i], pts[i + 1]) for i in range(len(pts) - 1)) <= half_stroke:
                            ink_hits += 1
            n = ss * ss
            alpha = tile_hits / n
            ink, red = (ink_hits / tile_hits, red_hits / tile_hits) if tile_hits else (0.0, 0.0)
            rgb = [round(TILE[i] + (INK[i] - TILE[i]) * ink + (RED[i] - TILE[i]) * red) for i in range(3)]
            rows += bytes((*rgb, round(alpha * 255)))
    return bytes(rows)


def _png(size: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(_render(size), 9)) + chunk(b"IEND", b"")


def mark(ink: str, red: str = "#ff5a45") -> str:
    """The logo without a name, in a box of 20."""
    return f'<path d="{PATH}" fill="none" stroke="{ink}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="{DOT[0]:g}" cy="{DOT[1]:g}" r="{DOT[2]:g}" fill="{red}"/>'


def logo(ink: str, red: str) -> str:
    """With its name, for the README."""
    parts, x = [], 34.0
    for word in ("TRENCH", "BOT"):
        for letter in word:
            wide, pen = LETTERS[letter]
            parts.append(f'<path transform="translate({x:g} 7)" d="{pen}"/>' if pen else f'<circle cx="{x + 7:g}" cy="14" r="7.6" fill="{red}" stroke="none"/>')
            x += wide + 5
        x += 6
    wide = x - 7
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide:g} 28" width="{wide * 3:g}" height="84" role="img" aria-label="Trench Bot"><g transform="translate(1 3.4) scale(1.08)">{mark(ink, red)}</g>'
            f'<g fill="none" stroke="{ink}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">{"".join(parts)}</g></svg>\n')


def road() -> str:
    """The way from a first try to the final bot, with its six gates. My own AI stands where its exam ended."""
    import sys

    sys.path.insert(0, str(ROOT))
    from road.exam import GATES, of_mine

    ink, red, field = "#0b0b0b", "#e0230f", "#b8f5d0"
    at = [(300 + 124 * k, 236 - 22 * k) for k in range(len(GATES))]
    end, passed = (1092, 78), of_mine().passed
    text = lambda x, y, words, size=17, anchor="middle", colour=ink: f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{colour}">{words}</text>'  # noqa: E731
    parts = [f'<rect width="1200" height="400" fill="{field}"/>', f'<path d="M90 258H200L{at[0][0]} {at[0][1]}" stroke="{ink}" stroke-width="9"/>', f'<path d="M{at[0][0]} {at[0][1]}L{end[0]} {end[1]}" stroke="{ink}" stroke-width="9" stroke-dasharray="1 17"/>',
             f'<circle cx="90" cy="258" r="13" fill="{ink}" stroke="none"/>', text(90, 312, "Train it", 24), text(90, 338, "a rule, an AI,"), text(90, 360, "or yourself")]
    for k, ((x, y), name) in enumerate(zip(at, GATES, strict=True)):
        parts.append(f'<path d="M{x} {y - 34}V{y + 34}" stroke="{ink}" stroke-width="7"/>' + text(x, y - 48, str(k + 1), 24))
        words, lines = name.split(), [""]
        for word in words:
            if len(lines[-1]) + len(word) > 13:
                lines.append("")
            lines[-1] = (lines[-1] + " " + word).strip()
        parts += [text(x, y + 62 + 20 * n, line, 16) for n, line in enumerate(lines)]
    x, y = at[passed - 1]
    parts += [f'<circle cx="{end[0]}" cy="{end[1]}" r="38" fill="{red}" stroke="none"/>', text(end[0], end[1] + 72, "The final bot", 24), text(end[0], end[1] + 98, "may trade real money"), text(end[0], end[1] + 120, "Nobody is here yet"),
              f'<circle cx="{x + 34}" cy="{y - 6}" r="11" fill="{field}" stroke="{ink}" stroke-width="5"/>', f'<path d="M{x + 34} {y - 24}V96" stroke="{ink}" stroke-width="2.5"/>', text(x + 34, 58, "My AI is here", 24), text(x + 34, 82, f"{passed} of {len(GATES)} gates")]
    label = f"The road: train a bot, then six gates, then real money. My AI has passed {passed} of {len(GATES)}, nobody is at the end yet"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 400" role="img" aria-label="{label}"><style>text{{font-family:"Space Grotesk",Inter,"Segoe UI",Helvetica,Arial,sans-serif;font-weight:700}}</style>'
            f'<g fill="none" stroke-linecap="round">{"".join(parts)}</g></svg>\n')


def main() -> None:
    (ROOT / "images" / "road.svg").write_text(road(), encoding="utf-8", newline="\n")
    for name, ink, red in (("light", "#0b0b0b", "#e0230f"), ("dark", "#f4f4f4", "#ff5a45")):
        (OUT.parent / f"logo-{name}.svg").write_text(logo(ink, red), encoding="utf-8", newline="\n")
    images = [_png(s) for s in SIZES]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = b""
    for size, data in zip(SIZES, images, strict=True):
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(header + entries + b"".join(images))
    (OUT.parent / "trench-256.png").write_bytes(images[-1])
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
