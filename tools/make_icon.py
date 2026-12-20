"""Generate assets/trench.ico, the app icon: the sidebar's rising-line mark on a graphite tile.

Provenance: authored geometry, rasterized here with plain Python (no image library, no external art).
The mark is the same path as the in-app logo (ui/desktop/index.html, `.brand .mark`):
M2 15.5 7 9l3.5 3.5L18 4 in a 20-unit box, 2-unit round stroke.

    python tools/make_icon.py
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
MARK = [(2.0, 15.5), (7.0, 9.0), (10.5, 12.5), (18.0, 4.0)]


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
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # PNG filter type: none
        for x in range(size):
            tile_hits = ink_hits = 0
            for sy in range(ss):
                for sx in range(ss):
                    px = x + (sx + 0.5) / ss
                    py = y + (sy + 0.5) / ss
                    cx = min(max(px, radius), size - radius)
                    cy = min(max(py, radius), size - radius)
                    if math.hypot(px - cx, py - cy) <= radius:
                        tile_hits += 1
                        if min(_seg_dist(px, py, pts[i], pts[i + 1]) for i in range(len(pts) - 1)) <= half_stroke:
                            ink_hits += 1
            n = ss * ss
            alpha = tile_hits / n
            ink = ink_hits / tile_hits if tile_hits else 0.0
            rgb = [round(TILE[i] + (INK[i] - TILE[i]) * ink) for i in range(3)]
            rows += bytes((*rgb, round(alpha * 255)))
    return bytes(rows)


def _png(size: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(_render(size), 9)) + chunk(b"IEND", b"")


def main() -> None:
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
