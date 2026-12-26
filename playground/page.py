"""Builds playground/index.html, the playground without Python.  python -m playground.page"""

from __future__ import annotations

import base64
import zlib
from pathlib import Path

import numpy as np

from playground.engine import COINS, HERE


def packed() -> bytes:
    """The recorded coins like unpack() in engine.js reads them, oldest first."""
    with np.load(COINS) as z:
        d = {k: z[k] for k in z.files}
    with np.load(HERE / "radar.npz") as z:
        stops, chances = np.cumsum(z["trades"]), z["chance"]
        said = {int(c): chances[stop - n:stop] for c, stop, n in zip(z["coin"], stops, z["trades"], strict=True)}
    stops, born = np.cumsum(d["trades"]), np.flatnonzero(d["from_birth"])
    born = sorted(born.tolist(), key=lambda i: d["start"][i])
    parts = [slice(int(stops[i] - d["trades"][i]), int(stops[i])) for i in born]
    chance = [np.r_[said.get(i, np.zeros(1, np.uint16)), np.full(max(0, int(d["trades"][i]) - len(said.get(i, [0]))), said.get(i, [0])[-1], np.uint16)][:int(d["trades"][i])] for i in born]
    all_of = lambda name, kind: np.concatenate([d[name][p] for p in parts]).astype(kind)  # noqa: E731
    arrays = [np.array([len(born), sum(int(d["trades"][i]) for i in born)], np.uint32), np.array(born, np.int32), d["trades"][born].astype(np.int32), np.where(d["crash"][born], d["before"][born], -1).astype(np.int32),
              d["start"][born].astype(np.uint32), all_of("sol", np.float32), all_of("wallet", np.uint16), all_of("gap", np.uint16), all_of("progress", np.uint16), np.concatenate(chance).astype(np.uint16)]
    return b"".join(a.astype(a.dtype.newbyteorder("<")).tobytes() for a in arrays)


def build() -> str:
    page = (HERE / "page.html").read_text(encoding="utf-8")
    squeeze = zlib.compressobj(9, zlib.DEFLATED, -15)
    data = base64.b64encode(squeeze.compress(packed()) + squeeze.flush()).decode()
    for mark, text in (("/*ENGINE*/", (HERE / "engine.js").read_text(encoding="utf-8")), ("/*RULES*/", (HERE / "rules.js").read_text(encoding="utf-8")), ("/*DATA*/", data)):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, text)
    return page


def main() -> None:
    page = build()
    Path(HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"playground/index.html, {len(page) / 1000:.0f} KB")


if __name__ == "__main__":
    main()
