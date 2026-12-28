"""Puts my name through every page of the papers. python -m paper.build uses it (needs pypdfium2, see requirements-dev.txt).

The watermark isn't a layer on top. Every page becomes one picture, and the watermark gets melted into it, so text and watermark are the same pixels. Whoever
wants it gone has to paint every letter under it again. The words stay searchable as invisible text, my name is in there as well, so it comes along when somebody
copies a page. And it's in the data about the file: the normal fields and the XMP block that search engines and publishers read.
"""

from __future__ import annotations

import datetime
import zlib
from html import escape
from pathlib import Path

import numpy as np

OWNER, HOME = "Sonny Rosas Bjugstad", "github.com/MexicanHotChocolate/trench-bot"
RIGHTS = f"© 2026 {OWNER}. {HOME}. Please link to it and cite it, but don't publish copies of it or changed versions without asking me."
DPI = 170



def sheet(width: float, height: float) -> str:
    """One page with nothing but the watermark, from edge to edge. The size is in points."""
    line = escape(f"© {OWNER} · {HOME} · ") * 14
    rows = "".join(f'<i style="top:{y}%">{line}</i>' for y in range(-70, 175, 6))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page{{size:{width}pt {height}pt;margin:0}}*{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
body{{margin:0;position:relative;width:{width}pt;height:{height - 1}pt;overflow:hidden;color:#e0230f;font-family:Arial,Helvetica,sans-serif}}
b{{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%) rotate(-52deg);white-space:nowrap;text-align:center;line-height:1.05;opacity:.2;font-size:{height / 7.2:.0f}pt;font-weight:900}}
small{{display:block;font-size:{height / 27:.0f}pt}}i{{position:absolute;left:-40%;width:180%;transform:rotate(-52deg);white-space:nowrap;font:700 7.5pt Arial,Helvetica,sans-serif;opacity:.3;letter-spacing:.04em}}
</style></head><body>{rows}<b>{OWNER.upper()}<small>{HOME}</small></b></body></html>"""


def _pixels(page: object) -> np.ndarray:
    return page.render(scale=DPI / 72, rev_byteorder=True).to_numpy()[:, :, :3].copy()  # type: ignore[attr-defined]


def _picture(page: object, stamp: np.ndarray) -> tuple[bytes, bytes, int, int]:
    """(pixels, colors, width, height) of a page with the watermark in it. At most 256 colors, which is enough for black text and a red stamp."""
    rgb = _pixels(page)
    h, w = min(rgb.shape[0], stamp.shape[0]), min(rgb.shape[1], stamp.shape[1])
    rgb[:h, :w] = rgb[:h, :w].astype(np.uint16) * stamp[:h, :w] // 255  # like ink on ink
    for bits in (4, 5, 6):  # steps between colors: 16, 32 or 64
        small = np.minimum(255, ((rgb.astype(np.uint16) + (1 << bits >> 1)) >> bits) << bits).astype(np.uint32)
        small[rgb >= 250] = 255  # paper stays white
        colors, pixels = np.unique((small[:, :, 0] << 16) | (small[:, :, 1] << 8) | small[:, :, 2], return_inverse=True)
        if len(colors) <= 256:
            break
    table = b"".join(int(c).to_bytes(3, "big") for c in colors)
    return pixels.reshape(rgb.shape[:2]).astype(np.uint8).tobytes(), table, rgb.shape[1], rgb.shape[0]


def _words(page: object) -> list[tuple[float, float, float, float, str]]:
    """Every word on it: where it starts, its baseline, width, font size, letters."""
    import pypdfium2.raw as raw

    text = page.get_textpage()  # type: ignore[attr-defined]
    found, word, size, box = [], "", 0.0, (0.0, 0.0, 0.0, 0.0)
    for k in range(text.count_chars()):
        letter = chr(raw.FPDFText_GetUnicode(text, k))
        here = text.get_charbox(k, loose=True) if letter.strip() else None
        if word and (here is None or abs(here[1] - box[1]) > 0.5 * size or here[0] < box[0] or here[0] - box[2] > 0.5 * size):
            found.append((box[0], box[1], box[2] - box[0], size, word))
            word = ""
        if here is None:
            continue
        if not word:
            size, box = max(1.0, raw.FPDFText_GetFontSize(text, k)), here
        word, box = word + letter, (box[0], box[1], max(box[2], here[2]), box[3])
    if word:
        found.append((box[0], box[1], box[2] - box[0], size, word))
    return found


def _string(words: str) -> bytes:
    plain = words.translate({0x2212: "-", 0x2009: " ", 0x202F: " ", 0xFB01: "fi", 0xFB02: "fl"}).encode("cp1252", "replace")
    return b"(" + plain.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def about(title: str, subject: str) -> tuple[bytes, bytes]:
    """(the normal fields, the XMP block)"""
    now = datetime.datetime.now(datetime.UTC)
    utf16 = lambda s: b"<" + ("\ufeff" + s).encode("utf-16-be").hex().encode() + b">"  # noqa: E731
    fields = {"Title": title, "Author": OWNER, "Subject": subject, "Keywords": f"{OWNER}, {HOME}, Trench Bot", "Creator": HOME, "Producer": f"{HOME} paper/stamp.py", "Copyright": RIGHTS, "Source": f"https://{HOME}", "Watermark": f"{OWNER}, {HOME}"}
    info = b"<< " + b" ".join(b"/" + k.encode() + b" " + utf16(v) for k, v in fields.items()) + b" /CreationDate (D:" + now.strftime("%Y%m%d%H%M%SZ").encode() + b") >>"
    xmp = (f'<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
           f'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/" xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" xmpRights:Marked="True" xmpRights:WebStatement="https://{HOME}" xmp:CreateDate="{now:%Y-%m-%dT%H:%M:%SZ}" '
           f'photoshop:Source="https://{HOME}"><dc:format>application/pdf</dc:format><dc:title><rdf:Alt><rdf:li xml:lang="x-default">{escape(title)}</rdf:li></rdf:Alt></dc:title><dc:creator><rdf:Seq><rdf:li>{OWNER}</rdf:li></rdf:Seq></dc:creator>'
           f'<dc:rights><rdf:Alt><rdf:li xml:lang="x-default">{escape(RIGHTS)}</rdf:li></rdf:Alt></dc:rights><xmpRights:Owner><rdf:Bag><rdf:li>{OWNER}</rdf:li></rdf:Bag></xmpRights:Owner><xmpRights:UsageTerms><rdf:Alt><rdf:li xml:lang="x-default">{escape(RIGHTS)}</rdf:li></rdf:Alt></xmpRights:UsageTerms>'
           '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="r"?>')
    return info, xmp.encode("utf-8")


def size(printed: Path) -> tuple[float, float]:
    import pypdfium2 as pdfium

    return pdfium.PdfDocument(printed)[0].get_size()


def burn(printed: Path, stamped: Path, out: Path, title: str, subject: str) -> int:
    """Turns a printed PDF into one where every page is a picture with the watermark (the one page of ``stamped``) in it. Returns the number of pages."""
    import pypdfium2 as pdfium

    source, stamp = pdfium.PdfDocument(printed), _pixels(pdfium.PdfDocument(stamped)[0])
    info, xmp = about(title, subject)
    objects: list[bytes] = [b"", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>", info, b"<< /Type /Metadata /Subtype /XML /Length " + str(len(xmp)).encode() + b" >>\nstream\n" + xmp + b"\nendstream"]
    pages = []

    def add(data: bytes) -> int:
        objects.append(data)
        return len(objects)

    def packed(data: bytes, head: bytes = b"") -> bytes:
        small = zlib.compress(data, 9)
        return b"<< " + head + b"/Filter /FlateDecode /Length " + str(len(small)).encode() + b" >>\nstream\n" + small + b"\nendstream"

    for page in source:
        width, height = page.get_size()
        pixels, colors, w, h = _picture(page, stamp)
        picture = add(packed(pixels, b"/Type /XObject /Subtype /Image /Width %d /Height %d /BitsPerComponent 8 /ColorSpace [/Indexed /DeviceRGB %d <" % (w, h, len(colors) // 3 - 1) + colors.hex().encode() + b">] /Metadata 5 0 R "))
        write = [b"q %.2f 0 0 %.2f 0 0 cm /P Do Q BT 3 Tr" % (width, height)]
        for left, bottom, wide, size, words in [(40.0, height - 14, width - 80, 6.0, RIGHTS), *_words(page), (40.0, 8.0, width - 80, 6.0, RIGHTS)]:
            stretch = 100 * wide / (0.6 * size * len(words))  # in Courier every letter is 0.6 wide, so each word sits exactly on its picture
            write.append(b"/F %.2f Tf %.1f Tz 1 0 0 1 %.2f %.2f Tm %s Tj" % (size, stretch, left, bottom + 0.22 * size, _string(words)))
        body = add(packed(b"\n".join([*write, b"ET"])))
        pages.append(add(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Resources << /XObject << /P %d 0 R >> /Font << /F 3 0 R >> >> /Contents %d 0 R /Metadata 5 0 R >>" % (width, height, picture, body)))
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R /Metadata 5 0 R /Lang (en) /ViewerPreferences << /DisplayDocTitle true >> >>"
    objects[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(pages), b" ".join(b"%d 0 R" % p for p in pages))
    data, starts = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n"), []
    for n, thing in enumerate(objects, 1):
        starts.append(len(data))
        data += b"%d 0 obj\n" % n + thing + b"\nendobj\n"
    table = len(data)
    data += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % s for s in starts) + b"trailer\n<< /Size %d /Root 1 0 R /Info 4 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table)
    out.write_bytes(bytes(data))
    return len(pages)
