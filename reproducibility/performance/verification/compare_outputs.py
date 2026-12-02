"""Compare a rebuilt figure/table set with the published files.

Usage: python compare_outputs.py <published_dir> <rebuilt_dir> <name> [<name> ...]

For every name it prints the sha256 of both files. When the bytes differ:
- .svg: matplotlib gives every marker and clip path a random 10-hex id
  ("m" or "p" + 10 hex digits) unless rcParams["svg.hashsalt"] is fixed.
  The ids are renamed to sequential tokens in order of first appearance and
  the files are compared again. A <dc:date> metadata element (save time,
  written on the page-2/3 SVGs of Figure S8) is blanked as well.
- .pdf: every page is rendered at 144 dpi with pypdfium2 and compared pixel
  for pixel.
- .xlsx: every sheet is read with pandas and compared cell for cell (openpyxl
  writes the save time into docProps/core.xml).
Exit status is 0 only if every file is byte-identical or equal after the
normalisation named in its line.
"""

import hashlib
import re
import sys
from pathlib import Path

ID = re.compile(r"\b([mp])([0-9a-f]{10})\b")
DATE = re.compile(r"<dc:date>[^<]*</dc:date>")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise_svg(text: str) -> str:
    names: dict[str, str] = {}

    def rename(match: re.Match) -> str:
        key = match.group(0)
        if key not in names:
            names[key] = f"{match.group(1)}ID{len(names):05d}"
        return names[key]

    return ID.sub(rename, DATE.sub("<dc:date/>", text))


def pdf_pixels_equal(a: Path, b: Path) -> str:
    import numpy as np
    import pypdfium2 as pdfium

    da, db = pdfium.PdfDocument(a), pdfium.PdfDocument(b)
    if len(da) != len(db):
        return f"page count {len(da)} != {len(db)}"
    for i in range(len(da)):
        pa = np.asarray(da[i].render(scale=2).to_pil())
        pb = np.asarray(db[i].render(scale=2).to_pil())
        if pa.shape != pb.shape or not np.array_equal(pa, pb):
            return f"page {i + 1} pixels differ"
    return f"pixel-identical at 144 dpi ({len(da)} pages)"


def xlsx_equal(a: Path, b: Path) -> str:
    import pandas as pd

    sa, sb = pd.read_excel(a, sheet_name=None), pd.read_excel(b, sheet_name=None)
    if list(sa) != list(sb):
        return f"sheets {list(sa)} != {list(sb)}"
    for name in sa:
        if not sa[name].equals(sb[name]):
            return f"sheet {name} differs"
    return "all sheets cell-identical (" + ", ".join(f"{k} {len(v)} rows" for k, v in sa.items()) + ")"


def main(published: str, rebuilt: str, *names: str) -> int:
    bad = 0
    for name in names:
        a, b = Path(published) / name, Path(rebuilt) / name
        ha, hb = sha(a), sha(b)
        if ha == hb:
            print(f"{name}: IDENTICAL sha256 {ha}")
            continue
        if name.endswith(".svg"):
            na, nb = normalise_svg(a.read_text()), normalise_svg(b.read_text())
            same = na == nb
            print(
                f"{name}: bytes differ (published {ha[:16]}, rebuilt {hb[:16]}); "
                f"after renaming random m/p ids and blanking dc:date: {'IDENTICAL' if same else 'DIFFER'}"
            )
        elif name.endswith(".pdf"):
            verdict = pdf_pixels_equal(a, b)
            same = verdict.startswith("pixel-identical")
            print(f"{name}: bytes differ (published {ha[:16]}, rebuilt {hb[:16]}); {verdict}")
        elif name.endswith(".xlsx"):
            verdict = xlsx_equal(a, b)
            same = verdict.startswith("all sheets")
            print(f"{name}: bytes differ (published {ha[:16]}, rebuilt {hb[:16]}); {verdict}")
        else:
            same = False
            print(f"{name}: DIFFER (published {ha[:16]}, rebuilt {hb[:16]})")
        bad += not same
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
