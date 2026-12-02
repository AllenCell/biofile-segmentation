"""Render two single-page PDFs with pypdfium2 and report where their pixels differ.

usage (from a bfs-paper-figures checkout, whose uv env has pypdfium2):
    uv run --frozen python -I render_diff.py A.pdf B.pdf [dpi]
"""

import sys

import numpy as np
import pypdfium2 as pdfium


def render(path, dpi):
    page = pdfium.PdfDocument(path)[0]
    return np.asarray(page.render(scale=dpi / 72).to_pil().convert("L"), dtype=np.int16)


a_path, b_path = sys.argv[1:3]
dpi = float(sys.argv[3]) if len(sys.argv) > 3 else 150
a, b = render(a_path, dpi), render(b_path, dpi)
print("rendered", a.shape, b.shape, "at", dpi, "dpi")
if a.shape != b.shape:
    sys.exit("page sizes differ")
d = a != b
mm = 25.4 / dpi
print("differing pixels", int(d.sum()), "of", d.size)
if d.any():
    rows = np.nonzero(d.any(1))[0]
    for band in np.split(rows, np.nonzero(np.diff(rows) > 3)[0] + 1):
        sub = d[band[0] : band[-1] + 1]
        cols = np.nonzero(sub.any(0))[0]
        print(
            f"  band y {band[0] * mm:.1f}-{band[-1] * mm:.1f} mm, x {cols.min() * mm:.1f}-{cols.max() * mm:.1f} mm,"
            f" {int(sub.sum())} px"
        )
