"""Render two PDFs page by page and report where the pixels differ.

usage: python page_diff.py <a.pdf> <b.pdf> [dpi]
Prints, per page, the page size, the number of differing pixels and the
bounding boxes (in mm from the top-left corner) of the connected regions that
differ, largest first. Used to say what changed between two published versions.
"""

import sys

import numpy as np
import pypdfium2 as pdfium
from scipy import ndimage


def pages(path, dpi):
    doc = pdfium.PdfDocument(path)
    for page in doc:
        yield np.asarray(page.render(scale=dpi / 72).to_pil().convert("L"), dtype=np.int16)


def main(a, b, dpi=150):
    mm = 25.4 / dpi
    for i, (pa, pb) in enumerate(zip(pages(a, dpi), pages(b, dpi), strict=True), start=1):
        if pa.shape != pb.shape:
            print(f"page {i}: sizes differ {pa.shape} vs {pb.shape}")
            continue
        diff = np.abs(pa - pb) > 0
        print(f"page {i}: {pa.shape[1] * mm:.1f} x {pa.shape[0] * mm:.1f} mm, {int(diff.sum())} px differ")
        if not diff.any():
            continue
        lab, n = ndimage.label(ndimage.binary_dilation(diff, iterations=int(2 / mm)))
        boxes = ndimage.find_objects(lab)
        boxes.sort(key=lambda s: -(s[0].stop - s[0].start) * (s[1].stop - s[1].start))
        for s in boxes[:12]:
            print(
                f"   region x {s[1].start * mm:.0f}-{s[1].stop * mm:.0f} mm, "
                f"y {s[0].start * mm:.0f}-{s[0].stop * mm:.0f} mm"
            )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:]))
