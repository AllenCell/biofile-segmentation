"""Rasterise every page of two PDFs with pdfium and compare the pixels.

usage: python raster_compare.py A.pdf B.pdf [dpi]
Prints page count, page size in mm, and per page the number of differing
pixels plus the bounding box (in mm from the top-left) of the differences.
Exit 0 only if every page is pixel-identical.
"""

import sys

import numpy as np
import pypdfium2 as pdfium

dpi = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
docs = [pdfium.PdfDocument(p) for p in sys.argv[1:3]]
print("pages", len(docs[0]), len(docs[1]))
ok = len(docs[0]) == len(docs[1])
for i in range(min(len(docs[0]), len(docs[1]))):
    pages = [d[i] for d in docs]
    sizes = [tuple(round(v / 72 * 25.4, 2) for v in p.get_size()) for p in pages]
    imgs = [np.asarray(p.render(scale=dpi / 72).to_pil().convert("RGB"), dtype=np.int16) for p in pages]
    if imgs[0].shape != imgs[1].shape:
        print(f"page {i + 1}: size {sizes} raster shapes differ {imgs[0].shape} {imgs[1].shape}")
        ok = False
        continue
    diff = np.abs(imgs[0] - imgs[1]).max(axis=2)
    n = int((diff > 0).sum())
    line = f"page {i + 1}: size_mm {sizes[0]} raster {imgs[0].shape[1]}x{imgs[0].shape[0]} differing_pixels {n}"
    if n:
        ys, xs = np.nonzero(diff)
        mm = 25.4 / dpi
        line += (
            f" bbox_mm x {xs.min() * mm:.1f}-{xs.max() * mm:.1f} y {ys.min() * mm:.1f}-{ys.max() * mm:.1f}"
            f" max_channel_delta {int(diff.max())}"
        )
        ok = False
    print(line)
print("PIXEL-IDENTICAL" if ok else "DIFFER")
sys.exit(0 if ok else 1)
