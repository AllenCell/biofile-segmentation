"""Per data version: does any p-value label in panel E overlap a significance bracket?

`bfs-figures check-figure-layout` compares text with text, so it does not see a label running into a line.
This reads each version's panel_e.pdf, takes every "p=" text run and every bracket-sized painted path
(under 4 pt tall and 40 pt wide), and counts the label/path pairs whose boxes intersect.
Run with the figures repo's environment, from its root:
    uv run --frozen python <this file> results/<date>/figure_7
"""

import sys
from pathlib import Path

import pypdfium2 as pdfium
from bfs_figures.workflows.testing.check_figure_layout import _text_runs, painted_paths
from pypdf import PdfReader

versions = sorted(d for d in Path(sys.argv[1]).iterdir() if d.is_dir())
if not versions:
    sys.exit(f"no data-version folders in {sys.argv[1]}")
total = 0
for version in versions:
    pdf = version / "panels" / "panel_e.pdf"
    if not pdf.is_file():
        sys.exit(f"{version.name}: no panels/panel_e.pdf, so the build is incomplete")
    labels = [r for r in _text_runs(pdfium.PdfDocument(pdf)[0]) if "p=" in r[4]]
    if not labels:
        sys.exit(f"{version.name}: no p-value labels found in {pdf}")
    reader = PdfReader(pdf)
    brackets = [p for p in painted_paths(reader.pages[0], reader) if p[3] - p[1] < 4 and p[2] - p[0] < 40]
    hits = sum(
        min(right, x1) > max(left, x0) and min(top, y1) > max(bottom, y0)
        for left, bottom, right, top, _ in labels
        for x0, y0, x1, y1, _ in brackets
    )
    total += hits
    print(f"{pdf.parts[-3]:28s} {len(labels)} labels, {len(brackets)} bracket-sized paths, {hits} overlaps")
print(f"total overlaps: {total}")
sys.exit(1 if total else 0)
