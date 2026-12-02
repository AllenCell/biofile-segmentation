"""Embedded fonts and metadata of the published PDFs, plus the SVG id salt the style leaves.

usage: FIGREPO=<checkout> PUBLISHED=<figures dir> $FIGREPO/.venv/bin/python -I pdf_fonts.py
"""

import os
from pathlib import Path

import matplotlib as mpl
import pypdf

from bfs_figures.settings.style import use_crm_style

PUB = Path(os.environ["PUBLISHED"])


def fonts(resources, found):
    if not resources:
        return
    for ref in resources.get("/Font", {}).values():
        found.add(str(ref.get_object().get("/BaseFont")))
    for ref in resources.get("/XObject", {}).values():
        obj = ref.get_object()
        if "/Resources" in obj:
            fonts(obj["/Resources"], found)


for name in ["supp_figure_5.pdf", "membrane_perimeter_review.pdf"]:
    reader = pypdf.PdfReader(PUB / name)
    found = set()
    for page in reader.pages:
        fonts(page.get("/Resources"), found)
    families = sorted({f.split("+", 1)[-1] for f in found})
    print(name, len(reader.pages), "pages; font families", families, "; metadata", dict(reader.metadata or {}))
use_crm_style(strict=True)
print("svg.hashsalt", mpl.rcParams["svg.hashsalt"], "pdf.fonttype", mpl.rcParams["pdf.fonttype"])
