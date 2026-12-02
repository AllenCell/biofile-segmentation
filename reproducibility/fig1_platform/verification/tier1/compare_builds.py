"""Compare a fresh bfs-figures build of Figure 1 / the graphical abstract with the published files.

Usage (from the figures-repo root, inside its uv environment):
    uv run --frozen --extra images python <this file> --build results/<date> \
        --published <published figures/ dir> --names figure_1 graphical_abstract

For every output it reports: raw sha256 equality; for PDFs, equality after masking the
/CreationDate value; page-by-page pixel equality when rendered with pypdfium2; and equality of
the PNG preview that `publish-figures` would render from the rebuilt PDF. SVGs are compared after
removing the <dc:date> line and renumbering matplotlib's random clip-path/marker/image ids
(`p`, `m`, `image` + 10 hex digits) in order of first appearance. TIFFs are compared as bytes and as decoded pixels.
Exit status is non-zero if any drawn content (pixels / normalised text) differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mask_pdf_date(data: bytes) -> bytes:
    return re.sub(rb"/CreationDate \(D:[^)]*\)", b"/CreationDate (MASKED)", data)


def pdf_pixels(path: Path, scale: float) -> list[np.ndarray]:
    with pdfium.PdfDocument(path) as doc:
        return [np.asarray(doc[i].render(scale=scale).to_pil().convert("RGB")) for i in range(len(doc))]


def normalise_svg(text: str) -> str:
    text = re.sub(r"<dc:date>[^<]*</dc:date>", "<dc:date/>", text)
    ids: dict[str, str] = {}

    def repl(m: re.Match) -> str:
        return ids.setdefault(m.group(0), f"pID{len(ids):05d}")

    return re.sub(r"\b(?:p|m|image)[0-9a-f]{10}\b", repl, text)


def render_preview(pdf: Path) -> Image.Image:
    # Same algorithm as bfs_figures.workflows.production.publish_figures._render_preview.
    from bfs_figures.workflows.production import publish_figures as pf

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "preview.png"
        pf._render_preview(pdf, out)
        with Image.open(out) as im:
            return im.convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--published", type=Path, required=True)
    ap.add_argument("--names", nargs="+", default=["figure_1", "graphical_abstract"])
    args = ap.parse_args()
    report: dict = {}
    content_ok = True
    for name in args.names:
        rec: dict = {}
        built_dir = args.build / name
        for suffix in (".pdf", ".ai", ".svg", ".tif"):
            built, pub = built_dir / f"{name}{suffix}", args.published / f"{name}{suffix}"
            if not built.exists() or not pub.exists():
                continue
            r = dict(published_sha256=sha(pub), rebuilt_sha256=sha(built))
            r["byte_identical"] = r["published_sha256"] == r["rebuilt_sha256"]
            if suffix in (".pdf", ".ai"):
                a, b = pub.read_bytes(), built.read_bytes()
                r["bytes_differing"] = sum(x != y for x, y in zip(a, b, strict=False)) + abs(len(a) - len(b))
                r["identical_after_masking_CreationDate"] = mask_pdf_date(a) == mask_pdf_date(b)
                for scale in (2, 4):
                    pa, pb = pdf_pixels(pub, scale), pdf_pixels(built, scale)
                    same = len(pa) == len(pb) and all(np.array_equal(x, y) for x, y in zip(pa, pb, strict=True))
                    r[f"pages_pixel_identical_scale{scale}"] = same
                    r[f"pixels_compared_scale{scale}"] = int(sum(p.shape[0] * p.shape[1] for p in pa))
                    content_ok &= same
            elif suffix == ".svg":
                same = normalise_svg(pub.read_text(encoding="utf-8")) == normalise_svg(
                    built.read_text(encoding="utf-8")
                )
                r["identical_after_date_and_clip_id_normalisation"] = same
                content_ok &= same
            elif suffix == ".tif":
                with Image.open(pub) as ia, Image.open(built) as ib:
                    same = ia.size == ib.size and np.array_equal(np.asarray(ia), np.asarray(ib))
                    r["size_px"] = list(ia.size)
                    r["mode"] = ia.mode
                    r["dpi"] = [float(v) for v in ia.info.get("dpi", (0, 0))]
                r["pixels_identical"] = same
                content_ok &= same
            rec[suffix] = r
        pdf = built_dir / f"{name}.pdf"
        preview_pub = args.published / "preview" / f"{name}.png"
        if pdf.exists() and preview_pub.exists():
            rebuilt = render_preview(pdf)
            with Image.open(preview_pub) as ip:
                pub_px = np.asarray(ip.convert("RGB"))
            same = rebuilt.size == (pub_px.shape[1], pub_px.shape[0]) and np.array_equal(np.asarray(rebuilt), pub_px)
            rec["preview_png"] = dict(
                published_sha256=sha(preview_pub),
                rendered_from_rebuilt_pdf_pixel_identical=same,
                size_px=[pub_px.shape[1], pub_px.shape[0]],
            )
            content_ok &= same
        prov = built_dir / "provenance.json"
        if prov.exists():
            rec["rebuilt_provenance_outputs"] = json.loads(prov.read_text())["outputs"]
        report[name] = rec
    print(json.dumps(report, indent=2))
    print("CONTENT IDENTICAL" if content_ok else "CONTENT DIFFERS")
    return 0 if content_ok else 1


if __name__ == "__main__":
    sys.exit(main())
