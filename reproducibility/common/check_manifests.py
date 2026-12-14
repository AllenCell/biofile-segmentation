"""Check that raw_data_manifest.csv agrees with public_data_manifest.csv (stdlib only).

usage: python3 -I reproducibility/common/check_manifests.py [--vast]

public_data_manifest.csv is the authoritative list of raw sources (one row per object, keyed by `source_id`).
raw_data_manifest.csv says how each display item uses them (one row per display item, raw source and route).
This check fails (exit 1) on any disagreement:

- public_data_manifest.csv is not the published copy (its sha256, or with --vast its bytes, differ from
  $BFS_REPRO_VAST_MOUNT/BFS_paper_2026/00_index/<PUBLISHED> and that folder's
  public_data_manifest.SHA256SUMS);
- a raw row names no source_id, or one the public manifest does not have;
- a raw row's public_url, size_bytes, public_url_check or sha256 differs from its source's;
- a raw row's `figure` is not a display item (or a named companion page) of the manuscript;
- a raw row's role disagrees with the source's role tokens;
- a raw row uses a source for a display item the source's used_by_figures does not name, or the two disagree on
  the qualifier: Figure 7 `in_figure=no` is `(plate container only)`, panels starting `earlier versions only`
  is `(earlier versions only)`;
- a raw source the public manifest names for a display item (except `(indirect)` use, which is model training)
  has no raw row for that item. The lattice tile and concatenated CZIs are the parents of the stitched OME-TIFF
  folder and are covered by its rows;
- a datasets_csv_id is not a row of datasets.csv.

KNOWN_GAPS lists the disagreements that are errors in the published public manifest itself, which cannot be
edited in place; each is printed and not counted.
"""

import csv
import hashlib
import os
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
PUBLIC = R / "public_data_manifest.csv"
RAW = R / "raw_data_manifest.csv"
DATASETS = R / "datasets.csv"
PUBLISHED = "public_data_manifest_20261211.csv"  # the archive's 00_index copy this file is a byte copy of
PUBLIC_SHA256 = (
    "56760d52412e38488d6b27bf451ebfc4770f3c7fe82818464f4df061022669d7"  # 00_index/public_data_manifest.SHA256SUMS
)

ITEMS = (
    [f"Figure {i}" for i in range(1, 8)]
    + [f"Figure S{i}" for i in range(1, 15)]
    + [f"Table S{i}" for i in range(1, 6)]
    + ["Graphical abstract", "Video S1"]
)
COMPANIONS = {  # built by the figures repository with their display item; not display items themselves
    "Figure 3E/F companion (figure_3_montage)": "Figure 3",
    "Figure 4G/H companion (figure_4_montage)": "Figure 4",
    "Membrane perimeter review": "Figure S5",
}
RAW_ROLES = {
    "raw_acquisition": "raw_acquisition",
    "black_reference": "black_reference",
    "public_benchmark": "external_public_dataset",
}
STITCHED = "lls_3500008842_stitched_tp100_299"
KNOWN_GAPS = {
    ("nikon_3500008161_20251118_hi", "Table S4"): "Table S4 carries the S9 segmentation scaling rows (s3 = F3-H-S00), "
    "but the 2026-11-17 public manifest lists this file for Figure S9 and not for Table S4",
}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def uses(text):
    """used_by_figures -> {item: qualifier}"""
    out = {}
    for part in (p.strip() for p in text.split(";")):
        if part:
            m = re.fullmatch(r"(.*?)(?: \((.*)\))?", part)
            out[m.group(1)] = m.group(2) or ""
    return out


def main():
    errors, known = [], []

    data = PUBLIC.read_bytes()
    if hashlib.sha256(data).hexdigest() != PUBLIC_SHA256:
        errors.append(f"{PUBLIC.name}: sha256 is not the published {PUBLIC_SHA256}")
    if "--vast" in sys.argv:
        idx = Path(os.environ.get("BFS_REPRO_VAST_MOUNT", "/allen/aics/bfs")) / "BFS_paper_2026" / "00_index"
        sums = (idx / "public_data_manifest.SHA256SUMS").read_text(encoding="utf-8")
        if f"{PUBLIC_SHA256}  00_index/{PUBLISHED}" not in sums.splitlines():
            errors.append(f"{idx}/public_data_manifest.SHA256SUMS does not list {PUBLIC_SHA256}  00_index/{PUBLISHED}")
        if (idx / PUBLISHED).read_bytes() != data:
            errors.append(f"{PUBLIC.name} differs from {idx}/{PUBLISHED}")

    pub = {p["source_id"]: p for p in read(PUBLIC)}
    raw = read(RAW)
    dataset_ids = {d["dataset_id"] for d in read(DATASETS)}
    covered = set()
    for n, r in enumerate(raw, start=2):
        where = f"{RAW.name}:{n} ({r['figure']} | {r['raw_file_name'][:50]})"
        sid = r.get("source_id", "")
        p = pub.get(sid)
        if p is None:
            errors.append(f"{where}: source_id {sid!r} is not in {PUBLIC.name}")
            continue
        for col in ("public_url", "size_bytes", "public_url_check"):
            if r[col] != p[col]:
                errors.append(f"{where}: {col} {r[col]!r} != {sid} {p[col]!r}")
        if re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) and re.fullmatch(r"[0-9a-f]{64}", p["recorded_sha256"]):
            if r["sha256"] != p["recorded_sha256"]:
                errors.append(f"{where}: sha256 differs from {sid}'s recorded_sha256")
        item = COMPANIONS.get(r["figure"], r["figure"])
        if item not in ITEMS:
            errors.append(f"{where}: {r['figure']!r} is not a display item of the manuscript")
            continue
        token = RAW_ROLES.get(r["role"])
        if token is None or token not in p["role"]:
            errors.append(f"{where}: role {r['role']!r} disagrees with {sid}'s role {p['role']!r}")
        used = uses(p["used_by_figures"])
        if item not in used:
            if (sid, item) in KNOWN_GAPS:
                known.append(f"{where}: {KNOWN_GAPS[(sid, item)]}")
            else:
                errors.append(f"{where}: {sid}'s used_by_figures does not name {item}")
            continue
        qual = used[item]
        if qual == "indirect":
            errors.append(f"{where}: {sid} serves {item} only indirectly (model training), so it has no raw row")
        if (r["in_figure"] == "no") != (qual == "plate container only"):
            errors.append(f"{where}: in_figure={r['in_figure']!r} but {sid} is {qual or 'direct'} for {item}")
        if r["panels"].startswith("earlier versions only") != (qual == "earlier versions only"):
            errors.append(f"{where}: panels {r['panels'][:30]!r} but {sid} is {qual or 'direct'} for {item}")
        for did in filter(None, (d.strip() for d in r["datasets_csv_id"].split(";"))):
            if did not in dataset_ids:
                errors.append(f"{where}: datasets_csv_id {did!r} is not in {DATASETS.name}")
        covered.add((sid, item))

    for sid, p in pub.items():
        # the figure assets (role figure_asset, from datasets.csv) are processed data, not raw sources
        if p["role"].startswith("figure_asset") or not any(t in (p["role"] or "") for t in RAW_ROLES.values()):
            continue
        for item, qual in uses(p["used_by_figures"] or "").items():
            if qual == "indirect" or (sid, item) in covered:
                continue
            if sid.startswith("lls_3500008842_") and (STITCHED, item) in covered:
                continue
            errors.append(f"{PUBLIC.name}: {sid} is a raw source of {item} with no row in {RAW.name}")

    for k in known:
        print(f"known gap (published manifest): {k}")
    for e in errors:
        print(f"FAIL {e}")
    print(
        f"{len(raw)} raw rows, {len(pub)} public sources, {len(covered)} (source, item) pairs: "
        f"{len(errors)} disagreements, {len(known)} known gaps"
    )
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
