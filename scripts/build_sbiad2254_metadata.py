"""Turn S-BIAD2254's per-file annotations into BFS plate tables.

Reads the study's ``spher_colo52-FileList.json`` (cached by ``scripts/fetch_sbiad2254.py``; no network)
and writes two tables:

* ``sbiad2254_wells.parquet`` - one row per plate + well: ``Metadata_Plate`` (barcode), ``Metadata_Well``
  (``B02``), ``Metadata_cmpdname``, ``Metadata_cmpd_conc_um``, ``Metadata_target``, ``Metadata_cell_line``,
  ``Metadata_solvent``, ``Metadata_is_control`` (solvent-only wells, the archive's ``target == control``)
  and the pathway / PubChem / InChIKey / Selleck id columns. Pass it as ``feat_plate_annotations``.
* ``sbiad2254_plate_sites.csv`` - one row per imaged site in the LoadData layout
  ``bfs2.io.cellpainting_plates.read_load_data_csv`` reads: ``Metadata_Source/Batch/Plate/Well/Site`` plus
  ``FileName_Orig<Ch>`` / ``PathName_Orig<Ch>`` per channel. The archive holds one site per well (a
  12..16-plane z-stack with every plane and channel in its own TIFF), so each ``FileName_Orig<Ch>`` lists
  the planes in z order joined by ``|``. Channels carry the Cell Painting names the loader orders by
  (``DNA, ER, RNA, AGP, Mito``); the archive's names map as HOECHST -> DNA, CONC -> ER, SYTO -> RNA,
  PHAandWGA -> AGP, MITO -> Mito.

Examples::

    python scripts/build_sbiad2254_metadata.py
    python scripts/build_sbiad2254_metadata.py --plates PB000137 --sites-out plate_PB000137.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

SOURCE = "sbiad2254"
IMAGE_PREFIX = "spher-colo52/"
SITE = "1"

# Archive channel name -> the Cell Painting name BFS orders channels by.
CHANNEL_NAMES: dict[str, str] = {
    "HOECHST": "DNA",
    "CONC": "ER",
    "SYTO": "RNA",
    "PHAandWGA": "AGP",
    "MITO": "Mito",
}
BFS_CHANNEL_ORDER: tuple[str, ...] = tuple(CHANNEL_NAMES.values())

# Archive annotation key -> wells-table column.
WELL_FIELDS: dict[str, str] = {
    "cmpdname": "Metadata_cmpdname",
    "cmpd_conc_um": "Metadata_cmpd_conc_um",
    "target": "Metadata_target",
    "cell_line": "Metadata_cell_line",
    "solvent": "Metadata_solvent",
    "pathway": "Metadata_pathway",
    "pubchemID": "Metadata_pubchemID",
    "inkey": "Metadata_inkey",
    "selleckchem_id": "Metadata_selleckchem_id",
}
CONTROL_TARGET = "control"

_IMAGE_RE = re.compile(r"^(?P<dir>PB\d+_[^/]+)/Well-(?P<well>[A-Z]+\d+)-z(?P<z>\d+)-(?P<channel>\w+)\.ome\.tiff$")

log = logging.getLogger("build_sbiad2254_metadata")


def clean_text(value: object) -> str:
    """An annotation value without the CSV-style quotes the archive leaves around names with commas."""
    return "" if value is None else str(value).strip().strip('"').strip()


def parse_image_entries(entries: Iterable[dict]) -> pd.DataFrame:
    """One row per plate image of a BioStudies file list: plate, layout folder, well, z, channel, size and annotations."""
    rows = []
    for e in entries:
        path = e.get("path", "")
        if e.get("type") != "file" or not path.startswith(IMAGE_PREFIX):
            continue
        m = _IMAGE_RE.match(path[len(IMAGE_PREFIX) :])
        if not m:
            raise ValueError(f"{path!r} does not look like <plate>/Well-<well>-z<z>-<channel>.ome.tiff.")
        attrs = {a["name"]: a.get("value") for a in e.get("attributes", [])}
        barcode = clean_text(attrs.get("barcode"))
        if not m.group("dir").startswith(barcode + "_"):
            raise ValueError(f"{path!r}: folder does not start with its barcode annotation {barcode!r}.")
        if (attrs.get("well_id"), attrs.get("z_plane"), attrs.get("channel")) != (
            m.group("well"),
            str(int(m.group("z"))),
            m.group("channel"),
        ):
            raise ValueError(f"{path!r}: filename disagrees with its well_id/z_plane/channel annotations {attrs}.")
        if m.group("channel") not in CHANNEL_NAMES:
            raise ValueError(f"{path!r}: unknown channel {m.group('channel')!r}; known {sorted(CHANNEL_NAMES)}.")
        row = {
            "path": path,
            "size": int(e["size"]),
            "plate": barcode,
            "layout": m.group("dir")[len(barcode) + 1 :].removeprefix("spher-colo52_"),
            "well": m.group("well"),
            "z": int(m.group("z")),
            "channel": m.group("channel"),
        }
        row.update({k: clean_text(attrs.get(k)) for k in WELL_FIELDS})
        rows.append(row)
    if not rows:
        raise ValueError(f"No plate images (paths under {IMAGE_PREFIX}) in the listing.")
    return pd.DataFrame(rows)


def build_wells(images: pd.DataFrame) -> pd.DataFrame:
    """One row per plate + well; raises when a well's files disagree on an annotation."""
    fields = list(WELL_FIELDS)
    per_well = images.groupby(["plate", "well"], sort=True)[fields].nunique()
    conflicts = per_well[(per_well > 1).any(axis=1)]
    if len(conflicts):
        raise ValueError(
            f"{len(conflicts)} wells have files with different annotations (e.g. {conflicts.index[:3].tolist()}); "
            "an annotation must be one value per well."
        )
    first = images.drop_duplicates(["plate", "well"]).sort_values(["plate", "well"]).reset_index(drop=True)
    wells = pd.DataFrame({"Metadata_Plate": first["plate"], "Metadata_Well": first["well"]})
    for src, col in WELL_FIELDS.items():
        wells[col] = first[src]
    wells["Metadata_cmpd_conc_um"] = pd.to_numeric(wells["Metadata_cmpd_conc_um"], errors="raise")
    wells["Metadata_is_control"] = (first["target"].str.lower() == CONTROL_TARGET).to_numpy()
    for col in wells.columns:
        if col not in ("Metadata_cmpd_conc_um", "Metadata_is_control"):
            wells[col] = wells[col].replace("", pd.NA).astype("string")
    return wells


def check_complete(images: pd.DataFrame) -> tuple[int, list[str]]:
    """Every well must hold the same z planes for every channel; returns (planes per well, channels)."""
    channels = sorted(CHANNEL_NAMES, key=lambda c: BFS_CHANNEL_ORDER.index(CHANNEL_NAMES[c]))
    if images.duplicated(["plate", "well", "z", "channel"]).any():
        dup = images[images.duplicated(["plate", "well", "z", "channel"], keep=False)]
        raise ValueError(f"{len(dup)} files share a plate/well/z/channel (e.g. {dup['path'].head(2).tolist()}).")
    planes: dict[tuple[str, str], dict[str, tuple[int, ...]]] = {}
    for (plate, well, channel), z in images.groupby(["plate", "well", "channel"])["z"]:
        planes.setdefault((plate, well), {})[channel] = tuple(sorted(z))
    bad = [k for k, by_ch in planes.items() if set(by_ch) != set(channels) or len(set(by_ch.values())) != 1]
    if bad:
        raise ValueError(
            f"{len(bad)} wells do not hold the same z planes in all {len(channels)} channels (e.g. {bad[:3]}). "
            "Finish the download or pass --allow-incomplete."
        )
    counts = {len(next(iter(by_ch.values()))) for by_ch in planes.values()}
    if len(counts) != 1:
        raise ValueError(f"Wells differ in plane count: {sorted(counts)}.")
    return counts.pop(), channels


def build_sites(images: pd.DataFrame, image_root: str | Path, *, strict: bool = True) -> pd.DataFrame:
    """LoadData-layout site table: one row per well (the archive's single site), planes joined in z order."""
    from bfs2.io.cellpainting_plates import PLANE_SEPARATOR

    if strict:
        _, channels = check_complete(images)
    else:
        channels = [c for c in CHANNEL_NAMES if c in set(images["channel"])]
        channels.sort(key=lambda c: BFS_CHANNEL_ORDER.index(CHANNEL_NAMES[c]))
    root = Path(image_root)
    rows = []
    for (plate, well), group in images.groupby(["plate", "well"], sort=True):
        layout = group["layout"].iloc[0]
        folder = str(root / IMAGE_PREFIX.rstrip("/") / f"{plate}_spher-colo52_{layout}")
        row: dict[str, object] = {
            "Metadata_Source": SOURCE,
            "Metadata_Batch": layout,
            "Metadata_Plate": plate,
            "Metadata_Well": well,
            "Metadata_Site": SITE,
        }
        for ch in channels:
            planes = group[group["channel"] == ch].sort_values("z")
            name = CHANNEL_NAMES[ch]
            row[f"FileName_Orig{name}"] = PLANE_SEPARATOR.join(p.rsplit("/", 1)[1] for p in planes["path"])
            row[f"PathName_Orig{name}"] = folder
        rows.append(row)
    return pd.DataFrame(rows)


def load_images(listing: Path, plates: Sequence[str] | None) -> pd.DataFrame:
    with listing.open(encoding="utf-8") as f:
        images = parse_image_entries(json.load(f))
    if plates:
        missing = set(plates) - set(images["plate"])
        if missing:
            raise SystemExit(f"Plates {sorted(missing)} are not in {listing}; it has {sorted(set(images['plate']))}.")
        images = images[images["plate"].isin(plates)].reset_index(drop=True)
    return images


def summarize(images: pd.DataFrame, wells: pd.DataFrame) -> None:
    per_plate = wells.groupby("Metadata_Plate").size()
    drugs = wells.loc[~wells["Metadata_is_control"], "Metadata_cmpdname"].nunique()
    log.info(
        "%d plates, %d wells (%s), %d compounds (+%d control wells), z planes per well %s, %d image files, %.2f GB",
        wells["Metadata_Plate"].nunique(),
        len(wells),
        ", ".join(f"{p}: {n}" for p, n in per_plate.items()),
        drugs,
        int(wells["Metadata_is_control"].sum()),
        sorted(images.groupby(["plate", "well", "channel"])["z"].nunique().unique().tolist()),
        len(images),
        images["size"].sum() / 1e9,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-root", type=Path, default=Path(r"E:\cellpainting\sbiad2254"))
    ap.add_argument(
        "--listing", type=Path, help="FileList.json (default: <image-root>/listings/spher_colo52-FileList.json)"
    )
    ap.add_argument("--wells-out", type=Path, default=Path(r"E:\cellpainting\metadata\sbiad2254_wells.parquet"))
    ap.add_argument("--sites-out", type=Path, default=Path(r"E:\cellpainting\metadata\sbiad2254_plate_sites.csv"))
    ap.add_argument("--plates", nargs="*", help="plate barcodes (default: all six)")
    ap.add_argument(
        "--allow-incomplete", action="store_true", help="list the planes that exist instead of requiring a full stack"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    listing = args.listing or args.image_root / "listings" / "spher_colo52-FileList.json"
    images = load_images(listing, args.plates)
    wells = build_wells(images)
    sites = build_sites(images, args.image_root, strict=not args.allow_incomplete)
    summarize(images, wells)

    args.wells_out.parent.mkdir(parents=True, exist_ok=True)
    args.sites_out.parent.mkdir(parents=True, exist_ok=True)
    wells.to_parquet(args.wells_out, index=False)
    sites.to_csv(args.sites_out, index=False, lineterminator="\n")
    log.info("Wrote %d wells to %s and %d sites to %s", len(wells), args.wells_out, len(sites), args.sites_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
